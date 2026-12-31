module NativeStrands;

#ifndef METALLIC_HAIR_NEURAL_ENABLED
#define METALLIC_HAIR_NEURAL_ENABLED 0
#endif

import ShaderCore;
import Material;
import MaterialProgram;
import FiberMaterial;
import FiberLighting;
import RTXCRFiber;
import RTXCRHair;
import RTXCRMaterialAdapter;
import RTXCRMaterialParameters;
import LumenProbeMath;
import LumenRadianceCache;
import LumenRadianceCacheInterpolation;
import LumenTranslucencyVolumeEncoding;
import WorkingColor;
#if METALLIC_HAIR_NEURAL_ENABLED
import NeuralHairShading;
#endif
using Metallic;
using Metallic.Material;
using Metallic.Lighting;
#include "../../../Source/Runtime/Render/Core/StrandParameters.h"
import ParameterRoot;

// SPIR-V specialization constants for strandLightingMain (eliminates unused VGPRs & code paths per pipeline variant).
[SpecializationConstant] const bool kStrandSpecHasLumenRc = true;
[SpecializationConstant] const bool kStrandSpecHasLumenGi = true;
[SpecializationConstant] const bool kStrandSpecHasNearField = true;
[SpecializationConstant] const bool kStrandSpecUseDom = true;
[SpecializationConstant] const bool kStrandSpecHasFixedLights = true;
[SpecializationConstant] const bool kStrandSpecHasSceneLights = true;
[SpecializationConstant] const bool kStrandSpecShallowTile = false;

float3 safeNormalize(float3 v, float3 fallback) { return dot(v, v) > 1e-16 ? normalize(v) : fallback; }

static const float kStrandPi = 3.14159265359;
static const uint kStrandEnvFilterWidth = 256u;
static const uint kStrandEnvFilterHeight = 128u;
static const uint kStrandEnvFilterLayers = 8u;

float3 strandRotateEnvDirSC(float3 dir, float2 sc)
{
    return float3(sc.y * dir.x - sc.x * dir.z, dir.y, sc.x * dir.x + sc.y * dir.z);
}

float3 strandRotateEnvDir(float3 dir, float radians)
{
    return strandRotateEnvDirSC(dir, float2(sin(radians), cos(radians)));
}

float2 strandEnvDirToUv(float3 dir)
{
    return float2(atan2(dir.z, dir.x) * (0.5 / kStrandPi) + 0.5,
        acos(clamp(dir.y, -1.0, 1.0)) * (1.0 / kStrandPi));
}

float3 sampleStrandEnvRadianceUv(StrandParameters p, float2 uv)
{
    return max(resolveUniform(p.envRadiance).SampleLevel(resolveUniform(p.envSampler), uv, 0.0).rgb, float3(0.0)) * p.envParams.x;
}

float3 sampleStrandEnvRadiance(StrandParameters p, float3 worldDir)
{
    if (p.hasEnvRadiance == 0u || p.envParams.x <= 0.0) { return float3(0.0); }
    float3 localDir = strandRotateEnvDir(safeNormalize(worldDir, float3(0, 1, 0)), p.envParams.y);
    return sampleStrandEnvRadianceUv(p, strandEnvDirToUv(localDir));
}

float3 sampleStrandEnvPrefilteredBilinear(
    StrandParameters p, uint layer, uint x0, uint x1, uint y0, uint y1, float2 f)
{
    uint layerOffset = layer * (kStrandEnvFilterWidth * kStrandEnvFilterHeight);
    uint row0 = layerOffset + y0 * kStrandEnvFilterWidth;
    uint row1 = layerOffset + y1 * kStrandEnvFilterWidth;
    float3 c00 = p.envPrefiltered.load(row0 + x0).rgb;
    float3 c10 = p.envPrefiltered.load(row0 + x1).rgb;
    float3 c01 = p.envPrefiltered.load(row1 + x0).rgb;
    float3 c11 = p.envPrefiltered.load(row1 + x1).rgb;
    return max(lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y), float3(0.0));
}

float3 sampleStrandEnvSpecularSC(StrandParameters p, float3 worldDir, float roughness, float2 envRotSC, bool allowTrilinear = true)
{
    if (p.hasEnvIBL == 0u || p.envParams.x <= 0.0) { return float3(0.0); }
    float3 dir = safeNormalize(worldDir, float3(0, 1, 0));
    float3 localDir = strandRotateEnvDirSC(dir, envRotSC);
    float2 uv = strandEnvDirToUv(localDir);

    float level = saturate(roughness) * float(kStrandEnvFilterLayers - 1u);
    if (p.hasEnvPrefilteredTex != 0u) {
        Texture2DArray<float4> tex = resolveUniform(p.envPrefilteredTex);
        SamplerState samp = resolveUniform(p.envPrefilteredSampler);
        if (!allowTrilinear) {
            uint nearestMip = min(uint(round(level)), kStrandEnvFilterLayers - 1u);
            return (nearestMip == 0u && p.hasEnvRadiance != 0u)
                ? sampleStrandEnvRadianceUv(p, uv)
                : max(tex.SampleLevel(samp, float3(uv, float(nearestMip)), 0.0).rgb, float3(0.0)) * p.envParams.x;
        }
        uint lo = uint(floor(level));
        uint hi = min(lo + 1u, kStrandEnvFilterLayers - 1u);
        float fracLevel = frac(level);
        float3 a = (lo == 0u && p.hasEnvRadiance != 0u)
            ? sampleStrandEnvRadianceUv(p, uv)
            : max(tex.SampleLevel(samp, float3(uv, float(lo)), 0.0).rgb, float3(0.0)) * p.envParams.x;
        if (hi == lo || fracLevel < 1e-4) {
            return a;
        }
        float3 b = max(tex.SampleLevel(samp, float3(uv, float(hi)), 0.0).rgb, float3(0.0)) * p.envParams.x;
        return lerp(a, b, fracLevel);
    }

    float2 texel = uv * float2(float(kStrandEnvFilterWidth), float(kStrandEnvFilterHeight)) - 0.5;
    int2 baseP = int2(floor(texel));
    float2 f = frac(texel);
    uint x0 = uint(baseP.x) & (kStrandEnvFilterWidth - 1u);
    uint x1 = (x0 + 1u) & (kStrandEnvFilterWidth - 1u);
    uint y0 = uint(clamp(baseP.y, 0, int(kStrandEnvFilterHeight) - 1));
    uint y1 = uint(clamp(baseP.y + 1, 0, int(kStrandEnvFilterHeight) - 1));

    if (!allowTrilinear) {
        uint nearestMip = min(uint(round(level)), kStrandEnvFilterLayers - 1u);
        return (nearestMip == 0u && p.hasEnvRadiance != 0u)
            ? sampleStrandEnvRadianceUv(p, uv)
            : sampleStrandEnvPrefilteredBilinear(p, nearestMip, x0, x1, y0, y1, f) * p.envParams.x;
    }

    uint lo = uint(floor(level));
    uint hi = min(lo + 1u, kStrandEnvFilterLayers - 1u);
    float fracLevel = frac(level);

    float3 a = (lo == 0u && p.hasEnvRadiance != 0u)
        ? sampleStrandEnvRadianceUv(p, uv)
        : sampleStrandEnvPrefilteredBilinear(p, lo, x0, x1, y0, y1, f) * p.envParams.x;
    if (hi == lo || fracLevel < 1e-4) {
        return a;
    }
    float3 b = sampleStrandEnvPrefilteredBilinear(p, hi, x0, x1, y0, y1, f) * p.envParams.x;
    return lerp(a, b, fracLevel);
}

groupshared float3 gsEnvSH[9];

float3 evaluateStrandEnvIrradianceSHDirect(StrandParameters p, float3 worldNormal, float2 envRotSC)
{
    if (p.hasEnvIBL == 0u || p.envParams.x <= 0.0) { return float3(0.0); }
    float3 localNormal = strandRotateEnvDirSC(safeNormalize(worldNormal, float3(0, 1, 0)), envRotSC);
    SH::L2RGB sh;
    [unroll] for (uint i = 0u; i < 9u; ++i) {
        sh.c[i] = p.envIrradianceSH.load(i).rgb;
    }
    return max(SH::evaluate(sh, localNormal), float3(0.0)) * p.envParams.x;
}

float3 evaluateStrandEnvIrradianceSHShared(StrandParameters p, float3 worldNormal, float2 envRotSC)
{
    if (p.hasEnvIBL == 0u || p.envParams.x <= 0.0) { return float3(0.0); }
    float3 localNormal = strandRotateEnvDirSC(safeNormalize(worldNormal, float3(0, 1, 0)), envRotSC);
    SH::L2RGB sh;
    [unroll] for (uint i = 0u; i < 9u; ++i) {
        sh.c[i] = gsEnvSH[i];
    }
    return max(SH::evaluate(sh, localNormal), float3(0.0)) * p.envParams.x;
}

float3 computeHairOnOpaqueShadowFloor(StrandParameters p, float3 domLightDir, float2 envRotSC)
{
    float3 ambientTint = float3(1.0);
    if (p.hasEnvIBL != 0u && p.envParams.x > 0.0) {
        float3 envIrr = evaluateStrandEnvIrradianceSHDirect(
            p, safeNormalize(-domLightDir + float3(0.0, 0.5, 0.0), float3(0.0, 1.0, 0.0)), envRotSC);
        float envLum = Metallic.WorkingColor::luminance(envIrr);
        if (envLum > 1e-5) {
            ambientTint = clamp(envIrr / envLum, float3(0.65), float3(1.35));
        }
    } else if (any(p.ambientTop.rgb > float3(0.0))) {
        float ambLum = Metallic.WorkingColor::luminance(p.ambientTop.rgb);
        if (ambLum > 1e-5) {
            ambientTint = clamp(p.ambientTop.rgb / ambLum, float3(0.65), float3(1.35));
        }
    }
    return saturate(ambientTint * p.opaqueShadowTint.rgb * p.opaqueShadowTint.w);
}

float3 strandCameraRayDirection(StrandCamera c, uint2 pixel, uint2 extent)
{
    float2 ndc = ((float2(pixel) + 0.5) / max(float2(extent), float2(1.0))) * 2.0 - 1.0;
    if (c.rightTan.w <= 0.0) {
        return safeNormalize(c.forwardFar.xyz, float3(0, 0, -1));
    }
    float3 dir = c.forwardFar.xyz +
        c.rightTan.xyz * (ndc.x * c.upAspect.w * c.rightTan.w) -
        c.upAspect.xyz * (ndc.y * c.rightTan.w);
    return safeNormalize(dir, c.forwardFar.xyz);
}

struct DualScatterLayerPrecomp
{
    float3 multiScatterAlbedo; // Chiang 2016 single-fiber multi-scatter reflectance
    float3 logForwardAlbedo;   // log(d_f * a_f) for global forward-scattered transmittance G_M
    float3 localBounce;        // Zinke geometric series a_b^2 / (1 - a_b^2) for warm local clump multi-bounce L_M
    float3 woPerp;             // Unit view direction perpendicular to tangent T (also UE5 N_fake)
    float sinThetaO;           // Longitudinal exit sine dot(wo, T)
    float cosThetaO;           // Longitudinal exit cosine sqrt(1 - sinThetaO^2)
    float betaM;               // Clamped longitudinal roughness
    float betaN;               // Clamped azimuthal roughness
    float betaMSq;             // Longitudinal roughness squared
    float f0;                  // Base Fresnel reflectivity
    float3 attTT;              // exp(-2 * sigmaA) reused by IBL/Lumen lobes
};

uint2 packStrandHalf3(float3 v)
{
    float3 c = clamp(v, float3(0.0), float3(65000.0));
    return uint2((f32tof16(c.x) & 0xffffu) | ((f32tof16(c.y) & 0xffffu) << 16u), f32tof16(c.z) & 0xffffu);
}

float3 unpackStrandHalf3(uint2 h)
{
    return float3(f16tof32(h.x & 0xffffu), f16tof32(h.x >> 16u), f16tof32(h.y & 0xffffu));
}

float fastStrandAsin(float x)
{
    float ax = abs(x);
    float r = 1.5707963268 - sqrt(max(1.0 - ax, 0.0)) * (1.5707288 + ax * (-0.2121144 + ax * (0.0742610 - ax * 0.0187293)));
    return x < 0.0 ? -r : r;
}

float fastStrandDiffuseAzimuth(float cosPhi)
{
    // 4-FMA minimax fit to (pi - acos(c))*c + sqrt(1 - c^2) on [-1, 1] (max err 0.0033, 0 acos/sqrt).
    return max(0.0, 1.003 + cosPhi * (1.5707963 + cosPhi * (0.461 + cosPhi * cosPhi * 0.1067963)));
}

void computeStrandCuticleSines(float cuticleAngleDeg, out float sinA, out float sin2A, out float sin3A)
{
    float alphaRad = cuticleAngleDeg * (kStrandPi / 180.0);
    float cosA;
    sincos(alphaRad, sinA, cosA);
    sin2A = 2.0 * sinA * cosA;
    sin3A = sinA * (3.0 - 4.0 * sinA * sinA);
}

float3 sampleStrandEnvPrefilteredNearest(
    StrandParameters p, float3 worldDir, float roughness, float2 envRotSC)
{
    if (p.hasEnvIBL == 0u || p.envParams.x <= 0.0) { return float3(0.0); }
    float3 dir = safeNormalize(worldDir, float3(0, 1, 0));
    float3 localDir = strandRotateEnvDirSC(dir, envRotSC);
    float2 uv = strandEnvDirToUv(localDir);
    uint mip = min(uint(round(saturate(roughness) * float(kStrandEnvFilterLayers - 1u))), kStrandEnvFilterLayers - 1u);
    if (mip == 0u && p.hasEnvRadiance != 0u) {
        return sampleStrandEnvRadianceUv(p, uv);
    }
    if (p.hasEnvPrefilteredTex != 0u) {
        Texture2DArray<float4> tex = resolveUniform(p.envPrefilteredTex);
        SamplerState samp = resolveUniform(p.envPrefilteredSampler);
        return max(tex.SampleLevel(samp, float3(uv, float(mip)), 0.0).rgb, float3(0.0)) * p.envParams.x;
    }
    uint x = uint(floor(uv.x * float(kStrandEnvFilterWidth))) & (kStrandEnvFilterWidth - 1u);
    uint y = uint(clamp(int(floor(uv.y * float(kStrandEnvFilterHeight))), 0, int(kStrandEnvFilterHeight) - 1));
    uint offset = mip * (kStrandEnvFilterWidth * kStrandEnvFilterHeight) + y * kStrandEnvFilterWidth + x;
    return max(p.envPrefiltered.load(offset).rgb, float3(0.0)) * p.envParams.x;
}

// UE5 Groom split-lobe environment IBL: R (primary specular) + TRT (internal glint) + TT (backlit transmission)
// + Dual-Scattering Multi-Scatter SH diffuse irradiance, occluded by root AO and DOM thickness proxy.
float3 evaluateStrandEnvironmentIBLFromSamples(
    StrandParameters p,
    DualScatterLayerPrecomp dualPre,
    float directShadow,
    float3 dualScatterTrans,
    float multiScatterStrength,
    float rootOcclusion,
    float3 envR,
    float3 envTRT,
    float3 envTT,
    float3 shRad,
    bool frontLayerDetail)
{
    float fCyl = lerp(dualPre.f0, 0.16, 0.35);
    float3 attTT = dualPre.attTT;
    float3 attTRT = attTT * attTT;

    float dsSat = saturate(directShadow);
    float dsSqrt = sqrt(dsSat);
    float directShadow075 = frontLayerDetail ? (dsSqrt * sqrt(dsSqrt)) : (0.5 * (dsSat + dsSqrt));
    float3 scClamp = max(dualScatterTrans, float3(0.0));
    float3 scatterSqrt = sqrt(scClamp);
    float3 scatterTrans075 = frontLayerDetail ? (scatterSqrt * sqrt(scatterSqrt)) : (0.5 * (scClamp + scatterSqrt));
    float envVisDirect = rootOcclusion * lerp(1.0, directShadow075, 0.78);
    float3 envVisScatter = rootOcclusion * lerp(float3(1.0), scatterTrans075, 0.75);
    float oneMinusCosO = 1.0 - dualPre.cosThetaO;
    float rimBacklitBoost = 1.0 + 0.45 * (oneMinusCosO * oneMinusCosO) * directShadow075;

    float specScale = p.envParams.z;
    float transScale = p.envParams.w;
    float scatterScale = p.envScatterParams.x;

    float oneMinusFCyl = 1.0 - fCyl;
    float trtWeight = oneMinusFCyl * oneMinusFCyl * fCyl * 1.45;
    float ttWeight = oneMinusFCyl * oneMinusFCyl * 0.18 * rimBacklitBoost;

    float3 iblR = envR * (fCyl * 0.55 * envVisDirect * specScale);
    float3 iblTRT = envTRT * (trtWeight * attTRT * envVisScatter * specScale);
    float3 iblTT = envTT * (ttWeight * attTT * envVisScatter * transScale);
    float3 iblMultiScatter = shRad * dualPre.multiScatterAlbedo *
        envVisScatter * ((0.68 + 0.58 * multiScatterStrength) * scatterScale);
    return iblR + iblTRT + iblTT + iblMultiScatter;
}

float3 evaluateStrandEnvironmentIBL(
    StrandParameters p,
    float3 tangentWS,
    float3 normalWS,
    float3 wo,
    float cuticleAngleDeg,
    DualScatterLayerPrecomp dualPre,
    float directShadow,
    float3 dualScatterTrans,
    float multiScatterStrength,
    float rootOcclusion,
    float2 envRotSC,
    bool frontLayerDetail,
    bool highQualityMips,
    bool deepShOnly,
    float3 precompCuticleSines,
    bool hasPrecompCuticleSines,
    float3 preSampledEnvTT,
    bool hasPreSampledEnvTT)
{
    if (p.hasEnvIBL == 0u || p.envParams.x <= 0.0) { return float3(0.0); }

    float3 nFake = dualPre.woPerp;
    float3 nEnv = safeNormalize(lerp(nFake, normalWS, 0.35), nFake);
    float3 shRad = evaluateStrandEnvIrradianceSHShared(p, nEnv, envRotSC) * (1.0 / kStrandPi);

    if (deepShOnly) {
        float3 envTT = hasPreSampledEnvTT ? preSampledEnvTT : shRad;
        return evaluateStrandEnvironmentIBLFromSamples(
            p, dualPre, directShadow, dualScatterTrans, multiScatterStrength, rootOcclusion,
            shRad, shRad, envTT, shRad, false);
    }

    float sinA, sin2A, sin3A;
    if (hasPrecompCuticleSines) {
        sinA = precompCuticleSines.x;
        sin2A = precompCuticleSines.y;
        sin3A = precompCuticleSines.z;
    } else {
        computeStrandCuticleSines(cuticleAngleDeg, sinA, sin2A, sin3A);
    }
    float3 nR = safeNormalize(nFake - tangentWS * sin2A, nFake);
    float3 dirR = reflect(-wo, nR);

    float3 envR = frontLayerDetail
        ? sampleStrandEnvSpecularSC(p, dirR, dualPre.betaM, envRotSC, highQualityMips)
        : sampleStrandEnvPrefilteredNearest(p, dirR, dualPre.betaM, envRotSC);

    float3 envTRT = shRad;
    float3 envTT = hasPreSampledEnvTT ? preSampledEnvTT : shRad;
    if (frontLayerDetail) {
        float3 nTRT = safeNormalize(nFake + tangentWS * sin3A, nFake);
        float3 dirTRT = reflect(-wo, nTRT);
        envTRT = sampleStrandEnvSpecularSC(p, dirTRT, clamp(dualPre.betaM * 1.55 + 0.12, 0.18, 1.0), envRotSC, false);
        if (!hasPreSampledEnvTT) {
            float3 dirTT = safeNormalize(-wo + tangentWS * sinA, -wo);
            envTT = sampleStrandEnvSpecularSC(p, dirTT, clamp(0.35 * dualPre.betaM + 0.45 * dualPre.betaN + 0.15, 0.25, 1.0), envRotSC, false);
        }
    }

    return evaluateStrandEnvironmentIBLFromSamples(
        p, dualPre, directShadow, dualScatterTrans, multiScatterStrength, rootOcclusion,
        envR, envTRT, envTT, shRad, frontLayerDetail);
}

float4 strandLumenSh1Basis(float3 dirMetallic)
{
    // LumenTranslucencyVolume stores SH1 on UE axes: Metallic (-Z, X, Y) -> UE (X, Y, Z).
    float3 dUE = float3(-dirMetallic.z, dirMetallic.x, dirMetallic.y);
    return float4(0.282095, -0.488603 * dUE.y, 0.488603 * dUE.z, -0.488603 * dUE.x);
}

float3 evaluateStrandLumenSh1Radiance(float4 shR, float4 shG, float4 shB, float3 dirMetallic)
{
    // LumenTranslucencyVolume integrates with normalizeFactor = pi / N (= 0.25 * 4*pi / N),
    // so multiplying by 4.0 recovers physical radiance L(dir) (1.0 for unit uniform radiance).
    float4 basis = strandLumenSh1Basis(dirMetallic);
    return max(float3(dot(shR, basis), dot(shG, basis), dot(shB, basis)) * 4.0, float3(0.0));
}

float3 evaluateStrandLumenSh1Irradiance(float4 shR, float4 shG, float4 shB, float3 normalMetallic)
{
    // Cosine-convolved L1 diffuse transfer (l0 = pi, l1 = 2*pi/3); 4.0 restores pi for unit radiance.
    float4 transfer = strandLumenSh1Basis(normalMetallic) *
        float4(kStrandPi, 2.0 * kStrandPi / 3.0, 2.0 * kStrandPi / 3.0, 2.0 * kStrandPi / 3.0);
    return max(float3(dot(shR, transfer), dot(shG, transfer), dot(shB, transfer)) * 4.0, float3(0.0));
}

// Phase L1: LumenTranslucencyVolume 3D Froxel SH1 indirect lighting for real-time strands.
// Replaces global unoccluded HDRI IBL when bound (Lumen Volume already includes sky miss radiance),
// while preserving micro-scale DOM + Zinke Dual-Scattering self-occlusion and Chiang lobe weights.
float3 evaluateStrandLumenVolumeGI(
    StrandParameters p,
    float2 screenUV,
    float viewDepthM,
    float3 tangentWS,
    float3 normalWS,
    float3 wo,
    float cuticleAngleDeg,
    DualScatterLayerPrecomp dualPre,
    float directShadow,
    float3 dualScatterTrans,
    float multiScatterStrength,
    float rootOcclusion)
{
    float giIntensity = p.lumenGiParams.y;
    if (p.hasLumenGi == 0u || giIntensity <= 0.0) { return float3(0.0); }

    float viewDepthCm = max(viewDepthM * 100.0, 0.0);
    float slice = log2(max(viewDepthCm * p.lumenGiGridZ.x + p.lumenGiGridZ.y, 1.0)) * p.lumenGiGridZ.z;
    float maxSlice = max(p.lumenGiGridZ.w - 0.5, 0.0);
    float z = clamp(slice, 0.0, maxSlice) / max(p.lumenGiParams.x, 1.0);
    float3 volumeUV = float3(saturate(screenUV), z);

    SamplerState giSampler = resolveUniform(p.lumenGiSampler);
    float3 ambient = max(resolveUniform(p.lumenGiAmbient).SampleLevel(giSampler, volumeUV, 0.0).rgb, float3(0.0));
    float3 directional = resolveUniform(p.lumenGiDirectional).SampleLevel(giSampler, volumeUV, 0.0).rgb;

    Metallic.Lumen.LumenTranslucencyVolumeSH sh = Metallic.Lumen::decodeLumenTranslucencyVolumeSH(ambient, directional);
    float4 shR = sh.red;
    float4 shG = sh.green;
    float4 shB = sh.blue;

    float3 nFake = dualPre.woPerp;
    float3 nEnv = safeNormalize(lerp(nFake, normalWS, 0.35), nFake);
    float sinA, sin2A, sin3A;
    computeStrandCuticleSines(cuticleAngleDeg, sinA, sin2A, sin3A);
    float3 nR = safeNormalize(nFake - tangentWS * sin2A, nFake);
    float3 nTRT = safeNormalize(nFake + tangentWS * sin3A, nFake);
    float3 dirR = reflect(-wo, nR);
    float3 dirTRT = reflect(-wo, nTRT);
    float3 dirTT = safeNormalize(-wo + tangentWS * sinA, -wo);

    float fCyl = lerp(dualPre.f0, 0.16, 0.35);
    float3 attTT = dualPre.attTT;
    float3 attTRT = attTT * attTT;

    float dsSqrt = sqrt(saturate(directShadow));
    float directShadow075 = dsSqrt * sqrt(dsSqrt);
    float3 scatterSqrt = sqrt(max(dualScatterTrans, float3(0.0)));
    float3 scatterTrans075 = scatterSqrt * sqrt(scatterSqrt);
    float envVisDirect = rootOcclusion * lerp(1.0, directShadow075, 0.78);
    float3 envVisScatter = rootOcclusion * lerp(float3(1.0), scatterTrans075, 0.75);
    float oneMinusCosO = 1.0 - dualPre.cosThetaO;
    float rimBacklitBoost = 1.0 + 0.45 * (oneMinusCosO * oneMinusCosO) * directShadow075;

    float specScale = p.envParams.z;
    float transScale = p.envParams.w;
    float scatterScale = p.envScatterParams.x;

    float3 envR = evaluateStrandLumenSh1Radiance(shR, shG, shB, dirR) * giIntensity;
    float3 iblR = envR * (fCyl * 0.55 * envVisDirect * specScale);

    float3 envTRT = evaluateStrandLumenSh1Radiance(shR, shG, shB, dirTRT) * giIntensity;
    float oneMinusFCyl = 1.0 - fCyl;
    float trtWeight = oneMinusFCyl * oneMinusFCyl * fCyl * 1.45;
    float3 iblTRT = envTRT * (trtWeight * attTRT * envVisScatter * specScale);

    float3 envTT = evaluateStrandLumenSh1Radiance(shR, shG, shB, dirTT) * giIntensity;
    float ttWeight = oneMinusFCyl * oneMinusFCyl * 0.18 * rimBacklitBoost;
    float3 iblTT = envTT * (ttWeight * attTT * envVisScatter * transScale);

    float3 shIrradiance = evaluateStrandLumenSh1Irradiance(shR, shG, shB, nEnv) * giIntensity;
    float3 iblMultiScatter = (shIrradiance * (1.0 / kStrandPi)) * dualPre.multiScatterAlbedo *
        envVisScatter * ((0.68 + 0.58 * multiScatterStrength) * scatterScale);

    return iblR + iblTRT + iblTT + iblMultiScatter;
}

float strandRcRaySphereExit(float3 rayOrigin, float3 rayDirection, float3 sphereCenter, float sphereRadius)
{
    float3 localPos = rayOrigin - sphereCenter;
    float b = 2.0 * dot(rayDirection, localPos);
    float c = dot(localPos, localPos) - sphereRadius * sphereRadius;
    float disc = b * b - 4.0 * c;
    return disc >= 0.0 ? 0.5 * (-b + sqrt(disc)) : 0.0;
}

float3 sampleStrandRcProbeParallax(
    Metallic.Lumen.LumenRadianceCacheInputs rcInputs,
    Metallic.Lumen.LumenRadianceCacheClipmap clipmap,
    uint3 probeCoord,
    uint probeIndex,
    float3 worldPosition,
    float3 worldDirection)
{
    float3 probeWorldPos = Metallic.Lumen.lumenRadianceProbeWorldPosition(probeCoord, clipmap);
    float reprojectionRadius = clipmap.traceSettings.z * clipmap.traceSettings.x;
    float t = strandRcRaySphereExit(worldPosition, worldDirection, probeWorldPos, reprojectionRadius);
    float3 reprojectedDir = (worldPosition + worldDirection * t) - probeWorldPos;
    float denom = max(reprojectionRadius * dot(reprojectedDir, worldDirection), 1e-6);
    float correctionFactor = (t * t) / denom;

    float2 probeUV = Metallic.Lumen.lumenInverseEquiAreaSphericalMapping(reprojectedDir);
    uint probeRes = clipmap.layout.z;
    uint atlasProbesPerAxis = clipmap.layout.w;
    uint finalProbeRes = probeRes + 2u;
    uint2 probeAtlasCoord = finalProbeRes * uint2(probeIndex % atlasProbesPerAxis, probeIndex / atlasProbesPerAxis);
    float2 probeTexelCoord = probeUV * float(probeRes) + 1.0;
    float invAtlasRes = 1.0 / float(atlasProbesPerAxis * finalProbeRes);
    float2 probeAtlasUV = (float2(probeAtlasCoord) + probeTexelCoord) * invAtlasRes;
    float3 rad = rcInputs.radiance.SampleLevel(rcInputs.sampler, probeAtlasUV, 0.0).xyz;
    return max(rad * correctionFactor, float3(0.0));
}

float3 sampleStrandRcPartial(
    Metallic.Lumen.LumenRadianceCacheInputs rcInputs,
    Metallic.Lumen.LumenRadianceCacheClipmap clipmap,
    uint3 corner,
    uint probeIndices[8],
    float cornerWeights[8],
    float invWeightSum,
    float3 worldPos,
    float3 worldDir)
{
    float3 sum = float3(0.0);
    [unroll] for (uint i = 0u; i < 8u; ++i) {
        if (cornerWeights[i] > 0.0) {
            uint3 offset = uint3(i >> 2u, (i >> 1u) & 1u, i & 1u);
            sum += cornerWeights[i] * sampleStrandRcProbeParallax(
                rcInputs, clipmap, corner + offset, probeIndices[i], worldPos, worldDir);
        }
    }
    return sum * invWeightSum;
}

// Compact pixel-cluster RadianceCache result (27 scalars vs 68 previously): stores the hoisted
// 3x3 equal-area octahedral fiber integrals + parallax-corrected R/TRT/TT samples directly so
// probe arrays stay short-lived register locals (zero dynamic-index stack spill!).
struct StrandRcPixelCache
{
    bool initialized;
    float rcCoverage;
    float3 cachedPos;
    float3 cachedTangent;
    float cellSize;
    float3 cylIrradOverPi;
    float3 cylSpecRad;
    float3 cylBackRad;
    float3 cylUpperRad;
    float3 cylLowerRad;
    float3 envR;
    float3 envTRT;
    float3 envTT;
};

void integrateStrandRcFiberOctahedral(
    Metallic.Lumen.LumenRadianceCacheInputs rcInputs,
    Metallic.Lumen.LumenRadianceCacheClipmap clipmap,
    uint probeIndices[8],
    float cornerWeights[8],
    float invWeightSum,
    float giIntensity,
    float3 tangentWS,
    float3 nEnv,
    float sinThetaO,
    float betaM,
    out float3 cylIrradOverPi,
    out float3 cylSpecRad,
    out float3 cylBackRad,
    out float3 cylUpperRad,
    out float3 cylLowerRad)
{
    uint probeRes = clipmap.layout.z;
    uint atlasProbesPerAxis = clipmap.layout.w;
    uint finalProbeRes = probeRes + 2u;
    float invAtlasRes = 1.0 / float(atlasProbesPerAxis * finalProbeRes);
    float uvScale = float(probeRes) * invAtlasRes;

    float2 probeOriginUV[8];
    [unroll] for (uint i = 0u; i < 8u; ++i) {
        if (cornerWeights[i] > 0.0) {
            uint idx = probeIndices[i];
            uint2 atlasCoord = finalProbeRes * uint2(idx % atlasProbesPerAxis, idx / atlasProbesPerAxis);
            probeOriginUV[i] = (float2(atlasCoord) + 1.0) * invAtlasRes;
        } else {
            probeOriginUV[i] = float2(0.0);
        }
    }

    float vSpec = max(betaM * betaM, 0.02);
    float inv2VSpec = -0.5 / vSpec;
    float inv2VScatter = -0.5 / (vSpec + 0.06);
    float scaleRad = invWeightSum * giIntensity;

    float3 scatterSum = float3(0.0);
    float scatterWSum = 0.0;
    float3 specSum = float3(0.0);
    float specWSum = 0.0;
    float3 backSum = float3(0.0);
    float backWSum = 0.0;
    float3 upperSum = float3(0.0);
    float upperWSum = 0.0;
    float3 lowerSum = float3(0.0);
    float lowerWSum = 0.0;

    // Exact 4x4 equal-area octahedral fiber convolution (each bilinear tap hits the exact center of a 2x2 texel
    // block of the 8x8 probe, covering all 64 probe texels without aliasing sharp Cornell walls/emitters).
    [unroll] for (uint iy = 0u; iy < 4u; ++iy) {
        [unroll] for (uint ix = 0u; ix < 4u; ++ix) {
            float2 uv = (float2(float(ix), float(iy)) + 0.5) * 0.25;
            float2 uvOffset = uv * uvScale;
            float3 rad = float3(0.0);
            [unroll] for (uint i = 0u; i < 8u; ++i) {
                if (cornerWeights[i] > 0.0) {
                    rad += cornerWeights[i] * max(rcInputs.radiance.SampleLevel(
                        rcInputs.sampler, probeOriginUV[i] + uvOffset, 0.0).xyz, float3(0.0));
                }
            }
            rad *= scaleRad;

            float3 dir = Metallic.Lumen.lumenEquiAreaSphericalMapping(uv);
            float sinThetaI = clamp(dot(dir, tangentWS), -0.999, 0.999);
            float cosThetaI = sqrt(max(1.0 - sinThetaI * sinThetaI, 0.0));
            float sinThetaSum = sinThetaI + sinThetaO;
            float sinThetaSumSq = sinThetaSum * sinThetaSum;

            float3 dirPerp = dir - tangentWS * sinThetaI;
            float perpLenSq = dot(dirPerp, dirPerp);
            float cosPhi = perpLenSq > 1e-8 ? clamp(dot(dirPerp * rsqrt(perpLenSq), nEnv), -1.0, 1.0) : 0.0;
            float azFront = sqrt(saturate(0.5 + 0.5 * cosPhi));
            float azBack = sqrt(saturate(0.5 - 0.5 * cosPhi));

            float wScatter = cosThetaI * exp(sinThetaSumSq * inv2VScatter) * azFront;
            float wLongSpec = cosThetaI * exp(sinThetaSumSq * inv2VSpec);
            float wSpec = wLongSpec * azFront;
            float wBack = wLongSpec * azBack;

            scatterSum += rad * wScatter;
            scatterWSum += wScatter;
            specSum += rad * wSpec;
            specWSum += wSpec;
            backSum += rad * wBack;
            backWSum += wBack;
            if (dir.y >= 0.0) {
                upperSum += rad;
                upperWSum += 1.0;
            } else {
                lowerSum += rad;
                lowerWSum += 1.0;
            }
        }
    }

    cylIrradOverPi = scatterSum / max(scatterWSum, 1e-5);
    cylSpecRad = specSum / max(specWSum, 1e-5);
    cylBackRad = backSum / max(backWSum, 1e-5);
    cylUpperRad = upperSum / max(upperWSum, 1e-5);
    cylLowerRad = lowerSum / max(lowerWSum, 1e-5);
}

void populateStrandRcPixelCache(
    StrandParameters p,
    Metallic.Lumen.LumenRadianceCacheInputs rcInputs,
    float3 worldPos,
    float3 tangentWS,
    float3 nFake,
    float3 nEnv,
    float3 wo,
    float sinThetaO,
    float betaM,
    float cuticleAngleDeg,
    inout StrandRcPixelCache cache)
{
    cache.initialized = true;
    cache.rcCoverage = 0.0;
    cache.cachedPos = worldPos;
    cache.cachedTangent = tangentWS;
    cache.cellSize = 0.25;
    cache.cylIrradOverPi = float3(0.0);
    cache.cylSpecRad = float3(0.0);
    cache.cylBackRad = float3(0.0);
    cache.cylUpperRad = float3(0.0);
    cache.cylLowerRad = float3(0.0);
    cache.envR = float3(0.0);
    cache.envTRT = float3(0.0);
    cache.envTT = float3(0.0);

    float giIntensity = p.lumenGiParams.y;
    if (p.hasLumenRc == 0u || giIntensity <= 0.0) { return; }

    uint clipmapCount = rcInputs.clipmaps[0].layout.y;
    uint clipmapIndex = Metallic.Lumen.lumenRadianceClipmapForPosition(worldPos, rcInputs.clipmaps, 0.0);
    if (clipmapIndex >= clipmapCount) {
        return;
    }
    Metallic.Lumen.LumenRadianceCacheClipmap clipmap = rcInputs.clipmaps[clipmapIndex];
    cache.cellSize = max(clipmap.cornerAndCellSize.w, 0.05);

    float3 cornerFloat = Metallic.Lumen.lumenRadianceProbeCoordFloat(worldPos, clipmap) - 0.5;
    uint3 corner = uint3(floor(cornerFloat));
    float3 rawAlphas = frac(cornerFloat);
    // C1 Hermite smoothstep eliminates Mach-band derivative ridges across probe cell boundaries (exact sum = 1.0).
    float3 alphas = rawAlphas * rawAlphas * (3.0 - 2.0 * rawAlphas);
    uint maxNumProbes = clipmap.layout.w * clipmap.layout.w;

    uint probes[8];
    float weights[8];
    float weightSum = 0.0;
    uint validCount = 0u;
    [unroll] for (uint i = 0u; i < 8u; ++i) {
        uint3 offset = uint3(i >> 2u, (i >> 1u) & 1u, i & 1u);
        uint addr = Metallic.Lumen.lumenRadianceIndirectionAddress(
            corner + offset, clipmapIndex, clipmap.layout.x, clipmapCount);
        uint probeIdx = rcInputs.indirection[addr];
        probes[i] = probeIdx;
        float w = 0.0;
        if (probeIdx < maxNumProbes) {
            float wx = offset.x != 0u ? alphas.x : (1.0 - alphas.x);
            float wy = offset.y != 0u ? alphas.y : (1.0 - alphas.y);
            float wz = offset.z != 0u ? alphas.z : (1.0 - alphas.z);
            w = wx * wy * wz;
            weightSum += w;
            ++validCount;
        }
        weights[i] = w;
    }
    if (weightSum <= 0.05) {
        return;
    }

    cache.rcCoverage = (validCount == 8u) ? 1.0 : smoothstep(0.05, 0.45, weightSum);

    // Prune negligible Hermite trilinear corners (<2.5% weight) and renormalize over active corners.
    float activeWeightSum = 0.0;
    float pruneThresh = 0.025 * weightSum;
    [unroll] for (uint i = 0u; i < 8u; ++i) {
        if (weights[i] < pruneThresh) {
            weights[i] = 0.0;
        } else {
            activeWeightSum += weights[i];
        }
    }
    float invWeightSum = 1.0 / max(activeWeightSum, 1e-5);

    integrateStrandRcFiberOctahedral(
        rcInputs, clipmap, probes, weights,
        invWeightSum, giIntensity, tangentWS, nEnv, sinThetaO, betaM,
        cache.cylIrradOverPi, cache.cylSpecRad, cache.cylBackRad,
        cache.cylUpperRad, cache.cylLowerRad);

    float sinA, sin2A, sin3A;
    computeStrandCuticleSines(cuticleAngleDeg, sinA, sin2A, sin3A);
    float3 nR = safeNormalize(nFake - tangentWS * sin2A, nFake);
    float3 nTRT = safeNormalize(nFake + tangentWS * sin3A, nFake);
    float3 dirR = safeNormalize(reflect(-wo, nR), nFake);
    float3 dirTRT = safeNormalize(reflect(-wo, nTRT), nFake);
    float3 dirTT = safeNormalize(-wo + tangentWS * sinA, -wo);

    cache.envR = sampleStrandRcPartial(rcInputs, clipmap, corner, probes, weights, invWeightSum, worldPos, dirR) * giIntensity;
    cache.envTRT = sampleStrandRcPartial(rcInputs, clipmap, corner, probes, weights, invWeightSum, worldPos, dirTRT) * giIntensity;
    cache.envTT = sampleStrandRcPartial(rcInputs, clipmap, corner, probes, weights, invWeightSum, worldPos, dirTT) * giIntensity;
}

// Phase L2: World-Space LumenRadianceCache parallax-corrected octahedral probe radiance along hair R/TRT/TT
// + hoisted 3x3 equal-area Marschner/Chiang longitudinal fiber integration, reporting rcCoverage for Volume fallback.
float3 evaluateStrandLumenRadianceCacheGI(
    StrandParameters p,
    inout StrandRcPixelCache rcCache,
    float3 worldPos,
    float3 tangentWS,
    float3 normalWS,
    float3 wo,
    float cuticleAngleDeg,
    DualScatterLayerPrecomp dualPre,
    float directShadow,
    float3 dualScatterTrans,
    float multiScatterStrength,
    float rootOcclusion,
    out float rcCoverage)
{
    rcCoverage = 0.0;
    float giIntensity = p.lumenGiParams.y;
    if (p.hasLumenRc == 0u || giIntensity <= 0.0) { return float3(0.0); }

    float3 nFake = dualPre.woPerp;
    float3 deltaPos = worldPos - rcCache.cachedPos;
    if (!rcCache.initialized ||
        dot(deltaPos, deltaPos) > (0.5 * rcCache.cellSize) * (0.5 * rcCache.cellSize) ||
        abs(dot(tangentWS, rcCache.cachedTangent)) < 0.50) {
        Metallic.Lumen.LumenRadianceCacheInputs rcInputs;
        rcInputs.indirection = resolveUniform(p.lumenRcIndirection);
        rcInputs.clipmaps = resolveUniform(p.lumenRcClipmaps);
        rcInputs.radiance = resolveUniform(p.lumenRcRadiance);
        rcInputs.sampler = resolveUniform(p.lumenGiSampler);
        float3 nEnv = safeNormalize(lerp(nFake, normalWS, 0.35), nFake);
        populateStrandRcPixelCache(
            p, rcInputs, worldPos, tangentWS, nFake, nEnv, wo,
            dualPre.sinThetaO, max(dualPre.betaM, 0.08), cuticleAngleDeg, rcCache);
    }
    rcCoverage = rcCache.rcCoverage;
    if (rcCoverage <= 0.0) {
        return float3(0.0);
    }

    float fCyl = lerp(dualPre.f0, 0.16, 0.35);
    float3 attTT = dualPre.attTT;
    float3 attTRT = attTT * attTT;

    float dsSqrt = sqrt(saturate(directShadow));
    float directShadow075 = dsSqrt * sqrt(dsSqrt);
    float3 scatterSqrt = sqrt(max(dualScatterTrans, float3(0.0)));
    float3 scatterTrans075 = scatterSqrt * sqrt(scatterSqrt);
    float envVisDirect = rootOcclusion * lerp(1.0, directShadow075, 0.78);
    float3 envVisScatter = rootOcclusion * lerp(float3(1.0), scatterTrans075, 0.75);
    float oneMinusCosO = 1.0 - dualPre.cosThetaO;
    float rimBacklitBoost = 1.0 + 0.45 * (oneMinusCosO * oneMinusCosO) * directShadow075;

    float specScale = p.envParams.z;
    float transScale = p.envParams.w;
    float scatterScale = p.envScatterParams.x;

    // Combine cached parallax-corrected R/TRT/TT probe samples with the exact equatorial fiber-cone integral.
    float azimuthBlendR = clamp(dualPre.betaN * 0.85, 0.25, 0.70);
    float3 lobeR = lerp(rcCache.envR, rcCache.cylSpecRad, azimuthBlendR);
    float3 iblR = lobeR * (fCyl * 0.55 * envVisDirect * specScale);

    float azimuthBlendTRT = clamp(dualPre.betaN * 0.85 + 0.15, 0.35, 0.75);
    float3 lobeTRT = lerp(rcCache.envTRT, rcCache.cylSpecRad, azimuthBlendTRT);
    float oneMinusFCyl = 1.0 - fCyl;
    float trtWeight = oneMinusFCyl * oneMinusFCyl * fCyl * 1.45;
    float3 iblTRT = lobeTRT * (trtWeight * attTRT * envVisScatter * specScale);

    float azimuthBlendTT = clamp(dualPre.betaN * 0.65, 0.20, 0.55);
    float3 lobeTT = lerp(rcCache.envTT, rcCache.cylBackRad, azimuthBlendTT);
    float ttWeight = oneMinusFCyl * oneMinusFCyl * 0.18 * rimBacklitBoost;
    float3 iblTT = lobeTT * (ttWeight * attTT * envVisScatter * transScale);

    float3 iblMultiScatter = rcCache.cylIrradOverPi * dualPre.multiScatterAlbedo *
        envVisScatter * ((0.68 + 0.58 * multiScatterStrength) * scatterScale);

    return iblR + iblTRT + iblTT + iblMultiScatter;
}

uint floatToOrderedUint(float v)
{
    uint bits = asuint(v);
    uint mask = ((bits >> 31u) != 0u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

float orderedUintToFloat(uint u)
{
    uint mask = ((u >> 31u) != 0u) ? 0x80000000u : 0xffffffffu;
    return asfloat(u ^ mask);
}

void bufferAtomicAdd(RWBufferSpan<uint> span, uint index, uint value, out uint prev)
{
    prev = 0u;
    if (span.contains(index)) {
        resolveUniform(span.resource).InterlockedAdd(span.byteOffset + index * 4u, value, prev);
    }
}

void bufferAtomicMin(RWBufferSpan<uint> span, uint index, uint value)
{
    if (span.contains(index)) {
        uint prev;
        resolveUniform(span.resource).InterlockedMin(span.byteOffset + index * 4u, value, prev);
    }
}

void bufferAtomicAddUInt4Lane(RWBufferSpan<uint4> span, uint index, uint lane, uint value)
{
    if (span.contains(index) && lane < 4u) {
        uint prev;
        resolveUniform(span.resource).InterlockedAdd(span.byteOffset + index * 16u + lane * 4u, value, prev);
    }
}

float3 strandPosition(float3 p, float u, float phase, float amplitude)
{
    if (amplitude == 0.0) { return p; }
    return p + float3(sin(phase) * amplitude * u * u, 0, 0);
}

float3 strandProject(float3 p, StrandCamera c, uint2 extent)
{
    float3 d = p - c.eyeNear.xyz;
    float z = dot(d, c.forwardFar.xyz);
    float scale = c.rightTan.w > 0 ? max(z, c.eyeNear.w) * c.rightTan.w : -c.rightTan.w;
    float2 ndc = float2(dot(d, c.rightTan.xyz) / c.upAspect.w, -dot(d, c.upAspect.xyz)) / scale;
    return float3((ndc * 0.5 + 0.5) * float2(extent), z);
}

float segmentDistanceSq2D(float2 p, float2 a, float2 b)
{
    float2 ab = b - a;
    float t = saturate(dot(p - a, ab) / max(dot(ab, ab), 1e-12));
    float2 d = p - (a + ab * t);
    return dot(d, d);
}

// Clip deformed segment endpoints to camera near/far planes and project screen-space capsule bounds.
bool strandProjectEndpoints(
    float3 a, float3 b, float radiusA, float radiusB, StrandFrame f,
    out float2 pa, out float2 pb, out float maxPixelRadius, out float minViewZ)
{
    pa = 0; pb = 0; maxPixelRadius = 0; minViewZ = 0;
    float za = dot(a - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz);
    float zb = dot(b - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz);
    float lo = 0.0, hi = 1.0, dz = zb - za;
    if (abs(dz) < 1e-12) {
        if (za < f.camera.eyeNear.w || za > f.camera.forwardFar.w) { return false; }
    } else {
        float t0 = (f.camera.eyeNear.w - za) / dz;
        float t1 = (f.camera.forwardFar.w - za) / dz;
        lo = max(0.0, min(t0, t1));
        hi = min(1.0, max(t0, t1));
        if (lo > hi) { return false; }
    }
    float3 p0 = strandProject(lerp(a, b, lo), f.camera, uint2(f.width, f.height));
    float3 p1 = strandProject(lerp(a, b, hi), f.camera, uint2(f.width, f.height));
    pa = p0.xy;
    pb = p1.xy;
    minViewZ = min(p0.z, p1.z);
    float scale0 = f.camera.rightTan.w > 0 ? max(p0.z, f.camera.eyeNear.w) * f.camera.rightTan.w : -f.camera.rightTan.w;
    float scale1 = f.camera.rightTan.w > 0 ? max(p1.z, f.camera.eyeNear.w) * f.camera.rightTan.w : -f.camera.rightTan.w;
    float r0 = lerp(radiusA, radiusB, lo) * float(f.height) * 0.5 / max(scale0, 1e-8);
    float r1 = lerp(radiusA, radiusB, hi) * float(f.height) * 0.5 / max(scale1, 1e-8);
    maxPixelRadius = max(r0, r1);
    float pad = maxPixelRadius + 1.0;
    float2 bmin = min(pa, pb) - pad;
    float2 bmax = max(pa, pb) + pad;
    if (bmax.x < 0.0 || bmax.y < 0.0 || bmin.x >= float(f.width) || bmin.y >= float(f.height)) {
        return false;
    }
    return true;
}

uint2 strandHiZDim(uint width, uint height, uint mip)
{
    uint2 d = max(uint2((width + 3u) / 4u, (height + 3u) / 4u), uint2(1u));
    [unroll] for (uint i = 0u; i < 6u; ++i) {
        if (i < mip) {
            d = max((d + 1u) >> 1u, uint2(1u));
        }
    }
    return d;
}

uint strandHiZOffset(uint width, uint height, uint mip)
{
    uint off = 0u;
    uint2 d = max(uint2((width + 3u) / 4u, (height + 3u) / 4u), uint2(1u));
    [unroll] for (uint i = 0u; i < 6u; ++i) {
        if (i < mip) {
            off += d.x * d.y;
            d = max((d + 1u) >> 1u, uint2(1u));
        }
    }
    return off;
}

bool strandHiZOccluded(StrandParameters p, StrandFrame f, float2 bmin, float2 bmax, float segMinZ)
{
    if (p.hasOpaqueHiZ == 0u) { return false; }
    float2 cmin = clamp(bmin, float2(0.0), float2(float(f.width - 1u), float(f.height - 1u)));
    float2 cmax = clamp(bmax, float2(0.0), float2(float(f.width - 1u), float(f.height - 1u)));
    float span = max(cmax.x - cmin.x, cmax.y - cmin.y);
    uint mip = 0u;
    if (span > 64.0) { mip = 5u; }
    else if (span > 32.0) { mip = 4u; }
    else if (span > 16.0) { mip = 3u; }
    else if (span > 8.0) { mip = 2u; }
    else if (span > 4.0) { mip = 1u; }
    uint shift = 2u + mip;
    uint2 dim = strandHiZDim(f.width, f.height, mip);
    uint2 tMin = min(uint2(cmin) >> shift, dim - 1u);
    uint2 tMax = min(uint2(cmax) >> shift, dim - 1u);
    if ((tMax.x - tMin.x) > 3u || (tMax.y - tMin.y) > 3u) {
        return false;
    }
    uint baseOff = strandHiZOffset(f.width, f.height, mip);
    float maxOpaqueZ = 0.0;
    for (uint cy = tMin.y; cy <= tMax.y; ++cy) {
        for (uint cx = tMin.x; cx <= tMax.x; ++cx) {
            maxOpaqueZ = max(maxOpaqueZ, p.opaqueHiZ.load(baseOff + cy * dim.x + cx));
        }
    }
    return segMinZ > maxOpaqueZ + 1e-4;
}

uint strandDomSliceOffset(StrandFrame f, uint viewIdx)
{
    return viewIdx * (f.domResolution * f.domResolution);
}

float strandDomViewWeight(StrandFrame f, uint viewIdx)
{
    if (viewIdx == 0u) { return f.domViewWeights.x; }
    if (viewIdx == 1u) { return f.domViewWeights.y; }
    if (viewIdx == 2u) { return f.domViewWeights.z; }
    return f.domViewWeights.w;
}

// Project a world position into light-space Deep Opacity Map coordinates (uv in [0,1], z in [-halfZ, +halfZ]).
float3 projectToDomView(float3 pWS, StrandDomView v)
{
    float3 rel = pWS - v.originSlab.xyz;
    float x = dot(rel, v.rightHalfX.xyz) / max(v.rightHalfX.w, 1e-6);
    float y = dot(rel, v.upHalfY.xyz) / max(v.upHalfY.w, 1e-6);
    float z = dot(rel, v.fwdHalfZ.xyz);
    return float3(x * 0.5 + 0.5, y * 0.5 + 0.5, z);
}

float3 projectToDom(float3 pWS, StrandFrame f)
{
    return projectToDomView(pWS, f.domViews[0]);
}

uint packStrandUCoverage(float u, float coverage)
{
    uint u16 = uint(round(saturate(u) * 65535.0));
    uint cov16 = f32tof16(saturate(coverage)) & 0xffffu;
    return u16 | (cov16 << 16u);
}

float unpackStrandU(uint packed)
{
    return float(packed & 0xffffu) * (1.0 / 65535.0);
}

float unpackStrandCoverage(uint packed)
{
    return f16tof32(packed >> 16u);
}

uint packStrandHRange(float2 hRange)
{
    uint lo = uint(int(round(clamp(hRange.x, -1.0, 1.0) * 32767.0)) + 32767);
    uint hi = uint(int(round(clamp(hRange.y, -1.0, 1.0) * 32767.0)) + 32767);
    return (lo & 0xffffu) | ((hi & 0xffffu) << 16u);
}

float2 unpackStrandHRange(uint packed)
{
    float lo = (float(packed & 0xffffu) - 32767.0) * (1.0 / 32767.0);
    float hi = (float(packed >> 16u) - 32767.0) * (1.0 / 32767.0);
    return float2(lo, hi);
}

// Analytic capsule footprint; original coordinates survive near/far clipping.
bool strandRaster(StrandSegmentHot s, StrandFrame f, float2 pixel, out StrandVisibilityRecord hit)
{
    hit = (StrandVisibilityRecord)0;
    float opacity = s.params.z * smoothstep(s.params.w, s.params.w + 0.03125, f.density);
    if (opacity <= 0) { return false; }
    float3 a = strandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
    float3 b = strandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);
    float za = dot(a - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz);
    float zb = dot(b - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz);
    float lo = 0, hi = 1, dz = zb - za;
    if (abs(dz) < 1e-12) {
        if (za < f.camera.eyeNear.w || za > f.camera.forwardFar.w) { return false; }
    } else {
        float t0 = (f.camera.eyeNear.w - za) / dz;
        float t1 = (f.camera.forwardFar.w - za) / dz;
        lo = max(0.0, min(t0, t1)); hi = min(1.0, max(t0, t1));
        if (lo > hi) { return false; }
    }
    float3 pa = strandProject(lerp(a, b, lo), f.camera, uint2(f.width, f.height));
    float3 pb = strandProject(lerp(a, b, hi), f.camera, uint2(f.width, f.height));
    float2 axis = pb.xy - pa.xy;
    float t = saturate(dot(pixel - pa.xy, axis) / max(dot(axis, axis), 1e-12));
    float perspectiveT = f.camera.rightTan.w > 0 ? (t / pb.z) / max((1 - t) / pa.z + t / pb.z, 1e-12) : t;
    float hitU = lerp(lo, hi, perspectiveT);
    hit.depth = lerp(za, zb, hitU);
    float scale = f.camera.rightTan.w > 0 ? hit.depth * f.camera.rightTan.w : -f.camera.rightTan.w;
    float radius = lerp(s.a.w, s.b.w, hitU) * float(f.height) * 0.5 / scale;
    float2 offset = pixel - lerp(pa.xy, pb.xy, t);
    float coverage = min(saturate(radius + 0.5 - length(offset)), min(2 * radius, 1.0)) * opacity;
    // Integrate the covered cross-section, rather than sampling h=+/-1 for
    // partially covered edge pixels. The same one-pixel box defines coverage.
    float center = -dot(offset, safeNormalize(float3(-axis.y, axis.x, 0), float3(1, 0, 0)).xy);
    float2 hRange = clamp((center + float2(-0.5, 0.5)) / max(radius, 1e-8), -1.0, 1.0);
    hit.uCoverage = packStrandUCoverage(hitU, coverage);
    hit.hRange = packStrandHRange(hRange);
    return coverage > 0;
}

bool strandBefore(StrandVisibilityRecord a, StrandVisibilityRecord b, StrandParameters p)
{
    if (a.depth != b.depth) { return a.depth < b.depth; }
    uint4 ia = p.segmentsHot.load(a.segment).identity, ib = p.segmentsHot.load(b.segment).identity;
    return ia.x != ib.x ? ia.x < ib.x : ia.y < ib.y;
}

void strandInsert(StrandVisibilityRecord hit, StrandParameters p, uint capacity,
    inout StrandVisibilityRecord layers[8], inout uint count, inout uint total)
{
    ++total;
    if (count >= capacity) {
        StrandVisibilityRecord worst = layers[7];
        [unroll] for (uint i = 0u; i < 8u; ++i) {
            if (i == capacity - 1u) { worst = layers[i]; }
        }
        if (!strandBefore(hit, worst, p)) { return; }
    } else {
        ++count;
    }
    StrandVisibilityRecord cur = hit;
    [unroll] for (uint i = 0u; i < 8u; ++i) {
        if (i < count) {
            if (i == count - 1u) {
                layers[i] = cur;
            } else if (strandBefore(cur, layers[i], p)) {
                StrandVisibilityRecord tmp = layers[i];
                layers[i] = cur;
                cur = tmp;
            }
        }
    }
}

float resolveStrandOpaqueViewZCam(StrandParameters p, StrandCamera c, uint2 pixel)
{
    float farZ = c.forwardFar.w;
    if (p.hasOpaqueDepth == 0u) { return farZ; }
    float rawDepth = resolveUniform(p.opaqueDepth).Load(int3(pixel, 0)).x;
    if (p.opaqueDepthMode == 0u) {
        return rawDepth;
    }
    if (rawDepth <= 0.0) { return farZ; }
    float nearZ = max(c.eyeNear.w, 0.0001);
    float clampedFar = max(farZ, nearZ + 0.0001);
    return c.rightTan.w <= 0.0
        ? (clampedFar - rawDepth * (clampedFar - nearZ))
        : (nearZ * clampedFar / max(nearZ + rawDepth * (clampedFar - nearZ), 1e-8));
}

float resolveStrandOpaqueViewZ(StrandParameters p, StrandFrame f, uint2 pixel)
{
    return resolveStrandOpaqueViewZCam(p, f.camera, pixel);
}

float3 reconstructOpaqueWorldPosition(StrandCamera c, uint2 pixel, uint2 extent, float viewZ)
{
    float2 ndc = ((float2(pixel) + 0.5) / max(float2(extent), float2(1.0))) * 2.0 - 1.0;
    if (c.rightTan.w <= 0.0) {
        float halfH = -c.rightTan.w;
        return c.eyeNear.xyz +
            c.rightTan.xyz * (ndc.x * c.upAspect.w * halfH) -
            c.upAspect.xyz * (ndc.y * halfH) +
            c.forwardFar.xyz * viewZ;
    }
    float3 rayDir = strandCameraRayDirection(c, pixel, extent);
    float cosForward = max(dot(rayDir, c.forwardFar.xyz), 1e-6);
    return c.eyeNear.xyz + rayDir * (viewZ / cosForward);
}

// Convert positive view-space Z to standard [0, 1] hardware depth (0 = near, 1 = far), matching DLSS-SR contract.
float strandStandardDepth(StrandCamera c, float viewZ)
{
    float nearZ = max(c.eyeNear.w, 0.0001);
    float farZ = max(c.forwardFar.w, nearZ + 0.0001);
    float z = clamp(viewZ, nearZ, farZ);
    if (c.rightTan.w <= 0.0) {
        return saturate((z - nearZ) / (farZ - nearZ));
    }
    return saturate((farZ / (farZ - nearZ)) * (1.0 - nearZ / z));
}

// Convert positive view-space Z to Reversed-Z [0, 1] hardware depth (1 = near, 0 = far), matching LumenScreenTrace.
float strandReversedZDepth(StrandCamera c, float viewZ)
{
    float nearZ = max(c.eyeNear.w, 0.0001);
    float farZ = max(c.forwardFar.w, nearZ + 0.0001);
    if (viewZ >= farZ) { return 0.0; }
    float z = max(viewZ, nearZ);
    if (c.rightTan.w <= 0.0) {
        return saturate((farZ - z) / (farZ - nearZ));
    }
    return saturate((nearZ * (farZ - z)) / (z * (farZ - nearZ)));
}

float resolveStrandOpaqueReversedZCam(StrandParameters p, StrandCamera c, uint2 pixel)
{
    if (p.hasOpaqueDepth == 0u) { return 0.0; }
    float rawDepth = resolveUniform(p.opaqueDepth).Load(int3(pixel, 0)).x;
    if (p.opaqueDepthMode != 0u) {
        return rawDepth;
    }
    return rawDepth < c.forwardFar.w * 0.985 ? strandReversedZDepth(c, rawDepth) : 0.0;
}

float resolveStrandOpaqueReversedZ(StrandParameters p, StrandFrame f, uint2 pixel)
{
    return resolveStrandOpaqueReversedZCam(p, f.camera, pixel);
}

// Unjittered current-to-previous UV motion vector (prevUv - currUv) for background/opaque pixels.
float2 strandBackgroundMotionUv(StrandParameters p, StrandFrame f, uint2 px, float opaqueViewZ, bool hasOpaqueGeometry)
{
    if (p.hasOpaqueMotion != 0u) {
        return resolveUniform(p.opaqueMotion).Load(int3(px, 0)).xy;
    }
    if (f.historyValid == 0u) {
        return float2(0.0, 0.0);
    }
    uint2 extent = uint2(f.width, f.height);
    float2 invExt = 1.0 / max(float2(extent), float2(1.0));
    float2 samplePx = float2(px) + 0.5 + f.jitter.xy;
    float2 ndc = (samplePx * invExt) * 2.0 - 1.0;
    float3 worldPos;
    if (hasOpaqueGeometry) {
        if (f.camera.rightTan.w <= 0.0) {
            float halfH = -f.camera.rightTan.w;
            worldPos = f.camera.eyeNear.xyz +
                f.camera.rightTan.xyz * (ndc.x * f.camera.upAspect.w * halfH) -
                f.camera.upAspect.xyz * (ndc.y * halfH) +
                f.camera.forwardFar.xyz * opaqueViewZ;
        } else {
            float3 rayDir = safeNormalize(
                f.camera.forwardFar.xyz +
                f.camera.rightTan.xyz * (ndc.x * f.camera.upAspect.w * f.camera.rightTan.w) -
                f.camera.upAspect.xyz * (ndc.y * f.camera.rightTan.w),
                f.camera.forwardFar.xyz);
            float cosFwd = max(dot(rayDir, f.camera.forwardFar.xyz), 1e-6);
            worldPos = f.camera.eyeNear.xyz + rayDir * (opaqueViewZ / cosFwd);
        }
    } else {
        if (f.camera.rightTan.w <= 0.0) {
            return float2(0.0, 0.0);
        }
        float3 rayDir = safeNormalize(
            f.camera.forwardFar.xyz +
            f.camera.rightTan.xyz * (ndc.x * f.camera.upAspect.w * f.camera.rightTan.w) -
            f.camera.upAspect.xyz * (ndc.y * f.camera.rightTan.w),
            f.camera.forwardFar.xyz);
        worldPos = f.previousCamera.eyeNear.xyz + rayDir * max(f.camera.forwardFar.w, 100.0);
    }
    float3 prevProj = strandProject(worldPos, f.previousCamera, extent);
    return (prevProj.xy - samplePx) * invExt;
}

// ============================================================================
// Pass 1: Clear per-tile binning metadata & Deep Opacity Map buffers
// ============================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void strandClearMain(uint3 tid : SV_DispatchThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint idx = tid.x;
    if (idx == 0u) {
        p.indirectArgs.store(0u, 0u);
        p.indirectArgs.store(1u, 1u);
        p.indirectArgs.store(2u, 1u);
        p.indirectArgs.store(3u, 0u);
        p.indirectArgs.store(4u, 1u);
        p.indirectArgs.store(5u, 1u);
        p.indirectArgs.store(6u, 0u);
        p.indirectArgs.store(7u, 1u);
        p.indirectArgs.store(8u, 1u);
    }
    uint tileTotal = f.tileGridX * f.tileGridY;
    uint prefixBlocks = (tileTotal + 255u) / 256u;
    uint metaWords = tileTotal * 3u + 1u + prefixBlocks;
    if (idx < metaWords) {
        p.tileMeta.store(idx, 0u);
    }
    if (f.hasDom != 0u) {
        uint domViews = max(min(f.domViewCount, kStrandMaxDomViews), 1u);
        uint domPixels = f.domResolution * f.domResolution * domViews;
        if (idx < domPixels) {
            p.domDepth.store(idx, 0xffffffffu);
            p.domOpacity.store(idx, uint4(0u));
        }
    }
}

// ============================================================================
// Pass 1b: Hardware Depth-Only multi-view rasterizer into 1024x1024 (2x2) D32Sfloat atlas
// ============================================================================
[shader("vertex")]
float4 strandOpaqueDepthVertexMain(uint vertexId : SV_VertexID) : SV_Position
{
    StrandOpaqueDepthParams p = getParameters<StrandOpaqueDepthParams>();
    uint localIdx = p.useIndices != 0u ? p.indices.load(p.firstIndex + vertexId) : vertexId;
    float4 localPos = float4(p.vertices.load(p.firstVertex + localIdx).xyz, 1.0);
    return float4(dot(localPos, p.clipRow0), dot(localPos, p.clipRow1), dot(localPos, p.clipRow2), 1.0);
}

[shader("fragment")]
void strandOpaqueDepthFragmentMain()
{
}

// ============================================================================
// Pass 1c: Build 6-level conservative Max + Min linear view-Z Hi-Z pyramid from opaqueDepth
//   [0..total): Max opaque view-Z (proves segMinZ > maxOpaqueZ -> fully occluded)
//   [total..2*total): Min opaque view-Z (proves segMaxZ <= minOpaqueZ -> fully in front, skip per-fragment depth fetch)
// ============================================================================
groupshared float gsHiZ[8][8];
groupshared float gsHiZMin[8][8];

[shader("compute")]
[numthreads(8, 8, 1)]
void strandBuildHiZ0Main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    if (p.hasOpaqueHiZ == 0u || p.hasOpaqueDepth == 0u) { return; }

    uint2 dim0 = strandHiZDim(f.width, f.height, 0u);
    uint2 dim1 = strandHiZDim(f.width, f.height, 1u);
    uint2 dim2 = strandHiZDim(f.width, f.height, 2u);
    uint2 dim3 = strandHiZDim(f.width, f.height, 3u);
    uint minBase = strandHiZOffset(f.width, f.height, 6u);

    uint lx = gtid.x;
    uint ly = gtid.y;
    uint gx = gid.x * 8u + lx;
    uint gy = gid.y * 8u + ly;

    float vMax = 0.0;
    float vMin = f.camera.forwardFar.w;
    if (gx < dim0.x && gy < dim0.y) {
        uint baseX = gx * 4u;
        uint baseY = gy * 4u;
        [unroll] for (uint dy = 0u; dy < 4u; ++dy) {
            uint py = min(baseY + dy, f.height - 1u);
            [unroll] for (uint dx = 0u; dx < 4u; ++dx) {
                uint px = min(baseX + dx, f.width - 1u);
                float oz = resolveStrandOpaqueViewZ(p, f, uint2(px, py));
                vMax = max(vMax, oz);
                vMin = min(vMin, oz);
            }
        }
        uint idx0 = gy * dim0.x + gx;
        p.opaqueHiZ.store(idx0, vMax);
        p.opaqueHiZ.store(minBase + idx0, vMin);
    }
    gsHiZ[ly][lx] = vMax;
    gsHiZMin[ly][lx] = vMin;
    GroupMemoryBarrierWithGroupSync();

    // Level 1 (8x8 pixel blocks)
    if ((lx & 1u) == 0u && (ly & 1u) == 0u) {
        float m1 = max(max(gsHiZ[ly][lx], gsHiZ[ly][lx + 1u]),
                       max(gsHiZ[ly + 1u][lx], gsHiZ[ly + 1u][lx + 1u]));
        float n1 = min(min(gsHiZMin[ly][lx], gsHiZMin[ly][lx + 1u]),
                       min(gsHiZMin[ly + 1u][lx], gsHiZMin[ly + 1u][lx + 1u]));
        gsHiZ[ly][lx] = m1;
        gsHiZMin[ly][lx] = n1;
        uint x1 = gid.x * 4u + (lx >> 1u);
        uint y1 = gid.y * 4u + (ly >> 1u);
        if (x1 < dim1.x && y1 < dim1.y) {
            uint idx1 = strandHiZOffset(f.width, f.height, 1u) + y1 * dim1.x + x1;
            p.opaqueHiZ.store(idx1, m1);
            p.opaqueHiZ.store(minBase + idx1, n1);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Level 2 (16x16 pixel blocks)
    if ((lx & 3u) == 0u && (ly & 3u) == 0u) {
        float m2 = max(max(gsHiZ[ly][lx], gsHiZ[ly][lx + 2u]),
                       max(gsHiZ[ly + 2u][lx], gsHiZ[ly + 2u][lx + 2u]));
        float n2 = min(min(gsHiZMin[ly][lx], gsHiZMin[ly][lx + 2u]),
                       min(gsHiZMin[ly + 2u][lx], gsHiZMin[ly + 2u][lx + 2u]));
        gsHiZ[ly][lx] = m2;
        gsHiZMin[ly][lx] = n2;
        uint x2 = gid.x * 2u + (lx >> 2u);
        uint y2 = gid.y * 2u + (ly >> 2u);
        if (x2 < dim2.x && y2 < dim2.y) {
            uint idx2 = strandHiZOffset(f.width, f.height, 2u) + y2 * dim2.x + x2;
            p.opaqueHiZ.store(idx2, m2);
            p.opaqueHiZ.store(minBase + idx2, n2);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Level 3 (32x32 pixel blocks)
    if (lx == 0u && ly == 0u) {
        float m3 = max(max(gsHiZ[0][0], gsHiZ[0][4]), max(gsHiZ[4][0], gsHiZ[4][4]));
        float n3 = min(min(gsHiZMin[0][0], gsHiZMin[0][4]), min(gsHiZMin[4][0], gsHiZMin[4][4]));
        if (gid.x < dim3.x && gid.y < dim3.y) {
            uint idx3 = strandHiZOffset(f.width, f.height, 3u) + gid.y * dim3.x + gid.x;
            p.opaqueHiZ.store(idx3, m3);
            p.opaqueHiZ.store(minBase + idx3, n3);
        }
    }
}

[shader("compute")]
[numthreads(8, 8, 1)]
void strandBuildHiZ1Main(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    if (p.hasOpaqueHiZ == 0u || p.hasOpaqueDepth == 0u) { return; }

    uint2 dim3 = strandHiZDim(f.width, f.height, 3u);
    uint2 dim4 = strandHiZDim(f.width, f.height, 4u);
    uint2 dim5 = strandHiZDim(f.width, f.height, 5u);
    uint minBase = strandHiZOffset(f.width, f.height, 6u);

    uint lx = gtid.x;
    uint ly = gtid.y;
    uint gx = gid.x * 8u + lx;
    uint gy = gid.y * 8u + ly;

    float vMax = 0.0;
    float vMin = f.camera.forwardFar.w;
    if (gx < dim3.x && gy < dim3.y) {
        uint idx3 = strandHiZOffset(f.width, f.height, 3u) + gy * dim3.x + gx;
        vMax = p.opaqueHiZ.load(idx3);
        vMin = p.opaqueHiZ.load(minBase + idx3);
    }
    gsHiZ[ly][lx] = vMax;
    gsHiZMin[ly][lx] = vMin;
    GroupMemoryBarrierWithGroupSync();

    // Level 4 (64x64 pixel blocks)
    if ((lx & 1u) == 0u && (ly & 1u) == 0u) {
        float m4 = max(max(gsHiZ[ly][lx], gsHiZ[ly][lx + 1u]),
                       max(gsHiZ[ly + 1u][lx], gsHiZ[ly + 1u][lx + 1u]));
        float n4 = min(min(gsHiZMin[ly][lx], gsHiZMin[ly][lx + 1u]),
                       min(gsHiZMin[ly + 1u][lx], gsHiZMin[ly + 1u][lx + 1u]));
        gsHiZ[ly][lx] = m4;
        gsHiZMin[ly][lx] = n4;
        uint x4 = gid.x * 4u + (lx >> 1u);
        uint y4 = gid.y * 4u + (ly >> 1u);
        if (x4 < dim4.x && y4 < dim4.y) {
            uint idx4 = strandHiZOffset(f.width, f.height, 4u) + y4 * dim4.x + x4;
            p.opaqueHiZ.store(idx4, m4);
            p.opaqueHiZ.store(minBase + idx4, n4);
        }
    }
    GroupMemoryBarrierWithGroupSync();

    // Level 5 (128x128 pixel blocks)
    if ((lx & 3u) == 0u && (ly & 3u) == 0u) {
        float m5 = max(max(gsHiZ[ly][lx], gsHiZ[ly][lx + 2u]),
                       max(gsHiZ[ly + 2u][lx], gsHiZ[ly + 2u][lx + 2u]));
        float n5 = min(min(gsHiZMin[ly][lx], gsHiZMin[ly][lx + 2u]),
                       min(gsHiZMin[ly + 2u][lx], gsHiZMin[ly + 2u][lx + 2u]));
        uint x5 = gid.x * 2u + (lx >> 2u);
        uint y5 = gid.y * 2u + (ly >> 2u);
        if (x5 < dim5.x && y5 < dim5.y) {
            uint idx5 = strandHiZOffset(f.width, f.height, 5u) + y5 * dim5.x + x5;
            p.opaqueHiZ.store(idx5, m5);
            p.opaqueHiZ.store(minBase + idx5, n5);
        }
    }
}

// ============================================================================
// Pass 2: Project once + Hi-Z cull + Bin count per 16x16 screen tile + DOM Pass 1
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void strandBinCountMain(uint3 tid : SV_DispatchThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint segIdx = tid.x;
    if (segIdx >= f.segmentCount) { return; }

    StrandSegmentHot s = p.segmentsHot.load(segIdx);
    StrandProjectedSegment proj = (StrandProjectedSegment)0;
    float opacity = s.params.z * smoothstep(s.params.w, s.params.w + 0.03125, f.density);
    if (opacity <= 0.0) {
        p.projectedSegments.store(segIdx, proj);
        return;
    }

    float3 a = strandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
    float3 b = strandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);
    float lodRadiusScale = max(f.lodParams.x, 1.0);
    float rA = s.a.w * lodRadiusScale;
    float rB = s.b.w * lodRadiusScale;
    proj.screenMeta.y = opacity;

    float2 pa, pb;
    float maxRadius, minViewZ;
    if (strandProjectEndpoints(a, b, rA, rB, f, pa, pb, maxRadius, minViewZ)) {
        // Shift projected endpoints by -jitter so tile binning matches jittered pixel centers (px + 0.5 + jitter).
        pa -= f.jitter.xy;
        pb -= f.jitter.xy;
        float pad = maxRadius + 0.52;
        float2 bmin = clamp(min(pa, pb) - pad, float2(0.0), float2(float(f.width - 1u), float(f.height - 1u)));
        float2 bmax = clamp(max(pa, pb) + pad, float2(0.0), float2(float(f.width - 1u), float(f.height - 1u)));
        if (!strandHiZOccluded(p, f, min(pa, pb) - (maxRadius + 1.0), max(pa, pb) + (maxRadius + 1.0), minViewZ)) {
            float segMinZ = max(minViewZ, 1e-6);
            proj.screenAB = float4(pa, pb);
            proj.screenMeta.x = maxRadius;
            proj.screenMeta.z = segMinZ;

            uint2 tMin = uint2(bmin) / kStrandTileSize;
            uint2 tMax = min(uint2(bmax) / kStrandTileSize, uint2(f.tileGridX - 1u, f.tileGridY - 1u));
            float tileHalfDiag = (float(kStrandTileSize) * 0.5 - 0.5) * 1.41421356 + pad;
            float rejectSq = tileHalfDiag * tileHalfDiag;
            uint hizL1Off = p.hasOpaqueHiZ != 0u ? strandHiZOffset(f.width, f.height, 1u) : 0u;
            uint2 hizL1Dim = p.hasOpaqueHiZ != 0u ? strandHiZDim(f.width, f.height, 1u) : uint2(1u, 1u);
            for (uint ty = tMin.y; ty <= tMax.y; ++ty) {
                for (uint tx = tMin.x; tx <= tMax.x; ++tx) {
                    if (p.hasOpaqueHiZ != 0u &&
                        segMinZ > p.opaqueHiZ.load(hizL1Off + ty * hizL1Dim.x + tx) + 1e-4) {
                        continue;
                    }
                    float2 tileCenter = (float2(tx, ty) + 0.5) * float(kStrandTileSize);
                    if (segmentDistanceSq2D(tileCenter, pa, pb) <= rejectSq) {
                        uint prev;
                        bufferAtomicAdd(p.tileMeta, ty * f.tileGridX + tx, 1u, prev);
                    }
                }
            }
        }
    }

    // Light-space Deep Opacity Map Pass 1: atomic min front hair depth
    if (f.hasDom != 0u) {
        float3 da = projectToDom(a, f);
        float3 db = projectToDom(b, f);
        float domResF = float(f.domResolution);
        float2 ga = da.xy * domResF;
        float2 gb = db.xy * domResF;
        float2 domMin = min(ga, gb);
        float2 domMax = max(ga, gb);
        if (domMax.x >= 0.0 && domMax.y >= 0.0 && domMin.x < domResF && domMin.y < domResF) {
            proj.domA = float4(ga, da.z, rA);
            proj.domB = float4(gb, db.z, rB);
            proj.screenMeta.w = 1.0;
            float segPixLen = length(gb - ga);
            uint steps = clamp(uint(ceil(segPixLen)) + 1u, 1u, 32u);
            for (uint k = 0u; k < steps; ++k) {
                float frac = steps > 1u ? float(k) / float(steps - 1u) : 0.5;
                float2 gp = lerp(ga, gb, frac);
                if (gp.x >= 0.0 && gp.y >= 0.0 && gp.x < domResF && gp.y < domResF) {
                    uint2 cell = uint2(gp);
                    float z = lerp(da.z, db.z, frac);
                    bufferAtomicMin(p.domDepth, cell.y * f.domResolution + cell.x, floatToOrderedUint(z));
                }
            }
        }
    }

    p.projectedSegments.store(segIdx, proj);
}

// ============================================================================
// Pass 2b: Multi-light DOM Atlas Pass 1 for secondary lights (views 1..domViewCount-1)
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void strandDomDepthExtraMain(uint3 tid : SV_DispatchThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint segIdx = tid.x;
    uint viewIdx = tid.y + 1u;
    uint domViews = min(f.domViewCount, kStrandMaxDomViews);
    if (f.hasDom == 0u || segIdx >= f.segmentCount || viewIdx >= domViews) { return; }

    StrandSegmentHot s = p.segmentsHot.load(segIdx);
    float opacity = s.params.z * smoothstep(s.params.w, s.params.w + 0.03125, f.density);
    if (opacity <= 0.0) { return; }

    float3 a = strandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
    float3 b = strandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);
    StrandDomView dv = f.domViews[viewIdx];
    float3 da = projectToDomView(a, dv);
    float3 db = projectToDomView(b, dv);
    float domResF = float(f.domResolution);
    float2 ga = da.xy * domResF;
    float2 gb = db.xy * domResF;
    float2 domMin = min(ga, gb);
    float2 domMax = max(ga, gb);
    if (domMax.x < 0.0 || domMax.y < 0.0 || domMin.x >= domResF || domMin.y >= domResF) { return; }

    uint sliceOff = strandDomSliceOffset(f, viewIdx);
    float segPixLen = length(gb - ga);
    uint steps = clamp(uint(ceil(segPixLen)) + 1u, 1u, 32u);
    for (uint k = 0u; k < steps; ++k) {
        float frac = steps > 1u ? float(k) / float(steps - 1u) : 0.5;
        float2 gp = lerp(ga, gb, frac);
        if (gp.x >= 0.0 && gp.y >= 0.0 && gp.x < domResF && gp.y < domResF) {
            uint2 cell = uint2(gp);
            float z = lerp(da.z, db.z, frac);
            bufferAtomicMin(p.domDepth, sliceOff + cell.y * f.domResolution + cell.x, floatToOrderedUint(z));
        }
    }
}

// ============================================================================
// Pass 3: Multi-level Parallel Block Exclusive Prefix Sum over screen tiles
// ============================================================================
groupshared uint gsWarpSums[64];
groupshared uint gsBlockTotal;

uint blockExclusiveScan256(uint lane, uint val, out uint blockTotal)
{
    uint waveSize = max(WaveGetLaneCount(), 1u);
    uint waveLane = WaveGetLaneIndex();
    uint waveIdx = lane / waveSize;
    uint waveCount = (256u + waveSize - 1u) / waveSize;

    uint waveExcl = WavePrefixSum(val);
    if (waveLane == waveSize - 1u) {
        gsWarpSums[waveIdx] = waveExcl + val;
    }
    GroupMemoryBarrierWithGroupSync();

    uint result = 0u;
    if (waveCount <= waveSize) {
        if (lane < waveSize) {
            uint ws = lane < waveCount ? gsWarpSums[lane] : 0u;
            uint wsExcl = WavePrefixSum(ws);
            if (lane < waveCount) {
                gsWarpSums[lane] = wsExcl;
            }
            if (lane == waveCount - 1u) {
                gsBlockTotal = wsExcl + ws;
            }
        }
        GroupMemoryBarrierWithGroupSync();
        result = gsWarpSums[waveIdx] + waveExcl;
    } else {
        for (uint offset = 1u; offset < 64u; offset <<= 1u) {
            uint addend = (lane < waveCount && lane >= offset) ? gsWarpSums[lane - offset] : 0u;
            GroupMemoryBarrierWithGroupSync();
            if (lane < waveCount) {
                gsWarpSums[lane] += addend;
            }
            GroupMemoryBarrierWithGroupSync();
        }
        if (lane == 0u) {
            gsBlockTotal = gsWarpSums[waveCount - 1u];
        }
        GroupMemoryBarrierWithGroupSync();
        result = (waveIdx > 0u ? gsWarpSums[waveIdx - 1u] : 0u) + waveExcl;
    }

    blockTotal = gsBlockTotal;
    GroupMemoryBarrierWithGroupSync();
    return result;
}

// Pass 3a: Parallel per-block local exclusive scan + write block totals
[shader("compute")]
[numthreads(256, 1, 1)]
void strandBinPrefixLocalMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint tileTotal = f.tileGridX * f.tileGridY;
    uint lane = gtid.x;
    uint tileIdx = gid.x * 256u + lane;
    uint val = tileIdx < tileTotal ? p.tileMeta.load(tileIdx) : 0u;

    uint blockTotal;
    uint excl = blockExclusiveScan256(lane, val, blockTotal);

    if (tileIdx < tileTotal) {
        p.tileMeta.store(tileTotal + tileIdx, excl);
    }
    if (lane == 0u) {
        p.tileMeta.store(3u * tileTotal + 1u + gid.x, blockTotal);
    }
}

// Pass 3b: Exclusive scan over per-block totals -> block base offsets & grand total
[shader("compute")]
[numthreads(256, 1, 1)]
void strandBinPrefixBlocksMain(uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint lane = gtid.x;
    uint tileTotal = f.tileGridX * f.tileGridY;
    uint numBlocks = (tileTotal + 255u) / 256u;
    uint blockSumsOffset = 3u * tileTotal + 1u;

    uint running = 0u;
    uint chunks = (numBlocks + 255u) / 256u;
    for (uint chunk = 0u; chunk < chunks; ++chunk) {
        uint blockIdx = chunk * 256u + lane;
        uint val = blockIdx < numBlocks ? p.tileMeta.load(blockSumsOffset + blockIdx) : 0u;
        uint chunkTotal;
        uint excl = blockExclusiveScan256(lane, val, chunkTotal);
        if (blockIdx < numBlocks) {
            p.tileMeta.store(blockSumsOffset + blockIdx, running + excl);
        }
        running += chunkTotal;
    }
    if (lane == 0u) {
        p.tileMeta.store(3u * tileTotal, running);
    }
}

groupshared uint gsAddSortOff[64];
groupshared uint gsAddActiveOff[64];
groupshared uint gsAddEmptyOff[64];
groupshared uint gsAddBlockBase[3];

// Pass 3c: Parallel add block base offsets -> final tileOffsets, tileCursors & spatially-coherent indirect tile lists
[shader("compute")]
[numthreads(256, 1, 1)]
void strandBinPrefixAddMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint tileTotal = f.tileGridX * f.tileGridY;
    uint lane = gtid.x;
    uint tileIdx = gid.x * 256u + lane;
    bool valid = tileIdx < tileTotal;
    uint count = 0u;
    if (valid) {
        uint blockOffset = p.tileMeta.load(3u * tileTotal + 1u + gid.x);
        uint excl = p.tileMeta.load(tileTotal + tileIdx) + blockOffset;
        p.tileMeta.store(tileTotal + tileIdx, excl);
        p.tileMeta.store(2u * tileTotal + tileIdx, excl);
        count = p.tileMeta.load(tileIdx);
    }

    uint waveSize = max(WaveGetLaneCount(), 1u);
    uint waveLane = WaveGetLaneIndex();
    uint waveIdx = lane / waveSize;
    uint waveCount = (256u + waveSize - 1u) / waveSize;

    bool needsSort = valid && count > 1u;
    bool isActiveVis = valid && count > 0u;
    bool isEmptyVis = valid && count == 0u;

    uint sortExcl = WavePrefixCountBits(needsSort);
    uint activeExcl = WavePrefixCountBits(isActiveVis);
    uint emptyExcl = WavePrefixCountBits(isEmptyVis);

    uint sortSum = WaveActiveCountBits(needsSort);
    uint activeSum = WaveActiveCountBits(isActiveVis);
    uint emptySum = WaveActiveCountBits(isEmptyVis);

    if (waveLane == 0u) {
        gsAddSortOff[waveIdx] = sortSum;
        gsAddActiveOff[waveIdx] = activeSum;
        gsAddEmptyOff[waveIdx] = emptySum;
    }
    GroupMemoryBarrierWithGroupSync();

    // Aggregate per-block totals on lane 0 -> only 1 global atomic per list per 256-tile block!
    if (lane == 0u) {
        uint sRun = 0u, aRun = 0u, eRun = 0u;
        for (uint w = 0u; w < waveCount; ++w) {
            uint sc = gsAddSortOff[w];   gsAddSortOff[w] = sRun;   sRun += sc;
            uint ac = gsAddActiveOff[w]; gsAddActiveOff[w] = aRun; aRun += ac;
            uint ec = gsAddEmptyOff[w];  gsAddEmptyOff[w] = eRun;  eRun += ec;
        }
        uint sBase = 0u, aBase = 0u, eBase = 0u;
        if (sRun > 0u) { bufferAtomicAdd(p.indirectArgs, 0u, sRun, sBase); }
        if (aRun > 0u) { bufferAtomicAdd(p.indirectArgs, 3u, aRun, aBase); }
        if (eRun > 0u) { bufferAtomicAdd(p.indirectArgs, 6u, eRun, eBase); }
        gsAddBlockBase[0] = sBase;
        gsAddBlockBase[1] = aBase;
        gsAddBlockBase[2] = eBase;
    }
    GroupMemoryBarrierWithGroupSync();

    if (needsSort) {
        p.tileList.store(gsAddBlockBase[0] + gsAddSortOff[waveIdx] + sortExcl, tileIdx);
    }
    if (isActiveVis) {
        p.tileList.store(tileTotal + gsAddBlockBase[1] + gsAddActiveOff[waveIdx] + activeExcl, tileIdx);
    }
    if (isEmptyVis) {
        p.tileList.store(2u * tileTotal + gsAddBlockBase[2] + gsAddEmptyOff[waveIdx] + emptyExcl, tileIdx);
    }
}

// ============================================================================
// Pass 4: Scatter segment indices + DOM 4-layer opacity using cached projections
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void strandBinScatterMain(uint3 tid : SV_DispatchThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint segIdx = tid.x;
    if (segIdx >= f.segmentCount) { return; }

    StrandProjectedSegment proj = p.projectedSegments.load(segIdx);
    if (proj.screenMeta.z == 0.0 && proj.screenMeta.w == 0.0) { return; }

    uint tileTotal = f.tileGridX * f.tileGridY;
    if (proj.screenMeta.z > 0.0) {
        float2 pa = proj.screenAB.xy;
        float2 pb = proj.screenAB.zw;
        float pad = proj.screenMeta.x + 0.52;
        float segMinZ = proj.screenMeta.z;
        float2 bmin = clamp(min(pa, pb) - pad, float2(0.0), float2(float(f.width - 1u), float(f.height - 1u)));
        float2 bmax = clamp(max(pa, pb) + pad, float2(0.0), float2(float(f.width - 1u), float(f.height - 1u)));
        uint2 tMin = uint2(bmin) / kStrandTileSize;
        uint2 tMax = min(uint2(bmax) / kStrandTileSize, uint2(f.tileGridX - 1u, f.tileGridY - 1u));
        float tileHalfDiag = (float(kStrandTileSize) * 0.5 - 0.5) * 1.41421356 + pad;
        float rejectSq = tileHalfDiag * tileHalfDiag;
        uint hizL1Off = p.hasOpaqueHiZ != 0u ? strandHiZOffset(f.width, f.height, 1u) : 0u;
        uint2 hizL1Dim = p.hasOpaqueHiZ != 0u ? strandHiZDim(f.width, f.height, 1u) : uint2(1u, 1u);
        for (uint ty = tMin.y; ty <= tMax.y; ++ty) {
            for (uint tx = tMin.x; tx <= tMax.x; ++tx) {
                if (p.hasOpaqueHiZ != 0u &&
                    segMinZ > p.opaqueHiZ.load(hizL1Off + ty * hizL1Dim.x + tx) + 1e-4) {
                    continue;
                }
                float2 tileCenter = (float2(tx, ty) + 0.5) * float(kStrandTileSize);
                if (segmentDistanceSq2D(tileCenter, pa, pb) <= rejectSq) {
                    uint tileIdx = ty * f.tileGridX + tx;
                    uint slot;
                    bufferAtomicAdd(p.tileMeta, 2u * tileTotal + tileIdx, 1u, slot);
                    if (slot < f.maxTileEntries) {
                        p.tileSegments.store(slot, segIdx);
                    }
                }
            }
        }
    }

    // Light-space Deep Opacity Map Pass 2 (view 0): accumulate 4-stratum hair optical density
    if (f.hasDom != 0u && proj.screenMeta.w > 0.5) {
        StrandDomView dv = f.domViews[0];
        float domResF = float(f.domResolution);
        float2 ga = proj.domA.xy;
        float2 gb = proj.domB.xy;
        float segPixLen = length(gb - ga);
        uint steps = clamp(uint(ceil(segPixLen)), 1u, 32u);
        float texelWorldSize = (2.0 * max(dv.rightHalfX.w, dv.upHalfY.w)) / max(domResF, 1.0);
        float invTexelWorld = 1.0 / max(texelWorldSize, 1e-6);
        float dzSlab = max(dv.originSlab.w, 1e-4);
        float domOpacityVal = proj.screenMeta.y * max(f.lodParams.z, 1.0);
        for (uint k = 0u; k < steps; ++k) {
            // Midpoint Riemann integration avoids endpoint double-counting and stays subdivision-invariant.
            float frac = (float(k) + 0.5) / float(steps);
            float2 gp = lerp(ga, gb, frac);
            if (gp.x >= 0.0 && gp.y >= 0.0 && gp.x < domResF && gp.y < domResF) {
                uint2 cell = uint2(gp);
                uint cellIdx = cell.y * f.domResolution + cell.x;
                uint frontBits = p.domDepth.load(cellIdx);
                if (frontBits == 0xffffffffu) { continue; }
                float zFront = orderedUintToFloat(frontBits);
                float z = lerp(proj.domA.z, proj.domB.z, frac);
                float dz = max(z - zFront, 0.0);
                float radiusWS = lerp(proj.domA.w, proj.domB.w, frac);
                float widthTex = (2.0 * radiusWS) * invTexelWorld;
                float stepLenTex = max(segPixLen, widthTex) / float(steps);
                float coverage = saturate(widthTex * min(stepLenTex, 1.5)) * domOpacityVal;
                uint fixedWeight = max(1u, uint(round(coverage * 1024.0)));
                uint layer = 3u;
                if (dz < dzSlab) { layer = 0u; }
                else if (dz < 2.0 * dzSlab) { layer = 1u; }
                else if (dz < 4.0 * dzSlab) { layer = 2u; }
                bufferAtomicAddUInt4Lane(p.domOpacity, cellIdx, layer, fixedWeight);
            }
        }
    }
}

// ============================================================================
// Pass 4b: Multi-light DOM Atlas Pass 2 for secondary lights (views 1..domViewCount-1)
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void strandDomOpacityExtraMain(uint3 tid : SV_DispatchThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint segIdx = tid.x;
    uint viewIdx = tid.y + 1u;
    uint domViews = min(f.domViewCount, kStrandMaxDomViews);
    if (f.hasDom == 0u || segIdx >= f.segmentCount || viewIdx >= domViews) { return; }

    StrandSegmentHot s = p.segmentsHot.load(segIdx);
    float opacity = s.params.z * smoothstep(s.params.w, s.params.w + 0.03125, f.density);
    if (opacity <= 0.0) { return; }

    float3 a = strandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
    float3 b = strandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);
    StrandDomView dv = f.domViews[viewIdx];
    float3 da = projectToDomView(a, dv);
    float3 db = projectToDomView(b, dv);
    float domResF = float(f.domResolution);
    float2 ga = da.xy * domResF;
    float2 gb = db.xy * domResF;
    float2 domMin = min(ga, gb);
    float2 domMax = max(ga, gb);
    if (domMax.x < 0.0 || domMax.y < 0.0 || domMin.x >= domResF || domMin.y >= domResF) { return; }

    float lodRadiusScale = max(f.lodParams.x, 1.0);
    float rA = s.a.w * lodRadiusScale;
    float rB = s.b.w * lodRadiusScale;
    float domOpacityVal = opacity * max(f.lodParams.z, 1.0);
    float texelWorldSize = (2.0 * max(dv.rightHalfX.w, dv.upHalfY.w)) / max(domResF, 1.0);
    float invTexelWorld = 1.0 / max(texelWorldSize, 1e-6);
    float dzSlab = max(dv.originSlab.w, 1e-4);
    uint sliceOff = strandDomSliceOffset(f, viewIdx);

    float segPixLen = length(gb - ga);
    uint steps = clamp(uint(ceil(segPixLen)), 1u, 32u);
    for (uint k = 0u; k < steps; ++k) {
        float frac = (float(k) + 0.5) / float(steps);
        float2 gp = lerp(ga, gb, frac);
        if (gp.x >= 0.0 && gp.y >= 0.0 && gp.x < domResF && gp.y < domResF) {
            uint2 cell = uint2(gp);
            uint cellIdx = sliceOff + cell.y * f.domResolution + cell.x;
            uint frontBits = p.domDepth.load(cellIdx);
            if (frontBits == 0xffffffffu) { continue; }
            float zFront = orderedUintToFloat(frontBits);
            float z = lerp(da.z, db.z, frac);
            float dz = max(z - zFront, 0.0);
            float radiusWS = lerp(rA, rB, frac);
            float widthTex = (2.0 * radiusWS) * invTexelWorld;
            float stepLenTex = max(segPixLen, widthTex) / float(steps);
            float coverage = saturate(widthTex * min(stepLenTex, 1.5)) * domOpacityVal;
            uint fixedWeight = max(1u, uint(round(coverage * 1024.0)));
            uint layer = 3u;
            if (dz < dzSlab) { layer = 0u; }
            else if (dz < 2.0 * dzSlab) { layer = 1u; }
            else if (dz < 4.0 * dzSlab) { layer = 2u; }
            bufferAtomicAddUInt4Lane(p.domOpacity, cellIdx, layer, fixedWeight);
        }
    }
}

// ============================================================================
// Pass 5: Indirect per-tile canonical sort of segment indices (preserves exact joint union!)
// ============================================================================
groupshared uint gsTileSegs[kStrandTileSortCap];

[shader("compute")]
[numthreads(256, 1, 1)]
void strandTileSortMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint tileTotal = f.tileGridX * f.tileGridY;
    uint tileIdx = p.tileList.load(gid.x);
    if (tileIdx >= tileTotal) { return; }

    uint count = p.tileMeta.load(tileIdx);
    uint start = p.tileMeta.load(tileTotal + tileIdx);
    if (count <= 1u || start >= f.maxTileEntries) { return; }
    uint avail = min(count, f.maxTileEntries - start);
    uint sortN = min(avail, kStrandTileSortCap);

    // Next power of two >= sortN (capped at kStrandTileSortCap = 2048)
    uint pow2 = 1u;
    while (pow2 < sortN) { pow2 <<= 1u; }

    uint lane = gtid.x;
    for (uint i = lane; i < pow2; i += 256u) {
        gsTileSegs[i] = i < sortN ? p.tileSegments.load(start + i) : 0xffffffffu;
    }
    GroupMemoryBarrierWithGroupSync();

    // Parallel pair-indexed bitonic sort in groupshared memory (100% active lanes per pair)
    uint halfN = pow2 >> 1u;
    for (uint k = 2u; k <= pow2; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            uint lowMask = j - 1u;
            for (uint pair = lane; pair < halfN; pair += 256u) {
                uint i = ((pair & ~lowMask) << 1u) | (pair & lowMask);
                uint ixj = i | j;
                uint a = gsTileSegs[i];
                uint b = gsTileSegs[ixj];
                bool ascending = (i & k) == 0u;
                if ((ascending && a > b) || (!ascending && a < b)) {
                    gsTileSegs[i] = b;
                    gsTileSegs[ixj] = a;
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    for (uint i = lane; i < sortN; i += 256u) {
        p.tileSegments.store(start + i, gsTileSegs[i]);
    }
}

// ============================================================================
// Pass 6a: Lightweight zero-shared-memory empty 8x8 tile counts clear (indirect)
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void strandVisibilityEmptyMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint tileTotal = f.tileGridX * f.tileGridY;
    uint tileIdx = p.tileList.load(2u * tileTotal + gid.x);
    uint2 tileCoord = uint2(tileIdx % f.tileGridX, tileIdx / f.tileGridX);
    uint2 px = tileCoord * kStrandTileSize + gtid.xy;
    if (px.x < f.width && px.y < f.height) {
        resolveUniform(p.counts)[px] = uint4(0u, 0u, 0u, f.historyValid);
        if (p.exportFrontPosition != 0u) {
            resolveUniform(p.frontPosition)[px] = float4(0.0, 0.0, 0.0, 0.0);
        }
        if (p.exportStrandDepth != 0u) {
            resolveUniform(p.strandDepth)[px] = 0.0;
        }
    }
}

// ============================================================================
// Pass 6b: Indirect active 8x8 tile visibility + SoA shared prefetch + register-resident K-buffer
// ============================================================================
struct SharedStrandSegCold
{
    float2 normal2D;
    float invPaZ;
    float invPbZ;
    float za;
    float dz;
    float lo;
    float dLoHi;
    float radiusA;
    float dRadius;
    float opacity;
    float maxWorldR;
    uint segIdx;
    uint strandId;
    uint segLocalId;
};

// SoA split: inner pixel loop only broadcasts 24 B (Hot0 + Hot1) before distSq early reject!
groupshared float4 gsVisHot0[64]; // xy: pa, zw: axis
groupshared float2 gsVisHot1[64]; // x: invAxisLenSq, y: rejectRadSq
groupshared SharedStrandSegCold gsVisCold[64];
groupshared uint gsVisWaveCounts[8];
groupshared uint gsVisBatchCount;
groupshared float gsVisBlockMaxOpaque[8];

[shader("compute")]
[numthreads(8, 8, 1)]
void strandVisibilityMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);

    // Indirect dispatch launches 1:1 on active 8x8 binning tiles (count > 0).
    uint tileTotal = f.tileGridX * f.tileGridY;
    uint tileIdx = p.tileList.load(tileTotal + gid.x);
    uint2 tileCoord = uint2(tileIdx % f.tileGridX, tileIdx / f.tileGridX);
    uint2 px = tileCoord * kStrandTileSize + gtid.xy;
    bool inBounds = px.x < f.width && px.y < f.height;

    uint tileCount = p.tileMeta.load(tileIdx);
    uint tileStart = p.tileMeta.load(tileTotal + tileIdx);
    uint avail = tileStart < f.maxTileEntries ? min(tileCount, f.maxTileEntries - tileStart) : 0u;
    // Only traverse canonically sorted entries so joint union never sees unsorted tail segments.
    uint iterCount = min(avail, kStrandTileSortCap);
    uint droppedInTile = tileCount - iterCount;

    float opaque = inBounds ? resolveStrandOpaqueViewZ(p, f, px) : 0.0;

    uint lane = gtid.y * 8u + gtid.x;
    uint waveSize = max(WaveGetLaneCount(), 1u);
    uint waveLane = WaveGetLaneIndex();
    uint waveIdx = lane / waveSize;
    uint waveCount = (64u + waveSize - 1u) / waveSize;

    // Compute exact 8x8 block max opaque view-Z for conservative sub-block depth culling.
    float waveMaxOpaque = WaveActiveMax(opaque);
    if (waveLane == 0u) {
        gsVisBlockMaxOpaque[waveIdx] = waveMaxOpaque;
    }
    GroupMemoryBarrierWithGroupSync();
    float blockMaxOpaque = 0.0;
    for (uint w = 0u; w < waveCount; ++w) {
        blockMaxOpaque = max(blockMaxOpaque, gsVisBlockMaxOpaque[w]);
    }

    StrandVisibilityRecord layers[8];
    [unroll] for (uint i = 0u; i < 8u; ++i) { layers[i] = (StrandVisibilityRecord)0; }
    uint count = 0u, total = 0u;
    StrandVisibilityRecord pending = (StrandVisibilityRecord)0;
    float pendingCoverage = 0.0;
    bool hasPending = false;
    uint2 lastIdentity = uint2(0xffffffffu);
    float lastDepth = 0.0;

    float2 pixelCenter = float2(px) + 0.5 + f.jitter.xy;
    float2 blockMin = float2(tileCoord * kStrandTileSize) + 0.5 + f.jitter.xy;
    float2 blockMax = blockMin + 7.0;
    float2 blockCenter = blockMin + 3.5;

    float halfHeight = float(f.height) * 0.5;
    bool isPerspective = f.camera.rightTan.w > 0.0;
    float perspRadiusScale = isPerspective ? (halfHeight / f.camera.rightTan.w) : 0.0;
    float invOrthoScale = isPerspective ? 0.0 : (halfHeight / (-f.camera.rightTan.w));

    // Cooperatively prefetch, pre-project, 8x8-cull, and order-preservingly compact 64 segments per batch.
    for (uint base = 0u; base < iterCount; base += 64u) {
        uint segPos = base + lane;
        bool keep = false;
        float4 loadedHot0 = float4(0.0);
        float2 loadedHot1 = float2(0.0);
        SharedStrandSegCold loadedCold = (SharedStrandSegCold)0;

        if (segPos < iterCount) {
            uint segIdx = p.tileSegments.load(tileStart + segPos);
            StrandSegmentHot s = p.segmentsHot.load(segIdx);
            float opacity = s.params.z * smoothstep(s.params.w, s.params.w + 0.03125, f.density);
            if (opacity > 0.0) {
                float3 a = strandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
                float3 b = strandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);
                float za = dot(a - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz);
                float zb = dot(b - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz);
                float lo = 0.0, hi = 1.0, dz = zb - za;
                bool clipOk = true;
                if (abs(dz) < 1e-12) {
                    if (za < f.camera.eyeNear.w || za > f.camera.forwardFar.w) { clipOk = false; }
                } else {
                    float t0 = (f.camera.eyeNear.w - za) / dz;
                    float t1 = (f.camera.forwardFar.w - za) / dz;
                    lo = max(0.0, min(t0, t1));
                    hi = min(1.0, max(t0, t1));
                    if (lo > hi) { clipOk = false; }
                }
                if (clipOk) {
                    float3 pa = strandProject(lerp(a, b, lo), f.camera, uint2(f.width, f.height));
                    float3 pb = strandProject(lerp(a, b, hi), f.camera, uint2(f.width, f.height));
                    float minSegZ = min(pa.z, pb.z);
                    if (minSegZ < blockMaxOpaque + 1e-5) {
                        float lodRadiusScale = max(f.lodParams.x, 1.0);
                        float lodOpacityScale = max(f.lodParams.y, 1.0);
                        float rA = s.a.w * lodRadiusScale;
                        float rB = s.b.w * lodRadiusScale;
                        float rLo = lerp(rA, rB, lo);
                        float rHi = lerp(rA, rB, hi);
                        float maxScreenR = isPerspective
                            ? max(rLo * perspRadiusScale / max(pa.z, f.camera.eyeNear.w),
                                  rHi * perspRadiusScale / max(pb.z, f.camera.eyeNear.w))
                            : (max(rLo, rHi) * invOrthoScale);
                        float pad = maxScreenR + 0.501;
                        float blockReject = 4.9497475 + pad;
                        if (max(pa.x, pb.x) + pad >= blockMin.x && min(pa.x, pb.x) - pad <= blockMax.x &&
                            max(pa.y, pb.y) + pad >= blockMin.y && min(pa.y, pb.y) - pad <= blockMax.y &&
                            segmentDistanceSq2D(blockCenter, pa.xy, pb.xy) <= blockReject * blockReject) {
                            float2 axis = pb.xy - pa.xy;
                            loadedHot0 = float4(pa.xy, axis);
                            loadedHot1 = float2(1.0 / max(dot(axis, axis), 1e-12), pad * pad);
                            loadedCold.normal2D = safeNormalize(float3(-axis.y, axis.x, 0.0), float3(1.0, 0.0, 0.0)).xy;
                            loadedCold.invPaZ = isPerspective ? (1.0 / pa.z) : 0.0;
                            loadedCold.invPbZ = isPerspective ? (1.0 / pb.z) : 0.0;
                            loadedCold.za = za;
                            loadedCold.dz = dz;
                            loadedCold.lo = lo;
                            loadedCold.dLoHi = hi - lo;
                            loadedCold.radiusA = rA;
                            loadedCold.dRadius = rB - rA;
                            loadedCold.opacity = saturate(opacity * lodOpacityScale);
                            loadedCold.maxWorldR = max(s.a.w, s.b.w);
                            loadedCold.segIdx = segIdx;
                            loadedCold.strandId = s.identity.x;
                            loadedCold.segLocalId = s.identity.y;
                            keep = true;
                        }
                    }
                }
            }
        }

        // Order-preserving wave/block stream compaction preserves exact canonical sort order for joint union.
        uint waveExcl = WavePrefixCountBits(keep);
        uint waveSum = WaveActiveCountBits(keep);
        if (waveLane == 0u) {
            gsVisWaveCounts[waveIdx] = waveSum;
        }
        GroupMemoryBarrierWithGroupSync();

        uint waveBase = 0u;
        for (uint w = 0u; w < waveIdx; ++w) {
            waveBase += gsVisWaveCounts[w];
        }
        if (lane == 0u) {
            uint totalKeep = 0u;
            for (uint w = 0u; w < waveCount; ++w) {
                totalKeep += gsVisWaveCounts[w];
            }
            gsVisBatchCount = totalKeep;
        }
        if (keep) {
            uint dst = waveBase + waveExcl;
            gsVisHot0[dst] = loadedHot0;
            gsVisHot1[dst] = loadedHot1;
            gsVisCold[dst] = loadedCold;
        }
        GroupMemoryBarrierWithGroupSync();

        uint batchCount = gsVisBatchCount;
        if (inBounds) {
            for (uint k = 0u; k < batchCount; ++k) {
                float4 h0 = gsVisHot0[k];
                float2 h1 = gsVisHot1[k];
                float2 rel = pixelCenter - h0.xy;
                float t = saturate(dot(rel, h0.zw) * h1.x);
                float2 offset = rel - h0.zw * t;
                float distSq = dot(offset, offset);
                if (distSq >= h1.y) { continue; }

                SharedStrandSegCold seg = gsVisCold[k];
                float perspectiveT = isPerspective
                    ? (t * seg.invPbZ) / max((1.0 - t) * seg.invPaZ + t * seg.invPbZ, 1e-12)
                    : t;
                float hitU = seg.lo + seg.dLoHi * perspectiveT;
                float depth = seg.za + seg.dz * hitU;
                if (depth >= opaque) { continue; }

                float radius = (seg.radiusA + seg.dRadius * hitU) *
                    (isPerspective ? (perspRadiusScale / depth) : invOrthoScale);
                float coverage = min(saturate(radius + 0.5 - sqrt(distSq)), min(2.0 * radius, 1.0)) * seg.opacity;
                if (coverage <= 0.0) { continue; }

                float center = -dot(offset, seg.normal2D);
                float2 hRange = clamp((center + float2(-0.5, 0.5)) / max(radius, 1e-8), -1.0, 1.0);

                StrandVisibilityRecord hit;
                hit.segment = seg.segIdx;
                hit.uCoverage = packStrandUCoverage(hitU, coverage);
                hit.hRange = packStrandHRange(hRange);
                hit.depth = depth;

                bool joined = hasPending && seg.strandId == lastIdentity.x && seg.segLocalId == lastIdentity.y + 1u &&
                    abs(depth - lastDepth) <= 2.0 * seg.maxWorldR;
                if (joined) {
                    if (coverage > pendingCoverage) {
                        pending = hit;
                        pendingCoverage = coverage;
                    }
                } else {
                    if (hasPending) { strandInsert(pending, p, f.capacity, layers, count, total); }
                    pending = hit;
                    pendingCoverage = coverage;
                    hasPending = true;
                }
                lastIdentity = uint2(seg.strandId, seg.segLocalId);
                lastDepth = depth;
            }
        }
        GroupMemoryBarrierWithGroupSync();
    }

    if (!inBounds) { return; }
    if (hasPending) { strandInsert(pending, p, f.capacity, layers, count, total); }

    // Unrolled constant-index store keeps layers[8] in registers (zero local-memory spill).
    // Layer-major SoA indexing ensures 100% coalesced 128-bit warp writes and reads.
    uint pixelTotal = f.width * f.height;
    uint pixelIdx = px.y * f.width + px.x;
    [unroll] for (uint i = 0u; i < 8u; ++i) {
        if (i < count) {
            p.records.store(i * pixelTotal + pixelIdx, layers[i]);
        }
    }
    uint layerOverflow = total > count ? total - count : 0u;
    resolveUniform(p.counts)[px] = uint4(count, layerOverflow + droppedInTile, total, f.historyValid);
    if (p.exportFrontPosition != 0u) {
        float4 frontPos = float4(0.0, 0.0, 0.0, 0.0);
        if (count > 0u) {
            StrandVisibilityRecord r0 = layers[0];
            StrandSegmentHot s0 = p.segmentsHot.load(r0.segment);
            float u0 = unpackStrandU(r0.uCoverage);
            float3 a0 = strandPosition(s0.a.xyz, s0.params.x, f.phase, f.amplitude);
            float3 b0 = strandPosition(s0.b.xyz, s0.params.y, f.phase, f.amplitude);
            frontPos = float4(lerp(a0, b0, u0), 1.0);
        }
        resolveUniform(p.frontPosition)[px] = frontPos;
    }
    if (p.exportStrandDepth != 0u) {
        float strandDevZ = 0.0;
        if (count > 0u) {
            float trans = 1.0;
            float chosenDepth = layers[0].depth;
            bool foundDominant = false;
            [unroll] for (uint i = 0u; i < 8u; ++i) {
                if (i < count) {
                    float cov = unpackStrandCoverage(layers[i].uCoverage);
                    float prevAlpha = 1.0 - trans;
                    trans *= (1.0 - cov);
                    float newAlpha = 1.0 - trans;
                    if (!foundDominant && prevAlpha < 0.25 && newAlpha >= 0.25) {
                        chosenDepth = layers[i].depth;
                        foundDominant = true;
                    }
                }
            }
            float hairAlpha = saturate(1.0 - trans);
            if (hairAlpha >= p.lumenGiParams.z) {
                strandDevZ = strandReversedZDepth(f.camera, chosenDepth);
            }
        }
        resolveUniform(p.strandDepth)[px] = strandDevZ;
    }
}

// ============================================================================
// Pass 6.5: Resolve DOM depth/opacity buffers -> hardware-filterable Texture2DArray
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void strandDomResolveMain(uint3 tid : SV_DispatchThreadID)
{
    StrandDomResolveParams rp = getParameters<StrandDomResolveParams>();
    StrandFrame f = rp.frame.load(0);
    uint domRes = f.domResolution;
    if (tid.x >= domRes || tid.y >= domRes || tid.z >= rp.domViewCount) { return; }
    uint idx = tid.z * (domRes * domRes) + tid.y * domRes + tid.x;
    uint frontBits = rp.domDepth.load(idx);
    if (frontBits == 0xffffffffu) {
        resolveUniform(rp.outDomDepthTex)[tid] = 1e6;
        resolveUniform(rp.outDomOpacityTex)[tid] = float4(0.0);
        return;
    }
    resolveUniform(rp.outDomDepthTex)[tid] = orderedUintToFloat(frontBits);
    float4 layers = float4(rp.domOpacity.load(idx)) * (1.0 / 1024.0);
    resolveUniform(rp.outDomOpacityTex)[tid] = min(layers, float4(65000.0));
}

// ============================================================================
// Shadow evaluation: O(1) Multi-Light Deep Opacity Map Atlas + analytic fallback
// ============================================================================
groupshared StrandDomView gsDomViews[kStrandMaxDomViews];

float evalDomStrataOpticalDepth(float4 layers, float relZ, float selfFade)
{
    // Branchless piece-wise linear cumulative optical depth across the 4 DOM strata:
    // [0, 1], [1, 2], [2, 4], [4, 8] in dzSlab units (exact match, zero warp divergence).
    float tau = layers.x * saturate(relZ)
              + layers.y * saturate(relZ - 1.0)
              + layers.z * saturate((relZ - 2.0) * 0.5)
              + layers.w * saturate((relZ - 4.0) * 0.25);
    return tau * selfFade;
}

float sampleDomOpticalDepthCellDirect(
    StrandParameters p, uint domRes, float invDzSlab, uint viewIdx, int2 cell, float z)
{
    int res = int(domRes);
    if (cell.x < 0 || cell.y < 0 || cell.x >= res || cell.y >= res) { return 0.0; }
    if (p.hasDomTex != 0u) {
        float zFront = resolveUniform(p.domDepthTex).Load(int4(cell, int(viewIdx), 0));
        if (zFront > 1e5) { return 0.0; }
        float relZ = (z - zFront) * invDzSlab;
        float selfFade = smoothstep(0.04, 0.16, relZ);
        if (selfFade <= 0.0) { return 0.0; }
        float4 layers = resolveUniform(p.domOpacityTex).Load(int4(cell, int(viewIdx), 0));
        return evalDomStrataOpticalDepth(layers, relZ, selfFade);
    }
    uint idx = viewIdx * (domRes * domRes) + uint(cell.y * res + cell.x);
    uint frontBits = p.domDepth.load(idx);
    if (frontBits == 0xffffffffu) { return 0.0; }
    float zFront = orderedUintToFloat(frontBits);
    float relZ = (z - zFront) * invDzSlab;
    // Smooth C1 self-shadow ramp prevents frontmost strands from popping near zFront
    float selfFade = smoothstep(0.04, 0.16, relZ);
    if (selfFade <= 0.0) { return 0.0; }

    float4 layers = float4(p.domOpacity.load(idx)) * (1.0 / 1024.0);
    return evalDomStrataOpticalDepth(layers, relZ, selfFade);
}

float sampleDomOpticalDepthAtDirect(
    StrandParameters p, uint domRes, float dzSlab, uint viewIdx, float3 domCoord)
{
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return 0.0; }
    float invDzSlab = 1.0 / dzSlab;
    int res = int(domRes);
    float2 gf = domCoord.xy * float(domRes) - 0.5;
    int2 c0 = int2(floor(gf));
    float2 w = frac(gf);
    if (p.hasDomTex != 0u && c0.x >= 0 && c0.y >= 0 && c0.x + 1 < res && c0.y + 1 < res) {
        float invDomRes = 1.0 / float(domRes);
        Texture2DArray<float> depthTex = resolveUniform(p.domDepthTex);
        Texture2DArray<float4> opacTex = resolveUniform(p.domOpacityTex);
        SamplerState linSamp = resolveUniform(p.domLinearSampler);
        float2 gatherUv = (float2(c0) + 1.0) * invDomRes;
        float4 zFront4 = depthTex.GatherRed(linSamp, float3(gatherUv, float(viewIdx)));
        float zMin = min(min(zFront4.x, zFront4.y), min(zFront4.z, zFront4.w));
        float zMax = max(max(zFront4.x, zFront4.y), max(zFront4.z, zFront4.w));
        if (zMin > 1e5 || (domCoord.z - zMin) * invDzSlab <= 0.04) { return 0.0; }
        // Fast hardware-filtered interior path (>90% of fur): 1 GatherRed + 1 bilinear SampleLevel on RGBA16F.
        if (zMax < 1e5 && (zMax - zMin) < dzSlab) {
            float zFront = lerp(lerp(zFront4.w, zFront4.z, w.x), lerp(zFront4.x, zFront4.y, w.x), w.y);
            float relZ = (domCoord.z - zFront) * invDzSlab;
            float selfFade = smoothstep(0.04, 0.16, relZ);
            if (selfFade <= 0.0) { return 0.0; }
            float4 layers = opacTex.SampleLevel(linSamp, float3(domCoord.xy, float(viewIdx)), 0.0);
            return evalDomStrataOpticalDepth(layers, relZ, selfFade);
        }
        // Silhouette / depth-discontinuity fallback: load only populated shadowed corners from RGBA16F.
        float4 relZ4 = (float4(domCoord.z) - zFront4) * invDzSlab;
        float4 fade4 = select(zFront4 < 1e5, smoothstep(0.04, 0.16, relZ4), float4(0.0));
        float t00 = fade4.w > 0.0 ? evalDomStrataOpticalDepth(opacTex.Load(int4(c0 + int2(0, 0), int(viewIdx), 0)), relZ4.w, fade4.w) : 0.0;
        float t10 = fade4.z > 0.0 ? evalDomStrataOpticalDepth(opacTex.Load(int4(c0 + int2(1, 0), int(viewIdx), 0)), relZ4.z, fade4.z) : 0.0;
        float t01 = fade4.x > 0.0 ? evalDomStrataOpticalDepth(opacTex.Load(int4(c0 + int2(0, 1), int(viewIdx), 0)), relZ4.x, fade4.x) : 0.0;
        float t11 = fade4.y > 0.0 ? evalDomStrataOpticalDepth(opacTex.Load(int4(c0 + int2(1, 1), int(viewIdx), 0)), relZ4.y, fade4.y) : 0.0;
        return lerp(lerp(t00, t10, w.x), lerp(t01, t11, w.x), w.y);
    }
    float t00 = sampleDomOpticalDepthCellDirect(p, domRes, invDzSlab, viewIdx, c0 + int2(0, 0), domCoord.z);
    float t10 = sampleDomOpticalDepthCellDirect(p, domRes, invDzSlab, viewIdx, c0 + int2(1, 0), domCoord.z);
    float t01 = sampleDomOpticalDepthCellDirect(p, domRes, invDzSlab, viewIdx, c0 + int2(0, 1), domCoord.z);
    float t11 = sampleDomOpticalDepthCellDirect(p, domRes, invDzSlab, viewIdx, c0 + int2(1, 1), domCoord.z);
    return lerp(lerp(t00, t10, w.x), lerp(t01, t11, w.x), w.y);
}

float sampleDomOpticalDepthNearestDirect(
    StrandParameters p, uint domRes, float dzSlab, uint viewIdx, float3 domCoord)
{
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return 0.0; }
    int2 c = int2(floor(domCoord.xy * float(domRes)));
    return sampleDomOpticalDepthCellDirect(p, domRes, 1.0 / dzSlab, viewIdx, c, domCoord.z);
}

#if METALLIC_HAIR_NEURAL_ENABLED
// Zero-extra-bandwidth dual-depth DOM reconstruction for Neural Hair MS:
// computes both cumulative tauLight = tau(z) and local near-field tauNear = tau(z) - tau(z - dNear)
// from a single DOM cell fetch.
void sampleDomTauLightAndNearCellDirect(
    StrandParameters p, uint domRes, float invDzSlab, uint sliceOff, int2 cell,
    float z, float dNear, out float outTauLight, out float outTauNear)
{
    outTauLight = 0.0;
    outTauNear = 0.0;
    int res = int(domRes);
    if (cell.x < 0 || cell.y < 0 || cell.x >= res || cell.y >= res) { return; }
    uint idx = sliceOff + uint(cell.y * res + cell.x);
    uint frontBits = p.domDepth.load(idx);
    if (frontBits == 0xffffffffu) { return; }
    float zFront = orderedUintToFloat(frontBits);
    float relZ = (z - zFront) * invDzSlab;
    float selfFade = smoothstep(0.04, 0.16, relZ);
    if (selfFade <= 0.0) { return; }

    float4 layers = float4(p.domOpacity.load(idx)) * (1.0 / 1024.0);
    float tauL = (layers.x * saturate(relZ)
                + layers.y * saturate(relZ - 1.0)
                + layers.z * saturate((relZ - 2.0) * 0.5)
                + layers.w * saturate((relZ - 4.0) * 0.25)) * selfFade;
    float relZPrev = max((z - dNear - zFront) * invDzSlab, 0.0);
    float prevFade = smoothstep(0.04, 0.16, relZPrev);
    float tauPrev = (layers.x * saturate(relZPrev)
                   + layers.y * saturate(relZPrev - 1.0)
                   + layers.z * saturate((relZPrev - 2.0) * 0.5)
                   + layers.w * saturate((relZPrev - 4.0) * 0.25)) * prevFade;
    outTauLight = tauL;
    outTauNear = max(tauL - tauPrev, 0.0);
}

void sampleDomTauLightAndNearAtDirect(
    StrandParameters p, uint domRes, float dzSlab, uint viewIdx, float3 domCoord, float dNear,
    out float outTauLight, out float outTauNear)
{
    outTauLight = 0.0;
    outTauNear = 0.0;
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return; }
    float invDzSlab = 1.0 / dzSlab;
    uint sliceOff = viewIdx * (domRes * domRes);
    float2 gf = domCoord.xy * float(domRes) - 0.5;
    int2 c0 = int2(floor(gf));
    float2 w = frac(gf);
    float l00, n00, l10, n10, l01, n01, l11, n11;
    sampleDomTauLightAndNearCellDirect(p, domRes, invDzSlab, sliceOff, c0 + int2(0, 0), domCoord.z, dNear, l00, n00);
    sampleDomTauLightAndNearCellDirect(p, domRes, invDzSlab, sliceOff, c0 + int2(1, 0), domCoord.z, dNear, l10, n10);
    sampleDomTauLightAndNearCellDirect(p, domRes, invDzSlab, sliceOff, c0 + int2(0, 1), domCoord.z, dNear, l01, n01);
    sampleDomTauLightAndNearCellDirect(p, domRes, invDzSlab, sliceOff, c0 + int2(1, 1), domCoord.z, dNear, l11, n11);
    outTauLight = lerp(lerp(l00, l10, w.x), lerp(l01, l11, w.x), w.y);
    outTauNear = lerp(lerp(n00, n10, w.x), lerp(n01, n11, w.x), w.y);
}

void sampleDomTauLightAndNearNearestDirect(
    StrandParameters p, uint domRes, float dzSlab, uint viewIdx, float3 domCoord, float dNear,
    out float outTauLight, out float outTauNear)
{
    outTauLight = 0.0;
    outTauNear = 0.0;
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return; }
    uint sliceOff = viewIdx * (domRes * domRes);
    int2 c = int2(floor(domCoord.xy * float(domRes)));
    sampleDomTauLightAndNearCellDirect(p, domRes, 1.0 / dzSlab, sliceOff, c, domCoord.z, dNear, outTauLight, outTauNear);
}

void sampleStrandOpticalContextLut(
    StrandParameters p, StrandFrame f, float3 worldPos,
    out float tauUp, out float tauDown, out float tauAvg, out float macroSkyVis)
{
    tauUp = 0.0;
    tauDown = 0.0;
    tauAvg = 0.0;
    macroSkyVis = 1.0;
    if (p.hasOpticalContext == 0u || f.optBoundsInvExtentFlag.w <= 0.5) { return; }
    float3 uvw = (worldPos - f.optBoundsMinCharD.xyz) * f.optBoundsInvExtentFlag.xyz;
    if (any(uvw < float3(0.0)) || any(uvw > float3(1.0))) { return; }
    float4 ctx = resolveUniform(p.opticalContextLut).SampleLevel(resolveUniform(p.opticalContextSampler), uvw, 0.0);
    float densityScale = max(p.neuralParams.z, 0.05);
    tauUp = min(max(ctx.x, 0.0) * densityScale, 12.0);
    tauDown = min(max(ctx.y, 0.0) * densityScale, 12.0);
    tauAvg = min(max(ctx.z, 0.0) * densityScale, 12.0);
    macroSkyVis = saturate(ctx.w);
}

// Unified environment dome radiance quadruplet (E_upper, E_lower, E_spec, E_back) across Metallic's 3 indirect backends
// (Lumen RadianceCache L2, Lumen TranslucencyVolume L1, HDRI IBL) plus fallback hemisphere fill.
void evaluateStrandNeuralEnvironmentTriplet(
    StrandParameters p,
    StrandFrame f,
    uint2 px,
    inout StrandRcPixelCache rcCache,
    float3 posWS,
    float3 tangentWS,
    float3 normalWS,
    float3 wo,
    float cuticleAngleDeg,
    DualScatterLayerPrecomp dualPre,
    float2 envRotSC,
    bool frontLayerDetail,
    bool highQualityMips,
    bool useV4CylSpec,
    out float3 eUpper,
    out float3 eLower,
    out float3 eSpec,
    out float3 eBack)
{
    eUpper = float3(0.0);
    eLower = float3(0.0);
    eSpec = float3(0.0);
    eBack = float3(0.0);

    float3 nFake = dualPre.woPerp;
    float sinA, sin2A, sin3A;
    computeStrandCuticleSines(cuticleAngleDeg, sinA, sin2A, sin3A);
    float3 nR = safeNormalize(nFake - tangentWS * sin2A, nFake);
    float3 dirR = safeNormalize(reflect(-wo, nR), nFake);
    float specRough = useV4CylSpec
        ? clamp(sqrt(dualPre.betaM * dualPre.betaM + 0.16), 0.40, 0.92)
        : dualPre.betaM;
    float backRough = clamp(0.65 * dualPre.betaM + 0.15, 0.15, 0.85);

    bool handled = false;
    if (kStrandSpecHasLumenRc && p.hasLumenRc != 0u && p.lumenGiParams.y > 0.0) {
        float3 deltaPos = posWS - rcCache.cachedPos;
        if (!rcCache.initialized ||
            dot(deltaPos, deltaPos) > (0.5 * rcCache.cellSize) * (0.5 * rcCache.cellSize)) {
            Metallic.Lumen.LumenRadianceCacheInputs rcInputs;
            rcInputs.indirection = resolveUniform(p.lumenRcIndirection);
            rcInputs.clipmaps = resolveUniform(p.lumenRcClipmaps);
            rcInputs.radiance = resolveUniform(p.lumenRcRadiance);
            rcInputs.sampler = resolveUniform(p.lumenGiSampler);
            float3 nEnv = safeNormalize(lerp(nFake, normalWS, 0.35), nFake);
            populateStrandRcPixelCache(
                p, rcInputs, posWS, tangentWS, nFake, nEnv, wo,
                dualPre.sinThetaO, max(dualPre.betaM, 0.08), cuticleAngleDeg, rcCache);
        }
        float rcCov = rcCache.rcCoverage;
        if (rcCov > 0.0) {
            float azimuthBlendR = clamp(dualPre.betaN * 0.85, 0.25, 0.70);
            float3 rcSpec = lerp(rcCache.envR, rcCache.cylSpecRad, azimuthBlendR);
            float3 rcUpper = rcCache.cylUpperRad;
            float3 rcLower = rcCache.cylLowerRad;
            float3 rcBack = rcCache.cylBackRad;
            if (rcCov >= 0.999) {
                eUpper = rcUpper;
                eLower = rcLower;
                eSpec = rcSpec;
                eBack = rcBack;
                handled = true;
            } else {
                float3 fbUpper = float3(0.0), fbLower = float3(0.0), fbSpec = float3(0.0), fbBack = float3(0.0);
                if (kStrandSpecHasLumenGi && p.hasLumenGi != 0u) {
                    float2 screenUV = (float2(px) + 0.5) / max(float2(f.width, f.height), float2(1.0));
                    float viewDepthM = max(dot(posWS - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz), 0.0);
                    float viewDepthCm = max(viewDepthM * 100.0, 0.0);
                    float slice = log2(max(viewDepthCm * p.lumenGiGridZ.x + p.lumenGiGridZ.y, 1.0)) * p.lumenGiGridZ.z;
                    float maxSlice = max(p.lumenGiGridZ.w - 0.5, 0.0);
                    float3 volumeUV = float3(saturate(screenUV), clamp(slice, 0.0, maxSlice) / max(p.lumenGiParams.x, 1.0));
                    SamplerState giSampler = resolveUniform(p.lumenGiSampler);
                    float3 amb = max(resolveUniform(p.lumenGiAmbient).SampleLevel(giSampler, volumeUV, 0.0).rgb, float3(0.0));
                    float3 dirSh = resolveUniform(p.lumenGiDirectional).SampleLevel(giSampler, volumeUV, 0.0).rgb;
                    Metallic.Lumen.LumenTranslucencyVolumeSH sh = Metallic.Lumen::decodeLumenTranslucencyVolumeSH(amb, dirSh);
                    float giI = p.lumenGiParams.y;
                    fbUpper = evaluateStrandLumenSh1Irradiance(sh.red, sh.green, sh.blue, float3(0.0, 1.0, 0.0)) * (giI / kStrandPi);
                    fbLower = evaluateStrandLumenSh1Irradiance(sh.red, sh.green, sh.blue, float3(0.0, -1.0, 0.0)) * (giI / kStrandPi);
                    fbSpec = evaluateStrandLumenSh1Radiance(sh.red, sh.green, sh.blue, dirR) * giI;
                    fbBack = evaluateStrandLumenSh1Radiance(sh.red, sh.green, sh.blue, -wo) * giI;
                } else if (!kStrandSpecHasLumenGi && p.hasEnvIBL != 0u && p.envParams.x > 0.0) {
                    fbUpper = evaluateStrandEnvIrradianceSHShared(p, float3(0.0, 1.0, 0.0), envRotSC) * (1.0 / kStrandPi);
                    fbLower = evaluateStrandEnvIrradianceSHShared(p, float3(0.0, -1.0, 0.0), envRotSC) * (1.0 / kStrandPi);
                    fbSpec = frontLayerDetail
                        ? sampleStrandEnvSpecularSC(p, dirR, specRough, envRotSC, highQualityMips)
                        : sampleStrandEnvPrefilteredNearest(p, dirR, specRough, envRotSC);
                    fbBack = useV4CylSpec
                        ? sampleStrandEnvSpecularSC(p, -wo, backRough, envRotSC, false)
                        : 0.5 * (fbUpper + fbLower);
                }
                eUpper = lerp(fbUpper, rcUpper, rcCov);
                eLower = lerp(fbLower, rcLower, rcCov);
                eSpec = lerp(fbSpec, rcSpec, rcCov);
                eBack = lerp(fbBack, rcBack, rcCov);
                handled = true;
            }
        }
    }
    if (!handled) {
        if (kStrandSpecHasLumenGi && p.hasLumenGi != 0u && p.lumenGiParams.y > 0.0) {
            float2 screenUV = (float2(px) + 0.5) / max(float2(f.width, f.height), float2(1.0));
            float viewDepthM = max(dot(posWS - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz), 0.0);
            float viewDepthCm = max(viewDepthM * 100.0, 0.0);
            float slice = log2(max(viewDepthCm * p.lumenGiGridZ.x + p.lumenGiGridZ.y, 1.0)) * p.lumenGiGridZ.z;
            float maxSlice = max(p.lumenGiGridZ.w - 0.5, 0.0);
            float3 volumeUV = float3(saturate(screenUV), clamp(slice, 0.0, maxSlice) / max(p.lumenGiParams.x, 1.0));
            SamplerState giSampler = resolveUniform(p.lumenGiSampler);
            float3 amb = max(resolveUniform(p.lumenGiAmbient).SampleLevel(giSampler, volumeUV, 0.0).rgb, float3(0.0));
            float3 dirSh = resolveUniform(p.lumenGiDirectional).SampleLevel(giSampler, volumeUV, 0.0).rgb;
            Metallic.Lumen.LumenTranslucencyVolumeSH sh = Metallic.Lumen::decodeLumenTranslucencyVolumeSH(amb, dirSh);
            float giI = p.lumenGiParams.y;
            eUpper = evaluateStrandLumenSh1Irradiance(sh.red, sh.green, sh.blue, float3(0.0, 1.0, 0.0)) * (giI / kStrandPi);
            eLower = evaluateStrandLumenSh1Irradiance(sh.red, sh.green, sh.blue, float3(0.0, -1.0, 0.0)) * (giI / kStrandPi);
            eSpec = evaluateStrandLumenSh1Radiance(sh.red, sh.green, sh.blue, dirR) * giI;
            eBack = evaluateStrandLumenSh1Radiance(sh.red, sh.green, sh.blue, -wo) * giI;
        } else if (!kStrandSpecHasLumenGi && p.hasEnvIBL != 0u && p.envParams.x > 0.0) {
            eUpper = evaluateStrandEnvIrradianceSHShared(p, float3(0.0, 1.0, 0.0), envRotSC) * (1.0 / kStrandPi);
            eLower = evaluateStrandEnvIrradianceSHShared(p, float3(0.0, -1.0, 0.0), envRotSC) * (1.0 / kStrandPi);
            eSpec = frontLayerDetail
                ? sampleStrandEnvSpecularSC(p, dirR, specRough, envRotSC, highQualityMips)
                : sampleStrandEnvPrefilteredNearest(p, dirR, specRough, envRotSC);
            eBack = useV4CylSpec
                ? sampleStrandEnvSpecularSC(p, -wo, backRough, envRotSC, false)
                : 0.5 * (eUpper + eLower);
        } else if (any(p.ambientTop.rgb > float3(0.0)) || any(p.ambientBottom.rgb > float3(0.0))) {
            float ambScale = max(p.ambientTop.w, 0.25);
            eUpper = p.ambientTop.rgb * ambScale;
            eLower = p.ambientBottom.rgb * ambScale;
            eSpec = eUpper;
            eBack = lerp(eLower, eUpper, saturate((-wo).y * 0.5 + 0.5));
        }
    }
}
#endif

float sampleDomVisibilityCellDirect(
    StrandParameters p, uint domRes, float invDzSlab, uint viewIdx, int2 cell, float z, float opticalScale)
{
    float tau = sampleDomOpticalDepthCellDirect(p, domRes, invDzSlab, viewIdx, cell, z);
    return (tau > 0.0) ? exp(-tau * opticalScale) : 1.0;
}

// Smooth visibility-domain PCF query of a 4-layer Hair DOM view for Hair -> Opaque Head cast shadows
// (4x4 uniform cubic B-spline for the primary light; 2x2 bilinear for secondary views).
float sampleDomVisibilitySoftDirect(
    StrandParameters p, uint domRes, StrandDomView dv, uint viewIdx,
    float3 positionWS, float opticalScale, bool soft4x4)
{
    float3 domCoord = projectToDomView(positionWS, dv);
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return 1.0; }
    float invDzSlab = 1.0 / max(dv.originSlab.w, 1e-4);
    float2 gf = domCoord.xy * float(domRes) - 0.5;
    int2 c0 = int2(floor(gf));
    float2 f = frac(gf);
    if (soft4x4) {
        float2 omf = 1.0 - f;
        float2 f2 = f * f;
        float2 f3 = f2 * f;
        float4 wx = float4(
            omf.x * omf.x * omf.x,
            3.0 * f3.x - 6.0 * f2.x + 4.0,
            -3.0 * f3.x + 3.0 * f2.x + 3.0 * f.x + 1.0,
            f3.x) * (1.0 / 6.0);
        float4 wy = float4(
            omf.y * omf.y * omf.y,
            3.0 * f3.y - 6.0 * f2.y + 4.0,
            -3.0 * f3.y + 3.0 * f2.y + 3.0 * f.y + 1.0,
            f3.y) * (1.0 / 6.0);
        float vis = 0.0;
        [unroll] for (int dy = -1; dy <= 2; ++dy) {
            float rowVis = 0.0;
            [unroll] for (int dx = -1; dx <= 2; ++dx) {
                rowVis += wx[dx + 1] * sampleDomVisibilityCellDirect(
                    p, domRes, invDzSlab, viewIdx, c0 + int2(dx, dy), domCoord.z, opticalScale);
            }
            vis += wy[dy + 1] * rowVis;
        }
        return saturate(vis);
    }
    float v00 = sampleDomVisibilityCellDirect(p, domRes, invDzSlab, viewIdx, c0 + int2(0, 0), domCoord.z, opticalScale);
    float v10 = sampleDomVisibilityCellDirect(p, domRes, invDzSlab, viewIdx, c0 + int2(1, 0), domCoord.z, opticalScale);
    float v01 = sampleDomVisibilityCellDirect(p, domRes, invDzSlab, viewIdx, c0 + int2(0, 1), domCoord.z, opticalScale);
    float v11 = sampleDomVisibilityCellDirect(p, domRes, invDzSlab, viewIdx, c0 + int2(1, 1), domCoord.z, opticalScale);
    return lerp(lerp(v00, v10, f.x), lerp(v01, v11, f.x), f.y);
}

// Reconstruct smooth camera-facing world normal of the opaque surface from neighbor depths (zero shadow-map acne).
float3 reconstructOpaqueSurfaceNormalWS(StrandParameters p, StrandFrame f, uint2 px, float opaqueViewZ, float3 opaquePosWS)
{
    uint2 extent = uint2(f.width, f.height);
    uint2 pxR = uint2(min(px.x + 1u, f.width - 1u), px.y);
    uint2 pxL = uint2(px.x > 0u ? (px.x - 1u) : px.x, px.y);
    float zR = resolveStrandOpaqueViewZ(p, f, pxR);
    float zL = resolveStrandOpaqueViewZ(p, f, pxL);
    float3 dX;
    if (abs(zR - opaqueViewZ) <= abs(zL - opaqueViewZ) && pxR.x != px.x) {
        dX = reconstructOpaqueWorldPosition(f.camera, pxR, extent, zR) - opaquePosWS;
    } else if (pxL.x != px.x) {
        dX = opaquePosWS - reconstructOpaqueWorldPosition(f.camera, pxL, extent, zL);
    } else {
        dX = f.camera.rightTan.xyz;
    }

    uint2 pxD = uint2(px.x, min(px.y + 1u, f.height - 1u));
    uint2 pxU = uint2(px.x, px.y > 0u ? (px.y - 1u) : px.y);
    float zD = resolveStrandOpaqueViewZ(p, f, pxD);
    float zU = resolveStrandOpaqueViewZ(p, f, pxU);
    float3 dY;
    if (abs(zD - opaqueViewZ) <= abs(zU - opaqueViewZ) && pxD.y != px.y) {
        dY = reconstructOpaqueWorldPosition(f.camera, pxD, extent, zD) - opaquePosWS;
    } else if (pxU.y != px.y) {
        dY = opaquePosWS - reconstructOpaqueWorldPosition(f.camera, pxU, extent, zU);
    } else {
        dY = -f.camera.upAspect.xyz;
    }

    float3 n = safeNormalize(cross(dX, dY), -f.camera.forwardFar.xyz);
    float3 toCam = safeNormalize(f.camera.eyeNear.xyz - opaquePosWS, -f.camera.forwardFar.xyz);
    return dot(n, toCam) < 0.0 ? -n : n;
}

// Hair -> opaque cast shadow across the active DOM atlas views.
float sampleHairOnOpaqueMultiDomTransShared(
    StrandParameters p, StrandFrame f, uint2 px, float opaqueViewZ, float3 opaquePosWS, float shadowDensity)
{
    uint domViews = max(min(f.domViewCount, kStrandMaxDomViews), 1u);
    uint domRes = f.domResolution;
    float3 surfNormalWS = reconstructOpaqueSurfaceNormalWS(p, f, px, opaqueViewZ, opaquePosWS);
    float shadowOcclusion = 0.0;
    for (uint v = 0u; v < domViews; ++v) {
        float lightWeight = f.domViewWeights[v];
        if (lightWeight <= 1e-4) { continue; }
        StrandDomView dv = gsDomViews[v];
        float3 lDir = safeNormalize(-dv.fwdHalfZ.xyz, float3(0, 0, 1));
        float hairCastNudge = max(0.004, dv.originSlab.w * 0.12);

        float shadowWeight = strandOpaqueShadowWeight(lightWeight, dot(surfNormalWS, lDir));
        if (shadowWeight <= 1e-4) { continue; }

        float hairVis = sampleDomVisibilitySoftDirect(
            p, domRes, dv, v, opaquePosWS - lDir * hairCastNudge, shadowDensity * 0.72, v == 0u);
        shadowOcclusion += shadowWeight * (1.0 - hairVis);
    }
    return saturate(1.0 - shadowOcclusion);
}

float strandOpaqueDomZSpan(float halfZ)
{
    return max(halfZ * kStrandOpaqueDomZSpanScale, kStrandOpaqueDomZSpanMin);
}

int2 strandOpaqueDomTileOrigin(uint domRes, uint viewIdx)
{
    return int2(int((viewIdx & 1u) * domRes), int((viewIdx >> 1u) * domRes));
}

// 9-tap 3x3 PCF shadow visibility from primary hardware D32Sfloat opaque shadow atlas tile onto hair strands
float sampleOpaqueDomShadowAtDirect(
    StrandParameters p, uint domRes, uint viewIdx, float halfZ, float3 domCoord, float bias)
{
    if (p.hasOpaqueDom == 0u) { return 1.0; }
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return 1.0; }
    int res = int(domRes);
    int2 center = int2(floor(domCoord.xy * float(res)));
    int2 tileOrigin = strandOpaqueDomTileOrigin(domRes, viewIdx);
    float zSpan = strandOpaqueDomZSpan(halfZ);
    Texture2D<float4> opaqueTex = resolveUniform(p.opaqueDomDepth);
    float vis = 0.0;
    [unroll] for (int dy = -1; dy <= 1; ++dy) {
        [unroll] for (int dx = -1; dx <= 1; ++dx) {
            int2 cell = center + int2(dx, dy);
            float kw = (dx == 0 && dy == 0) ? 4.0 : ((dx == 0 || dy == 0) ? 2.0 : 1.0);
            float tapVis = 1.0;
            if (cell.x >= 0 && cell.y >= 0 && cell.x < res && cell.y < res) {
                float rawDepth = opaqueTex.Load(int3(tileOrigin + cell, 0)).x;
                if (rawDepth < 0.999999) {
                    float zOpaque = (rawDepth * 2.0 - 1.0) * zSpan;
                    float dz = domCoord.z - zOpaque;
                    // Smooth penumbra transition past bias so scalp-adjacent roots stay clean on the lit side
                    tapVis = 1.0 - smoothstep(bias, bias + 0.028, dz);
                }
            }
            vis += kw * tapVis;
        }
    }
    return vis * (1.0 / 16.0);
}

// Fast 4-tap 2x2 bilinear PCF hardware D32Sfloat opaque head shadow for secondary DOM Atlas views
float sampleOpaqueDomShadowBilinearDirect(
    StrandParameters p, uint domRes, uint viewIdx, float halfZ, float3 domCoord, float bias)
{
    if (p.hasOpaqueDom == 0u) { return 1.0; }
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return 1.0; }
    int res = int(domRes);
    float2 gf = domCoord.xy * float(res) - 0.5;
    int2 c0 = int2(floor(gf));
    float2 w = frac(gf);
    int2 tileOrigin = strandOpaqueDomTileOrigin(domRes, viewIdx);
    float zSpan = strandOpaqueDomZSpan(halfZ);
    Texture2D<float4> opaqueTex = resolveUniform(p.opaqueDomDepth);
    // Hardware GatherRed fetches all 4 bilinear depth corners in 1 TMU instruction on interior texels (>99.5%).
    if (c0.x >= 0 && c0.y >= 0 && c0.x + 1 < res && c0.y + 1 < res) {
        float2 gatherUv = (float2(tileOrigin + c0) + 1.0) * (1.0 / float(domRes * 2u));
        float4 rawD = opaqueTex.GatherRed(resolveUniform(p.opaqueDomSampler), gatherUv);
        float4 zOpaque = (rawD * 2.0 - 1.0) * zSpan;
        float4 dz = float4(domCoord.z) - zOpaque;
        float4 vis4 = select(rawD < 0.999999, 1.0 - smoothstep(bias, bias + 0.028, dz), float4(1.0));
        return lerp(lerp(vis4.w, vis4.z, w.x), lerp(vis4.x, vis4.y, w.x), w.y);
    }
    float v[4];
    [unroll] for (uint i = 0u; i < 4u; ++i) {
        int2 cell = c0 + int2(int(i & 1u), int(i >> 1u));
        float tapVis = 1.0;
        if (cell.x >= 0 && cell.y >= 0 && cell.x < res && cell.y < res) {
            float rawDepth = opaqueTex.Load(int3(tileOrigin + cell, 0)).x;
            if (rawDepth < 0.999999) {
                float zOpaque = (rawDepth * 2.0 - 1.0) * zSpan;
                float dz = domCoord.z - zOpaque;
                tapVis = 1.0 - smoothstep(bias, bias + 0.028, dz);
            }
        }
        v[i] = tapVis;
    }
    return lerp(lerp(v[0], v[1], w.x), lerp(v[2], v[3], w.x), w.y);
}

// Fast 1-tap nearest hardware D32Sfloat opaque head shadow for deep attenuated hair layers
float sampleOpaqueDomShadowNearestDirect(
    StrandParameters p, uint domRes, uint viewIdx, float halfZ, float3 domCoord, float bias)
{
    if (p.hasOpaqueDom == 0u) { return 1.0; }
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return 1.0; }
    int res = int(domRes);
    int2 cell = clamp(int2(floor(domCoord.xy * float(res))), int2(0), int2(res - 1));
    int2 tileOrigin = strandOpaqueDomTileOrigin(domRes, viewIdx);
    float rawDepth = resolveUniform(p.opaqueDomDepth).Load(int3(tileOrigin + cell, 0)).x;
    if (rawDepth >= 0.999999) { return 1.0; }
    float zOpaque = (rawDepth * 2.0 - 1.0) * strandOpaqueDomZSpan(halfZ);
    return 1.0 - smoothstep(bias, bias + 0.028, domCoord.z - zOpaque);
}

#if METALLIC_HAIR_NEURAL_ENABLED
// Fast 1-tap check whether an opaque head occluder lies within dNear in front of domCoord.z.
bool isOpaqueDomHeadWithinNear(
    StrandParameters p, uint domRes, uint viewIdx, float halfZ, float3 domCoord, float bias, float dNear)
{
    if (p.hasOpaqueDom == 0u) { return false; }
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return false; }
    int res = int(domRes);
    int2 cell = clamp(int2(floor(domCoord.xy * float(res))), int2(0), int2(res - 1));
    int2 tileOrigin = strandOpaqueDomTileOrigin(domRes, viewIdx);
    float rawDepth = resolveUniform(p.opaqueDomDepth).Load(int3(tileOrigin + cell, 0)).x;
    if (rawDepth >= 0.999999) { return false; }
    float zOpaque = (rawDepth * 2.0 - 1.0) * strandOpaqueDomZSpan(halfZ);
    float dz = domCoord.z - zOpaque;
    return (dz > bias) && (dz <= dNear);
}
#endif

float strandAnalyticShadow(StrandParameters p, StrandFrame f, float3 origin, float3 direction, uint self)
{
    float transmission = 1.0;
    uint last = 0xffffffffu;
    for (uint i = 0u; i < f.segmentCount; ++i) {
        StrandSegmentHot s = p.segmentsHot.load(i);
        if (s.identity.x == self || s.identity.x == last) { continue; }
        float3 a = strandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
        float3 b = strandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);
        float3 axis = b - a, w = origin - a;
        float ab = dot(direction, axis), bb = dot(axis, axis), aw = dot(direction, w), bw = dot(axis, w);
        float u = saturate((bw - ab * aw) / max(bb - ab * ab, 1e-12));
        float t = dot(a + u * axis - origin, direction);
        if (t <= 1e-5) { continue; }
        if (length(origin + t * direction - (a + u * axis)) < lerp(s.a.w, s.b.w, u)) {
            transmission *= 1.0 - s.params.z * smoothstep(s.params.w, s.params.w + 0.03125, f.density);
            last = s.identity.x;
        }
    }
    return transmission;
}

struct StrandPreparedLight
{
    float4 positionInvRange; // xyz: world position, w: invRange (0 = unbounded)
    float4 dirNormType;      // xyz: pre-normalized direction (-emit for directional, emit for spot/rect), w: type
    float4 colorShadow;      // rgb: max(color, 0) * sceneLightScale, w: dom shadow weight [0..1]
    float4 uAxisLenW;        // rect: (uAxis.xyz, lenW); spot: (cosOuter, invConeSpan, 0, 0)
    float4 vAxisLenH;        // rect: (vAxis.xyz, lenH)
    float4 meta;             // x: area, y: area / pi, z: domSlotPlus1, w: activeFlag (> 0)
};

StrandPreparedLight prepareStrandSceneLight(StrandSceneLight light, float sceneLightScale)
{
    StrandPreparedLight pl = (StrandPreparedLight)0;
    float lightType = light.directionType.w;
    float3 scaledColor = max(light.colorShadow.rgb, float3(0.0)) * sceneLightScale;
    pl.positionInvRange = float4(light.positionRange.xyz, light.positionRange.w > 0.0 ? (1.0 / light.positionRange.w) : 0.0);
    pl.colorShadow = float4(scaledColor, light.colorShadow.w);
    pl.meta.z = light.spotOrHalfWidth.w;
    bool hasColor = any(scaledColor > float3(0.0));
    if (lightType < 0.5) {
        pl.dirNormType = float4(safeNormalize(-light.directionType.xyz, float3(0.0, 1.0, 0.0)), lightType);
        pl.meta.w = hasColor ? 1.0 : 0.0;
        return pl;
    }
    if (lightType < 2.5) {
        pl.dirNormType = float4(light.directionType.xyz, lightType);
        pl.uAxisLenW = float4(
            light.spotOrHalfWidth.y,
            1.0 / max(light.spotOrHalfWidth.x - light.spotOrHalfWidth.y, 1e-6),
            0.0, 0.0);
        pl.meta.w = hasColor ? 1.0 : 0.0;
        return pl;
    }
    float3 halfW = light.spotOrHalfWidth.xyz;
    float3 halfH = light.halfHeight.xyz;
    float lenW = length(halfW);
    float lenH = length(halfH);
    float area = 4.0 * lenW * lenH;
    pl.dirNormType = float4(safeNormalize(light.directionType.xyz, float3(0.0, -1.0, 0.0)), lightType);
    pl.uAxisLenW = float4(lenW > 1e-6 ? (halfW / lenW) : float3(1.0, 0.0, 0.0), lenW);
    pl.vAxisLenH = float4(lenH > 1e-6 ? (halfH / lenH) : float3(0.0, 1.0, 0.0), lenH);
    pl.meta.x = area;
    pl.meta.y = area * (1.0 / kStrandPi);
    pl.meta.w = (hasColor && area > 1e-7) ? 1.0 : 0.0;
    return pl;
}

bool sampleStrandPreparedLight(StrandPreparedLight light, float3 positionWS, out float3 lightDir, out float3 scaledIllum)
{
    lightDir = float3(0.0, 1.0, 0.0);
    scaledIllum = float3(0.0);
    if (light.meta.w <= 0.0) { return false; }
    float lightType = light.dirNormType.w;
    if (lightType < 0.5) {
        lightDir = light.dirNormType.xyz;
        scaledIllum = light.colorShadow.rgb;
        return true;
    }
    if (lightType < 2.5) {
        float3 delta = light.positionInvRange.xyz - positionWS;
        float distSq = dot(delta, delta);
        float invDist = rsqrt(max(distSq, 1e-12));
        lightDir = delta * invDist;
        float att = 1.0 / max(distSq, 1e-4);
        if (light.positionInvRange.w > 0.0) {
            float ratio = (distSq * invDist) * light.positionInvRange.w;
            float r2 = ratio * ratio;
            att *= saturate(1.0 - r2 * r2);
        }
        if (lightType > 1.5) {
            float cosTheta = dot(-lightDir, light.dirNormType.xyz);
            float cone = saturate((cosTheta - light.uAxisLenW.x) * light.uAxisLenW.y);
            att *= cone * cone;
        }
        scaledIllum = light.colorShadow.rgb * att;
        return any(scaledIllum > float3(1e-7));
    }
    float3 toPos = positionWS - light.positionInvRange.xyz;
    float3 repPoint = light.positionInvRange.xyz +
        light.uAxisLenW.xyz * clamp(dot(toPos, light.uAxisLenW.xyz), -light.uAxisLenW.w, light.uAxisLenW.w) +
        light.vAxisLenH.xyz * clamp(dot(toPos, light.vAxisLenH.xyz), -light.vAxisLenH.w, light.vAxisLenH.w);
    float3 delta = repPoint - positionWS;
    float distSq = dot(delta, delta);
    float invDist = rsqrt(max(distSq, 1e-12));
    lightDir = delta * invDist;
    float emitCos = saturate(dot(-lightDir, light.dirNormType.xyz));
    if (emitCos <= 1e-5) { return false; }
    float solidAngle = (light.meta.x * emitCos) / max(distSq + light.meta.y, 1e-4);
    if (light.positionInvRange.w > 0.0) {
        float ratio = length(toPos) * light.positionInvRange.w;
        float r2 = ratio * ratio;
        solidAngle *= saturate(1.0 - r2 * r2);
    }
    scaledIllum = light.colorShadow.rgb * solidAngle;
    return any(scaledIllum > float3(1e-7));
}

// Compact per-layer FarField BCSDF invariants (11 scalars vs 23 previously, sharing tangent/woPerp/sinThetaO/f0
// with DualScatterLayerPrecomp) + exact M_TT/M_TRT/double-angle critical-angle early-outs.
struct FarFieldLayerPrecomp
{
    float3 mua;
    float3 diffuseTint;
    float thetaO;
    float roughness;
    float ior;
    float cuticleAngle;
    float diffuseWeight;
};

FarFieldLayerPrecomp prepareFarFieldLayer(
    Metallic.RTXCR.HairMaterialData hairData,
    RTXCRHairMaterialParameters fiberParams,
    float3 sigmaA,
    DualScatterLayerPrecomp dualPre,
    float cuticleRad)
{
    FarFieldLayerPrecomp ff;
    ff.mua = sigmaA;
    ff.diffuseTint = max(fiberParams.diffuseTint.rgb, float3(0.0));
    ff.thetaO = fastStrandAsin(dualPre.sinThetaO);
    ff.roughness = max(hairData.longitudinalRoughness, 0.02);
    ff.ior = hairData.ior;
    ff.cuticleAngle = cuticleRad;
    ff.diffuseWeight = saturate(fiberParams.melanin.z);
    return ff;
}

float strandGaussian1D(float x, float stddev)
{
    float invStd = 1.0 / stddev;
    float u = x * invStd;
    return exp(-0.5 * u * u) * (0.3989422804 * invStd);
}

float strandSchlick5(float f0, float cosVal)
{
    float u = 1.0 - cosVal;
    float u2 = u * u;
    return f0 + (1.0 - f0) * (u2 * u2 * u);
}

float3 evaluateFarFieldFiberDirectFast(
    FarFieldLayerPrecomp ff,
    DualScatterLayerPrecomp dualPre,
    float3 tangentWS,
    float3 wiWS,
    float3 woWS,
    float3 incidentRadiance,
    bool fullDirectLobes,
    out float outSinThetaI,
    out float outCosPhi,
    out float outCosThetaD)
{
    outSinThetaI = dot(wiWS, tangentWS);
    outCosPhi = 1.0;
    outCosThetaD = 1.0;
    if (abs(outSinThetaI) >= 0.9995 || abs(dualPre.sinThetaO) >= 0.9995) {
        return float3(0.0);
    }

    float sinThetaI = outSinThetaI;
    float cosThetaI = sqrt(max(1.0 - sinThetaI * sinThetaI, 0.0));
    float thetaI = fastStrandAsin(sinThetaI);
    float thetaH = 0.5 * (ff.thetaO + thetaI);
    float thetaD = 0.5 * (ff.thetaO - thetaI);

    float3 wiPerp = wiWS - sinThetaI * tangentWS;
    float wiPerpLenSq = dot(wiPerp, wiPerp);
    float cosPhi = wiPerpLenSq > 1e-12 ? clamp(dot(wiPerp * rsqrt(wiPerpLenSq), dualPre.woPerp), -1.0, 1.0) : 1.0;
    outCosPhi = cosPhi;
    float cosHalfPhi = sqrt(saturate(0.5 + 0.5 * cosPhi));

    // R lobe (exact: cos(0.5 * acos(dot(wi, wo))) == sqrt(0.5 + 0.5 * dot(wi, wo)))
    float fresCosR = sqrt(saturate(0.5 + 0.5 * clamp(dot(wiWS, woWS), -1.0, 1.0)));
    float fresnelTermR = strandSchlick5(dualPre.f0, fresCosR);
    float betaR = 1.41421356 * ff.roughness * max(0.01, cosHalfPhi);
    float M_R = strandGaussian1D(thetaH + ff.cuticleAngle, betaR * 0.5);
    float N_R = fresnelTermR * 0.25 * cosHalfPhi;

    float cos2ThetaD = clamp(dualPre.cosThetaO * cosThetaI + dualPre.sinThetaO * sinThetaI, -1.0, 1.0);
    float cosThetaD = sqrt(saturate(0.5 + 0.5 * cos2ThetaD));
    outCosThetaD = cosThetaD;

    float3 ttTerm = float3(0.0);
    float3 trtTerm = float3(0.0);

    if (fullDirectLobes) {
        float sinThetaDSq = saturate(0.5 - 0.5 * cos2ThetaD);
        float iorSqr = ff.ior * ff.ior;
        float sqrtIorMinusSinSq = sqrt(max(iorSqr - sinThetaDSq, 1e-7));
        float etaPrmInv = cosThetaD / sqrtIorMinusSinSq;
        float etaPrmInvSqr = etaPrmInv * etaPrmInv;
        float cosThetaT = sqrtIorMinusSinSq / max(ff.ior, 1e-4);

        // TT lobe: exact double-angle critical test + M_TT longitudinal early-out (skips hTT, N_TT, Fresnel & 3x exp!)
        if (sinThetaI < 1.0 && cosPhi <= 1.0 - 2.002 * etaPrmInvSqr) {
            float betaTT = 0.25 * ff.roughness * sqrt(max((iorSqr - 1.0) / max(1.0 - sinThetaI * sinThetaI, 1e-7), 1e-7));
            float M_TT = max(strandGaussian1D(thetaH - 0.5 * ff.cuticleAngle, betaTT), 0.0);
            if (M_TT > 1e-5) {
                float sinHalfPhi = max(sqrt(saturate(0.5 - 0.5 * cosPhi)), 1e-7);
                float hTT = clamp(max(sqrt(saturate((0.5 + 0.5 * cosPhi) / max(1.0 + etaPrmInvSqr - 2.0 * etaPrmInv * sinHalfPhi, 1e-7))), 1e-7), -1.0, 1.0);
                float cosGammaI = max(sqrt(saturate(1.0 - hTT * hTT)), 1e-7);
                float TT_f = strandSchlick5(dualPre.f0, cosThetaD * cosGammaI);
                float fresnelTermTT = (1.0 - TT_f) * (1.0 - TT_f);
                float hEta = hTT * etaPrmInv;
                float cosGammaT = max(sqrt(saturate(1.0 - hEta * hEta)), 1e-7);
                float N_TT = -1.0 / (2.0 * (-2.0 / cosGammaI + (2.0 * etaPrmInv) / cosGammaT));
                float3 absorptionTT = exp(-ff.mua * (2.0 * cosGammaT / max(cosThetaT, 1e-7)));
                ttTerm = (M_TT * N_TT * fresnelTermTT) * absorptionTT;
            }
        }

        // TRT lobe (3-Gaussian fit [d'Eon 2022]): skip entire 3-Gaussian + 3x exp when M_TRT is negligible!
        float absThetaI = abs(thetaI);
        float betaTRT = ff.roughness * (2.0 + absThetaI * sqrt(absThetaI));
        float M_TRT = strandGaussian1D(thetaH - 1.5 * ff.cuticleAngle, betaTRT * 0.5);
        if (M_TRT > 1e-5) {
            float phi = 1.5707963268 - fastStrandAsin(cosPhi);
            float ti = abs(thetaD);
            float p1, w1, w2, v1, v2;
            if (ti < 0.525) {
                p1 = cosThetaD - 0.733;
                float tiPow15 = ti > 0.35 ? pow(ti, 15.7265) : 0.0;
                float tiPow16 = ti > 0.25 ? pow(1.80972 * ti, 16.7669) : 0.0;
                w1 = (-0.000111282) * (-0.103125 + ti) * ti + tiPow15 + 0.00023939;
                w2 = 0.000322755 * ((ti - tiPow16) * (sqrt(sinThetaDSq) / max(cosThetaD, 1e-7)) + 0.991977);
                v1 = 0.00597578 + 0.000428897 * cos(5.41149 * ti);
                v2 = 0.0181 * tan(cos(2.121 * ti));
            } else if (ti < 1.1) {
                float ti2 = ti * ti;
                p1 = max(0.0, 0.00493 + 0.579 * ti - 0.775 * ti2);
                w1 = 0.00108 - 0.0014 * ti + 0.0003937 * ti2;
                w2 = -0.00119 + 0.00219 * ti;
                v1 = 0.0391 - 0.0888 * ti + 0.0581 * ti2;
                v2 = 0.384 - 1.14 * ti + 0.942 * ti2;
            } else {
                float ti2 = ti * ti;
                float ti3 = ti2 * ti;
                p1 = 0.0;
                w1 = 0.0;
                w2 = 0.000239 + 0.00139 * ti3 - 0.00053124 * ti3 * ti2;
                v1 = 1.0;
                v2 = -1.86 + 2.73 * ti - 0.7437 * ti2;
            }
            float trtScale = ff.roughness * (1.0 / 0.06);
            float invW1 = 1.0 / (trtScale * sqrt(max(v1, 1e-7)));
            float u1a = (phi - p1) * invW1;
            float u1b = (phi + p1) * invW1;
            float trtW2 = trtScale * sqrt(max(v2, 1e-7));
            float N_TRT = (200.0 / kStrandPi) * (
                w1 * (0.3989422804 * invW1) * (exp(-0.5 * u1a * u1a) + exp(-0.5 * u1b * u1b)) +
                w2 * strandGaussian1D(phi, trtW2));
            float3 absorptionTRT = exp(-ff.mua * (3.75 / max(cosThetaT, 1e-7)));
            trtTerm = (M_TRT * N_TRT) * absorptionTRT;
        }
    }

    float invCosThetaDSq = 1.0 / max(cosThetaD * cosThetaD, 1e-12);
    float3 bsdf = max((0.5 * (1.0 - ff.diffuseWeight) * cosThetaI * invCosThetaDSq) *
        (float3(M_R * N_R) + ttTerm + trtTerm), float3(0.0));

    if (ff.diffuseWeight > 0.0) {
        float pdfDiffuse = ff.diffuseWeight * cosThetaI * cosThetaI * (0.25 / kStrandPi) * fastStrandDiffuseAzimuth(cosPhi);
        bsdf += pdfDiffuse * ff.diffuseTint;
    }
    if (any(isnan(bsdf)) || any(isinf(bsdf))) {
        return float3(0.0);
    }
    return bsdf * incidentRadiance;
}

struct ChiangLayerPrecomp
{
    float sinThetaO;
    float cosThetaO;
    float phiO;
    float invCosThetaT;
    float invEtap;
    float3 sinThetaOp;
    float3 cosThetaOp;
    float4 h4;
    float4 gammaI4;
    float4 gammaT4;
};

ChiangLayerPrecomp prepareChiangLayerPrecomp(
    Metallic.RTXCR.HairMaterialInteraction interaction, float3 woLocal, float2 hRange)
{
    ChiangLayerPrecomp c;
    c.sinThetaO = woLocal.x;
    c.cosThetaO = sqrt(max(1.0 - c.sinThetaO * c.sinThetaO, 0.0));
    c.phiO = Metallic.RTXCR.atan2safe(woLocal.z, woLocal.y);
    float sinThetaT = c.sinThetaO / interaction.ior;
    float cosThetaT = sqrt(max(1.0 - sinThetaT * sinThetaT, 0.0));
    c.invCosThetaT = cosThetaT > 0.0 ? (1.0 / cosThetaT) : 0.0;
    float etap = sqrt(max(interaction.ior * interaction.ior - c.sinThetaO * c.sinThetaO, 0.0)) / max(c.cosThetaO, 1e-8);
    c.invEtap = etap > 0.0 ? (1.0 / etap) : 0.0;
    c.sinThetaOp = float3(
        c.sinThetaO * interaction.cos2kAlpha[1] - c.cosThetaO * interaction.sin2kAlpha[1],
        c.sinThetaO * interaction.cos2kAlpha[0] + c.cosThetaO * interaction.sin2kAlpha[0],
        c.sinThetaO * interaction.cos2kAlpha[2] + c.cosThetaO * interaction.sin2kAlpha[2]);
    c.cosThetaOp = abs(float3(
        c.cosThetaO * interaction.cos2kAlpha[1] + c.sinThetaO * interaction.sin2kAlpha[1],
        c.cosThetaO * interaction.cos2kAlpha[0] - c.sinThetaO * interaction.sin2kAlpha[0],
        c.cosThetaO * interaction.cos2kAlpha[2] - c.sinThetaO * interaction.sin2kAlpha[2]));
    c.h4 = clamp(lerp(hRange.x, hRange.y, float4(0.125, 0.375, 0.625, 0.875)), float4(-1.0), float4(1.0));
    c.gammaI4 = asin(c.h4);
    c.gammaT4 = asin(clamp(c.h4 * c.invEtap, float4(-1.0), float4(1.0)));
    return c;
}

// Algebraically exact factorization of 4-point Chiang quadrature: M_p (4x Bessel I0) and atan2
// are independent of h and evaluated ONCE per light instead of 4x!
float3 evaluateChiang4PointFactored(
    Metallic.RTXCR.HairMaterialInteraction interaction,
    ChiangLayerPrecomp pre,
    float3 wiLocal)
{
    float sinThetaI = wiLocal.x;
    float cosThetaI = sqrt(max(1.0 - sinThetaI * sinThetaI, 0.0));
    float phi = Metallic.RTXCR.atan2safe(wiLocal.z, wiLocal.y) - pre.phiO;

    float m0 = Metallic.RTXCR.mP(pre.cosThetaOp.x, cosThetaI, pre.sinThetaOp.x, sinThetaI, interaction.v[0]);
    float m1 = Metallic.RTXCR.mP(pre.cosThetaOp.y, cosThetaI, pre.sinThetaOp.y, sinThetaI, interaction.v[1]);
    float m2 = Metallic.RTXCR.mP(pre.cosThetaOp.z, cosThetaI, pre.sinThetaOp.z, sinThetaI, interaction.v[2]);
    float m3 = Metallic.RTXCR.mP(pre.cosThetaO, cosThetaI, pre.sinThetaO, sinThetaI, interaction.v[3]) * Metallic.RTXCR.kOneOverTwoPi;

    float s = interaction.logisticDistributionScalar;
    float3 sum = 0;
    [unroll] for (uint q = 0u; q < 4u; ++q) {
        float h = (q == 0u) ? pre.h4.x : ((q == 1u) ? pre.h4.y : ((q == 2u) ? pre.h4.z : pre.h4.w));
        float gammaI = (q == 0u) ? pre.gammaI4.x : ((q == 1u) ? pre.gammaI4.y : ((q == 2u) ? pre.gammaI4.z : pre.gammaI4.w));
        float gammaT = (q == 0u) ? pre.gammaT4.x : ((q == 1u) ? pre.gammaT4.y : ((q == 2u) ? pre.gammaT4.z : pre.gammaT4.w));
        float sinGammaT = h * pre.invEtap;
        float cosGammaT = sqrt(max(1.0 - sinGammaT * sinGammaT, 0.0));
        float3 T = exp(interaction.absorptionCoefficient * (-2.0 * cosGammaT * pre.invCosThetaT));
        interaction.h = h;
        interaction.gammaI = gammaI;
        float3 ap[Metallic.RTXCR.kHairMaxScatteringEvents + 1];
        Metallic.RTXCR.aP(interaction, pre.cosThetaO, T, ap);
        float3 sampleVal =
            m0 * ap[0] * Metallic.RTXCR.nP(phi, 0, s, gammaI, gammaT) +
            m1 * ap[1] * Metallic.RTXCR.nP(phi, 1, s, gammaI, gammaT) +
            m2 * ap[2] * Metallic.RTXCR.nP(phi, 2, s, gammaI, gammaT) +
            m3 * ap[3];
        sum += max(sampleVal, float3(0.0));
    }
    return sum * 0.25;
}

DualScatterLayerPrecomp prepareDualScatterLayer(
    Metallic.RTXCR.HairMaterialData hairData,
    float3 sigmaA,
    bool pureColorAbsorption,
    float4 matPrecomp0, // x: f0, y: oneMinusF0Sq, z: logOneMinusF0Sq, w: chiangBetaPoly
    float3 tangentWS,
    float3 normalWS,
    float3 wo)
{
    DualScatterLayerPrecomp d;
    float betaM = clamp(hairData.longitudinalRoughness, 0.06, 0.95);
    float betaN = clamp(hairData.azimuthalRoughness, 0.06, 0.95);
    if (pureColorAbsorption &&
        hairData.azimuthalRoughness >= 0.06 && hairData.azimuthalRoughness <= 0.95 &&
        all(hairData.baseColor <= float3(1.0))) {
        // Exact algebraic identity: exp(-chiangBetaPoly * sqrt((log(c) / chiangBetaPoly)^2)) == c for c in (0, 1].
        d.multiScatterAlbedo = max(hairData.baseColor, float3(0.002));
    } else {
        d.multiScatterAlbedo = exp(-matPrecomp0.w * sqrt(max(sigmaA, float3(0.0))));
    }

    float f0 = matPrecomp0.x;
    float oneMinusF0Sq = matPrecomp0.y;
    float3 attTT = exp(-sigmaA * 2.0);
    float3 logTBar = clamp(-1.15 * sigmaA, float3(-4.199705), float3(-0.040822));
    float3 tBar = exp(logTBar);
    float3 logAF = clamp(logTBar + matPrecomp0.z, float3(-4.199705), float3(-0.061875));
    d.logForwardAlbedo = logAF - 0.16251893; // log(0.85)

    // Zinke 2008 average backward scattering albedo a_b (R + TRT + multi-scatter) and 2+ bounce series
    float3 aB = clamp(float3(f0 * 0.55) + tBar * tBar * (oneMinusF0Sq * f0 * 2.2) + d.multiScatterAlbedo * 0.35,
                      float3(0.02), float3(0.88));
    float3 aB2 = aB * aB;
    d.localBounce = aB2 / max(float3(1.0) - aB2, float3(0.12));

    float sinThetaO = clamp(dot(wo, tangentWS), -0.999, 0.999);
    d.sinThetaO = sinThetaO;
    d.cosThetaO = sqrt(max(1.0 - sinThetaO * sinThetaO, 0.0));
    d.woPerp = safeNormalize(wo - tangentWS * sinThetaO, normalWS);
    d.betaM = betaM;
    d.betaN = betaN;
    d.betaMSq = betaM * betaM;
    d.f0 = f0;
    d.attTT = attTT;
    return d;
}

// Zinke 2008 / Chiang 2016 Dual-Scattering (Global Forward G_M + Local Clump Multi-Bounce L_M)
// reusing sinThetaI, cosPhi, and cosThetaD already computed by FarField BCSDF evaluation.
float3 evaluateHairDualScatteringAngles(
    DualScatterLayerPrecomp d,
    float sinThetaI,
    float cosPhi,
    float cosThetaD,
    float3 illuminance,
    float tauScaled,
    float directShadow,
    float3 globalTrans,
    float opaqueHeadVis,
    float opaqueHeadShadowStrength,
    float multiScatterStrength)
{
    if (multiScatterStrength <= 1e-4) { return float3(0.0); }

    float sinThetaH = 0.5 * (sinThetaI + d.sinThetaO);
    float n = max(tauScaled, 0.0);

    // 1. Global forward-scattered transmission lobe (broadened longitudinal M_G + backlit azimuthal N_G)
    float scatterFrac = saturate(1.0 - directShadow);
    float betaEffSq = d.betaMSq + min(n, 6.0) * 0.075 + 0.045;
    float invBetaEff = rsqrt(betaEffSq);
    float mGlobal = exp(-0.5 * (sinThetaH * sinThetaH) / betaEffSq) * (0.39894228 * invBetaEff);
    float backFactor = saturate(0.5 - 0.5 * cosPhi);
    float nGlobal = 0.18 + 0.65 * backFactor * sqrt(backFactor);
    float3 globalScatter = globalTrans * (scatterFrac * mGlobal * nGlobal) * d.multiScatterAlbedo;

    // 2. Local clump multi-bounce (warm internal 2+ bounce radiance inside the hair bundle)
    float frontWrap = 0.25 + 0.75 * saturate(0.5 + 0.5 * cosPhi);
    float3 localTrans = lerp(float3(directShadow), globalTrans, 0.68);
    float3 localScatter = localTrans * d.localBounce * (frontWrap * (0.35 + 0.65 * cosThetaD) * (1.25 / kStrandPi));

    float headVisScatter = lerp(1.0, lerp(0.10, 1.0, opaqueHeadVis), opaqueHeadShadowStrength);
    return illuminance * (globalScatter + localScatter) * (multiScatterStrength * headVisScatter);
}

float3 evaluateHairDualScattering(
    DualScatterLayerPrecomp d,
    float3 tangentWS,
    float3 wiWS,
    float3 illuminance,
    float tauScaled,
    float directShadow,
    float3 globalTrans,
    float opaqueHeadVis,
    float opaqueHeadShadowStrength,
    float multiScatterStrength)
{
    if (multiScatterStrength <= 1e-4) { return float3(0.0); }
    float sinThetaI = clamp(dot(wiWS, tangentWS), -0.999, 0.999);
    float sinThetaD = 0.5 * (sinThetaI - d.sinThetaO);
    float cosThetaD = sqrt(max(1.0 - sinThetaD * sinThetaD, 0.0));
    float3 wiPerp = wiWS - tangentWS * sinThetaI;
    float wiPerpLenSq = dot(wiPerp, wiPerp);
    float cosPhi = wiPerpLenSq > 1e-10 ? clamp(dot(wiPerp * rsqrt(wiPerpLenSq), d.woPerp), -1.0, 1.0) : 1.0;
    return evaluateHairDualScatteringAngles(
        d, sinThetaI, cosPhi, cosThetaD, illuminance, tauScaled, directShadow, globalTrans,
        opaqueHeadVis, opaqueHeadShadowStrength, multiScatterStrength);
}

float3 evaluateHairDirectUnified(
    float3 wiWS,
    float3 weightedIllum,
    float farFieldWeight,
    bool nearValid,
    Metallic.RTXCR.HairMaterialInteraction nfInteraction,
    float3x3 nfFrame,
    ChiangLayerPrecomp nfPre,
    FarFieldLayerPrecomp ffPre,
    DualScatterLayerPrecomp dualPre,
    float3 tangentWS,
    float3 wo,
    bool evalDirectBcsdf,
    bool fullDirectLobes,
    out float outSinThetaI,
    out float outCosPhi,
    out float outCosThetaD)
{
    float3 contrib = 0;
    if (evalDirectBcsdf && farFieldWeight > 0.0) {
        contrib += farFieldWeight * evaluateFarFieldFiberDirectFast(
            ffPre, dualPre, tangentWS, wiWS, wo, weightedIllum, fullDirectLobes, outSinThetaI, outCosPhi, outCosThetaD);
    } else {
        outSinThetaI = clamp(dot(wiWS, tangentWS), -0.999, 0.999);
        float sinThetaD = 0.5 * (outSinThetaI - dualPre.sinThetaO);
        outCosThetaD = sqrt(max(1.0 - sinThetaD * sinThetaD, 0.0));
        float3 wiPerp = wiWS - tangentWS * outSinThetaI;
        float wiPerpLenSq = dot(wiPerp, wiPerp);
        outCosPhi = wiPerpLenSq > 1e-10 ? clamp(dot(wiPerp * rsqrt(wiPerpLenSq), dualPre.woPerp), -1.0, 1.0) : 1.0;
    }
    if (kStrandSpecHasNearField && evalDirectBcsdf && farFieldWeight < 1.0 && nearValid) {
        float3 wiLocal = mul(nfFrame, wiWS);
        contrib += (1.0 - farFieldWeight) * evaluateChiang4PointFactored(nfInteraction, nfPre, wiLocal) * weightedIllum;
    }
    return contrib;
}

// ============================================================================
// Pass 7a: Reset 4-way lighting indirect dispatch arguments (Dense / ShadowOnly / Background / Shallow)
// ============================================================================
[shader("compute")]
[numthreads(1, 1, 1)]
void strandLightingClearArgsMain()
{
    StrandParameters p = getParameters<StrandParameters>();
    p.indirectArgs.store(0u, 0u);
    p.indirectArgs.store(1u, 1u);
    p.indirectArgs.store(2u, 1u);
    p.indirectArgs.store(3u, 0u);
    p.indirectArgs.store(4u, 1u);
    p.indirectArgs.store(5u, 1u);
    p.indirectArgs.store(6u, 0u);
    p.indirectArgs.store(7u, 1u);
    p.indirectArgs.store(8u, 1u);
    p.indirectArgs.store(9u, 0u);
    p.indirectArgs.store(10u, 1u);
    p.indirectArgs.store(11u, 1u);
}

// ============================================================================
// Pass 7b: 4-way classify 8x8 tiles: Dense Hair (>=3 layers) vs Shallow Hair (1..2 layers) vs Shadow-Only vs Background
// ============================================================================
groupshared uint gsTileLightFlags;

[shader("compute")]
[numthreads(8, 8, 1)]
void strandLightingClassifyMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint2 tile8Dim = uint2((f.width + 7u) / 8u, (f.height + 7u) / 8u);
    if (gid.x >= tile8Dim.x || gid.y >= tile8Dim.y) { return; }

    uint lane = gtid.y * 8u + gtid.x;
    if (lane == 0u) {
        gsTileLightFlags = 0u;
        if (p.contactShadowParams.y > 0.0) {
            gsDomViews[0] = f.domViews[0];
            gsDomViews[1] = f.domViews[1];
            gsDomViews[2] = f.domViews[2];
            gsDomViews[3] = f.domViews[3];
        }
    }
    GroupMemoryBarrierWithGroupSync();

    uint2 px = gid.xy * 8u + gtid.xy;
    uint localFlags = 0u;
    if (px.x < f.width && px.y < f.height) {
        uint4 counts = resolveUniform(p.counts)[px];
        if (counts.x != 0u || counts.y != 0u) {
            // bit 0: has hair or overflow; bit 2: dense (>=3 layers or overflow)
            localFlags = (counts.x >= 3u || counts.y != 0u) ? 5u : 1u;
        } else if (p.hasOpaqueColor != 0u && p.hasOpaqueDepth != 0u && p.shadows != 0u &&
                   p.hasDomInputs != 0u && f.hasDom != 0u && p.contactShadowParams.y > 0.0) {
            float opaqueViewZ = resolveStrandOpaqueViewZ(p, f, px);
            if (opaqueViewZ < f.camera.forwardFar.w * 0.985) {
                float3 keyDir = safeNormalize(p.light.xyz, float3(0, 0, 1));
                float3 opaquePosWS = reconstructOpaqueWorldPosition(f.camera, px, uint2(f.width, f.height), opaqueViewZ);
                uint domViews = max(min(f.domViewCount, kStrandMaxDomViews), 1u);
                for (uint v = 0u; v < domViews; ++v) {
                    StrandDomView dv = gsDomViews[v];
                    float3 domLightDir = safeNormalize(-dv.fwdHalfZ.xyz, keyDir);
                    float hairCastNudge = max(0.016, dv.originSlab.w * 0.12);
                    float3 domCoord = projectToDomView(opaquePosWS - domLightDir * hairCastNudge, dv);
                    if (domCoord.x > 0.0 && domCoord.y > 0.0 && domCoord.x < 1.0 && domCoord.y < 1.0) {
                        localFlags = 2u; // bit 1: opaque head inside DOM Atlas shadow volume
                        break;
                    }
                }
            }
        }
    }

    uint waveFlags = WaveActiveBitOr(localFlags);
    if (WaveIsFirstLane()) {
        InterlockedOr(gsTileLightFlags, waveFlags);
    }
    GroupMemoryBarrierWithGroupSync();

    if (gtid.x == 0u && gtid.y == 0u) {
        uint packedTile = (gid.x & 0xffffu) | ((gid.y & 0xffffu) << 16u);
        uint tile8Total = tile8Dim.x * tile8Dim.y;
        uint flags = gsTileLightFlags;
        uint slot;
        if ((flags & 4u) != 0u) {
            bufferAtomicAdd(p.indirectArgs, 0u, 1u, slot);
            p.tileList.store(slot, packedTile);
        } else if ((flags & 1u) != 0u) {
            bufferAtomicAdd(p.indirectArgs, 9u, 1u, slot);
            p.tileList.store(3u * tile8Total + slot, packedTile);
        } else if ((flags & 2u) != 0u) {
            bufferAtomicAdd(p.indirectArgs, 3u, 1u, slot);
            p.tileList.store(tile8Total + slot, packedTile);
        } else {
            bufferAtomicAdd(p.indirectArgs, 6u, 1u, slot);
            p.tileList.store(2u * tile8Total + slot, packedTile);
        }
    }
}

// ============================================================================
// Pass 7c: Low-VGPR Opaque Head Hair-Shadow-Only tile output (indirect dispatch)
// ============================================================================
groupshared float3 gsShadowOnlyFloor;

[shader("compute")]
[numthreads(8, 8, 1)]
void strandLightingShadowOnlyMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint tile8Total = ((f.width + 7u) / 8u) * ((f.height + 7u) / 8u);
    uint packedTile = p.tileList.load(tile8Total + gid.x);
    uint2 px = uint2(packedTile & 0xffffu, packedTile >> 16u) * 8u + gtid.xy;

    float3 keyDir = safeNormalize(p.light.xyz, float3(0, 0, 1));
    uint lane = gtid.y * 8u + gtid.x;
    if (lane == 0u) {
        gsDomViews[0] = f.domViews[0];
        gsDomViews[1] = f.domViews[1];
        gsDomViews[2] = f.domViews[2];
        gsDomViews[3] = f.domViews[3];
        float3 domLightDir = safeNormalize(-gsDomViews[0].fwdHalfZ.xyz, keyDir);
        float2 envRotSC = float2(sin(p.envParams.y), cos(p.envParams.y));
        gsShadowOnlyFloor = computeHairOnOpaqueShadowFloor(p, domLightDir, envRotSC);
    }
    GroupMemoryBarrierWithGroupSync();

    if (px.x >= f.width || px.y >= f.height) { return; }

    float3 background = resolveUniform(p.opaqueColor).Load(int3(px, 0)).rgb;
    float opaqueViewZ = resolveStrandOpaqueViewZ(p, f, px);
    bool hasOpaqueGeometry = (p.hasOpaqueDepth != 0u) && (opaqueViewZ < f.camera.forwardFar.w * 0.985);
    if (hasOpaqueGeometry) {
        float shadowDensity = max(p.groomShading.w, 0.01);
        float hairOnOpaqueShadowStrength = saturate(p.contactShadowParams.y);
        float hairTrans = 1.0;
        if ((p.neuralFlags & 512u) != 0u && p.shadows != 0u) {
            hairTrans = saturate(resolveUniform(p.lssKeyTex).Load(int4(px, 2, 0)).x);
        } else {
            float3 opaquePosWS = reconstructOpaqueWorldPosition(f.camera, px, uint2(f.width, f.height), opaqueViewZ);
            hairTrans = sampleHairOnOpaqueMultiDomTransShared(
                p, f, px, opaqueViewZ, opaquePosWS, shadowDensity);
        }
        float3 shadowColor = lerp(gsShadowOnlyFloor, float3(1.0), hairTrans);
        background *= lerp(float3(1.0), shadowColor, hairOnOpaqueShadowStrength);
    }

    float preExposure = (p.preExposedHdr != 0u) ? max(p.hdrPreExposure, 1e-6) : 1.0;
    float invPreExposure = (p.preExposedHdr != 0u) ? rcp(preExposure) : 1.0;
    float3 clampedBg = (p.preExposedHdr != 0u) ? min(max(background, 0.0), 65000.0) : max(background, 0.0);
    resolveUniform(p.color)[px] = float4(clampedBg, 0.0);
    resolveUniform(p.motion)[px] = float4(0.0);
    resolveUniform(p.identity)[px] = uint4(0xffffffffu, 0xffffffffu, 0u, 0u);
    if (p.exportTemporalLayers != 0u) {
        resolveUniform(p.baseColor)[px] = float4(clampedBg, 1.0);
        resolveUniform(p.fringeColor)[px] = float4(0.0, 0.0, 0.0, 0.0);
        resolveUniform(p.primaryDepth)[px] = hasOpaqueGeometry ? strandStandardDepth(f.camera, opaqueViewZ) : 1.0;
        resolveUniform(p.motionVectors)[px] = strandBackgroundMotionUv(p, f, px, opaqueViewZ, hasOpaqueGeometry);
    }
    if (p.publishScreenTraceHistory != 0u) {
        float3 physBg = clamp(max(background, 0.0) * invPreExposure, 0.0, 65000.0);
        resolveUniform(p.screenHistoryDepth)[px] = resolveStrandOpaqueReversedZ(p, f, px);
        resolveUniform(p.screenHistoryColor)[px] = float4(physBg, 1.0);
    }
}

// ============================================================================
// Pass 7d: Fast low-VGPR background-only tile output (indirect dispatch)
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void strandLightingBackgroundMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint tile8Total = ((f.width + 7u) / 8u) * ((f.height + 7u) / 8u);
    uint packedTile = p.tileList.load(2u * tile8Total + gid.x);
    uint2 px = uint2(packedTile & 0xffffu, packedTile >> 16u) * 8u + gtid.xy;
    if (px.x >= f.width || px.y >= f.height) { return; }

    float preExposure = (p.preExposedHdr != 0u) ? max(p.hdrPreExposure, 1e-6) : 1.0;
    float invPreExposure = (p.preExposedHdr != 0u) ? rcp(preExposure) : 1.0;
    float3 preBg = p.background.rgb * preExposure;
    float3 physBg = p.background.rgb;
    if (p.hasOpaqueColor != 0u) {
        preBg = resolveUniform(p.opaqueColor).Load(int3(px, 0)).rgb;
        physBg = preBg * invPreExposure;
    } else if (p.envBackground != 0u && p.hasEnvRadiance != 0u) {
        physBg = sampleStrandEnvRadiance(p, strandCameraRayDirection(f.camera, px, uint2(f.width, f.height)));
        preBg = physBg * preExposure;
    }
    float3 clampedBg = (p.preExposedHdr != 0u) ? min(max(preBg, 0.0), 65000.0) : max(preBg, 0.0);
    resolveUniform(p.color)[px] = float4(clampedBg, 0.0);
    resolveUniform(p.motion)[px] = float4(0.0);
    resolveUniform(p.identity)[px] = uint4(0xffffffffu, 0xffffffffu, 0u, 0u);
    if (p.exportTemporalLayers != 0u) {
        float opaqueViewZ = resolveStrandOpaqueViewZ(p, f, px);
        bool hasOpaqueGeometry = (p.hasOpaqueDepth != 0u) && (opaqueViewZ < f.camera.forwardFar.w * 0.985);
        resolveUniform(p.baseColor)[px] = float4(clampedBg, 1.0);
        resolveUniform(p.fringeColor)[px] = float4(0.0, 0.0, 0.0, 0.0);
        resolveUniform(p.primaryDepth)[px] = hasOpaqueGeometry ? strandStandardDepth(f.camera, opaqueViewZ) : 1.0;
        resolveUniform(p.motionVectors)[px] = strandBackgroundMotionUv(p, f, px, opaqueViewZ, hasOpaqueGeometry);
    }
    if (p.publishScreenTraceHistory != 0u) {
        resolveUniform(p.screenHistoryDepth)[px] = resolveStrandOpaqueReversedZ(p, f, px);
        resolveUniform(p.screenHistoryColor)[px] = float4(clamp(physBg, 0.0, 65000.0), 1.0);
    }
}

// ============================================================================
// Pass 7e: Adaptive Chiang / FarField BCSDF on Hair-Active Tiles ONLY (indirect)
// ============================================================================
static const uint kStrandGsMaxLights = 16u;
static const uint kStrandGsMaxMaterials = 32u;
groupshared StrandPreparedLight gsPreparedLights[kStrandGsMaxLights];
groupshared RTXCRHairMaterialParameters gsFiberMaterials[kStrandGsMaxMaterials];
groupshared float4 gsMatPrecomp0[kStrandGsMaxMaterials]; // f0, oneMinusF0Sq, logOneMinusF0Sq, chiangBetaPoly
groupshared float4 gsMatPrecomp1[kStrandGsMaxMaterials]; // sinA, sin2A, sin3A, cuticleRad
groupshared float3 gsHairShadowFloor;

void computeStrandMaterialPrecomp(
    RTXCRHairMaterialParameters fp, out float4 pre0, out float4 pre1)
{
    float ior = fp.roughnessIOR.z > 0.0 ? fp.roughnessIOR.z : 1.55;
    float f0 = (ior - 1.0) / max(ior + 1.0, 1e-4);
    f0 = f0 * f0;
    float oneMinusF0 = 1.0 - f0;
    float oneMinusF0Sq = oneMinusF0 * oneMinusF0;
    float betaN = clamp(fp.roughnessIOR.y, 0.06, 0.95);
    float chiangBetaPoly = 5.969 + betaN * (-0.215 + betaN * (2.532 + betaN * (-10.73 + betaN * (5.574 + 0.245 * betaN))));
    pre0 = float4(f0, oneMinusF0Sq, log(max(oneMinusF0Sq, 1e-6)), chiangBetaPoly);
    float sinA, sin2A, sin3A;
    computeStrandCuticleSines(fp.roughnessIOR.w, sinA, sin2A, sin3A);
    pre1 = float4(sinA, sin2A, sin3A, -fp.roughnessIOR.w * (kStrandPi / 180.0));
}

// Read directly from groupshared without copying the 24-float StrandPreparedLight into thread VGPRs!
bool sampleStrandSharedLight(uint li, float3 positionWS, out float3 lightDir, out float3 scaledIllum, out float domSlotPlus1, out float shadowWeight)
{
    lightDir = float3(0.0, 1.0, 0.0);
    scaledIllum = float3(0.0);
    float4 meta = gsPreparedLights[li].meta;
    domSlotPlus1 = meta.z;
    shadowWeight = gsPreparedLights[li].colorShadow.w;
    if (meta.w <= 0.0) { return false; }
    float4 dirType = gsPreparedLights[li].dirNormType;
    float lightType = dirType.w;
    if (lightType < 0.5) {
        lightDir = dirType.xyz;
        scaledIllum = gsPreparedLights[li].colorShadow.rgb;
        return true;
    }
    float4 posInvRange = gsPreparedLights[li].positionInvRange;
    if (lightType < 2.5) {
        float3 delta = posInvRange.xyz - positionWS;
        float distSq = dot(delta, delta);
        float invDist = rsqrt(max(distSq, 1e-12));
        lightDir = delta * invDist;
        float att = 1.0 / max(distSq, 1e-4);
        if (posInvRange.w > 0.0) {
            float ratio = (distSq * invDist) * posInvRange.w;
            float r2 = ratio * ratio;
            att *= saturate(1.0 - r2 * r2);
        }
        if (lightType > 1.5) {
            float4 spot = gsPreparedLights[li].uAxisLenW;
            float cosTheta = dot(-lightDir, dirType.xyz);
            float cone = saturate((cosTheta - spot.x) * spot.y);
            att *= cone * cone;
        }
        scaledIllum = gsPreparedLights[li].colorShadow.rgb * att;
        return any(scaledIllum > float3(1e-7));
    }
    float4 uAxisLenW = gsPreparedLights[li].uAxisLenW;
    float4 vAxisLenH = gsPreparedLights[li].vAxisLenH;
    float3 toPos = positionWS - posInvRange.xyz;
    float3 repPoint = posInvRange.xyz +
        uAxisLenW.xyz * clamp(dot(toPos, uAxisLenW.xyz), -uAxisLenW.w, uAxisLenW.w) +
        vAxisLenH.xyz * clamp(dot(toPos, vAxisLenH.xyz), -vAxisLenH.w, vAxisLenH.w);
    float3 delta = repPoint - positionWS;
    float distSq = dot(delta, delta);
    float invDist = rsqrt(max(distSq, 1e-12));
    lightDir = delta * invDist;
    float emitCos = saturate(dot(-lightDir, dirType.xyz));
    if (emitCos <= 1e-5) { return false; }
    float solidAngle = (meta.x * emitCos) / max(distSq + meta.y, 1e-4);
    if (posInvRange.w > 0.0) {
        float ratio = length(toPos) * posInvRange.w;
        float r2 = ratio * ratio;
        solidAngle *= saturate(1.0 - r2 * r2);
    }
    scaledIllum = gsPreparedLights[li].colorShadow.rgb * solidAngle;
    return any(scaledIllum > float3(1e-7));
}

[shader("compute")]
[numthreads(8, 8, 1)]
void strandLightingMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);

    uint lane = gtid.y * 8u + gtid.x;
    float2 envRotSC = float2(sin(p.envParams.y), cos(p.envParams.y));
    float sceneLightScale = p.envScatterParams.y;

    // Cooperatively preload SH irradiance (9x float3), DOM Atlas descriptors (4x64 B),
    // pre-normalized scene lights (<=16), compact fiber materials + invariants (<=32), and shadow floor once per tile.
    if (!kStrandSpecHasLumenGi && p.hasEnvIBL != 0u && lane < 9u) {
        gsEnvSH[lane] = p.envIrradianceSH.load(lane).rgb;
    }
    uint activeSceneLights = (kStrandSpecHasSceneLights && p.useSceneLights != 0u && sceneLightScale > 0.0) ? min(p.sceneLightCount, 32u) : 0u;
    if (kStrandSpecHasSceneLights && lane < min(activeSceneLights, kStrandGsMaxLights)) {
        gsPreparedLights[lane] = prepareStrandSceneLight(p.sceneLights.load(lane), sceneLightScale);
    }
    uint matCount = min(p.materialCount > 0u ? p.materialCount : kStrandGsMaxMaterials, kStrandGsMaxMaterials);
    if (lane < matCount && p.materials.contains(lane)) {
        RTXCRHairMaterialParameters fp = sceneFiberParameters(p.materials.load(lane));
        gsFiberMaterials[lane] = fp;
        float4 pre0, pre1;
        computeStrandMaterialPrecomp(fp, pre0, pre1);
        gsMatPrecomp0[lane] = pre0;
        gsMatPrecomp1[lane] = pre1;
    }
    if (lane == 0u) {
        gsDomViews[0] = f.domViews[0];
        gsDomViews[1] = f.domViews[1];
        gsDomViews[2] = f.domViews[2];
        gsDomViews[3] = f.domViews[3];
        float3 initKeyDir = safeNormalize(p.light.xyz, float3(0, 0, 1));
        float3 initDomDir = safeNormalize(-gsDomViews[0].fwdHalfZ.xyz, initKeyDir);
        gsHairShadowFloor = computeHairOnOpaqueShadowFloor(p, initDomDir, envRotSC);
    }
    GroupMemoryBarrierWithGroupSync();

    uint tile8Total = ((f.width + 7u) / 8u) * ((f.height + 7u) / 8u);
    uint packedTile = kStrandSpecShallowTile
        ? p.tileList.load(3u * tile8Total + gid.x)
        : p.tileList.load(gid.x);
    uint3 tid = uint3(uint2(packedTile & 0xffffu, packedTile >> 16u) * 8u + gtid.xy, 0u);
#if METALLIC_HAIR_NEURAL_ENABLED
    bool inBounds = (tid.x < f.width && tid.y < f.height);
    uint4 counts = inBounds ? resolveUniform(p.counts)[tid.xy] : uint4(0u);
#else
    if (tid.x >= f.width || tid.y >= f.height) { return; }
    uint4 counts = resolveUniform(p.counts)[tid.xy];
#endif
    float3 result = 0;
    float transmission = 1.0;
    float2 primaryMotionUv = float2(0.0, 0.0);
    float primaryHairDepth = f.camera.forwardFar.w;
    bool hasDominantLayer = false;
    StrandRcPixelCache rcPixelCache = (StrandRcPixelCache)0;

#if METALLIC_HAIR_NEURAL_ENABLED
    float opaqueViewZ = inBounds ? resolveStrandOpaqueViewZ(p, f, tid.xy) : f.camera.forwardFar.w;
    bool hasOpaqueGeometry = inBounds && (p.hasOpaqueDepth != 0u) && (opaqueViewZ < f.camera.forwardFar.w * 0.985);
    uint pixelTotal = f.width * f.height;
    uint pixelIdx = inBounds ? (tid.y * f.width + tid.x) : 0u;

    // Layer-0 outputs written immediately on layer == 0u (or here if counts.x == 0u), freeing 8 live VGPRs across the loop!
    if (inBounds && counts.x == 0u) {
        resolveUniform(p.motion)[tid.xy] = float4(0.0);
        resolveUniform(p.identity)[tid.xy] = uint4(0xffffffffu, 0xffffffffu, 0u, 0u);
    }
#else
    float opaqueViewZ = resolveStrandOpaqueViewZ(p, f, tid.xy);
    bool hasOpaqueGeometry = (p.hasOpaqueDepth != 0u) && (opaqueViewZ < f.camera.forwardFar.w * 0.985);
    uint pixelTotal = f.width * f.height;
    uint pixelIdx = tid.y * f.width + tid.x;

    // Layer-0 outputs written immediately on layer == 0u (or here if counts.x == 0u), freeing 8 live VGPRs across the loop!
    if (counts.x == 0u) {
        resolveUniform(p.motion)[tid.xy] = float4(0.0);
        resolveUniform(p.identity)[tid.xy] = uint4(0xffffffffu, 0xffffffffu, 0u, 0u);
    }
#endif

    // Pre-sample view-aligned backlit envTT ONCE per pixel (dirTT ~ -wo, nearly strand-invariant across all 8 layers!).
    uint2 pixelEnvTTH = uint2(0u);
    bool hasPixelEnvTT = false;
    if (!kStrandSpecHasLumenGi && p.hasEnvIBL != 0u && p.envParams.x > 0.0 && counts.x > 0u) {
        float3 camRayDir = strandCameraRayDirection(f.camera, tid.xy, uint2(f.width, f.height));
        // Representative backlit roughness for prefiltered TT lookup (~0.50 covers typical hair/fur roughness range).
        pixelEnvTTH = packStrandHalf3(sampleStrandEnvSpecularSC(p, camRayDir, 0.50, envRotSC, false));
        hasPixelEnvTT = true;
    }

    bool useDom = kStrandSpecUseDom && (p.hasDomInputs != 0u) && (f.hasDom != 0u) &&
        (p.shadowMode == 1u || (p.shadowMode == 0u && f.segmentCount > 64u));

    // Compact per-pixel multi-light DOM + OpaqueHeadShadow caches (low VGPR footprint).
    float cachedDomDepth = -1e9;
    float4 cachedDomOptDepth = float4(0.0);
    uint cachedDomValidMask = 0u;
    bool cachedDomFromFront = true;
    float cachedHeadDepth = -1e9;
    uint cachedHeadVisPacked = 0xffffffffu;
    uint cachedHeadValidMask = 0u;

#if METALLIC_HAIR_NEURAL_ENABLED
    float multiScatterStrength = saturate(p.groomShading.x);
    float rootAO = saturate(p.groomShading.y);
    float strandVarAmp = saturate(p.groomShading.z);
    float shadowDensity = max(p.groomShading.w, 0.01);
    float opaqueHeadShadowStrength = saturate(p.contactShadowParams.x);
    float scalpContactAOStrength = saturate(p.contactShadowParams.z);
    float opaqueShadowBias = max(p.contactShadowParams.w, 0.002);
    float3 keyDir = safeNormalize(p.light.xyz, float3(0, 0, 1));
    float3 rimDir = safeNormalize(p.rimLight.xyz, float3(-0.6, 0.5, -0.8));
    float3 domLightDir = safeNormalize(-gsDomViews[0].fwdHalfZ.xyz, keyDir);
    static const float3 kAmbientFillDir = float3(-0.57735027, 0.57735027, 0.57735027);

    uint primarySceneLightIdx = 0xffffffffu;
    uint secondarySceneLightIdx = 0xffffffffu;
    if (kStrandSpecHasSceneLights && activeSceneLights > 0u) {
        for (uint li = 0u; li < activeSceneLights; ++li) {
            float slotRaw = (li < kStrandGsMaxLights)
                ? gsPreparedLights[li].meta.z
                : p.sceneLights.load(li).spotOrHalfWidth.w;
            uint slotIdx = uint(round(slotRaw));
            if (slotIdx == 1u && primarySceneLightIdx == 0xffffffffu) {
                primarySceneLightIdx = li;
            } else if (slotIdx == 2u && secondarySceneLightIdx == 0xffffffffu) {
                secondarySceneLightIdx = li;
            }
        }
        if (primarySceneLightIdx == 0xffffffffu) {
            primarySceneLightIdx = 0u;
        }
        if (secondarySceneLightIdx == 0xffffffffu && activeSceneLights > 1u) {
            for (uint li = 0u; li < activeSceneLights; ++li) {
                if (li != primarySceneLightIdx) {
                    secondarySceneLightIdx = li;
                    break;
                }
            }
        }
    }

    float uvX = (float(tid.x) + 0.5) / max(float(f.width), 1.0);
    bool neuralWeightsReady = (p.neuralFlags & 1u) != 0u;
    uint neuralSchemaVersion = (p.neuralFlags >> 4u) & 0xFu;
    if (neuralSchemaVersion < 2u) { neuralSchemaVersion = 2u; }
    bool neuralIsV4 = (neuralSchemaVersion >= 4u);
    bool neuralEnableRimMs = (p.neuralFlags & 8u) != 0u;
    bool neuralHasVolumeMask = (p.neuralFlags & 256u) != 0u;
    bool neuralUseLssShadow = (p.neuralFlags & 512u) != 0u;
    bool neuralHasLssAuxRim = (p.neuralFlags & 1024u) != 0u;
    bool wantNeural = inBounds && neuralWeightsReady &&
        (p.neuralMode == 1u || (p.neuralMode == 2u && uvX >= p.neuralParams.x) || (p.neuralDebugView >= 4u && p.neuralDebugView <= 7u));
    bool wantDualForDiff = inBounds && neuralWeightsReady && (p.neuralDebugView == 6u);
    float dNearWorld = 0.08 * max(f.optBoundsMinCharD.w, 0.05);
    float domTauScale = max(p.neuralParams.y, 0.05);
    float neuralMsScale = max(p.envScatterParams.z, 0.0);
    float neuralEnvScale = max(p.envScatterParams.w, 0.0);

    bool hasCachedNeural = false;
    bool hasCachedRimNeural = false;
    float frontHairDepth = f.camera.forwardFar.w;
    float cachedNeuralDepth = -1e9;
    float3 cachedNeuralTangent = float3(0.0, 1.0, 0.0);
    uint cachedNeuralMatId = 0xffffffffu;
    float cachedDomOptNear0 = 0.0;
    float cachedSignedBackTrans = 0.0;
    float cachedBackBodyBlock = 0.0;
    float3 cachedNeuralRimPhiMs = float3(0.0);
    Metallic.Hair.HairNeuralMlpOutput cachedNeuralOut = (Metallic.Hair.HairNeuralMlpOutput)0;
    float3 dualCompareAccum = float3(0.0);
    float3 debugAccum = float3(0.0);

    uint layerLimit = kStrandSpecShallowTile ? min(counts.x, 2u) : counts.x;
    uint activeLayers = inBounds ? layerLimit : 0u;
    uint maxWaveLayers = WaveActiveMax(activeLayers);
    for (uint layer = 0u; layer < maxWaveLayers; ++layer) {
        bool laneActive = inBounds && (layer < activeLayers) && (transmission >= 0.015);
        if (laneActive && !kStrandSpecShallowTile && ((layer >= 3u && transmission < 0.035) || (layer >= 4u && transmission < 0.05))) {
            float tailScale = rcp(max(1.0 - transmission, 1e-4));
            result *= tailScale;
            dualCompareAccum *= tailScale;
            debugAccum *= tailScale;
            transmission = 0.0;
            laneActive = false;
        }
        if (!WaveActiveAnyTrue(laneActive)) {
            break;
        }

        StrandVisibilityRecord r = (StrandVisibilityRecord)0;
        StrandSegmentHot s = (StrandSegmentHot)0;
        float rU = 0.0;
        float rCoverage = 0.0;
        float2 hRange = float2(-1.0, 1.0);
        float u = 0.0;
        float3 posWS = float3(0.0);
        float3 tangentWS = float3(0.0, -1.0, 0.0);
        float3 normalWS = float3(0.0, 0.0, 1.0);
        float3 wo = float3(0.0, 0.0, 1.0);
        RTXCRHairMaterialParameters fiberParams = (RTXCRHairMaterialParameters)0;
        float4 matPre0 = float4(0.0);
        float4 matPre1 = float4(0.0);
        bool frontLayerDetail = false;
        bool reuseDomCache = false;
        bool reuseHeadCache = false;
        float layerWeight = 0.0;
        float directShadow = 1.0;
        float opticalDepthHair = 0.0;
        float opticalDepthNearHair = 0.0;
        Metallic.RTXCR.HairMaterialData hairData = (Metallic.RTXCR.HairMaterialData)0;
        float cuticleAngleDeg = 2.0;
        float dyeWeight = 0.0;
        float3 sigmaA = float3(0.0);
        bool pureColorAbsorption = false;
        DualScatterLayerPrecomp dualPre = (DualScatterLayerPrecomp)0;
        float tauScaled = 0.0;
        float3 dualScatterTrans = float3(1.0);
        float opaqueHeadVis = 1.0;
        float keyHeadVisDirect = 1.0;
        float keyDirectVis = 1.0;
        float rootTipAo = 1.0;
        float scalpContactFactor = 1.0;
        float rootOcclusion = 1.0;
        float iblOcclusion = 1.0;
        float neuralTauLight = 0.0;
        float neuralTauNear = 0.0;
        float neuralTauKeyFeat = 0.0;
        float neuralTauNearFeat = 0.0;
        float neuralSignedLightKey = 0.0;
        float neuralSignedBackTrans = 0.0;
        float neuralBackBodyBlock = 0.0;
        float neuralTauUp = 0.0;
        float neuralTauDown = 0.0;
        float neuralTauAvg = 0.0;
        float neuralMacroSkyVis = 1.0;
        float neuralEnclosedArch = 0.0;
        float3 neuralKeyDir = domLightDir;
        float3 neuralRimDir = rimDir;
        bool hasSecondaryNeuralLight = false;
        bool needNeuralEval = false;
        bool needRimNeuralEval = false;
        float lssVisFillSs = -1.0;

        if (laneActive) {
            r = p.records.load(layer * pixelTotal + pixelIdx);
            if (layer == 0u) { frontHairDepth = r.depth; }
            s = p.segmentsHot.load(r.segment);
            float3 segNormal = ((s.identity.w & kStrandOctNormalValidBit) != 0u)
                ? unpackStrandOctNormal(s.identity.w)
                : p.segmentsCold.load(r.segment).normal.xyz;
            rU = unpackStrandU(r.uCoverage);
            rCoverage = unpackStrandCoverage(r.uCoverage);
            hRange = unpackStrandHRange(r.hRange);
            u = lerp(s.params.x, s.params.y, rU);
            if (layer + 1u < counts.x || counts.y == 0u) {
                rCoverage *= lerp(0.56, 1.0, smoothstep(0.0, 0.065, u));
            }
            float3 a = strandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
            float3 b = strandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);

            posWS = lerp(a, b, rU);
            tangentWS = safeNormalize(b - a, float3(0, 1, 0));
            normalWS = safeNormalize(
                segNormal - tangentWS * dot(segNormal, tangentWS),
                safeNormalize(cross(tangentWS, float3(1, 0, 0)), float3(0, 0, 1)));
            wo = safeNormalize(f.camera.eyeNear.xyz - posWS, normalWS);

            if (s.identity.z < matCount) {
                fiberParams = gsFiberMaterials[s.identity.z];
                matPre0 = gsMatPrecomp0[s.identity.z];
                matPre1 = gsMatPrecomp1[s.identity.z];
            } else {
                fiberParams = sceneFiberParameters(p.materials.load(s.identity.z));
                computeStrandMaterialPrecomp(fiberParams, matPre0, matPre1);
            }
            if (strandVarAmp > 0.0) {
                float strandRand = s.params.w;
                float delta = (strandRand - 0.5) * 2.0 * strandVarAmp;
                float melaninSpan = 0.004 + 0.24 * fiberParams.melanin.x * (1.0 - fiberParams.melanin.x);
                float roughSpan = 0.012 + 0.18 * fiberParams.roughnessIOR.x;
                fiberParams.melanin.x = saturate(fiberParams.melanin.x + delta * melaninSpan);
                fiberParams.roughnessIOR.x = clamp(fiberParams.roughnessIOR.x + delta * roughSpan, 0.04, 0.95);
                float dyeVarWeight = saturate(fiberParams.diffuseTint.w);
                if (dyeVarWeight > 1e-4) {
                    fiberParams.baseColor.rgb = clamp(
                        fiberParams.baseColor.rgb * (1.0 + delta * 0.16 * dyeVarWeight),
                        float3(0.002), float3(0.98));
                }
            }

            frontLayerDetail = kStrandSpecShallowTile || (layer == 0u) || (transmission > 0.45);
            float domCacheTol = cachedDomFromFront ? 0.0015 : 0.008;
            reuseDomCache = (layer > 0u) && (cachedDomValidMask != 0u) && (abs(r.depth - cachedDomDepth) < domCacheTol);
            if (!reuseDomCache) {
                cachedDomDepth = r.depth;
                cachedDomValidMask = 0u;
                cachedDomFromFront = (layer == 0u);
            }
            reuseHeadCache = (layer > 0u) && (cachedHeadValidMask != 0u) && (abs(r.depth - cachedHeadDepth) < 0.012);
            if (!reuseHeadCache) {
                cachedHeadDepth = r.depth;
                cachedHeadValidMask = 0u;
            }
            layerWeight = transmission * rCoverage;

            bool needDom0 = (p.shadows != 0u) && useDom && !(reuseDomCache && ((cachedDomValidMask & 1u) != 0u));
            bool needHead0 = (p.shadows != 0u) && (p.hasOpaqueDom != 0u && f.hasDom != 0u && opaqueHeadShadowStrength > 0.0) &&
                !(reuseHeadCache && ((cachedHeadValidMask & 1u) != 0u));
            StrandDomView dom0 = gsDomViews[0];
            float3 domCoord = (needDom0 || needHead0) ? projectToDomView(posWS, dom0) : float3(0.0);

            if (p.shadows != 0u) {
                if (useDom) {
                    if (!needDom0) {
                        opticalDepthHair = cachedDomOptDepth.x;
                        opticalDepthNearHair = cachedDomOptNear0;
                    } else {
                        float dzSlab0 = max(dom0.originSlab.w, 1e-4);
                        if (frontLayerDetail) {
                            sampleDomTauLightAndNearAtDirect(
                                p, f.domResolution, dzSlab0, 0u, domCoord, dNearWorld,
                                opticalDepthHair, opticalDepthNearHair);
                        } else {
                            sampleDomTauLightAndNearNearestDirect(
                                p, f.domResolution, dzSlab0, 0u, domCoord, dNearWorld,
                                opticalDepthHair, opticalDepthNearHair);
                        }
                        cachedDomOptDepth.x = opticalDepthHair;
                        cachedDomOptNear0 = opticalDepthNearHair;
                        cachedDomValidMask |= 1u;
                    }
                    directShadow = exp(-opticalDepthHair * shadowDensity);
                } else if (!kStrandSpecUseDom) {
                    directShadow = strandAnalyticShadow(p, f, posWS, keyDir, s.identity.x);
                    opticalDepthHair = -log(max(directShadow, 1e-4)) / max(shadowDensity, 1e-4);
                    opticalDepthNearHair = opticalDepthHair;
                }
            }

            hairData = makeRTXCRHairMaterial(fiberParams);
            cuticleAngleDeg = hairData.cuticleAngleInDegrees;
            dyeWeight = saturate(fiberParams.diffuseTint.w);
            if (fiberParams.melanin.w > 1.5) {
                sigmaA = Metallic.RTXCR.absorptionCoefficientFromMelanin(
                    hairData.melanin, hairData.melaninRedness);
            } else if (dyeWeight >= 0.9999) {
                pureColorAbsorption = true;
                float3 sqrtSigmaA = log(max(hairData.baseColor, float3(0.002))) / matPre0.w;
                sigmaA = sqrtSigmaA * sqrtSigmaA;
            } else {
                float3 sigmaAMelanin = Metallic.RTXCR.absorptionCoefficientFromMelaninNormalized(
                    hairData.melanin, hairData.melaninRedness);
                if (dyeWeight > 1e-4) {
                    float3 sqrtSigmaA = log(max(hairData.baseColor, float3(0.002))) / matPre0.w;
                    sigmaA = lerp(sigmaAMelanin, sqrtSigmaA * sqrtSigmaA, dyeWeight);
                } else {
                    sigmaA = sigmaAMelanin;
                }
            }
            dualPre = prepareDualScatterLayer(hairData, sigmaA, pureColorAbsorption, matPre0, tangentWS, normalWS, wo);
            tauScaled = max(opticalDepthHair * shadowDensity, 0.0);
            float sqrtTau = sqrt(tauScaled);
            dualScatterTrans = exp(dualPre.logForwardAlbedo * sqrtTau);

            bool headWithinNear = false;
            if (p.shadows != 0u && p.hasOpaqueDom != 0u && f.hasDom != 0u && opaqueHeadShadowStrength > 0.0) {
                if (!needHead0) {
                    opaqueHeadVis = float(cachedHeadVisPacked & 0xffu) * (1.0 / 255.0);
                    headWithinNear = (opaqueHeadVis < 0.98);
                } else {
                    opaqueHeadVis = frontLayerDetail
                        ? sampleOpaqueDomShadowBilinearDirect(p, f.domResolution, 0u, dom0.fwdHalfZ.w, domCoord, opaqueShadowBias)
                        : sampleOpaqueDomShadowNearestDirect(p, f.domResolution, 0u, dom0.fwdHalfZ.w, domCoord, opaqueShadowBias);
                    cachedHeadVisPacked = (cachedHeadVisPacked & 0xffffff00u) | uint(round(saturate(opaqueHeadVis) * 255.0));
                    cachedHeadValidMask |= 1u;
                    if (opaqueHeadVis < 0.999) {
                        headWithinNear = isOpaqueDomHeadWithinNear(
                            p, f.domResolution, 0u, dom0.fwdHalfZ.w, domCoord, opaqueShadowBias, dNearWorld);
                    }
                }
            }
            keyHeadVisDirect = lerp(1.0, opaqueHeadVis, opaqueHeadShadowStrength);
            keyDirectVis = directShadow * keyHeadVisDirect;

            rootTipAo = lerp(1.0 - rootAO, 1.0, smoothstep(0.0, 0.35, u));
            scalpContactFactor = 1.0;
            if (hasOpaqueGeometry && scalpContactAOStrength > 0.0) {
                float distToSkin = max(opaqueViewZ - r.depth, 0.0);
                float nearSkin = 1.0 - smoothstep(0.002, 0.055, distToSkin);
                float hairlineWeight = 0.45 + 0.55 * (1.0 - smoothstep(0.0, 0.40, u));
                scalpContactFactor = 1.0 - scalpContactAOStrength * nearSkin * hairlineWeight;
            }
            rootOcclusion = rootTipAo * scalpContactFactor;
            iblOcclusion = rootOcclusion * lerp(1.0, 0.58 + 0.42 * opaqueHeadVis, opaqueHeadShadowStrength);

            // Reconstruct neural optical features (tauLight, tauNear, tauUp, tauDown, tauAvg,
            // signedBackTrans for Schema v3/v4, and signedLightTrans / LinF5 for Schema v4.2).
            sampleStrandOpticalContextLut(p, f, posWS, neuralTauUp, neuralTauDown, neuralTauAvg, neuralMacroSkyVis);
            neuralEnclosedArch = saturate((0.92 - neuralMacroSkyVis) * 2.0);
            if (neuralUseLssShadow && p.shadows != 0u) {
                uint lssLayer = (layer == 0u) ? 0u : ((abs(r.depth - frontHairDepth) > 0.006) ? 1u : 0u);
                float4 lssKeyEnc = resolveUniform(p.lssKeyTex).Load(int4(tid.xy, int(lssLayer), 0));
                float lssVisKeySs = 1.0;
                Metallic.Hair.decodeHairLssTupleLinF5(
                    lssKeyEnc, neuralIsV4,
                    lssVisKeySs, neuralTauKeyFeat, neuralTauNearFeat, neuralSignedLightKey, neuralTauLight);
                neuralTauNear = neuralTauNearFeat;
                keyDirectVis = lssVisKeySs;
                directShadow = lssVisKeySs;
                opticalDepthHair = neuralTauLight;
                tauScaled = max(opticalDepthHair * shadowDensity, 0.0);
                dualScatterTrans = exp(dualPre.logForwardAlbedo * sqrt(tauScaled));
                if (neuralHasLssAuxRim) {
                    float4 lssRimEnc = resolveUniform(p.lssAuxTex).Load(int4(tid.xy, 0, 0));
                    lssVisFillSs = saturate(lssRimEnc.x);
                }
            } else if (neuralIsV4) {
                float tauHairDom = max(opticalDepthHair, 0.0) * domTauScale;
                float tauNearDom = max(opticalDepthNearHair, 0.0) * domTauScale;
                float headFrac = (p.shadows != 0u && opaqueHeadShadowStrength > 0.0)
                    ? saturate((1.0 - opaqueHeadVis) * opaqueHeadShadowStrength * (1.0 - neuralEnclosedArch))
                    : 0.0;
                float log1pOpen = log(1.0 + tauHairDom);
                float log1pHead = log(1.0 + tauHairDom + 12.0);
                neuralTauKeyFeat = clamp(exp(lerp(log1pOpen, log1pHead, headFrac)) - 1.0, 0.0, 24.0);
                neuralTauNearFeat = min(tauNearDom, 12.0);
                float tExp = exp2(-min(tauHairDom, 12.0) * Metallic.Hair.kHairNeuralLog2E);
                neuralSignedLightKey = lerp(tExp, -(0.5 + 0.5 * tExp), headFrac);
                neuralTauLight = min(tauHairDom + 12.0 * headFrac, 24.0);
                neuralTauNear = neuralTauNearFeat;
            } else {
                float headTau = (p.shadows != 0u && opaqueHeadShadowStrength > 0.0 && opaqueHeadVis < 0.999)
                    ? (-log(max(opaqueHeadVis, 6.1442124e-6)) * opaqueHeadShadowStrength * (1.0 - neuralEnclosedArch))
                    : 0.0;
                neuralTauLight = min(max(opticalDepthHair, 0.0) * domTauScale + headTau, 24.0);
                neuralTauNear = min(max(opticalDepthNearHair, 0.0) * domTauScale + (headWithinNear ? headTau : 0.0), 12.0);
                neuralTauKeyFeat = neuralTauLight;
                neuralTauNearFeat = neuralTauNear;
                neuralSignedLightKey = 0.0;
            }

            // Resolve primary key light direction (and optional secondary/rim light) for MLP queries.
            if (primarySceneLightIdx != 0xffffffffu) {
                float3 pkDir, pkIllum;
                bool pkOk;
                if (primarySceneLightIdx < kStrandGsMaxLights) {
                    float pkSlot, pkSw;
                    pkOk = sampleStrandSharedLight(primarySceneLightIdx, posWS, pkDir, pkIllum, pkSlot, pkSw);
                } else {
                    StrandPreparedLight pkPl = prepareStrandSceneLight(p.sceneLights.load(primarySceneLightIdx), sceneLightScale);
                    pkOk = sampleStrandPreparedLight(pkPl, posWS, pkDir, pkIllum);
                }
                if (pkOk) {
                    neuralKeyDir = pkDir;
                }
                if (secondarySceneLightIdx != 0xffffffffu) {
                    float3 skDir, skIllum;
                    bool skOk;
                    if (secondarySceneLightIdx < kStrandGsMaxLights) {
                        float skSlot, skSw;
                        skOk = sampleStrandSharedLight(secondarySceneLightIdx, posWS, skDir, skIllum, skSlot, skSw);
                    } else {
                        StrandPreparedLight skPl = prepareStrandSceneLight(p.sceneLights.load(secondarySceneLightIdx), sceneLightScale);
                        skOk = sampleStrandPreparedLight(skPl, posWS, skDir, skIllum);
                    }
                    if (skOk && any(skIllum > float3(1e-4))) {
                        neuralRimDir = skDir;
                        hasSecondaryNeuralLight = true;
                    }
                }
            } else if (kStrandSpecHasFixedLights) {
                if (p.light.w > 0.0) {
                    neuralKeyDir = keyDir;
                }
                if (p.rimLight.w > 0.0) {
                    neuralRimDir = rimDir;
                    hasSecondaryNeuralLight = true;
                }
            }

            if (wantNeural) {
                if (p.neuralLayerStrategy == 1u) {
                    needNeuralEval = true;
                } else if (p.neuralLayerStrategy == 2u) {
                    needNeuralEval = !hasCachedNeural;
                } else {
                    bool depthChanged = abs(r.depth - cachedNeuralDepth) > 0.008;
                    bool tangentChanged = abs(dot(tangentWS, cachedNeuralTangent)) < 0.90;
                    bool matChanged = (s.identity.z != cachedNeuralMatId);
                    needNeuralEval = !hasCachedNeural ||
                        ((transmission >= 0.18) && (depthChanged || tangentChanged || matChanged));
                }
                if (needNeuralEval && neuralSchemaVersion >= 3u && neuralHasVolumeMask &&
                    p.hasOpticalContext != 0u && f.optBoundsInvExtentFlag.w > 0.5) {
                    float tauBackSky, tauBackHead, tauBackNear, headAlphaBack, tHeadBack;
                    Metallic.Hair.traceHairVolumeOpticalDepth(
                        posWS, -wo,
                        f.optBoundsMinCharD.xyz, f.optBoundsInvExtentFlag.xyz, f.optBoundsMinCharD.w,
                        max(p.neuralParams.z, 0.05),
                        resolveUniform(p.opticalVolumeMask), resolveUniform(p.opticalContextSampler),
                        tauBackSky, tauBackHead, tauBackNear, headAlphaBack, tHeadBack);
                    float charD = max(f.optBoundsMinCharD.w, 0.1);
                    float headDistW = 1.0 - smoothstep(0.07 * charD, 0.17 * charD, tHeadBack);
                    float tSky = exp2(-min(tauBackSky, 12.0) * Metallic.Hair.kHairNeuralLog2E);
                    float tHead = exp2(-min(tauBackHead, 12.0) * Metallic.Hair.kHairNeuralLog2E);
                    neuralSignedBackTrans = lerp(tSky, -tHead * headDistW, headAlphaBack);
                    neuralBackBodyBlock = headAlphaBack;
                }
                needRimNeuralEval = needNeuralEval && neuralEnableRimMs && hasSecondaryNeuralLight;
            }
        }

        // STRICTLY WARP-UNIFORM MLP INVOCATION #1 (mandatory for VK_NV_cooperative_vector): Key + Env MS.
        float3 cachedEvalTransRgb = float3(0.0);
        bool cachedEvalOffManifold = false;
        if (WaveActiveAnyTrue(needNeuralEval)) {
            float features[16];
            float3 transRgb = float3(0.0);
            bool isOffManifold = false;
            bool isFullGamutWeights = (p.neuralFlags & 4u) != 0u;
            if (needNeuralEval) {
                transRgb = exp2(-2.0 * max(sigmaA, float3(0.0)) * 1.44269504);
                bool isAuthoredFarField = fiberParams.baseColor.w > 1.5;
                float ffDiffuseWeight = isAuthoredFarField ? saturate(fiberParams.melanin.z) : 0.0;
                if (ffDiffuseWeight > 1e-4) {
                    float fCyl = lerp(dualPre.f0, 0.16, 0.35);
                    float3 diffTint = saturate(fiberParams.diffuseTint.rgb);
                    float3 diffEquivTrans = (diffTint - float3(fCyl)) / max(1.0 - fCyl, 1e-4);
                    transRgb = saturate((1.0 - ffDiffuseWeight) * transRgb + ffDiffuseWeight * diffEquivTrans);
                }
                isOffManifold = !isFullGamutWeights && !Metallic.Hair.isHairTransOnMelaninManifold(transRgb);
                cachedEvalTransRgb = transRgb;
                cachedEvalOffManifold = isOffManifold;
                float3 queryTrans0 = isOffManifold
                    ? Metallic.Hair.projectScalarTransToEumelanin(transRgb.x)
                    : transRgb;
                Metallic.Hair.buildHairNeuralFeaturesV4(
                    tangentWS, wo, neuralKeyDir,
                    neuralSignedBackTrans, neuralSignedLightKey,
                    neuralTauKeyFeat, neuralTauNearFeat,
                    neuralTauUp, neuralTauDown, neuralTauAvg,
                    queryTrans0, dualPre.betaM, dualPre.betaN,
                    neuralSchemaVersion, features);
            } else {
                [unroll] for (uint fi = 0u; fi < 16u; ++fi) {
                    features[fi] = 0.0;
                }
            }

            float mlpLogits0[8];
            Metallic.Hair.evaluateHairNeuralMlpRaw(
                features,
                resolveUniform(p.neuralWeightBuffer),
                p.neuralWeightOffsets0,
                p.neuralWeightOffsets1,
                p.neuralBiasOffsets0,
                p.neuralBiasOffsets1,
                mlpLogits0);

            float offPhiR = 0.0, offPsiR = 0.0, offRUpR = 0.5, offREnvSsR = 0.5;
            if (needNeuralEval) {
                if (isOffManifold) {
                    Metallic.Hair.decodeHairNeuralChannel0(
                        mlpLogits0, p.neuralDecodeParams, offPhiR, offPsiR, offRUpR, offREnvSsR);
                } else {
                    cachedNeuralOut = Metallic.Hair.decodeHairNeuralOutput(mlpLogits0, p.neuralDecodeParams);
                }
            }

            // Off-manifold dyed/silver hair: exact wavelength-independent G and B evaluation on the
            // eumelanin manifold (zero overhead on natural melanin hair where WaveActiveAnyTrue is false).
            if (WaveActiveAnyTrue(isOffManifold)) {
                float3 qG = isOffManifold ? Metallic.Hair.projectScalarTransToEumelanin(transRgb.y) : float3(0.0);
                features[11] = qG.x;
                features[12] = qG.y;
                features[13] = qG.z;
                float mlpLogits1[8];
                Metallic.Hair.evaluateHairNeuralMlpRaw(
                    features,
                    resolveUniform(p.neuralWeightBuffer),
                    p.neuralWeightOffsets0,
                    p.neuralWeightOffsets1,
                    p.neuralBiasOffsets0,
                    p.neuralBiasOffsets1,
                    mlpLogits1);

                float3 qB = isOffManifold ? Metallic.Hair.projectScalarTransToEumelanin(transRgb.z) : float3(0.0);
                features[11] = qB.x;
                features[12] = qB.y;
                features[13] = qB.z;
                float mlpLogits2[8];
                Metallic.Hair.evaluateHairNeuralMlpRaw(
                    features,
                    resolveUniform(p.neuralWeightBuffer),
                    p.neuralWeightOffsets0,
                    p.neuralWeightOffsets1,
                    p.neuralBiasOffsets0,
                    p.neuralBiasOffsets1,
                    mlpLogits2);

                if (isOffManifold) {
                    float offPhiG, offPsiG, offRUpG, offREnvSsG;
                    float offPhiB, offPsiB, offRUpB, offREnvSsB;
                    Metallic.Hair.decodeHairNeuralChannel0(
                        mlpLogits1, p.neuralDecodeParams, offPhiG, offPsiG, offRUpG, offREnvSsG);
                    Metallic.Hair.decodeHairNeuralChannel0(
                        mlpLogits2, p.neuralDecodeParams, offPhiB, offPsiB, offRUpB, offREnvSsB);
                    cachedNeuralOut.phiMs = float3(offPhiR, offPhiG, offPhiB);
                    cachedNeuralOut.psiEnv = float3(offPsiR, offPsiG, offPsiB);
                    float wSum = max(offPsiR + offPsiG + offPsiB, 1e-5);
                    cachedNeuralOut.rUp = (offPsiR * offRUpR + offPsiG * offRUpG + offPsiB * offRUpB) / wSum;
                    cachedNeuralOut.rEnvSs = (offPsiR * offREnvSsR + offPsiG * offREnvSsG + offPsiB * offREnvSsB) / wSum;
                }
            }

            if (needNeuralEval) {
                cachedNeuralDepth = r.depth;
                cachedNeuralTangent = tangentWS;
                cachedNeuralMatId = s.identity.z;
                cachedSignedBackTrans = neuralSignedBackTrans;
                cachedBackBodyBlock = neuralBackBodyBlock;
                hasCachedNeural = true;
            }
        }

        // STRICTLY WARP-UNIFORM MLP INVOCATION #2 (§7.4): Optional Secondary/Rim Neural MS Pass.
        if (WaveActiveAnyTrue(needRimNeuralEval)) {
            float rimFeat[16];
            if (needRimNeuralEval) {
                float tauRimFeat = neuralTauAvg;
                float tauRimNearFeat = 0.0;
                float signedLightRim = 0.0;
                if (neuralUseLssShadow && neuralHasLssAuxRim) {
                    float4 lssRimEnc = resolveUniform(p.lssAuxTex).Load(int4(tid.xy, 0, 0));
                    float dummyVis = 1.0, dummyDbg = 0.0;
                    Metallic.Hair.decodeHairLssTupleLinF5(
                        lssRimEnc, neuralIsV4,
                        dummyVis, tauRimFeat, tauRimNearFeat, signedLightRim, dummyDbg);
                } else if (neuralHasVolumeMask && p.hasOpticalContext != 0u && f.optBoundsInvExtentFlag.w > 0.5) {
                    float tauRimSky, tauRimHead, tauRimNearRaw, headAlphaRim, tHeadRim;
                    Metallic.Hair.traceHairVolumeOpticalDepth(
                        posWS, neuralRimDir,
                        f.optBoundsMinCharD.xyz, f.optBoundsInvExtentFlag.xyz, f.optBoundsMinCharD.w,
                        max(p.neuralParams.z, 0.05),
                        resolveUniform(p.opticalVolumeMask), resolveUniform(p.opticalContextSampler),
                        tauRimSky, tauRimHead, tauRimNearRaw, headAlphaRim, tHeadRim);
                    float charD = max(f.optBoundsMinCharD.w, 0.1);
                    float tauRimBase = lerp(tauRimSky, tauRimHead, headAlphaRim);
                    float tauRimTot = min(tauRimBase + 12.0 * headAlphaRim, 24.0);
                    if (neuralIsV4) {
                        float log1pOpen = log(1.0 + tauRimBase);
                        float log1pHead = log(1.0 + tauRimBase + 12.0);
                        tauRimFeat = clamp(exp(lerp(log1pOpen, log1pHead, headAlphaRim)) - 1.0, 0.0, 24.0);
                        tauRimNearFeat = min(tauRimNearRaw, 12.0);
                        float tSky = exp2(-min(tauRimSky, 12.0) * Metallic.Hair.kHairNeuralLog2E);
                        float tHead = exp2(-min(tauRimHead, 12.0) * Metallic.Hair.kHairNeuralLog2E);
                        signedLightRim = lerp(tSky, -(0.5 + 0.5 * tHead), headAlphaRim);
                    } else {
                        tauRimFeat = tauRimTot;
                        float nearHeadW = headAlphaRim * saturate((0.08 * charD - tHeadRim) / max(0.02 * charD, 1e-4));
                        tauRimNearFeat = min(tauRimNearRaw + 12.0 * nearHeadW, 12.0);
                    }
                } else {
                    float tExp = exp2(-min(neuralTauAvg, 12.0) * Metallic.Hair.kHairNeuralLog2E);
                    signedLightRim = tExp;
                }
                float3 queryTransRim = cachedEvalOffManifold
                    ? Metallic.Hair.projectScalarTransToEumelanin(cachedEvalTransRgb.x)
                    : cachedEvalTransRgb;
                Metallic.Hair.buildHairNeuralFeaturesV4(
                    tangentWS, wo, neuralRimDir,
                    neuralSignedBackTrans, signedLightRim,
                    tauRimFeat, tauRimNearFeat,
                    neuralTauUp, neuralTauDown, neuralTauAvg,
                    queryTransRim, dualPre.betaM, dualPre.betaN,
                    neuralSchemaVersion, rimFeat);
            } else {
                [unroll] for (uint fi = 0u; fi < 16u; ++fi) {
                    rimFeat[fi] = 0.0;
                }
            }

            float rimLogits0[8];
            Metallic.Hair.evaluateHairNeuralMlpRaw(
                rimFeat,
                resolveUniform(p.neuralWeightBuffer),
                p.neuralWeightOffsets0,
                p.neuralWeightOffsets1,
                p.neuralBiasOffsets0,
                p.neuralBiasOffsets1,
                rimLogits0);

            float rimPhiR = 0.0, dummyPsi = 0.0, dummyRu = 0.5, dummyRe = 0.5;
            if (needRimNeuralEval) {
                if (cachedEvalOffManifold) {
                    Metallic.Hair.decodeHairNeuralChannel0(
                        rimLogits0, p.neuralDecodeParams, rimPhiR, dummyPsi, dummyRu, dummyRe);
                } else {
                    cachedNeuralRimPhiMs = Metallic.Hair.decodeHairNeuralOutput(rimLogits0, p.neuralDecodeParams).phiMs;
                }
            }
            bool needRimOff = needRimNeuralEval && cachedEvalOffManifold;
            if (WaveActiveAnyTrue(needRimOff)) {
                float3 qG = needRimOff ? Metallic.Hair.projectScalarTransToEumelanin(cachedEvalTransRgb.y) : float3(0.0);
                rimFeat[11] = qG.x; rimFeat[12] = qG.y; rimFeat[13] = qG.z;
                float rimLogits1[8];
                Metallic.Hair.evaluateHairNeuralMlpRaw(
                    rimFeat, resolveUniform(p.neuralWeightBuffer),
                    p.neuralWeightOffsets0, p.neuralWeightOffsets1,
                    p.neuralBiasOffsets0, p.neuralBiasOffsets1, rimLogits1);
                float3 qB = needRimOff ? Metallic.Hair.projectScalarTransToEumelanin(cachedEvalTransRgb.z) : float3(0.0);
                rimFeat[11] = qB.x; rimFeat[12] = qB.y; rimFeat[13] = qB.z;
                float rimLogits2[8];
                Metallic.Hair.evaluateHairNeuralMlpRaw(
                    rimFeat, resolveUniform(p.neuralWeightBuffer),
                    p.neuralWeightOffsets0, p.neuralWeightOffsets1,
                    p.neuralBiasOffsets0, p.neuralBiasOffsets1, rimLogits2);
                if (needRimOff) {
                    float rimPhiG = 0.0, rimPhiB = 0.0;
                    Metallic.Hair.decodeHairNeuralChannel0(
                        rimLogits1, p.neuralDecodeParams, rimPhiG, dummyPsi, dummyRu, dummyRe);
                    Metallic.Hair.decodeHairNeuralChannel0(
                        rimLogits2, p.neuralDecodeParams, rimPhiB, dummyPsi, dummyRu, dummyRe);
                    cachedNeuralRimPhiMs = float3(rimPhiR, rimPhiG, rimPhiB);
                }
            }
            if (needRimNeuralEval) {
                hasCachedRimNeural = true;
            }
        }

        if (!laneActive) {
            continue;
        }

        float farFieldWeight = 1.0;
        if (kStrandSpecHasNearField) {
            float radius = lerp(s.a.w, s.b.w, rU);
            float camScale = f.camera.rightTan.w > 0.0
                ? max(r.depth, f.camera.eyeNear.w) * f.camera.rightTan.w
                : -f.camera.rightTan.w;
            float pixelRadius = radius * float(f.height) * 0.5 / max(camScale, 1e-8);
            bool authoredFarField = fiberParams.baseColor.w > 1.5;
            farFieldWeight = (p.bcsdfMode == 2u || (authoredFarField && p.bcsdfMode != 1u))
                ? 1.0
                : (p.bcsdfMode == 1u ? 0.0 : (1.0 - smoothstep(0.85, 1.15, pixelRadius)));
        }

        FarFieldLayerPrecomp ffPre = prepareFarFieldLayer(hairData, fiberParams, sigmaA, dualPre, matPre1.w);

        bool nearValid = false;
        Metallic.RTXCR.HairMaterialInteraction nfInteraction = (Metallic.RTXCR.HairMaterialInteraction)0;
        float3x3 nfFrame = (float3x3)0;
        ChiangLayerPrecomp nfPre = (ChiangLayerPrecomp)0;
        float3 radiance = 0;
        float3 dualRadiance = 0;

        if (kStrandSpecHasNearField && farFieldWeight < 1.0) {
            FiberMaterialContext context = (FiberMaterialContext)0;
            context.positionWS = posWS;
            context.tangentWS = tangentWS;
            context.normalWS = normalWS;
            context.bitangentWS = cross(normalWS, tangentWS);
            context.radius = lerp(s.a.w, s.b.w, rU);
            context.strandParameter = u;
            context.flags = kFiberHasRadius | kFiberHasStrandParameter | kFiberHasMaterialCoordinates | kFiberHasCrossSectionOffset;
            float hMid = 0.5 * (hRange.x + hRange.y);
            context.crossSectionOffset = hMid;
            context.materialCoordinates = float2(u, hMid * 0.5 + 0.5);
            let material = evaluateSceneFiberMaterial(fiberParams, context, 1e-16);
            let prepared = material.closure.prepare(wo, TransportMode.Radiance);
            nearValid = prepared.valid;
            nfInteraction = prepared.interaction;
            nfFrame = prepared.frame;
            if (nearValid) {
                if (dyeWeight > 1e-4) {
                    nfInteraction.absorptionCoefficient = sigmaA;
                }
                nfPre = prepareChiangLayerPrecomp(nfInteraction, prepared.woLocal, hRange);
            }
            float3 emiss = (1.0 - farFieldWeight) * material.emission;
            radiance += emiss;
            dualRadiance += emiss;
        }

        bool useFixedKeyNeural = wantNeural && (primarySceneLightIdx == 0xffffffffu);
        if (kStrandSpecHasFixedLights) {
            if (p.light.w > 0.0) {
                float3 keyIllum = float3(p.light.w);
                float lSinThetaI, lCosPhi, lCosThetaD;
                float3 keySs = evaluateHairDirectUnified(
                    keyDir, keyIllum * keyDirectVis, farFieldWeight,
                    nearValid, nfInteraction, nfFrame, nfPre, ffPre, dualPre, tangentWS, wo,
                    layerWeight * keyDirectVis > 0.0005,
                    kStrandSpecShallowTile || (layer == 0u) || (layerWeight * keyDirectVis > 0.045), lSinThetaI, lCosPhi, lCosThetaD);
                float3 keyDual = (!useFixedKeyNeural || wantDualForDiff)
                    ? evaluateHairDualScatteringAngles(
                        dualPre, lSinThetaI, lCosPhi, lCosThetaD, keyIllum, tauScaled, directShadow, dualScatterTrans,
                        opaqueHeadVis, opaqueHeadShadowStrength, multiScatterStrength)
                    : float3(0.0);
                float keyExtOpaqueVis = (p.shadows != 0u && opaqueHeadShadowStrength > 0.0 && neuralEnclosedArch > 1e-4)
                    ? lerp(1.0, lerp(0.05, 1.0, opaqueHeadVis), neuralEnclosedArch)
                    : 1.0;
                float3 keyNeuralMs = useFixedKeyNeural ? (keyIllum * cachedNeuralOut.phiMs * (keyExtOpaqueVis * neuralMsScale)) : keyDual;
                radiance += keySs + keyNeuralMs;
                if (wantDualForDiff) { dualRadiance += keySs + keyDual; }
            }
            if (p.ambientTop.w > 0.0) {
                float aSinThetaI, aCosPhi, aCosThetaD;
                float3 ambDirect = evaluateHairDirectUnified(
                    kAmbientFillDir, (p.ambientTop.rgb * p.ambientTop.w) * rootOcclusion, farFieldWeight,
                    nearValid, nfInteraction, nfFrame, nfPre, ffPre, dualPre, tangentWS, wo,
                    true, kStrandSpecShallowTile || (layer == 0u), aSinThetaI, aCosPhi, aCosThetaD);
                radiance += ambDirect;
                if (wantDualForDiff) { dualRadiance += ambDirect; }
            }
            if (p.rimLight.w > 0.0) {
                float3 rimIllum = float3(p.rimLight.w);
                float rimDirect = (lssVisFillSs >= 0.0) ? lssVisFillSs : lerp(1.0, directShadow, 0.35);
                float rSinThetaI, rCosPhi, rCosThetaD;
                float3 rimSs = evaluateHairDirectUnified(
                    rimDir, rimIllum * rimDirect, farFieldWeight,
                    nearValid, nfInteraction, nfFrame, nfPre, ffPre, dualPre, tangentWS, wo,
                    layerWeight * rimDirect > 0.0005,
                    kStrandSpecShallowTile || (layer == 0u) || (layerWeight * rimDirect > 0.045), rSinThetaI, rCosPhi, rCosThetaD);
                float3 rimDual = evaluateHairDualScatteringAngles(
                    dualPre, rSinThetaI, rCosPhi, rCosThetaD, rimIllum, tauScaled * 0.5, rimDirect,
                    lerp(float3(1.0), dualScatterTrans, 0.70), 1.0, 0.0, multiScatterStrength * 0.75);
                bool useFixedRimNeural = useFixedKeyNeural && neuralEnableRimMs && hasCachedRimNeural;
                float3 rimMs = useFixedRimNeural ? (rimIllum * cachedNeuralRimPhiMs * neuralMsScale) : rimDual;
                radiance += rimSs + rimMs;
                if (wantDualForDiff) { dualRadiance += rimSs + rimDual; }
            }
        }
        if (kStrandSpecHasSceneLights && activeSceneLights > 0u) {
            uint domViews = max(min(f.domViewCount, kStrandMaxDomViews), 1u);
            float directEnergyThresh = frontLayerDetail ? 0.0008 : 0.0018;
            float dualEnergyThresh = frontLayerDetail ? 0.0004 : 0.0012;
            for (uint li = 0u; li < activeSceneLights; ++li) {
                float3 slDir;
                float3 slScaledIllum;
                float slDomSlotRaw;
                float slShadowW;
                bool lit;
                if (li < kStrandGsMaxLights) {
                    lit = sampleStrandSharedLight(li, posWS, slDir, slScaledIllum, slDomSlotRaw, slShadowW);
                } else {
                    StrandPreparedLight pl = prepareStrandSceneLight(p.sceneLights.load(li), sceneLightScale);
                    slDomSlotRaw = pl.meta.z;
                    slShadowW = pl.colorShadow.w;
                    lit = sampleStrandPreparedLight(pl, posWS, slDir, slScaledIllum);
                }
                if (lit) {
                    float slTau = 0.0;
                    float slDirect = 1.0;
                    float3 slGlobalTrans = float3(1.0);
                    float slHeadVis = 1.0;
                    if (p.shadows != 0u) {
                        uint domSlotPlus1 = uint(round(slDomSlotRaw));
                        if (domSlotPlus1 == 1u) {
                            slTau = tauScaled;
                            slDirect = directShadow;
                            slGlobalTrans = dualScatterTrans;
                            slHeadVis = opaqueHeadVis;
                        } else if (domSlotPlus1 >= 2u && (domSlotPlus1 - 1u) < domViews && (useDom || (p.hasOpaqueDom != 0u && opaqueHeadShadowStrength > 0.0))) {
                            uint v = domSlotPlus1 - 1u;
                            uint vBit = 1u << v;
                            float slOpticalDepth = opticalDepthHair;
                            bool needHeadV = (p.hasOpaqueDom != 0u && f.hasDom != 0u && opaqueHeadShadowStrength > 0.0) &&
                                !(reuseHeadCache && ((cachedHeadValidMask & vBit) != 0u));
                            bool needDomV = useDom && !(reuseDomCache && ((cachedDomValidMask & vBit) != 0u));
                            float3 slDomCoord = float3(0.0);
                            StrandDomView dv = gsDomViews[v];
                            if (needHeadV || needDomV) {
                                slDomCoord = projectToDomView(posWS, dv);
                            }
                            if (p.hasOpaqueDom != 0u && f.hasDom != 0u && opaqueHeadShadowStrength > 0.0) {
                                if (!needHeadV) {
                                    slHeadVis = float((cachedHeadVisPacked >> (v * 8u)) & 0xffu) * (1.0 / 255.0);
                                } else {
                                    slHeadVis = frontLayerDetail
                                        ? sampleOpaqueDomShadowBilinearDirect(p, f.domResolution, v, dv.fwdHalfZ.w, slDomCoord, opaqueShadowBias)
                                        : sampleOpaqueDomShadowNearestDirect(p, f.domResolution, v, dv.fwdHalfZ.w, slDomCoord, opaqueShadowBias);
                                    uint shift = v * 8u;
                                    cachedHeadVisPacked = (cachedHeadVisPacked & ~(0xffu << shift)) | (uint(round(saturate(slHeadVis) * 255.0)) << shift);
                                    cachedHeadValidMask |= vBit;
                                }
                            }
                            if (useDom) {
                                if (!needDomV) {
                                    slOpticalDepth = (v == 1u) ? cachedDomOptDepth.y : ((v == 2u) ? cachedDomOptDepth.z : cachedDomOptDepth.w);
                                } else {
                                    float dzSlabV = max(dv.originSlab.w, 1e-4);
                                    slOpticalDepth = (!frontLayerDetail || (slHeadVis < 0.05 && opaqueHeadShadowStrength > 0.7))
                                        ? sampleDomOpticalDepthNearestDirect(p, f.domResolution, dzSlabV, v, slDomCoord)
                                        : sampleDomOpticalDepthAtDirect(p, f.domResolution, dzSlabV, v, slDomCoord);
                                    if (v == 1u) { cachedDomOptDepth.y = slOpticalDepth; }
                                    else if (v == 2u) { cachedDomOptDepth.z = slOpticalDepth; }
                                    else { cachedDomOptDepth.w = slOpticalDepth; }
                                    cachedDomValidMask |= vBit;
                                }
                            }
                            slTau = max(slOpticalDepth * shadowDensity, 0.0);
                            slDirect = exp(-slTau);
                            slGlobalTrans = exp(dualPre.logForwardAlbedo * sqrt(slTau));
                        } else {
                            float align = saturate(dot(slDir, domLightDir));
                            float domWeight = max(slShadowW, align * align * align);
                            slTau = tauScaled * lerp(0.35, 1.0, domWeight);
                            slDirect = exp(-slTau);
                            slGlobalTrans = lerp(lerp(float3(1.0), dualScatterTrans, 0.59), dualScatterTrans, domWeight);
                            slHeadVis = lerp(1.0, opaqueHeadVis, domWeight);
                        }
                    }
                    float effectiveHeadShadow = (wantNeural && neuralEnclosedArch > 1e-4)
                        ? lerp(opaqueHeadShadowStrength, 1.0, neuralEnclosedArch)
                        : opaqueHeadShadowStrength;
                    float slDirectVis = (neuralUseLssShadow && li == primarySceneLightIdx)
                        ? keyDirectVis
                        : ((neuralUseLssShadow && li == secondarySceneLightIdx && lssVisFillSs >= 0.0)
                            ? lssVisFillSs
                            : (slDirect * lerp(1.0, slHeadVis, effectiveHeadShadow)));
                    float slPeakIllum = max(slScaledIllum.r, max(slScaledIllum.g, slScaledIllum.b));
                    float slDirectEnergy = layerWeight * slDirectVis * slPeakIllum;
                    float slSinThetaI, slCosPhi, slCosThetaD;
                    bool isPrimaryNeuralLight = wantNeural && (li == primarySceneLightIdx);
                    bool isSecondaryNeuralLight = wantNeural && (li != primarySceneLightIdx);
                    bool isDedicatedRimNeural = isSecondaryNeuralLight && (li == secondarySceneLightIdx) && neuralEnableRimMs && hasCachedRimNeural;
                    bool evalDirect = slDirectEnergy > directEnergyThresh;
                    bool evalDual = ((!wantNeural || wantDualForDiff) && (multiScatterStrength > 1e-4) && ((layerWeight * slPeakIllum) > dualEnergyThresh));
                    if (evalDirect || evalDual || wantNeural) {
                        bool fullLobes = kStrandSpecShallowTile || (layer == 0u) || (slDirectEnergy > 0.045);
                        float3 slSs = evaluateHairDirectUnified(
                            slDir, slScaledIllum * slDirectVis, farFieldWeight,
                            nearValid, nfInteraction, nfFrame, nfPre, ffPre, dualPre, tangentWS, wo,
                            evalDirect, fullLobes, slSinThetaI, slCosPhi, slCosThetaD);
                        float3 slDual = evalDual
                            ? evaluateHairDualScatteringAngles(
                                dualPre, slSinThetaI, slCosPhi, slCosThetaD, slScaledIllum, slTau, slDirect, slGlobalTrans,
                                slHeadVis, opaqueHeadShadowStrength, multiScatterStrength)
                            : float3(0.0);
                        float3 slMs = slDual;
                        float slExtOpaqueVis = (p.shadows != 0u && opaqueHeadShadowStrength > 0.0 && neuralEnclosedArch > 1e-4)
                            ? lerp(1.0, lerp(0.05, 1.0, slHeadVis), neuralEnclosedArch)
                            : 1.0;
                        if (isPrimaryNeuralLight) {
                            slMs = slScaledIllum * cachedNeuralOut.phiMs * (slExtOpaqueVis * neuralMsScale);
                        } else if (isDedicatedRimNeural) {
                            slMs = slScaledIllum * cachedNeuralRimPhiMs * (slExtOpaqueVis * neuralMsScale);
                        } else if (isSecondaryNeuralLight) {
                            // Energy-conserving hemi-normalized 2nd-order Beer-Lambert multiple-scattering
                            // transfer for secondary lights (zero extra MLP evals):
                            // g(tau) = (1 + 0.60*tau) * exp(-0.28*tau) normalized by the 2-hemisphere
                            // optical-context mean preserves exact White-Furnace reciprocity (secWeight == 1
                            // in uniform media) and matches 64-bounce MC directional energy (~0.98 ratio).
                            // Inside enclosed external architecture (macroSkyVis < 0.92, e.g. shelves/rooms),
                            // solid opaque occluders attenuate directly via slExtOpaqueVis rather than
                            // forward-scattering through walls, while open studio hair preserves full wrap.
                            float slHeadTau = (p.shadows != 0u && opaqueHeadShadowStrength > 0.0 && slHeadVis < 0.999)
                                ? (-log(max(slHeadVis, 6.1442124e-6)) * opaqueHeadShadowStrength * (1.0 - neuralEnclosedArch))
                                : 0.0;
                            float slTauPhys = min(max(slTau / max(shadowDensity, 0.01), 0.0) * domTauScale + slHeadTau, 24.0);
                            float gSl = (1.0 + 0.60 * slTauPhys) * exp(-0.28 * slTauPhys);
                            float gMean = max(
                                0.5 * ((1.0 + 0.60 * neuralTauUp) * exp(-0.28 * neuralTauUp) +
                                       (1.0 + 0.60 * neuralTauDown) * exp(-0.28 * neuralTauDown)),
                                0.25);
                            float secWeight = clamp(gSl / gMean, 0.15, 2.5) * slExtOpaqueVis;
                            float3 secPhiMs = cachedNeuralOut.psiEnv * ((1.0 - cachedNeuralOut.rEnvSs) * (0.25 / kStrandPi));
                            slMs = slScaledIllum * secPhiMs * (secWeight * neuralMsScale);
                        }
                        radiance += slSs + slMs;
                        if (wantDualForDiff) { dualRadiance += slSs + slDual; }
                    }
                }
            }
        }

        if (wantNeural) {
            float3 eUpper, eLower, eSpec, eBack;
            evaluateStrandNeuralEnvironmentTriplet(
                p, f, tid.xy, rcPixelCache, posWS, tangentWS, normalWS, wo,
                cuticleAngleDeg, dualPre, envRotSC, frontLayerDetail, layer == 0u, neuralIsV4,
                eUpper, eLower, eSpec, eBack);
            bool useIblOnlyMacroOcc =
                (!kStrandSpecHasLumenGi || p.hasLumenGi == 0u || p.lumenGiParams.y <= 0.0) &&
                (!kStrandSpecHasLumenRc || p.hasLumenRc == 0u || p.lumenGiParams.y <= 0.0) &&
                (p.hasEnvIBL != 0u && p.envParams.x > 0.0) &&
                (p.shadows != 0u && opaqueHeadShadowStrength > 0.0);
            if (useIblOnlyMacroOcc && neuralMacroSkyVis < 0.999) {
                // Physical external-architecture sky visibility baked into opticalContextLut.w (1.0 in open studio scenes).
                eUpper *= lerp(0.06, 1.0, neuralMacroSkyVis);
                eLower *= lerp(0.10, 1.0, neuralMacroSkyVis * neuralMacroSkyVis);
                eSpec *= lerp(0.08, 1.0, neuralMacroSkyVis);
                eBack *= lerp(0.08, 1.0, neuralMacroSkyVis);
            }
            // When the 3D optical context LUT + anatomical head colliders are active, psiEnv already
            // encodes macroscopic scalp/volume occlusion; retain only subtle sub-voxel hairline
            // contact micro-AO rather than double-occluding the crown with full legacy scalp/root AO.
            float neuralMicroOcc = (p.hasOpticalContext != 0u)
                ? (lerp(1.0, scalpContactFactor, 0.25) * lerp(1.0, rootTipAo, 0.15))
                : (scalpContactFactor * lerp(1.0, rootTipAo, 0.35));
            if (neuralIsV4) {
                radiance += Metallic.Hair.assembleHairNeuralEnvironmentV4(
                    cachedNeuralOut, eUpper, eLower, eSpec, eBack,
                    cachedSignedBackTrans, cachedBackBodyBlock,
                    p.envParams.z, p.envScatterParams.x, neuralMicroOcc) * neuralEnvScale;
            } else {
                radiance += Metallic.Hair.assembleHairNeuralEnvironment(
                    cachedNeuralOut, eUpper, eLower, eSpec,
                    p.envParams.z, p.envScatterParams.x, neuralMicroOcc) * neuralEnvScale;
            }
        }
        if (!wantNeural || wantDualForDiff) {
            bool fullIblDetail = kStrandSpecShallowTile || (layer == 0u);
            bool deepShOnlyIbl = !kStrandSpecShallowTile && (layer >= 2u) && (transmission <= 0.45);
            float3 pixelEnvTT = hasPixelEnvTT ? unpackStrandHalf3(pixelEnvTTH) : float3(0.0);
            float3 legacyEnv = float3(0.0);
            bool lumenHandled = false;
            if (kStrandSpecHasLumenRc && p.hasLumenRc != 0u && p.lumenGiParams.y > 0.0) {
                float rcCoverage = 0.0;
                float3 rcGi = evaluateStrandLumenRadianceCacheGI(
                    p, rcPixelCache, posWS, tangentWS, normalWS, wo,
                    cuticleAngleDeg, dualPre, directShadow, dualScatterTrans,
                    multiScatterStrength, iblOcclusion, rcCoverage);
                if (rcCoverage >= 0.999) {
                    legacyEnv = rcGi;
                    lumenHandled = true;
                } else if (rcCoverage > 0.0) {
                    float3 fallbackGi = float3(0.0);
                    if (kStrandSpecHasLumenGi && p.hasLumenGi != 0u) {
                        float2 lumenScreenUV = (float2(tid.xy) + 0.5) / max(float2(f.width, f.height), float2(1.0));
                        float lumenViewDepthM = max(dot(posWS - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz), 0.0);
                        fallbackGi = evaluateStrandLumenVolumeGI(
                            p, lumenScreenUV, lumenViewDepthM,
                            tangentWS, normalWS, wo, cuticleAngleDeg, dualPre,
                            directShadow, dualScatterTrans, multiScatterStrength, iblOcclusion);
                    } else if (!kStrandSpecHasLumenGi && p.hasEnvIBL != 0u) {
                        fallbackGi = evaluateStrandEnvironmentIBL(
                            p, tangentWS, normalWS, wo, cuticleAngleDeg, dualPre,
                            directShadow, dualScatterTrans, multiScatterStrength, iblOcclusion, envRotSC,
                            fullIblDetail, layer == 0u, deepShOnlyIbl, matPre1.xyz, true, pixelEnvTT, hasPixelEnvTT);
                    }
                    legacyEnv = lerp(fallbackGi, rcGi, rcCoverage);
                    lumenHandled = true;
                }
            }
            if (!lumenHandled) {
                if (kStrandSpecHasLumenGi && p.hasLumenGi != 0u && p.lumenGiParams.y > 0.0) {
                    float2 lumenScreenUV = (float2(tid.xy) + 0.5) / max(float2(f.width, f.height), float2(1.0));
                    float lumenViewDepthM = max(dot(posWS - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz), 0.0);
                    legacyEnv = evaluateStrandLumenVolumeGI(
                        p, lumenScreenUV, lumenViewDepthM,
                        tangentWS, normalWS, wo, cuticleAngleDeg, dualPre,
                        directShadow, dualScatterTrans, multiScatterStrength, iblOcclusion);
                } else if (!kStrandSpecHasLumenGi && p.hasEnvIBL != 0u) {
                    legacyEnv = evaluateStrandEnvironmentIBL(
                        p, tangentWS, normalWS, wo, cuticleAngleDeg, dualPre,
                        directShadow, dualScatterTrans, multiScatterStrength, iblOcclusion, envRotSC,
                        fullIblDetail, layer == 0u, deepShOnlyIbl, matPre1.xyz, true, pixelEnvTT, hasPixelEnvTT);
                } else if (any(p.ambientBottom.rgb > float3(0.0))) {
                    float hemi = saturate(normalWS.y * 0.5 + 0.5);
                    float3 envBounce = lerp(p.ambientBottom.rgb, p.ambientTop.rgb, hemi) * dualPre.multiScatterAlbedo * iblOcclusion * 0.30;
                    legacyEnv = envBounce * lerp(float3(0.35), dualScatterTrans, 0.65);
                }
            }
            if (!wantNeural) { radiance += legacyEnv; }
            if (wantDualForDiff) { dualRadiance += legacyEnv; }
        }

        if ((p.neuralDebugView >= 1u && p.neuralDebugView <= 5u) || p.neuralDebugView == 7u || p.neuralDebugView == 8u) {
            float3 dbgCol = float3(0.0);
            if (p.neuralDebugView == 1u) { dbgCol = Metallic.Hair.hairNeuralDebugRamp(neuralTauLight * (1.0 / 12.0)); }
            else if (p.neuralDebugView == 2u) { dbgCol = Metallic.Hair.hairNeuralDebugRamp(neuralTauNear * (1.0 / 6.0)); }
            else if (p.neuralDebugView == 3u) { dbgCol = Metallic.Hair.hairNeuralDebugRamp(neuralTauAvg * (1.0 / 12.0)); }
            else if (p.neuralDebugView == 4u) { dbgCol = cachedNeuralOut.phiMs; }
            else if (p.neuralDebugView == 5u) { dbgCol = cachedNeuralOut.psiEnv; }
            else if (p.neuralDebugView == 7u) { dbgCol = Metallic.Hair.hairNeuralDebugRamp(cachedSignedBackTrans * 0.5 + 0.5); }
            else if (p.neuralDebugView == 8u) { dbgCol = float3(keyDirectVis, neuralTauLight * (1.0 / 12.0), neuralSignedLightKey < -0.25 ? 1.0 : 0.0); }
            debugAccum += layerWeight * dbgCol;
        }

        float prevOpacity = 1.0 - transmission;
        result += layerWeight * radiance;
        if (wantDualForDiff) { dualCompareAccum += layerWeight * dualRadiance; }
        transmission *= 1.0 - rCoverage;
        float newOpacity = 1.0 - transmission;

        bool selectPrimaryGuide = (layer == 0u) || (!hasDominantLayer && prevOpacity < 0.25 && newOpacity >= 0.25);
        if (selectPrimaryGuide) {
            StrandSegmentCold scPrev = p.segmentsCold.load(r.segment);
            float3 previous = lerp(
                strandPosition(scPrev.previousA.xyz, s.params.x, f.previousPhase, f.previousAmplitude),
                strandPosition(scPrev.previousB.xyz, s.params.y, f.previousPhase, f.previousAmplitude), rU);
            if (f.historyValid == 0u) { previous = posWS; }
            float3 oldPixel = strandProject(previous, f.previousCamera, uint2(f.width, f.height));
            float3 pixel = strandProject(posWS, f.camera, uint2(f.width, f.height));
            float2 pixelDelta = oldPixel.xy - pixel.xy;
            if (layer == 0u) {
                resolveUniform(p.motion)[tid.xy] = float4(pixelDelta, u, r.depth);
                resolveUniform(p.identity)[tid.xy] = uint4(s.identity.xy, asuint(u), asuint(rCoverage));
            }
            primaryMotionUv = pixelDelta / max(float2(f.width, f.height), float2(1.0));
            primaryHairDepth = r.depth;
            if (newOpacity >= 0.25) {
                hasDominantLayer = true;
            }
        }
    }

    if (!inBounds) { return; }

    if (((p.neuralDebugView >= 1u && p.neuralDebugView <= 5u) || p.neuralDebugView == 7u || p.neuralDebugView == 8u) && counts.x > 0u) {
        result = debugAccum;
    } else if (p.neuralDebugView == 6u && counts.x > 0u) {
        result = Metallic.Hair.hairNeuralDiffHeatmap(result, dualCompareAccum, p.neuralParams.w);
    }
#else
    bool dualUseLssShadow = ((p.neuralFlags & 512u) != 0u) && (p.shadows != 0u);
    bool dualHasLssAuxRim = ((p.neuralFlags & 1024u) != 0u);
    float dualFrontHairDepth = f.camera.forwardFar.w;
    uint layerLimit = kStrandSpecShallowTile ? min(counts.x, 2u) : counts.x;
    for (uint layer = 0u; layer < layerLimit; ++layer) {
        if (transmission < 0.015) { break; }
        if (!kStrandSpecShallowTile && ((layer >= 3u && transmission < 0.035) || (layer >= 4u && transmission < 0.05))) {
            result *= rcp(max(1.0 - transmission, 1e-4));
            transmission = 0.0;
            break;
        }
        StrandVisibilityRecord r = p.records.load(layer * pixelTotal + pixelIdx);
        if (layer == 0u) { dualFrontHairDepth = r.depth; }
        StrandSegmentHot s = p.segmentsHot.load(r.segment);
        float3 segNormal = ((s.identity.w & kStrandOctNormalValidBit) != 0u)
            ? unpackStrandOctNormal(s.identity.w)
            : p.segmentsCold.load(r.segment).normal.xyz;
        float rU = unpackStrandU(r.uCoverage);
        float rCoverage = unpackStrandCoverage(r.uCoverage);
        float2 hRange = unpackStrandHRange(r.hRange);
        float u = lerp(s.params.x, s.params.y, rU);
        if (layer + 1u < counts.x || counts.y == 0u) {
            rCoverage *= lerp(0.56, 1.0, smoothstep(0.0, 0.065, u));
        }
        float3 a = strandPosition(s.a.xyz, s.params.x, f.phase, f.amplitude);
        float3 b = strandPosition(s.b.xyz, s.params.y, f.phase, f.amplitude);

        float3 posWS = lerp(a, b, rU);
        float3 tangentWS = safeNormalize(b - a, float3(0, 1, 0));
        float3 normalWS = safeNormalize(
            segNormal - tangentWS * dot(segNormal, tangentWS),
            safeNormalize(cross(tangentWS, float3(1, 0, 0)), float3(0, 0, 1)));
        float3 wo = safeNormalize(f.camera.eyeNear.xyz - posWS, normalWS);

        RTXCRHairMaterialParameters fiberParams;
        float4 matPre0, matPre1;
        if (s.identity.z < matCount) {
            fiberParams = gsFiberMaterials[s.identity.z];
            matPre0 = gsMatPrecomp0[s.identity.z];
            matPre1 = gsMatPrecomp1[s.identity.z];
        } else {
            fiberParams = sceneFiberParameters(p.materials.load(s.identity.z));
            computeStrandMaterialPrecomp(fiberParams, matPre0, matPre1);
        }
        float strandVarAmp = saturate(p.groomShading.z);
        if (strandVarAmp > 0.0) {
            float strandRand = s.params.w;
            float delta = (strandRand - 0.5) * 2.0 * strandVarAmp;
            float melaninSpan = 0.004 + 0.24 * fiberParams.melanin.x * (1.0 - fiberParams.melanin.x);
            float roughSpan = 0.012 + 0.18 * fiberParams.roughnessIOR.x;
            fiberParams.melanin.x = saturate(fiberParams.melanin.x + delta * melaninSpan);
            fiberParams.roughnessIOR.x = clamp(fiberParams.roughnessIOR.x + delta * roughSpan, 0.04, 0.95);
            float dyeVarWeight = saturate(fiberParams.diffuseTint.w);
            if (dyeVarWeight > 1e-4) {
                fiberParams.baseColor.rgb = clamp(
                    fiberParams.baseColor.rgb * (1.0 + delta * 0.16 * dyeVarWeight),
                    float3(0.002), float3(0.98));
            }
        }

        float multiScatterStrength = saturate(p.groomShading.x);
        float rootAO = saturate(p.groomShading.y);
        float shadowDensity = max(p.groomShading.w, 0.01);
        float opaqueHeadShadowStrength = saturate(p.contactShadowParams.x);
        float scalpContactAOStrength = saturate(p.contactShadowParams.z);
        float opaqueShadowBias = max(p.contactShadowParams.w, 0.002);

        // Front layer & translucent flyaways (>45% transmission) use 4-tap bilinear DOM/head shadow.
        // Layer 0 lies on the DOM front self-fade ramp (relZ ~ 0), so only reuse Layer 0's DOM within 1.5mm;
        // interior layers reuse within 8mm. Smooth 16mm-biased OpaqueHeadShadow reuses within 12mm from Layer 0+.
        bool frontLayerDetail = kStrandSpecShallowTile || (layer == 0u) || (transmission > 0.45);
        float domCacheTol = cachedDomFromFront ? 0.0015 : 0.008;
        bool reuseDomCache = (layer > 0u) && (cachedDomValidMask != 0u) && (abs(r.depth - cachedDomDepth) < domCacheTol);
        if (!reuseDomCache) {
            cachedDomDepth = r.depth;
            cachedDomValidMask = 0u;
            cachedDomFromFront = (layer == 0u);
        }
        bool reuseHeadCache = (layer > 0u) && (cachedHeadValidMask != 0u) && (abs(r.depth - cachedHeadDepth) < 0.012);
        if (!reuseHeadCache) {
            cachedHeadDepth = r.depth;
            cachedHeadValidMask = 0u;
        }
        float layerWeight = transmission * rCoverage;

        bool needDom0 = (p.shadows != 0u) && useDom && !(reuseDomCache && ((cachedDomValidMask & 1u) != 0u));
        bool needHead0 = (p.shadows != 0u) && (p.hasOpaqueDom != 0u && f.hasDom != 0u && opaqueHeadShadowStrength > 0.0) &&
            !(reuseHeadCache && ((cachedHeadValidMask & 1u) != 0u));
        StrandDomView dom0 = gsDomViews[0];
        float3 domCoord = (needDom0 || needHead0) ? projectToDomView(posWS, dom0) : float3(0.0);

        float directShadow = 1.0;
        float opticalDepthHair = 0.0;
        float lssDualHeadVis = 1.0;
        float lssDualRimVis = -1.0;
        if (p.shadows != 0u) {
            if (dualUseLssShadow) {
                uint lssLayer = (layer == 0u) ? 0u : ((abs(r.depth - dualFrontHairDepth) > 0.006) ? 1u : 0u);
                float4 lssEnc = resolveUniform(p.lssKeyTex).Load(int4(tid.xy, int(lssLayer), 0));
                float uy = saturate(lssEnc.y);
                float tauHair = min((4.0 * uy) / max((7.0 / 6.0) - uy, 1e-4), 24.0);
                directShadow = saturate(lssEnc.x);
                opticalDepthHair = tauHair;
                lssDualHeadVis = saturate(1.0 - lssEnc.w);
                if (dualHasLssAuxRim) {
                    lssDualRimVis = saturate(resolveUniform(p.lssAuxTex).Load(int4(tid.xy, 0, 0)).x);
                }
            } else if (useDom) {
                if (!needDom0) {
                    opticalDepthHair = cachedDomOptDepth.x;
                } else {
                    float dzSlab0 = max(dom0.originSlab.w, 1e-4);
                    opticalDepthHair = frontLayerDetail
                        ? sampleDomOpticalDepthAtDirect(p, f.domResolution, dzSlab0, 0u, domCoord)
                        : sampleDomOpticalDepthNearestDirect(p, f.domResolution, dzSlab0, 0u, domCoord);
                    cachedDomOptDepth.x = opticalDepthHair;
                    cachedDomValidMask |= 1u;
                }
                directShadow = exp(-opticalDepthHair * shadowDensity);
            } else if (!kStrandSpecUseDom) {
                float3 analyticKeyDir = safeNormalize(p.light.xyz, float3(0, 0, 1));
                directShadow = strandAnalyticShadow(p, f, posWS, analyticKeyDir, s.identity.x);
                opticalDepthHair = -log(max(directShadow, 1e-4)) / max(shadowDensity, 1e-4);
            }
        }

        Metallic.RTXCR.HairMaterialData hairData = makeRTXCRHairMaterial(fiberParams);
        float cuticleAngleDeg = hairData.cuticleAngleInDegrees;
        float dyeWeight = saturate(fiberParams.diffuseTint.w);
        float3 sigmaA;
        bool pureColorAbsorption = false;
        if (fiberParams.melanin.w > 1.5) {
            sigmaA = Metallic.RTXCR.absorptionCoefficientFromMelanin(
                hairData.melanin, hairData.melaninRedness);
        } else if (dyeWeight >= 0.9999) {
            pureColorAbsorption = true;
            float3 sqrtSigmaA = log(max(hairData.baseColor, float3(0.002))) / matPre0.w;
            sigmaA = sqrtSigmaA * sqrtSigmaA;
        } else {
            float3 sigmaAMelanin = Metallic.RTXCR.absorptionCoefficientFromMelaninNormalized(
                hairData.melanin, hairData.melaninRedness);
            if (dyeWeight > 1e-4) {
                float3 sqrtSigmaA = log(max(hairData.baseColor, float3(0.002))) / matPre0.w;
                sigmaA = lerp(sigmaAMelanin, sqrtSigmaA * sqrtSigmaA, dyeWeight);
            } else {
                sigmaA = sigmaAMelanin;
            }
        }
        DualScatterLayerPrecomp dualPre = prepareDualScatterLayer(hairData, sigmaA, pureColorAbsorption, matPre0, tangentWS, normalWS, wo);
        float tauScaled = max(opticalDepthHair * shadowDensity, 0.0);
        float sqrtTau = sqrt(tauScaled);
        float3 dualScatterTrans = exp(dualPre.logForwardAlbedo * sqrtTau);

        float opaqueHeadVis = 1.0;
        if (dualUseLssShadow) {
            opaqueHeadVis = lssDualHeadVis;
        } else if (p.shadows != 0u && p.hasOpaqueDom != 0u && f.hasDom != 0u && opaqueHeadShadowStrength > 0.0) {
            if (!needHead0) {
                opaqueHeadVis = float(cachedHeadVisPacked & 0xffu) * (1.0 / 255.0);
            } else {
                opaqueHeadVis = frontLayerDetail
                    ? sampleOpaqueDomShadowBilinearDirect(p, f.domResolution, 0u, dom0.fwdHalfZ.w, domCoord, opaqueShadowBias)
                    : sampleOpaqueDomShadowNearestDirect(p, f.domResolution, 0u, dom0.fwdHalfZ.w, domCoord, opaqueShadowBias);
                cachedHeadVisPacked = (cachedHeadVisPacked & 0xffffff00u) | uint(round(saturate(opaqueHeadVis) * 255.0));
                cachedHeadValidMask |= 1u;
            }
        }
        float keyHeadVisDirect = lerp(1.0, opaqueHeadVis, opaqueHeadShadowStrength);
        float keyDirectVis = dualUseLssShadow ? directShadow : (directShadow * keyHeadVisDirect);

        float rootOcclusion = lerp(1.0 - rootAO, 1.0, smoothstep(0.0, 0.35, u));
        if (hasOpaqueGeometry && scalpContactAOStrength > 0.0) {
            float distToSkin = max(opaqueViewZ - r.depth, 0.0);
            float nearSkin = 1.0 - smoothstep(0.002, 0.055, distToSkin);
            float hairlineWeight = 0.45 + 0.55 * (1.0 - smoothstep(0.0, 0.40, u));
            rootOcclusion *= (1.0 - scalpContactAOStrength * nearSkin * hairlineWeight);
        }
        float iblOcclusion = rootOcclusion * lerp(1.0, 0.58 + 0.42 * opaqueHeadVis, opaqueHeadShadowStrength);

        float farFieldWeight = 1.0;
        if (kStrandSpecHasNearField) {
            float radius = lerp(s.a.w, s.b.w, rU);
            float camScale = f.camera.rightTan.w > 0.0
                ? max(r.depth, f.camera.eyeNear.w) * f.camera.rightTan.w
                : -f.camera.rightTan.w;
            float pixelRadius = radius * float(f.height) * 0.5 / max(camScale, 1e-8);
            bool authoredFarField = fiberParams.baseColor.w > 1.5;
            farFieldWeight = (p.bcsdfMode == 2u || (authoredFarField && p.bcsdfMode != 1u))
                ? 1.0
                : (p.bcsdfMode == 1u ? 0.0 : (1.0 - smoothstep(0.85, 1.15, pixelRadius)));
        }

        FarFieldLayerPrecomp ffPre = prepareFarFieldLayer(hairData, fiberParams, sigmaA, dualPre, matPre1.w);

        bool nearValid = false;
        Metallic.RTXCR.HairMaterialInteraction nfInteraction = (Metallic.RTXCR.HairMaterialInteraction)0;
        float3x3 nfFrame = (float3x3)0;
        ChiangLayerPrecomp nfPre = (ChiangLayerPrecomp)0;
        float3 radiance = 0;

        if (kStrandSpecHasNearField && farFieldWeight < 1.0) {
            FiberMaterialContext context = (FiberMaterialContext)0;
            context.positionWS = posWS;
            context.tangentWS = tangentWS;
            context.normalWS = normalWS;
            context.bitangentWS = cross(normalWS, tangentWS);
            context.radius = lerp(s.a.w, s.b.w, rU);
            context.strandParameter = u;
            context.flags = kFiberHasRadius | kFiberHasStrandParameter | kFiberHasMaterialCoordinates | kFiberHasCrossSectionOffset;
            float hMid = 0.5 * (hRange.x + hRange.y);
            context.crossSectionOffset = hMid;
            context.materialCoordinates = float2(u, hMid * 0.5 + 0.5);
            let material = evaluateSceneFiberMaterial(fiberParams, context, 1e-16);
            let prepared = material.closure.prepare(wo, TransportMode.Radiance);
            nearValid = prepared.valid;
            nfInteraction = prepared.interaction;
            nfFrame = prepared.frame;
            if (nearValid) {
                if (dyeWeight > 1e-4) {
                    nfInteraction.absorptionCoefficient = sigmaA;
                }
                nfPre = prepareChiangLayerPrecomp(nfInteraction, prepared.woLocal, hRange);
            }
            radiance += (1.0 - farFieldWeight) * material.emission;
        }

        if (kStrandSpecHasFixedLights) {
            float3 keyDir = safeNormalize(p.light.xyz, float3(0, 0, 1));
            if (p.light.w > 0.0) {
                float3 keyIllum = float3(p.light.w);
                float lSinThetaI, lCosPhi, lCosThetaD;
                radiance += evaluateHairDirectUnified(
                    keyDir, keyIllum * keyDirectVis, farFieldWeight,
                    nearValid, nfInteraction, nfFrame, nfPre, ffPre, dualPre, tangentWS, wo,
                    layerWeight * keyDirectVis > 0.0005,
                    kStrandSpecShallowTile || (layer == 0u) || (layerWeight * keyDirectVis > 0.045), lSinThetaI, lCosPhi, lCosThetaD);
                radiance += evaluateHairDualScatteringAngles(
                    dualPre, lSinThetaI, lCosPhi, lCosThetaD, keyIllum, tauScaled, directShadow, dualScatterTrans,
                    opaqueHeadVis, opaqueHeadShadowStrength, multiScatterStrength);
            }
            if (p.ambientTop.w > 0.0) {
                static const float3 kAmbientFillDir = float3(-0.57735027, 0.57735027, 0.57735027);
                float aSinThetaI, aCosPhi, aCosThetaD;
                radiance += evaluateHairDirectUnified(
                    kAmbientFillDir, (p.ambientTop.rgb * p.ambientTop.w) * rootOcclusion, farFieldWeight,
                    nearValid, nfInteraction, nfFrame, nfPre, ffPre, dualPre, tangentWS, wo,
                    true, kStrandSpecShallowTile || (layer == 0u), aSinThetaI, aCosPhi, aCosThetaD);
            }
            if (p.rimLight.w > 0.0) {
                float3 rimDir = safeNormalize(p.rimLight.xyz, float3(-0.6, 0.5, -0.8));
                float3 rimIllum = float3(p.rimLight.w);
                float rimDirect = (lssDualRimVis >= 0.0) ? lssDualRimVis : lerp(1.0, directShadow, 0.35);
                float rSinThetaI, rCosPhi, rCosThetaD;
                radiance += evaluateHairDirectUnified(
                    rimDir, rimIllum * rimDirect, farFieldWeight,
                    nearValid, nfInteraction, nfFrame, nfPre, ffPre, dualPre, tangentWS, wo,
                    layerWeight * rimDirect > 0.0005,
                    kStrandSpecShallowTile || (layer == 0u) || (layerWeight * rimDirect > 0.045), rSinThetaI, rCosPhi, rCosThetaD);
                radiance += evaluateHairDualScatteringAngles(
                    dualPre, rSinThetaI, rCosPhi, rCosThetaD, rimIllum, tauScaled * 0.5, rimDirect,
                    lerp(float3(1.0), dualScatterTrans, 0.70), 1.0, 0.0, multiScatterStrength * 0.75);
            }
        }
        if (kStrandSpecHasSceneLights && activeSceneLights > 0u) {
            uint domViews = max(min(f.domViewCount, kStrandMaxDomViews), 1u);
            float directEnergyThresh = frontLayerDetail ? 0.0008 : 0.0018;
            float dualEnergyThresh = frontLayerDetail ? 0.0004 : 0.0012;
            for (uint li = 0u; li < activeSceneLights; ++li) {
                float3 slDir;
                float3 slScaledIllum;
                float slDomSlotRaw;
                float slShadowW;
                bool lit;
                if (li < kStrandGsMaxLights) {
                    lit = sampleStrandSharedLight(li, posWS, slDir, slScaledIllum, slDomSlotRaw, slShadowW);
                } else {
                    StrandPreparedLight pl = prepareStrandSceneLight(p.sceneLights.load(li), sceneLightScale);
                    slDomSlotRaw = pl.meta.z;
                    slShadowW = pl.colorShadow.w;
                    lit = sampleStrandPreparedLight(pl, posWS, slDir, slScaledIllum);
                }
                if (lit) {
                    float slTau = 0.0;
                    float slDirect = 1.0;
                    float3 slGlobalTrans = float3(1.0);
                    float slHeadVis = 1.0;
                    if (p.shadows != 0u) {
                        uint domSlotPlus1 = uint(round(slDomSlotRaw));
                        if (domSlotPlus1 == 1u) {
                            slTau = tauScaled;
                            slDirect = directShadow;
                            slGlobalTrans = dualScatterTrans;
                            slHeadVis = opaqueHeadVis;
                        } else if (domSlotPlus1 >= 2u && (domSlotPlus1 - 1u) < domViews && (useDom || (p.hasOpaqueDom != 0u && opaqueHeadShadowStrength > 0.0))) {
                            uint v = domSlotPlus1 - 1u;
                            uint vBit = 1u << v;
                            float slOpticalDepth = opticalDepthHair;
                            bool needHeadV = (p.hasOpaqueDom != 0u && f.hasDom != 0u && opaqueHeadShadowStrength > 0.0) &&
                                !(reuseHeadCache && ((cachedHeadValidMask & vBit) != 0u));
                            bool needDomV = useDom && !(reuseDomCache && ((cachedDomValidMask & vBit) != 0u));
                            float3 slDomCoord = float3(0.0);
                            StrandDomView dv = gsDomViews[v];
                            if (needHeadV || needDomV) {
                                slDomCoord = projectToDomView(posWS, dv);
                            }
                            if (p.hasOpaqueDom != 0u && f.hasDom != 0u && opaqueHeadShadowStrength > 0.0) {
                                if (!needHeadV) {
                                    slHeadVis = float((cachedHeadVisPacked >> (v * 8u)) & 0xffu) * (1.0 / 255.0);
                                } else {
                                    slHeadVis = frontLayerDetail
                                        ? sampleOpaqueDomShadowBilinearDirect(p, f.domResolution, v, dv.fwdHalfZ.w, slDomCoord, opaqueShadowBias)
                                        : sampleOpaqueDomShadowNearestDirect(p, f.domResolution, v, dv.fwdHalfZ.w, slDomCoord, opaqueShadowBias);
                                    uint shift = v * 8u;
                                    cachedHeadVisPacked = (cachedHeadVisPacked & ~(0xffu << shift)) | (uint(round(saturate(slHeadVis) * 255.0)) << shift);
                                    cachedHeadValidMask |= vBit;
                                }
                            }
                            if (useDom) {
                                if (!needDomV) {
                                    slOpticalDepth = (v == 1u) ? cachedDomOptDepth.y : ((v == 2u) ? cachedDomOptDepth.z : cachedDomOptDepth.w);
                                } else {
                                    float dzSlabV = max(dv.originSlab.w, 1e-4);
                                    slOpticalDepth = (!frontLayerDetail || (slHeadVis < 0.05 && opaqueHeadShadowStrength > 0.7))
                                        ? sampleDomOpticalDepthNearestDirect(p, f.domResolution, dzSlabV, v, slDomCoord)
                                        : sampleDomOpticalDepthAtDirect(p, f.domResolution, dzSlabV, v, slDomCoord);
                                    if (v == 1u) { cachedDomOptDepth.y = slOpticalDepth; }
                                    else if (v == 2u) { cachedDomOptDepth.z = slOpticalDepth; }
                                    else { cachedDomOptDepth.w = slOpticalDepth; }
                                    cachedDomValidMask |= vBit;
                                }
                            }
                            slTau = max(slOpticalDepth * shadowDensity, 0.0);
                            slDirect = exp(-slTau);
                            slGlobalTrans = exp(dualPre.logForwardAlbedo * sqrt(slTau));
                        } else {
                            float3 domLightDir = safeNormalize(-gsDomViews[0].fwdHalfZ.xyz, float3(0, 0, 1));
                            float align = saturate(dot(slDir, domLightDir));
                            float domWeight = max(slShadowW, align * align * align);
                            slTau = tauScaled * lerp(0.35, 1.0, domWeight);
                            slDirect = exp(-slTau);
                            slGlobalTrans = lerp(lerp(float3(1.0), dualScatterTrans, 0.59), dualScatterTrans, domWeight);
                            slHeadVis = lerp(1.0, opaqueHeadVis, domWeight);
                        }
                    }
                    float slDirectVis = slDirect * lerp(1.0, slHeadVis, opaqueHeadShadowStrength);
                    float slPeakIllum = max(slScaledIllum.r, max(slScaledIllum.g, slScaledIllum.b));
                    float slDirectEnergy = layerWeight * slDirectVis * slPeakIllum;
                    float slSinThetaI, slCosPhi, slCosThetaD;
                    bool evalDirect = slDirectEnergy > directEnergyThresh;
                    bool evalDual = (multiScatterStrength > 1e-4) && ((layerWeight * slPeakIllum) > dualEnergyThresh);
                    if (evalDirect || evalDual) {
                        bool fullLobes = kStrandSpecShallowTile || (layer == 0u) || (slDirectEnergy > 0.045);
                        radiance += evaluateHairDirectUnified(
                            slDir, slScaledIllum * slDirectVis, farFieldWeight,
                            nearValid, nfInteraction, nfFrame, nfPre, ffPre, dualPre, tangentWS, wo,
                            evalDirect, fullLobes, slSinThetaI, slCosPhi, slCosThetaD);
                        if (evalDual) {
                            radiance += evaluateHairDualScatteringAngles(
                                dualPre, slSinThetaI, slCosPhi, slCosThetaD, slScaledIllum, slTau, slDirect, slGlobalTrans,
                                slHeadVis, opaqueHeadShadowStrength, multiScatterStrength);
                        }
                    }
                }
            }
        }

        bool fullIblDetail = kStrandSpecShallowTile || (layer == 0u);
        bool deepShOnlyIbl = !kStrandSpecShallowTile && (layer >= 2u) && (transmission <= 0.45);
        float3 pixelEnvTT = hasPixelEnvTT ? unpackStrandHalf3(pixelEnvTTH) : float3(0.0);
        bool lumenHandled = false;
        if (kStrandSpecHasLumenRc && p.hasLumenRc != 0u && p.lumenGiParams.y > 0.0) {
            float rcCoverage = 0.0;
            float3 rcGi = evaluateStrandLumenRadianceCacheGI(
                p, rcPixelCache, posWS, tangentWS, normalWS, wo,
                cuticleAngleDeg, dualPre, directShadow, dualScatterTrans,
                multiScatterStrength, iblOcclusion, rcCoverage);
            if (rcCoverage >= 0.999) {
                radiance += rcGi;
                lumenHandled = true;
            } else if (rcCoverage > 0.0) {
                float3 fallbackGi = float3(0.0);
                if (kStrandSpecHasLumenGi && p.hasLumenGi != 0u) {
                    float2 lumenScreenUV = (float2(tid.xy) + 0.5) / max(float2(f.width, f.height), float2(1.0));
                    float lumenViewDepthM = max(dot(posWS - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz), 0.0);
                    fallbackGi = evaluateStrandLumenVolumeGI(
                        p, lumenScreenUV, lumenViewDepthM,
                        tangentWS, normalWS, wo, cuticleAngleDeg, dualPre,
                        directShadow, dualScatterTrans, multiScatterStrength, iblOcclusion);
                } else if (!kStrandSpecHasLumenGi && p.hasEnvIBL != 0u) {
                    fallbackGi = evaluateStrandEnvironmentIBL(
                        p, tangentWS, normalWS, wo, cuticleAngleDeg, dualPre,
                        directShadow, dualScatterTrans, multiScatterStrength, iblOcclusion, envRotSC,
                        fullIblDetail, layer == 0u, deepShOnlyIbl, matPre1.xyz, true, pixelEnvTT, hasPixelEnvTT);
                }
                radiance += lerp(fallbackGi, rcGi, rcCoverage);
                lumenHandled = true;
            }
        }
        if (!lumenHandled) {
            if (kStrandSpecHasLumenGi && p.hasLumenGi != 0u && p.lumenGiParams.y > 0.0) {
                float2 lumenScreenUV = (float2(tid.xy) + 0.5) / max(float2(f.width, f.height), float2(1.0));
                float lumenViewDepthM = max(dot(posWS - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz), 0.0);
                radiance += evaluateStrandLumenVolumeGI(
                    p, lumenScreenUV, lumenViewDepthM,
                    tangentWS, normalWS, wo, cuticleAngleDeg, dualPre,
                    directShadow, dualScatterTrans, multiScatterStrength, iblOcclusion);
            } else if (!kStrandSpecHasLumenGi && p.hasEnvIBL != 0u) {
                radiance += evaluateStrandEnvironmentIBL(
                    p, tangentWS, normalWS, wo, cuticleAngleDeg, dualPre,
                    directShadow, dualScatterTrans, multiScatterStrength, iblOcclusion, envRotSC,
                    fullIblDetail, layer == 0u, deepShOnlyIbl, matPre1.xyz, true, pixelEnvTT, hasPixelEnvTT);
            } else if (any(p.ambientBottom.rgb > float3(0.0))) {
                float hemi = saturate(normalWS.y * 0.5 + 0.5);
                float3 envBounce = lerp(p.ambientBottom.rgb, p.ambientTop.rgb, hemi) * dualPre.multiScatterAlbedo * iblOcclusion * 0.30;
                radiance += envBounce * lerp(float3(0.35), dualScatterTrans, 0.65);
            }
        }

        float prevOpacity = 1.0 - transmission;
        result += layerWeight * radiance;
        transmission *= 1.0 - rCoverage;
        float newOpacity = 1.0 - transmission;

        bool selectPrimaryGuide = (layer == 0u) || (!hasDominantLayer && prevOpacity < 0.25 && newOpacity >= 0.25);
        if (selectPrimaryGuide) {
            StrandSegmentCold scPrev = p.segmentsCold.load(r.segment);
            float3 previous = lerp(
                strandPosition(scPrev.previousA.xyz, s.params.x, f.previousPhase, f.previousAmplitude),
                strandPosition(scPrev.previousB.xyz, s.params.y, f.previousPhase, f.previousAmplitude), rU);
            if (f.historyValid == 0u) { previous = posWS; }
            float3 oldPixel = strandProject(previous, f.previousCamera, uint2(f.width, f.height));
            float3 pixel = strandProject(posWS, f.camera, uint2(f.width, f.height));
            float2 pixelDelta = oldPixel.xy - pixel.xy;
            if (layer == 0u) {
                resolveUniform(p.motion)[tid.xy] = float4(pixelDelta, u, r.depth);
                resolveUniform(p.identity)[tid.xy] = uint4(s.identity.xy, asuint(u), asuint(rCoverage));
            }
            primaryMotionUv = pixelDelta / max(float2(f.width, f.height), float2(1.0));
            primaryHairDepth = r.depth;
            if (newOpacity >= 0.25) {
                hasDominantLayer = true;
            }
        }
    }
#endif

    float preExposure = (p.preExposedHdr != 0u) ? max(p.hdrPreExposure, 1e-6) : 1.0;
    float invPreExposure = (p.preExposedHdr != 0u) ? rcp(preExposure) : 1.0;
    float3 hairAccum = result;
    float3 preHairAccum = hairAccum * preExposure;
#if METALLIC_HAIR_NEURAL_ENABLED
    if (p.neuralMode == 2u && p.neuralDebugView == 0u && counts.x > 0u &&
        int(tid.x) == int(round(p.neuralParams.x * float(f.width)))) {
        preHairAccum = lerp(preHairAccum, float3(1.0) * preExposure, 0.75);
    }
#endif
    float3 preBackground = float3(0.0);
    float3 physBackground = float3(0.0);
    // Skip opaque background & 9-tap DOM shadow when dense hair layers have extinguished transmission.
    if (transmission > 0.001) {
        physBackground = p.background.rgb;
        preBackground = physBackground * preExposure;
        if (p.hasOpaqueColor != 0u) {
            preBackground = resolveUniform(p.opaqueColor).Load(int3(tid.xy, 0)).rgb;
            float hairOnOpaqueShadowStrength = saturate(p.contactShadowParams.y);
            if (hasOpaqueGeometry && p.shadows != 0u && hairOnOpaqueShadowStrength > 0.0) {
                float hairTrans = 1.0;
                bool hasHairShadow = false;
#if METALLIC_HAIR_NEURAL_ENABLED
                if (neuralUseLssShadow) {
                    hairTrans = saturate(resolveUniform(p.lssKeyTex).Load(int4(tid.xy, 2, 0)).x);
                    hasHairShadow = true;
                }
#endif
                if (!hasHairShadow && p.hasDomInputs != 0u && f.hasDom != 0u) {
                    float3 opaquePosWS = reconstructOpaqueWorldPosition(f.camera, tid.xy, uint2(f.width, f.height), opaqueViewZ);
                    hairTrans = sampleHairOnOpaqueMultiDomTransShared(
                        p, f, tid.xy, opaqueViewZ, opaquePosWS, max(p.groomShading.w, 0.01));
                    hasHairShadow = true;
                }
                if (hasHairShadow) {
                    float3 shadowColor = lerp(gsHairShadowFloor, float3(1.0), hairTrans);
                    preBackground *= lerp(float3(1.0), shadowColor, hairOnOpaqueShadowStrength);
                }
            }
            physBackground = preBackground * invPreExposure;
        } else if (p.envBackground != 0u && p.hasEnvRadiance != 0u) {
            physBackground = sampleStrandEnvRadiance(p, strandCameraRayDirection(f.camera, tid.xy, uint2(f.width, f.height)));
            preBackground = physBackground * preExposure;
        }
    }
    float3 preResult = preHairAccum + transmission * preBackground;
    float3 physResult = hairAccum + transmission * physBackground;
    if (counts.y != 0u && p.overflowPolicy == 0u) {
        preResult = float3(1, 0, 1) * preExposure;
        physResult = float3(1, 0, 1);
    }
    float3 outColorRgb = (p.preExposedHdr != 0u) ? min(max(preResult, 0.0), 65000.0) : max(preResult, 0.0);
    resolveUniform(p.color)[tid.xy] = float4(outColorRgb, 1.0 - transmission);

    if (p.exportTemporalLayers != 0u) {
        float hairAlpha = saturate(1.0 - transmission);
        float threshold = p.temporalLayerParams.x;
        float band = max(p.temporalLayerParams.y, 0.0);
        float wCore = 0.0;
        if (counts.x > 0u) {
            if (threshold <= 1e-4) {
                wCore = 1.0;
            } else if (band > 1e-4) {
                wCore = smoothstep(max(threshold - band, 0.0), min(threshold + band, 1.0), hairAlpha);
            } else {
                wCore = hairAlpha >= threshold ? 1.0 : 0.0;
            }
        }
        // Exact energy-conserving split: fringe.rgb + (1 - fringe.a) * baseRgb == preHairAccum + (1 - hairAlpha) * preBackground.
        float3 baseRgb = max(wCore * preHairAccum + (1.0 - wCore * hairAlpha) * preBackground, 0.0);
        float fringeFactor = (1.0 - wCore) / max(1.0 - wCore * hairAlpha, 1e-6);
        float3 fringeRgb = max(preHairAccum * fringeFactor, 0.0);
        if (p.preExposedHdr != 0u) {
            baseRgb = min(baseRgb, 65000.0);
            fringeRgb = min(fringeRgb, 65000.0);
        }
        float4 fringeOut = float4(fringeRgb, saturate(hairAlpha * fringeFactor));
        if (counts.y != 0u && p.overflowPolicy == 0u) {
            baseRgb = (p.preExposedHdr != 0u) ? min(float3(1.0, 0.0, 1.0) * preExposure, 65000.0) : float3(1.0, 0.0, 1.0);
            fringeOut = float4(0.0);
        }
        bool useHairGuides = (counts.x > 0u) && (wCore >= 0.5);
        float outStdDepth = useHairGuides
            ? strandStandardDepth(f.camera, primaryHairDepth)
            : (hasOpaqueGeometry ? strandStandardDepth(f.camera, opaqueViewZ) : 1.0);
        float2 outMotionUv = useHairGuides
            ? primaryMotionUv
            : strandBackgroundMotionUv(p, f, tid.xy, opaqueViewZ, hasOpaqueGeometry);
        resolveUniform(p.baseColor)[tid.xy] = float4(baseRgb, 1.0);
        resolveUniform(p.fringeColor)[tid.xy] = fringeOut;
        resolveUniform(p.primaryDepth)[tid.xy] = outStdDepth;
        resolveUniform(p.motionVectors)[tid.xy] = outMotionUv;
    }
    if (p.publishScreenTraceHistory != 0u) {
        float opaqueDevZ = resolveStrandOpaqueReversedZ(p, f, tid.xy);
        float hairAlpha = saturate(1.0 - transmission);
        float historyDevZ = (counts.x > 0u && hairAlpha >= p.lumenGiParams.z)
            ? max(opaqueDevZ, strandReversedZDepth(f.camera, primaryHairDepth))
            : opaqueDevZ;
        resolveUniform(p.screenHistoryDepth)[tid.xy] = historyDevZ;
        resolveUniform(p.screenHistoryColor)[tid.xy] = float4(clamp(physResult, 0.0, 65000.0), 1.0);
    }
}

// ============================================================================
// Pass 8: Hair-Aware Temporal AA & Post-TAA / Post-DLSS Fringe Composite
// ============================================================================
float3 strandTonemap(float3 c)
{
    float l = max(max(c.r, c.g), c.b);
    return c / (1.0 + max(l, 0.0));
}

float3 strandInverseTonemap(float3 c)
{
    float l = clamp(max(max(c.r, c.g), c.b), 0.0, 0.9999);
    return c / (1.0 - l);
}

float3 strandRgbToYCoCg(float3 c)
{
    float y  =  0.25 * c.r + 0.50 * c.g + 0.25 * c.b;
    float co =  0.50 * c.r              - 0.50 * c.b;
    float cg = -0.25 * c.r + 0.50 * c.g - 0.25 * c.b;
    return float3(y, co, cg);
}

float3 strandYCoCgToRgb(float3 ycc)
{
    float t = ycc.x - ycc.z;
    return max(float3(t + ycc.y, ycc.x + ycc.z, t - ycc.y), float3(0.0));
}

float3 strandClipHistoryAabb(float3 aabbMin, float3 aabbMax, float3 history, float3 center)
{
    float3 boxCenter = 0.5 * (aabbMax + aabbMin);
    float3 boxExtent = max(0.5 * (aabbMax - aabbMin), float3(1e-5));
    float3 vClip = history - boxCenter;
    float3 vUnit = vClip / boxExtent;
    float maxUnit = max(abs(vUnit.x), max(abs(vUnit.y), abs(vUnit.z)));
    if (maxUnit > 1.0) {
        return boxCenter + vClip / maxUnit;
    }
    return history;
}

float4 strandSampleHistoryCatmullRom4(
    Texture2D<float4> historyTex, SamplerState linearSampler, float2 uv, float2 texSize, float2 invTexSize)
{
    float2 samplePos = uv * texSize;
    float2 texPos1 = floor(samplePos - 0.5) + 0.5;
    float2 f = samplePos - texPos1;
    float2 w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    float2 w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    float2 w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    float2 w3 = f * f * (-0.5 + 0.5 * f);
    float2 w12 = w1 + w2;
    float2 offset12 = w2 / max(w12, float2(1e-5));
    float2 tc0 = (texPos1 - 1.0) * invTexSize;
    float2 tc3 = (texPos1 + 2.0) * invTexSize;
    float2 tc12 = (texPos1 + offset12) * invTexSize;

    float4 result = float4(0.0);
    result += historyTex.SampleLevel(linearSampler, float2(tc12.x, tc0.y), 0.0) * (w12.x * w0.y);
    result += historyTex.SampleLevel(linearSampler, float2(tc0.x, tc12.y), 0.0) * (w0.x * w12.y);
    result += historyTex.SampleLevel(linearSampler, float2(tc12.x, tc12.y), 0.0) * (w12.x * w12.y);
    result += historyTex.SampleLevel(linearSampler, float2(tc3.x, tc12.y), 0.0) * (w3.x * w12.y);
    result += historyTex.SampleLevel(linearSampler, float2(tc12.x, tc3.y), 0.0) * (w12.x * w3.y);
    float weightSum = (w12.x * w0.y) + (w0.x * w12.y) + (w12.x * w12.y) + (w3.x * w12.y) + (w12.x * w3.y);
    return max(result / max(weightSum, 1e-5), float4(0.0));
}

float3 strandSampleHistoryCatmullRom(
    Texture2D<float4> historyTex, SamplerState linearSampler, float2 uv, float2 texSize, float2 invTexSize)
{
    return strandSampleHistoryCatmullRom4(historyTex, linearSampler, uv, texSize, invTexSize).rgb;
}

float4 strandSampleTransparentBilateral(
    Texture2D<float4> transTex,
    Texture2D<float> transDepthTex,
    bool hasOpaqueDepth,
    float centerOpaqueRevZ,
    float2 sampleUv,
    float2 tSize,
    int2 tMaxPx)
{
    float2 coord = sampleUv * tSize - 0.5;
    int2 basePx = int2(floor(coord));
    float2 f = saturate(coord - float2(basePx));
    int2 p00 = clamp(basePx + int2(0, 0), int2(0, 0), tMaxPx);
    int2 p10 = clamp(basePx + int2(1, 0), int2(0, 0), tMaxPx);
    int2 p01 = clamp(basePx + int2(0, 1), int2(0, 0), tMaxPx);
    int2 p11 = clamp(basePx + int2(1, 1), int2(0, 0), tMaxPx);

    float4 c00 = transTex.Load(int3(p00, 0));
    float4 c10 = transTex.Load(int3(p10, 0));
    float4 c01 = transTex.Load(int3(p01, 0));
    float4 c11 = transTex.Load(int3(p11, 0));

    if (hasOpaqueDepth && centerOpaqueRevZ > 0.0) {
        float d00 = transDepthTex.Load(int3(p00, 0));
        float d10 = transDepthTex.Load(int3(p10, 0));
        float d01 = transDepthTex.Load(int3(p01, 0));
        float d11 = transDepthTex.Load(int3(p11, 0));
        // Reject background transparent texels that sit strictly behind a foreground
        // opaque silhouette (e.g. metal knee-guard / straps) to prevent dark edge halos.
        if (d00 > 0.0 && centerOpaqueRevZ > d00 * 1.0005) { c00 = float4(0.0, 0.0, 0.0, 1.0); }
        if (d10 > 0.0 && centerOpaqueRevZ > d10 * 1.0005) { c10 = float4(0.0, 0.0, 0.0, 1.0); }
        if (d01 > 0.0 && centerOpaqueRevZ > d01 * 1.0005) { c01 = float4(0.0, 0.0, 0.0, 1.0); }
        if (d11 > 0.0 && centerOpaqueRevZ > d11 * 1.0005) { c11 = float4(0.0, 0.0, 0.0, 1.0); }
    }
    return lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void strandTemporalResolveMain(uint3 tid : SV_DispatchThreadID)
{
    StrandTemporalResolveParams p = getParameters<StrandTemporalResolveParams>();
    if (tid.x >= p.width || tid.y >= p.height) { return; }

    int2 px = int2(tid.xy);
    int2 maxPx = int2(int(p.width) - 1, int(p.height) - 1);
    float2 texSize = float2(float(p.width), float(p.height));
    float2 invTexSize = 1.0 / max(texSize, float2(1.0));
    float2 uv = (float2(tid.xy) + 0.5) * invTexSize;

    Texture2D<float4> baseTex = resolveUniform(p.baseColor);
    float3 currBase = max(baseTex.Load(int3(px, 0)).rgb, float3(0.0));
    float3 resolvedBase = currBase;

    uint4 currIdentity = uint4(0xffffffffu, 0xffffffffu, 0u, 0u);
    if ((p.hasStrandIdentity & 1u) != 0u) {
        currIdentity = resolveUniform(p.strandIdentity).Load(int3(px, 0));
        resolveUniform(p.outHistoryIdentity)[tid.xy] = currIdentity;
    }

    if (p.temporalAA != 0u) {
        if (p.historyValid != 0u) {
            // 1. 3x3 closest-depth velocity dilation (standard [0,1] depth: smallest value is closest foreground).
            int2 bestPx = px;
            if (p.hasDepth != 0u) {
                Texture2D<float> depthTex = resolveUniform(p.depth);
                float minDepth = 2.0;
                [unroll] for (int dy = -1; dy <= 1; ++dy) {
                    [unroll] for (int dx = -1; dx <= 1; ++dx) {
                        int2 sp = clamp(px + int2(dx, dy), int2(0, 0), maxPx);
                        float d = depthTex.Load(int3(sp, 0));
                        if (d < minDepth) {
                            minDepth = d;
                            bestPx = sp;
                        }
                    }
                }
            }

            float2 vel = (p.hasMotion != 0u)
                ? resolveUniform(p.motionVectors).Load(int3(bestPx, 0))
                : float2(0.0, 0.0);
            float2 prevUv = uv + vel;
            if (prevUv.x >= 0.0 && prevUv.y >= 0.0 && prevUv.x <= 1.0 && prevUv.y <= 1.0) {
                // 2. 3x3 Karis-tonemapped YCoCg neighborhood statistics (prevents bright hair highlight fireflies).
                float3 m1 = float3(0.0);
                float3 m2 = float3(0.0);
                float3 nMin = float3(1e9);
                float3 nMax = float3(-1e9);
                float3 currTm = strandRgbToYCoCg(strandTonemap(currBase));
                [unroll] for (int dy = -1; dy <= 1; ++dy) {
                    [unroll] for (int dx = -1; dx <= 1; ++dx) {
                        int2 sp = clamp(px + int2(dx, dy), int2(0, 0), maxPx);
                        float3 s = max(baseTex.Load(int3(sp, 0)).rgb, float3(0.0));
                        float3 ycc = strandRgbToYCoCg(strandTonemap(s));
                        m1 += ycc;
                        m2 += ycc * ycc;
                        nMin = min(nMin, ycc);
                        nMax = max(nMax, ycc);
                    }
                }
                float3 mean = m1 * (1.0 / 9.0);
                float3 stddev = sqrt(max(m2 * (1.0 / 9.0) - mean * mean, float3(0.0)));

                float pixelSpeed = length(vel * texSize);
                float speedFactor = saturate(pixelSpeed * 0.25);
                float gamma = lerp(max(p.params.y, 0.5), 0.75, speedFactor * saturate(p.params.z));
                float alpha = clamp(lerp(p.params.x, min(p.params.x * 2.5, 0.45), speedFactor), 0.02, 1.0);

                // Occlusion / disocclusion check using Fiber.identity (strandId + root-to-tip u).
                if ((p.hasStrandIdentity & 2u) != 0u) {
                    Texture2D<uint4> histIdTex = resolveUniform(p.historyIdentity);
                    int2 prevPx = clamp(int2(floor(prevUv * texSize)), int2(0, 0), maxPx);
                    if (currIdentity.x != 0xffffffffu) {
                        float currU = asfloat(currIdentity.z);
                        bool matchedStrand = false;
                        [unroll] for (int dy = -1; dy <= 1; ++dy) {
                            [unroll] for (int dx = -1; dx <= 1; ++dx) {
                                int2 sp = clamp(prevPx + int2(dx, dy), int2(0, 0), maxPx);
                                uint4 hid = histIdTex.Load(int3(sp, 0));
                                if (hid.x == currIdentity.x && abs(asfloat(hid.z) - currU) <= 0.18) {
                                    matchedStrand = true;
                                }
                            }
                        }
                        if (!matchedStrand) {
                            gamma = min(gamma, 0.55);
                            alpha = max(alpha, 0.75);
                        }
                    } else {
                        uint4 hid = histIdTex.Load(int3(prevPx, 0));
                        if (hid.x != 0xffffffffu) {
                            // Moving strand vacated this background pixel: reject stale hair history.
                            gamma = min(gamma, 0.50);
                            alpha = max(alpha, 0.85);
                        }
                    }
                }

                float3 clipMin = max(nMin, mean - gamma * stddev);
                float3 clipMax = min(nMax, mean + gamma * stddev);

                // 3. Sharp 5-tap Catmull-Rom history reprojection + variance AABB clipping.
                Texture2D<float4> histTex = resolveUniform(p.historyColor);
                float3 histRgb = strandSampleHistoryCatmullRom(
                    histTex, resolveUniform(p.linearSampler), prevUv, texSize, invTexSize);
                if (p.preExposedHdr != 0u) {
                    histRgb *= max(p.prevToCurrExposureScale, 1e-6);
                }
                float3 histYcc = strandRgbToYCoCg(strandTonemap(histRgb));
                float3 clippedYcc = strandClipHistoryAabb(clipMin, clipMax, histYcc, currTm);

                float3 blendedYcc = lerp(clippedYcc, currTm, alpha);
                resolvedBase = strandInverseTonemap(strandYCoCgToRgb(blendedYcc));
            }
        }
        float3 histOut = (p.preExposedHdr != 0u) ? min(max(resolvedBase, float3(0.0)), float3(65000.0)) : max(resolvedBase, float3(0.0));
        resolveUniform(p.outHistory)[tid.xy] = float4(histOut, 1.0);
    }

    // 4. Post-TAA / Post-DLSS analytical ALPHA_BLEND OIT composite (unjittered + depth-ordered with dense hair).
    // Sampling premultiplied (radiance, transmittance) at uv - jitter * invTransparentSize aligns jittered
    // VBuffer/Deferred OIT layers 1:1 onto unjittered DLSS-SR output with zero dither noise and zero ghosting.
    float3 finalRgb = resolvedBase;
    if (p.hasTransparent != 0u) {
        float2 tUv = saturate(uv - p.transparentUvParams.xy * p.transparentUvParams.zw);
        float2 tSize = 1.0 / max(p.transparentUvParams.zw, float2(1e-6));
        int2 tMaxPx = max(int2(tSize) - int2(1, 1), int2(0, 0));
        int2 tPx = clamp(int2(floor(tUv * tSize)), int2(0, 0), tMaxPx);
        float tRevZ = (p.hasTransparentDepth != 0u) ? resolveUniform(p.transparentDepth).Load(int3(tPx, 0)) : 0.0;
        float opaqueRevZ = (p.hasOpaqueDepth != 0u) ? resolveUniform(p.opaqueDepth).Load(int3(tPx, 0)) : 0.0;
        bool occludedByForegroundHair = false;
        if (p.hasTransparentDepth != 0u && p.hasStrandDepth != 0u) {
            float sRevZ = resolveUniform(p.strandDepth).Load(int3(tPx, 0));
            if (sRevZ > 0.0 && tRevZ > 0.0 && sRevZ > tRevZ * 1.0001) {
                occludedByForegroundHair = true;
            }
        }
        if (!occludedByForegroundHair) {
            Texture2D<float4> transTex = resolveUniform(p.transparentLayer);
            SamplerState linSamp = resolveUniform(p.linearSampler);
            bool useBilateral = (p.hasTransparentDepth != 0u && p.hasOpaqueDepth != 0u);
            float4 tLayer = useBilateral
                ? strandSampleTransparentBilateral(
                    transTex, resolveUniform(p.transparentDepth), true, opaqueRevZ, tUv, tSize, tMaxPx)
                : transTex.SampleLevel(linSamp, tUv, 0.0);
            if (p.hasTransparentDepth != 0u) {
                Texture2D<float> tDepthTex = resolveUniform(p.transparentDepth);
                float dL = tDepthTex.Load(int3(clamp(tPx + int2(-1, 0), int2(0, 0), tMaxPx), 0));
                float dR = tDepthTex.Load(int3(clamp(tPx + int2( 1, 0), int2(0, 0), tMaxPx), 0));
                float dU = tDepthTex.Load(int3(clamp(tPx + int2( 0,-1), int2(0, 0), tMaxPx), 0));
                float dD = tDepthTex.Load(int3(clamp(tPx + int2( 0, 1), int2(0, 0), tMaxPx), 0));
                bool cHas = tRevZ > 0.0;
                bool lHas = dL > 0.0 && (!useBilateral || opaqueRevZ <= dL * 1.0005);
                bool rHas = dR > 0.0 && (!useBilateral || opaqueRevZ <= dR * 1.0005);
                bool uHas = dU > 0.0 && (!useBilateral || opaqueRevZ <= dU * 1.0005);
                bool dHas = dD > 0.0 && (!useBilateral || opaqueRevZ <= dD * 1.0005);
                if (cHas != lHas || cHas != rHas || cHas != uHas || cHas != dHas) {
                    // Silhouette-only edge-tangent AA: smooths 1-spp geometry outer contours without
                    // touching interior lace detail or bleeding background veils onto foreground armor.
                    float aL = lHas ? transTex.Load(int3(clamp(tPx + int2(-1, 0), int2(0, 0), tMaxPx), 0)).a : 1.0;
                    float aR = rHas ? transTex.Load(int3(clamp(tPx + int2( 1, 0), int2(0, 0), tMaxPx), 0)).a : 1.0;
                    float aU = uHas ? transTex.Load(int3(clamp(tPx + int2( 0,-1), int2(0, 0), tMaxPx), 0)).a : 1.0;
                    float aD = dHas ? transTex.Load(int3(clamp(tPx + int2( 0, 1), int2(0, 0), tMaxPx), 0)).a : 1.0;
                    float2 grad = float2(aR - aL, aD - aU);
                    float gradLenSq = dot(grad, grad);
                    if (gradLenSq > 1e-4) {
                        float2 tangent = float2(-grad.y, grad.x) * rsqrt(gradLenSq);
                        float2 stepUv = tangent * (0.75 * p.transparentUvParams.zw);
                        float4 tPos = useBilateral
                            ? strandSampleTransparentBilateral(transTex, tDepthTex, true, opaqueRevZ, saturate(tUv + stepUv), tSize, tMaxPx)
                            : transTex.SampleLevel(linSamp, saturate(tUv + stepUv), 0.0);
                        float4 tNeg = useBilateral
                            ? strandSampleTransparentBilateral(transTex, tDepthTex, true, opaqueRevZ, saturate(tUv - stepUv), tSize, tMaxPx)
                            : transTex.SampleLevel(linSamp, saturate(tUv - stepUv), 0.0);
                        tLayer = tLayer * 0.50 + (tPos + tNeg) * 0.25;
                    }
                }
            }
            float transmittance = saturate(tLayer.a);
            float3 transRgb = max(tLayer.rgb, float3(0.0));
            if (any(isnan(transRgb)) || any(isinf(transRgb))) { transRgb = float3(0.0); }
            float transPreExposure = (p.preExposedHdr != 0u) ? max(p.hdrPreExposure, 1e-6) : 1.0;
            finalRgb = finalRgb * transmittance + transRgb * transPreExposure;
        }
    }

    // 5. Post-TAA / Post-DLSS premultiplied flyaway fringe composite with wake-free alpha-clamped history.
    // Keeping fringe strictly separate from baseColor guarantees zero background contamination / haloing,
    // while 3x3-clamped fringe history smooths stationary sub-pixel jitter and clears vacated wakes immediately.
    if (p.hasFringe != 0u && p.params.w > 0.0) {
        Texture2D<float4> fringeTex = resolveUniform(p.fringeColor);
        float4 currFringe = (p.fringeUpscale != 0u)
            ? fringeTex.SampleLevel(resolveUniform(p.linearSampler), uv, 0.0)
            : fringeTex.Load(int3(px, 0));
        currFringe = float4(max(currFringe.rgb, float3(0.0)), saturate(currFringe.a));
        float4 resolvedFringe = currFringe;

        if (p.temporalAA != 0u) {
            if (p.historyValid != 0u && p.fringeUpscale == 0u) {
                // Use the flyaway strand's OWN velocity when available (from Fiber.motion), falling back to bgVel.
                float2 bgVel = (p.hasMotion != 0u)
                    ? resolveUniform(p.motionVectors).Load(int3(px, 0))
                    : float2(0.0, 0.0);
                float2 fringeVel = bgVel;
                if (p.hasStrandMotion != 0u && currFringe.a > 1e-4) {
                    float2 hairPxDelta = resolveUniform(p.strandMotion).Load(int3(px, 0)).xy;
                    fringeVel = hairPxDelta * invTexSize;
                }
                float2 prevFringeUv = uv + fringeVel;
                if (prevFringeUv.x >= 0.0 && prevFringeUv.y >= 0.0 && prevFringeUv.x <= 1.0 && prevFringeUv.y <= 1.0) {
                    float4 fMin = currFringe;
                    float4 fMax = currFringe;
                    [unroll] for (int dy = -1; dy <= 1; ++dy) {
                        [unroll] for (int dx = -1; dx <= 1; ++dx) {
                            int2 sp = clamp(px + int2(dx, dy), int2(0, 0), maxPx);
                            float4 fs = fringeTex.Load(int3(sp, 0));
                            fs = float4(max(fs.rgb, float3(0.0)), saturate(fs.a));
                            fMin = min(fMin, fs);
                            fMax = max(fMax, fs);
                        }
                    }
                    // If a pixel has no fringe now AND its neighbor velocity shows moving hair vacated it,
                    // clear immediately to avoid any trailing ghosting wake; otherwise clamp to 3x3 bounds.
                    float relPixelSpeed = length((fringeVel - bgVel) * texSize);
                    if (fMax.a > 1e-4) {
                        float4 histFringe = strandSampleHistoryCatmullRom4(
                            resolveUniform(p.historyFringe), resolveUniform(p.linearSampler), prevFringeUv, texSize, invTexSize);
                        if (p.preExposedHdr != 0u) {
                            histFringe.rgb *= max(p.prevToCurrExposureScale, 1e-6);
                        }
                        histFringe = clamp(float4(max(histFringe.rgb, float3(0.0)), saturate(histFringe.a)), fMin, fMax);
                        float fringePixelSpeed = length(fringeVel * texSize);
                        float speedFactorF = saturate(max(fringePixelSpeed, relPixelSpeed) * 0.35);
                        float fringeBlend = (currFringe.a < 1e-3 && histFringe.a > 0.01)
                            ? lerp(p.params.x, 0.85, saturate(fMax.a > 0.0 ? speedFactorF : 1.0))
                            : clamp(lerp(p.params.x, 0.55, speedFactorF), 0.06, 0.70);
                        // Also check neighbor hair motion on empty pixels (currFringe.a == 0) so vacated wakes clear instantly.
                        if (currFringe.a < 1e-3 && p.hasStrandMotion != 0u) {
                            float maxNeighborSpeed = 0.0;
                            Texture2D<float4> smTex = resolveUniform(p.strandMotion);
                            [unroll] for (int dy = -1; dy <= 1; ++dy) {
                                [unroll] for (int dx = -1; dx <= 1; ++dx) {
                                    int2 sp = clamp(px + int2(dx, dy), int2(0, 0), maxPx);
                                    maxNeighborSpeed = max(maxNeighborSpeed, length(smTex.Load(int3(sp, 0)).xy - bgVel * texSize));
                                }
                            }
                            if (maxNeighborSpeed > 0.35) {
                                fringeBlend = 1.0;
                            }
                        }
                        // Strand-ID disocclusion/crossing rejection for fringe history.
                        if ((p.hasStrandIdentity & 2u) != 0u) {
                            Texture2D<uint4> histIdTex = resolveUniform(p.historyIdentity);
                            int2 prevFringePx = clamp(int2(floor(prevFringeUv * texSize)), int2(0, 0), maxPx);
                            if (currIdentity.x != 0xffffffffu) {
                                float currU = asfloat(currIdentity.z);
                                bool matchedFringe = false;
                                [unroll] for (int dy = -1; dy <= 1; ++dy) {
                                    [unroll] for (int dx = -1; dx <= 1; ++dx) {
                                        int2 sp = clamp(prevFringePx + int2(dx, dy), int2(0, 0), maxPx);
                                        uint4 hid = histIdTex.Load(int3(sp, 0));
                                        if (hid.x == currIdentity.x && abs(asfloat(hid.z) - currU) <= 0.18) {
                                            matchedFringe = true;
                                        }
                                    }
                                }
                                if (!matchedFringe) {
                                    fringeBlend = max(fringeBlend, 0.85);
                                }
                            } else if (currFringe.a < 1e-3 && histIdTex.Load(int3(prevFringePx, 0)).x != 0xffffffffu) {
                                fringeBlend = 1.0;
                            }
                        }
                        resolvedFringe = lerp(histFringe, currFringe, fringeBlend);
                    } else {
                        resolvedFringe = float4(0.0);
                    }
                }
            }
            float4 histFringeOut = resolvedFringe;
            if (p.preExposedHdr != 0u) {
                histFringeOut.rgb = min(max(histFringeOut.rgb, float3(0.0)), float3(65000.0));
            }
            resolveUniform(p.outHistoryFringe)[tid.xy] = histFringeOut;
        }

        float fAlpha = saturate(resolvedFringe.a * p.params.w);
        finalRgb = max(resolvedFringe.rgb * p.params.w, float3(0.0)) + (1.0 - fAlpha) * finalRgb;
    }
    float3 outFinalRgb = (p.preExposedHdr != 0u) ? min(max(finalRgb, float3(0.0)), float3(65000.0)) : max(finalRgb, float3(0.0));
    resolveUniform(p.outColor)[tid.xy] = float4(outFinalRgb, 1.0);
}
