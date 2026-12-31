#language slang 2026
module StrandNeuralPtTrainSample;

import ShaderCore;
import Material;
import RTXCRHair;
import RTXCRMaterialParameters;
import NeuralHairShading;
import WorkingColor;
using Metallic;
using Metallic.Material;
#include "../../../Source/Runtime/Render/Core/StrandParameters.h"
#include "../../../Source/Runtime/Render/Core/GroomRayTracingParameters.h"
#include "../../../Source/Runtime/Render/Core/StrandNeuralTrainParameters.h"
import ParameterRoot;

static const float kPtPi = 3.14159265359f;
static const float kPtTwoPi = 6.28318530718f;
static const float kPtInvPi = 0.31830988618f;
static const uint kPtEnvFilterWidth = 256u;
static const uint kPtEnvFilterHeight = 128u;
static const uint kPtEnvFilterLayers = 8u;

float3 ptSafeNormalize(float3 v, float3 fallback)
{
    float l2 = dot(v, v);
    return l2 > 1e-16f ? (v * rsqrt(l2)) : fallback;
}

float3 ptStrandPosition(float3 basePos, float u, float phase, float amplitude)
{
    float sway = u * u * amplitude;
    return basePos + float3(sin(phase + basePos.y * 2.5f) * sway, 0.0f, cos(phase * 0.7f + basePos.x * 2.5f) * sway * 0.5f);
}

float ptUnpackU(uint packed)
{
    return float(packed & 0xffffu) * (1.0f / 65535.0f);
}

uint ptPackHalf2(float a, float b)
{
    return (f32tof16(a) & 0xFFFFu) | (f32tof16(b) << 16u);
}

uint ptPcgNext(inout uint state)
{
    state = state * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

float ptPcgFloat(inout uint state)
{
    return float(ptPcgNext(state) >> 8u) * (1.0f / 16777216.0f);
}

float3 ptClampContrib(float3 c, float maxLum)
{
    if (any(isnan(c)) || any(isinf(c))) { return float3(0.0f); }
    c = max(c, float3(0.0f));
    float lum = Metallic.WorkingColor::luminance(c);
    if (lum > maxLum) {
        c *= (maxLum / max(lum, 1e-6f));
    }
    return c;
}

// ---------------------------------------------------------------------------
// Exact Chiang et al. (2016) Hair BCSDF Eval + Importance Sampler
// ---------------------------------------------------------------------------

float ptWrapPi(float angle)
{
    return angle - kPtTwoPi * round(angle * (0.5f * kPtInvPi));
}

float ptBesselI0ExpScaled(float x)
{
    float ax = abs(x);
    if (ax <= 3.75f) {
        float y = ax / 3.75f;
        float t = y * y;
        float poly = 1.0f + t * (3.5156229f + t * (3.0899424f + t * (1.2067492f
                   + t * (0.2659732f + t * (0.0360768f + t * 0.0045813f)))));
        return exp(-ax) * poly;
    }
    float t = 3.75f / ax;
    float poly = 0.39894228f + t * (0.01328592f + t * (0.00225319f + t * (-0.00157565f
               + t * (0.00916281f + t * (-0.02057706f + t * (0.02635537f
               + t * (-0.01647633f + t * 0.00392377f)))))));
    return poly * rsqrt(ax);
}

float ptEvalHairMp(float sinThetaI, float cosThetaI, float sinThetaO, float cosThetaO, float v)
{
    float vSafe = max(v, 1e-5f);
    float invV = 1.0f / vSafe;
    float a = cosThetaI * cosThetaO * invV;
    float b = sinThetaI * sinThetaO * invV;
    float arg = min(a - b - invV, 0.0f);
    float denom = (2.0f * invV < 1e-3f) ? (2.0f - 2.0f * invV) : (vSafe * (1.0f - exp(-2.0f * invV)));
    return exp(arg) * ptBesselI0ExpScaled(a) / max(denom, 1e-7f);
}

float ptFresnelDielectric(float cosThetaI, float eta)
{
    float c = clamp(cosThetaI, 0.0f, 1.0f);
    float sin2T = (1.0f - c * c) / (eta * eta);
    float ct = sqrt(max(0.0f, 1.0f - sin2T));
    float rParl = (eta * c - ct) / max(eta * c + ct, 1e-6f);
    float rPerp = (c - eta * ct) / max(c + eta * ct, 1e-6f);
    return 0.5f * (rParl * rParl + rPerp * rPerp);
}

float ptTrimmedLogistic(float x, float s)
{
    float sSafe = max(s, 1e-5f);
    float e = exp(-abs(x) / sSafe);
    float onePlusE = 1.0f + e;
    float pdf = e / max(sSafe * onePlusE * onePlusE, 1e-12f);
    float z = max(tanh(min(0.5f * kPtPi / sSafe, 10.0f)), 1e-6f);
    return pdf / z;
}

struct PtHairRoughness
{
    float v0, v1, v2, v3, s;
};

PtHairRoughness ptComputeHairRoughness(float betaM, float betaN)
{
    float bm = clamp(betaM, 0.05f, 1.0f);
    float bn = clamp(betaN, 0.05f, 1.0f);
    float bm2 = bm * bm;
    float bm4 = bm2 * bm2;
    float bm20 = bm4 * bm4 * bm4 * bm4 * bm4;
    float rM = 0.726f * bm + 0.812f * bm2 + 3.7f * bm20;
    float bn2 = bn * bn;
    float bn4 = bn2 * bn2;
    float bn22 = bn4 * bn4 * bn4 * bn4 * bn4 * bn2;
    PtHairRoughness rp;
    rp.v0 = rM * rM;
    rp.v1 = 0.25f * rp.v0;
    rp.v2 = 4.0f * rp.v0;
    rp.v3 = 4.0f * rp.v0;
    rp.s = 0.6266570686577501f * (0.265f * bn + 1.194f * bn2 + 5.372f * bn22);
    return rp;
}

void ptComputeAttenuations(
    float h, float sinThetaO, float cosThetaO, float eta, float3 sigmaA,
    out float3 A0, out float3 A1, out float3 A2, out float3 A3,
    out float gammaO, out float gammaT)
{
    float sinThetaT = sinThetaO / eta;
    float cosThetaT = sqrt(max(1e-8f, 1.0f - sinThetaT * sinThetaT));
    float etaP = sqrt(max(eta * eta - sinThetaO * sinThetaO, 1e-6f)) / max(cosThetaO, 1e-4f);
    gammaO = asin(clamp(h, -1.0f, 1.0f));
    float cosGammaO = sqrt(max(0.0f, 1.0f - h * h));
    float sinGammaT = clamp(h / etaP, -1.0f, 1.0f);
    gammaT = asin(sinGammaT);
    float cosGammaT = sqrt(max(0.0f, 1.0f - sinGammaT * sinGammaT));
    float F = ptFresnelDielectric(cosThetaO * cosGammaO, eta);
    float3 T = exp(-2.0f * max(sigmaA, float3(0.0f)) * (cosGammaT / cosThetaT));
    float omf = 1.0f - F;
    float3 FT = F * T;
    A0 = float3(F);
    A1 = (omf * omf) * T;
    A2 = A1 * FT;
    A3 = (A2 * FT) / max(float3(1.0f) - FT, float3(1e-6f));
}

void ptComputeCuticleShifted(float sinThetaO, float cosThetaO, float alphaRad, out float sinO[4], out float cosO[4])
{
    float sinA = sin(alphaRad);
    float cosA = cos(alphaRad);
    float sin2A = 2.0f * cosA * sinA;
    float cos2A = cosA * cosA - sinA * sinA;
    float sin4A = 2.0f * cos2A * sin2A;
    float cos4A = cos2A * cos2A - sin2A * sin2A;
    sinO[0] = sinThetaO * cos2A - cosThetaO * sin2A;
    cosO[0] = abs(cosThetaO * cos2A + sinThetaO * sin2A);
    sinO[1] = sinThetaO * cosA + cosThetaO * sinA;
    cosO[1] = abs(cosThetaO * cosA - sinThetaO * sinA);
    sinO[2] = sinThetaO * cos4A + cosThetaO * sin4A;
    cosO[2] = abs(cosThetaO * cos4A - sinThetaO * sin4A);
    sinO[3] = sinThetaO;
    cosO[3] = cosThetaO;
}

float3 ptEvalChiangSingleScattering(
    float3 T, float3 wo, float3 wi, float3 sigmaA,
    float betaM, float betaN, float alphaRad, float eta)
{
    float sinThetaO = clamp(dot(wo, T), -1.0f, 1.0f);
    float cosThetaO = sqrt(max(0.0f, 1.0f - sinThetaO * sinThetaO));
    float sinThetaI = clamp(dot(wi, T), -1.0f, 1.0f);
    float cosThetaI = sqrt(max(0.0f, 1.0f - sinThetaI * sinThetaI));

    float3 woPerp = wo - T * sinThetaO;
    float3 wiPerp = wi - T * sinThetaI;
    float perpLen2 = dot(woPerp, woPerp) * dot(wiPerp, wiPerp);
    float cosPhi = (perpLen2 > 1e-12f) ? clamp(dot(woPerp, wiPerp) * rsqrt(perpLen2), -1.0f, 1.0f) : 1.0f;
    float phi = acos(cosPhi);

    PtHairRoughness rp = ptComputeHairRoughness(betaM, betaN);
    float sinO[4], cosO[4];
    ptComputeCuticleShifted(sinThetaO, cosThetaO, alphaRad, sinO, cosO);

    float M0 = ptEvalHairMp(sinThetaI, cosThetaI, sinO[0], cosO[0], rp.v0);
    float M1 = ptEvalHairMp(sinThetaI, cosThetaI, sinO[1], cosO[1], rp.v1);
    float M2 = ptEvalHairMp(sinThetaI, cosThetaI, sinO[2], cosO[2], rp.v2);
    float M3 = ptEvalHairMp(sinThetaI, cosThetaI, sinO[3], cosO[3], rp.v3);

    static const float kGlH[3] = { 0.2386191861f, 0.6612093865f, 0.9324695142f };
    static const float kGlW[3] = { 0.2339569673f, 0.1803807865f, 0.0856622462f };
    float3 an0 = float3(0.0f), an1 = float3(0.0f), an2 = float3(0.0f), an3 = float3(0.0f);
    [unroll]
    for (int j = 0; j < 3; ++j) {
        float3 A0, A1, A2, A3;
        float gO, gT;
        ptComputeAttenuations(kGlH[j], sinThetaO, cosThetaO, eta, sigmaA, A0, A1, A2, A3, gO, gT);
        float w = kGlW[j];
        float phi0 = -2.0f * gO;
        float phi1 = 2.0f * gT - 2.0f * gO + kPtPi;
        float phi2 = 4.0f * gT - 2.0f * gO + kPtTwoPi;
        float n0 = ptTrimmedLogistic(ptWrapPi(phi - phi0), rp.s) + ptTrimmedLogistic(ptWrapPi(phi + phi0), rp.s);
        float n1 = ptTrimmedLogistic(ptWrapPi(phi - phi1), rp.s) + ptTrimmedLogistic(ptWrapPi(phi + phi1), rp.s);
        float n2 = ptTrimmedLogistic(ptWrapPi(phi - phi2), rp.s) + ptTrimmedLogistic(ptWrapPi(phi + phi2), rp.s);
        an0 += (w * n0) * A0;
        an1 += (w * n1) * A1;
        an2 += (w * n2) * A2;
        an3 += (w * kPtInvPi) * A3;
    }
    return M0 * an0 + M1 * an1 + M2 * an2 + M3 * an3;
}

float3 ptSampleChiangDir(
    float3 T, float3 wo, float3 sigmaA, float betaM, float betaN, float alphaRad, float eta,
    float uH, float uLobe, float u1, float u2, float u3,
    out float3 outWeight)
{
    float sinThetaO = clamp(dot(wo, T), -1.0f, 1.0f);
    float cosThetaO = sqrt(max(0.0f, 1.0f - sinThetaO * sinThetaO));
    float h = 2.0f * uH - 1.0f;
    float3 A[4];
    float gammaO, gammaT;
    ptComputeAttenuations(h, sinThetaO, cosThetaO, eta, sigmaA, A[0], A[1], A[2], A[3], gammaO, gammaT);

    float c[4];
    float cSum = 0.0f;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        c[i] = max(A[i].x, max(A[i].y, A[i].z)) + 1e-6f;
        cSum += c[i];
    }
    float uSel = uLobe * cSum;
    int lobe = 3;
    float acc = 0.0f;
    [unroll]
    for (int i = 0; i < 3; ++i) {
        acc += c[i];
        if (uSel <= acc) { lobe = i; break; }
    }
    float pLobe = c[lobe] / max(cSum, 1e-8f);
    outWeight = A[lobe] / max(pLobe, 1e-8f);

    PtHairRoughness rp = ptComputeHairRoughness(betaM, betaN);
    float vs[4] = { rp.v0, rp.v1, rp.v2, rp.v3 };
    float sinOp[4], cosOp[4];
    ptComputeCuticleShifted(sinThetaO, cosThetaO, alphaRad, sinOp, cosOp);

    float vp = vs[lobe];
    float u1Safe = max(u1, 1e-5f);
    float cosT = clamp(1.0f + vp * log(u1Safe + (1.0f - u1Safe) * exp(-2.0f / max(vp, 1e-6f))), -1.0f, 1.0f);
    float sinT = sqrt(max(0.0f, 1.0f - cosT * cosT));
    float sinThetaI = clamp(-cosT * sinOp[lobe] + sinT * cos(kPtTwoPi * u2) * cosOp[lobe], -1.0f, 1.0f);
    float cosThetaI = sqrt(max(0.0f, 1.0f - sinThetaI * sinThetaI));

    float u3Safe = clamp(u3, 1e-6f, 1.0f - 1e-6f);
    float phi = 0.0f;
    if (lobe < 3) {
        float k = tanh(min(0.5f * kPtPi / max(rp.s, 1e-5f), 10.0f));
        float arg = k * (2.0f * u3Safe - 1.0f);
        float dphi = clamp(rp.s * log(max(1.0f + arg, 1e-7f) / max(1.0f - arg, 1e-7f)), -kPtPi, kPtPi);
        float Phi = 2.0f * float(lobe) * gammaT - 2.0f * gammaO + float(lobe) * kPtPi;
        phi = Phi + dphi;
    } else {
        phi = kPtTwoPi * u3Safe;
    }

    float3 woPerp = wo - T * sinThetaO;
    float perpLen2 = dot(woPerp, woPerp);
    float3 uPerp, vPerp;
    if (perpLen2 > 1e-10f) {
        uPerp = woPerp * rsqrt(perpLen2);
        vPerp = cross(T, uPerp);
    } else {
        Metallic.Hair.buildHairOrthonormalBasis(T, uPerp, vPerp);
    }
    return ptSafeNormalize(T * sinThetaI + (uPerp * cos(phi) + vPerp * sin(phi)) * cosThetaI, wo);
}

float3 ptSampleCosineHemisphere(float3 N, float u1, float u2)
{
    float r = sqrt(saturate(u1));
    float phi = kPtTwoPi * u2;
    float z = sqrt(max(0.0f, 1.0f - saturate(u1)));
    float3 T, B;
    Metallic.Hair.buildHairOrthonormalBasis(N, T, B);
    return ptSafeNormalize(T * (r * cos(phi)) + B * (r * sin(phi)) + N * z, N);
}

// ---------------------------------------------------------------------------
// Metallic Material + Environment + RayQuery Helpers
// ---------------------------------------------------------------------------

void ptResolveStrandMaterial(
    StrandNeuralPtSampleParams p,
    uint matIdx,
    float strandRand,
    out float3 outSigmaA,
    out float3 outTransRgb,
    out float outBetaM,
    out float outBetaN,
    out float outAlphaRad,
    out float outEta)
{
    SceneMaterialData raw = p.materials.load(min(matIdx, max(p.ptMeta.w, 1u) - 1u));
    RTXCRHairMaterialParameters fp = sceneFiberParameters(raw);
    float varAmp = saturate(p.miscParams.y);
    if (varAmp > 0.0f) {
        float delta = (strandRand - 0.5f) * 2.0f * varAmp;
        float melSpan = 0.004f + 0.24f * fp.melanin.x * (1.0f - fp.melanin.x);
        float rSpan = 0.012f + 0.18f * fp.roughnessIOR.x;
        fp.melanin.x = saturate(fp.melanin.x + delta * melSpan);
        fp.roughnessIOR.x = clamp(fp.roughnessIOR.x + delta * rSpan, 0.04f, 0.95f);
        float dyeW = saturate(fp.diffuseTint.w);
        if (dyeW > 1e-4f) {
            fp.baseColor.rgb = clamp(fp.baseColor.rgb * (1.0f + delta * 0.16f * dyeW), float3(0.002f), float3(0.98f));
        }
    }
    outBetaM = clamp(fp.roughnessIOR.x, 0.05f, 0.95f);
    outBetaN = clamp(fp.roughnessIOR.y, 0.06f, 0.95f);
    outEta = fp.roughnessIOR.z > 0.0f ? fp.roughnessIOR.z : 1.55f;
    outAlphaRad = fp.roughnessIOR.w * (kPtPi / 180.0f);

    float bn = outBetaN;
    float betaPoly = 5.969f + bn * (-0.215f + bn * (2.532f + bn * (-10.73f + bn * (5.574f + 0.245f * bn))));
    float dyeWeight = saturate(fp.diffuseTint.w);
    if (fp.melanin.w > 1.5f) {
        outSigmaA = Metallic.RTXCR.absorptionCoefficientFromMelanin(fp.melanin.x, fp.melanin.y);
    } else if (dyeWeight >= 0.9999f) {
        float3 sq = log(max(fp.baseColor.rgb, float3(0.002f))) / betaPoly;
        outSigmaA = sq * sq;
    } else {
        float3 sMel = Metallic.RTXCR.absorptionCoefficientFromMelaninNormalized(fp.melanin.x, fp.melanin.y);
        if (dyeWeight > 1e-4f) {
            float3 sq = log(max(fp.baseColor.rgb, float3(0.002f))) / betaPoly;
            outSigmaA = lerp(sMel, sq * sq, dyeWeight);
        } else {
            outSigmaA = sMel;
        }
    }
    outTransRgb = exp2(-2.0f * max(outSigmaA, float3(0.0f)) * Metallic.Hair.kHairNeuralLog2E);
    bool isAuthoredFF = fp.baseColor.w > 1.5f;
    float ffDiffW = isAuthoredFF ? saturate(fp.melanin.z) : 0.0f;
    if (ffDiffW > 1e-4f) {
        float f0 = (outEta - 1.0f) / max(outEta + 1.0f, 1e-4f);
        float fCyl = lerp(f0 * f0, 0.16f, 0.35f);
        float3 eqT = (saturate(fp.diffuseTint.rgb) - float3(fCyl)) / max(1.0f - fCyl, 1e-4f);
        outTransRgb = saturate((1.0f - ffDiffW) * outTransRgb + ffDiffW * eqT);
    }
}

float3 ptRotateEnvDir(float3 dir, float radians)
{
    float s = sin(radians);
    float c = cos(radians);
    return float3(c * dir.x - s * dir.z, dir.y, s * dir.x + c * dir.z);
}

float2 ptEnvDirToUv(float3 dir)
{
    return float2(atan2(dir.z, dir.x) * (0.5f / kPtPi) + 0.5f, acos(clamp(dir.y, -1.0f, 1.0f)) * (1.0f / kPtPi));
}

float3 ptSampleEnvRadianceRaw(StrandNeuralPtSampleParams p, float3 worldDir)
{
    uint flags = p.ptCounts.w;
    if ((flags & kStrandPtTrainFlagHasEnvRadiance) == 0u || p.envParams.x <= 0.0f) {
        return float3(0.0f);
    }
    float3 localDir = ptRotateEnvDir(ptSafeNormalize(worldDir, float3(0.0f, 1.0f, 0.0f)), p.envParams.y);
    return max(resolveUniform(p.envRadiance).SampleLevel(resolveUniform(p.envSampler), ptEnvDirToUv(localDir), 0.0f).rgb, float3(0.0f));
}

float3 ptSampleEnvSpecular(StrandNeuralPtSampleParams p, float3 worldDir, float roughness)
{
    uint flags = p.ptCounts.w;
    if ((flags & kStrandPtTrainFlagHasEnvIBL) == 0u || p.envParams.x <= 0.0f) {
        return float3(0.0f);
    }
    float3 localDir = ptRotateEnvDir(ptSafeNormalize(worldDir, float3(0.0f, 1.0f, 0.0f)), p.envParams.y);
    float2 uv = ptEnvDirToUv(localDir);
    float level = saturate(roughness) * float(kPtEnvFilterLayers - 1u);
    uint lo = uint(floor(level));
    uint hi = min(lo + 1u, kPtEnvFilterLayers - 1u);
    float fl = frac(level);
    if ((flags & kStrandPtTrainFlagHasEnvPrefilteredTex) != 0u) {
        Texture2DArray<float4> tex = resolveUniform(p.envPrefilteredTex);
        SamplerState samp = resolveUniform(p.envPrefilteredSampler);
        float3 a = (lo == 0u && (flags & kStrandPtTrainFlagHasEnvRadiance) != 0u)
            ? max(resolveUniform(p.envRadiance).SampleLevel(resolveUniform(p.envSampler), uv, 0.0f).rgb, float3(0.0f)) * p.envParams.x
            : max(tex.SampleLevel(samp, float3(uv, float(lo)), 0.0f).rgb, float3(0.0f)) * p.envParams.x;
        if (hi == lo || fl < 1e-4f) { return a; }
        float3 b = max(tex.SampleLevel(samp, float3(uv, float(hi)), 0.0f).rgb, float3(0.0f)) * p.envParams.x;
        return lerp(a, b, fl);
    }
    return ptSampleEnvRadianceRaw(p, worldDir) * p.envParams.x;
}

float3 ptEvalEnvIrradianceSH(StrandNeuralPtSampleParams p, float3 worldNormal)
{
    uint flags = p.ptCounts.w;
    if ((flags & kStrandPtTrainFlagHasEnvIBL) == 0u || p.envParams.x <= 0.0f) {
        return float3(0.0f);
    }
    float3 localN = ptRotateEnvDir(ptSafeNormalize(worldNormal, float3(0.0f, 1.0f, 0.0f)), p.envParams.y);
    SH::L2RGB sh;
    [unroll] for (uint i = 0u; i < 9u; ++i) {
        sh.c[i] = p.envIrradianceSH.load(i).rgb;
    }
    return max(SH::evaluate(sh, localN), float3(0.0f)) * p.envParams.x;
}

bool ptIntersectCapsule(BufferSpan<StrandSegmentHot> segs, uint segIdx, float3 origin, float3 dir, float tMin, float tMax, out float outT)
{
    outT = tMax;
    StrandSegmentHot s = segs.load(segIdx);
    if (s.params.z <= 0.0f) { return false; }
    float3 p0 = s.a.xyz; float r0 = max(s.a.w, 1e-5f);
    float3 p1 = s.b.xyz; float r1 = max(s.b.w, 1e-5f);
    float3 v = p1 - p0; float dr = r1 - r0; float3 w = origin - p0;
    float bestT = tMax; bool hitAny = false;
    float k2 = dot(v, v) - dr * dr;
    if (k2 > 1e-12f) {
        float invK2 = 1.0f / k2;
        float u0 = (dot(v, w) + r0 * dr) * invK2;
        float u1 = dot(v, dir) * invK2;
        float3 q0 = w - v * u0; float3 q1 = dir - v * u1;
        float rho0 = r0 + dr * u0; float rho1 = dr * u1;
        float A = dot(q1, q1) - rho1 * rho1;
        float B = dot(q0, q1) - rho0 * rho1;
        if (abs(A) > 1e-12f) {
            float tc = -B / A;
            float3 qTc = q0 + q1 * tc;
            float rhoTc = rho0 + rho1 * tc;
            float d2 = -(dot(qTc, qTc) - rhoTc * rhoTc) / A;
            if (d2 >= 0.0f) {
                float d = sqrt(d2);
                float tN = tc - d; float uN = u0 + tN * u1;
                if (tN >= tMin && tN < bestT && uN >= 0.0f && uN <= 1.0f && (r0 + dr * uN) > 0.0f) {
                    bestT = tN; hitAny = true;
                } else {
                    float tF = tc + d; float uF = u0 + tF * u1;
                    if (tF >= tMin && tF < bestT && uF >= 0.0f && uF <= 1.0f && (r0 + dr * uF) > 0.0f) {
                        bestT = tF; hitAny = true;
                    }
                }
            }
        }
    }
    [unroll]
    for (uint cap = 0u; cap < 2u; ++cap) {
        float3 c = (cap == 0u) ? p0 : p1;
        float r = (cap == 0u) ? r0 : r1;
        float3 oc = origin - c;
        float tc = -dot(oc, dir);
        float3 perp = oc + dir * tc;
        float disc = r * r - dot(perp, perp);
        if (disc >= 0.0f) {
            float sr = sqrt(disc);
            float ts = tc - sr;
            if (ts < tMin) { ts = tc + sr; }
            if (ts >= tMin && ts < bestT) { bestT = ts; hitAny = true; }
        }
    }
    outT = bestT;
    return hitAny;
}

bool ptTraceClosest(
    RaytracingAccelerationStructure sceneTlas,
    StrandNeuralPtSampleParams p,
    float3 origin, float3 dir, float tMin, float tMax,
    bool useHwLss, bool firstHit,
    out uint outInstId, out uint outPrimIdx, out float outHitT)
{
    outInstId = 0u; outPrimIdx = 0u; outHitT = tMax;
    RayDesc ray;
    ray.Origin = origin; ray.Direction = dir; ray.TMin = tMin; ray.TMax = tMax;
    if (useHwLss) {
        if (firstHit) {
            RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH> q;
            q.TraceRayInline(sceneTlas, RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH, 0xFFu, ray);
            while (q.Proceed()) {}
            if (q.CommittedStatus() == COMMITTED_NOTHING) { return false; }
            outInstId = q.CommittedInstanceID(); outPrimIdx = q.CommittedPrimitiveIndex(); outHitT = q.CommittedRayT();
            return true;
        }
        RayQuery<RAY_FLAG_FORCE_OPAQUE> q;
        q.TraceRayInline(sceneTlas, RAY_FLAG_FORCE_OPAQUE, 0xFFu, ray);
        while (q.Proceed()) {}
        if (q.CommittedStatus() == COMMITTED_NOTHING) { return false; }
        outInstId = q.CommittedInstanceID(); outPrimIdx = q.CommittedPrimitiveIndex(); outHitT = q.CommittedRayT();
        return true;
    }
    RayQuery<RAY_FLAG_NONE> q;
    q.TraceRayInline(sceneTlas, RAY_FLAG_NONE, 0xFFu, ray);
    while (q.Proceed()) {
        uint ct = q.CandidateType();
        if (ct == CANDIDATE_NON_OPAQUE_TRIANGLE) { q.CommitNonOpaqueTriangleHit(); }
        else if (ct == CANDIDATE_PROCEDURAL_PRIMITIVE && (q.CandidateInstanceID() & kGroomRayInstanceIdBit) != 0u) {
            float candT;
            if (ptIntersectCapsule(p.segmentsHot, q.CandidatePrimitiveIndex(), origin, dir, tMin, q.CommittedRayT(), candT)) {
                q.CommitProceduralPrimitiveHit(candT);
            }
        }
    }
    if (q.CommittedStatus() == COMMITTED_NOTHING) { return false; }
    outInstId = q.CommittedInstanceID(); outPrimIdx = q.CommittedPrimitiveIndex(); outHitT = q.CommittedRayT();
    return true;
}

bool ptTraceBounce0HairRay(
    RaytracingAccelerationStructure sceneTlas,
    StrandNeuralPtSampleParams p,
    float3 worldPos, float3 dir, uint maxSeg, bool useHwLss,
    out uint outInstId, out uint outPrimIdx, out float outHitT)
{
    outInstId = 0u; outPrimIdx = 0u; outHitT = 0.0f;
    float tCur = 1e-5f;
    [unroll]
    for (int iter = 0; iter < 3; ++iter) {
        uint instId, primIdx;
        float hitT;
        if (!ptTraceClosest(sceneTlas, p, worldPos, dir, tCur, 1e4f, useHwLss, false, instId, primIdx, hitT)) {
            return false;
        }
        if ((instId & kGroomRayInstanceIdBit) == 0u) {
            outInstId = instId; outPrimIdx = primIdx; outHitT = hitT;
            return true;
        }
        uint segIdx = min(primIdx, maxSeg);
        StrandSegmentHot hs = p.segmentsHot.load(segIdx);
        float3 segV = hs.b.xyz - hs.a.xyz;
        float len2 = dot(segV, segV);
        float u0 = saturate(dot(worldPos - hs.a.xyz, segV) / max(len2, 1e-12f));
        float3 c0 = lerp(hs.a.xyz, hs.b.xyz, u0);
        float r0 = max(lerp(hs.a.w, hs.b.w, u0), 1e-5f);
        float3 diff0 = worldPos - c0;
        if (iter < 2 && dot(diff0, diff0) <= (1.30f * r0) * (1.30f * r0)) {
            tCur = hitT + max(0.25f * r0, 2e-5f);
            continue;
        }
        outInstId = instId; outPrimIdx = primIdx; outHitT = hitT;
        return true;
    }
    return false;
}

float3 ptOffsetHairOrigin(float3 hitPos, float3 cU, float3 axisDir, float segLen, float rU, float3 dOut)
{
    float3 dPerp = dOut - axisDir * dot(dOut, axisDir);
    float p2 = dot(dPerp, dPerp);
    if (p2 > 1e-4f) {
        float3 radial = dPerp * rsqrt(p2);
        float axial = clamp(dot(hitPos - cU, axisDir), -0.5f * segLen, 0.5f * segLen);
        return cU + axisDir * axial + radial * (1.12f * rU) + dOut * (0.12f * rU);
    }
    return hitPos + dOut * (2.2f * rU);
}

void ptComputeGroomScreenUvBounds(StrandFrame f, out float2 uvMin, out float2 uvMax)
{
    if (f.optBoundsInvExtentFlag.w <= 0.5f) {
        uvMin = float2(0.0f, 0.0f);
        uvMax = float2(1.0f, 1.0f);
        return;
    }
    float3 bMin = f.optBoundsMinCharD.xyz;
    float3 bMax = bMin + (1.0f / max(f.optBoundsInvExtentFlag.xyz, float3(1e-5f)));
    uvMin = float2(1e30f, 1e30f);
    uvMax = float2(-1e30f, -1e30f);
    bool allInFront = true;
    [unroll]
    for (uint c = 0u; c < 8u; ++c) {
        float3 corner = float3(
            ((c & 1u) != 0u) ? bMax.x : bMin.x,
            ((c & 2u) != 0u) ? bMax.y : bMin.y,
            ((c & 4u) != 0u) ? bMax.z : bMin.z);
        float3 rel = corner - f.camera.eyeNear.xyz;
        float z = dot(rel, f.camera.forwardFar.xyz);
        if (z <= 1e-3f) { allInFront = false; break; }
        float halfH = (f.camera.rightTan.w <= 0.0f) ? (-f.camera.rightTan.w) : (z * f.camera.rightTan.w);
        float halfW = max(halfH * f.camera.upAspect.w, 1e-6f);
        float2 uv = float2(
            (dot(rel, f.camera.rightTan.xyz) / halfW) * 0.5f + 0.5f,
            (-dot(rel, f.camera.upAspect.xyz) / max(halfH, 1e-6f)) * 0.5f + 0.5f);
        uvMin = min(uvMin, uv);
        uvMax = max(uvMax, uv);
    }
    if (!allInFront) {
        uvMin = float2(0.0f, 0.0f);
        uvMax = float2(1.0f, 1.0f);
        return;
    }
    uvMin = saturate(uvMin - float2(0.02f, 0.02f));
    uvMax = saturate(uvMax + float2(0.02f, 0.02f));
    if ((uvMax.x - uvMin.x) < 0.02f || (uvMax.y - uvMin.y) < 0.02f) {
        uvMin = float2(0.0f, 0.0f);
        uvMax = float2(1.0f, 1.0f);
    }
}

void ptPackSample(
    float features[16],
    float3 eUpper, float3 eLower, float3 eSpec, float3 eBack, float wBack,
    float3 keyRad, float3 gtKeyMs, float3 gtEnvTotal, float sampleKind,
    uint2 px, float rootToTip,
    out HairTrainSample outS)
{
    outS.featHalf0 = uint4(
        ptPackHalf2(features[0], features[1]),
        ptPackHalf2(features[2], features[3]),
        ptPackHalf2(features[4], features[5]),
        ptPackHalf2(features[6], features[7]));
    outS.featHalf1 = uint4(
        ptPackHalf2(features[8], features[9]),
        ptPackHalf2(features[10], features[11]),
        ptPackHalf2(features[12], features[13]),
        ptPackHalf2(features[14], features[15]));
    outS.envHalf0 = uint4(
        ptPackHalf2(eUpper.x, eUpper.y),
        ptPackHalf2(eUpper.z, eLower.x),
        ptPackHalf2(eLower.y, eLower.z),
        ptPackHalf2(eSpec.x, eSpec.y));
    outS.envHalf1 = uint4(
        ptPackHalf2(eSpec.z, eBack.x),
        ptPackHalf2(eBack.y, eBack.z),
        0u, 0u);
    outS.keyRadWBack = float4(max(keyRad, float3(0.0f)), saturate(wBack));
    outS.gtKeyMsKind = float4(max(gtKeyMs, float3(0.0f)), sampleKind);
    outS.gtEnvTotal = float4(max(gtEnvTotal, float3(0.0f)), 1.0f);
    outS.metaPad = float4(float(px.x), float(px.y), rootToTip, 0.0f);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void strandNeuralPtTrainSampleMain(uint3 tid : SV_DispatchThreadID)
{
    StrandNeuralPtSampleParams p = getParameters<StrandNeuralPtSampleParams>();
    uint idx = tid.x;
    uint B = p.ptCounts.x;
    if (idx >= B) { return; }

    StrandFrame f = p.frame.load(0);
    if (f.width == 0u || f.height == 0u || f.segmentCount == 0u) { return; }

    uint rng = Metallic.Hair.hairPcgHash(idx + Metallic.Hair.hairPcgHash(p.ptMeta.x * 747796405u + 0x9E3779B9u));

    float2 uvMin, uvMax;
    ptComputeGroomScreenUvBounds(f, uvMin, uvMax);
    float2 boxExt = max(uvMax - uvMin, float2(1e-4f));
    float aspectBox = (boxExt.x * float(f.width)) / max(boxExt.y * float(f.height), 1.0f);
    uint cols = max(uint(round(sqrt(float(B) * max(aspectBox, 0.1f)))), 1u);
    uint rows = max((B + cols - 1u) / cols, 1u);

    RWTexture2D<uint4> countsTex = resolveUniform(p.counts);
    bool foundHair = false;
    uint2 hitPx = uint2(0u, 0u);
    [unroll]
    for (uint attempt = 0u; attempt < 4u; ++attempt) {
        float2 uv;
        if (attempt == 0u) {
            uint col = idx % cols;
            uint row = min(idx / cols, rows - 1u);
            float2 j = float2(ptPcgFloat(rng), ptPcgFloat(rng));
            uv = uvMin + ((float2(float(col), float(row)) + j) / float2(float(cols), float(rows))) * boxExt;
        } else {
            uv = uvMin + float2(ptPcgFloat(rng), ptPcgFloat(rng)) * boxExt;
        }
        uint2 px = uint2(clamp(int2(uv * float2(float(f.width), float(f.height))), int2(0, 0), int2(int(f.width) - 1, int(f.height) - 1)));
        if (countsTex[px].x > 0u) {
            foundHair = true;
            hitPx = px;
            break;
        }
    }
    if (!foundHair) { return; }

    uint pixelIdx = hitPx.y * f.width + hitPx.x;
    StrandVisibilityRecord r0 = p.records.load(pixelIdx);
    StrandSegmentHot s0 = p.segmentsHot.load(r0.segment);
    float rU = ptUnpackU(r0.uCoverage);
    float3 a0 = ptStrandPosition(s0.a.xyz, s0.params.x, f.phase, f.amplitude);
    float3 b0 = ptStrandPosition(s0.b.xyz, s0.params.y, f.phase, f.amplitude);
    float3 worldPos = lerp(a0, b0, rU);
    float3 T = ptSafeNormalize(b0 - a0, float3(0.0f, -1.0f, 0.0f));
    float rootToTip = lerp(s0.params.x, s0.params.y, rU);
    float3 wo = ptSafeNormalize(f.camera.eyeNear.xyz - worldPos, float3(0.0f, 0.0f, 1.0f));

    float3 sigmaA, transRgb;
    float betaM, betaN, alphaRad, eta;
    ptResolveStrandMaterial(p, s0.identity.z, s0.params.w, sigmaA, transRgb, betaM, betaN, alphaRad, eta);

    uint flags = p.ptCounts.w;
    bool useHwLss = (flags & kStrandPtTrainFlagUseHwLss) != 0u;
    bool hasEnvRad = (flags & kStrandPtTrainFlagHasEnvRadiance) != 0u;
    bool useLssShad = (flags & kStrandPtTrainFlagUseLssShadow) != 0u;
    bool emitSec = (flags & kStrandPtTrainFlagEmitSecondary) != 0u;
    bool hasOptCtx = (flags & kStrandPtTrainFlagHasOptContext) != 0u;
    bool hasVolMask = (flags & kStrandPtTrainFlagHasVolumeMask) != 0u;
    bool enableRimNeural = (flags & kStrandPtTrainFlagEnableRimNeural) != 0u;
    bool hasLssAuxRim = (flags & kStrandPtTrainFlagHasLssAuxRim) != 0u;
    bool hasLssAuxSun = (flags & kStrandPtTrainFlagHasLssAuxSun) != 0u;

    uint schemaVersion = max(p.ptMeta.z, 2u);
    bool isV4 = (schemaVersion >= 4u);

    float3 wiKey = ptSafeNormalize(p.keyDirFlag.xyz, float3(0.0f, 1.0f, 0.0f));
    float3 wiRim = ptSafeNormalize(p.rimDirFlag.xyz, float3(0.0f, 1.0f, 0.0f));
    float3 wiSun = ptSafeNormalize(p.sunDirPeak.xyz, float3(0.0f, 1.0f, 0.0f));
    bool hasKey = (p.keyDirFlag.w > 0.5f) && any(p.keyRad.xyz > float3(1e-5f));
    bool hasRim = (p.rimDirFlag.w > 0.5f) && any(p.rimRad.xyz > float3(1e-5f));
    bool hasSun = (p.sunDirPeak.w > 0.5f) && any(p.sunRadCap.xyz > float3(1e-5f));
    bool sunMergedToKey = hasSun && (dot(wiKey, wiSun) >= 0.985f);
    bool hasSeparateSun = hasSun && !sunMergedToKey;
    float3 effKeyRad = p.keyRad.xyz + (sunMergedToKey ? p.sunRadCap.xyz : float3(0.0f));
    float3 fillRad = p.rimRad.xyz;
    float3 extraSunRad = hasSeparateSun ? p.sunRadCap.xyz : float3(0.0f);

    // Optical context LUT (tauUp, tauDown, tauAvg)
    float tauUp = 0.0f, tauDown = 0.0f, tauAvg = 0.0f;
    if (hasOptCtx && f.optBoundsInvExtentFlag.w > 0.5f) {
        float3 uvw = saturate((worldPos - f.optBoundsMinCharD.xyz) * f.optBoundsInvExtentFlag.xyz);
        float4 ctx = resolveUniform(p.opticalContextLut).SampleLevel(resolveUniform(p.linearSampler), uvw, 0.0f);
        float dScale = max(p.shadingParams.z, 0.05f);
        tauUp = max(ctx.x, 0.0f) * dScale;
        tauDown = max(ctx.y, 0.0f) * dScale;
        tauAvg = max(ctx.z, 0.0f) * dScale;
    }

    // Signed back transmittance (-wo)
    float signedBackTrans = 0.0f;
    float backBodyBlock = 0.0f;
    if (schemaVersion >= 3u && hasVolMask && f.optBoundsInvExtentFlag.w > 0.5f) {
        float tauBackSky, tauBackHead, tauBackNear, headAlphaBack, tHeadBack;
        Metallic.Hair.traceHairVolumeOpticalDepth(
            worldPos, -wo,
            f.optBoundsMinCharD.xyz, f.optBoundsInvExtentFlag.xyz, f.optBoundsMinCharD.w,
            max(p.shadingParams.z, 0.05f),
            resolveUniform(p.opticalVolumeMask), resolveUniform(p.linearSampler),
            tauBackSky, tauBackHead, tauBackNear, headAlphaBack, tHeadBack);
        float D = max(f.optBoundsMinCharD.w, 0.1f);
        float headDistW = 1.0f - smoothstep(0.07f * D, 0.17f * D, tHeadBack);
        float tSky = exp2(-min(tauBackSky, 12.0f) * Metallic.Hair.kHairNeuralLog2E);
        float tHead = exp2(-min(tauBackHead, 12.0f) * Metallic.Hair.kHairNeuralLog2E);
        signedBackTrans = lerp(tSky, -tHead * headDistW, headAlphaBack);
        backBodyBlock = headAlphaBack;
    }

    // Key light optical depth features (exact match to NativeStrands.slang)
    float tauKeyFeat = tauAvg, tauKeyNearFeat = 0.0f, signedLightKey = 0.0f;
    float dummyVis = 1.0f, dummyDbg = 0.0f;
    if (useLssShad) {
        float4 lssKey = resolveUniform(p.lssKeyTex).Load(int4(hitPx, 0, 0));
        Metallic.Hair.decodeHairLssTupleLinF5(lssKey, isV4, dummyVis, tauKeyFeat, tauKeyNearFeat, signedLightKey, dummyDbg);
    } else if (hasVolMask && f.optBoundsInvExtentFlag.w > 0.5f) {
        float tSky, tHead, tNear, hAlpha, hDist;
        Metallic.Hair.traceHairVolumeOpticalDepth(
            worldPos, wiKey,
            f.optBoundsMinCharD.xyz, f.optBoundsInvExtentFlag.xyz, f.optBoundsMinCharD.w,
            max(p.shadingParams.y, 0.05f),
            resolveUniform(p.opticalVolumeMask), resolveUniform(p.linearSampler),
            tSky, tHead, tNear, hAlpha, hDist);
        float tauBase = lerp(tSky, tHead, hAlpha);
        if (isV4) {
            tauKeyFeat = clamp(exp(lerp(log(1.0f + tauBase), log(1.0f + tauBase + 12.0f), hAlpha)) - 1.0f, 0.0f, 24.0f);
            tauKeyNearFeat = min(tNear, 12.0f);
            float eSky = exp2(-min(tSky, 12.0f) * Metallic.Hair.kHairNeuralLog2E);
            float eHead = exp2(-min(tHead, 12.0f) * Metallic.Hair.kHairNeuralLog2E);
            signedLightKey = lerp(eSky, -(0.5f + 0.5f * eHead), hAlpha);
        } else {
            tauKeyFeat = min(tauBase + 12.0f * hAlpha, 24.0f);
            tauKeyNearFeat = min(tNear, 12.0f);
        }
    } else {
        signedLightKey = exp2(-min(tauAvg, 12.0f) * Metallic.Hair.kHairNeuralLog2E);
    }

    float featKey[16];
    Metallic.Hair.buildHairNeuralFeaturesV4(
        T, wo, wiKey, signedBackTrans, signedLightKey,
        tauKeyFeat, tauKeyNearFeat, tauUp, tauDown, tauAvg,
        transRgb, betaM, betaN, schemaVersion, featKey);

    // Canonical environment triplet + eBack matching NativeStrands.slang
    float3 eUpper = float3(0.0f), eLower = float3(0.0f), eSpec = float3(0.0f), eBack = float3(0.0f);
    if ((flags & kStrandPtTrainFlagHasEnvIBL) != 0u && p.envParams.x > 0.0f) {
        eUpper = ptEvalEnvIrradianceSH(p, float3(0.0f, 1.0f, 0.0f)) * kPtInvPi;
        eLower = ptEvalEnvIrradianceSH(p, float3(0.0f, -1.0f, 0.0f)) * kPtInvPi;
        float3 woPerp = wo - T * dot(wo, T);
        float3 nFake = ptSafeNormalize(woPerp, float3(0.0f, 1.0f, 0.0f));
        float3 specDir = ptSafeNormalize(reflect(-wo, nFake), wo);
        float specRough = isV4 ? clamp(sqrt(betaM * betaM + 0.16f), 0.40f, 0.92f) : clamp(betaM * 0.72f + 0.12f, 0.14f, 0.88f);
        eSpec = ptSampleEnvSpecular(p, specDir, specRough);
        eBack = isV4 ? ptSampleEnvSpecular(p, -wo, clamp(0.65f * betaM + 0.15f, 0.15f, 0.85f)) : float3(0.0f);
    } else {
        eUpper = float3(p.miscParams.z);
        eLower = float3(p.miscParams.w);
        eSpec = 0.5f * (eUpper + eLower);
        eBack = eSpec;
    }
    float sBackPos = max(signedBackTrans, 0.0f) * (1.0f - backBodyBlock);
    float wBack = isV4 ? (0.25f * sBackPos * sBackPos) : 0.0f;

    // Unbiased Bounce-0 Multi-Bounce Chiang + Opaque Path Tracer
    RaytracingAccelerationStructure sceneTlas = resolveDescriptor(
        DescriptorHandle<RaytracingAccelerationStructure>(uint2(uint(p.sceneTlas), uint(p.sceneTlas >> 32u))));
    uint maxSeg = max(f.segmentCount, 1u) - 1u;
    uint maxBounces = clamp(p.ptCounts.z, 2u, 32u);
    static const float kFireflyClamp = 25.0f;

    float3 gtKeyMs = float3(0.0f);
    float3 gtFillMs = float3(0.0f);
    float3 gtSunMs = float3(0.0f);
    float3 gtEnvTotal = float3(0.0f);

    float3 bsdfW0;
    float3 rayDir = ptSampleChiangDir(
        T, wo, sigmaA, betaM, betaN, alphaRad, eta,
        ptPcgFloat(rng), ptPcgFloat(rng), ptPcgFloat(rng), ptPcgFloat(rng), ptPcgFloat(rng),
        bsdfW0);

    float3 throughput = bsdfW0;
    float3 rayOrigin = worldPos;
    float rayTMin = 1e-5f;

    for (uint bounce = 1u; bounce < maxBounces; ++bounce) {
        float maxTp = max(throughput.x, max(throughput.y, throughput.z));
        if (maxTp <= 1e-6f || any(isnan(throughput)) || any(isinf(throughput))) {
            break;
        }

        uint instId, primIdx;
        float hitT;
        bool hitAny = (bounce == 1u)
            ? ptTraceBounce0HairRay(sceneTlas, p, rayOrigin, rayDir, maxSeg, useHwLss, instId, primIdx, hitT)
            : ptTraceClosest(sceneTlas, p, rayOrigin, rayDir, rayTMin, 1e4f, useHwLss, false, instId, primIdx, hitT);

        if (!hitAny) {
            if (hasEnvRad && p.envParams.x > 0.0f) {
                float3 rawHdri = ptSampleEnvRadianceRaw(p, rayDir);
                float3 sunPart, resPart;
                Metallic.Hair.splitHdriSunAndResidual(
                    rayDir, rawHdri, p.envParams.x, wiSun, p.sunRadCap.w, hasSun, sunPart, resPart);
                gtEnvTotal += ptClampContrib(throughput * resPart, kFireflyClamp);
                if (bounce >= 2u && any(sunPart > float3(1e-6f))) {
                    float3 sc = ptClampContrib(throughput * sunPart, kFireflyClamp);
                    if (sunMergedToKey) { gtKeyMs += sc; }
                    else if (hasSeparateSun) { gtSunMs += sc; }
                }
            } else {
                float3 envRad = lerp(float3(p.miscParams.w), float3(p.miscParams.z), saturate(rayDir.y * 0.5f + 0.5f));
                gtEnvTotal += ptClampContrib(throughput * envRad, kFireflyClamp);
            }
            break;
        }

        float3 hitPos = rayOrigin + rayDir * hitT;
        float3 woHit = -rayDir;

        if ((instId & kGroomRayInstanceIdBit) != 0u) {
            uint segIdx = min(primIdx, maxSeg);
            StrandSegmentHot hs = p.segmentsHot.load(segIdx);
            float3 ha = ptStrandPosition(hs.a.xyz, hs.params.x, f.phase, f.amplitude);
            float3 hb = ptStrandPosition(hs.b.xyz, hs.params.y, f.phase, f.amplitude);
            float3 segVec = hb - ha;
            float segLen2 = dot(segVec, segVec);
            float segLen = sqrt(max(segLen2, 1e-12f));
            float uCurve = saturate(dot(hitPos - ha, segVec) / max(segLen2, 1e-10f));
            float3 cU = lerp(ha, hb, uCurve);
            float rU = max(lerp(hs.a.w, hs.b.w, uCurve), 1e-5f);
            float3 Thit = (segLen2 > 1e-12f) ? (segVec / segLen) : float3(0.0f, -1.0f, 0.0f);
            float hairTMin = max(1e-4f, 0.25f * rU);

            float3 sA, sTr;
            float bM, bN, aRad, hEta;
            ptResolveStrandMaterial(p, hs.identity.z, hs.params.w, sA, sTr, bM, bN, aRad, hEta);

            uint shInst, shPrim; float shT;
            if (hasKey) {
                float3 pKey = ptOffsetHairOrigin(hitPos, cU, Thit, segLen, rU, wiKey);
                if (!ptTraceClosest(sceneTlas, p, pKey, wiKey, hairTMin, 1e4f, useHwLss, true, shInst, shPrim, shT)) {
                    float3 Skey = ptEvalChiangSingleScattering(Thit, woHit, wiKey, sA, bM, bN, aRad, hEta);
                    gtKeyMs += ptClampContrib(throughput * p.keyRad.xyz * Skey, kFireflyClamp);
                }
            }
            if (hasRim) {
                float3 pRim = ptOffsetHairOrigin(hitPos, cU, Thit, segLen, rU, wiRim);
                if (!ptTraceClosest(sceneTlas, p, pRim, wiRim, hairTMin, 1e4f, useHwLss, true, shInst, shPrim, shT)) {
                    float3 Srim = ptEvalChiangSingleScattering(Thit, woHit, wiRim, sA, bM, bN, aRad, hEta);
                    gtFillMs += ptClampContrib(throughput * fillRad * Srim, kFireflyClamp);
                }
            }

            if (bounce + 1u >= maxBounces) { break; }
            float3 bsdfW;
            float3 wiNext = ptSampleChiangDir(
                Thit, woHit, sA, bM, bN, aRad, hEta,
                ptPcgFloat(rng), ptPcgFloat(rng), ptPcgFloat(rng), ptPcgFloat(rng), ptPcgFloat(rng),
                bsdfW);
            throughput *= bsdfW;
            rayOrigin = ptOffsetHairOrigin(hitPos, cU, Thit, segLen, rU, wiNext);
            rayDir = wiNext;
            rayTMin = hairTMin;
        } else {
            // Opaque head/bust/scene diffuse bounce (Lambertian rho = 0.12)
            float3 N = woHit;
            float3 surfOrigin = hitPos + N * max(1e-4f, 4e-4f * max(1.0f, length(hitPos)));
            static const float3 kOpaqueAlbedo = float3(0.12f, 0.12f, 0.12f);
            uint shInst, shPrim; float shT;
            if (hasKey && dot(N, wiKey) > 1e-4f) {
                if (!ptTraceClosest(sceneTlas, p, surfOrigin, wiKey, 1e-4f, 1e4f, useHwLss, true, shInst, shPrim, shT)) {
                    gtKeyMs += ptClampContrib(throughput * (kOpaqueAlbedo * kPtInvPi * dot(N, wiKey)) * p.keyRad.xyz, kFireflyClamp);
                }
            }
            if (hasRim && dot(N, wiRim) > 1e-4f) {
                if (!ptTraceClosest(sceneTlas, p, surfOrigin, wiRim, 1e-4f, 1e4f, useHwLss, true, shInst, shPrim, shT)) {
                    gtFillMs += ptClampContrib(throughput * (kOpaqueAlbedo * kPtInvPi * dot(N, wiRim)) * fillRad, kFireflyClamp);
                }
            }
            if (bounce + 1u >= maxBounces) { break; }
            throughput *= kOpaqueAlbedo;
            rayOrigin = surfOrigin;
            rayDir = ptSampleCosineHemisphere(N, ptPcgFloat(rng), ptPcgFloat(rng));
            rayTMin = 1e-4f;
        }

        float tpNext = max(throughput.x, max(throughput.y, throughput.z));
        if (bounce >= 10u && tpNext < 0.95f) {
            float pSurvive = max(tpNext, 0.05f);
            if (ptPcgFloat(rng) > pSurvive) { break; }
            throughput /= pSurvive;
        }
    }

    // Emit Primary (sampleKind = 0) into active Voronoi replay ring slot
    uint writeSlot = p.ptMeta.y;
    uint slotCap = p.ptCounts.y;
    uint slotBase = writeSlot * slotCap;
    uint slot0 = 0u;
    resolveUniform(p.outCounter.resource).InterlockedAdd(p.outCounter.byteOffset + writeSlot * 4u, 1u, slot0);
    if (slot0 < slotCap) {
        HairTrainSample sOut0;
        ptPackSample(
            featKey, eUpper, eLower, eSpec, eBack, wBack,
            effKeyRad, gtKeyMs, gtEnvTotal, 0.0f,
            hitPx, rootToTip, sOut0);
        p.outSamples.store(slotBase + slot0, sOut0);
    }

    // Optional 25% Zero-Extra-Ray Secondary (sampleKind = 1) for Rim or Separate Sun
    bool canRim = enableRimNeural && hasRim;
    bool canSun = hasSeparateSun;
    if (emitSec && (canRim || canSun) && ((idx & 3u) == 0u)) {
        bool doRim = canRim && (!canSun || ((((idx >> 2u) + p.ptMeta.x) & 1u) == 0u));
        float3 wiSec = doRim ? wiRim : wiSun;
        float3 radSec = doRim ? fillRad : extraSunRad;
        float3 gtSec = doRim ? gtFillMs : gtSunMs;
        int auxLyr = doRim ? 0 : 1;

        float tauSecFeat = tauAvg, tauSecNearFeat = 0.0f, signedLightSec = 0.0f;
        if (useLssShad && ((doRim && hasLssAuxRim) || (!doRim && hasLssAuxSun))) {
            float4 lssAux = resolveUniform(p.lssAuxTex).Load(int4(hitPx, auxLyr, 0));
            Metallic.Hair.decodeHairLssTupleLinF5(lssAux, isV4, dummyVis, tauSecFeat, tauSecNearFeat, signedLightSec, dummyDbg);
        } else if (hasVolMask && f.optBoundsInvExtentFlag.w > 0.5f) {
            float tSky, tHead, tNear, hAlpha, hDist;
            Metallic.Hair.traceHairVolumeOpticalDepth(
                worldPos, wiSec,
                f.optBoundsMinCharD.xyz, f.optBoundsInvExtentFlag.xyz, f.optBoundsMinCharD.w,
                max(p.shadingParams.z, 0.05f),
                resolveUniform(p.opticalVolumeMask), resolveUniform(p.linearSampler),
                tSky, tHead, tNear, hAlpha, hDist);
            float tauBase = lerp(tSky, tHead, hAlpha);
            if (isV4) {
                tauSecFeat = clamp(exp(lerp(log(1.0f + tauBase), log(1.0f + tauBase + 12.0f), hAlpha)) - 1.0f, 0.0f, 24.0f);
                tauSecNearFeat = min(tNear, 12.0f);
                float eSky = exp2(-min(tSky, 12.0f) * Metallic.Hair.kHairNeuralLog2E);
                float eHead = exp2(-min(tHead, 12.0f) * Metallic.Hair.kHairNeuralLog2E);
                signedLightSec = lerp(eSky, -(0.5f + 0.5f * eHead), hAlpha);
            } else {
                tauSecFeat = min(tauBase + 12.0f * hAlpha, 24.0f);
                tauSecNearFeat = min(tNear, 12.0f);
            }
        } else {
            signedLightSec = exp2(-min(tauAvg, 12.0f) * Metallic.Hair.kHairNeuralLog2E);
        }

        float featSec[16];
        Metallic.Hair.buildHairNeuralFeaturesV4(
            T, wo, wiSec, signedBackTrans, signedLightSec,
            tauSecFeat, tauSecNearFeat, tauUp, tauDown, tauAvg,
            transRgb, betaM, betaN, schemaVersion, featSec);

        uint slot1 = 0u;
        resolveUniform(p.outCounter.resource).InterlockedAdd(p.outCounter.byteOffset + writeSlot * 4u, 1u, slot1);
        if (slot1 < slotCap) {
            HairTrainSample sOut1;
            ptPackSample(
                featSec, eUpper, eLower, eSpec, eBack, wBack,
                radSec, gtSec, float3(0.0f), 1.0f,
                hitPx, rootToTip, sOut1);
            p.outSamples.store(slotBase + slot1, sOut1);
        }
    }
}
