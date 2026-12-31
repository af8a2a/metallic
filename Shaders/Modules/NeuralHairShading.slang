#language slang 2026
module NeuralHairShading;

import NeuralMlp16x8;
import WorkingColor;

namespace Metallic.Hair
{
// Neural Hair Multiple Scattering (schema v2 / v3 / v4.2, HairMultiScatterExp3).
// Matches e:\nerual-material\docs\neural_hair_ms_design.md §4-§11 and reuses the shared
// 16 -> (H x L) -> 8 FP16 ReLU MLP backend (CoopVec InferencingOptimal / Portable HFMA2).
public static const float kHairNeuralPi = 3.1415926535897932f;
public static const float kHairNeuralInvPi = 0.3183098861837907f;
public static const float kHairNeuralLn2 = 0.6931471805599453f;
public static const float kHairNeuralLog2E = 1.4426950408889634f;
public static const float kHairNeuralPhiMsCap = 4.0f;

public static const float kHairLssTauHairMax = 24.0f;
public static const float kHairLssTauHairK = 4.0f;
public static const float kHairLssTauHairScale = 7.0f / 6.0f;
public static const float kHairLssTauNearMax = 12.0f;
public static const float kHairLssTauNearK = 3.0f;
public static const float kHairLssTauNearScale = 1.25f;

public struct HairNeuralMlpOutput
{
    public float3 phiMs;  // Direct-light multiple scattering transfer (k >= 2) [sr^-1]
    public float3 psiEnv; // Total environment scattering transfer (k >= 1), capped <= whiteFurnaceCap
    public float rUp;     // Upper-hemisphere environment energy fraction (0, 1)
    public float rEnvSs;  // Single-bounce specular environment fraction (0, 1)
};

public float hairNeuralSigmoid(float x)
{
    float c = clamp(x, -8.0f, 8.0f);
    return 1.0f / (1.0f + exp(-c));
}

public void buildHairOrthonormalBasis(float3 n, out float3 t, out float3 b)
{
    float signZ = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (signZ + n.z);
    float bb = n.x * n.y * a;
    t = float3(1.0f + signZ * n.x * n.x * a, signZ * bb, -signZ * n.x);
    b = float3(bb, signZ + n.y * n.y * a, -n.y);
}

public uint hairPcgHash(uint v)
{
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

// Cranley-Patterson PCG spatial decorrelation + uninterrupted 2D R2 temporal sequence
public float2 sampleHairLssDiskXi(uint2 px, uint sampleIdx, uint lightId, uint frameIdx)
{
    uint h0 = hairPcgHash(px.x + hairPcgHash(px.y + hairPcgHash(sampleIdx * 13u + lightId * 101u + 17u)));
    uint h1 = hairPcgHash(h0 ^ 0x9E3779B9u);
    float2 base = float2(
        float(h0 >> 8u) * (1.0f / 16777216.0f),
        float(h1 >> 8u) * (1.0f / 16777216.0f));
    float t = float((frameIdx & 1023u) + 1u);
    return frac(base + t * float2(0.7548776662f, 0.5698402910f));
}

// Solid-angle-uniform Shirley-Chiu concentric spherical cap sampler
public float3 sampleHairConcentricDiskCone(float3 centerDir, float halfAngleRad, float2 xi)
{
    if (halfAngleRad <= 1e-5f) { return centerDir; }
    float2 uOff = 2.0f * xi - 1.0f;
    float r, phi;
    if (abs(uOff.x) < 1e-7f && abs(uOff.y) < 1e-7f) {
        r = 0.0f;
        phi = 0.0f;
    } else if (abs(uOff.x) > abs(uOff.y)) {
        r = uOff.x;
        phi = (0.25f * kHairNeuralPi) * (uOff.y / uOff.x);
    } else {
        r = uOff.y;
        phi = (0.5f * kHairNeuralPi) - (0.25f * kHairNeuralPi) * (uOff.x / uOff.y);
    }
    float cosMax = cos(halfAngleRad);
    float cosTheta = 1.0f - (r * r) * (1.0f - cosMax);
    float sinTheta = sqrt(max(0.0f, 1.0f - cosTheta * cosTheta));
    float3 t, b;
    buildHairOrthonormalBasis(centerDir, t, b);
    return normalize(t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + centerDir * cosTheta);
}

public float2 hairOctEncode(float3 n)
{
    float3 v = normalize(n);
    float invL1 = 1.0f / max(abs(v.x) + abs(v.y) + abs(v.z), 1e-6f);
    float2 p = v.xy * invL1;
    if (v.z < 0.0f) {
        float2 s = float2(p.x >= 0.0f ? 1.0f : -1.0f, p.y >= 0.0f ? 1.0f : -1.0f);
        p = (1.0f - abs(p.yx)) * s;
    }
    return clamp(p, float2(-1.0f), float2(1.0f));
}

public float3 hairOctDecode(float2 e)
{
    float3 v = float3(e.x, e.y, 1.0f - abs(e.x) - abs(e.y));
    if (v.z < 0.0f) {
        float2 s = float2(v.x >= 0.0f ? 1.0f : -1.0f, v.y >= 0.0f ? 1.0f : -1.0f);
        v.xy = (1.0f - abs(v.yx)) * s;
    }
    return normalize(v);
}

// P0 Zero-SFU Rational Nonlinear RGBA8_UNORM codec for Hair LSS tuples:
//   x = visSs [0, 1], y = tauHair [0, 24], z = tauNear [0, 12], w = headFrac [0, 1]
public float4 encodeHairLssTupleUnorm8(float4 linTuple)
{
    float th = clamp(linTuple.y, 0.0f, kHairLssTauHairMax);
    float tn = clamp(linTuple.z, 0.0f, kHairLssTauNearMax);
    return float4(
        saturate(linTuple.x),
        saturate((th * kHairLssTauHairScale) / (th + kHairLssTauHairK)),
        saturate((tn * kHairLssTauNearScale) / (tn + kHairLssTauNearK)),
        saturate(linTuple.w));
}

public float4 decodeHairLssTupleUnorm8(float4 encTuple)
{
    float uy = saturate(encTuple.y);
    float uz = saturate(encTuple.z);
    return float4(
        saturate(encTuple.x),
        min((kHairLssTauHairK * uy) / max(kHairLssTauHairScale - uy, 1e-4f), kHairLssTauHairMax),
        min((kHairLssTauNearK * uz) / max(kHairLssTauNearScale - uz, 1e-4f), kHairLssTauNearMax),
        saturate(encTuple.w));
}

public float4 ditherHairLssUnorm8(float4 normVal, uint2 px, uint layerSalt, uint frameIdx)
{
    uint h = hairPcgHash((px.x * 1973u) ^ (px.y * 9277u) ^ (layerSalt * 26699u) ^ (frameIdx * 1013904223u));
    float4 u = float4(
        float(h & 0xFFu),
        float((h >> 8u) & 0xFFu),
        float((h >> 16u) & 0xFFu),
        float((h >> 24u) & 0xFFu)) * (1.0f / 256.0f) - 0.5f;
    float4 interior = step(float4(1e-6f), normVal) * step(normVal, float4(1.0f - 1e-6f));
    return saturate(normVal + interior * (u * (1.0f / 255.0f)));
}

public uint packHairLssHistMetaBits(float3 unitDir, uint histLen, uint matId, bool valid)
{
    float2 oct = hairOctEncode(unitDir);
    uint qx = uint(clamp(round(saturate(oct.x * 0.5f + 0.5f) * 1023.0f), 0.0f, 1023.0f));
    uint qy = uint(clamp(round(saturate(oct.y * 0.5f + 0.5f) * 1023.0f), 0.0f, 1023.0f));
    uint hl = min(histLen, 63u);
    uint mi = matId & 3u;
    uint vl = valid ? 1u : 0u;
    return 0x40000000u | (vl << 28u) | (mi << 26u) | (hl << 20u) | (qy << 10u) | qx;
}

public uint2 packHairLssHistMetaRG32(
    float3 worldPos,
    float3 camPos,
    float3 camFwd,
    float3 unitDir,
    uint histLen,
    uint matId,
    bool valid)
{
    float viewZ = valid ? max(dot(worldPos - camPos, camFwd), 0.0f) : 0.0f;
    return uint2(asuint(viewZ), packHairLssHistMetaBits(unitDir, histLen, matId, valid));
}

// Fast-reject RG32_UINT metadata unpacker compatible with Metallic StrandCamera projection
public bool unpackHairLssHistMetaRG32Match(
    uint2 packedMeta,
    uint expectedMatId,
    int2 tapPx,
    float2 invDims,
    float4 camEyeNear,
    float4 camRightTan,
    float4 camUpAspect,
    float4 camForwardFar,
    out float3 outWorldPos,
    out float3 outDir,
    out uint outHistLen)
{
    uint bits = packedMeta.y;
    if ((bits & 0xFC000000u) != (0x50000000u | ((expectedMatId & 3u) << 26u))) {
        outWorldPos = float3(0.0f);
        outDir = float3(0.0f, 1.0f, 0.0f);
        outHistLen = 0u;
        return false;
    }
    uint qx = bits & 1023u;
    uint qy = (bits >> 10u) & 1023u;
    outHistLen = (bits >> 20u) & 63u;
    float2 oct = float2(float(qx), float(qy)) * (2.0f / 1023.0f) - 1.0f;
    outDir = hairOctDecode(oct);

    float viewZ = asfloat(packedMeta.x);
    float2 ndc = ((float2(tapPx) + 0.5f) * invDims) * 2.0f - 1.0f;
    if (camRightTan.w <= 0.0f) {
        float halfH = -camRightTan.w;
        outWorldPos = camEyeNear.xyz +
            camRightTan.xyz * (ndc.x * camUpAspect.w * halfH) -
            camUpAspect.xyz * (ndc.y * halfH) +
            camForwardFar.xyz * viewZ;
    } else {
        float3 ray = camForwardFar.xyz +
            camRightTan.xyz * (ndc.x * camUpAspect.w * camRightTan.w) -
            camUpAspect.xyz * (ndc.y * camRightTan.w);
        outWorldPos = camEyeNear.xyz + ray * viewZ;
    }
    return true;
}

// §10.3.5 + P0 Unified LinF5 log-linear penumbra decoder for nonlinear RGBA8_UNORM LSS tuples.
public void decodeHairLssTupleLinF5(
    float4 encodedLssTuple,
    bool isV4,
    out float outVisSs,
    out float outTauFeat,
    out float outTauNearFeat,
    out float outSignedLight,
    out float outTauDebug)
{
    float4 linTuple = decodeHairLssTupleUnorm8(encodedLssTuple);
    float visSs = linTuple.x;
    float tauHair = linTuple.y;
    float tauNearHair = linTuple.z;
    float headFrac = linTuple.w;

    outVisSs = visSs;
    outTauDebug = min(tauHair + 12.0f * headFrac, 24.0f);

    if (isV4) {
        float log1pOpen = log(1.0f + tauHair);
        float log1pHead = log(1.0f + tauHair + 12.0f);
        outTauFeat = clamp(exp(lerp(log1pOpen, log1pHead, headFrac)) - 1.0f, 0.0f, 24.0f);
        outTauNearFeat = tauNearHair;
        float tExp = exp2(-min(tauHair, 12.0f) * kHairNeuralLog2E);
        outSignedLight = lerp(tExp, -(0.5f + 0.5f * tExp), headFrac);
    } else {
        outTauFeat = outTauDebug;
        outTauNearFeat = min(tauNearHair + 12.0f * headFrac, 12.0f);
        outSignedLight = 0.0f;
    }
}

// §7.1 Progressive 18-step raymarch through 48^3 opticalVolumeMask (.x = localSigmaT, .y = headSolidMask)
// Used for Schema v3/v4 signedBackTrans (-wo) and optional Rim/Secondary optical depth.
public void traceHairVolumeOpticalDepth(
    float3 worldPos,
    float3 unitDir,
    float3 boundsMin,
    float3 boundsInvExtent,
    float charD,
    float densityScale,
    Texture3D<float4> opticalVolumeMask,
    SamplerState linearClamp,
    out float outTauSky,
    out float outTauHead,
    out float outTauNear,
    out float outHeadHitAlpha,
    out float outHeadDist)
{
    float3 invE = max(boundsInvExtent, float3(1e-5f));
    float3 bMax = boundsMin + (1.0f / invE);

    float tMin = 0.0f;
    float tMax = 1e6f;
    [unroll]
    for (int a = 0; a < 3; ++a) {
        float d = unitDir[a];
        if (abs(d) < 1e-7f) {
            if (worldPos[a] < boundsMin[a] || worldPos[a] > bMax[a]) {
                outTauSky = 0.0f;
                outTauHead = 0.0f;
                outTauNear = 0.0f;
                outHeadHitAlpha = 0.0f;
                outHeadDist = 1e6f;
                return;
            }
        } else {
            float invD = 1.0f / d;
            float t0 = (boundsMin[a] - worldPos[a]) * invD;
            float t1 = (bMax[a] - worldPos[a]) * invD;
            tMin = max(tMin, min(t0, t1));
            tMax = min(tMax, max(t0, t1));
        }
    }
    if (tMax <= max(tMin, 0.0f) + 1e-5f) {
        outTauSky = 0.0f;
        outTauHead = 0.0f;
        outTauNear = 0.0f;
        outHeadHitAlpha = 0.0f;
        outHeadDist = 1e6f;
        return;
    }

    float D = max(charD, 0.1f);
    float dNear = 0.08f * D;
    float headMinT = 0.022f * D;
    float dens = max(densityScale, 0.05f);

    float span = tMax - tMin;
    static const int kNumSteps = 18;
    static const float kInvSteps = 1.0f / float(kNumSteps);

    float tau = 0.0f;
    float tauNear = 0.0f;
    float prevT = tMin;
    float prevM = 0.0f;
    float maxM = 0.0f;
    bool crossedHalf = false;
    float tHead = 1e6f;
    float tauHead = 0.0f;
    float tauNearHead = 0.0f;
    float tAtMax = 1e6f;
    float tauAtMax = 0.0f;
    float tauNearAtMax = 0.0f;

    [unroll]
    for (int i = 0; i < kNumSteps; ++i) {
        float u = float(i + 1) * kInvSteps;
        float uW = lerp(u * sqrt(u), u * u, 0.35f);
        float t1 = tMin + span * uW;
        float ds = max(t1 - prevT, 1e-6f);
        float tMid = 0.5f * (prevT + t1);

        float3 uvwMid = (worldPos + unitDir * tMid - boundsMin) * invE;
        float2 volMid = opticalVolumeMask.SampleLevel(linearClamp, uvwMid, 0.0f).xy;
        float sig = max(volMid.x, 0.0f) * dens * (1.0f - smoothstep(0.25f, 0.75f, volMid.y));

        float3 uvw1 = (worldPos + unitDir * t1 - boundsMin) * invE;
        float mRaw = opticalVolumeMask.SampleLevel(linearClamp, uvw1, 0.0f).y;
        float gate1 = smoothstep(0.5f * headMinT, 1.25f * headMinT, t1);
        float mEff = mRaw * gate1;

        if (!crossedHalf && mEff >= 0.50f) {
            float fracStep = saturate((0.50f - prevM) / max(mEff - prevM, 1e-4f));
            tHead = prevT + fracStep * ds;
            tauHead = min(tau + sig * (fracStep * ds), 24.0f);
            tauNearHead = min(tauNear + sig * max(min(tHead, dNear) - prevT, 0.0f), 12.0f);
            crossedHalf = true;
        } else if (!crossedHalf && mEff > maxM) {
            tAtMax = t1;
            tauAtMax = min(tau + sig * ds, 24.0f);
            tauNearAtMax = min(tauNear + sig * max(min(t1, dNear) - prevT, 0.0f), 12.0f);
        }

        maxM = max(maxM, mEff);
        if (maxM >= 0.75f) {
            break;
        }

        tau += sig * ds;
        tauNear += sig * max(min(t1, dNear) - prevT, 0.0f);
        prevT = t1;
        prevM = mEff;

        if (tau >= 18.0f && !crossedHalf) {
            tau = 18.0f;
            break;
        }
    }

    float headAlpha = smoothstep(0.25f, 0.75f, maxM);
    float finalTauHead = crossedHalf ? tauHead : tauAtMax;
    float finalTauNearHead = crossedHalf ? tauNearHead : tauNearAtMax;
    float finalHeadDist = crossedHalf ? tHead : tAtMax;

    outTauSky = min(tau, 24.0f);
    outTauHead = min(finalTauHead, 24.0f);
    outTauNear = min(lerp(tauNear, finalTauNearHead, headAlpha), 12.0f);
    outHeadHitAlpha = headAlpha;
    outHeadDist = finalHeadDist;
}

// §11.3 Exact energy-conserving HDRI dominant-peak vs residual split
public void splitHdriSunAndResidual(
    float3 rayDir,
    float3 rawHdriRgb,
    float hdriScale,
    float3 sunDirRot,
    float hdriPeakCap,
    bool hasSunPeak,
    out float3 outSunRad,
    out float3 outResRad)
{
    float rawLum = Metallic.WorkingColor::luminance(rawHdriRgb);
    float alpha = (hasSunPeak && dot(rayDir, sunDirRot) >= 0.927f && rawLum > hdriPeakCap)
        ? ((rawLum - hdriPeakCap) / max(rawLum, 1e-6f))
        : 0.0f;
    outSunRad = rawHdriRgb * (alpha * hdriScale);
    outResRad = rawHdriRgb * ((1.0f - alpha) * hdriScale);
}

// Returns true when RGB transmittance T0 = exp(-2 * sigmaA) lies inside the natural eumelanin-pheomelanin
// training manifold where the single-pass 3-channel MLP is well-calibrated. Off-manifold hair (dyed tints
// such as SakuraRose/MidnightBlue and near-achromatic Silver/White) uses exact channel-independent
// Eumelanin-R manifold projection to preserve Chiang wavelength independence with zero hue shift.
public bool isHairTransOnMelaninManifold(float3 transRgb)
{
    if (transRgb.x < transRgb.y || transRgb.y < transRgb.z) {
        return false;
    }
    if (transRgb.x > 0.92f && transRgb.z > 0.84f) {
        return false;
    }
    float tR = clamp(transRgb.x, 1e-4f, 1.0f);
    float tEuG = pow(tR, 1.6634845f); // 0.697 / 0.419
    float tEuB = pow(tR, 3.2696897f); // 1.370 / 0.419
    float tPhG = pow(tR, 2.1390374f); // 0.400 / 0.187
    float tPhB = pow(tR, 5.6149733f); // 1.050 / 0.187
    return (transRgb.y <= tEuG + 0.04f && transRgb.y >= tPhG - 0.04f &&
            transRgb.z <= tEuB + 0.06f && transRgb.z >= tPhB - 0.06f);
}

// Project a single scalar transmittance t in [0, 1] onto the pure eumelanin curve
// T_eu(t) = (t, t^(0.697/0.419), t^(1.370/0.419)) so channel 0 outputs stay strictly on-manifold.
public float3 projectScalarTransToEumelanin(float t)
{
    float tc = clamp(t, 0.0f, 1.0f);
    float tSafe = max(tc, 1e-5f);
    return float3(tc, pow(tSafe, 1.6634845f), pow(tSafe, 3.2696897f));
}

// Locked 16D FP16-safe feature encoder supporting Schema v2, v3, and v4.2.
// All 16 elements lie strictly in [-1.5, 1.5].
public void buildHairNeuralFeaturesV4(
    float3 tangentWS,
    float3 wo,
    float3 wi,
    float signedBackTrans,
    float signedLightTrans,
    float tauLightOrTotal,
    float tauNearOrHair,
    float tauUp,
    float tauDown,
    float tauAvg,
    float3 sortedTransRgb,
    float betaM,
    float betaN,
    uint schemaVersion,
    out float features[16])
{
    float sinThetaO = clamp(dot(wo, tangentWS), -1.0f, 1.0f);
    float sinThetaI = clamp(dot(wi, tangentWS), -1.0f, 1.0f);

    float3 woPerp = wo - tangentWS * sinThetaO;
    float3 wiPerp = wi - tangentWS * sinThetaI;
    float perpLen2 = dot(woPerp, woPerp) * dot(wiPerp, wiPerp);
    float cosPhi = (perpLen2 > 1e-12f)
        ? clamp(dot(woPerp, wiPerp) * rsqrt(perpLen2), -1.0f, 1.0f)
        : 1.0f;

    float mu = clamp(dot(wo, wi), -1.0f, 1.0f);
    float tauL = max(tauLightOrTotal, 0.0f);
    float tauN = max(tauNearOrHair, 0.0f);
    float tauU = max(tauUp, 0.0f);
    float tauD = max(tauDown, 0.0f);
    float tauA = max(tauAvg, 0.0f);

    features[0] = sinThetaO;
    features[1] = sinThetaI;
    features[2] = cosPhi;
    features[3] = (schemaVersion >= 3u) ? clamp(signedBackTrans, -1.0f, 1.0f) : mu;
    features[4] = clamp(tangentWS.y, -1.0f, 1.0f);
    features[5] = min(log2(1.0f + tauL) * (kHairNeuralLn2 * 0.25f), 1.5f);
    features[6] = (schemaVersion >= 4u)
        ? clamp(signedLightTrans, -1.0f, 1.0f)
        : (1.0f - exp2(-tauL * kHairNeuralLog2E));
    features[7] = 1.0f - exp2(-tauN * kHairNeuralLog2E);
    features[8] = min(log2(1.0f + tauU) * (kHairNeuralLn2 * 0.25f), 1.5f);
    features[9] = min(log2(1.0f + tauD) * (kHairNeuralLn2 * 0.25f), 1.5f);
    features[10] = min(log2(1.0f + tauA) * (kHairNeuralLn2 * 0.25f), 1.5f);
    features[11] = saturate(sortedTransRgb.x);
    features[12] = saturate(sortedTransRgb.y);
    features[13] = saturate(sortedTransRgb.z);
    features[14] = clamp(betaM, 0.05f, 1.0f);
    features[15] = clamp(betaN, 0.05f, 1.0f);
}

// Backward-compatible Schema v2 feature encoder wrapper.
public void buildHairNeuralFeatures(
    float3 tangentWS,
    float3 wo,
    float3 wi,
    float tauLight,
    float tauNear,
    float tauUp,
    float tauDown,
    float tauAvg,
    float3 sortedTransRgb,
    float betaM,
    float betaN,
    out float features[16])
{
    buildHairNeuralFeaturesV4(
        tangentWS, wo, wi, 0.0f, 0.0f,
        tauLight, tauNear, tauUp, tauDown, tauAvg,
        sortedTransRgb, betaM, betaN, 2u, features);
}

// Decode raw 8D MLP logits using HairMultiScatterExp3 + Sigmoid + white-furnace safety cap.
public HairNeuralMlpOutput decodeHairNeuralOutput(
    float logits[8],
    float4 decodeParams) // x: logitMin (-10), y: logitMax (6), z: expShift (3), w: whiteFurnaceCap (1.05)
{
    float logitMin = decodeParams.x;
    float logitMax = decodeParams.y;
    float expShift = decodeParams.z;
    float wfCap = decodeParams.w;

    HairNeuralMlpOutput outVal;
    outVal.phiMs = min(
        exp2((clamp(float3(logits[0], logits[1], logits[2]), float3(logitMin), float3(logitMax)) - expShift) * kHairNeuralLog2E),
        float3(kHairNeuralPhiMsCap));
    outVal.psiEnv = min(
        exp2((clamp(float3(logits[3], logits[4], logits[5]), float3(logitMin), float3(logitMax)) - expShift) * kHairNeuralLog2E),
        float3(wfCap));
    outVal.rUp = hairNeuralSigmoid(logits[6]);
    outVal.rEnvSs = hairNeuralSigmoid(logits[7]);
    return outVal;
}

// Decode only channel 0 (in-distribution R-channel output) for channel-independent off-manifold evaluation.
public void decodeHairNeuralChannel0(
    float logits[8],
    float4 decodeParams,
    out float outPhi,
    out float outPsi,
    out float outRUp,
    out float outREnvSs)
{
    float logitMin = decodeParams.x;
    float logitMax = decodeParams.y;
    float expShift = decodeParams.z;
    float wfCap = decodeParams.w;

    outPhi = min(exp2((clamp(logits[0], logitMin, logitMax) - expShift) * kHairNeuralLog2E), kHairNeuralPhiMsCap);
    outPsi = min(exp2((clamp(logits[3], logitMin, logitMax) - expShift) * kHairNeuralLog2E), wfCap);
    outRUp = hairNeuralSigmoid(logits[6]);
    outREnvSs = hairNeuralSigmoid(logits[7]);
}

// Warp-uniform MLP evaluation helper. Callers MUST invoke this under warp-uniform control flow
// (e.g. inside if (WaveActiveAnyTrue(needNeural)) with zero-filled features for inactive lanes).
public void evaluateHairNeuralMlpRaw(
    float features[16],
    ByteAddressBuffer weightBuffer,
    uint4 weightOffsets0,
    uint4 weightOffsets1,
    uint4 biasOffsets0,
    uint4 biasOffsets1,
    out float logits[8])
{
    Metallic.Neural.evaluateNeuralMlp16x8(
        features,
        weightBuffer,
        weightOffsets0,
        weightOffsets1,
        biasOffsets0,
        biasOffsets1,
        logits);
}

// Energy-conserving environment dome assembly (white-furnace identity: E_upper=E_lower=E_spec=1 => psiEnv <= 1.05).
public float3 assembleHairNeuralEnvironment(
    HairNeuralMlpOutput neural,
    float3 eUpper,
    float3 eLower,
    float3 eSpec,
    float specScale,
    float scatterScale,
    float microOcclusion)
{
    float3 diffuseEnv = neural.rUp * eUpper + (1.0f - neural.rUp) * eLower;
    float3 envLit = neural.psiEnv * (
        neural.rEnvSs * eSpec * specScale +
        (1.0f - neural.rEnvSs) * diffuseEnv * scatterScale);
    return max(envLit * microOcclusion, float3(0.0f));
}

// Schema v4.2 environment assembly with quadratic -wo back-transmission blend (white-furnace exact:
// E_upper = E_lower = E_spec = E_back = 1 => psiEnv * (rEnvSs + (1 - rEnvSs) * 1) == psiEnv <= 1.05).
public float3 assembleHairNeuralEnvironmentV4(
    HairNeuralMlpOutput neural,
    float3 eUpper,
    float3 eLower,
    float3 eSpec,
    float3 eBack,
    float signedBackTrans,
    float backBodyBlock,
    float specScale,
    float scatterScale,
    float microOcclusion)
{
    float3 diffuseEnv = neural.rUp * eUpper + (1.0f - neural.rUp) * eLower;
    float sBackPos = max(signedBackTrans, 0.0f) * saturate(1.0f - backBodyBlock);
    float wBack = 0.25f * sBackPos * sBackPos;
    float3 transEnv = lerp(diffuseEnv, eBack, wBack);
    float3 envLit = neural.psiEnv * (
        neural.rEnvSs * eSpec * specScale +
        (1.0f - neural.rEnvSs) * transEnv * scatterScale);
    return max(envLit * microOcclusion, float3(0.0f));
}

// Turbo-inspired diagnostic color ramp for optical-depth / heatmap debug views.
public float3 hairNeuralDebugRamp(float t)
{
    float x = saturate(t);
    float3 c0 = float3(0.05f, 0.08f, 0.25f);
    float3 c1 = float3(0.05f, 0.58f, 0.72f);
    float3 c2 = float3(0.95f, 0.78f, 0.14f);
    float3 c3 = float3(0.92f, 0.14f, 0.10f);
    if (x < 0.333f) { return lerp(c0, c1, x * 3.0f); }
    if (x < 0.667f) { return lerp(c1, c2, (x - 0.333f) * 3.0f); }
    return lerp(c2, c3, (x - 0.667f) * 3.0f);
}

public float3 hairNeuralDiffHeatmap(float3 a, float3 b, float gain)
{
    float err = Metallic.WorkingColor::luminance(abs(a - b)) * max(gain, 0.1f);
    return hairNeuralDebugRamp(saturate(err));
}

} // namespace Metallic.Hair
