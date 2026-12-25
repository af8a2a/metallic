#language slang 2026
module NeuralHairShading;

import NeuralMlp16x8;
import WorkingColor;

namespace Metallic.Hair
{
// Neural Hair Multiple Scattering (schema v2 / HairMultiScatterExp3).
// Matches e:\nerual-material\docs\neural_hair_ms_design.md §4-§6 and reuses the shared
// 16 -> (H x L) -> 8 FP16 ReLU MLP backend (CoopVec InferencingOptimal / Portable HFMA2).
static const float kHairNeuralLn2 = 0.6931471805599453f;
static const float kHairNeuralLog2E = 1.4426950408889634f;
static const float kHairNeuralPhiMsCap = 4.0f;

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

// Locked 16D FP16-safe feature encoder (schema v2, neural_hair_ms_design.md §4.3).
// All 16 elements lie strictly in [-1.5, 1.5].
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
    float sinThetaO = clamp(dot(wo, tangentWS), -1.0f, 1.0f);
    float sinThetaI = clamp(dot(wi, tangentWS), -1.0f, 1.0f);

    float3 woPerp = wo - tangentWS * sinThetaO;
    float3 wiPerp = wi - tangentWS * sinThetaI;
    float perpLen2 = dot(woPerp, woPerp) * dot(wiPerp, wiPerp);
    float cosPhi = (perpLen2 > 1e-12f)
        ? clamp(dot(woPerp, wiPerp) * rsqrt(perpLen2), -1.0f, 1.0f)
        : 1.0f;

    float mu = clamp(dot(wo, wi), -1.0f, 1.0f);
    float tauL = max(tauLight, 0.0f);
    float tauN = max(tauNear, 0.0f);
    float tauU = max(tauUp, 0.0f);
    float tauD = max(tauDown, 0.0f);
    float tauA = max(tauAvg, 0.0f);

    features[0] = sinThetaO;
    features[1] = sinThetaI;
    features[2] = cosPhi;
    features[3] = mu;
    features[4] = clamp(tangentWS.y, -1.0f, 1.0f);
    features[5] = min(log2(1.0f + tauL) * (kHairNeuralLn2 * 0.25f), 1.5f);
    features[6] = 1.0f - exp2(-tauL * kHairNeuralLog2E);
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
