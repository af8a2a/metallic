#language slang 2026
module NeuralCloudShading;

import NeuralMlp16x8;

#ifndef METALLIC_CLOUD_NEURAL_COOPVEC
#define METALLIC_CLOUD_NEURAL_COOPVEC 0
#endif

#ifndef METALLIC_CLOUD_NEURAL_HIDDEN_DIM
#define METALLIC_CLOUD_NEURAL_HIDDEN_DIM 32
#endif

#ifndef METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS
#define METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS 2
#endif

#if METALLIC_CLOUD_NEURAL_HIDDEN_DIM != 16 && METALLIC_CLOUD_NEURAL_HIDDEN_DIM != 32 && \
    METALLIC_CLOUD_NEURAL_HIDDEN_DIM != 48 && METALLIC_CLOUD_NEURAL_HIDDEN_DIM != 64
#error "METALLIC_CLOUD_NEURAL_HIDDEN_DIM must be 16, 32, 48, or 64"
#endif

#if METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS != 2 && METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS != 3 && \
    METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS != 4
#error "METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS must be 2, 3, or 4"
#endif

namespace Metallic.Clouds
{
// Environmental Volumetric Neural Cloud Shading (EVNCS).
// Matches evncs_design_contract.md & pareto_extensibility_plan.md:
// self-describing 3-lobe Mie+HG single scattering, 16D feature encoder,
// parameterized 16->(H x L)->8 FP16 MLP (CoopVec InferencingOptimal or portable
// packed-FP16 fallback), Exp3 decoding with white-furnace safety cap, and
// dual-head + directional environment shading with artistic multipliers.
public static const float kCloudNeuralSingleScatteringAlbedo = 0.999f;
static const float kCloudNeuralPi = 3.14159265358979323846f;
static const float kCloudNeuralLn2 = 0.69314718f;
public static const float kCloudNeuralLog2E = 1.44269504f;
static const float kCloudNeuralAmbientWhiteFurnaceCap = 1.05f;
static const float kCloudNeuralDefaultExpShift = 3.0f;
static const float kCloudNeuralDefaultLogitMin = -12.0f;
static const float kCloudNeuralDefaultLogitMax = 8.0f;

public struct CloudNeuralOptics
{
    public float3 phaseWeights;
    public float3 phaseG;
    public float singleScatteringAlbedo;
    public float whiteFurnaceCap;
    public float expShift;
    public float logitMin;
    public float logitMax;
    public float multiScatterScale;
    public float ambientScale;
    public float groundBounceScale;
};

public struct CloudNeuralBindingBlock
{
    public uint4 weightOffsets0;
    public uint4 weightOffsets1;
    public uint4 biasOffsets0;
    public uint4 biasOffsets1;
    public CloudNeuralOptics optics;
    public uint weightBufferIndex;
    public uint hiddenDim;
    public uint hiddenLayerCount;
    public uint flags;
};

public struct CloudNeuralEnvRadiance
{
    public float3 zenith;
    public float3 horizon;
    public float3 ground;
};

public struct CloudNeuralMlpOutput
{
    public float phiDirectMs;
    public float phiIndirectMs;
    public float psiZenith;
    public float psiHorizon;
    public float psiGround;
};

public CloudNeuralOptics defaultCloudNeuralOptics()
{
    CloudNeuralOptics optics;
    optics.phaseWeights = float3(0.45f, 0.40f, 0.15f);
    optics.phaseG = float3(0.85f, 0.30f, -0.30f);
    optics.singleScatteringAlbedo = kCloudNeuralSingleScatteringAlbedo;
    optics.whiteFurnaceCap = kCloudNeuralAmbientWhiteFurnaceCap;
    optics.expShift = kCloudNeuralDefaultExpShift;
    optics.logitMin = kCloudNeuralDefaultLogitMin;
    optics.logitMax = kCloudNeuralDefaultLogitMax;
    optics.multiScatterScale = 1.0f;
    optics.ambientScale = 1.0f;
    optics.groundBounceScale = 1.0f;
    return optics;
}

// Construct CloudNeuralOptics from VolumetricCloudViewParams packed uniform float4s.
public CloudNeuralOptics makeCloudNeuralOptics(
    float4 phaseWeightsAlbedo,
    float4 phaseGAndCap,
    float4 shadingScales)
{
    CloudNeuralOptics optics;
    optics.phaseWeights = phaseWeightsAlbedo.xyz;
    optics.singleScatteringAlbedo = phaseWeightsAlbedo.w;
    optics.phaseG = phaseGAndCap.xyz;
    optics.whiteFurnaceCap = phaseGAndCap.w;
    optics.multiScatterScale = shadingScales.x;
    optics.ambientScale = shadingScales.y;
    optics.groundBounceScale = shadingScales.z;
    optics.expShift = shadingScales.w;
    optics.logitMin = kCloudNeuralDefaultLogitMin;
    optics.logitMax = kCloudNeuralDefaultLogitMax;
    return optics;
}

// Construct CloudNeuralOptics from GPUCloudNeuralBindings (SkyView / IBL / PT parity).
public CloudNeuralOptics makeCloudNeuralOpticsFromBindings(
    float4 phaseWeightsAlbedo,
    float4 phaseGAndCap,
    float4 decodeParams)
{
    CloudNeuralOptics optics;
    optics.phaseWeights = phaseWeightsAlbedo.xyz;
    optics.singleScatteringAlbedo = phaseWeightsAlbedo.w;
    optics.phaseG = phaseGAndCap.xyz;
    optics.whiteFurnaceCap = phaseGAndCap.w;
    optics.expShift = decodeParams.x;
    optics.logitMin = decodeParams.y;
    optics.logitMax = decodeParams.z;
    optics.multiScatterScale = 1.0f;
    optics.ambientScale = 1.0f;
    optics.groundBounceScale = 1.0f;
    return optics;
}

// Decode the 128-byte device-static GPUCloudNeuralBindings block (matches CloudNeuralResources.h).
public CloudNeuralBindingBlock loadCloudNeuralBindingBlock(ByteAddressBuffer bindingsBuffer)
{
    CloudNeuralBindingBlock block;
    block.weightOffsets0 = bindingsBuffer.Load4(0u);
    block.weightOffsets1 = bindingsBuffer.Load4(16u);
    block.biasOffsets0 = bindingsBuffer.Load4(32u);
    block.biasOffsets1 = bindingsBuffer.Load4(48u);
    float4 phaseWeightsAlbedo = asfloat(bindingsBuffer.Load4(64u));
    float4 phaseGAndCap = asfloat(bindingsBuffer.Load4(80u));
    float4 decodeParams = asfloat(bindingsBuffer.Load4(96u));
    uint4 bufferAndDims = bindingsBuffer.Load4(112u);
    block.optics = makeCloudNeuralOpticsFromBindings(phaseWeightsAlbedo, phaseGAndCap, decodeParams);
    block.weightBufferIndex = bufferAndDims.x;
    block.hiddenDim = bufferAndDims.y;
    block.hiddenLayerCount = bufferAndDims.z;
    block.flags = bufferAndDims.w;
    return block;
}

public float cloudNeuralTransmittance(float opticalDepth)
{
    return exp2(-max(opticalDepth, 0.0f) * kCloudNeuralLog2E);
}

float cloudNeuralHenyeyGreenstein(float g, float mu)
{
    float g2 = g * g;
    float denom = max(1.0f + g2 - 2.0f * g * mu, 1e-6f);
    return (1.0f - g2) / (4.0f * kCloudNeuralPi * denom * sqrt(denom));
}

// Self-describing 3-lobe phase function (unit integral over 4*pi sr).
// mu = dot(viewDir, lightDir), where +1 is forward scattering looking toward the light.
public float cloudNeuralPhase(float mu, float3 phaseWeights, float3 phaseG)
{
    float clampedMu = clamp(mu, -1.0f, 1.0f);
    return phaseWeights.x * cloudNeuralHenyeyGreenstein(phaseG.x, clampedMu) +
        phaseWeights.y * cloudNeuralHenyeyGreenstein(phaseG.y, clampedMu) +
        phaseWeights.z * cloudNeuralHenyeyGreenstein(phaseG.z, clampedMu);
}

public float cloudNeuralPhase(float mu, CloudNeuralOptics optics)
{
    return cloudNeuralPhase(mu, optics.phaseWeights, optics.phaseG);
}

public float cloudNeuralPhase(float mu)
{
    return cloudNeuralPhase(mu, float3(0.45f, 0.40f, 0.15f), float3(0.85f, 0.30f, -0.30f));
}

// Exact 16D FP16-safe feature encoding shared with CUDA MC generation and PyTorch training.
// Uses hardware log2/exp2 identities and outputs vSun, vNear, and stepTransmittance for reuse.
public void buildCloudNeuralFeatures(
    float h,
    float tauSun,
    float tauNear,
    float tauUp,
    float tauDown,
    float chordKm,
    float cloudThicknessMeters,
    float sigmaT,
    float segmentMeters,
    float3 viewDir,
    float3 lightDir,
    float3 upDir,
    out float features[16],
    out float vSun,
    out float vNear,
    out float stepTransmittance)
{
    float mu = clamp(dot(viewDir, lightDir), -1.0f, 1.0f);
    float rawSinSun = dot(lightDir, upDir);
    float sinSunElev = clamp(rawSinSun, -0.1f, 1.0f);
    float sinViewElev = clamp(dot(viewDir, upDir), -1.0f, 1.0f);
    float3 vH = viewDir - upDir * sinViewElev;
    float3 lH = lightDir - upDir * rawSinSun;
    float vH2 = dot(vH, vH);
    float lH2 = dot(lH, lH);
    float cosRelAzimuth = (vH2 > 1e-6f && lH2 > 1e-6f)
        ? clamp(dot(vH * rsqrt(vH2), lH * rsqrt(lH2)), -1.0f, 1.0f)
        : 0.0f;

    float tauSunClamped = max(tauSun, 0.0f);
    float tauNearClamped = max(tauNear, 0.0f);
    float tauUpClamped = max(tauUp, 0.0f);
    float tauDownClamped = max(tauDown, 0.0f);
    float muPos = max(mu, 0.0f);
    float muPos2 = muPos * muPos;

    vSun = exp2(-tauSunClamped * kCloudNeuralLog2E);
    vNear = exp2(-tauNearClamped * kCloudNeuralLog2E);
    stepTransmittance = exp2(-max(sigmaT * segmentMeters, 0.0f) * kCloudNeuralLog2E);

    features[0] = saturate(h);
    features[1] = min(log2(1.0f + tauSunClamped) * (kCloudNeuralLn2 / 6.0f), 1.5f);
    features[2] = 1.0f - vSun;
    features[3] = 1.0f - vNear;
    features[4] = min(log2(1.0f + tauUpClamped) * (kCloudNeuralLn2 / 5.0f), 1.5f);
    features[5] = 1.0f - exp2(-tauUpClamped * kCloudNeuralLog2E);
    features[6] = min(log2(1.0f + tauDownClamped) * (kCloudNeuralLn2 / 5.0f), 1.5f);
    features[7] = 1.0f - exp2(-tauDownClamped * kCloudNeuralLog2E);
    features[8] = min(log2(1.0f + clamp(chordKm, 0.0f, 50.0f)) * (kCloudNeuralLn2 / 4.0f), 1.5f);
    features[9] = min(log2(1.0f + max(sigmaT * cloudThicknessMeters, 0.0f)) * (kCloudNeuralLn2 / 6.0f), 1.5f);
    features[10] = mu;
    features[11] = muPos2 * muPos2;
    features[12] = sinSunElev;
    features[13] = sinViewElev;
    features[14] = cosRelAzimuth;
    features[15] = 1.0f - stepTransmittance;
}

public void buildCloudNeuralFeatures(
    float h,
    float tauSun,
    float tauNear,
    float tauUp,
    float tauDown,
    float chordKm,
    float cloudThicknessMeters,
    float sigmaT,
    float segmentMeters,
    float3 viewDir,
    float3 lightDir,
    float3 upDir,
    out float features[16])
{
    float vSun;
    float vNear;
    float stepTransmittance;
    buildCloudNeuralFeatures(h, tauSun, tauNear, tauUp, tauDown, chordKm, cloudThicknessMeters,
        sigmaT, segmentMeters, viewDir, lightDir, upDir, features, vSun, vNear, stepTransmittance);
}

CloudNeuralMlpOutput decodeCloudNeuralLogits5(
    float l0,
    float l1,
    float l2,
    float l3,
    float l4,
    CloudNeuralOptics optics)
{
    CloudNeuralMlpOutput output;
    output.phiDirectMs = exp2((clamp(l0, optics.logitMin, optics.logitMax) - optics.expShift) * kCloudNeuralLog2E);
    output.phiIndirectMs = exp2((clamp(l1, optics.logitMin, optics.logitMax) - optics.expShift) * kCloudNeuralLog2E);
    output.psiZenith = exp2((clamp(l2, optics.logitMin, optics.logitMax) - optics.expShift) * kCloudNeuralLog2E);
    output.psiHorizon = exp2((clamp(l3, optics.logitMin, optics.logitMax) - optics.expShift) * kCloudNeuralLog2E);
    output.psiGround = exp2((clamp(l4, optics.logitMin, optics.logitMax) - optics.expShift) * kCloudNeuralLog2E);

    float psiSum = output.psiZenith + output.psiHorizon + output.psiGround;
    if (psiSum > optics.whiteFurnaceCap) {
        float scale = optics.whiteFurnaceCap / psiSum;
        output.psiZenith *= scale;
        output.psiHorizon *= scale;
        output.psiGround *= scale;
    }
    return output;
}

// HPG 2026 Exp3 decoder with FP32 clamping, hardware exp2, and white-furnace conservation cap.
public CloudNeuralMlpOutput decodeCloudNeuralOutput(float logits[8], CloudNeuralOptics optics)
{
    return decodeCloudNeuralLogits5(logits[0], logits[1], logits[2], logits[3], logits[4], optics);
}

public CloudNeuralMlpOutput decodeCloudNeuralOutput(float logits[8])
{
    return decodeCloudNeuralLogits5(logits[0], logits[1], logits[2], logits[3], logits[4], defaultCloudNeuralOptics());
}

// Dual-backend parameterized 16 -> (H x L) -> 8 FP16 MLP inference
// delegated to shared Metallic.Neural.evaluateNeuralMlp16x8
// (H in {16, 32, 48, 64}, L in {2, 3, 4} -> exact 3, 4, or 5 matmuls).
public CloudNeuralMlpOutput evaluateCloudNeuralMlp(
    float features[16],
    ByteAddressBuffer weightBuffer,
    uint4 weightOffsets0,
    uint4 weightOffsets1,
    uint4 biasOffsets0,
    uint4 biasOffsets1,
    CloudNeuralOptics optics)
{
    float logits[8];
    Metallic.Neural.evaluateNeuralMlp16x8(
        features,
        weightBuffer,
        weightOffsets0,
        weightOffsets1,
        biasOffsets0,
        biasOffsets1,
        logits);
    return decodeCloudNeuralLogits5(logits[0], logits[1], logits[2], logits[3], logits[4], optics);
}

public CloudNeuralMlpOutput evaluateCloudNeuralMlp(
    float features[16],
    ByteAddressBuffer weightBuffer,
    uint4 weightOffsets0,
    uint4 biasOffsets0)
{
    return evaluateCloudNeuralMlp(
        features,
        weightBuffer,
        weightOffsets0,
        uint4(0u),
        biasOffsets0,
        uint4(0u),
        defaultCloudNeuralOptics());
}

public float3 evaluateNeuralCloudCelestialInScatteringFromTransmittance(
    float3 illuminance,
    float opaqueVisibility,
    float vSun,
    float vNear,
    float mu,
    float phiDirectMs,
    float phiIndirectMs,
    CloudNeuralOptics optics)
{
    if (opaqueVisibility <= 0.0f || all(illuminance <= 0.0f)) {
        return float3(0.0f);
    }
    float phiSs = optics.singleScatteringAlbedo * vSun * cloudNeuralPhase(mu, optics);
    float phiMs = lerp(phiIndirectMs, phiDirectMs, vNear) * optics.multiScatterScale;
    return (opaqueVisibility * (phiSs + phiMs)) * illuminance;
}

public float3 evaluateNeuralCloudCelestialInScatteringFromTransmittance(
    float3 illuminance,
    float opaqueVisibility,
    float vSun,
    float vNear,
    float mu,
    float phiDirectMs,
    float phiIndirectMs)
{
    return evaluateNeuralCloudCelestialInScatteringFromTransmittance(
        illuminance, opaqueVisibility, vSun, vNear, mu, phiDirectMs, phiIndirectMs,
        defaultCloudNeuralOptics());
}

public float3 evaluateNeuralCloudCelestialInScattering(
    float3 illuminance,
    float opaqueVisibility,
    float tauSun,
    float tauNear,
    float mu,
    float phiDirectMs,
    float phiIndirectMs,
    CloudNeuralOptics optics)
{
    if (opaqueVisibility <= 0.0f || all(illuminance <= 0.0f)) {
        return float3(0.0f);
    }
    float vSun = cloudNeuralTransmittance(tauSun);
    float vNear = cloudNeuralTransmittance(tauNear);
    return evaluateNeuralCloudCelestialInScatteringFromTransmittance(
        illuminance, opaqueVisibility, vSun, vNear, mu, phiDirectMs, phiIndirectMs, optics);
}

public float3 evaluateNeuralCloudCelestialInScattering(
    float3 illuminance,
    float opaqueVisibility,
    float tauSun,
    float tauNear,
    float mu,
    float phiDirectMs,
    float phiIndirectMs)
{
    return evaluateNeuralCloudCelestialInScattering(
        illuminance, opaqueVisibility, tauSun, tauNear, mu, phiDirectMs, phiIndirectMs,
        defaultCloudNeuralOptics());
}

public float3 evaluateNeuralCloudEnvInScattering(
    CloudNeuralEnvRadiance env,
    float psiZenith,
    float psiHorizon,
    float psiGround,
    CloudNeuralOptics optics)
{
    return (env.zenith * psiZenith + env.horizon * psiHorizon) * optics.ambientScale +
        (env.ground * psiGround) * optics.groundBounceScale;
}

public float3 evaluateNeuralCloudEnvInScattering(
    CloudNeuralEnvRadiance env,
    float psiZenith,
    float psiHorizon,
    float psiGround)
{
    return evaluateNeuralCloudEnvInScattering(
        env, psiZenith, psiHorizon, psiGround, defaultCloudNeuralOptics());
}

// Combine analytic single-scattering, dual-head solar/lunar multi-scattering, and
// directional (zenith, horizon, ground) environmental radiance into total source radiance J_total.
public float3 evaluateNeuralCloudInScattering(
    float3 primaryIlluminance,
    float primaryOpaqueVisibility,
    float primaryTauSun,
    float primaryTauNear,
    float primaryMu,
    CloudNeuralMlpOutput primaryMlp,
    bool evaluateSecondaryLight,
    float3 secondaryIlluminance,
    float secondaryOpaqueVisibility,
    float secondaryTauSun,
    float secondaryTauNear,
    float secondaryMu,
    CloudNeuralMlpOutput secondaryMlp,
    CloudNeuralEnvRadiance env,
    CloudNeuralOptics optics)
{
    float3 sourceRadiance = evaluateNeuralCloudCelestialInScattering(
        primaryIlluminance, primaryOpaqueVisibility, primaryTauSun, primaryTauNear, primaryMu,
        primaryMlp.phiDirectMs, primaryMlp.phiIndirectMs, optics);
    if (evaluateSecondaryLight) {
        sourceRadiance += evaluateNeuralCloudCelestialInScattering(
            secondaryIlluminance, secondaryOpaqueVisibility, secondaryTauSun, secondaryTauNear, secondaryMu,
            secondaryMlp.phiDirectMs, secondaryMlp.phiIndirectMs, optics);
    }
    sourceRadiance += evaluateNeuralCloudEnvInScattering(
        env, primaryMlp.psiZenith, primaryMlp.psiHorizon, primaryMlp.psiGround, optics);
    return sourceRadiance;
}

public float3 evaluateNeuralCloudInScattering(
    float3 primaryIlluminance,
    float primaryOpaqueVisibility,
    float primaryTauSun,
    float primaryTauNear,
    float primaryMu,
    CloudNeuralMlpOutput primaryMlp,
    bool evaluateSecondaryLight,
    float3 secondaryIlluminance,
    float secondaryOpaqueVisibility,
    float secondaryTauSun,
    float secondaryTauNear,
    float secondaryMu,
    CloudNeuralMlpOutput secondaryMlp,
    CloudNeuralEnvRadiance env)
{
    return evaluateNeuralCloudInScattering(
        primaryIlluminance, primaryOpaqueVisibility, primaryTauSun, primaryTauNear, primaryMu, primaryMlp,
        evaluateSecondaryLight, secondaryIlluminance, secondaryOpaqueVisibility, secondaryTauSun,
        secondaryTauNear, secondaryMu, secondaryMlp, env, defaultCloudNeuralOptics());
}

// Piecewise-linear interpolation of altitude-resolved direct spectral illuminance across (base, mid, top).
public float3 interpolateCloudNeuralIlluminance(float3 baseVal, float3 midVal, float3 topVal, float h)
{
    float s = saturate(h) * 2.0f;
    return s <= 1.0f ? lerp(baseVal, midVal, s) : lerp(midVal, topVal, s - 1.0f);
}
} // namespace Metallic.Clouds
