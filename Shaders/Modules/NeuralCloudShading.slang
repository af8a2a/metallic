#language slang 2026
module NeuralCloudShading;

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

#if !METALLIC_CLOUD_NEURAL_COOPVEC
half2 unpackCloudNeuralHalf2(uint packed)
{
    return bit_cast<half2>(packed);
}

// Accumulate 8 packed FP16 weights (one uint4 = 4 half2s) against 4 half2 activations
// using native packed FP16 FMA (HFMA2) without emitting StorageBuffer16BitAccess or Int16.
half2 mad8CloudNeuralHalf2(uint4 packedWeights, half2 x0, half2 x1, half2 x2, half2 x3, half2 acc)
{
    acc = mad(unpackCloudNeuralHalf2(packedWeights.x), x0, acc);
    acc = mad(unpackCloudNeuralHalf2(packedWeights.y), x1, acc);
    acc = mad(unpackCloudNeuralHalf2(packedWeights.z), x2, acc);
    acc = mad(unpackCloudNeuralHalf2(packedWeights.w), x3, acc);
    return acc;
}
#endif

// Dual-backend parameterized 16 -> (H x L) -> 8 FP16 MLP inference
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
#if METALLIC_CLOUD_NEURAL_COOPVEC
    CoopVec<half, 16> inputVec = CoopVec<half, 16>(
        half(features[0]), half(features[1]), half(features[2]), half(features[3]),
        half(features[4]), half(features[5]), half(features[6]), half(features[7]),
        half(features[8]), half(features[9]), half(features[10]), half(features[11]),
        half(features[12]), half(features[13]), half(features[14]), half(features[15]));
    // Construct CoopVec zero vector inline element-by-element (not via a helper function)
    // so Slang emits pure SSA OpCompositeConstruct with ZERO SPV_EXT_replicated_composites
    // and ZERO Function-scope OpVariable<OpTypeVectorIdEXT> stack spill.
    half z0 = half(0.0h);
#if METALLIC_CLOUD_NEURAL_HIDDEN_DIM == 16
    CoopVec<half, 16> zeroH = CoopVec<half, 16>(
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0);
#elif METALLIC_CLOUD_NEURAL_HIDDEN_DIM == 32
    CoopVec<half, 32> zeroH = CoopVec<half, 32>(
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0);
#elif METALLIC_CLOUD_NEURAL_HIDDEN_DIM == 48
    CoopVec<half, 48> zeroH = CoopVec<half, 48>(
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0);
#elif METALLIC_CLOUD_NEURAL_HIDDEN_DIM == 64
    CoopVec<half, 64> zeroH = CoopVec<half, 64>(
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0);
#endif

    CoopVec<half, METALLIC_CLOUD_NEURAL_HIDDEN_DIM> h0 = max(
        coopVecMatMulAdd<half, METALLIC_CLOUD_NEURAL_HIDDEN_DIM>(
            inputVec,
            CoopVecComponentType::Float16,
            weightBuffer,
            int(weightOffsets0.x),
            CoopVecComponentType::Float16,
            weightBuffer,
            int(biasOffsets0.x),
            CoopVecComponentType::Float16,
            CoopVecMatrixLayout::InferencingOptimal,
            false,
            0),
        zeroH);

    CoopVec<half, METALLIC_CLOUD_NEURAL_HIDDEN_DIM> h1 = max(
        coopVecMatMulAdd<half, METALLIC_CLOUD_NEURAL_HIDDEN_DIM>(
            h0,
            CoopVecComponentType::Float16,
            weightBuffer,
            int(weightOffsets0.y),
            CoopVecComponentType::Float16,
            weightBuffer,
            int(biasOffsets0.y),
            CoopVecComponentType::Float16,
            CoopVecMatrixLayout::InferencingOptimal,
            false,
            0),
        zeroH);

#if METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS >= 3
    CoopVec<half, METALLIC_CLOUD_NEURAL_HIDDEN_DIM> h2 = max(
        coopVecMatMulAdd<half, METALLIC_CLOUD_NEURAL_HIDDEN_DIM>(
            h1,
            CoopVecComponentType::Float16,
            weightBuffer,
            int(weightOffsets0.z),
            CoopVecComponentType::Float16,
            weightBuffer,
            int(biasOffsets0.z),
            CoopVecComponentType::Float16,
            CoopVecMatrixLayout::InferencingOptimal,
            false,
            0),
        zeroH);
#endif

#if METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS >= 4
    CoopVec<half, METALLIC_CLOUD_NEURAL_HIDDEN_DIM> h3 = max(
        coopVecMatMulAdd<half, METALLIC_CLOUD_NEURAL_HIDDEN_DIM>(
            h2,
            CoopVecComponentType::Float16,
            weightBuffer,
            int(weightOffsets0.w),
            CoopVecComponentType::Float16,
            weightBuffer,
            int(biasOffsets0.w),
            CoopVecComponentType::Float16,
            CoopVecMatrixLayout::InferencingOptimal,
            false,
            0),
        zeroH);
#endif

#if METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS == 2
    CoopVec<half, 8> outVec = coopVecMatMulAdd<half, 8>(
        h1,
        CoopVecComponentType::Float16,
        weightBuffer,
        int(weightOffsets0.z),
        CoopVecComponentType::Float16,
        weightBuffer,
        int(biasOffsets0.z),
        CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal,
        false,
        0);
#elif METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS == 3
    CoopVec<half, 8> outVec = coopVecMatMulAdd<half, 8>(
        h2,
        CoopVecComponentType::Float16,
        weightBuffer,
        int(weightOffsets0.w),
        CoopVecComponentType::Float16,
        weightBuffer,
        int(biasOffsets0.w),
        CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal,
        false,
        0);
#elif METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS == 4
    CoopVec<half, 8> outVec = coopVecMatMulAdd<half, 8>(
        h3,
        CoopVecComponentType::Float16,
        weightBuffer,
        int(weightOffsets1.x),
        CoopVecComponentType::Float16,
        weightBuffer,
        int(biasOffsets1.x),
        CoopVecComponentType::Float16,
        CoopVecMatrixLayout::InferencingOptimal,
        false,
        0);
#endif

    // Direct constant element extraction eliminates the CoopVec<half, 8> stack spill
    // emitted by Slang when indexing outVec inside an [unroll] loop.
    return decodeCloudNeuralLogits5(
        float(outVec[0]),
        float(outVec[1]),
        float(outVec[2]),
        float(outVec[3]),
        float(outVec[4]),
        optics);
#else
    // Compact packed-FP16 portable backend: two half2[H/2] ping-pong arrays
    // (64 B for H=16, 128 B for H=32, 192 B for H=48, 256 B for H=64),
    // zero by-value array copies, 4-row input reuse, and native packed half2 FMA via Load4.
    static const uint kHiddenHalf2Count = uint(METALLIC_CLOUD_NEURAL_HIDDEN_DIM) / 2u;
    static const uint kHiddenQuadCount = uint(METALLIC_CLOUD_NEURAL_HIDDEN_DIM) / 4u;
    static const uint kHiddenChunk8Count = uint(METALLIC_CLOUD_NEURAL_HIDDEN_DIM) / 8u;
    static const uint kHiddenRowBytes = uint(METALLIC_CLOUD_NEURAL_HIDDEN_DIM) * 2u;

    half2 in0 = half2(half(features[0]), half(features[1]));
    half2 in1 = half2(half(features[2]), half(features[3]));
    half2 in2 = half2(half(features[4]), half(features[5]));
    half2 in3 = half2(half(features[6]), half(features[7]));
    half2 in4 = half2(half(features[8]), half(features[9]));
    half2 in5 = half2(half(features[10]), half(features[11]));
    half2 in6 = half2(half(features[12]), half(features[13]));
    half2 in7 = half2(half(features[14]), half(features[15]));

    half2 bufA[METALLIC_CLOUD_NEURAL_HIDDEN_DIM / 2];
    half2 bufB[METALLIC_CLOUD_NEURAL_HIDDEN_DIM / 2];

    // Layer 0: 16 -> H + ReLU (2 rows per iteration -> 1 packed half2 bias + 4 Load4 weight loads).
    [loop]
    for (uint pair = 0u; pair < kHiddenHalf2Count; ++pair) {
        half2 biasPair = unpackCloudNeuralHalf2(weightBuffer.Load(biasOffsets0.x + pair * 4u));
        uint row0Off = weightOffsets0.x + (pair * 2u) * 32u;
        uint row1Off = row0Off + 32u;
        half2 acc0 = mad8CloudNeuralHalf2(weightBuffer.Load4(row0Off), in0, in1, in2, in3, half2(0.0h, 0.0h));
        acc0 = mad8CloudNeuralHalf2(weightBuffer.Load4(row0Off + 16u), in4, in5, in6, in7, acc0);
        half2 acc1 = mad8CloudNeuralHalf2(weightBuffer.Load4(row1Off), in0, in1, in2, in3, half2(0.0h, 0.0h));
        acc1 = mad8CloudNeuralHalf2(weightBuffer.Load4(row1Off + 16u), in4, in5, in6, in7, acc1);
        bufA[pair] = max(half2(acc0.x + acc0.y, acc1.x + acc1.y) + biasPair, half2(0.0h, 0.0h));
    }

    // Layer 1: H -> H + ReLU (bufA -> bufB, 4 output rows per iteration).
    [loop]
    for (uint quad = 0u; quad < kHiddenQuadCount; ++quad) {
        uint2 packedBias = weightBuffer.Load2(biasOffsets0.y + quad * 8u);
        half2 bias01 = unpackCloudNeuralHalf2(packedBias.x);
        half2 bias23 = unpackCloudNeuralHalf2(packedBias.y);
        uint rowBaseOff = weightOffsets0.y + (quad * 4u) * kHiddenRowBytes;
        half2 acc0 = half2(0.0h, 0.0h);
        half2 acc1 = half2(0.0h, 0.0h);
        half2 acc2 = half2(0.0h, 0.0h);
        half2 acc3 = half2(0.0h, 0.0h);
        [unroll]
        for (uint k = 0u; k < kHiddenChunk8Count; ++k) {
            uint idx = k * 4u;
            half2 x0 = bufA[idx + 0u];
            half2 x1 = bufA[idx + 1u];
            half2 x2 = bufA[idx + 2u];
            half2 x3 = bufA[idx + 3u];
            uint colOff = rowBaseOff + k * 16u;
            acc0 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff), x0, x1, x2, x3, acc0);
            acc1 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff + kHiddenRowBytes), x0, x1, x2, x3, acc1);
            acc2 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff + 2u * kHiddenRowBytes), x0, x1, x2, x3, acc2);
            acc3 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff + 3u * kHiddenRowBytes), x0, x1, x2, x3, acc3);
        }
        bufB[quad * 2u] = max(half2(acc0.x + acc0.y, acc1.x + acc1.y) + bias01, half2(0.0h, 0.0h));
        bufB[quad * 2u + 1u] = max(half2(acc2.x + acc2.y, acc3.x + acc3.y) + bias23, half2(0.0h, 0.0h));
    }

#if METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS >= 3
    // Layer 2: H -> H + ReLU (bufB -> bufA, 4 output rows per iteration).
    [loop]
    for (uint quad = 0u; quad < kHiddenQuadCount; ++quad) {
        uint2 packedBias = weightBuffer.Load2(biasOffsets0.z + quad * 8u);
        half2 bias01 = unpackCloudNeuralHalf2(packedBias.x);
        half2 bias23 = unpackCloudNeuralHalf2(packedBias.y);
        uint rowBaseOff = weightOffsets0.z + (quad * 4u) * kHiddenRowBytes;
        half2 acc0 = half2(0.0h, 0.0h);
        half2 acc1 = half2(0.0h, 0.0h);
        half2 acc2 = half2(0.0h, 0.0h);
        half2 acc3 = half2(0.0h, 0.0h);
        [unroll]
        for (uint k = 0u; k < kHiddenChunk8Count; ++k) {
            uint idx = k * 4u;
            half2 x0 = bufB[idx + 0u];
            half2 x1 = bufB[idx + 1u];
            half2 x2 = bufB[idx + 2u];
            half2 x3 = bufB[idx + 3u];
            uint colOff = rowBaseOff + k * 16u;
            acc0 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff), x0, x1, x2, x3, acc0);
            acc1 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff + kHiddenRowBytes), x0, x1, x2, x3, acc1);
            acc2 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff + 2u * kHiddenRowBytes), x0, x1, x2, x3, acc2);
            acc3 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff + 3u * kHiddenRowBytes), x0, x1, x2, x3, acc3);
        }
        bufA[quad * 2u] = max(half2(acc0.x + acc0.y, acc1.x + acc1.y) + bias01, half2(0.0h, 0.0h));
        bufA[quad * 2u + 1u] = max(half2(acc2.x + acc2.y, acc3.x + acc3.y) + bias23, half2(0.0h, 0.0h));
    }
#endif

#if METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS >= 4
    // Layer 3: H -> H + ReLU (bufA -> bufB, 4 output rows per iteration).
    [loop]
    for (uint quad = 0u; quad < kHiddenQuadCount; ++quad) {
        uint2 packedBias = weightBuffer.Load2(biasOffsets0.w + quad * 8u);
        half2 bias01 = unpackCloudNeuralHalf2(packedBias.x);
        half2 bias23 = unpackCloudNeuralHalf2(packedBias.y);
        uint rowBaseOff = weightOffsets0.w + (quad * 4u) * kHiddenRowBytes;
        half2 acc0 = half2(0.0h, 0.0h);
        half2 acc1 = half2(0.0h, 0.0h);
        half2 acc2 = half2(0.0h, 0.0h);
        half2 acc3 = half2(0.0h, 0.0h);
        [unroll]
        for (uint k = 0u; k < kHiddenChunk8Count; ++k) {
            uint idx = k * 4u;
            half2 x0 = bufA[idx + 0u];
            half2 x1 = bufA[idx + 1u];
            half2 x2 = bufA[idx + 2u];
            half2 x3 = bufA[idx + 3u];
            uint colOff = rowBaseOff + k * 16u;
            acc0 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff), x0, x1, x2, x3, acc0);
            acc1 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff + kHiddenRowBytes), x0, x1, x2, x3, acc1);
            acc2 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff + 2u * kHiddenRowBytes), x0, x1, x2, x3, acc2);
            acc3 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff + 3u * kHiddenRowBytes), x0, x1, x2, x3, acc3);
        }
        bufB[quad * 2u] = max(half2(acc0.x + acc0.y, acc1.x + acc1.y) + bias01, half2(0.0h, 0.0h));
        bufB[quad * 2u + 1u] = max(half2(acc2.x + acc2.y, acc3.x + acc3.y) + bias23, half2(0.0h, 0.0h));
    }
#endif

    // Output layer: H -> 8 (only channels 0..4 are consumed by decodeCloudNeuralLogits5).
#if METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS == 2
    uint outWeightOff = weightOffsets0.z;
    uint outBiasOff = biasOffsets0.z;
#elif METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS == 3
    uint outWeightOff = weightOffsets0.w;
    uint outBiasOff = biasOffsets0.w;
#elif METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS == 4
    uint outWeightOff = weightOffsets1.x;
    uint outBiasOff = biasOffsets1.x;
#endif

    uint4 packedOutBias = weightBuffer.Load4(outBiasOff);
    half2 outBias01 = unpackCloudNeuralHalf2(packedOutBias.x);
    half2 outBias23 = unpackCloudNeuralHalf2(packedOutBias.y);
    half2 outBias45 = unpackCloudNeuralHalf2(packedOutBias.z);

    half2 o0 = half2(0.0h, 0.0h);
    half2 o1 = half2(0.0h, 0.0h);
    half2 o2 = half2(0.0h, 0.0h);
    half2 o3 = half2(0.0h, 0.0h);
    half2 o4 = half2(0.0h, 0.0h);
    [unroll]
    for (uint k = 0u; k < kHiddenChunk8Count; ++k) {
        uint idx = k * 4u;
#if METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS == 3
        half2 x0 = bufA[idx + 0u];
        half2 x1 = bufA[idx + 1u];
        half2 x2 = bufA[idx + 2u];
        half2 x3 = bufA[idx + 3u];
#else
        half2 x0 = bufB[idx + 0u];
        half2 x1 = bufB[idx + 1u];
        half2 x2 = bufB[idx + 2u];
        half2 x3 = bufB[idx + 3u];
#endif
        uint colOff = outWeightOff + k * 16u;
        o0 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff), x0, x1, x2, x3, o0);
        o1 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff + kHiddenRowBytes), x0, x1, x2, x3, o1);
        o2 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff + 2u * kHiddenRowBytes), x0, x1, x2, x3, o2);
        o3 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff + 3u * kHiddenRowBytes), x0, x1, x2, x3, o3);
        o4 = mad8CloudNeuralHalf2(weightBuffer.Load4(colOff + 4u * kHiddenRowBytes), x0, x1, x2, x3, o4);
    }

    return decodeCloudNeuralLogits5(
        float(o0.x) + float(o0.y) + float(outBias01.x),
        float(o1.x) + float(o1.y) + float(outBias01.y),
        float(o2.x) + float(o2.y) + float(outBias23.x),
        float(o3.x) + float(o3.y) + float(outBias23.y),
        float(o4.x) + float(o4.y) + float(outBias45.x),
        optics);
#endif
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
