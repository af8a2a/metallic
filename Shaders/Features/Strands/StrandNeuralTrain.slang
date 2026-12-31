#language slang 2026
module StrandNeuralTrain;

import ShaderCore;
import Material;
using Metallic;
using Metallic.Material;
#include "../../../Source/Runtime/Render/Core/StrandParameters.h"
#include "../../../Source/Runtime/Render/Core/GroomRayTracingParameters.h"
#include "../../../Source/Runtime/Render/Core/StrandNeuralTrainParameters.h"
import ParameterRoot;

#ifndef METALLIC_HAIR_NEURAL_HIDDEN_DIM
#define METALLIC_HAIR_NEURAL_HIDDEN_DIM 64
#endif

#ifndef METALLIC_HAIR_NEURAL_HIDDEN_LAYERS
#define METALLIC_HAIR_NEURAL_HIDDEN_LAYERS 4
#endif

#if METALLIC_HAIR_NEURAL_HIDDEN_DIM != 16 && METALLIC_HAIR_NEURAL_HIDDEN_DIM != 32 && METALLIC_HAIR_NEURAL_HIDDEN_DIM != 64
#error "METALLIC_HAIR_NEURAL_HIDDEN_DIM must be 16, 32, or 64"
#endif

#if METALLIC_HAIR_NEURAL_HIDDEN_LAYERS != 2 && METALLIC_HAIR_NEURAL_HIDDEN_LAYERS != 4
#error "METALLIC_HAIR_NEURAL_HIDDEN_LAYERS must be 2 or 4"
#endif

// §11.2 Rule 1: Explicit element-by-element zero CoopVec -> pure OpCompositeConstruct (0 ReplicatedCompositesEXT!)
CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> makeZeroH()
{
    half z = half(0.0h);
#if METALLIC_HAIR_NEURAL_HIDDEN_DIM == 16
    return CoopVec<half, 16>(
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z, z, z);
#elif METALLIC_HAIR_NEURAL_HIDDEN_DIM == 32
    return CoopVec<half, 32>(
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z, z, z);
#elif METALLIC_HAIR_NEURAL_HIDDEN_DIM == 64
    return CoopVec<half, 64>(
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z, z, z,
        z, z, z, z, z, z, z, z);
#endif
}

// §11.2 Rule 4 & 5 helpers
float3 stopGrad3(float3 v) { return v; }

float safeGrad(float g)
{
    return isfinite(g) ? clamp(g, -4096.0f, 4096.0f) : 0.0f;
}

struct Float8 : IDifferentiable
{
    float v0, v1, v2, v3, v4, v5, v6, v7;
};

// ---------------------------------------------------------------------------
// §11.2 Rules 1, 2, 3: Hardware CoopVec Custom Backward Derivatives
// ---------------------------------------------------------------------------

void linearInBwd(
    CoopVec<half, 16> x,
    uint wOff, uint bOff, uint gwOff, uint gbOff,
    CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> dY)
{
    StrandNeuralTrainParams tr = getParameters<StrandNeuralTrainParams>();
    RWByteAddressBuffer grads = resolveUniform(tr.gradsTrainOptFp32);
    coopVecOuterProductAccumulate(
        dY, x, grads, int(gwOff), 0,
        CoopVecMatrixLayout::TrainingOptimal, CoopVecComponentType::Float32);
    coopVecReduceSumAccumulate(CoopVec<float, METALLIC_HAIR_NEURAL_HIDDEN_DIM>(dY), grads, int(gbOff));
}

[BackwardDerivative(linearInBwd)]
CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> linearIn(
    no_diff CoopVec<half, 16> x,
    no_diff uint wOff, no_diff uint bOff,
    no_diff uint gwOff, no_diff uint gbOff)
{
    StrandNeuralTrainParams tr = getParameters<StrandNeuralTrainParams>();
    ByteAddressBuffer wBuf = resolveUniform(tr.weightsTrainOptRead);
    return coopVecMatMulAdd<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM>(
        x, CoopVecComponentType::Float16,
        wBuf, int(wOff), CoopVecComponentType::Float16,
        wBuf, int(bOff), CoopVecComponentType::Float16,
        CoopVecMatrixLayout::TrainingOptimal, false, 0);
}

void coopReluHBwd(
    inout DifferentialPair<CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM>> pre,
    CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> dY)
{
    CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> dPre = makeZeroH();
    [ForceUnroll]
    for (int i = 0; i < METALLIC_HAIR_NEURAL_HIDDEN_DIM; ++i) {
        dPre[i] = (pre.p[i] > half(0.0h)) ? dY[i] : half(0.0h);
    }
    pre = diffPair(pre.p, dPre);
}

[BackwardDerivative(coopReluHBwd)]
CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> coopReluH(CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> pre)
{
    return max(pre, makeZeroH());
}

void linearHidBwd(
    inout DifferentialPair<CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM>> x,
    uint wOff, uint bOff, uint gwOff, uint gbOff,
    CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> dY)
{
    StrandNeuralTrainParams tr = getParameters<StrandNeuralTrainParams>();
    ByteAddressBuffer wBuf = resolveUniform(tr.weightsTrainOptRead);
    RWByteAddressBuffer grads = resolveUniform(tr.gradsTrainOptFp32);
    coopVecOuterProductAccumulate(
        dY, x.p, grads, int(gwOff), 0,
        CoopVecMatrixLayout::TrainingOptimal, CoopVecComponentType::Float32);
    coopVecReduceSumAccumulate(CoopVec<float, METALLIC_HAIR_NEURAL_HIDDEN_DIM>(dY), grads, int(gbOff));
    CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> dX = coopVecMatMul<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM>(
        dY, CoopVecComponentType::Float16,
        wBuf, int(wOff), CoopVecComponentType::Float16,
        CoopVecMatrixLayout::TrainingOptimal, true, 0);
    x = diffPair(x.p, dX);
}

[BackwardDerivative(linearHidBwd)]
CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> linearHid(
    CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> x,
    no_diff uint wOff, no_diff uint bOff,
    no_diff uint gwOff, no_diff uint gbOff)
{
    StrandNeuralTrainParams tr = getParameters<StrandNeuralTrainParams>();
    ByteAddressBuffer wBuf = resolveUniform(tr.weightsTrainOptRead);
    return coopVecMatMulAdd<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM>(
        x, CoopVecComponentType::Float16,
        wBuf, int(wOff), CoopVecComponentType::Float16,
        wBuf, int(bOff), CoopVecComponentType::Float16,
        CoopVecMatrixLayout::TrainingOptimal, false, 0);
}

void linearOutBwd(
    inout DifferentialPair<CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM>> x,
    uint wOff, uint bOff, uint gwOff, uint gbOff,
    Float8.Differential dOut)
{
    StrandNeuralTrainParams tr = getParameters<StrandNeuralTrainParams>();
    ByteAddressBuffer wBuf = resolveUniform(tr.weightsTrainOptRead);
    RWByteAddressBuffer grads = resolveUniform(tr.gradsTrainOptFp32);
    CoopVec<half, 8> dY = CoopVec<half, 8>(
        half(safeGrad(dOut.v0)), half(safeGrad(dOut.v1)), half(safeGrad(dOut.v2)), half(safeGrad(dOut.v3)),
        half(safeGrad(dOut.v4)), half(safeGrad(dOut.v5)), half(safeGrad(dOut.v6)), half(safeGrad(dOut.v7)));
    coopVecOuterProductAccumulate(
        dY, x.p, grads, int(gwOff), 0,
        CoopVecMatrixLayout::TrainingOptimal, CoopVecComponentType::Float32);
    coopVecReduceSumAccumulate(CoopVec<float, 8>(dY), grads, int(gbOff));
    CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> dX = coopVecMatMul<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM>(
        dY, CoopVecComponentType::Float16,
        wBuf, int(wOff), CoopVecComponentType::Float16,
        CoopVecMatrixLayout::TrainingOptimal, true, 0);
    x = diffPair(x.p, dX);
}

[BackwardDerivative(linearOutBwd)]
Float8 linearOutToFloat8(
    CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> x,
    no_diff uint wOff, no_diff uint bOff,
    no_diff uint gwOff, no_diff uint gbOff)
{
    StrandNeuralTrainParams tr = getParameters<StrandNeuralTrainParams>();
    ByteAddressBuffer wBuf = resolveUniform(tr.weightsTrainOptRead);
    CoopVec<half, 8> y = coopVecMatMulAdd<half, 8>(
        x, CoopVecComponentType::Float16,
        wBuf, int(wOff), CoopVecComponentType::Float16,
        wBuf, int(bOff), CoopVecComponentType::Float16,
        CoopVecMatrixLayout::TrainingOptimal, false, 0);
    Float8 o;
    o.v0 = float(y[0]); o.v1 = float(y[1]); o.v2 = float(y[2]); o.v3 = float(y[3]);
    o.v4 = float(y[4]); o.v5 = float(y[5]); o.v6 = float(y[6]); o.v7 = float(y[7]);
    return o;
}

// ---------------------------------------------------------------------------
// §11.4 Unbiased FP32 Relative-L2 + White-Furnace Hinge + Sigmoid Barrier Loss
// ---------------------------------------------------------------------------

[BackwardDifferentiable]
float diffSigmoid(float x)
{
    float c = clamp(x, -8.0f, 8.0f);
    return 1.0f / (1.0f + exp(-c));
}

[BackwardDifferentiable]
float relL2Rgb(float3 pred, no_diff float3 target)
{
    float3 diff = pred - target;
    float3 pDet = no_diff stopGrad3(pred);
    float3 denom = pDet * pDet + float3(1e-2f);
    float3 err = (diff * diff) / denom;
    return (err.x + err.y + err.z) * (1.0f / 3.0f);
}

[BackwardDifferentiable]
float evaluateHairTrainLoss(
    no_diff CoopVec<half, 16> x,
    no_diff float3 keyRad,
    no_diff float3 eUpper,
    no_diff float3 eLower,
    no_diff float3 eSpec,
    no_diff float3 eBack,
    no_diff float wBack,
    no_diff float3 gtKeyMs,
    no_diff float3 gtEnvTotal,
    no_diff float sampleKind)
{
    StrandNeuralTrainParams tr = no_diff getParameters<StrandNeuralTrainParams>();

    CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> h0 = coopReluH(linearIn(
        x,
        tr.trainWeightOffsets0.x, tr.trainBiasOffsets0.x,
        tr.gradWeightOffsets0.x, tr.gradBiasOffsets0.x));

    CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> h1 = coopReluH(linearHid(
        h0,
        tr.trainWeightOffsets0.y, tr.trainBiasOffsets0.y,
        tr.gradWeightOffsets0.y, tr.gradBiasOffsets0.y));

#if METALLIC_HAIR_NEURAL_HIDDEN_LAYERS == 4
    CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> h2 = coopReluH(linearHid(
        h1,
        tr.trainWeightOffsets0.z, tr.trainBiasOffsets0.z,
        tr.gradWeightOffsets0.z, tr.gradBiasOffsets0.z));

    CoopVec<half, METALLIC_HAIR_NEURAL_HIDDEN_DIM> h3 = coopReluH(linearHid(
        h2,
        tr.trainWeightOffsets0.w, tr.trainBiasOffsets0.w,
        tr.gradWeightOffsets0.w, tr.gradBiasOffsets0.w));

    Float8 z = linearOutToFloat8(
        h3,
        tr.trainWeightOffsets1.x, tr.trainBiasOffsets1.x,
        tr.gradWeightOffsets1.x, tr.gradBiasOffsets1.x);
#else
    Float8 z = linearOutToFloat8(
        h1,
        tr.trainWeightOffsets0.z, tr.trainBiasOffsets0.z,
        tr.gradWeightOffsets0.z, tr.gradBiasOffsets0.z);
#endif

    float logitMin = tr.decodeParams.x;
    float logitMax = tr.decodeParams.y;
    float expShift = tr.decodeParams.z;
    float wfCap = tr.decodeParams.w;

    float3 zPhi = clamp(float3(z.v0, z.v1, z.v2), float3(logitMin), float3(logitMax));
    float3 zPsi = clamp(float3(z.v3, z.v4, z.v5), float3(logitMin), float3(logitMax));

    float3 rawPhi = exp(zPhi - float3(expShift));
    float3 rawPsi = exp(zPsi - float3(expShift));
    float3 phiMs = min(rawPhi, float3(4.0f));
    float3 psiEnv = min(rawPsi, float3(wfCap));

    float rUp = diffSigmoid(z.v6);
    float rEnvSs = diffSigmoid(z.v7);

    float3 predKeyMs = keyRad * phiMs;
    float3 eDiff = rUp * eUpper + (1.0f - rUp) * eLower;
    float3 eTrans = lerp(eDiff, eBack, wBack);
    float3 predEnv = psiEnv * (rEnvSs * eSpec + (1.0f - rEnvSs) * eTrans);

    float3 wfEx = max(rawPsi - float3(1.03f), float3(0.0f));
    float lWf = 2.0f * (wfEx.x * wfEx.x + wfEx.y * wfEx.y + wfEx.z * wfEx.z);

    float ex6 = max(abs(z.v6) - 3.5f, 0.0f);
    float ex7 = max(abs(z.v7) - 3.5f, 0.0f);
    float lLogit = 2e-4f * (ex6 * ex6 + ex7 * ex7);

    float lKeyMs = relL2Rgb(predKeyMs, gtKeyMs);
    float lEnv = relL2Rgb(predEnv, gtEnvTotal);
    float lSum = relL2Rgb(predKeyMs + predEnv, gtKeyMs + gtEnvTotal);

    bool isSecondary = (sampleKind >= 0.5f);
    bool hasKeyRad = (keyRad.x + keyRad.y + keyRad.z) > 1e-4f;

    float mainLoss;
    if (isSecondary) {
        mainLoss = lKeyMs;
    } else if (hasKeyRad) {
        mainLoss = 0.45f * lKeyMs + 0.45f * lEnv + 0.10f * lSum;
    } else {
        mainLoss = lEnv;
    }
    return mainLoss + lWf + lLogit;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void strandNeuralTrainMain(uint3 tid : SV_DispatchThreadID)
{
    StrandNeuralTrainParams tr = getParameters<StrandNeuralTrainParams>();
    uint slotCap = tr.counts.x;
    uint liveSlot = tr.replayParams.x;
    uint replaySlot = tr.replayParams.y;
    bool hasReplay = (replaySlot != liveSlot) && (tr.adaptParams.y > 0.0f);

    uint liveCount = min(tr.trainCounter.load(liveSlot), slotCap);
    uint replayCount = hasReplay ? min(tr.trainCounter.load(replaySlot), slotCap) : 0u;

    bool isReplayLane = hasReplay && (tid.x >= slotCap);
    uint localIdx = isReplayLane ? (tid.x - slotCap) : tid.x;
    uint laneCount = isReplayLane ? replayCount : liveCount;
    uint laneSlot = isReplayLane ? replaySlot : liveSlot;

    bool valid = (localIdx < laneCount);
    if (!WaveActiveAnyTrue(valid)) {
        return;
    }

    uint safeLocal = min(localIdx, max(laneCount, 1u) - 1u);
    HairTrainSample s = tr.samples.load(laneSlot * slotCap + safeLocal);

    half2 f0 = bit_cast<half2>(s.featHalf0.x);
    half2 f1 = bit_cast<half2>(s.featHalf0.y);
    half2 f2 = bit_cast<half2>(s.featHalf0.z);
    half2 f3 = bit_cast<half2>(s.featHalf0.w);
    half2 f4 = bit_cast<half2>(s.featHalf1.x);
    half2 f5 = bit_cast<half2>(s.featHalf1.y);
    half2 f6 = bit_cast<half2>(s.featHalf1.z);
    half2 f7 = bit_cast<half2>(s.featHalf1.w);
    CoopVec<half, 16> x = CoopVec<half, 16>(
        f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
        f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y);

    half2 e0 = bit_cast<half2>(s.envHalf0.x);
    half2 e1 = bit_cast<half2>(s.envHalf0.y);
    half2 e2 = bit_cast<half2>(s.envHalf0.z);
    half2 e3 = bit_cast<half2>(s.envHalf0.w);
    half2 e4 = bit_cast<half2>(s.envHalf1.x);
    half2 e5 = bit_cast<half2>(s.envHalf1.y);

    float3 eUpper = float3(float(e0.x), float(e0.y), float(e1.x));
    float3 eLower = float3(float(e1.y), float(e2.x), float(e2.y));
    float3 eSpec = float3(float(e3.x), float(e3.y), float(e4.x));
    float3 eBack = float3(float(e4.y), float(e5.x), float(e5.y));

    float sampleWeight = isReplayLane ? tr.adaptParams.y : tr.adaptParams.x;
    float dLoss = valid ? (tr.hyperParams.x * sampleWeight) : 0.0f;

    bwd_diff(evaluateHairTrainLoss)(
        x,
        s.keyRadWBack.xyz,
        eUpper, eLower, eSpec, eBack,
        s.keyRadWBack.w,
        s.gtKeyMsKind.xyz,
        s.gtEnvTotal.xyz,
        s.gtKeyMsKind.w,
        dLoss);
}
