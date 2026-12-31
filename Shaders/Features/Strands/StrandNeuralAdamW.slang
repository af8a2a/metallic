#language slang 2026
module StrandNeuralAdamW;

import ShaderCore;
import Material;
using Metallic;
using Metallic.Material;
#include "../../../Source/Runtime/Render/Core/StrandParameters.h"
#include "../../../Source/Runtime/Render/Core/GroomRayTracingParameters.h"
#include "../../../Source/Runtime/Render/Core/StrandNeuralTrainParameters.h"
import ParameterRoot;

static const float kAdamPi = 3.14159265359f;

uint getLayerOffset(uint4 o0, uint4 o1, uint layerIdx)
{
    if (layerIdx == 0u) return o0.x;
    if (layerIdx == 1u) return o0.y;
    if (layerIdx == 2u) return o0.z;
    if (layerIdx == 3u) return o0.w;
    if (layerIdx == 4u) return o1.x;
    if (layerIdx == 5u) return o1.y;
    if (layerIdx == 6u) return o1.z;
    return o1.w;
}

float computeScheduleLr(uint step, float lrBase, float lrMin)
{
    if (step <= 10u) {
        return lrBase * (float(max(step, 1u)) * 0.1f);
    }
    if (step <= 240u) {
        float t = float(step - 10u) / 230.0f;
        float c = 0.5f * (1.0f + cos(kAdamPi * t));
        return lerp(lrMin, lrBase, c);
    }
    return lrMin;
}

float applyAnchoredAdamW(
    ByteAddressBuffer baseWeights,
    RWByteAddressBuffer masterWeights,
    RWByteAddressBuffer adamM,
    RWByteAddressBuffer adamV,
    uint byteOff,
    float rawGrad,
    float invScaleCount,
    float lr,
    float anchorStep,
    float mDecay,
    float vDecay,
    float invBc1,
    float invBc2)
{
    float wBase = asfloat(baseWeights.Load(byteOff));
    float wCur = asfloat(masterWeights.Load(byteOff));
    float mCur = asfloat(adamM.Load(byteOff));
    float vCur = asfloat(adamV.Load(byteOff));

    if (!isfinite(wCur)) wCur = wBase;
    if (!isfinite(mCur)) mCur = 0.0f;
    if (!isfinite(vCur) || vCur < 0.0f) vCur = 0.0f;

    mCur *= mDecay;
    vCur *= vDecay;

    float gData = isfinite(rawGrad) ? clamp(rawGrad * invScaleCount, -10.0f, 10.0f) : 0.0f;

    static const float kBeta1 = 0.90f;
    static const float kBeta2 = 0.99f;
    static const float kEps = 1e-8f;

    float mNext = kBeta1 * mCur + (1.0f - kBeta1) * gData;
    float vNext = kBeta2 * vCur + (1.0f - kBeta2) * (gData * gData);
    float mHat = mNext * invBc1;
    float vHat = vNext * invBc2;

    float wNext = wCur
                - lr * (mHat / (sqrt(max(vHat, 0.0f)) + kEps))
                - anchorStep * (wCur - wBase);
    wNext = isfinite(wNext) ? clamp(wNext, -16.0f, 16.0f) : wBase;

    masterWeights.Store(byteOff, asuint(wNext));
    adamM.Store(byteOff, asuint(mNext));
    adamV.Store(byteOff, asuint(vNext));
    return wNext;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void strandNeuralAdamWMain(uint3 tid : SV_DispatchThreadID)
{
    StrandNeuralTrainParams tr = getParameters<StrandNeuralTrainParams>();
    uint i = tid.x;
    uint slotCap = tr.counts.x;
    uint lrStepIndex = max(tr.counts.y, 1u);
    uint gradWeightRegionUints = tr.counts.z;
    uint layerCount = tr.counts.w;
    uint hiddenDim = tr.layerDims.y;
    uint outputDim = tr.layerDims.z;
    uint totalWeightCount = tr.layerDims.w;

    uint liveSlot = tr.replayParams.x;
    uint replaySlot = tr.replayParams.y;
    uint adamMStep = max(tr.replayParams.z, 1u);
    uint adamVStep = max(tr.replayParams.w, 1u);

    bool hasReplay = (replaySlot != liveSlot) && (tr.adaptParams.y > 0.0f);
    uint liveCount = min(tr.trainCounter.load(liveSlot), slotCap);
    uint replayCount = hasReplay ? min(tr.trainCounter.load(replaySlot), slotCap) : 0u;
    float effCount = float(liveCount) * tr.adaptParams.x
                   + (hasReplay ? float(replayCount) * tr.adaptParams.y : 0.0f);
    bool doStep = (liveCount >= 64u) || (effCount >= 64.0f);

    float lossScale = max(tr.hyperParams.x, 1e-4f);
    float lrBase = tr.hyperParams.y;
    float lambdaAnchor = tr.hyperParams.z;
    float lrMin = tr.hyperParams.w;
    float lr = computeScheduleLr(lrStepIndex, lrBase, lrMin);
    float anchorStep = clamp((lr / max(lrBase, 1e-6f)) * lambdaAnchor * 3.0f, 0.0f, 0.05f);
    float invScaleCount = 1.0f / (lossScale * max(effCount, 1.0f));
    float invBc1 = 1.0f / max(1.0f - pow(0.90f, float(adamMStep)), 1e-6f);
    float invBc2 = 1.0f / max(1.0f - pow(0.99f, float(adamVStep)), 1e-6f);
    float mDecay = tr.adaptParams.z;
    float vDecay = tr.adaptParams.w;

    ByteAddressBuffer baseWeights = resolveUniform(tr.baseWeightsFp32);
    ByteAddressBuffer gradsRow = resolveUniform(tr.gradsRowMajorFp32);
    RWByteAddressBuffer masterWeights = resolveUniform(tr.masterWeightsFp32);
    RWByteAddressBuffer adamM = resolveUniform(tr.adamM);
    RWByteAddressBuffer adamV = resolveUniform(tr.adamV);
    RWByteAddressBuffer gradsOpt = resolveUniform(tr.gradsTrainOptFp32);
    RWByteAddressBuffer weightsTrainOpt = resolveUniform(tr.weightsTrainOptFp16);
    RWByteAddressBuffer weightsInferOpt = resolveUniform(tr.weightsInferOptFp16);

    // 1. Update RowMajor FP32 weight elements [0 .. totalWeightCount)
    if (doStep && i < totalWeightCount) {
        uint byteOff = i * 4u;
        float rawGrad = asfloat(gradsRow.Load(byteOff));
        applyAnchoredAdamW(
            baseWeights, masterWeights, adamM, adamV,
            byteOff, rawGrad, invScaleCount, lr, anchorStep, mDecay, vDecay, invBc1, invBc2);
    }

    // 2. Update FP32 biases in even pairs + race-free half2 sync to TrainOpt & InferOpt FP16 + zero bias grads
    uint hiddenLayers = (layerCount > 1u) ? (layerCount - 1u) : 0u;
    uint pairsPerHidden = hiddenDim >> 1u;
    uint hiddenPairs = hiddenLayers * pairsPerHidden;
    uint totalBiasPairs = hiddenPairs + (outputDim >> 1u);

    if (i < totalBiasPairs) {
        uint layerIdx = (i < hiddenPairs) ? (i / pairsPerHidden) : (layerCount - 1u);
        uint localPair = (i < hiddenPairs) ? (i % pairsPerHidden) : (i - hiddenPairs);

        uint rowBiasBase = getLayerOffset(tr.rowBiasOffsets0, tr.rowBiasOffsets1, layerIdx);
        uint gradBiasBase = getLayerOffset(tr.gradBiasOffsets0, tr.gradBiasOffsets1, layerIdx);
        uint trainBiasBase = getLayerOffset(tr.trainBiasOffsets0, tr.trainBiasOffsets1, layerIdx);
        uint inferBiasBase = getLayerOffset(tr.inferBiasOffsets0, tr.inferBiasOffsets1, layerIdx);

        uint gradOff = gradBiasBase + localPair * 8u;
        uint2 rawG2 = gradsOpt.Load2(gradOff);
        gradsOpt.Store2(gradOff, uint2(0u, 0u));

        if (doStep) {
            uint rowOff0 = rowBiasBase + localPair * 8u;
            uint rowOff1 = rowOff0 + 4u;
            float b0 = applyAnchoredAdamW(
                baseWeights, masterWeights, adamM, adamV,
                rowOff0, asfloat(rawG2.x), invScaleCount, lr, anchorStep, mDecay, vDecay, invBc1, invBc2);
            float b1 = applyAnchoredAdamW(
                baseWeights, masterWeights, adamM, adamV,
                rowOff1, asfloat(rawG2.y), invScaleCount, lr, anchorStep, mDecay, vDecay, invBc1, invBc2);

            uint packedH2 = (f32tof16(b0) & 0xFFFFu) | (f32tof16(b1) << 16u);
            weightsTrainOpt.Store(trainBiasBase + localPair * 4u, packedH2);
            weightsInferOpt.Store(inferBiasBase + localPair * 4u, packedH2);
        }
    }

    // 3. Zero ENTIRE TrainingOptimal FP32 weight-gradient region (including hardware tile padding)
    if (i < gradWeightRegionUints) {
        gradsOpt.Store(i * 4u, 0u);
    }
}
