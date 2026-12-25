#language slang 2026
module NeuralMlp16x8;

// Shared dual-backend 16 -> (H x L) -> 8 FP16 ReLU MLP evaluator for Metallic neural shading
// modules (EVNCS Volumetric Clouds and Neural Hair Multiple Scattering).
// Session-level macros select the backend and topology without cross-module coupling:
//   - METALLIC_NEURAL_MLP_COOPVEC       (fallback: CLOUD or HAIR macro, default 0)
//   - METALLIC_NEURAL_MLP_HIDDEN_DIM    (fallback: CLOUD or HAIR macro, default 32)
//   - METALLIC_NEURAL_MLP_HIDDEN_LAYERS (fallback: CLOUD or HAIR macro, default 2)

#ifndef METALLIC_NEURAL_MLP_COOPVEC
#if defined(METALLIC_HAIR_NEURAL_COOPVEC)
#define METALLIC_NEURAL_MLP_COOPVEC METALLIC_HAIR_NEURAL_COOPVEC
#elif defined(METALLIC_CLOUD_NEURAL_COOPVEC)
#define METALLIC_NEURAL_MLP_COOPVEC METALLIC_CLOUD_NEURAL_COOPVEC
#else
#define METALLIC_NEURAL_MLP_COOPVEC 0
#endif
#endif

#ifndef METALLIC_NEURAL_MLP_HIDDEN_DIM
#if defined(METALLIC_HAIR_NEURAL_HIDDEN_DIM)
#define METALLIC_NEURAL_MLP_HIDDEN_DIM METALLIC_HAIR_NEURAL_HIDDEN_DIM
#elif defined(METALLIC_CLOUD_NEURAL_HIDDEN_DIM)
#define METALLIC_NEURAL_MLP_HIDDEN_DIM METALLIC_CLOUD_NEURAL_HIDDEN_DIM
#else
#define METALLIC_NEURAL_MLP_HIDDEN_DIM 32
#endif
#endif

#ifndef METALLIC_NEURAL_MLP_HIDDEN_LAYERS
#if defined(METALLIC_HAIR_NEURAL_HIDDEN_LAYERS)
#define METALLIC_NEURAL_MLP_HIDDEN_LAYERS METALLIC_HAIR_NEURAL_HIDDEN_LAYERS
#elif defined(METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS)
#define METALLIC_NEURAL_MLP_HIDDEN_LAYERS METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS
#else
#define METALLIC_NEURAL_MLP_HIDDEN_LAYERS 2
#endif
#endif

#if METALLIC_NEURAL_MLP_HIDDEN_DIM != 16 && METALLIC_NEURAL_MLP_HIDDEN_DIM != 32 && \
    METALLIC_NEURAL_MLP_HIDDEN_DIM != 48 && METALLIC_NEURAL_MLP_HIDDEN_DIM != 64
#error "METALLIC_NEURAL_MLP_HIDDEN_DIM must be 16, 32, 48, or 64"
#endif

#if METALLIC_NEURAL_MLP_HIDDEN_LAYERS != 2 && METALLIC_NEURAL_MLP_HIDDEN_LAYERS != 3 && \
    METALLIC_NEURAL_MLP_HIDDEN_LAYERS != 4
#error "METALLIC_NEURAL_MLP_HIDDEN_LAYERS must be 2, 3, or 4"
#endif

namespace Metallic.Neural
{
#if !METALLIC_NEURAL_MLP_COOPVEC
half2 unpackNeuralHalf2(uint packed)
{
    return bit_cast<half2>(packed);
}

// Accumulate 8 packed FP16 weights (one uint4 = 4 half2s) against 4 half2 activations
// using native packed FP16 FMA (HFMA2) without emitting StorageBuffer16BitAccess or Int16.
half2 mad8NeuralHalf2(uint4 packedWeights, half2 x0, half2 x1, half2 x2, half2 x3, half2 acc)
{
    acc = mad(unpackNeuralHalf2(packedWeights.x), x0, acc);
    acc = mad(unpackNeuralHalf2(packedWeights.y), x1, acc);
    acc = mad(unpackNeuralHalf2(packedWeights.z), x2, acc);
    acc = mad(unpackNeuralHalf2(packedWeights.w), x3, acc);
    return acc;
}
#endif

// Dual-backend parameterized 16 -> (H x L) -> 8 FP16 ReLU MLP evaluation.
// - METALLIC_NEURAL_MLP_COOPVEC == 1: Hardware VK_NV_cooperative_vector FP16 Tensor Core matmul.
//   Callers MUST invoke this under warp-uniform control flow (never after a divergent return).
// - METALLIC_NEURAL_MLP_COOPVEC == 0: Portable packed-FP16 (HFMA2) software path.
public void evaluateNeuralMlp16x8(
    float features[16],
    ByteAddressBuffer weightBuffer,
    uint4 weightOffsets0,
    uint4 weightOffsets1,
    uint4 biasOffsets0,
    uint4 biasOffsets1,
    out float outputs[8])
{
#if METALLIC_NEURAL_MLP_COOPVEC
    CoopVec<half, 16> inputVec = CoopVec<half, 16>(
        half(features[0]), half(features[1]), half(features[2]), half(features[3]),
        half(features[4]), half(features[5]), half(features[6]), half(features[7]),
        half(features[8]), half(features[9]), half(features[10]), half(features[11]),
        half(features[12]), half(features[13]), half(features[14]), half(features[15]));
    // Construct CoopVec zero vector inline element-by-element (not via a helper function)
    // so Slang emits pure SSA OpCompositeConstruct with ZERO SPV_EXT_replicated_composites
    // and ZERO Function-scope OpVariable<OpTypeVectorIdEXT> stack spill.
    half z0 = half(0.0h);
#if METALLIC_NEURAL_MLP_HIDDEN_DIM == 16
    CoopVec<half, 16> zeroH = CoopVec<half, 16>(
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0);
#elif METALLIC_NEURAL_MLP_HIDDEN_DIM == 32
    CoopVec<half, 32> zeroH = CoopVec<half, 32>(
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0);
#elif METALLIC_NEURAL_MLP_HIDDEN_DIM == 48
    CoopVec<half, 48> zeroH = CoopVec<half, 48>(
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0,
        z0, z0, z0, z0, z0, z0, z0, z0);
#elif METALLIC_NEURAL_MLP_HIDDEN_DIM == 64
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

    CoopVec<half, METALLIC_NEURAL_MLP_HIDDEN_DIM> h0 = max(
        coopVecMatMulAdd<half, METALLIC_NEURAL_MLP_HIDDEN_DIM>(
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

    CoopVec<half, METALLIC_NEURAL_MLP_HIDDEN_DIM> h1 = max(
        coopVecMatMulAdd<half, METALLIC_NEURAL_MLP_HIDDEN_DIM>(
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

#if METALLIC_NEURAL_MLP_HIDDEN_LAYERS >= 3
    CoopVec<half, METALLIC_NEURAL_MLP_HIDDEN_DIM> h2 = max(
        coopVecMatMulAdd<half, METALLIC_NEURAL_MLP_HIDDEN_DIM>(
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

#if METALLIC_NEURAL_MLP_HIDDEN_LAYERS >= 4
    CoopVec<half, METALLIC_NEURAL_MLP_HIDDEN_DIM> h3 = max(
        coopVecMatMulAdd<half, METALLIC_NEURAL_MLP_HIDDEN_DIM>(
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

#if METALLIC_NEURAL_MLP_HIDDEN_LAYERS == 2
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
#elif METALLIC_NEURAL_MLP_HIDDEN_LAYERS == 3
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
#elif METALLIC_NEURAL_MLP_HIDDEN_LAYERS == 4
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
    outputs[0] = float(outVec[0]);
    outputs[1] = float(outVec[1]);
    outputs[2] = float(outVec[2]);
    outputs[3] = float(outVec[3]);
    outputs[4] = float(outVec[4]);
    outputs[5] = float(outVec[5]);
    outputs[6] = float(outVec[6]);
    outputs[7] = float(outVec[7]);
#else
    static const uint kHiddenHalf2Count = uint(METALLIC_NEURAL_MLP_HIDDEN_DIM) / 2u;
    static const uint kHiddenQuadCount = uint(METALLIC_NEURAL_MLP_HIDDEN_DIM) / 4u;
    static const uint kHiddenChunk8Count = uint(METALLIC_NEURAL_MLP_HIDDEN_DIM) / 8u;
    static const uint kHiddenRowBytes = uint(METALLIC_NEURAL_MLP_HIDDEN_DIM) * 2u;

    half2 in0 = half2(half(features[0]), half(features[1]));
    half2 in1 = half2(half(features[2]), half(features[3]));
    half2 in2 = half2(half(features[4]), half(features[5]));
    half2 in3 = half2(half(features[6]), half(features[7]));
    half2 in4 = half2(half(features[8]), half(features[9]));
    half2 in5 = half2(half(features[10]), half(features[11]));
    half2 in6 = half2(half(features[12]), half(features[13]));
    half2 in7 = half2(half(features[14]), half(features[15]));

    half2 bufA[METALLIC_NEURAL_MLP_HIDDEN_DIM / 2];
    half2 bufB[METALLIC_NEURAL_MLP_HIDDEN_DIM / 2];

    // Layer 0: 16 -> H + ReLU (2 rows per iteration -> 1 packed half2 bias + 4 Load4 weight loads).
    [loop]
    for (uint pair = 0u; pair < kHiddenHalf2Count; ++pair) {
        half2 biasPair = unpackNeuralHalf2(weightBuffer.Load(biasOffsets0.x + pair * 4u));
        uint row0Off = weightOffsets0.x + (pair * 2u) * 32u;
        uint row1Off = row0Off + 32u;
        half2 acc0 = mad8NeuralHalf2(weightBuffer.Load4(row0Off), in0, in1, in2, in3, half2(0.0h, 0.0h));
        acc0 = mad8NeuralHalf2(weightBuffer.Load4(row0Off + 16u), in4, in5, in6, in7, acc0);
        half2 acc1 = mad8NeuralHalf2(weightBuffer.Load4(row1Off), in0, in1, in2, in3, half2(0.0h, 0.0h));
        acc1 = mad8NeuralHalf2(weightBuffer.Load4(row1Off + 16u), in4, in5, in6, in7, acc1);
        bufA[pair] = max(half2(acc0.x + acc0.y, acc1.x + acc1.y) + biasPair, half2(0.0h, 0.0h));
    }

    // Layer 1: H -> H + ReLU (bufA -> bufB, 4 output rows per iteration).
    [loop]
    for (uint quad = 0u; quad < kHiddenQuadCount; ++quad) {
        uint2 packedBias = weightBuffer.Load2(biasOffsets0.y + quad * 8u);
        half2 bias01 = unpackNeuralHalf2(packedBias.x);
        half2 bias23 = unpackNeuralHalf2(packedBias.y);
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
            acc0 = mad8NeuralHalf2(weightBuffer.Load4(colOff), x0, x1, x2, x3, acc0);
            acc1 = mad8NeuralHalf2(weightBuffer.Load4(colOff + kHiddenRowBytes), x0, x1, x2, x3, acc1);
            acc2 = mad8NeuralHalf2(weightBuffer.Load4(colOff + 2u * kHiddenRowBytes), x0, x1, x2, x3, acc2);
            acc3 = mad8NeuralHalf2(weightBuffer.Load4(colOff + 3u * kHiddenRowBytes), x0, x1, x2, x3, acc3);
        }
        bufB[quad * 2u] = max(half2(acc0.x + acc0.y, acc1.x + acc1.y) + bias01, half2(0.0h, 0.0h));
        bufB[quad * 2u + 1u] = max(half2(acc2.x + acc2.y, acc3.x + acc3.y) + bias23, half2(0.0h, 0.0h));
    }

#if METALLIC_NEURAL_MLP_HIDDEN_LAYERS >= 3
    // Layer 2: H -> H + ReLU (bufB -> bufA, 4 output rows per iteration).
    [loop]
    for (uint quad = 0u; quad < kHiddenQuadCount; ++quad) {
        uint2 packedBias = weightBuffer.Load2(biasOffsets0.z + quad * 8u);
        half2 bias01 = unpackNeuralHalf2(packedBias.x);
        half2 bias23 = unpackNeuralHalf2(packedBias.y);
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
            acc0 = mad8NeuralHalf2(weightBuffer.Load4(colOff), x0, x1, x2, x3, acc0);
            acc1 = mad8NeuralHalf2(weightBuffer.Load4(colOff + kHiddenRowBytes), x0, x1, x2, x3, acc1);
            acc2 = mad8NeuralHalf2(weightBuffer.Load4(colOff + 2u * kHiddenRowBytes), x0, x1, x2, x3, acc2);
            acc3 = mad8NeuralHalf2(weightBuffer.Load4(colOff + 3u * kHiddenRowBytes), x0, x1, x2, x3, acc3);
        }
        bufA[quad * 2u] = max(half2(acc0.x + acc0.y, acc1.x + acc1.y) + bias01, half2(0.0h, 0.0h));
        bufA[quad * 2u + 1u] = max(half2(acc2.x + acc2.y, acc3.x + acc3.y) + bias23, half2(0.0h, 0.0h));
    }
#endif

#if METALLIC_NEURAL_MLP_HIDDEN_LAYERS >= 4
    // Layer 3: H -> H + ReLU (bufA -> bufB, 4 output rows per iteration).
    [loop]
    for (uint quad = 0u; quad < kHiddenQuadCount; ++quad) {
        uint2 packedBias = weightBuffer.Load2(biasOffsets0.w + quad * 8u);
        half2 bias01 = unpackNeuralHalf2(packedBias.x);
        half2 bias23 = unpackNeuralHalf2(packedBias.y);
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
            acc0 = mad8NeuralHalf2(weightBuffer.Load4(colOff), x0, x1, x2, x3, acc0);
            acc1 = mad8NeuralHalf2(weightBuffer.Load4(colOff + kHiddenRowBytes), x0, x1, x2, x3, acc1);
            acc2 = mad8NeuralHalf2(weightBuffer.Load4(colOff + 2u * kHiddenRowBytes), x0, x1, x2, x3, acc2);
            acc3 = mad8NeuralHalf2(weightBuffer.Load4(colOff + 3u * kHiddenRowBytes), x0, x1, x2, x3, acc3);
        }
        bufB[quad * 2u] = max(half2(acc0.x + acc0.y, acc1.x + acc1.y) + bias01, half2(0.0h, 0.0h));
        bufB[quad * 2u + 1u] = max(half2(acc2.x + acc2.y, acc3.x + acc3.y) + bias23, half2(0.0h, 0.0h));
    }
#endif

    // Output layer: H -> 8.
#if METALLIC_NEURAL_MLP_HIDDEN_LAYERS == 2
    uint outWeightOff = weightOffsets0.z;
    uint outBiasOff = biasOffsets0.z;
#elif METALLIC_NEURAL_MLP_HIDDEN_LAYERS == 3
    uint outWeightOff = weightOffsets0.w;
    uint outBiasOff = biasOffsets0.w;
#elif METALLIC_NEURAL_MLP_HIDDEN_LAYERS == 4
    uint outWeightOff = weightOffsets1.x;
    uint outBiasOff = biasOffsets1.x;
#endif

    uint4 packedOutBias = weightBuffer.Load4(outBiasOff);
    half2 outBias01 = unpackNeuralHalf2(packedOutBias.x);
    half2 outBias23 = unpackNeuralHalf2(packedOutBias.y);
    half2 outBias45 = unpackNeuralHalf2(packedOutBias.z);
    half2 outBias67 = unpackNeuralHalf2(packedOutBias.w);

    half2 o0 = half2(0.0h, 0.0h);
    half2 o1 = half2(0.0h, 0.0h);
    half2 o2 = half2(0.0h, 0.0h);
    half2 o3 = half2(0.0h, 0.0h);
    half2 o4 = half2(0.0h, 0.0h);
    half2 o5 = half2(0.0h, 0.0h);
    half2 o6 = half2(0.0h, 0.0h);
    half2 o7 = half2(0.0h, 0.0h);
    [unroll]
    for (uint k = 0u; k < kHiddenChunk8Count; ++k) {
        uint idx = k * 4u;
#if METALLIC_NEURAL_MLP_HIDDEN_LAYERS == 3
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
        o0 = mad8NeuralHalf2(weightBuffer.Load4(colOff), x0, x1, x2, x3, o0);
        o1 = mad8NeuralHalf2(weightBuffer.Load4(colOff + 1u * kHiddenRowBytes), x0, x1, x2, x3, o1);
        o2 = mad8NeuralHalf2(weightBuffer.Load4(colOff + 2u * kHiddenRowBytes), x0, x1, x2, x3, o2);
        o3 = mad8NeuralHalf2(weightBuffer.Load4(colOff + 3u * kHiddenRowBytes), x0, x1, x2, x3, o3);
        o4 = mad8NeuralHalf2(weightBuffer.Load4(colOff + 4u * kHiddenRowBytes), x0, x1, x2, x3, o4);
        o5 = mad8NeuralHalf2(weightBuffer.Load4(colOff + 5u * kHiddenRowBytes), x0, x1, x2, x3, o5);
        o6 = mad8NeuralHalf2(weightBuffer.Load4(colOff + 6u * kHiddenRowBytes), x0, x1, x2, x3, o6);
        o7 = mad8NeuralHalf2(weightBuffer.Load4(colOff + 7u * kHiddenRowBytes), x0, x1, x2, x3, o7);
    }

    outputs[0] = float(o0.x) + float(o0.y) + float(outBias01.x);
    outputs[1] = float(o1.x) + float(o1.y) + float(outBias01.y);
    outputs[2] = float(o2.x) + float(o2.y) + float(outBias23.x);
    outputs[3] = float(o3.x) + float(o3.y) + float(outBias23.y);
    outputs[4] = float(o4.x) + float(o4.y) + float(outBias45.x);
    outputs[5] = float(o5.x) + float(o5.y) + float(outBias45.y);
    outputs[6] = float(o6.x) + float(o6.y) + float(outBias67.x);
    outputs[7] = float(o7.x) + float(o7.y) + float(outBias67.y);
#endif
}

} // namespace Metallic.Neural
