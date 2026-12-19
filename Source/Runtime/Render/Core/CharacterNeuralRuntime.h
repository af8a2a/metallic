#pragma once

#include "Runtime/Render/Core/CharacterMotionSynthesis.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <vector>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_AMD64))
#include <immintrin.h>
#include <intrin.h>
#define METALLIC_NEURAL_X64_INTRIN 1
#elif defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#define METALLIC_NEURAL_X64_INTRIN 1
#else
#define METALLIC_NEURAL_X64_INTRIN 0
#endif

namespace metallic::render {

// ============================================================================
// M6.3 Layer 2: Zero-Dependency AVX2/FMA SimdMlpRuntime (INeuralModelRuntime)
//
// Loads 32-byte aligned MCNN v1 binary weight files (.mcnnet.bin) produced by
// Tools/TrainLearnedMotionMatching.py and runs 4-row register-blocked AVX2/FMA
// dense layers with runtime CPUID verification and SSE2/scalar fallback.
//
// Architecture remains 100% pluggable behind INeuralModelRuntime so an optional
// ONNX Runtime C-API adapter (OnnxNeuralRuntime) can drop into the exact same
// slots for future DeepPhase / Transformer / Diffusion graphs with zero changes
// to LearnedMotionMatchingBackend or CharacterRigSubsystem.
// ============================================================================

inline constexpr std::array<char, 4> kMcnnMagic{'M', 'C', 'N', 'N'};
inline constexpr uint32_t kMcnnVersion = 1u;

enum class McnnActivation : uint32_t {
    Linear = 0u,
    ReLU = 1u,
    ELU = 2u,
    Tanh = 3u,
};

#pragma pack(push, 1)
struct McnnFileHeader {
    char magic[4];
    uint32_t version;
    uint32_t flags;
    uint32_t layerCount;
    uint32_t inputDim;
    uint32_t outputDim;
    uint32_t maxHiddenDim;
    uint32_t padWidth;
    uint32_t inNormOffset;
    uint32_t outNormOffset;
    uint32_t layerTableOffset;
    uint32_t weightsOffset;
    uint32_t totalBytes;
    uint32_t reserved0;
    uint32_t reserved1;
    uint32_t reserved2;
};
static_assert(sizeof(McnnFileHeader) == 64u, "McnnFileHeader must be 64 bytes");

struct McnnLayerDiskDesc {
    uint32_t inDim;
    uint32_t outDim;
    uint32_t paddedInDim;
    uint32_t activation;
    uint32_t weightOffsetBytes;
    uint32_t biasOffsetBytes;
    uint32_t reserved0;
    uint32_t reserved1;
};
static_assert(sizeof(McnnLayerDiskDesc) == 32u, "McnnLayerDiskDesc must be 32 bytes");
#pragma pack(pop)

namespace detail {

inline bool detectHostAvx2Fma() noexcept
{
#if METALLIC_NEURAL_X64_INTRIN
#if defined(_MSC_VER)
    int cpuInfo[4] = {0, 0, 0, 0};
    __cpuid(cpuInfo, 0);
    if (cpuInfo[0] < 7) {
        return false;
    }
    __cpuid(cpuInfo, 1);
    const bool hasOsXsave = (cpuInfo[2] & (1 << 27)) != 0;
    const bool hasAvx = (cpuInfo[2] & (1 << 28)) != 0;
    const bool hasFma = (cpuInfo[2] & (1 << 12)) != 0;
    if (!hasOsXsave || !hasAvx || !hasFma) {
        return false;
    }
    const uint64_t xcr0 = _xgetbv(0);
    if ((xcr0 & 0x6ull) != 0x6ull) {
        return false;
    }
    __cpuidex(cpuInfo, 7, 0);
    const bool hasAvx2 = (cpuInfo[1] & (1 << 5)) != 0;
    return hasAvx2;
#else
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
#else
    return false;
#endif
}

struct AlignedFloatArray {
    float* ptr = nullptr;
    size_t count = 0u;

    AlignedFloatArray() = default;
    ~AlignedFloatArray() { reset(); }
    AlignedFloatArray(const AlignedFloatArray&) = delete;
    AlignedFloatArray& operator=(const AlignedFloatArray&) = delete;
    AlignedFloatArray(AlignedFloatArray&& o) noexcept : ptr(o.ptr), count(o.count)
    {
        o.ptr = nullptr;
        o.count = 0u;
    }
    AlignedFloatArray& operator=(AlignedFloatArray&& o) noexcept
    {
        if (this != &o) {
            reset();
            ptr = o.ptr;
            count = o.count;
            o.ptr = nullptr;
            o.count = 0u;
        }
        return *this;
    }

    void reset() noexcept
    {
        if (ptr != nullptr) {
            ::operator delete[](ptr, std::align_val_t{32});
            ptr = nullptr;
            count = 0u;
        }
    }

    void resizeZero(size_t n)
    {
        reset();
        if (n == 0u) {
            return;
        }
        const size_t padded = (n + 7u) & ~size_t(7u);
        ptr = static_cast<float*>(::operator new[](padded * sizeof(float), std::align_val_t{32}));
        std::memset(ptr, 0, padded * sizeof(float));
        count = padded;
    }

    float* data() noexcept { return ptr; }
    const float* data() const noexcept { return ptr; }
};

inline float applyScalarActivation(float v, McnnActivation act) noexcept
{
    switch (act) {
    case McnnActivation::ReLU:
        return (v > 0.0f) ? v : 0.0f;
    case McnnActivation::ELU:
        return (v >= 0.0f) ? v : std::expm1(v);
    case McnnActivation::Tanh:
        return std::tanh(v);
    case McnnActivation::Linear:
    default:
        return v;
    }
}

#if METALLIC_NEURAL_X64_INTRIN
// External/MathLib/Guts/emulation.h redirects _mm256_* to emu_mm256_* when compiling without /arch:AVX2.
// Temporarily unmask the true hardware <immintrin.h> AVX2/FMA3 intrinsics inside our CPUID-gated kernel
// and restore any active macros right after so surrounding MathLib code is completely unaffected.
#if defined(_MSC_VER)
#pragma push_macro("_mm256_setzero_ps")
#pragma push_macro("_mm256_load_ps")
#pragma push_macro("_mm256_castps256_ps128")
#pragma push_macro("_mm256_extractf128_ps")
#pragma push_macro("_mm256_fmadd_ps")
#undef _mm256_setzero_ps
#undef _mm256_load_ps
#undef _mm256_castps256_ps128
#undef _mm256_extractf128_ps
#undef _mm256_fmadd_ps
#endif

inline float hsum256Ps(__m256 v) noexcept
{
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

inline void denseLayerAvx2Fma(
    const float* __restrict x,
    const float* __restrict W,
    const float* __restrict b,
    float* __restrict y,
    uint32_t outDim,
    uint32_t paddedInDim,
    McnnActivation act) noexcept
{
    uint32_t r = 0u;
    const uint32_t out4 = outDim & ~3u;
    for (; r < out4; r += 4u) {
        const float* w0 = W + static_cast<size_t>(r + 0u) * paddedInDim;
        const float* w1 = W + static_cast<size_t>(r + 1u) * paddedInDim;
        const float* w2 = W + static_cast<size_t>(r + 2u) * paddedInDim;
        const float* w3 = W + static_cast<size_t>(r + 3u) * paddedInDim;

        __m256 a0 = _mm256_setzero_ps();
        __m256 a1 = _mm256_setzero_ps();
        __m256 a2 = _mm256_setzero_ps();
        __m256 a3 = _mm256_setzero_ps();

        for (uint32_t k = 0u; k < paddedInDim; k += 8u) {
            const __m256 vx = _mm256_load_ps(x + k);
            a0 = _mm256_fmadd_ps(_mm256_load_ps(w0 + k), vx, a0);
            a1 = _mm256_fmadd_ps(_mm256_load_ps(w1 + k), vx, a1);
            a2 = _mm256_fmadd_ps(_mm256_load_ps(w2 + k), vx, a2);
            a3 = _mm256_fmadd_ps(_mm256_load_ps(w3 + k), vx, a3);
        }
        y[r + 0u] = applyScalarActivation(hsum256Ps(a0) + b[r + 0u], act);
        y[r + 1u] = applyScalarActivation(hsum256Ps(a1) + b[r + 1u], act);
        y[r + 2u] = applyScalarActivation(hsum256Ps(a2) + b[r + 2u], act);
        y[r + 3u] = applyScalarActivation(hsum256Ps(a3) + b[r + 3u], act);
    }
    for (; r < outDim; ++r) {
        const float* wr = W + static_cast<size_t>(r) * paddedInDim;
        __m256 acc = _mm256_setzero_ps();
        for (uint32_t k = 0u; k < paddedInDim; k += 8u) {
            acc = _mm256_fmadd_ps(_mm256_load_ps(wr + k), _mm256_load_ps(x + k), acc);
        }
        y[r] = applyScalarActivation(hsum256Ps(acc) + b[r], act);
    }
}

#if defined(_MSC_VER)
#pragma pop_macro("_mm256_fmadd_ps")
#pragma pop_macro("_mm256_extractf128_ps")
#pragma pop_macro("_mm256_castps256_ps128")
#pragma pop_macro("_mm256_load_ps")
#pragma pop_macro("_mm256_setzero_ps")
#endif
#endif

inline void denseLayerScalar(
    const float* __restrict x,
    const float* __restrict W,
    const float* __restrict b,
    float* __restrict y,
    uint32_t outDim,
    uint32_t inDim,
    uint32_t paddedInDim,
    McnnActivation act) noexcept
{
    for (uint32_t r = 0u; r < outDim; ++r) {
        const float* wr = W + static_cast<size_t>(r) * paddedInDim;
        float acc = b[r];
        for (uint32_t k = 0u; k < inDim; ++k) {
            acc += wr[k] * x[k];
        }
        y[r] = applyScalarActivation(acc, act);
    }
}

} // namespace detail

class SimdMlpRuntime final : public INeuralModelRuntime {
public:
    SimdMlpRuntime() : useAvx2Fma_(detail::detectHostAvx2Fma()) {}

    const char* runtimeName() const override
    {
        return useAvx2Fma_ ? "SimdMlpRuntime (AVX2/FMA)" : "SimdMlpRuntime (Scalar)";
    }

    bool load(const std::filesystem::path& modelPath, std::string* outError = nullptr) override
    {
        clear();
        std::ifstream in(modelPath, std::ios::binary | std::ios::ate);
        if (!in.good()) {
            if (outError != nullptr) {
                *outError = "SimdMlpRuntime: failed to open '" + modelPath.string() + "'";
            }
            return false;
        }
        const std::streamoff sz = in.tellg();
        if (sz < static_cast<std::streamoff>(sizeof(McnnFileHeader))) {
            if (outError != nullptr) {
                *outError = "SimdMlpRuntime: file too small '" + modelPath.string() + "'";
            }
            return false;
        }
        std::vector<uint8_t> bytes(static_cast<size_t>(sz));
        in.seekg(0, std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(bytes.data()), sz)) {
            if (outError != nullptr) {
                *outError = "SimdMlpRuntime: read error '" + modelPath.string() + "'";
            }
            return false;
        }

        McnnFileHeader hdr{};
        std::memcpy(&hdr, bytes.data(), sizeof(hdr));
        if (std::memcmp(hdr.magic, kMcnnMagic.data(), 4u) != 0 || hdr.version != kMcnnVersion) {
            if (outError != nullptr) {
                *outError = "SimdMlpRuntime: invalid MCNN v1 header in '" + modelPath.string() + "'";
            }
            return false;
        }
        if (hdr.layerCount == 0u || hdr.layerCount > 32u ||
            hdr.inputDim == 0u || hdr.inputDim > 4096u ||
            hdr.outputDim == 0u || hdr.outputDim > 4096u ||
            hdr.padWidth != 8u) {
            if (outError != nullptr) {
                *outError = "SimdMlpRuntime: invalid model dimensions in '" + modelPath.string() + "'";
            }
            return false;
        }

        auto checkRange = [&](size_t off, size_t len, const char* what) -> bool {
            if (off > bytes.size() || len > bytes.size() - off) {
                if (outError != nullptr) {
                    *outError = std::string("SimdMlpRuntime: out-of-bounds ") + what + " in '" + modelPath.string() + "'";
                }
                return false;
            }
            return true;
        };

        if (!checkRange(hdr.inNormOffset, size_t(hdr.inputDim) * 2u * sizeof(float), "inNorm") ||
            !checkRange(hdr.outNormOffset, size_t(hdr.outputDim) * 2u * sizeof(float), "outNorm") ||
            !checkRange(hdr.layerTableOffset, size_t(hdr.layerCount) * sizeof(McnnLayerDiskDesc), "layerTable")) {
            return false;
        }

        inMean_.resize(hdr.inputDim);
        inInvStd_.resize(hdr.inputDim);
        std::memcpy(inMean_.data(), bytes.data() + hdr.inNormOffset, size_t(hdr.inputDim) * sizeof(float));
        std::memcpy(inInvStd_.data(), bytes.data() + hdr.inNormOffset + size_t(hdr.inputDim) * sizeof(float), size_t(hdr.inputDim) * sizeof(float));

        outMean_.resize(hdr.outputDim);
        outStd_.resize(hdr.outputDim);
        std::memcpy(outMean_.data(), bytes.data() + hdr.outNormOffset, size_t(hdr.outputDim) * sizeof(float));
        std::memcpy(outStd_.data(), bytes.data() + hdr.outNormOffset + size_t(hdr.outputDim) * sizeof(float), size_t(hdr.outputDim) * sizeof(float));

        layers_.reserve(hdr.layerCount);
        uint32_t expectedIn = hdr.inputDim;
        size_t totalParams = 0u;
        for (uint32_t li = 0u; li < hdr.layerCount; ++li) {
            McnnLayerDiskDesc ld{};
            std::memcpy(&ld, bytes.data() + hdr.layerTableOffset + size_t(li) * sizeof(ld), sizeof(ld));
            if (ld.inDim != expectedIn || ld.outDim == 0u || ld.outDim > 4096u ||
                ld.paddedInDim < ld.inDim || (ld.paddedInDim & 7u) != 0u) {
                if (outError != nullptr) {
                    *outError = "SimdMlpRuntime: layer shape mismatch at layer " + std::to_string(li);
                }
                clear();
                return false;
            }
            const size_t wFloats = size_t(ld.outDim) * size_t(ld.paddedInDim);
            const size_t wBytes = wFloats * sizeof(float);
            const size_t bBytes = size_t(ld.outDim) * sizeof(float);
            if (!checkRange(ld.weightOffsetBytes, wBytes, "layerWeights") ||
                !checkRange(ld.biasOffsetBytes, bBytes, "layerBiases")) {
                clear();
                return false;
            }
            Layer layer{};
            layer.inDim = ld.inDim;
            layer.outDim = ld.outDim;
            layer.paddedInDim = ld.paddedInDim;
            layer.activation = static_cast<McnnActivation>(ld.activation);
            layer.weights.resizeZero(wFloats);
            std::memcpy(layer.weights.data(), bytes.data() + ld.weightOffsetBytes, wBytes);
            layer.biases.resizeZero(ld.outDim);
            std::memcpy(layer.biases.data(), bytes.data() + ld.biasOffsetBytes, bBytes);
            layers_.push_back(std::move(layer));
            expectedIn = ld.outDim;
            totalParams += size_t(ld.inDim) * size_t(ld.outDim) + size_t(ld.outDim);
        }
        if (expectedIn != hdr.outputDim) {
            if (outError != nullptr) {
                *outError = "SimdMlpRuntime: final layer outputDim mismatch";
            }
            clear();
            return false;
        }

        inputDim_ = hdr.inputDim;
        outputDim_ = hdr.outputDim;
        maxScratchDim_ = std::max<uint32_t>({hdr.maxHiddenDim, hdr.inputDim, hdr.outputDim, 8u});
        parameterCount_ = totalParams;
        fileBytes_ = bytes.size();
        loaded_ = true;
        return true;
    }

    bool isLoaded() const override { return loaded_; }
    uint32_t inputDim() const override { return inputDim_; }
    uint32_t outputDim() const override { return outputDim_; }
    bool usedAvx2Fma() const noexcept { return useAvx2Fma_; }
    size_t parameterCount() const noexcept { return parameterCount_; }
    size_t fileBytes() const noexcept { return fileBytes_; }

    void forward(std::span<const float> inFeatures, std::span<float> outFeatures) const override
    {
        if (!loaded_ || inFeatures.size() < inputDim_ || outFeatures.size() < outputDim_) {
            return;
        }

        // Thread-local 32-byte aligned ping-pong buffers: zero heap allocation on steady frames!
        thread_local detail::AlignedFloatArray bufA;
        thread_local detail::AlignedFloatArray bufB;
        const size_t reqPadded = (size_t(maxScratchDim_) + 7u) & ~size_t(7u);
        if (bufA.count < reqPadded) {
            bufA.resizeZero(reqPadded);
            bufB.resizeZero(reqPadded);
        }

        float* curIn = bufA.data();
        float* curOut = bufB.data();

        // Standardize input features into 32-byte aligned scratch (zero-pad tail lanes to multiple of 8)
        for (uint32_t i = 0u; i < inputDim_; ++i) {
            const float v = inFeatures[i];
            curIn[i] = std::isfinite(v) ? ((v - inMean_[i]) * inInvStd_[i]) : 0.0f;
        }
        const uint32_t firstPad = layers_[0].paddedInDim;
        for (uint32_t i = inputDim_; i < firstPad; ++i) {
            curIn[i] = 0.0f;
        }

        for (size_t li = 0u; li < layers_.size(); ++li) {
            const Layer& L = layers_[li];
#if METALLIC_NEURAL_X64_INTRIN
            if (useAvx2Fma_) {
                detail::denseLayerAvx2Fma(
                    curIn, L.weights.data(), L.biases.data(), curOut,
                    L.outDim, L.paddedInDim, L.activation);
            } else {
                detail::denseLayerScalar(
                    curIn, L.weights.data(), L.biases.data(), curOut,
                    L.outDim, L.inDim, L.paddedInDim, L.activation);
            }
#else
            detail::denseLayerScalar(
                curIn, L.weights.data(), L.biases.data(), curOut,
                L.outDim, L.inDim, L.paddedInDim, L.activation);
#endif
            // Zero-pad tail lanes before feeding next AVX2 layer
            if (li + 1u < layers_.size()) {
                const uint32_t nextPad = layers_[li + 1u].paddedInDim;
                for (uint32_t k = L.outDim; k < nextPad; ++k) {
                    curOut[k] = 0.0f;
                }
            }
            std::swap(curIn, curOut);
        }

        // Denormalize final layer output directly into caller span
        for (uint32_t i = 0u; i < outputDim_; ++i) {
            const float y = curIn[i] * outStd_[i] + outMean_[i];
            outFeatures[i] = std::isfinite(y) ? y : outMean_[i];
        }
    }

    void clear()
    {
        loaded_ = false;
        inputDim_ = 0u;
        outputDim_ = 0u;
        maxScratchDim_ = 0u;
        parameterCount_ = 0u;
        fileBytes_ = 0u;
        inMean_.clear();
        inInvStd_.clear();
        outMean_.clear();
        outStd_.clear();
        layers_.clear();
    }

private:
    struct Layer {
        uint32_t inDim = 0u;
        uint32_t outDim = 0u;
        uint32_t paddedInDim = 0u;
        McnnActivation activation = McnnActivation::Linear;
        detail::AlignedFloatArray weights;
        detail::AlignedFloatArray biases;
    };

    bool useAvx2Fma_ = false;
    bool loaded_ = false;
    uint32_t inputDim_ = 0u;
    uint32_t outputDim_ = 0u;
    uint32_t maxScratchDim_ = 0u;
    size_t parameterCount_ = 0u;
    size_t fileBytes_ = 0u;
    std::vector<float> inMean_;
    std::vector<float> inInvStd_;
    std::vector<float> outMean_;
    std::vector<float> outStd_;
    std::vector<Layer> layers_;
};

// Default Layer-2 factory: returns zero-dependency AVX2/FMA SimdMlpRuntime.
// Callers may inject any custom INeuralModelRuntime (e.g. ONNX Runtime) via factory override!
inline std::unique_ptr<INeuralModelRuntime> createDefaultNeuralModelRuntime()
{
    return std::make_unique<SimdMlpRuntime>();
}

} // namespace metallic::render
