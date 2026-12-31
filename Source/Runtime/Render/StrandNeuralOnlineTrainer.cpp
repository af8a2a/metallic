#include "Runtime/Render/StrandNeuralOnlineTrainer.h"

#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanNative.h"
#include "Runtime/Render/Material/SceneMaterialData.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <numbers>

namespace metallic::render {
namespace {
namespace strand_neural_online {

uint32_t alignUpU32(uint32_t value, uint32_t alignment)
{
    const uint32_t rem = value % alignment;
    return rem == 0u ? value : (value + alignment - rem);
}

uint16_t floatToHalfBits(float value)
{
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t absBits = bits & 0x7FFFFFFFu;
    if (absBits >= 0x477FE000u) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (absBits < 0x38800000u) {
        const uint32_t exponent = absBits >> 23;
        if (exponent < 102u) { return static_cast<uint16_t>(sign); }
        const uint32_t mantissa = (absBits & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exponent;
        const uint32_t halfMantissa = mantissa >> shift;
        const uint32_t remainder = mantissa & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        const uint32_t roundUp =
            (remainder > halfway || (remainder == halfway && (halfMantissa & 1u) != 0u)) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (halfMantissa + roundUp));
    }
    const uint32_t shifted = absBits - 0x38000000u;
    const uint32_t roundBias = 0x00000FFFu + ((shifted >> 13) & 1u);
    return static_cast<uint16_t>(sign | ((shifted + roundBias) >> 13));
}

float dot3Arr(const std::array<float, 3>& a, const std::array<float, 3>& b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

float computeOnlineScheduleLr(uint32_t step, float lrBase, float lrMin)
{
    if (step <= 10u) {
        return lrBase * (float(std::max(step, 1u)) * 0.1f);
    }
    if (step <= 240u) {
        const float t = float(step - 10u) / 230.0f;
        const float c = 0.5f * (1.0f + std::cos(std::numbers::pi_v<float> * t));
        return lrMin + (lrBase - lrMin) * c;
    }
    return lrMin;
}

uint32_t getOffsetByLayer(const std::array<uint32_t, 4>& o0, const std::array<uint32_t, 4>& o1, uint32_t layerIdx)
{
    return layerIdx < 4u ? o0[layerIdx] : o1[layerIdx - 4u];
}

void setOffsetByLayer(std::array<uint32_t, 4>& o0, std::array<uint32_t, 4>& o1, uint32_t layerIdx, uint32_t value)
{
    if (layerIdx < 4u) { o0[layerIdx] = value; }
    else { o1[layerIdx - 4u] = value; }
}

Result<> fillBufferU32Slot(CommandBuffer& commands, Buffer& buffer, uint64_t offsetBytes, uint32_t value)
{
    const auto nativeBuf = vulkan::nativeBuffer(buffer);
    if (nativeBuf.buffer == VK_NULL_HANDLE) {
        return makeError(Error::InvalidArgument);
    }
    BufferBarrierDesc pre{
        .buffer = &buffer,
        .before = {PipelineStageBits::ComputeShader | PipelineStageBits::Transfer,
                   AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::TransferWrite},
        .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .range = {.offset = offsetBytes, .size = sizeof(uint32_t)},
    };
    if (auto r = commands.synchronize(BarrierDesc{.buffers = {&pre, 1}}); !r) { return r; }
    {
        vulkan::ExternalCommandScope scope(commands);
        if (!scope) { return makeError(Error::InvalidArgument); }
        scope.functions().vkCmdFillBuffer(
            scope.commandBuffer(), nativeBuf.buffer, offsetBytes, sizeof(uint32_t), value);
    }
    BufferBarrierDesc post{
        .buffer = &buffer,
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        .range = {.offset = offsetBytes, .size = sizeof(uint32_t)},
    };
    return commands.synchronize(BarrierDesc{.buffers = {&post, 1}});
}

} // namespace strand_neural_online
} // namespace

void StrandNeuralOnlineTrainer::reset()
{
    allocated_ = false;
    adaptedValid_ = false;
    samplesCapacity_ = 0u;
    resetSignature_ = 0ull;
    lightingSignature_ = 0ull;
    anchorCamValid_ = false;
    stepCount_ = 0u;
    lrStep_ = 0u;
    adamMStep_ = 0u;
    adamVStep_ = 0u;
    replayCursor_ = 0u;
    lastLr_ = 0.0f;
    lastExportedKey_.clear();
    replayMeta_.fill({});
    samplesBuf_.reset();
    counterBuf_.reset();
    baseWeightsBuf_.reset();
    masterWeightsBuf_.reset();
    adamMBuf_.reset();
    adamVBuf_.reset();
    gradsOptBuf_.reset();
    gradsRowBuf_.reset();
    weightsTrainOptBuf_.reset();
    weightsInferOptBuf_.reset();
    gradConvertItems_.clear();
    weightConvertItems_.clear();
}

Result<> StrandNeuralOnlineTrainer::ensureKernelsCompiled(
    uint32_t hiddenDim, uint32_t hiddenLayers, std::string& log)
{
    if (!device_) { return makeError(Error::InvalidArgument); }
    if (!ptSampleKernel_.valid()) {
        const ShaderRequest req = makeStrandNeuralPtTrainSampleShaderRequest();
        ShaderRequestView view(req);
        if (auto r = ShaderRegistry::instance().getComputeKernel(
                *device_, view.desc(),
                {.parameters = parameterAbi<StrandNeuralPtSampleParams>(kStrandNeuralPtSampleABI),
                 .debugName = "StrandNeuralPtTrainSample"},
                ptSampleKernel_, log);
            !r) {
            return r;
        }
    }
    if (!adamWKernel_.valid()) {
        const ShaderRequest req = makeStrandNeuralAdamWShaderRequest();
        ShaderRequestView view(req);
        if (auto r = ShaderRegistry::instance().getComputeKernel(
                *device_, view.desc(),
                {.parameters = parameterAbi<StrandNeuralTrainParams>(kStrandNeuralTrainABI),
                 .debugName = "StrandNeuralAdamW"},
                adamWKernel_, log);
            !r) {
            return r;
        }
    }
    if (!trainBwdKernel_.valid() || compiledHiddenDim_ != hiddenDim || compiledHiddenLayers_ != hiddenLayers) {
        const ShaderRequest req = makeStrandNeuralTrainShaderRequest({
            .hiddenDim = hiddenDim,
            .hiddenLayers = hiddenLayers,
        });
        ShaderRequestView view(req);
        if (auto r = ShaderRegistry::instance().getComputeKernel(
                *device_, view.desc(),
                {.parameters = parameterAbi<StrandNeuralTrainParams>(kStrandNeuralTrainABI),
                 .debugName = "StrandNeuralTrainBwd"},
                trainBwdKernel_, log);
            !r) {
            return r;
        }
        compiledHiddenDim_ = hiddenDim;
        compiledHiddenLayers_ = hiddenLayers;
    }
    return {};
}

Result<> StrandNeuralOnlineTrainer::allocateBuffers(
    const HairNeuralMlpData& baseData, uint32_t samplesPerStep, std::string& log)
{
    reset();
    if (!device_ || !device_->capabilities().cooperativeVectorTraining || !device_->capabilities().rayQuery) {
        log = "StrandNeuralOnlineTrainer requires cooperativeVectorTraining and rayQuery";
        return makeError(Error::Unsupported);
    }

    const uint32_t layerCount = baseData.spec.layerCount;
    if (layerCount == 0u || layerCount > kHairNeuralMlpMaxLayers || baseData.layers.size() != layerCount) {
        log = "StrandNeuralOnlineTrainer received invalid base MLP data";
        return makeError(Error::InvalidArgument);
    }

    const uint32_t B = std::clamp(samplesPerStep, 1024u, 8192u);
    const uint32_t sampleCapacity = strand_neural_online::alignUpU32(B + (B >> 2u), 64u);

    // 1. Row-major FP32 layout: [W_0..W_L (contiguous floats), b_0..b_L (contiguous floats)]
    rowLayout_ = {};
    rowLayout_.layerCount = layerCount;
    uint32_t rowCursor = 0u;
    for (uint32_t l = 0u; l < layerCount; ++l) {
        const auto& layer = baseData.layers[l];
        strand_neural_online::setOffsetByLayer(rowLayout_.weightOffsets0, rowLayout_.weightOffsets1, l, rowCursor);
        rowLayout_.totalWeightCount += static_cast<uint32_t>(layer.weights.size());
        rowCursor += static_cast<uint32_t>(layer.weights.size() * sizeof(float));
    }
    rowLayout_.totalWeightBytes = strand_neural_online::alignUpU32(rowCursor, 64u);
    rowCursor = rowLayout_.totalWeightBytes;
    for (uint32_t l = 0u; l < layerCount; ++l) {
        const auto& layer = baseData.layers[l];
        strand_neural_online::setOffsetByLayer(rowLayout_.biasOffsets0, rowLayout_.biasOffsets1, l, rowCursor);
        rowLayout_.totalBiasCount += static_cast<uint32_t>(layer.biases.size());
        rowCursor += static_cast<uint32_t>(layer.biases.size() * sizeof(float));
    }
    rowLayout_.totalBytes = strand_neural_online::alignUpU32(rowCursor, 64u);

    // 2. Query hardware CoopVec matrix sizes for TrainOpt F16, TrainOpt F32 Grads, and InferOpt F16
    trainWeightOff0_ = {}; trainWeightOff1_ = {};
    trainBiasOff0_ = {}; trainBiasOff1_ = {};
    gradWeightOff0_ = {}; gradWeightOff1_ = {};
    gradBiasOff0_ = {}; gradBiasOff1_ = {};
    inferWeightOff0_ = {}; inferWeightOff1_ = {};
    inferBiasOff0_ = {}; inferBiasOff1_ = {};

    std::vector<size_t> trainMatSizes(layerCount, 0u);
    std::vector<size_t> gradMatSizes(layerCount, 0u);
    std::vector<size_t> inferMatSizes(layerCount, 0u);

    uint32_t cursor = 0u;
    for (uint32_t l = 0u; l < layerCount; ++l) {
        const auto& layer = baseData.layers[l];
        auto sz = queryHairCoopVecMatrixSize(*device_, layer.outDim, layer.inDim,
            HairCoopVecComponentType::Float16, HairCoopVecLayout::TrainingOptimal, log);
        if (!sz) { return makeError(sz.error()); }
        trainMatSizes[l] = *sz;
        cursor = strand_neural_online::alignUpU32(cursor, 64u);
        strand_neural_online::setOffsetByLayer(trainWeightOff0_, trainWeightOff1_, l, cursor);
        cursor += static_cast<uint32_t>(*sz);
    }
    for (uint32_t l = 0u; l < layerCount; ++l) {
        cursor = strand_neural_online::alignUpU32(cursor, 16u);
        strand_neural_online::setOffsetByLayer(trainBiasOff0_, trainBiasOff1_, l, cursor);
        cursor += baseData.layers[l].outDim * static_cast<uint32_t>(sizeof(uint16_t));
    }
    weightsTrainTotalBytes_ = strand_neural_online::alignUpU32(cursor, 64u);

    cursor = 0u;
    for (uint32_t l = 0u; l < layerCount; ++l) {
        const auto& layer = baseData.layers[l];
        auto sz = queryHairCoopVecMatrixSize(*device_, layer.outDim, layer.inDim,
            HairCoopVecComponentType::Float32, HairCoopVecLayout::TrainingOptimal, log);
        if (!sz) { return makeError(sz.error()); }
        gradMatSizes[l] = *sz;
        cursor = strand_neural_online::alignUpU32(cursor, 64u);
        strand_neural_online::setOffsetByLayer(gradWeightOff0_, gradWeightOff1_, l, cursor);
        cursor += static_cast<uint32_t>(*sz);
    }
    gradWeightRegionBytes_ = strand_neural_online::alignUpU32(cursor, 64u);
    cursor = gradWeightRegionBytes_;
    for (uint32_t l = 0u; l < layerCount; ++l) {
        cursor = strand_neural_online::alignUpU32(cursor, 16u);
        strand_neural_online::setOffsetByLayer(gradBiasOff0_, gradBiasOff1_, l, cursor);
        cursor += baseData.layers[l].outDim * static_cast<uint32_t>(sizeof(float));
    }
    gradTotalBytes_ = strand_neural_online::alignUpU32(cursor, 64u);

    cursor = 0u;
    for (uint32_t l = 0u; l < layerCount; ++l) {
        const auto& layer = baseData.layers[l];
        auto sz = queryHairCoopVecMatrixSize(*device_, layer.outDim, layer.inDim,
            HairCoopVecComponentType::Float16, HairCoopVecLayout::InferencingOptimal, log);
        if (!sz) { return makeError(sz.error()); }
        inferMatSizes[l] = *sz;
        cursor = strand_neural_online::alignUpU32(cursor, 64u);
        strand_neural_online::setOffsetByLayer(inferWeightOff0_, inferWeightOff1_, l, cursor);
        cursor += static_cast<uint32_t>(*sz);

        cursor = strand_neural_online::alignUpU32(cursor, 16u);
        strand_neural_online::setOffsetByLayer(inferBiasOff0_, inferBiasOff1_, l, cursor);
        cursor += layer.outDim * static_cast<uint32_t>(sizeof(uint16_t));
    }
    weightsInferTotalBytes_ = strand_neural_online::alignUpU32(cursor, 64u);

    // 3. Allocate device-local BDA-enabled storage buffers
    auto makeBuf = [&](uint64_t bytes, BufferUsageBits extra, std::shared_ptr<Buffer>& out) -> Result<> {
        auto created = device_->createBuffer(BufferDesc{
            .size = std::max<uint64_t>(bytes, 64ull),
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination | extra,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
        });
        if (!created || !*created) {
            log = "StrandNeuralOnlineTrainer failed to allocate device buffer";
            return makeError(created ? Error::Failure : created.error());
        }
        out = std::shared_ptr<Buffer>(std::move(*created));
        return {};
    };

    const BufferUsageBits kBda = BufferUsageBits::ShaderDeviceAddress;
    if (auto r = makeBuf(uint64_t(kStrandTrainReplaySlots) * sampleCapacity * sizeof(HairTrainSample), BufferUsageBits::None, samplesBuf_); !r) { return r; }
    if (auto r = makeBuf(64ull, BufferUsageBits::None, counterBuf_); !r) { return r; }
    if (auto r = makeBuf(rowLayout_.totalBytes, BufferUsageBits::None, baseWeightsBuf_); !r) { return r; }
    if (auto r = makeBuf(rowLayout_.totalBytes, kBda | BufferUsageBits::TransferSource, masterWeightsBuf_); !r) { return r; }
    if (auto r = makeBuf(rowLayout_.totalBytes, BufferUsageBits::None, adamMBuf_); !r) { return r; }
    if (auto r = makeBuf(rowLayout_.totalBytes, BufferUsageBits::None, adamVBuf_); !r) { return r; }
    if (auto r = makeBuf(gradTotalBytes_, kBda, gradsOptBuf_); !r) { return r; }
    if (auto r = makeBuf(rowLayout_.totalWeightBytes, kBda, gradsRowBuf_); !r) { return r; }
    if (auto r = makeBuf(weightsTrainTotalBytes_, kBda, weightsTrainOptBuf_); !r) { return r; }
    if (auto r = makeBuf(weightsInferTotalBytes_, kBda, weightsInferOptBuf_); !r) { return r; }

    // 4. Build BDA conversion tables for Pass C1 (Grad TrainOpt -> RowMajor) & Pass D (Master -> TrainOpt + InferOpt)
    const uint64_t gradsOptAddr = vulkan::nativeBuffer(*gradsOptBuf_).address;
    const uint64_t gradsRowAddr = vulkan::nativeBuffer(*gradsRowBuf_).address;
    const uint64_t masterAddr = vulkan::nativeBuffer(*masterWeightsBuf_).address;
    const uint64_t trainOptAddr = vulkan::nativeBuffer(*weightsTrainOptBuf_).address;
    const uint64_t inferOptAddr = vulkan::nativeBuffer(*weightsInferOptBuf_).address;
    if (!gradsOptAddr || !gradsRowAddr || !masterAddr || !trainOptAddr || !inferOptAddr) {
        log = "StrandNeuralOnlineTrainer failed to resolve CoopVec buffer device addresses";
        reset();
        return makeError(Error::Failure);
    }

    gradConvertItems_.clear();
    weightConvertItems_.clear();
    gradConvertItems_.reserve(layerCount);
    weightConvertItems_.reserve(layerCount * 2u);

    for (uint32_t l = 0u; l < layerCount; ++l) {
        const auto& layer = baseData.layers[l];
        const uint32_t gwOff = strand_neural_online::getOffsetByLayer(gradWeightOff0_, gradWeightOff1_, l);
        const uint32_t rwOff = strand_neural_online::getOffsetByLayer(rowLayout_.weightOffsets0, rowLayout_.weightOffsets1, l);
        const size_t rowSz = size_t(layer.outDim) * size_t(layer.inDim) * sizeof(float);
        const uint32_t rowStride = layer.inDim * static_cast<uint32_t>(sizeof(float));

        gradConvertItems_.push_back({
            .srcAddr = gradsOptAddr + gwOff,
            .srcSize = gradMatSizes[l],
            .srcStride = 0u,
            .srcType = HairCoopVecComponentType::Float32,
            .srcLayout = HairCoopVecLayout::TrainingOptimal,
            .dstAddr = gradsRowAddr + rwOff,
            .dstSize = rowSz,
            .dstStride = rowStride,
            .dstType = HairCoopVecComponentType::Float32,
            .dstLayout = HairCoopVecLayout::RowMajor,
            .numRows = layer.outDim,
            .numCols = layer.inDim,
        });
    }

    for (uint32_t l = 0u; l < layerCount; ++l) {
        const auto& layer = baseData.layers[l];
        const uint32_t rwOff = strand_neural_online::getOffsetByLayer(rowLayout_.weightOffsets0, rowLayout_.weightOffsets1, l);
        const uint32_t twOff = strand_neural_online::getOffsetByLayer(trainWeightOff0_, trainWeightOff1_, l);
        const size_t rowSz = size_t(layer.outDim) * size_t(layer.inDim) * sizeof(float);
        const uint32_t rowStride = layer.inDim * static_cast<uint32_t>(sizeof(float));

        weightConvertItems_.push_back({
            .srcAddr = masterAddr + rwOff,
            .srcSize = rowSz,
            .srcStride = rowStride,
            .srcType = HairCoopVecComponentType::Float32,
            .srcLayout = HairCoopVecLayout::RowMajor,
            .dstAddr = trainOptAddr + twOff,
            .dstSize = trainMatSizes[l],
            .dstStride = 0u,
            .dstType = HairCoopVecComponentType::Float16,
            .dstLayout = HairCoopVecLayout::TrainingOptimal,
            .numRows = layer.outDim,
            .numCols = layer.inDim,
        });
    }

    for (uint32_t l = 0u; l < layerCount; ++l) {
        const auto& layer = baseData.layers[l];
        const uint32_t rwOff = strand_neural_online::getOffsetByLayer(rowLayout_.weightOffsets0, rowLayout_.weightOffsets1, l);
        const uint32_t iwOff = strand_neural_online::getOffsetByLayer(inferWeightOff0_, inferWeightOff1_, l);
        const size_t rowSz = size_t(layer.outDim) * size_t(layer.inDim) * sizeof(float);
        const uint32_t rowStride = layer.inDim * static_cast<uint32_t>(sizeof(float));

        weightConvertItems_.push_back({
            .srcAddr = masterAddr + rwOff,
            .srcSize = rowSz,
            .srcStride = rowStride,
            .srcType = HairCoopVecComponentType::Float32,
            .srcLayout = HairCoopVecLayout::RowMajor,
            .dstAddr = inferOptAddr + iwOff,
            .dstSize = inferMatSizes[l],
            .dstStride = 0u,
            .dstType = HairCoopVecComponentType::Float16,
            .dstLayout = HairCoopVecLayout::InferencingOptimal,
            .numRows = layer.outDim,
            .numCols = layer.inDim,
        });
    }

    activeSpec_ = baseData.spec;
    baseData_ = baseData;
    samplesCapacity_ = sampleCapacity;
    allocated_ = true;
    return {};
}

Result<> StrandNeuralOnlineTrainer::recordResetWeights(
    CommandBuffer& commands, const HairNeuralMlpData& baseData, std::string& log)
{
    if (!allocated_ || !device_) { return makeError(Error::InvalidArgument); }

    std::vector<uint8_t> rowBytes(rowLayout_.totalBytes, 0u);
    for (uint32_t l = 0u; l < baseData.spec.layerCount; ++l) {
        const auto& layer = baseData.layers[l];
        const uint32_t wOff = strand_neural_online::getOffsetByLayer(rowLayout_.weightOffsets0, rowLayout_.weightOffsets1, l);
        const uint32_t bOff = strand_neural_online::getOffsetByLayer(rowLayout_.biasOffsets0, rowLayout_.biasOffsets1, l);
        std::memcpy(rowBytes.data() + wOff, layer.weights.data(), layer.weights.size() * sizeof(float));
        std::memcpy(rowBytes.data() + bOff, layer.biases.data(), layer.biases.size() * sizeof(float));
    }

    std::vector<uint8_t> trainOptBytes(weightsTrainTotalBytes_, 0u);
    std::vector<uint8_t> inferOptBytes(weightsInferTotalBytes_, 0u);
    for (uint32_t l = 0u; l < baseData.spec.layerCount; ++l) {
        const auto& layer = baseData.layers[l];
        const size_t srcBytes = layer.weights.size() * sizeof(float);
        const uint32_t srcStride = layer.inDim * static_cast<uint32_t>(sizeof(float));

        auto matTrain = convertHairCoopVecMatrixHost(
            *device_, layer.outDim, layer.inDim,
            layer.weights.data(), srcBytes, srcStride,
            HairCoopVecComponentType::Float32, HairCoopVecLayout::RowMajor,
            HairCoopVecComponentType::Float16, HairCoopVecLayout::TrainingOptimal, log);
        if (!matTrain) { return makeError(matTrain.error()); }

        auto matInfer = convertHairCoopVecMatrixHost(
            *device_, layer.outDim, layer.inDim,
            layer.weights.data(), srcBytes, srcStride,
            HairCoopVecComponentType::Float32, HairCoopVecLayout::RowMajor,
            HairCoopVecComponentType::Float16, HairCoopVecLayout::InferencingOptimal, log);
        if (!matInfer) { return makeError(matInfer.error()); }

        std::memcpy(trainOptBytes.data() + strand_neural_online::getOffsetByLayer(trainWeightOff0_, trainWeightOff1_, l),
            matTrain->data(), matTrain->size());
        std::memcpy(inferOptBytes.data() + strand_neural_online::getOffsetByLayer(inferWeightOff0_, inferWeightOff1_, l),
            matInfer->data(), matInfer->size());

        std::vector<uint16_t> b16(layer.biases.size());
        for (size_t k = 0; k < layer.biases.size(); ++k) {
            b16[k] = strand_neural_online::floatToHalfBits(layer.biases[k]);
        }
        std::memcpy(trainOptBytes.data() + strand_neural_online::getOffsetByLayer(trainBiasOff0_, trainBiasOff1_, l),
            b16.data(), b16.size() * sizeof(uint16_t));
        std::memcpy(inferOptBytes.data() + strand_neural_online::getOffsetByLayer(inferBiasOff0_, inferBiasOff1_, l),
            b16.data(), b16.size() * sizeof(uint16_t));
    }

    // Pack all initial upload payloads into one single staging buffer (zero DeviceWaitIdle!)
    const uint64_t offRow = 0ull;
    const uint64_t offZeroRow = strand_neural_online::alignUpU32(uint32_t(offRow + rowBytes.size()), 64u);
    const uint64_t offZeroGrad = strand_neural_online::alignUpU32(uint32_t(offZeroRow + rowLayout_.totalBytes), 64u);
    const uint64_t offZeroCtr = strand_neural_online::alignUpU32(uint32_t(offZeroGrad + gradTotalBytes_), 64u);
    const uint64_t offTrainOpt = strand_neural_online::alignUpU32(uint32_t(offZeroCtr + 64u), 64u);
    const uint64_t offInferOpt = strand_neural_online::alignUpU32(uint32_t(offTrainOpt + trainOptBytes.size()), 64u);
    const uint64_t totalStage = strand_neural_online::alignUpU32(uint32_t(offInferOpt + inferOptBytes.size()), 64u);

    auto stageRes = device_->createBuffer(BufferDesc{
        .size = totalStage,
        .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!stageRes || !*stageRes) {
        log = "StrandNeuralOnlineTrainer failed to allocate reset staging buffer";
        return makeError(stageRes ? Error::Failure : stageRes.error());
    }
    std::shared_ptr<Buffer> staging(std::move(*stageRes));
    void* mapped = staging->map();
    if (!mapped) {
        log = "StrandNeuralOnlineTrainer failed to map reset staging buffer";
        return makeError(Error::Failure);
    }
    std::memset(mapped, 0, static_cast<size_t>(totalStage));
    auto* dst = static_cast<uint8_t*>(mapped);
    std::memcpy(dst + offRow, rowBytes.data(), rowBytes.size());
    std::memcpy(dst + offTrainOpt, trainOptBytes.data(), trainOptBytes.size());
    std::memcpy(dst + offInferOpt, inferOptBytes.data(), inferOptBytes.size());
    staging->flush({0, totalStage});
    staging->unmap();
    if (auto r = commands.retainResource(staging); !r) { return r; }
    commands.hostWriteBarrier();

    auto copyRegion = [&](uint64_t srcOff, Buffer& dstBuf, uint64_t size) -> Result<> {
        auto s = staging->slice({srcOff, size});
        auto d = dstBuf.slice({0, size});
        if (!s || !d) { return makeError(Error::InvalidArgument); }
        return commands.copyBuffer(*s, *d);
    };
    if (auto r = copyRegion(offRow, *baseWeightsBuf_, rowBytes.size()); !r) { return r; }
    if (auto r = copyRegion(offRow, *masterWeightsBuf_, rowBytes.size()); !r) { return r; }
    if (auto r = copyRegion(offZeroRow, *adamMBuf_, rowLayout_.totalBytes); !r) { return r; }
    if (auto r = copyRegion(offZeroRow, *adamVBuf_, rowLayout_.totalBytes); !r) { return r; }
    if (auto r = copyRegion(offZeroGrad, *gradsOptBuf_, gradTotalBytes_); !r) { return r; }
    if (auto r = copyRegion(offZeroCtr, *counterBuf_, 64ull); !r) { return r; }
    if (auto r = copyRegion(offTrainOpt, *weightsTrainOptBuf_, trainOptBytes.size()); !r) { return r; }
    if (auto r = copyRegion(offInferOpt, *weightsInferOptBuf_, inferOptBytes.size()); !r) { return r; }

    MemoryBarrierDesc barrier{
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    if (auto r = commands.synchronize(BarrierDesc{.memory = {&barrier, 1}}); !r) { return r; }

    stepCount_ = 0u;
    lrStep_ = 0u;
    adamMStep_ = 0u;
    adamVStep_ = 0u;
    replayCursor_ = 0u;
    lastLr_ = 0.0f;
    anchorCamValid_ = false;
    adaptedValid_ = false;
    replayMeta_.fill({});
    baseData_ = baseData;
    return {};
}

Result<> StrandNeuralOnlineTrainer::execute(
    const StrandNeuralOnlineTrainConfig& cfg,
    const StrandNeuralOnlineTrainFrameInputs& inputs,
    std::string& log)
{
    if (!cfg.enabled) {
        if (allocated_) {
            reset();
        }
        return {};
    }
    if (!inputs.device || !inputs.registry || !inputs.commands || !inputs.baseResources) {
        log = "StrandNeuralOnlineTrainer missing required device/registry/commands/baseResources";
        return makeError(Error::InvalidArgument);
    }
    if (device_ != inputs.device) {
        reset();
        ptSampleKernel_ = {};
        trainBwdKernel_ = {};
        adamWKernel_ = {};
        compiledHiddenDim_ = 0u;
        compiledHiddenLayers_ = 0u;
        device_ = inputs.device;
    }
    if (!device_->capabilities().cooperativeVectorTraining || !device_->capabilities().rayQuery) {
        log = "Online GPU fine-tuning requires VK_NV_cooperative_vector training and VK_KHR_ray_query";
        return makeError(Error::Unsupported);
    }

    const auto& baseData = inputs.baseResources->sourceData;
    if ((baseData.spec.hiddenDim != 16u && baseData.spec.hiddenDim != 32u && baseData.spec.hiddenDim != 64u) ||
        (baseData.spec.hiddenLayerCount != 2u && baseData.spec.hiddenLayerCount != 4u)) {
        log = "Online GPU fine-tuning supports 2x16, 2x32, and 4x64 MLP topologies";
        return makeError(Error::Unsupported);
    }

    if (auto r = ensureKernelsCompiled(baseData.spec.hiddenDim, baseData.spec.hiddenLayerCount, log); !r) {
        return r;
    }

    auto& commands = *inputs.commands;
    const uint32_t B = std::clamp(cfg.samplesPerStep, 1024u, 8192u);
    const uint32_t needCap = strand_neural_online::alignUpU32(B + (B >> 2u), 64u);
    const bool needAlloc = !allocated_ || (activeSpec_ != baseData.spec) || (samplesCapacity_ < needCap);
    bool didReset = false;

    if (needAlloc) {
        if (auto r = allocateBuffers(baseData, B, log); !r) { return r; }
        if (auto r = recordResetWeights(commands, baseData, log); !r) { return r; }
        resetSignature_ = inputs.resetSignature;
        lightingSignature_ = inputs.lightingSignature;
        didReset = true;
    } else if (cfg.resetRequested || resetSignature_ != inputs.resetSignature) {
        if (auto r = recordResetWeights(commands, baseData, log); !r) { return r; }
        resetSignature_ = inputs.resetSignature;
        lightingSignature_ = inputs.lightingSignature;
        didReset = true;
    }

    if (auto* frameCtx = RenderFrameContext::from(commands)) {
        frameCtx->retain(samplesBuf_);
        frameCtx->retain(counterBuf_);
        frameCtx->retain(baseWeightsBuf_);
        frameCtx->retain(masterWeightsBuf_);
        frameCtx->retain(adamMBuf_);
        frameCtx->retain(adamVBuf_);
        frameCtx->retain(gradsOptBuf_);
        frameCtx->retain(gradsRowBuf_);
        frameCtx->retain(weightsTrainOptBuf_);
        frameCtx->retain(weightsInferOptBuf_);
    }

    // Export adapted weights when requested and at least one previous step has completed on GPU.
    if (!cfg.exportPath.empty() && stepCount_ > 0u) {
        const bool reachedTarget = (cfg.targetSteps > 0u) && (stepCount_ >= cfg.targetSteps);
        const std::string exportKey = cfg.exportPath + "#" + std::to_string(reachedTarget ? cfg.targetSteps : stepCount_);
        if (reachedTarget && exportKey != lastExportedKey_) {
            if (auto r = exportAdaptedModel(std::filesystem::path(cfg.exportPath), log); !r) {
                return r;
            }
            lastExportedKey_ = exportKey;
        }
    }

    const bool reachedTarget = (cfg.targetSteps > 0u) && (stepCount_ >= cfg.targetSteps);
    if (cfg.paused || reachedTarget) {
        return {};
    }

    // View-diverse 8-slot fixed-anchor Voronoi Replay Ring Buffer
    const bool lightingChanged = !didReset && anchorCamValid_ && (lightingSignature_ != inputs.lightingSignature);
    if (lightingChanged) {
        replayMeta_.fill({});
        replayCursor_ = 0u;
    }

    const float kClusterCos = std::cos(40.0f * (std::numbers::pi_v<float> / 180.0f));
    uint32_t writeSlot = kStrandTrainReplaySlots;
    float bestClusterDot = kClusterCos;
    uint32_t firstEmptySlot = kStrandTrainReplaySlots;
    uint32_t nearestSlot = 0u;
    float nearestDot = -2.0f;
    for (uint32_t s = 0u; s < kStrandTrainReplaySlots; ++s) {
        if (!replayMeta_[s].valid) {
            if (firstEmptySlot == kStrandTrainReplaySlots) { firstEmptySlot = s; }
            continue;
        }
        const float d = strand_neural_online::dot3Arr(inputs.cameraForward, replayMeta_[s].camFwd);
        if (d >= bestClusterDot) {
            bestClusterDot = d;
            writeSlot = s;
        }
        if (d > nearestDot) {
            nearestDot = d;
            nearestSlot = s;
        }
    }
    bool claimedNewViewSlot = false;
    if (writeSlot == kStrandTrainReplaySlots) {
        writeSlot = (firstEmptySlot != kStrandTrainReplaySlots) ? firstEmptySlot : nearestSlot;
        claimedNewViewSlot = true;
    }

    bool triggerSoftRestart = false;
    if (!anchorCamValid_) {
        anchorCamFwd_ = inputs.cameraForward;
        lightingSignature_ = inputs.lightingSignature;
        anchorCamValid_ = true;
    } else if (lightingChanged) {
        lightingSignature_ = inputs.lightingSignature;
        anchorCamFwd_ = inputs.cameraForward;
        triggerSoftRestart = true;
    } else {
        const float cosShift = std::clamp(strand_neural_online::dot3Arr(inputs.cameraForward, anchorCamFwd_), -1.0f, 1.0f);
        const float shiftDeg = std::acos(cosShift) * (180.0f / std::numbers::pi_v<float>);
        if (shiftDeg >= 45.0f) {
            anchorCamFwd_ = inputs.cameraForward;
            if (claimedNewViewSlot || lrStep_ >= 160u) {
                triggerSoftRestart = true;
            }
        }
    }

    float mDecay = 1.0f;
    float vDecay = 1.0f;
    if (triggerSoftRestart && stepCount_ > 0u) {
        uint32_t validSlotsBefore = 0u;
        for (const auto& meta : replayMeta_) {
            if (meta.valid) { ++validSlotsBefore; }
        }
        if (lightingChanged || validSlotsBefore <= 2u) {
            lrStep_ = 10u;
        } else {
            lrStep_ = std::min(lrStep_, 90u);
        }
        adamMStep_ = 0u;
        adamVStep_ = std::min(adamVStep_, 24u);
        mDecay = 0.0f;
        vDecay = 0.25f;
    }

    const uint32_t slotStride = samplesCapacity_;
    const uint32_t nextStep = stepCount_ + 1u;
    const uint32_t nextLrStep = lrStep_ + 1u;
    const uint32_t nextAdamMStep = adamMStep_ + 1u;
    const uint32_t nextAdamVStep = adamVStep_ + 1u;

    if (claimedNewViewSlot || !replayMeta_[writeSlot].valid) {
        replayMeta_[writeSlot] = {true, inputs.cameraForward, inputs.keyLightDir, nextStep};
    } else {
        replayMeta_[writeSlot].lastStep = nextStep;
    }

    uint32_t replaySlot = writeSlot;
    for (uint32_t k = 0u; k < kStrandTrainReplaySlots; ++k) {
        const uint32_t cand = (replayCursor_ + k) % kStrandTrainReplaySlots;
        if (cand != writeSlot && replayMeta_[cand].valid) {
            replaySlot = cand;
            replayCursor_ = (cand + 1u) % kStrandTrainReplaySlots;
            break;
        }
    }
    const bool hasReplay = (replaySlot != writeSlot);

    // Pass A: Zero counter[writeSlot] + Stratified Bounce-0 LSS Path Tracing Sampler
    if (auto r = strand_neural_online::fillBufferU32Slot(commands, *counterBuf_, uint64_t(writeSlot) * sizeof(uint32_t), 0u); !r) {
        return r;
    }
    {
        ParameterWriter pw(*device_, *inputs.registry, RenderFrameContext::from(commands));
        StrandNeuralPtSampleParams pt = inputs.ptUniforms;
        pt.segmentsHot = pw.bufferSpan<StrandSegmentHot>(inputs.segmentsBuf, BufferRange{0, inputs.hotRegionBytes});
        pt.materials = pw.bufferSpan<SceneMaterialData>(inputs.materialsBuf);
        pt.frame = pw.bufferSpan<StrandFrame>(inputs.frameBuf);
        pt.records = pw.bufferSpan<StrandVisibilityRecord>(inputs.recordsBuf);
        if (inputs.domDepthBuf && inputs.domOpacityBuf) {
            pt.domDepth = pw.bufferSpan<uint32_t>(inputs.domDepthBuf);
            pt.domOpacity = pw.bufferSpan<uint32_t[4]>(inputs.domOpacityBuf);
        }
        if (inputs.envIrradianceShBuf && inputs.envPrefilteredBuf) {
            pt.envIrradianceSH = pw.bufferSpan<float[4]>(inputs.envIrradianceShBuf);
            pt.envPrefiltered = pw.bufferSpan<float[4]>(inputs.envPrefilteredBuf);
        }
        pt.outSamples = pw.bufferSpan<HairTrainSample>(samplesBuf_.get());
        pt.outCounter = pw.bufferSpan<uint32_t>(counterBuf_.get());
        pt.sceneTlas = pw.accelerationStructure(inputs.sceneTlas).value;
        pt.counts = pw.storageImageHandle(inputs.countsView);
        if (inputs.lssKeyView) { pt.lssKeyTex = pw.sampledImageHandle(inputs.lssKeyView); }
        if (inputs.lssAuxView) { pt.lssAuxTex = pw.sampledImageHandle(inputs.lssAuxView); }
        if (inputs.opaqueDomDepthView) { pt.opaqueDomDepth = pw.sampledImageHandle(inputs.opaqueDomDepthView); }
        if (inputs.opticalContextView) { pt.opticalContextLut = pw.sampledImageHandle(inputs.opticalContextView); }
        if (inputs.opticalVolumeMaskView) { pt.opticalVolumeMask = pw.sampledImageHandle(inputs.opticalVolumeMaskView); }
        if (inputs.envRadianceView) { pt.envRadiance = pw.sampledImageHandle(inputs.envRadianceView); }
        if (inputs.envPrefilteredView) { pt.envPrefilteredTex = pw.sampledImageHandle(inputs.envPrefilteredView); }
        pt.linearSampler = pw.samplerHandle({});
        pt.envSampler = inputs.envRadianceView
            ? pw.samplerHandle({.addressU = SamplerAddressMode::Repeat})
            : pt.linearSampler;
        pt.envPrefilteredSampler = (inputs.envPrefilteredView && inputs.hasEnvPrefilteredSampler)
            ? pw.samplerHandle(inputs.envPrefilteredSampler)
            : pt.linearSampler;
        pt.ptCounts[0] = B;
        pt.ptCounts[1] = slotStride;
        pt.ptCounts[2] = std::clamp(cfg.maxBounces, 8u, 32u);
        pt.ptMeta[0] = (inputs.frameIndex + 1u) * 1664525u + nextStep * 1013904223u;
        pt.ptMeta[1] = writeSlot;
        auto enc = pw.encode(pt, kStrandNeuralPtSampleABI);
        if (!enc) { return makeError(enc.error()); }
        if (auto r = ptSampleKernel_.dispatch(commands, *enc, (B + 63u) / 64u, 1u, 1u); !r) { return r; }
    }
    {
        MemoryBarrierDesc postA{
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        };
        if (auto r = commands.synchronize(BarrierDesc{.memory = {&postA, 1}}); !r) { return r; }
    }

    // Shared parameter packet for Pass B (StrandNeuralTrain) and Pass C2 (StrandNeuralAdamW)
    const float logitMin = (baseData.metadata.logitMin < baseData.metadata.logitMax) ? baseData.metadata.logitMin : -10.0f;
    const float logitMax = (baseData.metadata.logitMin < baseData.metadata.logitMax) ? baseData.metadata.logitMax : 6.0f;
    const float expShift = (baseData.metadata.outputBias > 0.01f) ? baseData.metadata.outputBias : 3.0f;
    const float wfCap = (baseData.metadata.outputScale > 0.1f) ? baseData.metadata.outputScale : 1.05f;
    const float lrBase = std::clamp(cfg.learningRate, 1e-6f, 1e-2f);
    const float lrMin = lrBase * (5.0f / 30.0f);
    const float anchor = std::clamp(cfg.anchorLambda, 0.0f, 1.0f);

    ParameterWriter trW(*device_, *inputs.registry, RenderFrameContext::from(commands));
    StrandNeuralTrainParams tr{};
    tr.samples = trW.bufferSpan<HairTrainSample>(samplesBuf_.get());
    tr.trainCounter = trW.bufferSpan<uint32_t>(counterBuf_.get());
    tr.baseWeightsFp32 = trW.buffer(baseWeightsBuf_.get());
    tr.gradsRowMajorFp32 = trW.buffer(gradsRowBuf_.get());
    tr.masterWeightsFp32 = trW.buffer(masterWeightsBuf_.get());
    tr.adamM = trW.buffer(adamMBuf_.get());
    tr.adamV = trW.buffer(adamVBuf_.get());
    tr.gradsTrainOptFp32 = trW.buffer(gradsOptBuf_.get());
    tr.weightsTrainOptFp16 = trW.buffer(weightsTrainOptBuf_.get());
    tr.weightsInferOptFp16 = trW.buffer(weightsInferOptBuf_.get());
    tr.weightsTrainOptRead = tr.weightsTrainOptFp16;
    for (uint32_t i = 0u; i < 4u; ++i) {
        tr.trainWeightOffsets0[i] = trainWeightOff0_[i];
        tr.trainWeightOffsets1[i] = trainWeightOff1_[i];
        tr.trainBiasOffsets0[i] = trainBiasOff0_[i];
        tr.trainBiasOffsets1[i] = trainBiasOff1_[i];
        tr.gradWeightOffsets0[i] = gradWeightOff0_[i];
        tr.gradWeightOffsets1[i] = gradWeightOff1_[i];
        tr.gradBiasOffsets0[i] = gradBiasOff0_[i];
        tr.gradBiasOffsets1[i] = gradBiasOff1_[i];
        tr.inferBiasOffsets0[i] = inferBiasOff0_[i];
        tr.inferBiasOffsets1[i] = inferBiasOff1_[i];
        tr.rowWeightOffsets0[i] = rowLayout_.weightOffsets0[i];
        tr.rowWeightOffsets1[i] = rowLayout_.weightOffsets1[i];
        tr.rowBiasOffsets0[i] = rowLayout_.biasOffsets0[i];
        tr.rowBiasOffsets1[i] = rowLayout_.biasOffsets1[i];
    }
    tr.decodeParams[0] = logitMin;
    tr.decodeParams[1] = logitMax;
    tr.decodeParams[2] = expShift;
    tr.decodeParams[3] = wfCap;
    tr.hyperParams[0] = 4.0f;
    tr.hyperParams[1] = lrBase;
    tr.hyperParams[2] = anchor;
    tr.hyperParams[3] = lrMin;
    tr.counts[0] = slotStride;
    tr.counts[1] = nextLrStep;
    tr.counts[2] = gradWeightRegionBytes_ / 4u;
    tr.counts[3] = rowLayout_.layerCount;
    tr.layerDims[0] = baseData.spec.inputDim;
    tr.layerDims[1] = baseData.spec.hiddenDim;
    tr.layerDims[2] = baseData.spec.outputDim;
    tr.layerDims[3] = rowLayout_.totalWeightCount;
    tr.replayParams[0] = writeSlot;
    tr.replayParams[1] = replaySlot;
    tr.replayParams[2] = nextAdamMStep;
    tr.replayParams[3] = nextAdamVStep;
    tr.adaptParams[0] = 1.0f;
    tr.adaptParams[1] = hasReplay ? 1.0f : 0.0f;
    tr.adaptParams[2] = mDecay;
    tr.adaptParams[3] = vDecay;

    auto trEnc = trW.encode(tr, kStrandNeuralTrainABI);
    if (!trEnc) { return makeError(trEnc.error()); }

    // Pass B: Slang Autodiff + Hardware Blackwell CoopVec Outer-Product Backward
    const uint32_t bwdThreads = hasReplay ? (slotStride * 2u) : slotStride;
    if (auto r = trainBwdKernel_.dispatch(commands, *trEnc, (bwdThreads + 63u) / 64u, 1u, 1u); !r) { return r; }
    if (auto r = cmdHairCoopVecConvertBarrier(commands, true); !r) { return r; }

    // Pass C1: Hardware CoopVec Matrix Convert (TrainingOptimal F32 Grads -> RowMajor F32 Grads)
    if (auto r = cmdConvertHairCoopVecMatrices(commands, gradConvertItems_); !r) { return r; }
    if (auto r = cmdHairCoopVecConvertBarrier(commands, false); !r) { return r; }

    // Pass C2: Decoupled Anchored FP32 AdamW + half2 Bias Sync + Full Grad Zero
    const uint32_t biasPairs = (rowLayout_.totalBiasCount + 1u) >> 1u;
    const uint32_t maxThreads = std::max({
        rowLayout_.totalWeightCount,
        gradWeightRegionBytes_ / 4u,
        biasPairs,
        1u});
    if (auto r = adamWKernel_.dispatch(commands, *trEnc, (maxThreads + 63u) / 64u, 1u, 1u); !r) { return r; }
    if (auto r = cmdHairCoopVecConvertBarrier(commands, true); !r) { return r; }

    // Pass D: Hardware CoopVec Dual Matrix Convert (Master RowMajor F32 -> TrainOpt F16 + InferOpt F16)
    if (auto r = cmdConvertHairCoopVecMatrices(commands, weightConvertItems_); !r) { return r; }
    if (auto r = cmdHairCoopVecConvertBarrier(commands, false); !r) { return r; }

    stepCount_ = nextStep;
    lrStep_ = nextLrStep;
    adamMStep_ = nextAdamMStep;
    adamVStep_ = nextAdamVStep;
    adaptedValid_ = true;
    lastLr_ = strand_neural_online::computeOnlineScheduleLr(nextLrStep, lrBase, lrMin);
    return {};
}

Result<> StrandNeuralOnlineTrainer::exportAdaptedModel(
    const std::filesystem::path& path, std::string& log)
{
    if (!allocated_ || !device_ || !masterWeightsBuf_ || rowLayout_.totalBytes == 0u) {
        log = "StrandNeuralOnlineTrainer::exportAdaptedModel: online trainer not initialized";
        return makeError(Error::InvalidArgument);
    }
    auto* graphics = device_->getQueue(QueueType::Graphics);
    if (!graphics) {
        log = "StrandNeuralOnlineTrainer::exportAdaptedModel requires a graphics queue";
        return makeError(Error::Unsupported);
    }
    if (auto r = device_->waitIdle(); !r) { return r; }

    const uint64_t copyBytes = rowLayout_.totalBytes;
    auto rbRes = device_->createBuffer(BufferDesc{
        .size = copyBytes,
        .usage = BufferUsageBits::TransferDestination,
        .memoryLocation = MemoryLocation::HostReadback,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute,
    });
    if (!rbRes || !*rbRes) {
        log = "StrandNeuralOnlineTrainer::exportAdaptedModel failed to allocate readback buffer";
        return makeError(rbRes ? Error::Failure : rbRes.error());
    }
    auto pool = device_->createCommandPool(*graphics);
    if (!pool) { return makeError(pool.error()); }
    auto cmd = (*pool)->createCommandBuffer();
    if (!cmd) { return makeError(cmd.error()); }
    if (auto r = (*cmd)->begin(); !r) { return r; }

    BufferBarrierDesc pre{
        .buffer = masterWeightsBuf_.get(),
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
        .range = {.offset = 0, .size = copyBytes},
    };
    if (auto r = (*cmd)->synchronize(BarrierDesc{.buffers = {&pre, 1}}); !r) { return r; }
    auto srcSlice = masterWeightsBuf_->slice({0, copyBytes});
    auto dstSlice = (*rbRes)->slice({0, copyBytes});
    if (!srcSlice || !dstSlice) { return makeError(Error::InvalidArgument); }
    if (auto r = (*cmd)->copyBuffer(*srcSlice, *dstSlice); !r) { return r; }
    BufferBarrierDesc post{
        .buffer = masterWeightsBuf_.get(),
        .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        .range = {.offset = 0, .size = copyBytes},
    };
    if (auto r = (*cmd)->synchronize(BarrierDesc{.buffers = {&post, 1}}); !r) { return r; }
    if (auto r = (*cmd)->end(); !r) { return r; }

    CommandBuffer* rawCmd = cmd->get();
    if (auto r = graphics->submit({.commandBuffers = {&rawCmd, 1}}); !r) { return r; }
    if (auto r = graphics->waitIdle(); !r) { return r; }

    (*rbRes)->invalidate({0, copyBytes});
    const void* mapped = (*rbRes)->map();
    if (!mapped) {
        log = "StrandNeuralOnlineTrainer::exportAdaptedModel failed to map readback buffer";
        return makeError(Error::Failure);
    }
    const auto* rawBytes = static_cast<const uint8_t*>(mapped);
    HairNeuralMlpData adapted = baseData_;
    for (uint32_t l = 0u; l < adapted.spec.layerCount; ++l) {
        auto& layer = adapted.layers[l];
        const uint32_t wOff = strand_neural_online::getOffsetByLayer(rowLayout_.weightOffsets0, rowLayout_.weightOffsets1, l);
        const uint32_t bOff = strand_neural_online::getOffsetByLayer(rowLayout_.biasOffsets0, rowLayout_.biasOffsets1, l);
        std::memcpy(layer.weights.data(), rawBytes + wOff, layer.weights.size() * sizeof(float));
        std::memcpy(layer.biases.data(), rawBytes + bOff, layer.biases.size() * sizeof(float));
    }
    (*rbRes)->unmap();

    auto saveRes = saveHairNeuralMlpFile(path, adapted, log);
    if (saveRes) {
        spdlog::info("[HairNeuralOnline] Exported adapted {}x{} MLP ({} steps) to '{}'",
            adapted.spec.hiddenLayerCount, adapted.spec.hiddenDim, stepCount_, path.string());
    }
    return saveRes;
}

} // namespace metallic::render
