#pragma once

#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/StrandNeuralTrainParameters.h"
#include "Runtime/Render/HairNeuralResources.h"

#include <array>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace metallic::render {

struct StrandNeuralOnlineTrainConfig {
    bool enabled = false;
    bool paused = false;
    bool useAdaptedWeights = true;
    bool resetRequested = false;
    uint32_t samplesPerStep = 4096u;
    uint32_t maxBounces = 20u;
    uint32_t targetSteps = 0u; // 0 = unlimited continuous adaptation
    float learningRate = 3e-4f;
    float anchorLambda = 1e-3f;
    std::string exportPath;
};

struct StrandNeuralOnlineTrainFrameInputs {
    Device* device = nullptr;
    ResourceRegistry* registry = nullptr;
    CommandBuffer* commands = nullptr;
    const HairNeuralResources* baseResources = nullptr;
    uint64_t resetSignature = 0ull;
    uint64_t lightingSignature = 0ull;
    std::array<float, 3> cameraForward{0.0f, 0.0f, -1.0f};
    std::array<float, 3> keyLightDir{0.0f, 1.0f, 0.0f};
    uint32_t frameIndex = 0u;

    // Raw resources registered cleanly on Pass A's own ParameterWriter
    Buffer* segmentsBuf = nullptr;
    uint64_t hotRegionBytes = 0ull;
    Buffer* materialsBuf = nullptr;
    Buffer* frameBuf = nullptr;
    Buffer* recordsBuf = nullptr;
    Buffer* domDepthBuf = nullptr;
    Buffer* domOpacityBuf = nullptr;
    Buffer* envIrradianceShBuf = nullptr;
    Buffer* envPrefilteredBuf = nullptr;
    RayTracingAccelerationStructure* sceneTlas = nullptr;
    TextureView* countsView = nullptr;
    TextureView* lssKeyView = nullptr;
    TextureView* lssAuxView = nullptr;
    TextureView* opaqueDomDepthView = nullptr;
    TextureView* opticalContextView = nullptr;
    TextureView* opticalVolumeMaskView = nullptr;
    TextureView* envRadianceView = nullptr;
    TextureView* envPrefilteredView = nullptr;
    SamplerDesc envPrefilteredSampler{};
    bool hasEnvPrefilteredSampler = false;

    // Uniform payload fields (handles overwritten by Pass A ParameterWriter)
    StrandNeuralPtSampleParams ptUniforms{};
};

// §11 Full-GPU Zero-Readback Online Hair Neural Fine-Tuning
// (Stratified Bounce-0 LSS PT Sampler -> Slang 2026 CoopVec Autodiff -> Hardware Matrix Convert
//  -> Decoupled Anchored FP32 AdamW -> Dual FP16 TrainOpt/InferOpt Sync + 8-Slot Voronoi Replay).
// Strictly lazy-allocated: consumes 0 MB VRAM and 0.000 ms GPU time until enabled.
class StrandNeuralOnlineTrainer final {
public:
    StrandNeuralOnlineTrainer() = default;
    ~StrandNeuralOnlineTrainer() = default;

    StrandNeuralOnlineTrainer(const StrandNeuralOnlineTrainer&) = delete;
    StrandNeuralOnlineTrainer& operator=(const StrandNeuralOnlineTrainer&) = delete;

    void reset();

    [[nodiscard]] Result<> execute(
        const StrandNeuralOnlineTrainConfig& cfg,
        const StrandNeuralOnlineTrainFrameInputs& inputs,
        std::string& log);

    [[nodiscard]] Result<> exportAdaptedModel(
        const std::filesystem::path& path,
        std::string& log);

    bool allocated() const { return allocated_; }
    bool hasAdaptedWeights() const { return allocated_ && adaptedValid_ && weightsInferOptBuf_ != nullptr; }
    Buffer* adaptedInferWeightBuffer() const { return weightsInferOptBuf_.get(); }
    const std::array<uint32_t, 4>& inferWeightOffsets0() const { return inferWeightOff0_; }
    const std::array<uint32_t, 4>& inferWeightOffsets1() const { return inferWeightOff1_; }
    const std::array<uint32_t, 4>& inferBiasOffsets0() const { return inferBiasOff0_; }
    const std::array<uint32_t, 4>& inferBiasOffsets1() const { return inferBiasOff1_; }
    uint32_t stepCount() const { return stepCount_; }
    float lastLearningRate() const { return lastLr_; }

private:
    struct RowMajorLayout {
        uint32_t layerCount = 0u;
        uint32_t totalWeightCount = 0u;
        uint32_t totalBiasCount = 0u;
        uint32_t totalWeightBytes = 0u;
        uint32_t totalBytes = 0u;
        std::array<uint32_t, 4> weightOffsets0{};
        std::array<uint32_t, 4> weightOffsets1{};
        std::array<uint32_t, 4> biasOffsets0{};
        std::array<uint32_t, 4> biasOffsets1{};
    };

    struct ReplaySlotMeta {
        bool valid = false;
        std::array<float, 3> camFwd{0.0f, 0.0f, -1.0f};
        std::array<float, 3> keyDir{0.0f, 1.0f, 0.0f};
        uint32_t lastStep = 0u;
    };

    [[nodiscard]] Result<> ensureKernelsCompiled(uint32_t hiddenDim, uint32_t hiddenLayers, std::string& log);
    [[nodiscard]] Result<> allocateBuffers(
        const HairNeuralMlpData& baseData, uint32_t samplesPerStep, std::string& log);
    [[nodiscard]] Result<> recordResetWeights(
        CommandBuffer& commands, const HairNeuralMlpData& baseData, std::string& log);

    Device* device_ = nullptr;
    bool allocated_ = false;
    bool adaptedValid_ = false;
    HairNeuralMlpSpec activeSpec_{};
    HairNeuralMlpData baseData_{};
    uint32_t samplesCapacity_ = 0u;
    uint64_t resetSignature_ = 0ull;
    uint64_t lightingSignature_ = 0ull;
    bool anchorCamValid_ = false;
    std::array<float, 3> anchorCamFwd_{0.0f, 0.0f, -1.0f};

    uint32_t stepCount_ = 0u;
    uint32_t lrStep_ = 0u;
    uint32_t adamMStep_ = 0u;
    uint32_t adamVStep_ = 0u;
    uint32_t replayCursor_ = 0u;
    float lastLr_ = 0.0f;
    std::string lastExportedKey_;
    std::array<ReplaySlotMeta, kStrandTrainReplaySlots> replayMeta_{};

    ComputeKernel ptSampleKernel_;
    ComputeKernel trainBwdKernel_;
    ComputeKernel adamWKernel_;
    uint32_t compiledHiddenDim_ = 0u;
    uint32_t compiledHiddenLayers_ = 0u;

    RowMajorLayout rowLayout_{};
    std::array<uint32_t, 4> trainWeightOff0_{};
    std::array<uint32_t, 4> trainWeightOff1_{};
    std::array<uint32_t, 4> trainBiasOff0_{};
    std::array<uint32_t, 4> trainBiasOff1_{};
    std::array<uint32_t, 4> gradWeightOff0_{};
    std::array<uint32_t, 4> gradWeightOff1_{};
    std::array<uint32_t, 4> gradBiasOff0_{};
    std::array<uint32_t, 4> gradBiasOff1_{};
    std::array<uint32_t, 4> inferWeightOff0_{};
    std::array<uint32_t, 4> inferWeightOff1_{};
    std::array<uint32_t, 4> inferBiasOff0_{};
    std::array<uint32_t, 4> inferBiasOff1_{};
    uint32_t weightsTrainTotalBytes_ = 0u;
    uint32_t gradWeightRegionBytes_ = 0u;
    uint32_t gradTotalBytes_ = 0u;
    uint32_t weightsInferTotalBytes_ = 0u;

    std::shared_ptr<Buffer> samplesBuf_;
    std::shared_ptr<Buffer> counterBuf_;
    std::shared_ptr<Buffer> baseWeightsBuf_;
    std::shared_ptr<Buffer> masterWeightsBuf_;
    std::shared_ptr<Buffer> adamMBuf_;
    std::shared_ptr<Buffer> adamVBuf_;
    std::shared_ptr<Buffer> gradsOptBuf_;
    std::shared_ptr<Buffer> gradsRowBuf_;
    std::shared_ptr<Buffer> weightsTrainOptBuf_;
    std::shared_ptr<Buffer> weightsInferOptBuf_;

    std::vector<HairCoopVecMatrixConvertItem> gradConvertItems_;
    std::vector<HairCoopVecMatrixConvertItem> weightConvertItems_;
};

} // namespace metallic::render
