#pragma once

#include "Runtime/Render/Core/CharacterMotionMatching.h"
#include "Runtime/Render/Core/CharacterNeuralRuntime.h"

#include <json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace metallic::render {

// ============================================================================
// M6.3 Layer 1: LearnedMotionMatchingBackend (IMotionSynthesisBackend)
//
// Style- and gait-conditioned Learned Motion Matching (Orangeduck SIGGRAPH 2020)
// decoupled strictly over Layer-2 INeuralModelRuntime (default: AVX2/FMA
// SimdMlpRuntime; optional: ONNX Runtime via factory injection):
//   - Decompressor (68 -> 512 -> 512 -> 158): decodes 24 core XPMSSE bones
//     (6D rest-relative rotations + Root/COM/Pelvis local pos deltas + root vel
//      + foot contacts) directly into MotionSynthesisFrame::coreBoneLocalTrs!
//   - Stepper      (68 -> 384 -> 384 ->  59): smooth 60 Hz autoregressive rollout
//   - Projector    (36 -> 384 -> 384 ->  59): O(1) ~15 us manifold projection
//     triggering ozz SoA Dead Blending on gait/trajectory jumps, plus continuous
//     real-time 5-style neural morphing with zero clip cuts!
// ============================================================================

inline constexpr uint32_t kLmmFeatureDim = 27u;
inline constexpr uint32_t kLmmLatentDim = 32u;
inline constexpr uint32_t kLmmStyleDim = 5u;
inline constexpr uint32_t kLmmGaitDim = 4u;
inline constexpr uint32_t kLmmStateDim = kLmmFeatureDim + kLmmLatentDim; // 59
inline constexpr uint32_t kLmmDecompInDim = kLmmStateDim + kLmmStyleDim + kLmmGaitDim; // 68
inline constexpr uint32_t kLmmProjInDim = kLmmFeatureDim + kLmmStyleDim + kLmmGaitDim; // 36
inline constexpr uint32_t kLmmPoseOutDim = 24u * 6u + 3u * 3u + 3u + 2u; // 158

struct LearnedMotionMatchingConfig {
    CharacterMotionStyle preferredStyle = CharacterMotionStyle::Runway;
    bool useContinuousStyleMorph = false;
    std::array<float, kLmmStyleDim> styleWeights = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f}; // SQ, Runway, Goetia, Vanargand, Leviathan
    float trajectoryWeight = 1.35f;
    float poseWeight = 1.00f;
    float continuationBias = 0.32f;
    float searchIntervalSec = 0.10f;
    float manifoldAnchorRate = 0.14f;
};

struct LearnedMotionMatchingTelemetry {
    bool loaded = false;
    std::string runtimeName;
    std::string manifestPath;
    uint32_t totalWeightBytes = 0u;
    uint32_t trainingFrames = 0u;
    float trainedMeanRotErrDeg = 0.0f;
    float trainedMeanFootErrMm = 0.0f;
    float lastDecompUs = 0.0f;
    float lastStepperUs = 0.0f;
    float lastProjectorUs = 0.0f;
    float lastTotalEvalUs = 0.0f;
    float lastProjDistance = 0.0f;
    uint32_t projectionCount = 0u;
    uint32_t deadBlendCutCount = 0u;
    uint8_t activeGaitId = 0u;
    std::array<float, kLmmStyleDim> activeStyleWeights = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
};

static constexpr uint32_t kMclbMagic = 0x424C434Du; // "MCLB"
static constexpr uint32_t kMclbVersion = 1u;
static constexpr uint32_t kMclbHdrFlagHasClipMeta = 1u;

static constexpr uint8_t kMclbAncFlagForward    = 1u << 0; // |moveAngleDeg| <= 15 deg
static constexpr uint8_t kMclbAncFlagCurve      = 1u << 1; // clip.curveMode
static constexpr uint8_t kMclbAncFlagMirrored   = 1u << 2; // clip.mirrored
static constexpr uint8_t kMclbAncFlagTrueStrafe = 1u << 3; // authentic torso-forward strafe (SQ_8Way) or forward clip
static constexpr uint8_t kMclbAncFlagLowSwing   = 1u << 4; // near double-support / low foot clearance launch frame
static constexpr uint8_t kMclbAncFlagLooping    = 1u << 5; // closed looping clip ring

struct ManifoldAnchorEntry {
    uint8_t styleId = 0u;
    uint8_t gaitId = 0u;
    uint8_t flags = 0u;
    uint8_t clipId = 0u;
    std::array<float, kLmmStateDim> state{};
};

struct ManifoldClipRange {
    uint32_t start = 0u;
    uint32_t count = 0u;
    uint8_t styleId = 0u;
    uint8_t gaitId = 0u;
    uint8_t flags = 0u;
    bool valid = false;
};

struct MclbFileHeader {
    uint32_t magic = 0u;
    uint32_t version = 0u;
    uint32_t anchorCount = 0u;
    uint32_t stateDim = 0u;
    uint32_t metaOffset = 0u;
    uint32_t statesOffset = 0u;
    uint32_t totalBytes = 0u;
    uint32_t flags = 0u;
};
static_assert(sizeof(MclbFileHeader) == 32u, "MclbFileHeader must match Python exporter");

class LearnedMotionMatchingModelSet {
public:
    using RuntimeFactory = std::function<std::unique_ptr<INeuralModelRuntime>()>;

    bool isLoaded() const noexcept
    {
        return loaded_ && decompressor_ && stepper_ && projector_ &&
               decompressor_->isLoaded() && stepper_->isLoaded() && projector_->isLoaded();
    }

    bool loadFromManifest(
        const std::filesystem::path& manifestPath,
        std::string* outError = nullptr,
        RuntimeFactory factory = nullptr)
    {
        clear();
        std::ifstream in(manifestPath);
        if (!in.good()) {
            if (outError != nullptr) {
                *outError = "LearnedMM: cannot open manifest '" + manifestPath.string() + "'";
            }
            return false;
        }
        nlohmann::json j;
        try {
            in >> j;
        } catch (const std::exception& e) {
            if (outError != nullptr) {
                *outError = std::string("LearnedMM: invalid JSON manifest: ") + e.what();
            }
            return false;
        }

        if (!j.is_object() || j.value("schema", "") != "metallic.character.learned_mm" || j.value("version", 0) != 1) {
            if (outError != nullptr) {
                *outError = "LearnedMM: unsupported manifest schema/version in '" + manifestPath.string() + "'";
            }
            return false;
        }
        if (j.value("featureDim", 0u) != kLmmFeatureDim ||
            j.value("latentDim", 0u) != kLmmLatentDim ||
            j.value("styleDim", 0u) != kLmmStyleDim ||
            j.value("gaitDim", 0u) != kLmmGaitDim ||
            j.value("poseDim", 0u) != kLmmPoseOutDim) {
            if (outError != nullptr) {
                *outError = "LearnedMM: tensor dimension mismatch in manifest '" + manifestPath.string() + "'";
            }
            return false;
        }

        const auto baseDir = manifestPath.parent_path();
        const auto& models = j.at("models");
        const std::filesystem::path pDecomp = baseDir / models.at("decompressor").get<std::string>();
        const std::filesystem::path pStep   = baseDir / models.at("stepper").get<std::string>();
        const std::filesystem::path pProj   = baseDir / models.at("projector").get<std::string>();

        auto makeRt = [&]() -> std::unique_ptr<INeuralModelRuntime> {
            return factory ? factory() : createDefaultNeuralModelRuntime();
        };

        auto dRt = makeRt();
        auto sRt = makeRt();
        auto pRt = makeRt();
        std::string err;
        if (!dRt->load(pDecomp, &err) || !sRt->load(pStep, &err) || !pRt->load(pProj, &err)) {
            if (outError != nullptr) { *outError = err; }
            return false;
        }
        if (dRt->inputDim() != kLmmDecompInDim || dRt->outputDim() != kLmmPoseOutDim ||
            sRt->inputDim() != kLmmDecompInDim || sRt->outputDim() != kLmmStateDim ||
            pRt->inputDim() != kLmmProjInDim   || pRt->outputDim() != kLmmStateDim) {
            if (outError != nullptr) {
                *outError = "LearnedMM: model input/output dims do not match LMM v1 contract";
            }
            return false;
        }

        if (j.contains("featureMean") && j["featureMean"].is_array() && j["featureMean"].size() == kLmmFeatureDim &&
            j.contains("featureInvStd") && j["featureInvStd"].is_array() && j["featureInvStd"].size() == kLmmFeatureDim) {
            for (uint32_t i = 0u; i < kLmmFeatureDim; ++i) {
                featureMean_[i] = j["featureMean"][i].get<float>();
                featureInvStd_[i] = j["featureInvStd"][i].get<float>();
            }
        }
        sampleRateHz_ = std::clamp(j.value("sampleRateHz", 60.0f), 15.0f, 120.0f);
        latentBound_ = std::clamp(j.value("latentBound", 3.5f), 1.5f, 10.0f);

        if (j.contains("modelBytes") && j["modelBytes"].is_object()) {
            totalWeightBytes_ = j["modelBytes"].value("total", 0u);
        }
        if (j.contains("metrics") && j["metrics"].is_object()) {
            const auto& m = j["metrics"];
            trainingFrames_ = m.value("trainingFrames", 0u);
            trainedMeanRotErrDeg_ = m.value("decompressorMeanRotErrDeg", 0.0f);
            trainedMeanFootErrMm_ = m.value("decompressorMeanFootErrMm", 0.0f);
        }

        seedStates_.fill({});
        hasSeedState_.fill(false);
        if (j.contains("seedStates") && j["seedStates"].is_object()) {
            for (uint32_t si = 0u; si < kLmmStyleDim; ++si) {
                for (uint32_t gi = 0u; gi < kLmmGaitDim; ++gi) {
                    const std::string key = std::to_string(si) + "_" + std::to_string(gi);
                    if (j["seedStates"].contains(key) && j["seedStates"][key].is_array() &&
                        j["seedStates"][key].size() == kLmmStateDim) {
                        const size_t slot = size_t(si) * kLmmGaitDim + gi;
                        for (uint32_t k = 0u; k < kLmmStateDim; ++k) {
                            seedStates_[slot][k] = j["seedStates"][key][k].get<float>();
                        }
                        hasSeedState_[slot] = true;
                    }
                }
            }
        }

        decompressor_ = std::move(dRt);
        stepper_ = std::move(sRt);
        projector_ = std::move(pRt);
        allAnchors_.clear();
        for (auto& gVec : gaitAnchorIndices_) {
            gVec.clear();
        }
        for (auto& gVec : gaitForwardIndices_) {
            gVec.clear();
        }
        for (auto& gVec : gaitNonCurveIndices_) {
            gVec.clear();
        }
        clipRanges_.fill(ManifoldClipRange{});
        hasManifoldBank_ = false;
        hasManifoldClipMeta_ = false;
        if (models.contains("manifoldBank") && models["manifoldBank"].is_string()) {
            const std::filesystem::path pBank = baseDir / models["manifoldBank"].get<std::string>();
            (void)loadManifoldBank(pBank);
        }
        manifestPath_ = manifestPath;
        loaded_ = true;
        return true;
    }

    void clear()
    {
        loaded_ = false;
        decompressor_.reset();
        stepper_.reset();
        projector_.reset();
        allAnchors_.clear();
        for (auto& gVec : gaitAnchorIndices_) {
            gVec.clear();
        }
        for (auto& gVec : gaitForwardIndices_) {
            gVec.clear();
        }
        for (auto& gVec : gaitNonCurveIndices_) {
            gVec.clear();
        }
        clipRanges_.fill(ManifoldClipRange{});
        hasManifoldBank_ = false;
        hasManifoldClipMeta_ = false;
        manifestPath_.clear();
        totalWeightBytes_ = 0u;
        trainingFrames_ = 0u;
    }

    bool hasManifoldBank() const noexcept { return hasManifoldBank_; }
    bool hasManifoldClipMeta() const noexcept { return hasManifoldClipMeta_; }
    const std::vector<ManifoldAnchorEntry>& allAnchors() const noexcept { return allAnchors_; }

    const ManifoldClipRange& clipAnchorRange(uint8_t clipId) const noexcept
    {
        return clipRanges_[clipId];
    }

    const std::vector<uint32_t>& manifoldIndicesForQuery(uint32_t gaitId, bool strafeMode) const noexcept
    {
        const uint32_t g = resolveAvailableGait(gaitId);
        if (hasManifoldClipMeta_) {
            if (!strafeMode && !gaitForwardIndices_[g].empty()) {
                return gaitForwardIndices_[g];
            }
            if (strafeMode && !gaitNonCurveIndices_[g].empty()) {
                return gaitNonCurveIndices_[g];
            }
        }
        return gaitAnchorIndices_[g];
    }

    uint32_t resolveAvailableGait(uint32_t gaitId) const noexcept
    {
        const uint32_t g = std::min(gaitId, kLmmGaitDim - 1u);
        if (!gaitAnchorIndices_[g].empty()) {
            return g;
        }
        for (uint32_t alt = g; alt > 0u; --alt) {
            if (!gaitAnchorIndices_[alt - 1u].empty()) {
                return alt - 1u;
            }
        }
        return 0u;
    }

    const INeuralModelRuntime* decompressor() const noexcept { return decompressor_.get(); }
    const INeuralModelRuntime* stepper() const noexcept { return stepper_.get(); }
    const INeuralModelRuntime* projector() const noexcept { return projector_.get(); }
    const std::filesystem::path& manifestPath() const noexcept { return manifestPath_; }
    float sampleRateHz() const noexcept { return sampleRateHz_; }
    float latentBound() const noexcept { return latentBound_; }
    uint32_t totalWeightBytes() const noexcept { return totalWeightBytes_; }
    uint32_t trainingFrames() const noexcept { return trainingFrames_; }
    float trainedMeanRotErrDeg() const noexcept { return trainedMeanRotErrDeg_; }
    float trainedMeanFootErrMm() const noexcept { return trainedMeanFootErrMm_; }
    const std::array<float, kLmmFeatureDim>& featureMean() const noexcept { return featureMean_; }
    const std::array<float, kLmmFeatureDim>& featureInvStd() const noexcept { return featureInvStd_; }

    bool getSeedState(uint32_t styleId, uint32_t gaitId, std::array<float, kLmmStateDim>& outState) const noexcept
    {
        const uint32_t s = std::min(styleId, kLmmStyleDim - 1u);
        const uint32_t g = std::min(gaitId, kLmmGaitDim - 1u);
        const size_t slot = size_t(s) * kLmmGaitDim + g;
        if (hasSeedState_[slot]) {
            outState = seedStates_[slot];
            return true;
        }
        // Fallback: same gait from style 0 or 1
        for (uint32_t altS = 0u; altS < kLmmStyleDim; ++altS) {
            const size_t altSlot = size_t(altS) * kLmmGaitDim + g;
            if (hasSeedState_[altSlot]) {
                outState = seedStates_[altSlot];
                return true;
            }
        }
        return false;
    }

private:
    bool loaded_ = false;
    std::unique_ptr<INeuralModelRuntime> decompressor_;
    std::unique_ptr<INeuralModelRuntime> stepper_;
    std::unique_ptr<INeuralModelRuntime> projector_;
    std::filesystem::path manifestPath_;
    float sampleRateHz_ = 60.0f;
    float latentBound_ = 3.5f;
    uint32_t totalWeightBytes_ = 0u;
    uint32_t trainingFrames_ = 0u;
    float trainedMeanRotErrDeg_ = 0.0f;
    float trainedMeanFootErrMm_ = 0.0f;
    std::array<float, kLmmFeatureDim> featureMean_{};
    std::array<float, kLmmFeatureDim> featureInvStd_{};
    std::array<std::array<float, kLmmStateDim>, kLmmStyleDim * kLmmGaitDim> seedStates_{};
    std::array<bool, kLmmStyleDim * kLmmGaitDim> hasSeedState_{};
    std::vector<ManifoldAnchorEntry> allAnchors_{};
    std::array<std::vector<uint32_t>, kLmmGaitDim> gaitAnchorIndices_{};
    std::array<std::vector<uint32_t>, kLmmGaitDim> gaitForwardIndices_{};
    std::array<std::vector<uint32_t>, kLmmGaitDim> gaitNonCurveIndices_{};
    std::array<ManifoldClipRange, 256u> clipRanges_{};
    bool hasManifoldBank_ = false;
    bool hasManifoldClipMeta_ = false;

    bool loadManifoldBank(const std::filesystem::path& bankPath)
    {
        std::ifstream in(bankPath, std::ios::binary | std::ios::ate);
        if (!in.good()) {
            return false;
        }
        const std::streamsize fileSz = in.tellg();
        if (fileSz < static_cast<std::streamsize>(sizeof(MclbFileHeader))) {
            return false;
        }
        std::vector<uint8_t> bytes(static_cast<size_t>(fileSz));
        in.seekg(0, std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(bytes.data()), fileSz)) {
            return false;
        }
        MclbFileHeader hdr{};
        std::memcpy(&hdr, bytes.data(), sizeof(hdr));
        if (hdr.magic != kMclbMagic || hdr.version != kMclbVersion ||
            hdr.stateDim != kLmmStateDim || hdr.anchorCount == 0u) {
            return false;
        }
        const size_t metaBytes = static_cast<size_t>(hdr.anchorCount) * 4u;
        const size_t statesBytes = static_cast<size_t>(hdr.anchorCount) * kLmmStateDim * sizeof(float);
        if (static_cast<size_t>(hdr.metaOffset) + metaBytes > bytes.size() ||
            static_cast<size_t>(hdr.statesOffset) + statesBytes > bytes.size()) {
            return false;
        }
        const uint8_t* metaPtr = bytes.data() + hdr.metaOffset;
        const float* statePtr = reinterpret_cast<const float*>(bytes.data() + hdr.statesOffset);
        hasManifoldClipMeta_ = (hdr.flags & kMclbHdrFlagHasClipMeta) != 0u;
        allAnchors_.reserve(hdr.anchorCount);
        for (uint32_t i = 0u; i < hdr.anchorCount; ++i) {
            const uint8_t sid = std::min<uint8_t>(metaPtr[i * 4u + 0u], static_cast<uint8_t>(kLmmStyleDim - 1u));
            const uint8_t gid = std::min<uint8_t>(metaPtr[i * 4u + 1u], static_cast<uint8_t>(kLmmGaitDim - 1u));
            const uint8_t flg = hasManifoldClipMeta_ ? metaPtr[i * 4u + 2u] : (kMclbAncFlagForward | kMclbAncFlagTrueStrafe);
            const uint8_t cid = hasManifoldClipMeta_ ? metaPtr[i * 4u + 3u] : 0u;
            ManifoldAnchorEntry e{};
            e.styleId = sid;
            e.gaitId = gid;
            e.flags = flg;
            e.clipId = cid;
            std::memcpy(e.state.data(), statePtr + static_cast<size_t>(i) * kLmmStateDim, kLmmStateDim * sizeof(float));
            const uint32_t idx = static_cast<uint32_t>(allAnchors_.size());
            allAnchors_.push_back(e);
            gaitAnchorIndices_[gid].push_back(idx);
            if ((flg & kMclbAncFlagCurve) == 0u) {
                gaitNonCurveIndices_[gid].push_back(idx);
                if ((flg & kMclbAncFlagForward) != 0u) {
                    gaitForwardIndices_[gid].push_back(idx);
                }
            }
            if (hasManifoldClipMeta_) {
                auto& cr = clipRanges_[cid];
                if (!cr.valid) {
                    cr.start = idx;
                    cr.count = 1u;
                    cr.styleId = sid;
                    cr.gaitId = gid;
                    cr.flags = flg;
                    cr.valid = true;
                } else if (idx == cr.start + cr.count) {
                    ++cr.count;
                }
            }
        }
        hasManifoldBank_ = !allAnchors_.empty();
        return hasManifoldBank_;
    }
};

class LearnedMotionMatchingBackend final : public IMotionSynthesisBackend {
public:
    LearnedMotionMatchingBackend() = default;
    explicit LearnedMotionMatchingBackend(std::shared_ptr<const LearnedMotionMatchingModelSet> modelSet)
        : models_(std::move(modelSet))
    {
        reset();
    }

    void setModelSet(std::shared_ptr<const LearnedMotionMatchingModelSet> modelSet)
    {
        models_ = std::move(modelSet);
        reset();
    }

    void setCoreSkeletonBinding(
        std::span<const uint16_t> rigBoneIndices,
        std::span<const AnimDecomposedTrs> restLocalTrs)
    {
        const size_t count = std::min<size_t>({rigBoneIndices.size(), restLocalTrs.size(), kMotionCoreBoneCount});
        coreCount_ = count;
        for (size_t i = 0u; i < count; ++i) {
            coreRigIndices_[i] = rigBoneIndices[i];
            coreRestTrs_[i] = restLocalTrs[i];
            coreRestTrs_[i].rot = animQuatNormalize(coreRestTrs_[i].rot);
            outCoreTrs_[i] = coreRestTrs_[i];
        }
    }

    LearnedMotionMatchingConfig& config() noexcept { return cfg_; }
    const LearnedMotionMatchingConfig& config() const noexcept { return cfg_; }
    const LearnedMotionMatchingTelemetry& telemetry() const noexcept { return telemetry_; }

    const char* name() const override { return "M6.3 Learned Motion Matching (Neural LMM)"; }
    CharacterMotionBackendKind kind() const override { return CharacterMotionBackendKind::LearnedMotionMatching; }
    bool isReady() const override { return models_ && models_->isLoaded() && coreCount_ == kMotionCoreBoneCount; }

    void reset() override
    {
        initialized_ = false;
        state_.fill(0.0f);
        searchTimerSec_ = 0.0f;
        cutCooldownSec_ = 0.0f;
        stepCommitTimerSec_ = 0.0f;
        lastGait_ = CharacterMotionGait::Idle;
        lastStrafeMode_ = false;
        lastDominantStyle_ = 1u;
        borrowedStyleId_ = 1u;
        activeClipId_ = 0u;
        activeAnchorGaitId_ = 0u;
        activeAnchorFlags_ = 0u;
        hasActiveAnchorClip_ = false;
        lastProjSegLocal_ = 0u;
        activeStyleVec_ = resolveNormalizedStyleWeights();
        telemetry_ = LearnedMotionMatchingTelemetry{};
        if (models_ && models_->isLoaded()) {
            telemetry_.loaded = true;
            telemetry_.runtimeName = models_->decompressor()->runtimeName();
            telemetry_.manifestPath = models_->manifestPath().string();
            telemetry_.totalWeightBytes = models_->totalWeightBytes();
            telemetry_.trainingFrames = models_->trainingFrames();
            telemetry_.trainedMeanRotErrDeg = models_->trainedMeanRotErrDeg();
            telemetry_.trainedMeanFootErrMm = models_->trainedMeanFootErrMm();
        }
    }

    bool step(const MotionControlQuery& query, MotionSynthesisFrame& outFrame) override
    {
        if (!isReady()) {
            return false;
        }
        const auto totalT0 = std::chrono::steady_clock::now();

        if (query.resetState) {
            reset();
        }
        const float dt = std::clamp(query.dtSeconds, 0.0f, 0.1f);
        searchTimerSec_ += dt;
        cutCooldownSec_ = std::max(0.0f, cutCooldownSec_ - dt);
        stepCommitTimerSec_ = std::max(0.0f, stepCommitTimerSec_ - dt);

        // 1. Resolve continuous 5-D style vector & 4-D gait vector (with M6.2 micro-tap step commitment!)
        std::array<float, kLmmStyleDim> styleVec = resolveNormalizedStyleWeights();
        uint32_t dominantStyle = 1u;
        for (uint32_t i = 0u; i < kLmmStyleDim; ++i) {
            if (styleVec[i] > styleVec[dominantStyle]) {
                dominantStyle = i;
            }
        }

        CharacterMotionGait effGait = query.gait;
        const bool wasIdle = (lastGait_ == CharacterMotionGait::Idle);
        if (wasIdle && (effGait == CharacterMotionGait::Walk || effGait == CharacterMotionGait::Run)) {
            stepCommitTimerSec_ = 0.34f;
        } else if (effGait == CharacterMotionGait::Idle && stepCommitTimerSec_ > 0.0f) {
            // Complete single committed step cleanly on brief key tap before returning to Idle
            effGait = CharacterMotionGait::Walk;
        } else if (effGait == CharacterMotionGait::Idle) {
            stepCommitTimerSec_ = 0.0f;
        }
        const uint32_t gaitId = std::min<uint32_t>(static_cast<uint32_t>(effGait), kLmmGaitDim - 1u);
        std::array<float, kLmmGaitDim> gaitVec{};
        gaitVec[gaitId] = 1.0f;

        // 2. Build raw 27-D query feature vector matching AnnieMotionDB verbatim
        std::array<float, kLmmFeatureDim> queryRaw{};
        for (size_t i = 0u; i < kMotionTrajectoryHorizonCount; ++i) {
            queryRaw[2u * i + 0u] = query.futurePosXZ[i].x;
            queryRaw[2u * i + 1u] = query.futurePosXZ[i].y;
            queryRaw[6u + 2u * i + 0u] = query.futureFacingXZ[i].x;
            queryRaw[6u + 2u * i + 1u] = query.futureFacingXZ[i].y;
        }
        queryRaw[12] = query.leftFootPosLocal.x;
        queryRaw[13] = query.leftFootPosLocal.y;
        queryRaw[14] = query.leftFootPosLocal.z;
        queryRaw[15] = query.rightFootPosLocal.x;
        queryRaw[16] = query.rightFootPosLocal.y;
        queryRaw[17] = query.rightFootPosLocal.z;
        queryRaw[18] = query.leftFootVelLocal.x;
        queryRaw[19] = query.leftFootVelLocal.y;
        queryRaw[20] = query.leftFootVelLocal.z;
        queryRaw[21] = query.rightFootVelLocal.x;
        queryRaw[22] = query.rightFootVelLocal.y;
        queryRaw[23] = query.rightFootVelLocal.z;
        queryRaw[24] = query.hipVelLocal.x;
        queryRaw[25] = query.hipVelLocal.y;
        queryRaw[26] = query.hipVelLocal.z;

        // If committing a micro-tap step while desired speed dropped to 0, keep gentle forward trajectory cue
        if (stepCommitTimerSec_ > 0.0f && query.desiredSpeedMps < 0.08f && effGait == CharacterMotionGait::Walk) {
            for (size_t i = 0u; i < kMotionTrajectoryHorizonCount; ++i) {
                const float h = kMotionTrajectoryHorizonSec[i];
                queryRaw[2u * i + 0u] = 0.0f;
                queryRaw[2u * i + 1u] = std::max(queryRaw[2u * i + 1u], 0.95f * h);
                queryRaw[6u + 2u * i + 0u] = 0.0f;
                queryRaw[6u + 2u * i + 1u] = 1.0f;
            }
            queryRaw[26] = std::max(queryRaw[26], 0.85f);
        }

        // Active target neural style conditioning vector:
        // - In Continuous 5-Style Morph mode: exact user convex blend across all 5 styles.
        // - In Discrete Style mode: uses the matched manifold anchor's style (allows seamless SQ 8-Way
        //   authentic torso-forward directional borrowing during Strafe Lock-On or Sprint fallback!).
        // activeStyleVec_ smoothly damps toward target between cuts so there is NEVER a 1-frame style snap!
        auto computeTargetStyleVec = [&](uint32_t discreteSid) -> std::array<float, kLmmStyleDim> {
            if (cfg_.useContinuousStyleMorph) {
                return styleVec;
            }
            std::array<float, kLmmStyleDim> sw{};
            sw[std::min<uint32_t>(discreteSid, kLmmStyleDim - 1u)] = 1.0f;
            return sw;
        };

        // 3. Advance continuous neural state via Stepper (60 Hz delta scaled cleanly by dt & true DB nominal speed)
        float stepperUs = 0.0f;
        if (initialized_ && dt > 1e-5f) {
            std::array<float, kLmmDecompInDim> stepIn{};
            std::array<float, kLmmStateDim> deltaOut{};
            std::copy(state_.begin(), state_.end(), stepIn.begin());
            std::copy(activeStyleVec_.begin(), activeStyleVec_.end(), stepIn.begin() + kLmmStateDim);
            std::copy(gaitVec.begin(), gaitVec.end(), stepIn.begin() + kLmmStateDim + kLmmStyleDim);

            const auto tS0 = std::chrono::steady_clock::now();
            models_->stepper()->forward(stepIn, deltaOut);
            stepperUs = std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - tS0).count();

            // Modulate step cadence against true AnnieMotionDB nominal clip speeds (Walk=1.06, Run=3.10, Sprint=3.85 m/s)
            float cadenceScale = 1.0f;
            if (effGait == CharacterMotionGait::Walk) {
                cadenceScale = std::clamp(query.simSpeedMps / 1.06f, 0.78f, 1.32f);
            } else if (effGait == CharacterMotionGait::Run) {
                cadenceScale = std::clamp(query.simSpeedMps / 3.10f, 0.76f, 1.32f);
            } else if (effGait == CharacterMotionGait::Sprint) {
                cadenceScale = std::clamp(query.simSpeedMps / 3.85f, 0.80f, 1.25f);
            }
            const float stepMult = std::clamp(dt * models_->sampleRateHz() * cadenceScale, 0.0f, 1.35f);
            const float zBound = models_->latentBound();
            for (uint32_t k = 0u; k < kLmmStateDim; ++k) {
                state_[k] += deltaOut[k] * stepMult;
                if (k >= kLmmFeatureDim) {
                    state_[k] = std::clamp(state_[k], -zBound, zBound);
                } else {
                    state_[k] = std::clamp(state_[k], -6.0f, 6.0f);
                }
            }
        }

        // 4. Mode-Aware On-Manifold Projection (Free Play = forward non-curve only; Strafe = authentic 8-way non-curve)
        const bool gaitChanged = (initialized_ && effGait != lastGait_);
        const bool strafeChanged = (initialized_ && query.strafeMode != lastStrafeMode_);
        const bool discreteStyleSwitched = (initialized_ && !cfg_.useContinuousStyleMorph && dominantStyle != lastDominantStyle_);
        const bool morphDominantSwitched = (initialized_ && cfg_.useContinuousStyleMorph && dominantStyle != lastDominantStyle_);
        const bool urgentProject = !initialized_ || query.resetState || gaitChanged || strafeChanged ||
            query.forceResearch || discreteStyleSwitched || morphDominantSwitched;
        const float cadence = std::clamp(cfg_.searchIntervalSec, 0.016f, 0.25f);
        const bool runProjector = urgentProject || (searchTimerSec_ >= cadence);

        float projectorUs = 0.0f;
        bool triggeredCut = false;
        const bool startingFromIdle = (!initialized_ || (wasIdle && effGait != CharacterMotionGait::Idle));
        const bool stoppingToIdle = (initialized_ && !wasIdle && effGait == CharacterMotionGait::Idle);

        if (runProjector) {
            searchTimerSec_ = 0.0f;
            const auto tP0 = std::chrono::steady_clock::now();
            ++telemetry_.projectionCount;

            if (models_->hasManifoldBank()) {
                const auto& fMean = models_->featureMean();
                const auto& fInvStd = models_->featureInvStd();
                std::array<float, kLmmFeatureDim> qNorm{};
                for (uint32_t k = 0u; k < kLmmFeatureDim; ++k) {
                    const float v = queryRaw[k];
                    qNorm[k] = std::isfinite(v) ? ((v - fMean[k]) * fInvStd[k]) : 0.0f;
                }

                // Horizon & pose weights matching ClassicMotionMatchingBackend verbatim!
                const float wTraj = std::clamp(cfg_.trajectoryWeight, 0.2f, 3.5f);
                const float wPose = std::clamp(cfg_.poseWeight, 0.2f, 3.5f);
                std::array<float, kLmmFeatureDim> wSq{};
                const float wP0 = wTraj * 1.40f;
                const float wP1 = wTraj * 1.25f;
                const float wP2 = wTraj * 1.10f;
                wSq[0] = wSq[1] = wP0 * wP0;
                wSq[2] = wSq[3] = wP1 * wP1;
                wSq[4] = wSq[5] = wP2 * wP2;
                const float wFace = wTraj * (query.strafeMode ? 1.65f : 1.40f);
                for (uint32_t k = 6u; k < 12u; ++k) { wSq[k] = wFace * wFace; }

                // On Idle -> Moving: match live standing foot positions (12..17) gently while ignoring 0 foot velocity (18..23)
                // so launch starts cleanly from current foot placement rather than popping a knee into mid-air!
                // During ongoing locomotion: match live target trajectory (0..11, 24..26) paired with internal neural
                // gait phase (state_[12..23]) so post-IK foot-locking never drags phase!
                std::array<float, kLmmFeatureDim> qSearch = qNorm;
                if (startingFromIdle) {
                    const float wLaunchPos = wPose * 0.55f;
                    const float wLaunchHip = wPose * 0.35f;
                    for (uint32_t k = 12u; k < 18u; ++k) { wSq[k] = wLaunchPos * wLaunchPos; }
                    for (uint32_t k = 18u; k < 24u; ++k) { wSq[k] = 0.0f; }
                    for (uint32_t k = 24u; k < 27u; ++k) { wSq[k] = wLaunchHip * wLaunchHip; }
                } else {
                    if (initialized_ && effGait != CharacterMotionGait::Idle) {
                        for (uint32_t k = 12u; k < 24u; ++k) {
                            qSearch[k] = state_[k];
                        }
                    }
                    const float wFPos = wPose * 0.72f;
                    const float wFVel = wPose * 0.90f;
                    const float wHVel = wPose * 1.15f;
                    for (uint32_t k = 12u; k < 18u; ++k) { wSq[k] = wFPos * wFPos; }
                    for (uint32_t k = 18u; k < 24u; ++k) { wSq[k] = wFVel * wFVel; }
                    for (uint32_t k = 24u; k < 27u; ++k) { wSq[k] = wHVel * wHVel; }
                }

                // In Strafe Lock-On, detect off-axis / sideways / backward movement (> 28 deg from +Z) so
                // authentic torso-forward SQ_8Way directional clips beat synthetic 90-deg body-rotated clips!
                const float qMoveMag = std::hypot(queryRaw[4], queryRaw[5]);
                const float qMoveAngDeg = (qMoveMag > 0.05f)
                    ? (std::abs(std::atan2(queryRaw[4], queryRaw[5])) * (180.0f / kMotionPi))
                    : 0.0f;
                const bool offAxisStrafe = query.strafeMode && (effGait != CharacterMotionGait::Idle) && (qMoveAngDeg > 28.0f);

                const bool preferAnyStyle = (!cfg_.useContinuousStyleMorph && cfg_.preferredStyle == CharacterMotionStyle::AutoAll);
                const uint32_t resolvedGait = models_->resolveAvailableGait(gaitId);
                const bool styleMatchesPref = cfg_.useContinuousStyleMorph || preferAnyStyle ||
                    (resolvedGait == 3u) || (borrowedStyleId_ == dominantStyle);

                // Check if our currently rolling clip is already strictly valid for the active gait, mode & style
                const bool activeClipModeOk = hasActiveAnchorClip_ &&
                    (activeAnchorGaitId_ == resolvedGait) &&
                    ((activeAnchorFlags_ & kMclbAncFlagCurve) == 0u) &&
                    (query.strafeMode || (effGait == CharacterMotionGait::Idle) || ((activeAnchorFlags_ & kMclbAncFlagForward) != 0u)) &&
                    (query.strafeMode || styleMatchesPref);

                // In Free Play steady locomotion (!strafeMode, same gait, valid forward clip, discrete style unchanged),
                // bRoot_ handles all turning smoothly (M6.2.5 TDM+Inertia) while Stepper + 60 Hz orthogonal projection
                // keep the forward limit cycle silky smooth — ZERO bogus mid-turn cuts!
                const bool steadyFreePlaySkipCut = initialized_ &&
                    !query.strafeMode &&
                    !gaitChanged &&
                    !strafeChanged &&
                    !discreteStyleSwitched &&
                    !morphDominantSwitched &&
                    activeClipModeOk &&
                    (effGait != CharacterMotionGait::Idle);

                const float nonPrefPenBase = offAxisStrafe ? 0.0f : (query.strafeMode ? 0.28f : 0.65f);

                const auto& allAnchors = models_->allAnchors();
                const auto& candIndices = models_->manifoldIndicesForQuery(gaitId, query.strafeMode);

                // Current rollout direction on XZ for anti-mirror-flutter check
                const float curFx = state_[4];
                const float curFz = state_[5];
                const float curFLen = std::hypot(curFx, curFz);

                size_t bestIdx = 0u;
                float bestCostSq = std::numeric_limits<float>::max();
                if (!steadyFreePlaySkipCut && !candIndices.empty()) {
                    for (const uint32_t ai : candIndices) {
                        const auto& a = allAnchors[ai];
                        float cSq = 0.0f;
                        for (uint32_t k = 0u; k < kLmmFeatureDim; ++k) {
                            const float d = a.state[k] - qSearch[k];
                            cSq += wSq[k] * d * d;
                        }
                        // Style preference (free authentic SQ_8Way borrowing during off-axis Strafe Lock-On!)
                        float styPen = 0.0f;
                        if (offAxisStrafe) {
                            if ((a.flags & kMclbAncFlagTrueStrafe) == 0u) {
                                styPen = 1.65f; // Strongly avoid synthetic 90-deg body-rotated non-SQ strafe clips
                            }
                        } else if (cfg_.useContinuousStyleMorph) {
                            styPen = (1.0f - styleVec[a.styleId]) * 0.45f;
                        } else if (!preferAnyStyle && a.styleId != dominantStyle) {
                            styPen = nonPrefPenBase;
                        }
                        cSq += (styPen * styPen) * static_cast<float>(kLmmFeatureDim);

                        // Prefer smooth double-support / low-swing launch anchors on Idle -> Walk/Run
                        if (startingFromIdle && (a.flags & kMclbAncFlagLowSwing) == 0u) {
                            cSq += (0.24f * 0.24f) * static_cast<float>(kLmmFeatureDim);
                        }

                        // Anti-mirror-flutter guard: never swap X <-> X_Mir mid-stride when heading & style match!
                        if (hasActiveAnchorClip_ && !startingFromIdle &&
                            a.clipId != activeClipId_ &&
                            a.styleId == borrowedStyleId_ &&
                            a.gaitId == activeAnchorGaitId_ &&
                            ((a.flags & kMclbAncFlagMirrored) != (activeAnchorFlags_ & kMclbAncFlagMirrored))) {
                            const float aLen = std::hypot(a.state[4], a.state[5]);
                            const float dirDot = (curFLen > 0.1f && aLen > 0.1f)
                                ? ((curFx * a.state[4] + curFz * a.state[5]) / (curFLen * aLen))
                                : 1.0f;
                            if (dirDot > 0.85f) {
                                cSq += (1.35f * 1.35f) * static_cast<float>(kLmmFeatureDim);
                            }
                        }

                        if (cSq < bestCostSq) {
                            bestCostSq = cSq;
                            bestIdx = ai;
                        }
                    }
                }

                projectorUs = std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - tP0).count();
                if (!steadyFreePlaySkipCut && !candIndices.empty()) {
                    const auto& bestAnc = allAnchors[bestIdx];
                    const float bestCost = std::sqrt(bestCostSq / static_cast<float>(kLmmFeatureDim));
                    telemetry_.lastProjDistance = bestCost;

                    if (!initialized_) {
                        state_ = bestAnc.state;
                        borrowedStyleId_ = bestAnc.styleId;
                        activeClipId_ = bestAnc.clipId;
                        activeAnchorGaitId_ = bestAnc.gaitId;
                        activeAnchorFlags_ = bestAnc.flags;
                        hasActiveAnchorClip_ = models_->hasManifoldClipMeta();
                        lastProjSegLocal_ = 0u;
                        activeStyleVec_ = computeTargetStyleVec(borrowedStyleId_);
                        initialized_ = true;
                    } else if (morphDominantSwitched && !gaitChanged && !strafeChanged && activeClipModeOk) {
                        // Continuous 5-style morphing: smoothly re-target stabilization ring to new dominant style
                        // with ZERO hard cut — Decompressor + gentle orthogonal pull morph seamlessly!
                        activeClipId_ = bestAnc.clipId;
                        activeAnchorGaitId_ = bestAnc.gaitId;
                        activeAnchorFlags_ = bestAnc.flags;
                        borrowedStyleId_ = bestAnc.styleId;
                        hasActiveAnchorClip_ = models_->hasManifoldClipMeta();
                        lastProjSegLocal_ = 0u;
                    } else {
                        // Horizon-weighted trajectory error (0..11) for clean Strafe directional switching
                        float curTrajSq = 0.0f;
                        float ancTrajSq = 0.0f;
                        float wTrajNormSum = 0.0f;
                        for (uint32_t k = 0u; k < 12u; ++k) {
                            const float dc = state_[k] - qNorm[k];
                            const float da = bestAnc.state[k] - qNorm[k];
                            curTrajSq += wSq[k] * dc * dc;
                            ancTrajSq += wSq[k] * da * da;
                            wTrajNormSum += wSq[k];
                        }
                        const float invW = (wTrajNormSum > 1e-4f) ? (1.0f / wTrajNormSum) : (1.0f / 12.0f);
                        const float curTrajErr = std::sqrt(curTrajSq * invW);
                        const float ancTrajErr = std::sqrt(ancTrajSq * invW);
                        const float cutMargin = 0.26f + 0.45f * std::clamp(cfg_.continuationBias, 0.0f, 0.85f);

                        const bool differentClip = (!hasActiveAnchorClip_ || bestAnc.clipId != activeClipId_);
                        const bool needModeRepair = !activeClipModeOk;
                        const bool strafeDirCut = query.strafeMode && differentClip && cutCooldownSec_ <= 0.0f &&
                            ((query.forceResearch && (ancTrajErr + 0.16f < curTrajErr)) ||
                             (ancTrajErr + cutMargin < curTrajErr));

                        const bool doHardJump =
                            gaitChanged ||
                            discreteStyleSwitched ||
                            needModeRepair ||
                            (strafeChanged && differentClip) ||
                            strafeDirCut;

                        if (doHardJump) {
                            state_ = bestAnc.state;
                            borrowedStyleId_ = bestAnc.styleId;
                            activeClipId_ = bestAnc.clipId;
                            activeAnchorGaitId_ = bestAnc.gaitId;
                            activeAnchorFlags_ = bestAnc.flags;
                            hasActiveAnchorClip_ = models_->hasManifoldClipMeta();
                            lastProjSegLocal_ = 0u;
                            // Update style cleanly INSIDE the DeadBlend cut so momentum-preserving DeadBlend hides any jump!
                            activeStyleVec_ = computeTargetStyleVec(borrowedStyleId_);
                            triggeredCut = true;
                            cutCooldownSec_ = 0.26f;
                            ++telemetry_.deadBlendCutCount;
                        }
                        // Non-cut frames: NEVER teleport borrowedStyleId_ or apply chunky 16 Hz jumps!
                        // Smooth 60 Hz orthogonal projection below keeps state_ locked cleanly onto activeClipId_.
                    }
                }
            } else {
                // Fallback: pure MLP Projector when manifold.mclmb.bin is not present
                std::array<float, kLmmProjInDim> projIn{};
                std::array<float, kLmmStateDim> projOut{};
                std::copy(queryRaw.begin(), queryRaw.end(), projIn.begin());
                std::copy(styleVec.begin(), styleVec.end(), projIn.begin() + kLmmFeatureDim);
                std::copy(gaitVec.begin(), gaitVec.end(), projIn.begin() + kLmmFeatureDim + kLmmStyleDim);

                models_->projector()->forward(projIn, projOut);
                projectorUs = std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - tP0).count();

                const float zBound = models_->latentBound();
                for (uint32_t k = kLmmFeatureDim; k < kLmmStateDim; ++k) {
                    projOut[k] = std::clamp(projOut[k], -zBound, zBound);
                }
                    if (!initialized_) {
                        state_ = projOut;
                        borrowedStyleId_ = dominantStyle;
                        activeStyleVec_ = computeTargetStyleVec(borrowedStyleId_);
                        initialized_ = true;
                        telemetry_.lastProjDistance = 0.0f;
                    } else {
                        const float wTraj = std::clamp(cfg_.trajectoryWeight, 0.2f, 3.5f);
                        const float wPose = std::clamp(cfg_.poseWeight, 0.2f, 3.5f);
                        float distSq = 0.0f;
                        for (uint32_t k = 0u; k < 12u; ++k) {
                            const float d = projOut[k] - state_[k];
                            distSq += (wTraj * wTraj) * d * d;
                        }
                        for (uint32_t k = 12u; k < kLmmFeatureDim; ++k) {
                            const float d = projOut[k] - state_[k];
                            distSq += (wPose * wPose) * d * d;
                        }
                        const float projDist = std::sqrt(distSq / static_cast<float>(kLmmFeatureDim));
                        telemetry_.lastProjDistance = projDist;
                        const float cutThreshold = 0.85f + 2.40f * std::clamp(cfg_.continuationBias, 0.0f, 0.85f);
                        if (gaitChanged || strafeChanged || discreteStyleSwitched ||
                            (query.forceResearch && cutCooldownSec_ <= 0.0f) ||
                            (projDist > cutThreshold && cutCooldownSec_ <= 0.0f)) {
                            state_ = projOut;
                            borrowedStyleId_ = dominantStyle;
                            activeStyleVec_ = computeTargetStyleVec(borrowedStyleId_);
                            triggeredCut = true;
                            cutCooldownSec_ = 0.26f;
                            ++telemetry_.deadBlendCutCount;
                        } else {
                            const float aTraj = std::clamp(cfg_.manifoldAnchorRate * 1.40f, 0.04f, 0.42f);
                            for (uint32_t k = 0u; k < 12u; ++k) {
                                state_[k] += (projOut[k] - state_[k]) * aTraj;
                            }
                        }
                    }
            }
        }

        // 4.5. Smooth 60 Hz Per-Frame Style Damping & Orthogonal Piecewise-Linear Manifold Stabilization
        // Eliminates both 16 Hz discrete anchor judder and 10 Hz phase-quantization sawtooth while
        // preventing any long-horizon (30s+) Stepper drift perpendicular to the active clip's limit cycle!
        if (initialized_ && dt > 1e-5f) {
            const std::array<float, kLmmStyleDim> targetStyleVec = computeTargetStyleVec(borrowedStyleId_);
            if (!triggeredCut) {
                const float styleTau = cfg_.useContinuousStyleMorph ? 0.055f : 0.14f;
                const float sAlpha = 1.0f - std::exp(-dt / styleTau);
                float sumW = 0.0f;
                for (uint32_t i = 0u; i < kLmmStyleDim; ++i) {
                    activeStyleVec_[i] += (targetStyleVec[i] - activeStyleVec_[i]) * sAlpha;
                    activeStyleVec_[i] = std::max(0.0f, activeStyleVec_[i]);
                    sumW += activeStyleVec_[i];
                }
                if (sumW > 1e-4f) {
                    const float invSum = 1.0f / sumW;
                    for (float& v : activeStyleVec_) { v *= invSum; }
                } else {
                    activeStyleVec_ = targetStyleVec;
                }
            }

            if (!triggeredCut && hasActiveAnchorClip_ && models_->hasManifoldBank()) {
                const auto& cr = models_->clipAnchorRange(activeClipId_);
                if (cr.valid && cr.count >= 2u) {
                    const auto& allAnchors = models_->allAnchors();
                    const bool isLoop = (cr.flags & kMclbAncFlagLooping) != 0u;
                    const uint32_t segCount = isLoop ? cr.count : (cr.count - 1u);

                    uint32_t bestSeg = 0u;
                    float bestT = 0.0f;
                    float bestDistSq = std::numeric_limits<float>::max();

                    auto evalSegment = [&](uint32_t sIdx) {
                        const uint32_t idxA = cr.start + sIdx;
                        const uint32_t idxB = cr.start + ((sIdx + 1u < cr.count) ? (sIdx + 1u) : 0u);
                        const auto& a = allAnchors[idxA].state;
                        const auto& b = allAnchors[idxB].state;
                        float lenSq = 0.0f;
                        float dotVal = 0.0f;
                        for (uint32_t k = 0u; k < kLmmStateDim; ++k) {
                            const float ab = b[k] - a[k];
                            lenSq += ab * ab;
                            dotVal += (state_[k] - a[k]) * ab;
                        }
                        const float t = (lenSq > 1e-6f) ? std::clamp(dotVal / lenSq, 0.0f, 1.0f) : 0.0f;
                        float dSq = 0.0f;
                        for (uint32_t k = 0u; k < kLmmStateDim; ++k) {
                            const float diff = state_[k] - (a[k] + (b[k] - a[k]) * t);
                            dSq += diff * diff;
                        }
                        if (dSq < bestDistSq) {
                            bestDistSq = dSq;
                            bestSeg = sIdx;
                            bestT = t;
                        }
                    };

                    if (segCount <= 32u) {
                        for (uint32_t s = 0u; s < segCount; ++s) {
                            evalSegment(s);
                        }
                    } else {
                        // Long Idle clips: scan local window around lastSeg first, fallback to coarse full scan if far
                        const uint32_t center = std::min(lastProjSegLocal_, segCount - 1u);
                        for (int32_t off = -5; off <= 8; ++off) {
                            int32_t s = static_cast<int32_t>(center) + off;
                            if (isLoop) {
                                s %= static_cast<int32_t>(segCount);
                                if (s < 0) { s += static_cast<int32_t>(segCount); }
                            } else {
                                s = std::clamp(s, 0, static_cast<int32_t>(segCount) - 1);
                            }
                            evalSegment(static_cast<uint32_t>(s));
                        }
                        if (bestDistSq > 18.0f) {
                            for (uint32_t s = 0u; s < segCount; s += 2u) {
                                evalSegment(s);
                            }
                        }
                    }
                    lastProjSegLocal_ = bestSeg;

                    const uint32_t idxA = cr.start + bestSeg;
                    const uint32_t idxB = cr.start + ((bestSeg + 1u < cr.count) ? (bestSeg + 1u) : 0u);
                    const auto& a = allAnchors[idxA].state;
                    const auto& b = allAnchors[idxB].state;
                    // Continuous frame-rate-independent orthogonal radial pull (~6%/frame at 60Hz, softer during mixed morph)
                    const float morphScale = cfg_.useContinuousStyleMorph ? 0.65f : 1.0f;
                    const float pullRate = 3.8f * morphScale * std::clamp(cfg_.manifoldAnchorRate / 0.14f, 0.25f, 2.5f);
                    const float alphaFrame = 1.0f - std::exp(-dt * pullRate);
                    for (uint32_t k = 0u; k < kLmmStateDim; ++k) {
                        const float projPt = a[k] + (b[k] - a[k]) * bestT;
                        state_[k] += (projPt - state_[k]) * alphaFrame;
                    }
                }
            }
        }
        lastGait_ = effGait;
        lastStrafeMode_ = query.strafeMode;
        lastDominantStyle_ = dominantStyle;

        // 5. Decode 24 core XPMSSE bone transforms directly via Decompressor!
        std::array<float, kLmmDecompInDim> decompIn{};
        std::array<float, kLmmPoseOutDim> poseOut{};
        std::copy(state_.begin(), state_.end(), decompIn.begin());
        std::copy(activeStyleVec_.begin(), activeStyleVec_.end(), decompIn.begin() + kLmmStateDim);
        std::copy(gaitVec.begin(), gaitVec.end(), decompIn.begin() + kLmmStateDim + kLmmStyleDim);

        const auto tD0 = std::chrono::steady_clock::now();
        models_->decompressor()->forward(decompIn, poseOut);
        const float decompUs = std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - tD0).count();

        // Reconstruct absolute local TRS for all 24 core bones (keep Root bone 0 at exact restLocal so
        // Stage 3.8 applies clean world root position/yaw without double-transform!)
        outCoreTrs_[0] = coreRestTrs_[0];
        for (size_t bi = 1u; bi < coreCount_; ++bi) {
            const AnimQuat qDelta = animRot6DToQuat(&poseOut[bi * 6u]);
            outCoreTrs_[bi].rot = animQuatNormalize(animQuatMul(coreRestTrs_[bi].rot, qDelta));
            outCoreTrs_[bi].pos = coreRestTrs_[bi].pos;
            if (bi < 3u) {
                const size_t pOff = 144u + bi * 3u;
                // Clamp COM/Pelvis local delta to physiological metric bounds
                outCoreTrs_[bi].pos.x += std::clamp(poseOut[pOff + 0u], -0.45f, 0.45f);
                outCoreTrs_[bi].pos.y += std::clamp(poseOut[pOff + 1u], -0.45f, 0.45f);
                outCoreTrs_[bi].pos.z += std::clamp(poseOut[pOff + 2u], -0.45f, 0.45f);
            }
            outCoreTrs_[bi].scale = coreRestTrs_[bi].scale;
        }

        const float totalUs = std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - totalT0).count();

        // Update telemetry
        telemetry_.loaded = true;
        telemetry_.lastDecompUs = decompUs;
        telemetry_.lastStepperUs = stepperUs;
        telemetry_.lastProjectorUs = projectorUs;
        telemetry_.lastTotalEvalUs = totalUs;
        telemetry_.activeGaitId = static_cast<uint8_t>(gaitId);
        telemetry_.activeStyleWeights = activeStyleVec_;

        // Fill uniform MotionSynthesisFrame (Mode B: direct core-bone TRS!)
        outFrame = MotionSynthesisFrame{};
        outFrame.recommendedState = (effGait == CharacterMotionGait::Idle)
            ? CharacterAnimStateId::Idle
            : ((effGait == CharacterMotionGait::Walk) ? CharacterAnimStateId::Walk : CharacterAnimStateId::Run);
        outFrame.selectedClipId = UINT32_MAX;
        outFrame.selectedClipLoop = true;
        outFrame.recommendedPlaybackSpeed = 1.0f;
        outFrame.writesDirectCorePose = true;
        outFrame.coreBoneIndices = std::span<const uint16_t>(coreRigIndices_.data(), coreCount_);
        outFrame.coreBoneLocalTrs = std::span<const AnimDecomposedTrs>(outCoreTrs_.data(), coreCount_);
        outFrame.rootDeltaLocalPos = float3(poseOut[153] * dt, 0.0f, poseOut[154] * dt);
        outFrame.rootDeltaYawRad = poseOut[155] * dt;
        outFrame.footContactProb = float2(
            std::clamp(poseOut[156], 0.0f, 1.0f),
            std::clamp(poseOut[157], 0.0f, 1.0f));
        outFrame.poseCutTriggered = triggeredCut;
        if (stoppingToIdle) {
            outFrame.suggestedBlendHalflifeSec = 0.155f;
        } else if (startingFromIdle) {
            outFrame.suggestedBlendHalflifeSec = 0.135f;
        } else if (effGait >= CharacterMotionGait::Run) {
            outFrame.suggestedBlendHalflifeSec = 0.105f;
        } else {
            outFrame.suggestedBlendHalflifeSec = 0.130f;
        }
        outFrame.backendTag = "LearnedMM";
        outFrame.matchCost = telemetry_.lastProjDistance;
        outFrame.evalMicros = totalUs;
        outFrame.activeClusterOrClipId = dominantStyle * 10u + gaitId;
        return true;
    }

private:
    std::array<float, kLmmStyleDim> resolveNormalizedStyleWeights() const noexcept
    {
        std::array<float, kLmmStyleDim> w{};
        if (cfg_.useContinuousStyleMorph) {
            float sum = 0.0f;
            for (uint32_t i = 0u; i < kLmmStyleDim; ++i) {
                w[i] = std::max(0.0f, cfg_.styleWeights[i]);
                sum += w[i];
            }
            if (sum > 1e-4f) {
                const float inv = 1.0f / sum;
                for (float& v : w) { v *= inv; }
                return w;
            }
        }
        // Derive clean one-hot style from CharacterMotionStyle (AutoAll defaults to balanced Runway)
        uint32_t sid = 1u;
        if (cfg_.preferredStyle != CharacterMotionStyle::AutoAll) {
            sid = std::min<uint32_t>(static_cast<uint32_t>(cfg_.preferredStyle) - 1u, kLmmStyleDim - 1u);
        }
        w[sid] = 1.0f;
        return w;
    }

    std::shared_ptr<const LearnedMotionMatchingModelSet> models_;
    LearnedMotionMatchingConfig cfg_{};
    LearnedMotionMatchingTelemetry telemetry_{};

    size_t coreCount_ = 0u;
    std::array<uint16_t, kMotionCoreBoneCount> coreRigIndices_{};
    std::array<AnimDecomposedTrs, kMotionCoreBoneCount> coreRestTrs_{};
    std::array<AnimDecomposedTrs, kMotionCoreBoneCount> outCoreTrs_{};

    bool initialized_ = false;
    std::array<float, kLmmStateDim> state_{};
    float searchTimerSec_ = 0.0f;
    float cutCooldownSec_ = 0.0f;
    float stepCommitTimerSec_ = 0.0f;
    CharacterMotionGait lastGait_ = CharacterMotionGait::Idle;
    bool lastStrafeMode_ = false;
    uint32_t lastDominantStyle_ = 1u;
    uint32_t borrowedStyleId_ = 1u;
    uint8_t activeClipId_ = 0u;
    uint8_t activeAnchorGaitId_ = 0u;
    uint8_t activeAnchorFlags_ = 0u;
    bool hasActiveAnchorClip_ = false;
    uint32_t lastProjSegLocal_ = 0u;
    std::array<float, kLmmStyleDim> activeStyleVec_ = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
};

} // namespace metallic::render
