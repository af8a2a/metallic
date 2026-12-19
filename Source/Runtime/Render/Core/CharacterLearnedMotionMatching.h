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
        manifestPath_.clear();
        totalWeightBytes_ = 0u;
        trainingFrames_ = 0u;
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

        // 3. Advance continuous neural state via Stepper (60 Hz delta scaled cleanly by dt)
        float stepperUs = 0.0f;
        if (initialized_ && dt > 1e-5f) {
            std::array<float, kLmmDecompInDim> stepIn{};
            std::array<float, kLmmStateDim> deltaOut{};
            std::copy(state_.begin(), state_.end(), stepIn.begin());
            std::copy(styleVec.begin(), styleVec.end(), stepIn.begin() + kLmmStateDim);
            std::copy(gaitVec.begin(), gaitVec.end(), stepIn.begin() + kLmmStateDim + kLmmStyleDim);

            const auto tS0 = std::chrono::steady_clock::now();
            models_->stepper()->forward(stepIn, deltaOut);
            stepperUs = std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - tS0).count();

            // Modulate step cadence smoothly on Walk/Run to track live simulation speed vs nominal
            float cadenceScale = 1.0f;
            if (effGait == CharacterMotionGait::Walk) {
                cadenceScale = std::clamp(query.simSpeedMps / 1.10f, 0.78f, 1.32f);
            } else if (effGait == CharacterMotionGait::Run) {
                cadenceScale = std::clamp(query.simSpeedMps / 2.60f, 0.78f, 1.32f);
            } else if (effGait == CharacterMotionGait::Sprint) {
                cadenceScale = std::clamp(query.simSpeedMps / 3.75f, 0.82f, 1.25f);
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

        // 4. O(1) Manifold Projection via Projector (on init, gait change, sharp stick cut, or search cadence)
        const bool gaitChanged = (initialized_ && effGait != lastGait_);
        const bool strafeChanged = (initialized_ && query.strafeMode != lastStrafeMode_);
        const bool discreteStyleSwitched = (initialized_ && !cfg_.useContinuousStyleMorph && dominantStyle != lastDominantStyle_);
        const bool urgentProject = !initialized_ || query.resetState || gaitChanged || strafeChanged ||
            query.forceResearch || discreteStyleSwitched;
        const float cadence = std::clamp(cfg_.searchIntervalSec, 0.016f, 0.25f);
        const bool runProjector = urgentProject || (searchTimerSec_ >= cadence);

        float projectorUs = 0.0f;
        bool triggeredCut = false;
        if (runProjector) {
            searchTimerSec_ = 0.0f;
            std::array<float, kLmmProjInDim> projIn{};
            std::array<float, kLmmStateDim> projOut{};
            std::copy(queryRaw.begin(), queryRaw.end(), projIn.begin());
            std::copy(styleVec.begin(), styleVec.end(), projIn.begin() + kLmmFeatureDim);
            std::copy(gaitVec.begin(), gaitVec.end(), projIn.begin() + kLmmFeatureDim + kLmmStyleDim);

            const auto tP0 = std::chrono::steady_clock::now();
            models_->projector()->forward(projIn, projOut);
            projectorUs = std::chrono::duration<float, std::micro>(std::chrono::steady_clock::now() - tP0).count();
            ++telemetry_.projectionCount;

            // Clamp projected latent cleanly inside trained manifold radius
            const float zBound = models_->latentBound();
            for (uint32_t k = kLmmFeatureDim; k < kLmmStateDim; ++k) {
                projOut[k] = std::clamp(projOut[k], -zBound, zBound);
            }

            if (!initialized_) {
                state_ = projOut;
                initialized_ = true;
                telemetry_.lastProjDistance = 0.0f;
            } else {
                // Weighted standardized distance between current rollout state and projected manifold query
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
                const bool doHardJump =
                    gaitChanged ||
                    strafeChanged ||
                    (query.forceResearch && cutCooldownSec_ <= 0.0f) ||
                    (discreteStyleSwitched && cutCooldownSec_ <= 0.0f) ||
                    (projDist > cutThreshold && cutCooldownSec_ <= 0.0f);

                if (doHardJump) {
                    state_ = projOut;
                    triggeredCut = true;
                    cutCooldownSec_ = 0.22f;
                    ++telemetry_.deadBlendCutCount;
                } else {
                    // Continuous gentle manifold anchoring:
                    // Keep trajectory channels (0..11) smoothly aligned to live user steering, while preserving
                    // full periodic gait limit-cycle amplitude and directional responsiveness in pose/latent (12..58).
                    const float aTraj = std::clamp(cfg_.manifoldAnchorRate * 1.40f, 0.04f, 0.42f);
                    const float aPose = (effGait == CharacterMotionGait::Idle)
                        ? std::clamp(cfg_.manifoldAnchorRate * 0.65f, 0.03f, 0.22f)
                        : std::clamp(cfg_.manifoldAnchorRate * 0.42f, 0.025f, 0.12f);
                    for (uint32_t k = 0u; k < 12u; ++k) {
                        state_[k] += (projOut[k] - state_[k]) * aTraj;
                    }
                    for (uint32_t k = 12u; k < kLmmStateDim; ++k) {
                        state_[k] += (projOut[k] - state_[k]) * aPose;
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
        std::copy(styleVec.begin(), styleVec.end(), decompIn.begin() + kLmmStateDim);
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
        telemetry_.activeStyleWeights = styleVec;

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
        outFrame.suggestedBlendHalflifeSec = (effGait >= CharacterMotionGait::Run) ? 0.095f : 0.125f;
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
};

} // namespace metallic::render
