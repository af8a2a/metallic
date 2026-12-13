#pragma once

#include "Runtime/Render/GAPI/RHIResult.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace metallic::render {

struct RigLogicJointOutput {
    std::string name;
    float tx = 0.0f;
    float ty = 0.0f;
    float tz = 0.0f;
    float rxDeg = 0.0f;
    float ryDeg = 0.0f;
    float rzDeg = 0.0f;
    float sx = 0.0f;
    float sy = 0.0f;
    float sz = 0.0f;
    int32_t boundBoneIndex = -1;
};

struct RigLogicBlendShapeBinding {
    uint16_t channelIndex = 0u;
    std::string name;
    int32_t boundMorphSliderIndex = -1;
};

struct RigLogicPsdCorrectiveRule {
    uint16_t psdBlendShapeChannel = 0u;
    uint16_t targetBlendShapeChannel = 0u;
    float weight = 0.0f;
};

struct RigLogicAnimatedMapChannel {
    uint16_t index = 0u;
    std::string name;
    float value = 0.0f;
};

struct RigLogicSummary {
    bool compiledWithOpenRigLogic = false;
    bool loaded = false;
    std::string dnaName;
    std::string dnaPath;
    std::string dbComplexity;
    uint16_t guiControlCount = 0u;
    uint16_t rawControlCount = 0u;
    uint16_t psdCount = 0u;
    uint16_t jointCount = 0u;
    uint16_t blendShapeChannelCount = 0u;
    uint16_t animatedMapCount = 0u;
    uint32_t psdCorrectiveRuleCount = 0u;
    float lastEvalMicroseconds = 0.0f;
};

class CharacterRigLogicEvaluator {
public:
    CharacterRigLogicEvaluator();
    ~CharacterRigLogicEvaluator();

    CharacterRigLogicEvaluator(const CharacterRigLogicEvaluator&) = delete;
    CharacterRigLogicEvaluator& operator=(const CharacterRigLogicEvaluator&) = delete;
    CharacterRigLogicEvaluator(CharacterRigLogicEvaluator&&) noexcept;
    CharacterRigLogicEvaluator& operator=(CharacterRigLogicEvaluator&&) noexcept;

    static bool isSupported();

    Result<> loadFromFile(const std::filesystem::path& dnaPath, std::string* outError = nullptr);
    void unload();

    bool loaded() const { return summary_.loaded; }
    const RigLogicSummary& summary() const { return summary_; }

    // Name tables for fast load-time binding and UI display
    const std::vector<std::string>& guiControlNames() const { return guiControlNames_; }
    const std::vector<std::string>& rawControlNames() const { return rawControlNames_; }
    const std::vector<RigLogicJointOutput>& jointOutputs() const { return jointOutputs_; }
    const std::vector<RigLogicBlendShapeBinding>& blendShapeBindings() const { return blendShapeBindings_; }
    const std::vector<RigLogicAnimatedMapChannel>& animatedMaps() const { return animatedMaps_; }
    std::span<const float> evaluatedBlendShapeWeights() const { return evaluatedBlendShapeWeights_; }
    std::span<const float> evaluatedPsdValues() const { return evaluatedPsdValues_; }

    int32_t findGuiControlIndex(std::string_view name) const;
    int32_t findRawControlIndex(std::string_view name) const;
    int32_t findBlendShapeChannelIndex(std::string_view name) const;

    // Bind DNA joints and blendshape channels to CharacterRigSubsystem indices once on rig load
    void bindJointIndex(uint16_t dnaJointIndex, int32_t rigBoneIndex);
    void bindBlendShapeSlider(uint16_t dnaChannelIndex, int32_t morphSliderIndex);

    // Per-frame evaluation API
    void resetGuiControls();
    void resetRawControls();
    void setGuiControl(uint16_t guiIndex, float value);
    void setRawControl(uint16_t rawIndex, float value);
    float getRawControl(uint16_t rawIndex) const;
    void mapGuiToRaw();
    void evaluate();

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;

    RigLogicSummary summary_{};
    bool rotationInRadians_ = false;
    float translationUnitScaleToMeters_ = 1.0f;

    std::vector<std::string> guiControlNames_;
    std::vector<std::string> rawControlNames_;
    std::unordered_map<std::string, uint16_t> guiNameToIndex_;
    std::unordered_map<std::string, uint16_t> rawNameToIndex_;
    std::unordered_map<std::string, uint16_t> blendShapeNameToIndex_;

    std::vector<RigLogicJointOutput> jointOutputs_;
    std::vector<RigLogicBlendShapeBinding> blendShapeBindings_;
    std::vector<RigLogicPsdCorrectiveRule> psdCorrectiveRules_;
    std::vector<RigLogicAnimatedMapChannel> animatedMaps_;
    std::vector<float> evaluatedBlendShapeWeights_;
    std::vector<float> evaluatedPsdValues_;
};

} // namespace metallic::render
