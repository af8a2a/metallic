#include "Runtime/Render/Core/CharacterRigLogicEvaluator.h"

#include <json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>

#if defined(METALLIC_HAS_OPENRIGLOGIC) && METALLIC_HAS_OPENRIGLOGIC
#include <dna/BinaryStreamReader.h>
#include <dna/Configuration.h>
#include <pma/ScopedPtr.h>
#include <pma/resources/AlignedMemoryResource.h>
#include <riglogic/RigLogic.h>
#include <status/Status.h>
#include <trio/streams/FileStream.h>
#endif

namespace metallic::render {

namespace {
constexpr float kRadToDeg = 57.2957795130823208768f;
}

struct CharacterRigLogicEvaluator::Impl {
#if defined(METALLIC_HAS_OPENRIGLOGIC) && METALLIC_HAS_OPENRIGLOGIC
    pma::AlignedMemoryResource memRes;
    pma::ScopedPtr<rl4::RigLogic> rigLogic;
    pma::ScopedPtr<rl4::RigInstance> rigInstance;
    bool quaternionRotation = false;
#endif
};

CharacterRigLogicEvaluator::CharacterRigLogicEvaluator()
    : impl_(std::make_unique<Impl>())
{
    summary_.compiledWithOpenRigLogic = isSupported();
}

CharacterRigLogicEvaluator::~CharacterRigLogicEvaluator() = default;
CharacterRigLogicEvaluator::CharacterRigLogicEvaluator(CharacterRigLogicEvaluator&&) noexcept = default;
CharacterRigLogicEvaluator& CharacterRigLogicEvaluator::operator=(CharacterRigLogicEvaluator&&) noexcept = default;

bool CharacterRigLogicEvaluator::isSupported() {
#if defined(METALLIC_HAS_OPENRIGLOGIC) && METALLIC_HAS_OPENRIGLOGIC
    return true;
#else
    return false;
#endif
}

void CharacterRigLogicEvaluator::unload() {
#if defined(METALLIC_HAS_OPENRIGLOGIC) && METALLIC_HAS_OPENRIGLOGIC
    if (impl_) {
        impl_->rigInstance.reset();
        impl_->rigLogic.reset();
    }
#endif
    summary_ = RigLogicSummary{};
    summary_.compiledWithOpenRigLogic = isSupported();
    rotationInRadians_ = false;
    translationUnitScaleToMeters_ = 1.0f;
    guiControlNames_.clear();
    rawControlNames_.clear();
    guiNameToIndex_.clear();
    rawNameToIndex_.clear();
    blendShapeNameToIndex_.clear();
    jointOutputs_.clear();
    blendShapeBindings_.clear();
    psdCorrectiveRules_.clear();
    animatedMaps_.clear();
    evaluatedBlendShapeWeights_.clear();
    evaluatedPsdValues_.clear();
}

Result<> CharacterRigLogicEvaluator::loadFromFile(
    const std::filesystem::path& dnaPath,
    std::string* outError)
{
    unload();

    auto fail = [&](Error err, std::string msg) -> Result<> {
        if (outError) {
            *outError = std::move(msg);
        }
        return makeError(err);
    };

#if !defined(METALLIC_HAS_OPENRIGLOGIC) || !METALLIC_HAS_OPENRIGLOGIC
    (void)dnaPath;
    return fail(Error::Unsupported, "Metallic was built without OpenRigLogic support (METALLIC_ENABLE_OPENRIGLOGIC=OFF)");
#else
    if (dnaPath.empty()) {
        return fail(Error::InvalidArgument, "DNA file path is empty");
    }
    std::error_code ec;
    if (!std::filesystem::exists(dnaPath, ec) || !std::filesystem::is_regular_file(dnaPath, ec)) {
        return fail(Error::InvalidArgument, "DNA file not found: " + dnaPath.string());
    }

    const std::string pathStr = dnaPath.string();
    auto stream = pma::makeScoped<trio::FileStream>(
        pathStr.c_str(),
        trio::FileStream::AccessMode::Read,
        trio::FileStream::OpenMode::Binary);
    if (!stream) {
        return fail(Error::Failure, "Failed to create FileStream for DNA: " + pathStr);
    }

    dna::Configuration readerCfg{};
    readerCfg.layer = dna::DataLayer::Behavior;
    auto reader = pma::makeScoped<dna::BinaryStreamReader>(stream.get(), readerCfg);
    if (!reader) {
        return fail(Error::Failure, "Failed to create DNA BinaryStreamReader");
    }
    reader->read();
    if (!sc::Status::isOk()) {
        const auto st = sc::Status::get();
        return fail(Error::Failure, std::string("DNA binary read failed: ") + (st.message ? st.message : "unknown error"));
    }

    rl4::Configuration rlCfg{};
    rlCfg.calculationType = rl4::CalculationType::AnyVector;
    rlCfg.floatingPointType = rl4::FloatingPointType::Float;
    rlCfg.floatingPointModel = rl4::FloatingPointModel::Precise;
    rlCfg.translationType = rl4::TranslationType::Vector;
    rlCfg.rotationType = rl4::RotationType::EulerAngles;
    rlCfg.scaleType = rl4::ScaleType::Vector;
    rlCfg.loadJoints = true;
    rlCfg.loadBlendShapes = true;
    rlCfg.loadAnimatedMaps = true;
    rlCfg.loadMachineLearnedBehavior = true;
    rlCfg.loadRBFBehavior = true;
    rlCfg.loadTwistSwingBehavior = true;

    impl_->rigLogic = pma::makeScoped<rl4::RigLogic>(reader.get(), rlCfg, &impl_->memRes);
    if (!impl_->rigLogic) {
        return fail(Error::Failure, "rl4::RigLogic::create rejected DNA asset: " + pathStr);
    }
    impl_->rigInstance = pma::makeScoped<rl4::RigInstance>(impl_->rigLogic.get(), &impl_->memRes);
    if (!impl_->rigInstance) {
        impl_->rigLogic.reset();
        return fail(Error::Failure, "rl4::RigInstance::create failed for DNA asset: " + pathStr);
    }
    impl_->rigInstance->setLOD(0u);
    impl_->quaternionRotation = (rlCfg.rotationType == rl4::RotationType::Quaternions);

    rotationInRadians_ = (reader->getRotationUnit() == dna::RotationUnit::radians);
    translationUnitScaleToMeters_ = (reader->getTranslationUnit() == dna::TranslationUnit::cm) ? 0.01f : 1.0f;

    summary_.loaded = true;
    summary_.dnaName = std::string(reader->getName().c_str());
    summary_.dnaPath = dnaPath.lexically_normal().string();
    summary_.dbComplexity = std::string(reader->getDBComplexity().c_str());
    summary_.guiControlCount = reader->getGUIControlCount();
    summary_.rawControlCount = reader->getRawControlCount();
    summary_.psdCount = reader->getPSDCount();
    summary_.jointCount = reader->getJointCount();
    summary_.blendShapeChannelCount = reader->getBlendShapeChannelCount();
    summary_.animatedMapCount = reader->getAnimatedMapCount();

    guiControlNames_.reserve(summary_.guiControlCount);
    for (uint16_t i = 0u; i < summary_.guiControlCount; ++i) {
        std::string name(reader->getGUIControlName(i).c_str());
        guiNameToIndex_.emplace(name, i);
        guiControlNames_.push_back(std::move(name));
    }

    rawControlNames_.reserve(summary_.rawControlCount);
    for (uint16_t i = 0u; i < summary_.rawControlCount; ++i) {
        std::string name(reader->getRawControlName(i).c_str());
        rawNameToIndex_.emplace(name, i);
        rawControlNames_.push_back(std::move(name));
    }

    jointOutputs_.resize(summary_.jointCount);
    for (uint16_t i = 0u; i < summary_.jointCount; ++i) {
        jointOutputs_[i].name = std::string(reader->getJointName(i).c_str());
    }

    blendShapeBindings_.resize(summary_.blendShapeChannelCount);
    for (uint16_t i = 0u; i < summary_.blendShapeChannelCount; ++i) {
        blendShapeBindings_[i].channelIndex = i;
        blendShapeBindings_[i].name = std::string(reader->getBlendShapeChannelName(i).c_str());
        blendShapeNameToIndex_.emplace(blendShapeBindings_[i].name, i);
    }

    animatedMaps_.resize(summary_.animatedMapCount);
    for (uint16_t i = 0u; i < summary_.animatedMapCount; ++i) {
        animatedMaps_[i].index = i;
        animatedMaps_[i].name = std::string(reader->getAnimatedMapName(i).c_str());
        animatedMaps_[i].value = 0.0f;
    }

    // Parse optional Metallic PSD-to-base-blendshape corrective metadata stored inside the DNA Descriptor.
    // Standard MetaHuman DNAs omit this key and simply apply BlendShapeOutputs directly 1:1.
    const auto corrJsonView = reader->getMetaDataValue("metallic.psd_blendshape_correctives");
    if (corrJsonView.size() > 0u && corrJsonView.c_str() != nullptr) {
        try {
            const nlohmann::json arr = nlohmann::json::parse(corrJsonView.c_str(), corrJsonView.c_str() + corrJsonView.size());
            if (arr.is_array()) {
                for (const auto& item : arr) {
                    if (!item.is_object()) {
                        continue;
                    }
                    const std::string psdName = item.value("psd", std::string{});
                    const std::string targetName = item.value("target", std::string{});
                    const float weight = item.value("weight", 0.0f);
                    const int32_t psdCh = findBlendShapeChannelIndex(psdName);
                    const int32_t dstCh = findBlendShapeChannelIndex(targetName);
                    if (psdCh >= 0 && dstCh >= 0 && std::abs(weight) > 1e-6f) {
                        psdCorrectiveRules_.push_back(RigLogicPsdCorrectiveRule{
                            static_cast<uint16_t>(psdCh),
                            static_cast<uint16_t>(dstCh),
                            weight,
                        });
                    }
                }
            }
        } catch (const std::exception& e) {
            spdlog::warn("[RigLogic] Failed parsing DNA metadata metallic.psd_blendshape_correctives: {}", e.what());
        }
    }
    summary_.psdCorrectiveRuleCount = static_cast<uint32_t>(psdCorrectiveRules_.size());

    evaluatedBlendShapeWeights_.assign(summary_.blendShapeChannelCount, 0.0f);
    evaluatedPsdValues_.assign(impl_->rigInstance->getPSDControlCount(), 0.0f);

    spdlog::info(
        "[RigLogic] Loaded DNA '{}' ({}) — GUI={}, Raw={}, PSD={}, Joints={}, BlendShapes={}, AnimatedMaps={}, PsdCorrRules={}",
        summary_.dnaName,
        pathStr,
        summary_.guiControlCount,
        summary_.rawControlCount,
        summary_.psdCount,
        summary_.jointCount,
        summary_.blendShapeChannelCount,
        summary_.animatedMapCount,
        summary_.psdCorrectiveRuleCount);

    return {};
#endif
}

int32_t CharacterRigLogicEvaluator::findGuiControlIndex(std::string_view name) const {
    auto it = guiNameToIndex_.find(std::string(name));
    return (it != guiNameToIndex_.end()) ? static_cast<int32_t>(it->second) : -1;
}

int32_t CharacterRigLogicEvaluator::findRawControlIndex(std::string_view name) const {
    auto it = rawNameToIndex_.find(std::string(name));
    return (it != rawNameToIndex_.end()) ? static_cast<int32_t>(it->second) : -1;
}

int32_t CharacterRigLogicEvaluator::findBlendShapeChannelIndex(std::string_view name) const {
    auto it = blendShapeNameToIndex_.find(std::string(name));
    return (it != blendShapeNameToIndex_.end()) ? static_cast<int32_t>(it->second) : -1;
}

void CharacterRigLogicEvaluator::bindJointIndex(uint16_t dnaJointIndex, int32_t rigBoneIndex) {
    if (dnaJointIndex < jointOutputs_.size()) {
        jointOutputs_[dnaJointIndex].boundBoneIndex = rigBoneIndex;
    }
}

void CharacterRigLogicEvaluator::bindBlendShapeSlider(uint16_t dnaChannelIndex, int32_t morphSliderIndex) {
    if (dnaChannelIndex < blendShapeBindings_.size()) {
        blendShapeBindings_[dnaChannelIndex].boundMorphSliderIndex = morphSliderIndex;
    }
}

void CharacterRigLogicEvaluator::resetGuiControls() {
#if defined(METALLIC_HAS_OPENRIGLOGIC) && METALLIC_HAS_OPENRIGLOGIC
    if (!summary_.loaded || !impl_ || !impl_->rigInstance) {
        return;
    }
    auto gui = impl_->rigInstance->getGUIControlValues();
    std::fill(gui.begin(), gui.end(), 0.0f);
#endif
}

void CharacterRigLogicEvaluator::resetRawControls() {
#if defined(METALLIC_HAS_OPENRIGLOGIC) && METALLIC_HAS_OPENRIGLOGIC
    if (!summary_.loaded || !impl_ || !impl_->rigInstance) {
        return;
    }
    auto raw = impl_->rigInstance->getRawControlValues();
    std::fill(raw.begin(), raw.end(), 0.0f);
#endif
}

void CharacterRigLogicEvaluator::setGuiControl(uint16_t guiIndex, float value) {
#if defined(METALLIC_HAS_OPENRIGLOGIC) && METALLIC_HAS_OPENRIGLOGIC
    if (!summary_.loaded || !impl_ || !impl_->rigInstance) {
        return;
    }
    if (guiIndex < impl_->rigInstance->getGUIControlCount()) {
        impl_->rigInstance->setGUIControl(guiIndex, value);
    }
#else
    (void)guiIndex;
    (void)value;
#endif
}

void CharacterRigLogicEvaluator::setRawControl(uint16_t rawIndex, float value) {
#if defined(METALLIC_HAS_OPENRIGLOGIC) && METALLIC_HAS_OPENRIGLOGIC
    if (!summary_.loaded || !impl_ || !impl_->rigInstance) {
        return;
    }
    if (rawIndex < impl_->rigInstance->getRawControlCount()) {
        impl_->rigInstance->setRawControl(rawIndex, value);
    }
#else
    (void)rawIndex;
    (void)value;
#endif
}

float CharacterRigLogicEvaluator::getRawControl(uint16_t rawIndex) const {
#if defined(METALLIC_HAS_OPENRIGLOGIC) && METALLIC_HAS_OPENRIGLOGIC
    if (!summary_.loaded || !impl_ || !impl_->rigInstance) {
        return 0.0f;
    }
    if (rawIndex < impl_->rigInstance->getRawControlCount()) {
        return impl_->rigInstance->getRawControl(rawIndex);
    }
#else
    (void)rawIndex;
#endif
    return 0.0f;
}

void CharacterRigLogicEvaluator::mapGuiToRaw() {
#if defined(METALLIC_HAS_OPENRIGLOGIC) && METALLIC_HAS_OPENRIGLOGIC
    if (!summary_.loaded || !impl_ || !impl_->rigLogic || !impl_->rigInstance) {
        return;
    }
    impl_->rigLogic->mapGUIToRawControls(impl_->rigInstance.get());
#endif
}

void CharacterRigLogicEvaluator::evaluate() {
#if defined(METALLIC_HAS_OPENRIGLOGIC) && METALLIC_HAS_OPENRIGLOGIC
    if (!summary_.loaded || !impl_ || !impl_->rigLogic || !impl_->rigInstance) {
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();
    impl_->rigLogic->calculate(impl_->rigInstance.get());
    const auto t1 = std::chrono::steady_clock::now();
    summary_.lastEvalMicroseconds =
        std::chrono::duration<float, std::micro>(t1 - t0).count();

    // 1. Copy Joint delta outputs (9 floats/joint in Euler mode: tx,ty,tz, rx,ry,rz, sx,sy,sz)
    const auto jointDeltas = impl_->rigInstance->getJointOutputs();
    const size_t stride = impl_->quaternionRotation ? 10u : 9u;
    const float rotScale = rotationInRadians_ ? kRadToDeg : 1.0f;
    for (size_t j = 0u; j < jointOutputs_.size(); ++j) {
        const size_t base = j * stride;
        if (base + stride > jointDeltas.size()) {
            break;
        }
        auto& out = jointOutputs_[j];
        out.tx = jointDeltas[base + 0u] * translationUnitScaleToMeters_;
        out.ty = jointDeltas[base + 1u] * translationUnitScaleToMeters_;
        out.tz = jointDeltas[base + 2u] * translationUnitScaleToMeters_;
        if (!impl_->quaternionRotation) {
            out.rxDeg = jointDeltas[base + 3u] * rotScale;
            out.ryDeg = jointDeltas[base + 4u] * rotScale;
            out.rzDeg = jointDeltas[base + 5u] * rotScale;
            out.sx = jointDeltas[base + 6u];
            out.sy = jointDeltas[base + 7u];
            out.sz = jointDeltas[base + 8u];
        } else {
            out.sx = jointDeltas[base + 7u];
            out.sy = jointDeltas[base + 8u];
            out.sz = jointDeltas[base + 9u];
        }
    }

    // 2. Copy BlendShape outputs and apply any DNA-declared PSD corrective modulations
    const auto rawBs = impl_->rigInstance->getBlendShapeOutputs();
    const size_t bsCount = std::min(rawBs.size(), evaluatedBlendShapeWeights_.size());
    for (size_t i = 0u; i < bsCount; ++i) {
        evaluatedBlendShapeWeights_[i] = rawBs[i];
    }
    for (const auto& rule : psdCorrectiveRules_) {
        if (rule.psdBlendShapeChannel < bsCount && rule.targetBlendShapeChannel < bsCount) {
            const float psdVal = rawBs[rule.psdBlendShapeChannel];
            if (psdVal > 1e-6f) {
                evaluatedBlendShapeWeights_[rule.targetBlendShapeChannel] += rule.weight * psdVal;
            }
        }
    }
    for (size_t i = 0u; i < bsCount; ++i) {
        evaluatedBlendShapeWeights_[i] = std::clamp(evaluatedBlendShapeWeights_[i], 0.0f, 1.2f);
    }

    // 3. Copy PSD control values for diagnostics
    const auto psdVals = impl_->rigInstance->getPSDControlValues();
    const size_t psdCount = std::min(psdVals.size(), evaluatedPsdValues_.size());
    for (size_t i = 0u; i < psdCount; ++i) {
        evaluatedPsdValues_[i] = psdVals[i];
    }

    // 4. Copy AnimatedMap outputs (wrinkle maps)
    const auto animMaps = impl_->rigInstance->getAnimatedMapOutputs();
    const size_t mapCount = std::min(animMaps.size(), animatedMaps_.size());
    for (size_t i = 0u; i < mapCount; ++i) {
        animatedMaps_[i].value = std::clamp(animMaps[i], 0.0f, 1.0f);
    }
#endif
}

} // namespace metallic::render
