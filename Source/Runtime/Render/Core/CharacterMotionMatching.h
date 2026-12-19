#pragma once

#include "Runtime/Render/Core/CharacterMotionSynthesis.h"
#include "Runtime/Render/GAPI/RHIResult.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_AMD64) || defined(__SSE2__)
#include <emmintrin.h>
#define METALLIC_MM_HAS_SSE2 1
#else
#define METALLIC_MM_HAS_SSE2 0
#endif

namespace metallic::render {

// ============================================================================
// M6.2 Unified Motion Matching Database (MCDB v1) & SIMD AABB Classic Backend
// Implements IMotionSynthesisBackend (Layer 1) with:
//   - Binary MCDB v1 loader (27-D standardized features padded to 28 = 7x __m128)
//   - 2-Level Hierarchical AABB Bounds Tree (Small=16 frames, Large=64 frames)
//   - Exact lower-bound SSE2 pruning (>85-95% skip rate, ~15-40 us per search)
//   - Multi-style preference biasing (Auto / SQ / Runway / Goetia / Vanargand / Leviathan)
//   - Continuation hysteresis bonus + instant interrupt on sharp stick cuts / stops
//   - Seamless SoA Dead Blending trigger on clip or phase jumps
// ============================================================================

inline constexpr uint32_t kMotionDbMagic = 0x4244434Du; // "MCDB" little-endian
inline constexpr uint32_t kMotionDbVersion = 1u;
inline constexpr uint32_t kMotionDbRawDim = 27u;
inline constexpr uint32_t kMotionDbPaddedDim = 28u;
inline constexpr uint32_t kMotionDbClipFlagLoop = 1u << 0u;
inline constexpr uint32_t kMotionDbClipFlagMirrored = 1u << 1u;
inline constexpr uint32_t kMotionDbClipFlagCurveMode = 1u << 2u;

enum class CharacterMotionStyle : uint8_t {
    AutoAll = 0,
    SQ8Way = 1,
    Runway = 2,
    Goetia = 3,
    Vanargand = 4,
    Leviathan = 5,
    Count = 6,
};

inline const char* characterMotionStyleName(CharacterMotionStyle s)
{
    switch (s) {
    case CharacterMotionStyle::AutoAll:   return "auto";
    case CharacterMotionStyle::SQ8Way:    return "sq";
    case CharacterMotionStyle::Runway:    return "runway";
    case CharacterMotionStyle::Goetia:    return "goetia";
    case CharacterMotionStyle::Vanargand: return "vanargand";
    case CharacterMotionStyle::Leviathan: return "leviathan";
    default:                              return "auto";
    }
}

inline const char* characterMotionStyleLabel(CharacterMotionStyle s)
{
    switch (s) {
    case CharacterMotionStyle::AutoAll:   return "Auto (All Styles)";
    case CharacterMotionStyle::SQ8Way:    return "SQ 8-Way Feminine";
    case CharacterMotionStyle::Runway:    return "Female Runway";
    case CharacterMotionStyle::Goetia:    return "Goetia Arcane";
    case CharacterMotionStyle::Vanargand: return "Vanargand II Agile";
    case CharacterMotionStyle::Leviathan: return "Leviathan II Heroic";
    default:                              return "Auto (All Styles)";
    }
}

inline std::optional<CharacterMotionStyle> parseCharacterMotionStyle(std::string_view sv)
{
    std::string k;
    k.reserve(sv.size());
    for (unsigned char c : sv) {
        if (std::isalnum(c)) {
            k.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    if (k == "auto" || k == "all" || k == "any" || k == "default") { return CharacterMotionStyle::AutoAll; }
    if (k == "sq" || k == "sq8way" || k == "8way")                 { return CharacterMotionStyle::SQ8Way; }
    if (k == "runway" || k == "catwalk" || k == "elegant")         { return CharacterMotionStyle::Runway; }
    if (k == "goetia" || k == "mage" || k == "arcane")             { return CharacterMotionStyle::Goetia; }
    if (k == "vanargand" || k == "light" || k == "agile")          { return CharacterMotionStyle::Vanargand; }
    if (k == "leviathan" || k == "heavy" || k == "heroic")         { return CharacterMotionStyle::Leviathan; }
    return std::nullopt;
}

enum class MotionDbGaitTag : uint8_t {
    Idle = 0,
    Walk = 1,
    Run = 2,
    Sprint = 3,
    Turn = 4,
    Dodge = 5,
};

#pragma pack(push, 1)
struct MotionDbFileHeader {
    uint32_t magic = 0u;
    uint32_t version = 0u;
    uint32_t flags = 0u;
    uint32_t rawDim = 0u;
    uint32_t paddedDim = 0u;
    uint32_t clipCount = 0u;
    uint32_t frameCount = 0u;
    uint32_t smallBlockCount = 0u;
    uint32_t largeBlockCount = 0u;
    uint32_t smallBlockSize = 0u;
    uint32_t largeBlockSize = 0u;
    float sampleRateHz = 60.0f;
    float horizons[3] = {0.20f, 0.40f, 0.60f};
    uint32_t nameBlobBytes = 0u;
    uint32_t normStatsOff = 0u;
    uint32_t clipTableOff = 0u;
    uint32_t nameBlobOff = 0u;
    uint32_t frameMetaOff = 0u;
    uint32_t featuresOff = 0u;
    uint32_t smallBoundsOff = 0u;
    uint32_t largeBoundsOff = 0u;
    uint32_t reserved = 0u;
};
static_assert(sizeof(MotionDbFileHeader) == 96, "MotionDbFileHeader must be 96 bytes");

struct MotionDbDiskClipRecord {
    uint32_t nameOffset = 0u;
    uint32_t nameLen = 0u;
    uint32_t frameStart = 0u;
    uint32_t frameCount = 0u;
    uint8_t styleId = 0u;
    uint8_t gaitTag = 0u;
    uint8_t flags = 0u;
    uint8_t reserved0 = 0u;
    float durationSec = 0.0f;
    float nominalSpeedMps = 0.0f;
    float moveAngleDeg = 0.0f;
    float turnYawDeg = 0.0f;
    uint32_t reserved1 = 0u;
    uint32_t reserved2 = 0u;
    uint32_t reserved3 = 0u;
};
static_assert(sizeof(MotionDbDiskClipRecord) == 48, "MotionDbDiskClipRecord must be 48 bytes");

struct MotionDbFrameMeta {
    uint16_t clipIndex = 0u;
    uint8_t styleId = 0u;
    uint8_t gaitTag = 0u;
    uint8_t searchable = 0u;
    uint8_t flags = 0u;
    uint16_t reserved = 0u;
    float clipTimeSec = 0.0f;
    float rootVelLocalX = 0.0f;
    float rootVelLocalZ = 0.0f;
    float rootYawRateRad = 0.0f;
    float footContactL = 1.0f;
    float footContactR = 1.0f;
};
static_assert(sizeof(MotionDbFrameMeta) == 32, "MotionDbFrameMeta must be 32 bytes");
#pragma pack(pop)

struct MotionDbClipInfo {
    std::string clipFileStem;
    uint32_t frameStart = 0u;
    uint32_t frameCount = 0u;
    uint8_t styleId = 0u;
    MotionDbGaitTag gait = MotionDbGaitTag::Idle;
    bool looping = true;
    bool mirrored = false;
    bool curveMode = false;
    float durationSec = 0.0f;
    float nominalSpeedMps = 0.0f;
    float moveAngleDeg = 0.0f;
    float turnYawDeg = 0.0f;
};

struct MotionMatchingSearchConfig {
    CharacterMotionStyle preferredStyle = CharacterMotionStyle::Runway;
    float trajectoryWeight = 1.35f;
    float poseWeight = 1.00f;
    float continuationBias = 0.32f;       // Proportional + additive hysteresis favoring current clip stability
    float searchIntervalSec = 0.10f;      // Default 10 Hz cadence (overridden immediately on sharp inputs!)
    float styleMismatchPenalty = 3.60f;   // Soft penalty so non-preferred styles still cover missing directions
    bool allowDodgeMatching = false;      // Opt-in for agile step dodges on extreme bursts
};

struct MotionMatchingTelemetry {
    bool dbLoaded = false;
    uint32_t clipCount = 0u;
    uint32_t totalFrames = 0u;
    uint32_t searchableFrames = 0u;
    uint32_t activeClipIndex = 0u;
    uint32_t activeFrameIndex = 0u;
    std::string activeClipName;
    float activeClipTimeSec = 0.0f;
    float lastMatchCost = 0.0f;
    float lastSearchUs = 0.0f;
    uint32_t lastFramesEvaluated = 0u;
    float lastPrunedPct = 0.0f;
    uint32_t searchCount = 0u;
    uint32_t clipSwitchCount = 0u;
};

// ============================================================================
// MotionMatchingDatabase: Loaded MCDB v1 Feature Store + 2-Level AABB Tree
// ============================================================================

class MotionMatchingDatabase {
public:
    bool isLoaded() const { return loaded_; }
    const std::filesystem::path& filePath() const { return filePath_; }
    const std::filesystem::path& clipsDirectory() const { return clipsDir_; }
    uint32_t clipCount() const { return static_cast<uint32_t>(clips_.size()); }
    uint32_t frameCount() const { return frameCount_; }
    uint32_t searchableFrameCount() const { return searchableFrameCount_; }
    uint32_t smallBlockSize() const { return smallBlockSize_; }
    uint32_t largeBlockSize() const { return largeBlockSize_; }
    uint32_t smallBlockCount() const { return smallBlockCount_; }
    uint32_t largeBlockCount() const { return largeBlockCount_; }
    float sampleRateHz() const { return sampleRateHz_; }

    const std::vector<MotionDbClipInfo>& clips() const { return clips_; }
    const std::vector<MotionDbFrameMeta>& frameMeta() const { return frameMeta_; }
    const std::array<float, kMotionDbPaddedDim>& featureMean() const { return featureMean_; }
    const std::array<float, kMotionDbPaddedDim>& featureInvStd() const { return featureInvStd_; }
    const float* normalizedFeatures() const { return features_.data(); }
    const float* smallBoundsMin() const { return smallMin_.data(); }
    const float* smallBoundsMax() const { return smallMax_.data(); }
    const float* largeBoundsMin() const { return largeMin_.data(); }
    const float* largeBoundsMax() const { return largeMax_.data(); }

    void clear()
    {
        loaded_ = false;
        filePath_.clear();
        clipsDir_.clear();
        frameCount_ = 0u;
        searchableFrameCount_ = 0u;
        smallBlockCount_ = 0u;
        largeBlockCount_ = 0u;
        clips_.clear();
        frameMeta_.clear();
        features_.clear();
        smallMin_.clear();
        smallMax_.clear();
        largeMin_.clear();
        largeMax_.clear();
    }

    bool loadFromFile(const std::filesystem::path& path, std::string* outError = nullptr)
    {
        clear();
        std::ifstream ifs(path, std::ios::binary | std::ios::ate);
        if (!ifs.is_open()) {
            if (outError) { *outError = "Failed to open MotionDB: " + path.string(); }
            return false;
        }
        const std::streamsize fileSize = ifs.tellg();
        if (fileSize < static_cast<std::streamsize>(sizeof(MotionDbFileHeader))) {
            if (outError) { *outError = "MotionDB file too small."; }
            return false;
        }
        std::vector<uint8_t> bytes(static_cast<size_t>(fileSize));
        ifs.seekg(0, std::ios::beg);
        if (!ifs.read(reinterpret_cast<char*>(bytes.data()), fileSize)) {
            if (outError) { *outError = "Failed to read MotionDB bytes."; }
            return false;
        }

        MotionDbFileHeader hdr{};
        std::memcpy(&hdr, bytes.data(), sizeof(hdr));
        if (hdr.magic != kMotionDbMagic || hdr.version != kMotionDbVersion) {
            if (outError) { *outError = "Invalid MCDB header magic or unsupported version."; }
            return false;
        }
        if (hdr.rawDim != kMotionDbRawDim || hdr.paddedDim != kMotionDbPaddedDim ||
            hdr.clipCount == 0u || hdr.frameCount == 0u ||
            hdr.smallBlockSize == 0u || hdr.largeBlockSize == 0u ||
            (hdr.largeBlockSize % hdr.smallBlockSize) != 0u) {
            if (outError) { *outError = "Unsupported MCDB dimensions or block sizes."; }
            return false;
        }

        const size_t totalBytes = bytes.size();
        auto checkRange = [&](uint32_t off, size_t sz) -> bool {
            return static_cast<size_t>(off) <= totalBytes && sz <= (totalBytes - static_cast<size_t>(off));
        };

        const size_t normBytes = static_cast<size_t>(kMotionDbPaddedDim) * 2u * sizeof(float);
        const size_t clipTableBytes = static_cast<size_t>(hdr.clipCount) * sizeof(MotionDbDiskClipRecord);
        const size_t frameMetaBytes = static_cast<size_t>(hdr.frameCount) * sizeof(MotionDbFrameMeta);
        const size_t featuresBytes = static_cast<size_t>(hdr.frameCount) * kMotionDbPaddedDim * sizeof(float);
        const size_t smallOneBytes = static_cast<size_t>(hdr.smallBlockCount) * kMotionDbPaddedDim * sizeof(float);
        const size_t largeOneBytes = static_cast<size_t>(hdr.largeBlockCount) * kMotionDbPaddedDim * sizeof(float);

        if (!checkRange(hdr.normStatsOff, normBytes) ||
            !checkRange(hdr.clipTableOff, clipTableBytes) ||
            !checkRange(hdr.nameBlobOff, hdr.nameBlobBytes) ||
            !checkRange(hdr.frameMetaOff, frameMetaBytes) ||
            !checkRange(hdr.featuresOff, featuresBytes) ||
            !checkRange(hdr.smallBoundsOff, smallOneBytes * 2u) ||
            !checkRange(hdr.largeBoundsOff, largeOneBytes * 2u)) {
            if (outError) { *outError = "Corrupted or truncated MCDB section bounds."; }
            return false;
        }

        // 1. Normalization stats
        std::array<float, kMotionDbPaddedDim> stdArr{};
        std::memcpy(featureMean_.data(), bytes.data() + hdr.normStatsOff, kMotionDbPaddedDim * sizeof(float));
        std::memcpy(stdArr.data(), bytes.data() + hdr.normStatsOff + kMotionDbPaddedDim * sizeof(float), kMotionDbPaddedDim * sizeof(float));
        for (uint32_t d = 0u; d < kMotionDbPaddedDim; ++d) {
            featureInvStd_[d] = (stdArr[d] > 1e-5f) ? (1.0f / stdArr[d]) : 1.0f;
        }
        featureMean_[kMotionDbRawDim] = 0.0f;
        featureInvStd_[kMotionDbRawDim] = 0.0f;

        // 2. Clip table + names
        clips_.resize(hdr.clipCount);
        const char* nameBlob = reinterpret_cast<const char*>(bytes.data() + hdr.nameBlobOff);
        for (uint32_t c = 0u; c < hdr.clipCount; ++c) {
            MotionDbDiskClipRecord rec{};
            std::memcpy(&rec, bytes.data() + hdr.clipTableOff + static_cast<size_t>(c) * sizeof(rec), sizeof(rec));
            if (rec.nameOffset + rec.nameLen > hdr.nameBlobBytes) {
                if (outError) { *outError = "Invalid clip name slice in MCDB."; }
                clear();
                return false;
            }
            auto& dst = clips_[c];
            dst.clipFileStem.assign(nameBlob + rec.nameOffset, rec.nameLen);
            dst.frameStart = rec.frameStart;
            dst.frameCount = rec.frameCount;
            dst.styleId = rec.styleId;
            dst.gait = static_cast<MotionDbGaitTag>(rec.gaitTag);
            dst.looping = (rec.flags & kMotionDbClipFlagLoop) != 0u;
            dst.mirrored = (rec.flags & kMotionDbClipFlagMirrored) != 0u;
            dst.curveMode = (rec.flags & kMotionDbClipFlagCurveMode) != 0u;
            dst.durationSec = rec.durationSec;
            dst.nominalSpeedMps = rec.nominalSpeedMps;
            dst.moveAngleDeg = rec.moveAngleDeg;
            dst.turnYawDeg = rec.turnYawDeg;
        }

        // 3. Per-frame metadata
        frameMeta_.resize(hdr.frameCount);
        std::memcpy(frameMeta_.data(), bytes.data() + hdr.frameMetaOff, frameMetaBytes);
        searchableFrameCount_ = 0u;
        for (const auto& fm : frameMeta_) {
            if (fm.searchable != 0u) {
                ++searchableFrameCount_;
            }
        }

        // 4. Standardized feature matrix & 2-level AABB arrays
        features_.resize(static_cast<size_t>(hdr.frameCount) * kMotionDbPaddedDim);
        std::memcpy(features_.data(), bytes.data() + hdr.featuresOff, featuresBytes);

        smallMin_.resize(static_cast<size_t>(hdr.smallBlockCount) * kMotionDbPaddedDim);
        smallMax_.resize(static_cast<size_t>(hdr.smallBlockCount) * kMotionDbPaddedDim);
        std::memcpy(smallMin_.data(), bytes.data() + hdr.smallBoundsOff, smallOneBytes);
        std::memcpy(smallMax_.data(), bytes.data() + hdr.smallBoundsOff + smallOneBytes, smallOneBytes);

        largeMin_.resize(static_cast<size_t>(hdr.largeBlockCount) * kMotionDbPaddedDim);
        largeMax_.resize(static_cast<size_t>(hdr.largeBlockCount) * kMotionDbPaddedDim);
        std::memcpy(largeMin_.data(), bytes.data() + hdr.largeBoundsOff, largeOneBytes);
        std::memcpy(largeMax_.data(), bytes.data() + hdr.largeBoundsOff + largeOneBytes, largeOneBytes);

        filePath_ = path;
        clipsDir_ = path.parent_path();
        frameCount_ = hdr.frameCount;
        smallBlockSize_ = hdr.smallBlockSize;
        largeBlockSize_ = hdr.largeBlockSize;
        smallBlockCount_ = hdr.smallBlockCount;
        largeBlockCount_ = hdr.largeBlockCount;
        sampleRateHz_ = (hdr.sampleRateHz > 1.0f) ? hdr.sampleRateHz : 60.0f;
        loaded_ = true;
        return true;
    }

private:
    bool loaded_ = false;
    std::filesystem::path filePath_;
    std::filesystem::path clipsDir_;
    uint32_t frameCount_ = 0u;
    uint32_t searchableFrameCount_ = 0u;
    uint32_t smallBlockSize_ = 16u;
    uint32_t largeBlockSize_ = 64u;
    uint32_t smallBlockCount_ = 0u;
    uint32_t largeBlockCount_ = 0u;
    float sampleRateHz_ = 60.0f;

    std::array<float, kMotionDbPaddedDim> featureMean_{};
    std::array<float, kMotionDbPaddedDim> featureInvStd_{};
    std::vector<MotionDbClipInfo> clips_;
    std::vector<MotionDbFrameMeta> frameMeta_;
    std::vector<float> features_;
    std::vector<float> smallMin_;
    std::vector<float> smallMax_;
    std::vector<float> largeMin_;
    std::vector<float> largeMax_;
};

// ============================================================================
// ClassicMotionMatchingBackend: SIMD 2-Level AABB Nearest-Neighbor Engine
// Plugs directly into CharacterRigSubsystem via IMotionSynthesisBackend!
// ============================================================================

class ClassicMotionMatchingBackend final : public IMotionSynthesisBackend {
public:
    ClassicMotionMatchingBackend() = default;
    explicit ClassicMotionMatchingBackend(std::shared_ptr<MotionMatchingDatabase> db)
        : db_(std::move(db))
    {
        reset();
    }

    void setDatabase(std::shared_ptr<MotionMatchingDatabase> db)
    {
        db_ = std::move(db);
        reset();
    }

    const std::shared_ptr<MotionMatchingDatabase>& database() const { return db_; }
    MotionMatchingSearchConfig& searchConfig() { return cfg_; }
    const MotionMatchingSearchConfig& searchConfig() const { return cfg_; }
    const MotionMatchingTelemetry& telemetry() const { return telemetry_; }

    const char* name() const override { return "M6.2 Classic Motion Matching (SIMD AABB + Dead Blend)"; }
    CharacterMotionBackendKind kind() const override { return CharacterMotionBackendKind::ClassicMotionMatching; }
    bool isReady() const override { return db_ != nullptr && db_->isLoaded() && db_->searchableFrameCount() > 0u; }

    void reset() override
    {
        initialized_ = false;
        currentClipIndex_ = 0u;
        currentFrameIndex_ = 0u;
        currentClipTimeSec_ = 0.0f;
        searchTimerSec_ = 0.0f;
        cutCooldownSec_ = 0.0f;
        stepCommitTimerSec_ = 0.0f;
        idleSettledSec_ = 0.0f;
        lastStyle_ = cfg_.preferredStyle;
        lastGait_ = CharacterMotionGait::Idle;
        lastStrafeMode_ = false;
        telemetry_ = MotionMatchingTelemetry{};
        if (db_ && db_->isLoaded()) {
            telemetry_.dbLoaded = true;
            telemetry_.clipCount = db_->clipCount();
            telemetry_.totalFrames = db_->frameCount();
            telemetry_.searchableFrames = db_->searchableFrameCount();
            if (!db_->clips().empty()) {
                telemetry_.activeClipName = db_->clips()[0].clipFileStem;
            }
        }
    }

    bool step(const MotionControlQuery& query, MotionSynthesisFrame& outFrame) override
    {
        if (!isReady()) {
            return false;
        }
        if (query.resetState || !initialized_) {
            reset();
            initialized_ = true;
            searchTimerSec_ = 999.0f; // Force immediate initial match
        }

        const float dt = std::max(query.dtSeconds, 0.0f);
        searchTimerSec_ += dt;
        cutCooldownSec_ = std::max(0.0f, cutCooldownSec_ - dt);
        stepCommitTimerSec_ = std::max(0.0f, stepCommitTimerSec_ - dt);

        // Advance active clip playback time continuously between searches
        const auto& clips = db_->clips();
        const auto& activeClipBefore = clips[std::min(currentClipIndex_, static_cast<uint32_t>(clips.size() - 1u))];
        const bool activeWasIdle = (activeClipBefore.gait == MotionDbGaitTag::Idle);
        const bool activeWasStepping = (activeClipBefore.gait == MotionDbGaitTag::Walk ||
            activeClipBefore.gait == MotionDbGaitTag::Run ||
            activeClipBefore.gait == MotionDbGaitTag::Sprint);
        if (activeWasIdle && query.simSpeedMps < 0.06f && query.desiredSpeedMps < 0.06f) {
            idleSettledSec_ = std::min(idleSettledSec_ + dt, 5.0f);
        } else {
            idleSettledSec_ = 0.0f;
        }

        // Minimum single-step commitment (~0.32s): if a quick tap launched Walk, finish one crisp
        // half-stride step instead of aborting back to Idle mid-lift and hover-sliding!
        const bool holdStepCommitment = activeWasStepping && stepCommitTimerSec_ > 0.0f &&
            query.gait == CharacterMotionGait::Idle;
        MotionControlQuery effQuery = query;
        if (holdStepCommitment) {
            effQuery.gait = CharacterMotionGait::Walk;
            effQuery.desiredSpeedMps = std::max(effQuery.desiredSpeedMps, 0.35f);
            effQuery.forceResearch = false;
        }

        const float playSpeedBefore = computePlaybackSpeed(activeClipBefore, effQuery.simSpeedMps);
        currentClipTimeSec_ += dt * playSpeedBefore;

        bool clipEnded = false;
        if (activeClipBefore.durationSec > 1e-4f) {
            if (activeClipBefore.looping) {
                currentClipTimeSec_ = std::fmod(currentClipTimeSec_, activeClipBefore.durationSec);
                if (currentClipTimeSec_ < 0.0f) {
                    currentClipTimeSec_ += activeClipBefore.durationSec;
                }
            } else if (currentClipTimeSec_ >= activeClipBefore.durationSec - 0.12f) {
                currentClipTimeSec_ = std::min(currentClipTimeSec_, activeClipBefore.durationSec);
                clipEnded = true;
            }
        }
        currentFrameIndex_ = clipTimeToFrameIndex(activeClipBefore, currentClipTimeSec_);

        // Decide whether to execute a database search this frame.
        // Periodic searches wait for cutCooldownSec_ to expire so active SoA Dead Blends finish smoothly
        // without mid-blend thrashing, while urgent gameplay changes bypass cooldown immediately.
        const bool styleChanged = (cfg_.preferredStyle != lastStyle_);
        const bool gaitChanged = (effQuery.gait != lastGait_);
        const bool strafeChanged = (effQuery.strafeMode != lastStrafeMode_);
        const bool wantImmediateSearch =
            effQuery.resetState ||
            effQuery.forceResearch ||
            clipEnded ||
            styleChanged ||
            gaitChanged ||
            strafeChanged ||
            (telemetry_.searchCount == 0u);
        const float cadence = std::clamp(cfg_.searchIntervalSec, 0.016f, 0.25f);
        const bool doSearch = wantImmediateSearch || (cutCooldownSec_ <= 0.0f && searchTimerSec_ >= cadence);

        bool triggeredCut = false;
        if (doSearch) {
            const bool relaxHysteresis = effQuery.forceResearch || styleChanged || gaitChanged || strafeChanged;
            lastStyle_ = cfg_.preferredStyle;
            lastGait_ = effQuery.gait;
            lastStrafeMode_ = effQuery.strafeMode;
            searchTimerSec_ = 0.0f;

            alignas(16) float qNorm[kMotionDbPaddedDim]{};
            alignas(16) float wSq[kMotionDbPaddedDim]{};
            buildNormalizedQueryAndWeights(effQuery, qNorm, wSq);

            const auto t0 = std::chrono::steady_clock::now();
            const uint32_t prevClipIdx = currentClipIndex_;
            const float prevTimeSec = currentClipTimeSec_;

            uint32_t evaluated = 0u;
            float bestCost = std::numeric_limits<float>::max();
            const uint32_t bestFrame = runSimdAabbSearch(
                effQuery,
                qNorm,
                wSq,
                clipEnded,
                relaxHysteresis,
                evaluated,
                bestCost);
            const float searchUs = std::chrono::duration<float, std::micro>(
                std::chrono::steady_clock::now() - t0).count();

            const auto& bm = db_->frameMeta()[bestFrame];
            const uint32_t nextClipIdx = static_cast<uint32_t>(bm.clipIndex);
            const float nextTimeSec = bm.clipTimeSec;

            const bool switchedClip = (nextClipIdx != prevClipIdx);
            float timeJump = std::abs(nextTimeSec - prevTimeSec);
            if (!switchedClip && activeClipBefore.looping && activeClipBefore.durationSec > 1e-4f) {
                timeJump = std::min(timeJump, std::abs(activeClipBefore.durationSec - timeJump));
            }
            const bool significantPhaseJump = (!switchedClip && timeJump > 0.28f);

            if (switchedClip || significantPhaseJump || clipEnded || telemetry_.searchCount == 0u) {
                // Guarantee EVERY post-init clip switch or phase jump triggers SoA Dead Blending
                // (never silently hard-teleport to another clip while on cooldown!).
                if ((switchedClip || significantPhaseJump || clipEnded) && telemetry_.searchCount > 0u) {
                    triggeredCut = true;
                    cutCooldownSec_ = 0.22f;
                    ++telemetry_.clipSwitchCount;
                }
                const auto& nextClip = clips[std::min(nextClipIdx, static_cast<uint32_t>(clips.size() - 1u))];
                const bool enteringStepFromIdle = activeWasIdle &&
                    (nextClip.gait == MotionDbGaitTag::Walk || nextClip.gait == MotionDbGaitTag::Run);
                if (enteringStepFromIdle) {
                    stepCommitTimerSec_ = 0.34f;
                } else if (nextClip.gait == MotionDbGaitTag::Idle) {
                    stepCommitTimerSec_ = 0.0f;
                }
                currentClipIndex_ = nextClipIdx;
                currentFrameIndex_ = bestFrame;
                currentClipTimeSec_ = nextTimeSec;
            }

            ++telemetry_.searchCount;
            telemetry_.lastMatchCost = bestCost;
            telemetry_.lastSearchUs = searchUs;
            telemetry_.lastFramesEvaluated = evaluated;
            telemetry_.lastPrunedPct = (db_->searchableFrameCount() > 0u)
                ? (100.0f * (1.0f - static_cast<float>(evaluated) / static_cast<float>(db_->searchableFrameCount())))
                : 0.0f;
        }

        const auto& curClip = clips[std::min(currentClipIndex_, static_cast<uint32_t>(clips.size() - 1u))];
        const auto& curMeta = db_->frameMeta()[std::min(currentFrameIndex_, db_->frameCount() - 1u)];
        const float playSpeed = computePlaybackSpeed(curClip, query.simSpeedMps);

        telemetry_.dbLoaded = true;
        telemetry_.clipCount = db_->clipCount();
        telemetry_.totalFrames = db_->frameCount();
        telemetry_.searchableFrames = db_->searchableFrameCount();
        telemetry_.activeClipIndex = currentClipIndex_;
        telemetry_.activeFrameIndex = currentFrameIndex_;
        telemetry_.activeClipName = curClip.clipFileStem;
        telemetry_.activeClipTimeSec = currentClipTimeSec_;

        // Map matched DB clip & frame into uniform MotionSynthesisFrame contract!
        outFrame = MotionSynthesisFrame{};
        outFrame.recommendedState = gaitTagToAnimState(curClip.gait, curClip.turnYawDeg);
        outFrame.selectedClipId = currentClipIndex_;
        outFrame.selectedClipTimeSec = currentClipTimeSec_;
        outFrame.selectedClipLoop = curClip.looping;
        outFrame.recommendedPlaybackSpeed = playSpeed;
        outFrame.writesDirectCorePose = false;
        outFrame.rootDeltaLocalPos = float3(
            curMeta.rootVelLocalX * dt,
            0.0f,
            curMeta.rootVelLocalZ * dt);
        outFrame.rootDeltaYawRad = curMeta.rootYawRateRad * dt;
        outFrame.footContactProb = float2(curMeta.footContactL, curMeta.footContactR);
        outFrame.poseCutTriggered = triggeredCut;
        outFrame.suggestedBlendHalflifeSec = (curClip.gait == MotionDbGaitTag::Run || curClip.gait == MotionDbGaitTag::Sprint)
            ? 0.095f
            : 0.125f;
        outFrame.backendTag = "ClassicMotionMatching";
        outFrame.matchCost = telemetry_.lastMatchCost;
        outFrame.evalMicros = telemetry_.lastSearchUs;
        outFrame.activeClusterOrClipId = currentClipIndex_;
        return true;
    }

private:
    static CharacterAnimStateId gaitTagToAnimState(MotionDbGaitTag g, float turnYawDeg)
    {
        switch (g) {
        case MotionDbGaitTag::Idle:   return CharacterAnimStateId::Idle;
        case MotionDbGaitTag::Walk:   return CharacterAnimStateId::Walk;
        case MotionDbGaitTag::Run:    return CharacterAnimStateId::Run;
        case MotionDbGaitTag::Sprint: return CharacterAnimStateId::Run;
        case MotionDbGaitTag::Dodge:  return CharacterAnimStateId::Run;
        case MotionDbGaitTag::Turn:
            if (std::abs(turnYawDeg) > 135.0f) { return CharacterAnimStateId::Turn180; }
            return (turnYawDeg >= 0.0f) ? CharacterAnimStateId::TurnLeft : CharacterAnimStateId::TurnRight;
        default: return CharacterAnimStateId::Idle;
        }
    }

    static float computePlaybackSpeed(const MotionDbClipInfo& clip, float liveSimSpeedMps)
    {
        if (clip.gait == MotionDbGaitTag::Idle || clip.gait == MotionDbGaitTag::Turn || clip.gait == MotionDbGaitTag::Dodge) {
            return 1.0f;
        }
        const float nom = std::max(clip.nominalSpeedMps, 0.35f);
        // Keep nimble pivot foot cadence (>= 0.78x) during sharp-turn slowdowns while Stride Warping shrinks step length!
        return std::clamp(liveSimSpeedMps / nom, 0.78f, 1.38f);
    }

    uint32_t clipTimeToFrameIndex(const MotionDbClipInfo& clip, float timeSec) const
    {
        if (clip.frameCount <= 1u || clip.durationSec <= 1e-5f) {
            return clip.frameStart;
        }
        const float u = std::clamp(timeSec / clip.durationSec, 0.0f, 1.0f);
        uint32_t localIdx = std::min(
            clip.frameCount - 1u,
            static_cast<uint32_t>(std::lround(u * static_cast<float>(clip.frameCount - 1u))));
        // Looping clips mark their duplicate final frame (frameCount - 1) as non-searchable;
        // wrap cleanly to frame 0 so continuation hysteresis stays active seamlessly across every loop!
        if (clip.looping && clip.frameCount > 2u && localIdx >= clip.frameCount - 1u) {
            localIdx = 0u;
        }
        return std::min(db_->frameCount() - 1u, clip.frameStart + localIdx);
    }

    void buildNormalizedQueryAndWeights(
        const MotionControlQuery& query,
        float outQNorm[kMotionDbPaddedDim],
        float outWSq[kMotionDbPaddedDim]) const
    {
        float raw[kMotionDbRawDim]{};
        // [0..5]: Future trajectory positions XZ (+0.20, +0.40, +0.60s)
        for (size_t i = 0u; i < kMotionTrajectoryHorizonCount; ++i) {
            raw[2u * i + 0u] = query.futurePosXZ[i].x;
            raw[2u * i + 1u] = query.futurePosXZ[i].y;
            raw[6u + 2u * i + 0u] = query.futureFacingXZ[i].x;
            raw[6u + 2u * i + 1u] = query.futureFacingXZ[i].y;
        }
        // [12..17]: Left & Right foot positions in root-local frame
        raw[12] = query.leftFootPosLocal.x;
        raw[13] = query.leftFootPosLocal.y;
        raw[14] = query.leftFootPosLocal.z;
        raw[15] = query.rightFootPosLocal.x;
        raw[16] = query.rightFootPosLocal.y;
        raw[17] = query.rightFootPosLocal.z;
        // [18..23]: Left & Right foot velocities in root-local frame
        raw[18] = query.leftFootVelLocal.x;
        raw[19] = query.leftFootVelLocal.y;
        raw[20] = query.leftFootVelLocal.z;
        raw[21] = query.rightFootVelLocal.x;
        raw[22] = query.rightFootVelLocal.y;
        raw[23] = query.rightFootVelLocal.z;
        // [24..26]: Total hip velocity in root-local frame
        raw[24] = query.hipVelLocal.x;
        raw[25] = query.hipVelLocal.y;
        raw[26] = query.hipVelLocal.z;

        const auto& mean = db_->featureMean();
        const auto& invStd = db_->featureInvStd();
        for (uint32_t d = 0u; d < kMotionDbRawDim; ++d) {
            outQNorm[d] = (raw[d] - mean[d]) * invStd[d];
        }
        outQNorm[kMotionDbRawDim] = 0.0f;

        const float tw = std::clamp(cfg_.trajectoryWeight, 0.1f, 4.0f);
        const float pw = std::clamp(cfg_.poseWeight, 0.1f, 4.0f);

        // Horizon-weighted trajectory positions (strongest responsiveness on +0.20s / +0.40s)
        const float wPos0 = tw * 1.40f;
        const float wPos1 = tw * 1.25f;
        const float wPos2 = tw * 1.10f;
        outWSq[0] = outWSq[1] = wPos0 * wPos0;
        outWSq[2] = outWSq[3] = wPos1 * wPos1;
        outWSq[4] = outWSq[5] = wPos2 * wPos2;

        // Trajectory facing vectors (drives Turn90/Turn180 & smooth curved banking vs pure Strafe!)
        const float wFace = tw * (query.strafeMode ? 1.65f : 1.40f);
        for (uint32_t d = 6u; d < 12u; ++d) {
            outWSq[d] = wFace * wFace;
        }

        // Pose matching channels (feet positions + feet velocities + hip velocity)
        const float wFPos = pw * 0.72f;
        const float wFVel = pw * 0.90f;
        const float wHVel = pw * 1.15f;
        for (uint32_t d = 12u; d < 18u; ++d) { outWSq[d] = wFPos * wFPos; }
        for (uint32_t d = 18u; d < 24u; ++d) { outWSq[d] = wFVel * wFVel; }
        for (uint32_t d = 24u; d < 27u; ++d) { outWSq[d] = wHVel * wHVel; }
        outWSq[27] = 0.0f;
    }

    static float computeAabbLowerBoundSimd(
        const float q[kMotionDbPaddedDim],
        const float wSq[kMotionDbPaddedDim],
        const float bMin[kMotionDbPaddedDim],
        const float bMax[kMotionDbPaddedDim])
    {
#if METALLIC_MM_HAS_SSE2
        const __m128 vZero = _mm_setzero_ps();
        __m128 acc = _mm_setzero_ps();
        for (uint32_t d = 0u; d < kMotionDbPaddedDim; d += 4u) {
            const __m128 vQ = _mm_loadu_ps(q + d);
            const __m128 vMin = _mm_loadu_ps(bMin + d);
            const __m128 vMax = _mm_loadu_ps(bMax + d);
            const __m128 vW = _mm_loadu_ps(wSq + d);
            const __m128 dLo = _mm_sub_ps(vMin, vQ);
            const __m128 dHi = _mm_sub_ps(vQ, vMax);
            const __m128 dist = _mm_max_ps(vZero, _mm_max_ps(dLo, dHi));
            acc = _mm_add_ps(acc, _mm_mul_ps(vW, _mm_mul_ps(dist, dist)));
        }
        alignas(16) float lanes[4];
        _mm_store_ps(lanes, acc);
        return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
#else
        float sum = 0.0f;
        for (uint32_t d = 0u; d < kMotionDbRawDim; ++d) {
            const float dist = std::max(0.0f, std::max(bMin[d] - q[d], q[d] - bMax[d]));
            sum += wSq[d] * dist * dist;
        }
        return sum;
#endif
    }

    static float computeFeatureDistanceSqSimd(
        const float q[kMotionDbPaddedDim],
        const float wSq[kMotionDbPaddedDim],
        const float feat[kMotionDbPaddedDim])
    {
#if METALLIC_MM_HAS_SSE2
        __m128 acc = _mm_setzero_ps();
        for (uint32_t d = 0u; d < kMotionDbPaddedDim; d += 4u) {
            const __m128 vQ = _mm_loadu_ps(q + d);
            const __m128 vF = _mm_loadu_ps(feat + d);
            const __m128 vW = _mm_loadu_ps(wSq + d);
            const __m128 diff = _mm_sub_ps(vQ, vF);
            acc = _mm_add_ps(acc, _mm_mul_ps(vW, _mm_mul_ps(diff, diff)));
        }
        alignas(16) float lanes[4];
        _mm_store_ps(lanes, acc);
        return (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
#else
        float sum = 0.0f;
        for (uint32_t d = 0u; d < kMotionDbRawDim; ++d) {
            const float diff = q[d] - feat[d];
            sum += wSq[d] * diff * diff;
        }
        return sum;
#endif
    }

    // Non-negative semantic bias (strictly >= 0 so SIMD AABB lower bound remains 100% exact!)
    float computeFrameSemanticPenalty(
        const MotionControlQuery& query,
        const MotionDbFrameMeta& fm,
        const MotionDbClipInfo& clip,
        bool hasActiveClip,
        uint8_t activeStyleId,
        MotionDbGaitTag activeGaitTag,
        bool activeMirrored,
        bool activeCurveMode,
        float activeMoveAngleDeg) const
    {
        float pen = 0.0f;

        // 1. Style preference & same-style temporal cohesion (prevents cross-pack upper-body arm ping-pong!)
        if (cfg_.preferredStyle != CharacterMotionStyle::AutoAll) {
            const uint8_t targetStyleId = static_cast<uint8_t>(static_cast<uint32_t>(cfg_.preferredStyle) - 1u);
            if (fm.styleId != targetStyleId) {
                pen += std::max(0.0f, cfg_.styleMismatchPenalty);
            }
        } else if (hasActiveClip && fm.styleId != activeStyleId && clip.gait == activeGaitTag) {
            pen += 2.40f;
        }

        // 1b. Anti-mirror-flutter guard: switching between X_F and X_F_Mir changes zero direction, speed, or style;
        // suppress pointless half-stride mirror ping-pong during steady straight locomotion!
        if (hasActiveClip &&
            clip.styleId == activeStyleId &&
            clip.gait == activeGaitTag &&
            clip.curveMode == activeCurveMode &&
            clip.mirrored != activeMirrored &&
            std::abs(clip.moveAngleDeg - activeMoveAngleDeg) < 10.0f) {
            pen += 2.20f;
        }

        // 2. Strafe vs Free Third-Person coherence
        const float absYawErrDeg = std::abs(query.headingErrorRad) * (180.0f / kMotionPi);
        if (query.strafeMode && clip.curveMode) {
            pen += 2.2f;
        }

        // 3. Gait consistency guard (strictly isolates Idle/Walk/Run/Sprint/Turn!)
        const bool isMoving = (query.simSpeedMps > 0.20f || query.desiredSpeedMps > 0.12f);
        const bool isActivelyCommandingMove = (query.desiredSpeedMps >= 0.08f || query.simSpeedMps >= 0.14f);
        if (clip.gait == MotionDbGaitTag::Turn) {
            if (isActivelyCommandingMove) {
                pen += 14.0f;
            } else if (absYawErrDeg < 55.0f) {
                pen += 5.5f;
            }
        } else if (isMoving && clip.gait == MotionDbGaitTag::Idle) {
            pen += 8.0f;
        } else if (!isMoving && query.simSpeedMps < 0.12f && query.desiredSpeedMps < 0.06f) {
            if (clip.gait == MotionDbGaitTag::Walk || clip.gait == MotionDbGaitTag::Run || clip.gait == MotionDbGaitTag::Sprint) {
                pen += 8.0f;
            }
        }
        if (query.gait == CharacterMotionGait::Sprint && clip.gait != MotionDbGaitTag::Sprint) {
            pen += (clip.gait == MotionDbGaitTag::Run) ? 2.4f : 8.0f;
        } else if (query.gait == CharacterMotionGait::Run) {
            if (clip.gait == MotionDbGaitTag::Walk && query.simSpeedMps > 1.95f) {
                pen += 5.5f;
            } else if (clip.gait == MotionDbGaitTag::Sprint) {
                pen += 5.5f;
            }
        } else if (query.gait == CharacterMotionGait::Walk) {
            if (clip.gait == MotionDbGaitTag::Run) {
                pen += 8.0f;
            } else if (clip.gait == MotionDbGaitTag::Sprint) {
                pen += 12.0f;
            }
        }

        return pen;
    }

    static bool isClipAllowedForQuery(
        const MotionControlQuery& query,
        const MotionDbClipInfo& cl,
        bool allowDodge,
        bool allowStationaryTurn,
        float absYawErrDeg)
    {
        if (!allowDodge && cl.gait == MotionDbGaitTag::Dodge) {
            return false;
        }
        if (!allowStationaryTurn && cl.gait == MotionDbGaitTag::Turn) {
            return false;
        }
        // Strict gait isolation: casual Walk (< 1.95 m/s) must NEVER erupt into 3.1 m/s Run/Sprint clips!
        if (query.gait == CharacterMotionGait::Walk && query.desiredSpeedMps < 1.95f &&
            (cl.gait == MotionDbGaitTag::Run || cl.gait == MotionDbGaitTag::Sprint)) {
            return false;
        }
        // Stationary Idle must cleanly settle into Idle (never keep stepping on Walk/Run/Sprint)
        if (query.gait == CharacterMotionGait::Idle && query.desiredSpeedMps < 0.06f && query.simSpeedMps < 0.14f &&
            (cl.gait == MotionDbGaitTag::Walk || cl.gait == MotionDbGaitTag::Run || cl.gait == MotionDbGaitTag::Sprint)) {
            return false;
        }
        // In Free Third-Person Play (!strafeMode), bRoot_ already rotates monotonically to face travel direction:
        // restrict to clean forward-aligned F clips (|moveAngleDeg| <= 15 deg) so Skyrim's 45/90 deg diagonal/sideways
        // strafe animations NEVER stack extra pelvis/torso yaw on top of bRoot_ and overshoot/snap back on turns!
        // All 8 directional strafe clips remain 100% active in StrafeLockOn (C key / Gamepad LT).
        if (!query.strafeMode &&
            (cl.gait == MotionDbGaitTag::Walk || cl.gait == MotionDbGaitTag::Run || cl.gait == MotionDbGaitTag::Sprint)) {
            if (std::abs(cl.moveAngleDeg) > 15.0f) {
                return false;
            }
        }
        return true;
    }

    uint32_t runSimdAabbSearch(
        const MotionControlQuery& query,
        const float qNorm[kMotionDbPaddedDim],
        const float wSq[kMotionDbPaddedDim],
        bool clipEnded,
        bool relaxHysteresis,
        uint32_t& outEvaluated,
        float& outBestCost) const
    {
        const uint32_t nFrames = db_->frameCount();
        const uint32_t nSmall = db_->smallBlockCount();
        const uint32_t nLarge = db_->largeBlockCount();
        const uint32_t smallSz = db_->smallBlockSize();
        const uint32_t largeSz = db_->largeBlockSize();
        const uint32_t smallPerLarge = largeSz / smallSz;

        const float* feats = db_->normalizedFeatures();
        const float* sMin = db_->smallBoundsMin();
        const float* sMax = db_->smallBoundsMax();
        const float* lMin = db_->largeBoundsMin();
        const float* lMax = db_->largeBoundsMax();
        const auto& metas = db_->frameMeta();
        const auto& clips = db_->clips();

        uint32_t bestIdx = std::min(currentFrameIndex_, nFrames - 1u);
        float bestCost = std::numeric_limits<float>::max();
        outEvaluated = 0u;

        const bool hasActiveClip = (!clipEnded && telemetry_.searchCount > 0u && currentClipIndex_ < clips.size());
        const uint8_t activeStyleId = hasActiveClip ? clips[currentClipIndex_].styleId : 0u;
        const MotionDbGaitTag activeGaitTag = hasActiveClip ? clips[currentClipIndex_].gait : MotionDbGaitTag::Idle;
        const bool activeMirrored = hasActiveClip ? clips[currentClipIndex_].mirrored : false;
        const bool activeCurveMode = hasActiveClip ? clips[currentClipIndex_].curveMode : false;
        const float activeMoveAngleDeg = hasActiveClip ? clips[currentClipIndex_].moveAngleDeg : 0.0f;
        const uint32_t activeClipIdx = currentClipIndex_;
        const float activeClipTime = currentClipTimeSec_;
        const float activeClipDur = hasActiveClip ? clips[currentClipIndex_].durationSec : 0.0f;
        const bool activeClipLooping = hasActiveClip ? clips[currentClipIndex_].looping : true;
        const float absYawErrDeg = std::abs(query.headingErrorRad) * (180.0f / kMotionPi);
        // M6.2.5 DisableTurnAnimation NG parity: in Free Third-Person Play (!strafeMode), never hijack
        // continuous turning with Skyrim's rigid 2.5s stationary Turn90/180 clips — responsive root rotation
        // plus compact stride steps handles every turn cleanly. Keep Turn90/180 only for StrafeLockOn settled idle.
        const bool allowStationaryTurn =
            (query.strafeMode && idleSettledSec_ >= 0.25f && query.desiredSpeedMps < 0.05f && query.simSpeedMps < 0.05f && absYawErrDeg >= 65.0f);

        // Seed bestCost from current clip's causal 4-frame continuation neighborhood [cur-2 .. cur+1]
        // with proportional + additive hysteresis! Evaluating the tiny causal neighborhood absorbs the
        // 1-2 frame post-IK / velocity-EMA measurement lag so mirrored twins never hijack steady strides.
        if (hasActiveClip && bestIdx < nFrames) {
            const auto& curClip = clips[activeClipIdx];
            if (isClipAllowedForQuery(query, curClip, cfg_.allowDodgeMatching, allowStationaryTurn, absYawErrDeg)) {
                const uint32_t usableLen = (curClip.looping && curClip.frameCount > 2u)
                    ? (curClip.frameCount - 1u)
                    : curClip.frameCount;
                const uint32_t curLocal = (bestIdx >= curClip.frameStart && bestIdx < curClip.frameStart + curClip.frameCount)
                    ? (bestIdx - curClip.frameStart)
                    : 0u;
                float bestCurTotal = std::numeric_limits<float>::max();
                for (int32_t off = -2; off <= 1; ++off) {
                    uint32_t candLocal = 0u;
                    if (curClip.looping && usableLen > 0u) {
                        const int32_t wrapped = (static_cast<int32_t>(curLocal) + off) % static_cast<int32_t>(usableLen);
                        candLocal = static_cast<uint32_t>((wrapped < 0) ? (wrapped + static_cast<int32_t>(usableLen)) : wrapped);
                    } else {
                        const int32_t clamped = std::clamp(
                            static_cast<int32_t>(curLocal) + off,
                            0,
                            std::max(0, static_cast<int32_t>(curClip.frameCount) - 1));
                        candLocal = static_cast<uint32_t>(clamped);
                    }
                    const uint32_t candIdx = std::min(nFrames - 1u, curClip.frameStart + candLocal);
                    const auto& candFm = metas[candIdx];
                    if (candFm.searchable == 0u) {
                        continue;
                    }
                    const float rawDist = computeFeatureDistanceSqSimd(qNorm, wSq, feats + static_cast<size_t>(candIdx) * kMotionDbPaddedDim);
                    const float pen = computeFrameSemanticPenalty(
                        query, candFm, curClip, hasActiveClip, activeStyleId, activeGaitTag,
                        activeMirrored, activeCurveMode, activeMoveAngleDeg);
                    bestCurTotal = std::min(bestCurTotal, rawDist + pen);
                    ++outEvaluated;
                }
                if (bestCurTotal < std::numeric_limits<float>::max()) {
                    const float cb = std::clamp(cfg_.continuationBias, 0.0f, 0.85f);
                    const float propDiscount = relaxHysteresis ? (cb * 0.25f) : (cb * 0.90f);
                    const float addDiscount = relaxHysteresis ? (cb * 0.65f) : (cb * 3.50f);
                    bestCost = std::max(0.0f, bestCurTotal * std::max(0.25f, 1.0f - propDiscount) - addDiscount);
                }
            }
        }

        // Level-2 Large AABB scan (64 frames per super-block)
        for (uint32_t lb = 0u; lb < nLarge; ++lb) {
            const size_t lOff = static_cast<size_t>(lb) * kMotionDbPaddedDim;
            const float largeLowerBound = computeAabbLowerBoundSimd(qNorm, wSq, lMin + lOff, lMax + lOff);
            if (largeLowerBound >= bestCost) {
                continue;
            }

            // Level-1 Small AABB scan (16 frames per block)
            const uint32_t sStart = lb * smallPerLarge;
            const uint32_t sEnd = std::min(nSmall, sStart + smallPerLarge);
            for (uint32_t sb = sStart; sb < sEnd; ++sb) {
                const size_t sOff = static_cast<size_t>(sb) * kMotionDbPaddedDim;
                const float smallLowerBound = computeAabbLowerBoundSimd(qNorm, wSq, sMin + sOff, sMax + sOff);
                if (smallLowerBound >= bestCost) {
                    continue;
                }

                // Leaf exact weighted Euclidean scan
                const uint32_t fStart = sb * smallSz;
                const uint32_t fEnd = std::min(nFrames, fStart + smallSz);
                for (uint32_t f = fStart; f < fEnd; ++f) {
                    const auto& fm = metas[f];
                    if (fm.searchable == 0u) {
                        continue;
                    }
                    // Skip redundant micro-phase seeks within +-0.28s of active playback cursor in the same clip
                    if (hasActiveClip && static_cast<uint32_t>(fm.clipIndex) == activeClipIdx) {
                        float dtPhase = std::abs(fm.clipTimeSec - activeClipTime);
                        if (activeClipLooping && activeClipDur > 1e-4f) {
                            dtPhase = std::min(dtPhase, std::abs(activeClipDur - dtPhase));
                        }
                        if (dtPhase <= 0.28f) {
                            continue;
                        }
                    }
                    const auto& cl = clips[fm.clipIndex];
                    if (!isClipAllowedForQuery(query, cl, cfg_.allowDodgeMatching, allowStationaryTurn, absYawErrDeg)) {
                        continue;
                    }
                    ++outEvaluated;
                    const float rawDist = computeFeatureDistanceSqSimd(
                        qNorm, wSq, feats + static_cast<size_t>(f) * kMotionDbPaddedDim);
                    if (rawDist >= bestCost) {
                        continue;
                    }
                    const float totalCost = rawDist + computeFrameSemanticPenalty(
                        query, fm, cl, hasActiveClip, activeStyleId, activeGaitTag,
                        activeMirrored, activeCurveMode, activeMoveAngleDeg);
                    if (totalCost < bestCost) {
                        bestCost = totalCost;
                        bestIdx = f;
                    }
                }
            }
        }

        outBestCost = bestCost;
        return bestIdx;
    }

    std::shared_ptr<MotionMatchingDatabase> db_;
    MotionMatchingSearchConfig cfg_{};
    MotionMatchingTelemetry telemetry_{};

    bool initialized_ = false;
    uint32_t currentClipIndex_ = 0u;
    uint32_t currentFrameIndex_ = 0u;
    float currentClipTimeSec_ = 0.0f;
    float searchTimerSec_ = 0.0f;
    float cutCooldownSec_ = 0.0f;
    float stepCommitTimerSec_ = 0.0f;
    float idleSettledSec_ = 0.0f;
    CharacterMotionStyle lastStyle_ = CharacterMotionStyle::Runway;
    CharacterMotionGait lastGait_ = CharacterMotionGait::Idle;
    bool lastStrafeMode_ = false;
};

} // namespace metallic::render
