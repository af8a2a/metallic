#pragma once

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace metallic::render {

// ============================================================================
// M4.5C Procedural Multi-Segment Facial Performance & Co-Articulated Visemes
// Runs in parallel with any body pose, HKX clip, or M4.5B choreography timeline.
// ============================================================================

enum class CharacterFacialPerformancePreset : uint8_t {
    Off = 0,
    RunwayCoPerformance = 1, // 15.50s exact lock-step companion to M4.5B RunwayShowcase
    SoftGreeting = 2,        // 9.60s close-up conversational greeting + playful wink
    EmotionalSpectrum = 3,   // 12.00s full acting reel (joy, curiosity, pensive, wink, speech)
    Count = 4,
};

struct CharacterFacialPerformanceCue {
    std::string label;
    float durationSec = 2.5f;
    float blendInSec = 0.45f; // C2 quintic transition from previous emotional beat

    // Macro emotional targets (mapped cleanly to OpenRigLogic DNA Raw controls & PSDs)
    float moodHappy = 0.0f;
    float dialogueHappy = 0.0f;
    float moodSurprise = 0.0f;
    float moodSad = 0.0f;
    float moodPuzzled = 0.0f;
    float moodFear = 0.0f;
    float moodAnger = 0.0f;

    // Expressive eye/brow posture targets
    float squintL = 0.0f;
    float squintR = 0.0f;
    float browUpL = 0.0f;
    float browUpR = 0.0f;
    float browDownL = 0.0f;
    float browDownR = 0.0f;
    float browIn = 0.0f;

    // Micro-choreography accents layered on top of M4.4 RaceMenu head/eye gaze
    float headYawAccentDeg = 0.0f;
    float headPitchAccentDeg = 0.0f;
    float headRollAccentDeg = 0.0f;
    float gazeYawOffsetDeg = 0.0f;
    float gazePitchOffsetDeg = 0.0f;

    // Soft-speech viseme phoneme script (tokens separated by '-' or space; '.' = soft pause)
    // Supported tokens: ah/aah, ba/big, oh, ee/eee, oo/ooh, eh, bmp/m/b/p, fv/f/v, sh/ch, th, w
    std::string phonemeScript;
    float speechStartFrac = 0.14f;
    float speechEndFrac = 0.86f;
    float speechAmplitude = 0.72f;
    float speechBrowAccent = 0.16f; // Subtle rhythmic brow lift on stressed syllables
    float speechHeadNodDeg = 1.6f;  // Subtle conversational head nod synced to speech cadence

    // Optional timed expressive blink or playful wink inside this cue
    float blinkAtSec = -1.0f;       // >= 0 triggers natural double-eye expressive blink at cue offset
    float winkLeftStartSec = -1.0f; // >= 0 triggers charming asymmetric left wink
    float winkDurationSec = 0.48f;
};

struct CharacterFacialPerformanceSample {
    bool active = false;
    uint32_t cueIndex = 0u;
    uint32_t cueCount = 0u;
    std::string cueLabel;
    std::string activeVisemeLabel;
    float speechEnvelope = 0.0f; // [0..1] live co-articulated speech activity

    // Evaluated continuous emotion & brow channels
    float moodHappy = 0.0f;
    float dialogueHappy = 0.0f;
    float moodSurprise = 0.0f;
    float moodSad = 0.0f;
    float moodPuzzled = 0.0f;
    float moodFear = 0.0f;
    float moodAnger = 0.0f;

    float blinkL = 0.0f;
    float blinkR = 0.0f;
    float squintL = 0.0f;
    float squintR = 0.0f;
    float browUpL = 0.0f;
    float browUpR = 0.0f;
    float browDownL = 0.0f;
    float browDownR = 0.0f;
    float browInL = 0.0f;
    float browInR = 0.0f;

    // Evaluated 11-channel co-articulated soft-speech visemes
    float vAah = 0.0f;
    float vBigAah = 0.0f;
    float vOh = 0.0f;
    float vEee = 0.0f;
    float vOohQ = 0.0f;
    float vBMP = 0.0f;
    float vFV = 0.0f;
    float vEh = 0.0f;
    float vChJSh = 0.0f;
    float vTh = 0.0f;
    float vW = 0.0f;

    // Subtle head attitude & gaze accents layered cleanly onto M4.4 gaze
    float headYawAccentDeg = 0.0f;
    float headPitchAccentDeg = 0.0f;
    float headRollAccentDeg = 0.0f;
    float gazeYawOffsetDeg = 0.0f;
    float gazePitchOffsetDeg = 0.0f;
};

inline float facialQuinticSmoothstep(float t)
{
    t = std::clamp(t, 0.0f, 1.0f);
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

inline const char* characterFacialPerformanceName(CharacterFacialPerformancePreset preset)
{
    switch (preset) {
    case CharacterFacialPerformancePreset::Off:                 return "off";
    case CharacterFacialPerformancePreset::RunwayCoPerformance: return "runway";
    case CharacterFacialPerformancePreset::SoftGreeting:        return "greeting";
    case CharacterFacialPerformancePreset::EmotionalSpectrum:   return "spectrum";
    default:                                                    return "off";
    }
}

inline const char* characterFacialPerformanceDisplayName(CharacterFacialPerformancePreset preset)
{
    switch (preset) {
    case CharacterFacialPerformancePreset::Off:                 return "Off (Static Preset / Manual)";
    case CharacterFacialPerformancePreset::RunwayCoPerformance: return "Runway Co-Performance (15.5s Synced)";
    case CharacterFacialPerformancePreset::SoftGreeting:        return "Soft Greeting & Whisper (9.6s Portrait)";
    case CharacterFacialPerformancePreset::EmotionalSpectrum:   return "Emotional Acting Reel (12.0s Spectrum)";
    default:                                                    return "Off";
    }
}

inline std::optional<CharacterFacialPerformancePreset> parseCharacterFacialPerformancePreset(std::string_view text)
{
    std::string k;
    k.reserve(text.size());
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            k.push_back(static_cast<char>(std::tolower(c)));
        }
    }
    if (k == "off" || k == "none" || k == "manual") {
        return CharacterFacialPerformancePreset::Off;
    }
    if (k == "runway" || k == "coperformance" || k == "runwaycoperformance" || k == "sync" || k == "showcase") {
        return CharacterFacialPerformancePreset::RunwayCoPerformance;
    }
    if (k == "greeting" || k == "softgreeting" || k == "greet" || k == "speech" || k == "whisper" || k == "talk") {
        return CharacterFacialPerformancePreset::SoftGreeting;
    }
    if (k == "spectrum" || k == "emotionalspectrum" || k == "acting" || k == "reel" || k == "emotions") {
        return CharacterFacialPerformancePreset::EmotionalSpectrum;
    }
    return std::nullopt;
}

inline std::vector<CharacterFacialPerformanceCue> buildCharacterFacialPerformanceCues(
    CharacterFacialPerformancePreset preset)
{
    std::vector<CharacterFacialPerformanceCue> cues;
    if (preset == CharacterFacialPerformancePreset::RunwayCoPerformance) {
        // Exact 15.50s segment durations aligned 1:1 with M4.5B RunwayShowcase!
        // 0: [0.00..2.20] Poised Arrival (Runway_Idle)
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Poised Arrival";
            c.durationSec = 2.20f;
            c.blendInSec = 0.45f;
            c.moodHappy = 0.28f;
            c.dialogueHappy = 0.14f;
            c.squintL = 0.08f;
            c.squintR = 0.08f;
            c.browUpL = 0.06f;
            c.browUpR = 0.06f;
            c.headRollAccentDeg = 1.6f;
            c.phonemeScript = ". m eh .";
            c.speechStartFrac = 0.35f;
            c.speechEndFrac = 0.78f;
            c.speechAmplitude = 0.28f;
            c.speechBrowAccent = 0.06f;
            c.speechHeadNodDeg = 0.8f;
            cues.push_back(std::move(c));
        }
        // 1: [2.20..5.20] Catwalk Focus (Runway_Walk)
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Catwalk Poise";
            c.durationSec = 3.00f;
            c.blendInSec = 0.42f;
            c.moodHappy = 0.16f;
            c.dialogueHappy = 0.08f;
            c.squintL = 0.10f;
            c.squintR = 0.10f;
            c.browDownL = 0.05f;
            c.browDownR = 0.05f;
            c.headPitchAccentDeg = -1.2f;
            c.blinkAtSec = 0.22f;
            cues.push_back(std::move(c));
        }
        // 2: [5.20..6.90] 3/4 Turn Glance (Turn_Left90 +65 deg)
        {
            CharacterFacialPerformanceCue c{};
            c.label = "3/4 Turn Glance";
            c.durationSec = 1.70f;
            c.blendInSec = 0.36f;
            c.moodHappy = 0.36f;
            c.dialogueHappy = 0.18f;
            c.squintL = 0.14f;
            c.squintR = 0.14f;
            c.browUpL = 0.20f;
            c.browUpR = 0.12f; // Subtle curious asymmetric brow arch
            c.headRollAccentDeg = -2.2f;
            c.blinkAtSec = 0.18f;
            cues.push_back(std::move(c));
        }
        // 3: [6.90..9.10] Playful Wink & Soft Whisper (SVFI_BothHandsHip 3/4)
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Playful Wink & Whisper";
            c.durationSec = 2.20f;
            c.blendInSec = 0.40f;
            c.moodHappy = 0.56f;
            c.dialogueHappy = 0.26f;
            c.squintL = 0.24f;
            c.squintR = 0.18f;
            c.browUpR = 0.22f;
            c.headRollAccentDeg = 2.8f;
            c.winkLeftStartSec = 0.42f;
            c.winkDurationSec = 0.54f;
            c.phonemeScript = ". m ah oh ee .";
            c.speechStartFrac = 0.48f;
            c.speechEndFrac = 0.90f;
            c.speechAmplitude = 0.55f;
            c.speechBrowAccent = 0.12f;
            c.speechHeadNodDeg = 1.4f;
            cues.push_back(std::move(c));
        }
        // 4: [9.10..11.00] Bright Turn Return (Turn_Right90 -65 deg)
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Warm Return";
            c.durationSec = 1.90f;
            c.blendInSec = 0.38f;
            c.moodHappy = 0.44f;
            c.dialogueHappy = 0.22f;
            c.squintL = 0.15f;
            c.squintR = 0.15f;
            c.browUpL = 0.14f;
            c.browUpR = 0.14f;
            c.blinkAtSec = 0.30f;
            cues.push_back(std::move(c));
        }
        // 5: [11.00..13.80] Warm Greeting & Soft Hello (Ashe_Wave)
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Warm Soft Hello";
            c.durationSec = 2.80f;
            c.blendInSec = 0.36f;
            c.moodHappy = 0.72f;
            c.dialogueHappy = 0.38f;
            c.squintL = 0.28f;
            c.squintR = 0.28f;
            c.browUpL = 0.22f;
            c.browUpR = 0.22f;
            c.headRollAccentDeg = -2.0f;
            c.phonemeScript = "eh oh . w eh ah m . b ah ee .";
            c.speechStartFrac = 0.12f;
            c.speechEndFrac = 0.88f;
            c.speechAmplitude = 0.78f;
            c.speechBrowAccent = 0.18f;
            c.speechHeadNodDeg = 2.2f;
            cues.push_back(std::move(c));
        }
        // 6: [13.80..15.50] Serene Finale (Runway_Idle Finale)
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Serene Finale";
            c.durationSec = 1.70f;
            c.blendInSec = 0.48f;
            c.moodHappy = 0.32f;
            c.dialogueHappy = 0.15f;
            c.squintL = 0.10f;
            c.squintR = 0.10f;
            c.browUpL = 0.06f;
            c.browUpR = 0.06f;
            c.headRollAccentDeg = 1.4f;
            c.blinkAtSec = 0.45f;
            cues.push_back(std::move(c));
        }
    } else if (preset == CharacterFacialPerformancePreset::SoftGreeting) {
        // Total = 9.60s Portrait Conversational Acting
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Attentive Smile";
            c.durationSec = 1.80f;
            c.blendInSec = 0.45f;
            c.moodHappy = 0.36f;
            c.dialogueHappy = 0.16f;
            c.squintL = 0.12f;
            c.squintR = 0.12f;
            c.browUpL = 0.10f;
            c.browUpR = 0.10f;
            c.headRollAccentDeg = 1.8f;
            cues.push_back(std::move(c));
        }
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Soft Spoken Welcome";
            c.durationSec = 2.80f;
            c.blendInSec = 0.38f;
            c.moodHappy = 0.62f;
            c.dialogueHappy = 0.34f;
            c.squintL = 0.22f;
            c.squintR = 0.22f;
            c.browUpL = 0.18f;
            c.browUpR = 0.18f;
            c.phonemeScript = "eh oh . sh oh ah fv . w oo ee m .";
            c.speechStartFrac = 0.08f;
            c.speechEndFrac = 0.92f;
            c.speechAmplitude = 0.84f;
            c.speechBrowAccent = 0.22f;
            c.speechHeadNodDeg = 2.4f;
            c.blinkAtSec = 0.14f;
            cues.push_back(std::move(c));
        }
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Shy Thoughtful Glance";
            c.durationSec = 2.10f;
            c.blendInSec = 0.44f;
            c.moodHappy = 0.14f;
            c.moodPuzzled = 0.26f;
            c.moodSad = 0.10f;
            c.browUpL = 0.18f;
            c.browIn = 0.24f;
            c.headYawAccentDeg = -5.5f;
            c.headPitchAccentDeg = -3.0f;
            c.headRollAccentDeg = 3.2f;
            c.gazeYawOffsetDeg = -7.5f;
            c.gazePitchOffsetDeg = -8.0f;
            c.phonemeScript = ". m th m .";
            c.speechStartFrac = 0.30f;
            c.speechEndFrac = 0.76f;
            c.speechAmplitude = 0.44f;
            c.speechBrowAccent = 0.08f;
            c.speechHeadNodDeg = 0.9f;
            c.blinkAtSec = 0.20f;
            cues.push_back(std::move(c));
        }
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Delighted Wink & Laugh";
            c.durationSec = 1.60f;
            c.blendInSec = 0.34f;
            c.moodHappy = 0.80f;
            c.dialogueHappy = 0.42f;
            c.moodSurprise = 0.18f;
            c.squintL = 0.30f;
            c.squintR = 0.24f;
            c.browUpR = 0.30f;
            c.headRollAccentDeg = -2.8f;
            c.winkLeftStartSec = 0.36f;
            c.winkDurationSec = 0.50f;
            c.phonemeScript = ". ah ee .";
            c.speechStartFrac = 0.45f;
            c.speechEndFrac = 0.88f;
            c.speechAmplitude = 0.62f;
            c.speechBrowAccent = 0.14f;
            c.speechHeadNodDeg = 1.6f;
            cues.push_back(std::move(c));
        }
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Gentle Closing";
            c.durationSec = 1.30f;
            c.blendInSec = 0.44f;
            c.moodHappy = 0.38f;
            c.dialogueHappy = 0.18f;
            c.squintL = 0.12f;
            c.squintR = 0.12f;
            c.headRollAccentDeg = 1.5f;
            c.blinkAtSec = 0.35f;
            cues.push_back(std::move(c));
        }
    } else if (preset == CharacterFacialPerformancePreset::EmotionalSpectrum) {
        // Total = 12.00s Full Acting Spectrum (Wrinkles + Blush + LidShadow + Visemes)
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Serene Composure";
            c.durationSec = 1.80f;
            c.blendInSec = 0.45f;
            c.moodHappy = 0.22f;
            c.squintL = 0.06f;
            c.squintR = 0.06f;
            cues.push_back(std::move(c));
        }
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Radiant Joy & Speech";
            c.durationSec = 2.40f;
            c.blendInSec = 0.40f;
            c.moodHappy = 0.86f;
            c.dialogueHappy = 0.46f;
            c.squintL = 0.36f;
            c.squintR = 0.36f;
            c.browUpL = 0.18f;
            c.browUpR = 0.18f;
            c.phonemeScript = "eh ah . w oh m . ee .";
            c.speechStartFrac = 0.12f;
            c.speechEndFrac = 0.86f;
            c.speechAmplitude = 0.78f;
            c.speechBrowAccent = 0.18f;
            c.speechHeadNodDeg = 2.0f;
            cues.push_back(std::move(c));
        }
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Curious Wonder";
            c.durationSec = 2.20f;
            c.blendInSec = 0.36f;
            c.moodSurprise = 0.78f;
            c.browUpL = 0.68f;
            c.browUpR = 0.68f;
            c.headPitchAccentDeg = 3.5f;
            c.gazePitchOffsetDeg = 4.5f;
            c.phonemeScript = ". oh oo .";
            c.speechStartFrac = 0.20f;
            c.speechEndFrac = 0.78f;
            c.speechAmplitude = 0.72f;
            c.speechBrowAccent = 0.20f;
            c.speechHeadNodDeg = 1.0f;
            c.blinkAtSec = 0.12f;
            cues.push_back(std::move(c));
        }
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Pensive Thought";
            c.durationSec = 2.40f;
            c.blendInSec = 0.46f;
            c.moodSad = 0.36f;
            c.moodPuzzled = 0.45f;
            c.browIn = 0.62f;
            c.browDownL = 0.22f;
            c.browDownR = 0.22f;
            c.headYawAccentDeg = -6.0f;
            c.headPitchAccentDeg = -4.0f;
            c.headRollAccentDeg = 3.0f;
            c.gazeYawOffsetDeg = -6.5f;
            c.gazePitchOffsetDeg = -7.5f;
            c.phonemeScript = ". m fv .";
            c.speechStartFrac = 0.35f;
            c.speechEndFrac = 0.72f;
            c.speechAmplitude = 0.42f;
            c.blinkAtSec = 0.22f;
            cues.push_back(std::move(c));
        }
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Playful Wink";
            c.durationSec = 1.80f;
            c.blendInSec = 0.36f;
            c.moodHappy = 0.68f;
            c.dialogueHappy = 0.34f;
            c.squintL = 0.28f;
            c.squintR = 0.20f;
            c.browUpR = 0.28f;
            c.headRollAccentDeg = -3.0f;
            c.winkLeftStartSec = 0.36f;
            c.winkDurationSec = 0.56f;
            cues.push_back(std::move(c));
        }
        {
            CharacterFacialPerformanceCue c{};
            c.label = "Serene Return";
            c.durationSec = 1.40f;
            c.blendInSec = 0.46f;
            c.moodHappy = 0.26f;
            c.squintL = 0.08f;
            c.squintR = 0.08f;
            c.blinkAtSec = 0.40f;
            cues.push_back(std::move(c));
        }
    }
    return cues;
}

namespace detail {

inline float evalCueBlinkPulse(float dt)
{
    if (dt < 0.0f || dt >= 0.22f) {
        return 0.0f;
    }
    constexpr float kClose = 0.060f;
    constexpr float kHold = 0.025f;
    constexpr float kOpen = 0.135f;
    if (dt < kClose) {
        return std::sin((dt / kClose) * 1.5707963268f);
    }
    if (dt < kClose + kHold) {
        return 1.0f;
    }
    const float s = 1.0f - (dt - kClose - kHold) / kOpen;
    return s * s * (3.0f - 2.0f * s);
}

inline float evalCueWinkPulse(float dt, float totalDur)
{
    const float dur = std::max(totalDur, 0.20f);
    if (dt < 0.0f || dt >= dur) {
        return 0.0f;
    }
    const float closeDur = dur * 0.24f;
    const float holdDur = dur * 0.34f;
    const float openDur = dur - closeDur - holdDur;
    if (dt < closeDur) {
        return facialQuinticSmoothstep(dt / closeDur);
    }
    if (dt < closeDur + holdDur) {
        return 1.0f;
    }
    return 1.0f - facialQuinticSmoothstep((dt - closeDur - holdDur) / std::max(openDur, 1e-4f));
}

inline void evaluatePhonemeScriptCoArticulation(
    const CharacterFacialPerformanceCue& cue,
    float localT,
    float speechIntensityScale,
    CharacterFacialPerformanceSample& outSample)
{
    const float ampScale = std::clamp(speechIntensityScale, 0.0f, 2.0f) * std::clamp(cue.speechAmplitude, 0.0f, 1.5f);
    if (cue.phonemeScript.empty() || ampScale <= 1e-4f) {
        return;
    }

    // Tokenize compact phoneme sequence (tokens separated by whitespace / '-')
    std::vector<std::string_view> tokens;
    const std::string_view sv(cue.phonemeScript);
    size_t pos = 0u;
    while (pos < sv.size()) {
        while (pos < sv.size() && (sv[pos] == ' ' || sv[pos] == '-' || sv[pos] == ',' || sv[pos] == ';')) {
            ++pos;
        }
        const size_t start = pos;
        while (pos < sv.size() && sv[pos] != ' ' && sv[pos] != '-' && sv[pos] != ',' && sv[pos] != ';') {
            ++pos;
        }
        if (pos > start) {
            tokens.push_back(sv.substr(start, pos - start));
        }
    }
    if (tokens.empty()) {
        return;
    }

    const float cueDur = std::max(cue.durationSec, 0.10f);
    const float winStart = std::clamp(cue.speechStartFrac, 0.0f, 0.90f) * cueDur;
    const float winEnd = std::clamp(cue.speechEndFrac, winStart / cueDur + 0.05f, 1.0f) * cueDur;
    const float winDur = std::max(winEnd - winStart, 0.08f);
    if (localT < winStart - 0.14f || localT > winEnd + 0.14f) {
        return;
    }

    const float step = winDur / static_cast<float>(tokens.size());
    // Co-articulation half-width overlaps adjacent phonemes by ~1.35x step for silky lip glide
    const float halfWidth = std::clamp(step * 1.35f, 0.095f, 0.28f);

    float wAah = 0.0f, wBigAah = 0.0f, wOh = 0.0f, wEee = 0.0f, wOohQ = 0.0f;
    float wBMP = 0.0f, wFV = 0.0f, wEh = 0.0f, wChJSh = 0.0f, wTh = 0.0f, wW = 0.0f;
    float totalSpeechEnv = 0.0f;
    float browPulse = 0.0f;
    float nodPulse = 0.0f;
    float bestWeight = 0.0f;
    std::string_view bestTok;

    for (size_t i = 0u; i < tokens.size(); ++i) {
        const std::string_view tok = tokens[i];
        if (tok == "." || tok == "_" || tok == "sil") {
            continue;
        }
        const float center = winStart + (static_cast<float>(i) + 0.5f) * step;
        const float dist = std::abs(localT - center);
        if (dist >= halfWidth) {
            continue;
        }
        // Raised-cosine Hann kernel: C1-smooth lip onset/offset with natural co-articulation overlap
        const float k = 0.5f * (1.0f + std::cos((dist / halfWidth) * 3.1415926535f));
        const float w = k * ampScale;
        totalSpeechEnv = std::max(totalSpeechEnv, k * std::min(ampScale, 1.0f));
        if (w > bestWeight) {
            bestWeight = w;
            bestTok = tok;
        }

        // Stressed syllable cadence accent (gentle conversational brow raise & subtle chin nod)
        const bool stressed = (i % 2u == 0u);
        if (stressed) {
            browPulse = std::max(browPulse, k);
            nodPulse = std::max(nodPulse, k);
        }

        if (tok == "ah" || tok == "aah") {
            wAah = std::max(wAah, 0.58f * w);
            wEh  = std::max(wEh,  0.14f * w);
        } else if (tok == "ba" || tok == "big" || tok == "bigaah") {
            wBigAah = std::max(wBigAah, 0.52f * w);
            wAah    = std::max(wAah,    0.25f * w);
        } else if (tok == "oh") {
            wOh   = std::max(wOh,   0.64f * w);
            wAah  = std::max(wAah,  0.14f * w);
        } else if (tok == "ee" || tok == "eee" || tok == "i") {
            wEee  = std::max(wEee,  0.62f * w);
            wEh   = std::max(wEh,   0.18f * w);
        } else if (tok == "oo" || tok == "ooh" || tok == "oohq") {
            wOohQ = std::max(wOohQ, 0.68f * w);
            wW    = std::max(wW,    0.22f * w);
        } else if (tok == "eh") {
            wEh   = std::max(wEh,   0.62f * w);
            wAah  = std::max(wAah,  0.22f * w);
        } else if (tok == "bmp" || tok == "m" || tok == "b" || tok == "p") {
            wBMP  = std::max(wBMP,  0.76f * w);
        } else if (tok == "fv" || tok == "f" || tok == "v") {
            wFV   = std::max(wFV,   0.70f * w);
        } else if (tok == "sh" || tok == "ch" || tok == "chjsh") {
            wChJSh = std::max(wChJSh, 0.64f * w);
            wOohQ  = std::max(wOohQ,  0.16f * w);
        } else if (tok == "th") {
            wTh   = std::max(wTh,   0.60f * w);
            wAah  = std::max(wAah,  0.12f * w);
        } else if (tok == "w") {
            wW    = std::max(wW,    0.66f * w);
            wOohQ = std::max(wOohQ, 0.24f * w);
        }
    }

    // Cohen-Massaro bilabial closure dominance: when M/B/P presses lips closed, suppress open jaw vowels cleanly!
    const float bilabialSuppress = 1.0f - std::clamp(wBMP * 0.90f, 0.0f, 0.90f);
    const float labiodentalSuppress = 1.0f - std::clamp(wFV * 0.55f, 0.0f, 0.55f);
    const float openGate = bilabialSuppress * labiodentalSuppress;

    outSample.vAah    = std::clamp(wAah * openGate, 0.0f, 0.95f);
    outSample.vBigAah = std::clamp(wBigAah * openGate, 0.0f, 0.85f);
    outSample.vOh     = std::clamp(wOh * openGate, 0.0f, 0.95f);
    outSample.vEee    = std::clamp(wEee * bilabialSuppress, 0.0f, 0.95f);
    outSample.vOohQ   = std::clamp(wOohQ * bilabialSuppress, 0.0f, 0.95f);
    outSample.vEh     = std::clamp(wEh * openGate, 0.0f, 0.95f);
    outSample.vBMP    = std::clamp(wBMP, 0.0f, 1.0f);
    outSample.vFV     = std::clamp(wFV, 0.0f, 1.0f);
    outSample.vChJSh  = std::clamp(wChJSh * bilabialSuppress, 0.0f, 0.95f);
    outSample.vTh     = std::clamp(wTh * bilabialSuppress, 0.0f, 0.95f);
    outSample.vW      = std::clamp(wW * bilabialSuppress, 0.0f, 0.95f);

    outSample.speechEnvelope = std::clamp(totalSpeechEnv, 0.0f, 1.0f);
    if (!bestTok.empty() && bestWeight > 0.06f) {
        outSample.activeVisemeLabel = std::string(bestTok);
    }
    const float bAccent = browPulse * std::clamp(cue.speechBrowAccent, 0.0f, 0.6f) * std::min(ampScale, 1.25f);
    outSample.browUpL = std::clamp(outSample.browUpL + bAccent, 0.0f, 1.1f);
    outSample.browUpR = std::clamp(outSample.browUpR + bAccent, 0.0f, 1.1f);
    outSample.headPitchAccentDeg -= nodPulse * cue.speechHeadNodDeg * std::min(ampScale, 1.2f);
}

} // namespace detail

inline CharacterFacialPerformanceSample evaluateCharacterFacialPerformance(
    const std::vector<CharacterFacialPerformanceCue>& cues,
    float timelineTimeSec,
    bool loop,
    float expressionIntensityScale,
    float speechIntensityScale,
    bool enableSpeechVisemes,
    bool enableMicroHeadGazeAccents)
{
    CharacterFacialPerformanceSample out{};
    if (cues.empty()) {
        return out;
    }

    float totalDur = 0.0f;
    for (const auto& c : cues) {
        totalDur += std::max(c.durationSec, 0.05f);
    }
    if (totalDur <= 1e-4f) {
        return out;
    }

    float tau = timelineTimeSec;
    if (loop) {
        tau = std::fmod(tau, totalDur);
        if (tau < 0.0f) { tau += totalDur; }
    } else {
        tau = std::clamp(tau, 0.0f, totalDur);
    }

    float accT = 0.0f;
    uint32_t cueIdx = static_cast<uint32_t>(cues.size() - 1u);
    float localT = 0.0f;
    for (size_t i = 0u; i < cues.size(); ++i) {
        const float d = std::max(cues[i].durationSec, 0.05f);
        if (tau < accT + d || i + 1u == cues.size()) {
            cueIdx = static_cast<uint32_t>(i);
            localT = std::clamp(tau - accT, 0.0f, d);
            break;
        }
        accT += d;
    }

    const auto& cur = cues[cueIdx];
    const uint32_t prevIdx = (cueIdx == 0u) ? static_cast<uint32_t>(cues.size() - 1u) : (cueIdx - 1u);
    const auto& prev = cues[prevIdx];
    const float curDur = std::max(cur.durationSec, 0.05f);
    const float blendDur = std::min(std::max(cur.blendInSec, 0.0f), curDur * 0.48f);
    const bool blendFromPrev = (cueIdx > 0u || loop) && (blendDur > 1e-4f) && (localT < blendDur);
    const float a = blendFromPrev ? facialQuinticSmoothstep(localT / blendDur) : 1.0f;
    const float exprScale = std::clamp(expressionIntensityScale, 0.0f, 1.5f);

    auto mixExpr = [&](float prevVal, float curVal) -> float {
        return std::clamp((prevVal * (1.0f - a) + curVal * a) * exprScale, 0.0f, 1.2f);
    };
    auto mixAngle = [&](float prevVal, float curVal) -> float {
        return prevVal * (1.0f - a) + curVal * a;
    };

    out.active = true;
    out.cueIndex = cueIdx;
    out.cueCount = static_cast<uint32_t>(cues.size());
    out.cueLabel = cur.label;

    out.moodHappy     = mixExpr(prev.moodHappy,     cur.moodHappy);
    out.dialogueHappy = mixExpr(prev.dialogueHappy, cur.dialogueHappy);
    out.moodSurprise  = mixExpr(prev.moodSurprise,  cur.moodSurprise);
    out.moodSad       = mixExpr(prev.moodSad,       cur.moodSad);
    out.moodPuzzled   = mixExpr(prev.moodPuzzled,   cur.moodPuzzled);
    out.moodFear      = mixExpr(prev.moodFear,      cur.moodFear);
    out.moodAnger     = mixExpr(prev.moodAnger,     cur.moodAnger);

    out.squintL       = mixExpr(prev.squintL,   cur.squintL);
    out.squintR       = mixExpr(prev.squintR,   cur.squintR);
    out.browUpL       = mixExpr(prev.browUpL,   cur.browUpL);
    out.browUpR       = mixExpr(prev.browUpR,   cur.browUpR);
    out.browDownL     = mixExpr(prev.browDownL, cur.browDownL);
    out.browDownR     = mixExpr(prev.browDownR, cur.browDownR);
    const float bIn   = mixExpr(prev.browIn,    cur.browIn);
    out.browInL = bIn;
    out.browInR = bIn;

    if (enableMicroHeadGazeAccents) {
        out.headYawAccentDeg   = mixAngle(prev.headYawAccentDeg,   cur.headYawAccentDeg);
        out.headPitchAccentDeg = mixAngle(prev.headPitchAccentDeg, cur.headPitchAccentDeg);
        out.headRollAccentDeg  = mixAngle(prev.headRollAccentDeg,  cur.headRollAccentDeg);
        out.gazeYawOffsetDeg   = mixAngle(prev.gazeYawOffsetDeg,   cur.gazeYawOffsetDeg);
        out.gazePitchOffsetDeg = mixAngle(prev.gazePitchOffsetDeg, cur.gazePitchOffsetDeg);
    }

    // Expressive cue-timed blink & asymmetric playful wink
    if (cur.blinkAtSec >= 0.0f) {
        const float b = detail::evalCueBlinkPulse(localT - cur.blinkAtSec);
        out.blinkL = std::max(out.blinkL, b);
        out.blinkR = std::max(out.blinkR, b);
    }
    if (cur.winkLeftStartSec >= 0.0f) {
        const float w = detail::evalCueWinkPulse(localT - cur.winkLeftStartSec, cur.winkDurationSec);
        if (w > 1e-4f) {
            out.blinkL  = std::max(out.blinkL,  0.94f * w);
            out.squintL = std::clamp(out.squintL + 0.34f * w, 0.0f, 1.15f);
            out.browUpR = std::clamp(out.browUpR + 0.16f * w, 0.0f, 1.15f);
            out.moodHappy = std::clamp(out.moodHappy + 0.14f * w, 0.0f, 1.15f);
        }
    }

    // Co-articulated soft-speech visemes + rhythmic brow/nod micro-accents
    if (enableSpeechVisemes) {
        detail::evaluatePhonemeScriptCoArticulation(cur, localT, speechIntensityScale, out);
    }

    return out;
}

} // namespace metallic::render
