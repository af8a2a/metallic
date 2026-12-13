#include <dna/BinaryStreamReader.h>
#include <dna/BinaryStreamWriter.h>
#include <dna/Configuration.h>
#include <dna/layers/Descriptor.h>
#include <dna/types/Vector3.h>
#include <json.hpp>
#include <pma/ScopedPtr.h>
#include <pma/resources/AlignedMemoryResource.h>
#include <riglogic/RigLogic.h>
#include <status/Status.h>
#include <trio/streams/FileStream.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

struct GuiToRawRow {
    uint16_t guiIdx = 0u;
    uint16_t rawIdx = 0u;
    float from = 0.0f;
    float to = 1.0f;
    float slope = 1.0f;
    float cut = 0.0f;
};

struct PsdDef {
    std::string name;
    std::vector<std::pair<std::string, float>> terms; // (rawControlName, weight)
};

struct PsdBsCorrective {
    std::string psdName;
    std::string targetName;
    float weight = 0.0f;
};

struct AnimMapRow {
    uint16_t inputIdx = 0u; // index into [Raw, PSD]
    uint16_t outputIdx = 0u;
    float from = 0.0f;
    float to = 1.0f;
    float slope = 1.0f;
    float cut = 0.0f;
};

void printUsage() {
    std::cout
        << "Usage: RigDnaBuilder --output <out.dna> [--mcchar <character.mcchar.json>] [--name <CharacterName>] [--no-verify]\n";
}

bool checkStatus(const char* context) {
    if (!sc::Status::isOk()) {
        const auto st = sc::Status::get();
        std::cerr << "[RigDnaBuilder] ERROR (" << context << "): "
                  << (st.message ? st.message : "unknown OpenRigLogic status error") << "\n";
        return false;
    }
    return true;
}

} // namespace

int main(int argc, char** argv) {
    std::filesystem::path outputPath;
    std::filesystem::path mccharPath;
    std::string characterName = "AnnieFullBody";
    bool verify = true;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if ((arg == "--output" || arg == "-o") && i + 1 < argc) {
            outputPath = argv[++i];
        } else if (arg == "--mcchar" && i + 1 < argc) {
            mccharPath = argv[++i];
        } else if (arg == "--name" && i + 1 < argc) {
            characterName = argv[++i];
        } else if (arg == "--no-verify") {
            verify = false;
        } else if (arg == "--help" || arg == "-h") {
            printUsage();
            return 0;
        } else {
            std::cerr << "[RigDnaBuilder] Unknown argument: " << arg << "\n";
            printUsage();
            return 1;
        }
    }

    if (outputPath.empty()) {
        std::cerr << "[RigDnaBuilder] Missing required --output <path.dna>\n";
        printUsage();
        return 1;
    }

    // Optional validation against mcchar.json facial morphCatalog
    std::unordered_set<std::string> catalogMorphs;
    if (!mccharPath.empty()) {
        std::ifstream ifs(mccharPath);
        if (!ifs) {
            std::cerr << "[RigDnaBuilder] Failed to open mcchar.json: " << mccharPath.string() << "\n";
            return 1;
        }
        nlohmann::json mcJson;
        try {
            ifs >> mcJson;
        } catch (const std::exception& e) {
            std::cerr << "[RigDnaBuilder] Invalid JSON in mcchar.json: " << e.what() << "\n";
            return 1;
        }
        if (mcJson.contains("name") && mcJson["name"].is_string() && characterName == "AnnieFullBody") {
            characterName = mcJson["name"].get<std::string>();
        }
        if (mcJson.contains("morphCatalog") && mcJson["morphCatalog"].is_object()) {
            for (const char* part : {"head", "mouth"}) {
                if (mcJson["morphCatalog"].contains(part) && mcJson["morphCatalog"][part].is_array()) {
                    for (const auto& entry : mcJson["morphCatalog"][part]) {
                        if (entry.is_string()) {
                            catalogMorphs.insert(entry.get<std::string>());
                        } else if (entry.is_object() && entry.contains("name") && entry["name"].is_string()) {
                            catalogMorphs.insert(entry["name"].get<std::string>());
                        }
                    }
                }
            }
        }
        std::cout << "[RigDnaBuilder] Loaded mcchar.json (" << characterName
                  << "), found " << catalogMorphs.size() << " head/mouth morphs in catalog.\n";
    }

    // ------------------------------------------------------------------------
    // 1. Define Joints (3 joints: Head root + exact spherical virtual eyeballs)
    // ------------------------------------------------------------------------
    const std::vector<std::string> jointNames = {
        "NPC Head [Head]",
        "__Metallic_EyeL",
        "__Metallic_EyeR",
    };
    const std::vector<uint16_t> jointHierarchy = {0u, 0u, 0u};
    const std::vector<dna::Vector3> neutralT(jointNames.size(), dna::Vector3{0.0f, 0.0f, 0.0f});
    const std::vector<dna::Vector3> neutralR(jointNames.size(), dna::Vector3{0.0f, 0.0f, 0.0f});

    // ------------------------------------------------------------------------
    // 2. Define Raw Controls (25 curated Skyrim facial morphs + 8 per-eye gaze channels)
    // ------------------------------------------------------------------------
    const std::vector<std::string> baseFacialMorphs = {
        "BlinkLeft",      "BlinkRight",
        "SquintLeft",     "SquintRight",
        "LookUp",         "LookDown",
        "BrowUpLeft",     "BrowUpRight",
        "BrowDownLeft",   "BrowDownRight",
        "BrowInLeft",     "BrowInRight",
        "MoodHappy",      "DialogueHappy",
        "MoodSurprise",   "MoodSad",
        "MoodAnger",      "MoodPuzzled",
        "MoodFear",       "MoodDisgusted",
        "Aah",            "BigAah",
        "Oh",             "Eee",
        "OohQ",
    };
    const std::vector<std::string> eyeGazeRaws = {
        "EyeLookLeftL",   "EyeLookRightL",  "EyeLookUpL",  "EyeLookDownL",
        "EyeLookLeftR",   "EyeLookRightR",  "EyeLookUpR",  "EyeLookDownR",
    };

    if (!catalogMorphs.empty()) {
        for (const auto& morphName : baseFacialMorphs) {
            if (!catalogMorphs.contains(morphName)) {
                std::cerr << "[RigDnaBuilder] WARNING: morph '" << morphName
                          << "' not found in mcchar.json morphCatalog.\n";
            }
        }
    }

    std::vector<std::string> rawControlNames = baseFacialMorphs;
    rawControlNames.insert(rawControlNames.end(), eyeGazeRaws.begin(), eyeGazeRaws.end());

    std::unordered_map<std::string, uint16_t> rawIdx;
    for (uint16_t i = 0u; i < rawControlNames.size(); ++i) {
        rawIdx.emplace(rawControlNames[i], i);
    }

    // ------------------------------------------------------------------------
    // 3. Define GUI Controls (24 artist-friendly controls, including bidirectional gaze)
    // ------------------------------------------------------------------------
    const std::vector<std::string> guiControlNames = {
        "CTRL_eyeBlinkL",
        "CTRL_eyeBlinkR",
        "CTRL_eyeSquintL",
        "CTRL_eyeSquintR",
        "CTRL_eyeGazeYaw",    // [-1..+1]: +1 = character left (+Y), -1 = character right (-Y)
        "CTRL_eyeGazePitch",  // [-1..+1]: +1 = up (-X), -1 = down (+X)
        "CTRL_browRaiseL",
        "CTRL_browRaiseR",
        "CTRL_browLowerL",
        "CTRL_browLowerR",
        "CTRL_browFurrow",
        "CTRL_softSmile",
        "CTRL_warmSmile",
        "CTRL_surprised",
        "CTRL_pensive",
        "CTRL_fierce",
        "CTRL_fear",
        "CTRL_disgust",
        "CTRL_puzzled",
        "CTRL_jawOpen",
        "CTRL_lipOh",
        "CTRL_lipWide",
        "CTRL_lipPucker",
        "CTRL_playfulWink",
    };
    std::unordered_map<std::string, uint16_t> guiIdx;
    for (uint16_t i = 0u; i < guiControlNames.size(); ++i) {
        guiIdx.emplace(guiControlNames[i], i);
    }

    std::vector<GuiToRawRow> guiToRaw;
    auto addGuiMap = [&](const char* gName, const char* rName, float from, float to, float slope, float cut = 0.0f) {
        guiToRaw.push_back(GuiToRawRow{guiIdx.at(gName), rawIdx.at(rName), from, to, slope, cut});
    };
    auto addGuiLinear = [&](const char* gName, const char* rName, float slope = 1.0f) {
        addGuiMap(gName, rName, 0.0f, 1.0f, slope, 0.0f);
    };

    addGuiLinear("CTRL_eyeBlinkL", "BlinkLeft", 1.0f);
    addGuiLinear("CTRL_eyeBlinkR", "BlinkRight", 1.0f);
    addGuiLinear("CTRL_eyeSquintL", "SquintLeft", 1.0f);
    addGuiLinear("CTRL_eyeSquintR", "SquintRight", 1.0f);

    // Bidirectional gaze yaw/pitch using OpenRigLogic ConditionalTable split intervals
    addGuiMap("CTRL_eyeGazeYaw", "EyeLookLeftL", 0.0f, 1.0f, 1.0f, 0.0f);
    addGuiMap("CTRL_eyeGazeYaw", "EyeLookLeftR", 0.0f, 1.0f, 1.0f, 0.0f);
    addGuiMap("CTRL_eyeGazeYaw", "EyeLookRightL", -1.0f, 0.0f, -1.0f, 0.0f);
    addGuiMap("CTRL_eyeGazeYaw", "EyeLookRightR", -1.0f, 0.0f, -1.0f, 0.0f);

    addGuiMap("CTRL_eyeGazePitch", "EyeLookUpL", 0.0f, 1.0f, 1.0f, 0.0f);
    addGuiMap("CTRL_eyeGazePitch", "EyeLookUpR", 0.0f, 1.0f, 1.0f, 0.0f);
    addGuiMap("CTRL_eyeGazePitch", "LookUp", 0.0f, 1.0f, 0.50f, 0.0f);
    addGuiMap("CTRL_eyeGazePitch", "EyeLookDownL", -1.0f, 0.0f, -1.0f, 0.0f);
    addGuiMap("CTRL_eyeGazePitch", "EyeLookDownR", -1.0f, 0.0f, -1.0f, 0.0f);
    addGuiMap("CTRL_eyeGazePitch", "LookDown", -1.0f, 0.0f, -0.65f, 0.0f);

    addGuiLinear("CTRL_browRaiseL", "BrowUpLeft", 1.0f);
    addGuiLinear("CTRL_browRaiseR", "BrowUpRight", 1.0f);
    addGuiLinear("CTRL_browLowerL", "BrowDownLeft", 1.0f);
    addGuiLinear("CTRL_browLowerR", "BrowDownRight", 1.0f);
    addGuiLinear("CTRL_browFurrow", "BrowInLeft", 1.0f);
    addGuiLinear("CTRL_browFurrow", "BrowInRight", 1.0f);

    // High-level macro expression controls
    addGuiLinear("CTRL_softSmile", "MoodHappy", 0.42f);
    addGuiLinear("CTRL_softSmile", "DialogueHappy", 0.22f);
    addGuiLinear("CTRL_softSmile", "SquintLeft", 0.16f);
    addGuiLinear("CTRL_softSmile", "SquintRight", 0.16f);

    addGuiLinear("CTRL_warmSmile", "MoodHappy", 0.72f);
    addGuiLinear("CTRL_warmSmile", "DialogueHappy", 0.38f);
    addGuiLinear("CTRL_warmSmile", "SquintLeft", 0.42f);
    addGuiLinear("CTRL_warmSmile", "SquintRight", 0.42f);
    addGuiLinear("CTRL_warmSmile", "BrowUpLeft", 0.12f);
    addGuiLinear("CTRL_warmSmile", "BrowUpRight", 0.12f);

    addGuiLinear("CTRL_surprised", "MoodSurprise", 0.72f);
    addGuiLinear("CTRL_surprised", "BrowUpLeft", 0.70f);
    addGuiLinear("CTRL_surprised", "BrowUpRight", 0.70f);
    addGuiLinear("CTRL_surprised", "LookUp", 0.32f);
    addGuiLinear("CTRL_surprised", "Oh", 0.34f);

    addGuiLinear("CTRL_pensive", "MoodSad", 0.38f);
    addGuiLinear("CTRL_pensive", "BrowInLeft", 0.46f);
    addGuiLinear("CTRL_pensive", "BrowInRight", 0.46f);
    addGuiLinear("CTRL_pensive", "BrowUpLeft", 0.22f);
    addGuiLinear("CTRL_pensive", "BrowUpRight", 0.22f);
    addGuiLinear("CTRL_pensive", "LookDown", 0.25f);

    addGuiLinear("CTRL_fierce", "MoodAnger", 0.65f);
    addGuiLinear("CTRL_fierce", "BrowDownLeft", 0.72f);
    addGuiLinear("CTRL_fierce", "BrowDownRight", 0.72f);
    addGuiLinear("CTRL_fierce", "BrowInLeft", 0.50f);
    addGuiLinear("CTRL_fierce", "BrowInRight", 0.50f);
    addGuiLinear("CTRL_fierce", "SquintLeft", 0.32f);
    addGuiLinear("CTRL_fierce", "SquintRight", 0.32f);

    addGuiLinear("CTRL_fear", "MoodFear", 0.68f);
    addGuiLinear("CTRL_fear", "BrowUpLeft", 0.55f);
    addGuiLinear("CTRL_fear", "BrowUpRight", 0.55f);
    addGuiLinear("CTRL_fear", "BrowInLeft", 0.45f);
    addGuiLinear("CTRL_fear", "BrowInRight", 0.45f);
    addGuiLinear("CTRL_fear", "Aah", 0.28f);

    addGuiLinear("CTRL_disgust", "MoodDisgusted", 0.68f);
    addGuiLinear("CTRL_disgust", "SquintLeft", 0.38f);
    addGuiLinear("CTRL_disgust", "SquintRight", 0.38f);
    addGuiLinear("CTRL_disgust", "BrowDownLeft", 0.35f);
    addGuiLinear("CTRL_disgust", "BrowDownRight", 0.35f);

    addGuiLinear("CTRL_puzzled", "MoodPuzzled", 0.65f);
    addGuiLinear("CTRL_puzzled", "BrowUpLeft", 0.45f);
    addGuiLinear("CTRL_puzzled", "BrowDownRight", 0.35f);
    addGuiLinear("CTRL_puzzled", "BrowInRight", 0.35f);

    addGuiLinear("CTRL_jawOpen", "BigAah", 0.85f);
    addGuiLinear("CTRL_jawOpen", "Aah", 0.25f);
    addGuiLinear("CTRL_lipOh", "Oh", 1.0f);
    addGuiLinear("CTRL_lipWide", "Eee", 1.0f);
    addGuiLinear("CTRL_lipPucker", "OohQ", 1.0f);

    addGuiLinear("CTRL_playfulWink", "BlinkLeft", 0.95f);
    addGuiLinear("CTRL_playfulWink", "MoodHappy", 0.55f);
    addGuiLinear("CTRL_playfulWink", "DialogueHappy", 0.28f);
    addGuiLinear("CTRL_playfulWink", "SquintRight", 0.28f);
    addGuiLinear("CTRL_playfulWink", "BrowUpRight", 0.32f);

    // ------------------------------------------------------------------------
    // 4. Define 18 Anatomical Anti-Clipping & Antagonism PSD Combinations
    // ------------------------------------------------------------------------
    const std::vector<PsdDef> psdDefs = {
        {"PSD_BlinkL_SquintL",          {{"BlinkLeft", 1.0f},     {"SquintLeft", 1.0f}}},
        {"PSD_BlinkR_SquintR",          {{"BlinkRight", 1.0f},    {"SquintRight", 1.0f}}},
        {"PSD_BlinkL_LookDown",         {{"BlinkLeft", 1.0f},     {"LookDown", 1.0f}}},
        {"PSD_BlinkR_LookDown",         {{"BlinkRight", 1.0f},    {"LookDown", 1.0f}}},
        {"PSD_BlinkL_LookUp",           {{"BlinkLeft", 1.0f},     {"LookUp", 1.0f}}},
        {"PSD_BlinkR_LookUp",           {{"BlinkRight", 1.0f},    {"LookUp", 1.0f}}},
        {"PSD_BrowUpL_BrowDownL",       {{"BrowUpLeft", 1.0f},    {"BrowDownLeft", 1.0f}}},
        {"PSD_BrowUpR_BrowDownR",       {{"BrowUpRight", 1.0f},   {"BrowDownRight", 1.0f}}},
        {"PSD_MoodHappy_BigAah",        {{"MoodHappy", 1.0f},     {"BigAah", 1.0f}}},
        {"PSD_MoodHappy_Aah",           {{"MoodHappy", 1.0f},     {"Aah", 1.0f}}},
        {"PSD_MoodHappy_Oh",            {{"MoodHappy", 1.0f},     {"Oh", 1.0f}}},
        {"PSD_MoodHappy_OohQ",          {{"MoodHappy", 1.0f},     {"OohQ", 1.0f}}},
        {"PSD_MoodHappy_MoodSad",       {{"MoodHappy", 1.0f},     {"MoodSad", 1.0f}}},
        {"PSD_MoodAnger_MoodSurprise",  {{"MoodAnger", 1.0f},     {"MoodSurprise", 1.0f}}},
        {"PSD_BlinkL_EyeLookDownL",     {{"BlinkLeft", 1.0f},     {"EyeLookDownL", 1.0f}}},
        {"PSD_BlinkR_EyeLookDownR",     {{"BlinkRight", 1.0f},    {"EyeLookDownR", 1.0f}}},
        {"PSD_BlinkL_EyeLookUpL",       {{"BlinkLeft", 1.0f},     {"EyeLookUpL", 1.0f}}},
        {"PSD_BlinkR_EyeLookUpR",       {{"BlinkRight", 1.0f},    {"EyeLookUpR", 1.0f}}},
    };

    const uint16_t rawCount = static_cast<uint16_t>(rawControlNames.size());
    const uint16_t psdCount = static_cast<uint16_t>(psdDefs.size());
    std::unordered_map<std::string, uint16_t> psdControlIdx; // index in [rawCount .. rawCount + psdCount - 1]
    std::vector<uint16_t> psdRows;
    std::vector<uint16_t> psdCols;
    std::vector<float> psdWeights;
    for (uint16_t p = 0u; p < psdCount; ++p) {
        const uint16_t outInputIdx = static_cast<uint16_t>(rawCount + p);
        psdControlIdx.emplace(psdDefs[p].name, outInputIdx);
        for (const auto& [rName, w] : psdDefs[p].terms) {
            psdRows.push_back(outInputIdx);
            psdCols.push_back(rawIdx.at(rName));
            psdWeights.push_back(w);
        }
    }

    // Signed PSD-to-base-morph anti-clipping corrective decomposition stored in DNA Descriptor MetaData
    const std::vector<PsdBsCorrective> psdBsCorrectives = {
        // Eyelid closure x cheek squint: prevent lower cheek/lid push from colliding with closed lashes
        {"PSD_BlinkL_SquintL",         "SquintLeft",    -0.82f},
        {"PSD_BlinkL_SquintL",         "BlinkLeft",     -0.10f},
        {"PSD_BlinkR_SquintR",         "SquintRight",   -0.82f},
        {"PSD_BlinkR_SquintR",         "BlinkRight",    -0.10f},
        // Eyelid closure x LookDown: eliminate over-closure lash/lid penetration when blinking while looking down
        {"PSD_BlinkL_LookDown",        "LookDown",      -0.50f},
        {"PSD_BlinkR_LookDown",        "LookDown",      -0.50f},
        // Eyelid closure x LookUp: prevent upper lid pull from tearing open a closed blink
        {"PSD_BlinkL_LookUp",          "LookUp",        -0.50f},
        {"PSD_BlinkR_LookUp",          "LookUp",        -0.50f},
        // Opposing brow muscles: eliminate crease folding when frontalis + corrugator activate together
        {"PSD_BrowUpL_BrowDownL",      "BrowUpLeft",    -0.60f},
        {"PSD_BrowUpL_BrowDownL",      "BrowDownLeft",  -0.60f},
        {"PSD_BrowUpR_BrowDownR",      "BrowUpRight",   -0.60f},
        {"PSD_BrowUpR_BrowDownR",      "BrowDownRight", -0.60f},
        // Smile x wide jaw / rounded lips: prevent extreme lip-corner pinching + add subtle Duchenne cheek lift
        {"PSD_MoodHappy_BigAah",       "MoodHappy",     -0.45f},
        {"PSD_MoodHappy_BigAah",       "BigAah",        -0.22f},
        {"PSD_MoodHappy_BigAah",       "DialogueHappy", -0.20f},
        {"PSD_MoodHappy_BigAah",       "SquintLeft",    +0.18f},
        {"PSD_MoodHappy_BigAah",       "SquintRight",   +0.18f},
        {"PSD_MoodHappy_Aah",          "MoodHappy",     -0.25f},
        {"PSD_MoodHappy_Aah",          "Aah",           -0.15f},
        {"PSD_MoodHappy_Oh",           "MoodHappy",     -0.45f},
        {"PSD_MoodHappy_Oh",           "Oh",            -0.25f},
        {"PSD_MoodHappy_OohQ",         "MoodHappy",     -0.50f},
        {"PSD_MoodHappy_OohQ",         "OohQ",          -0.25f},
        // Emotional antagonism suppression
        {"PSD_MoodHappy_MoodSad",      "MoodHappy",     -0.55f},
        {"PSD_MoodHappy_MoodSad",      "MoodSad",       -0.55f},
        {"PSD_MoodAnger_MoodSurprise", "MoodAnger",     -0.50f},
        {"PSD_MoodAnger_MoodSurprise", "MoodSurprise",  -0.50f},
    };
    nlohmann::json corrJson = nlohmann::json::array();
    for (const auto& c : psdBsCorrectives) {
        corrJson.push_back({{"psd", c.psdName}, {"target", c.targetName}, {"weight", c.weight}});
    }
    const std::string corrJsonStr = corrJson.dump();

    // ------------------------------------------------------------------------
    // 5. BlendShape Channels (25 base facial morphs + 18 PSD channels = 43)
    // ------------------------------------------------------------------------
    std::vector<std::string> blendShapeNames = baseFacialMorphs;
    for (const auto& p : psdDefs) {
        blendShapeNames.push_back(p.name);
    }
    std::vector<uint16_t> bsInputIndices;
    std::vector<uint16_t> bsOutputIndices;
    bsInputIndices.reserve(blendShapeNames.size());
    bsOutputIndices.reserve(blendShapeNames.size());
    for (uint16_t i = 0u; i < baseFacialMorphs.size(); ++i) {
        bsInputIndices.push_back(rawIdx.at(baseFacialMorphs[i]));
        bsOutputIndices.push_back(i);
    }
    for (uint16_t p = 0u; p < psdCount; ++p) {
        bsInputIndices.push_back(static_cast<uint16_t>(rawCount + p));
        bsOutputIndices.push_back(static_cast<uint16_t>(baseFacialMorphs.size() + p));
    }

    // ------------------------------------------------------------------------
    // 6. Joint Matrix (BPCM Joint Group 0: drives __Metallic_EyeL & __Metallic_EyeR)
    //    Row layout per joint (9 attrs): [tx, ty, tz, rx, ry, rz, sx, sy, sz]
    //    Metallic eye convention: +Y yaw = character left (+X), -X pitch = look up (+Y)
    // ------------------------------------------------------------------------
    const std::vector<uint16_t> jgJointIndices = {1u, 2u};
    const std::vector<uint16_t> jgOutputRows = {
        static_cast<uint16_t>(1u * 9u + 3u), // __Metallic_EyeL.rx (pitch)
        static_cast<uint16_t>(1u * 9u + 4u), // __Metallic_EyeL.ry (yaw)
        static_cast<uint16_t>(2u * 9u + 3u), // __Metallic_EyeR.rx (pitch)
        static_cast<uint16_t>(2u * 9u + 4u), // __Metallic_EyeR.ry (yaw)
    };
    const std::vector<uint16_t> jgInputCols = {
        rawIdx.at("EyeLookLeftL"),
        rawIdx.at("EyeLookRightL"),
        rawIdx.at("EyeLookUpL"),
        rawIdx.at("EyeLookDownL"),
        rawIdx.at("EyeLookLeftR"),
        rawIdx.at("EyeLookRightR"),
        rawIdx.at("EyeLookUpR"),
        rawIdx.at("EyeLookDownR"),
        psdControlIdx.at("PSD_BlinkL_EyeLookDownL"),
        psdControlIdx.at("PSD_BlinkR_EyeLookDownR"),
        psdControlIdx.at("PSD_BlinkL_EyeLookUpL"),
        psdControlIdx.at("PSD_BlinkR_EyeLookUpR"),
    };
    const size_t nRows = jgOutputRows.size();
    const size_t nCols = jgInputCols.size();
    std::vector<float> jgValues(nRows * nCols, 0.0f);
    auto setJ = [&](size_t rowIdx, uint16_t inputControlIdx, float degValue) {
        auto it = std::find(jgInputCols.begin(), jgInputCols.end(), inputControlIdx);
        const size_t colIdx = static_cast<size_t>(std::distance(jgInputCols.begin(), it));
        jgValues[rowIdx * nCols + colIdx] = degValue;
    };
    // Row 0: EyeL.rx (pitch in degrees, -X = up, +X = down)
    setJ(0, rawIdx.at("EyeLookUpL"), -11.0f);
    setJ(0, rawIdx.at("EyeLookDownL"), +11.0f);
    setJ(0, psdControlIdx.at("PSD_BlinkL_EyeLookDownL"), -6.5f); // Damp downward pitch during blink
    setJ(0, psdControlIdx.at("PSD_BlinkL_EyeLookUpL"), +4.5f);   // Damp upward pitch during blink
    // Row 1: EyeL.ry (yaw in degrees, +Y = character left, -Y = character right)
    setJ(1, rawIdx.at("EyeLookLeftL"), +16.0f);
    setJ(1, rawIdx.at("EyeLookRightL"), -16.0f);
    // Row 2: EyeR.rx
    setJ(2, rawIdx.at("EyeLookUpR"), -11.0f);
    setJ(2, rawIdx.at("EyeLookDownR"), +11.0f);
    setJ(2, psdControlIdx.at("PSD_BlinkR_EyeLookDownR"), -6.5f);
    setJ(2, psdControlIdx.at("PSD_BlinkR_EyeLookUpR"), +4.5f);
    // Row 3: EyeR.ry
    setJ(3, rawIdx.at("EyeLookLeftR"), +16.0f);
    setJ(3, rawIdx.at("EyeLookRightR"), -16.0f);

    // ------------------------------------------------------------------------
    // 7. AnimatedMaps (6 Dynamic Skin Wrinkle Channels driven by Raw + PSD)
    // ------------------------------------------------------------------------
    const std::vector<std::string> animatedMapNames = {
        "wrinkle_forehead",
        "wrinkle_glabella",
        "wrinkle_crowsfeet_L",
        "wrinkle_crowsfeet_R",
        "wrinkle_nasolabial_L",
        "wrinkle_nasolabial_R",
    };
    std::vector<AnimMapRow> animMapRows;
    auto addAm = [&](uint16_t inCtrlIdx, uint16_t outMapIdx, float slope) {
        animMapRows.push_back(AnimMapRow{inCtrlIdx, outMapIdx, 0.0f, 1.0f, slope, 0.0f});
    };
    // 0: wrinkle_forehead
    addAm(rawIdx.at("BrowUpLeft"), 0u, 0.55f);
    addAm(rawIdx.at("BrowUpRight"), 0u, 0.55f);
    addAm(rawIdx.at("MoodSurprise"), 0u, 0.40f);
    addAm(psdControlIdx.at("PSD_BrowUpL_BrowDownL"), 0u, -0.30f);
    addAm(psdControlIdx.at("PSD_BrowUpR_BrowDownR"), 0u, -0.30f);
    // 1: wrinkle_glabella
    addAm(rawIdx.at("BrowDownLeft"), 1u, 0.48f);
    addAm(rawIdx.at("BrowDownRight"), 1u, 0.48f);
    addAm(rawIdx.at("BrowInLeft"), 1u, 0.45f);
    addAm(rawIdx.at("BrowInRight"), 1u, 0.45f);
    addAm(rawIdx.at("MoodAnger"), 1u, 0.45f);
    addAm(psdControlIdx.at("PSD_MoodAnger_MoodSurprise"), 1u, -0.35f);
    // 2: wrinkle_crowsfeet_L
    addAm(rawIdx.at("SquintLeft"), 2u, 0.80f);
    addAm(rawIdx.at("MoodHappy"), 2u, 0.40f);
    addAm(psdControlIdx.at("PSD_BlinkL_SquintL"), 2u, -0.25f);
    // 3: wrinkle_crowsfeet_R
    addAm(rawIdx.at("SquintRight"), 3u, 0.80f);
    addAm(rawIdx.at("MoodHappy"), 3u, 0.40f);
    addAm(psdControlIdx.at("PSD_BlinkR_SquintR"), 3u, -0.25f);
    // 4: wrinkle_nasolabial_L
    addAm(rawIdx.at("MoodHappy"), 4u, 0.72f);
    addAm(rawIdx.at("DialogueHappy"), 4u, 0.40f);
    addAm(rawIdx.at("MoodDisgusted"), 4u, 0.30f);
    addAm(psdControlIdx.at("PSD_MoodHappy_BigAah"), 4u, -0.25f);
    // 5: wrinkle_nasolabial_R
    addAm(rawIdx.at("MoodHappy"), 5u, 0.72f);
    addAm(rawIdx.at("DialogueHappy"), 5u, 0.40f);
    addAm(rawIdx.at("MoodDisgusted"), 5u, 0.30f);
    addAm(psdControlIdx.at("PSD_MoodHappy_BigAah"), 5u, -0.25f);

    // ------------------------------------------------------------------------
    // 8. Serialize Binary .dna via dna::BinaryStreamWriter
    // ------------------------------------------------------------------------
    std::error_code ec;
    if (outputPath.has_parent_path()) {
        std::filesystem::create_directories(outputPath.parent_path(), ec);
    }

    const std::string outStr = outputPath.string();
    {
        auto outStream = pma::makeScoped<trio::FileStream>(
            outStr.c_str(),
            trio::FileStream::AccessMode::Write,
            trio::FileStream::OpenMode::Binary);

        auto writer = pma::makeScoped<dna::BinaryStreamWriter>(outStream.get());

        // Descriptor
        writer->setName(characterName.c_str());
        writer->setArchetype(dna::Archetype::other);
        writer->setGender(dna::Gender::female);
        writer->setAge(24u);
        writer->setMetaData("metallic.rig_schema", "skyrim_facial_v1");
        writer->setMetaData("metallic.psd_blendshape_correctives", corrJsonStr.c_str());
        writer->setTranslationUnit(dna::TranslationUnit::m);
        writer->setRotationUnit(dna::RotationUnit::degrees);
        writer->setCoordinateSystem({dna::Direction::left, dna::Direction::up, dna::Direction::front});
        writer->setRotationSequence(dna::RotationSequence::xyz);
        writer->setLODCount(1u);
        writer->setDBMaxLOD(0u);
        writer->setDBComplexity("Skyrim3BA_OpenRigLogic_v1");
        writer->setDBName("MetallicCharacterRig");

        // Definition
        for (uint16_t i = 0u; i < guiControlNames.size(); ++i) {
            writer->setGUIControlName(i, guiControlNames[i].c_str());
        }
        for (uint16_t i = 0u; i < rawControlNames.size(); ++i) {
            writer->setRawControlName(i, rawControlNames[i].c_str());
        }
        std::vector<uint16_t> allJointIndices;
        for (uint16_t i = 0u; i < jointNames.size(); ++i) {
            writer->setJointName(i, jointNames[i].c_str());
            allJointIndices.push_back(i);
        }
        writer->setJointIndices(0u, allJointIndices.data(), static_cast<uint16_t>(allJointIndices.size()));
        writer->setLODJointMapping(0u, 0u);
        writer->setJointHierarchy(jointHierarchy.data(), static_cast<uint16_t>(jointHierarchy.size()));
        writer->setNeutralJointTranslations(neutralT.data(), static_cast<uint16_t>(neutralT.size()));
        writer->setNeutralJointRotations(neutralR.data(), static_cast<uint16_t>(neutralR.size()));

        std::vector<uint16_t> allBsIndices;
        for (uint16_t i = 0u; i < blendShapeNames.size(); ++i) {
            writer->setBlendShapeChannelName(i, blendShapeNames[i].c_str());
            allBsIndices.push_back(i);
        }
        writer->setBlendShapeChannelIndices(0u, allBsIndices.data(), static_cast<uint16_t>(allBsIndices.size()));
        writer->setLODBlendShapeChannelMapping(0u, 0u);

        std::vector<uint16_t> allAmIndices;
        for (uint16_t i = 0u; i < animatedMapNames.size(); ++i) {
            writer->setAnimatedMapName(i, animatedMapNames[i].c_str());
            allAmIndices.push_back(i);
        }
        writer->setAnimatedMapIndices(0u, allAmIndices.data(), static_cast<uint16_t>(allAmIndices.size()));
        writer->setLODAnimatedMapMapping(0u, 0u);

        writer->setMeshName(0u, "Head");
        const uint16_t meshIdx0 = 0u;
        writer->setMeshIndices(0u, &meshIdx0, 1u);
        writer->setLODMeshMapping(0u, 0u);
        for (uint16_t i = 0u; i < blendShapeNames.size(); ++i) {
            writer->setMeshBlendShapeChannelMapping(i, 0u, i);
        }

        // Behavior: GUI -> Raw ConditionalTable
        std::vector<uint16_t> g2rIn, g2rOut;
        std::vector<float> g2rFrom, g2rTo, g2rSlope, g2rCut;
        for (const auto& r : guiToRaw) {
            g2rIn.push_back(r.guiIdx);
            g2rOut.push_back(r.rawIdx);
            g2rFrom.push_back(r.from);
            g2rTo.push_back(r.to);
            g2rSlope.push_back(r.slope);
            g2rCut.push_back(r.cut);
        }
        writer->setGUIToRawInputIndices(g2rIn.data(), static_cast<uint16_t>(g2rIn.size()));
        writer->setGUIToRawOutputIndices(g2rOut.data(), static_cast<uint16_t>(g2rOut.size()));
        writer->setGUIToRawFromValues(g2rFrom.data(), static_cast<uint16_t>(g2rFrom.size()));
        writer->setGUIToRawToValues(g2rTo.data(), static_cast<uint16_t>(g2rTo.size()));
        writer->setGUIToRawSlopeValues(g2rSlope.data(), static_cast<uint16_t>(g2rSlope.size()));
        writer->setGUIToRawCutValues(g2rCut.data(), static_cast<uint16_t>(g2rCut.size()));

        // Behavior: PSD Matrix
        writer->setPSDCount(psdCount);
        writer->setPSDRowIndices(psdRows.data(), static_cast<uint16_t>(psdRows.size()));
        writer->setPSDColumnIndices(psdCols.data(), static_cast<uint16_t>(psdCols.size()));
        writer->setPSDValues(psdWeights.data(), static_cast<uint16_t>(psdWeights.size()));

        // Behavior: Joint Matrix
        writer->setJointRowCount(static_cast<uint16_t>(jointNames.size() * 9u));
        writer->setJointColumnCount(static_cast<uint16_t>(rawCount + psdCount));
        const uint16_t jgLod0Rows = static_cast<uint16_t>(jgOutputRows.size());
        writer->setJointGroupLODs(0u, &jgLod0Rows, 1u);
        writer->setJointGroupInputIndices(0u, jgInputCols.data(), static_cast<uint16_t>(jgInputCols.size()));
        writer->setJointGroupOutputIndices(0u, jgOutputRows.data(), static_cast<uint16_t>(jgOutputRows.size()));
        writer->setJointGroupValues(0u, jgValues.data(), static_cast<uint32_t>(jgValues.size()));
        writer->setJointGroupJointIndices(0u, jgJointIndices.data(), static_cast<uint16_t>(jgJointIndices.size()));

        // Behavior: BlendShapes
        const uint16_t bsLod0Count = static_cast<uint16_t>(bsInputIndices.size());
        writer->setBlendShapeChannelLODs(&bsLod0Count, 1u);
        writer->setBlendShapeChannelInputIndices(bsInputIndices.data(), bsLod0Count);
        writer->setBlendShapeChannelOutputIndices(bsOutputIndices.data(), bsLod0Count);

        // Behavior: AnimatedMaps
        std::vector<uint16_t> amIn, amOut;
        std::vector<float> amFrom, amTo, amSlope, amCut;
        for (const auto& r : animMapRows) {
            amIn.push_back(r.inputIdx);
            amOut.push_back(r.outputIdx);
            amFrom.push_back(r.from);
            amTo.push_back(r.to);
            amSlope.push_back(r.slope);
            amCut.push_back(r.cut);
        }
        const uint16_t amLod0Count = static_cast<uint16_t>(animMapRows.size());
        writer->setAnimatedMapLODs(&amLod0Count, 1u);
        writer->setAnimatedMapInputIndices(amIn.data(), amLod0Count);
        writer->setAnimatedMapOutputIndices(amOut.data(), amLod0Count);
        writer->setAnimatedMapFromValues(amFrom.data(), amLod0Count);
        writer->setAnimatedMapToValues(amTo.data(), amLod0Count);
        writer->setAnimatedMapSlopeValues(amSlope.data(), amLod0Count);
        writer->setAnimatedMapCutValues(amCut.data(), amLod0Count);

        writer->write();
        if (!checkStatus("BinaryStreamWriter::write")) {
            return 1;
        }
    }

    const auto fileSize = std::filesystem::file_size(outputPath, ec);
    std::cout << "[RigDnaBuilder] Wrote " << outStr << " (" << fileSize << " bytes)\n"
              << "  GUI=" << guiControlNames.size()
              << ", Raw=" << rawControlNames.size()
              << ", PSD=" << psdCount
              << ", Joints=" << jointNames.size()
              << ", BlendShapes=" << blendShapeNames.size()
              << ", AnimatedMaps=" << animatedMapNames.size()
              << ", PsdCorrectiveRules=" << psdBsCorrectives.size() << "\n";

    if (!verify) {
        return 0;
    }

    // ------------------------------------------------------------------------
    // 9. Round-Trip Verification via dna::BinaryStreamReader + rl4::RigLogic
    // ------------------------------------------------------------------------
    pma::AlignedMemoryResource memRes;
    auto inStream = pma::makeScoped<trio::FileStream>(
        outStr.c_str(),
        trio::FileStream::AccessMode::Read,
        trio::FileStream::OpenMode::Binary);

    dna::Configuration rCfg{};
    rCfg.layer = dna::DataLayer::Behavior;
    auto reader = pma::makeScoped<dna::BinaryStreamReader>(inStream.get(), rCfg);
    reader->read();
    if (!checkStatus("BinaryStreamReader::read")) {
        return 1;
    }

    rl4::Configuration rlCfg{};
    rlCfg.calculationType = rl4::CalculationType::AnyVector;
    rlCfg.floatingPointType = rl4::FloatingPointType::Float;
    rlCfg.floatingPointModel = rl4::FloatingPointModel::Precise;
    rlCfg.rotationType = rl4::RotationType::EulerAngles;
    auto rigLogic = pma::makeScoped<rl4::RigLogic>(reader.get(), rlCfg, &memRes);
    if (!rigLogic) {
        std::cerr << "[RigDnaBuilder] ERROR: rl4::RigLogic::create returned nullptr!\n";
        return 1;
    }
    auto rigInstance = pma::makeScoped<rl4::RigInstance>(rigLogic.get(), &memRes);
    rigInstance->setLOD(0u);

    std::unordered_map<std::string, uint16_t> bsNameToIdx;
    for (uint16_t i = 0u; i < reader->getBlendShapeChannelCount(); ++i) {
        bsNameToIdx.emplace(reader->getBlendShapeChannelName(i).c_str(), i);
    }

    auto computeCorrectedBs = [&](const rl4::ConstArrayView<float>& rawBs) {
        std::vector<float> out(rawBs.begin(), rawBs.end());
        for (const auto& c : psdBsCorrectives) {
            const uint16_t pCh = bsNameToIdx.at(c.psdName);
            const uint16_t tCh = bsNameToIdx.at(c.targetName);
            out[tCh] += c.weight * rawBs[pCh];
        }
        for (float& v : out) {
            v = std::clamp(v, 0.0f, 1.2f);
        }
        return out;
    };

    auto assertNear = [](const char* label, float actual, float expected, float eps = 1e-3f) -> bool {
        if (std::fabs(actual - expected) > eps) {
            std::cerr << "[RigDnaBuilder] VERIFY FAILED (" << label << "): actual=" << actual
                      << " expected=" << expected << "\n";
            return false;
        }
        return true;
    };

    bool allOk = true;

    // Test A: GUI -> Raw + Wrinkles via CTRL_warmSmile = 1.0 + Blink = 0.90
    {
        auto gui = rigInstance->getGUIControlValues();
        std::fill(gui.begin(), gui.end(), 0.0f);
        gui[guiIdx.at("CTRL_warmSmile")] = 1.0f;
        gui[guiIdx.at("CTRL_eyeBlinkL")] = 0.90f;
        gui[guiIdx.at("CTRL_eyeBlinkR")] = 0.90f;
        rigLogic->mapGUIToRawControls(rigInstance.get());
        rigLogic->calculate(rigInstance.get());
        const auto rawBs = rigInstance->getBlendShapeOutputs();
        const auto corrBs = computeCorrectedBs(rawBs);
        const auto am = rigInstance->getAnimatedMapOutputs();

        const float psdBlinkSquint = rawBs[bsNameToIdx.at("PSD_BlinkL_SquintL")];
        const float effSquintL = corrBs[bsNameToIdx.at("SquintLeft")];
        const float effBlinkL = corrBs[bsNameToIdx.at("BlinkLeft")];
        allOk &= assertNear("TestA PSD_BlinkL_SquintL", psdBlinkSquint, 0.90f * 0.42f);
        allOk &= assertNear("TestA SquintLeft suppressed", effSquintL, 0.42f - 0.82f * (0.90f * 0.42f));
        allOk &= assertNear("TestA BlinkLeft trimmed", effBlinkL, 0.90f - 0.10f * (0.90f * 0.42f));
        std::cout << "  [Verify A: WarmSmile+Blink] PSD_BlinkL_SquintL=" << psdBlinkSquint
                  << " | SquintL: 0.42 -> " << effSquintL
                  << " | BlinkL: 0.90 -> " << effBlinkL
                  << " | wrinkle_crowsfeet_L=" << am[2]
                  << " | wrinkle_nasolabial_L=" << am[4] << "\n";
    }

    // Test B: Blink + LookDown anti-overclosure PSD
    {
        auto raw = rigInstance->getRawControlValues();
        std::fill(raw.begin(), raw.end(), 0.0f);
        raw[rawIdx.at("BlinkLeft")] = 0.90f;
        raw[rawIdx.at("BlinkRight")] = 0.90f;
        raw[rawIdx.at("LookDown")] = 0.85f;
        rigLogic->calculate(rigInstance.get());
        const auto corrBs = computeCorrectedBs(rigInstance->getBlendShapeOutputs());
        const float effLookDown = corrBs[bsNameToIdx.at("LookDown")];
        allOk &= assertNear("TestB LookDown suppressed", effLookDown, 0.85f - 2.0f * 0.50f * (0.90f * 0.85f));
        std::cout << "  [Verify B: Blink+LookDown] LookDown: 0.85 -> " << effLookDown << "\n";
    }

    // Test C: MoodHappy + BigAah anti-pinch + Duchenne lift
    {
        auto raw = rigInstance->getRawControlValues();
        std::fill(raw.begin(), raw.end(), 0.0f);
        raw[rawIdx.at("MoodHappy")] = 0.85f;
        raw[rawIdx.at("BigAah")] = 0.90f;
        rigLogic->calculate(rigInstance.get());
        const auto corrBs = computeCorrectedBs(rigInstance->getBlendShapeOutputs());
        const float psd = 0.85f * 0.90f;
        allOk &= assertNear("TestC MoodHappy softened", corrBs[bsNameToIdx.at("MoodHappy")], 0.85f - 0.45f * psd);
        allOk &= assertNear("TestC BigAah softened", corrBs[bsNameToIdx.at("BigAah")], 0.90f - 0.22f * psd);
        allOk &= assertNear("TestC Duchenne SquintL", corrBs[bsNameToIdx.at("SquintLeft")], 0.18f * psd);
        std::cout << "  [Verify C: MoodHappy+BigAah] MoodHappy: 0.85 -> " << corrBs[bsNameToIdx.at("MoodHappy")]
                  << " | BigAah: 0.90 -> " << corrBs[bsNameToIdx.at("BigAah")]
                  << " | Duchenne SquintL: 0 -> " << corrBs[bsNameToIdx.at("SquintLeft")] << "\n";
    }

    // Test D: BPCM Joint Matrix eye gaze + blink gaze damping
    {
        auto gui = rigInstance->getGUIControlValues();
        std::fill(gui.begin(), gui.end(), 0.0f);
        gui[guiIdx.at("CTRL_eyeGazeYaw")] = 1.0f;
        gui[guiIdx.at("CTRL_eyeGazePitch")] = 1.0f;
        rigLogic->mapGUIToRawControls(rigInstance.get());
        rigLogic->calculate(rigInstance.get());
        const auto jOpen = rigInstance->getJointOutputs();
        const float openRx = jOpen[1u * 9u + 3u];
        const float openRy = jOpen[1u * 9u + 4u];
        allOk &= assertNear("TestD EyeL.rx open", openRx, -11.0f);
        allOk &= assertNear("TestD EyeL.ry open", openRy, +16.0f);

        gui[guiIdx.at("CTRL_eyeBlinkL")] = 1.0f;
        rigLogic->mapGUIToRawControls(rigInstance.get());
        rigLogic->calculate(rigInstance.get());
        const auto jBlink = rigInstance->getJointOutputs();
        const float blinkRx = jBlink[1u * 9u + 3u];
        allOk &= assertNear("TestD EyeL.rx blink-damped", blinkRx, -11.0f + 4.5f);
        std::cout << "  [Verify D: BPCM Joint Gaze] EyeL open (rx=" << openRx << " deg, ry=" << openRy
                  << " deg) -> blink-damped (rx=" << blinkRx << " deg)\n";
    }

    // Micro-benchmark 10,000 full evaluations
    const auto t0 = std::chrono::steady_clock::now();
    for (int iter = 0; iter < 10000; ++iter) {
        rigLogic->mapGUIToRawControls(rigInstance.get());
        rigLogic->calculate(rigInstance.get());
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double avgUs = std::chrono::duration<double, std::micro>(t1 - t0).count() / 10000.0;
    std::cout << "  [Perf] 10,000x mapGUIToRaw + calculate avg = " << avgUs << " us/frame\n";

    if (!allOk) {
        std::cerr << "[RigDnaBuilder] Verification failed!\n";
        return 1;
    }
    std::cout << "[RigDnaBuilder] All OpenRigLogic DNA round-trip & PSD assertions PASSED.\n";
    return 0;
}
