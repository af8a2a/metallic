#include "Runtime/Render/Profiling/RHIProfiling.h"
#include "Runtime/Render/Core/ShaderWarmup.h"
#include "Editor/EditorApplication.h"
#include "Editor/NsightLaunchOptions.h"
#include "Runtime/Render/RenderSample.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

namespace {

constexpr const char* kFlagshipPipelineSampleId = "groom-realtime-strands-lumen-dlss";
constexpr const char* kFlagshipNRPipelineSampleId = "groom-realtime-strands-lumen-dlss-nr";
constexpr const char* kLumenPipelineSampleId = "groom-realtime-strands-lumen";
constexpr const char* kDLSSPipelineSampleId = "groom-realtime-strands-dlss";
constexpr const char* kRealtimePipelineSampleId = "groom-realtime-strands";
constexpr const char* kPathTracingPipelineSampleId = "groom-pathtracing-lss";
constexpr const char* kPathTracingRRPipelineSampleId = "groom-pathtracing-lss-dlss-rr";
constexpr std::string_view kCharacterIdPrefix = "high-quality-character-";

std::filesystem::path resolveProjectPath(std::string_view path)
{
    std::filesystem::path resolved(path);
    if (resolved.is_relative()) {
        resolved = std::filesystem::path(PROJECT_SOURCE_DIR) / resolved;
    }
    return resolved;
}

std::string toLowerAscii(std::string_view text)
{
    std::string lowered;
    lowered.reserve(text.size());
    for (const unsigned char ch : text) {
        lowered.push_back(static_cast<char>(std::tolower(ch)));
    }
    return lowered;
}

std::string shortCharacterKey(std::string_view sampleId)
{
    if (sampleId.starts_with(kCharacterIdPrefix)) {
        return std::string(sampleId.substr(kCharacterIdPrefix.size()));
    }
    return std::string(sampleId);
}

void printUsage()
{
    std::puts(metallic::render::ShaderWarmupLaunchOptions::kUsage);
    std::puts(metallic::NsightLaunchOptions::kUsage);
    spdlog::info(
        "HighQualityCharacter (local-only reconstructed character test launcher) options:\n"
        "  Default: Launch local Annie (KoralinaWolfCut) on flagship Lumen GI + SkinSSS + DLSS-DLAA\n"
        "  --list, --list-characters    List discovered local reconstructed character scenes and exit\n"
        "  --character <key|id|path>    Select local character preset (e.g. annie-wolfcut, annie-coven,\n"
        "                               annie-bae, annie-portrait, or a local scene path)\n"
        "  --scene <path>               Explicitly override the character scene (.metallic_scene.json / .glb)\n"
        "  --lumen-dlss                 Use flagship Lumen GI + SkinSSS + DLSS-DLAA pipeline (default)\n"
        "  --lumen-dlss-nr              Use flagship Lumen GI + SkinSSS + DLSS-NR pipeline\n"
        "  --lumen                      Use Lumen GI + SkinSSS + Hair-TAA pipeline (no DLSS)\n"
        "  --dlss                       Use Strands + SkinSSS + DLSS-DLAA pipeline (no Lumen)\n"
        "  --realtime                   Use base real-time Strands + SkinSSS pipeline\n"
        "  --pathtracing                Use hardware LSS Path Tracing reference pipeline\n"
        "  --pathtracing-rr             Use hardware LSS Path Tracing + DLSS-RR pipeline\n"
        "  --sample <id>                Override pipeline with any built-in sample ID\n"
        "  --hdri <path>                Override environment HDRI (.exr or .hdr)\n"
        "  --smoke-test                 Render one frame and exit\n"
        "  --debug-control              Enable local Agent debug control\n"
        "  --wait-for-graphics-debugger Wait before Vulkan initialization");
}

void printDiscoveredCharacters(const std::vector<metallic::render::RenderSampleDesc>& characters)
{
    if (characters.empty()) {
        spdlog::warn(
            "No local HighQualityCharacter scenes were found.\n"
            "Local reconstructed assets are intentionally excluded from git and CI.\n"
            "Generate Annie locally with Tools/ConvertSkyrimPresetToHeadGlb.py and Tools/ConvertSkyrimHairToGroom.py,\n"
            "or place custom scenes under Asset/LookDev/GroomShowcase/LocalCharacters/*.metallic_scene.json.");
        return;
    }
    spdlog::info("Discovered {} local HighQualityCharacter scene(s):", characters.size());
    for (const auto& entry : characters) {
        spdlog::info("  {:18s} | {:44s} | {}", shortCharacterKey(entry.id), entry.id, entry.scenePath);
    }
}

const metallic::render::RenderSampleDesc* findLocalCharacter(
    const std::vector<metallic::render::RenderSampleDesc>& characters,
    std::string_view query)
{
    const std::string needle = toLowerAscii(query);
    for (const auto& entry : characters) {
        if (toLowerAscii(entry.id) == needle || toLowerAscii(shortCharacterKey(entry.id)) == needle) {
            return &entry;
        }
    }
    const metallic::render::RenderSampleDesc* partialMatch = nullptr;
    for (const auto& entry : characters) {
        if (toLowerAscii(entry.id).find(needle) != std::string::npos ||
            toLowerAscii(entry.name).find(needle) != std::string::npos) {
            if (partialMatch != nullptr) { return nullptr; }
            partialMatch = &entry;
        }
    }
    return partialMatch;
}

} // namespace

int main(int argc, char** argv)
{
    metallic::render::profiling::initializeRHIProfiling();
    metallic::NsightLaunchOptions nsightOptions;
    metallic::render::ShaderWarmupLaunchOptions warmupOptions;

    bool listOnly = false;
    bool smokeTest = false;
    bool waitForGraphicsDebugger = false;
    bool debugControl = false;
    bool explicitPipeline = false;
    std::string pipelineSampleId = kFlagshipPipelineSampleId;
    std::string characterQuery;
    std::string sceneOverride;
    std::string hdriOverride;

    for (int index = 1; index < argc; ++index) {
        if (warmupOptions.consume(argv[index])) { continue; }
        const int nsightArgument = nsightOptions.consume(argc, argv, index);
        if (nsightArgument < 0) { return 1; }
        if (nsightArgument > 0) { continue; }

        const std::string_view argument(argv[index]);
        if (argument == "--help" || argument == "-h") {
            printUsage();
            return 0;
        }
        if (argument == "--list" || argument == "--list-characters") {
            listOnly = true;
            continue;
        }
        if (argument == "--lumen-dlss") {
            pipelineSampleId = kFlagshipPipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--lumen-dlss-nr") {
            pipelineSampleId = kFlagshipNRPipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--lumen") {
            pipelineSampleId = kLumenPipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--dlss") {
            pipelineSampleId = kDLSSPipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--realtime") {
            pipelineSampleId = kRealtimePipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--pathtracing") {
            pipelineSampleId = kPathTracingPipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--pathtracing-rr") {
            pipelineSampleId = kPathTracingRRPipelineSampleId;
            explicitPipeline = true;
            continue;
        }
        if (argument == "--smoke-test") {
            smokeTest = true;
            continue;
        }
        if (argument == "--debug-control") {
            debugControl = true;
            continue;
        }
        if (argument == "--wait-for-graphics-debugger") {
            waitForGraphicsDebugger = true;
            continue;
        }
        if (argument == "--character" || argument == "--scene" || argument == "--sample" || argument == "--hdri") {
            if (index + 1 >= argc || std::string_view(argv[index + 1]).empty() ||
                std::string_view(argv[index + 1]).starts_with("--")) {
                spdlog::error("{} requires a value", argument);
                printUsage();
                return 1;
            }
            const std::string value = argv[++index];
            if (argument == "--character") {
                characterQuery = value;
            } else if (argument == "--scene") {
                sceneOverride = value;
            } else if (argument == "--sample") {
                pipelineSampleId = value;
                explicitPipeline = true;
            } else {
                hdriOverride = value;
            }
            continue;
        }

        spdlog::error("Unknown argument: {}", argument);
        printUsage();
        return 1;
    }

    const auto localCharacters = metallic::render::listLocalHighQualityCharacterSamples();
    if (listOnly) {
        printDiscoveredCharacters(localCharacters);
        return 0;
    }

    std::string selectedSampleId;
    std::string selectedScenePath = sceneOverride;

    if (selectedScenePath.empty()) {
        if (!characterQuery.empty()) {
            if (const auto* match = findLocalCharacter(localCharacters, characterQuery)) {
                selectedSampleId = explicitPipeline ? pipelineSampleId : match->id;
                selectedScenePath = match->scenePath;
            } else {
                std::error_code ec;
                if (std::filesystem::is_regular_file(resolveProjectPath(characterQuery), ec)) {
                    selectedSampleId = pipelineSampleId;
                    selectedScenePath = characterQuery;
                } else {
                    spdlog::error("Local character preset or scene not found: '{}'", characterQuery);
                    printDiscoveredCharacters(localCharacters);
                    return 2;
                }
            }
        } else if (!localCharacters.empty()) {
            const auto& preferred = localCharacters.front();
            selectedSampleId = explicitPipeline ? pipelineSampleId : preferred.id;
            selectedScenePath = preferred.scenePath;
        } else {
            spdlog::error(
                "No local HighQualityCharacter scenes found on disk (local-only assets are skipped in CI).\n"
                "Generate Annie assets locally or pass --scene <path-to-local-scene>.");
            printDiscoveredCharacters(localCharacters);
            return 2;
        }
    } else {
        selectedSampleId = pipelineSampleId;
    }

    std::error_code sceneEc;
    const std::filesystem::path resolvedScene = resolveProjectPath(selectedScenePath);
    if (!std::filesystem::is_regular_file(resolvedScene, sceneEc)) {
        spdlog::error("Requested local character scene does not exist: '{}'", resolvedScene.string());
        return 2;
    }

    const bool useExplicitSceneOverride = explicitPipeline || !sceneOverride.empty() ||
        selectedSampleId.rfind(kCharacterIdPrefix, 0) != 0;
    spdlog::info("[HighQualityCharacter] Launching sample='{}' scene='{}'", selectedSampleId, selectedScenePath);

    metallic::EditorApplication app;
    return app.run(
        smokeTest,
        waitForGraphicsDebugger,
        selectedSampleId.c_str(),
        useExplicitSceneOverride ? selectedScenePath.c_str() : nullptr,
        nullptr,
        nsightOptions.mode,
        false,
        debugControl,
        false,
        warmupOptions.skip,
        metallic::render::LookDevRenderPath::Comparison,
        nullptr,
        false,
        false,
        hdriOverride.empty() ? nullptr : hdriOverride.c_str());
}
