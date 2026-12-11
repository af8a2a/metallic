#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/ShaderWarmup.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Editor/EditorApplication.h"
#include "Editor/NsightLaunchOptions.h"
#include "Editor/StreamSceneOpen.h"
#include "Editor/WorldItemBounds.h"
#include "Runtime/Render/Profiling/TracyProfiler.h"

#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/ImGuiDisplayShaders.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanStreamline.h"
#include "Runtime/Render/Profiling/NsightEvents.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphRealtimeGI.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/ScreenSpaceShadows.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Scene/IESProfile.h"
#include "Runtime/Scene/TerrainHeightField.h"
#include "Runtime/Task/TaskSystem.h"
#include "imnodes.h"
#include "imgui.h"
#include "imgui_impl_sdl3.h"
#include "imgui_internal.h"
#include "ImGuizmo.h"

#include <SDL3/SDL.h>
#include <spdlog/spdlog.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#include <cderr.h>
#include <commdlg.h>
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <future>
#include <iterator>
#include <limits>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace metallic {
namespace {

constexpr int kBaseWindowWidth = 1600;
constexpr int kBaseWindowHeight = 900;
constexpr uint32_t kViewportResizeSettleFrames = 3;
constexpr const char* kRenderPassDragPayload = "METALLIC_RENDER_PASS_TYPE";
constexpr uint32_t kSwapchainImageCount = 3;
constexpr uint32_t kMinSwapchainImageCount = 2;
constexpr int kNoViewportCameraDragButton = -1;
constexpr ImGuiKeyChord kAlignSelectionToViewShortcut = ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_F;
constexpr float kKeyboardMoveRate = 2.5f;
constexpr float kFastCameraMoveMultiplier = 5.0f;
constexpr float kSlowCameraMoveMultiplier = 0.1f;
constexpr float kMinViewportCameraSpeed = 0.01f;
constexpr float kMaxViewportCameraSpeed = 100.0f;
constexpr float kViewportCameraWheelSpeedStep = 1.25f;
constexpr float kMaxDollyDisplacement = 0.99f;
bool environmentFlagEnabled(const char* name, bool defaultValue = false)
{
    const char* value = std::getenv(name);
    if (value == nullptr) {
        return defaultValue;
    }
    return value[0] != '\0' &&
        std::string_view(value) != "0" &&
        std::string_view(value) != "false" &&
        std::string_view(value) != "FALSE";
}

constexpr const char* kImGuiLayoutFilename = "imgui.ini";
constexpr const char* kDefaultImGuiIni = R"ini([Window][Viewport]
Pos=0,28
Size=1588,794
Collapsed=0
DockId=0x00000003,0

[Window][Scene]
Pos=1824,28
Size=576,1322
Collapsed=0
DockId=0x00000002,0

[Window][Assets]
Pos=0,825
Size=1588,525
Collapsed=0
DockId=0x00000004,0

[Window][Console]
Pos=0,825
Size=1588,525
Collapsed=0
DockId=0x00000004,1

[Window][MetallicEditorDockspace]
Pos=0,0
Size=2400,1350
Collapsed=0

[Window][Debug##Default]
Pos=60,60
Size=400,400
Collapsed=0

[Window][Render Graph Editor]
Pos=206,372
Size=1828,1070
Collapsed=0

[Window][Profiler]
Pos=0,825
Size=1588,525
Collapsed=0
DockId=0x00000004,2

[Window][NVML Monitor]
Pos=0,825
Size=1588,525
Collapsed=0
DockId=0x00000004,3

[Window][Scene Browser]
Pos=1591,28
Size=809,1073
Collapsed=0
DockId=0x00000007,1

[Window][Runtime Settings]
Pos=1591,28
Size=809,1073
Collapsed=0
DockId=0x00000007,2

[Window][Inspector]
Pos=1591,1104
Size=809,246
Collapsed=0
DockId=0x00000008,0

[Window][Statistics]
Pos=1591,28
Size=809,1073
Collapsed=0
DockId=0x00000007,0

[Window][Unsaved Scene Changes]
Pos=942,3
Size=498,172
Collapsed=0

[Table][0x2AFDBD75,2]
RefScale=20
Column 0  Weight=1.0000
Column 1  Width=168

[Table][0x331D395F,6]
RefScale=20
Column 0  Weight=1.0000
Column 1  Width=209
Column 2  Width=139
Column 3  Width=72
Column 4  Width=72
Column 5  Width=72

[Docking][Data]
DockSpace       ID=0xB0446515 Window=0x3660BDC2 Pos=0,28 Size=2400,1322 Split=X
  DockNode      ID=0x00000006 Parent=0xB0446515 SizeRef=1588,1322 Split=X
    DockNode    ID=0x00000001 Parent=0x00000006 SizeRef=1821,1350 Split=Y
      DockNode  ID=0x00000003 Parent=0x00000001 SizeRef=1821,794 CentralNode=1 Selected=0xC450F867
      DockNode  ID=0x00000004 Parent=0x00000001 SizeRef=1821,525 Selected=0x9B5D3198
    DockNode    ID=0x00000002 Parent=0x00000006 SizeRef=576,1350 Selected=0xE601B12F
  DockNode      ID=0x00000005 Parent=0xB0446515 SizeRef=809,1322 Split=Y Selected=0x2732FE10
    DockNode    ID=0x00000007 Parent=0x00000005 SizeRef=892,1073 Selected=0x2732FE10
    DockNode    ID=0x00000008 Parent=0x00000005 SizeRef=892,246 Selected=0x36DC96AB

)ini";

using StartupClock = std::chrono::steady_clock;

double elapsedMilliseconds(StartupClock::time_point begin)
{
    return std::chrono::duration<double, std::milli>(StartupClock::now() - begin).count();
}

template<class Stats>
void drawGraphMemoryStats(
    const Stats& stats, const char* kind, const char* resources,
    uint32_t count, uint32_t transientCount, uint32_t pinnedCount,
    uint32_t eligibleCount, uint32_t aliasedCount, uint32_t unknownCount)
{
    constexpr double kBytesPerMiB = 1024.0 * 1024.0;
    ImGui::Text("Graph %s aliasing: %s", kind, stats.aliasingEnabled ? "Enabled" : "Disabled");
    ImGui::Text("Without aliasing: %.2f MiB | Backing: %.2f MiB%s",
        double(stats.logicalBytes) / kBytesPerMiB, double(stats.backingBytes) / kBytesPerMiB,
        stats.complete ? "" : " (known capacity only)");
    if (stats.complete) {
        if (stats.overheadBytes) {
            ImGui::Text("Backing overhead: %.2f MiB", double(stats.overheadBytes) / kBytesPerMiB);
        } else {
            const double savedPercent = stats.logicalBytes
                ? 100.0 * double(stats.savedBytes) / double(stats.logicalBytes) : 0.0;
            ImGui::Text("Saved: %.2f MiB (%.2f%%)", double(stats.savedBytes) / kBytesPerMiB, savedPercent);
        }
    } else {
        ImGui::TextDisabled("Partial comparison: %u %s have unknown capacity.", unknownCount, resources);
    }
    ImGui::Text("%u %s | %u transient | %u pinned | %u eligible", count, resources,
        transientCount, pinnedCount, eligibleCount);
    ImGui::Text("%u aliased %s in %u shared slots | %u backing allocations", aliasedCount, resources,
        stats.aliasSlotCount, stats.backingAllocationCount);
    ImGui::TextDisabled("Graph-owned %s capacity. Slot details: Render Graph Editor / Execution / Memory.", kind);
    ImGui::Separator();
}

template<class Stats>
void logGraphMemoryStats(
    const Stats& stats, const char* kind, const char* resources,
    uint32_t count, uint32_t transientCount, uint32_t pinnedCount,
    uint32_t eligibleCount, uint32_t aliasedCount, uint32_t unknownCount)
{
    ImGui::LogText("Graph %s aliasing: %s\n", kind, stats.aliasingEnabled ? "Enabled" : "Disabled");
    ImGui::LogText("Graph %s capacity comparison: %s (%u unknown %s)\n",
        kind, stats.complete ? "Complete" : "Partial", unknownCount, resources);
    ImGui::LogText("Graph %s capacity without aliasing: %llu bytes\n",
        kind, static_cast<unsigned long long>(stats.logicalBytes));
    ImGui::LogText("Graph %s backing capacity: %llu bytes\n",
        kind, static_cast<unsigned long long>(stats.backingBytes));
    ImGui::LogText("Graph %s saved capacity: %llu bytes; overhead: %llu bytes\n",
        kind, static_cast<unsigned long long>(stats.savedBytes), static_cast<unsigned long long>(stats.overheadBytes));
    ImGui::LogText("Graph %s: %u total, %u transient, %u pinned, %u eligible, %u aliased in %u slots, %u backing allocations\n",
        resources, count, transientCount, pinnedCount, eligibleCount, aliasedCount,
        stats.aliasSlotCount, stats.backingAllocationCount);
}

class StartupLogScope {
public:
    explicit StartupLogScope(std::string label)
        : label_(std::move(label))
    {
        spdlog::info("[Startup] Begin {}", label_);
    }

    ~StartupLogScope()
    {
        spdlog::info("[Startup] End {} in {:.2f} ms", label_, elapsedMilliseconds(begin_));
    }

private:
    std::string label_;
    StartupClock::time_point begin_ = StartupClock::now();
};

float getMainDisplayScale()
{
    const SDL_DisplayID display = SDL_GetPrimaryDisplay();
    const float scale = display != 0 ? SDL_GetDisplayContentScale(display) : 1.0f;
    return std::max(scale, 1.0f);
}

std::filesystem::path resolveGraphAssetPath(const char* path)
{
    std::filesystem::path assetPath(path == nullptr ? "" : path);
    if (assetPath.empty()) {
        assetPath = "Pipelines/default.metallic_graph.json";
    }
    if (assetPath.is_relative()) {
        assetPath = std::filesystem::path(PROJECT_SOURCE_DIR) / assetPath;
    }
    return assetPath;
}

std::filesystem::path resolveSceneAssetPath(const char* path)
{
    std::filesystem::path assetPath(path == nullptr ? "" : path);
    if (assetPath.empty()) {
        return {};
    }
    if (assetPath.is_relative()) {
        assetPath = std::filesystem::path(PROJECT_SOURCE_DIR) / assetPath;
    }
    return assetPath;
}

std::string lowerPathExtension(const std::filesystem::path& path)
{
    std::string extension = path.extension().string();
    std::transform(
        extension.begin(),
        extension.end(),
        extension.begin(),
        [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    return extension;
}

bool isSceneFilePath(const std::filesystem::path& path)
{
    const std::string extension = lowerPathExtension(path);
    std::string filename = path.filename().string();
    std::transform(filename.begin(), filename.end(), filename.begin(), [](unsigned char value) {
        return static_cast<char>(std::tolower(value));
    });
    return extension == ".gltf" || extension == ".glb" ||
        extension == ".usd" || extension == ".usda" ||
        extension == ".usdc" || extension == ".usdz" ||
        filename.ends_with(".metallic_scene.json");
}

bool isRenderGraphFilePath(const std::filesystem::path& path)
{
    return lowerPathExtension(path) == ".json" &&
        path.filename().string().find(".metallic_graph") != std::string::npos;
}

bool isEnvironmentFilePath(const std::filesystem::path& path)
{
    const std::string extension = lowerPathExtension(path);
    return extension == ".exr" || extension == ".hdr";
}

bool isSceneAwareRenderPass(const render::RenderGraphNode& node)
{
    auto properties = node.properties;
    properties.merge_patch(node.runtimeProperties);
    return render::renderGraphPassSceneDependency(node.type).source != render::RenderGraphSceneSource::None &&
        properties.value("sceneBinding", "world") != "asset";
}
std::string firstScenePathFromGraph(const render::RenderGraph& graph)
{
    for (const render::RenderGraphNode& node : graph.nodes()) {
        if (!isSceneAwareRenderPass(node) || !node.properties.is_object()) {
            continue;
        }
        auto pathIter = node.properties.find("path");
        if (pathIter != node.properties.end() && pathIter->is_string()) {
            return pathIter->get<std::string>();
        }
    }
    return {};
}

std::string displayPathForProperty(const std::filesystem::path& path)
{
    std::error_code relativeError;
    const std::filesystem::path project = std::filesystem::path(PROJECT_SOURCE_DIR);
    const std::filesystem::path relative = std::filesystem::relative(path, project, relativeError);
    const std::string genericRelative = relative.generic_string();
    if (!relativeError &&
        !genericRelative.empty() &&
        genericRelative != "." &&
        genericRelative.rfind("../", 0) != 0 &&
        genericRelative.rfind("..\\", 0) != 0 &&
        genericRelative != "..") {
        return genericRelative;
    }
    return path.string();
}

#if defined(_WIN32)
void copyWideToBuffer(const std::wstring& value, wchar_t* buffer, size_t bufferSize)
{
    if (buffer == nullptr || bufferSize == 0) {
        return;
    }
    std::fill(buffer, buffer + bufferSize, L'\0');
    const size_t copySize = std::min(value.size(), bufferSize - 1);
    std::copy_n(value.data(), copySize, buffer);
}

std::filesystem::path normalizeDialogPath(const std::filesystem::path& path)
{
    if (path.empty()) {
        return {};
    }

    std::error_code error;
    std::filesystem::path normalized = path.is_relative()
        ? std::filesystem::absolute(path, error)
        : path;
    if (error) {
        normalized = path;
    }

    std::filesystem::path canonical = std::filesystem::weakly_canonical(normalized, error);
    if (!error && !canonical.empty()) {
        normalized = canonical;
    }

    normalized.make_preferred();
    return normalized;
}

const char* commonDialogErrorName(DWORD error)
{
    switch (error) {
    case CDERR_DIALOGFAILURE:
        return "CDERR_DIALOGFAILURE";
    case CDERR_STRUCTSIZE:
        return "CDERR_STRUCTSIZE";
    case CDERR_INITIALIZATION:
        return "CDERR_INITIALIZATION";
    case CDERR_NOTEMPLATE:
        return "CDERR_NOTEMPLATE";
    case CDERR_NOHINSTANCE:
        return "CDERR_NOHINSTANCE";
    case CDERR_LOADSTRFAILURE:
        return "CDERR_LOADSTRFAILURE";
    case CDERR_FINDRESFAILURE:
        return "CDERR_FINDRESFAILURE";
    case CDERR_LOADRESFAILURE:
        return "CDERR_LOADRESFAILURE";
    case CDERR_LOCKRESFAILURE:
        return "CDERR_LOCKRESFAILURE";
    case CDERR_MEMALLOCFAILURE:
        return "CDERR_MEMALLOCFAILURE";
    case CDERR_MEMLOCKFAILURE:
        return "CDERR_MEMLOCKFAILURE";
    case CDERR_NOHOOK:
        return "CDERR_NOHOOK";
    case CDERR_REGISTERMSGFAIL:
        return "CDERR_REGISTERMSGFAIL";
    case FNERR_SUBCLASSFAILURE:
        return "FNERR_SUBCLASSFAILURE";
    case FNERR_INVALIDFILENAME:
        return "FNERR_INVALIDFILENAME";
    case FNERR_BUFFERTOOSMALL:
        return "FNERR_BUFFERTOOSMALL";
    default:
        return "unknown";
    }
}
#endif

std::filesystem::path openSceneFileDialog(
    SDL_Window* window,
    const std::filesystem::path& initialPath,
    std::string& error)
{
#if defined(_WIN32)
    HWND owner = nullptr;
    if (window != nullptr) {
        const SDL_PropertiesID properties = SDL_GetWindowProperties(window);
        owner = static_cast<HWND>(
            SDL_GetPointerProperty(properties, SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
    }

    std::array<wchar_t, 32768> filename{};
    std::array<wchar_t, 32768> initialDirectory{};
    if (!initialPath.empty()) {
        const std::filesystem::path dialogInitialPath = normalizeDialogPath(initialPath);
        if (dialogInitialPath.has_extension()) {
            copyWideToBuffer(dialogInitialPath.filename().wstring(), filename.data(), filename.size());
            copyWideToBuffer(
                dialogInitialPath.parent_path().wstring(),
                initialDirectory.data(),
                initialDirectory.size());
        } else {
            copyWideToBuffer(dialogInitialPath.wstring(), initialDirectory.data(), initialDirectory.size());
        }
    }

    OPENFILENAMEW openFilename{};
    openFilename.lStructSize = sizeof(openFilename);
    openFilename.hwndOwner = owner;
    openFilename.lpstrFilter =
        L"Metallic Scene Files (*.gltf;*.glb;*.usd;*.usda;*.usdc;*.usdz;*.metallic_scene.json)\0*.gltf;*.glb;*.usd;*.usda;*.usdc;*.usdz;*.metallic_scene.json\0"
        L"Metallic Scene Document (*.metallic_scene.json)\0*.metallic_scene.json\0"
        L"glTF Text (*.gltf)\0*.gltf\0"
        L"glTF Binary (*.glb)\0*.glb\0"
        L"Universal Scene Description (*.usd;*.usda;*.usdc;*.usdz)\0*.usd;*.usda;*.usdc;*.usdz\0"
        L"All Files (*.*)\0*.*\0";
    openFilename.nFilterIndex = 1;
    openFilename.lpstrFile = filename.data();
    openFilename.nMaxFile = static_cast<DWORD>(filename.size());
    openFilename.lpstrInitialDir = initialDirectory[0] != L'\0' ? initialDirectory.data() : nullptr;
    openFilename.lpstrTitle = L"Load 3D Scene";
    openFilename.Flags = OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;

    if (GetOpenFileNameW(&openFilename) != FALSE) {
        error.clear();
        return std::filesystem::path(filename.data());
    }

    const DWORD dialogError = CommDlgExtendedError();
    if (dialogError != 0) {
        error = "Open scene dialog failed: " + std::string(commonDialogErrorName(dialogError)) +
            " (" + std::to_string(dialogError) + ")";
    }
    return {};
#else
    (void)window;
    (void)initialPath;
    error = "Native scene file dialog is only implemented on Windows.";
    return {};
#endif
}

enum class AssetFilePurpose { Environment, Decal, ShellFurTexture, IESProfile };

std::filesystem::path openAssetFileDialog(
    SDL_Window* window,
    const std::filesystem::path& initialPath,
    AssetFilePurpose purpose,
    std::string& error)
{
#if defined(_WIN32)
    HWND owner = nullptr;
    if (window != nullptr) {
        const SDL_PropertiesID properties = SDL_GetWindowProperties(window);
        owner = static_cast<HWND>(
            SDL_GetPointerProperty(properties, SDL_PROP_WINDOW_WIN32_HWND_POINTER, nullptr));
    }

    std::array<wchar_t, 32768> filename{};
    std::array<wchar_t, 32768> initialDirectory{};
    if (!initialPath.empty()) {
        const std::filesystem::path dialogInitialPath = normalizeDialogPath(initialPath);
        if (dialogInitialPath.has_extension()) {
            copyWideToBuffer(dialogInitialPath.filename().wstring(), filename.data(), filename.size());
            copyWideToBuffer(
                dialogInitialPath.parent_path().wstring(),
                initialDirectory.data(),
                initialDirectory.size());
        } else {
            copyWideToBuffer(dialogInitialPath.wstring(), initialDirectory.data(), initialDirectory.size());
        }
    }

    OPENFILENAMEW openFilename{};
    openFilename.lStructSize = sizeof(openFilename);
    openFilename.hwndOwner = owner;
    switch (purpose) {
    case AssetFilePurpose::Environment:
        openFilename.lpstrFilter =
            L"HDRI Environment (*.exr;*.hdr;*.png;*.jpg;*.jpeg)\0*.exr;*.hdr;*.png;*.jpg;*.jpeg\0"
            L"OpenEXR (*.exr)\0*.exr\0"
            L"Radiance HDR (*.hdr)\0*.hdr\0"
            L"All Files (*.*)\0*.*\0";
        openFilename.lpstrTitle = L"Load Environment HDRI";
        break;
    case AssetFilePurpose::Decal:
        openFilename.lpstrFilter = L"Decal textures (*.png;*.jpg;*.jpeg;*.tga;*.bmp;*.ktx2)\0*.png;*.jpg;*.jpeg;*.tga;*.bmp;*.ktx2\0";
        openFilename.lpstrTitle = L"Load Decal Texture";
        break;
    case AssetFilePurpose::ShellFurTexture:
        openFilename.lpstrFilter = L"Shell-Fur control maps (*.png;*.jpg;*.jpeg;*.tga;*.bmp)\0*.png;*.jpg;*.jpeg;*.tga;*.bmp\0All Files (*.*)\0*.*\0";
        openFilename.lpstrTitle = L"Load Shell-Fur Control Map";
        break;
    case AssetFilePurpose::IESProfile:
        openFilename.lpstrFilter = L"IES Profiles (*.ies)\0*.ies\0";
        openFilename.lpstrTitle = L"Load IES Profile";
        break;
    }
    openFilename.nFilterIndex = 1;
    openFilename.lpstrFile = filename.data();
    openFilename.nMaxFile = static_cast<DWORD>(filename.size());
    openFilename.lpstrInitialDir = initialDirectory[0] != L'\0' ? initialDirectory.data() : nullptr;
    openFilename.Flags = OFN_EXPLORER | OFN_FILEMUSTEXIST | OFN_PATHMUSTEXIST | OFN_NOCHANGEDIR;

    if (GetOpenFileNameW(&openFilename) != FALSE) {
        error.clear();
        return std::filesystem::path(filename.data());
    }

    const DWORD dialogError = CommDlgExtendedError();
    if (dialogError != 0) {
        error = "Open asset dialog failed: " + std::string(commonDialogErrorName(dialogError)) +
            " (" + std::to_string(dialogError) + ")";
    }
    return {};
#else
    (void)window;
    (void)initialPath;
    (void)purpose;
    error = "Native asset file selection is available on Windows.";
    return {};
#endif
}

std::string makeUniqueNodeName(const render::RenderGraph& graph, const std::string& type)
{
    std::string base = type;
    constexpr const char* suffix = "Pass";
    if (base.size() > std::strlen(suffix) &&
        base.compare(base.size() - std::strlen(suffix), std::strlen(suffix), suffix) == 0) {
        base.resize(base.size() - std::strlen(suffix));
    }
    if (base.empty()) {
        base = "Pass";
    }

    std::string name = base;
    uint32_t index = 1;
    while (graph.findNode(name) != nullptr) {
        name = base + std::to_string(++index);
    }
    return name;
}

render::RenderGraphProperties defaultPropertiesForPass(const std::string& type)
{
    if (type == "ClearColorPass") {
        return render::RenderGraphProperties{
            {"color", {0.04f, 0.06f, 0.09f, 1.0f}},
        };
    }
    if (type == "BunnyWireframePass") {
        return render::RenderGraphProperties{
            {"path", "Asset/StandfordBunny/scene.gltf"},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 60.0f},
                {"znear", 0.1f},
                {"zfar", 10000.0f},
                {"eye", {-0.0168404f, 0.110154f, 0.22f}},
                {"center", {-0.0168404f, 0.110154f, -0.00153695f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "SceneRayQueryVisualizationPass") {
        return render::RenderGraphProperties{
            {"path", "Asset/StandfordBunny/scene.gltf"},
            {"granularity", "instance"},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 60.0f},
                {"znear", 0.1f},
                {"zfar", 10000.0f},
                {"eye", {-0.0168404f, 0.110154f, 0.22f}},
                {"center", {-0.0168404f, 0.110154f, -0.00153695f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "SceneMaterialVisualizationPass") {
        return render::RenderGraphProperties{
            {"path", "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf"},
            {"mode", "material"},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 45.0f},
                {"znear", 0.001f},
                {"zfar", 10000.0f},
                {"eye", {0.0f, 0.42f, 1.15f}},
                {"center", {0.0f, 0.075f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "VisibilityBufferPass") {
        return render::RenderGraphProperties{
            {"path", "Asset/SuperSponza/NewSponza_Main_glTF_003.gltf"},
            {"visualization", "meshlet"},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 60.0f},
                {"znear", 0.1f},
                {"zfar", 10000.0f},
                {"eye", {0.0f, 2.0f, 8.0f}},
                {"center", {0.0f, 1.0f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "GPUDrivenStreamAssetPass") {
        return render::RenderGraphProperties{
            {"path", "Asset/SuperSponza/NewSponza_Main_glTF_003.gltf"},
            {"autoBuildStreamAsset", false},
            {"enableGpuLodSelection", true},
            {"selectedLodLevel", 0},
            {"maxResidentPages", 4096},
            {"maxPageUploadsPerFrame", 64},
            {"pageLoadConcurrency", 2},
            {"maxPageLoadsInFlight", 128},
            {"maxActiveGroups", 262144},
            {"maxTraversalWorkers", 1024},
            {"maxTraversalWorkItems", 1048576},
            {"debugColorMode", "page"},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 60.0f},
                {"znear", 0.1f},
                {"zfar", 10000.0f},
                {"eye", {0.0f, 2.0f, 8.0f}},
                {"center", {0.0f, 1.0f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "SceneRealtimeLightingPass") {
        return render::RenderGraphProperties{
            {"path", "Asset/meet_mat.glb"},
            {"camera", {{"eye", {0.0f, 0.25f, 3.0f}}, {"center", {0.0f, 0.15f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}}, {"fovDegrees", 50.0f}}},
        };
    }
    if (type == "ScenePathTracePass") {
        return render::RenderGraphProperties{
            {"path", "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf"},
            {"bsdf", "openpbr"},
            {"maxDepth", 12},
            {"samples", 1},
            {"accumulate", true},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 45.0f},
                {"znear", 0.001f},
                {"zfar", 10000.0f},
                {"eye", {0.0f, 0.42f, 1.15f}},
                {"center", {0.0f, 0.075f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "NRDDenoisePass") {
        return render::RenderGraphProperties{
            {"denoiser", "REBLUR"},
            {"enableValidation", true},
            {"relaxHistoryLength", 30},
            {"relaxFastHistoryLength", 6},
            {"relaxAtrousIterations", 5},
            {"relaxDiffusePrepassRadius", 30.0f},
            {"relaxSpecularPrepassRadius", 50.0f},
            {"relaxMinHitDistanceWeight", 0.1f},
            {"relaxAntiFirefly", true},
            {"resetSerial", 0},
            {"camera", {
                {"projection", "perspective"},
                {"fovDegrees", 50.0f},
                {"znear", 0.001f},
                {"zfar", 10000.0f},
                {"eye", {0.0f, 0.25f, 3.0f}},
                {"center", {0.0f, 0.15f, 0.0f}},
                {"up", {0.0f, 1.0f, 0.0f}},
            }},
        };
    }
    if (type == "RTXDICompositePass") {
        return render::RenderGraphProperties{{"exposure", 1.0f}};
    }
    return render::RenderGraphProperties::object();
}

bool isVec3Property(const render::RenderGraphProperties& value)
{
    if (!value.is_array() || value.size() < 3) {
        return false;
    }
    return value[0].is_number() && value[1].is_number() && value[2].is_number();
}

void storeVec3Property(render::RenderGraphProperties& object, const char* key, const float values[3])
{
    object[key] = {values[0], values[1], values[2]};
}

void storeVec3Property(render::RenderGraphProperties& object, const char* key, const float3& values)
{
    object[key] = {values.x, values.y, values.z};
}

void readVec3Property(const render::RenderGraphProperties& object, const char* key, float outValues[3])
{
    const render::RenderGraphProperties& value = object.at(key);
    outValues[0] = value[0].get<float>();
    outValues[1] = value[1].get<float>();
    outValues[2] = value[2].get<float>();
}

float3 readVec3Property3(const render::RenderGraphProperties& object, const char* key)
{
    float values[3] = {};
    readVec3Property(object, key, values);
    return float3(values[0], values[1], values[2]);
}

void cameraDefaultsFromBounds(const scene::Bounds& bounds, float eye[3], float center[3])
{
    if (bounds.valid) {
        const float3 boundsCenter = bounds.center();
        const float distance = std::max(bounds.radius() * 2.0f, 0.1f);
        center[0] = boundsCenter.x;
        center[1] = boundsCenter.y;
        center[2] = boundsCenter.z;
        eye[0] = boundsCenter.x;
        eye[1] = boundsCenter.y;
        eye[2] = boundsCenter.z + distance;
        return;
    }

    center[0] = -0.0168404f;
    center[1] = 0.110154f;
    center[2] = -0.00153695f;
    eye[0] = center[0];
    eye[1] = center[1];
    eye[2] = 0.22f;
}

void ensureFloatProperty(
    render::RenderGraphProperties& object,
    const char* key,
    float fallback)
{
    auto iter = object.find(key);
    if (iter == object.end() || !iter->is_number()) {
        object[key] = fallback;
    }
}

void ensureBoolProperty(
    render::RenderGraphProperties& object,
    const char* key,
    bool fallback)
{
    auto iter = object.find(key);
    if (iter == object.end() || !iter->is_boolean()) {
        object[key] = fallback;
    }
}

void ensureVec3Property(
    render::RenderGraphProperties& object,
    const char* key,
    const float fallback[3])
{
    auto iter = object.find(key);
    if (iter == object.end() || !isVec3Property(*iter)) {
        storeVec3Property(object, key, fallback);
    }
}

void ensureCameraProperties(render::RenderGraphProperties& properties, const scene::Bounds& bounds)
{
    if (!properties.is_object()) {
        properties = render::RenderGraphProperties::object();
    }

    render::RenderGraphProperties& camera = properties["camera"];
    if (!camera.is_object()) {
        camera = render::RenderGraphProperties::object();
    }

    float defaultEye[3] = {};
    float defaultCenter[3] = {};
    cameraDefaultsFromBounds(bounds, defaultEye, defaultCenter);
    const float defaultUp[3] = {0.0f, 1.0f, 0.0f};

    auto projectionIter = camera.find("projection");
    if (projectionIter == camera.end() || !projectionIter->is_string() ||
        (*projectionIter != "perspective" && *projectionIter != "orthographic")) {
        camera["projection"] = "perspective";
    }
    ensureFloatProperty(camera, "fovDegrees", 60.0f);
    ensureFloatProperty(camera, "znear", 0.1f);
    ensureFloatProperty(camera, "zfar", 10000.0f);
    camera.erase("reversedZ");
    ensureVec3Property(camera, "eye", defaultEye);
    ensureVec3Property(camera, "center", defaultCenter);
    ensureVec3Property(camera, "up", defaultUp);
}

float propertyFloatOr(const render::RenderGraphProperties& object, const char* key, float fallback)
{
    auto iter = object.find(key);
    if (iter == object.end() || !iter->is_number()) {
        return fallback;
    }
    const float value = iter->get<float>();
    return std::isfinite(value) ? value : fallback;
}

float3 normalizedOr(const float3& value, const float3& fallback)
{
    const float len = length(value);
    if (len <= 0.000001f || !std::isfinite(len)) {
        return fallback;
    }
    return value / len;
}

float3 perpendicularTo(const float3& axis)
{
    const float3 reference = std::abs(axis.x) < 0.9f
        ? float3(1.0f, 0.0f, 0.0f)
        : float3(0.0f, 0.0f, 1.0f);
    return normalizedOr(reference - axis * dot(reference, axis), float3(1.0f, 0.0f, 0.0f));
}

struct CameraFrame {
    float3 eye{0.0f};
    float3 center{0.0f};
    float3 up{0.0f, 1.0f, 0.0f};
    float3 forward{0.0f, 0.0f, -1.0f};
    float3 right{1.0f, 0.0f, 0.0f};
    float3 viewUp{0.0f, 1.0f, 0.0f};
    float distance = 1.0f;
};

struct CameraViewDimensions {
    float width = 1.0f;
    float height = 1.0f;
};

float cameraDefaultOrthoHeight(const render::RenderGraphProperties& camera, float distance)
{
    constexpr float kPi = 3.14159265358979323846f;
    const float fovRadians = std::clamp(
        propertyFloatOr(camera, "fovDegrees", 60.0f),
        1.0f,
        179.0f) * (kPi / 180.0f);
    return std::max(2.0f * std::max(distance, 0.001f) * std::tan(fovRadians * 0.5f), 0.0001f);
}

float cameraOrthoHeight(const render::RenderGraphProperties& camera, float distance)
{
    return std::max(
        propertyFloatOr(camera, "orthoHeight", cameraDefaultOrthoHeight(camera, distance)),
        0.0001f);
}

CameraFrame cameraFrameFrom(const render::RenderGraphProperties& camera)
{
    CameraFrame frame;
    frame.eye = readVec3Property3(camera, "eye");
    frame.center = readVec3Property3(camera, "center");
    frame.up = normalizedOr(readVec3Property3(camera, "up"), float3(0.0f, 1.0f, 0.0f));
    const float3 view = frame.center - frame.eye;
    frame.distance = length(view);
    frame.forward = normalizedOr(view, float3(0.0f, 0.0f, -1.0f));
    frame.right = normalizedOr(cross(frame.forward, frame.up), perpendicularTo(frame.forward));
    frame.viewUp = normalizedOr(cross(frame.right, frame.forward), frame.up);
    return frame;
}

struct ViewportCameraMatrices {
    CameraFrame frame;
    float4x4 view = float4x4::Identity();
    float4x4 projection = float4x4::Identity();
    float nearPlane = 0.1f;
    float farPlane = 10000.0f;
    bool orthographic = false;
};

ViewportCameraMatrices viewportCameraMatrices(
    const render::RenderGraphProperties& camera,
    float viewportWidth,
    float viewportHeight)
{
    constexpr float kPi = 3.14159265358979323846f;
    ViewportCameraMatrices result;
    result.frame = cameraFrameFrom(camera);
    result.view.a00 = result.frame.right.x;
    result.view.a01 = result.frame.right.y;
    result.view.a02 = result.frame.right.z;
    result.view.a03 = -dot(result.frame.right, result.frame.eye);
    result.view.a10 = result.frame.viewUp.x;
    result.view.a11 = result.frame.viewUp.y;
    result.view.a12 = result.frame.viewUp.z;
    result.view.a13 = -dot(result.frame.viewUp, result.frame.eye);
    result.view.a20 = -result.frame.forward.x;
    result.view.a21 = -result.frame.forward.y;
    result.view.a22 = -result.frame.forward.z;
    result.view.a23 = dot(result.frame.forward, result.frame.eye);

    const float znear = std::max(propertyFloatOr(camera, "znear", 0.1f), 0.00001f);
    const float zfar = std::max(propertyFloatOr(camera, "zfar", 10000.0f), znear + 0.00001f);
    result.nearPlane = znear;
    result.farPlane = zfar;
    const uint32_t projectionFlags = PROJ_REVERSED_Z;
    const float aspect = std::max(viewportWidth / std::max(viewportHeight, 1.0f), 0.001f);
    result.orthographic = camera.value("projection", std::string("perspective")) == "orthographic";
    if (result.orthographic) {
        const float height = cameraOrthoHeight(camera, result.frame.distance);
        const float width = height * aspect;
        result.projection.SetupByOrthoProjection(
            -width * 0.5f,
            width * 0.5f,
            -height * 0.5f,
            height * 0.5f,
            znear,
            zfar,
            projectionFlags);
    } else {
        const float fov = std::clamp(propertyFloatOr(camera, "fovDegrees", 60.0f), 1.0f, 179.0f);
        result.projection.SetupByHalfFovy(fov * (kPi / 360.0f), aspect, znear, zfar, projectionFlags);
    }
    return result;
}

float affineDeterminant(const float4x4& matrix)
{
    const float3 column0(matrix.a00, matrix.a10, matrix.a20);
    const float3 column1(matrix.a01, matrix.a11, matrix.a21);
    const float3 column2(matrix.a02, matrix.a12, matrix.a22);
    return dot(column0, cross(column1, column2));
}

bool matrixIsFinite(const float4x4& matrix)
{
    for (size_t index = 0; index < 16; ++index) {
        if (!std::isfinite(matrix.a[index])) {
            return false;
        }
    }
    return true;
}

bool matrixHasShear(const float4x4& matrix)
{
    const float3 column0(matrix.a00, matrix.a10, matrix.a20);
    const float3 column1(matrix.a01, matrix.a11, matrix.a21);
    const float3 column2(matrix.a02, matrix.a12, matrix.a22);
    const float length0 = length(column0);
    const float length1 = length(column1);
    const float length2 = length(column2);
    if (std::min({length0, length1, length2}) <= 0.000001f) {
        return false;
    }
    constexpr float kShearEpsilon = 0.0005f;
    return std::abs(dot(column0 / length0, column1 / length1)) > kShearEpsilon ||
        std::abs(dot(column0 / length0, column2 / length2)) > kShearEpsilon ||
        std::abs(dot(column1 / length1, column2 / length2)) > kShearEpsilon;
}

bool matrixHasNonUniformScale(const float4x4& matrix)
{
    const float length0 = length(float3(matrix.a00, matrix.a10, matrix.a20));
    const float length1 = length(float3(matrix.a01, matrix.a11, matrix.a21));
    const float length2 = length(float3(matrix.a02, matrix.a12, matrix.a22));
    const float maximum = std::max({length0, length1, length2});
    const float minimum = std::min({length0, length1, length2});
    return !std::isfinite(maximum) || maximum <= 0.000001f ||
        maximum - minimum > maximum * 0.0005f;
}

std::pair<uint32_t, uint32_t> constrainedPreviewExtent(
    float width,
    float height,
    uint32_t maximumDimension,
    const render::RenderView& view)
{
    width = std::max(width, 1.0f);
    height = std::max(height, 1.0f);
    const float scale = std::min({
        1.0f,
        static_cast<float>(maximumDimension) / width,
        static_cast<float>(maximumDimension) / height,
    });
    uint32_t previewWidth = std::max(static_cast<uint32_t>(std::floor(width * scale)), 1u);
    uint32_t previewHeight = std::max(static_cast<uint32_t>(std::floor(height * scale)), 1u);
    if (!view.adaptiveResolution()) {
        // FinalBlit renders into the part of the panel occupied by the fixed view.
        const uint64_t renderWidth = view.renderWidth();
        const uint64_t renderHeight = view.renderHeight();
        if (previewWidth * renderHeight > previewHeight * renderWidth) {
            previewWidth = std::max(static_cast<uint32_t>((previewHeight * renderWidth + renderHeight / 2) / renderHeight), 1u);
        } else {
            previewHeight = std::max(static_cast<uint32_t>((previewWidth * renderHeight + renderWidth / 2) / renderWidth), 1u);
        }
    }
    return {previewWidth, previewHeight};
}

bool isWithinViewportDepth(float viewDepth, const ViewportCameraMatrices& matrices)
{
    return viewDepth >= matrices.nearPlane && viewDepth <= matrices.farPlane;
}

ImVec2 viewportPosition(float normalizedX, float normalizedY, const ImVec2& min, const ImVec2& max)
{
    return ImVec2(
        min.x + (normalizedX * 0.5f + 0.5f) * (max.x - min.x),
        min.y + (1.0f - (normalizedY * 0.5f + 0.5f)) * (max.y - min.y));
}

bool projectWorldToViewport(
    const float3& worldPosition,
    const ViewportCameraMatrices& matrices,
    const ImVec2& min,
    const ImVec2& max,
    ImVec2& screenPosition)
{
    const float4 viewPosition = matrices.view * float4(worldPosition, 1.0f);
    if (!isWithinViewportDepth(-viewPosition.z, matrices)) {
        return false;
    }
    const float4 clipPosition = matrices.projection * viewPosition;
    if (!std::isfinite(clipPosition.w) || std::abs(clipPosition.w) <= 0.000001f) {
        return false;
    }
    const float normalizedX = clipPosition.x / clipPosition.w;
    const float normalizedY = clipPosition.y / clipPosition.w;
    if (!std::isfinite(normalizedX) || !std::isfinite(normalizedY) ||
        normalizedX < -1.0f || normalizedX > 1.0f ||
        normalizedY < -1.0f || normalizedY > 1.0f) {
        return false;
    }
    screenPosition = viewportPosition(normalizedX, normalizedY, min, max);
    return true;
}

float4 boundsCorner(const scene::Bounds& bounds, uint32_t index)
{
    return float4(
        (index & 1u) ? bounds.max.x : bounds.min.x,
        (index & 2u) ? bounds.max.y : bounds.min.y,
        (index & 4u) ? bounds.max.z : bounds.min.z,
        1.0f);
}

void includeSceneObjectBounds(const scene::Scene& scene, const scene::ConstSceneObject& object, scene::Bounds& bounds)
{
    if (const auto* mesh = object.tryGetComponent<scene::MeshComponent>()) {
        for (const int32_t index : mesh->renderNodeIndices) {
            const auto& instance = scene.renderNodes()[index];
            const auto& localBounds = scene.renderPrimitives()[instance.renderPrimitiveIndex].localBounds;
            if (!localBounds.valid) { continue; }
            for (uint32_t corner = 0; corner < 8; ++corner) {
                const auto point = instance.worldMatrix * boundsCorner(localBounds, corner);
                bounds.include(float3(point.x, point.y, point.z));
            }
        }
    }
    for (const auto child : object.getComponent<scene::RelationshipComponent>().children) {
        includeSceneObjectBounds(scene, scene.sceneGraph().object(child), bounds);
    }
}

bool clipViewportEdge(float4& start, float4& end)
{
    const auto distances = [](const float4& point) {
        return std::array{point.w + point.x, point.w - point.x, point.w + point.y, point.w - point.y,
            point.z - ML_NDC_NEAR_NO_REVERSE * point.w, point.w - point.z};
    };
    const auto startDistances = distances(start);
    const auto endDistances = distances(end);
    float enter = 0.0f;
    float exit = 1.0f;
    // Clip before dividing by w so edges crossing the near plane retain their visible segment.
    for (size_t plane = 0; plane < startDistances.size(); ++plane) {
        const float a = startDistances[plane];
        const float b = endDistances[plane];
        if (a < 0.0f && b < 0.0f) { return false; }
        if (a < 0.0f) { enter = std::max(enter, a / (a - b)); }
        else if (b < 0.0f) { exit = std::min(exit, a / (a - b)); }
    }
    if (enter >= exit) { return false; }
    const float4 delta = end - start;
    if (exit < 1.0f) { end = start + delta * exit; }
    if (enter > 0.0f) { start += delta * enter; }
    return start.w > 0.0f && end.w > 0.0f;
}

bool drawCloudControls(environment::WeatherState& weather, const environment::AtmosphereState& atmosphere)
{
    bool changed = false;
    changed |= ImGui::Checkbox("Volumetric clouds", &weather.cloudEnabled);
    const float maximumCloudAltitude = atmosphere.topRadiusKm - atmosphere.bottomRadiusKm;
    const float maximumCloudBase = std::nextafter(maximumCloudAltitude, 0.0f);
    changed |= ImGui::SliderFloat("Coverage", &weather.cloudCoverage, 0.0f, 1.0f, "%.3f");
    changed |= ImGui::DragFloat("Cloud density", &weather.cloudDensity, 0.01f,
        0.0f, 100.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::DragFloat("Cloud base (km)", &weather.cloudBaseAltitudeKm,
            0.01f, 0.0f, maximumCloudBase, "%.3f", ImGuiSliderFlags_AlwaysClamp)) {
        weather.cloudTopAltitudeKm = std::clamp(weather.cloudTopAltitudeKm,
            std::nextafter(weather.cloudBaseAltitudeKm, maximumCloudAltitude), maximumCloudAltitude);
        changed = true;
    }
    const float minimumCloudTop = std::nextafter(
        std::clamp(weather.cloudBaseAltitudeKm, 0.0f, maximumCloudBase), maximumCloudAltitude);
    changed |= ImGui::DragFloat("Cloud top (km)", &weather.cloudTopAltitudeKm,
        0.01f, minimumCloudTop, maximumCloudAltitude,
        "%.3f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::Text("Atmosphere height: %.3f km; active clouds must fit inside it.", maximumCloudAltitude);
    changed |= ImGui::DragFloat("Cloud extinction (km^-1)", &weather.cloudExtinctionPerKm,
        0.1f, 0.0f, 1000.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::DragFloat("Horizontal cloud pattern size (km)", &weather.cloudPatternWorldSizeKm,
        0.01f, environment::kMinCloudLayoutKm, environment::kMaxCloudLayoutKm, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::DragFloat("Vertical cloud noise size (km)", &weather.cloudVerticalNoiseWorldSizeKm,
        std::max(0.001f, weather.cloudVerticalNoiseWorldSizeKm * 0.005f),
        environment::kMinCloudLayoutKm, environment::kMaxCloudLayoutKm, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    if (ImGui::SmallButton("Match horizontal size")) {
        weather.cloudVerticalNoiseWorldSizeKm = weather.cloudPatternWorldSizeKm;
        changed = true;
    }
    bool separateCloudDetail = weather.cloudDetailWorldSizeKm > 0.0f;
    if (ImGui::Checkbox("Separate cloud detail", &separateCloudDetail)) {
        // Start at the horizontal fine-noise period of the original material.
        weather.cloudDetailWorldSizeKm = separateCloudDetail
            ? std::max(environment::kMinCloudLayoutKm, weather.cloudPatternWorldSizeKm / 60.0f)
            : 0.0f;
        changed = true;
    }
    if (separateCloudDetail) {
        changed |= ImGui::DragFloat("Cloud detail period (km)", &weather.cloudDetailWorldSizeKm,
            std::max(0.001f, weather.cloudDetailWorldSizeKm * 0.005f),
            environment::kMinCloudLayoutKm, environment::kMaxCloudLayoutKm, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::SliderFloat("Cloud detail erosion", &weather.cloudDetailErosion,
            0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    } else {
        changed |= ImGui::SliderFloat("Cloud warp strength", &weather.cloudWarpStrength,
            0.0f, 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Cloud warp detail scale", &weather.cloudWarpDetailScale,
            0.01f, 0.25f, 8.0f, "%.2fx", ImGuiSliderFlags_AlwaysClamp);
    }
    changed |= ImGui::DragFloat2("Cloud position offset X/Z (km)", &weather.cloudPatternOffsetKm.x,
        0.001f, -environment::kMaxCloudLayoutKm, environment::kMaxCloudLayoutKm, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::DragFloat("Cloud shadow half-width (km)", &weather.cloudShadowExtentKm,
        0.01f, environment::kMinCloudLayoutKm, environment::kMaxCloudLayoutKm, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::DragFloat("Wind (m/real second)", &weather.windSpeed,
        0.1f, 0.0f, 1000.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    float windDirection[] = {weather.windDirection.x, weather.windDirection.y};
    if (ImGui::DragFloat2("Wind direction (east/north)", windDirection, 0.01f)) {
        weather.windDirection = float2(windDirection[0], windDirection[1]);
        changed = true;
    }
    changed |= ImGui::InputScalar("Cloud noise seed", ImGuiDataType_U32, &weather.noiseSeed);
    ImGui::TextUnformatted("Clock pause freezes astronomy; zero wind freezes cloud drift.");
    return changed;
}

bool drawFogVolumeProperties(environment::LocalFogVolume& volume)
{
    bool changed = false;
    changed |= ImGui::Checkbox("Enabled", &volume.enabled);
    changed |= ImGui::DragFloat3("Center (m)", volume.centerMeters.data(), 0.1f);
    changed |= ImGui::DragFloat3("Rotation XYZ (deg)", volume.rotationDegrees.data(), 0.5f);
    changed |= ImGui::InputFloat("Radius (m)", &volume.radiusMeters);
    changed |= ImGui::InputFloat("Radial extinction", &volume.radialExtinction);
    changed |= ImGui::InputFloat("Height extinction", &volume.heightExtinction);
    changed |= ImGui::InputFloat("Height falloff", &volume.heightFalloff);
    changed |= ImGui::InputFloat("Unit-sphere height offset", &volume.heightOffset);
    changed |= ImGui::ColorEdit3("Albedo", volume.albedo.data(), ImGuiColorEditFlags_Float);
    changed |= ImGui::ColorEdit3("Emissive", volume.emissive.data(), ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
    changed |= ImGui::SliderInt("Sort priority", &volume.sortPriority, -127, 127);
    return changed;
}

bool drawPunctualLightProperties(scene::PunctualLight& light)
{
    bool changed = false;
    auto& p = light.properties;
    if (light.imported.has_value()) {
        ImGui::TextDisabled("Imported source: %s / node %d",
            light.imported->sourceId.empty() ? "<scene>" : light.imported->sourceId.c_str(),
            light.imported->sourceNodeIndex);
        ImGui::TextWrapped("Pose follows the source hierarchy. World-space edits are stored as local offsets.");
    }
    changed |= ImGui::Checkbox("Enabled", &light.enabled);
    float color[] = {p.color.x, p.color.y, p.color.z};
    if (ImGui::ColorEdit3("Linear Rec.709 color", color, ImGuiColorEditFlags_Float)) {
        p.color = float3(color[0], color[1], color[2]);
        changed = true;
    }
    const bool spot = p.type == "spot";
    ImGui::BeginDisabled(light.iesProfile && light.useIESIntensity);
    scene::LightUnit unit = p.intensityUnit;
    if (ImGui::BeginCombo("Unit", scene::lightUnitName(unit))) {
        for (scene::LightUnit candidate : {scene::LightUnit::Lux, scene::LightUnit::Candela,
                 scene::LightUnit::Lumens, scene::LightUnit::EV100}) {
            if (!scene::validLightUnit(p.type, candidate)) { continue; }
            if (ImGui::Selectable(scene::lightUnitName(candidate), candidate == unit)) {
                double si = scene::lightIntensitySI(p.type, unit, p.intensity, p.innerConeAngle, p.outerConeAngle);
                // Zero cannot be represented logarithmically; keep an off light off.
                if (candidate != scene::LightUnit::EV100 || si > 0.0) {
                    p.intensity = scene::lightIntensityFromSI(p.type, candidate, si, p.innerConeAngle, p.outerConeAngle);
                    p.intensityUnit = candidate;
                    changed = true;
                }
            }
        }
        ImGui::EndCombo();
    }
    const double minIntensity = p.intensityUnit == scene::LightUnit::EV100 ? -32.0 : 0.0;
    const double maxIntensity = p.intensityUnit == scene::LightUnit::EV100 ? 38.0 : 1e12;
    changed |= ImGui::DragScalar("Intensity", ImGuiDataType_Double, &p.intensity,
        0.1f, &minIntensity, &maxIntensity, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::EndDisabled();
    {
        float position[] = {light.position.x, light.position.y, light.position.z};
        if (ImGui::DragFloat3("Position (m)", position, 0.01f)) {
            light.position = float3(position[0], position[1], position[2]);
            changed = true;
        }
        const double minRange = 0.0;
        changed |= ImGui::DragScalar("Range (m; 0 = infinite)", ImGuiDataType_Double,
            &p.range, 0.1f, &minRange, nullptr, "%.2f");
        const double maxSourceRadius = 10000.0;
        changed |= ImGui::DragScalar("Shadow source radius (m)", ImGuiDataType_Double,
            &p.sourceRadius, 0.01f, &minRange, &maxSourceRadius, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        const double maxScattering = 65504.0;
        changed |= ImGui::DragScalar("Volumetric scattering intensity", ImGuiDataType_Double,
            &p.volumetricScatteringIntensity, 0.02f, &minRange, &maxScattering, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::Checkbox("Cast volumetric shadow", &p.castVolumetricShadow);
    }
    if (spot || light.iesProfile) {
        float direction[] = {light.direction.x, light.direction.y, light.direction.z};
        if (ImGui::DragFloat3("Emission direction", direction, 0.01f)) {
            light.direction = float3(direction[0], direction[1], direction[2]);
            changed = true;
        }
    }
    if (spot) {
        float outer = static_cast<float>(p.outerConeAngle * 57.295779513);
        float inner = static_cast<float>(p.innerConeAngle * 57.295779513);
        if (ImGui::SliderFloat("Outer cone (deg)", &outer, 0.1f, 90.0f)) {
            p.outerConeAngle = double(outer) / 57.295779513;
            p.innerConeAngle = std::min(p.innerConeAngle, p.outerConeAngle - 1e-5);
            changed = true;
        }
        if (ImGui::SliderFloat("Inner cone (deg)", &inner, 0.0f, outer - 0.001f)) {
            p.innerConeAngle = double(inner) / 57.295779513;
            changed = true;
        }
    }
    return changed;
}

bool drawRectLightProperties(scene::RectLight& light)
{
    bool changed = false;
    changed |= ImGui::Checkbox("Enabled", &light.enabled);
    float color[]{light.color.x, light.color.y, light.color.z};
    if (ImGui::ColorEdit3("Linear Rec.709 color", color, ImGuiColorEditFlags_Float)) {
        light.color = float3(color[0], color[1], color[2]);
        changed = true;
    }
    float position[]{light.position.x, light.position.y, light.position.z};
    if (ImGui::DragFloat3("Position (m)", position, 0.01f)) {
        light.position = float3(position[0], position[1], position[2]);
        changed = true;
    }
    float direction[]{light.direction.x, light.direction.y, light.direction.z};
    if (ImGui::DragFloat3("Emission direction", direction, 0.01f)) {
        light.direction = float3(direction[0], direction[1], direction[2]);
        changed = true;
    }
    changed |= ImGui::DragFloat("Width (m)", &light.width, 0.01f, 0.001f, 1e6f,
        "%.3f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::DragFloat("Height (m)", &light.height, 0.01f, 0.001f, 1e6f,
        "%.3f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::DragFloat("Roll (deg)", &light.rollDegrees, 0.5f);
    changed |= ImGui::DragFloat("Luminance (cd/m²)", &light.luminance, 1.0f, 0.0f, 1e12f,
        "%.2f", ImGuiSliderFlags_AlwaysClamp);
    changed |= ImGui::DragFloat("Range (m; 0 = infinite)", &light.range, 0.1f, 0.0f, 1e6f,
        "%.2f", ImGuiSliderFlags_AlwaysClamp);
    return changed;
}

const char* worldItemTypeLabel(scene::WorldItemType type)
{
    switch (type) {
    case scene::WorldItemType::LocalFogVolume: return "Fog Volume";
    case scene::WorldItemType::PunctualLight: return "Light";
    case scene::WorldItemType::RectLight: return "Rect Light";
    }
    return "";
}

CameraViewDimensions cameraViewDimensions(
    const render::RenderGraphProperties& camera,
    const CameraFrame& frame,
    float viewportWidth,
    float viewportHeight)
{
    const float aspect = std::max(viewportWidth / std::max(viewportHeight, 1.0f), 0.001f);
    const std::string projection = camera["projection"].get<std::string>();
    const float height = projection == "orthographic"
        ? cameraOrthoHeight(camera, frame.distance)
        : cameraDefaultOrthoHeight(camera, frame.distance);
    return CameraViewDimensions{
        .width = std::max(height * aspect, 0.0001f),
        .height = height,
    };
}

bool translateCamera(render::RenderGraphProperties& camera, const float3& offset)
{
    const float amount = length(offset);
    if (amount <= 0.000001f || !std::isfinite(amount)) {
        return false;
    }

    CameraFrame frame = cameraFrameFrom(camera);
    storeVec3Property(camera, "eye", frame.eye + offset);
    storeVec3Property(camera, "center", frame.center + offset);
    storeVec3Property(camera, "up", frame.up);
    return true;
}

bool orbitCamera(float deltaX, float deltaY, float width, float height, float eye[3], const float center[3], float up[3])
{
    if (deltaX == 0.0f && deltaY == 0.0f) {
        return false;
    }

    constexpr float kPi = 3.14159265358979323846f;
    constexpr float kPolePad = 0.001f;
    const float2 displacement(
        deltaX / std::max(width, 1.0f),
        deltaY / std::max(height, 1.0f));

    const float3 worldUp(0.0f, 1.0f, 0.0f);
    const float3 cameraUp(up[0], up[1], up[2]);
    const float3 origin(center[0], center[1], center[2]);
    const float3 position(eye[0], eye[1], eye[2]);
    const float radius = length(position - origin);
    if (radius <= 0.000001f || !std::isfinite(radius)) {
        return false;
    }

    const float3 direction = (position - origin) / radius;
    const float cosElev = std::clamp(dot(direction, worldUp), -1.0f, 1.0f);
    float3 horizontal = direction - worldUp * cosElev;
    const float sinElev = length(horizontal);
    const float elev = std::atan2(sinElev, cosElev);
    // At either pole the screen's up direction supplies the missing azimuth.
    horizontal = sinElev < 0.000001f
        ? normalize((cameraUp - worldUp * cameraUp.y) * -cosElev)
        : horizontal / sinElev;
    const float3 levelRight = cross(worldUp, horizontal);
    const float3 levelUp = cross(direction, levelRight);

    const float yaw = -displacement.x * 2.0f * kPi;
    const float yawC = std::cos(yaw);
    const float yawS = std::sin(yaw);
    horizontal = horizontal * yawC + levelRight * yawS;

    const float pitch = -displacement.y * 2.0f * kPi;
    const float newElev = std::clamp(elev - pitch, kPolePad, kPi - kPolePad);
    const float3 newDirection = worldUp * std::cos(newElev) + horizontal * std::sin(newElev);
    const float3 newRight = cross(worldUp, horizontal);
    const float3 newLevelUp = cross(newDirection, newRight);
    // Carry the existing roll onto the new world-up frame.
    const float3 newUp = normalize(newLevelUp * dot(cameraUp, levelUp) + newRight * dot(cameraUp, levelRight));

    const float3 newEye = origin + newDirection * radius;
    eye[0] = newEye.x;
    eye[1] = newEye.y;
    eye[2] = newEye.z;
    up[0] = newUp.x;
    up[1] = newUp.y;
    up[2] = newUp.z;
    return true;
}

bool dollyCamera(float wheel, render::RenderGraphProperties& camera)
{
    if (wheel == 0.0f) {
        return false;
    }

    float eye[3] = {};
    float center[3] = {};
    readVec3Property(camera, "eye", eye);
    readVec3Property(camera, "center", center);

    const std::string projection = camera["projection"].get<std::string>();
    constexpr float kWheelZoomRate = 0.1f;
    const float factor = std::pow(1.0f - kWheelZoomRate, wheel);

    if (projection == "orthographic") {
        const float3 eyeVec(eye[0], eye[1], eye[2]);
        const float3 centerVec(center[0], center[1], center[2]);
        const float distance = std::max(length(eyeVec - centerVec), 0.001f);
        constexpr float kPi = 3.14159265358979323846f;
        const float fovRadians = std::clamp(
            propertyFloatOr(camera, "fovDegrees", 60.0f),
            1.0f,
            179.0f) * (kPi / 180.0f);
        const float defaultHeight = std::max(2.0f * distance * std::tan(fovRadians * 0.5f), 0.0001f);
        const float currentHeight = std::max(propertyFloatOr(camera, "orthoHeight", defaultHeight), 0.0001f);
        camera["orthoHeight"] = std::max(currentHeight * factor, 0.0001f);
        return true;
    }

    const float3 offset(float3(eye[0], eye[1], eye[2]) - float3(center[0], center[1], center[2]));
    const float distance = length(offset);
    if (distance <= 0.000001f || !std::isfinite(distance)) {
        return false;
    }

    const float newDistance = std::max(distance * factor, 0.0001f);
    const float3 newEye = float3(center[0], center[1], center[2]) + (offset / distance) * newDistance;
    eye[0] = newEye.x;
    eye[1] = newEye.y;
    eye[2] = newEye.z;
    storeVec3Property(camera, "eye", eye);
    return true;
}

bool dragDollyCamera(
    float deltaX,
    float deltaY,
    float width,
    float height,
    render::RenderGraphProperties& camera)
{
    if (deltaX == 0.0f && deltaY == 0.0f) {
        return false;
    }

    const float2 displacement(
        deltaX / std::max(width, 1.0f),
        deltaY / std::max(height, 1.0f));
    const float amount = std::abs(displacement.x) > std::abs(displacement.y)
        ? displacement.x
        : -displacement.y;
    if (amount == 0.0f) {
        return false;
    }

    const std::string projection = camera["projection"].get<std::string>();
    if (projection == "orthographic") {
        const CameraFrame frame = cameraFrameFrom(camera);
        const float currentHeight = cameraOrthoHeight(camera, frame.distance);
        camera["orthoHeight"] = std::max(currentHeight * std::max(1.0f - amount, 0.0001f), 0.0001f);
        return true;
    }

    CameraFrame frame = cameraFrameFrom(camera);
    if (frame.distance <= 0.000001f || !std::isfinite(frame.distance) || amount >= kMaxDollyDisplacement) {
        return false;
    }

    const float3 movement = (frame.center - frame.eye) * amount;
    const float movementLength = length(movement);
    if (movementLength <= 0.000001f || !std::isfinite(movementLength)) {
        return false;
    }

    storeVec3Property(camera, "eye", frame.eye + movement);
    storeVec3Property(camera, "up", frame.up);
    return true;
}

bool panCamera(
    float deltaX,
    float deltaY,
    float width,
    float height,
    render::RenderGraphProperties& camera)
{
    if (deltaX == 0.0f && deltaY == 0.0f) {
        return false;
    }

    const CameraFrame frame = cameraFrameFrom(camera);
    const CameraViewDimensions view = cameraViewDimensions(camera, frame, width, height);
    const float2 displacement(
        deltaX / std::max(width, 1.0f),
        deltaY / std::max(height, 1.0f));
    const float3 offset =
        frame.right * (-displacement.x * view.width) +
        frame.viewUp * (displacement.y * view.height);
    return translateCamera(camera, offset);
}

bool keyboardMoveCamera(float rightAmount, float forwardAmount, render::RenderGraphProperties& camera)
{
    if (rightAmount == 0.0f && forwardAmount == 0.0f) {
        return false;
    }

    const CameraFrame frame = cameraFrameFrom(camera);
    const float3 offset = frame.right * rightAmount + frame.forward * forwardAmount;
    return translateCamera(camera, offset);
}

void copyToBuffer(const std::string& value, char* buffer, size_t bufferSize)
{
    if (buffer == nullptr || bufferSize == 0) {
        return;
    }
    std::memset(buffer, 0, bufferSize);
    const size_t copySize = std::min(value.size(), bufferSize - 1);
    std::memcpy(buffer, value.data(), copySize);
}

bool isMarkedRenderGraphOutput(const render::RenderGraph& graph, std::string_view fullName)
{
    for (const render::RenderGraphOutput& output : graph.outputs()) {
        if (render::makeRenderGraphFieldName(output.passName, output.fieldName) == fullName) {
            return true;
        }
    }
    return false;
}

void loadImGuiLayout()
{
    std::error_code error;
    if (std::filesystem::exists(kImGuiLayoutFilename, error)) {
        ImGui::LoadIniSettingsFromDisk(kImGuiLayoutFilename);
    } else {
        ImGui::LoadIniSettingsFromMemory(kDefaultImGuiIni, std::strlen(kDefaultImGuiIni));
    }
}

render::RenderGraphNode* findRenderGraphNodeForOutput(
    render::RenderGraph& graph,
    std::string_view outputName)
{
    std::string passName;
    std::string fieldName;
    if (!render::splitRenderGraphFieldName(outputName, passName, fieldName)) {
        return nullptr;
    }
    return graph.findNode(passName);
}

bool isCameraRuntimeSetting(const render::RenderGraphRuntimeSetting& setting)
{
    return setting.key == "camera" || setting.key.rfind("camera.", 0) == 0;
}

bool hasVisibleRuntimeSettings(
    const std::vector<render::RenderGraphRuntimeSetting>& settings,
    bool hideCameraSettings)
{
    for (const render::RenderGraphRuntimeSetting& setting : settings) {
        if (hideCameraSettings && isCameraRuntimeSetting(setting)) {
            continue;
        }
        return true;
    }
    return false;
}

const render::RenderGraphProperties* nestedProperty(
    const render::RenderGraphProperties& properties,
    std::string_view key)
{
    const render::RenderGraphProperties* current = &properties;
    size_t begin = 0;
    while (begin < key.size()) {
        const size_t dot = key.find('.', begin);
        const std::string part(key.substr(begin, dot == std::string_view::npos ? key.size() - begin : dot - begin));
        if (part.empty() || !current->is_object()) {
            return nullptr;
        }
        const auto iter = current->find(part);
        if (iter == current->end()) {
            return nullptr;
        }
        if (dot == std::string_view::npos) {
            return &(*iter);
        }
        current = &(*iter);
        begin = dot + 1;
    }
    return nullptr;
}

void setNestedProperty(
    render::RenderGraphProperties& properties,
    std::string_view key,
    render::RenderGraphProperties value)
{
    if (!properties.is_object()) {
        properties = render::RenderGraphProperties::object();
    }

    render::RenderGraphProperties* current = &properties;
    size_t begin = 0;
    while (begin < key.size()) {
        const size_t dot = key.find('.', begin);
        const std::string part(key.substr(begin, dot == std::string_view::npos ? key.size() - begin : dot - begin));
        if (part.empty()) {
            return;
        }
        if (dot == std::string_view::npos) {
            (*current)[part] = std::move(value);
            return;
        }
        render::RenderGraphProperties& child = (*current)[part];
        if (!child.is_object()) {
            child = render::RenderGraphProperties::object();
        }
        current = &child;
        begin = dot + 1;
    }
}

void mergeRuntimeProperties(
    render::RenderGraphProperties& destination,
    const render::RenderGraphProperties& source)
{
    if (!source.is_object()) {
        return;
    }
    if (!destination.is_object()) {
        destination = render::RenderGraphProperties::object();
    }
    for (auto iter = source.begin(); iter != source.end(); ++iter) {
        if (iter.value().is_object() && destination.contains(iter.key()) && destination[iter.key()].is_object()) {
            mergeRuntimeProperties(destination[iter.key()], iter.value());
            continue;
        }
        destination[iter.key()] = iter.value();
    }
}

render::RenderGraphProperties effectiveNodeProperties(const render::RenderGraphNode& node)
{
    render::RenderGraphProperties properties = node.properties.is_object()
        ? node.properties
        : render::RenderGraphProperties::object();
    mergeRuntimeProperties(properties, node.runtimeProperties);
    return properties;
}

render::RenderGraphProperties runtimeSettingValue(
    const render::RenderGraphNode& node,
    const render::RenderGraphRuntimeSetting& setting)
{
    if (const render::RenderGraphProperties* value = nestedProperty(node.runtimeProperties, setting.key)) {
        return *value;
    }
    if (const render::RenderGraphProperties* value = nestedProperty(node.properties, setting.key)) {
        return *value;
    }
    return setting.defaultValue;
}

float floatValueOr(const render::RenderGraphProperties& value, float fallback)
{
    if (!value.is_number()) {
        return fallback;
    }
    const float result = value.get<float>();
    return std::isfinite(result) ? result : fallback;
}

int intValueOr(const render::RenderGraphProperties& value, int fallback)
{
    if (!value.is_number_integer() && !value.is_number_unsigned()) {
        return fallback;
    }
    return value.get<int>();
}

bool boolValueOr(const render::RenderGraphProperties& value, bool fallback)
{
    return value.is_boolean() ? value.get<bool>() : fallback;
}

std::string stringValueOr(const render::RenderGraphProperties& value, std::string fallback)
{
    return value.is_string() ? value.get<std::string>() : std::move(fallback);
}

void floatArrayValueOr(
    const render::RenderGraphProperties& value,
    float* outValues,
    size_t count,
    const render::RenderGraphProperties& fallback)
{
    for (size_t index = 0; index < count; ++index) {
        outValues[index] = 0.0f;
        if (fallback.is_array() && fallback.size() > index && fallback[index].is_number()) {
            outValues[index] = fallback[index].get<float>();
        }
        if (value.is_array() && value.size() > index && value[index].is_number()) {
            outValues[index] = value[index].get<float>();
        }
    }
}

bool drawRuntimeSettingControl(
    const render::RenderGraphRuntimeSetting& setting,
    const render::RenderGraphProperties& currentValue,
    render::RenderGraphProperties& outValue)
{
    const char* label = setting.label.empty() ? setting.key.c_str() : setting.label.c_str();
    if (setting.type != render::RenderGraphRuntimeSettingType::Bool &&
        setting.type != render::RenderGraphRuntimeSettingType::ActionCounter) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(label);
        ImGui::PopTextWrapPos();
        ImGui::SetNextItemWidth(-std::numeric_limits<float>::min());
    }
    switch (setting.type) {
    case render::RenderGraphRuntimeSettingType::Bool: {
        bool value = boolValueOr(currentValue, boolValueOr(setting.defaultValue, false));
        bool changed = ImGui::Checkbox("##value", &value);
        ImGui::SameLine();
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(label);
        ImGui::PopTextWrapPos();
        if (ImGui::IsItemClicked()) {
            value = !value;
            changed = true;
        }
        if (changed) {
            outValue = value;
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::Int: {
        int value = intValueOr(currentValue, intValueOr(setting.defaultValue, 0));
        const int minValue = intValueOr(setting.minValue, 0);
        const int maxValue = std::max(intValueOr(setting.maxValue, 100), minValue);
        if (ImGui::SliderInt("##value", &value, minValue, maxValue)) {
            outValue = std::clamp(value, minValue, maxValue);
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::Float: {
        float value = floatValueOr(currentValue, floatValueOr(setting.defaultValue, 0.0f));
        const float minValue = floatValueOr(setting.minValue, 0.0f);
        const float maxValue = std::max(floatValueOr(setting.maxValue, 1.0f), minValue);
        if (ImGui::SliderFloat("##value", &value, minValue, maxValue, "%.3f")) {
            outValue = std::clamp(value, minValue, maxValue);
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::Float3: {
        float values[3] = {};
        floatArrayValueOr(currentValue, values, 3, setting.defaultValue);
        if (ImGui::InputFloat3("##value", values, "%.6f")) {
            outValue = {values[0], values[1], values[2]};
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::Float4: {
        float values[4] = {};
        floatArrayValueOr(currentValue, values, 4, setting.defaultValue);
        if (ImGui::InputFloat4("##value", values, "%.4f")) {
            outValue = {values[0], values[1], values[2], values[3]};
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::String: {
        const std::string value = currentValue.is_string() ? currentValue.get<std::string>() :
            (setting.defaultValue.is_string() ? setting.defaultValue.get<std::string>() : std::string{});
        std::array<char, 4096> text{};
        std::copy_n(value.data(), std::min(value.size(), text.size() - 1), text.data());
        if (ImGui::InputText("##value", text.data(), text.size(), ImGuiInputTextFlags_EnterReturnsTrue)) {
            outValue = std::string(text.data());
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::Color4: {
        float values[4] = {};
        floatArrayValueOr(currentValue, values, 4, setting.defaultValue);
        if (ImGui::ColorEdit4("##value", values)) {
            outValue = {values[0], values[1], values[2], values[3]};
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::Enum: {
        if (setting.options.empty()) {
            return false;
        }
        int selectedIndex = 0;
        for (int index = 0; index < static_cast<int>(setting.options.size()); ++index) {
            if (setting.options[static_cast<size_t>(index)].value == currentValue) {
                selectedIndex = index;
                break;
            }
        }
        const char* preview = setting.options[static_cast<size_t>(selectedIndex)].label.c_str();
        bool changed = false;
        if (ImGui::BeginCombo("##value", preview)) {
            for (int index = 0; index < static_cast<int>(setting.options.size()); ++index) {
                const bool selected = index == selectedIndex;
                if (ImGui::Selectable(setting.options[static_cast<size_t>(index)].label.c_str(), selected)) {
                    selectedIndex = index;
                    changed = true;
                }
                if (selected) {
                    ImGui::SetItemDefaultFocus();
                }
            }
            ImGui::EndCombo();
        }
        if (changed) {
            outValue = setting.options[static_cast<size_t>(selectedIndex)].value;
            return true;
        }
        return false;
    }
    case render::RenderGraphRuntimeSettingType::ActionCounter: {
        const bool wrapLabel = ImGui::CalcTextSize(label).x + ImGui::GetStyle().FramePadding.x * 2.0f >
            ImGui::GetContentRegionAvail().x;
        if (wrapLabel) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextUnformatted(label);
            ImGui::PopTextWrapPos();
        }
        if (ImGui::Button(wrapLabel ? "Apply##value" : label)) {
            const int value = std::max(intValueOr(currentValue, intValueOr(setting.defaultValue, 0)), 0);
            outValue = value + 1;
            return true;
        }
        return false;
    }
    }

    return false;
}
ImU32 colorForPassType(const std::string& type)
{
    uint32_t hash = 2166136261u;
    for (const char c : type) {
        hash ^= static_cast<uint8_t>(c);
        hash *= 16777619u;
    }

    const float hue = static_cast<float>(hash % 360u) / 360.0f;
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;
    ImGui::ColorConvertHSVtoRGB(hue, 0.72f, 0.78f, r, g, b);
    return ImGui::GetColorU32(ImVec4(r, g, b, 1.0f));
}

const char* renderGraphFieldVisibilityName(render::RenderGraphFieldVisibility visibility)
{
    return visibility == render::RenderGraphFieldVisibility::Input ? "Input" : "Output";
}

const char* renderGraphResourceTypeName(render::RenderGraphResourceType type)
{
    switch (type) {
    case render::RenderGraphResourceType::Texture2D:
        return "Texture2D";
    case render::RenderGraphResourceType::Buffer:
        return "Buffer";
    case render::RenderGraphResourceType::AccelerationStructure:
        return "AccelerationStructure";
    }

    return "Unknown";
}

const char* renderGraphResourceAccessName(render::RenderGraphResourceAccess access)
{
    switch (access) {
    case render::RenderGraphResourceAccess::None:
        return "None";
    case render::RenderGraphResourceAccess::TextureSampleRead:
        return "SampleRead";
    case render::RenderGraphResourceAccess::TextureSampleReadGeneral:
        return "SampleReadGeneral";
    case render::RenderGraphResourceAccess::TextureColorWrite:
        return "ColorWrite";
    case render::RenderGraphResourceAccess::TextureDepthStencilWrite:
        return "DepthStencilWrite";
    case render::RenderGraphResourceAccess::TextureTransferRead:
        return "TransferRead";
    case render::RenderGraphResourceAccess::TextureTransferWrite:
        return "TransferWrite";
    case render::RenderGraphResourceAccess::TextureStorageRead:
        return "StorageRead";
    case render::RenderGraphResourceAccess::TextureStorageWrite:
        return "StorageWrite";
    case render::RenderGraphResourceAccess::TextureStorageReadWrite:
        return "StorageReadWrite";
    case render::RenderGraphResourceAccess::BufferShaderRead:
        return "ShaderRead";
    case render::RenderGraphResourceAccess::BufferStorageRead:
        return "StorageRead";
    case render::RenderGraphResourceAccess::BufferStorageWrite:
        return "StorageWrite";
    case render::RenderGraphResourceAccess::BufferStorageReadWrite:
        return "StorageReadWrite";
    case render::RenderGraphResourceAccess::BufferTransferRead:
        return "TransferRead";
    case render::RenderGraphResourceAccess::BufferTransferWrite:
        return "TransferWrite";
    case render::RenderGraphResourceAccess::BufferConstantRead:
        return "ConstantRead";
    case render::RenderGraphResourceAccess::BufferIndirectRead:
        return "IndirectRead";
    case render::RenderGraphResourceAccess::AccelerationStructureBuildRead:
        return "ASBuildRead";
    case render::RenderGraphResourceAccess::AccelerationStructureBuildWrite:
        return "ASBuildWrite";
    case render::RenderGraphResourceAccess::AccelerationStructureBuildReadWrite:
        return "ASBuildReadWrite";
    case render::RenderGraphResourceAccess::AccelerationStructureShaderRead:
        return "ASShaderRead";
    case render::RenderGraphResourceAccess::BufferAccelerationStructureBuildRead:
        return "ASBuildInputRead";
    case render::RenderGraphResourceAccess::BufferAccelerationStructureScratchReadWrite:
        return "ASScratchReadWrite";
    }

    return "Unknown";
}

const char* renderGraphBindlessAccessName(render::RenderGraphBindlessAccess access)
{
    switch (access) {
    case render::RenderGraphBindlessAccess::None:
        return "None";
    case render::RenderGraphBindlessAccess::SampledImage:
        return "SampledImage";
    case render::RenderGraphBindlessAccess::Buffer:
        return "Buffer";
    }

    return "Unknown";
}

const char* renderGraphFormatName(render::Format format)
{
    switch (format) {
    case render::Format::Unknown:
        return "Unknown";
    case render::Format::R8Unorm:
        return "R8Unorm";
    case render::Format::R8Snorm:
        return "R8Snorm";
    case render::Format::R8Uint:
        return "R8Uint";
    case render::Format::R8Sint:
        return "R8Sint";
    case render::Format::RG8Unorm:
        return "RG8Unorm";
    case render::Format::RG8Snorm:
        return "RG8Snorm";
    case render::Format::RG8Uint:
        return "RG8Uint";
    case render::Format::RG8Sint:
        return "RG8Sint";
    case render::Format::BGRA8Unorm:
        return "BGRA8Unorm";
    case render::Format::BGRA8sRGB:
        return "BGRA8sRGB";
    case render::Format::RGBA8Unorm:
        return "RGBA8Unorm";
    case render::Format::RGBA8Snorm:
        return "RGBA8Snorm";
    case render::Format::RGBA8sRGB:
        return "RGBA8sRGB";
    case render::Format::RGBA8Uint:
        return "RGBA8Uint";
    case render::Format::RGBA8Sint:
        return "RGBA8Sint";
    case render::Format::R16Unorm:
        return "R16Unorm";
    case render::Format::R16Snorm:
        return "R16Snorm";
    case render::Format::R16Uint:
        return "R16Uint";
    case render::Format::R16Sint:
        return "R16Sint";
    case render::Format::R16Sfloat:
        return "R16Sfloat";
    case render::Format::RG16Unorm:
        return "RG16Unorm";
    case render::Format::RG16Snorm:
        return "RG16Snorm";
    case render::Format::RG16Uint:
        return "RG16Uint";
    case render::Format::RG16Sint:
        return "RG16Sint";
    case render::Format::RG16Sfloat:
        return "RG16Sfloat";
    case render::Format::RGBA16Unorm:
        return "RGBA16Unorm";
    case render::Format::RGBA16Snorm:
        return "RGBA16Snorm";
    case render::Format::RGBA16Uint:
        return "RGBA16Uint";
    case render::Format::RGBA16Sint:
        return "RGBA16Sint";
    case render::Format::RGBA16Sfloat:
        return "RGBA16Sfloat";
    case render::Format::R32Uint:
        return "R32Uint";
    case render::Format::R32Sint:
        return "R32Sint";
    case render::Format::R32Sfloat:
        return "R32Sfloat";
    case render::Format::RG32Uint:
        return "RG32Uint";
    case render::Format::RG32Sint:
        return "RG32Sint";
    case render::Format::RG32Sfloat:
        return "RG32Sfloat";
    case render::Format::RGB32Uint:
        return "RGB32Uint";
    case render::Format::RGB32Sint:
        return "RGB32Sint";
    case render::Format::RGB32Sfloat:
        return "RGB32Sfloat";
    case render::Format::RGBA32Uint:
        return "RGBA32Uint";
    case render::Format::RGBA32Sint:
        return "RGBA32Sint";
    case render::Format::RGBA32Sfloat:
        return "RGBA32Sfloat";
    case render::Format::A2B10G10R10UnormPack32:
        return "A2B10G10R10UnormPack32";
    case render::Format::A2R10G10B10UintPack32:
        return "A2R10G10B10UintPack32";
    case render::Format::B10G11R11UfloatPack32:
        return "B10G11R11UfloatPack32";
    case render::Format::E5B9G9R9UfloatPack32:
        return "E5B9G9R9UfloatPack32";
    case render::Format::D32Sfloat:
        return "D32Sfloat";
    }

    return "Unknown";
}

std::string renderGraphFieldTag(const render::RenderGraphField& field)
{
    std::string tag = "[";
    tag += field.resourceType == render::RenderGraphResourceType::Texture2D &&
        field.textureType == render::TextureType::Texture3D ? "Texture3D" : renderGraphResourceTypeName(field.resourceType);
    tag += "/";
    tag += renderGraphResourceAccessName(field.access);
    if (field.bindlessAccess != render::RenderGraphBindlessAccess::None) {
        tag += "/";
        tag += renderGraphBindlessAccessName(field.bindlessAccess);
    }
    if (field.optional) {
        tag += "/Optional";
    }
    tag += "]";
    return tag;
}

void setRenderGraphFieldTooltip(const render::RenderGraphField& field)
{
    if (!ImGui::IsItemHovered()) {
        return;
    }

    std::string text = std::string(field.resourceType == render::RenderGraphResourceType::Texture2D &&
        field.textureType == render::TextureType::Texture3D ? "Texture3D" : renderGraphResourceTypeName(field.resourceType)) +
        " / " +
        renderGraphResourceAccessName(field.access);
    if (field.bindlessAccess != render::RenderGraphBindlessAccess::None) {
        text += "\nBindless: ";
        text += renderGraphBindlessAccessName(field.bindlessAccess);
    }
    if (field.resourceType == render::RenderGraphResourceType::Texture2D) {
        text += "\nFormat: ";
        text += renderGraphFormatName(field.format);
        if (field.textureType == render::TextureType::Texture3D) {
            text += "\nVolume: " + std::to_string(field.width) + " x " +
                std::to_string(field.height) + " x " + std::to_string(field.depth);
        }
    } else if (field.resourceType == render::RenderGraphResourceType::Buffer) {
        text += "\nSize: ";
        text += std::to_string(field.size);
        text += " bytes";
        if (field.structureStride > 0) {
            text += "\nStride: ";
            text += std::to_string(field.structureStride);
        }
    }
    if (field.optional) {
        text += "\nOptional";
    }
    if (!field.description.empty()) {
        text += "\n";
        text += field.description;
    }
    ImGui::SetTooltip("%s", text.c_str());
}

ImVec4 nvproColor(float r, float g, float b, float a)
{
    return ImVec4(r, g, b, a);
}

ImU32 nvproColorU32(float r, float g, float b, float a)
{
    return ImGui::ColorConvertFloat4ToU32(nvproColor(r, g, b, a));
}

template <size_t Count>
void applyImGuiColorGroup(ImGuiStyle& style, const ImGuiCol (&colorIndices)[Count], const ImVec4& color)
{
    for (const ImGuiCol colorIndex : colorIndices) {
        style.Colors[colorIndex] = color;
    }
}

void applyNvproImGuiStyle()
{
    ImGui::StyleColorsDark();

    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 0.0f;
    style.WindowBorderSize = 0.0f;
    style.ColorButtonPosition = ImGuiDir_Right;
    style.FrameRounding = 2.0f;
    style.FrameBorderSize = 1.0f;
    style.GrabRounding = 4.0f;
    style.IndentSpacing = 12.0f;

    style.Colors[ImGuiCol_WindowBg] = nvproColor(0.2f, 0.2f, 0.2f, 1.0f);
    style.Colors[ImGuiCol_MenuBarBg] = nvproColor(0.2f, 0.2f, 0.2f, 1.0f);
    style.Colors[ImGuiCol_ScrollbarBg] = nvproColor(0.2f, 0.2f, 0.2f, 1.0f);
    style.Colors[ImGuiCol_PopupBg] = nvproColor(0.135f, 0.135f, 0.135f, 1.0f);
    style.Colors[ImGuiCol_Border] = nvproColor(0.4f, 0.4f, 0.4f, 0.5f);
    style.Colors[ImGuiCol_FrameBg] = nvproColor(0.05f, 0.05f, 0.05f, 0.5f);

    constexpr ImGuiCol kNormalColors[] = {
        ImGuiCol_Header,
        ImGuiCol_SliderGrab,
        ImGuiCol_Button,
        ImGuiCol_CheckMark,
        ImGuiCol_ResizeGrip,
        ImGuiCol_TextSelectedBg,
        ImGuiCol_Separator,
        ImGuiCol_FrameBgActive,
    };
    applyImGuiColorGroup(style, kNormalColors, nvproColor(0.465f, 0.465f, 0.525f, 1.0f));

    constexpr ImGuiCol kActiveColors[] = {
        ImGuiCol_HeaderActive,
        ImGuiCol_SliderGrabActive,
        ImGuiCol_ButtonActive,
        ImGuiCol_ResizeGripActive,
        ImGuiCol_SeparatorActive,
    };
    applyImGuiColorGroup(style, kActiveColors, nvproColor(0.365f, 0.365f, 0.425f, 1.0f));

    constexpr ImGuiCol kHoveredColors[] = {
        ImGuiCol_HeaderHovered,
        ImGuiCol_ButtonHovered,
        ImGuiCol_FrameBgHovered,
        ImGuiCol_ResizeGripHovered,
        ImGuiCol_SeparatorHovered,
    };
    applyImGuiColorGroup(style, kHoveredColors, nvproColor(0.565f, 0.565f, 0.625f, 1.0f));

    style.Colors[ImGuiCol_TitleBgActive] = nvproColor(0.465f, 0.465f, 0.465f, 1.0f);
    style.Colors[ImGuiCol_TitleBg] = nvproColor(0.125f, 0.125f, 0.125f, 1.0f);
    style.Colors[ImGuiCol_Tab] = nvproColor(0.05f, 0.05f, 0.05f, 0.5f);
    style.Colors[ImGuiCol_TabHovered] = nvproColor(0.465f, 0.495f, 0.525f, 1.0f);
    style.Colors[ImGuiCol_TabSelected] = nvproColor(0.282f, 0.290f, 0.302f, 1.0f);
    style.Colors[ImGuiCol_TabDimmedSelected] = style.Colors[ImGuiCol_TabSelected];
    style.Colors[ImGuiCol_DockingPreview] = nvproColor(0.465f, 0.465f, 0.525f, 0.7f);
    style.Colors[ImGuiCol_DockingEmptyBg] = nvproColor(0.2f, 0.2f, 0.2f, 1.0f);
    style.Colors[ImGuiCol_ModalWindowDimBg] = nvproColor(0.465f, 0.465f, 0.465f, 0.350f);

    ImGui::SetColorEditOptions(ImGuiColorEditFlags_Float | ImGuiColorEditFlags_PickerHueWheel);
}

void applyNvproImNodesStyle()
{
    ImNodes::StyleColorsDark();

    ImNodesStyle& style = ImNodes::GetStyle();
    style.Colors[ImNodesCol_NodeBackground] = nvproColorU32(0.135f, 0.135f, 0.135f, 1.0f);
    style.Colors[ImNodesCol_NodeBackgroundHovered] = nvproColorU32(0.2f, 0.2f, 0.2f, 1.0f);
    style.Colors[ImNodesCol_NodeBackgroundSelected] = nvproColorU32(0.2f, 0.2f, 0.2f, 1.0f);
    style.Colors[ImNodesCol_NodeOutline] = nvproColorU32(0.4f, 0.4f, 0.4f, 0.5f);
    style.Colors[ImNodesCol_TitleBar] = nvproColorU32(0.125f, 0.125f, 0.125f, 1.0f);
    style.Colors[ImNodesCol_TitleBarHovered] = nvproColorU32(0.465f, 0.495f, 0.525f, 1.0f);
    style.Colors[ImNodesCol_TitleBarSelected] = nvproColorU32(0.282f, 0.290f, 0.302f, 1.0f);
    style.Colors[ImNodesCol_Link] = nvproColorU32(0.465f, 0.465f, 0.525f, 0.85f);
    style.Colors[ImNodesCol_LinkHovered] = nvproColorU32(0.565f, 0.565f, 0.625f, 1.0f);
    style.Colors[ImNodesCol_LinkSelected] = nvproColorU32(0.565f, 0.565f, 0.625f, 1.0f);
    style.Colors[ImNodesCol_Pin] = nvproColorU32(0.465f, 0.465f, 0.525f, 0.85f);
    style.Colors[ImNodesCol_PinHovered] = nvproColorU32(0.565f, 0.565f, 0.625f, 1.0f);
    style.Colors[ImNodesCol_BoxSelector] = nvproColorU32(0.465f, 0.465f, 0.525f, 0.12f);
    style.Colors[ImNodesCol_BoxSelectorOutline] = nvproColorU32(0.565f, 0.565f, 0.625f, 0.8f);
    style.Colors[ImNodesCol_GridBackground] = nvproColorU32(0.2f, 0.2f, 0.2f, 1.0f);
    style.Colors[ImNodesCol_GridLine] = nvproColorU32(0.565f, 0.565f, 0.625f, 0.18f);
    style.Colors[ImNodesCol_GridLinePrimary] = nvproColorU32(0.565f, 0.565f, 0.625f, 0.28f);
}

} // namespace

int EditorApplication::run(
    bool smokeTest,
    bool waitForGraphicsDebugger,
    const char* startupSampleId,
    const char* startupScenePath,
    const char* startupStreamAssetPath,
    render::profiling::NsightCaptureMode nsightMode,
    bool enableNsightShaderDebug,
    bool enableDebugControl,
    bool gpuDrivenScenesOnly,
    bool skipShaderWarmup,
    render::LookDevRenderPath lookDevRenderPath,
    const char* resourceInspectorSmokeOutput,
    bool gizmoSmokeTest,
    bool skipSampleShaderWarmup,
    const char* startupEnvironmentPath)
{
    lookDevRenderPath_ = lookDevRenderPath;
    gpuDrivenScenesOnly_ = gpuDrivenScenesOnly;
    if (gpuDrivenScenesOnly_) {
        if (!startupSampleId) { startupSampleId = render::kDefaultGPUDrivenSampleId; }
        if (!render::isGPUDrivenSceneSample(startupSampleId) || startupScenePath) {
            spdlog::error("GPUDrivenSample supports only MiniZorah and ZorahFull without scene path overrides");
            return 1;
        }
    }
    uint32_t taskWorkerCount = 0;
    if (!configureCPUJobBenchmark(taskWorkerCount)) { return 1; }
    const auto taskInitialization = task::initializeTaskSystem({.workerCount = taskWorkerCount});
    if (!taskInitialization) {
        spdlog::error("TaskSystem initialization failed: {}", taskInitialization.error().message);
        return 1;
    }
    struct TaskSystemShutdownGuard {
        ~TaskSystemShutdownGuard()
        {
            const bool trace = std::getenv("METALLIC_FULL_ROAM_OUTPUT") != nullptr;
            if (trace) { spdlog::info("[Benchmark shutdown] task system begin"); }
            task::shutdownTaskSystem();
            if (trace) { spdlog::info("[Benchmark shutdown] task system complete"); }
        }
    } taskSystemShutdownGuard;

    smokeTest_ = smokeTest;
    const bool terrainPlacementSmokeTest = smokeTest &&
        environmentFlagEnabled("METALLIC_SMOKE_TEST_TERRAIN_PLACEMENT");
    if (gizmoSmokeTest || terrainPlacementSmokeTest) { gizmoSmokeInput_.emplace(); }
    streamlineDebugOpen_ = environmentFlagEnabled("METALLIC_STREAMLINE_DEBUG") ||
        (smokeTest && environmentFlagEnabled("METALLIC_SMOKE_TEST_STREAMLINE_DEBUG"));
    waitForGraphicsDebugger_ = waitForGraphicsDebugger && !smokeTest;
    nsightGraphicsCaptureRequested_ =
        nsightMode != render::profiling::NsightCaptureMode::Default ||
        environmentFlagEnabled("METALLIC_NSIGHT_GRAPHICS_CAPTURE");
    nsightMode_ = nsightMode == render::profiling::NsightCaptureMode::Default
        ? render::profiling::NsightCaptureMode::GraphicsCapture : nsightMode;
    nsightShaderDebugRequested_ =
        enableNsightShaderDebug ||
        environmentFlagEnabled("METALLIC_NSIGHT_SHADER_DEBUG");
    const render::SlangShaderDebugMode shaderDebugMode = nsightShaderDebugRequested_
        ? render::SlangShaderDebugMode::ShaderDebug
        : environmentFlagEnabled(
            "METALLIC_SHADER_CAPTURE_SYMBOLS",
            METALLIC_DEFAULT_SHADER_CAPTURE_SYMBOLS != 0 && nsightGraphicsCaptureRequested_)
        ? render::SlangShaderDebugMode::CaptureSymbols
        : render::SlangShaderDebugMode::Disabled;
    render::setSlangShaderDebugMode(shaderDebugMode);
    prewarmSamplePipelines_ = !skipSampleShaderWarmup;
    if (const int warmupResult = render::prepareStartupShaderWarmup(skipShaderWarmup); warmupResult != 0) {
        return warmupResult;
    }
    render::resetSlangShaderHotReloadTracking();
    startupSampleId_ = startupSampleId != nullptr ? startupSampleId : "";
    startupScenePath_ = startupScenePath != nullptr ? startupScenePath : "";
    startupEnvironmentPath_ = startupEnvironmentPath != nullptr ? startupEnvironmentPath : "";
    if (smokeTest_ && startupSampleId_.empty()) {
        // Allow headless verification of a specific built-in sample, e.g.
        // METALLIC_SMOKE_TEST_SAMPLE=pathtracing-sharc-meet-mat
        const char* smokeSample = std::getenv("METALLIC_SMOKE_TEST_SAMPLE");
        if (smokeSample != nullptr && *smokeSample != '\0') {
            startupSampleId_ = smokeSample;
        } else {
            startupSampleId_ = startupScenePath_.empty()
                ? render::kDefaultEditorSampleId : "material-visualization-abeautiful-game";
        }
    }
    startupStreamAssetPath_ = startupStreamAssetPath != nullptr ? startupStreamAssetPath : "";
    if (!cpuJobBenchmarkConfig_.is_null()) {
        startupSampleId_ = cpuJobBenchmarkConfig_.at("sample").get<std::string>();
        startupScenePath_ = cpuJobBenchmarkConfig_.at("scenePath").get<std::string>();
        startupStreamAssetPath_ = cpuJobBenchmarkConfig_.value("streamAssetPath", std::string{});
    }
    spdlog::info(
        "[Startup] Run requested smokeTest={} waitForGraphicsDebugger={} nsightCapture={} "
        "shaderDebugMode={} startupSample='{}' "
        "sceneOverride='{}' streamAssetOverride='{}'",
        smokeTest_,
        waitForGraphicsDebugger_,
        nsightGraphicsCaptureRequested_,
        shaderDebugMode == render::SlangShaderDebugMode::ShaderDebug
            ? "unoptimized"
            : shaderDebugMode == render::SlangShaderDebugMode::CaptureSymbols
            ? "capture-symbols"
            : "disabled",
        startupSampleId_,
        startupScenePath_,
        startupStreamAssetPath_);

    initializeNsightGraphicsCapture();
    if (nsightGraphicsCapture_.state() == render::profiling::NsightGraphicsCaptureState::Error) {
        spdlog::error("Nsight startup failed: {}", nsightGraphicsCapture_.lastError());
        return 1;
    }

    if (enableDebugControl || environmentFlagEnabled("METALLIC_DEBUG_CONTROL") || environmentFlagEnabled("METALLIC_SHADER_TRACE")) {
        try {
            debug::DebugLimits limits;
            if (const char* config = std::getenv("METALLIC_DEBUG_LIMITS")) {
                const auto values = render::RenderGraphProperties::parse(config);
                limits.snapshotCount = values.value("snapshotCount", limits.snapshotCount);
                limits.snapshotBytes = values.value("snapshotBytes", limits.snapshotBytes);
                limits.capturePoolBytes = values.value("capturePoolBytes", limits.capturePoolBytes);
                limits.jobBytes = values.value("jobBytes", limits.jobBytes);
                limits.frameBytes = values.value("frameBytes", limits.frameBytes);
                limits.probeScanBytes = values.value("probeScanBytes", limits.probeScanBytes);
                limits.queueCount = values.value("queueCount", limits.queueCount);
                limits.commandsPerFrame = values.value("commandsPerFrame", limits.commandsPerFrame);
            }
            debugRuntime_ = std::make_unique<render::RenderDebugRuntime>(limits);
            const auto started = debugRuntime_->start();
            if (!started) {
                spdlog::error("Debug control startup failed: {}", started.error().message);
                debugRuntime_.reset();
                return 1;
            }
            spdlog::info("Debug control started (session {})", debugRuntime_->core().session());
            if (environmentFlagEnabled("METALLIC_SHADER_TRACE")) {
                if (!std::getenv("METALLIC_FULL_ROAM_CONFIG") || !std::getenv("METALLIC_FULL_ROAM_OUTPUT")) {
                    throw std::runtime_error("P2 shader trace requires a bounded workload config and output");
                }
                shaderTrace_ = std::make_unique<render::WorkControlShaderTrace>(debugRuntime_->core(),std::getenv("METALLIC_FULL_ROAM_OUTPUT"));
            }
        } catch (const std::exception& error) {
            spdlog::error("Debug control configuration failed: {}", error.what());
            return 1;
        }
    }

    if (!initialize()) {
        shutdown();
        return 1;
    }

    if (std::getenv("METALLIC_CPU_JOB_BENCH_OUTPUT")) {
        const bool passed = runCPUJobBenchmark();
        shutdown();
        return passed ? 0 : 1;
    }
    if (std::getenv("METALLIC_FULL_ROAM_OUTPUT")) {
        const bool passed = runZorahFullRoamBenchmark();
        shutdown();
        return passed ? 0 : 1;
    }

    if (smokeTest) {
        if (!waitForPendingSceneLoad(30000)) {
            spdlog::error("Smoke test scene load did not complete: {}", sceneStatus_);
            shutdown();
            return 1;
        }
        if (gizmoSmokeTest) {
            const bool passed = runGizmoSmokeTest();
            shutdown();
            return passed ? 0 : 1;
        }
        if (render::RenderGraphNode* previewNode = activePreviewRenderGraphNode();
            previewNode != nullptr && previewNode->type == "ScenePathTracePass") {
            previewNode->properties["samples"] = 1;
            previewNode->properties["maxDepth"] = 1;
            previewNode->properties["accumulate"] = false;
            previewNode->properties["bsdf"] = "standard";
            (void)renderGraph_.setNodeRuntimeProperty(previewNode->id, "samples", 1);
            (void)renderGraph_.setNodeRuntimeProperty(previewNode->id, "maxDepth", 1);
            (void)renderGraph_.setNodeRuntimeProperty(previewNode->id, "accumulate", false);
        }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_NSIGHT_CAPTURE")) {
            const bool passed = runNsightCaptureSmokeTest();
            shutdown();
            return passed ? 0 : 1;
        }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_MATERIAL_INSPECTOR")) {
            const bool passed = runMaterialInspectorSmokeTest();
            shutdown();
            return passed ? 0 : 1;
        }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_MATERIAL_GRAPH")) {
            const bool passed = runMaterialGraphSmokeTest();
            shutdown();
            return passed ? 0 : 1;
        }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_SHELL_FUR_INSPECTOR")) {
            const bool passed = runShellFurInspectorSmokeTest();
            shutdown();
            return passed ? 0 : 1;
        }
        if (resourceInspectorSmokeOutput || environmentFlagEnabled("METALLIC_SMOKE_TEST_RESOURCE_INSPECTOR")) {
            const bool passed = runResourceInspectorSmokeTest(resourceInspectorSmokeOutput);
            shutdown();
            return passed ? 0 : 1;
        }
        if (terrainPlacementSmokeTest) {
            const bool passed = runTerrainPlacementSmokeTest();
            shutdown();
            return passed ? 0 : 1;
        }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_TERRAIN_ROAM")) {
            const bool passed = runTerrainRoamSmokeTest();
            shutdown();
            return passed ? 0 : 1;
        }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_LOOKDEV_PATHS") ||
            environmentFlagEnabled("METALLIC_SMOKE_TEST_HDRI_SWAP") ||
            environmentFlagEnabled("METALLIC_SMOKE_TEST_PAINTER_SWITCH") ||
            environmentFlagEnabled("METALLIC_SMOKE_TEST_STUDIO_SWITCH") ||
            environmentFlagEnabled("METALLIC_SMOKE_TEST_SCENE_SWITCH") ||
            environmentFlagEnabled("METALLIC_SMOKE_TEST_MINIZORAH_SWITCH") ||
            environmentFlagEnabled("METALLIC_SMOKE_TEST_ZORAH_FULL_SWITCH")) {
            const bool passed = runSceneSwitchSmokeTest();
            shutdown();
            return passed ? 0 : 1;
        }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_SLIDER")) {
            const bool passed = runSliderDebugSmokeTest();
            shutdown();
            return passed ? 0 : 1;
        }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_VBUFFER_PREVIEW")) {
            const bool passed = runVisibilityPreviewSmokeTest();
            shutdown();
            return passed ? 0 : 1;
        }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_DLSS_CAMERA")) {
            const bool passed = runDlssCameraSmokeTest();
            shutdown();
            return passed ? 0 : 1;
        }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_VIEWPORTS")) {
            const bool passed = runMultiViewportSmokeTest();
            shutdown();
            return passed ? 0 : 1;
        }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_EXIT")) {
            const bool passed = runExitSmokeTest();
            shutdown();
            return passed ? 0 : 1;
        }
        uint32_t smokeFrameCount = 1;
        if (const char* count = std::getenv("METALLIC_SMOKE_TEST_FRAMES")) {
            smokeFrameCount = static_cast<uint32_t>(std::clamp(std::strtoul(count, nullptr, 10), 1ul, 256ul));
        }
        for (uint32_t index = 0; index < smokeFrameCount; ++index) {
            if (environmentFlagEnabled("METALLIC_SMOKE_TEST_OUTPUT_PROFILES") && index % 4 == 0) {
                constexpr render::DisplayOutputMode profiles[] = {render::DisplayOutputMode::HDR_scRGB,
                    render::DisplayOutputMode::HDR10_PQ, render::DisplayOutputMode::SDR_sRGB};
                requestedOutput_ = profiles[(index / 4) % 3];
                swapchainOutOfDate_ = true;
            }
            METALLIC_TRACY_CPU_SCOPE("Editor Frame");
            auto profileFrame = profiler_.beginFrame();
            if (!waitForFrameSlotBeforeInput()) {
                shutdown();
                return 1;
            }
            render::vulkan::StreamlineFrameBeginProfile frameBegin;
            const render::vulkan::StreamlineFrameScope streamlineFrame(
                ImGui::GetPlatformIO().Viewports.Size <= 1, &frameBegin);
            if (frameBegin.sleepCalled) {
                profiler_.addIdleSample("Reflex Frame Pacing", frameBegin.sleepMs, frameBegin.sleepBegin);
            }
            const render::profiling::NsightProfileRange frameMarker(
                render::profiling::NsightDomain::Editor,
                "Frame",
                render::profiling::NsightCategory::Frame,
                index);
            {
                auto profileScope = profiler_.scope("Poll Events");
                pollEvents();
            }
            {
                auto profileScope = profiler_.scope("Render Frame");
                if (!renderFrame()) {
                    shutdown();
                    return 1;
                }
            }
        }
        if (const char* capture = std::getenv("METALLIC_SMOKE_TEST_CAPTURE"); capture && *capture) {
            if (!viewportPreviewValid_ || !exportSmokeMainViewport(capture)) {
                spdlog::error("Smoke test could not capture the viewport to {}", capture);
                shutdown();
                return 1;
            }
        }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_STREAMLINE_DEBUG")) {
            const auto status = render::vulkan::streamlineDebugStatus();
            const auto valid = [](const render::vulkan::StreamlineDLSSDebugStatus& feature) {
                if (!feature.attempts) { return true; }
                return feature.succeeded && feature.successes <= feature.attempts &&
                    feature.successes > 0 && feature.renderWidth > 0 && feature.outputWidth > 0 &&
                    feature.resourceCount > 0 && feature.ageSeconds >= 0.0 && feature.cpuMs >= 0.0;
            };
            const auto* panel = ImGui::FindWindowByName("Streamline Debug");
            const bool expectsSR = startupSampleId_ == "pathtracing-sample-dlss-sr" ||
                (startupSampleId_ == render::kDefaultEditorSampleId &&
                    render::vulkan::deviceCapabilities(*device_).streamlineDlssSr);
            const bool passed = panel != nullptr && panel->WasActive && valid(status.sr) && valid(status.rr) &&
                (!expectsSR || status.sr.successes > 0) &&
                (startupSampleId_ != "pathtracing-sample-dlss-rr" || status.rr.successes > 0);
            spdlog::info("[Smoke Streamline Debug] passed={}, initialized={}, SR={}/{}, RR={}/{}",
                passed, status.initialized, status.sr.successes, status.sr.attempts, status.rr.successes, status.rr.attempts);
            if (!passed) { shutdown(); return 1; }
        }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_REFLEX")) {
            const auto status = render::vulkan::streamlineReflexStatus();
            spdlog::info("[Smoke Reflex] available={}, report={}, frame={}, render={} ms, gpu={} ms",
                status.available, status.latencyReportAvailable, status.reportFrameId,
                status.renderLatencyMs, status.gpuRenderMs);
            if (!status.available || !status.latencyReportAvailable) {
                shutdown();
                return status.available ? 1 : 77;
            }
        }
        shutdown();
        return 0;
    }

    uint64_t nsightFrameIndex = 0;
    while (running_) {
        if (fullRoamRequested_) {
            fullRoamRequested_ = false;
            (void)runZorahFullRoamBenchmark();
        }
        METALLIC_TRACY_CPU_SCOPE("Editor Frame");
        const render::profiling::NsightProfileRange frameMarker(
            render::profiling::NsightDomain::Editor,
            "Frame",
            render::profiling::NsightCategory::Frame,
            nsightFrameIndex++);
        auto profileFrame = profiler_.beginFrame();
        if (!waitForFrameSlotBeforeInput()) {
            break;
        }
        render::vulkan::StreamlineFrameBeginProfile frameBegin;
        const render::vulkan::StreamlineFrameScope streamlineFrame(
            (SDL_GetWindowFlags(window_) & SDL_WINDOW_MINIMIZED) == 0 &&
            ImGui::GetPlatformIO().Viewports.Size <= 1, &frameBegin);
        if (frameBegin.sleepCalled) {
            profiler_.addIdleSample("Reflex Frame Pacing", frameBegin.sleepMs, frameBegin.sleepBegin);
        }
        {
            auto profileScope = profiler_.scope("Poll Events");
            pollEvents();
        }
        if (!running_) {
            break;
        }

        if (debugRuntime_) {
            debugRuntime_->poll();
            debugRuntime_->core().setEngineState({{"state", (SDL_GetWindowFlags(window_) & SDL_WINDOW_MINIMIZED) ? "Minimized" : "Running"},
                {"editorSubmittedFrame", submittedFrameIndex_}, {"historyFrame", historyFrameIndex_},
                {"resourceInspector", resourceInspector_.diagnostics()}});
        }
        if ((SDL_GetWindowFlags(window_) & SDL_WINDOW_MINIMIZED) != 0) {
            auto profileScope = profiler_.idleScope("Minimized Wait");
            SDL_Delay(10);
            if (!renderGraphEditorOpen_ && ImGui::GetPlatformIO().Viewports.Size <= 1) {
                continue;
            }
        }

        {
            auto profileScope = profiler_.scope("Render Frame");
            renderFrame();
        }
    }

    shutdown();
    return nsightGraphicsCapture_.state() == render::profiling::NsightGraphicsCaptureState::Error ? 1 : 0;
}

void EditorApplication::initializeNsightGraphicsCapture()
{
    if (!nsightGraphicsCaptureRequested_) {
        return;
    }
    render::profiling::NsightGraphicsCaptureConfig config;
    config.installationRoot =
        render::profiling::NsightGraphicsCapture::defaultInstallationRoot();
    config.outputDirectory =
        std::filesystem::path(PROJECT_SOURCE_DIR) / "Captures" / "NsightGraphics";
    if (const char* outputDirectory = std::getenv("METALLIC_NSIGHT_OUTPUT_DIRECTORY");
        outputDirectory && outputDirectory[0] != '\0') {
        config.outputDirectory = outputDirectory;
    }
    config.showHud = true;
    config.mode = nsightMode_;
    config.enableReplayCollection = nsightMode_ == render::profiling::NsightCaptureMode::GraphicsCapture;
    if (const char* metrics = std::getenv("METALLIC_NSIGHT_GPU_TRACE_METRICS")) {
        config.gpuTraceMetricsConfig = metrics;
    }

    if (nsightMode_ == render::profiling::NsightCaptureMode::GPUTrace) {
        if (config.gpuTraceMetricsConfig.empty()) {
            spdlog::info(
                "[Nsight GPU Trace] No custom metrics configuration supplied; selected default preset: "
                "single-pass performance overview (Top-Level Triage; Throughput Metrics on Turing).");
        } else {
            spdlog::info("[Nsight GPU Trace] Using custom metrics configuration: '{}'",
                config.gpuTraceMetricsConfig.string());
        }
        spdlog::info("[Nsight GPU Trace] Launch options and detailed usage:\n{}", NsightLaunchOptions::kUsage);
    }
    if (!render::profiling::NsightGraphicsCapture::compiledAvailable()) {
        spdlog::warn(
            "Nsight Graphics Capture was requested, but the SDK was not available when Metallic was built.");
        return;
    }

    std::string error;
    if (!nsightGraphicsCapture_.initializeBeforeGraphics(config, error)) {
        spdlog::warn("Nsight export initialization failed: {}", error);
        return;
    }

    spdlog::info(
        "Nsight {} initialized; exports will be written under '{}'",
        nsightMode_ == render::profiling::NsightCaptureMode::GPUTrace ? "GPU Trace" : "Graphics Capture",
        config.outputDirectory.string());
    if (nsightMode_ == render::profiling::NsightCaptureMode::GraphicsCapture) {
        spdlog::info("Nsight one-click collection: Profiler > Export View Capture + GPU Trace. "
            "Saves .ngfx-capture, then profiles its replay into a matching _Collected directory. "
            "Metrics are selected automatically; rendering pauses during replay profiling.");
    }
}

void EditorApplication::requestNsightGraphicsCapture()
{
    if (!nsightGraphicsCaptureRequested_ || !viewportPreviewValid_ || nsightGraphicsCapture_.replayTracePending()) {
        return;
    }

    std::string error;
    if (!nsightGraphicsCapture_.requestCapture(
            render::profiling::NsightGraphicsCaptureRequest{
                .framesBeforeStart = 0,
                .framesToCapture = 1,
            },
            error)) {
        spdlog::warn("Nsight export request failed: {}", error);
        return;
    }

    nsightGraphicsCaptureFramePhase_ =
        NsightGraphicsCaptureFramePhase::WaitingForStartPresent;
    spdlog::info("Nsight {} queued for the next full View frame.",
        nsightMode_ == render::profiling::NsightCaptureMode::GPUTrace ? "GPU Trace" : "Graphics Capture");
}

void EditorApplication::pollNsightGraphicsCapture()
{
    if (nsightGraphicsCapture_.replayTracePending()) {
        nsightGraphicsCapture_.pollReplayTrace();
        if (!nsightGraphicsCapture_.replayTracePending()) {
            if (nsightGraphicsCapture_.replayTraceError().empty()) {
                spdlog::info("Replay GPU Trace completed: {} (source capture: {})",
                    nsightGraphicsCapture_.replayTracePath().string(), nsightGraphicsCapture_.capturePath().string());
            } else {
                spdlog::warn("Replay GPU Trace failed; original capture retained: {}. {}",
                    nsightGraphicsCapture_.capturePath().string(), nsightGraphicsCapture_.replayTraceError());
            }
        }
        return;
    }
    const auto previousState = nsightGraphicsCapture_.state();
    const bool wasPending = nsightGraphicsCapture_.hasOutstandingCapture();
    if (!wasPending && nsightMode_ != render::profiling::NsightCaptureMode::GPUTrace) {
        return;
    }

    const render::profiling::NsightGraphicsCapturePollResult result =
        nsightGraphicsCapture_.poll();
    if (wasPending && result.state == render::profiling::NsightGraphicsCaptureState::CaptureCompleted) {
        nsightGraphicsCaptureFramePhase_ = NsightGraphicsCaptureFramePhase::Idle;
        spdlog::info("Nsight export completed: {}", result.capturePath.string());
        if (nsightMode_ == render::profiling::NsightCaptureMode::GraphicsCapture) {
            // Drain the live workload before the separate replay owns the GPU.
            (void)device_->waitIdle();
            std::string error;
            if (!nsightGraphicsCapture_.startReplayTrace(error)) {
                spdlog::warn("Replay GPU Trace could not start; original capture retained: {}. {}",
                    result.capturePath.string(), error);
            } else {
                spdlog::info("Collecting GPU Trace from capture replay; editor rendering paused.");
            }
        }
    } else if (result.state == render::profiling::NsightGraphicsCaptureState::Error && result.state != previousState) {
        nsightGraphicsCaptureFramePhase_ = NsightGraphicsCaptureFramePhase::Idle;
        spdlog::warn("Nsight Graphics Capture failed: {}", result.message);
    }
}

void EditorApplication::advanceNsightGraphicsCaptureAfterPresent()
{
    std::string error;
    if (!nsightGraphicsCapture_.afterPresent(*graphicsQueue_, error)) {
        nsightGraphicsCaptureFramePhase_ = NsightGraphicsCaptureFramePhase::Idle;
        spdlog::error("Nsight export failed: {}", error);
        return;
    }
    if (nsightMode_ == render::profiling::NsightCaptureMode::GPUTrace &&
        nsightGraphicsCapture_.hasOutstandingCapture()) {
        viewportPreviewNeedsRender_ = true;
    }
    if (nsightGraphicsCaptureFramePhase_ ==
        NsightGraphicsCaptureFramePhase::WaitingForStartPresent) {
        nsightGraphicsCaptureFramePhase_ =
            NsightGraphicsCaptureFramePhase::CapturingNextFrame;
        viewportPreviewNeedsRender_ = true;
    } else if (nsightGraphicsCaptureFramePhase_ ==
               NsightGraphicsCaptureFramePhase::CapturingNextFrame) {
        nsightGraphicsCaptureFramePhase_ = NsightGraphicsCaptureFramePhase::Idle;
    }
}

bool EditorApplication::initialize()
{
    StartupLogScope initializeScope("Editor initialization");

    if (const char* requested = std::getenv("METALLIC_OUTPUT_PROFILE")) {
        bool recognized = false;
        for (const auto profile : {render::DisplayOutputMode::SDR_sRGB,
                render::DisplayOutputMode::HDR_scRGB, render::DisplayOutputMode::HDR10_PQ}) {
            if (std::string_view(requested) == render::displayOutputName(profile)) {
                requestedOutput_ = profile;
                recognized = true;
            }
        }
        if (!recognized) {
            spdlog::error("Unknown METALLIC_OUTPUT_PROFILE: {}", requested);
            return false;
        }
    }

    // Every startup future is joined before initialize() exits on any path
    // (including early failure returns), so no worker ever outlives this scope.
    std::future<void> streamlinePreInit;
    std::future<void> nvmlInit;
    std::future<std::shared_ptr<render::SamplePipelineCache::Prefetch>> sourceAndSamplePrefetch;
    std::future<std::unique_ptr<render::SamplePipelineCache>> samplePsoWarmup;
    struct StartupFuturesGuard {
        std::future<void>& streamline;
        std::future<void>& nvml;
        std::future<std::shared_ptr<render::SamplePipelineCache::Prefetch>>& prefetch;
        std::future<std::unique_ptr<render::SamplePipelineCache>>& psoWarmup;
        ~StartupFuturesGuard()
        {
            if (psoWarmup.valid()) { try { (void)psoWarmup.get(); } catch (...) {} }
            if (prefetch.valid()) { try { (void)prefetch.get(); } catch (...) {} }
            if (nvml.valid()) { try { nvml.get(); } catch (...) {} }
            if (streamline.valid()) { try { streamline.get(); } catch (...) {} }
        }
    } startupFuturesGuard{streamlinePreInit, nvmlInit, sourceAndSamplePrefetch, samplePsoWarmup};

    // Start Streamline pre-device initialization immediately (before SDL_Init
    // and window creation) so slInit overlaps with SDL initialization.
    if (!waitForGraphicsDebugger_ && render::vulkan::streamlineSdkAvailable()) {
        bool startupSampleRequiresStreamline = false;
        if (!startupSampleId_.empty()) {
            (void)render::queryBuiltInRenderSampleStreamlineRequirement(
                startupSampleId_,
                startupSampleRequiresStreamline);
        }
        const bool enableStreamline = !smokeTest_ || startupSampleRequiresStreamline ||
            environmentFlagEnabled("METALLIC_SMOKE_TEST_REFLEX");
        if (enableStreamline) {
            try {
                streamlinePreInit = std::async(std::launch::async, [] {
                    StartupLogScope scope("Streamline pre-device initialization (overlapped)");
                    std::string streamlineLog;
                    const auto res = render::vulkan::initializeStreamlinePreDevice(streamlineLog);
                    if (!res) {
                        spdlog::warn("[Startup] Overlapped Streamline pre-init skipped: {}",
                            streamlineLog.empty() ? render::resultToString(res) : streamlineLog);
                    }
                });
            } catch (const std::exception& error) {
                spdlog::warn("[Startup] Cannot start overlapped Streamline pre-init: {}", error.what());
            }
        }
    }

    // Prepare the Slang source epoch, then speculatively prefetch the startup
    // sample's shader warmup and recipe JSON files during RHI createDevice.
    const std::string prefetchSampleId = prewarmSamplePipelines_ ? startupSampleId_ : std::string{};
    try {
        sourceAndSamplePrefetch = std::async(std::launch::async, [prefetchSampleId]() -> std::shared_ptr<render::SamplePipelineCache::Prefetch> {
            {
                StartupLogScope scope("Shader cache source preparation");
                const std::array<std::filesystem::path, 1> searchPaths{PROJECT_SOURCE_DIR "/Shaders"};
                std::string log;
                const auto prepared = render::prepareSlangSourceEpoch(searchPaths, log);
                if (!prepared) {
                    spdlog::warn("[Startup] Shader source preparation unavailable; runtime requests will acquire sources: {}", log);
                } else {
                    spdlog::info(
                        "[Startup] Shader source prepared totalMs={:.3f} producerAcquireMs={:.3f} epochAcquireMs={:.3f} epochCaptureMs={:.3f} epochReused={}",
                        double(prepared->totalTimeNanoseconds) / 1e6, double(prepared->producerAcquireTimeNanoseconds) / 1e6,
                        double(prepared->sourceEpochAcquireTimeNanoseconds) / 1e6, double(prepared->sourceEpochCaptureTimeNanoseconds) / 1e6,
                        prepared->sourceEpochReused);
                }
            }
            if (!prefetchSampleId.empty()) {
                StartupLogScope scope("Sample PSO CPU prefetch");
                return render::SamplePipelineCache::prefetch(prefetchSampleId);
            }
            return {};
        });
    } catch (const std::exception& error) {
        spdlog::warn("[Startup] Cannot start shader source preparation: {}", error.what());
    }

    // Preload the startup sample descriptor and kick off async scene loading
    // (including parallel PNG decode + mip generation) before RHI createDevice.
    std::optional<render::RenderSampleLoadResult> preloadedStartupSample;
    bool preloadedSceneScheduled = false;
    if (!startupSampleId_.empty() && (!gpuDrivenScenesOnly_ || render::isGPUDrivenSceneSample(startupSampleId_))) {
        render::RenderSampleLoadResult candidate;
        if (prepareBuiltInSample(startupSampleId_.c_str(), candidate)) {
            if (candidate.desc.loadSceneInEditor && !candidate.desc.scenePath.empty()) {
                const std::filesystem::path scenePath = resolveSceneAssetPath(candidate.desc.scenePath.c_str());
                if (!scenePath.empty()) {
                    ++sceneLoadGeneration_;
                    pendingSceneLoadPath_ = scenePath;
                    auto options = editor::streamSceneLoadOptions(candidate.graph, scenePath, PROJECT_SOURCE_DIR);
                    options.predecodeStreamImages = true;
                    pendingSceneStreamAssetPath_ = options.streamAssetPath;
                    pendingSceneLoad_ = sceneLoader_.request(scenePath, options);
                    if (pendingSceneLoad_.valid()) {
                        preloadedSceneScheduled = true;
                        sceneStatus_ = "Loading scene: " + scenePath.string();
                        spdlog::info(
                            "[Startup] Scheduled overlapped editor scene load generation={} path='{}'",
                            sceneLoadGeneration_,
                            scenePath.string());
                    }
                }
            }
            preloadedStartupSample = std::move(candidate);
        }
    }

    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD)) {
        spdlog::error("SDL_Init failed: {}", SDL_GetError());
        return false;
    }

    // NVML only needs SDL_LoadObject (available once SDL_Init succeeds); run it
    // concurrently while RHI createDevice runs.
    try {
        nvmlInit = std::async(std::launch::async, [this] {
            StartupLogScope scope("NVML monitor initialization");
            nvmlMonitor_.initialize();
        });
    } catch (const std::exception& error) {
        spdlog::warn("[Startup] Cannot start async NVML monitor initialization: {}", error.what());
    }

#ifdef SDL_HINT_IME_SHOW_UI
    SDL_SetHint(SDL_HINT_IME_SHOW_UI, "1");
#endif

    mainScale_ = getMainDisplayScale();
    const SDL_WindowFlags windowFlags =
        SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIDDEN | SDL_WINDOW_HIGH_PIXEL_DENSITY;

    window_ = SDL_CreateWindow(
        "Metallic Engine Editor",
        static_cast<int>(kBaseWindowWidth * mainScale_),
        static_cast<int>(kBaseWindowHeight * mainScale_),
        windowFlags);
    if (window_ == nullptr) {
        spdlog::error("SDL_CreateWindow failed: {}", SDL_GetError());
        return false;
    }

    SDL_SetWindowPosition(window_, SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED);
    const bool hiddenSmokeTest = gizmoSmokeInput_ ||
        (smokeTest_ && environmentFlagEnabled("METALLIC_SMOKE_TEST_HIDDEN"));
    if (!hiddenSmokeTest &&
        !environmentFlagEnabled("METALLIC_FULL_ROAM_HIDDEN") &&
        !std::getenv("METALLIC_CPU_JOB_BENCH_OUTPUT")) { SDL_ShowWindow(window_); }

    if (waitForGraphicsDebugger_) {
        SDL_ShowSimpleMessageBox(
            SDL_MESSAGEBOX_INFORMATION,
            "Metallic Graphics Debugger",
            "Attach RenderDoc or Nsight Graphics now, then press OK to create the Vulkan device and swapchain.",
            window_);
    }

    std::shared_ptr<render::SamplePipelineCache::Prefetch> prefetchedSampleCache;
    auto startSamplePsoWarmup = [&] {
        if (sourceAndSamplePrefetch.valid()) {
            StartupLogScope scope("Wait for shader cache source preparation");
            try {
                prefetchedSampleCache = sourceAndSamplePrefetch.get();
            } catch (const std::exception& error) {
                spdlog::warn("[Startup] Shader source preparation failed: {}", error.what());
            }
        }
        if (prewarmSamplePipelines_ && preloadedStartupSample && !preloadedStartupSample->desc.id.empty()) {
            try {
                samplePsoWarmup = std::async(std::launch::async,
                    [device = device_.get(),
                     id = preloadedStartupSample->desc.id,
                     graph = preloadedStartupSample->graph,
                     scenePath = preloadedStartupSample->desc.scenePath,
                     prefetched = prefetchedSampleCache]() {
                        return render::SamplePipelineCache::open(*device, id, graph, scenePath, prefetched);
                    });
            } catch (const std::exception& error) {
                spdlog::warn("[Startup] Cannot start overlapped Sample PSO warmup: {}", error.what());
            }
        }
    };

    if (!initializeRhi(startSamplePsoWarmup)) {
        return false;
    }

    if (streamlinePreInit.valid()) {
        try { streamlinePreInit.get(); } catch (...) {}
    }

    {
        StartupLogScope scope("ImGui context and style setup");
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();
        imguiContextCreated_ = true;

        ImGuiIO& io = ImGui::GetIO();
        io.IniFilename = nullptr;
        imguiProfileEditable_ = !smokeTest_ &&
            !std::getenv("METALLIC_FULL_ROAM_OUTPUT") && !std::getenv("METALLIC_CPU_JOB_BENCH_OUTPUT");

        io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard;
        io.ConfigFlags |= ImGuiConfigFlags_NavEnableGamepad;
        io.ConfigFlags |= ImGuiConfigFlags_DockingEnable;
        if (!hiddenSmokeTest &&
            !environmentFlagEnabled("METALLIC_FULL_ROAM_HIDDEN") &&
            !std::getenv("METALLIC_CPU_JOB_BENCH_OUTPUT")) {
            io.ConfigFlags |= ImGuiConfigFlags_ViewportsEnable;
        }
        io.ConfigDpiScaleFonts = true;
        io.ConfigDpiScaleViewports = true;
        if (!smokeTest_) {
            loadImGuiLayout();
        }

        applyNvproImGuiStyle();
        ImGuiStyle& style = ImGui::GetStyle();
        style.ScaleAllSizes(mainScale_);
        style.FontScaleDpi = mainScale_;
        style.WindowRounding = 0.0f;
        style.Colors[ImGuiCol_WindowBg].w = 1.0f;

        ImNodes::CreateContext();
        imnodesContextCreated_ = true;
        applyNvproImNodesStyle();
    }

    if (sourceAndSamplePrefetch.valid()) {
        StartupLogScope scope("Wait for shader cache source preparation");
        try {
            prefetchedSampleCache = sourceAndSamplePrefetch.get();
        } catch (const std::exception& error) {
            spdlog::warn("[Startup] Shader source preparation failed: {}", error.what());
        }
    }
    if (!initializeImGuiBackends()) {
        return false;
    }

    if (nvmlInit.valid()) {
        StartupLogScope scope("Wait for NVML monitor initialization");
        try { nvmlInit.get(); } catch (...) {}
    } else {
        StartupLogScope scope("NVML monitor initialization");
        nvmlMonitor_.initialize();
    }

    {
        StartupLogScope scope("Startup render graph and scene setup");
        renderWorld_.setScene(&scene_);
        graphExecutor_ = std::make_unique<render::RenderGraphExecutor>(subsystemHost_, renderWorld_);
        graphExecutor_->bindRenderView(&viewportView_);
        graphExecutor_->setDebugObserver(debugRuntime_.get());
        graphExecutor_->bindRuntimeScene(&scene_);
        const bool sampleCacheAsyncActive = samplePsoWarmup.valid();
        if (preloadedStartupSample) {
            applyBuiltInSample(std::move(*preloadedStartupSample), preloadedSceneScheduled, sampleCacheAsyncActive);
            if (preloadedSceneScheduled) {
                // Overlap SceneResources GPU staging/upload with the tail of
                // SamplePipelineCache PSO creation instead of serializing them.
                pollSceneLoad();
                if (sampleCacheAsyncActive) {
                    const auto uploadOverlapBegin = std::chrono::steady_clock::now();
                    while (pendingSceneResourcePreparation_ &&
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - uploadOverlapBegin).count() < 500.0) {
                        pollSceneLoad();
                    }
                }
            }
        }
        if (samplePsoWarmup.valid()) {
            StartupLogScope waitScope("Wait for overlapped Sample PSO warmup");
            try {
                samplePipelineCache_ = samplePsoWarmup.get();
            } catch (const std::exception& error) {
                spdlog::warn("[Startup] Overlapped Sample PSO warmup failed: {}", error.what());
            }
        }
        if (!preloadedStartupSample) {
            if (!startupSampleId_.empty()) {
                loadBuiltInSample(startupSampleId_.c_str());
            } else {
                constexpr auto localStartupGraph = ".metallic-local/startup.metallic_graph.json";
                std::error_code error;
                if (startupScenePath_.empty() && std::filesystem::is_regular_file(resolveGraphAssetPath(localStartupGraph), error)) {
                    copyToBuffer(localStartupGraph, graphFilePath_, sizeof(graphFilePath_));
                    loadRenderGraph();
                }
                if (renderGraph_.nodes().empty()) {
                    resetDefaultRenderGraph();
                }
            }
        }
    }

    return true;
}

bool EditorApplication::initializeRhi(const std::function<void()>& onDeviceCreated)
{
    StartupLogScope initializeScope("RHI initialization");

    bool startupSampleRequiresStreamline = false;
    if (!startupSampleId_.empty()) {
        (void)render::queryBuiltInRenderSampleStreamlineRequirement(
            startupSampleId_,
            startupSampleRequiresStreamline);
    }
    // Streamline has to hook Vulkan before the device is created. Interactive
    // editor sessions can switch to any built-in sample at runtime, including
    // DLSS-RR, while smoke tests for SR or RR also need the integration.
    // The bundled Streamline interposer rejects layer-owned instance extensions.
    // P2 is a separate diagnostic process; its VBuffer inputs/outputs are requalified.
    const bool enableStreamline = !smokeTest_ || startupSampleRequiresStreamline ||
        environmentFlagEnabled("METALLIC_SMOKE_TEST_REFLEX");
    spdlog::info(
        "[Startup] Streamline device integration {} for editor session "
        "(startup sample '{}', sample requires Streamline={})",
        enableStreamline ? "enabled" : "disabled",
        startupSampleId_.empty() ? "<generic-editor>" : startupSampleId_,
        startupSampleRequiresStreamline);

    render::Result<> result;
    {
        StartupLogScope scope("RHI createDevice");
        result = render::createDevice(render::DeviceDesc{
                .applicationName = "Metallic Engine Editor",
                .enableValidation = debugRuntime_ && environmentFlagEnabled("METALLIC_DEBUG_VALIDATION"),
                .enableSynchronizationValidation = !cpuJobBenchmarkConfig_.is_null() &&
                    cpuJobBenchmarkConfig_.value("synchronizationValidation", false),
                .enableBindlessDescriptorHeap = true,
                .enableShaderObject = true,
                .enableMeshShader = true,
                .enableTaskShader = true,
                .enableTaskShaderSubgroupBallot = true,
                .enableGeometryShader = true,
                .enableSubgroupSizeControl = true,
                .enableComputeFullSubgroups = true,
                .preferredTaskSubgroupSize = 32,
                .enableRayTracingAccelerationStructure = true,
                .enableRayQuery = true,
                .enableRayTracingPipeline = true,
                .enableRayTracingInvocationReorder = true,
                .enableClusterAccelerationStructure = true,
                .enablePartitionedAccelerationStructure = true,
                .validationSink = debugRuntime_ ? debugRuntime_->validationSink() : render::ValidationSink{},
                .enableAsyncCompute = true,
                .memoryBudget = {.enabled = gpuDrivenScenesOnly_},
                .enableStreamline = enableStreamline,
                .enableAftermath = !smokeTest_ || environmentFlagEnabled("METALLIC_SMOKE_TEST_MINIZORAH_SWITCH"),
                .backendExtensions = metallic::render::vulkan::VulkanDeviceExtensions{
                    .shaderPrintf = shaderTrace_ ? &shaderTrace_->capture() : nullptr,
                },
            }).transform([&](auto rhiValue) { device_ = std::move(rhiValue); });
    }
    if (!result || device_ == nullptr) {
        spdlog::error("createDevice failed with Result {}", render::resultToString(result));
        return false;
    }

    graphicsQueue_ = device_->getQueue(render::QueueType::Graphics);
    if (graphicsQueue_ == nullptr) {
        spdlog::error("RHI graphics queue is not available");
        return false;
    }

    if (onDeviceCreated) {
        onDeviceCreated();
    }

    if (nsightGraphicsCaptureRequested_ && nsightMode_ == render::profiling::NsightCaptureMode::GPUTrace) {
        StartupLogScope scope("Nsight GPU Trace startup handshake");
        std::string error;
        if (!nsightGraphicsCapture_.prepareBeforeSubmission(*graphicsQueue_, error)) {
            spdlog::error("Nsight startup failed: {}", error);
            return false;
        }
    }

    {
        StartupLogScope scope("HistoryResourceManager initialization");
        result = historyResources_.initialize(*device_);
        if (!result) {
            spdlog::error("HistoryResourceManager initialize failed with Result {}", render::resultToString(result));
            return false;
        }
    }

    {
        StartupLogScope scope("Frame synchronization resource creation");
        std::string subsystemLog;
        result = subsystemHost_.initialize(*device_, kFrameSlotCount, subsystemLog);
        if (!result) {
            spdlog::error("Render subsystem frame slot initialization failed: {}", subsystemLog);
            return false;
        }
        result = frameSubmissions_.initialize(*device_, *graphicsQueue_);
        if (!result) {
            spdlog::error("frame submission tracker initialization failed with Result {}", render::resultToString(result));
            return false;
        }
        for (FrameSlot& frame : frameSlots_) {
            result = device_->createCommandPool(*graphicsQueue_).transform([&](auto rhiValue) { frame.commandPool = std::move(rhiValue); });
            if (result) {
                result = frame.commandPool->createCommandBuffer().transform([&](auto rhiValue) { frame.commandBuffer = std::move(rhiValue); });
            }
            if (result) {
                result = device_->createSwapchainSemaphore().transform([&](auto rhiValue) { frame.imageAvailable = std::move(rhiValue); });
            }
            if (!result) {
                spdlog::error("Frame slot {} initialization failed: {}",
                    frame.context.slotIndex(), render::resultToString(result));
                return false;
            }
        }
    }

    int width = 0;
    int height = 0;
    if (!SDL_GetWindowSizeInPixels(window_, &width, &height)) {
        spdlog::error("SDL_GetWindowSizeInPixels failed: {}", SDL_GetError());
        return false;
    }
    {
        StartupLogScope scope("Initial swapchain creation");
        if (!createOrResizeSwapchain(
                static_cast<uint32_t>(std::max(width, 1)),
                static_cast<uint32_t>(std::max(height, 1)))) {
            return false;
        }
    }

    return true;
}

bool EditorApplication::createOrResizeSwapchain(uint32_t width, uint32_t height)
{
    StartupLogScope scope(
        "Swapchain create/resize " + std::to_string(width) + "x" + std::to_string(height));

    if (device_ == nullptr || width == 0 || height == 0) {
        return false;
    }

    if (swapchain_ != nullptr && swapchainWidth_ == width && swapchainHeight_ == height && !swapchainOutOfDate_) {
        return true;
    }

    (void)device_->waitIdle();
    const auto previousOutput = displayOutput_;
    const SDL_PropertiesID windowProperties = SDL_GetWindowProperties(window_);
    displayHdrEnabled_ = SDL_GetBooleanProperty(windowProperties, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN, false);
    if (followSystemPaperWhite_) {
        const float white = SDL_GetFloatProperty(windowProperties, SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 1.0f) * 80.0f;
        displayOutput_.paperWhiteNits = std::isfinite(white) ? std::clamp(white, 80.0f, 10000.0f) : 203.0f;
        displayOutput_.peakNits = std::max(displayOutput_.peakNits, displayOutput_.paperWhiteNits);
    }
    destroySwapchainResources();

    render::Result<> result = device_->createSwapchain(render::SwapchainDesc{
            .window = render::WindowHandle{
                .system = render::WindowSystem::SDL3,
                .nativeWindow = window_,
            },
            .width = width,
            .height = height,
            .imageCount = kSwapchainImageCount,
            .framesInFlight = kFrameSlotCount,
            .format = render::Format::BGRA8sRGB,
            .vsync = !((std::getenv("METALLIC_FULL_ROAM_OUTPUT") != nullptr ||
                    std::getenv("METALLIC_CPU_JOB_BENCH_OUTPUT") != nullptr) &&
                std::getenv("METALLIC_FULL_ROAM_NO_VSYNC") != nullptr &&
                std::string_view(std::getenv("METALLIC_FULL_ROAM_NO_VSYNC")) == "1"),
            .outputMode = displayHdrEnabled_ ? requestedOutput_ : render::DisplayOutputMode::SDR_sRGB,
            .peakNits = displayOutput_.peakNits,
        }).transform([&](auto rhiValue) { swapchain_ = std::move(rhiValue); });
    if (!result || swapchain_ == nullptr) {
        spdlog::error("createSwapchain failed with Result {}", render::resultToString(result));
        return false;
    }

    swapchainImageViews_.reserve(swapchain_->imageCount());
    renderFinishedSemaphores_.reserve(swapchain_->imageCount());
    swapchainImageStates_.assign(swapchain_->imageCount(), render::ResourceState::Undefined);
    for (uint32_t imageIndex = 0; imageIndex < swapchain_->imageCount(); ++imageIndex) {
        render::Texture* texture = swapchain_->texture(imageIndex);
        if (texture == nullptr) {
            spdlog::error("swapchain texture is missing at image {}", imageIndex);
            return false;
        }

        std::unique_ptr<render::TextureView> view;
        result = device_->createTextureView(*texture,
            render::TextureViewDesc{
                .format = swapchain_->format(),
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            }).transform([&](auto rhiValue) { view = std::move(rhiValue); });
        if (!result || view == nullptr) {
            spdlog::error("createTextureView(swapchain) failed with Result {}", render::resultToString(result));
            return false;
        }
        swapchainImageViews_.push_back(std::move(view));

        std::unique_ptr<render::SwapchainSemaphore> renderFinished;
        result = device_->createSwapchainSemaphore().transform([&](auto rhiValue) { renderFinished = std::move(rhiValue); });
        if (!result || renderFinished == nullptr) {
            spdlog::error(
                "createSwapchainSemaphore(renderFinished) failed with Result {}",
                render::resultToString(result));
            return false;
        }
        renderFinishedSemaphores_.push_back(std::move(renderFinished));
    }

    swapchainWidth_ = swapchain_->width();
    swapchainHeight_ = swapchain_->height();
    swapchainOutOfDate_ = false;
    displayOutput_.mode = swapchain_->outputMode();
    if (displayOutput_.mode == render::DisplayOutputMode::HDR10_PQ) {
        displayCompositions_.resize(swapchain_->imageCount());
        for (auto& composition : displayCompositions_) {
            result = device_->createTexture({.type = render::TextureType::Texture2D,
                .usage = render::TextureUsageBits::ColorAttachment | render::TextureUsageBits::Sampled,
                .format = render::Format::RGBA16Sfloat, .width = swapchainWidth_, .height = swapchainHeight_})
                .transform([&](auto value) { composition.texture = std::move(value); });
            if (!result) { return false; }
            result = device_->createTextureView(*composition.texture, {})
                .transform([&](auto value) { composition.view = std::move(value); });
            if (!result) { return false; }
        }
    }
    if (displayOutput_ != previousOutput) { renderGraph_.markDirty(); }

    if (imguiRendererInitialized_ && !imguiBackend_.configure(*swapchain_, displayOutput_.paperWhiteNits)) {
        return false;
    }
    return true;
}

void EditorApplication::destroySwapchainResources()
{
    displayCompositions_.clear();
    swapchainImageViews_.clear();
    swapchainImageStates_.clear();
    renderFinishedSemaphores_.clear();
    swapchain_.reset();
    swapchainWidth_ = 0;
    swapchainHeight_ = 0;
}

bool EditorApplication::initializeImGuiBackends()
{
    StartupLogScope scope("ImGui SDL/Vulkan backend initialization");

    imguiPlatformInitialized_ = ImGui_ImplSDL3_InitForVulkan(window_);
    if (!imguiPlatformInitialized_) {
        spdlog::error("ImGui SDL3 Vulkan platform backend initialization failed");
        return false;
    }

    imguiRendererInitialized_ = bool(imguiBackend_.init(*device_, *graphicsQueue_, *swapchain_,
        render::imGuiDisplayShaders(), displayOutput_.paperWhiteNits));
    return imguiRendererInitialized_;
}

void EditorApplication::shutdown()
{
    nsightGraphicsCapture_.prepareForGraphicsShutdown();
    const auto stage = [](const char* name) {
        if (std::getenv("METALLIC_FULL_ROAM_OUTPUT")) { spdlog::info("[Benchmark shutdown] {}", name); }
    };
    stage("cancel scene load");
    if (debugRuntime_) { debugRuntime_->stop(); }
    cancelSceneLoad();
    waitForPendingShaderHotReload();
    if (device_ != nullptr) {
        stage("device wait idle");
        (void)device_->waitIdle();
    }
    samplePipelineCache_.reset();
    for (FrameSlot& frame : frameSlots_) {
        if (frame.commandPool != nullptr) {
            (void)frame.commandPool->reset();
        }
        (void)frame.context.reset();
    }
    (void)frameSubmissions_.reset();
    if (debugRuntime_) { debugRuntime_->drain(); }
    resourceInspector_.shutdown(imguiBackend_);

    destroyViewportTexture();
    historyResources_.reset();
    nvmlMonitor_.shutdown();
    imguiBackend_.shutdown();

    imguiRendererInitialized_ = false;

    if (imguiPlatformInitialized_) {
        ImGui_ImplSDL3_Shutdown();
        imguiPlatformInitialized_ = false;
    }

    if (imnodesContextCreated_) {
        materialGraphEditor_.shutdown();
        ImNodes::DestroyContext();
        imnodesContextCreated_ = false;
    }

    if (imguiContextCreated_) {
        ImGui::DestroyContext();
        imguiContextCreated_ = false;
    }

    stage("graph executor");
    graphExecutor_.reset();
    stage("streamer subsystems");
    subsystemHost_.shutdown();

    for (FrameSlot& frame : frameSlots_) {
        frame.commandBuffer.reset();
        frame.commandPool.reset();
        frame.imageAvailable.reset();
    }
    destroySwapchainResources();
    graphicsQueue_ = nullptr;
    stage("device destroy");
    if (shaderTrace_) { shaderTrace_->releaseGpu(); }
    device_.reset();
    if (shaderTrace_) { shaderTrace_->finishAfterDevice(); shaderTrace_.reset(); }
    debugRuntime_.reset();

    if (window_ != nullptr) {
        SDL_DestroyWindow(window_);
        window_ = nullptr;
    }

    stage("SDL quit");
    SDL_Quit();
    stage("complete");
}

void EditorApplication::pollEvents()
{
    SDL_Event event;
    while (SDL_PollEvent(&event)) {
        ImGui_ImplSDL3_ProcessEvent(&event);

        if ((event.type == SDL_EVENT_WINDOW_HDR_STATE_CHANGED || event.type == SDL_EVENT_WINDOW_DISPLAY_CHANGED) &&
            event.window.windowID == SDL_GetWindowID(window_)) {
            swapchainOutOfDate_ = true;
        }

        if (event.type == SDL_EVENT_QUIT) {
            requestPendingSceneAction(PendingSceneAction::Exit);
        }

        if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED &&
            event.window.windowID == SDL_GetWindowID(window_)) {
            requestPendingSceneAction(PendingSceneAction::Exit);
        }

        if (event.type == SDL_EVENT_DROP_FILE && event.drop.data != nullptr) {
            const std::filesystem::path droppedPath(event.drop.data);
            if (isSceneFilePath(droppedPath)) {
                loadDroppedScene(droppedPath);
            } else if (isRenderGraphFilePath(droppedPath)) {
                loadDroppedRenderGraph(droppedPath);
            } else if (isEnvironmentFilePath(droppedPath)) {
                setEnvironmentPath(droppedPath);
            } else {
                sceneStatus_ = "Ignored dropped file: " + droppedPath.string();
            }
            SDL_free(const_cast<char*>(event.drop.data));
        }
    }
}

void EditorApplication::waitForPendingShaderHotReload()
{
    if (pendingShaderHotReload_.valid()) {
        pendingShaderHotReload_.wait();
        (void)pendingShaderHotReload_.get();
        pendingShaderHotReloadFiles_.clear();
    }
}

void EditorApplication::pollShaderHotReload()
{
    if (pendingShaderHotReload_.valid()) {
        if (pendingShaderHotReload_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
            return;
        }
        AsyncShaderHotReloadOutcome outcome = pendingShaderHotReload_.get();
        pendingShaderHotReloadFiles_.clear();
        if (!outcome.artifacts) {
            renderGraphStatus_ = "Shader hot reload failed; kept the previous pipelines: " + outcome.log;
            spdlog::error(
                "[ShaderHotReload] Background precompile failed for {} with Result {}: {}",
                outcome.changedFileList,
                render::resultToString(outcome.artifacts),
                outcome.log);
            return;
        }
        if (graphExecutor_ == nullptr || !graphExecutor_->compiled()) {
            renderGraphStatus_ = "Shader source changed; the next RenderGraph compile will use "
                "the new source: " + outcome.changedFileList;
            viewportPreviewNeedsRender_ = true;
            return;
        }
        const auto swapStart = std::chrono::steady_clock::now();
        const double precompileMs = outcome.artifacts->precompileMilliseconds;
        const size_t recompiledShaders = outcome.artifacts->recompiledShaderCount;
        const size_t precompiledPipelines = outcome.artifacts->precompiledPipelineCount;
        std::string reloadLog;
        const render::Result<> result = graphExecutor_->applyShaderHotReload(
            std::move(*outcome.artifacts), reloadLog);
        const double swapMs = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - swapStart).count();
        if (!result) {
            renderGraphStatus_ = "Shader hot reload failed; kept the previous pipelines: " + reloadLog;
            spdlog::error(
                "[ShaderHotReload] Reload apply failed with Result {}: {}",
                render::resultToString(result),
                reloadLog);
            return;
        }
        render::acknowledgeSlangShaderChanges();
        historyResources_.invalidateAll();
        historyFrameIndex_ = 0;
        viewportPreviewNeedsRender_ = true;
        renderGraphStatus_ = "Shader hot reload succeeded for " + outcome.changedFileList +
            " (bg=" + std::to_string(static_cast<int>(precompileMs)) + " ms, swap=" +
            std::to_string(static_cast<int>(swapMs)) + " ms, shaders=" +
            std::to_string(recompiledShaders) + ", psos=" + std::to_string(precompiledPipelines) + ")";
        if (!reloadLog.empty()) {
            renderGraphStatus_ += "\n" + reloadLog;
        }
        spdlog::info("[ShaderHotReload] {}", renderGraphStatus_);
        return;
    }

    const std::vector<std::string> changedFiles = render::pollSlangShaderChanges();
    if (changedFiles.empty()) {
        return;
    }

    std::string changedFileList;
    for (const std::string& path : changedFiles) {
        if (!changedFileList.empty()) {
            changedFileList += ", ";
        }
        const std::filesystem::path filePath(path);
        changedFileList += filePath.filename().empty()
            ? filePath.generic_string()
            : filePath.filename().string();
    }
    spdlog::info(
        "[ShaderHotReload] Detected {} changed shader source file(s): {}",
        changedFiles.size(),
        changedFileList);

    if (graphExecutor_ == nullptr || !graphExecutor_->compiled() || device_ == nullptr) {
        renderGraphStatus_ = "Shader source changed; the next RenderGraph compile will use "
            "the new source: " + changedFileList;
        viewportPreviewNeedsRender_ = true;
        return;
    }

    render::ShaderHotReloadPlan plan = graphExecutor_->planShaderHotReload(changedFiles);
    if (plan.affectedPassCount == 0 && plan.affectedSubsystemCount == 0) {
        render::acknowledgeSlangShaderChanges();
        spdlog::info(
            "[ShaderHotReload] Ignored {} changed shader file(s) not referenced by any active pass or subsystem: {}",
            changedFiles.size(),
            changedFileList);
        return;
    }

    pendingShaderHotReloadFiles_ = changedFileList;
    renderGraphStatus_ = "Hot-reloading " + changedFileList + " in background (" +
        std::to_string(plan.affectedPassCount) + " pass(es), " +
        std::to_string(plan.affectedRequests.size()) + " shader(s), " +
        std::to_string(plan.affectedPipelines.size()) + " PSO(s))...";
    spdlog::info("[ShaderHotReload] {}", renderGraphStatus_);

    render::Device* device = device_.get();
    pendingShaderHotReload_ = std::async(
        std::launch::async,
        [device, plan = std::move(plan), changedFileList = std::move(changedFileList)]() mutable {
            AsyncShaderHotReloadOutcome outcome;
            outcome.changedFileList = std::move(changedFileList);
            outcome.artifacts = render::RenderGraphExecutor::precompileShaderHotReload(
                *device, plan, outcome.log);
            return outcome;
        });
}

bool EditorApplication::waitForFrameSlotBeforeInput()
{
    // Monitor the host even before the first export. Waiting on a frame fence
    // first could hide a host failure behind a blocked intercepted submission.
    pollNsightGraphicsCapture();
    if (nsightGraphicsCaptureRequested_ &&
        nsightGraphicsCapture_.state() == render::profiling::NsightGraphicsCaptureState::Error) {
        running_ = false;
        return false;
    }
    // Resolve frame-slot backpressure before Reflex sleep and input sampling.
    // renderFrame still begins the context, including for direct smoke-test callers.
    const auto& frame = frameSlots_[submittedFrameIndex_ % kFrameSlotCount];
    const auto result = [&] {
        auto profileScope = profiler_.idleScope("Wait Frame Slot Before Input");
        return frame.context.wait();
    }();
    if (!result) {
        spdlog::error("Frame slot wait failed: {}", render::resultToString(result));
        running_ = false;
        return false;
    }
    // Previous completed feedback only; no current camera, command recording or
    // GPU wait. Keep this scope separate from both frame-slot wait and Sleep.
    bool frozen = false;
    for (const auto& node : renderGraph_.nodes()) {
        frozen |= node.runtimeProperties.value("benchmarkFreezeStreaming",
            node.properties.value("benchmarkFreezeStreaming", false));
    }
    static const bool maintenanceBeforePacing = [] {
        const auto* setting = std::getenv("METALLIC_STREAM_MAINTENANCE_BEFORE_PACING");
        return !setting || std::string_view(setting) != "0";
    }();
    if (maintenanceBeforePacing && !frozen && (SDL_GetWindowFlags(window_) & SDL_WINDOW_MINIMIZED) == 0) {
        if (auto* streamer = subsystemHost_.get<render::StreamerSubsystem>()) {
            auto profileScope = profiler_.scope("Streamer maintenance before pacing");
            render::CPUProfileRecorder profile;
            streamer->prepareBeforePacing(&profile);
            profiler_.addCpuProfile(profile.sections);
        }
    }
    return true;
}

bool EditorApplication::renderFrame()
{
    if (nsightGraphicsCapture_.replayTracePending()) {
        pollNsightGraphicsCapture();
        auto profileScope = profiler_.idleScope("Wait Nsight Replay");
        SDL_Delay(10);
        return true;
    }
    currentFrameSlot_ = static_cast<uint32_t>(submittedFrameIndex_ % kFrameSlotCount);
    FrameSlot& frame = frameSlots_[currentFrameSlot_];
    int framebufferWidth = 0;
    int framebufferHeight = 0;
    if (!SDL_GetWindowSizeInPixels(window_, &framebufferWidth, &framebufferHeight)) {
        spdlog::error("SDL_GetWindowSizeInPixels failed: {}", SDL_GetError());
        running_ = false;
        return false;
    }
    const bool renderMainViewport = framebufferWidth > 0 && framebufferHeight > 0 &&
        (SDL_GetWindowFlags(window_) & SDL_WINDOW_MINIMIZED) == 0;

    {
        auto profileScope = profiler_.scope("Poll Nsight Capture");
        pollNsightGraphicsCapture();
    }
    if (nsightGraphicsCapture_.replayTracePending()) {
        auto profileScope = profiler_.idleScope("Wait Nsight Replay");
        SDL_Delay(10);
        return true;
    }
    if (nsightGraphicsCaptureRequested_ &&
        nsightGraphicsCapture_.state() == render::profiling::NsightGraphicsCaptureState::Error) {
        running_ = false;
        return false;
    }

    {
        auto frameFenceScope = profiler_.scope("Begin Frame Slot");
        render::Result<> result;
        {
            auto profileScope = profiler_.idleScope("Wait Slot Completion");
            result = frame.context.wait();
        }
        // Keep resource retirement/reset out of the idle interval. begin() also
        // checks completion, which is already satisfied after the explicit wait.
        if (result) { result = frame.context.begin(submittedFrameIndex_); }
        if (!result) {
            spdlog::error("frame context begin failed with Result {}", render::resultToString(result));
            running_ = false;
            return false;
        }

        if (graphExecutor_ != nullptr) {
            std::vector<render::RenderGraphExecutionStats> completedGpuStats;
            {
                auto profileScope = profiler_.scope("Resolve GPU Queries");
                result = graphExecutor_->collectCompletedGpuExecutionStats().transform([&](auto value) { completedGpuStats = std::move(value); });
            }
            if (!result) {
                spdlog::warn(
                    "RenderGraph GPU timestamp query read failed with Result {}",
                    render::resultToString(result));
            } else {
                auto profileScope = profiler_.scope("Update GPU Profiler");
                for (const render::RenderGraphExecutionStats& stats : completedGpuStats) {
                    profiler_.updateRenderGraphGpuStats(stats);
                }
            }
        }
    }

    {
        auto profileScope = profiler_.scope("Shader Hot Reload");
        pollShaderHotReload();
    }

    resourceInspector_.runtime().poll();
    if (!debugRuntime_ && graphExecutor_ && resourceInspectorAttached_ != resourceInspectorVisible_) {
        resourceInspectorAttached_ = resourceInspectorVisible_;
        if (graphExecutor_->setDebugObserver(resourceInspectorAttached_ ? &resourceInspector_.runtime() : nullptr)) {
            viewportPreviewValid_ = false;
        }
    }

    if (renderMainViewport && (swapchainOutOfDate_ ||
        swapchain_ == nullptr ||
        swapchainWidth_ != static_cast<uint32_t>(framebufferWidth) ||
        swapchainHeight_ != static_cast<uint32_t>(framebufferHeight))) {
        auto profileScope = profiler_.scope("Resize Swapchain");
        if (!createOrResizeSwapchain(
                static_cast<uint32_t>(framebufferWidth),
                static_cast<uint32_t>(framebufferHeight))) {
            running_ = false;
            return false;
        }
    }

    {
        auto profileScope = profiler_.editorScope("ImGui NewFrame");
        if (!imguiBackend_.newFrame()) { running_ = false; return false; }
        ImGui_ImplSDL3_NewFrame();
        if (gizmoSmokeInput_) {
            gizmoSmokeInput_->center.reset();
            gizmoSmokeInput_->viewportImage.reset();
            gizmoSmokeInput_->boundsEdges.clear();
            gizmoSmokeInput_->drewGizmo = false;
            if (gizmoSmokeInput_->pointer) {
                const auto [x, y] = *gizmoSmokeInput_->pointer;
                ImGuiIO& io = ImGui::GetIO();
                io.AddMousePosEvent(x, y);
                io.AddMouseButtonEvent(ImGuiMouseButton_Left, gizmoSmokeInput_->mouseDown);
                io.AddMouseButtonEvent(ImGuiMouseButton_Right, gizmoSmokeInput_->rightMouseDown);
            }
        }
        ImGui::NewFrame();
        ImGuizmo::BeginFrame();
    }

    {
        auto profileScope = profiler_.editorScope("Dockspace");
        drawDockspace();
    }
    if (!running_) {
        ImGui::EndFrame();
        frame.context.cancel();
        return true;
    }
    {
        auto profileScope = profiler_.editorScope("Panels");
        drawPanels();
    }
    if (smokeTest_ && !viewportPreviewValid_) {
        spdlog::error("Smoke test did not produce a valid viewport preview: {}", renderGraphStatus_);
        running_ = false;
        return false;
    }

    {
        auto profileScope = profiler_.editorScope("ImGui Render");
        ImGui::Render();
    }
    render::vulkan::setStreamlineLatencyMarker(render::vulkan::StreamlineLatencyMarker::SimulationEnd);
    if (!renderVulkanFrame(renderMainViewport)) {
        running_ = false;
        return false;
    }
    if (frame.context.recording()) {
        (void)frame.commandPool->reset();
        frame.context.cancel();
    }
    return true;
}

void EditorApplication::setupDefaultDockLayout()
{
    if (dockLayoutInitialized_) {
        return;
    }
    dockLayoutInitialized_ = true;

    const ImGuiID dockspaceId = ImGui::GetID("MetallicDockspace");
    if (ImGui::DockBuilderGetNode(dockspaceId) != nullptr) {
        return;
    }

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::DockBuilderAddNode(dockspaceId, ImGuiDockNodeFlags_DockSpace);
    ImGui::DockBuilderSetNodeSize(dockspaceId, viewport->WorkSize);

    ImGuiID viewportDockId = dockspaceId;
    ImGuiID sideDockId = ImGui::DockBuilderSplitNode(
        viewportDockId,
        ImGuiDir_Right,
        0.24f,
        nullptr,
        &viewportDockId);
    ImGuiID bottomDockId = ImGui::DockBuilderSplitNode(
        viewportDockId,
        ImGuiDir_Down,
        0.40f,
        nullptr,
        &viewportDockId);

    ImGui::DockBuilderDockWindow("Viewport", viewportDockId);
    ImGuiID inspectorDockId = ImGui::DockBuilderSplitNode(
        sideDockId,
        ImGuiDir_Down,
        0.35f,
        nullptr,
        &sideDockId);

    ImGui::DockBuilderDockWindow("Scene Browser", sideDockId);
    ImGui::DockBuilderDockWindow("Runtime Settings", sideDockId);
    ImGui::DockBuilderDockWindow("Inspector", inspectorDockId);
    ImGui::DockBuilderDockWindow("Assets", bottomDockId);
    ImGui::DockBuilderDockWindow("Console", bottomDockId);
    ImGui::DockBuilderDockWindow("NVML Monitor", bottomDockId);
    ImGui::DockBuilderDockWindow("Profiler", bottomDockId);
    ImGui::DockBuilderDockWindow("Statistics", bottomDockId);
    ImGui::DockBuilderFinish(dockspaceId);
}

void EditorApplication::drawDockspace()
{
    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(viewport->WorkPos);
    ImGui::SetNextWindowSize(viewport->WorkSize);
    ImGui::SetNextWindowViewport(viewport->ID);

    ImGuiWindowFlags windowFlags = ImGuiWindowFlags_MenuBar |
        ImGuiWindowFlags_NoDocking |
        ImGuiWindowFlags_NoTitleBar |
        ImGuiWindowFlags_NoCollapse |
        ImGuiWindowFlags_NoResize |
        ImGuiWindowFlags_NoMove |
        ImGuiWindowFlags_NoBringToFrontOnFocus |
        ImGuiWindowFlags_NoNavFocus;

    ImGui::PushStyleVar(ImGuiStyleVar_WindowRounding, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 0.0f));

    ImGui::Begin("MetallicEditorDockspace", nullptr, windowFlags);
    ImGui::PopStyleVar(3);

    const ImGuiID dockspaceId = ImGui::GetID("MetallicDockspace");
    setupDefaultDockLayout();
    ImGui::DockSpace(dockspaceId, ImVec2(0.0f, 0.0f), ImGuiDockNodeFlags_PassthruCentralNode);

    if (!ImGui::GetIO().WantTextInput) {
        const bool transformEditing = gizmoWasUsing_ || inspectorTransformEditing_ ||
            inspectorPropertyEditing_ ||
            ImGuizmo::IsUsingAny();
        if (!transformEditing) {
            if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_S)) {
                saveScene();
            } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z)) {
                undoTransform();
            } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y)) {
                redoTransform();
            } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_O)) {
                chooseEnvironmentFile();
            } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_O)) {
                chooseSceneFile();
            }
        }
    }

    pollSceneLoad();

    if (ImGui::BeginMenuBar()) {
        if (ImGui::BeginMenu("File")) {
            if (gpuDrivenScenesOnly_) {
                for (const auto& sample : render::listGPUDrivenSceneSamples()) {
                    if (ImGui::MenuItem(sample.name.c_str())) { loadBuiltInSample(sample.id.c_str()); }
                }
                if (ImGui::MenuItem("Benchmark ZorahFull (180s)", nullptr, false, !fullRoamActive_)) {
                    fullRoamRequested_ = true;
                }
                ImGui::Separator();
            }
            if (ImGui::MenuItem(gpuDrivenScenesOnly_ ? "Reset Scene" : "New Render Graph")) {
                resetDefaultRenderGraph();
            }
            if (!gpuDrivenScenesOnly_ && ImGui::MenuItem("New Realtime Graph (VSM Candidate)")) {
                loadBuiltInSample("realtime-lighting-vsm");
            }
            if (!gpuDrivenScenesOnly_ && ImGui::MenuItem("Load Render Graph")) {
                loadRenderGraph();
            }
            if (ImGui::MenuItem("Save Render Graph")) {
                saveRenderGraph();
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Open Scene...", "Ctrl+O")) {
                chooseSceneFile();
            }
            if (ImGui::MenuItem("Save Scene", "Ctrl+S", false, scene_.valid())) {
                saveScene();
            }
            if (ImGui::MenuItem("Load Environment...", "Ctrl+Shift+O")) {
                chooseEnvironmentFile();
            }
            if (ImGui::BeginMenu("Open Recent")) {
                if (recentScenePaths_.empty()) {
                    ImGui::TextDisabled("No recent scenes");
                }
                for (const std::filesystem::path& recentPath : recentScenePaths_) {
                    if (gpuDrivenScenesOnly_ && !render::gpuDrivenSceneSampleIdForPath(recentPath)) { continue; }
                    if (ImGui::MenuItem(recentPath.string().c_str())) {
                        loadDroppedScene(recentPath);
                    }
                }
                ImGui::EndMenu();
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Exit")) {
                requestPendingSceneAction(PendingSceneAction::Exit);
            }
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Display Output")) {
            for (const auto profile : {render::DisplayOutputMode::SDR_sRGB,
                    render::DisplayOutputMode::HDR_scRGB, render::DisplayOutputMode::HDR10_PQ}) {
                if (ImGui::MenuItem(render::displayOutputName(profile), nullptr, requestedOutput_ == profile)) {
                    requestedOutput_ = profile;
                    swapchainOutOfDate_ = true;
                }
            }
            ImGui::Text("Active: %s", render::displayOutputName(displayOutput_.mode));
            ImGui::TextDisabled("Renderer: scene-linear working RGB (ACEScg default); Windows HDR default: scRGB");
            if (!displayHdrEnabled_) { ImGui::TextDisabled("Enable HDR in Windows display settings to use HDR output"); }
            else if (requestedOutput_ != displayOutput_.mode) {
                ImGui::TextDisabled("Requested surface profile unavailable; using SDR fallback");
            }
            ImGui::TextDisabled("SDR reference white: 100 nits (calibrate the display)");
            if (ImGui::Checkbox("Follow system SDR white", &followSystemPaperWhite_)) { swapchainOutOfDate_ = true; }
            ImGui::BeginDisabled(followSystemPaperWhite_);
            if (ImGui::SliderFloat("Paper white (nits)", &displayOutput_.paperWhiteNits, 80.0f, 500.0f)) {
                displayOutput_.peakNits = std::max(displayOutput_.peakNits, displayOutput_.paperWhiteNits);
                swapchainOutOfDate_ = true;
                renderGraph_.markDirty();
            }
            ImGui::EndDisabled();
            bool displayChanged = ImGui::SliderFloat("Peak (nits)", &displayOutput_.peakNits,
                displayOutput_.paperWhiteNits, 10000.0f, "%.0f", ImGuiSliderFlags_Logarithmic);
            displayChanged |= ImGui::SliderFloat("Display exposure (EV)", &displayOutput_.exposureEV, -10.0f, 10.0f);
            displayChanged |= ImGui::Checkbox("Calibration pattern", &displayOutput_.calibrationPattern);
            if (displayChanged) {
                renderGraph_.markDirty();
                if (displayOutput_.mode == render::DisplayOutputMode::HDR10_PQ) { swapchainOutOfDate_ = true; }
            }
            ImGui::TextDisabled("Pattern: 80 / 203 / 400 / 1000 nits, then gray / RGB ramps");
            ImGui::TextDisabled("Detached windows use SDR preview");
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("NVIDIA Reflex")) {
            const auto status = render::vulkan::streamlineReflexStatus();
            if (!status.available) {
                ImGui::TextDisabled("Unavailable on this device or build");
            }
            ImGui::BeginDisabled(!status.available);
            const char* modeNames[] = {"Off", "On", "On + Boost"};
            for (uint32_t mode = 0; mode < std::size(modeNames); ++mode) {
                auto options = status.options;
                options.mode = static_cast<render::vulkan::StreamlineReflexMode>(mode);
                if (ImGui::MenuItem(modeNames[mode], nullptr, options.mode == status.options.mode)) {
                    (void)render::vulkan::setStreamlineReflexOptions(options);
                }
            }
            ImGui::EndDisabled();
            if (status.suspended) {
                ImGui::TextDisabled("Paused while minimized or using detached windows");
            } else if (status.latencyReportAvailable) {
                ImGui::Separator();
                ImGui::Text("Render latency: %.2f ms", status.renderLatencyMs);
                ImGui::Text("GPU render: %.2f ms", status.gpuRenderMs);
                ImGui::TextDisabled("Render latency excludes display latency");
            }
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Window")) {
            ImGuiIO& io = ImGui::GetIO();
            if (ImGui::MenuItem("Edit Profile", nullptr, io.IniFilename != nullptr, imguiProfileEditable_)) {
                io.IniFilename = io.IniFilename ? nullptr : kImGuiLayoutFilename;
            }
            ImGui::SetItemTooltip("Save the window and docking layout to imgui.ini while enabled.");
            ImGui::Separator();
            ImGui::MenuItem("Material Graph", nullptr, &materialGraphEditor_.open);
            if (ImGui::MenuItem("Open Render Graph Editor")) {
                renderGraphEditorOpen_ = true;
            }
            if (ImGui::MenuItem("Reset Main Layout")) {
                ImGui::DockBuilderRemoveNode(dockspaceId);
                dockLayoutInitialized_ = false;
            }
            ImGui::Separator();
            ImGui::MenuItem("Scene Browser");
            ImGui::MenuItem("Runtime Settings", nullptr, &runtimeSettingsOpen_);
            ImGui::MenuItem("Inspector", nullptr, &inspectorOpen_);
            ImGui::MenuItem("Statistics", nullptr, &statisticsOpen_);
            ImGui::MenuItem("Viewport");
            ImGui::MenuItem("Assets");
            ImGui::MenuItem("Console");
            ImGui::MenuItem("Profiler", nullptr, &profilerOpen_);
            ImGui::MenuItem("NVML Monitor", nullptr, &nvmlMonitorOpen_);
            ImGui::MenuItem("Streamline Debug", nullptr, &streamlineDebugOpen_);
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Edit")) {
            if (ImGui::MenuItem("Undo Scene Edit", "Ctrl+Z", false, transformCommandCursor_ > 0)) {
                undoTransform();
            }
            if (ImGui::MenuItem(
                    "Redo Scene Edit",
                    "Ctrl+Y",
                    false,
                    transformCommandCursor_ < transformCommands_.size())) {
                redoTransform();
            }
            if (ImGui::MenuItem("Align Selection to View", ImGui::GetKeyChordName(kAlignSelectionToViewShortcut),
                    false, canAlignSelectedObjectToView())) {
                alignSelectedObjectToView();
            }
            ImGui::EndMenu();
        }

        if (ImGui::Button("Open Render Graph Editor")) {
            renderGraphEditorOpen_ = true;
        }
        if (ImGui::Button("Material Graph")) { materialGraphEditor_.open = true; }

        ImGui::EndMenuBar();
    }

    drawUnsavedSceneModal();

    ImGui::End();
}

void EditorApplication::drawPanels()
{
    drawMaterialGraphEditor();
    {
        auto profileScope = profiler_.editorScope("Streamline Debug Panel");
        drawStreamlineDebugPanel();
    }
    {
        auto profileScope = profiler_.editorScope("Scene Panel");
        drawScenePanel();
    }
    // Process the selection click first. Camera alignment only needs the scene and the view camera.
    if (ImGui::IsKeyChordPressed(kAlignSelectionToViewShortcut) && !ImGui::GetIO().WantTextInput &&
        ImGui::GetTopMostPopupModal() == nullptr && !gizmoWasUsing_ && !ImGuizmo::IsUsingAny() &&
        !inspectorTransformEditing_ && !inspectorPropertyEditing_ &&
        !(viewportCameraDragButton_ != kNoViewportCameraDragButton && ImGui::IsMouseDown(viewportCameraDragButton_)) &&
        canAlignSelectedObjectToView()) {
        alignSelectedObjectToView();
    }
    {
        auto profileScope = profiler_.editorScope("Runtime Settings Panel");
        drawRuntimeSettingsPanel();
    }
    {
        auto profileScope = profiler_.editorScope("Inspector Panel");
        drawInspectorPanel();
    }
    {
        auto profileScope = profiler_.editorScope("Statistics Panel");
        drawStatisticsPanel();
    }
    {
        auto profileScope = profiler_.editorScope("Viewport Panel");
        drawViewportPanel();
    }
    {
        auto profileScope = profiler_.editorScope("Render Graph Editor");
        drawRenderGraphEditorWindow();
    }

    {
        auto profileScope = profiler_.editorScope("Assets Panel");
        ImGui::Begin("Assets");
        ImGui::TextUnformatted(PROJECT_SOURCE_DIR);
        ImGui::End();
    }

    {
        auto profileScope = profiler_.editorScope("Console Panel");
        ImGui::Begin("Console");
        ImGui::TextUnformatted("Metallic editor initialized with SDL3.");
        if (!renderGraphStatus_.empty()) {
            ImGui::Separator();
            ImGui::TextWrapped("%s", renderGraphStatus_.c_str());
        }
        ImGui::End();
    }

    {
        auto profileScope = profiler_.editorScope("Profiler Panel");
        const auto captureState = nsightGraphicsCapture_.state();
        const bool captureReady =
            captureState == render::profiling::NsightGraphicsCaptureState::Ready ||
            captureState == render::profiling::NsightGraphicsCaptureState::CaptureCompleted;
        std::string captureStatus = nsightGraphicsCapture_.statusText();
        if (!render::profiling::NsightGraphicsCapture::compiledAvailable()) {
            captureStatus = "Nsight Graphics SDK is not available in this build.";
        } else if (!nsightGraphicsCaptureRequested_) {
            captureStatus = "Restart with --nsight-mode gputrace or --nsight-mode capture.";
        } else if (captureReady && !viewportPreviewValid_) {
            captureStatus = "The current View is not ready for capture.";
        } else if (captureReady) {
            captureStatus += " Optimized Slang source symbols are enabled.";
        }
        const std::u8string capturePath = nsightGraphicsCapture_.capturePath().u8string();
        const std::u8string replayTracePath = nsightGraphicsCapture_.replayTracePath().u8string();
        const std::string& replayTraceError = nsightGraphicsCapture_.replayTraceError();
        const EditorProfiler::GraphicsCaptureControls captureControls{
            .sdkCompiled = render::profiling::NsightGraphicsCapture::compiledAvailable(),
            .runtimeEnabled = nsightGraphicsCaptureRequested_,
            .canCapture = captureReady && viewportPreviewValid_ &&
                !nsightGraphicsCapture_.hasOutstandingCapture() && !nsightGraphicsCapture_.replayTracePending(),
            .capturePending = nsightGraphicsCapture_.hasOutstandingCapture(),
            .gpuTrace = nsightMode_ == render::profiling::NsightCaptureMode::GPUTrace,
            .statusText = captureStatus.c_str(),
            .capturePath = reinterpret_cast<const char*>(capturePath.c_str()),
            .replayTracePath = reinterpret_cast<const char*>(replayTracePath.c_str()),
            .replayTraceError = replayTraceError.c_str(),
            .nsightInstallationRoot = nsightGraphicsCapture_.installationRoot(),
        };
        if (profiler_.drawWindow(&profilerOpen_, captureControls)) {
            requestNsightGraphicsCapture();
        }
    }
    {
        auto profileScope = profiler_.editorScope("NVML Monitor");
        nvmlMonitor_.drawWindow(&nvmlMonitorOpen_);
    }
}

void EditorApplication::drawRuntimeSettingsPanel()
{
    if (!runtimeSettingsOpen_) {
        return;
    }

    // Place the new tab alongside Scene Browser when loading an older saved layout.
    if (const ImGuiWindow* sceneWindow = ImGui::FindWindowByName("Scene Browser");
        sceneWindow != nullptr && sceneWindow->DockId != 0) {
        ImGui::SetNextWindowDockID(sceneWindow->DockId, ImGuiCond_FirstUseEver);
    }
    if (!ImGui::Begin("Runtime Settings", &runtimeSettingsOpen_)) {
        ImGui::End();
        return;
    }

    ImGui::PushID("RenderPassRuntimeSettings");
    ImGui::PushID(renderGraph_.name().c_str());
    bool hasSettings = false;
    for (const auto& graphNode : renderGraph_.nodes()) {
        auto pass = render::createRenderGraphPass(graphNode.type);
        if (pass == nullptr) { continue; }
        pass->setProperties(effectiveNodeProperties(graphNode));
        if (!hasVisibleRuntimeSettings(pass->runtimeSettings(), true)) { continue; }
        hasSettings = true;
        ImGui::PushID(static_cast<int>(graphNode.id));
        if (ImGui::CollapsingHeader(graphNode.name.c_str())) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextDisabled("%s", graphNode.type.c_str());
            ImGui::PopTextWrapPos();
            if (auto* node = renderGraph_.findNode(graphNode.id)) {
                drawRuntimeSettingsForNode(*node, true, false);
            }
            ImGui::Spacing();
        }
        ImGui::PopID();
    }
    if (!hasSettings) {
        ImGui::TextDisabled("No runtime settings in this graph.");
    }
    ImGui::PopID();
    ImGui::PopID();
    ImGui::End();
}

void EditorApplication::drawScenePanel()
{
    ImGui::Begin("Scene Browser");

    ImGui::TextUnformatted(scene_.sources().size() > 1u ? "Composite Scene" : "3D Scene");
    if (scene_.valid()) {
        ImGui::TextWrapped("Path: %s", scene_.sourcePath().string().c_str());
        ImGui::Text("Document: %s%s", scene_.documentPath().string().c_str(), scene_.dirty() ? " *" : "");
    } else {
        ImGui::TextDisabled("No scene loaded.");
    }

    if (ImGui::Button("Clear")) {
        requestPendingSceneAction(PendingSceneAction::Clear);
    }
    if (pendingSceneLoad_.valid() || pendingSceneResourcePreparation_) {
        const scene::SceneLoadProgress progress = pendingSceneResourcePreparation_
            ? pendingSceneResourceProgress_
            : pendingSceneLoad_.progress();
        const double elapsedSeconds = std::chrono::duration<double>(progress.elapsed).count();
        ImGui::Separator();
        ImGui::Text(
            "Loading: %s (%.1fs)",
            scene::sceneLoadPhaseName(progress.phase),
            elapsedSeconds);
        ImGui::ProgressBar(progress.fraction, ImVec2(-1.0f, 0.0f));
        if (!progress.currentItem.empty()) {
            ImGui::TextWrapped("%s", progress.currentItem.c_str());
        }
        if (progress.status == scene::SceneLoadStatus::Running && ImGui::Button("Cancel Load")) {
            cancelSceneLoad();
            sceneStatus_ = "Scene load cancellation requested.";
        }
    }

    if (!sceneStatus_.empty()) {
        ImGui::TextWrapped("%s", sceneStatus_.c_str());
    }
    ImGui::TextDisabled("Ray tracing uses streamed CLAS, maintained automatically.");
    const scene::LoadResult& loadResult = scene_.lastLoadResult();
    if (!loadResult.warning.empty()) {
        ImGui::TextWrapped("Warning: %s", loadResult.warning.c_str());
    }
    if (!loadResult.error.empty() && !loadResult.success) {
        ImGui::TextWrapped("Error: %s", loadResult.error.c_str());
    }

    ImGui::Separator();
    drawCameraControls();

    if (!scene_.valid()) {
        ImGui::Separator();
        ImGui::TextDisabled(
            "Load a glTF, USD, or .metallic_scene.json file to inspect its scene graph.");
        ImGui::End();
        return;
    }

    ImGui::Separator();
    if (scene_.sources().size() > 1u &&
        ImGui::CollapsingHeader(
            ("Sources (" + std::to_string(scene_.sources().size()) + ")").c_str(),
            ImGuiTreeNodeFlags_DefaultOpen)) {
        for (size_t sourceIndex = 0; sourceIndex < scene_.sources().size(); ++sourceIndex) {
            const scene::SceneSourceDesc& source = scene_.sources()[sourceIndex];
            ImGui::PushID(static_cast<int>(sourceIndex));
            bool enabled = source.enabled;
            if (ImGui::Checkbox("##SourceEnabled", &enabled) &&
                scene_.setSourceEnabled(source.id, enabled)) {
                sceneNonTransformDirty_ = true;
                updateSceneDirtyState();
                notifyScenePropertiesChanged();
                sceneStatus_ = enabled
                    ? "Enabled scene source: " + source.id
                    : "Disabled scene source: " + source.id;
            }
            ImGui::SameLine();
            ImGui::TextUnformatted(source.id.c_str());
            ImGui::Indent();
            ImGui::TextWrapped("%s", source.path.string().c_str());
            ImGui::TextDisabled(
                "Mount translation: %.3f, %.3f, %.3f",
                source.mountMatrix.a03,
                source.mountMatrix.a13,
                source.mountMatrix.a23);
            ImGui::Unindent();
            ImGui::PopID();
        }
    }

    if (ImGui::CollapsingHeader("Asset Info")) {
        const scene::SceneAssetInfo& asset = scene_.assetInfo();
        ImGui::Text("Path: %s", scene_.sourcePath().string().c_str());
        ImGui::Text("Format Version: %s", asset.version.empty() ? "-" : asset.version.c_str());
        if (!asset.generator.empty()) {
            ImGui::TextWrapped("Generator: %s", asset.generator.c_str());
        }
        if (!asset.copyright.empty()) {
            ImGui::TextWrapped("Copyright: %s", asset.copyright.c_str());
        }
        if (!asset.minVersion.empty()) {
            ImGui::Text("Min Version: %s", asset.minVersion.c_str());
        }
    }

    if (ImGui::BeginTabBar("SceneBrowserTabs")) {
        if (ImGui::BeginTabItem("Scene Graph")) {
            drawSceneGraphTab();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Scene List")) {
            drawSceneListTab();
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }

    ImGui::End();
}

void EditorApplication::drawSceneGraphTab()
{
    if (!scene_.valid()) {
        ImGui::TextDisabled("No scene loaded.");
        return;
    }

    constexpr ImGuiTableFlags tableFlags =
        ImGuiTableFlags_RowBg |
        ImGuiTableFlags_BordersOuter |
        ImGuiTableFlags_BordersV |
        ImGuiTableFlags_ScrollY |
        ImGuiTableFlags_Resizable;
    if (!ImGui::BeginTable("SceneGraphTable", 2, tableFlags, ImVec2(0.0f, 360.0f * mainScale_))) {
        return;
    }

    ImGui::TableSetupScrollFreeze(0, 1);
    ImGui::TableSetupColumn("Name", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("Tags", ImGuiTableColumnFlags_WidthFixed, 112.0f * mainScale_);
    ImGui::TableHeadersRow();

    const auto& graph = scene_.sceneGraph();
    SceneGraphAttachmentMap attachments;
    for (const auto& decal : scene_.decals()) {
        attachments[scene_.decalSceneGraphParent(decal.id)].decals.push_back(&decal);
    }
    for (const auto& fur : scene_.shellFurInstances()) {
        scene::SceneEntity parentEntity = scene::kNullSceneEntity;
        if (fur.attachedRenderNode >= 0 &&
            static_cast<size_t>(fur.attachedRenderNode) < scene_.renderNodes().size()) {
            const int32_t nodeIdx = scene_.renderNodes()[static_cast<size_t>(fur.attachedRenderNode)].nodeIndex;
            if (nodeIdx >= 0) {
                parentEntity = scene_.objectForNode(nodeIdx).entity();
            }
        }
        attachments[parentEntity].shellFurs.push_back(&fur);
    }
    const auto addWorldItem = [&](scene::WorldItemType type, uint64_t id) {
        const scene::WorldItemId item{type, id};
        attachments[scene_.worldItemSceneGraphParent(item)].worldItems.push_back(item);
    };
    for (const auto& volume : scene_.worldEnvironment().volumetricFog.localVolumes) {
        addWorldItem(scene::WorldItemType::LocalFogVolume, volume.stableId);
    }
    const auto& lighting = scene_.lighting();
    for (const auto& light : lighting.lights) {
        if (!light.imported) { addWorldItem(scene::WorldItemType::PunctualLight, light.stableId); }
    }
    for (const auto& light : lighting.rectLights) { addWorldItem(scene::WorldItemType::RectLight, light.stableId); }
    const auto* decal = selectedDecal();
    const auto* shellFur = selectedShellFur();
    const auto worldItem = selectedWorldItem();
    scene::ConstSceneObject selected{};
    if (decal) {
        selected = graph.object(scene_.decalSceneGraphParent(decal->id));
    } else if (shellFur) {
        if (shellFur->attachedRenderNode >= 0 &&
            static_cast<size_t>(shellFur->attachedRenderNode) < scene_.renderNodes().size()) {
            const int32_t nodeIdx = scene_.renderNodes()[static_cast<size_t>(shellFur->attachedRenderNode)].nodeIndex;
            if (nodeIdx >= 0) {
                selected = scene_.objectForNode(nodeIdx);
            }
        }
    } else if (worldItem) {
        selected = graph.object(scene_.worldItemSceneGraphParent(*worldItem));
    } else {
        selected = selectedSceneObject();
    }
    const bool revealSelection = selected && (sceneTreeSelection_ != selected.entity() ||
        sceneTreeSelectionLifetime_ != graph.lifetimeRevision());
    sceneTreeSelection_ = selected.entity();
    sceneTreeSelectionLifetime_ = graph.lifetimeRevision();
    std::vector<scene::SceneEntity> revealPath;
    if (revealSelection) {
        if (decal || shellFur || worldItem || selectedRenderNode()) { revealPath.push_back(selected.entity()); }
        for (auto parent = selected.getComponent<scene::RelationshipComponent>().parent;
            parent != scene::kNullSceneEntity; parent = graph.object(parent).getComponent<scene::RelationshipComponent>().parent) {
            revealPath.push_back(parent);
        }
    }

    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    const std::string sceneLabel = scene_.sources().size() > 1u
        ? scene_.sceneName()
        : "Scene-" + std::to_string(scene_.sceneIndex()) + " " + scene_.sceneName();
    if (revealSelection) { ImGui::SetNextItemOpen(true); }
    const bool sceneOpen = ImGui::TreeNodeEx(
        "SceneRoot",
        ImGuiTreeNodeFlags_DefaultOpen |
            ImGuiTreeNodeFlags_OpenOnArrow |
            ImGuiTreeNodeFlags_SpanAvailWidth,
        "%s",
        sceneLabel.c_str());
    ImGui::TableNextColumn();
    if (scene_.isComposed()) {
        ImGui::Text("%zu sources", scene_.sources().size());
    } else {
        ImGui::Text("%zu roots", scene_.rootNodeIndices().size());
    }
    if (sceneOpen) {
        for (const scene::SceneEntity root : graph.roots()) {
            drawSceneNode(root, revealPath, attachments);
        }
        if (const auto ungrouped = attachments.find(scene::kNullSceneEntity); ungrouped != attachments.end()) {
            const auto drawGroup = [](const char* label, const auto& rows, const auto& draw) {
                if (rows.empty()) { return; }
                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                const bool open = ImGui::TreeNodeEx(label, ImGuiTreeNodeFlags_OpenOnArrow | ImGuiTreeNodeFlags_SpanAvailWidth);
                ImGui::TableNextColumn();
                ImGui::Text("%zu items", rows.size());
                if (open) {
                    for (const auto& row : rows) { draw(row); }
                    ImGui::TreePop();
                }
            };
            drawGroup("Decals", ungrouped->second.decals, [this](const auto* row) { drawSceneDecal(*row); });
            drawGroup("Shell Furs", ungrouped->second.shellFurs, [this](const auto* row) { drawSceneShellFur(*row); });
            drawGroup("Fog & Lights", ungrouped->second.worldItems, [this](auto row) { drawSceneWorldItem(row); });
        }
        ImGui::TreePop();
    }

    ImGui::EndTable();
}

void EditorApplication::drawSceneListSelectable(const char* label, int32_t index, int32_t type)
{
    const SceneSelectionType selectionType = static_cast<SceneSelectionType>(type);
    const bool selected = sceneSelection_.type == selectionType && sceneSelection_.index == index;
    if (ImGui::Selectable(label, selected)) {
        SceneSelection selection{
            .type = selectionType,
            .index = index,
        };
        if (selectionType == SceneSelectionType::Node) {
            selection.nodeIndex = index;
            selection.object = scene_.objectForNode(index).entity();
        } else if (selectionType == SceneSelectionType::Camera &&
            index >= 0 && static_cast<size_t>(index) < scene_.cameras().size()) {
            const scene::RenderCamera& camera = scene_.cameras()[static_cast<size_t>(index)];
            selection.nodeIndex = camera.nodeIndex;
            selection.object = camera.object;
        } else if (selectionType == SceneSelectionType::Light &&
            index >= 0 && static_cast<size_t>(index) < scene_.lights().size()) {
            const scene::RenderLight& light = scene_.lights()[static_cast<size_t>(index)];
            selection.nodeIndex = light.nodeIndex;
            selection.object = light.object;
        }
        if (scene_.sceneGraph().object(selection.object)) {
            selection.sceneLifetimeRevision = scene_.sceneGraph().lifetimeRevision();
        }
        sceneSelection_ = selection;
    }
}

void EditorApplication::drawSceneListTab()
{
    if (!scene_.valid()) {
        ImGui::TextDisabled("No scene loaded.");
        return;
    }

    if (ImGui::CollapsingHeader(("Nodes (" + std::to_string(scene_.nodes().size()) + ")").c_str())) {
        ImGui::BeginChild("NodesScrollRegion", ImVec2(0, 160.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.nodes().size(); ++index) {
            const scene::SceneNode& node = scene_.nodes()[index];
            const std::string label = "[" + std::to_string(index) + "] " + node.name;
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Node));
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Meshes (" + std::to_string(scene_.meshes().size()) + ")").c_str())) {
        ImGui::BeginChild("MeshesScrollRegion", ImVec2(0, 140.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.meshes().size(); ++index) {
            const scene::SceneMesh& mesh = scene_.meshes()[index];
            const std::string label = "[" + std::to_string(index) + "] " + mesh.name +
                " (" + std::to_string(mesh.primitiveCount) + " primitives)";
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Mesh));
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Render Primitives (" + std::to_string(scene_.renderPrimitives().size()) + ")").c_str())) {
        ImGui::BeginChild(
            "RenderPrimitivesScrollRegion",
            ImVec2(0, 180.0f * mainScale_),
            false,
            ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.renderPrimitives().size(); ++index) {
            const scene::RenderPrimitive& primitive = scene_.renderPrimitives()[index];
            const bool selected =
                sceneSelection_.type == SceneSelectionType::RenderPrimitive &&
                sceneSelection_.index == static_cast<int32_t>(index);
            const std::string label = "[" + std::to_string(index) + "] " + primitive.name +
                " / prim " + std::to_string(primitive.primitiveIndex) +
                " / mat " + std::to_string(primitive.materialIndex);
            if (ImGui::Selectable(label.c_str(), selected)) {
                sceneSelection_ = SceneSelection{
                    .type = SceneSelectionType::RenderPrimitive,
                    .index = static_cast<int32_t>(index),
                    .meshIndex = primitive.meshIndex,
                    .primitiveIndex = primitive.primitiveIndex,
                };
            }
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Materials (" + std::to_string(scene_.materials().size()) + ")").c_str())) {
        ImGui::BeginChild("MaterialsScrollRegion", ImVec2(0, 160.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.materials().size(); ++index) {
            const scene::RenderMaterial& material = scene_.materials()[index];
            const std::string label = "[" + std::to_string(index) + "] " + material.name;
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Material));
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Cameras (" + std::to_string(scene_.cameras().size()) + ")").c_str())) {
        ImGui::BeginChild("CamerasScrollRegion", ImVec2(0, 120.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.cameras().size(); ++index) {
            const scene::RenderCamera& camera = scene_.cameras()[index];
            const std::string label = "[" + std::to_string(index) + "] " + camera.name +
                " (" + scene::cameraTypeName(camera.type) + ")";
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Camera));
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Lights (" + std::to_string(scene_.lights().size()) + ")").c_str())) {
        drawEnvironmentControls();
        ImGui::Separator();
        drawLightingControls();
        ImGui::Separator();
        ImGui::BeginChild("LightsScrollRegion", ImVec2(0, 120.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.lights().size(); ++index) {
            const scene::RenderLight& light = scene_.lights()[index];
            const std::string label = "[" + std::to_string(index) + "] " + light.name + " (" + light.type + ")";
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Light));
        }
        if (scene_.lights().empty()) {
            ImGui::TextDisabled("No punctual lights.");
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Decals (" + std::to_string(scene_.decals().size()) + ")###SceneDecals").c_str())) {
        drawDecalControls();
    }

    if (ImGui::CollapsingHeader(("Shell Furs (" + std::to_string(scene_.shellFurInstances().size()) + ")###SceneShellFurs").c_str())) {
        drawShellFurControls();
    }

    if (ImGui::CollapsingHeader(("Textures (" + std::to_string(scene_.textures().size()) + ")").c_str())) {
        ImGui::BeginChild("TexturesScrollRegion", ImVec2(0, 120.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.textures().size(); ++index) {
            const scene::RenderTexture& texture = scene_.textures()[index];
            const std::string label = "[" + std::to_string(index) + "] " + texture.name +
                " -> image " + std::to_string(texture.imageIndex);
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Texture));
        }
        ImGui::EndChild();
    }

    if (ImGui::CollapsingHeader(("Images (" + std::to_string(scene_.images().size()) + ")").c_str())) {
        ImGui::BeginChild("ImagesScrollRegion", ImVec2(0, 120.0f * mainScale_), false, ImGuiWindowFlags_HorizontalScrollbar);
        for (size_t index = 0; index < scene_.images().size(); ++index) {
            const scene::RenderImage& image = scene_.images()[index];
            const std::string source = image.uri.empty() ? image.name : image.uri;
            const std::string label = "[" + std::to_string(index) + "] " + source;
            drawSceneListSelectable(label.c_str(), static_cast<int32_t>(index), static_cast<int32_t>(SceneSelectionType::Image));
        }
        ImGui::EndChild();
    }
}

void EditorApplication::drawInspectorPanel()
{
    const scene::ConstSceneObject currentObject = selectedSceneObject();
    const auto* instance = selectedRenderNode();
    const auto* materialEdit = std::get_if<MaterialEditValue>(&inspectorPropertyStartValue_);
    const auto selectedMaterials = selectedMaterialIndices();
    const bool editedTargetSelected = materialEdit != nullptr
        ? std::find(selectedMaterials.begin(), selectedMaterials.end(), materialEdit->materialIndex) != selectedMaterials.end()
        : !instance && currentObject && inspectorPropertyEditingObject_ == currentObject.entity();
    if (inspectorPropertyEditing_ &&
        (!inspectorOpen_ || !editedTargetSelected ||
            inspectorPropertyEditingSceneLifetime_ != scene_.sceneGraph().lifetimeRevision())) {
        finishActiveInspectorPropertyTransaction();
    }
    if (inspectorTransformEditing_ &&
        (!inspectorOpen_ || instance || !currentObject ||
            inspectorEditingObject_ != currentObject.entity() ||
            inspectorEditingSceneLifetime_ != scene_.sceneGraph().lifetimeRevision())) {
        const scene::ConstSceneObject editedObject =
            inspectorEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()
            ? scene_.sceneGraph().object(inspectorEditingObject_)
            : scene::ConstSceneObject{};
        if (const scene::TransformComponent* editedTransform =
                editedObject.tryGetComponent<scene::TransformComponent>()) {
            pushTransformCommand(
                inspectorEditingObject_,
                inspectorEditingSceneLifetime_,
                inspectorStartLocalMatrix_,
                editedTransform->localMatrix);
        }
        inspectorTransformEditing_ = false;
        inspectorEditingObject_ = scene::kNullSceneEntity;
        inspectorEditingSceneLifetime_ = 0;
    }
    if (!inspectorOpen_) {
        return;
    }
    if (!ImGui::Begin("Inspector", &inspectorOpen_)) {
        finishActiveInspectorPropertyTransaction();
        if (inspectorTransformEditing_) {
            const scene::ConstSceneObject editedObject =
                inspectorEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()
                ? scene_.sceneGraph().object(inspectorEditingObject_)
                : scene::ConstSceneObject{};
            if (const scene::TransformComponent* editedTransform =
                    editedObject.tryGetComponent<scene::TransformComponent>()) {
                pushTransformCommand(
                    inspectorEditingObject_,
                    inspectorEditingSceneLifetime_,
                    inspectorStartLocalMatrix_,
                    editedTransform->localMatrix);
            }
            inspectorTransformEditing_ = false;
            inspectorEditingObject_ = scene::kNullSceneEntity;
            inspectorEditingSceneLifetime_ = 0;
        }
        ImGui::End();
        return;
    }

    if (ImGui::CollapsingHeader("Viewport Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
        ImGui::PushItemWidth(-1.0f);
        ImGui::DragFloat(
            "Movement Speed",
            &viewportCameraSpeed_,
            0.05f,
            kMinViewportCameraSpeed,
            kMaxViewportCameraSpeed,
            "%.2fx",
            ImGuiSliderFlags_AlwaysClamp);
        ImGui::PopItemWidth();
        ImGui::TextDisabled("Hold RMB and scroll to adjust speed quickly.");
    }
    ImGui::Separator();

    if (!scene_.valid()) {
        ImGui::TextDisabled("No scene loaded");
        ImGui::End();
        return;
    }
    if (const auto item = selectedWorldItem()) {
        drawWorldItemInspector(*item);
        ImGui::End();
        return;
    }
    if (const auto* decal = selectedDecal()) {
        const auto name = scene_.decalName(decal->id);
        if (name.empty()) { ImGui::Text("Decal #%u", decal->id); }
        else { ImGui::TextUnformatted(name.data(), name.data() + name.size()); }
        ImGui::Separator();
        drawDecalInspector(*decal);
        ImGui::End();
        return;
    }
    if (const auto* fur = selectedShellFur()) {
        drawShellFurInspector(*fur);
        ImGui::End();
        return;
    }
    const scene::ConstSceneObject selectedObject = currentObject;
    if (sceneSelection_.type == SceneSelectionType::None ||
        (sceneSelection_.index < 0 && !selectedObject)) {
        ImGui::TextDisabled("No selection");
        ImGui::Separator();
        ImGui::TextWrapped("Select an element in the Scene Browser to view its properties.");
        ImGui::End();
        return;
    }

    drawSelectedMaterialInspector();
    drawSelectedNodeShellFurInspector();

    if (instance) {
        ImGui::Text("Local offset: %s", scene::formatVec3(instance->localOffset).c_str());
        const auto& local = instance->localTransform;
        if (affineDeterminant(local) > 0.0f && !matrixHasShear(local)) {
            float position[3], rotation[3], scale[3];
            ImGuizmo::DecomposeMatrixToComponents(local.a, position, rotation, scale);
            ImGui::Text("Local rotation (deg): %s", scene::formatVec3(float3(rotation[0], rotation[1], rotation[2])).c_str());
            ImGui::Text("Local scale: %s", scene::formatVec3(float3(scale[0], scale[1], scale[2])).c_str());
        }
        ImGui::Separator();
    } else if (selectedObject) {
        drawSelectedNodeTransformInspector();
        ImGui::Separator();

        bool drewComponentInspector = false;
        if (selectedObject.hasComponent<scene::CameraComponent>()) {
            drawSelectedCameraComponentInspector();
            drewComponentInspector = true;
        }
        if (selectedObject.hasComponent<scene::LightComponent>()) {
            if (drewComponentInspector) {
                ImGui::Separator();
            }
            drawSelectedLightComponentInspector();
            drewComponentInspector = true;
        }
        if (drewComponentInspector) {
            ImGui::Separator();
        }
    }

    switch (sceneSelection_.type) {
    case SceneSelectionType::Node: {
        if (sceneSelection_.index < 0 ||
            static_cast<size_t>(sceneSelection_.index) >= scene_.nodes().size()) {
            if (const scene::TagComponent* tag =
                    selectedObject.tryGetComponent<scene::TagComponent>()) {
                ImGui::Text("Object: %s", tag->name.c_str());
            } else {
                ImGui::Text("Object: %u", static_cast<uint32_t>(sceneSelection_.object));
            }
            ImGui::TextDisabled("Runtime object (no source node)");
            break;
        }
        const scene::SceneNode& node = scene_.nodes()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::Text("Node: %s", node.name.c_str());
        ImGui::Separator();
        ImGui::Text("Index: %d", sceneSelection_.index);
        ImGui::Text("Parent: %d", node.parent);
        ImGui::Text("Mesh: %d", node.meshIndex);
        ImGui::Text("Camera: %d", node.cameraIndex);
        ImGui::Text("Light: %d", node.lightIndex);
        ImGui::Text("Visible: %s", node.visible ? "true" : "false");
        const float3 translation(node.worldMatrix.a03, node.worldMatrix.a13, node.worldMatrix.a23);
        ImGui::Text("World translation: %s", scene::formatVec3(translation).c_str());
        break;
    }
    case SceneSelectionType::Mesh: {
        if (static_cast<size_t>(sceneSelection_.index) >= scene_.meshes().size()) {
            break;
        }
        const scene::SceneMesh& mesh = scene_.meshes()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::Text("Mesh: %s", mesh.name.c_str());
        ImGui::Separator();
        ImGui::Text("Index: %d", sceneSelection_.index);
        ImGui::Text("Primitives: %llu", static_cast<unsigned long long>(mesh.primitiveCount));
        break;
    }
    case SceneSelectionType::RenderPrimitive: {
        if (static_cast<size_t>(sceneSelection_.index) >= scene_.renderPrimitives().size()) {
            break;
        }
        const scene::RenderPrimitive& primitive = scene_.renderPrimitives()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::Text("Primitive: %s", primitive.name.c_str());
        ImGui::Separator();
        ImGui::Text("Mesh: %d", primitive.meshIndex);
        ImGui::Text("Primitive: %d", primitive.primitiveIndex);
        ImGui::Text("Material: %d", instance ? instance->materialIndex : primitive.materialIndex);
        ImGui::Text("Vertices: %llu", static_cast<unsigned long long>(primitive.vertexCount));
        ImGui::Text("Indices: %llu", static_cast<unsigned long long>(primitive.indexCount));
        ImGui::Text("Triangles: %llu", static_cast<unsigned long long>(primitive.triangleCount));
        ImGui::Text("Meshlet Clusters: %zu", primitive.meshletClusters.size());
        ImGui::Text("Meshlet Vertex References: %zu", primitive.meshletVertices.size());
        ImGui::Text("Meshlet Triangle Indices: %zu", primitive.meshletTriangles.size());
        ImGui::Text("Meshlet LOD Levels: %zu", primitive.meshletLodLevels.size());
        ImGui::Text("Meshlet LOD Groups: %zu", primitive.meshletLodGroups.size());
        ImGui::Text("Meshlet LOD Clusters: %zu", primitive.meshletLodClusters.size());
        ImGui::Text("Meshlet LOD Vertex References: %zu", primitive.meshletLodVertices.size());
        ImGui::Text("Meshlet LOD Triangle Indices: %zu", primitive.meshletLodTriangles.size());
        if (primitive.localBounds.valid) {
            ImGui::Text("Bounds min: %s", scene::formatVec3(primitive.localBounds.min).c_str());
            ImGui::Text("Bounds max: %s", scene::formatVec3(primitive.localBounds.max).c_str());
        }
        break;
    }
    case SceneSelectionType::Material: {
        // The editable material section is shared with node/mesh selection above.
        break;
    }
    case SceneSelectionType::Camera: {
        if (static_cast<size_t>(sceneSelection_.index) >= scene_.cameras().size()) {
            ImGui::TextDisabled("Camera render snapshot is unavailable; properties are read-only.");
            break;
        }
        const scene::RenderCamera& camera = scene_.cameras()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::TextUnformatted("Derived camera pose (read-only)");
        ImGui::Text("Eye: %s", scene::formatVec3(camera.eye).c_str());
        ImGui::Text("Center: %s", scene::formatVec3(camera.center).c_str());
        ImGui::Text("Up: %s", scene::formatVec3(camera.up).c_str());
        if (ImGui::Button("Use as Viewport Camera")) {
            applySceneCamera(camera);
        }
        if (!selectedObject || !selectedObject.hasComponent<scene::CameraComponent>()) {
            ImGui::TextDisabled("The render snapshot has no editable CameraComponent owner.");
        }
        break;
    }
    case SceneSelectionType::Light: {
        if (static_cast<size_t>(sceneSelection_.index) >= scene_.lights().size()) {
            ImGui::TextDisabled("Light render snapshot is unavailable; properties are read-only.");
            break;
        }
        const scene::RenderLight& light = scene_.lights()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::TextUnformatted("Derived light pose (read-only)");
        ImGui::Text(
            "World position: %.3f, %.3f, %.3f",
            light.worldMatrix.a03,
            light.worldMatrix.a13,
            light.worldMatrix.a23);
        if (!selectedObject || !selectedObject.hasComponent<scene::LightComponent>()) {
            ImGui::TextDisabled("The render snapshot has no editable LightComponent owner.");
        }
        break;
    }
    case SceneSelectionType::Texture: {
        if (static_cast<size_t>(sceneSelection_.index) >= scene_.textures().size()) {
            break;
        }
        const scene::RenderTexture& texture = scene_.textures()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::Text("Texture: %s", texture.name.c_str());
        ImGui::Separator();
        ImGui::Text("Image: %d", texture.imageIndex);
        ImGui::Text("Sampler: %d", texture.samplerIndex);
        break;
    }
    case SceneSelectionType::Image: {
        if (static_cast<size_t>(sceneSelection_.index) >= scene_.images().size()) {
            break;
        }
        const scene::RenderImage& image = scene_.images()[static_cast<size_t>(sceneSelection_.index)];
        ImGui::Text("Image: %s", image.name.c_str());
        ImGui::Separator();
        ImGui::TextWrapped("URI: %s", image.uri.empty() ? "-" : image.uri.c_str());
        ImGui::Text("MIME: %s", image.mimeType.empty() ? "-" : image.mimeType.c_str());
        ImGui::Text("Buffer View: %d", image.bufferView);
        ImGui::Text("Embedded bytes: %zu", image.encodedData.size());
        break;
    }
    case SceneSelectionType::WorldItem:
    case SceneSelectionType::Decal:
    case SceneSelectionType::ShellFur:
    case SceneSelectionType::None:
        break;
    }

    ImGui::End();
}

void EditorApplication::drawStatisticsPanel()
{
    if (!statisticsOpen_) {
        return;
    }
    if (!ImGui::Begin("Statistics", &statisticsOpen_)) {
        ImGui::End();
        return;
    }

    const bool hasGraphMemoryStats = graphExecutor_ != nullptr && graphExecutor_->compiled();
    if (hasGraphMemoryStats) {
        const auto& textureMemory = graphExecutor_->textureMemoryStats();
        drawGraphMemoryStats(textureMemory, "texture", "textures", textureMemory.textureCount,
            textureMemory.transientTextureCount, textureMemory.pinnedTextureCount, textureMemory.eligibleTextureCount,
            textureMemory.aliasedTextureCount, textureMemory.unknownTextureCount);
        const auto& bufferMemory = graphExecutor_->bufferMemoryStats();
        drawGraphMemoryStats(bufferMemory, "buffer", "buffers", bufferMemory.bufferCount,
            bufferMemory.transientBufferCount, bufferMemory.pinnedBufferCount, bufferMemory.eligibleBufferCount,
            bufferMemory.aliasedBufferCount, bufferMemory.unknownBufferCount);
    }

    const scene::Scene* statisticsScene = &scene_;
    if (!statisticsScene->valid()) {
        if (const auto* gpuScene = subsystemHost_.get<render::GPUSceneSubsystem>();
            gpuScene && gpuScene->sourceOverride()) {
            statisticsScene = gpuScene->sourceOverride();
        }
    }
    if (!statisticsScene->valid()) {
        ImGui::TextDisabled("No scene loaded");
        ImGui::End();
        return;
    }

    ImGui::TextDisabled("Geometry streaming details: Profiler / Streaming");
    const scene::SceneStats& stats = statisticsScene->stats();
    if (ImGui::BeginTable("SceneStatisticsTable", 2, ImGuiTableFlags_Borders | ImGuiTableFlags_RowBg)) {
        ImGui::TableSetupColumn("Property", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableSetupColumn("Value", ImGuiTableColumnFlags_WidthFixed, 96.0f * mainScale_);
        ImGui::TableHeadersRow();

        auto addStat = [](const char* label, uint64_t value) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::TextUnformatted(label);
            ImGui::TableSetColumnIndex(1);
            ImGui::Text("%llu", static_cast<unsigned long long>(value));
        };
        addStat("Nodes", statisticsScene->nodes().size());
        addStat("Meshes", stats.meshCount);
        addStat("Render Nodes", stats.renderNodeCount);
        addStat("Render Primitives", stats.primitiveCount);
        addStat("Materials", stats.materialCount);
        addStat("Triangles", stats.triangleCount);
        addStat("Meshlet Clusters", stats.meshletClusterCount);
        addStat("Meshlet Vertex References", stats.meshletVertexReferenceCount);
        addStat("Meshlet Triangle Indices", stats.meshletTriangleIndexCount);
        addStat("Meshlet LOD Levels", stats.meshletLodLevelCount);
        addStat("Meshlet LOD Groups", stats.meshletLodGroupCount);
        addStat("Meshlet LOD Clusters", stats.meshletLodClusterCount);
        addStat("Meshlet LOD Vertex References", stats.meshletLodVertexReferenceCount);
        addStat("Meshlet LOD Triangle Indices", stats.meshletLodTriangleIndexCount);
        addStat("Lights", statisticsScene->lights().size());
        addStat("Textures", stats.textureCount);
        addStat("Images", stats.imageCount);
        ImGui::EndTable();
    }

    const scene::Bounds& bounds = statisticsScene->bounds();
    ImGui::Separator();
    if (bounds.valid) {
        ImGui::Text("Bounds min: %s", scene::formatVec3(bounds.min).c_str());
        ImGui::Text("Bounds max: %s", scene::formatVec3(bounds.max).c_str());
    } else {
        ImGui::TextDisabled("Bounds: unavailable");
    }

    if (ImGui::Button("Copy to Clipboard")) {
        ImGui::LogToClipboard();
        ImGui::LogText("Scene Statistics:\n");
        ImGui::LogText("Nodes: %zu\n", statisticsScene->nodes().size());
        ImGui::LogText("Meshes: %llu\n", static_cast<unsigned long long>(stats.meshCount));
        ImGui::LogText("Render Nodes: %llu\n", static_cast<unsigned long long>(stats.renderNodeCount));
        ImGui::LogText("Render Primitives: %llu\n", static_cast<unsigned long long>(stats.primitiveCount));
        ImGui::LogText("Materials: %llu\n", static_cast<unsigned long long>(stats.materialCount));
        ImGui::LogText("Triangles: %llu\n", static_cast<unsigned long long>(stats.triangleCount));
        ImGui::LogText("Meshlet Clusters: %llu\n", static_cast<unsigned long long>(stats.meshletClusterCount));
        ImGui::LogText(
            "Meshlet Vertex References: %llu\n",
            static_cast<unsigned long long>(stats.meshletVertexReferenceCount));
        ImGui::LogText(
            "Meshlet Triangle Indices: %llu\n",
            static_cast<unsigned long long>(stats.meshletTriangleIndexCount));
        ImGui::LogText("Meshlet LOD Levels: %llu\n", static_cast<unsigned long long>(stats.meshletLodLevelCount));
        ImGui::LogText("Meshlet LOD Groups: %llu\n", static_cast<unsigned long long>(stats.meshletLodGroupCount));
        ImGui::LogText("Meshlet LOD Clusters: %llu\n", static_cast<unsigned long long>(stats.meshletLodClusterCount));
        ImGui::LogText(
            "Meshlet LOD Vertex References: %llu\n",
            static_cast<unsigned long long>(stats.meshletLodVertexReferenceCount));
        ImGui::LogText(
            "Meshlet LOD Triangle Indices: %llu\n",
            static_cast<unsigned long long>(stats.meshletLodTriangleIndexCount));
        ImGui::LogText("Lights: %zu\n", statisticsScene->lights().size());
        ImGui::LogText("Textures: %llu\n", static_cast<unsigned long long>(stats.textureCount));
        ImGui::LogText("Images: %llu\n", static_cast<unsigned long long>(stats.imageCount));
        if (hasGraphMemoryStats) {
            const auto& textureMemory = graphExecutor_->textureMemoryStats();
            logGraphMemoryStats(textureMemory, "texture", "textures", textureMemory.textureCount,
                textureMemory.transientTextureCount, textureMemory.pinnedTextureCount, textureMemory.eligibleTextureCount,
                textureMemory.aliasedTextureCount, textureMemory.unknownTextureCount);
            const auto& bufferMemory = graphExecutor_->bufferMemoryStats();
            logGraphMemoryStats(bufferMemory, "buffer", "buffers", bufferMemory.bufferCount,
                bufferMemory.transientBufferCount, bufferMemory.pinnedBufferCount, bufferMemory.eligibleBufferCount,
                bufferMemory.aliasedBufferCount, bufferMemory.unknownBufferCount);
        }

        ImGui::LogFinish();
    }

    ImGui::End();
}

render::RenderGraphNode* EditorApplication::activePreviewRenderGraphNode()
{
    render::RenderGraphNode* node = findRenderGraphNodeForOutput(renderGraph_, activePreviewOutput_);
    if (node == nullptr) {
        node = findRenderGraphNodeForOutput(renderGraph_, renderGraph_.firstOutputName());
    }
    // Keep the source pass's runtime settings available through FinalBlit.
    if (node != nullptr && node->type == "FinalBlitPass") {
        for (const render::RenderGraphEdge& edge : renderGraph_.edges()) {
            if (edge.dstPass == node->name && edge.dstField == "source") {
                return renderGraph_.findNode(edge.srcPass);
            }
        }
    }
    return node;
}

render::RenderGraphProperties EditorApplication::viewportCameraProperties() const
{
    return {{"camera", viewportView_.cameraProperties()}};
}

void EditorApplication::initializeViewportView()
{
    pendingVisibilityPreviewNodeId_ = 0;
    visibilityPreviewOutput_.clear();
    visibilityPreviewReturnOutput_.clear();
    viewportView_.setCamera(render::ViewCamera{});
    auto properties = renderGraph_.viewProperties();
    if (properties.empty()) {
        // Import legacy graph cameras once. Viewport input never targets a pass.
        for (const auto& node : renderGraph_.nodes()) {
            const auto legacy = effectiveNodeProperties(node);
            if (render::renderGraphUsesLocalView(legacy)) { continue; }
            if (!properties.contains("camera") && legacy.contains("camera")) {
                properties["camera"] = legacy["camera"];
            }
            if (legacy.value("temporalJitter", false) || legacy.value("exportDlssRrGuides", false) ||
                legacy.value("exportUpscalerGuides", false)) { properties["temporalJitter"] = true; }
        }
    }
    viewportView_.setCameraProperties(properties.value("camera", render::RenderGraphProperties::object()));
    viewportView_.setRenderResolution(1920, 1080);
    if (!viewportView_.setRenderResolutionProperties(
            properties.value("renderResolution", render::RenderGraphProperties::object()))) {
        spdlog::warn("Invalid view render resolution; using 1920x1080");
    }
    viewportView_.setTemporalJitter(properties.value("temporalJitter", false));
    viewportView_.setTemporalJitterSuppressed(false);
    viewportView_.cameraCut();
}

void EditorApplication::updateVisibilityPreview(const render::RenderGraphNode& node)
{
    if (node.type != "VisibilityBufferPass") { return; }
    const auto properties = effectiveNodeProperties(node);
    const std::string mode = properties.value("visualization", "meshlet");
    const std::string output = node.name + ".color";
    if (mode == "none" || mode == "off") {
        // Only undo our own preview switch; an explicit output selection wins.
        if (visibilityPreviewOutput_ != output || activePreviewOutput_ != output) { return; }
        std::string restore = visibilityPreviewReturnOutput_;
        if (findRenderGraphNodeForOutput(renderGraph_, restore) == nullptr) {
            restore = renderGraph_.firstOutputName();
        }
        visibilityPreviewOutput_.clear();
        visibilityPreviewReturnOutput_.clear();
        setActivePreviewOutput(std::move(restore));
        return;
    }

    // Changing debug modes keeps the original return target, including custom
    // intermediate previews. Graph edges and the presentation output stay intact.
    const std::string restore = activePreviewOutput_ == visibilityPreviewOutput_
        ? visibilityPreviewReturnOutput_ : activePreviewOutput_;
    setActivePreviewOutput(output);
    visibilityPreviewOutput_ = output;
    visibilityPreviewReturnOutput_ = restore;
}

bool EditorApplication::drawRuntimeSettingsForNode(
    render::RenderGraphNode& node,
    bool hideCameraSettings,
    bool showEmptyMessage)
{
    std::unique_ptr<render::RenderGraphPass> pass = render::createRenderGraphPass(node.type);
    if (pass == nullptr) {
        if (showEmptyMessage) {
            ImGui::TextDisabled("No runtime settings for this pass.");
        }
        return false;
    }

    const auto effective = effectiveNodeProperties(node);
    pass->setProperties(effective);
    std::vector<render::RenderGraphRuntimeSetting> settings = pass->runtimeSettings();
    if (node.type == "VisibilityBufferDeferredPass") {
        for (const auto& edge : renderGraph_.edges()) {
            if (edge.dstPass != node.name || edge.dstField != "shadow") { continue; }
            const auto* source = renderGraph_.findNode(edge.srcPass);
            if (source != nullptr && (source->type == "RayTracedShadowPass" || source->type == "ScreenSpaceShadowPass")) {
                auto shadowPass = render::createRenderGraphPass(source->type);
                const auto shadowSettings = shadowPass->runtimeSettings();
                std::erase_if(settings, [&](const auto& setting) {
                    return std::any_of(shadowSettings.begin(), shadowSettings.end(),
                        [&](const auto& shadowSetting) { return setting.key == shadowSetting.key; });
                });
                ImGui::TextWrapped("Shadow controls: %s", source->name.c_str());
            }
            break;
        }
    }
    hideCameraSettings = hideCameraSettings || !render::renderGraphUsesLocalView(effective);
    if (!hasVisibleRuntimeSettings(settings, hideCameraSettings)) {
        if (showEmptyMessage) {
            ImGui::TextDisabled("No runtime settings for this pass.");
        }
        return false;
    }

    std::string shadowLightStatus;
    for (auto& setting : settings) {
        if (setting.key != "shadowLightIndex") { continue; }
        const scene::Scene* source = renderWorld_.scene();
        if (graphExecutor_ != nullptr && graphExecutor_->subsystemHost() != nullptr) {
            const auto* gpuScene = graphExecutor_->subsystemHost()->get<render::GPUSceneSubsystem>();
            if (gpuScene != nullptr && gpuScene->sourceOverride() != nullptr) { source = gpuScene->sourceOverride(); }
        }
        const auto lighting = render::resolveSceneLighting(source, &renderWorld_);
        const auto lights = render::buildScreenSpaceShadowLightRecords(source, lighting,
            render::resolveWorldEnvironment(source, &renderWorld_));
        const auto slotLabel = [&](uint32_t slot) {
            const auto& light = lights[slot];
            if (light.isCelestial) { return std::string(slot == 0 ? "Sun" : "Moon"); }
            std::string label = "Local slot " + std::to_string(slot - environment::kCelestialLightCount) + " - " +
                (light.local.directionType[3] < 1.5f ? "Point" : "Spot");
            const size_t nativeCount = source != nullptr ? source->lights().size() : 0;
            const size_t localSlot = slot - environment::kCelestialLightCount;
            if (localSlot >= nativeCount && localSlot - nativeCount < lighting.lights.size()) {
                label += " - " + lighting.lights[localSlot - nativeCount].name;
            }
            return label;
        };
        const uint32_t automatic = render::selectScreenSpaceShadowLight(lights, -1);
        const int requested = intValueOr(runtimeSettingValue(node, setting), -1);
        const uint32_t selected = render::selectScreenSpaceShadowLight(lights, requested);
        setting.type = render::RenderGraphRuntimeSettingType::Enum;
        setting.label = "Shadow Light";
        setting.options = {{automatic == UINT32_MAX ? "Auto (-1): no active light"
            : "Auto (-1): " + slotLabel(automatic), -1}};
        for (uint32_t i = 0; i < lights.size(); ++i) {
            if (lights[i].enabled) { setting.options.push_back({slotLabel(i), i}); }
        }
        shadowLightStatus = selected == UINT32_MAX ? "No active shadow light." : "Resolved: " + slotLabel(selected);
        if (requested >= 0 && selected != static_cast<uint32_t>(requested)) {
            shadowLightStatus = "Slot " + std::to_string(requested) + " is unavailable; using Auto. " + shadowLightStatus;
        }
    }

    render::RenderGraphProperties runtimeProperties = node.runtimeProperties.is_object()
        ? node.runtimeProperties
        : render::RenderGraphProperties::object();
    bool changed = false;
    bool invalidateHistory = false;
    bool rebuildGraph = false;
    bool cameraChanged = false;
    bool visibilityChanged = false;
    ImGui::PushID(static_cast<int>(node.id));
    for (const render::RenderGraphRuntimeSetting& setting : settings) {
        if (hideCameraSettings && isCameraRuntimeSetting(setting)) {
            continue;
        }

        ImGui::PushID(setting.key.c_str());
        render::RenderGraphProperties newValue;
        if (drawRuntimeSettingControl(setting, runtimeSettingValue(node, setting), newValue)) {
            setNestedProperty(runtimeProperties, setting.key, std::move(newValue));
            changed = true;
            visibilityChanged = visibilityChanged || (node.type == "VisibilityBufferPass" && setting.key == "visualization");
            invalidateHistory = invalidateHistory || setting.invalidateHistory;
            rebuildGraph = rebuildGraph || setting.rebuildGraph;
            cameraChanged = cameraChanged || isCameraRuntimeSetting(setting);
        }
        if (setting.key == "shadowLightIndex" && !shadowLightStatus.empty()) {
            ImGui::TextWrapped("%s", shadowLightStatus.c_str());
        }
        ImGui::PopID();
    }
    if (node.type == "VolumetricCloudViewPass" && scene_.valid() &&
        scene_.worldEnvironment().source == environment::EnvironmentSource::PhysicalAtmosphere &&
        ImGui::TreeNodeEx("Scene cloud settings", ImGuiTreeNodeFlags_DefaultOpen)) {
        const auto& current = scene_.worldEnvironment();
        auto weather = current.weather;
        if (drawCloudControls(weather, current.atmosphere)) {
            auto world = current;
            world.weather = weather;
            applyWorldEnvironmentEdit(std::move(world));
        }
        ImGui::TreePop();
    }
    ImGui::PopID();

    if (changed) {
        renderGraph_.setNodeRuntimeProperties(node.id, std::move(runtimeProperties));
        if (cameraChanged) {
            // Explicit local views retain their legacy per-node settings.
            invalidateHistory = true;
        }
        if (invalidateHistory) {
            historyResources_.invalidateAll();
        }
        if (rebuildGraph) {
            renderGraph_.markDirty();
            viewportPreviewValid_ = false;
        }
        if (graphExecutor_ != nullptr && !renderGraph_.dirty()) {
            graphExecutor_->syncRuntimeProperties(renderGraph_);
        }
        viewportPreviewNeedsRender_ = true;
        renderGraphStatus_ = "Updated runtime setting";
        if (visibilityChanged) { pendingVisibilityPreviewNodeId_ = node.id; }
    }

    return true;
}

void EditorApplication::drawCameraControls()
{
    render::RenderGraphProperties properties = viewportCameraProperties();
    ensureCameraProperties(properties, scene_.bounds());
    render::RenderGraphProperties& camera = properties["camera"];

    bool changed = false;
    const float labelWidth = 64.0f * mainScale_;

    if (ImGui::CollapsingHeader("Projection", ImGuiTreeNodeFlags_DefaultOpen)) {
        std::string projection = camera["projection"].get<std::string>();
        int projectionType = projection == "orthographic" ? 1 : 0;

        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Type");
        ImGui::SameLine(labelWidth);
        if (ImGui::RadioButton("Perspective", projectionType == 0)) {
            projectionType = 0;
            changed = true;
        }
        ImGui::SameLine();
        if (ImGui::RadioButton("Orthographic", projectionType == 1)) {
            projectionType = 1;
            changed = true;
        }

        float fovDegrees = camera["fovDegrees"].get<float>();
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("FOV");
        ImGui::SameLine(labelWidth);
        ImGui::PushItemWidth(-1.0f);
        if (ImGui::SliderFloat("##CameraFOV", &fovDegrees, 1.0f, 120.0f, "%.1f")) {
            camera["fovDegrees"] = std::clamp(fovDegrees, 1.0f, 120.0f);
            changed = true;
        }
        ImGui::PopItemWidth();

        float zClip[2] = {
            camera["znear"].get<float>(),
            camera["zfar"].get<float>(),
        };
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Z-Clip");
        ImGui::SameLine(labelWidth);
        ImGui::PushItemWidth(-1.0f);
        if (ImGui::InputFloat2("##CameraZClip", zClip, "%.6f")) {
            zClip[0] = std::max(zClip[0], 0.0001f);
            zClip[1] = std::max(zClip[1], zClip[0] + 0.0001f);
            camera["znear"] = zClip[0];
            camera["zfar"] = zClip[1];
            changed = true;
        }
        ImGui::PopItemWidth();

        camera["projection"] = projectionType == 1 ? "orthographic" : "perspective";
    }

    if (ImGui::CollapsingHeader("Position", ImGuiTreeNodeFlags_DefaultOpen)) {
        float eye[3] = {};
        float center[3] = {};
        float up[3] = {};
        readVec3Property(camera, "eye", eye);
        readVec3Property(camera, "center", center);
        readVec3Property(camera, "up", up);

        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Eye");
        ImGui::SameLine(labelWidth);
        ImGui::PushItemWidth(-1.0f);
        if (ImGui::InputFloat3("##CameraEye", eye, "%.6f")) {
            storeVec3Property(camera, "eye", eye);
            changed = true;
        }
        ImGui::PopItemWidth();

        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Center");
        ImGui::SameLine(labelWidth);
        ImGui::PushItemWidth(-1.0f);
        if (ImGui::InputFloat3("##CameraCenter", center, "%.6f")) {
            storeVec3Property(camera, "center", center);
            changed = true;
        }
        ImGui::PopItemWidth();

        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Up");
        ImGui::SameLine(labelWidth);
        ImGui::PushItemWidth(-1.0f);
        if (ImGui::InputFloat3("##CameraUp", up, "%.6f")) {
            storeVec3Property(camera, "up", up);
            changed = true;
        }
        ImGui::PopItemWidth();
    }

    if (changed) {
        applyViewportCameraProperties(std::move(properties), "Updated render camera");
    }
}

void EditorApplication::applyWorldEnvironmentEdit(environment::WorldEnvironment world)
{
    const bool removedVolume = world.volumetricFog.localVolumes.size() <
        scene_.worldEnvironment().volumetricFog.localVolumes.size();
    if (!environment::validWorldEnvironment(world)) {
        renderGraphStatus_ = "World environment edit rejected: invalid clock, location, medium or weather; "
            "active clouds must fit inside the atmosphere. Previous values were preserved.";
    } else if (scene_.setWorldEnvironment(std::move(world))) {
        if (removedVolume) { discardRemovedWorldItemEdits(); }
        renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
        sceneNonTransformDirty_ = true;
        updateSceneDirtyState();
        viewportPreviewNeedsRender_ = true;
        renderGraphStatus_ = "Updated world environment";
    }
}

void EditorApplication::drawEnvironmentControls()
{
    render::EnvironmentSettings environment = renderWorld_.environment();
    bool changed = false;
    ImGui::TextUnformatted("Environment");
    ImGui::PushID("SceneEnvironment");

    auto celestialEnvironment = scene_.worldEnvironment();
    bool celestialChanged = false;
    int sourceIndex = celestialEnvironment.source == environment::EnvironmentSource::PhysicalAtmosphere ? 1 : 0;
    ImGui::BeginDisabled(!scene_.valid());
    if (ImGui::Combo("Source", &sourceIndex, "HDRI\0Physical atmosphere\0")) {
        celestialEnvironment.source = sourceIndex == 1
            ? environment::EnvironmentSource::PhysicalAtmosphere : environment::EnvironmentSource::HDRI;
        auto& weather = celestialEnvironment.weather;
        const float atmosphereHeight = celestialEnvironment.atmosphere.topRadiusKm -
            celestialEnvironment.atmosphere.bottomRadiusKm;
        if (sourceIndex == 1 && weather.cloudEnabled && weather.cloudCoverage > 0.0f &&
            weather.cloudDensity > 0.0f && weather.cloudExtinctionPerKm > 0.0f &&
            weather.cloudTopAltitudeKm > atmosphereHeight) {
            weather.cloudTopAltitudeKm = atmosphereHeight;
            weather.cloudBaseAltitudeKm = std::min(weather.cloudBaseAltitudeKm,
                std::nextafter(atmosphereHeight, 0.0f));
        }
        celestialChanged = true;
    }
    ImGui::EndDisabled();
    const bool physicalAtmosphere = celestialEnvironment.source == environment::EnvironmentSource::PhysicalAtmosphere;

    if (!physicalAtmosphere) {
        if (ImGui::Checkbox("HDRI lighting enabled", &environment.enabled)) {
            changed = true;
        }
        ImGui::SameLine();
    }
    if (ImGui::Checkbox("Background visible", &environment.visible)) {
        changed = true;
    }

    if (!physicalAtmosphere) {
        ensureDiscoveredEnvironmentPaths();
        if (environmentPathBufferSynced_ != environment.path) {
            const std::string displayPath = environment.path.empty()
                ? std::string()
                : displayPathForProperty(environment.path);
            copyToBuffer(displayPath, environmentPathBuffer_, sizeof(environmentPathBuffer_));
            environmentPathBufferSynced_ = environment.path;
        }

        const std::string presetPreview = environment.path.empty()
            ? std::string("(Procedural sky)")
            : environment.path.filename().string();
        if (ImGui::BeginCombo("HDRI preset", presetPreview.c_str())) {
            if (ImGui::Selectable("(Procedural sky)", environment.path.empty())) {
                clearEnvironmentPath();
                ImGui::EndCombo();
                ImGui::PopID();
                return;
            }
            for (const std::filesystem::path& candidate : discoveredEnvironmentPaths_) {
                const std::string label = displayPathForProperty(candidate);
                std::error_code eqError;
                const bool selected = !environment.path.empty() &&
                    (candidate == environment.path ||
                        std::filesystem::equivalent(candidate, environment.path, eqError));
                if (ImGui::Selectable(label.c_str(), selected)) {
                    setEnvironmentPath(candidate);
                    ImGui::EndCombo();
                    ImGui::PopID();
                    return;
                }
            }
            ImGui::EndCombo();
        }

        ImGui::PushItemWidth(-1.0f);
        const bool submittedPath = ImGui::InputTextWithHint(
            "##HDRIPathInput",
            "Drop or enter .exr / .hdr path...",
            environmentPathBuffer_,
            sizeof(environmentPathBuffer_),
            ImGuiInputTextFlags_EnterReturnsTrue);
        ImGui::PopItemWidth();
        if (submittedPath) {
            const std::string entered(environmentPathBuffer_);
            if (entered.empty()) {
                clearEnvironmentPath();
            } else {
                setEnvironmentPath(std::filesystem::path(entered));
            }
            ImGui::PopID();
            return;
        }
        if (ImGui::Button("Browse...")) {
            chooseEnvironmentFile();
            ImGui::PopID();
            return;
        }
        ImGui::SameLine();
        if (ImGui::Button("Load")) {
            const std::string entered(environmentPathBuffer_);
            if (entered.empty()) {
                clearEnvironmentPath();
            } else {
                setEnvironmentPath(std::filesystem::path(entered));
            }
            ImGui::PopID();
            return;
        }
        ImGui::SameLine();
        ImGui::BeginDisabled(environment.path.empty());
        if (ImGui::Button("Reload")) {
            reloadEnvironmentMap();
        }
        ImGui::SameLine();
        if (ImGui::Button("Clear")) {
            clearEnvironmentPath();
            ImGui::EndDisabled();
            ImGui::PopID();
            return;
        }
        ImGui::EndDisabled();

        if (const auto* envSubsystem = subsystemHost_.get<render::EnvironmentLightingSubsystem>()) {
            const auto& snap = envSubsystem->snapshot();
            if (snap.status == render::EnvironmentLightingStatus::Loading) {
                ImGui::TextColored(ImVec4(0.95f, 0.80f, 0.30f, 1.0f), "Status: Loading HDRI...");
            } else if (snap.status == render::EnvironmentLightingStatus::Degraded && !snap.error.empty()) {
                ImGui::TextColored(ImVec4(0.95f, 0.35f, 0.35f, 1.0f), "Error: %s", snap.error.c_str());
            } else if (snap.mapAvailable) {
                ImGui::TextDisabled("Status: Ready (%ux%u)", snap.width, snap.height);
            } else {
                ImGui::TextDisabled("Status: Procedural sky");
            }
        }

        static constexpr std::array<std::pair<const char*, render::ColorSpaceDesc>, 5> kEnvironmentColorSpaces{{
            {"Linear Rec.709 (D65)", render::kLinearRec709},
            {"ACEScg (AP1 D60)", render::kACEScg},
            {"sRGB (LDR)", render::ksRGB},
            {"Linear Rec.2020 (D65)", {render::ColorPrimaries::Rec2020, render::WhitePoint::D65, render::TransferFunction::Linear}},
            {"Linear AP0 (ACES)", {render::ColorPrimaries::ACESAP0, render::WhitePoint::ACESD60, render::TransferFunction::Linear}},
        }};
        int colorSpaceIndex = 0;
        for (size_t i = 0; i < kEnvironmentColorSpaces.size(); ++i) {
            if (environment.sourceColorSpace == kEnvironmentColorSpaces[i].second) {
                colorSpaceIndex = static_cast<int>(i);
                break;
            }
        }
        if (ImGui::BeginCombo("Color space", kEnvironmentColorSpaces[colorSpaceIndex].first)) {
            for (size_t i = 0; i < kEnvironmentColorSpaces.size(); ++i) {
                const bool selected = static_cast<int>(i) == colorSpaceIndex;
                if (ImGui::Selectable(kEnvironmentColorSpaces[i].first, selected)) {
                    environment.sourceColorSpace = kEnvironmentColorSpaces[i].second;
                    environment.sourceColorSpaceExplicit = true;
                    changed = true;
                }
            }
            ImGui::EndCombo();
        }

        ImGui::PushItemWidth(-1.0f);
        const float dragSpeed = std::max(environment.intensity * 0.01f, 0.01f);
        if (ImGui::DragFloat("HDRI intensity", &environment.intensity, dragSpeed, 0.0f, 100000.0f, "%.3f",
                ImGuiSliderFlags_AlwaysClamp)) {
            environment.intensity = std::max(environment.intensity, 0.0f);
            changed = true;
        }
        float rotationWrapped = std::fmod(environment.rotationDegrees, 360.0f);
        if (rotationWrapped < 0.0f) { rotationWrapped += 360.0f; }
        if (ImGui::SliderFloat("HDRI rotation", &rotationWrapped, 0.0f, 360.0f, "%.1f deg")) {
            environment.rotationDegrees = rotationWrapped;
            changed = true;
        }
        ImGui::PopItemWidth();
    }
    ImGui::BeginDisabled(!scene_.valid());
    if (ImGui::TreeNode("Astronomy and clock")) {
        int astronomyMode = static_cast<int>(celestialEnvironment.astronomy.mode);
        if (ImGui::Combo("Celestial mode", &astronomyMode, "Manual\0Simplified day cycle\0Astronomical\0")) {
            celestialEnvironment.astronomy.mode = static_cast<environment::AstronomyMode>(astronomyMode);
            celestialChanged = true;
        }
        celestialChanged |= ImGui::InputDouble("Start UTC Julian date", &celestialEnvironment.time.julianDateUTC,
            0.01, 1.0, "%.8f");
        celestialChanged |= ImGui::Checkbox("Clock paused", &celestialEnvironment.time.paused);
        const double minimumTimeScale = -1e9, maximumTimeScale = 1e9;
        celestialChanged |= ImGui::DragScalar("Sim seconds / real second", ImGuiDataType_Double,
            &celestialEnvironment.time.timeScale, 1.0f, &minimumTimeScale, &maximumTimeScale, "%.3f",
            ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::InputDouble("Latitude (north degrees)", &celestialEnvironment.astronomy.latitudeDegrees,
            0.1, 1.0, "%.6f");
        celestialChanged |= ImGui::InputDouble("Longitude (east degrees)", &celestialEnvironment.astronomy.longitudeDegrees,
            0.1, 1.0, "%.6f");
        celestialChanged |= ImGui::SliderFloat("Lunar albedo", &celestialEnvironment.astronomy.moonAlbedo,
            0.0f, 1.0f, "%.3f");
        const auto evaluated = renderWorld_.environmentSnapshot();
        ImGui::Text("Runtime UTC JD: %.8f", evaluated.evaluatedAstronomy.julianDateUTC);
        if (ImGui::Button("Use runtime UTC as start")) {
            celestialEnvironment.time.julianDateUTC = evaluated.evaluatedAstronomy.julianDateUTC;
            celestialChanged = true;
        }
        if (evaluated.evaluatedAstronomy.automatic) {
            ImGui::Text("Moon illuminated: %.1f%%; phase angle: %.2f deg",
                100.0f * evaluated.evaluatedAstronomy.moonIlluminatedFraction,
                57.295779513f * evaluated.evaluatedAstronomy.moonPhaseAngleRadians);
            ImGui::Text("Moon distance: %.1f km; integrated phase: %.4f",
                evaluated.evaluatedAstronomy.moonDistanceKm, evaluated.evaluatedAstronomy.moonLambertPhase);
        }
        ImGui::TextUnformatted("World frame: X east, Y up, Z north. UTC date range: 1900-2100.");
        ImGui::TreePop();
    }
    const bool automaticCelestial = celestialEnvironment.astronomy.mode != environment::AstronomyMode::Manual;
    for (auto entry : {std::pair{"Sun", &celestialEnvironment.sun},
                      std::pair{"Moon", &celestialEnvironment.moon}}) {
        auto& light = *entry.second;
        if (ImGui::TreeNode(entry.first)) {
            celestialChanged |= ImGui::Checkbox("Enabled", &light.enabled);
            if (physicalAtmosphere) {
                celestialChanged |= ImGui::Checkbox("Cast shadows on atmosphere", &light.castShadowsOnAtmosphere);
            }
            const bool automaticMoon = automaticCelestial && entry.second == &celestialEnvironment.moon;
            if (automaticMoon) {
                ImGui::TextUnformatted("Moon spectrum and flux follow solar irradiance, lunar albedo and phase.");
            } else if (physicalAtmosphere) {
                float irradiance[] = {light.topOfAtmosphereIrradiance.x,
                    light.topOfAtmosphereIrradiance.y, light.topOfAtmosphereIrradiance.z};
                if (ImGui::DragFloat3("TOA irradiance (W/m2/nm)", irradiance, 0.01f,
                        0.0f, 100.0f, "%.5f", ImGuiSliderFlags_AlwaysClamp)) {
                    light.topOfAtmosphereIrradiance = float3(irradiance[0], irradiance[1], irradiance[2]);
                    celestialChanged = true;
                }
                ImGui::TextUnformatted("Spectral samples: 680, 550, 440 nm");
            } else {
                float color[] = {light.color.x, light.color.y, light.color.z};
                if (ImGui::ColorEdit3("Linear Rec.709 color", color, ImGuiColorEditFlags_Float)) {
                    light.color = float3(color[0], color[1], color[2]);
                    celestialChanged = true;
                }
                celestialChanged |= ImGui::DragFloat("Illuminance (lux)", &light.illuminance,
                    0.1f, 0.0f, 1e12f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
            }
            ImGui::BeginDisabled(automaticCelestial);
            float direction[] = {light.direction.x, light.direction.y, light.direction.z};
            if (ImGui::DragFloat3("Emission direction", direction, 0.01f)) {
                light.direction = float3(direction[0], direction[1], direction[2]);
                celestialChanged = true;
            }
            float radiusDegrees = light.angularRadius * 57.295779513f;
            if (ImGui::SliderFloat("Angular radius (deg)", &radiusDegrees, 0.0f, 10.0f)) {
                light.angularRadius = radiusDegrees / 57.295779513f;
                celestialChanged = true;
            }
            ImGui::EndDisabled();
            if (automaticCelestial) {
                const auto evaluated = renderWorld_.environmentSnapshot();
                const auto& evaluatedLight = evaluated.celestial[entry.second == &celestialEnvironment.sun ? 0 : 1];
                ImGui::Text("Evaluated direction: %.4f, %.4f, %.4f", evaluatedLight.direction.x,
                    evaluatedLight.direction.y, evaluatedLight.direction.z);
                ImGui::Text("Evaluated radius: %.4f deg", evaluatedLight.angularRadius * 57.295779513f);
            }
            ImGui::TreePop();
        }
    }
    if (physicalAtmosphere && ImGui::TreeNode("Weather and clouds")) {
        auto& weather = celestialEnvironment.weather;
        celestialChanged |= drawCloudControls(celestialEnvironment.weather, celestialEnvironment.atmosphere);
        celestialChanged |= ImGui::DragFloat("Aerosol density", &weather.aerosolDensity,
            0.01f, 0.0f, 100.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::SliderFloat("Humidity", &weather.humidity, 0.0f, 1.0f, "%.3f");
        celestialChanged |= ImGui::SliderFloat("Precipitation state", &weather.precipitation, 0.0f, 1.0f, "%.3f");
        ImGui::TreePop();
    }
    if (ImGui::TreeNode("Volumetric fog")) {
        auto& fog = celestialEnvironment.volumetricFog;
        celestialChanged |= ImGui::Checkbox("Enabled", &fog.enabled);
        celestialChanged |= ImGui::DragFloat("Fog height (m)", &fog.heightMeters, 0.1f);
        celestialChanged |= ImGui::DragFloat("Density", &fog.density, 0.005f, 0.0f, 10.0f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::DragFloat("Height falloff", &fog.heightFalloff, 0.005f, 0.0f, 2.0f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
        if (ImGui::TreeNode("Second height layer")) {
            celestialChanged |= ImGui::DragFloat("Height offset (m)", &fog.secondHeightOffsetMeters, 0.1f);
            celestialChanged |= ImGui::DragFloat("Density", &fog.secondDensity, 0.005f, 0.0f, 10.0f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
            celestialChanged |= ImGui::DragFloat("Height falloff", &fog.secondHeightFalloff, 0.005f, 0.0f, 2.0f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::TreePop();
        }
        celestialChanged |= ImGui::ColorEdit3("Albedo", &fog.albedo.x, ImGuiColorEditFlags_Float);
        celestialChanged |= ImGui::ColorEdit3("Emissive", &fog.emissive.x, ImGuiColorEditFlags_Float | ImGuiColorEditFlags_HDR);
        celestialChanged |= ImGui::InputFloat("Extinction scale", &fog.extinctionScale);
        celestialChanged |= ImGui::SliderFloat("Scattering distribution", &fog.scatteringDistribution, -0.99f, 0.99f);
        celestialChanged |= ImGui::InputFloat("Sun scattering intensity", &fog.directionalScatteringIntensity);
        celestialChanged |= ImGui::InputFloat("Sky scattering intensity (without Lumen)", &fog.skyLightVolumetricScatteringIntensity);
        celestialChanged |= ImGui::DragFloat("Sky occlusion distance (m)", &fog.skyOcclusionMaxDistanceMeters,
            0.1f, 0.02f, 30.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::InputFloat("View distance (m)", &fog.distanceMeters);
        celestialChanged |= ImGui::InputFloat("Start distance (m)", &fog.startDistanceMeters);
        celestialChanged |= ImGui::InputFloat("Near fade distance (m)", &fog.nearFadeInDistanceMeters);
        if (ImGui::TreeNode("Local fog volumes")) {
            ImGui::TextWrapped("Enable local fog volumes on the Volumetric Fog render pass to inject these spheres.");
            if (ImGui::Button("Add volume")) {
                fog.localVolumes.emplace_back();
                celestialChanged = true;
            }
            for (size_t index = 0; index < fog.localVolumes.size(); ++index) {
                auto& volume = fog.localVolumes[index];
                ImGui::PushID(static_cast<int>(index));
                const bool open = ImGui::TreeNode("volume", "Volume %zu", index + 1);
                if (open) {
                    celestialChanged |= drawFogVolumeProperties(volume);
                    const bool remove = ImGui::Button("Remove volume");
                    ImGui::TreePop();
                    if (remove) {
                        fog.localVolumes.erase(fog.localVolumes.begin() + index);
                        celestialChanged = true;
                        ImGui::PopID();
                        break;
                    }
                }
                ImGui::PopID();
            }
            ImGui::TreePop();
        }
        ImGui::TreePop();
    }
    if (physicalAtmosphere && ImGui::TreeNode("Atmosphere")) {
        auto& atmosphere = celestialEnvironment.atmosphere;
        const auto editSpectrum = [&](const char* label, float3& value, float maximum) {
            float components[] = {value.x, value.y, value.z};
            if (ImGui::DragFloat3(label, components, 0.0001f, 0.0f, maximum,
                    "%.6f", ImGuiSliderFlags_AlwaysClamp)) {
                value = float3(components[0], components[1], components[2]);
                celestialChanged = true;
            }
        };
        celestialChanged |= ImGui::InputScalarN("Planet center (m)", ImGuiDataType_Double,
            atmosphere.planetCenter.data(), 3, nullptr, nullptr, "%.3f");
        celestialChanged |= ImGui::DragFloat("Ground radius (km)", &atmosphere.bottomRadiusKm,
            1.0f, 1.0f, 1e8f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::DragFloat("Atmosphere top radius (km)", &atmosphere.topRadiusKm,
            1.0f, 1.0f, 1e8f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::DragFloat("Rayleigh scale height (km)", &atmosphere.rayleighScaleHeightKm,
            0.1f, 0.001f, 1e5f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::DragFloat("Mie scale height (km)", &atmosphere.mieScaleHeightKm,
            0.01f, 0.001f, 1e5f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::SliderFloat("Mie anisotropy", &atmosphere.mieAnisotropy, -0.99f, 0.99f, "%.3f");
        editSpectrum("Ground albedo", atmosphere.groundAlbedo, 1.0f);
        celestialChanged |= ImGui::DragFloat("Aerial perspective start depth (km)", &atmosphere.aerialPerspectiveStartDepthKm,
            0.001f, 0.0f, 1e6f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        celestialChanged |= ImGui::DragFloat("Aerial LUT range (km)", &atmosphere.maxAerialDistanceKm,
            1.0f, 0.001f, 1e6f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        if (ImGui::TreeNode("Spectral coefficients")) {
            ImGui::TextUnformatted("680, 550, 440 nm; coefficients in km^-1");
            editSpectrum("Rayleigh scattering", atmosphere.rayleighScattering, 1000.0f);
            editSpectrum("Mie scattering", atmosphere.mieScattering, 1000.0f);
            editSpectrum("Mie extinction", atmosphere.mieExtinction, 1000.0f);
            editSpectrum("Ozone absorption", atmosphere.ozoneAbsorption, 1000.0f);
            celestialChanged |= ImGui::DragFloat("Ozone center (km)", &atmosphere.ozoneCenterAltitudeKm,
                0.1f, 0.0f, 1e5f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
            celestialChanged |= ImGui::DragFloat("Ozone half width (km)", &atmosphere.ozoneWidthKm,
                0.1f, 0.001f, 1e5f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
            ImGui::TreePop();
        }
        ImGui::TreePop();
    }
    if (celestialChanged) { applyWorldEnvironmentEdit(std::move(celestialEnvironment)); }
    if (renderGraphStatus_.starts_with("World environment edit rejected:")) {
        ImGui::TextWrapped("%s", renderGraphStatus_.c_str());
    }
    ImGui::EndDisabled();
    ImGui::PopID();

    if (!changed) {
        return;
    }
    beginEnvironmentEdit();
    renderWorld_.setEnvironment(environment);
    if (scene_.valid()) {
        if (scene_.setEnvironment(environment)) {
            sceneNonTransformDirty_ = true;
            updateSceneDirtyState();
        }
    }
    environmentUserEdited_ = true;
    environmentFromSample_ = false;
    preserveSampleEnvironmentForNextSceneLoad_ = false;
    viewportPreviewNeedsRender_ = true;
    renderGraphStatus_ = "Updated scene environment";
}

bool EditorApplication::drawIESProfileControls(scene::PunctualLight& light)
{
    ImGui::PushID("IESProfile");
    ImGui::TextUnformatted("IES Profile");
    bool changed = false;
    if (ImGui::Button("Load .ies...")) {
        std::string error;
        const auto initialPath = light.iesProfile ? light.iesProfile->sourcePath : scene_.documentPath().parent_path();
        const auto path = openAssetFileDialog(window_, initialPath, AssetFilePurpose::IESProfile, error);
        if (!path.empty()) {
            if (auto profile = scene::loadIESProfile(path, error)) {
                light.iesProfile = std::move(profile);
                if (light.properties.type == "point" && length(light.direction) < 0.000001f) {
                    light.direction = float3(0.0f, -1.0f, 0.0f);
                }
                changed = true;
            }
        }
        if (!error.empty()) { sceneStatus_ = std::move(error); }
    }
    if (light.iesProfile) {
        ImGui::SameLine();
        if (ImGui::Button("Clear profile")) {
            light.iesProfile.reset();
            light.useIESIntensity = false;
            light.iesRollDegrees = 0.0f;
            changed = true;
        }
    }
    if (light.iesProfile) {
        const auto& path = light.iesProfile->sourcePath;
        const auto filename = path.filename().u8string();
        const auto sourcePath = path.u8string();
        ImGui::TextWrapped("%s", reinterpret_cast<const char*>(filename.c_str()));
        ImGui::SetItemTooltip("%s", reinterpret_cast<const char*>(sourcePath.c_str()));
        ImGui::Text("Measured peak: %.3g cd", light.iesProfile->peakCandela);
        changed |= ImGui::Checkbox("Use measured peak", &light.useIESIntensity);
        ImGui::SetItemTooltip("Use the peak candela from the IES file. The spot cone still limits the beam.");
        changed |= ImGui::DragFloat("Profile roll (deg)", &light.iesRollDegrees, 0.5f);
    }
    ImGui::PopID();
    return changed;
}

void EditorApplication::drawLightingControls()
{
    ImGui::TextUnformatted("Physical Lighting (metres)");
    ImGui::BeginDisabled(!scene_.valid());
    ImGui::PushID("WorldLighting");
    const auto& originalLighting = scene_.lighting();
    auto lighting = originalLighting;
    auto& exposure = lighting.autoExposure;
    const bool hasExposurePass = std::any_of(renderGraph_.nodes().begin(), renderGraph_.nodes().end(),
        [](const auto& node) { return node.type == "AutoExposurePass"; });
    ImGui::BeginDisabled(!hasExposurePass);
    bool changed = ImGui::Checkbox("Auto Exposure (Histogram)", &exposure.enabled);
    ImGui::EndDisabled();
    if (!hasExposurePass) { ImGui::TextDisabled("Add AutoExposurePass after HDR lighting to enable eye adaptation."); }
    ImGui::BeginDisabled(hasExposurePass && exposure.enabled);
    changed |= ImGui::DragFloat("Manual EV100", &lighting.exposureEV100,
        0.1f, -32.0f, 32.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::EndDisabled();
    ImGui::BeginDisabled(!hasExposurePass);
    changed |= ImGui::DragFloat("Exposure Compensation (stops)", &exposure.compensation,
        0.1f, -16.0f, 16.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
    if (exposure.enabled && ImGui::TreeNode("Eye Adaptation")) {
        changed |= ImGui::DragFloat("Min EV100", &exposure.minEV100,
            0.1f, -32.0f, exposure.maxEV100, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Max EV100", &exposure.maxEV100,
            0.1f, exposure.minEV100, 32.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Speed Up (stops/s)", &exposure.speedUp,
            0.1f, 0.0f, 64.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Speed Down (stops/s)", &exposure.speedDown,
            0.1f, 0.0f, 64.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Transition Distance (stops)", &exposure.transitionDistance,
            0.1f, 0.0f, 16.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Low Percent", &exposure.lowPercent,
            0.1f, 0.0f, exposure.highPercent - 0.1f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("High Percent", &exposure.highPercent,
            0.1f, exposure.lowPercent + 0.1f, 100.0f, "%.1f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Histogram Min EV100", &exposure.histogramMinEV100,
            0.1f, -32.0f, exposure.histogramMaxEV100 - 1.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        changed |= ImGui::DragFloat("Histogram Max EV100", &exposure.histogramMaxEV100,
            0.1f, exposure.histogramMinEV100 + 1.0f, 32.0f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::TreePop();
    }
    ImGui::EndDisabled();
    for (const char* type : {"point", "spot"}) {
        const std::string label = std::string("Add ") + type;
        if (ImGui::Button(label.c_str())) {
            scene::PunctualLight light;
            light.name = type;
            light.properties.type = type;
            light.properties.intensityUnit = scene::LightUnit::Candela;
            lighting.lights.push_back(std::move(light));
            changed = true;
        }
    }
    for (size_t i = 0; i < lighting.lights.size();) {
        auto& light = lighting.lights[i];
        ImGui::PushID(static_cast<int>(i));
        if (ImGui::TreeNode("Light", "%s #%zu", light.name.c_str(), i + 1)) {
            changed |= drawPunctualLightProperties(light);
            changed |= drawIESProfileControls(light);
            const bool remove = ImGui::Button("Remove light");
            ImGui::TreePop();
            if (remove) {
                lighting.lights.erase(lighting.lights.begin() + static_cast<std::ptrdiff_t>(i));
                changed = true;
                ImGui::PopID();
                continue;
            }
        }
        ImGui::PopID();
        ++i;
    }
    if (ImGui::Button("Add rect light")) {
        lighting.rectLights.emplace_back();
        changed = true;
    }
    if (!lighting.rectLights.empty()) {
        ImGui::PushID("RectLights");
        for (size_t i = 0; i < lighting.rectLights.size();) {
            auto& light = lighting.rectLights[i];
            ImGui::PushID(static_cast<int>(i));
            bool remove = false;
            if (ImGui::TreeNode("RectLight", "%s #%zu", light.name.c_str(), i + 1)) {
                changed |= drawRectLightProperties(light);
                remove = ImGui::Button("Remove light");
                ImGui::TreePop();
            }
            ImGui::PopID();
            if (remove) {
                lighting.rectLights.erase(lighting.rectLights.begin() + static_cast<std::ptrdiff_t>(i));
                changed = true;
            } else {
                ++i;
            }
        }
        ImGui::PopID();
    }
    ImGui::PopID();
    ImGui::EndDisabled();
    const bool removedLight = lighting.lights.size() < originalLighting.lights.size() ||
        lighting.rectLights.size() < originalLighting.rectLights.size();
    if (changed && scene_.setLighting(lighting)) {
        if (removedLight) { discardRemovedWorldItemEdits(); }
        renderWorld_.setLighting(scene_.lighting());
        renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
        sceneNonTransformDirty_ = true;
        updateSceneDirtyState();
        viewportPreviewNeedsRender_ = true;
    }
}

void EditorApplication::drawWorldItemInspector(scene::WorldItemId item)
{
    const size_t index = *findWorldItemIndex(item);
    const auto name = scene_.worldItemName(item);
    if (name.empty()) { ImGui::TextUnformatted(worldItemTypeLabel(item.type)); }
    else { ImGui::TextUnformatted(name.data(), name.data() + name.size()); }
    ImGui::Separator();

    if (item.type == scene::WorldItemType::LocalFogVolume) {
        auto environment = scene_.worldEnvironment();
        if (!drawFogVolumeProperties(environment.volumetricFog.localVolumes[index])) { return; }
        if (!scene_.setWorldEnvironment(std::move(environment))) {
            sceneStatus_ = "Local fog volume edit rejected.";
            return;
        }
    } else {
        auto lighting = scene_.lighting();
        bool edited;
        if (item.type == scene::WorldItemType::PunctualLight) {
            auto& light = lighting.lights[index];
            edited = drawPunctualLightProperties(light);
            edited |= drawIESProfileControls(light);
        } else {
            edited = drawRectLightProperties(lighting.rectLights[index]);
        }
        if (!edited) { return; }
        if (!scene_.setLighting(std::move(lighting))) {
            sceneStatus_ = "Light edit rejected.";
            return;
        }
        renderWorld_.setLighting(scene_.lighting());
    }
    renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
    sceneNonTransformDirty_ = true;
    updateSceneDirtyState();
    viewportPreviewNeedsRender_ = true;
}

void EditorApplication::drawDecalControls()
{
    ImGui::PushID("SceneDecals");
    if (ImGui::Button("Add decal")) {
        scene::RenderDecal decal;
        decal.id = 1;
        while (std::ranges::find(scene_.decals(), decal.id, &scene::RenderDecal::id) != scene_.decals().end()) {
            ++decal.id;
        }
        auto position = scene_.bounds().center();
        if (const auto* selected = selectedSceneObject().tryGetComponent<scene::TransformComponent>()) {
            position = float3(selected->worldMatrix.a03, selected->worldMatrix.a13, selected->worldMatrix.a23);
        }
        decal.worldFromDecal.a03 = position.x;
        decal.worldFromDecal.a13 = position.y;
        decal.worldFromDecal.a23 = position.z;
        if (scene_.setDecal(decal)) {
            sceneNonTransformDirty_ = true;
            updateSceneDirtyState();
            notifyDecalsChanged();
        }
    }
    for (size_t i = 0; i < scene_.decals().size(); ++i) {
        const auto& decal = scene_.decals()[i];
        ImGui::PushID(static_cast<int>(decal.id));
        bool removed = false;
        if (ImGui::TreeNode("Projector", "Decal #%u", decal.id)) {
            removed = drawDecalInspector(decal);
            ImGui::TreePop();
        }
        ImGui::PopID();
        if (removed) { break; }
    }
    ImGui::PopID();
}

bool EditorApplication::drawDecalInspector(scene::RenderDecal decal)
{
    const auto drawTexture = [&](const char* label, int32_t& index, std::filesystem::path& file) {
        const auto textureName = [&](int32_t slot) {
            return slot < 0 ? std::string("None") :
                "[" + std::to_string(slot) + "] " + scene_.textures()[slot].name;
        };
        bool selected = false;
        if (ImGui::BeginCombo(label, textureName(index).c_str())) {
            if (ImGui::Selectable("Load texture file...")) {
                std::string error;
                file = openAssetFileDialog(window_, scene_.documentPath().parent_path(), AssetFilePurpose::Decal, error);
                if (!error.empty()) { sceneStatus_ = std::move(error); }
                selected = !file.empty();
            }
            for (int32_t i = -1; i < static_cast<int32_t>(scene_.textures().size()); ++i) {
                if (ImGui::Selectable(textureName(i).c_str(), i == index)) {
                    index = i;
                    selected = true;
                }
            }
            ImGui::EndCombo();
        }
        return selected;
    };
    bool edited = ImGui::Checkbox("Enabled", &decal.enabled);
    float position[3], rotation[3], size[3];
    ImGuizmo::DecomposeMatrixToComponents(decal.worldFromDecal.a, position, rotation, size);
    if (ImGui::DragFloat3("Position (m)", position, 0.01f)) {
        decal.worldFromDecal.a03 = position[0];
        decal.worldFromDecal.a13 = position[1];
        decal.worldFromDecal.a23 = position[2];
        edited = true;
    }
    const bool shearedOrReflected = matrixHasShear(decal.worldFromDecal) || affineDeterminant(decal.worldFromDecal) < 0.0f;
    ImGui::BeginDisabled(shearedOrReflected);
    bool shapeChanged = ImGui::DragFloat3("Rotation (deg)", rotation, 0.25f);
    shapeChanged |= ImGui::DragFloat3("Size (m)", size, 0.01f, 0.0001f, 1e6f, "%.4f", ImGuiSliderFlags_AlwaysClamp);
    ImGui::EndDisabled();
    if (shearedOrReflected) { ImGui::TextDisabled("Rotation and size require an unreflected TRS transform."); }
    if (shapeChanged) {
        ImGuizmo::RecomposeMatrixFromComponents(position, rotation, size, decal.worldFromDecal.a);
        edited = true;
    }
    edited |= ImGui::InputInt("Priority", &decal.priority);
    edited |= ImGui::InputScalar("Receiver mask", ImGuiDataType_U32, &decal.receiverMask);
    edited |= ImGui::ColorEdit4("Color and opacity", decal.baseColor.a, ImGuiColorEditFlags_Float);
    std::filesystem::path colorFile, roughnessFile;
    edited |= drawTexture("Color texture", decal.baseColorTexture, colorFile);
    edited |= ImGui::SliderFloat("Roughness", &decal.roughness, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    edited |= ImGui::SliderFloat("Roughness opacity", &decal.roughnessOpacity, 0.0f, 1.0f, "%.3f", ImGuiSliderFlags_AlwaysClamp);
    edited |= drawTexture("Roughness texture (R)", decal.roughnessTexture, roughnessFile);
    const bool remove = ImGui::Button("Remove decal");
    bool changed = false;
    if (remove) {
        if (gizmoWasUsing_) { finishViewportGizmoTransaction(); }
        changed = scene_.removeDecal(decal.id);
        if (changed) {
            if (sceneSelection_.decalId == decal.id) { sceneSelection_ = {}; }
            for (size_t i = transformCommands_.size(); i > 0; --i) {
                const auto* edit = std::get_if<DecalTransformEditValue>(&transformCommands_[i - 1].before);
                if (edit == nullptr || edit->id != decal.id) { continue; }
                transformCommands_.erase(transformCommands_.begin() + static_cast<ptrdiff_t>(i - 1));
                if (i <= transformCommandCursor_) { --transformCommandCursor_; }
                if (static_cast<int64_t>(i) <= savedTransformCommandCursor_) { --savedTransformCommandCursor_; }
            }
        }
    } else if (edited) {
        changed = scene_.setDecal(decal, colorFile, roughnessFile);
        if (!changed && (!colorFile.empty() || !roughnessFile.empty())) {
            sceneStatus_ = "Could not bind decal texture " + (colorFile.empty() ? roughnessFile : colorFile).string();
        }
    }
    if (changed) {
        sceneNonTransformDirty_ = true;
        updateSceneDirtyState();
        notifyDecalsChanged();
    }
    return remove && changed;
}

std::filesystem::path EditorApplication::browseShellFurTextureFile(const std::filesystem::path& currentPath)
{
    std::filesystem::path initialDir = currentPath;
    if (initialDir.empty()) {
        initialDir = !scene_.documentPath().empty()
            ? scene_.documentPath().parent_path()
            : scene_.sourcePath().parent_path();
    } else if (initialDir.is_relative()) {
        const std::filesystem::path baseDir = !scene_.documentPath().empty()
            ? scene_.documentPath().parent_path()
            : scene_.sourcePath().parent_path();
        if (!baseDir.empty()) {
            initialDir = (baseDir / initialDir).lexically_normal();
        }
    }
    std::string error;
    std::filesystem::path picked = openAssetFileDialog(window_, initialDir, AssetFilePurpose::ShellFurTexture, error);
    if (!error.empty()) {
        sceneStatus_ = std::move(error);
    }
    return picked;
}

void EditorApplication::beginEnvironmentEdit()
{
    if (environmentEditBaselineValid_) {
        return;
    }
    environmentEditBaseline_ = renderWorld_.environment();
    environmentEditBaselineValid_ = true;
    environmentEditBaselineUserEdited_ = environmentUserEdited_;
    environmentEditBaselineFromSample_ = environmentFromSample_;
}

void EditorApplication::applyViewportCameraProperties(render::RenderGraphProperties properties, const char* status,
    bool constrainToTerrain)
{
    const auto camera = properties.find("camera");
    if (camera == properties.end()) { return; }
    if (const float clearance = scene_.terrainCameraClearance(); constrainToTerrain && clearance > 0.0f) {
        auto eye = readVec3Property3(*camera, "eye");
        const auto surface = scene_.terrainHeightField()->sample(eye.x, eye.z);
        if (surface && eye.y < surface->position.y + clearance) {
            const float lift = surface->position.y + clearance - eye.y;
            auto center = readVec3Property3(*camera, "center");
            eye.y += lift;
            center.y += lift;
            storeVec3Property(*camera, "eye", eye);
            storeVec3Property(*camera, "center", center);
        }
    }
    if (!viewportView_.setCameraProperties(*camera)) { return; }
    // Progressive accumulators cannot reproject; temporal passes use ViewConstants history.
    historyResources_.invalidateAll(render::HistoryInvalidationReason::CameraMotion);
    viewportPreviewNeedsRender_ = true;
    if (status != nullptr) { renderGraphStatus_ = status; }
}

void EditorApplication::drawSceneNode(scene::SceneEntity entity, std::span<const scene::SceneEntity> revealPath,
    const SceneGraphAttachmentMap& attachments)
{
    const auto& graph = scene_.sceneGraph();
    const auto object = graph.object(entity);
    const auto* sourceNode = object.tryGetComponent<scene::SourceNodeComponent>();
    const bool sourceMount = object.hasComponent<scene::SceneSourceComponent>();
    if (sourceNode == nullptr && !sourceMount) { return; }
    const auto* placement = scene_.terrainPlacementForObject(entity);
    if (placement && !placement->enabled) { return; }

    const auto& name = object.getComponent<scene::TagComponent>().name;
    const auto& relationship = object.getComponent<scene::RelationshipComponent>();
    const auto* mesh = object.tryGetComponent<scene::MeshComponent>();
    const std::string label = sourceMount || placement ? name : "[" + std::to_string(sourceNode->nodeIndex) + "] " + name;
    std::string tags;
    if (sourceMount) {
        tags = "Source ";
    } else if (placement) {
        tags = "Terrain Anchor ";
    }
    if (mesh != nullptr && mesh->meshIndex >= 0) {
        tags += "M";
        tags += std::to_string(mesh->meshIndex);
        tags += " ";
    }
    if (const auto* camera = object.tryGetComponent<scene::CameraComponent>(); camera != nullptr && camera->cameraIndex >= 0) {
        tags += "C";
        tags += std::to_string(camera->cameraIndex);
        tags += " ";
    }
    if (const auto* light = object.tryGetComponent<scene::LightComponent>(); light != nullptr && light->lightIndex >= 0) {
        tags += "L";
        tags += std::to_string(light->lightIndex);
        tags += " ";
    }
    if (!object.getComponent<scene::VisibilityComponent>().worldVisible) {
        tags += "hidden";
    }

    ImGui::TableNextRow();
    ImGui::TableNextColumn();

    ImGuiTreeNodeFlags flags = ImGuiTreeNodeFlags_SpanAvailWidth |
        (sourceMount ? ImGuiTreeNodeFlags_DefaultOpen : ImGuiTreeNodeFlags_OpenOnArrow);
    const bool hasPrimitives = !placement && mesh != nullptr && !mesh->renderNodeIndices.empty();
    const auto attached = attachments.find(entity);
    const bool leaf = relationship.children.empty() && !hasPrimitives && attached == attachments.end();
    if (leaf) {
        flags |= ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen;
    }
    if (sceneSelection_.object == entity && sceneSelection_.sceneLifetimeRevision == graph.lifetimeRevision() &&
        sceneSelection_.renderNodeIndex == scene::kInvalidSceneIndex) {
        flags |= ImGuiTreeNodeFlags_Selected;
    }

    const bool reveal = !revealPath.empty() && revealPath.back() == entity;
    if (reveal) { ImGui::SetNextItemOpen(true); }
    const bool probeRow = gizmoSmokeInput_ && gizmoSmokeInput_->sceneTreeProbe == entity &&
        gizmoSmokeInput_->sceneTreePrimitiveProbe == scene::kInvalidSceneIndex &&
        !gizmoSmokeInput_->sceneTreeDecalProbe && !gizmoSmokeInput_->sceneTreeWorldItemProbe;
    if (probeRow) { gizmoSmokeInput_->sceneTreeDepth = ImGui::GetCurrentWindow()->DC.TreeDepth; }
    const bool open = ImGui::TreeNodeEx(
        reinterpret_cast<void*>(static_cast<intptr_t>(entity)),
        flags,
        "%s",
        label.c_str());
    if (probeRow) {
        const auto min = ImGui::GetItemRectMin();
        const auto max = ImGui::GetItemRectMax();
        gizmoSmokeInput_->sceneTreeRow = std::array{
            min.x + ImGui::GetTreeNodeToLabelSpacing() + 2.0f, (min.y + max.y) * 0.5f};
    }
    if (sourceNode != nullptr && ImGui::IsItemClicked() && !ImGui::IsItemToggledOpen()) {
        sceneSelection_ = SceneSelection{
            .type = SceneSelectionType::Node,
            .object = entity,
            .sceneLifetimeRevision = graph.lifetimeRevision(),
            .index = sourceNode->nodeIndex,
            .nodeIndex = sourceNode->nodeIndex,
            .meshIndex = mesh != nullptr ? mesh->meshIndex : scene::kInvalidSceneIndex,
        };
    }
    if (ImGui::IsItemHovered()) {
        const auto& world = object.getComponent<scene::TransformComponent>().worldMatrix;
        const float3 translation(world.a03, world.a13, world.a23);
        const char* parentName = relationship.parent != scene::kNullSceneEntity
            ? graph.object(relationship.parent).getComponent<scene::TagComponent>().name.c_str()
            : "Scene";
        ImGui::SetTooltip(
            "Parent: %s\nWorld translation: %s",
            parentName,
            scene::formatVec3(translation).c_str());
    }
    ImGui::TableNextColumn();
    if (tags.empty()) {
        ImGui::TextDisabled("-");
    } else {
        ImGui::TextUnformatted(tags.c_str());
    }

    if (open && !leaf) {
        const auto childRevealPath = reveal ? revealPath.first(revealPath.size() - 1) : std::span<const scene::SceneEntity>{};
        if (hasPrimitives) {
            for (const int32_t renderNodeIndex : mesh->renderNodeIndices) {
                drawScenePrimitive(renderNodeIndex);
            }
        }
        for (const scene::SceneEntity child : relationship.children) {
            drawSceneNode(child, childRevealPath, attachments);
        }
        if (attached != attachments.end()) {
            for (const auto* decal : attached->second.decals) { drawSceneDecal(*decal); }
            for (const auto* fur : attached->second.shellFurs) { drawSceneShellFur(*fur); }
            for (const auto item : attached->second.worldItems) { drawSceneWorldItem(item); }
        }
        ImGui::TreePop();
    }
}

void EditorApplication::drawScenePrimitive(int32_t renderNodeIndex)
{
    const auto& instance = scene_.renderNodes()[renderNodeIndex];
    const auto& primitive = scene_.renderPrimitives()[instance.renderPrimitiveIndex];
    const std::string label = "Primitive " + std::to_string(primitive.primitiveIndex);
    const auto lifetime = scene_.sceneGraph().lifetimeRevision();
    ImGui::PushID(renderNodeIndex);
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    const bool selected = sceneSelection_.sceneLifetimeRevision == lifetime &&
        sceneSelection_.renderNodeIndex == renderNodeIndex;
    const auto flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen |
        ImGuiTreeNodeFlags_SpanAvailWidth | (selected ? ImGuiTreeNodeFlags_Selected : 0);
    ImGui::TreeNodeEx("PrimitiveInstance", flags, "%s", label.c_str());
    if (gizmoSmokeInput_ && gizmoSmokeInput_->sceneTreePrimitiveProbe == renderNodeIndex) {
        const auto min = ImGui::GetItemRectMin();
        const auto max = ImGui::GetItemRectMax();
        gizmoSmokeInput_->sceneTreeDepth = ImGui::GetCurrentWindow()->DC.TreeDepth;
        gizmoSmokeInput_->sceneTreeRow = std::array{
            min.x + ImGui::GetTreeNodeToLabelSpacing() + 2.0f, (min.y + max.y) * 0.5f};
    }
    if (ImGui::IsItemClicked()) {
        sceneSelection_ = SceneSelection{
            .type = SceneSelectionType::RenderPrimitive,
            .object = instance.object,
            .sceneLifetimeRevision = lifetime,
            .index = instance.renderPrimitiveIndex,
            .nodeIndex = instance.nodeIndex,
            .meshIndex = primitive.meshIndex,
            .primitiveIndex = primitive.primitiveIndex,
            .renderNodeIndex = renderNodeIndex,
        };
        gizmoOperation_ = GizmoOperation::Translate;
    }
    ImGui::SetItemTooltip("%s", primitive.name.c_str());
    ImGui::TableNextColumn();
    if (instance.materialIndex >= 0) {
        const auto& material = scene_.materials()[instance.materialIndex].name;
        ImGui::TextUnformatted(material.c_str());
        ImGui::SetItemTooltip("%s", material.c_str());
    }
    ImGui::PopID();
}

void EditorApplication::drawSceneDecal(const scene::RenderDecal& decal)
{
    const auto lifetime = scene_.sceneGraph().lifetimeRevision();
    const auto name = scene_.decalName(decal.id);
    const auto label = name.empty() ? "Decal #" + std::to_string(decal.id) : std::string(name);
    const bool selected = sceneSelection_.sceneLifetimeRevision == lifetime && sceneSelection_.decalId == decal.id;
    const auto flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen |
        ImGuiTreeNodeFlags_SpanAvailWidth | (selected ? ImGuiTreeNodeFlags_Selected : 0);
    ImGui::PushID("SceneDecal");
    ImGui::PushID(static_cast<int>(decal.id));
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TreeNodeEx("Projector", flags, "%s", label.c_str());
    if (gizmoSmokeInput_ && gizmoSmokeInput_->sceneTreeDecalProbe == decal.id) {
        const auto min = ImGui::GetItemRectMin();
        const auto max = ImGui::GetItemRectMax();
        gizmoSmokeInput_->sceneTreeDepth = ImGui::GetCurrentWindow()->DC.TreeDepth;
        gizmoSmokeInput_->sceneTreeRow = std::array{
            min.x + ImGui::GetTreeNodeToLabelSpacing() + 2.0f, (min.y + max.y) * 0.5f};
    }
    if (ImGui::IsItemClicked()) {
        sceneSelection_ = SceneSelection{
            .type = SceneSelectionType::Decal,
            .sceneLifetimeRevision = lifetime,
            .decalId = decal.id,
        };
        gizmoOperation_ = GizmoOperation::Translate;
    }
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(decal.enabled ? "Decal" : "Decal (disabled)");
    ImGui::PopID();
    ImGui::PopID();
}

void EditorApplication::drawSceneWorldItem(scene::WorldItemId item)
{
    const auto lifetime = scene_.sceneGraph().lifetimeRevision();
    const auto name = scene_.worldItemName(item);
    const char* tag = worldItemTypeLabel(item.type);
    const auto label = name.empty() ? std::string(tag) + " " + std::to_string(*findWorldItemIndex(item) + 1) : std::string(name);
    const bool selected = sceneSelection_.sceneLifetimeRevision == lifetime && sceneSelection_.worldItem == item;
    const auto flags = ImGuiTreeNodeFlags_Leaf | ImGuiTreeNodeFlags_NoTreePushOnOpen |
        ImGuiTreeNodeFlags_SpanAvailWidth | (selected ? ImGuiTreeNodeFlags_Selected : 0);
    ImGui::PushID(tag);
    ImGui::PushID(reinterpret_cast<const void*>(static_cast<uintptr_t>(item.id)));
    ImGui::TableNextRow();
    ImGui::TableNextColumn();
    ImGui::TreeNodeEx("WorldItem", flags, "%s", label.c_str());
    if (gizmoSmokeInput_ && gizmoSmokeInput_->sceneTreeWorldItemProbe == item) {
        const auto min = ImGui::GetItemRectMin();
        const auto max = ImGui::GetItemRectMax();
        gizmoSmokeInput_->sceneTreeDepth = ImGui::GetCurrentWindow()->DC.TreeDepth;
        gizmoSmokeInput_->sceneTreeRow = std::array{
            min.x + ImGui::GetTreeNodeToLabelSpacing() + 2.0f, (min.y + max.y) * 0.5f};
    }
    if (ImGui::IsItemClicked()) {
        sceneSelection_ = SceneSelection{
            .type = SceneSelectionType::WorldItem,
            .sceneLifetimeRevision = lifetime,
            .worldItem = item,
        };
        gizmoOperation_ = GizmoOperation::Translate;
    }
    ImGui::TableNextColumn();
    ImGui::TextUnformatted(tag);
    ImGui::PopID();
    ImGui::PopID();
}

scene::ConstSceneObject EditorApplication::selectedSceneObject() const
{
    if (!scene_.valid() || sceneSelection_.object == scene::kNullSceneEntity ||
        sceneSelection_.sceneLifetimeRevision != scene_.sceneGraph().lifetimeRevision()) {
        return {};
    }
    const scene::ConstSceneObject object =
        scene_.sceneGraph().object(sceneSelection_.object);
    return object && object.hasComponent<scene::ActiveSceneComponent>()
        ? object
        : scene::ConstSceneObject{};
}

const scene::RenderNode* EditorApplication::selectedRenderNode() const
{
    const auto index = sceneSelection_.renderNodeIndex;
    if (index < 0 || static_cast<size_t>(index) >= scene_.renderNodes().size() ||
        sceneSelection_.sceneLifetimeRevision != scene_.sceneGraph().lifetimeRevision()) {
        return nullptr;
    }
    return &scene_.renderNodes()[index];
}

const scene::RenderDecal* EditorApplication::findDecal(uint32_t id) const
{
    const auto& decals = scene_.decals();
    const auto found = std::ranges::find(decals, id, &scene::RenderDecal::id);
    return found != decals.end() ? &*found : nullptr;
}

const scene::RenderDecal* EditorApplication::selectedDecal() const
{
    return sceneSelection_.decalId && sceneSelection_.sceneLifetimeRevision == scene_.sceneGraph().lifetimeRevision()
        ? findDecal(*sceneSelection_.decalId) : nullptr;
}

std::optional<size_t> EditorApplication::findWorldItemIndex(scene::WorldItemId item) const
{
    const auto find = [item](const auto& items) -> std::optional<size_t> {
        const auto it = std::ranges::find_if(items, [item](const auto& value) { return value.stableId == item.id; });
        if (it == items.end()) { return std::nullopt; }
        return static_cast<size_t>(it - items.begin());
    };
    switch (item.type) {
    case scene::WorldItemType::LocalFogVolume: return find(scene_.worldEnvironment().volumetricFog.localVolumes);
    case scene::WorldItemType::PunctualLight: return find(scene_.lighting().lights);
    case scene::WorldItemType::RectLight: return find(scene_.lighting().rectLights);
    }
    return std::nullopt;
}

std::optional<scene::WorldItemId> EditorApplication::selectedWorldItem() const
{
    const auto item = sceneSelection_.worldItem;
    if (item && sceneSelection_.sceneLifetimeRevision == scene_.sceneGraph().lifetimeRevision() && findWorldItemIndex(*item)) {
        return item;
    }
    return std::nullopt;
}

std::optional<float3> EditorApplication::worldItemPosition(scene::WorldItemId item) const
{
    const auto transform = worldItemTransform(item);
    if (!transform) { return std::nullopt; }
    return std::visit([](const auto& value) { return value.position; }, *transform);
}

std::optional<editor::WorldItemGizmoTransform> EditorApplication::worldItemTransform(scene::WorldItemId item) const
{
    const auto index = findWorldItemIndex(item);
    if (!index) { return std::nullopt; }
    switch (item.type) {
    case scene::WorldItemType::LocalFogVolume:
        return editor::captureWorldItemGizmoTransform(scene_.worldEnvironment().volumetricFog.localVolumes[*index]);
    case scene::WorldItemType::PunctualLight:
        return editor::captureWorldItemGizmoTransform(scene_.lighting().lights[*index]);
    case scene::WorldItemType::RectLight:
        return editor::captureWorldItemGizmoTransform(scene_.lighting().rectLights[*index]);
    }
    return std::nullopt;
}

bool EditorApplication::setWorldItemTransform(scene::WorldItemId item, const editor::WorldItemGizmoTransform& transform,
    GizmoOperation operation)
{
    const auto index = findWorldItemIndex(item);
    if (!index) { return false; }
    if (item.type == scene::WorldItemType::LocalFogVolume) {
        auto environment = scene_.worldEnvironment();
        editor::applyWorldItemGizmoTransform(environment.volumetricFog.localVolumes[*index], transform, operation);
        if (!scene_.setWorldEnvironment(std::move(environment))) { return false; }
    } else {
        auto lighting = scene_.lighting();
        if (item.type == scene::WorldItemType::PunctualLight) {
            editor::applyWorldItemGizmoTransform(lighting.lights[*index], transform, operation);
        } else {
            editor::applyWorldItemGizmoTransform(lighting.rectLights[*index], transform, operation);
        }
        if (!scene_.setLighting(std::move(lighting))) { return false; }
        renderWorld_.setLighting(scene_.lighting());
    }
    renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
    viewportPreviewNeedsRender_ = true;
    return true;
}

void EditorApplication::discardRemovedWorldItemEdits()
{
    if (sceneSelection_.worldItem && !findWorldItemIndex(*sceneSelection_.worldItem)) { sceneSelection_ = {}; }
    for (size_t i = transformCommands_.size(); i > 0; --i) {
        const auto* edit = std::get_if<WorldItemTransformEditValue>(&transformCommands_[i - 1].before);
        if (edit == nullptr || findWorldItemIndex(edit->item)) { continue; }
        transformCommands_.erase(transformCommands_.begin() + static_cast<ptrdiff_t>(i - 1));
        if (i <= transformCommandCursor_) { --transformCommandCursor_; }
        if (static_cast<int64_t>(i) <= savedTransformCommandCursor_) { --savedTransformCommandCursor_; }
    }
}

int32_t EditorApplication::selectedNodeIndex() const
{
    if (sceneSelection_.object != scene::kNullSceneEntity) {
        const scene::ConstSceneObject object = selectedSceneObject();
        if (!object) {
            return scene::kInvalidSceneIndex;
        }
        if (const scene::SourceNodeComponent* source =
                object.tryGetComponent<scene::SourceNodeComponent>()) {
            return source->nodeIndex >= 0 &&
                    static_cast<size_t>(source->nodeIndex) < scene_.nodes().size()
                ? source->nodeIndex
                : scene::kInvalidSceneIndex;
        }
        return scene::kInvalidSceneIndex;
    }
    int32_t nodeIndex = sceneSelection_.nodeIndex;
    if (nodeIndex == scene::kInvalidSceneIndex && sceneSelection_.type == SceneSelectionType::Node) {
        nodeIndex = sceneSelection_.index;
    }
    return nodeIndex >= 0 && static_cast<size_t>(nodeIndex) < scene_.nodes().size()
        ? nodeIndex
        : scene::kInvalidSceneIndex;
}

void EditorApplication::notifySceneTransformChanged(bool geometryChanged)
{
    renderWorld_.notifySceneTransformChanged(geometryChanged);
    historyResources_.invalidateAll(geometryChanged ? render::HistoryInvalidationReason::GeometryMotion :
        render::HistoryInvalidationReason::Discontinuity);
    historyFrameIndex_ = 0;
    if (graphExecutor_ == nullptr || !graphExecutor_->compiled()) {
        viewportPreviewValid_ = false;
    }
    viewportPreviewNeedsRender_ = true;

}

void EditorApplication::notifyScenePropertiesChanged()
{
    renderWorld_.notifySceneChanged();
    historyResources_.invalidateAll();
    historyFrameIndex_ = 0;
    if (graphExecutor_ == nullptr || !graphExecutor_->compiled()) {
        viewportPreviewValid_ = false;
    }
    viewportPreviewNeedsRender_ = true;
}

void EditorApplication::notifyDecalsChanged()
{
    renderWorld_.notifySceneChanged(render::RenderChangeBits::InvalidateTemporalHistory);
    historyResources_.invalidateAll();
    historyFrameIndex_ = 0;
    viewportPreviewNeedsRender_ = true;
}

bool EditorApplication::setDecalWorldMatrix(const scene::RenderDecal& decal, const float4x4& worldMatrix)
{
    if (scene::matrixNearlyEqual(decal.worldFromDecal, worldMatrix)) { return true; }
    auto edited = decal;
    edited.worldFromDecal = worldMatrix;
    if (!scene_.setDecal(edited)) { return false; }
    notifyDecalsChanged();
    return true;
}

bool EditorApplication::canAlignSelectedObjectToView() const
{
    if (!scene_.valid() || pendingSceneLoad_.valid() || pendingSceneResourcePreparation_ || fullRoamActive_) {
        return false;
    }
    if (selectedDecal() || selectedWorldItem()) { return true; }
    const auto object = selectedSceneObject();
    return object.hasComponent<scene::TransformComponent>() && object.hasComponent<scene::SourceNodeComponent>() &&
        !object.hasComponent<scene::GeneratedComponent>() && !scene_.terrainPlacementForObject(object.entity());
}

void EditorApplication::alignSelectedObjectToView()
{
    const auto item = selectedWorldItem();
    const auto* decal = selectedDecal();
    const auto* instance = selectedRenderNode();
    const auto object = selectedSceneObject();
    const auto* transform = object.tryGetComponent<scene::TransformComponent>();
    const auto* currentWorld = decal ? &decal->worldFromDecal : instance ? &instance->worldMatrix :
        transform ? &transform->worldMatrix : nullptr;
    if (!item && !currentWorld) { return; }

    const auto camera = cameraFrameFrom(viewportView_.cameraProperties());
    // Cameras, decal projectors and directional local lights all look along local -Z.
    float4x4 world(float4(camera.right, 0.0f), float4(camera.viewUp, 0.0f),
        float4(-camera.forward, 0.0f), float4(camera.eye, 1.0f));
    if (currentWorld) {
        const float determinant = affineDeterminant(*currentWorld);
        if (!std::isfinite(determinant) || determinant == 0.0f) {
            sceneStatus_ = "The selected transform is singular.";
            return;
        }
        for (size_t axis = 0; axis < 3; ++axis) {
            const auto& column = (*currentWorld)[axis];
            const float scale = std::hypot(column.x, column.y, column.z);
            world[axis] = world[axis] * (axis == 0 && determinant < 0.0f ? -scale : scale);
        }
    }

    constexpr auto operation = GizmoOperation::AlignPose;
    const auto capture = [&]() -> SceneEditValue {
        if (item) { return WorldItemTransformEditValue{*item, *worldItemTransform(*item), operation}; }
        if (const auto* selected = selectedDecal()) {
            return DecalTransformEditValue{selected->id, selected->worldFromDecal};
        }
        if (instance) { return PrimitiveTransformEditValue{sceneSelection_.renderNodeIndex, instance->localTransform}; }
        return transform->localMatrix;
    };
    finishActiveTransformTransactions();
    auto before = capture();
    std::string reason;
    if (!setSelectedObjectWorldMatrix(world, operation, reason)) {
        sceneStatus_ = std::move(reason);
        return;
    }
    pushSceneEditCommand(object.entity(), scene_.sceneGraph().lifetimeRevision(), std::move(before), capture());
    sceneStatus_ = "Aligned selection to the viewport camera.";
}

bool EditorApplication::setSelectedObjectWorldMatrix(
    const float4x4& worldMatrix,
    GizmoOperation operation,
    std::string& reason)
{
    if (const auto item = selectedWorldItem()) {
        const auto current = *worldItemTransform(*item);
        const auto* start = std::get_if<WorldItemTransformEditValue>(&gizmoStartValue_);
        // ImGuizmo reports the scale relative to the beginning of the drag.
        const auto& base = operation == GizmoOperation::Scale && start && start->item == *item
            ? start->transform : current;
        const auto edited = editor::editWorldItemGizmoTransform(base, worldMatrix, operation);
        if (edited && (editor::worldItemGizmoTransformsEqual(current, *edited, operation) ||
                setWorldItemTransform(*item, *edited, operation))) { return true; }
        reason = "The fog or light transform edit was rejected.";
        return false;
    }
    if (const auto* decal = selectedDecal()) {
        if (setDecalWorldMatrix(*decal, worldMatrix)) { return true; }
        reason = "The decal requires a finite, invertible projector transform.";
        return false;
    }
    const scene::ConstSceneObject object = selectedSceneObject();
    if (!object || !matrixIsFinite(worldMatrix)) {
        reason = "Selected transform is invalid.";
        return false;
    }
    if (object.hasComponent<scene::GeneratedComponent>()) {
        reason = "Generated scene objects are read-only.";
        return false;
    }
    if (!object.hasComponent<scene::SourceNodeComponent>()) {
        reason = "Runtime-only scene objects are read-only until document serialization is available.";
        return false;
    }
    if (const auto* instance = selectedRenderNode()) {
        if (scene::matrixNearlyEqual(instance->worldMatrix, worldMatrix)) { return true; }
        const auto index = sceneSelection_.renderNodeIndex;
        const bool applied = operation == GizmoOperation::Translate
            ? scene_.setRenderNodeWorldPosition(index, float3(worldMatrix.a03, worldMatrix.a13, worldMatrix.a23))
            : scene_.setRenderNodeWorldTransform(index, worldMatrix);
        if (!applied) {
            reason = "The primitive transform could not be converted through its owning node.";
            return false;
        }
        notifySceneTransformChanged(true);
        return true;
    }
    const scene::TransformComponent* transform =
        object.tryGetComponent<scene::TransformComponent>();
    if (transform == nullptr) {
        reason = "The selected object has no transform component.";
        return false;
    }
    const float currentDeterminant = affineDeterminant(transform->worldMatrix);
    const float editedDeterminant = affineDeterminant(worldMatrix);
    if (!std::isfinite(editedDeterminant) || std::abs(editedDeterminant) <= 0.0000001f ||
        (std::isfinite(currentDeterminant) && currentDeterminant * editedDeterminant < 0.0f)) {
        reason = "The transform edit would become singular or change handedness.";
        return false;
    }
    if (scene::matrixNearlyEqual(transform->worldMatrix, worldMatrix)) {
        return true;
    }

    const uint64_t previousGeometryTransformRevision = scene_.geometryTransformRevision();
    if (!scene_.setObjectWorldMatrix(object.entity(), worldMatrix)) {
        reason = scene_.terrainPlacementForObject(object.entity()) ? "The terrain anchor is outside the heightfield." :
            "The world transform could not be converted through the current parent hierarchy.";
        return false;
    }
    notifySceneTransformChanged(
        previousGeometryTransformRevision != scene_.geometryTransformRevision());
    return true;
}

void EditorApplication::pushSceneEditCommand(
    scene::SceneEntity object,
    uint64_t sceneLifetimeRevision,
    SceneEditValue before,
    SceneEditValue after)
{
    bool valuesEqual = false;
    if (const float4x4* beforeMatrix = std::get_if<float4x4>(&before)) {
        const float4x4* afterMatrix = std::get_if<float4x4>(&after);
        valuesEqual = afterMatrix != nullptr && scene::matrixNearlyEqual(*beforeMatrix, *afterMatrix);
    } else if (const scene::CameraProperties* beforeCamera =
                   std::get_if<scene::CameraProperties>(&before)) {
        const scene::CameraProperties* afterCamera =
            std::get_if<scene::CameraProperties>(&after);
        valuesEqual = afterCamera != nullptr &&
            scene::cameraPropertiesNearlyEqual(*beforeCamera, *afterCamera);
    } else if (const scene::LightProperties* beforeLight =
                   std::get_if<scene::LightProperties>(&before)) {
        const scene::LightProperties* afterLight =
            std::get_if<scene::LightProperties>(&after);
        valuesEqual = afterLight != nullptr &&
            scene::lightPropertiesNearlyEqual(*beforeLight, *afterLight);
    } else if (const MaterialEditValue* beforeMaterial = std::get_if<MaterialEditValue>(&before)) {
        const auto* afterMaterial = std::get_if<MaterialEditValue>(&after);
        valuesEqual = afterMaterial != nullptr && beforeMaterial->materialIndex == afterMaterial->materialIndex &&
            scene::materialPropertiesEqual(beforeMaterial->properties, afterMaterial->properties);
    } else if (const auto* beforePrimitive = std::get_if<PrimitiveTransformEditValue>(&before)) {
        const auto* afterPrimitive = std::get_if<PrimitiveTransformEditValue>(&after);
        valuesEqual = afterPrimitive && beforePrimitive->renderNodeIndex == afterPrimitive->renderNodeIndex &&
            scene::matrixNearlyEqual(beforePrimitive->localTransform, afterPrimitive->localTransform);
    } else if (const auto* beforeDecal = std::get_if<DecalTransformEditValue>(&before)) {
        const auto* afterDecal = std::get_if<DecalTransformEditValue>(&after);
        valuesEqual = afterDecal != nullptr && beforeDecal->id == afterDecal->id &&
            scene::matrixNearlyEqual(beforeDecal->worldMatrix, afterDecal->worldMatrix);
    } else if (const auto* beforeItem = std::get_if<WorldItemTransformEditValue>(&before)) {
        const auto* afterItem = std::get_if<WorldItemTransformEditValue>(&after);
        valuesEqual = afterItem && beforeItem->item == afterItem->item &&
            editor::worldItemGizmoTransformsEqual(beforeItem->transform, afterItem->transform, beforeItem->operation);
    } else if (const auto* beforePlacement = std::get_if<TerrainPlacementEditValue>(&before)) {
        const auto* afterPlacement = std::get_if<TerrainPlacementEditValue>(&after);
        valuesEqual = afterPlacement && beforePlacement->id == afterPlacement->id &&
            beforePlacement->enabled == afterPlacement->enabled;
    }
    const auto* beforeMaterial = std::get_if<MaterialEditValue>(&before);
    const auto* afterMaterial = std::get_if<MaterialEditValue>(&after);
    bool validTarget;
    if (beforeMaterial) {
        validTarget = afterMaterial != nullptr && beforeMaterial->materialIndex == afterMaterial->materialIndex &&
            beforeMaterial->materialIndex >= 0 &&
            static_cast<size_t>(beforeMaterial->materialIndex) < scene_.materials().size();
    } else if (const auto* beforeDecal = std::get_if<DecalTransformEditValue>(&before)) {
        const auto* afterDecal = std::get_if<DecalTransformEditValue>(&after);
        validTarget = afterDecal && afterDecal->id == beforeDecal->id && findDecal(beforeDecal->id);
    } else if (const auto* beforeItem = std::get_if<WorldItemTransformEditValue>(&before)) {
        const auto* afterItem = std::get_if<WorldItemTransformEditValue>(&after);
        validTarget = afterItem && beforeItem->item == afterItem->item && findWorldItemIndex(beforeItem->item);
    } else if (const auto* beforePlacement = std::get_if<TerrainPlacementEditValue>(&before)) {
        const auto* afterPlacement = std::get_if<TerrainPlacementEditValue>(&after);
        validTarget = afterPlacement && afterPlacement->id == beforePlacement->id &&
            scene_.terrainPlacementObject(beforePlacement->id) != scene::kNullSceneEntity;
    } else {
        validTarget = object != scene::kNullSceneEntity && scene_.sceneGraph().object(object);
    }
    if (!validTarget ||
        sceneLifetimeRevision != scene_.sceneGraph().lifetimeRevision() ||
        valuesEqual) {
        updateSceneDirtyState();
        return;
    }
    if (transformCommandCursor_ < transformCommands_.size()) {
        transformCommands_.erase(
            transformCommands_.begin() + static_cast<ptrdiff_t>(transformCommandCursor_),
            transformCommands_.end());
        if (savedTransformCommandCursor_ > static_cast<int64_t>(transformCommandCursor_)) {
            savedTransformCommandCursor_ = -1;
        }
    }
    transformCommands_.push_back(SceneEditCommand{
        .object = object,
        .sceneLifetimeRevision = sceneLifetimeRevision,
        .before = std::move(before),
        .after = std::move(after),
    });
    ++transformCommandCursor_;
    constexpr size_t kTransformCommandCapacity = 256;
    if (transformCommands_.size() > kTransformCommandCapacity) {
        transformCommands_.erase(transformCommands_.begin());
        --transformCommandCursor_;
        if (savedTransformCommandCursor_ > 0) {
            --savedTransformCommandCursor_;
        } else if (savedTransformCommandCursor_ == 0) {
            savedTransformCommandCursor_ = -1;
        }
    }
    updateSceneDirtyState();
}

void EditorApplication::pushTransformCommand(
    scene::SceneEntity object,
    uint64_t sceneLifetimeRevision,
    const float4x4& before,
    const float4x4& after)
{
    pushSceneEditCommand(object, sceneLifetimeRevision, before, after);
}

void EditorApplication::beginInspectorPropertyEdit(
    scene::SceneEntity object,
    uint64_t sceneLifetimeRevision,
    SceneEditValue before)
{
    const auto* previousMaterial = std::get_if<MaterialEditValue>(&inspectorPropertyStartValue_);
    const auto* nextMaterial = std::get_if<MaterialEditValue>(&before);
    const bool materialTargetChanged = previousMaterial != nullptr && nextMaterial != nullptr &&
        previousMaterial->materialIndex != nextMaterial->materialIndex;
    if (inspectorPropertyEditing_ &&
        (inspectorPropertyEditingObject_ != object ||
            inspectorPropertyEditingSceneLifetime_ != sceneLifetimeRevision ||
            inspectorPropertyStartValue_.index() != before.index() || materialTargetChanged)) {
        finishActiveInspectorPropertyTransaction();
    }
    if (inspectorPropertyEditing_) {
        return;
    }
    inspectorPropertyEditing_ = true;
    inspectorPropertyEditingObject_ = object;
    inspectorPropertyEditingSceneLifetime_ = sceneLifetimeRevision;
    inspectorPropertyStartValue_ = std::move(before);
}

void EditorApplication::finishActiveInspectorPropertyTransaction()
{
    if (!inspectorPropertyEditing_) {
        return;
    }

    SceneEditValue after = inspectorPropertyStartValue_;
    const scene::ConstSceneObject object =
        inspectorPropertyEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()
        ? scene_.sceneGraph().object(inspectorPropertyEditingObject_)
        : scene::ConstSceneObject{};
    bool hasAfter = false;
    if (const auto* material = std::get_if<MaterialEditValue>(&inspectorPropertyStartValue_)) {
        if (inspectorPropertyEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision() &&
            material->materialIndex >= 0 &&
            static_cast<size_t>(material->materialIndex) < scene_.materials().size()) {
            after = MaterialEditValue{material->materialIndex, scene_.materials()[material->materialIndex]};
            hasAfter = true;
        }
    } else if (std::holds_alternative<scene::CameraProperties>(inspectorPropertyStartValue_)) {
        if (const scene::CameraComponent* camera =
                object.tryGetComponent<scene::CameraComponent>()) {
            after = camera->properties;
            hasAfter = true;
        }
    } else if (std::holds_alternative<scene::LightProperties>(inspectorPropertyStartValue_)) {
        if (const scene::LightComponent* light =
                object.tryGetComponent<scene::LightComponent>()) {
            after = light->properties;
            hasAfter = true;
        }
    }

    if (hasAfter) {
        pushSceneEditCommand(
            inspectorPropertyEditingObject_,
            inspectorPropertyEditingSceneLifetime_,
            inspectorPropertyStartValue_,
            std::move(after));
    }
    inspectorPropertyEditing_ = false;
    inspectorPropertyEditingObject_ = scene::kNullSceneEntity;
    inspectorPropertyEditingSceneLifetime_ = 0;
    inspectorPropertyStartValue_ = float4x4::Identity();
}

bool EditorApplication::applySceneEditValue(
    scene::SceneEntity object,
    const SceneEditValue& value)
{
    if (const auto* placement = std::get_if<TerrainPlacementEditValue>(&value)) {
        const auto previousObject = scene_.terrainPlacementObject(placement->id);
        std::string error;
        if (!scene_.setTerrainPlacementEnabled(placement->id, placement->enabled, error)) {
            sceneStatus_ = std::move(error);
            return false;
        }
        if (!placement->enabled && sceneSelection_.object == previousObject) { sceneSelection_ = {}; }
        notifyScenePropertiesChanged();
        return true;
    }
    if (const auto* transform = std::get_if<WorldItemTransformEditValue>(&value)) {
        const auto current = worldItemTransform(transform->item);
        return current && (editor::worldItemGizmoTransformsEqual(*current, transform->transform, transform->operation) ||
            setWorldItemTransform(transform->item, transform->transform, transform->operation));
    }
    if (const auto* transform = std::get_if<DecalTransformEditValue>(&value)) {
        const auto* decal = findDecal(transform->id);
        return decal && setDecalWorldMatrix(*decal, transform->worldMatrix);
    }
    if (const auto* transform = std::get_if<PrimitiveTransformEditValue>(&value)) {
        if (!scene_.setRenderNodeLocalTransform(transform->renderNodeIndex, transform->localTransform)) { return false; }
        notifySceneTransformChanged(true);
        return true;
    }
    if (const auto* material = std::get_if<MaterialEditValue>(&value)) {
        if (material->materialIndex < 0 ||
            static_cast<size_t>(material->materialIndex) >= scene_.materials().size()) {
            return false;
        }
        const auto& current = scene_.materials()[material->materialIndex];
        const bool alphaMaskChanged = (current.alphaMode == "MASK") != (material->properties.alphaMode == "MASK");
        if (scene::materialPropertiesEqual(current, material->properties)) {
            return true;
        }
        if (!scene_.setMaterialProperties(material->materialIndex, material->properties)) {
            return false;
        }
        notifySceneMaterialsChanged(alphaMaskChanged);
        return true;
    }
    if (const float4x4* matrix = std::get_if<float4x4>(&value)) {
        const uint64_t previousGeometryTransformRevision = scene_.geometryTransformRevision();
        if (!scene_.setObjectLocalMatrix(object, *matrix)) {
            return false;
        }
        notifySceneTransformChanged(
            previousGeometryTransformRevision != scene_.geometryTransformRevision());
        return true;
    }
    if (const scene::CameraProperties* camera =
            std::get_if<scene::CameraProperties>(&value)) {
        if (!scene_.setObjectCameraProperties(object, *camera)) {
            return false;
        }
        notifyScenePropertiesChanged();
        return true;
    }
    const scene::LightProperties* light = std::get_if<scene::LightProperties>(&value);
    if (light == nullptr || !scene_.setObjectLightProperties(object, *light)) {
        return false;
    }
    renderWorld_.setLighting(scene_.lighting());
    renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
    notifyScenePropertiesChanged();
    return true;
}

void EditorApplication::updateSceneDirtyState()
{
    const bool transformDirty = savedTransformCommandCursor_ < 0 ||
        static_cast<int64_t>(transformCommandCursor_) != savedTransformCommandCursor_;
    scene_.setDirty(sceneNonTransformDirty_ || transformDirty);
}

void EditorApplication::finishViewportGizmoTransaction()
{
    if (gizmoWasUsing_ && gizmoEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()) {
        const auto editedObject = scene_.sceneGraph().object(gizmoEditingObject_);
        if (const auto* primitive = std::get_if<PrimitiveTransformEditValue>(&gizmoStartValue_)) {
            const auto& instance = scene_.renderNodes()[primitive->renderNodeIndex];
            pushSceneEditCommand(gizmoEditingObject_, gizmoEditingSceneLifetime_, gizmoStartValue_,
                PrimitiveTransformEditValue{primitive->renderNodeIndex, instance.localTransform});
        } else if (const auto* before = std::get_if<DecalTransformEditValue>(&gizmoStartValue_)) {
            if (const auto* decal = findDecal(before->id)) {
                pushSceneEditCommand(scene::kNullSceneEntity, gizmoEditingSceneLifetime_, gizmoStartValue_,
                    DecalTransformEditValue{decal->id, decal->worldFromDecal});
            }
        } else if (const auto* before = std::get_if<WorldItemTransformEditValue>(&gizmoStartValue_)) {
            if (const auto after = worldItemTransform(before->item)) {
                pushSceneEditCommand(scene::kNullSceneEntity, gizmoEditingSceneLifetime_, gizmoStartValue_,
                    WorldItemTransformEditValue{before->item, *after, before->operation});
            }
        } else if (const auto* transform = editedObject.tryGetComponent<scene::TransformComponent>()) {
            pushSceneEditCommand(gizmoEditingObject_, gizmoEditingSceneLifetime_, gizmoStartValue_, transform->localMatrix);
        }
    }
    if (ImGuizmo::IsUsingAny()) {
        ImGuizmo::Enable(false);
        ImGuizmo::Enable(true);
    }
    gizmoWasUsing_ = false;
    gizmoStartValue_ = float4x4::Identity();
    gizmoEditingObject_ = scene::kNullSceneEntity;
    gizmoEditingSceneLifetime_ = 0;
    viewportGizmoCapturingMouse_ = false;
}

void EditorApplication::finishActiveTransformTransactions()
{
    if (gizmoWasUsing_) { finishViewportGizmoTransaction(); }
    if (inspectorTransformEditing_) {
        const scene::ConstSceneObject editedObject =
            inspectorEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()
            ? scene_.sceneGraph().object(inspectorEditingObject_)
            : scene::ConstSceneObject{};
        if (const scene::TransformComponent* transform =
                editedObject.tryGetComponent<scene::TransformComponent>()) {
            pushTransformCommand(
                inspectorEditingObject_,
                inspectorEditingSceneLifetime_,
                inspectorStartLocalMatrix_,
                transform->localMatrix);
        }
        inspectorTransformEditing_ = false;
        inspectorEditingObject_ = scene::kNullSceneEntity;
        inspectorEditingSceneLifetime_ = 0;
    }
    finishActiveInspectorPropertyTransaction();
}

void EditorApplication::undoTransform()
{
    finishActiveTransformTransactions();
    if (transformCommandCursor_ == 0) {
        return;
    }
    --transformCommandCursor_;
    const SceneEditCommand& command = transformCommands_[transformCommandCursor_];
    if (command.sceneLifetimeRevision != scene_.sceneGraph().lifetimeRevision() ||
        !applySceneEditValue(command.object, command.before)) {
        ++transformCommandCursor_;
        return;
    }
    updateSceneDirtyState();
}

void EditorApplication::redoTransform()
{
    finishActiveTransformTransactions();
    if (transformCommandCursor_ >= transformCommands_.size()) {
        return;
    }
    const SceneEditCommand& command = transformCommands_[transformCommandCursor_];
    if (command.sceneLifetimeRevision != scene_.sceneGraph().lifetimeRevision() ||
        !applySceneEditValue(command.object, command.after)) {
        return;
    }
    ++transformCommandCursor_;
    updateSceneDirtyState();
}

void EditorApplication::resetTransformHistory()
{
    terrainPlacementKind_.reset();
    transformCommands_.clear();
    transformCommandCursor_ = 0;
    savedTransformCommandCursor_ = 0;
    gizmoWasUsing_ = false;
    gizmoEditingObject_ = scene::kNullSceneEntity;
    gizmoEditingSceneLifetime_ = 0;
    inspectorTransformEditing_ = false;
    inspectorEditingObject_ = scene::kNullSceneEntity;
    inspectorEditingSceneLifetime_ = 0;
    inspectorPropertyEditing_ = false;
    inspectorPropertyEditingObject_ = scene::kNullSceneEntity;
    inspectorPropertyEditingSceneLifetime_ = 0;
    inspectorPropertyStartValue_ = float4x4::Identity();
    sceneNonTransformDirty_ = false;
    environmentEditBaselineValid_ = false;
    environmentEditBaselineUserEdited_ = false;
    environmentEditBaselineFromSample_ = false;
    scenePicker_.clear();
    scene_.setDirty(false);
}

void EditorApplication::saveScene()
{
    finishActiveTransformTransactions();
    if (!scene_.valid()) {
        sceneStatus_ = "No scene is open.";
        return;
    }
    std::string message;
    if (!scene_.save(message)) {
        sceneStatus_ = message.empty() ? "Failed to save scene document." : message;
        return;
    }
    const bool persistedEnvironmentEdit = sceneNonTransformDirty_ &&
        environmentEditBaselineValid_;
    savedTransformCommandCursor_ = static_cast<int64_t>(transformCommandCursor_);
    sceneNonTransformDirty_ = false;
    if (persistedEnvironmentEdit) {
        environmentUserEdited_ = false;
    }
    environmentEditBaselineValid_ = false;
    environmentEditBaselineUserEdited_ = false;
    environmentEditBaselineFromSample_ = false;
    scene_.setDirty(false);
    sceneStatus_ = "Saved scene overrides: " + scene_.documentPath().string();
}

void EditorApplication::requestPendingSceneAction(
    PendingSceneAction action,
    std::filesystem::path path,
    std::string value)
{
    finishActiveTransformTransactions();
    pendingSceneAction_ = action;
    pendingScenePath_ = std::move(path);
    pendingSceneValue_ = std::move(value);
    if (!scene_.dirty()) {
        executePendingSceneAction();
    }
}

void EditorApplication::executePendingSceneAction()
{
    const PendingSceneAction action = pendingSceneAction_;
    const std::filesystem::path path = std::move(pendingScenePath_);
    const std::string value = std::move(pendingSceneValue_);
    pendingSceneAction_ = PendingSceneAction::None;
    pendingScenePath_.clear();
    pendingSceneValue_.clear();

    switch (action) {
    case PendingSceneAction::Clear:
        cancelSceneLoad();
        samplePipelineCache_.reset();
        scene_.clear();
        renderWorld_.setLighting({});
        renderWorld_.setWorldEnvironment({});
        renderWorld_.notifySceneChanged();
        resetTransformHistory();
        sceneSelection_ = SceneSelection{};
        historyResources_.invalidateAll();
        viewportPreviewValid_ = false;
        sceneStatus_ = "No scene loaded.";
        break;
    case PendingSceneAction::Exit:
        running_ = false;
        break;
    case PendingSceneAction::LoadScene:
        copyToBuffer(path.string(), sceneFilePath_, sizeof(sceneFilePath_));
        loadScene();
        break;
    case PendingSceneAction::LoadRenderGraph:
        copyToBuffer(path.string(), graphFilePath_, sizeof(graphFilePath_));
        loadRenderGraph();
        break;
    case PendingSceneAction::LoadSample:
        loadBuiltInSample(value.c_str());
        break;
    case PendingSceneAction::CommitLoadedScene:
        if (readySceneLoad_ != nullptr) {
            commitLoadedScene(std::move(readySceneLoad_));
        }
        break;
    case PendingSceneAction::None:
        break;
    }
}

void EditorApplication::drawUnsavedSceneModal()
{
    if (pendingSceneAction_ == PendingSceneAction::None || !scene_.dirty()) {
        return;
    }
    ImGui::OpenPopup("Unsaved Scene Changes");
    if (!ImGui::BeginPopupModal(
            "Unsaved Scene Changes",
            nullptr,
            ImGuiWindowFlags_AlwaysAutoResize)) {
        return;
    }
    ImGui::TextWrapped(
        "Save changes to %s before continuing?",
        scene_.documentPath().string().c_str());
    ImGui::Spacing();
    if (ImGui::Button("Save", ImVec2(100.0f * mainScale_, 0.0f))) {
        saveScene();
        if (!scene_.dirty()) {
            ImGui::CloseCurrentPopup();
            executePendingSceneAction();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Discard", ImVec2(100.0f * mainScale_, 0.0f))) {
        if (pendingSceneAction_ == PendingSceneAction::Exit) {
            ImGui::CloseCurrentPopup();
            executePendingSceneAction();
            ImGui::EndPopup();
            return;
        }
        std::string message;
        if (!scene_.revert(message)) {
            sceneStatus_ = message.empty()
                ? "Failed to discard scene changes."
                : "Failed to discard scene changes: " + message;
        } else {
            renderWorld_.setLighting(scene_.lighting());
            renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
            sceneSelection_ = SceneSelection{};
            renderWorld_.notifySceneChanged();
            if (environmentEditBaselineValid_) {
                renderWorld_.setEnvironment(environmentEditBaseline_);
                environmentUserEdited_ = environmentEditBaselineUserEdited_;
                environmentFromSample_ = environmentEditBaselineFromSample_;
                preserveSampleEnvironmentForNextSceneLoad_ = environmentFromSample_;
            }
            resetTransformHistory();
            historyResources_.invalidateAll();
            historyFrameIndex_ = 0;
            viewportPreviewValid_ = false;
            viewportPreviewNeedsRender_ = true;
            sceneStatus_ = std::move(message);
            ImGui::CloseCurrentPopup();
            executePendingSceneAction();
        }
    }
    ImGui::SameLine();
    if (ImGui::Button("Cancel", ImVec2(100.0f * mainScale_, 0.0f))) {
        if (pendingSceneAction_ == PendingSceneAction::CommitLoadedScene) {
            if (graphExecutor_ != nullptr) {
                graphExecutor_->cancelSceneResourcePreparation();
            }
            readySceneLoad_.reset();
            pendingSceneLoad_ = {};
            pendingSceneLoadPath_.clear();
            sceneStatus_ = "Loaded scene switch cancelled.";
        }
        pendingSceneAction_ = PendingSceneAction::None;
        pendingScenePath_.clear();
        pendingSceneValue_.clear();
        ImGui::CloseCurrentPopup();
    }
    ImGui::EndPopup();
}

void EditorApplication::drawSelectedNodeTransformInspector()
{
    const scene::ConstSceneObject object = selectedSceneObject();
    if (!object) {
        return;
    }
    if (object.hasComponent<scene::GeneratedComponent>()) {
        ImGui::TextDisabled("Generated scene objects are read-only.");
        return;
    }
    if (!object.hasComponent<scene::SourceNodeComponent>()) {
        ImGui::TextDisabled("Runtime-only object transforms are not serialized and are read-only.");
        return;
    }
    if (inspectorPropertyEditing_) {
        ImGui::TextDisabled("Finish the component property edit before using transform controls.");
        return;
    }
    if (gizmoWasUsing_ || ImGuizmo::IsUsingAny()) {
        ImGui::TextDisabled("Finish the viewport gizmo edit before using Inspector controls.");
        return;
    }
    if (inspectorTransformEditing_ &&
        (inspectorEditingObject_ != object.entity() ||
            inspectorEditingSceneLifetime_ != scene_.sceneGraph().lifetimeRevision())) {
        const scene::ConstSceneObject editedObject =
            inspectorEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()
            ? scene_.sceneGraph().object(inspectorEditingObject_)
            : scene::ConstSceneObject{};
        if (const scene::TransformComponent* editedTransform =
                editedObject.tryGetComponent<scene::TransformComponent>()) {
            pushTransformCommand(
                inspectorEditingObject_,
                inspectorEditingSceneLifetime_,
                inspectorStartLocalMatrix_,
                editedTransform->localMatrix);
        }
        inspectorTransformEditing_ = false;
        inspectorEditingObject_ = scene::kNullSceneEntity;
        inspectorEditingSceneLifetime_ = 0;
    }
    const scene::TransformComponent* transform =
        object.tryGetComponent<scene::TransformComponent>();
    if (transform == nullptr) {
        return;
    }

    const float4x4 originalLocal = transform->localMatrix;
    const bool finite = matrixIsFinite(originalLocal);
    const float determinant = affineDeterminant(originalLocal);
    const bool singular = !finite ||
        !std::isfinite(determinant) || std::abs(determinant) <= 0.0000001f;
    const bool shear = !singular && matrixHasShear(originalLocal);
    const bool reflection = !singular && determinant < 0.0f;
    float translation[3] = {
        originalLocal.a03,
        originalLocal.a13,
        originalLocal.a23,
    };
    float rotation[3] = {};
    float scale[3] = {1.0f, 1.0f, 1.0f};
    if (!singular) {
        ImGuizmo::DecomposeMatrixToComponents(originalLocal.a, translation, rotation, scale);
        translation[0] = originalLocal.a03;
        translation[1] = originalLocal.a13;
        translation[2] = originalLocal.a23;
    }

    const bool terrainAnchor = scene_.terrainPlacementForObject(object.entity()) != nullptr;
    ImGui::TextUnformatted(terrainAnchor ? "Terrain Anchor" : "Local Transform");
    if (!finite) {
        ImGui::TextDisabled("Read-only: the local matrix contains non-finite values.");
    } else if (singular) {
        ImGui::TextDisabled("Singular transform: only translation can be edited safely.");
    } else if (shear) {
        ImGui::TextDisabled("Shear detected: only translation can be edited safely.");
    } else if (reflection) {
        ImGui::TextDisabled("Reflected transform: rotation and scale are read-only.");
    }

    const auto applyEdit = [&](bool changed, bool translationOnly) {
        if (ImGui::IsItemActivated()) {
            inspectorStartLocalMatrix_ = originalLocal;
            inspectorTransformEditing_ = true;
            inspectorEditingObject_ = object.entity();
            inspectorEditingSceneLifetime_ = scene_.sceneGraph().lifetimeRevision();
        }
        if (changed) {
            float4x4 edited = originalLocal;
            bool validEdit = true;
            if (translationOnly) {
                edited.a03 = translation[0];
                edited.a13 = translation[1];
                edited.a23 = translation[2];
            } else {
                constexpr float kMinimumEditableScale = 0.0001f;
                if (scale[0] <= kMinimumEditableScale ||
                    scale[1] <= kMinimumEditableScale ||
                    scale[2] <= kMinimumEditableScale) {
                    sceneStatus_ = "Scale edit rejected: scale components must remain positive and non-zero.";
                    validEdit = false;
                } else {
                    ImGuizmo::RecomposeMatrixFromComponents(translation, rotation, scale, edited.a);
                    const float editedDeterminant = affineDeterminant(edited);
                    if (!matrixIsFinite(edited) || !std::isfinite(editedDeterminant) ||
                        editedDeterminant <= 0.0000001f) {
                        sceneStatus_ = "Transform edit rejected: the result would be singular or reflected.";
                        validEdit = false;
                    }
                }
            }
            if (validEdit) {
                const uint64_t previousGeometryTransformRevision = scene_.geometryTransformRevision();
                if (scene_.setObjectLocalMatrix(object.entity(), edited)) {
                    notifySceneTransformChanged(
                        previousGeometryTransformRevision != scene_.geometryTransformRevision());
                }
            }
        }
        if (ImGui::IsItemDeactivatedAfterEdit() && inspectorTransformEditing_) {
            const scene::ConstSceneObject editedObject =
                inspectorEditingSceneLifetime_ == scene_.sceneGraph().lifetimeRevision()
                ? scene_.sceneGraph().object(inspectorEditingObject_)
                : scene::ConstSceneObject{};
            if (const scene::TransformComponent* editedTransform =
                    editedObject.tryGetComponent<scene::TransformComponent>()) {
                pushTransformCommand(
                    inspectorEditingObject_,
                    inspectorEditingSceneLifetime_,
                    inspectorStartLocalMatrix_,
                    editedTransform->localMatrix);
            }
            inspectorTransformEditing_ = false;
            inspectorEditingObject_ = scene::kNullSceneEntity;
            inspectorEditingSceneLifetime_ = 0;
        }
    };

    if (terrainAnchor) {
        ImGui::BeginDisabled(!finite);
        float worldXZ[] = {translation[0], translation[2]};
        const bool changed = ImGui::DragFloat2("World X / Z", worldXZ, 0.01f);
        translation[0] = worldXZ[0];
        translation[2] = worldXZ[1];
        applyEdit(changed, true);
        ImGui::EndDisabled();
        const auto& world = transform->worldMatrix;
        ImGui::TextDisabled("Height %.3f", world.a13);
        ImGui::TextDisabled("Surface normal (%.3f, %.3f, %.3f)", world.a01, world.a11, world.a21);
        return;
    }

    ImGui::BeginDisabled(!finite);
    const bool translationChanged = ImGui::DragFloat3("Position", translation, 0.01f);
    applyEdit(translationChanged, true);
    ImGui::EndDisabled();

    ImGui::BeginDisabled(singular || shear || reflection);
    const bool rotationChanged = ImGui::DragFloat3("Rotation", rotation, 0.25f);
    applyEdit(rotationChanged, false);
    const bool scaleChanged = ImGui::DragFloat3("Scale", scale, 0.01f);
    applyEdit(scaleChanged, false);
    ImGui::EndDisabled();

    ImGui::Spacing();
    ImGui::TextUnformatted("World Transform (read-only)");
    for (uint32_t row = 0; row < 4; ++row) {
        const float4 values = transform->worldMatrix.Row(row);
        ImGui::TextDisabled("% .5f  % .5f  % .5f  % .5f", values.x, values.y, values.z, values.w);
    }
}

void EditorApplication::drawSelectedCameraComponentInspector()
{
    const scene::ConstSceneObject object = selectedSceneObject();
    const scene::CameraComponent* component =
        object.tryGetComponent<scene::CameraComponent>();
    if (component == nullptr) {
        ImGui::TextDisabled("CameraComponent is unavailable; properties are read-only.");
        return;
    }

    const scene::RenderCamera* snapshot = nullptr;
    if (component->renderCameraIndex >= 0 &&
        static_cast<size_t>(component->renderCameraIndex) < scene_.cameras().size()) {
        const scene::RenderCamera& candidate =
            scene_.cameras()[static_cast<size_t>(component->renderCameraIndex)];
        if (candidate.object == object.entity()) {
            snapshot = &candidate;
        }
    }

    const scene::CameraProperties& properties = component->properties;
    const bool supportedType = properties.type == scene::CameraType::Perspective ||
        properties.type == scene::CameraType::Orthographic;
    const char* readOnlyReason = nullptr;
    if (object.hasComponent<scene::GeneratedComponent>()) {
        readOnlyReason = "Generated cameras are runtime-owned and cannot be saved.";
    } else if (!object.hasComponent<scene::SourceNodeComponent>()) {
        readOnlyReason = "Runtime-only cameras are read-only until document serialization is available.";
    } else if (!scene::validCameraProperties(properties)) {
        readOnlyReason = "The source camera contains values unsupported by the editor and is read-only.";
    } else if (snapshot == nullptr) {
        readOnlyReason = "Camera render snapshot mapping is unavailable; properties are read-only.";
    } else if (!supportedType) {
        readOnlyReason = "This camera projection type is not supported by the Inspector.";
    } else if (gizmoWasUsing_ || inspectorTransformEditing_ || ImGuizmo::IsUsingAny()) {
        readOnlyReason = "Finish the active transform edit before changing camera properties.";
    } else if (inspectorPropertyEditing_ &&
        (inspectorPropertyEditingObject_ != object.entity() ||
            inspectorPropertyEditingSceneLifetime_ != scene_.sceneGraph().lifetimeRevision() ||
            !std::holds_alternative<scene::CameraProperties>(inspectorPropertyStartValue_))) {
        readOnlyReason = "Finish the active component edit before changing camera properties.";
    }

    ImGui::PushID("CameraComponentInspector");
    ImGui::TextUnformatted("CameraComponent");
    if (snapshot != nullptr) {
        ImGui::Text("Name: %s", snapshot->name.c_str());
    }
    ImGui::Text("Type: %s (read-only)", scene::cameraTypeName(properties.type));
    if (readOnlyReason != nullptr) {
        ImGui::TextDisabled("%s", readOnlyReason);
    }

    scene::CameraProperties edited = properties;
    bool changed = false;
    bool editDeactivated = false;
    const auto trackEditItem = [this, &object, &properties, &editDeactivated]() {
        if (ImGui::IsItemActivated()) {
            beginInspectorPropertyEdit(
                object.entity(),
                scene_.sceneGraph().lifetimeRevision(),
                properties);
        }
        editDeactivated = ImGui::IsItemDeactivated() || editDeactivated;
    };
    constexpr double kRadiansToDegrees = 57.2957795130823208768;
    constexpr double kDegreesToRadians = 0.01745329251994329577;
    constexpr float kSmallStep = 0.01f;
    constexpr float kAngleStep = 0.1f;
    constexpr double kPositiveMinimum = 0.000001;
    constexpr double kMaximumValue = 1000000000000.0;
    constexpr double kMinimumFovDegrees = 1.0;
    constexpr double kMaximumFovDegrees = 179.0;
    constexpr double kMaximumAspectRatio = 100.0;
    constexpr double kAutomaticValue = 0.0;

    ImGui::BeginDisabled(readOnlyReason != nullptr);
    if (properties.type == scene::CameraType::Perspective) {
        double fovDegrees = edited.yfov * kRadiansToDegrees;
        if (ImGui::DragScalar(
                "Vertical FOV (deg)",
                ImGuiDataType_Double,
                &fovDegrees,
                kAngleStep,
                &kMinimumFovDegrees,
                &kMaximumFovDegrees,
                "%.3f",
                ImGuiSliderFlags_AlwaysClamp)) {
            edited.yfov = fovDegrees * kDegreesToRadians;
            changed = true;
        }
        trackEditItem();
        const bool aspectChanged = ImGui::DragScalar(
            "Aspect Ratio",
            ImGuiDataType_Double,
            &edited.aspectRatio,
            kSmallStep,
            &kAutomaticValue,
            &kMaximumAspectRatio,
            "%.6f",
            ImGuiSliderFlags_AlwaysClamp);
        trackEditItem();
        changed = aspectChanged || changed;
        if (edited.aspectRatio == 0.0) {
            ImGui::TextDisabled("Aspect: auto (uses the render target aspect)");
        } else {
            ImGui::TextDisabled("Set Aspect Ratio to 0 for auto.");
        }
    } else if (properties.type == scene::CameraType::Orthographic) {
        const bool xmagChanged = ImGui::DragScalar(
            "X Magnification",
            ImGuiDataType_Double,
            &edited.xmag,
            kSmallStep,
            &kPositiveMinimum,
            &kMaximumValue,
            "%.6f",
            ImGuiSliderFlags_AlwaysClamp);
        trackEditItem();
        changed = xmagChanged || changed;
        const bool ymagChanged = ImGui::DragScalar(
            "Y Magnification",
            ImGuiDataType_Double,
            &edited.ymag,
            kSmallStep,
            &kPositiveMinimum,
            &kMaximumValue,
            "%.6f",
            ImGuiSliderFlags_AlwaysClamp);
        trackEditItem();
        changed = ymagChanged || changed;
    }

    const double nearMinimum = properties.type == scene::CameraType::Perspective
        ? kPositiveMinimum
        : kAutomaticValue;
    const bool nearChanged = ImGui::DragScalar(
        "Z Near",
        ImGuiDataType_Double,
        &edited.znear,
        kSmallStep,
        &nearMinimum,
        &kMaximumValue,
        "%.6f",
        ImGuiSliderFlags_AlwaysClamp);
    trackEditItem();
    changed = nearChanged || changed;
    const double farMinimum = properties.type == scene::CameraType::Perspective
        ? kAutomaticValue
        : std::min(edited.znear + kPositiveMinimum, kMaximumValue);
    const bool farChanged = ImGui::DragScalar(
        "Z Far",
        ImGuiDataType_Double,
        &edited.zfar,
        kSmallStep,
        &farMinimum,
        &kMaximumValue,
        "%.6f",
        ImGuiSliderFlags_AlwaysClamp);
    trackEditItem();
    changed = farChanged || changed;
    if (properties.type == scene::CameraType::Perspective) {
        if (edited.zfar == 0.0) {
            ImGui::TextDisabled("Z Far: infinite");
        } else {
            ImGui::TextDisabled("Set Z Far to 0 for an infinite far plane.");
        }
    }
    ImGui::EndDisabled();

    if (changed) {
        if (!inspectorPropertyEditing_) {
            beginInspectorPropertyEdit(
                object.entity(),
                scene_.sceneGraph().lifetimeRevision(),
                properties);
        }
        if (scene_.setObjectCameraProperties(object.entity(), edited)) {
            notifyScenePropertiesChanged();
            sceneStatus_ = "Updated CameraComponent properties.";
        } else {
            sceneStatus_ = "Camera property edit rejected; the previous values were preserved.";
        }
    }
    if (editDeactivated) {
        finishActiveInspectorPropertyTransaction();
    }
    ImGui::PopID();
}

void EditorApplication::drawSelectedLightComponentInspector()
{
    const scene::ConstSceneObject object = selectedSceneObject();
    const scene::LightComponent* component =
        object.tryGetComponent<scene::LightComponent>();
    if (component == nullptr) {
        ImGui::TextDisabled("LightComponent is unavailable; properties are read-only.");
        return;
    }

    const scene::RenderLight* snapshot = nullptr;
    if (component->renderLightIndex >= 0 &&
        static_cast<size_t>(component->renderLightIndex) < scene_.lights().size()) {
        const scene::RenderLight& candidate =
            scene_.lights()[static_cast<size_t>(component->renderLightIndex)];
        if (candidate.object == object.entity()) {
            snapshot = &candidate;
        }
    }

    const scene::LightProperties& properties = component->properties;
    const bool directional = properties.type == "directional";
    const bool point = properties.type == "point";
    const bool spot = properties.type == "spot";
    const bool supportedType = point || spot;
    const auto& nativeLights = scene_.lighting().lights;
    const auto nativeLight = std::find_if(nativeLights.begin(), nativeLights.end(),
        [&object](const scene::PunctualLight& candidate) {
            return candidate.imported.has_value() && candidate.imported->object == object.entity();
        });
    const bool hasNativeLight = nativeLight != nativeLights.end();
    const auto nativeLightIndex = static_cast<size_t>(nativeLight - nativeLights.begin());
    const char* readOnlyReason = nullptr;
    if (object.hasComponent<scene::GeneratedComponent>()) {
        readOnlyReason = "Generated lights are runtime-owned and cannot be saved.";
    } else if (!object.hasComponent<scene::SourceNodeComponent>()) {
        readOnlyReason = "Runtime-only lights are read-only until document serialization is available.";
    } else if (!scene::validLightProperties(properties)) {
        readOnlyReason = "The source light contains values unsupported by the editor and is read-only.";
    } else if (snapshot == nullptr) {
        readOnlyReason = "Light render snapshot mapping is unavailable; properties are read-only.";
    } else if (!supportedType) {
        readOnlyReason = "This light type is not supported by the Inspector.";
    } else if (snapshot->virtualLightSceneIdentity != 0 && !hasNativeLight) {
        readOnlyReason = "The imported virtual light was removed. Its source metadata is read-only.";
    } else if (gizmoWasUsing_ || inspectorTransformEditing_ || ImGuizmo::IsUsingAny()) {
        readOnlyReason = "Finish the active transform edit before changing light properties.";
    } else if (inspectorPropertyEditing_ &&
        (inspectorPropertyEditingObject_ != object.entity() ||
            inspectorPropertyEditingSceneLifetime_ != scene_.sceneGraph().lifetimeRevision() ||
            !std::holds_alternative<scene::LightProperties>(inspectorPropertyStartValue_))) {
        readOnlyReason = "Finish the active component edit before changing light properties.";
    }

    ImGui::PushID("LightComponentInspector");
    ImGui::TextUnformatted("LightComponent");
    if (snapshot != nullptr) {
        ImGui::Text("Name: %s", snapshot->name.c_str());
    }
    ImGui::Text("Type: %s (read-only)", properties.type.c_str());
    if (readOnlyReason != nullptr) {
        ImGui::TextDisabled("%s", readOnlyReason);
    }

    scene::LightProperties edited = properties;
    bool changed = false;
    bool editDeactivated = false;
    const auto trackEditItem = [this, &object, &properties, &editDeactivated]() {
        if (ImGui::IsItemActivated()) {
            beginInspectorPropertyEdit(
                object.entity(),
                scene_.sceneGraph().lifetimeRevision(),
                properties);
        }
        editDeactivated = ImGui::IsItemDeactivated() || editDeactivated;
    };
    float color[3] = {edited.color.x, edited.color.y, edited.color.z};
    constexpr double kRadiansToDegrees = 57.2957795130823208768;
    constexpr double kDegreesToRadians = 0.01745329251994329577;
    constexpr float kSmallStep = 0.01f;
    constexpr float kIntensityStep = 0.1f;
    constexpr float kAngleStep = 0.1f;
    constexpr double kMinimumValue = 0.0;
    constexpr double kMaximumValue = 1000000000000.0;
    constexpr double kMaximumConeDegrees = 90.0;

    ImGui::BeginDisabled(readOnlyReason != nullptr);
    if (ImGui::ColorEdit3("Color", color, ImGuiColorEditFlags_Float)) {
        edited.color = float3(color[0], color[1], color[2]);
        changed = true;
    }
    trackEditItem();
    ImGui::BeginDisabled(hasNativeLight && nativeLight->iesProfile && nativeLight->useIESIntensity);
    if (ImGui::BeginCombo("Intensity unit", scene::lightUnitName(edited.intensityUnit))) {
        for (scene::LightUnit unit : {scene::LightUnit::Lux, scene::LightUnit::Candela,
                 scene::LightUnit::Lumens, scene::LightUnit::EV100}) {
            if (!scene::validLightUnit(edited.type, unit)) { continue; }
            if (ImGui::Selectable(scene::lightUnitName(unit), edited.intensityUnit == unit)) {
                const double si = scene::lightIntensitySI(edited.type, edited.intensityUnit,
                    edited.intensity, edited.innerConeAngle, edited.outerConeAngle);
                if (unit != scene::LightUnit::EV100 || si > 0.0) {
                    beginInspectorPropertyEdit(object.entity(), scene_.sceneGraph().lifetimeRevision(), properties);
                    edited.intensity = scene::lightIntensityFromSI(edited.type, unit, si,
                        edited.innerConeAngle, edited.outerConeAngle);
                    edited.intensityUnit = unit;
                    changed = true;
                    editDeactivated = true;
                }
            }
        }
        ImGui::EndCombo();
    }
    const double minimumIntensity = edited.intensityUnit == scene::LightUnit::EV100 ? -32.0 : 0.0;
    const double maximumIntensity = edited.intensityUnit == scene::LightUnit::EV100 ? 38.0 : kMaximumValue;
    const bool intensityChanged = ImGui::DragScalar(
        "Intensity",
        ImGuiDataType_Double,
        &edited.intensity,
        kIntensityStep,
        &minimumIntensity,
        &maximumIntensity,
        "%.3f",
        ImGuiSliderFlags_AlwaysClamp);
    trackEditItem();
    changed = intensityChanged || changed;
    ImGui::EndDisabled();

    if (point || spot) {
        const double maxSourceRadius = 10000.0;
        const bool radiusChanged = ImGui::DragScalar("Shadow source radius (m)", ImGuiDataType_Double,
            &edited.sourceRadius, kSmallStep, &kMinimumValue, &maxSourceRadius, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        trackEditItem();
        changed = radiusChanged || changed;
        const double maxScattering = 65504.0;
        changed |= ImGui::DragScalar("Volumetric scattering intensity", ImGuiDataType_Double,
            &edited.volumetricScatteringIntensity, 0.02f, &kMinimumValue, &maxScattering, "%.3f", ImGuiSliderFlags_AlwaysClamp);
        trackEditItem();
        changed |= ImGui::Checkbox("Cast volumetric shadow", &edited.castVolumetricShadow);
        trackEditItem();
        const bool rangeChanged = ImGui::DragScalar(
            "Range",
            ImGuiDataType_Double,
            &edited.range,
            kSmallStep,
            &kMinimumValue,
            &kMaximumValue,
            "%.3f",
            ImGuiSliderFlags_AlwaysClamp);
        trackEditItem();
        changed = rangeChanged || changed;
        if (edited.range == 0.0) {
            ImGui::TextDisabled("Range: unbounded");
        } else {
            ImGui::TextDisabled("Set Range to 0 for an unbounded light.");
        }
    } else if (directional) {
        ImGui::TextDisabled("Range is not supported by directional lights.");
    }

    if (spot) {
        double innerDegrees = edited.innerConeAngle * kRadiansToDegrees;
        double outerDegrees = edited.outerConeAngle * kRadiansToDegrees;
        if (ImGui::DragScalar(
                "Inner Cone (deg)",
                ImGuiDataType_Double,
                &innerDegrees,
                kAngleStep,
                &kMinimumValue,
                &kMaximumConeDegrees,
                "%.3f",
                ImGuiSliderFlags_AlwaysClamp)) {
            edited.innerConeAngle = innerDegrees * kDegreesToRadians;
            changed = true;
        }
        trackEditItem();
        if (ImGui::DragScalar(
                "Outer Cone (deg)",
                ImGuiDataType_Double,
                &outerDegrees,
                kAngleStep,
                &kMinimumValue,
                &kMaximumConeDegrees,
                "%.3f",
                ImGuiSliderFlags_AlwaysClamp)) {
            edited.outerConeAngle = outerDegrees * kDegreesToRadians;
            changed = true;
        }
        trackEditItem();
    } else if (point) {
        ImGui::TextDisabled("Cone angles are not supported by point lights.");
    } else if (directional) {
        ImGui::TextDisabled("Cone angles are not supported by directional lights.");
    }
    ImGui::EndDisabled();

    if (changed) {
        if (!inspectorPropertyEditing_) {
            beginInspectorPropertyEdit(
                object.entity(),
                scene_.sceneGraph().lifetimeRevision(),
                properties);
        }
        if (scene_.setObjectLightProperties(object.entity(), edited)) {
            renderWorld_.setLighting(scene_.lighting());
            renderWorld_.setWorldEnvironment(scene_.worldEnvironment());
            notifyScenePropertiesChanged();
            sceneStatus_ = "Updated LightComponent properties.";
        } else {
            sceneStatus_ = "Light property edit rejected; the previous values were preserved.";
        }
    }
    if (editDeactivated) {
        finishActiveInspectorPropertyTransaction();
    }
    if (hasNativeLight) {
        auto profileLight = scene_.lighting().lights[nativeLightIndex];
        ImGui::Separator();
        ImGui::BeginDisabled(readOnlyReason != nullptr || inspectorPropertyEditing_);
        const bool profileChanged = drawIESProfileControls(profileLight);
        ImGui::EndDisabled();
        if (profileChanged) {
            auto lighting = scene_.lighting();
            lighting.lights[nativeLightIndex] = std::move(profileLight);
            if (scene_.setLighting(std::move(lighting))) {
                renderWorld_.setLighting(scene_.lighting());
                sceneNonTransformDirty_ = true;
                updateSceneDirtyState();
                notifyScenePropertiesChanged();
            } else {
                sceneStatus_ = "IES Profile edit rejected.";
            }
        }
    }
    ImGui::PopID();
}

void EditorApplication::drawViewportGizmo(const ImVec2& min, const ImVec2& max)
{
    viewportGizmoCapturingMouse_ = false;
    const scene::ConstSceneObject object = selectedSceneObject();
    const bool terrainAnchor = scene_.terrainPlacementForObject(object.entity()) != nullptr;
    const auto* instance = selectedRenderNode();
    const auto* decal = selectedDecal();
    const auto worldItem = selectedWorldItem();
    const auto* editingPrimitive = std::get_if<PrimitiveTransformEditValue>(&gizmoStartValue_);
    const auto* editingDecal = std::get_if<DecalTransformEditValue>(&gizmoStartValue_);
    const auto* editingWorldItem = std::get_if<WorldItemTransformEditValue>(&gizmoStartValue_);
    const int32_t editingRenderNodeIndex = editingPrimitive ? editingPrimitive->renderNodeIndex : scene::kInvalidSceneIndex;

    if (gizmoWasUsing_ &&
        (gizmoEditingObject_ != object.entity() ||
            editingRenderNodeIndex != sceneSelection_.renderNodeIndex ||
            (editingDecal ? sceneSelection_.decalId != editingDecal->id : decal != nullptr) ||
            (editingWorldItem ? worldItem != editingWorldItem->item : worldItem.has_value()) ||
            gizmoEditingSceneLifetime_ != scene_.sceneGraph().lifetimeRevision())) {
        finishViewportGizmoTransaction();
    }
    if (!viewportInteractionEnabled_ || inspectorTransformEditing_ ||
        inspectorPropertyEditing_ || (!decal && !worldItem && (!object ||
            object.hasComponent<scene::GeneratedComponent>() ||
            !object.hasComponent<scene::SourceNodeComponent>()))) {
        finishViewportGizmoTransaction();
        return;
    }

    const scene::TransformComponent* transform =
        object.tryGetComponent<scene::TransformComponent>();
    if (!decal && !worldItem && transform == nullptr) {
        finishViewportGizmoTransaction();
        return;
    }
    const auto item = worldItem ? worldItemTransform(*worldItem) : std::nullopt;
    const auto itemMatrix = item ? editor::worldItemGizmoMatrix(*item) : float4x4::Identity();
    const auto& local = worldItem ? itemMatrix : decal ? decal->worldFromDecal :
        instance ? instance->localTransform : transform->localMatrix;
    const auto& world = worldItem ? itemMatrix :
        decal ? decal->worldFromDecal : instance ? instance->worldMatrix : transform->worldMatrix;
    const float minimumDeterminant = decal || instance || worldItem ? 0.0f : 0.0000001f;
    const float localDeterminant = affineDeterminant(local);
    const bool singular = !matrixIsFinite(local) ||
        !std::isfinite(localDeterminant) || std::abs(localDeterminant) <= minimumDeterminant;
    const bool shear = !singular && matrixHasShear(local);
    const bool reflection = !singular && localDeterminant < 0.0f;
    const float worldDeterminant = affineDeterminant(world);
    const bool worldInvalid = !matrixIsFinite(world) ||
        !std::isfinite(worldDeterminant) || std::abs(worldDeterminant) <= minimumDeterminant;
    const bool worldShear = !worldInvalid && matrixHasShear(world);
    const bool worldReflection = !worldInvalid && worldDeterminant < 0.0f;
    const float4x4* parentMatrix = nullptr;
    bool parentSingular = false;
    if (instance) {
        parentMatrix = &transform->worldMatrix;
    } else if (object && !object.hasComponent<scene::RootComponent>()) {
        if (const scene::RelationshipComponent* relationship =
            object.tryGetComponent<scene::RelationshipComponent>();
            relationship != nullptr && relationship->parent != scene::kNullSceneEntity) {
            const scene::ConstSceneObject parent =
                scene_.sceneGraph().object(relationship->parent);
            const scene::TransformComponent* parentTransform =
                parent.tryGetComponent<scene::TransformComponent>();
            if (parentTransform == nullptr) {
                parentSingular = true;
            } else {
                parentMatrix = &parentTransform->worldMatrix;
            }
        }
    }
    bool parentDistortsLinearTransform = false;
    if (parentMatrix) {
        const float parentDeterminant = affineDeterminant(*parentMatrix);
        parentSingular = !std::isfinite(parentDeterminant) ||
            std::abs(parentDeterminant) <= (instance ? 0.0f : 0.0000001f);
        parentDistortsLinearTransform = !parentSingular &&
            (parentDeterminant < 0.0f || matrixHasShear(*parentMatrix) || matrixHasNonUniformScale(*parentMatrix));
    }
    const auto gizmoOperation = gizmoOperation_;
    const bool editsLinearTransform = gizmoOperation != GizmoOperation::Translate;
    // An instance override stores a full affine matrix, including shear from conversion through its owner.
    const bool unsafeLinearEdit = editsLinearTransform &&
        (worldShear || worldReflection || (!instance && (shear || reflection || parentDistortsLinearTransform)));
    const bool operationBlocked = singular || worldInvalid || parentSingular || unsafeLinearEdit;
    if (operationBlocked) {
        const char* reason = singular
            ? "Gizmo disabled: singular local transform"
            : (worldInvalid
                    ? "Gizmo disabled: invalid world transform"
                    : (parentSingular
                            ? "Gizmo disabled: singular parent transform"
                            : instance
                                ? "Rotate/scale disabled: the primitive's world transform contains reflection or shear"
                                : "Rotate/scale disabled: hierarchy contains reflection, shear, or non-uniform parent scale"));
        ImGui::GetWindowDrawList()->AddText(
            ImVec2(min.x + 10.0f, max.y - 28.0f * mainScale_),
            IM_COL32(255, 190, 90, 255),
            reason);
        finishViewportGizmoTransaction();
        return;
    }

    render::RenderGraphProperties properties = viewportCameraProperties();
    ensureCameraProperties(properties, scene_.bounds());
    const ViewportCameraMatrices matrices = viewportCameraMatrices(
        properties["camera"],
        static_cast<float>(viewportView_.renderWidth(viewportTextureWidth_)),
        static_cast<float>(viewportView_.renderHeight(viewportTextureHeight_)));
    const float3 origin(world.a03, world.a13, world.a23);
    float3 pivot = origin;
    float3 localCenter(0.0f);
    if (instance) {
        const auto& primitive = scene_.renderPrimitives()[instance->renderPrimitiveIndex];
        localCenter = primitive.localBounds.center();
        const auto center = world * float4(localCenter, 1.0f);
        pivot = float3(center.x, center.y, center.z);
    }
    // ImGuizmo's clip-Z check does not reject pivots behind a reversed-Z view.
    if (!isWithinViewportDepth(-(matrices.view * float4(pivot, 1.0f)).z, matrices)) {
        finishViewportGizmoTransaction();
        return;
    }
    if (gizmoSmokeInput_) {
        ImVec2 center;
        if (projectWorldToViewport(pivot, matrices, min, max, center)) {
            gizmoSmokeInput_->center = std::array{center.x, center.y};
            gizmoSmokeInput_->gizmoExtent = std::max(max.x - min.x, max.y - min.y);
        }
    }
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    ImGuizmo::SetDrawlist(drawList);
    ImGuizmo::SetRect(min.x, min.y, max.x - min.x, max.y - min.y);
    ImGuizmo::SetOrthographic(matrices.orthographic);

    const auto capabilities = item ? editor::worldItemGizmoCapabilities(*item) : editor::WorldItemGizmoCapabilities{};
    ImGuizmo::OPERATION operation = ImGuizmo::TRANSLATE;
    if (gizmoOperation == GizmoOperation::Rotate) {
        operation = item && gizmoLocal_ && !capabilities.rotateRoll
            ? ImGuizmo::ROTATE_X | ImGuizmo::ROTATE_Y | ImGuizmo::ROTATE_SCREEN
            : ImGuizmo::ROTATE;
    } else if (gizmoOperation == GizmoOperation::Scale) {
        operation = ImGuizmo::SCALE;
    }
    const ImGuizmo::MODE mode = !terrainAnchor && (gizmoOperation == GizmoOperation::Scale || gizmoLocal_)
        ? ImGuizmo::LOCAL
        : ImGuizmo::WORLD;
    const bool useSnap = snapEnabled_ || ImGui::GetIO().KeyCtrl;
    const float step = gizmoOperation == GizmoOperation::Translate
        ? translateSnap_
        : (gizmoOperation == GizmoOperation::Rotate ? rotateSnap_ : scaleSnap_);
    const float snap[3] = {step, step, step};
    float4x4 editedWorld = world;
    editedWorld.a03 = pivot.x;
    editedWorld.a13 = pivot.y;
    editedWorld.a23 = pivot.z;
    const bool cameraDragging = viewportCameraDragButton_ != kNoViewportCameraDragButton;
    if (cameraDragging) { ImGuizmo::Enable(false); }
    const bool maskScaleDepth = item && gizmoOperation == GizmoOperation::Scale &&
        !capabilities.scaleDepth;
    if (terrainAnchor || maskScaleDepth) { ImGuizmo::SetAxisMask(false, terrainAnchor, maskScaleDepth); }
    const int firstVertex = drawList->VtxBuffer.Size;
    if (worldItem) {
        ImGuizmo::PushID(worldItemTypeLabel(worldItem->type));
        ImGuizmo::PushID(reinterpret_cast<const void*>(static_cast<uintptr_t>(worldItem->id)));
    } else {
        if (decal) { ImGuizmo::PushID("DecalProjector"); }
        ImGuizmo::PushID(decal ? static_cast<int>(decal->id) : static_cast<int>(object.entity()));
    }
    if (instance) { ImGuizmo::PushID(sceneSelection_.renderNodeIndex); }
    const bool manipulated = ImGuizmo::Manipulate(
        matrices.view.a,
        matrices.projection.a,
        operation,
        mode,
        editedWorld.a,
        nullptr,
        useSnap ? snap : nullptr);
    const bool usingNow = ImGuizmo::IsUsing();
    const bool overNow = !cameraDragging && ImGuizmo::IsOver();
    if (terrainAnchor || maskScaleDepth) { ImGuizmo::SetAxisMask(false, false, false); }
    if (instance) { ImGuizmo::PopID(); }
    ImGuizmo::PopID();
    if (decal || worldItem) { ImGuizmo::PopID(); }
    if (cameraDragging) { ImGuizmo::Enable(true); }
    if (gizmoSmokeInput_) { gizmoSmokeInput_->drewGizmo = drawList->VtxBuffer.Size != firstVertex; }
    if (usingNow && !gizmoWasUsing_) {
        if (worldItem) {
            gizmoStartValue_ = WorldItemTransformEditValue{*worldItem, *item, gizmoOperation};
        } else if (decal) {
            gizmoStartValue_ = DecalTransformEditValue{decal->id, decal->worldFromDecal};
        } else if (instance) {
            gizmoStartValue_ = PrimitiveTransformEditValue{sceneSelection_.renderNodeIndex, instance->localTransform};
        } else {
            gizmoStartValue_ = transform->localMatrix;
        }
        gizmoEditingObject_ = object.entity();
        gizmoEditingSceneLifetime_ = scene_.sceneGraph().lifetimeRevision();
    }
    if (manipulated) {
        if (instance) {
            const auto pivotOffset = editedWorld * float4(localCenter, 0.0f);
            editedWorld.a03 -= pivotOffset.x;
            editedWorld.a13 -= pivotOffset.y;
            editedWorld.a23 -= pivotOffset.z;
        }
        std::string reason;
        if (!setSelectedObjectWorldMatrix(editedWorld, gizmoOperation, reason) && !reason.empty()) {
            sceneStatus_ = reason;
        }
    }
    if (!usingNow && gizmoWasUsing_) { finishViewportGizmoTransaction(); }
    viewportGizmoCapturingMouse_ = usingNow || overNow || ImGuizmo::IsUsingAny();
    gizmoWasUsing_ = usingNow;
}

void EditorApplication::drawViewportGizmoBounds(const ImVec2& min, const ImVec2& max)
{
    if (!gizmoBoundsVisible_ || !viewportInteractionEnabled_) { return; }

    scene::Bounds bounds;
    std::vector<WorldItemBoundsEdge> worldEdges;
    float4x4 worldFromBounds = float4x4::Identity();
    ImU32 color = IM_COL32(124, 209, 255, 235);
    if (const auto item = selectedWorldItem()) {
        const size_t index = *findWorldItemIndex(*item);
        color = IM_COL32(255, 178, 106, 235);
        switch (item->type) {
        case scene::WorldItemType::LocalFogVolume:
            appendWorldItemBounds(worldEdges, scene_.worldEnvironment().volumetricFog.localVolumes[index]);
            color = IM_COL32(191, 163, 255, 235);
            break;
        case scene::WorldItemType::PunctualLight:
            appendWorldItemBounds(worldEdges, scene_.lighting().lights[index]);
            break;
        case scene::WorldItemType::RectLight:
            appendWorldItemBounds(worldEdges, scene_.lighting().rectLights[index]);
            break;
        }
    } else if (const auto* decal = selectedDecal()) {
        bounds = {.min = float3(-0.5f), .max = float3(0.5f), .valid = true};
        worldFromBounds = decal->worldFromDecal;
        color = IM_COL32(255, 207, 92, 240);
    } else if (const auto* instance = selectedRenderNode()) {
        bounds = scene_.renderPrimitives()[instance->renderPrimitiveIndex].localBounds;
        worldFromBounds = instance->worldMatrix;
    } else if (const auto object = selectedSceneObject()) {
        includeSceneObjectBounds(scene_, object, bounds);
    }
    if (!bounds.valid && worldEdges.empty()) { return; }

    auto properties = viewportCameraProperties();
    ensureCameraProperties(properties, scene_.bounds());
    const auto matrices = viewportCameraMatrices(properties["camera"],
        static_cast<float>(viewportView_.renderWidth(viewportTextureWidth_)),
        static_cast<float>(viewportView_.renderHeight(viewportTextureHeight_)));
    const auto clipFromWorld = matrices.projection * matrices.view;
    const auto project = [&](const float4& clip) {
        return viewportPosition(std::clamp(clip.x / clip.w, -1.0f, 1.0f),
            std::clamp(clip.y / clip.w, -1.0f, 1.0f), min, max);
    };
    auto* drawList = ImGui::GetWindowDrawList();
    drawList->PushClipRect(min, max, true);
    const auto drawEdge = [&](float4 start, float4 end) {
        if (!clipViewportEdge(start, end)) { return; }
        const auto a = project(start);
        const auto b = project(end);
        if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(b.x) || !std::isfinite(b.y) ||
            (a.x == b.x && a.y == b.y)) { return; }
        drawList->AddLine(a, b, IM_COL32(19, 22, 29, 200), 3.5f * mainScale_);
        drawList->AddLine(a, b, color, 1.5f * mainScale_);
        if (gizmoSmokeInput_) { gizmoSmokeInput_->boundsEdges.push_back({a.x, a.y, b.x, b.y}); }
    };
    if (bounds.valid) {
        const auto clipFromBounds = clipFromWorld * worldFromBounds;
        std::array<float4, 8> corners;
        for (uint32_t i = 0; i < corners.size(); ++i) { corners[i] = clipFromBounds * boundsCorner(bounds, i); }
        constexpr std::array<std::array<uint32_t, 2>, 12> edges{{
            {0, 1}, {2, 3}, {4, 5}, {6, 7},
            {0, 2}, {1, 3}, {4, 6}, {5, 7},
            {0, 4}, {1, 5}, {2, 6}, {3, 7},
        }};
        for (const auto& [first, second] : edges) { drawEdge(corners[first], corners[second]); }
    } else {
        for (const auto& edge : worldEdges) {
            drawEdge(clipFromWorld * float4(edge.start, 1.0f), clipFromWorld * float4(edge.end, 1.0f));
        }
    }
    drawList->PopClipRect();
}

void EditorApplication::drawViewportObjectHandles(const ImVec2& min, const ImVec2& max)
{
    viewportHoveredObject_ = scene::kNullSceneEntity;
    if (!viewportInteractionEnabled_ || !scene_.valid()) {
        return;
    }

    render::RenderGraphProperties properties = viewportCameraProperties();
    ensureCameraProperties(properties, scene_.bounds());
    const ViewportCameraMatrices matrices = viewportCameraMatrices(
        properties["camera"],
        static_cast<float>(viewportView_.renderWidth(viewportTextureWidth_)),
        static_cast<float>(viewportView_.renderHeight(viewportTextureHeight_)));
    const scene::ConstSceneObject selectedObject = selectedSceneObject();
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const float radius = 9.0f * mainScale_;
    float nearestDistanceSquared = radius * radius;
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    const auto drawHandle = [&](scene::SceneEntity entity, ImU32 color, const char* label) {
        const scene::ConstSceneObject object = scene_.sceneGraph().object(entity);
        if (!object || object.hasComponent<scene::GeneratedComponent>() ||
            !object.hasComponent<scene::ActiveSceneComponent>()) {
            return;
        }
        const scene::TransformComponent* transform =
            object.tryGetComponent<scene::TransformComponent>();
        if (transform == nullptr) {
            return;
        }
        ImVec2 screenPosition;
        if (!projectWorldToViewport(
                float3(
                    transform->worldMatrix.a03,
                    transform->worldMatrix.a13,
                    transform->worldMatrix.a23),
                matrices,
                min,
                max,
                screenPosition)) {
            return;
        }

        const float deltaX = mouse.x - screenPosition.x;
        const float deltaY = mouse.y - screenPosition.y;
        const float distanceSquared = deltaX * deltaX + deltaY * deltaY;
        const bool hovered = viewportHovered_ && distanceSquared <= radius * radius;
        if (hovered && distanceSquared <= nearestDistanceSquared) {
            nearestDistanceSquared = distanceSquared;
            viewportHoveredObject_ = entity;
        }

        const bool selected = selectedObject && selectedObject.entity() == entity;
        drawList->AddCircleFilled(
            screenPosition,
            radius,
            hovered ? IM_COL32(255, 225, 110, 245) : color,
            20);
        drawList->AddCircle(
            screenPosition,
            radius + (selected ? 3.0f : 1.0f) * mainScale_,
            selected ? IM_COL32(255, 210, 70, 255) : IM_COL32(20, 22, 28, 230),
            20,
            selected ? 2.0f * mainScale_ : 1.0f * mainScale_);
        const ImVec2 textSize = ImGui::CalcTextSize(label);
        drawList->AddText(
            ImVec2(screenPosition.x - textSize.x * 0.5f, screenPosition.y - textSize.y * 0.5f),
            IM_COL32(20, 22, 28, 255),
            label);
    };

    for (const scene::RenderLight& light : scene_.lights()) {
        if (light.visible) {
            drawHandle(light.object, IM_COL32(255, 196, 72, 230), "L");
        }
    }
    for (const scene::RenderCamera& camera : scene_.cameras()) {
        if (!camera.fallback && camera.visible) {
            drawHandle(camera.object, IM_COL32(92, 184, 255, 230), "C");
        }
    }
    if (selectedObject) {
        for (const scene::SceneEntity entity : selectedObject.getComponent<scene::RelationshipComponent>().children) {
            const auto child = scene_.sceneGraph().object(entity);
            if (child.hasComponent<scene::SourceNodeComponent>() &&
                !child.hasComponent<scene::CameraComponent>() && !child.hasComponent<scene::LightComponent>() &&
                child.getComponent<scene::VisibilityComponent>().worldVisible) {
                drawHandle(entity, IM_COL32(166, 155, 224, 230), child.hasComponent<scene::MeshComponent>() ? "M" : "N");
            }
        }
    }
}

std::optional<scene::ScenePickRay> EditorApplication::viewportPickRay(
    const ImVec2& mouse, const ImVec2& min, const ImVec2& max) const
{
    render::RenderGraphProperties properties = viewportCameraProperties();
    ensureCameraProperties(properties, scene_.bounds());
    const render::RenderGraphProperties& camera = properties["camera"];
    const float width = static_cast<float>(viewportView_.renderWidth(viewportTextureWidth_));
    const float height = static_cast<float>(viewportView_.renderHeight(viewportTextureHeight_));
    const ViewportCameraMatrices matrices = viewportCameraMatrices(camera, width, height);
    const float normalizedX = ((mouse.x - min.x) / std::max(max.x - min.x, 1.0f)) * 2.0f - 1.0f;
    const float normalizedY = 1.0f - ((mouse.y - min.y) / std::max(max.y - min.y, 1.0f)) * 2.0f;
    const float aspect = width / height;
    float3 rayOrigin = matrices.frame.eye;
    float3 rayDirection = matrices.frame.forward;
    if (matrices.orthographic) {
        const float orthoHeight = cameraOrthoHeight(camera, matrices.frame.distance);
        rayOrigin += matrices.frame.right * (normalizedX * orthoHeight * aspect * 0.5f) +
            matrices.frame.viewUp * (normalizedY * orthoHeight * 0.5f);
    } else {
        constexpr float kPi = 3.14159265358979323846f;
        const float tangent = std::tan(
            std::clamp(propertyFloatOr(camera, "fovDegrees", 60.0f), 1.0f, 179.0f) *
            (kPi / 360.0f));
        rayDirection = normalizedOr(
            matrices.frame.forward +
                matrices.frame.right * (normalizedX * tangent * aspect) +
                matrices.frame.viewUp * (normalizedY * tangent),
            matrices.frame.forward);
    }
    const float viewDepthAtOrigin = dot(rayOrigin - matrices.frame.eye, matrices.frame.forward);
    const float viewDepthPerDistance = dot(rayDirection, matrices.frame.forward);
    if (!std::isfinite(viewDepthPerDistance) || viewDepthPerDistance <= 0.000001f) {
        return std::nullopt;
    }
    const float minimumPickDistance = std::max(
        (matrices.nearPlane - viewDepthAtOrigin) / viewDepthPerDistance, 0.0f);
    const float maximumPickDistance = (matrices.farPlane - viewDepthAtOrigin) / viewDepthPerDistance;
    if (!std::isfinite(minimumPickDistance) || !std::isfinite(maximumPickDistance) ||
        maximumPickDistance < minimumPickDistance) {
        return std::nullopt;
    }
    return scene::ScenePickRay{.origin = rayOrigin, .direction = rayDirection,
        .minimumDistance = minimumPickDistance, .maximumDistance = maximumPickDistance};
}

void EditorApplication::placeTerrainObject(scene::TerrainPlacementKind kind, const scene::ScenePickRay& ray)
{
    const auto hit = scene_.terrainHeightField()->raycast(ray);
    if (!hit) {
        sceneStatus_ = "No terrain surface at the cursor.";
        return;
    }
    scene::ScenePickRay foregroundRay = ray;
    foregroundRay.maximumDistance = hit->distance - 0.001f;
    if (scenePicker_.pick(scene_, foregroundRay).hit()) {
        sceneStatus_ = "A scene object covers the terrain at the cursor.";
        return;
    }

    finishActiveTransformTransactions();
    std::string error;
    const auto id = scene_.addTerrainPlacement(kind, hit->position.x, hit->position.z, error);
    if (!id) {
        sceneStatus_ = std::move(error);
        return;
    }
    const auto object = scene_.terrainPlacementObject(*id);
    const auto lifetime = scene_.sceneGraph().lifetimeRevision();
    pushSceneEditCommand(object, lifetime,
        TerrainPlacementEditValue{*id, false}, TerrainPlacementEditValue{*id, true});
    sceneSelection_ = SceneSelection{.type = SceneSelectionType::Node, .object = object,
        .sceneLifetimeRevision = lifetime};
    notifyScenePropertiesChanged();
    sceneStatus_ = kind == scene::TerrainPlacementKind::Rock ? "Placed rock on terrain." : "Placed vegetation on terrain.";
}

void EditorApplication::selectViewportObject(const ImVec2& min, const ImVec2& max)
{
    if (!viewportInteractionEnabled_ || !viewportHovered_ || !scene_.valid() ||
        !ImGui::IsMouseClicked(ImGuiMouseButton_Left) || ImGui::GetIO().KeyAlt ||
        viewportCameraDragButton_ != kNoViewportCameraDragButton ||
        viewportGizmoCapturingMouse_ || gizmoWasUsing_ || ImGuizmo::IsUsingAny()) {
        return;
    }
    const ImVec2 mouse = ImGui::GetIO().MousePos;

    if (terrainPlacementKind_) {
        if (const auto ray = viewportPickRay(mouse, min, max)) { placeTerrainObject(*terrainPlacementKind_, *ray); }
        return;
    }

    if (viewportHoveredObject_ != scene::kNullSceneEntity) {
        const scene::ConstSceneObject object =
            scene_.sceneGraph().object(viewportHoveredObject_);
        if (!object || !object.hasComponent<scene::ActiveSceneComponent>()) {
            viewportHoveredObject_ = scene::kNullSceneEntity;
            return;
        }
        SceneSelection selection{
            .type = SceneSelectionType::Node,
            .object = viewportHoveredObject_,
            .sceneLifetimeRevision = scene_.sceneGraph().lifetimeRevision(),
        };
        if (const scene::SourceNodeComponent* source =
                object.tryGetComponent<scene::SourceNodeComponent>()) {
            selection.index = source->nodeIndex;
            selection.nodeIndex = source->nodeIndex;
        }
        if (const scene::MeshComponent* mesh = object.tryGetComponent<scene::MeshComponent>()) {
            selection.meshIndex = mesh->meshIndex;
        }
        if (const scene::LightComponent* light = object.tryGetComponent<scene::LightComponent>();
            light != nullptr && light->renderLightIndex >= 0 &&
            static_cast<size_t>(light->renderLightIndex) < scene_.lights().size()) {
            selection.type = SceneSelectionType::Light;
            selection.index = light->renderLightIndex;
        } else if (const scene::CameraComponent* camera =
                       object.tryGetComponent<scene::CameraComponent>();
            camera != nullptr && camera->renderCameraIndex >= 0 &&
            static_cast<size_t>(camera->renderCameraIndex) < scene_.cameras().size()) {
            selection.type = SceneSelectionType::Camera;
            selection.index = camera->renderCameraIndex;
        }
        sceneSelection_ = selection;
        return;
    }

    const auto ray = viewportPickRay(mouse, min, max);
    if (!ray) {
        sceneSelection_ = SceneSelection{};
        return;
    }

    const scene::ScenePickResult pick = scenePicker_.pick(scene_, *ray);
    if (!pick.hit()) {
        sceneSelection_ = SceneSelection{};
        return;
    }
    const scene::ConstSceneObject object = scene_.sceneGraph().object(pick.object);
    if (!object || !object.hasComponent<scene::ActiveSceneComponent>()) {
        sceneSelection_ = SceneSelection{};
        return;
    }
    SceneSelection selection{
        .type = SceneSelectionType::Node,
        .object = pick.object,
        .sceneLifetimeRevision = scene_.sceneGraph().lifetimeRevision(),
        .index = pick.nodeIndex,
        .nodeIndex = pick.nodeIndex,
    };
    if (const scene::MeshComponent* mesh = object.tryGetComponent<scene::MeshComponent>()) {
        selection.meshIndex = mesh->meshIndex;
    } else if (pick.renderPrimitiveIndex >= 0 &&
        static_cast<size_t>(pick.renderPrimitiveIndex) < scene_.renderPrimitives().size()) {
        selection.meshIndex = scene_.renderPrimitives()[
            static_cast<size_t>(pick.renderPrimitiveIndex)].meshIndex;
    }
    sceneSelection_ = selection;
}

void EditorApplication::drawLumenDebugViews()
{
    const auto findPass = [this](std::string_view type) -> const render::RenderGraphNode* {
        for (const auto& node : renderGraph_.nodes()) {
            if (node.type == type) { return &node; }
        }
        return nullptr;
    };
    const auto* scene = findPass("LumenSceneVisualizePass");
    const auto* probes = findPass("LumenProbeVisualizePass");
    if (scene == nullptr && probes == nullptr) { return; }

    ImGui::SameLine();
    if (ImGui::Button("Lumen")) { ImGui::OpenPopup("Lumen Debug Views"); }
    ImGui::SetItemTooltip("Preview the Lumen Scene, probe traces and indirect lighting");
    if (!ImGui::BeginPopup("Lumen Debug Views")) { return; }

    const auto view = [this](const render::RenderGraphNode* node, std::string_view field, const char* label,
                          const char* tooltip = nullptr) {
        if (node == nullptr) { return; }
        auto output = render::makeRenderGraphFieldName(node->name, field);
        if (ImGui::MenuItem(label, nullptr, activePreviewOutput_ == output)) {
            setActivePreviewOutput(std::move(output));
        }
        if (tooltip != nullptr) { ImGui::SetItemTooltip("%s", tooltip); }
    };
    const auto presentation = renderGraph_.presentationOutputName();
    if (!presentation.empty() && ImGui::MenuItem("Final Output", nullptr, activePreviewOutput_ == presentation)) {
        if (graphExecutor_ != nullptr && graphExecutor_->compiled() &&
            ((scene != nullptr && graphExecutor_->outputResource(render::makeRenderGraphFieldName(scene->name, "scene"))) ||
             (probes != nullptr && graphExecutor_->outputResource(render::makeRenderGraphFieldName(probes->name, "placement"))))) {
            renderGraph_.markDirty();
        }
        setActivePreviewOutput(presentation);
    }
    ImGui::Separator();
    view(scene, "scene", "Lumen Scene");
    view(scene, "geometryNormals", "Geometry Normals");
    view(scene, "surfaceCache", "Surface Cache", "Magenta marks a geometry hit with missing card coverage.");
    if (probes != nullptr) {
        ImGui::Separator();
        view(probes, "placement", "Probe Placement", "Yellow marks uniform probes. Magenta marks adaptive probes.");
        view(probes, "traceSource", "Probe Trace Source", "Red marks Screen, green Mesh SDF, blue GDF, and cyan World Radiance Cache.\n"
            "Orange marks unavailable GDF, violet partial coverage, and magenta the step limit.");
        view(probes, "rawRadiance", "Raw Probe Radiance");
        view(probes, "filteredRadiance", "Filtered Probe Radiance");
        view(probes, "hitDistance", "Probe Hit Distance", "Black to white over the Distance Range (4 m by default).");
        if (ImGui::BeginMenu("Probe Slot")) {
            uint32_t activeSlot = 0;
            for (const auto* properties : {&probes->properties, &probes->runtimeProperties}) {
                const auto slotProperty = properties->find("probeSlot");
                if (slotProperty != properties->end() && slotProperty->is_number_integer()) {
                    activeSlot = slotProperty->get<uint32_t>();
                }
            }
            for (uint32_t slot = 0; slot <= 8; ++slot) {
                const auto label = slot == 0 ? std::string("Uniform") : "Adaptive " + std::to_string(slot);
                if (ImGui::MenuItem(label.c_str(), nullptr, activeSlot == slot)) {
                    renderGraph_.setNodeRuntimeProperty(probes->id, "probeSlot", slot);
                }
            }
            ImGui::EndMenu();
        }
        ImGui::Separator();
        view(findPass("LumenScreenProbeGatherPass"), "indirectDiffuse", "Final Gather");
        view(findPass("LumenTemporalGatherPass"), "indirectDiffuse", "Temporal GI");
        view(probes, "historyWeightView", "History Weight");
    }
    view(findPass("LumenRadianceCachePass"), "cacheRadiance", "World Radiance Cache Atlas");
    ImGui::EndPopup();
}

void EditorApplication::drawViewportPanel()
{
    // The graph editor is drawn after this panel. Apply its preview changes on
    // the next frame, before ImGui records an image using the old descriptor.
    if (pendingVisibilityPreviewNodeId_ != 0) {
        const auto* node = renderGraph_.findNode(pendingVisibilityPreviewNodeId_);
        pendingVisibilityPreviewNodeId_ = 0;
        if (node != nullptr) { updateVisibilityPreview(*node); }
    }
    ImGui::Begin("Viewport");

    const auto selectedItem = selectedWorldItem();
    const auto item = selectedItem ? worldItemTransform(*selectedItem) : std::nullopt;
    const auto capabilities = item ? editor::worldItemGizmoCapabilities(*item) : editor::WorldItemGizmoCapabilities{};
    const bool terrainAnchor = scene_.terrainPlacementForObject(selectedSceneObject().entity()) != nullptr;
    const bool canRotate = !terrainAnchor && (!item || capabilities.rotate);
    const bool canScale = !terrainAnchor && (!item || capabilities.scale);
    if ((!canRotate && gizmoOperation_ == GizmoOperation::Rotate) ||
        (!canScale && gizmoOperation_ == GizmoOperation::Scale)) {
        gizmoOperation_ = GizmoOperation::Translate;
    }
    const bool gizmoTransactionActive = inspectorTransformEditing_ ||
        inspectorPropertyEditing_ || gizmoWasUsing_ ||
        ImGuizmo::IsUsingAny();
    ImGui::BeginDisabled(gizmoTransactionActive);
    const auto drawToolButton = [this](const char* label, GizmoOperation operation) {
        const bool selected = !terrainPlacementKind_ && gizmoOperation_ == operation;
        if (selected) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
        }
        if (ImGui::Button(label)) {
            gizmoOperation_ = operation;
            terrainPlacementKind_.reset();
        }
        if (selected) {
            ImGui::PopStyleColor();
        }
    };
    drawToolButton("W Move", GizmoOperation::Translate);
    ImGui::SameLine();
    ImGui::BeginDisabled(!canRotate);
    drawToolButton("E Rotate", GizmoOperation::Rotate);
    if (!canRotate && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("%s", terrainAnchor ? "Terrain anchors align to the surface normal." :
            "An omnidirectional point light without an IES profile has no editable orientation.");
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!canScale);
    drawToolButton("R Scale", GizmoOperation::Scale);
    if (!canScale && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("%s", terrainAnchor ? "Terrain placements use the prototype mesh size." :
            "Set a finite light range in the Inspector to scale its influence.");
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    const bool scaling = gizmoOperation_ == GizmoOperation::Scale;
    ImGui::BeginDisabled(scaling || terrainAnchor);
    if (ImGui::Button(!terrainAnchor && (scaling || gizmoLocal_) ? "Local" : "World")) {
        gizmoLocal_ = !gizmoLocal_;
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::Checkbox("Bounds", &gizmoBoundsVisible_);
    ImGui::SetItemTooltip("Show the selected object's bounds or influence volume.");
    ImGui::SameLine();
    ImGui::Checkbox("Snap", &snapEnabled_);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(72.0f * mainScale_);
    float* snapValue = gizmoOperation_ == GizmoOperation::Translate
        ? &translateSnap_
        : (gizmoOperation_ == GizmoOperation::Rotate ? &rotateSnap_ : &scaleSnap_);
    ImGui::DragFloat("##SnapStep", snapValue, 0.05f, 0.001f, 1000.0f, "%.3f");
    ImGui::SameLine();
    const bool adaptiveResolution = viewportView_.adaptiveResolution();
    const std::string resolutionLabel = std::string(adaptiveResolution ? "Render: Auto " : "Render: ") +
        std::to_string(viewportView_.renderWidth(graphExecutor_ != nullptr ? graphExecutor_->width() : 0u)) + "x" +
        std::to_string(viewportView_.renderHeight(graphExecutor_ != nullptr ? graphExecutor_->height() : 0u));
    if (ImGui::Button(resolutionLabel.c_str())) {
        customRenderResolution_[0] = static_cast<int>(viewportView_.renderWidth());
        customRenderResolution_[1] = static_cast<int>(viewportView_.renderHeight());
        ImGui::OpenPopup("Render Resolution");
    }
    ImGui::SetItemTooltip("Auto follows the viewport pixel size. Fixed resolutions fit the viewport at their aspect ratio.");
    if (ImGui::BeginPopup("Render Resolution")) {
        const auto saveResolution = [this]() {
            auto properties = renderGraph_.viewProperties();
            properties["renderResolution"] = viewportView_.renderResolutionProperties();
            renderGraph_.setViewProperties(std::move(properties));
            ImGui::CloseCurrentPopup();
        };
        const auto applyResolution = [this, &saveResolution](uint32_t width, uint32_t height) {
            if (viewportView_.setRenderResolution(width, height)) { saveResolution(); }
        };
        if (ImGui::Selectable("Auto (Viewport size)", adaptiveResolution)) {
            viewportView_.setAdaptiveResolution(true);
            saveResolution();
        }
        ImGui::Separator();
        struct ResolutionPreset { const char* label; uint32_t width; uint32_t height; };
        constexpr ResolutionPreset presets[] = {
            {"1080P (1920 x 1080)", 1920, 1080},
            {"2K (2560 x 1440)", 2560, 1440},
            {"4K (3840 x 2160)", 3840, 2160},
        };
        for (const auto& preset : presets) {
            if (ImGui::Selectable(preset.label, !adaptiveResolution && viewportView_.renderWidth() == preset.width &&
                    viewportView_.renderHeight() == preset.height)) {
                applyResolution(preset.width, preset.height);
            }
        }
        ImGui::SeparatorText("Custom resolution");
        ImGui::SetNextItemWidth(240.0f * mainScale_);
        ImGui::InputInt2("Width / Height", customRenderResolution_);
        const int limit = static_cast<int>(render::RenderView::kMaxRenderDimension);
        const bool valid = customRenderResolution_[0] > 0 && customRenderResolution_[1] > 0 &&
            customRenderResolution_[0] <= limit && customRenderResolution_[1] <= limit;
        ImGui::TextDisabled("Each dimension: 1 - %d", limit);
        ImGui::BeginDisabled(!valid);
        if (ImGui::Button("Apply")) {
            applyResolution(static_cast<uint32_t>(customRenderResolution_[0]),
                static_cast<uint32_t>(customRenderResolution_[1]));
        }
        ImGui::EndDisabled();
        ImGui::EndPopup();
    }
    drawLumenDebugViews();
    drawSliderDebugControls();
    if (scene_.supportsTerrainPlacement()) {
        const char* label = !terrainPlacementKind_ ? "Place on Terrain" :
            *terrainPlacementKind_ == scene::TerrainPlacementKind::Rock ? "Place Rock" : "Place Vegetation";
        ImGui::SameLine();
        ImGui::BeginDisabled(gizmoTransactionActive);
        if (terrainPlacementKind_) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
        }
        if (ImGui::Button(label)) { ImGui::OpenPopup("Terrain Placement"); }
        if (terrainPlacementKind_) { ImGui::PopStyleColor(); }
        ImGui::SetItemTooltip("Choose an object, then left-click the terrain. Press Escape to return to selection.");
        if (ImGui::BeginPopup("Terrain Placement")) {
            if (ImGui::MenuItem("Select", "Esc", !terrainPlacementKind_)) { terrainPlacementKind_.reset(); }
            if (ImGui::MenuItem("Rock", nullptr, terrainPlacementKind_ == scene::TerrainPlacementKind::Rock)) {
                terrainPlacementKind_ = scene::TerrainPlacementKind::Rock;
            }
            if (ImGui::MenuItem("Vegetation", nullptr, terrainPlacementKind_ == scene::TerrainPlacementKind::Vegetation)) {
                terrainPlacementKind_ = scene::TerrainPlacementKind::Vegetation;
            }
            ImGui::EndPopup();
        }
        ImGui::EndDisabled();
        if (terrainPlacementKind_ && ImGui::IsWindowFocused() && !ImGui::GetIO().WantTextInput &&
            !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup) && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            terrainPlacementKind_.reset();
        }
    }
    if (viewportCompileFailed_) {
        ImGui::SameLine();
        if (ImGui::Button("Retry scene load")) { renderGraph_.markDirty(); }
        ImGui::SetItemTooltip("Scene preparation failed. Free GPU memory or adjust settings, then retry. See Console for details.");
    }

    ImVec2 available = ImGui::GetContentRegionAvail();
    available.x = std::max(available.x, 1.0f);
    available.y = std::max(available.y, 1.0f);
    const ImVec2 panelMin = ImGui::GetCursorScreenPos();
    const ImVec2 panelMax(panelMin.x + available.x, panelMin.y + available.y);
    const float panelWidth = panelMax.x - panelMin.x;
    const float panelHeight = panelMax.y - panelMin.y;
    constexpr uint32_t kSmokeTestPreviewSize = 256;
    const ImVec2 framebufferScale = ImGui::GetWindowViewport()->FramebufferScale;
    auto [previewWidth, previewHeight] = constrainedPreviewExtent(
        panelWidth * framebufferScale.x,
        panelHeight * framebufferScale.y,
        smokeTest_ && !environmentFlagEnabled("METALLIC_SMOKE_TEST_MINIZORAH_SWITCH") &&
            !environmentFlagEnabled("METALLIC_SMOKE_TEST_NSIGHT_CAPTURE")
            ? kSmokeTestPreviewSize : std::numeric_limits<uint32_t>::max(),
        viewportView_);
    if (smokeTest_ && environmentFlagEnabled("METALLIC_SMOKE_TEST_MINIZORAH_SWITCH")) {
        previewWidth = 1564;
        previewHeight = 708;
    }
    if (smokeTest_ && environmentFlagEnabled("METALLIC_SMOKE_TEST_ZORAH_FULL_SWITCH")) {
        previewWidth = 1404;
        previewHeight = 674;
    }
    if (fullRoamActive_ && fullRoamWidth_ && fullRoamHeight_) {
        previewWidth = fullRoamWidth_; previewHeight = fullRoamHeight_;
    }
    const bool hasRhiPreview = updateViewportPreview(previewWidth, previewHeight);
    const uint32_t displayWidth = hasRhiPreview && viewportTextureWidth_ > 0
        ? viewportTextureWidth_
        : previewWidth;
    const uint32_t displayHeight = hasRhiPreview && viewportTextureHeight_ > 0
        ? viewportTextureHeight_
        : previewHeight;
    const float previewAspect = (static_cast<float>(displayWidth) / framebufferScale.x) /
        (static_cast<float>(displayHeight) / framebufferScale.y);
    float imageWidth = panelWidth;
    float imageHeight = imageWidth / previewAspect;
    if (imageHeight > panelHeight) {
        imageHeight = panelHeight;
        imageWidth = imageHeight * previewAspect;
    }
    const ImVec2 min(
        panelMin.x + (panelWidth - imageWidth) * 0.5f,
        panelMin.y + (panelHeight - imageHeight) * 0.5f);
    const ImVec2 max(min.x + imageWidth, min.y + imageHeight);
    if (gizmoSmokeInput_) { gizmoSmokeInput_->viewportImage = std::array{min.x, min.y, max.x, max.y}; }
    const float width = max.x - min.x;
    const float height = max.y - min.y;
    const auto* sceneStreamer = subsystemHost_.get<render::StreamerSubsystem>();
    const auto streamReadiness = sceneStreamer ? sceneStreamer->sceneReadiness() : render::StreamSceneReadiness{};
    const bool loadingStream = !streamReadiness.ready;
    const bool loadingScene = pendingSceneLoad_.valid() || pendingSceneResourcePreparation_ || loadingStream;
    const bool previewMatchesRequestedExtent = hasRhiPreview &&
        graphExecutor_->width() == previewWidth && graphExecutor_->height() == previewHeight;
    const bool popupOpen = ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup);
    viewportInteractionEnabled_ = previewMatchesRequestedExtent && !loadingScene && !popupOpen && !fullRoamActive_;
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const bool mouseInsideImage = mouse.x >= min.x && mouse.x < max.x &&
        mouse.y >= min.y && mouse.y < max.y;
    viewportHovered_ = viewportInteractionEnabled_ && mouseInsideImage &&
        ImGui::IsWindowHovered();

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->PushClipRect(panelMin, panelMax, true);
    drawList->AddRectFilled(panelMin, panelMax, IM_COL32(12, 14, 18, 255));
    drawList->AddRectFilled(min, max, IM_COL32(16, 18, 22, 255));

    if (hasRhiPreview) {
        const auto* preview = graphExecutor_->outputResource(activePreviewOutput_.empty()
            ? renderGraph_.firstOutputName() : activePreviewOutput_);
        const bool scRgbImage = preview && preview->colorEncoding == render::DisplayColorEncoding::scRGB;
        if (scRgbImage) {
            imguiBackend_.beginScRgbImage(*drawList, ImGui::GetWindowViewport());
        }
        drawList->AddImage(
            static_cast<ImTextureID>(viewportDescriptor_),
            min,
            max,
            ImVec2(0.0f, 0.0f),
            ImVec2(1.0f, 1.0f));
        if (scRgbImage) { drawList->AddCallback(ImDrawCallback_ResetRenderState, nullptr); }
    } else {
        const float gridStep = 32.0f * mainScale_;
        for (float x = min.x; x < max.x; x += gridStep) {
            drawList->AddLine(ImVec2(x, min.y), ImVec2(x, max.y), IM_COL32(32, 37, 45, 255));
        }
        for (float y = min.y; y < max.y; y += gridStep) {
            drawList->AddLine(ImVec2(min.x, y), ImVec2(max.x, y), IM_COL32(32, 37, 45, 255));
        }

        const ImVec2 center(min.x + width * 0.5f, min.y + height * 0.52f);
        const float radius = std::max(std::min(width, height) * 0.28f, 24.0f * mainScale_);
        const ImVec2 p0(center.x, center.y - radius);
        const ImVec2 p1(center.x - radius * 0.9f, center.y + radius * 0.72f);
        const ImVec2 p2(center.x + radius * 0.9f, center.y + radius * 0.72f);

        drawList->AddTriangleFilled(p0, p1, p2, IM_COL32(71, 140, 255, 255));
        drawList->AddTriangle(p0, p1, p2, IM_COL32(225, 237, 255, 255), 2.0f * mainScale_);
    }

    drawList->AddRect(min, max, IM_COL32(58, 67, 80, 255));
    const bool sliderCapturingMouse = hasRhiPreview && drawSliderDebugOverlay(min, max);
    if (!hasRhiPreview) { sliderDragNodeId_ = 0; }

    ImGui::Dummy(available);
    viewportHovered_ = !sliderCapturingMouse && viewportInteractionEnabled_ && mouseInsideImage &&
        ImGui::IsItemHovered();
    if (!sliderCapturingMouse) {
        // Use the same camera for the overlays and the render graph later in this frame.
        handleViewportCameraControls(min, max);
        if (terrainPlacementKind_) {
            viewportHoveredObject_ = scene::kNullSceneEntity;
            viewportGizmoCapturingMouse_ = false;
            if (viewportHovered_ && viewportCameraDragButton_ == kNoViewportCameraDragButton) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            }
        } else {
            drawViewportObjectHandles(min, max);
            drawViewportGizmo(min, max);
            drawViewportGizmoBounds(min, max);
        }
    }

    if (loadingScene) {
        // Continue executing the graph and collecting feedback behind a loading
        // surface until every primitive has a complete fallback representation.
        if (loadingStream) { drawList->AddRectFilled(min, max, IM_COL32(16, 18, 22, 255)); }
        const scene::SceneLoadProgress progress = loadingStream ? scene::SceneLoadProgress{} :
            pendingSceneResourcePreparation_ ? pendingSceneResourceProgress_ : pendingSceneLoad_.progress();
        const float panelWidth = std::min(width * 0.70f, 520.0f * mainScale_);
        const float panelHeight = 72.0f * mainScale_;
        const ImVec2 panelMin(
            min.x + (width - panelWidth) * 0.5f,
            min.y + 24.0f * mainScale_);
        const ImVec2 panelMax(panelMin.x + panelWidth, panelMin.y + panelHeight);
        drawList->AddRectFilled(panelMin, panelMax, IM_COL32(10, 12, 16, 220), 5.0f * mainScale_);
        drawList->AddRect(panelMin, panelMax, IM_COL32(100, 115, 138, 255), 5.0f * mainScale_);
        const std::string label = loadingStream ? "Preparing scene - " +
            std::to_string(static_cast<uint32_t>(streamReadiness.fraction() * 100.f)) + "%" :
            std::string("Loading scene - ") + scene::sceneLoadPhaseName(progress.phase);
        drawList->AddText(
            ImVec2(panelMin.x + 12.0f * mainScale_, panelMin.y + 10.0f * mainScale_),
            IM_COL32(235, 238, 242, 255),
            label.c_str());
        const ImVec2 barMin(
            panelMin.x + 12.0f * mainScale_,
            panelMin.y + 42.0f * mainScale_);
        const ImVec2 barMax(
            panelMax.x - 12.0f * mainScale_,
            panelMin.y + 58.0f * mainScale_);
        drawList->AddRectFilled(barMin, barMax, IM_COL32(35, 40, 48, 255), 3.0f * mainScale_);
        const ImVec2 fillMax(
            barMin.x + (barMax.x - barMin.x) * scene::clampSceneLoadFraction(
                loadingStream ? streamReadiness.fraction() : progress.fraction),
            barMax.y);
        drawList->AddRectFilled(barMin, fillMax, IM_COL32(71, 140, 255, 255), 3.0f * mainScale_);
    }
    drawList->PopClipRect();

    const ImGuiIO& io = ImGui::GetIO();
    const bool cameraGestureActive =
        viewportCameraDragButton_ != kNoViewportCameraDragButton ||
        ImGui::IsMouseDown(ImGuiMouseButton_Right) ||
        ImGui::IsMouseDown(ImGuiMouseButton_Middle) ||
        (io.KeyAlt && ImGui::IsMouseDown(ImGuiMouseButton_Left));
    const bool transformEditing = gizmoWasUsing_ || inspectorTransformEditing_ ||
        inspectorPropertyEditing_ || ImGuizmo::IsUsingAny();
    if (viewportHovered_ && !io.WantTextInput && !io.KeyCtrl && !io.KeyAlt &&
        !cameraGestureActive && !transformEditing) {
        if (ImGui::IsKeyPressed(ImGuiKey_W, false)) {
            gizmoOperation_ = GizmoOperation::Translate;
            terrainPlacementKind_.reset();
        } else if (canRotate && ImGui::IsKeyPressed(ImGuiKey_E, false)) {
            gizmoOperation_ = GizmoOperation::Rotate;
            terrainPlacementKind_.reset();
        } else if (canScale && ImGui::IsKeyPressed(ImGuiKey_R, false)) {
            gizmoOperation_ = GizmoOperation::Scale;
            terrainPlacementKind_.reset();
        } else if (!scaling && !terrainAnchor && ImGui::IsKeyPressed(ImGuiKey_X, false)) {
            gizmoLocal_ = !gizmoLocal_;
        }
    }
    if (!sliderCapturingMouse) {
        selectViewportObject(min, max);
    }

    ImGui::End();
}

void EditorApplication::handleViewportCameraControls(const ImVec2& min, const ImVec2& max)
{
    if (!viewportInteractionEnabled_) {
        viewportCameraDragButton_ = kNoViewportCameraDragButton;
        return;
    }

    const ImVec2 size(max.x - min.x, max.y - min.y);
    ImGuiIO& io = ImGui::GetIO();
    const bool hovered = viewportHovered_;
    const bool gizmoDragging = gizmoWasUsing_ || ImGuizmo::IsUsingAny();
    const bool alt = ImGui::IsKeyDown(ImGuiKey_LeftAlt) || ImGui::IsKeyDown(ImGuiKey_RightAlt);

    if (hovered && !gizmoDragging) {
        if (alt && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            viewportCameraDragButton_ = ImGuiMouseButton_Left;
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            viewportCameraDragButton_ = ImGuiMouseButton_Right;
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Middle)) {
            viewportCameraDragButton_ = ImGuiMouseButton_Middle;
        }
    }

    if (viewportCameraDragButton_ != kNoViewportCameraDragButton &&
        !ImGui::IsMouseDown(viewportCameraDragButton_)) {
        viewportCameraDragButton_ = kNoViewportCameraDragButton;
    }

    render::RenderGraphProperties properties = viewportCameraProperties();
    ensureCameraProperties(properties, scene_.bounds());
    render::RenderGraphProperties& camera = properties["camera"];
    bool changed = false;

    if (!gizmoDragging && io.MouseWheel != 0.0f) {
        if (viewportCameraDragButton_ == ImGuiMouseButton_Right) {
            viewportCameraSpeed_ = std::clamp(
                viewportCameraSpeed_ * std::pow(kViewportCameraWheelSpeedStep, io.MouseWheel),
                kMinViewportCameraSpeed,
                kMaxViewportCameraSpeed);
            ImGui::SetTooltip("Camera speed: %.2fx", viewportCameraSpeed_);
        } else if (hovered) {
            changed = dollyCamera(io.MouseWheel, camera) || changed;
        }
    }

    if (viewportCameraDragButton_ == ImGuiMouseButton_Right && !io.WantTextInput) {
        if (!alt) {
            const bool shift = ImGui::IsKeyDown(ImGuiKey_LeftShift) || ImGui::IsKeyDown(ImGuiKey_RightShift);
            const bool ctrl = ImGui::IsKeyDown(ImGuiKey_LeftCtrl) || ImGui::IsKeyDown(ImGuiKey_RightCtrl);
            float speedMultiplier = viewportCameraSpeed_;
            if (shift) {
                speedMultiplier *= kFastCameraMoveMultiplier;
            }
            if (ctrl) {
                speedMultiplier *= kSlowCameraMoveMultiplier;
            }

            const CameraFrame frame = cameraFrameFrom(camera);
            const float baseSpeed = std::max(frame.distance, 0.1f) * kKeyboardMoveRate * speedMultiplier;
            const float step = baseSpeed * std::max(io.DeltaTime, 0.0f);
            float forwardAmount = 0.0f;
            float rightAmount = 0.0f;
            if (ImGui::IsKeyDown(ImGuiKey_W)) {
                forwardAmount += step;
            }
            if (ImGui::IsKeyDown(ImGuiKey_S)) {
                forwardAmount -= step;
            }
            if (ImGui::IsKeyDown(ImGuiKey_D)) {
                rightAmount += step;
            }
            if (ImGui::IsKeyDown(ImGuiKey_A)) {
                rightAmount -= step;
            }
            changed = keyboardMoveCamera(rightAmount, forwardAmount, camera) || changed;
        }
    }

    if (viewportCameraDragButton_ != kNoViewportCameraDragButton) {
        const ImVec2 delta = io.MouseDelta;
        if (delta.x != 0.0f || delta.y != 0.0f) {
            if (viewportCameraDragButton_ == ImGuiMouseButton_Left) {
                float eye[3] = {};
                float center[3] = {};
                float up[3] = {};
                readVec3Property(camera, "eye", eye);
                readVec3Property(camera, "center", center);
                readVec3Property(camera, "up", up);
                if (orbitCamera(delta.x, delta.y, size.x, size.y, eye, center, up)) {
                    storeVec3Property(camera, "eye", eye);
                    storeVec3Property(camera, "up", up);
                    changed = true;
                }
            } else if (viewportCameraDragButton_ == ImGuiMouseButton_Right) {
                float eye[3] = {};
                float center[3] = {};
                float up[3] = {};
                readVec3Property(camera, "eye", eye);
                readVec3Property(camera, "center", center);
                readVec3Property(camera, "up", up);
                if (orbitCamera(delta.x, delta.y, size.x, size.y, center, eye, up)) {
                    storeVec3Property(camera, "center", center);
                    storeVec3Property(camera, "up", up);
                    changed = true;
                }
            } else if (viewportCameraDragButton_ == ImGuiMouseButton_Middle) {
                const float renderWidth = static_cast<float>(viewportView_.renderWidth(viewportTextureWidth_));
                const float renderHeight = static_cast<float>(viewportView_.renderHeight(viewportTextureHeight_));
                changed = panCamera(delta.x * renderWidth / std::max(size.x, 1.0f),
                    delta.y * renderHeight / std::max(size.y, 1.0f), renderWidth, renderHeight, camera) || changed;
            }
        }
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
    }

    if (changed) {
        applyViewportCameraProperties(std::move(properties), "Updated render camera from viewport", true);
    }
}

bool EditorApplication::updateViewportPreview(uint32_t width, uint32_t height)
{
    if (device_ == nullptr || graphExecutor_ == nullptr || !imguiRendererInitialized_) {
        return false;
    }
    if ((pendingSceneLoad_.valid() || pendingSceneResourcePreparation_) &&
        !scene_.valid() && !viewportPreviewValid_) {
        return false;
    }

    const uint64_t realtimeGIScene = render::detail::usesSceneRealtimeGI(renderGraph_) &&
        device_->capabilities().shaderStorageImageExtendedFormats ?
        render::detail::realtimeGISceneIdentity(renderWorld_.scene(), renderWorld_,
            render::detail::sceneRealtimeGIAllowsPhysicalAtmosphere(renderGraph_)) : 0;
    if (realtimeGIScene != viewportRealtimeGIScene_) {
        viewportCompileFailed_ = false;
        viewportRealtimeGIScene_ = realtimeGIScene;
    }
    if (realtimeGIScene == 0 && render::detail::hasSceneRealtimeGIRoute(renderGraph_) &&
        render::detail::isRealtimeGIOutput(activePreviewOutput_)) {
        activePreviewOutput_ = renderGraph_.presentationOutputName();
        copyToBuffer(activePreviewOutput_, previewOutputBuffer_, sizeof(previewOutputBuffer_));
        viewportPreviewValid_ = false;
    }

    if (!activePreviewOutput_.empty() &&
        findRenderGraphNodeForOutput(renderGraph_, activePreviewOutput_) == nullptr) {
        activePreviewOutput_ = renderGraph_.firstOutputName();
        copyToBuffer(activePreviewOutput_, previewOutputBuffer_, sizeof(previewOutputBuffer_));
        viewportPreviewValid_ = false;
    }
    const std::string previewOutput = activePreviewOutput_.empty()
        ? renderGraph_.firstOutputName()
        : activePreviewOutput_;
    if (previewOutput.empty()) {
        renderGraphStatus_ = "No active preview output";
        return false;
    }

    // Consume a failed compile request once. New graph/settings/output/extent
    // requests (or explicit retry) can try again without an allocation storm.
    if (viewportCompileFailed_ && !renderGraph_.dirty() &&
        failedPreviewWidth_ == width && failedPreviewHeight_ == height &&
        failedPreviewOutput_ == previewOutput) {
        return false;
    }
    viewportCompileFailed_ = false;

    // Diagnostic raster outputs bypass temporal reconstruction. Apply their
    // sampling policy to the global View before any pass records this frame.
    // This also covers manual output selection and preserves the saved DLSS setting.
    const auto* previewNode = findRenderGraphNodeForOutput(renderGraph_, previewOutput);
    const bool rawVisibilityPreview = previewNode != nullptr && previewNode->type == "VisibilityBufferPass";
    const bool dlssSrSupported = render::vulkan::deviceCapabilities(*device_).streamlineDlssSr;
    const bool nativeView = std::ranges::any_of(renderGraph_.nodes(), [dlssSrSupported](const auto& node) {
        if (node.type != "StreamlineDLSSSRPass") { return false; }
        const auto props = effectiveNodeProperties(node);
        const auto fallback = props.find("fallbackToInput");
        if (fallback == props.end() || *fallback != true) { return false; }
        const auto mode = props.find("mode");
        return !dlssSrSupported || (mode != props.end() && (*mode == "Off" || *mode == "off"));
    });
    viewportView_.setTemporalJitterSuppressed(rawVisibilityPreview || nativeView);

    const bool textureSizeMatches =
        viewportDescriptor_ != 0 &&
        graphExecutor_->width() == width &&
        graphExecutor_->height() == height;
    const bool previewResourceAvailable = graphExecutor_->compiled() &&
        graphExecutor_->isExportedOutput(previewOutput) &&
        graphExecutor_->outputResource(previewOutput) != nullptr;

    if (viewportPreviewValid_ &&
        textureSizeMatches &&
        previewResourceAvailable &&
        !renderGraph_.dirty()) {
        pendingViewportPreviewWidth_ = width;
        pendingViewportPreviewHeight_ = height;
        viewportResizeStableFrameCount_ = 0;
        viewportPreviewNeedsRender_ = true;
        return true;
    }

    const bool canReusePreviewDuringResize =
        viewportPreviewValid_ &&
        viewportDescriptor_ != 0 &&
        previewResourceAvailable &&
        !textureSizeMatches &&
        !renderGraph_.dirty();
    if (canReusePreviewDuringResize) {
        if (pendingViewportPreviewWidth_ != width || pendingViewportPreviewHeight_ != height) {
            pendingViewportPreviewWidth_ = width;
            pendingViewportPreviewHeight_ = height;
            viewportResizeStableFrameCount_ = 0;
            viewportPreviewNeedsRender_ = true;
            return true;
        }

        if (viewportResizeStableFrameCount_ < kViewportResizeSettleFrames) {
            ++viewportResizeStableFrameCount_;
            viewportPreviewNeedsRender_ = true;
            return true;
        }
    }

    StartupLogScope previewScope(
        "Viewport preview prepare " + std::to_string(width) + "x" + std::to_string(height));
    destroyViewportTexture();

    std::string log;
    render::RenderGraphCompileOptions compileOptions;
    compileOptions.extraOutputs.push_back(previewOutput);
    compileOptions.enablePreviewOutputAccess = true;
    const char* textureAliasing = std::getenv("METALLIC_RENDER_GRAPH_TEXTURE_ALIASING");
    compileOptions.enableTextureAliasing = textureAliasing != nullptr && std::string_view(textureAliasing) == "1";
    const char* bufferAliasing = std::getenv("METALLIC_RENDER_GRAPH_BUFFER_ALIASING");
    compileOptions.enableBufferAliasing = bufferAliasing != nullptr && std::string_view(bufferAliasing) == "1";
    // Keep capture usages/streaming allocations stable across inspector toggles.
    // Explicit aliasing experiments retain their opt-in allocation policy; first
    // attachment then requests the necessary non-aliased resource rebuild.
    compileOptions.enableDebugReadback = !compileOptions.enableTextureAliasing && !compileOptions.enableBufferAliasing;
    compileOptions.displayOutput = displayOutput_;
    render::Result<> result;
    {
        StartupLogScope scope("RenderGraph compile for preview output '" + previewOutput + "'");
        result = graphExecutor_->compile(*device_, renderGraph_, width, height, compileOptions, log);
    }
    renderGraphStatus_ = log;
    if (!result) {
        viewportCompileFailed_ = true;
        failedPreviewWidth_ = width;
        failedPreviewHeight_ = height;
        failedPreviewOutput_ = previewOutput;
        renderGraph_.clearDirty();
        spdlog::error(
            "RenderGraph compile failed with Result {}: {}",
            render::resultToString(result),
            log);
        return false;
    }

    {
        StartupLogScope scope("Bind viewport preview output '" + previewOutput + "'");
        if (!bindViewportPreviewOutput(previewOutput)) {
            return false;
        }
    }

    viewportTextureWidth_ = width;
    viewportTextureHeight_ = height;
    viewportPreviewValid_ = true;
    viewportPreviewNeedsRender_ = true;
    pendingViewportPreviewWidth_ = width;
    pendingViewportPreviewHeight_ = height;
    viewportResizeStableFrameCount_ = 0;
    return true;
}
void EditorApplication::destroyViewportDescriptor()
{
    if (viewportDescriptor_ != 0 && imguiRendererInitialized_) {
        const render::Result<> result = frameSubmissions_.wait();
        if (!result) {
            spdlog::error("Viewport descriptor retirement failed: {}", render::resultToString(result));
            running_ = false;
            return;
        }
        imguiBackend_.removeTexture(viewportDescriptor_);
    }
    viewportDescriptor_ = 0;
}

void EditorApplication::destroyViewportTexture()
{
    destroyViewportDescriptor();
    historyResources_.invalidateAll();
    viewportTextureWidth_ = 0;
    viewportTextureHeight_ = 0;
    pendingViewportPreviewWidth_ = 0;
    pendingViewportPreviewHeight_ = 0;
    viewportResizeStableFrameCount_ = 0;
    viewportPreviewValid_ = false;
    viewportPreviewNeedsRender_ = false;
}

bool EditorApplication::renderGraphPreview()
{
    FrameSlot& frame = frameSlots_[currentFrameSlot_];
    if (!viewportPreviewValid_ || !viewportPreviewNeedsRender_) {
        return true;
    }
    if (graphExecutor_ == nullptr || frame.commandBuffer == nullptr) {
        return false;
    }

    auto profileScope = profiler_.scope("RenderGraph Preview");
    if (!renderGraph_.dirty()) {
        graphExecutor_->syncRuntimeProperties(renderGraph_);
    }

    frame.commandBuffer->beginDebugLabel(render::DebugLabelDesc{
        .name = "RenderGraph Preview",
        .color = render::ColorValue{0.78f, 0.36f, 0.92f, 1.0f},
    });
    render::Result<> result = graphExecutor_->execute(render::RenderGraphSubmitDesc{.graphicsQueue = graphicsQueue_,
        .computeQueue = device_->getQueue(render::QueueType::Compute), .historyResources = &historyResources_,
        .recordingWorkerLimit = cpuJobRecordingWorkerLimit_, .captureWorkerIntervals = profiler_.recordingTimelineFrame()});
    profiler_.addRenderGraphStats(graphExecutor_->executionStats());
    if (result) { historyFrameIndex_ = graphExecutor_->executionStats().executionId + 1; }
    if (smokeTest_ && result) {
        spdlog::info("[Smoke] Async software raster branches: {}", graphExecutor_->executionStats().asyncComputeBranches);
    }
    frame.commandBuffer->endDebugLabel();
    if (!result) {
        renderGraphStatus_ = std::string("RenderGraph execute failed: ") + render::resultToString(result);
        spdlog::error("{}", renderGraphStatus_);
        viewportPreviewValid_ = false;
        viewportPreviewNeedsRender_ = false;
        return false;
    }

    result = graphExecutor_->transitionOutput(
        *frame.commandBuffer,
        activePreviewOutput_.empty() ? renderGraph_.firstOutputName() : activePreviewOutput_,
        render::ResourceState::ShaderRead);
    if (!result) {
        renderGraphStatus_ = std::string("RenderGraph output transition failed: ") + render::resultToString(result);
        spdlog::error("{}", renderGraphStatus_);
        viewportPreviewValid_ = false;
        viewportPreviewNeedsRender_ = false;
        return false;
    }

    renderGraph_.clearDirty();
    viewportPreviewNeedsRender_ = false;
    return true;
}

bool EditorApplication::renderVulkanFrame(bool renderMainViewport)
{
    render::vulkan::setStreamlineLatencyMarker(render::vulkan::StreamlineLatencyMarker::RenderSubmitStart);
    FrameSlot& frame = frameSlots_[currentFrameSlot_];
    if (swapchain_ == nullptr ||
        frame.commandPool == nullptr ||
        frame.commandBuffer == nullptr ||
        frame.imageAvailable == nullptr ||
        graphicsQueue_ == nullptr) {
        return false;
    }

    if (smokeTest_) {
        spdlog::info("[Smoke] Begin editor Vulkan frame");
    }
    render::Result<> result;

    uint32_t imageIndex = 0;
    if (renderMainViewport) {
        auto profileScope = profiler_.scope("Acquire Swapchain Image");
        result = swapchain_->acquireNextImage(*frame.imageAvailable).transform([&](auto rhiValue) { imageIndex = std::move(rhiValue); });
        if (!result) {
            if (render::hasError(result, render::Error::OutOfDate)) {
                swapchainOutOfDate_ = true;
                renderMainViewport = false;
            } else {
                spdlog::error("acquireNextImage failed with Result {}", render::resultToString(result));
                return false;
            }
        } else if (smokeTest_) {
            spdlog::info("[Smoke] Acquired swapchain image {}", imageIndex);
        }
    }
    if (renderMainViewport && (imageIndex >= swapchainImageViews_.size() ||
        imageIndex >= swapchainImageStates_.size() ||
        imageIndex >= renderFinishedSemaphores_.size() ||
        renderFinishedSemaphores_[imageIndex] == nullptr)) {
        spdlog::error("acquireNextImage returned invalid image index {}", imageIndex);
        return false;
    }

    {
        auto profileScope = profiler_.scope("Begin Command Buffer");
        result = frame.commandPool->reset();
        if (!result) {
            spdlog::error("commandPool reset failed with Result {}", render::resultToString(result));
            return false;
        }
        result = frame.commandBuffer->begin(frame.context.submissionContext());
        if (!result) {
            spdlog::error("commandBuffer begin failed with Result {}", render::resultToString(result));
            return false;
        }
    }

    bool frameLabelOpen = true;
    if (!resourceInspector_.upload(*frame.commandBuffer)) { return false; }
    frame.commandBuffer->beginDebugLabel(render::DebugLabelDesc{
        .name = "Metallic Editor Frame",
        .color = render::ColorValue{0.24f, 0.40f, 0.95f, 1.0f},
    });
    auto endFrameLabel = [&]() {
        if (frameLabelOpen) {
            frame.commandBuffer->endDebugLabel();
            frameLabelOpen = false;
        }
    };

    {
        auto profileScope = profiler_.scope("Record RenderGraph");
        if (!renderGraphPreview()) {
            endFrameLabel();
            return false;
        }
    }
    if (smokeTest_) {
        spdlog::info("[Smoke] Recorded RenderGraph preview");
    }

    if (renderMainViewport) {
        render::Texture* swapchainTexture = swapchain_->texture(imageIndex);
        if (swapchainTexture == nullptr || swapchainImageViews_[imageIndex] == nullptr) {
            endFrameLabel();
            return false;
        }

        const bool pqOutput = displayOutput_.mode == render::DisplayOutputMode::HDR10_PQ;
        auto* composition = pqOutput ? &displayCompositions_[imageIndex] : nullptr;
        render::TextureBarrierDesc toColor{
            .texture = composition ? composition->texture.get() : swapchainTexture,
            .oldLayout = metallic::render::textureLayoutForResourceState(composition ? composition->state : swapchainImageStates_[imageIndex]),
            .newLayout = render::TextureLayout::ColorAttachment,
            .before = metallic::render::resourceSyncScope(composition ? composition->state : swapchainImageStates_[imageIndex], metallic::render::PipelineStageBits::AllCommands),
            .after = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
            .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
        };
        if (auto commandResult = frame.commandBuffer->synchronize(render::BarrierDesc{
            .textures = {&toColor, 1},
        }); !commandResult) { return false; }
        if (!composition) { swapchainImageStates_[imageIndex] = render::ResourceState::ColorAttachment; }

        const render::Rect renderArea{
            .x = 0,
            .y = 0,
            .width = swapchain_->width(),
            .height = swapchain_->height(),
        };
        render::RenderingAttachmentDesc colorAttachment{
            .view = composition ? composition->view.get() : swapchainImageViews_[imageIndex].get(),
            .layout = render::TextureLayout::ColorAttachment,
            .loadOp = render::LoadOp::Clear,
            .storeOp = render::StoreOp::Store,
            .clearColor = render::ColorValue{
                clearColor_[0],
                clearColor_[1],
                clearColor_[2],
                clearColor_[3],
            },
        };
        frame.commandBuffer->beginDebugLabel(render::DebugLabelDesc{
            .name = "Editor ImGui",
            .color = render::ColorValue{0.22f, 0.70f, 0.45f, 1.0f},
        });
        result = frame.commandBuffer->beginRendering(render::RenderingDesc{
            .renderArea = renderArea,
            .colorAttachments = {&colorAttachment, 1},
        });
        if (!result) {
            spdlog::error("Editor attachment preparation failed: {}", render::resultToString(result));
            return false;
        }

        {
            auto profileScope = profiler_.editorScope("Record ImGui Draw");
            if (!imguiBackend_.render(*frame.commandBuffer)) { return false; }
        }

        frame.commandBuffer->endRendering();
        frame.commandBuffer->endDebugLabel();

        if (composition) {
            const render::TextureBarrierDesc barriers[] = {
                {.texture = composition->texture.get(), .oldLayout = render::TextureLayout::ColorAttachment,
                    .newLayout = render::TextureLayout::ShaderRead,
                    .before = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorWrite},
                    .after = {render::PipelineStageBits::FragmentShader, render::AccessBits::ShaderRead}},
                {.texture = swapchainTexture,
                    .oldLayout = render::textureLayoutForResourceState(swapchainImageStates_[imageIndex]),
                    .newLayout = render::TextureLayout::ColorAttachment,
                    .before = render::resourceSyncScope(swapchainImageStates_[imageIndex], render::PipelineStageBits::AllCommands),
                    .after = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorWrite}},
            };
            if (!frame.commandBuffer->synchronize({.textures = barriers})) { return false; }
            composition->state = render::ResourceState::ShaderRead;
            colorAttachment.view = swapchainImageViews_[imageIndex].get();
            colorAttachment.loadOp = render::LoadOp::DontCare;
            if (!frame.commandBuffer->beginRendering({.renderArea = renderArea,
                    .colorAttachments = {&colorAttachment, 1}})) { return false; }
            if (!render::encodeEditorHDR10(imguiBackend_, *device_, *frame.commandBuffer, *composition->view,
                    swapchainWidth_, swapchainHeight_)) { return false; }
            frame.commandBuffer->endRendering();
        }

        render::TextureBarrierDesc toPresent{
            .texture = swapchainTexture,
            .oldLayout = render::TextureLayout::ColorAttachment,
            .newLayout = render::TextureLayout::Present,
            .before = {render::PipelineStageBits::ColorAttachment, render::AccessBits::ColorRead | render::AccessBits::ColorWrite},
            .after = {},
            .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
        };
        if (auto commandResult = frame.commandBuffer->synchronize(render::BarrierDesc{
            .textures = {&toPresent, 1},
        }); !commandResult) { return false; }
        swapchainImageStates_[imageIndex] = render::ResourceState::Present;
    }

    if (!imguiBackend_.retainTextures(*frame.commandBuffer)) { return false; }

    endFrameLabel();
    {
        auto profileScope = profiler_.scope("End Command Buffer");
        result = frame.commandBuffer->end();
        if (!result) {
            spdlog::error("commandBuffer end failed with Result {}", render::resultToString(result));
            return false;
        }
    }

    render::CommandBuffer* commandBuffers[] = {frame.commandBuffer.get()};
    render::SwapchainSemaphoreSubmitDesc waitSemaphore{
        .semaphore = renderMainViewport ? frame.imageAvailable.get() : nullptr,
        // This submission only presents the completed graph; also wait before
        // the swapchain image's initial layout transition, not just its draws.
        .stages = render::PipelineStageBits::AllCommands,
    };
    render::SwapchainSemaphoreSubmitDesc signalSemaphore{
        .semaphore = renderMainViewport ? renderFinishedSemaphores_[imageIndex].get() : nullptr,
        .stages = render::PipelineStageBits::AllCommands,
    };
    const bool viewportsEnabled = (ImGui::GetIO().ConfigFlags & ImGuiConfigFlags_ViewportsEnable) != 0;
    const bool hasPlatformWindows = viewportsEnabled && ImGui::GetPlatformIO().Viewports.Size > 1;
    render::GPUCompletionPoint segmentCompletion;
    {
        auto profileScope = profiler_.scope("Submit Frame");
        const render::QueueSubmitDesc submitDesc{
            .waitSwapchainSemaphores = {&waitSemaphore, renderMainViewport ? 1u : 0u},
            .commandBuffers = {commandBuffers, 1},
            .signalSwapchainSemaphores = {&signalSemaphore, renderMainViewport ? 1u : 0u},
        };
        result = hasPlatformWindows
            ? frameSubmissions_.submitSegment(submitDesc, frame.context).transform([&](auto value) { segmentCompletion = std::move(value); })
            : frameSubmissions_.submit(submitDesc, frame.context);
    }
    if (!result) {
        spdlog::error("graphicsQueue submit failed with Result {}", render::resultToString(result));
        return false;
    }
    if (viewportsEnabled) {
        auto profileScope = profiler_.editorScope("Platform Windows");
        result = imguiBackend_.renderPlatformWindows();
        if (!result) {
            spdlog::error("Platform window rendering failed: {}", render::resultToString(result));
            (void)device_->waitIdle();
            frame.context.cancel();
            return false;
        }
        if (hasPlatformWindows) {
            // Seal completion after the backend has submitted every platform window.
            // Registered texture/descriptor leases cover this entire frame.
            result = frameSubmissions_.submitSegment({}, frame.context).transform([&](auto value) { segmentCompletion = std::move(value); });
            if (result) {
                result = frame.context.finishSubmission();
            }
            if (!result) {
                spdlog::error("Platform window completion failed: {}", render::resultToString(result));
                (void)device_->waitIdle();
                frame.context.cancel();
                return false;
            }
        }
    }
    if (smokeTest_) {
        spdlog::info("[Smoke] Submitted editor frame {} slot {} completion {}",
            submittedFrameIndex_, currentFrameSlot_, frame.context.completion().value());
    }
    ++submittedFrameIndex_;
    render::vulkan::setStreamlineLatencyMarker(render::vulkan::StreamlineLatencyMarker::RenderSubmitEnd);
    if (!renderMainViewport) {
        return true;
    }
    {
        auto profileScope = profiler_.scope("Present");
        render::vulkan::setStreamlineLatencyMarker(render::vulkan::StreamlineLatencyMarker::PresentStart);
        result = swapchain_->present(*graphicsQueue_, imageIndex, *renderFinishedSemaphores_[imageIndex]);
        render::vulkan::setStreamlineLatencyMarker(render::vulkan::StreamlineLatencyMarker::PresentEnd);
    }
    if (!result) {
        if (render::hasError(result, render::Error::OutOfDate)) {
            swapchainOutOfDate_ = true;
            return true;
        }
        spdlog::error("swapchain present failed with Result {}", render::resultToString(result));
        return false;
    }

    if (smokeTest_) {
        spdlog::info("[Smoke] Presented editor frame");
    }

    advanceNsightGraphicsCaptureAfterPresent();

    return true;
}

bool EditorApplication::prepareBuiltInSample(const char* sampleId, render::RenderSampleLoadResult& sample)
{
    std::string message;
    if (!render::loadBuiltInRenderSample(sampleId, sample, message)) {
        renderGraphStatus_ = message;
        spdlog::warn("[Startup] Built-in sample load failed: {}", message);
        return false;
    }
    if (!sample.desc.id.starts_with("painter-") && !sample.desc.id.starts_with("studio-white-") && !startupScenePath_.empty() &&
        !render::setRenderSampleScenePath(sample, startupScenePath_, message)) {
        renderGraphStatus_ = message;
        spdlog::warn("[Startup] Built-in sample scene override failed: {}", message);
        return false;
    }
    if (!startupStreamAssetPath_.empty() &&
        (!gpuDrivenScenesOnly_ || sample.desc.id == startupSampleId_)) {
        bool applied = false;
        for (const std::string& target : sample.desc.scenePathTargets) {
            render::RenderGraphNode* node = sample.graph.findNode(target);
            if (node == nullptr || (node->type != "GPUDrivenStreamAssetPass" && node->type != "VisibilityBufferPass")) {
                continue;
            }
            render::RenderGraphProperties properties = node->properties.is_object()
                ? node->properties
                : render::RenderGraphProperties::object();
            properties["streamAssetPath"] = startupStreamAssetPath_;
            if (!sample.graph.setNodeProperties(node->id, std::move(properties))) {
                renderGraphStatus_ = "Failed to apply StreamAsset path override to: " + target;
                spdlog::warn("[Startup] {}", renderGraphStatus_);
                return false;
            }
            applied = true;
        }
        if (!applied) {
            renderGraphStatus_ = "StreamAsset path override requires a streaming raster producer";
            spdlog::warn("[Startup] {}", renderGraphStatus_);
            return false;
        }
        sample.graph.clearDirty();
    }
    return true;
}

void EditorApplication::applyBuiltInSample(render::RenderSampleLoadResult&& sample,
    bool sceneAlreadyScheduled, bool sampleCacheAlreadyOpened)
{
    spdlog::info(
        "[Startup] Loaded sample '{}' graph='{}' scene='{}' previewOutput='{}'",
        sample.desc.name,
        sample.desc.graphPath,
        sample.desc.scenePath,
        sample.desc.previewOutput);

    if (sample.desc.category == "Studio LookDev") {
        environmentUserEdited_ = false;
        environmentFromSample_ = false;
    }
    if (!environmentUserEdited_) {
        if (sample.desc.environment.has_value()) {
            const render::RenderSampleEnvironmentDesc& sourceEnvironment =
                *sample.desc.environment;
            environmentFromSample_ = true;
            render::EnvironmentSettings environment{
                .enabled = sourceEnvironment.enabled,
                .path = sourceEnvironment.path,
                .intensity = sourceEnvironment.intensity,
                .rotationDegrees = sourceEnvironment.rotationDegrees,
                .visible = sourceEnvironment.visible,
            };
            if (!environment.path.empty() && environment.path.is_relative()) {
                environment.path = std::filesystem::path(PROJECT_SOURCE_DIR) / environment.path;
            }
            renderWorld_.setEnvironment(std::move(environment));
        } else {
            environmentFromSample_ = false;
        }
    }
    preserveSampleEnvironmentForNextSceneLoad_ = environmentFromSample_;

    if (!sampleCacheAlreadyOpened) {
        samplePipelineCache_.reset();
    }
    renderGraph_ = std::move(sample.graph);
    initializeLookDevRenderPath();
    viewportCompileFailed_ = false;
    initializeViewportView();
    graphEditorPositionsInitialized_ = false;
    selectedGraphNodeId_ = -1;
    selectedGraphLinkId_ = -1;
    viewportPreviewValid_ = false;
    historyResources_.invalidateAll();
    copyToBuffer(sample.desc.graphPath, graphFilePath_, sizeof(graphFilePath_));
    copyToBuffer(sample.desc.scenePath, sceneFilePath_, sizeof(sceneFilePath_));
    copyToBuffer(renderGraph_.firstOutputName(), graphOutputBuffer_, sizeof(graphOutputBuffer_));
    activePreviewOutput_ = sample.desc.previewOutput;
    copyToBuffer(activePreviewOutput_, previewOutputBuffer_, sizeof(previewOutputBuffer_));
    renderGraphStatus_ = "Loaded Sample: " + sample.desc.name;
    // Schedule async CPU scene loading before sample PSO warmup so disk/glTF
    // parsing overlaps with shader/PSO warmup instead of waiting behind it.
    if (sample.desc.loadSceneInEditor) {
        if (!sceneAlreadyScheduled) {
            loadScene(true);
        } else if (preserveSampleEnvironmentForNextSceneLoad_) {
            preserveSampleEnvironmentForNextSceneLoad_ = false;
        }
    }
    if (!sampleCacheAlreadyOpened && prewarmSamplePipelines_ && !sample.desc.id.empty()) {
        const auto& cacheGraph = lookDevComparisonGraph_ ? *lookDevComparisonGraph_ : renderGraph_;
        samplePipelineCache_ = render::SamplePipelineCache::open(*device_, sample.desc.id,
            cacheGraph, sample.desc.scenePath);
    }
    if (sample.desc.loadSceneInEditor) {
        return;
    }

    scene_.clear();
    renderWorld_.setLighting({});
    renderWorld_.setWorldEnvironment({});
    renderWorld_.notifySceneChanged();
    if (!startupEnvironmentPath_.empty()) {
        const std::filesystem::path startupHdri = std::move(startupEnvironmentPath_);
        startupEnvironmentPath_.clear();
        setEnvironmentPath(startupHdri);
    }
    resetTransformHistory();
    sceneSelection_ = SceneSelection{};
    sceneStatus_ = "Sample uses no editor scene: " + sample.desc.name;
    spdlog::info(
        "[Startup] Skipped editor scene and static RTAS loading for sample '{}'",
        sample.desc.name);
}

void EditorApplication::loadBuiltInSample(const char* sampleId)
{
    if (gpuDrivenScenesOnly_ && (!sampleId || !render::isGPUDrivenSceneSample(sampleId))) {
        renderGraphStatus_ = "GPUDrivenSample supports only MiniZorah and ZorahFull.";
        return;
    }
    if (scene_.dirty()) {
        requestPendingSceneAction(
            PendingSceneAction::LoadSample,
            {},
            sampleId != nullptr ? sampleId : render::kDefaultEditorSampleId);
        return;
    }
    StartupLogScope scope(std::string("Load built-in sample '") + (sampleId != nullptr ? sampleId : "") + "'");

    render::RenderSampleLoadResult sample;
    if (!prepareBuiltInSample(sampleId, sample)) {
        return;
    }
    applyBuiltInSample(std::move(sample), false, false);
}

void EditorApplication::initializeLookDevRenderPath()
{
    lookDevComparisonGraph_.reset();
    if (!render::supportsLookDevRenderPaths(renderGraph_)) { return; }
    lookDevComparisonGraph_ = renderGraph_;
    std::string message;
    if (!render::makeLookDevRenderGraph(*lookDevComparisonGraph_, lookDevRenderPath_, renderGraph_, message)) {
        lookDevRenderPath_ = render::LookDevRenderPath::Comparison;
        spdlog::warn("LookDev render path: {}", message);
    }
}

void EditorApplication::setLookDevRenderPath(render::LookDevRenderPath path)
{
    if (!lookDevComparisonGraph_ || path == lookDevRenderPath_) { return; }
    auto comparison = *lookDevComparisonGraph_;
    if (lookDevRenderPath_ == render::LookDevRenderPath::Comparison) {
        comparison = renderGraph_;
    } else {
        // Retain edits to active pass settings while keeping the inactive branch available.
        for (const auto& node : renderGraph_.nodes()) {
            if (auto* original = comparison.findNode(node.name); original && original->type == node.type) {
                original->properties = node.properties;
                original->runtimeProperties = node.runtimeProperties;
                original->uiX = node.uiX;
                original->uiY = node.uiY;
            }
        }
    }
    comparison.setViewProperties({{"camera", viewportView_.cameraProperties()},
        {"renderResolution", viewportView_.renderResolutionProperties()},
        {"temporalJitter", viewportView_.temporalJitter()}});
    std::string message;
    if (!render::makeLookDevRenderGraph(comparison, path, renderGraph_, message)) {
        renderGraphStatus_ = message;
        return;
    }
    lookDevComparisonGraph_ = std::move(comparison);
    lookDevRenderPath_ = path;
    pendingVisibilityPreviewNodeId_ = 0;
    visibilityPreviewOutput_.clear();
    visibilityPreviewReturnOutput_.clear();
    viewportCompileFailed_ = false;
    viewportPreviewValid_ = false;
    graphEditorPositionsInitialized_ = false;
    selectedGraphNodeId_ = -1;
    selectedGraphLinkId_ = -1;
    historyResources_.invalidateAll();
    copyToBuffer(renderGraph_.firstOutputName(), graphOutputBuffer_, sizeof(graphOutputBuffer_));
    setActivePreviewOutput(renderGraph_.presentationOutputName());
    renderGraphStatus_ = "LookDev render path changed; inactive passes removed from the graph.";
}

void EditorApplication::resetDefaultRenderGraph()
{
    if (gpuDrivenScenesOnly_) {
        const char* id = render::gpuDrivenSceneSampleIdForPath(firstScenePathFromGraph(renderGraph_));
        loadBuiltInSample(id ? id : render::kDefaultGPUDrivenSampleId);
        return;
    }
    if (!startupScenePath_.empty()) {
        // Keep the general-purpose path tracing preset for explicit startup scene overrides.
        loadBuiltInSample(render::vulkan::deviceCapabilities(*device_).streamlineDlssRr
            ? render::kDefaultPathTracingSampleId : "pathtracing-sample");
        return;
    }
    loadBuiltInSample(render::kDefaultEditorSampleId);
}

void EditorApplication::saveRenderGraph()
{
    std::string message;
    const std::filesystem::path path = resolveGraphAssetPath(graphFilePath_);
    renderGraph_.setViewProperties({{"camera", viewportView_.cameraProperties()},
        {"renderResolution", viewportView_.renderResolutionProperties()},
        {"temporalJitter", viewportView_.temporalJitter()}});
    if (!render::saveRenderGraphToFile(renderGraph_, path, message)) {
        renderGraphStatus_ = message;
        return;
    }
    renderGraphStatus_ = message;
}

void EditorApplication::loadRenderGraph()
{
    if (gpuDrivenScenesOnly_) {
        renderGraphStatus_ = "Select MiniZorah or ZorahFull to load its render graph.";
        return;
    }
    if (scene_.dirty()) {
        requestPendingSceneAction(
            PendingSceneAction::LoadRenderGraph,
            resolveGraphAssetPath(graphFilePath_));
        return;
    }
    StartupLogScope scope(std::string("Load render graph '") + graphFilePath_ + "'");

    render::RenderGraph loadedGraph;
    std::string message;
    const std::filesystem::path path = resolveGraphAssetPath(graphFilePath_);
    if (!render::loadRenderGraphFromFile(path, loadedGraph, message)) {
        renderGraphStatus_ = message;
        spdlog::warn("[Startup] Render graph load failed: {}", message);
        return;
    }
    environmentFromSample_ = false;
    if (!environmentUserEdited_) {
        if (scene_.hasEnvironmentSettings()) {
            renderWorld_.setEnvironment(scene_.environment());
        } else {
            renderWorld_.setEnvironment(render::EnvironmentSettings{});
        }
    }
    samplePipelineCache_.reset();
    renderGraph_ = std::move(loadedGraph);
    initializeLookDevRenderPath();
    viewportCompileFailed_ = false;
    initializeViewportView();
    graphEditorPositionsInitialized_ = false;
    selectedGraphNodeId_ = -1;
    selectedGraphLinkId_ = -1;
    viewportPreviewValid_ = false;
    historyResources_.invalidateAll();
    copyToBuffer(renderGraph_.firstOutputName(), graphOutputBuffer_, sizeof(graphOutputBuffer_));
    activePreviewOutput_ = renderGraph_.firstOutputName();
    copyToBuffer(activePreviewOutput_, previewOutputBuffer_, sizeof(previewOutputBuffer_));
    renderGraphStatus_ = message;

    const std::string scenePath = firstScenePathFromGraph(renderGraph_);
    if (!scenePath.empty()) {
        copyToBuffer(scenePath, sceneFilePath_, sizeof(sceneFilePath_));
        loadScene();
    }
}

void EditorApplication::loadDroppedScene(const std::filesystem::path& path)
{
    requestPendingSceneAction(PendingSceneAction::LoadScene, path);
}

void EditorApplication::loadDroppedRenderGraph(const std::filesystem::path& path)
{
    requestPendingSceneAction(PendingSceneAction::LoadRenderGraph, path);
}

void EditorApplication::chooseSceneFile()
{
    const std::filesystem::path currentPath = resolveSceneAssetPath(sceneFilePath_);
    std::string dialogError;
    const std::filesystem::path selectedPath = openSceneFileDialog(window_, currentPath, dialogError);
    if (selectedPath.empty()) {
        if (!dialogError.empty()) {
            sceneStatus_ = dialogError;
        }
        return;
    }

    loadDroppedScene(selectedPath);
}

void EditorApplication::chooseEnvironmentFile()
{
    const std::filesystem::path currentEnvironmentPath = renderWorld_.environment().path;
    std::filesystem::path initialPath = currentEnvironmentPath.empty()
        ? std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset"
        : currentEnvironmentPath;
    std::string dialogError;
    const std::filesystem::path selectedPath = openAssetFileDialog(window_, initialPath, AssetFilePurpose::Environment, dialogError);
    if (selectedPath.empty()) {
        if (!dialogError.empty()) {
            renderGraphStatus_ = dialogError;
        }
        return;
    }

    setEnvironmentPath(selectedPath);
}

void EditorApplication::addRecentScenePath(const std::filesystem::path& path)
{
    if (path.empty()) {
        return;
    }
    std::error_code error;
    std::filesystem::path absolutePath = std::filesystem::weakly_canonical(path, error);
    if (error) {
        absolutePath = std::filesystem::absolute(path, error);
    }
    if (error) {
        absolutePath = path;
    }
    const std::string normalizedPath = absolutePath.string();
    recentScenePaths_.erase(
        std::remove_if(
            recentScenePaths_.begin(),
            recentScenePaths_.end(),
            [&](const std::filesystem::path& existing) {
                std::error_code existingError;
                std::filesystem::path normalizedExisting = std::filesystem::weakly_canonical(existing, existingError);
                if (existingError) {
                    normalizedExisting = std::filesystem::absolute(existing, existingError);
                }
                if (existingError) {
                    normalizedExisting = existing;
                }
                return normalizedExisting.string() == normalizedPath;
            }),
        recentScenePaths_.end());
    recentScenePaths_.insert(recentScenePaths_.begin(), absolutePath);
    constexpr size_t kMaxRecentScenePaths = 16;
    if (recentScenePaths_.size() > kMaxRecentScenePaths) {
        recentScenePaths_.resize(kMaxRecentScenePaths);
    }
}

void EditorApplication::applyLoadedSceneToRenderGraph(const std::filesystem::path& path)
{
    StartupLogScope scope("Synchronize loaded scene path into RenderGraph");

    const std::string graphScenePath = displayPathForProperty(path);
    if (lookDevComparisonGraph_) {
        for (const auto& source : lookDevComparisonGraph_->nodes()) {
            if (isSceneAwareRenderPass(source)) {
                lookDevComparisonGraph_->setNodeRuntimeProperty(source.id, "path", graphScenePath);
            }
        }
    }
    bool changed = editor::applyStreamSceneOpen(renderGraph_, path, pendingSceneStreamAssetPath_);

    std::vector<uint32_t> sceneNodeIds;
    for (const render::RenderGraphNode& node : renderGraph_.nodes()) {
        if (isSceneAwareRenderPass(node)) {
            sceneNodeIds.push_back(node.id);
        }
    }

    for (const uint32_t nodeId : sceneNodeIds) {
        render::RenderGraphNode* node = renderGraph_.findNode(nodeId);
        if (node == nullptr) {
            continue;
        }
        render::RenderGraphProperties properties = node->runtimeProperties.is_object()
            ? node->runtimeProperties
            : render::RenderGraphProperties::object();
        if (!properties.contains("path") || !properties["path"].is_string() || properties["path"] != graphScenePath) {
            properties["path"] = graphScenePath;
            changed = renderGraph_.setNodeRuntimeProperties(node->id, std::move(properties)) || changed;
        }
    }

    if (!changed) {
        return;
    }

    historyResources_.invalidateAll();
    if (graphExecutor_ != nullptr && graphExecutor_->compiled()) {
        graphExecutor_->syncRuntimeProperties(renderGraph_);
    }
    viewportPreviewValid_ = false;
    viewportPreviewNeedsRender_ = true;
    renderGraphStatus_ = "Synchronized RenderGraph scene path: " + graphScenePath;
}

void EditorApplication::applyLoadedSceneCamera()
{
    StartupLogScope scope("Apply loaded scene camera to RenderGraph");

    if (!scene_.valid() || scene_.cameras().empty()) {
        return;
    }

    const scene::RenderCamera* selectedCamera = nullptr;
    for (const scene::RenderCamera& camera : scene_.cameras()) {
        if (!camera.fallback && camera.visible) {
            selectedCamera = &camera;
            break;
        }
    }
    if (selectedCamera == nullptr) {
        for (const scene::RenderCamera& camera : scene_.cameras()) {
            if (camera.fallback || camera.visible) {
                selectedCamera = &camera;
                break;
            }
        }
        if (selectedCamera == nullptr) {
            return;
        }
    }

    applySceneCamera(*selectedCamera);
}

void EditorApplication::applySceneCamera(const scene::RenderCamera& camera)
{
    constexpr double kPi = 3.14159265358979323846;
    auto cameraProperties = viewportView_.cameraProperties();
    cameraProperties["projection"] =
        camera.type == scene::CameraType::Orthographic ? "orthographic" : "perspective";
    const double yfov = camera.yfov > 0.0 ? camera.yfov : 0.7853981633974483;
    const double radius = std::max(static_cast<double>(scene_.bounds().radius()), 1.0);
    const double znear = std::max(camera.znear, radius * 0.001);
    const double zfar = camera.zfar > znear
        ? camera.zfar
        : std::max(znear + 0.001, radius * 100.0);
    cameraProperties["fovDegrees"] = static_cast<float>(std::clamp(yfov * 180.0 / kPi, 1.0, 179.0));
    cameraProperties["znear"] = static_cast<float>(znear);
    cameraProperties["zfar"] = static_cast<float>(zfar);
    if (camera.type == scene::CameraType::Orthographic) {
        cameraProperties["orthoHeight"] =
            static_cast<float>(std::max(camera.ymag * 2.0, 0.0001));
    }
    storeVec3Property(cameraProperties, "eye", camera.eye);
    storeVec3Property(cameraProperties, "center", camera.center);
    storeVec3Property(cameraProperties, "up", camera.up);

    if (!viewportView_.setCameraProperties(cameraProperties)) { return; }
    viewportView_.cameraCut();
    historyResources_.invalidateAll();
    viewportPreviewNeedsRender_ = true;
    renderGraphStatus_ = "Applied scene camera: " + camera.name;
}

void EditorApplication::ensureDiscoveredEnvironmentPaths()
{
    if (environmentPathsDiscovered_) { return; }
    environmentPathsDiscovered_ = true;
    const std::filesystem::path projectRoot(PROJECT_SOURCE_DIR);
    const std::array<std::filesystem::path, 4> roots{
        projectRoot / "Asset/LookDev",
        projectRoot / "build/MaterialValidation/WhiteStudio02",
        projectRoot / "Asset/ABeautifulGame",
        projectRoot / "External/RTXCR-Assets/EnvironmentMaps",
    };
    for (const auto& root : roots) {
        std::error_code ec;
        if (!std::filesystem::exists(root, ec)) { continue; }
        for (auto it = std::filesystem::recursive_directory_iterator(
                 root, std::filesystem::directory_options::skip_permission_denied, ec);
             !ec && it != std::filesystem::recursive_directory_iterator();
             it.increment(ec)) {
            if (!it->is_regular_file(ec)) { continue; }
            const auto candidate = it->path();
            if (!isEnvironmentFilePath(candidate)) { continue; }
            std::string lowerName = candidate.filename().string();
            std::transform(lowerName.begin(), lowerName.end(), lowerName.begin(),
                [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
            if (lowerName.find("colorchart") != std::string::npos) { continue; }
            rememberEnvironmentPath(candidate);
            if (discoveredEnvironmentPaths_.size() >= 32) { return; }
        }
    }
}

void EditorApplication::rememberEnvironmentPath(const std::filesystem::path& path)
{
    if (path.empty()) { return; }
    std::error_code ec;
    const auto normalized = path.is_relative()
        ? (std::filesystem::path(PROJECT_SOURCE_DIR) / path).lexically_normal()
        : path.lexically_normal();
    for (const auto& existing : discoveredEnvironmentPaths_) {
        if (existing == normalized || std::filesystem::equivalent(existing, normalized, ec)) {
            return;
        }
    }
    discoveredEnvironmentPaths_.push_back(normalized);
}

void EditorApplication::drawEnvironmentQuickControls()
{
    ensureDiscoveredEnvironmentPaths();
    const render::EnvironmentSettings currentEnv = renderWorld_.environment();
    const std::string preview = currentEnv.path.empty()
        ? std::string("(Procedural sky)")
        : currentEnv.path.filename().string();
    if (ImGui::BeginCombo("HDRI Environment", preview.c_str())) {
        if (ImGui::Selectable("(Procedural sky)", currentEnv.path.empty())) {
            clearEnvironmentPath();
        }
        for (const std::filesystem::path& candidate : discoveredEnvironmentPaths_) {
            const std::string label = displayPathForProperty(candidate);
            std::error_code eqError;
            const bool selected = !currentEnv.path.empty() &&
                (candidate == currentEnv.path ||
                    std::filesystem::equivalent(candidate, currentEnv.path, eqError));
            if (ImGui::Selectable(label.c_str(), selected)) {
                setEnvironmentPath(candidate);
            }
        }
        ImGui::EndCombo();
    }
    if (ImGui::Button("Browse HDRI...")) {
        chooseEnvironmentFile();
    }
    ImGui::SameLine();
    ImGui::BeginDisabled(currentEnv.path.empty());
    if (ImGui::Button("Reload HDRI")) {
        reloadEnvironmentMap();
    }
    ImGui::EndDisabled();
}

void EditorApplication::clearEnvironmentPath()
{
    render::EnvironmentSettings environment = renderWorld_.environment();
    environment.path.clear();
    beginEnvironmentEdit();
    renderWorld_.setEnvironment(environment);
    if (scene_.valid()) {
        if (scene_.setEnvironment(environment)) {
            sceneNonTransformDirty_ = true;
            updateSceneDirtyState();
        }
    }
    environmentPathBuffer_[0] = '\0';
    environmentPathBufferSynced_.clear();
    environmentUserEdited_ = true;
    environmentFromSample_ = false;
    preserveSampleEnvironmentForNextSceneLoad_ = false;
    viewportPreviewNeedsRender_ = true;
    renderGraphStatus_ = "Cleared HDRI environment (procedural sky active)";
}

void EditorApplication::reloadEnvironmentMap()
{
    if (auto* envSubsystem = subsystemHost_.get<render::EnvironmentLightingSubsystem>()) {
        envSubsystem->reloadEnvironment();
    }
    viewportPreviewNeedsRender_ = true;
    renderGraphStatus_ = "Reloading HDRI environment from disk";
}

void EditorApplication::setEnvironmentPath(const std::filesystem::path& path)
{
    if (path.empty()) {
        renderGraphStatus_ = "Environment path is empty.";
        return;
    }

    std::filesystem::path resolvedPath = path;
    std::error_code ec;
    if (resolvedPath.is_relative() && !std::filesystem::is_regular_file(resolvedPath, ec)) {
        const auto projectCandidate = std::filesystem::path(PROJECT_SOURCE_DIR) / resolvedPath;
        if (std::filesystem::is_regular_file(projectCandidate, ec)) {
            resolvedPath = projectCandidate;
        }
    }

    const render::EnvironmentSettings previous = renderWorld_.environment();
    const bool samePath = !previous.path.empty() &&
        (previous.path == resolvedPath || std::filesystem::equivalent(previous.path, resolvedPath, ec));

    render::EnvironmentSettings environment = previous;
    environment.enabled = true;
    environment.path = resolvedPath;
    if (isEnvironmentFilePath(resolvedPath)) {
        environment.sourceColorSpace = render::kLinearRec709;
        environment.sourceColorSpaceExplicit = true;
    }
    beginEnvironmentEdit();
    if (scene_.valid() && scene_.worldEnvironment().source == environment::EnvironmentSource::PhysicalAtmosphere) {
        auto worldEnv = scene_.worldEnvironment();
        worldEnv.source = environment::EnvironmentSource::HDRI;
        applyWorldEnvironmentEdit(std::move(worldEnv));
    }
    renderWorld_.setEnvironment(environment);
    if (scene_.valid()) {
        if (scene_.setEnvironment(environment)) {
            sceneNonTransformDirty_ = true;
            updateSceneDirtyState();
        }
    }
    if (samePath) {
        if (auto* envSubsystem = subsystemHost_.get<render::EnvironmentLightingSubsystem>()) {
            envSubsystem->reloadEnvironment();
        }
    }
    rememberEnvironmentPath(resolvedPath);
    copyToBuffer(displayPathForProperty(resolvedPath), environmentPathBuffer_, sizeof(environmentPathBuffer_));
    environmentPathBufferSynced_ = resolvedPath;
    environmentUserEdited_ = true;
    environmentFromSample_ = false;
    preserveSampleEnvironmentForNextSceneLoad_ = false;
    viewportPreviewNeedsRender_ = true;
    renderGraphStatus_ = "Loaded environment: " + displayPathForProperty(resolvedPath);
}

void EditorApplication::loadScene(bool fromSample)
{
    if (gpuDrivenScenesOnly_) {
        const char* id = render::gpuDrivenSceneSampleIdForPath(resolveSceneAssetPath(sceneFilePath_));
        if (!id) {
            sceneStatus_ = "GPUDrivenSample supports only the MiniZorah and ZorahFull scene files.";
            return;
        }
        // Switch the entire preset so Full receives its own camera, compact
        // attribute upload and root-page/CLAS budgets, not Mini's old settings.
        loadBuiltInSample(id);
        return;
    }
    StartupLogScope scope(std::string("Editor scene load '") + sceneFilePath_ + "'");

    const std::filesystem::path path = resolveSceneAssetPath(sceneFilePath_);
    if (scene_.dirty()) {
        requestPendingSceneAction(PendingSceneAction::LoadScene, path);
        return;
    }

    if (preserveSampleEnvironmentForNextSceneLoad_) {
        preserveSampleEnvironmentForNextSceneLoad_ = false;
    } else {
        environmentFromSample_ = false;
    }

    if (path.empty()) {
        sceneStatus_ = "Scene path is empty.";
        return;
    }

    cancelSceneLoad();
    if (!fromSample) { samplePipelineCache_.reset(); }
    ++sceneLoadGeneration_;
    pendingSceneLoadPath_ = path;
    const auto options = editor::streamSceneLoadOptions(renderGraph_, path, PROJECT_SOURCE_DIR);
    pendingSceneStreamAssetPath_ = options.streamAssetPath;
    pendingSceneLoad_ = sceneLoader_.request(path, options);
    if (!pendingSceneLoad_.valid()) {
        sceneStatus_ = "Failed to schedule scene load.";
        return;
    }
    sceneStatus_ = "Loading scene: " + path.string();
    spdlog::info(
        "[Startup] Scheduled asynchronous editor scene load generation={} path='{}'",
        sceneLoadGeneration_,
        path.string());
}

void EditorApplication::pollSceneLoad()
{
    if (pendingSceneResourcePreparation_) {
        bool resourcesComplete = false;
        std::string log;
        // During initial startup (before any scene is live), spend a larger slice
        // per frame on GPU texture upload preparation instead of throttling to 2 ms/frame.
        const double pumpBudgetMs = scene_.valid() ? 2.0 : 50.0;
        const render::Result<> result = graphExecutor_->pumpSceneResourcePreparation(*readySceneLoad_, pumpBudgetMs, pendingSceneResourceProgress_, log).transform([&](auto value) { resourcesComplete = std::move(value); });
        if (!result) {
            pendingSceneResourcePreparation_ = false;
            graphExecutor_->cancelSceneResourcePreparation();
            readySceneLoad_.reset();
            pendingSceneLoadPath_.clear();
            sceneStatus_ = log.empty()
                ? "Failed to prepare scene GPU resources."
                : "Failed to prepare scene GPU resources: " + log;
            return;
        }
        if (!resourcesComplete) {
            return;
        }
        pendingSceneResourcePreparation_ = false;
        pendingSceneResourceProgress_.phase = scene::SceneLoadPhase::Finalizing;
        pendingSceneResourceProgress_.fraction = 0.97f;
        finishActiveTransformTransactions();
        if (scene_.dirty()) {
            pendingSceneAction_ = PendingSceneAction::CommitLoadedScene;
            sceneStatus_ = "New scene is ready; resolve unsaved changes before switching.";
            return;
        }
        commitLoadedScene(std::move(readySceneLoad_));
        return;
    }

    if (!pendingSceneLoad_.valid() || !pendingSceneLoad_.complete()) {
        return;
    }

    const scene::SceneLoadProgress progress = pendingSceneLoad_.progress();
    if (progress.status == scene::SceneLoadStatus::Cancelled) {
        sceneStatus_ = "Scene load cancelled.";
        pendingSceneLoad_ = {};
        pendingSceneLoadPath_.clear();
        return;
    }
    if (progress.status == scene::SceneLoadStatus::Failed) {
        sceneStatus_ = progress.error.empty()
            ? "Failed to load scene."
            : "Failed to load scene: " + progress.error;
        spdlog::warn("[Startup] Scene load failed: {}", sceneStatus_);
        pendingSceneLoad_ = {};
        pendingSceneLoadPath_.clear();
        return;
    }
    if (progress.status != scene::SceneLoadStatus::Succeeded) {
        return;
    }

    readySceneLoad_ = pendingSceneLoad_.takeResult();
    if (readySceneLoad_ == nullptr) {
        sceneStatus_ = "Scene load completed without a scene result.";
        pendingSceneLoad_ = {};
        pendingSceneLoadPath_.clear();
        return;
    }
    pendingSceneLoad_ = {};

    if (device_ != nullptr && graphExecutor_ != nullptr) {
        render::RenderGraphProperties properties = render::RenderGraphProperties::object();
        properties["path"] = displayPathForProperty(readySceneLoad_->sourcePath());
        std::string log;
        const render::Result<> result = graphExecutor_->beginSceneResourcePreparation(
            *device_,
            properties,
            *readySceneLoad_,
            log,
            &renderGraph_);
        if (!result) {
            readySceneLoad_.reset();
            pendingSceneLoadPath_.clear();
            sceneStatus_ = log.empty()
                ? "Failed to begin scene GPU resource preparation."
                : "Failed to begin scene GPU resource preparation: " + log;
            return;
        }
        pendingSceneResourcePreparation_ = true;
        pendingSceneResourceProgress_ = progress;
        pendingSceneResourceProgress_.status = scene::SceneLoadStatus::Running;
        pendingSceneResourceProgress_.phase = scene::SceneLoadPhase::GPUUpload;
        pendingSceneResourceProgress_.fraction = 0.65f;
        sceneStatus_ = "Preparing scene GPU resources while the current scene remains active.";
        return;
    }
    finishActiveTransformTransactions();
    if (scene_.dirty()) {
        pendingSceneAction_ = PendingSceneAction::CommitLoadedScene;
        sceneStatus_ = "New scene is ready; resolve unsaved changes before switching.";
        return;
    }
    commitLoadedScene(std::move(readySceneLoad_));
}

void EditorApplication::cancelSceneLoad()
{
    if (pendingSceneLoad_.valid() && !pendingSceneLoad_.complete()) {
        (void)pendingSceneLoad_.cancel();
    }
    pendingSceneLoad_ = {};
    if (pendingSceneResourcePreparation_ && graphExecutor_ != nullptr) {
        graphExecutor_->cancelSceneResourcePreparation();
    }
    pendingSceneResourcePreparation_ = false;
    pendingSceneResourceProgress_ = {};
    readySceneLoad_.reset();
    pendingSceneLoadPath_.clear();
    pendingSceneStreamAssetPath_.clear();
    if (pendingSceneAction_ == PendingSceneAction::CommitLoadedScene) {
        pendingSceneAction_ = PendingSceneAction::None;
    }
}

bool EditorApplication::waitForPendingSceneLoad(uint32_t timeoutMilliseconds)
{
    if (!pendingSceneLoad_.valid() && !pendingSceneResourcePreparation_) {
        return true;
    }
    const auto deadline = std::chrono::steady_clock::now() +
        std::chrono::milliseconds(timeoutMilliseconds);
    while ((pendingSceneLoad_.valid() || pendingSceneResourcePreparation_) &&
           std::chrono::steady_clock::now() < deadline) {
        pollSceneLoad();
        if (!pendingSceneLoad_.valid() && !pendingSceneResourcePreparation_) {
            return scene_.valid();
        }
        SDL_Delay(1);
    }
    return !pendingSceneLoad_.valid() && !pendingSceneResourcePreparation_ && scene_.valid();
}

void EditorApplication::commitLoadedScene(std::unique_ptr<scene::SceneDocument> loadedScene)
{
    if (loadedScene == nullptr || !loadedScene->valid()) {
        sceneStatus_ = "Cannot commit an invalid loaded scene.";
        return;
    }

    if (graphExecutor_ != nullptr) {
        graphExecutor_->acceptSceneResourcePreparation();
    }
    historyResources_.invalidateAll();
    scene_ = std::move(*loadedScene);
    renderWorld_.setScene(&scene_);
    renderWorld_.setLighting(scene_.lighting());
    if (graphExecutor_ != nullptr) {
        graphExecutor_->bindRuntimeScene(&scene_);
    }
    if (scene_.realtimeGI() && render::detail::usesSceneRealtimeGI(renderGraph_)) {
        environmentFromSample_ = false;
    }
    if (!environmentUserEdited_ && !environmentFromSample_) {
        if (scene_.hasEnvironmentSettings()) {
            renderWorld_.setEnvironment(scene_.environment());
        } else {
            renderWorld_.setEnvironment(render::EnvironmentSettings{});
        }
    }
    if (!startupEnvironmentPath_.empty()) {
        const std::filesystem::path startupHdri = std::move(startupEnvironmentPath_);
        startupEnvironmentPath_.clear();
        setEnvironmentPath(startupHdri);
    }
    pendingSceneLoad_ = {};
    pendingSceneResourcePreparation_ = false;
    pendingSceneResourceProgress_ = {};
    const auto openedPath = std::move(pendingSceneLoadPath_);
    pendingSceneLoadPath_.clear();

    sceneSelection_ = SceneSelection{};
    resetTransformHistory();
    const auto& sourcePath = scene_.sourcePath();
    const auto& scenePath = openedPath.empty() ? sourcePath : openedPath;
    copyToBuffer(displayPathForProperty(scenePath), sceneFilePath_, sizeof(sceneFilePath_));
    addRecentScenePath(scenePath);
    // A same-path reload still replaces the runtime scene identity and may change
    // resident geometry. Force the preview passes to compile against the new scene
    // even when no RenderGraph property needs to change.
    viewportPreviewValid_ = false;
    viewportPreviewNeedsRender_ = true;
    applyLoadedSceneToRenderGraph(sourcePath);
    pendingSceneStreamAssetPath_.clear();
    applyLoadedSceneCamera();

    const scene::SceneStats& stats = scene_.stats();
    sceneStatus_ = "Loaded " + scenePath.string() + " (" + std::to_string(stats.renderNodeCount) +
        " render nodes, " + std::to_string(scene_.nodes().size()) + " scene nodes).";
    if (!scene_.documentWarning().empty()) {
        sceneStatus_ += " Warning: " + scene_.documentWarning();
    }
    spdlog::info(
        "[Startup] Editor scene loaded nodes={} renderNodes={} primitives={} triangles={} images={} textures={}",
        scene_.nodes().size(),
        stats.renderNodeCount,
        stats.primitiveCount,
        stats.triangleCount,
        stats.imageCount,
        stats.textureCount);
}

void EditorApplication::addRenderGraphNode(std::string type, ImVec2 screenPosition)
{
    if (type.empty()) {
        return;
    }
    if (type == "FinalBlitPass" && !renderGraph_.presentationOutputName().empty()) {
        renderGraphStatus_ = "The graph already has a FinalBlit presentation output";
        return;
    }

    const std::string nodeName = makeUniqueNodeName(renderGraph_, type);
    render::RenderGraphProperties properties = defaultPropertiesForPass(type);
    const float fallbackOffset = static_cast<float>(renderGraph_.nodes().size()) * 34.0f * mainScale_;
    render::RenderGraphNode* node = renderGraph_.addNode(
        std::move(type),
        nodeName,
        std::move(properties),
        72.0f * mainScale_ + fallbackOffset,
        96.0f * mainScale_ + fallbackOffset);
    if (node == nullptr) {
        renderGraphStatus_ = "Failed to add render pass node";
        return;
    }

    if (screenPosition.x >= 0.0f && screenPosition.y >= 0.0f) {
        ImNodes::SetNodeScreenSpacePos(static_cast<int>(node->id), screenPosition);
        const ImVec2 gridPosition = ImNodes::GetNodeGridSpacePos(static_cast<int>(node->id));
        renderGraph_.setNodePosition(node->id, gridPosition.x, gridPosition.y);
    } else {
        graphEditorPositionsInitialized_ = false;
    }

    selectedGraphNodeId_ = static_cast<int>(node->id);
    selectedGraphLinkId_ = -1;
    if (node->type == "FinalBlitPass") {
        activePreviewOutput_ = renderGraph_.presentationOutputName();
        copyToBuffer(activePreviewOutput_, previewOutputBuffer_, sizeof(previewOutputBuffer_));
        copyToBuffer(activePreviewOutput_, graphOutputBuffer_, sizeof(graphOutputBuffer_));
    }
    viewportPreviewValid_ = false;
    renderGraphStatus_ = std::string("Added ") + node->name;
}

void EditorApplication::markRenderGraphOutput(std::string outputName)
{
    if (outputName.empty()) {
        return;
    }

    renderGraph_.clearOutputs();
    if (!renderGraph_.markOutput(outputName)) {
        renderGraphStatus_ = std::string("Invalid graph output '") + outputName + "'";
        return;
    }
    copyToBuffer(outputName, graphOutputBuffer_, sizeof(graphOutputBuffer_));
    viewportPreviewValid_ = false;
    renderGraphStatus_ = std::string("Graph output set to ") + outputName;
}

void EditorApplication::setActivePreviewOutput(std::string outputName)
{
    if (outputName.empty()) {
        return;
    }

    pendingVisibilityPreviewNodeId_ = 0;
    visibilityPreviewOutput_.clear();
    visibilityPreviewReturnOutput_.clear();
    activePreviewOutput_ = std::move(outputName);
    copyToBuffer(activePreviewOutput_, previewOutputBuffer_, sizeof(previewOutputBuffer_));
    if (graphExecutor_ != nullptr &&
        graphExecutor_->compiled() &&
        graphExecutor_->isExportedOutput(activePreviewOutput_) &&
        graphExecutor_->outputResource(activePreviewOutput_) != nullptr &&
        bindViewportPreviewOutput(activePreviewOutput_)) {
        viewportPreviewValid_ = true;
        viewportPreviewNeedsRender_ = true;
    } else {
        destroyViewportDescriptor();
        viewportPreviewValid_ = false;
        viewportPreviewNeedsRender_ = true;
    }
    renderGraphStatus_ = std::string("Preview output set to ") + activePreviewOutput_;
}

bool EditorApplication::bindViewportPreviewOutput(std::string_view outputName)
{
    if (graphExecutor_ == nullptr || !imguiRendererInitialized_) {
        return false;
    }
    if (!graphExecutor_->isExportedOutput(outputName)) {
        renderGraphStatus_ = std::string("RenderGraph preview output requires recompilation: ") + std::string(outputName);
        return false;
    }
    render::RenderGraphResource* output = graphExecutor_->outputResource(outputName);
    if (output == nullptr || output->view == nullptr) {
        renderGraphStatus_ = std::string("RenderGraph preview output texture is not available: ") + std::string(outputName);
        return false;
    }
    if (output->desc.type != render::TextureType::Texture2D) {
        renderGraphStatus_ = "Volume resources cannot be shown in the 2D viewport; preview FinalBlit.color";
        return false;
    }

    auto descriptor = imguiBackend_.addTexture(*output->view);
    if (!descriptor) {
        renderGraphStatus_ = std::string("ImGui viewport texture registration failed: ") + render::resultToString(descriptor);
        return false;
    }
    destroyViewportDescriptor();
    viewportDescriptor_ = *descriptor;
    return true;
}
int EditorApplication::graphInputAttributeId(const render::RenderGraphNode& node, uint32_t fieldIndex) const
{
    return static_cast<int>(node.id * 100u + 1u + fieldIndex);
}

int EditorApplication::graphOutputAttributeId(const render::RenderGraphNode& node, uint32_t fieldIndex) const
{
    return static_cast<int>(node.id * 100u + 51u + fieldIndex);
}

void EditorApplication::drawRenderGraphNode(const render::RenderGraphNode& node)
{
    std::unique_ptr<render::RenderGraphPass> pass = render::createRenderGraphPass(node.type);
    render::RenderPassReflection reflection;
    if (pass != nullptr) {
        pass->setProperties(node.properties);
        reflection = pass->reflect(render::RenderGraphCompileContext{});
    }

    ImNodes::BeginNode(static_cast<int>(node.id));
    ImNodes::BeginNodeTitleBar();
    ImGui::TextUnformatted(node.name.c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("(%s)", node.type.c_str());
    ImNodes::EndNodeTitleBar();

    uint32_t inputIndex = 0;
    uint32_t outputIndex = 0;
    for (const render::RenderGraphField& field : reflection.fields()) {
        if (field.visibility == render::RenderGraphFieldVisibility::Input) {
            ImNodes::BeginInputAttribute(graphInputAttributeId(node, inputIndex++));
            ImGui::TextUnformatted(field.name.c_str());
            ImGui::SameLine();
            ImGui::TextDisabled("%s", renderGraphFieldTag(field).c_str());
            setRenderGraphFieldTooltip(field);
            ImNodes::EndInputAttribute();
        }
    }

    if (node.type == "ClearColorPass" && node.properties.contains("color")) {
        ImNodes::BeginStaticAttribute(static_cast<int>(node.id * 100u + 90u));
        const auto& color = node.properties["color"];
        ImGui::ColorButton(
            "##ClearPreview",
            ImVec4(
                color.size() > 0 ? color[0].get<float>() : 0.0f,
                color.size() > 1 ? color[1].get<float>() : 0.0f,
                color.size() > 2 ? color[2].get<float>() : 0.0f,
                color.size() > 3 ? color[3].get<float>() : 1.0f),
            ImGuiColorEditFlags_NoTooltip,
            ImVec2(34.0f * mainScale_, 16.0f * mainScale_));
        ImNodes::EndStaticAttribute();
    }

    for (const render::RenderGraphField& field : reflection.fields()) {
        if (field.visibility == render::RenderGraphFieldVisibility::Output) {
            const std::string fullName = render::makeRenderGraphFieldName(node.name, field.name);
            const bool markedOutput = field.presentationOutput || isMarkedRenderGraphOutput(renderGraph_, fullName);
            const bool previewOutput = fullName == activePreviewOutput_;
            const int attributeId = graphOutputAttributeId(node, outputIndex++);
            if (markedOutput) {
                ImNodes::PushColorStyle(ImNodesCol_Pin, IM_COL32(231, 65, 65, 255));
                ImNodes::PushColorStyle(ImNodesCol_PinHovered, IM_COL32(255, 112, 112, 255));
            } else if (previewOutput) {
                ImNodes::PushColorStyle(ImNodesCol_Pin, IM_COL32(82, 196, 126, 255));
                ImNodes::PushColorStyle(ImNodesCol_PinHovered, IM_COL32(125, 230, 158, 255));
            }
            ImNodes::BeginOutputAttribute(
                attributeId,
                markedOutput || previewOutput ? ImNodesPinShape_QuadFilled : ImNodesPinShape_CircleFilled);
            std::string label = field.name;
            label += "  ";
            label += renderGraphFieldTag(field);
            if (markedOutput) {
                label += field.presentationOutput ? "  [Present]" : "  [Graph Output]";
            }
            if (previewOutput) {
                label += "  [Preview]";
            }
            const float textWidth = ImGui::CalcTextSize(label.c_str()).x;
            ImGui::Indent(std::max(90.0f * mainScale_ - textWidth, 0.0f));
            ImGui::TextUnformatted(label.c_str());
            setRenderGraphFieldTooltip(field);
            ImNodes::EndOutputAttribute();
            if (markedOutput || previewOutput) {
                ImNodes::PopColorStyle();
                ImNodes::PopColorStyle();
            }
        }
    }

    ImNodes::EndNode();
}

void EditorApplication::drawRenderGraphEditorWindow()
{
    resourceInspectorVisible_ = false;
    if (graphExecutor_) { graphExecutor_->setExecutionCaptureEnabled(false); }
    if (!renderGraphEditorOpen_) {
        return;
    }

    ImGuiWindowClass windowClass;
    windowClass.ParentViewportId = 0;
    windowClass.ViewportFlagsOverrideSet = ImGuiViewportFlags_NoAutoMerge;
    windowClass.ViewportFlagsOverrideClear =
        ImGuiViewportFlags_NoDecoration | ImGuiViewportFlags_NoTaskBarIcon;
    ImGui::SetNextWindowClass(&windowClass);

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImGui::SetNextWindowPos(
        ImVec2(viewport->WorkPos.x + 48.0f * mainScale_, viewport->WorkPos.y + 48.0f * mainScale_),
        ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(1220.0f * mainScale_, 760.0f * mainScale_), ImGuiCond_FirstUseEver);

    if (!ImGui::Begin("Render Graph Editor", &renderGraphEditorOpen_,
            ImGuiWindowFlags_NoDocking | ImGuiWindowFlags_NoTitleBar)) {
        ImGui::End();
        return;
    }

    if (ImGui::Button(gpuDrivenScenesOnly_ ? "Reset Scene" : "New Graph")) {
        resetDefaultRenderGraph();
    }
    if (!gpuDrivenScenesOnly_) {
        ImGui::SameLine();
        if (ImGui::Button("Load")) { loadRenderGraph(); }
    }
    ImGui::SameLine();
    if (ImGui::Button("Save")) {
        saveRenderGraph();
    }
    ImGui::SameLine();
    if (ImGui::Button("Validate")) {
        std::string log;
        renderGraph_.validate(log);
        renderGraphStatus_ = log;
    }
    if (!renderGraphStatus_.empty()) {
        ImGui::SameLine();
        ImGui::TextDisabled("%s", renderGraphStatus_.c_str());
    }

    ImGui::Separator();

    if (ImGui::BeginTabBar("RenderGraphEditorTabs")) {
        if (ImGui::BeginTabItem("Editor")) {
            const ImGuiStyle& style = ImGui::GetStyle();
            const float spacing = style.ItemSpacing.x;
            const ImVec2 available = ImGui::GetContentRegionAvail();
            const float bottomHeight = std::min(
                218.0f * mainScale_,
                std::max(150.0f * mainScale_, available.y * 0.42f));
            const float topHeight = std::max(260.0f * mainScale_, available.y - bottomHeight - spacing);
            const float sideWidth = std::min(420.0f * mainScale_, std::max(1.0f, (available.x - spacing) * 0.38f));
            const float canvasWidth = std::max(1.0f, available.x - sideWidth - spacing);

            ImGui::BeginChild("GraphCanvasPanel", ImVec2(canvasWidth, topHeight), true);
            ImGui::TextUnformatted("Graph Editor");
            ImGui::Separator();
            drawRenderGraphPanel();
            ImGui::EndChild();

            ImGui::SameLine();

            ImGui::BeginChild("RenderUIPanel", ImVec2(0.0f, topHeight), true);
            ImGui::TextUnformatted("Render UI");
            ImGui::Separator();
            drawRenderGraphRenderUiPanel();
            ImGui::EndChild();

            ImGui::BeginChild("GraphSettingsPanel", ImVec2(sideWidth, 0.0f), true);
            ImGui::TextUnformatted("Graph Editor Settings");
            ImGui::Separator();
            drawRenderGraphSettingsPanel();
            ImGui::EndChild();

            ImGui::SameLine();

            ImGui::BeginChild("RenderPassesPanel", ImVec2(0.0f, 0.0f), true);
            ImGui::TextUnformatted("Render Passes");
            ImGui::Separator();
            drawRenderPassesPanel();
            ImGui::EndChild();
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Execution")) {
            const auto previousSelection = graphExecutionViewer_.selectedPassId();
            if (graphExecutor_) { graphExecutionViewer_.update(graphExecutor_->executionSnapshot()); }
            graphExecutionViewer_.draw(mainScale_);
            if (graphExecutor_) { graphExecutor_->setExecutionCaptureEnabled(graphExecutionViewer_.wantsCapture()); }
            const auto selectedPass = graphExecutionViewer_.selectedPassId();
            if (selectedPass != UINT32_MAX && selectedPass != previousSelection && renderGraph_.findNode(selectedPass)) {
                selectedGraphNodeId_ = static_cast<int>(selectedPass);
            }
            ImGui::EndTabItem();
        }
        if (ImGui::BeginTabItem("Resources", nullptr, resourceInspectorSelectTab_ ? ImGuiTabItemFlags_SetSelected : 0)) {
            resourceInspectorVisible_ = true;
            resourceInspectorSelectTab_ = false;
            resourceInspector_.draw(debugRuntime_ ? *debugRuntime_ : resourceInspector_.runtime(), *device_, imguiBackend_, mainScale_);
            ImGui::EndTabItem();
        }
        ImGui::EndTabBar();
    }
    ImGui::End();
}

void EditorApplication::drawRenderGraphPanel()
{
    struct AttributeInfo {
        std::string fullName;
        render::RenderGraphFieldVisibility visibility = render::RenderGraphFieldVisibility::Output;
        render::RenderGraphResourceType resourceType = render::RenderGraphResourceType::Texture2D;
        render::RenderGraphResourceAccess access = render::RenderGraphResourceAccess::None;
        std::string tag;
    };
    std::unordered_map<int, AttributeInfo> attributes;
    std::unordered_map<std::string, int> inputAttributeIds;
    std::unordered_map<std::string, int> outputAttributeIds;

    for (const render::RenderGraphNode& node : renderGraph_.nodes()) {
        std::unique_ptr<render::RenderGraphPass> pass = render::createRenderGraphPass(node.type);
        if (pass == nullptr) {
            continue;
        }
        pass->setProperties(node.properties);
        const render::RenderPassReflection reflection = pass->reflect(render::RenderGraphCompileContext{});
        uint32_t inputIndex = 0;
        uint32_t outputIndex = 0;
        for (const render::RenderGraphField& field : reflection.fields()) {
            const std::string fullName = render::makeRenderGraphFieldName(node.name, field.name);
            AttributeInfo info{
                .fullName = fullName,
                .visibility = field.visibility,
                .resourceType = field.resourceType,
                .access = field.access,
                .tag = renderGraphFieldTag(field),
            };
            if (field.visibility == render::RenderGraphFieldVisibility::Input) {
                const int attrId = graphInputAttributeId(node, inputIndex++);
                attributes.emplace(attrId, info);
                inputAttributeIds.emplace(fullName, attrId);
            } else {
                const int attrId = graphOutputAttributeId(node, outputIndex++);
                attributes.emplace(attrId, info);
                outputAttributeIds.emplace(fullName, attrId);
            }
        }
    }

    ImNodes::BeginNodeEditor();
    ImNodes::PushAttributeFlag(ImNodesAttributeFlags_EnableLinkDetachWithDragClick);
    if (!graphEditorPositionsInitialized_) {
        for (const render::RenderGraphNode& node : renderGraph_.nodes()) {
            ImNodes::SetNodeGridSpacePos(
                static_cast<int>(node.id),
                ImVec2(node.uiX, node.uiY));
        }
        graphEditorPositionsInitialized_ = true;
    }

    for (const render::RenderGraphNode& node : renderGraph_.nodes()) {
        drawRenderGraphNode(node);
    }
    ImNodes::PopAttributeFlag();

    for (const render::RenderGraphEdge& edge : renderGraph_.edges()) {
        const std::string src = render::makeRenderGraphFieldName(edge.srcPass, edge.srcField);
        const std::string dst = render::makeRenderGraphFieldName(edge.dstPass, edge.dstField);
        const auto srcAttr = outputAttributeIds.find(src);
        const auto dstAttr = inputAttributeIds.find(dst);
        if (srcAttr != outputAttributeIds.end() && dstAttr != inputAttributeIds.end()) {
            ImNodes::Link(static_cast<int>(edge.id), srcAttr->second, dstAttr->second);
        }
    }

    ImNodes::MiniMap(0.16f, ImNodesMiniMapLocation_BottomRight);
    ImNodes::EndNodeEditor();

    if (ImGui::BeginDragDropTarget()) {
        if (const ImGuiPayload* payload = ImGui::AcceptDragDropPayload(kRenderPassDragPayload)) {
            const char* payloadData = static_cast<const char*>(payload->Data);
            if (payloadData != nullptr && payload->DataSize > 1) {
                addRenderGraphNode(
                    std::string(payloadData, static_cast<size_t>(payload->DataSize - 1)),
                    ImGui::GetMousePos());
            }
        }
        ImGui::EndDragDropTarget();
    }

    for (const render::RenderGraphNode& node : renderGraph_.nodes()) {
        const ImVec2 position = ImNodes::GetNodeGridSpacePos(static_cast<int>(node.id));
        renderGraph_.setNodePosition(node.id, position.x, position.y);
    }

    int hoveredAttribute = 0;
    if (ImNodes::IsPinHovered(&hoveredAttribute)) {
        const auto hovered = attributes.find(hoveredAttribute);
        if (hovered != attributes.end()) {
            ImGui::SetTooltip(
                "%s\n%s",
                hovered->second.fullName.c_str(),
                hovered->second.tag.c_str());
            if (hovered->second.visibility == render::RenderGraphFieldVisibility::Output &&
                ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
                copyToBuffer(hovered->second.fullName, graphOutputBuffer_, sizeof(graphOutputBuffer_));
                ImGui::OpenPopup("RenderGraphOutputPinMenu");
            }
        }
    }

    if (ImGui::BeginPopup("RenderGraphOutputPinMenu")) {
        ImGui::TextUnformatted(graphOutputBuffer_);
        ImGui::Separator();
        if (ImGui::MenuItem("Inspect Resource")) {
            resourceInspector_.select(graphOutputBuffer_);
            resourceInspectorSelectTab_ = true;
        }
        if (ImGui::MenuItem("Preview This Output")) {
            setActivePreviewOutput(graphOutputBuffer_);
        }
        if (ImGui::MenuItem("Set Graph Output", nullptr, false,
                graphOutputBuffer_ != renderGraph_.presentationOutputName())) {
            markRenderGraphOutput(graphOutputBuffer_);
        }
        ImGui::EndPopup();
    }

    int startedAttribute = 0;
    int endedAttribute = 0;
    if (ImNodes::IsLinkCreated(&startedAttribute, &endedAttribute)) {
        const auto started = attributes.find(startedAttribute);
        const auto ended = attributes.find(endedAttribute);
        if (started != attributes.end() && ended != attributes.end()) {
            const AttributeInfo* src = &started->second;
            const AttributeInfo* dst = &ended->second;
            if (src->visibility == render::RenderGraphFieldVisibility::Input &&
                dst->visibility == render::RenderGraphFieldVisibility::Output) {
                std::swap(src, dst);
            }
            if (src->visibility == render::RenderGraphFieldVisibility::Output &&
                dst->visibility == render::RenderGraphFieldVisibility::Input) {
                if (src->resourceType != dst->resourceType) {
                    renderGraphStatus_ = std::string("Cannot link ") +
                        renderGraphResourceTypeName(src->resourceType) +
                        " output to " +
                        renderGraphResourceTypeName(dst->resourceType) +
                        " input";
                } else if (renderGraph_.addEdge(src->fullName, dst->fullName) == nullptr) {
                    renderGraphStatus_ = "Link already exists or endpoint is invalid";
                } else {
                    viewportPreviewValid_ = false;
                }
            }
        }
    }

    int destroyedLink = 0;
    if (ImNodes::IsLinkDestroyed(&destroyedLink)) {
        renderGraph_.removeEdge(static_cast<uint32_t>(destroyedLink));
        viewportPreviewValid_ = false;
    }

    const int selectedNodeCount = ImNodes::NumSelectedNodes();
    if (selectedNodeCount > 0) {
        std::vector<int> selectedNodes(static_cast<size_t>(selectedNodeCount));
        ImNodes::GetSelectedNodes(selectedNodes.data());
        selectedGraphNodeId_ = selectedNodes.front();
        selectedGraphLinkId_ = -1;
    }
    const int selectedLinkCount = ImNodes::NumSelectedLinks();
    if (selectedLinkCount > 0) {
        std::vector<int> selectedLinks(static_cast<size_t>(selectedLinkCount));
        ImNodes::GetSelectedLinks(selectedLinks.data());
        selectedGraphLinkId_ = selectedLinks.front();
        selectedGraphNodeId_ = -1;
    }

    if (ImGui::IsWindowFocused(ImGuiFocusedFlags_RootAndChildWindows) &&
        ImGui::IsKeyPressed(ImGuiKey_Delete)) {
        if (selectedGraphLinkId_ >= 0 && renderGraph_.removeEdge(static_cast<uint32_t>(selectedGraphLinkId_))) {
            selectedGraphLinkId_ = -1;
            viewportPreviewValid_ = false;
        } else if (selectedGraphNodeId_ >= 0 &&
            renderGraph_.removeNode(static_cast<uint32_t>(selectedGraphNodeId_))) {
            selectedGraphNodeId_ = -1;
            viewportPreviewValid_ = false;
        }
    }
}

void EditorApplication::drawRenderGraphSettingsPanel()
{
    const std::string graphName = renderGraph_.name();
    if (ImGui::BeginCombo("Open Graph", graphName.c_str())) {
        ImGui::Selectable(graphName.c_str(), true);
        ImGui::EndCombo();
    }

    ImGui::PushItemWidth(-1.0f);
    ImGui::InputText("##GraphPath", graphFilePath_, sizeof(graphFilePath_));
    ImGui::PopItemWidth();

    if (ImGui::Button(gpuDrivenScenesOnly_ ? "Reset Scene" : "New Graph")) {
        resetDefaultRenderGraph();
    }
    if (!gpuDrivenScenesOnly_) {
        ImGui::SameLine();
        if (ImGui::Button("Load")) { loadRenderGraph(); }
    }
    ImGui::SameLine();
    if (ImGui::Button("Save")) {
        saveRenderGraph();
    }

    if (ImGui::Button("Validate Graph")) {
        std::string log;
        renderGraph_.validate(log);
        renderGraphStatus_ = log;
    }

    if (ImGui::BeginCombo(gpuDrivenScenesOnly_ ? "Scene" : "Built-in Sample", "Load...")) {
        const auto samples = gpuDrivenScenesOnly_ ? render::listGPUDrivenSceneSamples() : render::listBuiltInRenderSamples();
        for (const render::RenderSampleDesc& desc : samples) {
            if (ImGui::Selectable(desc.name.c_str())) {
                loadBuiltInSample(desc.id.c_str());
            }
            if (!desc.description.empty() && ImGui::IsItemHovered()) {
                ImGui::SetTooltip("%s", desc.description.c_str());
            }
        }
        ImGui::EndCombo();
    }
    if (!gpuDrivenScenesOnly_) {
        const auto samples = render::listBuiltInRenderSamples();
        const auto studio = std::find_if(samples.begin(), samples.end(), [&](const auto& sample) {
            return sample.category == "Studio LookDev" && sample.graphPath == graphFilePath_;
        });
        if (ImGui::BeginCombo("Studio LookDev Scene", studio != samples.end() ? studio->name.c_str() : "Select studio scene...")) {
            bool available = false;
            for (const auto& sample : samples) {
                if (sample.category != "Studio LookDev") { continue; }
                available = true;
                if (ImGui::Selectable(sample.name.c_str(), studio != samples.end() && sample.id == studio->id)) {
                    loadBuiltInSample(sample.id.c_str());
                }
                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("%s", sample.description.c_str()); }
            }
            if (!available) { ImGui::TextDisabled("No Studio LookDev scenes. Run BuildStudioLookDev.py and restart."); }
            ImGui::EndCombo();
        }
        const auto current = std::find_if(samples.begin(), samples.end(), [&](const auto& sample) {
            return sample.category == "Painter Validation" && sample.graphPath == graphFilePath_;
        });
        if (ImGui::BeginCombo("Painter Material Scene", current != samples.end() ? current->name.c_str() : "Select scene...")) {
            bool available = false;
            for (const auto& sample : samples) {
                if (sample.category != "Painter Validation") { continue; }
                available = true;
                if (ImGui::Selectable(sample.name.c_str(), current != samples.end() && sample.id == current->id)) {
                    loadBuiltInSample(sample.id.c_str());
                }
                if (ImGui::IsItemHovered()) { ImGui::SetTooltip("%s", sample.description.c_str()); }
            }
            if (!available) { ImGui::TextDisabled("No imported Painter scenes. Run BuildLookDevScenes.py and restart."); }
            ImGui::EndCombo();
        }
    }
    if (lookDevComparisonGraph_) {
        int selectedPath = static_cast<int>(lookDevRenderPath_);
        if (ImGui::Combo("LookDev Render Path", &selectedPath,
                "Comparison\0Path Trace Only\0Deferred Only\0")) {
            setLookDevRenderPath(static_cast<render::LookDevRenderPath>(selectedPath));
        }
        if (ImGui::IsItemHovered()) {
            ImGui::SetTooltip("Only modes remove the inactive passes. Scene, camera and display settings are retained.");
        }
    }
    if (!gpuDrivenScenesOnly_) {
        drawEnvironmentQuickControls();
    }
    ImGui::Separator();
    const std::string presentationOutput = renderGraph_.presentationOutputName();
    if (!presentationOutput.empty()) {
        ImGui::TextUnformatted("Final Output (automatic)");
        ImGui::TextWrapped("%s", presentationOutput.c_str());
        if (ImGui::Button("Show Final Output")) {
            setActivePreviewOutput(presentationOutput);
        }
        ImGui::Separator();
    }
    ImGui::TextUnformatted("Graph Output");
    ImGui::PushItemWidth(-1.0f);
    ImGui::InputText("##GraphOutput", graphOutputBuffer_, sizeof(graphOutputBuffer_));
    ImGui::PopItemWidth();
    if (ImGui::Button("Set Graph Output")) {
        markRenderGraphOutput(graphOutputBuffer_);
    }

    for (const render::RenderGraphOutput& output : renderGraph_.outputs()) {
        const std::string outputName = render::makeRenderGraphFieldName(output.passName, output.fieldName);
        ImGui::BulletText("%s", outputName.c_str());
    }

    ImGui::Separator();
    ImGui::TextUnformatted("Preview Output");
    ImGui::PushItemWidth(-1.0f);
    ImGui::InputText("##PreviewOutput", previewOutputBuffer_, sizeof(previewOutputBuffer_));
    ImGui::PopItemWidth();
    if (ImGui::Button("Set Preview Output")) {
        setActivePreviewOutput(previewOutputBuffer_);
    }
    if (!activePreviewOutput_.empty()) {
        ImGui::TextDisabled("Active: %s", activePreviewOutput_.c_str());
    }

    for (const render::RenderGraphOutput& output : renderGraph_.outputs()) {
        const std::string outputName = render::makeRenderGraphFieldName(output.passName, output.fieldName);
        const bool selected = outputName == activePreviewOutput_;
        if (ImGui::Selectable(outputName.c_str(), selected)) {
            setActivePreviewOutput(outputName);
        }
    }
    ImGui::Separator();
    ImGui::Text("Nodes: %zu", renderGraph_.nodes().size());
    ImGui::Text("Edges: %zu", renderGraph_.edges().size());
    if (!renderGraphStatus_.empty()) {
        ImGui::Separator();
        ImGui::TextWrapped("%s", renderGraphStatus_.c_str());
    }
}

void EditorApplication::drawRenderPassesPanel()
{
    const float spacing = ImGui::GetStyle().ItemSpacing.x;
    const float clearWidth = ImGui::CalcTextSize("Clear").x + ImGui::GetStyle().FramePadding.x * 2.0f;
    ImGui::SetNextItemWidth(std::max(1.0f, ImGui::GetContentRegionAvail().x - clearWidth - spacing));
    bool searchChanged = ImGui::InputTextWithHint(
        "##RenderPassSearch", "Search name, type or description...",
        renderPassSearch_, sizeof(renderPassSearch_), ImGuiInputTextFlags_EscapeClearsAll);
    ImGui::SameLine();
    ImGui::BeginDisabled(renderPassSearch_[0] == '\0');
    if (ImGui::Button("Clear")) {
        renderPassSearch_[0] = '\0';
        searchChanged = true;
    }
    ImGui::EndDisabled();

    // Keep the search field visible while scrolling through the matching cards.
    if (!ImGui::BeginChild("RenderPassResults", ImVec2(0.0f, 0.0f))) {
        ImGui::EndChild();
        return;
    }
    if (searchChanged) {
        ImGui::SetScrollY(0.0f);
    }

    const float cardWidth = 148.0f * mainScale_;
    const float cardHeight = 86.0f * mainScale_;
    const int columnCount = std::max(
        1,
        static_cast<int>((ImGui::GetContentRegionAvail().x + spacing) / (cardWidth + spacing)));

    int matchCount = 0;
    if (ImGui::BeginTable("RenderPassPalette", columnCount, ImGuiTableFlags_SizingStretchSame)) {
        for (const render::RenderGraphPassInfo& passInfo : render::listRenderGraphPassTypes()) {
            if (renderPassSearch_[0] != '\0' &&
                ImStristr(passInfo.type.c_str(), nullptr, renderPassSearch_, nullptr) == nullptr &&
                ImStristr(render::renderGraphPassKindName(passInfo.kind), nullptr, renderPassSearch_, nullptr) == nullptr &&
                ImStristr(passInfo.description.c_str(), nullptr, renderPassSearch_, nullptr) == nullptr) {
                continue;
            }
            ++matchCount;
            ImGui::TableNextColumn();
            ImGui::PushID(passInfo.type.c_str());

            const ImVec2 cardMin = ImGui::GetCursorScreenPos();
            const bool clicked = ImGui::InvisibleButton("RenderPassCard", ImVec2(cardWidth, cardHeight));
            const ImVec2 cardMax = ImGui::GetItemRectMax();
            const bool hovered = ImGui::IsItemHovered();

            ImDrawList* drawList = ImGui::GetWindowDrawList();
            const ImU32 accent = colorForPassType(passInfo.type);
            const ImU32 border = hovered ? IM_COL32(235, 235, 235, 255) : accent;
            drawList->PushClipRect(cardMin, cardMax, true);
            drawList->AddRectFilled(cardMin, cardMax, IM_COL32(25, 28, 34, 255), 3.0f * mainScale_);
            drawList->AddRect(cardMin, cardMax, border, 3.0f * mainScale_, 0, 1.5f * mainScale_);

            const ImVec2 iconMin(cardMin.x + 10.0f * mainScale_, cardMin.y + 8.0f * mainScale_);
            const ImVec2 iconMax(cardMax.x - 10.0f * mainScale_, cardMin.y + 42.0f * mainScale_);
            drawList->AddRectFilled(iconMin, iconMax, accent, 2.0f * mainScale_);
            drawList->AddRect(iconMin, iconMax, IM_COL32(8, 10, 14, 255), 2.0f * mainScale_);
            const char letter[2] = {passInfo.type.empty() ? '?' : passInfo.type.front(), '\0'};
            drawList->AddText(
                ImVec2(iconMin.x + 8.0f * mainScale_, iconMin.y + 5.0f * mainScale_),
                IM_COL32(230, 255, 200, 255),
                letter);
            drawList->AddText(
                ImVec2(cardMin.x + 2.0f * mainScale_, cardMin.y + 49.0f * mainScale_),
                IM_COL32(235, 238, 242, 255),
                passInfo.type.c_str());
            drawList->AddText(
                ImVec2(cardMin.x + 2.0f * mainScale_, cardMin.y + 66.0f * mainScale_),
                IM_COL32(155, 164, 178, 255),
                render::renderGraphPassKindName(passInfo.kind));
            drawList->PopClipRect();

            if (clicked) {
                addRenderGraphNode(passInfo.type, ImVec2(-1.0f, -1.0f));
            }

            if (ImGui::BeginDragDropSource(ImGuiDragDropFlags_SourceAllowNullID)) {
                ImGui::SetDragDropPayload(
                    kRenderPassDragPayload,
                    passInfo.type.c_str(),
                    passInfo.type.size() + 1);
                ImGui::TextUnformatted(passInfo.type.c_str());
                ImGui::EndDragDropSource();
            }

            if (hovered) {
                if (passInfo.description.empty()) {
                    ImGui::SetTooltip("%s", render::renderGraphPassKindName(passInfo.kind));
                } else {
                    ImGui::SetTooltip(
                        "%s\n%s",
                        render::renderGraphPassKindName(passInfo.kind),
                        passInfo.description.c_str());
                }
            }

            ImGui::PopID();
        }
        ImGui::EndTable();
    }
    if (matchCount == 0) {
        ImGui::TextDisabled("No matching render passes.");
    }
    ImGui::EndChild();
}

void EditorApplication::drawRenderGraphRenderUiPanel()
{
    const render::RenderGraphEdge* edge = selectedGraphLinkId_ >= 0
        ? renderGraph_.findEdge(static_cast<uint32_t>(selectedGraphLinkId_))
        : nullptr;
    if (edge != nullptr) {
        ImGui::TextUnformatted("Selected Edge");
        ImGui::Separator();
        ImGui::Text(
            "%s -> %s",
            render::makeRenderGraphFieldName(edge->srcPass, edge->srcField).c_str(),
            render::makeRenderGraphFieldName(edge->dstPass, edge->dstField).c_str());
        if (ImGui::Button("Delete Edge")) {
            renderGraph_.removeEdge(edge->id);
            selectedGraphLinkId_ = -1;
            viewportPreviewValid_ = false;
        }
        return;
    }

    ImGui::TextUnformatted("Render Graph Selection");
    ImGui::Separator();

    render::RenderGraphNode* node = selectedGraphNodeId_ >= 0
        ? renderGraph_.findNode(static_cast<uint32_t>(selectedGraphNodeId_))
        : nullptr;
    if (node == nullptr) {
        ImGui::Text("Graph: %s", renderGraph_.name().c_str());
        ImGui::Text("Graph Output: %s", renderGraph_.firstOutputName().c_str());
        ImGui::Text("Preview Output: %s", activePreviewOutput_.c_str());
        ImGui::Text("Nodes: %zu", renderGraph_.nodes().size());
        ImGui::Text("Edges: %zu", renderGraph_.edges().size());
        return;
    }

    static int editingNodeId = -1;
    if (editingNodeId != static_cast<int>(node->id)) {
        copyToBuffer(node->name, graphNodeNameBuffer_, sizeof(graphNodeNameBuffer_));
        editingNodeId = static_cast<int>(node->id);
    }

    std::unique_ptr<render::RenderGraphPass> pass = render::createRenderGraphPass(node->type);
    if (pass != nullptr) {
        pass->setProperties(effectiveNodeProperties(*node));
        ImGui::TextWrapped(
            "Type: %s (%s)",
            node->type.c_str(),
            render::renderGraphPassKindName(pass->kind()));
    } else {
        ImGui::TextWrapped("Type: %s", node->type.c_str());
    }
    ImGui::TextUnformatted("Name");
    ImGui::SetNextItemWidth(-std::numeric_limits<float>::min());
    ImGui::InputText("##NodeName", graphNodeNameBuffer_, sizeof(graphNodeNameBuffer_));
    if (ImGui::IsItemDeactivatedAfterEdit() && std::strlen(graphNodeNameBuffer_) > 0) {
        if (!renderGraph_.renameNode(node->id, graphNodeNameBuffer_)) {
            renderGraphStatus_ = "Node rename failed";
        } else {
            copyToBuffer(renderGraph_.firstOutputName(), graphOutputBuffer_, sizeof(graphOutputBuffer_));
            viewportPreviewValid_ = false;
        }
    }

    const bool hasStaticScenePath =
        node->type == "VisibilityBufferPass" ||
        node->type == "GPUDrivenStreamAssetPass" ||
        node->type == "SceneRayQueryVisualizationPass" ||
        node->type == "SceneMaterialVisualizationPass" ||
        node->type == "ScenePathTracePass" ||
        node->type == "VisibilityBufferDeferredPass" ||
        node->type == "SceneRealtimeLightingPass";
    if (hasStaticScenePath) {
        static int editingScenePathNodeId = -1;
        static char scenePathBuffer[260] = {};
        render::RenderGraphProperties properties = node->properties.is_object()
            ? node->properties
            : render::RenderGraphProperties::object();
        render::RenderGraphProperties defaults = defaultPropertiesForPass(node->type);
        if (!properties.contains("path") || !properties["path"].is_string()) {
            properties["path"] = defaults.contains("path") && defaults["path"].is_string()
                ? defaults["path"]
                : "";
        }
        if (editingScenePathNodeId != static_cast<int>(node->id)) {
            copyToBuffer(properties["path"].get<std::string>(), scenePathBuffer, sizeof(scenePathBuffer));
            editingScenePathNodeId = static_cast<int>(node->id);
        }

        ImGui::TextUnformatted("Scene Path");
        ImGui::SetNextItemWidth(-std::numeric_limits<float>::min());
        ImGui::InputText("##ScenePath", scenePathBuffer, sizeof(scenePathBuffer));
        if (ImGui::IsItemDeactivatedAfterEdit()) {
            properties["path"] = scenePathBuffer;
            renderGraph_.setNodeProperties(node->id, std::move(properties));
            historyResources_.invalidateAll();
            viewportPreviewValid_ = false;
            renderGraphStatus_ = "Updated static scene path";
        }
    }

    bool drewRuntimeSettings = false;
    if (pass != nullptr) {
        const std::vector<render::RenderGraphRuntimeSetting> settings = pass->runtimeSettings();
        if (!settings.empty()) {
            ImGui::Separator();
            ImGui::TextUnformatted("Runtime Settings");
            drewRuntimeSettings = drawRuntimeSettingsForNode(*node, false, false);
        }
    }

    if (!drewRuntimeSettings && !node->properties.empty()) {
        const std::string propertiesText = node->properties.dump(2);
        ImGui::TextWrapped("%s", propertiesText.c_str());
    }
    if (pass != nullptr) {
        pass->setProperties(effectiveNodeProperties(*node));
        const render::RenderPassReflection reflection = pass->reflect(render::RenderGraphCompileContext{});
        ImGui::Separator();
        ImGui::TextUnformatted("Fields");
        for (const render::RenderGraphField& field : reflection.fields()) {
            const std::string fullName = render::makeRenderGraphFieldName(node->name, field.name);
            ImGui::PushID(fullName.c_str());
            if (field.presentationOutput) {
                ImGui::TextUnformatted("Present (automatic)");
                ImGui::SameLine();
            } else if (field.visibility == render::RenderGraphFieldVisibility::Output) {
                bool output = isMarkedRenderGraphOutput(renderGraph_, fullName);
                if (ImGui::Checkbox("Graph Output", &output)) {
                    if (output) {
                        markRenderGraphOutput(fullName);
                    } else {
                        renderGraph_.clearOutputs();
                        copyToBuffer("", graphOutputBuffer_, sizeof(graphOutputBuffer_));
                        viewportPreviewValid_ = false;
                        renderGraphStatus_ = "Graph output cleared";
                    }
                }
                ImGui::SameLine();
            }
            ImGui::Text(
                "%s %s %s",
                renderGraphFieldVisibilityName(field.visibility),
                field.name.c_str(),
                renderGraphFieldTag(field).c_str());
            setRenderGraphFieldTooltip(field);
            ImGui::PopID();
        }
    }

    ImGui::Separator();
    if (ImGui::Button("Delete Node")) {
        renderGraph_.removeNode(node->id);
        selectedGraphNodeId_ = -1;
        copyToBuffer(renderGraph_.firstOutputName(), graphOutputBuffer_, sizeof(graphOutputBuffer_));
        viewportPreviewValid_ = false;
    }
}

} // namespace metallic
