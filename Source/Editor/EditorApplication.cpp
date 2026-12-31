#include "Runtime/IO/DocumentFile.h"
#include "Runtime/IO/Utf8Path.h"
#include "Editor/EditorApplicationInternal.h"
#include "Runtime/Render/Debug/RenderControls.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanNative.h"
#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/ShaderWarmup.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Editor/NsightLaunchOptions.h"
#include "Editor/StreamSceneOpen.h"
#include "Runtime/Render/Profiling/TracyProfiler.h"
#include "Runtime/Render/Core/ImGuiDisplayShaders.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanStreamline.h"
#include "Runtime/Render/Profiling/NsightEvents.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Task/TaskSystem.h"
#include "imnodes.h"
#include "imgui_impl_sdl3.h"
#include "imgui_internal.h"
#include "ImGuizmo.h"
#include <SDL3/SDL.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <format>
#include <future>
#include <iostream>
#include <limits>
#include <system_error>
#include <unordered_map>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <Windows.h>
#include <cderr.h>
#include <commdlg.h>
#include "Editor/WindowsDisplayLuminance.h"
#endif

namespace metallic {

using namespace editor_app_detail;

namespace {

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

} // namespace

namespace editor_app_detail {

bool environmentFlagEnabled(const char* name, bool defaultValue)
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


float getMainDisplayScale()
{
    const SDL_DisplayID display = SDL_GetPrimaryDisplay();
    const float scale = display != 0 ? SDL_GetDisplayContentScale(display) : 1.0f;
    return std::max(scale, 1.0f);
}

std::filesystem::path resolveGraphAssetPath(const char* path)
{
    auto assetPath = io::pathFromUtf8(path == nullptr ? "" : path);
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
    auto assetPath = io::pathFromUtf8(path == nullptr ? "" : path);
    if (assetPath.empty()) {
        return {};
    }
    if (assetPath.is_relative()) {
        assetPath = std::filesystem::path(PROJECT_SOURCE_DIR) / assetPath;
    }
    return assetPath;
}

static std::string lowerPathComponent(const std::filesystem::path& path)
{
    std::string text = io::pathUtf8(path);
    std::transform(
        text.begin(),
        text.end(),
        text.begin(),
        [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    return text;
}

std::string lowerPathExtension(const std::filesystem::path& path)
{
    return lowerPathComponent(path.extension());
}

bool isSceneFilePath(const std::filesystem::path& path)
{
    const std::string extension = lowerPathExtension(path);
    return extension == ".gltf" || extension == ".glb" ||
        extension == ".usd" || extension == ".usda" ||
        extension == ".usdc" || extension == ".usdz" ||
        lowerPathComponent(path.filename()).ends_with(".metallic_scene.json");
}

bool isRenderGraphFilePath(const std::filesystem::path& path)
{
    return lowerPathComponent(path.filename()).ends_with(".metallic_graph.json");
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
    const std::string genericRelative = io::pathUtf8(relative);
    if (!relativeError &&
        !genericRelative.empty() &&
        genericRelative != "." &&
        genericRelative.rfind("../", 0) != 0 &&
        genericRelative.rfind("..\\", 0) != 0 &&
        genericRelative != "..") {
        return genericRelative;
    }
    return io::pathUtf8(path);
}

bool inputUtf8Text(const char* label, std::string& value, const char* hint, ImGuiInputTextFlags flags)
{
    // Grow in bytes so paths and preset fields cannot truncate a UTF-8 sequence.
    return ImGui::InputTextWithHint(label, hint, value.data(), value.capacity() + 1,
        flags | ImGuiInputTextFlags_CallbackResize, [](ImGuiInputTextCallbackData* data) {
            auto& text = *static_cast<std::string*>(data->UserData);
            text.resize(static_cast<size_t>(data->BufTextLen));
            data->Buf = text.data();
            return 0;
        }, &value);
}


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


void copyToBuffer(const std::string& value, char* buffer, size_t bufferSize)
{
    if (buffer == nullptr || bufferSize == 0) {
        return;
    }
    std::memset(buffer, 0, bufferSize);
    const size_t copySize = std::min(value.size(), bufferSize - 1);
    std::memcpy(buffer, value.data(), copySize);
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


} // namespace editor_app_detail

bool EditorApplication::renderSmokeSequence()
{
    smokeGpuStatsHistory_.clear();
    uint32_t smokeFrameCount = 1;
    if (const char* count = std::getenv("METALLIC_SMOKE_TEST_FRAMES")) {
        smokeFrameCount = static_cast<uint32_t>(std::clamp(std::strtoul(count, nullptr, 10), 1ul, 256ul));
    } else if (!smokeCleanSnapshotPath_.empty()) {
        smokeFrameCount = 16u;
    }
    spdlog::info("[Smoke] Starting editor frame sequence");
    for (uint32_t index = 0; index < smokeFrameCount; ++index) {
        if (characterCaptureSession_) { viewportView_.setCaptureJitterSample(index); }
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_OUTPUT_PROFILES") && index % 4 == 0) {
            constexpr render::DisplayOutputMode profiles[] = {render::DisplayOutputMode::HDR_scRGB,
                render::DisplayOutputMode::HDR10_PQ, render::DisplayOutputMode::SDR_sRGB};
            requestedOutput_ = profiles[(index / 4) % 3];
            swapchainOutOfDate_ = true;
        }
        METALLIC_TRACY_CPU_SCOPE("Editor Frame");
        auto profileFrame = profiler_.beginFrame();
        if (!waitForFrameSlotBeforeInput()) {
            return false;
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
                return false;
            }
        }
    }
    if (const char* capture = std::getenv("METALLIC_SMOKE_TEST_CAPTURE"); capture && *capture) {
        if (!viewportPreviewValid_ || !exportSmokeMainViewport(capture)) {
            spdlog::error("Smoke test could not capture the viewport to {}", capture);
            return false;
        }
    }
    if (!smokeCleanSnapshotPath_.empty()) {
        std::string snapErr;
        if (!viewportPreviewValid_ ||
            !captureCleanViewportSnapshot(smokeCleanSnapshotPath_, SnapshotTarget::Explicit, snapErr)) {
            spdlog::error("Smoke clean HD snapshot failed ({}): {}", io::pathUtf8(smokeCleanSnapshotPath_), snapErr);
            return false;
        }
        spdlog::info("[Smoke] Captured clean HD viewport PNG to '{}' ({}x{})",
            io::pathUtf8(smokeCleanSnapshotPath_), lastCleanSnapshotWidth_, lastCleanSnapshotHeight_);
    }
    // Drain the previous shot even if it did not request a stats file. Otherwise
    // its last in-flight queries would be attributed to the next request.
    if (characterCaptureSession_ || !smokeGpuStatsJsonPath_.empty()) {
        if (graphExecutor_ != nullptr && device_ != nullptr) {
            if (auto idle = device_->waitIdle(); !idle) {
                spdlog::error("[Smoke] GPU wait failed: {}", render::resultToString(idle));
                return false;
            }
            auto tail = graphExecutor_->collectCompletedGpuExecutionStats();
            if (!tail) {
                spdlog::error("[Smoke] Failed to collect final GPU timestamps");
                return false;
            }
            for (auto& stats : *tail) { smokeGpuStatsHistory_.push_back(std::move(stats)); }
        }
    }
    if (!smokeGpuStatsJsonPath_.empty()) {
        nlohmann::json out = nlohmann::json::object();
        out["frameCount"] = smokeGpuStatsHistory_.size();
        nlohmann::json frames = nlohmann::json::array();
        for (const auto& st : smokeGpuStatsHistory_) {
            nlohmann::json fj = nlohmann::json::object();
            fj["executionId"] = st.executionId;
            fj["gpuMilliseconds"] = st.gpuMilliseconds;
            fj["cpuMilliseconds"] = st.cpuMilliseconds;
            fj["gpuTimingAvailable"] = st.gpuTimingAvailable;
            nlohmann::json nodes = nlohmann::json::array();
            for (const auto& n : st.nodes) {
                nlohmann::json nj = nlohmann::json::object();
                nj["name"] = n.name;
                nj["type"] = n.type;
                nj["gpuMilliseconds"] = n.gpuMilliseconds;
                nj["cpuMilliseconds"] = n.cpuMilliseconds;
                nj["gpuTimingAvailable"] = n.gpuTimingAvailable;
                nlohmann::json secs = nlohmann::json::array();
                for (const auto& sc : n.sections) {
                    if (!sc.cpuOnly && sc.gpuTimingAvailable) {
                        secs.push_back({{"name", sc.name}, {"gpuMilliseconds", sc.gpuMilliseconds}});
                    }
                }
                if (!secs.empty()) {
                    nj["sections"] = std::move(secs);
                }
                nodes.push_back(std::move(nj));
            }
            fj["nodes"] = std::move(nodes);
            frames.push_back(std::move(fj));
        }
        out["frames"] = std::move(frames);
        std::string error;
        try {
            if (io::writeDocument(smokeGpuStatsJsonPath_, out.dump(2), error) != io::DocumentWrite::Saved) {
                spdlog::error("[Smoke] Failed to save GPU stats: {}", error);
                return false;
            }
        } catch (const nlohmann::json::exception& e) {
            spdlog::error("[Smoke] Failed to serialize GPU stats: {}", e.what());
            return false;
        }
        spdlog::info("[Smoke] Exported {} GPU stat frames to '{}'",
            smokeGpuStatsHistory_.size(), io::pathUtf8(smokeGpuStatsJsonPath_));
    }
    return true;
}

bool EditorApplication::runCharacterCaptureSession()
{
    // One local stdin writer owns the capture boundary. No network listener,
    // directory scan or rendering while the producer is idle.
    uint64_t sequence = 0;
    bool passed = true;
    spdlog::info("[LookDevSession] Ready for requests on stdin");
    std::string line;
    while (std::getline(std::cin, line)) {
        ++sequence;
        const auto request = nlohmann::json::parse(line, nullptr, false);
        const auto respond = [sequence](bool success, const std::string& error) {
            const nlohmann::json reply{{"shot", sequence}, {"ok", success}, {"error", error}};
            std::cout << "METALLIC_LOOKDEV " << reply.dump() << std::endl;
        };
        const auto pathField = [&](const char* key) {
            return request.contains(key) && request.at(key).is_string() &&
                !request.at(key).get_ref<const std::string&>().empty() &&
                !request.at(key).get_ref<const std::string&>().contains('\0');
        };
        if (!request.is_object() || !pathField("snapshot") ||
            (request.contains("gpuStats") && !pathField("gpuStats")) ||
            (request.contains("preset") && !pathField("preset")) ||
            (request.contains("reload") && !request.at("reload").is_boolean())) {
            respond(false, "Expected snapshot, optional preset and gpuStats paths, and optional reload boolean");
            passed = false;
            continue;
        }
        smokeCleanSnapshotPath_ = io::pathFromUtf8(request.at("snapshot").get_ref<const std::string&>());
        smokeGpuStatsJsonPath_ = io::pathFromUtf8(request.value("gpuStats", std::string{}));
        if (smokeCleanSnapshotPath_.extension() != ".png" ||
            (!smokeGpuStatsJsonPath_.empty() && !io::pathUtf8(smokeGpuStatsJsonPath_).ends_with(".stats.json"))) {
            respond(false, "Expected a .png snapshot and optional .stats.json report");
            passed = false;
            continue;
        }

        spdlog::info("[LookDevSession] Begin shot {} '{}'", sequence, io::pathUtf8(smokeCleanSnapshotPath_));
        auto changes = characterWatch_->poll(true);
        auto preset = characterWatch_->preset();
        if (request.contains("preset")) {
            preset = io::pathFromUtf8(request.at("preset").get_ref<const std::string&>());
            changes.preset = true;
        }
        changes.assets |= request.value("reload", false);
        std::string error;
        if (changes && !refreshCharacterAssets(preset, changes, error)) {
            respond(false, error);
            passed = false;
            continue;
        }

        // Independent photos must never inherit the previous camera's history.
        viewportView_.cameraCut();
        historyResources_.invalidateAll();
        viewportPreviewValid_ = false;
        viewportPreviewNeedsRender_ = true;
        if (!renderSmokeSequence()) {
            respond(false, "Rendering or readback failed");
            return false;
        }
        respond(true, {});
    }
    return passed && std::cin.eof();
}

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
            spdlog::error("GPUDrivenSample supports only MiniZorah, ZorahFull and Forest without scene path overrides");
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

    // Environment-only instrumentation (including shader traces) remains read-only.
    auto mailbox = enableDebugControl && !smokeTest ? std::make_shared<debug::DebugFrameControl>() : nullptr;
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
            const auto started = debugRuntime_->start(mailbox);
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

    // This panel's smoke uses ImGui and the actual runtime's query path, not a GPU or scene.
    if (smokeTest && environmentFlagEnabled("METALLIC_SMOKE_TEST_DEBUG_CONTROL_PANEL")) {
        const bool passed = runDebugControlPanelSmokeTest(enableDebugControl);
        debugRuntime_.reset();
        return passed ? 0 : 1;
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
        if (environmentFlagEnabled("METALLIC_SMOKE_TEST_DOCUMENTS")) {
            const bool passed = runDocumentSmokeTest();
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
        if (characterCaptureSession_) {
            const bool passed = runCharacterCaptureSession();
            shutdown();
            return passed ? 0 : 1;
        }
        if (const char* statsJson = std::getenv("METALLIC_SMOKE_GPU_STATS_JSON"); statsJson && *statsJson) {
            smokeGpuStatsJsonPath_ = statsJson;
        }
        if (!renderSmokeSequence()) {
            shutdown();
            return 1;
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
    render::control::RenderControls controls(renderGraph_, viewportView_);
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
            if (mailbox) {
                controls.nextFrame = submittedFrameIndex_;
                mailbox->service([&](const auto& op, const auto& args) { return controls.command(op, args); });
            }
            debugRuntime_->core().setEngineState({{"state", controls.waiting() ? "Paused" :
                    (SDL_GetWindowFlags(window_) & SDL_WINDOW_MINIMIZED) ? "Minimized" : "Running"},
                {"editorSubmittedFrame", submittedFrameIndex_}, {"historyFrame", historyFrameIndex_},
                {"resourceInspector", resourceInspector_.diagnostics()}});
            if (controls.waiting()) { SDL_Delay(10); continue; }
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
            if (mailbox && submittedFrameIndex_ != controls.nextFrame) { controls.rendered(); }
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
                        sceneStatus_ = "Loading scene: " + io::pathUtf8(scenePath);
                        spdlog::info(
                            "[Startup] Scheduled overlapped editor scene load generation={} path='{}'",
                            sceneLoadGeneration_,
                            io::pathUtf8(scenePath));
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

    // SDL_WINDOW_VULKAN enumerates instance extensions during window creation.
    // Finish Streamline's Vulkan device probes before SDL enters the driver.
    if (streamlinePreInit.valid()) { streamlinePreInit.wait(); }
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
    const bool hiddenSmokeTest = gizmoSmokeInput_ || characterCaptureSession_ ||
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
                    graphFilePath_ = localStartupGraph;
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
    const bool requireAftermath = smokeTest_ && environmentFlagEnabled("METALLIC_SMOKE_TEST_AFTERMATH");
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
                .enableAftermath = !smokeTest_ || requireAftermath || environmentFlagEnabled("METALLIC_SMOKE_TEST_MINIZORAH_SWITCH"),
                .backendExtensions = metallic::render::vulkan::VulkanDeviceExtensions{
                    .shaderPrintf = shaderTrace_ ? &shaderTrace_->capture() : nullptr,
                },
            }).transform([&](auto rhiValue) { device_ = std::move(rhiValue); });
    }
    if (!result || device_ == nullptr) {
        spdlog::error("createDevice failed with Result {}", render::resultToString(result));
        return false;
    }
    if (requireAftermath && !render::vulkan::deviceCapabilities(*device_).aftermath) {
        spdlog::error("[Smoke] Requested Nsight Aftermath diagnostics are unavailable");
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

    // Hidden unthrottled full-roam benchmarks skip swapchain presentation to avoid
    // Windows WDDM 60 Hz DWM pacing; put Reflex into Off (unless explicitly overridden)
    // so slReflexSleep does not wait on a skipped Present.
    const char* noVsyncEnv = std::getenv("METALLIC_FULL_ROAM_NO_VSYNC");
    const bool hiddenNoVsyncBench =
        (std::getenv("METALLIC_FULL_ROAM_OUTPUT") != nullptr ||
            std::getenv("METALLIC_CPU_JOB_BENCH_OUTPUT") != nullptr) &&
        !nsightGraphicsCaptureRequested_ &&
        environmentFlagEnabled("METALLIC_FULL_ROAM_HIDDEN") &&
        noVsyncEnv != nullptr &&
        std::string_view(noVsyncEnv) == "1";
    if (hiddenNoVsyncBench && std::getenv("METALLIC_REFLEX_MODE") == nullptr) {
        (void)render::vulkan::setStreamlineReflexOptions(
            {render::vulkan::StreamlineReflexMode::Off, 0});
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
#if defined(_WIN32)
    const auto capabilities = windowsDisplayLuminance(window_);
    if (!capabilities) {
        spdlog::warn("[DisplayOutput] Could not query the current monitor ({}); requesting SDR",
            render::resultToString(capabilities));
    }
    displayLuminance_ = capabilities.value_or(render::DisplayLuminanceCapabilities{});
#else
    const SDL_PropertiesID windowProperties = SDL_GetWindowProperties(window_);
    displayLuminance_ = render::displayLuminanceFromScRGB(
        SDL_GetBooleanProperty(windowProperties, SDL_PROP_WINDOW_HDR_ENABLED_BOOLEAN, false),
        SDL_GetFloatProperty(windowProperties, SDL_PROP_WINDOW_SDR_WHITE_LEVEL_FLOAT, 0.0f),
        SDL_GetFloatProperty(windowProperties, SDL_PROP_WINDOW_HDR_HEADROOM_FLOAT, 1.0f));
#endif
    if (followSystemPaperWhite_) {
        displayOutput_ = render::withSystemPaperWhite(displayOutput_, displayLuminance_);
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
            .outputMode = displayLuminance_.hdrEnabled ? requestedOutput_ : render::DisplayOutputMode::SDR_sRGB,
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
        displayComposition_ = {};
        result = device_->createTexture({.type = render::TextureType::Texture2D,
            .usage = render::TextureUsageBits::ColorAttachment | render::TextureUsageBits::Sampled,
            .format = render::Format::RGBA16Sfloat, .width = swapchainWidth_, .height = swapchainHeight_})
            .transform([&](auto value) { displayComposition_.texture = std::move(value); });
        if (!result) { return false; }
        result = device_->createTextureView(*displayComposition_.texture, {})
            .transform([&](auto value) { displayComposition_.view = std::move(value); });
        if (!result) { return false; }
    }
    if (displayOutput_ != previousOutput) { renderGraph_.markDirty(); }

    if (imguiRendererInitialized_ && !imguiBackend_.configure(*swapchain_, displayOutput_.paperWhiteNits)) {
        return false;
    }
    logDisplayOutput();
    return true;
}

void EditorApplication::logDisplayOutput() const
{
    const auto nits = [](std::optional<float> value) {
        return value ? std::format("{:.1f}", *value) : "unavailable";
    };
    spdlog::info("[DisplayOutput] requested={} active={} vkFormat={} vkColorSpace={} windowHDR={} "
        "paperWhiteNits={:.1f} masteringPeakNits={:.1f} systemSdrWhiteNits={} reportedPeakNits={}",
        render::displayOutputName(requestedOutput_), render::displayOutputName(displayOutput_.mode),
        static_cast<int>(render::vulkan::nativeSwapchainFormat(*swapchain_)),
        static_cast<int>(render::vulkan::nativeSwapchainColorSpace(*swapchain_)), displayLuminance_.hdrEnabled,
        displayOutput_.paperWhiteNits, displayOutput_.peakNits,
        nits(displayLuminance_.sdrWhiteNits), nits(displayLuminance_.reportedPeakNits));
}

void EditorApplication::destroySwapchainResources()
{
    displayComposition_ = {};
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

    if (characterControlGamepad_ != nullptr) {
        SDL_CloseGamepad(characterControlGamepad_);
        characterControlGamepad_ = nullptr;
    }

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

        // File drops and OS close events bypass ImGui's modal input routing.
        // Keep the current choice and its target stable until the user resolves it.
        if (documentPromptOpen()) { continue; }
        if (event.type == SDL_EVENT_QUIT) {
            requestPendingSceneAction(PendingSceneAction::Exit);
        }

        if (event.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED &&
            event.window.windowID == SDL_GetWindowID(window_)) {
            requestPendingSceneAction(PendingSceneAction::Exit);
        }

        if (event.type == SDL_EVENT_DROP_FILE && event.drop.data != nullptr) {
            // SDL3 owns the event data. Decode and copy it before the next poll.
            const auto droppedPath = io::pathFromUtf8(event.drop.data);
            if (isSceneFilePath(droppedPath)) {
                loadDroppedScene(droppedPath);
            } else if (isRenderGraphFilePath(droppedPath)) {
                loadDroppedRenderGraph(droppedPath);
            } else if (isEnvironmentFilePath(droppedPath)) {
                setEnvironmentPath(droppedPath);
            } else {
                sceneStatus_ = "Ignored dropped file: " + io::pathUtf8(droppedPath);
            }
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
    // Hidden windows cannot Direct-Flip under Windows WDDM, so acquireNextImage +
    // swapchain_->present stalls at 60 Hz DWM even with NoVSync. Skip swapchain
    // presentation during hidden unthrottled benchmarks while keeping RenderGraph
    // execution, GPU timestamps, Quality/ readbacks, and frame-slot timeline sync intact.
    const char* noVsyncEnv = std::getenv("METALLIC_FULL_ROAM_NO_VSYNC");
    const bool skipHiddenNoVsyncPresent = fullRoamActive_ &&
        !nsightGraphicsCaptureRequested_ &&
        environmentFlagEnabled("METALLIC_FULL_ROAM_HIDDEN") &&
        noVsyncEnv != nullptr &&
        std::string_view(noVsyncEnv) == "1";
    const bool renderMainViewport = !skipHiddenNoVsyncPresent &&
        framebufferWidth > 0 && framebufferHeight > 0 &&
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
                    if (!smokeGpuStatsJsonPath_.empty()) {
                        smokeGpuStatsHistory_.push_back(stats);
                    }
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
        // The Vulkan backend waits for its queue when a new glyph updates the
        // atlas. Include printable ASCII in the initial upload, before the
        // inspector or a color picker first displays a new label or value.
        if (ImGui::GetFrameCount() == 1) {
            auto* font = ImGui::GetFontBaked();
            for (ImWchar c = 0x20; c <= 0x7e; ++c) { (void)font->FindGlyph(c); }
        }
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
        if (!smokeTest_) { updateDrafts(); }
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

bool EditorApplication::canStepDocument(Document document, bool redo) const
{
    const auto available = [redo](const auto& history) {
        return redo ? history.canRedo() : history.canUndo();
    };
    switch (document) {
    case Document::Scene: return redo ? transformCommandCursor_ < transformCommands_.size() : transformCommandCursor_ > 0;
    case Document::MaterialGraph: return available(materialGraphEditor_.graphHistory_);
    case Document::MaterialSource: return available(materialGraphEditor_.sourceHistory_);
    case Document::RenderGraph: return available(renderHistory_);
    }
    return false;
}

void EditorApplication::stepDocument(Document document, bool redo)
{
    switch (document) {
    case Document::Scene:
        if (redo) { redoTransform(); }
        else { undoTransform(); }
        break;
    case Document::MaterialGraph:
    case Document::MaterialSource:
        materialGraphEditor_.step(document == Document::MaterialSource, redo);
        break;
    case Document::RenderGraph:
        if (renderHistory_.step(redo)) { restoreRenderGraph(); }
        break;
    }
}

void EditorApplication::routeDocumentShortcuts()
{
    if (documentPromptOpen()) { return; }
    const auto& g = *ImGui::GetCurrentContext();
    if (renderGraphInput_ && renderGraphInput_->item != g.ActiveId) { finishRenderGraphInput(); }
    const auto inWindow = [&](const char* name) {
        auto* window = ImGui::FindWindowByName(name);
        return window && ImGui::IsWindowChildOf(g.NavWindow, window, true, false);
    };
    // A menu temporarily owns keyboard focus. Remember the invoking document
    // across that transition, including children in detached platform windows.
    if (g.NavWindow && g.NavWindow != ImGui::GetCurrentWindow() &&
        !(g.NavWindow->Flags & (ImGuiWindowFlags_Popup | ImGuiWindowFlags_Tooltip))) {
        if (materialGraphEditor_.open && inWindow("Material Graph")) {
            focusedDocument_ = materialGraphEditor_.textMode_ ? Document::MaterialSource : Document::MaterialGraph;
        } else if (renderGraphEditorOpen_ && inWindow("Render Graph Editor")) {
            focusedDocument_ = Document::RenderGraph;
        } else {
            focusedDocument_ = Document::Scene;
        }
    }
    const bool sdk = focusedDocument_ == Document::MaterialSource && g.ActiveId &&
        g.ActiveId == materialGraphEditor_.sourceInputId_;
    const bool saveGraphField = renderGraphInput_ && focusedDocument_ == Document::RenderGraph &&
        (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_S) ||
            ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_S));
    if (ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopup) ||
        (!sdk && !saveGraphField && (ImGui::GetInputTextState(g.ActiveId) || g.IO.WantTextInput)) ||
        gizmoWasUsing_ || inspectorTransformEditing_ || inspectorPropertyEditing_ || ImGuizmo::IsUsingAny()) { return; }

    if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_S)) {
        requestPendingSceneAction(PendingSceneAction::SaveAll);
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_S)) {
        saveDocument(focusedDocument_);
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Z)) {
        stepDocument(focusedDocument_, false);
    } else if (ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_Y) ||
        ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_Z)) {
        stepDocument(focusedDocument_, true);
    } else if (!sdk && ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiMod_Shift | ImGuiKey_O)) {
        chooseEnvironmentFile();
    } else if (!sdk && ImGui::IsKeyChordPressed(ImGuiMod_Ctrl | ImGuiKey_O)) {
        chooseSceneFile();
    }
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

    routeDocumentShortcuts();

    if (!documentPromptOpen()) {
        pollSceneLoad();
        if (characterWatch_ && !smokeTest_) { pollCharacterAssets(); }
    }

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
            ImGui::Separator();
            const auto dirty = dirtyDocuments();
            for (auto document : editor::kDocuments) {
                if (document == Document::MaterialGraph || document == Document::MaterialSource) {
                    if (!materialGraphEditor_.open && !(dirty & editor::bit(document))) { continue; }
                }
                const auto label = std::string("Save ") + editor::documentName(document) +
                    (dirty & editor::bit(document) ? " *" : "");
                if (ImGui::MenuItem(label.c_str(), focusedDocument_ == document ? "Ctrl+S" : nullptr,
                        false, document != Document::Scene || scene_.valid())) { saveDocument(document); }
            }
            if (ImGui::MenuItem("Save All", "Ctrl+Shift+S", false, dirty != 0)) {
                requestPendingSceneAction(PendingSceneAction::SaveAll);
            }
            if (ImGui::MenuItem("Recover Drafts...")) {
                refreshRecoveryList();
                recoveryDialog_ = true;
            }
            if (ImGui::MenuItem("Save Render Graph As...")) {
                saveRenderGraph(true);
            }
            ImGui::Separator();
            if (ImGui::MenuItem("Open Scene...", "Ctrl+O")) {
                chooseSceneFile();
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
                    if (ImGui::MenuItem(io::pathUtf8(recentPath).c_str())) {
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
            ImGui::Text("Requested: %s", render::displayOutputName(requestedOutput_));
            ImGui::Text("Active: %s", render::displayOutputName(displayOutput_.mode));
            if (swapchain_) {
                ImGui::Text("Vulkan surface: format %d / color space %d",
                    static_cast<int>(render::vulkan::nativeSwapchainFormat(*swapchain_)),
                    static_cast<int>(render::vulkan::nativeSwapchainColorSpace(*swapchain_)));
            }
            if (requestedOutput_ != displayOutput_.mode) {
                if (!displayLuminance_.hdrEnabled) {
                    ImGui::TextDisabled("SDR fallback: HDR is disabled for this window in Windows");
                } else {
                    ImGui::TextDisabled("SDR fallback: requested Vulkan surface pair is unavailable");
                }
            }
            ImGui::TextDisabled("SDR reference white: 100 nits (calibrate the display)");
            if (displayLuminance_.sdrWhiteNits) {
                ImGui::Text("System SDR white: %.1f nits", *displayLuminance_.sdrWhiteNits);
            } else {
                ImGui::TextDisabled("System SDR white: unavailable");
            }
            if (displayLuminance_.reportedPeakNits) {
                ImGui::Text("OS-reported HDR peak: %.1f nits", *displayLuminance_.reportedPeakNits);
            } else {
                ImGui::TextDisabled("HDR peak unavailable; use a manual target and the calibration pattern");
            }
            if (ImGui::Checkbox("Follow system SDR white", &followSystemPaperWhite_)) { swapchainOutOfDate_ = true; }
            ImGui::BeginDisabled(followSystemPaperWhite_);
            if (ImGui::SliderFloat("Paper white (nits)", &displayOutput_.paperWhiteNits, render::kScRGBReferenceWhiteNits, 500.0f)) {
                displayOutput_.peakNits = std::max(displayOutput_.peakNits, displayOutput_.paperWhiteNits);
                swapchainOutOfDate_ = true;
                renderGraph_.markDirty();
            }
            ImGui::EndDisabled();
            bool displayChanged = ImGui::SliderFloat("Mastering peak (nits)", &displayOutput_.peakNits,
                displayOutput_.paperWhiteNits, render::kMaximumDisplayNits, "%.0f", ImGuiSliderFlags_Logarithmic);
            bool logPeakChange = ImGui::IsItemDeactivatedAfterEdit();
            if (const auto peak = render::usableReportedDisplayPeak(displayOutput_, displayLuminance_)) {
                if (ImGui::Button("Use OS-reported peak") && *peak != displayOutput_.peakNits) {
                    displayOutput_.peakNits = *peak;
                    displayChanged = true;
                    logPeakChange = true;
                }
            }
            const bool paperWhiteExceedsPeak = displayLuminance_.exceedsReportedPeak(displayOutput_.paperWhiteNits);
            if (paperWhiteExceedsPeak || displayLuminance_.exceedsReportedPeak(displayOutput_.peakNits)) {
                ImGui::TextColored(ImVec4(1.0f, 0.7f, 0.25f, 1.0f), "%s exceeds the OS-reported peak",
                    paperWhiteExceedsPeak ? "HDR paper white" : "HDR mastering target");
            }
            displayChanged |= ImGui::SliderFloat("Display exposure (EV)", &displayOutput_.exposureEV, -10.0f, 10.0f);
            displayChanged |= ImGui::Checkbox("Calibration pattern", &displayOutput_.calibrationPattern);
            if (displayChanged) {
                renderGraph_.markDirty();
                if (displayOutput_.mode == render::DisplayOutputMode::HDR10_PQ) { swapchainOutOfDate_ = true; }
            }
            if (logPeakChange && swapchain_ && !swapchainOutOfDate_ && displayOutput_.mode != render::DisplayOutputMode::HDR10_PQ) {
                logDisplayOutput();
            }
            ImGui::TextDisabled("Pattern: 80 / 203 / 400 / 1000 nits, then gray / RGB ramps");
            ImGui::TextDisabled("Detached windows: SDR only; HDR highlights above paper white are clipped");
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
            if (ImGui::MenuItem("Material Graph", nullptr, materialGraphEditor_.open)) {
                if (materialGraphEditor_.open) { requestPendingSceneAction(PendingSceneAction::CloseMaterial); }
                else { materialGraphEditor_.open = true; }
            }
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
            ImGui::MenuItem("Character Rig", nullptr, &characterRigOpen_);
            ImGui::MenuItem("Inspector", nullptr, &inspectorOpen_);
            ImGui::MenuItem("Statistics", nullptr, &statisticsOpen_);
            ImGui::MenuItem("Viewport");
            ImGui::MenuItem("Assets");
            ImGui::MenuItem("Console");
            ImGui::MenuItem("Profiler", nullptr, &profilerOpen_);
            ImGui::MenuItem("NVML Monitor", nullptr, &nvmlMonitorOpen_);
            ImGui::MenuItem("Streamline Debug", nullptr, &streamlineDebugOpen_);
            ImGui::MenuItem("Debug Control", nullptr, &debugControlOpen_);
            ImGui::EndMenu();
        }

        if (ImGui::BeginMenu("Edit")) {
            const auto name = focusedDocument_ == Document::Scene ? "Scene Edit" : editor::documentName(focusedDocument_);
            if (ImGui::MenuItem((std::string("Undo ") + name).c_str(), "Ctrl+Z", false,
                    canStepDocument(focusedDocument_, false))) { stepDocument(focusedDocument_, false); }
            if (ImGui::MenuItem((std::string("Redo ") + name).c_str(), "Ctrl+Y", false,
                    canStepDocument(focusedDocument_, true))) { stepDocument(focusedDocument_, true); }
            if (focusedDocument_ != Document::Scene) {
                ImGui::Separator();
                if (ImGui::MenuItem("Undo Scene Edit", nullptr, false, canStepDocument(Document::Scene, false))) {
                    undoTransform();
                }
                if (ImGui::MenuItem("Redo Scene Edit", nullptr, false, canStepDocument(Document::Scene, true))) {
                    redoTransform();
                }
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
        if (!recoveries_.empty() && ImGui::Button("Recover drafts...")) {
            refreshRecoveryList();
            recoveryDialog_ = true;
        }
        if (!draftError_.empty()) {
            ImGui::TextColored({1, .65f, .25f, 1}, "Draft error");
            ImGui::SetItemTooltip("%s", draftError_.c_str());
        }

        ImGui::EndMenuBar();
    }

    if (graphSaveDialog_) { drawSaveRenderGraphModal(); }
    else if (materialSaveDialog_) { drawMaterialSaveModal(); }
    else if (recoveryDialog_) { drawRecoveryModal(); }
    else if (scene_.hasSaveConflict()) { drawUnsavedSceneModal(); }
    else if (resumePendingSave_) { savePendingDocuments(); }
    else if (pendingSceneAction_ != PendingSceneAction::None) { drawDocumentModal(); }

    ImGui::End();
}

void EditorApplication::drawPanels()
{
    drawMaterialGraphEditor();
    {
        auto profileScope = profiler_.editorScope("Streamline Debug Panel");
        drawStreamlineDebugPanel();
    }
    drawDebugControlPanel();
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
        auto profileScope = profiler_.editorScope("Character Rig Panel");
        drawCharacterRigPanel();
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
        auto* composition = pqOutput ? &displayComposition_ : nullptr;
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
        (void)render::vulkan::notifyStreamlineOffscreenFrame();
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

    if (!pendingCleanSnapshotPath_.empty() && viewportPreviewValid_) {
        auto targetPath = std::move(pendingCleanSnapshotPath_);
        pendingCleanSnapshotPath_.clear();
        std::string snapshotError;
        if (captureCleanViewportSnapshot(targetPath, SnapshotTarget::Automatic, snapshotError)) {
            lastCleanSnapshotPath_ = targetPath;
            lastCleanSnapshotStatus_ = "Saved " + io::pathUtf8(targetPath.filename()) +
                " (" + std::to_string(lastCleanSnapshotWidth_) + "x" + std::to_string(lastCleanSnapshotHeight_) + ")";
            sceneStatus_ = "Clean HD snapshot saved: " + io::pathUtf8(targetPath);
            spdlog::info("[Snapshot] Saved clean HD viewport PNG '{}' ({}x{})",
                io::pathUtf8(targetPath), lastCleanSnapshotWidth_, lastCleanSnapshotHeight_);
        } else {
            lastCleanSnapshotStatus_ = "Snapshot failed: " + snapshotError;
            sceneStatus_ = lastCleanSnapshotStatus_;
            spdlog::error("[Snapshot] Failed to save '{}': {}", io::pathUtf8(targetPath), snapshotError);
        }
    }

    return true;
}


} // namespace metallic
