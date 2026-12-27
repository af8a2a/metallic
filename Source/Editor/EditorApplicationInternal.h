#pragma once

#include "Editor/EditorApplication.h"
#include "Runtime/IO/Utf8Path.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Scene/SceneLighting.h"
#include "imgui.h"

#include <spdlog/spdlog.h>

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace metallic::editor_app_detail {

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

constexpr const char* kImGuiLayoutFilename = "imgui.ini";

using StartupClock = std::chrono::steady_clock;

inline double elapsedMilliseconds(StartupClock::time_point begin)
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

enum class AssetFilePurpose { Environment, Decal, ShellFurTexture, IESProfile };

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


struct ViewportCameraMatrices {
    CameraFrame frame;
    float4x4 view = float4x4::Identity();
    float4x4 projection = float4x4::Identity();
    float nearPlane = 0.1f;
    float farPlane = 10000.0f;
    bool orthographic = false;
};


bool environmentFlagEnabled(const char* name, bool defaultValue = false);

float getMainDisplayScale();
std::filesystem::path resolveGraphAssetPath(const char* path);
std::filesystem::path resolveSceneAssetPath(const char* path);
std::string lowerPathExtension(const std::filesystem::path& path);
bool isSceneFilePath(const std::filesystem::path& path);
bool isRenderGraphFilePath(const std::filesystem::path& path);
bool isEnvironmentFilePath(const std::filesystem::path& path);
bool isSceneAwareRenderPass(const render::RenderGraphNode& node);
std::string firstScenePathFromGraph(const render::RenderGraph& graph);
std::string displayPathForProperty(const std::filesystem::path& path);
bool inputUtf8Text(const char* label, std::string& value, const char* hint = nullptr, ImGuiInputTextFlags flags = 0);

std::filesystem::path openSceneFileDialog(
    SDL_Window* window,
    const std::filesystem::path& initialPath,
    std::string& error);
std::filesystem::path openAssetFileDialog(
    SDL_Window* window,
    const std::filesystem::path& initialPath,
    AssetFilePurpose purpose,
    std::string& error);

void copyToBuffer(const std::string& value, char* buffer, size_t bufferSize);
void loadImGuiLayout();

std::string makeUniqueNodeName(const render::RenderGraph& graph, const std::string& type);
render::RenderGraphProperties defaultPropertiesForPass(const std::string& type);
bool isMarkedRenderGraphOutput(const render::RenderGraph& graph, std::string_view fullName);
render::RenderGraphNode* findRenderGraphNodeForOutput(
    render::RenderGraph& graph,
    std::string_view outputName);
ImU32 colorForPassType(const std::string& type);
const char* renderGraphFieldVisibilityName(render::RenderGraphFieldVisibility visibility);
const char* renderGraphResourceTypeName(render::RenderGraphResourceType type);
const char* renderGraphResourceAccessName(render::RenderGraphResourceAccess access);
const char* renderGraphBindlessAccessName(render::RenderGraphBindlessAccess access);
const char* renderGraphFormatName(render::Format format);
std::string renderGraphFieldTag(const render::RenderGraphField& field);
void setRenderGraphFieldTooltip(const render::RenderGraphField& field);

bool isVec3Property(const render::RenderGraphProperties& value);
void storeVec3Property(render::RenderGraphProperties& object, const char* key, const float values[3]);
void storeVec3Property(render::RenderGraphProperties& object, const char* key, const float3& values);
void readVec3Property(const render::RenderGraphProperties& object, const char* key, float outValues[3]);
float3 readVec3Property3(const render::RenderGraphProperties& object, const char* key);
void cameraDefaultsFromBounds(const scene::Bounds& bounds, float eye[3], float center[3]);
void ensureFloatProperty(
    render::RenderGraphProperties& object,
    const char* key,
    float fallback);
void ensureBoolProperty(
    render::RenderGraphProperties& object,
    const char* key,
    bool fallback);
void ensureVec3Property(
    render::RenderGraphProperties& object,
    const char* key,
    const float fallback[3]);
void ensureCameraProperties(render::RenderGraphProperties& properties, const scene::Bounds& bounds);
float propertyFloatOr(const render::RenderGraphProperties& object, const char* key, float fallback);
float3 normalizedOr(const float3& value, const float3& fallback);
float3 perpendicularTo(const float3& axis);
float cameraDefaultOrthoHeight(const render::RenderGraphProperties& camera, float distance);
float cameraOrthoHeight(const render::RenderGraphProperties& camera, float distance);
CameraFrame cameraFrameFrom(const render::RenderGraphProperties& camera);
ViewportCameraMatrices viewportCameraMatrices(
    const render::RenderGraphProperties& camera,
    float viewportWidth,
    float viewportHeight);
float affineDeterminant(const float4x4& matrix);
bool matrixIsFinite(const float4x4& matrix);
bool matrixHasShear(const float4x4& matrix);
bool matrixHasNonUniformScale(const float4x4& matrix);
std::pair<uint32_t, uint32_t> constrainedPreviewExtent(
    float width,
    float height,
    uint32_t maximumDimension,
    const render::RenderView& view);
bool isWithinViewportDepth(float viewDepth, const ViewportCameraMatrices& matrices);
ImVec2 viewportPosition(float normalizedX, float normalizedY, const ImVec2& min, const ImVec2& max);
bool projectWorldToViewport(
    const float3& worldPosition,
    const ViewportCameraMatrices& matrices,
    const ImVec2& min,
    const ImVec2& max,
    ImVec2& screenPosition);
float4 boundsCorner(const scene::Bounds& bounds, uint32_t index);
void includeSceneObjectBounds(const scene::Scene& scene, const scene::ConstSceneObject& object, scene::Bounds& bounds);
bool clipViewportEdge(float4& start, float4& end);

CameraViewDimensions cameraViewDimensions(
    const render::RenderGraphProperties& camera,
    const CameraFrame& frame,
    float viewportWidth,
    float viewportHeight);
bool translateCamera(render::RenderGraphProperties& camera, const float3& offset);
bool orbitCamera(float deltaX, float deltaY, float width, float height, float eye[3], const float center[3], float up[3]);
bool dollyCamera(float wheel, render::RenderGraphProperties& camera);
bool dragDollyCamera(
    float deltaX,
    float deltaY,
    float width,
    float height,
    render::RenderGraphProperties& camera);
bool panCamera(
    float deltaX,
    float deltaY,
    float width,
    float height,
    render::RenderGraphProperties& camera);
bool keyboardMoveCamera(float rightAmount, float forwardAmount, render::RenderGraphProperties& camera);

bool drawCloudControls(environment::WeatherState& weather, const environment::AtmosphereState& atmosphere);
bool drawCelestialLightControls(
    environment::CelestialLight& light,
    const environment::CelestialLight& evaluatedLight,
    const environment::AtmosphereState& atmosphere,
    environment::EnvironmentSource source,
    bool isMoon,
    bool automaticCelestial);
bool drawFogVolumeProperties(environment::LocalFogVolume& volume);
bool drawPunctualLightProperties(scene::PunctualLight& light);
bool drawRectLightProperties(scene::RectLight& light);
const char* worldItemTypeLabel(scene::WorldItemType type);
bool isCameraRuntimeSetting(const render::RenderGraphRuntimeSetting& setting);
bool hasVisibleRuntimeSettings(
    const std::vector<render::RenderGraphRuntimeSetting>& settings,
    bool hideCameraSettings);
const render::RenderGraphProperties* nestedProperty(
    const render::RenderGraphProperties& properties,
    std::string_view key);
void setNestedProperty(
    render::RenderGraphProperties& properties,
    std::string_view key,
    render::RenderGraphProperties value);
void mergeRuntimeProperties(
    render::RenderGraphProperties& destination,
    const render::RenderGraphProperties& source);
render::RenderGraphProperties effectiveNodeProperties(const render::RenderGraphNode& node);
render::RenderGraphProperties runtimeSettingValue(
    const render::RenderGraphNode& node,
    const render::RenderGraphRuntimeSetting& setting);
float floatValueOr(const render::RenderGraphProperties& value, float fallback);
int intValueOr(const render::RenderGraphProperties& value, int fallback);
bool boolValueOr(const render::RenderGraphProperties& value, bool fallback);
std::string stringValueOr(const render::RenderGraphProperties& value, std::string fallback);
void floatArrayValueOr(
    const render::RenderGraphProperties& value,
    float* outValues,
    size_t count,
    const render::RenderGraphProperties& fallback);
bool drawRuntimeSettingControl(
    const render::RenderGraphRuntimeSetting& setting,
    const render::RenderGraphProperties& currentValue,
    render::RenderGraphProperties& outValue);

ImVec4 nvproColor(float r, float g, float b, float a);
ImU32 nvproColorU32(float r, float g, float b, float a);
void applyNvproImGuiStyle();
void applyNvproImNodesStyle();

} // namespace metallic::editor_app_detail
