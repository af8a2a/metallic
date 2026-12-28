#pragma once

#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Core/SamplePipelineCache.h"
#include "Runtime/Render/Core/ShaderHotReloadCapture.h"
#include "Editor/EditorProfiler.h"
#include "Editor/CharacterAssetWatch.h"
#include "Editor/EditorRenderGraphViewer.h"
#include "Editor/EditorResourceInspector.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanImGuiBackend.h"
#include "Editor/EditorMaterialGraph.h"
#include "Editor/EditorDocuments.h"
#include "Editor/WorldItemGizmoTransform.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Debug/WorkControlShaderTrace.h"
#include "Editor/NVMLMonitor.h"
#include "Runtime/Render/Profiling/NsightGraphicsCapture.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/Core/CharacterCameraPresets.h"
#include "Runtime/Render/Core/CharacterLookDevPreset.h"
#include "Runtime/Render/Core/StudioLightingPresets.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Scene/SceneLoader.h"
#include "Runtime/Scene/ScenePicker.h"

#include <cstdint>
#include <array>
#include <filesystem>
#include <functional>
#include <future>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <variant>
#include <vector>


struct SDL_Window;
struct SDL_Gamepad;
struct ImVec2;

namespace metallic {

class EditorApplication {
public:
    int run(
        bool smokeTest = false,
        bool waitForGraphicsDebugger = false,
        const char* startupSampleId = nullptr,
        const char* startupScenePath = nullptr,
        const char* startupStreamAssetPath = nullptr,
        render::profiling::NsightCaptureMode nsightMode = render::profiling::NsightCaptureMode::Default,
        bool enableNsightShaderDebug = false,
        bool enableDebugControl = false,
        bool gpuDrivenScenesOnly = false,
        bool skipShaderWarmup = true,
        render::LookDevRenderPath lookDevRenderPath = render::LookDevRenderPath::Comparison,
        const char* resourceInspectorSmokeOutput = nullptr,
        bool gizmoSmokeTest = false,
        bool skipSampleShaderWarmup = false,
        const char* startupEnvironmentPath = nullptr);

    void setInitialHairstyle(std::filesystem::path assetPath, std::string displayName)
    {
        selectedHairstyleAssetPath_ = std::move(assetPath);
        selectedHairstyleName_ = std::move(displayName);
    }
    void setInitialHairAppearanceOverride(const render::GroomHairAppearanceOverride& overrideParams)
    {
        initialHairAppearanceOverride_ = overrideParams;
    }
    void setInitialCharacterCameraControls(const render::CharacterCameraControls& controls)
    {
        initialCharacterCameraControls_ = controls;
    }
    void setInitialCharacterDoFControls(const render::CharacterDoFControls& controls)
    {
        initialCharacterDoFControls_ = controls;
        render::clampCharacterDoFControls(*initialCharacterDoFControls_);
    }
    void setInitialStudioLightingControls(const render::StudioLightingControls& controls)
    {
        initialStudioLightingControls_ = controls;
    }
    void setInitialLookDevPreset(render::CharacterLookDevPreset preset, std::filesystem::path path = {})
    {
        initialLookDevPreset_ = std::move(preset);
        lookDevFile_ = std::move(path);
    }
    void setInitialCharacterRigControls(const render::CharacterRigRuntimeControls& controls)
    {
        initialCharacterRigControls_ = controls;
    }
    void setSmokeCleanSnapshotPath(std::filesystem::path path)
    {
        smokeCleanSnapshotPath_ = std::move(path);
    }
    void enableCharacterAssetWatch(bool captureSession)
    {
        characterWatch_.emplace().setPreset(lookDevFile_);
        characterCaptureSession_ = captureSession;
    }

private:
    enum class PendingSceneAction : int32_t;
    using Document = editor::Document;
    using DocumentMask = editor::DocumentMask;
    using GizmoOperation = editor::WorldItemGizmoOperation;

    bool initialize();
    void shutdown();
    void pollEvents();
    void pollShaderHotReload();
    void pollCharacterAssets();
    void drawCharacterAssetWatch();
    void beginSceneLoad(const std::filesystem::path& path, bool fromSample);
    render::Result<> refreshCharacterAssets(const std::filesystem::path& preset,
        editor::CharacterAssetWatch::Changes changes, std::string& error);
    bool runCharacterCaptureSession();
    bool renderSmokeSequence();
    void waitForPendingShaderHotReload();
    bool waitForFrameSlotBeforeInput();
    bool renderFrame();
    bool runMultiViewportSmokeTest();
    bool runSliderDebugSmokeTest();
    bool runGizmoSmokeTest();
    bool runTerrainPlacementSmokeTest();
    bool runTerrainRoamSmokeTest();
    bool exportSmokeMainViewport(const std::filesystem::path& path);
    bool runSceneSwitchSmokeTest();
    bool runExitSmokeTest();
    bool runZorahFullRoamBenchmark();
    bool configureCPUJobBenchmark(uint32_t& workerCount);
    bool runCPUJobBenchmark();
    bool runZorahFullRasterComparison(const render::RenderGraphProperties& config, const std::filesystem::path& output);
    bool runDlssCameraSmokeTest();
    bool runNsightCaptureSmokeTest();
    bool runVisibilityPreviewSmokeTest();
    bool runMaterialInspectorSmokeTest();
    bool runMaterialGraphSmokeTest();
    bool runDocumentSmokeTest();
    bool runShellFurInspectorSmokeTest();
    bool runResourceInspectorSmokeTest(const char* outputDirectory = nullptr);
    bool runDebugControlPanelSmokeTest(bool expectEnabled);
    bool runResourceInspectorBenchmark(const std::filesystem::path& output, const char* sample);
    void drawMaterialGraphEditor();
    bool applyMaterialGraph(int32_t materialIndex, const material::CompiledMaterialFrontend& compiled);
    bool applyMaterialGraphBatch(std::span<const int32_t> materialIndices, const material::CompiledMaterialFrontend& compiled);
    EditorMaterialGraph materialGraphEditor_;
    void drawDockspace();
    void drawPanels();
    void drawScenePanel();
    void drawRuntimeSettingsPanel();
    void drawCharacterRigPanel();
    void drawInspectorPanel();
    void drawStatisticsPanel();
    void drawStreamlineDebugPanel();
    void drawDebugControlPanel();
    void drawCameraControls();
    void drawEnvironmentControls();
    void applyWorldEnvironmentEdit(environment::WorldEnvironment world);
    void drawLightingControls();
    bool drawIESProfileControls(scene::PunctualLight& light);
    void drawDecalControls();
    bool drawDecalInspector(scene::RenderDecal decal);
    void drawShellFurControls();
    bool drawShellFurInspector(scene::ShellFurInstance fur);
    void drawSelectedNodeShellFurInspector();
    void drawWorldItemInspector(scene::WorldItemId item);
    void beginEnvironmentEdit();
    struct SceneGraphAttachments {
        std::vector<const scene::RenderDecal*> decals;
        std::vector<const scene::ShellFurInstance*> shellFurs;
        std::vector<scene::WorldItemId> worldItems;
    };
    using SceneGraphAttachmentMap = std::unordered_map<scene::SceneEntity, SceneGraphAttachments>;
    void drawSceneNode(scene::SceneEntity entity, std::span<const scene::SceneEntity> revealPath,
        const SceneGraphAttachmentMap& attachments);
    void drawScenePrimitive(int32_t renderNodeIndex);
    void drawSceneDecal(const scene::RenderDecal& decal);
    void drawSceneShellFur(const scene::ShellFurInstance& fur);
    void drawSceneWorldItem(scene::WorldItemId item);
    void drawSceneGraphTab();
    void drawSceneListTab();
    void drawSceneListSelectable(const char* label, int32_t index, int32_t type);
    render::RenderGraphNode* activePreviewRenderGraphNode();
    render::RenderGraphProperties viewportCameraProperties() const;
    void initializeViewportView();
    void updateVisibilityPreview(const render::RenderGraphNode& node);
    bool drawRuntimeSettingsForNode(
        render::RenderGraphNode& node,
        bool hideCameraSettings,
        bool showEmptyMessage);
    void drawViewportPanel();
    void drawLumenDebugViews();
    void drawLumenBudgetStatsOverlay(const ImVec2& min, const ImVec2& max);
    void updateLumenProbeTraceCursor(const ImVec2& min, const ImVec2& max);
    void pollLumenBudgetStats();
    void recordLumenBudgetStatsReadback(render::CommandBuffer& commands, uint32_t frameSlot);
    render::RenderGraphNode* viewportSliderDebugNode();
    void drawSliderDebugControls();
    bool drawSliderDebugOverlay(const ImVec2& min, const ImVec2& max);
    void setSliderDebugProperty(uint32_t nodeId, const char* key, render::RenderGraphProperties value);
    void handleViewportCameraControls(const ImVec2& min, const ImVec2& max);
    void setCharacterPlayControlMode(bool enabled, bool snapOverShoulderCamera = false);
    void handleCharacterPlayControlInput(const ImVec2& min, const ImVec2& max);
    void drawCharacterMotionTrajectoryOverlay(const ImVec2& min, const ImVec2& max);
    void drawViewportObjectHandles(const ImVec2& min, const ImVec2& max);
    void drawViewportGizmo(const ImVec2& min, const ImVec2& max);
    void drawViewportGizmoBounds(const ImVec2& min, const ImVec2& max);
    std::optional<scene::ScenePickRay> viewportPickRay(
        const ImVec2& mouse, const ImVec2& min, const ImVec2& max) const;
    void selectViewportObject(const ImVec2& min, const ImVec2& max);
    void placeTerrainObject(scene::TerrainPlacementKind kind, const scene::ScenePickRay& ray);
    void drawSelectedNodeTransformInspector();
    void drawSelectedCameraComponentInspector();
    void drawSelectedLightComponentInspector();
    std::vector<int32_t> selectedMaterialIndices() const;
    void drawSelectedMaterialInspector();
    void drawMaterialInspector(int32_t materialIndex);
    scene::ConstSceneObject selectedSceneObject() const;
    const scene::RenderNode* selectedRenderNode() const;
    const scene::RenderDecal* findDecal(uint32_t id) const;
    const scene::RenderDecal* selectedDecal() const;
    const scene::ShellFurInstance* findShellFur(uint32_t id) const;
    const scene::ShellFurInstance* selectedShellFur() const;
    uint32_t addShellFurInstance(int32_t attachedRenderNode);
    void notifyShellFurChanged();
    bool hasShellFurRenderPasses() const;
    bool shellFurPassesUseSceneOverride() const;
    bool setShellFurPassProperty(const char* key, render::RenderGraphProperties value);
    std::string activeShellFurDebugView() const;
    void setShellFurDebugView(std::string_view debugView);
    std::filesystem::path browseShellFurTextureFile(const std::filesystem::path& currentPath);
    std::optional<scene::WorldItemId> selectedWorldItem() const;
    std::optional<size_t> findWorldItemIndex(scene::WorldItemId item) const;
    std::optional<float3> worldItemPosition(scene::WorldItemId item) const;
    std::optional<editor::WorldItemGizmoTransform> worldItemTransform(scene::WorldItemId item) const;
    bool setWorldItemTransform(scene::WorldItemId item, const editor::WorldItemGizmoTransform& transform,
        GizmoOperation operation);
    void discardRemovedWorldItemEdits();
    int32_t selectedNodeIndex() const;
    bool canAlignSelectedObjectToView() const;
    void alignSelectedObjectToView();
    bool setSelectedObjectWorldMatrix(const float4x4& worldMatrix, GizmoOperation operation, std::string& reason);
    void notifySceneTransformChanged(bool geometryChanged);
    void notifyScenePropertiesChanged();
    bool setDecalWorldMatrix(const scene::RenderDecal& decal, const float4x4& worldMatrix);
    void notifyDecalsChanged();
    void notifySceneMaterialsChanged(bool invalidateAccelerationStructure = false);
    struct MaterialProgramControls {
        std::string source;
        std::string error;
        uint32_t parameterMask = 0;
        bool supportsTransmission = true;
        bool supportsDiffuseTransmission = true;

        bool accepts(const scene::RenderMaterial& material) const
        {
            return error.empty() && (supportsTransmission || material.transmissionFactor == 0.0f) &&
                (supportsDiffuseTransmission || material.diffuseTransmissionFactor == 0.0f);
        }
    };
    const MaterialProgramControls& materialProgramControls(int32_t materialIndex, const std::string& source);
    struct MaterialEditValue {
        int32_t materialIndex = scene::kInvalidSceneIndex;
        scene::RenderMaterial properties;
    };
    struct MaterialBatchEditValue {
        std::vector<MaterialEditValue> entries;
    };
    struct PrimitiveTransformEditValue {
        int32_t renderNodeIndex = scene::kInvalidSceneIndex;
        float4x4 localTransform;
    };
    struct DecalTransformEditValue {
        uint32_t id;
        float4x4 worldMatrix;
    };
    struct WorldItemTransformEditValue {
        scene::WorldItemId item;
        editor::WorldItemGizmoTransform transform;
        GizmoOperation operation;
    };
    struct TerrainPlacementEditValue {
        uint64_t id;
        bool enabled;
    };
    using SceneEditValue = std::variant<
        float4x4,
        scene::CameraProperties,
        scene::LightProperties,
        MaterialEditValue,
        MaterialBatchEditValue,
        PrimitiveTransformEditValue,
        DecalTransformEditValue,
        WorldItemTransformEditValue,
        TerrainPlacementEditValue>;
    void pushSceneEditCommand(
        scene::SceneEntity object,
        uint64_t sceneLifetimeRevision,
        SceneEditValue before,
        SceneEditValue after);
    void pushTransformCommand(
        scene::SceneEntity object,
        uint64_t sceneLifetimeRevision,
        const float4x4& before,
        const float4x4& after);
    void beginInspectorPropertyEdit(
        scene::SceneEntity object,
        uint64_t sceneLifetimeRevision,
        SceneEditValue before);
    void finishActiveInspectorPropertyTransaction();
    bool applySceneEditValue(scene::SceneEntity object, const SceneEditValue& value);
    void updateSceneDirtyState();
    void finishViewportGizmoTransaction();
    void finishActiveTransformTransactions();
    void undoTransform();
    void redoTransform();
    void resetTransformHistory();
    bool saveScene(scene::SceneDocument::SaveMode mode = scene::SceneDocument::SaveMode::CheckDisk);
    void syncSavedSceneWatch();
    void routeDocumentShortcuts();
    bool canStepDocument(Document document, bool redo) const;
    void stepDocument(Document document, bool redo);
    bool saveDocument(Document document, bool useInput = false);
    void savePendingDocuments();
    void drawMaterialSaveModal();
    void drawDocumentModal();
    bool resolveUnsavedDocuments(bool keepDrafts);
    DocumentMask dirtyDocuments() const;
    DocumentMask affectedDocuments(PendingSceneAction action) const;
    DocumentMask promptedDocuments() const;
    std::filesystem::path documentPath(Document document) const;
    bool documentPromptOpen() const;
    void finishRenderGraphInput();
    void recordRenderGraphEdit(bool editing = false);
    void restoreRenderGraph();
    void resetGraphSelection();
    void updateDrafts();
    void refreshRecoveryList();
    void drawRecoveryModal();
    bool writeDraft(Document document, bool immediate);
    void retireDraft(Document document, bool keep = false);
    void recoverDraft(const std::filesystem::path& path);
    std::filesystem::path localDocumentDirectory() const;
    bool discardSceneChanges();
    void cancelPendingSceneAction();
    void requestPendingSceneAction(
        PendingSceneAction action,
        std::filesystem::path path = {},
        std::string value = {});
    void drawUnsavedSceneModal();
    void executePendingSceneAction();
    void applyViewportCameraProperties(render::RenderGraphProperties properties, const char* status,
        bool constrainToTerrain = false);
    void drawRenderGraphEditorWindow();
    void drawRenderGraphPanel();
    void drawRenderGraphSettingsPanel();
    void drawRenderPassesPanel();
    void drawRenderGraphRenderUiPanel();
    void drawRenderGraphNode(const render::RenderGraphNode& node);
    void setupDefaultDockLayout();
    void loadBuiltInSample(const char* sampleId, bool confirmed = false);
    bool prepareBuiltInSample(const char* sampleId, render::RenderSampleLoadResult& outSample);
    void applyBuiltInSample(render::RenderSampleLoadResult&& sample, bool sceneAlreadyScheduled, bool sampleCacheAlreadyOpened);
    void initializeLookDevRenderPath();
    void setLookDevRenderPath(render::LookDevRenderPath path);
    void resetDefaultRenderGraph();
    void saveRenderGraph(bool saveAs = false, bool useInput = true);
    bool writeRenderGraph(const std::filesystem::path& path, bool saveAs);
    void drawSaveRenderGraphModal();
    bool isSinglePathPreview() const;
    void loadRenderGraph(bool confirmed = false);
    void chooseSceneFile();
    void chooseEnvironmentFile();
    void loadScene(bool fromSample = false);
    void pollSceneLoad();
    void cancelSceneLoad();
    void commitLoadedScene(std::unique_ptr<scene::SceneDocument> loadedScene);
    bool waitForPendingSceneLoad(uint32_t timeoutMilliseconds);
    void loadDroppedScene(const std::filesystem::path& path);
    void loadDroppedRenderGraph(const std::filesystem::path& path);
    void addRecentScenePath(const std::filesystem::path& path);
    void applyLoadedSceneToRenderGraph(const std::filesystem::path& path);
    void applyLoadedSceneCamera();
    void applySceneCamera(const scene::RenderCamera& camera);
    void setEnvironmentPath(const std::filesystem::path& path);
    void clearEnvironmentPath();
    void reloadEnvironmentMap();
    void ensureDiscoveredEnvironmentPaths();
    void rememberEnvironmentPath(const std::filesystem::path& path);
    void drawEnvironmentQuickControls();
    void applyStudioLightingControls();
    void ensureDiscoveredCharacterPresets();
    void switchCharacterOutfitScene(const std::filesystem::path& scenePath);
    void ensureDiscoveredHairstyles();
    bool switchCharacterHairstyle(const std::filesystem::path& assetPath, const std::string& displayName);
    void ensureDiscoveredAnimationClips();
    void applyCharacterCameraControls(bool cameraCut);
    void tickCharacterTurntable();
    bool isCurrentSceneMetricFullBody() const;
    float computeCharacterVerticalLiftY() const;
    float computeCharacterAutoFocusDistanceM() const;
    void applyCharacterDoFControls(bool forceRender = true);
    void syncAutoFocusDoFIfCameraMoved();
    void ensureDiscoveredLookDevPresets();
    render::CharacterLookDevPreset captureCurrentLookDevPreset(
        std::string_view presetName,
        std::string_view notes) const;
    bool saveCurrentLookDevPreset(std::string_view presetName, std::string_view notes);
    bool loadLookDevPresetFromFile(const std::filesystem::path& filePath);
    void selectLookDevPreset(const render::CharacterLookDevPreset& preset, render::LookDevPresetRevision revision);
    void applyLookDevPresetToCurrentScene(const render::CharacterLookDevPreset& preset);
    bool deleteLookDevPresetFile(const std::filesystem::path& filePath);
    enum class SnapshotTarget { Explicit, Automatic };
    bool captureCleanViewportSnapshot(std::filesystem::path& path, SnapshotTarget target, std::string& outError);
    std::filesystem::path buildDefaultCleanSnapshotPath() const;
    void addRenderGraphNode(std::string type, ImVec2 screenPosition);
    void markRenderGraphOutput(std::string outputName);
    void setActivePreviewOutput(std::string outputName);
    bool bindViewportPreviewOutput(std::string_view outputName);
    bool initializeRhi(const std::function<void()>& onDeviceCreated = {});
    bool createOrResizeSwapchain(uint32_t width, uint32_t height);
    void logDisplayOutput() const;
    void destroySwapchainResources();
    bool initializeImGuiBackends();
    void destroyViewportDescriptor();
    bool updateViewportPreview(uint32_t width, uint32_t height);
    void destroyViewportTexture();
    bool renderGraphPreview();
    bool renderVulkanFrame(bool renderMainViewport);
    void initializeNsightGraphicsCapture();
    void requestNsightGraphicsCapture();
    void pollNsightGraphicsCapture();
    void advanceNsightGraphicsCaptureAfterPresent();
    int graphInputAttributeId(const render::RenderGraphNode& node, uint32_t fieldIndex) const;
    int graphOutputAttributeId(const render::RenderGraphNode& node, uint32_t fieldIndex) const;

    enum class SceneSelectionType : int32_t {
        None,
        Node,
        Mesh,
        RenderPrimitive,
        Material,
        Camera,
        Light,
        Decal,
        ShellFur,
        WorldItem,
        Texture,
        Image,
    };

    struct SceneSelection {
        SceneSelectionType type = SceneSelectionType::None;
        scene::SceneEntity object = scene::kNullSceneEntity;
        uint64_t sceneLifetimeRevision = 0;
        int32_t index = scene::kInvalidSceneIndex;
        int32_t nodeIndex = scene::kInvalidSceneIndex;
        int32_t meshIndex = scene::kInvalidSceneIndex;
        int32_t primitiveIndex = scene::kInvalidSceneIndex;
        int32_t renderNodeIndex = scene::kInvalidSceneIndex;
        std::optional<uint32_t> decalId;
        std::optional<uint32_t> shellFurId;
        std::optional<scene::WorldItemId> worldItem;
    };

    enum class PendingSceneAction : int32_t {
        None,
        Clear,
        Exit,
        LoadScene,
        LoadRenderGraph,
        LoadSample,
        CommitLoadedScene,
        SaveAll,
        CloseMaterial,
        CloseRender,
        LoadMaterialGraph,
        LoadMaterialSource,
        LoadFromMaterial,
        ChangeRenderPath,
        RecoverDraft,
    };

    enum class NsightGraphicsCaptureFramePhase : uint8_t {
        Idle,
        WaitingForStartPresent,
        CapturingNextFrame,
    };

    struct SceneEditCommand {
        scene::SceneEntity object = scene::kNullSceneEntity;
        uint64_t sceneLifetimeRevision = 0;
        SceneEditValue before = float4x4::Identity();
        SceneEditValue after = float4x4::Identity();
    };

    SDL_Window* window_ = nullptr;
    std::unique_ptr<render::Device> device_;
    std::unique_ptr<render::SamplePipelineCache> samplePipelineCache_;
    bool prewarmSamplePipelines_ = true;
    render::Queue* graphicsQueue_ = nullptr;
    std::unique_ptr<render::Swapchain> swapchain_;
    render::vulkan::VulkanImGuiBackend imguiBackend_;
    render::DisplayOutputParameters displayOutput_;
    render::DisplayOutputMode requestedOutput_ = render::DisplayOutputMode::HDR_scRGB;
    bool followSystemPaperWhite_ = false;
    render::DisplayLuminanceCapabilities displayLuminance_;
    std::vector<std::unique_ptr<render::TextureView>> swapchainImageViews_;
    std::vector<render::ResourceState> swapchainImageStates_;
    struct DisplayComposition {
        std::unique_ptr<render::Texture> texture;
        std::unique_ptr<render::TextureView> view;
        render::ResourceState state = render::ResourceState::Undefined;
    };
    // Single offscreen HDR10_PQ composition texture reused sequentially on the
    // graphics queue before encoding into the acquired swapchain image.
    DisplayComposition displayComposition_;
    static constexpr uint32_t kFrameSlotCount = 2;
    struct FrameSlot {
        explicit FrameSlot(uint32_t index) : context(index) {}
        render::RenderFrameContext context;
        std::unique_ptr<render::CommandPool> commandPool;
        std::unique_ptr<render::CommandBuffer> commandBuffer;
        std::unique_ptr<render::SwapchainSemaphore> imageAvailable;
    };
    std::array<FrameSlot, kFrameSlotCount> frameSlots_{FrameSlot{0}, FrameSlot{1}};
    uint32_t currentFrameSlot_ = 0;
    render::QueueSubmissionTracker frameSubmissions_;
    uint64_t submittedFrameIndex_ = 0;
    std::vector<std::unique_ptr<render::SwapchainSemaphore>> renderFinishedSemaphores_;
    render::RenderSubsystemHost subsystemHost_;
    render::RenderWorld renderWorld_;
    render::RenderView viewportView_;
    int customRenderResolution_[2] = {1920, 1080};
    std::unique_ptr<render::RenderGraphExecutor> graphExecutor_;
    std::unique_ptr<render::RenderDebugRuntime> debugRuntime_;
    bool debugControlOpen_ = false;
    double debugControlNextRefresh_ = 0.0;
    debug::DebugValue debugControlWatchList_;
    std::string debugControlSelectedWatch_;
    std::string debugControlJobStatus_;
    std::unique_ptr<render::WorkControlShaderTrace> shaderTrace_;
    render::HistoryResourceManager historyResources_;
    EditorProfiler profiler_;
    editor::RenderGraphExecutionViewer graphExecutionViewer_;
    EditorResourceInspector resourceInspector_;
    bool resourceInspectorVisible_ = false;
    bool resourceInspectorAttached_ = false;
    bool resourceInspectorSelectTab_ = false;
    NVMLMonitor nvmlMonitor_;
    render::profiling::NsightGraphicsCapture nsightGraphicsCapture_;
    render::RenderGraph renderGraph_;
    using RenderGraphHistory = editor::DocumentHistory<render::RenderGraph, editor::AuthoredGraphEqual>;
    RenderGraphHistory renderHistory_{renderGraph_};
    std::optional<RenderGraphHistory> comparisonHistory_;
    std::optional<render::RenderGraph> lookDevComparisonGraph_;
    render::LookDevRenderPath lookDevRenderPath_ = render::LookDevRenderPath::Comparison;
    scene::SceneDocument scene_;
    scene::SceneLoader sceneLoader_;
    scene::SceneLoadHandle pendingSceneLoad_;
    std::unique_ptr<scene::SceneDocument> readySceneLoad_;
    scene::SceneLoadProgress pendingSceneResourceProgress_;
    bool pendingSceneResourcePreparation_ = false;
    bool environmentUserEdited_ = false;
    bool environmentFromSample_ = false;
    bool environmentEditBaselineValid_ = false;
    bool environmentEditBaselineUserEdited_ = false;
    bool environmentEditBaselineFromSample_ = false;
    bool preserveSampleEnvironmentForNextSceneLoad_ = false;
    render::EnvironmentSettings environmentEditBaseline_;
    std::filesystem::path pendingSceneLoadPath_;
    std::filesystem::path pendingSceneStreamAssetPath_;
    uint64_t sceneLoadGeneration_ = 0;
    scene::ScenePicker scenePicker_;
    render::vulkan::ImGuiTexture viewportDescriptor_ = 0;
    uint32_t viewportTextureWidth_ = 0;
    uint32_t viewportTextureHeight_ = 0;
    uint32_t swapchainWidth_ = 0;
    uint32_t swapchainHeight_ = 0;
    uint32_t pendingViewportPreviewWidth_ = 0;
    uint32_t pendingViewportPreviewHeight_ = 0;
    uint32_t viewportResizeStableFrameCount_ = 0;
    uint64_t historyFrameIndex_ = 0;
    bool running_ = true;
    bool fullRoamRequested_ = false, fullRoamActive_ = false;
    uint32_t fullRoamWidth_ = 0, fullRoamHeight_ = 0;
    render::RenderGraphProperties cpuJobBenchmarkConfig_;
    uint32_t cpuJobRecordingWorkerLimit_ = 0;
    bool smokeTest_ = false;
    struct GizmoSmokeInput {
        std::optional<std::array<float, 2>> pointer;
        std::optional<std::array<float, 2>> center;
        std::optional<std::array<float, 4>> viewportImage;
        float gizmoExtent = 0.0f;
        std::vector<std::array<float, 4>> boundsEdges;
        bool mouseDown = false;
        bool rightMouseDown = false;
        bool drewGizmo = false;
        scene::SceneEntity sceneTreeProbe = scene::kNullSceneEntity;
        int32_t sceneTreePrimitiveProbe = scene::kInvalidSceneIndex;
        std::optional<uint32_t> sceneTreeDecalProbe;
        std::optional<scene::WorldItemId> sceneTreeWorldItemProbe;
        std::optional<std::array<float, 2>> sceneTreeRow;
        int sceneTreeDepth = 0;
    };
    std::optional<GizmoSmokeInput> gizmoSmokeInput_;
    bool waitForGraphicsDebugger_ = false;
    bool nsightGraphicsCaptureRequested_ = false;
    render::profiling::NsightCaptureMode nsightMode_ = render::profiling::NsightCaptureMode::GPUTrace;
    bool nsightShaderDebugRequested_ = false;
    bool imguiContextCreated_ = false;
    bool imguiProfileEditable_ = false;
    bool imnodesContextCreated_ = false;
    bool imguiPlatformInitialized_ = false;
    bool imguiRendererInitialized_ = false;
    bool viewportPreviewValid_ = false;
    bool viewportCompileFailed_ = false;
    uint64_t viewportRealtimeGIScene_ = 0;
    bool lumenBudgetStatsOpen_ = false;
    uint32_t autoEnabledDedicatedReflectionRaysNodeId_ = 0;
    struct LumenBudgetStatsSnapshot {
        bool surfaceCacheValid = false;
        uint32_t surfaceCacheFullCapture = 0;
        uint32_t surfaceCacheCapturedCards = 0;
        uint32_t surfaceCacheRelitCards = 0;
        uint32_t surfaceCacheAtlasCapacity = 0;
        uint32_t surfaceCacheRelightBudget = 0;
        bool radiosityValid = false;
        uint32_t radiosityUpdated = 0;
        uint32_t radiosityResetOrRetired = 0;
        uint32_t radiosityResidentCards = 0;
        uint32_t radiosityBudget = 0;
        bool radianceCacheValid = false;
        std::array<uint32_t, 8> radianceCacheWords{};
    };
    struct LumenBudgetReadbackSlot {
        std::shared_ptr<render::Buffer> staging;
        render::GPUCompletionPoint completion;
        bool pending = false;
        bool hasSurfaceCache = false;
        bool hasRadiosity = false;
        bool hasRadianceCache = false;
        uint32_t surfaceCacheAtlasCapacity = 0;
        uint32_t surfaceCacheRelightBudget = 0;
    };
    LumenBudgetStatsSnapshot lumenBudgetStats_;
    std::array<LumenBudgetReadbackSlot, kFrameSlotCount> lumenBudgetReadbackSlots_;
    uint32_t failedPreviewWidth_ = 0;
    uint32_t failedPreviewHeight_ = 0;
    std::string failedPreviewOutput_;
    bool viewportPreviewNeedsRender_ = false;
    bool swapchainOutOfDate_ = false;
    bool dockLayoutInitialized_ = false;
    bool renderGraphEditorOpen_ = false;
    bool profilerOpen_ = true;
    bool nvmlMonitorOpen_ = true;
    bool streamlineDebugOpen_ = false;
    bool inspectorOpen_ = true;
    bool runtimeSettingsOpen_ = true;
    bool characterRigOpen_ = true;
    bool statisticsOpen_ = true;
    bool graphEditorPositionsInitialized_ = false;
    bool snapEnabled_ = false;
    bool gizmoLocal_ = false;
    bool gizmoBoundsVisible_ = true;
    bool gizmoWasUsing_ = false;
    bool viewportHovered_ = false;
    bool viewportInteractionEnabled_ = false;
    bool viewportGizmoCapturingMouse_ = false;
    uint32_t sliderDragNodeId_ = 0;
    bool sceneNonTransformDirty_ = false;
    bool inspectorTransformEditing_ = false;
    bool inspectorPropertyEditing_ = false;
    std::unordered_map<int32_t, MaterialProgramControls> inspectorPrograms_;
    NsightGraphicsCaptureFramePhase nsightGraphicsCaptureFramePhase_ =
        NsightGraphicsCaptureFramePhase::Idle;
    int viewportCameraDragButton_ = -1;
    GizmoOperation gizmoOperation_ = GizmoOperation::Translate;
    std::optional<scene::TerrainPlacementKind> terrainPlacementKind_;
    float translateSnap_ = 0.5f;
    float rotateSnap_ = 15.0f;
    float scaleSnap_ = 0.1f;
    float viewportCameraSpeed_ = 1.0f;
    scene::SceneEntity viewportHoveredObject_ = scene::kNullSceneEntity;
    scene::SceneEntity sceneTreeSelection_ = scene::kNullSceneEntity;
    uint64_t sceneTreeSelectionLifetime_ = 0;
    scene::SceneEntity gizmoEditingObject_ = scene::kNullSceneEntity;
    uint64_t gizmoEditingSceneLifetime_ = 0;
    scene::SceneEntity inspectorEditingObject_ = scene::kNullSceneEntity;
    uint64_t inspectorEditingSceneLifetime_ = 0;
    scene::SceneEntity inspectorPropertyEditingObject_ = scene::kNullSceneEntity;
    uint64_t inspectorPropertyEditingSceneLifetime_ = 0;
    SceneEditValue gizmoStartValue_ = float4x4::Identity();
    float4x4 inspectorStartLocalMatrix_ = float4x4::Identity();
    SceneEditValue inspectorPropertyStartValue_ = float4x4::Identity();
    std::vector<SceneEditCommand> transformCommands_;
    size_t transformCommandCursor_ = 0;
    int64_t savedTransformCommandCursor_ = 0;
    Document focusedDocument_ = Document::Scene;
    bool resumePendingSave_ = false;
    std::optional<Document> materialSaveDialog_;
    std::string materialCopyPath_;
    std::string documentError_;
    bool recoveryDialog_ = false;
    bool recoveryListInitialized_ = false;
    Document recoveryDocument_ = Document::Scene;
    bool recoveringScene_ = false;
    std::array<editor::DraftSlot, editor::kDocuments.size()> drafts_;
    std::vector<editor::RecoveryEntry> recoveries_;
    std::string draftError_;
    std::filesystem::path deleteDraftPath_;
    render::LookDevRenderPath pendingRenderPath_ = render::LookDevRenderPath::Comparison;
    PendingSceneAction pendingSceneAction_ = PendingSceneAction::None;
    std::filesystem::path pendingScenePath_;
    std::string pendingSceneValue_;
    float mainScale_ = 1.0f;
    float clearColor_[4] = {0.07f, 0.08f, 0.10f, 1.0f};
    struct RenderGraphInput {
        uint32_t item;
        uint32_t node;
        bool scenePath;
    };
    std::optional<RenderGraphInput> renderGraphInput_;
    int editingGraphNodeId_ = -1;
    int editingGraphScenePathNodeId_ = -1;
    std::string graphScenePathBuffer_;
    std::string graphNodeNameBuffer_;
    int selectedGraphNodeId_ = -1;
    int selectedGraphLinkId_ = -1;
    std::filesystem::path graphDocumentPath_;
    std::optional<std::string> graphDocumentText_;
    std::string graphCopyPath_;
    std::string sceneCopyPath_;
    std::string sceneSaveError_;
    bool graphSaveDialog_ = false;
    bool graphNewDocument_ = false;
    std::string graphFilePath_ = "Pipelines/Samples/pathtracing_abeautiful_game_openpbr_dlss_rr.metallic_graph.json";
    std::string sceneFilePath_ = "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf";
    char renderPassSearch_[128] = {};
    char characterMorphFilter_[128] = {};
    char graphOutputBuffer_[128] = "Bunny.color";
    char previewOutputBuffer_[128] = "Bunny.color";
    std::string activePreviewOutput_ = "Bunny.color";
    uint32_t pendingVisibilityPreviewNodeId_ = 0;
    std::string visibilityPreviewOutput_;
    std::string visibilityPreviewReturnOutput_;
    std::string renderGraphStatus_;
    struct AsyncShaderHotReloadOutcome {
        render::Result<render::PreparedHotReloadArtifacts> artifacts;
        std::string changedFileList;
        std::string log;
    };
    std::future<AsyncShaderHotReloadOutcome> pendingShaderHotReload_;
    std::string pendingShaderHotReloadFiles_;
    std::string sceneStatus_ = "No scene loaded.";
    std::string startupSampleId_;
    bool gpuDrivenScenesOnly_ = false;
    std::string startupScenePath_;
    std::string startupEnvironmentPath_;
    std::string startupStreamAssetPath_;
    std::string environmentPathBuffer_;
    std::filesystem::path environmentPathBufferSynced_;
    std::vector<std::filesystem::path> discoveredEnvironmentPaths_;
    bool environmentPathsDiscovered_ = false;
    bool syncEnvironmentPresetExposure_ = true;
    // M3.2 Modular Wardrobe Switcher & Portrait Studio Lighting Presets
    render::StudioLightingControls studioLightingControls_{};
    std::optional<render::StudioLightingControls> initialStudioLightingControls_;
    bool wardrobeKeepCameraOnSwap_ = true;
    bool wardrobeKeepLightingOnSwap_ = true;
    bool preserveCameraForNextSceneLoad_ = false;
    std::vector<render::RenderSampleDesc> discoveredCharacterPresets_;
    bool characterPresetsDiscovered_ = false;
    // M3.3 3D Groom Hairstyle Hot-Swap & Live Hair Dye
    struct DiscoveredHairstylePreset {
        std::string name;
        std::filesystem::path assetPath;
        bool metricScale = true;
    };
    bool wardrobeKeepHairstyleOnSwap_ = true;
    std::vector<DiscoveredHairstylePreset> discoveredHairstyles_;
    bool hairstylesDiscovered_ = false;
    bool discoveredHairstylesMetric_ = true;
    std::filesystem::path selectedHairstyleAssetPath_;
    std::string selectedHairstyleName_;
    std::optional<render::GroomHairAppearanceOverride> initialHairAppearanceOverride_;
    // M3.4 Portrait Camera Presets, 360 Turntable & One-Click Clean HD Snapshot
    render::CharacterCameraControls characterCameraControls_{};
    std::optional<render::CharacterCameraControls> initialCharacterCameraControls_;
    double turntableLastTickSeconds_ = 0.0;
    // M5.4A Damped World Root Motion Follow-Camera State
    float3 smoothedFollowRootPos_{0.0f, 0.0f, 0.0f};
    float smoothedFollowHeadingDeg_ = 0.0f;
    bool followCamInitialized_ = false;
    double followCamLastTickSeconds_ = 0.0;
    std::string snapshotDirectory_ = "Captures";
    std::filesystem::path pendingCleanSnapshotPath_;
    std::filesystem::path smokeCleanSnapshotPath_;
    std::optional<editor::CharacterAssetWatch> characterWatch_;
    std::filesystem::path lookDevFile_;
    std::optional<editor::CharacterAssetWatch> pendingCharacterWatch_;
    bool characterCaptureSession_ = false;
    std::optional<std::filesystem::path> reloadingPresetPath_;
    std::filesystem::path smokeGpuStatsJsonPath_;
    std::vector<render::RenderGraphExecutionStats> smokeGpuStatsHistory_;
    std::filesystem::path lastCleanSnapshotPath_;
    std::string lastCleanSnapshotStatus_;
    uint32_t lastCleanSnapshotWidth_ = 0;
    uint32_t lastCleanSnapshotHeight_ = 0;
    // M3.5 Cinematic Depth of Field & LookDev JSON Presets
    render::CharacterDoFControls characterDoFControls_{};
    std::optional<render::CharacterDoFControls> initialCharacterDoFControls_;
    float lastComputedAutoFocusDistanceM_ = 1.8f;
    float lastAppliedDoFFocusDistanceM_ = -1.0f;
    float lastAppliedDoFFocalLengthMm_ = -1.0f;
    bool lastAppliedDoFEnabled_ = false;
    std::string lookDevPresetName_ = "MyLookDevPreset";
    std::string lookDevPresetNotes_;
    render::LookDevPresetRevision lookDevPresetRevision_;
    std::vector<render::DiscoveredLookDevPreset> discoveredLookDevPresets_;
    bool lookDevPresetsDiscovered_ = false;
    std::string lookDevPresetStatus_;
    struct PendingLookDevPreset {
        render::CharacterLookDevPreset settings;
        render::LookDevPresetRevision revision;
    };
    std::optional<PendingLookDevPreset> pendingLookDevPreset_;
    std::optional<render::CharacterLookDevPreset> initialLookDevPreset_;
    // M4.1 Skyrim SE .hkx (.mcanim.bin) Animation Clip Library & Initial Controls
    std::vector<render::DiscoveredCharacterAnimationClip> discoveredAnimationClips_;
    bool animationClipsDiscovered_ = false;
    std::string animationClipStatus_;
    std::optional<render::CharacterRigRuntimeControls> initialCharacterRigControls_;
    // M6.1 Interactive Third-Person Character Control Mode (WASD / Mouse Orbit / SDL3 Gamepad)
    SDL_Gamepad* characterControlGamepad_ = nullptr;
    bool characterPlayControlMode_ = false;
    bool pendingAutoPlayControl_ = false;
    float2 playControlSmoothedKbXZ_{0.0f, 0.0f};
    SceneSelection sceneSelection_;
    std::vector<std::filesystem::path> recentScenePaths_;
};

} // namespace metallic
