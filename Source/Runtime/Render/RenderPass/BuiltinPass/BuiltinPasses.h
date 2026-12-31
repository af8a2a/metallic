#pragma once

#include <cstdint>
#include <memory>
#include <span>
#include <string>

#include "Runtime/Render/GAPI/RHI.h"

namespace metallic::render {

class Buffer;
class CommandBuffer;
class Device;
class RenderGraphPass;
class ResourceRegistry;
class Texture;
class TextureView;
struct ShellFurSnapshot;

namespace builtin_pass {

struct ShellFurVSMShadowFaceTarget {
    Texture* atlas = nullptr;
    TextureView* atlasView = nullptr;
    Buffer* pageTable = nullptr;
    Buffer* projections = nullptr;
    uint32_t physicalPagesX = 0u;
    uint32_t physicalPagesY = 0u;
    uint32_t clipmapCount = 0u;
    uint32_t pageSize = 0u;
    bool isLocalLight = false;
};

class ShellFurVSMShadowCaster {
public:
    virtual ~ShellFurVSMShadowCaster() = default;
    virtual Result<> record(
        Device& device,
        CommandBuffer& commands,
        ResourceRegistry& registry,
        const ShellFurSnapshot& snapshot,
        std::span<const ShellFurVSMShadowFaceTarget> faces,
        uint32_t shadowShellCount,
        float shadowDensityScale,
        std::string& log) = 0;
};

std::unique_ptr<ShellFurVSMShadowCaster> createShellFurVSMShadowCaster();

std::unique_ptr<RenderGraphPass> createClearColorPass();
std::unique_ptr<RenderGraphPass> createLightGridDebugPass();
std::unique_ptr<RenderGraphPass> createCopyColorPass();
std::unique_ptr<RenderGraphPass> createFinalBlitPass();
std::unique_ptr<RenderGraphPass> createColorGradingLUTPass();
std::unique_ptr<RenderGraphPass> createVolumetricCloudViewPass();
std::unique_ptr<RenderGraphPass> createVolumetricFogPass();
std::unique_ptr<RenderGraphPass> createLumenTranslucencyVolumePass();
std::unique_ptr<RenderGraphPass> createVolumetricFogCompositePass();
std::unique_ptr<RenderGraphPass> createMeshDistanceFieldDebugPass();
std::unique_ptr<RenderGraphPass> createGlobalDistanceFieldPass();
std::unique_ptr<RenderGraphPass> createGlobalDistanceFieldDebugPass();
std::unique_ptr<RenderGraphPass> createGlobalDistanceFieldPagesPass();
std::unique_ptr<RenderGraphPass> createGlobalDistanceFieldPagesDebugPass();
std::unique_ptr<RenderGraphPass> createLumenSurfaceCachePass();
std::unique_ptr<RenderGraphPass> createLumenRadiosityPass();
std::unique_ptr<RenderGraphPass> createLumenRadianceCachePass();
std::unique_ptr<RenderGraphPass> createLumenGlobalTracingPass();
std::unique_ptr<RenderGraphPass> createLumenReflectionPass();
std::unique_ptr<RenderGraphPass> createLumenReflectionCompositePass();
std::unique_ptr<RenderGraphPass> createLumenScreenProbeGatherPass();
std::unique_ptr<RenderGraphPass> createLumenReSTIRGatherPass();
std::unique_ptr<RenderGraphPass> createLumenScreenProbePlacementPass();
std::unique_ptr<RenderGraphPass> createLumenScreenTraceSetupPass();
std::unique_ptr<RenderGraphPass> createLumenTemporalGatherPass();
std::unique_ptr<RenderGraphPass> createLumenShortRangeAOPass();
std::unique_ptr<RenderGraphPass> createScreenSpaceDiffuseGIPass();
std::unique_ptr<RenderGraphPass> createLumenSceneVisualizePass();
std::unique_ptr<RenderGraphPass> createLumenProbeVisualizePass();
std::unique_ptr<RenderGraphPass> createGroomDeformScalpPass();
std::unique_ptr<RenderGraphPass> createGroomSimulateGuidesPass();
std::unique_ptr<RenderGraphPass> createGroomInterpolateStrandsPass();
std::unique_ptr<RenderGraphPass> createStrandVisibilityPass();
std::unique_ptr<RenderGraphPass> createStrandLightingPass();
std::unique_ptr<RenderGraphPass> createStrandTemporalResolvePass();
std::unique_ptr<RenderGraphPass> createScreenSpaceSubsurfacePass();
std::unique_ptr<RenderGraphPass> createToonFaceCompositePass();
std::unique_ptr<RenderGraphPass> createStylizedOutlinePass();
std::unique_ptr<RenderGraphPass> createShellFurVisibilityPass();
std::unique_ptr<RenderGraphPass> createShellFurLightingPass();
std::unique_ptr<RenderGraphPass> createShellFurBlendPass();
std::unique_ptr<RenderGraphPass> createVisibilityBufferMaterialPass();
std::unique_ptr<RenderGraphPass> createAutoExposurePass();
std::unique_ptr<RenderGraphPass> createDepthOfFieldPass();
std::unique_ptr<RenderGraphPass> createSunLensFlarePass();
std::unique_ptr<RenderGraphPass> createSliderDebugPass();
std::unique_ptr<RenderGraphPass> createTriangleRasterPass();
std::unique_ptr<RenderGraphPass> createImageSamplePass();
std::unique_ptr<RenderGraphPass> createBunnyWireframePass();
std::unique_ptr<RenderGraphPass> createSceneMaterialShaderObjectPass();
std::unique_ptr<RenderGraphPass> createSceneMaterialVisualizationPass();
std::unique_ptr<RenderGraphPass> createSceneRayQueryVisualizationPass();
std::unique_ptr<RenderGraphPass> createSceneAccelerationStructurePass();
std::unique_ptr<RenderGraphPass> createVisibilityBufferPass();
std::unique_ptr<RenderGraphPass> createVisibilityBufferDeferredPass();
std::unique_ptr<RenderGraphPass> createScreenSpaceShadowPass();
std::unique_ptr<RenderGraphPass> createVirtualShadowMapPass();
std::unique_ptr<RenderGraphPass> createVirtualShadowMapLightsPass();
std::unique_ptr<RenderGraphPass> createGPUDrivenStreamAssetPass();
std::unique_ptr<RenderGraphPass> createScenePathTracePass();
std::unique_ptr<RenderGraphPass> createSceneRealtimeLightingPass();
std::unique_ptr<RenderGraphPass> createSceneRtxdiPass();
std::unique_ptr<RenderGraphPass> createRtxdiConfidencePass();
std::unique_ptr<RenderGraphPass> createRtxdiCompositePass();
std::unique_ptr<RenderGraphPass> createRtxcrMaterialSamplePass();
std::unique_ptr<RenderGraphPass> createNrdDenoisePass();
std::unique_ptr<RenderGraphPass> createLumenNrdCompositePass();
std::unique_ptr<RenderGraphPass> createStreamlineDlssSrPass();
std::unique_ptr<RenderGraphPass> createStreamlineDlssRrPass();
std::unique_ptr<RenderGraphPass> createDlssNrPass();
std::unique_ptr<RenderGraphPass> createTemporalAAPass();
std::unique_ptr<RenderGraphPass> createRenderGraphBufferWritePass();
std::unique_ptr<RenderGraphPass> createRenderGraphBufferCopyPass();

} // namespace builtin_pass
} // namespace metallic::render
