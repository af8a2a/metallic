#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"

namespace metallic::render {

void registerBuiltInRenderGraphPasses()
{
    static bool registered = false;
    if (registered) {
        return;
    }
    registered = true;
    registerRenderGraphPassType("GroomDeformScalpPass",
        "GPU real-time scalp mesh deformation driving .mgrm v2 triangle-bound guide and render strand roots",
        []() { return builtin_pass::createGroomDeformScalpPass(); });
    registerRenderGraphPassType("GroomSimulateGuidesPass",
        "Substepped GPU XPBD Guide Curve physics solver with distance, bending, and capsule collision constraints",
        []() { return builtin_pass::createGroomSimulateGuidesPass(); });
    registerRenderGraphPassType("GroomInterpolateStrandsPass",
        "Real-time GPU 3-guide strand interpolation producing double-buffered Hot+Cold segments and motion",
        []() { return builtin_pass::createGroomInterpolateStrandsPass(); });
    registerRenderGraphPassType("StrandVisibilityPass", "Native variable-radius strands with bounded layered coverage and overflow diagnostics",
        []() { return builtin_pass::createStrandVisibilityPass(); });
    registerRenderGraphPassType("StrandLightingPass", "Fiber material evaluation and front-to-back strand compositing",
        []() { return builtin_pass::createStrandLightingPass(); });
    registerRenderGraphPassType("StrandTemporalResolvePass",
        "Hair-aware Temporal AA and post-TAA/DLSS premultiplied flyaway fringe composite",
        []() { return builtin_pass::createStrandTemporalResolvePass(); });
    registerRenderGraphPassType("ScreenSpaceSubsurfacePass",
        "Separable Christensen-Burley screen-space skin SSS with pre-SSS hair DOM shadow and opaqueDomDepth backlit translucency",
        []() { return builtin_pass::createScreenSpaceSubsurfacePass(); });
    registerRenderGraphPassType("ToonFaceCompositePass",
        "Stylized PBR-Toon face-only bangs depth-offset shadow and near-depth-gated eye/eyebrow/eyelash see-through composite",
        []() { return builtin_pass::createToonFaceCompositePass(); });
    registerRenderGraphPassType("StylizedOutlinePass",
        "Distance-adaptive VBuffer depth/normal/outlineGroup chromatic stylized ink outline pass",
        []() { return builtin_pass::createStylizedOutlinePass(); });
    registerRenderGraphPassType("ShellFurVisibilityPass",
        "Task/Mesh Shader shell-fur extrusion with welded smooth normals, micro-parallax, and stochastic Early-Z Fur V-Buffer",
        []() { return builtin_pass::createShellFurVisibilityPass(); });
    registerRenderGraphPassType("ShellFurLightingPass",
        "O(1) deferred shell-fur physical lighting (RTXCR FarField / Kajiya-Kay+Fuzz, VSM, Lumen GI) and DLSS depth/motion export",
        []() { return builtin_pass::createShellFurLightingPass(); });
    registerRenderGraphPassType("ShellFurBlendPass",
        "Hardware premultiplied alpha-blended back-to-front shell-fur pass using RHI ColorBlendState",
        []() { return builtin_pass::createShellFurBlendPass(); });

    registerRenderGraphPassType(
        "LightGridDebugPass",
        "Visualize clustered light coverage, depth slices and list overflow with an asset-free test bench",
        []() { return builtin_pass::createLightGridDebugPass(); });
    registerRenderGraphPassType(
        "ClearColorPass",
        "Clear a color texture",
        []() { return builtin_pass::createClearColorPass(); });
    registerRenderGraphPassType(
        "CopyColorPass",
        "Copy a color texture",
        []() { return builtin_pass::createCopyColorPass(); });
    registerRenderGraphPassType(
        "AutoExposurePass",
        "Histogram EV100 exposure, temporal eye adaptation and HDR tone mapping",
        []() { return builtin_pass::createAutoExposurePass(); });
    registerRenderGraphPassType(
        "DepthOfFieldPass",
        "Physical thin-lens cinematic Depth of Field with hair/OIT depth separation and halo-free bokeh",
        []() { return builtin_pass::createDepthOfFieldPass(); });
    registerRenderGraphPassType(
        "SunLensFlarePass",
        "Composite data-driven bokeh ghosts from the visible solar disk",
        []() { return builtin_pass::createSunLensFlarePass(); });
    registerRenderGraphPassType(
        "SliderDebugPass",
        "Reveal two pixel-aligned color paths with an interactive divider, preserving HDR",
        []() { return builtin_pass::createSliderDebugPass(); });
    registerRenderGraphPassType(
        "FinalBlitPass",
        "Present a color texture; show a UV gradient when no usable source is connected",
        []() { return builtin_pass::createFinalBlitPass(); });
    registerRenderGraphPassType("ColorGradingLUTPass",
        "Compose ACES 2.0, grading and custom LUTs into a scene-linear-input 3D display LUT",
        []() { return builtin_pass::createColorGradingLUTPass(); });
    registerRenderGraphPassType("LumenTranslucencyVolumePass", "Trace Surface Cache and sky radiance into view-aligned GI probes",
        []() { return builtin_pass::createLumenTranslucencyVolumePass(); });
    registerRenderGraphPassType("VolumetricCloudViewPass", "Trace full-resolution clouds against the raster depth and composite scene-linear light",
        []() { return builtin_pass::createVolumetricCloudViewPass(); });
    registerRenderGraphPassType("VolumetricFogPass", "Scatter and integrate directional lighting in a camera froxel volume",
        []() { return builtin_pass::createVolumetricFogPass(); });
    registerRenderGraphPassType("VolumetricFogCompositePass", "Apply integrated fog at the opaque surface or sky depth",
        []() { return builtin_pass::createVolumetricFogCompositePass(); });
    registerRenderGraphPassType("MeshDistanceFieldDebugPass", "Trace shared object-space mesh distance fields",
        []() { return builtin_pass::createMeshDistanceFieldDebugPass(); });
    registerRenderGraphPassType("GlobalDistanceFieldPass", "Compose mesh distance fields into a bounded world-space volume",
        []() { return builtin_pass::createGlobalDistanceFieldPass(); });
    registerRenderGraphPassType("GlobalDistanceFieldDebugPass", "Trace and visualize a bounded global distance field",
        []() { return builtin_pass::createGlobalDistanceFieldDebugPass(); });
    registerRenderGraphPassType("GlobalDistanceFieldPagesPass", "Compose a bounded global distance field into sparse pages",
        []() { return builtin_pass::createGlobalDistanceFieldPagesPass(); });
    registerRenderGraphPassType("GlobalDistanceFieldPagesDebugPass", "Trace a sparse global distance field",
        []() { return builtin_pass::createGlobalDistanceFieldPagesDebugPass(); });
    registerRenderGraphPassType("LumenSurfaceCachePass", "Capture Mesh Cards into a low-resolution Surface Cache",
        []() { return builtin_pass::createLumenSurfaceCachePass(); });
    registerRenderGraphPassType("LumenRadiosityPass", "Update Surface Cache lighting with multi-bounce card feedback",
        []() { return builtin_pass::createLumenRadiosityPass(); });
    registerRenderGraphPassType("LumenRadianceCachePass", "Update persistent clipmaps of directional world probe radiance",
        []() { return builtin_pass::createLumenRadianceCachePass(); });
    registerRenderGraphPassType("LumenGlobalTracingPass", "Trace fixed world rays against the GDF and sample Surface Cache radiance",
        []() { return builtin_pass::createLumenGlobalTracingPass(); });
    registerRenderGraphPassType("LumenReflectionPass", "Trace opaque mirror and rough reflections against the GDF",
        []() { return builtin_pass::createLumenReflectionPass(); });
    registerRenderGraphPassType("LumenReflectionCompositePass", "Composite resolved Lumen reflections over diffuse lighting",
        []() { return builtin_pass::createLumenReflectionCompositePass(); });
    registerRenderGraphPassType("LumenScreenProbeGatherPass", "Gather single-bounce Surface Cache lighting for visible diffuse receivers",
        []() { return builtin_pass::createLumenScreenProbeGatherPass(); });
    registerRenderGraphPassType("LumenReSTIRGatherPass", "Gather hardware ray-traced Surface Cache lighting via Inline RayQuery and ReSTIR GI",
        []() { return builtin_pass::createLumenReSTIRGatherPass(); });
    registerRenderGraphPassType("LumenScreenProbePlacementPass", "Place a compact screen probe atlas for Final Gather and World Radiance Cache",
        []() { return builtin_pass::createLumenScreenProbePlacementPass(); });
    registerRenderGraphPassType("LumenScreenTraceSetupPass", "Build the current closest depth hierarchy and retain screen trace history",
        []() { return builtin_pass::createLumenScreenTraceSetupPass(); });
    registerRenderGraphPassType("LumenTemporalGatherPass", "Reproject and accumulate Lumen indirect diffuse",
        []() { return builtin_pass::createLumenTemporalGatherPass(); });
    registerRenderGraphPassType("LumenShortRangeAOPass", "Trace screen-space horizons and bent normals for Lumen",
        []() { return builtin_pass::createLumenShortRangeAOPass(); });
    registerRenderGraphPassType("ScreenSpaceDiffuseGIPass",
        "Lightweight half-res 1-bounce screen-space diffuse GI, temporal filter, and bent-normal Short-Range AO composite",
        []() { return builtin_pass::createScreenSpaceDiffuseGIPass(); });
    registerRenderGraphPassType("LumenSceneVisualizePass", "Visualize software Lumen scene geometry and Surface Cache coverage",
        []() { return builtin_pass::createLumenSceneVisualizePass(); });
    registerRenderGraphPassType("LumenProbeVisualizePass", "Visualize Lumen screen probes, ray sources and temporal history",
        []() { return builtin_pass::createLumenProbeVisualizePass(); });
    registerRenderGraphPassType("VisibilityBufferMaterialPass", "Resolve unified visibility using scalar materials without RTAS",
        []() { return builtin_pass::createVisibilityBufferMaterialPass(); });
    registerRenderGraphPassType(
        "TriangleRasterPass",
        "Rasterize the built-in triangle shader",
        []() { return builtin_pass::createTriangleRasterPass(); });
    registerRenderGraphPassType(
        "ImageSamplePass",
        "Draw a fullscreen sampled image",
        []() { return builtin_pass::createImageSamplePass(); });
    registerRenderGraphPassType(
        "BunnyWireframePass",
        "Draw the Stanford Bunny glTF as a barycentric wireframe",
        []() { return builtin_pass::createBunnyWireframePass(); });
    registerRenderGraphPassType(
        "SceneMaterialShaderObjectPass",
        "Draw glTF material colors with VK_EXT_shader_object",
        []() { return builtin_pass::createSceneMaterialShaderObjectPass(); });
    registerRenderGraphPassType(
        "SceneMaterialVisualizationPass",
        "Visualize glTF material parameters with RayQuery",
        []() { return builtin_pass::createSceneMaterialVisualizationPass(); });
    registerRenderGraphPassType(
        "SceneAccelerationStructurePass",
        "Build/refit scene TLAS or PTLAS on the preferred compute queue with graph-managed synchronization",
        []() { return builtin_pass::createSceneAccelerationStructurePass(); });
    registerRenderGraphPassType(
        "SceneRayQueryVisualizationPass",
        "Visualize a glTF acceleration structure with RayQuery",
        []() { return builtin_pass::createSceneRayQueryVisualizationPass(); });
    registerRenderGraphPassType(
        "VisibilityBufferPass",
        "Rasterize raw visibility/depth with Wave32 AS/MS culling and optional ID/depth visualization",
        []() { return builtin_pass::createVisibilityBufferPass(); });
    registerRenderGraphPassType(
        "GPUDrivenStreamAssetPass",
        "Stream and visualize meshlet streamasset pages with mesh shaders",
        []() { return builtin_pass::createGPUDrivenStreamAssetPass(); });
    registerRenderGraphPassType(
        "SceneRealtimeLightingPass",
        "Real-time photometric punctual lights, ray-query shadows and SH environment GI",
        []() { return builtin_pass::createSceneRealtimeLightingPass(); });
    registerRenderGraphPassType(
        "RayTracedShadowPass",
        "Trace main-light shadows against the scene TLAS and denoise with NRD SIGMA",
        []() { return builtin_pass::createScreenSpaceShadowPass(); });
    // Saved prototype graphs now execute the same full ray-traced implementation.
    registerRenderGraphPassType(
        "ScreenSpaceShadowPass",
        "Legacy alias for RayTracedShadowPass (full TLAS tracing with NRD SIGMA)",
        []() { return builtin_pass::createScreenSpaceShadowPass(); });
    registerRenderGraphPassType(
        "VirtualShadowMapPass",
        "Experimental single-Sun virtual shadow pages with receiver demand, clipmaps and coarse fallback",
        []() { return builtin_pass::createVirtualShadowMapPass(); });
    registerRenderGraphPassType(
        "VirtualShadowMapLightsPass",
        "Experimental cached Sun, Moon, spot and point shadows with explicit global page admission",
        []() { return builtin_pass::createVirtualShadowMapLightsPass(); });
    registerRenderGraphPassType(
        "VisibilityBufferDeferredPass",
        "Resolve resident VBuffer surfaces with OpenPBR, physical lights, environment reflection and pipeline shadow visibility",
        []() { return builtin_pass::createVisibilityBufferDeferredPass(); });
    registerRenderGraphPassType(
        "ScenePathTracePass",
        "Path trace a glTF scene with RayQuery",
        []() { return builtin_pass::createScenePathTracePass(); });
    registerRenderGraphPassType(
        "SceneRTXDIPass",
        "Render many-light direct illumination with ReSTIR DI reservoir resampling",
        []() { return builtin_pass::createSceneRtxdiPass(); });
    registerRenderGraphPassType(
        "RTXDIConfidencePass",
        "Convert RTXDI temporal lighting gradients into NRD confidence inputs",
        []() { return builtin_pass::createRtxdiConfidencePass(); });
    registerRenderGraphPassType(
        "RTXDICompositePass",
        "Composite NRD-denoised RTXDI diffuse and specular lighting",
        []() { return builtin_pass::createRtxdiCompositePass(); });
    registerRenderGraphPassType(
        "RTXCRMaterialSamplePass",
        "Visualize RTXCR Chiang hair, far-field hair, and subsurface material models",
        []() { return builtin_pass::createRtxcrMaterialSamplePass(); });
    registerRenderGraphPassType(
        "NRDDenoisePass",
        "Denoise connected NRD radiance resources",
        []() { return builtin_pass::createNrdDenoisePass(); });
    registerRenderGraphPassType(
        "LumenNRDCompositePass",
        "Composite NRD RELAX denoised Lumen indirect diffuse and optional rough specular over direct scene color",
        []() { return builtin_pass::createLumenNrdCompositePass(); });
    registerRenderGraphPassType(
        "StreamlineDLSSSRPass",
        "Upscale an HDR color target with NVIDIA DLSS Super Resolution",
        []() { return builtin_pass::createStreamlineDlssSrPass(); });
    registerRenderGraphPassType(
        "StreamlineDLSSRRPass",
        "Denoise a path traced HDR color target with NVIDIA DLSS Ray Reconstruction",
        []() { return builtin_pass::createStreamlineDlssRrPass(); });
    registerRenderGraphPassType(
        "DLSSNRPass",
        "Experimental NVIDIA DLSS Neural Rendering at native resolution",
        []() { return builtin_pass::createDlssNrPass(); });
    registerRenderGraphPassType(
        "TemporalAAPass",
        "Built-in lightweight Temporal AA with 3x3 depth dilation, Catmull-Rom reprojection, and YCoCg variance clipping",
        []() { return builtin_pass::createTemporalAAPass(); });
    registerRenderGraphPassType(
        "RenderGraphBufferWritePass",
        "Write a known byte pattern into a graph buffer",
        []() { return builtin_pass::createRenderGraphBufferWritePass(); });
    registerRenderGraphPassType(
        "RenderGraphBufferCopyPass",
        "Copy a graph buffer through bindless compute",
        []() { return builtin_pass::createRenderGraphBufferCopyPass(); });
}

} // namespace metallic::render
