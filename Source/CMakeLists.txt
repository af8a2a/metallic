include(${CMAKE_SOURCE_DIR}/cmake/SetupGDeflate.cmake)
find_package(slang 2026.18.2 EXACT CONFIG REQUIRED PATHS "${METALLIC_SLANG_ROOT}" NO_DEFAULT_PATH)
include("${CMAKE_SOURCE_DIR}/cmake/ShaderWarmup.cmake")
include("${CMAKE_SOURCE_DIR}/cmake/CPUKernels.cmake")

add_library(MetallicDebugCore STATIC
    Runtime/Debug/DebugTypes.cpp
    Runtime/Debug/DebugEval.cpp
    Runtime/Debug/DebugCore.cpp
    Runtime/Debug/DebugHash.cpp
    Runtime/Debug/ShaderTraceCore.cpp
    Runtime/Debug/DebugAnalysis.cpp
    Runtime/Debug/DebugProbe.cpp
    Runtime/Debug/DebugWatch.cpp
    Runtime/Debug/DebugTransport.cpp
)
target_include_directories(MetallicDebugCore PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_link_libraries(MetallicDebugCore PUBLIC nlohmann_json)
add_executable(MetallicCtl Tools/MetallicCtl.cpp)
target_link_libraries(MetallicCtl PRIVATE MetallicDebugCore)
set_target_properties(MetallicCtl PROPERTIES OUTPUT_NAME metallicctl)
if(WIN32)
    target_compile_definitions(MetallicDebugCore PRIVATE NOMINMAX)
    target_link_libraries(MetallicDebugCore PRIVATE advapi32)
endif()
metallic_enable_unity_build(MetallicDebugCore)

add_library(MetallicRuntimeTask STATIC
    Runtime/Task/TaskSystem.cpp
    Runtime/Task/ParallelFor.cpp
)

target_include_directories(MetallicRuntimeTask PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(MetallicRuntimeTask PUBLIC
    STDEXEC::stdexec
)

if(WIN32)
    target_compile_definitions(MetallicRuntimeTask PRIVATE NOMINMAX)
    target_compile_options(MetallicRuntimeTask PRIVATE /EHsc)
endif()

add_library(MetallicRuntimeRender STATIC
    Runtime/Render/GAPI/Vulkan/VulkanImGuiBackend.cpp
    Runtime/Render/Core/ImGuiDisplayShaders.cpp
    Runtime/Render/Debug/RenderDebug.cpp
    Runtime/Render/Debug/ShaderTraceRuntime.cpp
    Runtime/Render/Debug/WorkControlShaderTrace.cpp
    Runtime/Render/Debug/RenderDebugProviders.cpp
    Runtime/Render/DistanceField/MeshDistanceFieldGPU.cpp
    Runtime/Render/Debug/GPUDebugProbe.cpp
    Runtime/Render/Core/CharacterRigLogicEvaluator.cpp
    Runtime/Render/Core/CharacterOzzRuntime.cpp
    Runtime/Render/Core/ComputeResourceEncoder.cpp
    Runtime/Render/Core/ColorGrading.cpp
    Runtime/Render/Core/ACESTables.cpp
    Runtime/Render/Core/ComputeKernel.cpp
    Runtime/Render/Core/RayTracingKernel.cpp
    Runtime/Render/Core/ShaderRegistry.cpp
    Runtime/Render/Core/NativePipelineCache.cpp
    Runtime/Render/Core/PipelineCreationHistory.cpp
    Runtime/Render/Core/NativeShaderWarmup.cpp
    Runtime/Render/Core/PipelineRecipe.cpp
    Runtime/Render/Core/SamplePipelineCache.cpp
    Runtime/Render/Core/DeferredShaderCacheWriter.cpp
    Runtime/Render/Core/ResourceRegistry.cpp
    Runtime/Render/VisibilityHybridRasterizer.cpp
    Runtime/Render/Shadow/VirtualShadowMapPrototype.cpp
    Runtime/Render/Shadow/VirtualShadowMaps.cpp
    Runtime/Render/Shadow/VirtualShadowMapsBatched.cpp
    Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp
    Runtime/Render/Shadow/VirtualShadowMapsProjection.cpp
    Runtime/Render/Shadow/VirtualShadowMapTemporal.cpp
    Runtime/Render/Shadow/StreamVoxelVSMRasterizer.cpp
    Runtime/Render/Shadow/StreamPatchVSMRasterizer.cpp
    Runtime/Render/Shadow/VirtualShadowMapCasters.cpp
    Runtime/Render/Shadow/VirtualShadowMapLOD.cpp
    Runtime/Render/Shadow/VirtualShadowMapLODStatistics.cpp
    Runtime/Render/MeshletLOD.cpp
    Runtime/Render/MaterialBinning.cpp
    Runtime/Render/StreamSkinning.cpp
    Runtime/Render/StreamAssembly.cpp
    Runtime/Render/StreamVoxel.cpp
    Runtime/Render/ClusterLightGrid.cpp
    Runtime/Render/RealtimeDecals.cpp
    Runtime/Render/Core/RenderFrameContext.cpp
    Runtime/Render/GAPI/CommandSubmission.cpp
    Runtime/Render/Core/RHISmokeTests.cpp
    Runtime/Render/Core/HistoryResources.cpp
    Runtime/Render/ImportanceSampling.cpp
    Runtime/Render/ReGIR.cpp
    Runtime/Render/Streamer/SceneResourceManager.cpp
    Runtime/Render/SceneLightResources.cpp
    Runtime/Render/Environment/AtmosphereResources.cpp
    Runtime/Render/Environment/CloudNeuralResources.cpp
    Runtime/Render/HairNeuralResources.cpp
    Runtime/Render/StrandNeuralOnlineTrainer.cpp
    Runtime/Render/Subsystem/BuiltinRenderSubsystems.cpp
    Runtime/Render/Subsystem/EnvironmentLightingSubsystem.cpp
    Runtime/Render/Subsystem/GPUScene.cpp
    Runtime/Render/Subsystem/GPUSceneSubsystem.cpp
    Runtime/Render/Subsystem/CharacterRigSubsystem.cpp
    Runtime/Render/Subsystem/GroomSubsystem.cpp
    Runtime/Render/Subsystem/ShellFurSubsystem.cpp
    Runtime/Render/Subsystem/RenderSubsystem.cpp
    Runtime/Render/Subsystem/RenderWorld.cpp
    Runtime/Render/Subsystem/TerrainVirtualTextureSubsystem.cpp
    Runtime/Render/Core/RenderView.cpp
    Runtime/Render/Streamer/MeshletStreamCLAS.cpp
    Runtime/Render/Streamer/StreamCLASTessellation.cpp
    Runtime/Render/Streamer/StreamCLASSkinning.cpp
    Runtime/Render/Streamer/StreamAssemblyExpander.cpp
    Runtime/Render/Streamer/StreamAssemblyRayShadow.cpp
    Runtime/Render/Streamer/StreamPatchSplitter.cpp
    Runtime/Render/Streamer/StreamPatchDiceRasterizer.cpp
    Runtime/Render/Streamer/StreamRecomputeTangents.cpp
    Runtime/Render/Streamer/StreamVoxelRasterizer.cpp
    Runtime/Render/Streamer/StreamVoxelRayTracing.cpp
    Runtime/Render/Streamer/StreamCLASTemplateBounds.cpp
    Runtime/Render/Streamer/MeshletStreamCLASPool.cpp
    Runtime/Render/Streamer/MeshletStreamCompactCLASPool.cpp
    Runtime/Render/Streamer/MeshletStreamGPUCLASPool.cpp
    Runtime/Render/Streamer/MeshletStreamInitialLoader.cpp
    Runtime/Render/Streamer/MeshletStreamPageLoader.cpp
    Runtime/Render/Streamer/MeshletStreamResidency.cpp
    Runtime/Render/Streamer/MeshletStreamRuntime.cpp
    Runtime/Render/Streamer/MeshletStreamRuntimePasses.cpp
    Runtime/Render/Streamer/MeshletStreamRuntimeCommands.cpp
    Runtime/Render/Streamer/MeshletStreamRuntimeSync.cpp
    Runtime/Render/GAPI/PipelineCacheFile.cpp
    Runtime/Render/GAPI/ShaderObjectCacheFile.cpp
    Runtime/Render/GAPI/NativeBinaryCacheFile.cpp
    Runtime/Render/GAPI/PipelineStateHash.cpp
    Runtime/Render/GAPI/ShaderSpecialization.cpp
    Runtime/Render/Streamer/UploadStreamer.cpp
    Runtime/Render/RenderSample.cpp
    Runtime/Render/RenderGraph/RenderGraph.cpp
    Runtime/Render/RenderGraph/RenderGraphNode.cpp
    Runtime/Render/RenderGraph/RenderGraphAccessPlan.cpp
    Runtime/Render/RenderGraph/RenderGraphResourceLifecycle.cpp
    Runtime/Render/RenderGraph/RenderGraphResourceAliasPlan.cpp
    Runtime/Render/RenderGraph/RenderGraphTextureAliasPlan.cpp
    Runtime/Render/RenderGraph/RenderGraphComputeStages.cpp
    Runtime/Render/RenderGraph/RenderGraphExecutor.cpp
    Runtime/Render/RenderGraph/RenderGraphExecutorPlanning.cpp
    Runtime/Render/RenderGraph/RenderGraphExecutorRecording.cpp
    Runtime/Render/RenderGraph/RenderGraphExecutorExecution.cpp
    Runtime/Render/RenderGraph/RenderGraphPreviewRenderer.cpp
    Runtime/Render/Streamer/StreamingUploads.cpp
    Runtime/Render/Streamer/StreamerSubsystem.cpp
    Runtime/Render/RenderGraph/NRDRuntime.cpp
    Runtime/Render/ScreenSpaceShadows.cpp
    Runtime/Render/RenderPass/BuiltinRenderPasses.cpp
    Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.cpp
    Runtime/Render/RenderPass/BuiltinPass/BunnyWireframePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/ClearColorPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LightGridDebugPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/CopyColorPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/FinalBlitPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/ColorGradingLUTPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/VolumetricCloudViewPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/VolumetricFogPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LumenTranslucencyVolumePass.cpp
    Runtime/Render/Environment/LocalFogVolumePacking.cpp
    Runtime/Render/RenderPass/BuiltinPass/MeshDistanceFieldDebugPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/GlobalDistanceFieldPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LumenSurfaceCachePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LumenGlobalTracingPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LumenReflectionPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LumenScreenProbeGatherPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LumenScreenProbePlacementPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LumenRadiosityPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LumenRadianceCachePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LumenScreenTraceSetupPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LumenTemporalGatherPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LumenShortRangeAOPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/ScreenSpaceDiffuseGIPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LumenSceneVisualizePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/LumenProbeVisualizePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/VisibilityBufferMaterialPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/AutoExposurePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/DepthOfFieldPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/SunLensFlarePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/SliderDebugPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/ScreenSpaceShadowPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/VirtualShadowMapPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/VirtualShadowMapLightsPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/VisibilityBufferPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/GPUDrivenStreamAssetPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/ImageSamplePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/NRDDenoisePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/RenderGraphBufferPasses.cpp
    Runtime/Render/RenderPass/BuiltinPass/SceneMaterialShaderObjectPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/SceneMaterialVisualizationPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassExecute.cpp
    Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp
    Runtime/Render/RenderPass/BuiltinPass/RTXDIConfidencePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/RTXDICompositePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/RTXCRMaterialSamplePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/GroomSimulationPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/StrandPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/ShellFurPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/SceneRTXDIPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/SceneRayQueryVisualizationPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/SceneAccelerationStructurePass.cpp
    Runtime/Render/RenderPass/BuiltinPass/StreamlineDLSSRRPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/DLSSNRPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/TemporalAAPass.cpp
    Runtime/Render/RenderPass/BuiltinPass/TriangleRasterPass.cpp
    Runtime/Render/Streamer/ScenePathTraceResources.cpp
    Runtime/Render/Material/MaterialRuntime.cpp
    Runtime/Render/Material/RayMaterialQueue.cpp
    Runtime/Render/Material/MaterialExecutable.cpp
    Runtime/Render/Streamer/Ktx2Texture.cpp
    Runtime/Render/Profiling/NsightAftermath.cpp
    Runtime/Render/Profiling/NsightGraphicsCapture.cpp
    Runtime/Render/Profiling/RHIProfiling.cpp
    Runtime/Render/Profiling/CPUThreadProfile.cpp
    Runtime/Render/GAPI/Vulkan/VulkanTooling.cpp
    Runtime/Render/GAPI/Vulkan/VulkanReplayEvidence.cpp
    Runtime/Render/Profiling/PacingTrace.cpp
    Runtime/Render/Profiling/NvPerf.cpp
    Runtime/Render/Profiling/WorkControlReplay.cpp
    Runtime/Render/Profiling/TracyProfiler.cpp
    Runtime/Render/GAPI/Vulkan/VulkanSynchronization.cpp
    Runtime/Render/GAPI/Vulkan/VulkanTrace.cpp
    Runtime/Render/GAPI/Vulkan/VulkanAftermath.cpp
    Runtime/Render/GAPI/Vulkan/VulkanNvPerf.cpp
    Runtime/Render/GAPI/Vulkan/VulkanNsightCapture.cpp
    Runtime/Render/GAPI/Vulkan/VulkanRHI.cpp
    Runtime/Render/GAPI/Vulkan/VulkanRHIResources.cpp
    Runtime/Render/GAPI/Vulkan/VulkanRHICommandBuffer.cpp
    Runtime/Render/GAPI/Vulkan/VulkanRHIRayTracing.cpp
    Runtime/Render/GAPI/Vulkan/VulkanRHIPipelines.cpp
    Runtime/Render/GAPI/Vulkan/VulkanResult.cpp
    Runtime/Render/GAPI/Vulkan/VulkanDeviceProperties.cpp
    Runtime/Render/GAPI/Vulkan/VulkanShaderPrintf.cpp
    Runtime/Render/GAPI/Vulkan/VulkanGeneratedCommands.cpp
    Runtime/Render/GAPI/Vulkan/VulkanStreamline.cpp
    Runtime/Render/GAPI/Vulkan/VulkanDLSSNR.cpp
)

target_include_directories(MetallicRuntimeRender PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_include_directories(MetallicRuntimeRender BEFORE PRIVATE
    "${METALLIC_SLANG_ROOT}/include"
)
set_property(TARGET MetallicRuntimeRender PROPERTY NO_SYSTEM_FROM_IMPORTED ON)

target_include_directories(MetallicRuntimeRender SYSTEM PRIVATE
    "${CMAKE_SOURCE_DIR}/External/openpbr-bsdf"
    "${CMAKE_SOURCE_DIR}/External/stb"
    "${CMAKE_SOURCE_DIR}/External/VulkanMemoryAllocator/include"
)

target_link_libraries(MetallicRuntimeRender PUBLIC
    MetallicDebugCore
    MetallicRuntimeTask
    metallic::volk
    metallic::sdl3
    metallic::aftermath
    metallic::nsight_events
    metallic::dlss_nr
    nlohmann_json
    MetallicShaderCompilerShared
    slang::slang
    spdlog::spdlog
)

include("${CMAKE_SOURCE_DIR}/cmake/Zstd.cmake")
target_link_libraries(MetallicRuntimeRender PRIVATE
    imgui
    libzstd_static
    metallic::nsight_graphics_capture
    metallic::nvperf
)

# Link Streamline after imgui (which pulls metallic::volk) so CMake never
# orders sl.interposer.lib ahead of volk.lib on Windows; otherwise Streamline's
# Vulkan export thunks in .text shadow volk's writable function pointers and
# volkInitialize faults with 0xc0000005.
target_link_libraries(MetallicRuntimeRender PUBLIC
    metallic::streamline
)

if(METALLIC_ENABLE_TRACY AND TRACY_ENABLE)
    target_link_libraries(MetallicRuntimeRender PUBLIC Tracy::TracyClient)
    target_compile_definitions(MetallicRuntimeRender PUBLIC METALLIC_HAS_TRACY=1)
else()
    target_compile_definitions(MetallicRuntimeRender PUBLIC METALLIC_HAS_TRACY=0)
endif()

if(TARGET RigLogic::riglogic4)
    target_link_libraries(MetallicRuntimeRender PRIVATE RigLogic::riglogic4)
    target_compile_definitions(MetallicRuntimeRender PUBLIC METALLIC_HAS_OPENRIGLOGIC=1)
else()
    target_compile_definitions(MetallicRuntimeRender PUBLIC METALLIC_HAS_OPENRIGLOGIC=0)
endif()

if(TARGET ozz_animation_offline AND TARGET ozz_animation AND TARGET ozz_base)
    target_link_libraries(MetallicRuntimeRender PRIVATE ozz_animation_offline ozz_animation ozz_base)
    target_compile_definitions(MetallicRuntimeRender PUBLIC METALLIC_HAS_OZZ_ANIMATION=1)
else()
    target_compile_definitions(MetallicRuntimeRender PUBLIC METALLIC_HAS_OZZ_ANIMATION=0)
endif()

# Reserved NTC resource preparation is opt-in and has no ordinary renderer callers.
if(TARGET libntc)
    add_library(MetallicReservedNTC STATIC EXCLUDE_FROM_ALL
        Runtime/Render/NeuralTextureResources.cpp)
    target_link_libraries(MetallicReservedNTC PUBLIC MetallicRuntimeRender PRIVATE libntc)
    target_compile_definitions(MetallicReservedNTC PRIVATE METALLIC_HAS_NTC=1)
endif()

if(METALLIC_ENABLE_NRD)
    target_sources(MetallicRuntimeRender PRIVATE
        Runtime/Render/Denoising/NRDPlan.cpp
        Runtime/Render/Denoising/NRDReblur.cpp
        Runtime/Render/Denoising/NRDRelax.cpp
        Runtime/Render/Denoising/NRDReference.cpp
        Runtime/Render/Denoising/NRDSigma.cpp
    )
    target_link_libraries(MetallicRuntimeRender PRIVATE MathLib)
    target_include_directories(MetallicRuntimeRender PRIVATE "${CMAKE_SOURCE_DIR}")
    target_compile_definitions(MetallicRuntimeRender PUBLIC METALLIC_HAS_NRD=1)
else()
    target_compile_definitions(MetallicRuntimeRender PUBLIC METALLIC_HAS_NRD=0)
endif()

target_compile_definitions(MetallicRuntimeRender PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
set_property(SOURCE Runtime/Render/RenderSample.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    "METALLIC_ANCIENT_RIFT_VALLEY_4X4_DIRECTORY=\"${METALLIC_ANCIENT_RIFT_VALLEY_4X4_DIRECTORY}\"")

if(METALLIC_RTXCR_MATERIAL_ROOT)
    target_compile_definitions(MetallicRuntimeRender PUBLIC
        METALLIC_HAS_RTXCR=1
        METALLIC_RTXCR_SHADER_INCLUDE_DIR="${METALLIC_RTXCR_SHADER_INCLUDE_DIR}"
    )
else()
    target_compile_definitions(MetallicRuntimeRender PUBLIC
        METALLIC_HAS_RTXCR=0
        METALLIC_RTXCR_SHADER_INCLUDE_DIR=""
    )
endif()

if(METALLIC_RTXCR_GEOMETRY_ROOT)
    target_compile_definitions(MetallicRuntimeRender PUBLIC
        METALLIC_HAS_RTXCR_GEOMETRY=1
        METALLIC_RTXCR_GEOMETRY_SHADER_INCLUDE_DIR="${METALLIC_RTXCR_GEOMETRY_SHADER_INCLUDE_DIR}"
    )
else()
    target_compile_definitions(MetallicRuntimeRender PUBLIC
        METALLIC_HAS_RTXCR_GEOMETRY=0
        METALLIC_RTXCR_GEOMETRY_SHADER_INCLUDE_DIR=""
    )
endif()

if(METALLIC_RTXCR_ASSETS_ROOT)
    target_compile_definitions(MetallicRuntimeRender PUBLIC
        METALLIC_HAS_RTXCR_ASSETS=1
        METALLIC_RTXCR_ASSETS_ROOT="${METALLIC_RTXCR_ASSETS_ROOT}"
    )
else()
    target_compile_definitions(MetallicRuntimeRender PUBLIC
        METALLIC_HAS_RTXCR_ASSETS=0
        METALLIC_RTXCR_ASSETS_ROOT=""
    )
endif()

if(WIN32)
    target_compile_definitions(MetallicRuntimeRender PRIVATE NOMINMAX)
    target_link_libraries(MetallicRuntimeRender PRIVATE advapi32)
    target_compile_options(MetallicRuntimeRender PRIVATE /EHsc)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    target_compile_options(MetallicRuntimeRender PRIVATE -Wno-nullability-completeness)
endif()

add_library(MetallicRuntimeScene STATIC
    Runtime/Scene/MeshCards.cpp
    Runtime/Environment/Astronomy.cpp
    Runtime/Material/MaterialAsset.cpp
    Runtime/Material/MaterialGraph.cpp
    Runtime/Material/MaterialSlangFrontend.cpp
    Runtime/Material/MaterialFeatures.cpp
    Runtime/Material/MaterialValueIR.cpp
    Runtime/Material/MaterialClosureIR.cpp
    Runtime/Material/MaterialClosureClassification.cpp
    Runtime/Scene/glTFGPUInstancing.cpp
    Runtime/Scene/GeometryAttributes.cpp
    Runtime/Scene/IESProfile.cpp
    Runtime/Scene/MeshDistanceField.cpp
    Runtime/Scene/MeshletStreamAsset.cpp
    Runtime/Scene/MeshletStreamGPUCodec.cpp
    Runtime/Scene/MeshletStreamReferenceCodec.cpp
    Runtime/Scene/MeshletBuildParallel.cpp
    Runtime/Scene/GroomBuilder.cpp
    Runtime/Scene/Scene.cpp
    Runtime/Scene/SceneDocument.cpp
    Runtime/Scene/StrandAsset.cpp
    Runtime/Scene/USDColorManagement.cpp
    Runtime/Scene/USDGroomImporter.cpp
    Runtime/Scene/SceneGraph.cpp
    Runtime/Scene/SceneLoader.cpp
    Runtime/Scene/ScenePicker.cpp
    Runtime/Scene/TerrainHeightField.cpp
    Runtime/Scene/TinyGLTFImpl.cpp
)
if(METALLIC_ENABLE_OPENUSD)
    target_sources(MetallicRuntimeScene PRIVATE Runtime/Scene/USDSceneImporter.cpp)
    set_source_files_properties(Runtime/Scene/USDSceneImporter.cpp PROPERTIES
        SKIP_UNITY_BUILD_INCLUSION ON
    )
else()
    target_sources(MetallicRuntimeScene PRIVATE Runtime/Scene/USDSceneImporterStub.cpp)
endif()

target_include_directories(MetallicRuntimeScene PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_include_directories(MetallicRuntimeScene SYSTEM PRIVATE
    "${CMAKE_SOURCE_DIR}/External/meshoptimizer/demo"
    "${CMAKE_SOURCE_DIR}/External/stb"
)

target_sources(MetallicRuntimeScene PRIVATE
    Runtime/Render/Environment/OpenEXRDecode.c
)
set_source_files_properties(Runtime/Render/Environment/OpenEXRDecode.c PROPERTIES
    SKIP_UNITY_BUILD_INCLUSION ON
)
if(EXISTS "${CMAKE_SOURCE_DIR}/External/OpenUSD/pxr/imaging/plugin/hioOpenEXR/OpenEXR/OpenEXRCoreUnity.h")
    target_include_directories(MetallicRuntimeScene SYSTEM PRIVATE
        "${CMAKE_SOURCE_DIR}/External/OpenUSD/pxr/imaging/plugin/hioOpenEXR/OpenEXR"
    )
    target_compile_definitions(MetallicRuntimeScene PUBLIC METALLIC_HAS_OPENEXR_CORE=1)
else()
    target_compile_definitions(MetallicRuntimeScene PUBLIC METALLIC_HAS_OPENEXR_CORE=0)
endif()

if(METALLIC_RTXCR_GEOMETRY_ROOT)
    target_include_directories(MetallicRuntimeScene SYSTEM PRIVATE
        "${METALLIC_RTXCR_GEOMETRY_ROOT}/include"
    )
    target_compile_definitions(MetallicRuntimeScene PUBLIC
        METALLIC_HAS_RTXCR_GEOMETRY=1
    )
else()
    target_compile_definitions(MetallicRuntimeScene PUBLIC
        METALLIC_HAS_RTXCR_GEOMETRY=0
    )
endif()

target_compile_definitions(MetallicRuntimeScene PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    METALLIC_RTXCR_ASSETS_ROOT="${METALLIC_RTXCR_ASSETS_ROOT}"
)

target_link_libraries(MetallicRuntimeScene PUBLIC
    MetallicGDeflate
    EnTT::EnTT
    MetallicRuntimeTask
    MathLib
    meshoptimizer
    nlohmann_json
    spdlog::spdlog
    tinygltf
    metallic::openusd
)

if(WIN32)
    target_compile_definitions(MetallicRuntimeScene PRIVATE NOMINMAX)
endif()

if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU" AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    target_compile_options(MetallicRuntimeScene PUBLIC -msse3)
endif()

target_link_libraries(MetallicRuntimeRender PUBLIC
    MetallicRuntimeScene
)

metallic_enable_stable_pch(MetallicRuntimeScene)
metallic_enable_stable_pch(MetallicRuntimeRender)

set_source_files_properties(
    Runtime/Scene/Scene.cpp
    Runtime/Scene/SceneLoader.cpp
    Runtime/Scene/TinyGLTFImpl.cpp
    Runtime/Scene/MeshletStreamAsset.cpp
    Runtime/Scene/SceneDocument.cpp
    Runtime/Render/GAPI/Vulkan/VulkanRHI.cpp
    Runtime/Render/Core/ColorGrading.cpp
    Runtime/Render/Streamer/ScenePathTraceResources.cpp
    Runtime/Render/Subsystem/CharacterRigSubsystem.cpp
    Runtime/Render/Subsystem/EnvironmentLightingSubsystem.cpp
    Runtime/Render/Subsystem/ShellFurSubsystem.cpp
    Runtime/Render/RenderSample.cpp
    Runtime/Render/RenderPass/BuiltinPass/VisibilityBufferPass.cpp
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON
)
metallic_enable_unity_build(MetallicRuntimeScene)
metallic_enable_unity_build(MetallicRuntimeRender)

# CPU-only offline cooker. Avoids editor/Vulkan/RTAS startup and can be built
# independently while processing assets larger than resident scene memory.
add_executable(MetallicMeshletCook Tools/MeshletCookMain.cpp)
add_executable(MetallicMeshletTranscode Tools/MeshletTranscodeMain.cpp)
target_link_libraries(MetallicMeshletTranscode PRIVATE MetallicRuntimeScene)
metallic_copy_openusd_runtime(MetallicMeshletTranscode)
metallic_copy_spdlog_runtime(MetallicMeshletTranscode)
target_link_libraries(MetallicMeshletCook PRIVATE MetallicRuntimeScene)
if(WIN32)
    target_compile_definitions(MetallicMeshletCook PRIVATE NOMINMAX)
    target_link_libraries(MetallicMeshletCook PRIVATE Psapi)
endif()
metallic_copy_openusd_runtime(MetallicMeshletCook)
metallic_copy_spdlog_runtime(MetallicMeshletCook)

set(METALLIC_EMBREE_ROOT "" CACHE PATH "Embree 4.3.3 SDK root for the offline mesh distance field and card bakers")
if(METALLIC_EMBREE_ROOT)
    find_path(METALLIC_EMBREE_INCLUDE_DIR embree4/rtcore.h REQUIRED NO_CACHE NO_DEFAULT_PATH
        PATHS "${METALLIC_EMBREE_ROOT}/include")
    find_library(METALLIC_EMBREE_LIBRARY embree4 REQUIRED NO_CACHE NO_DEFAULT_PATH
        PATHS "${METALLIC_EMBREE_ROOT}/lib" "${METALLIC_EMBREE_ROOT}/VS2015/x64/lib")
    add_executable(MetallicMeshDistanceFieldBake
        Tools/MeshDistanceFieldBakeMain.cpp
        Runtime/Scene/MeshDistanceFieldBake.cpp
    )
    add_executable(MetallicMeshCardsBake
        Tools/MeshCardsBakeMain.cpp
        Runtime/Scene/MeshCardsBake.cpp
    )
    if(WIN32)
        find_file(METALLIC_EMBREE_RUNTIME embree4.dll REQUIRED NO_CACHE NO_DEFAULT_PATH
            PATHS "${METALLIC_EMBREE_ROOT}/bin" "${METALLIC_EMBREE_ROOT}/VS2015/x64/bin")
    endif()
    foreach(baker MetallicMeshDistanceFieldBake MetallicMeshCardsBake)
        target_include_directories(${baker} SYSTEM PRIVATE "${METALLIC_EMBREE_INCLUDE_DIR}")
        target_link_libraries(${baker} PRIVATE MetallicRuntimeScene "${METALLIC_EMBREE_LIBRARY}")
        if(WIN32)
            target_compile_definitions(${baker} PRIVATE NOMINMAX)
            add_custom_command(TARGET ${baker} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different "${METALLIC_EMBREE_RUNTIME}" "$<TARGET_FILE_DIR:${baker}>"
                VERBATIM)
        endif()
        metallic_copy_openusd_runtime(${baker})
        metallic_copy_spdlog_runtime(${baker})
    endforeach()
endif()

# Resident cache migration keeps the MTLMSHLT payload separate from meshstream.
add_executable(MetallicResidentMeshletCook Tools/MeshletResidentCookMain.cpp)
target_link_libraries(MetallicResidentMeshletCook PRIVATE MetallicRuntimeScene)
target_compile_definitions(MetallicResidentMeshletCook PRIVATE
    METALLIC_ASSET_ROOT="${PROJECT_SOURCE_DIR}/Asset")
if(WIN32)
    target_compile_definitions(MetallicResidentMeshletCook PRIVATE NOMINMAX)
endif()
metallic_copy_openusd_runtime(MetallicResidentMeshletCook)
metallic_copy_spdlog_runtime(MetallicResidentMeshletCook)

# CPU measurements stay outside default editor/sample builds.
add_subdirectory("${CMAKE_SOURCE_DIR}/Tools/CPUJobs" "${CMAKE_BINARY_DIR}/cpu-jobs" EXCLUDE_FROM_ALL)

# Keep shader symbols independent of opt-in Nsight capture injection.
add_executable(MetallicMaterialCompile EXCLUDE_FROM_ALL Tools/MaterialCompileMain.cpp)
target_link_libraries(MetallicMaterialCompile PRIVATE MetallicRuntimeScene)
metallic_copy_openusd_runtime(MetallicMaterialCompile)
metallic_copy_spdlog_runtime(MetallicMaterialCompile)

set_property(SOURCE Editor/EditorApplication.cpp APPEND PROPERTY COMPILE_DEFINITIONS
    METALLIC_DEFAULT_SHADER_CAPTURE_SYMBOLS=$<CONFIG:RelWithDebInfo>
)

set(METALLIC_EDITOR_SOURCES
    Editor/EditorApplication.cpp
    Editor/EditorApplicationPanels.cpp
    Editor/EditorApplicationScene.cpp
    Editor/EditorApplicationViewport.cpp
    Editor/EditorApplicationRenderGraph.cpp
    Editor/EditorApplicationSmokeTests.cpp
    Editor/EditorFullRoamBenchmark.cpp
    Editor/EditorCPUJobBenchmark.cpp
    Editor/EditorRasterComparison.cpp
    Editor/EditorMaterialInspector.cpp
    Editor/EditorMaterialInspectorSmoke.cpp
    Editor/EditorShellFurInspector.cpp
    Editor/EditorMaterialGraph.cpp
    Editor/EditorMaterialGraphSmoke.cpp
    Editor/EditorSliderDebug.cpp
    Editor/EditorStreamlineDebug.cpp
    Editor/EditorDebugControlPanel.cpp
    Editor/EditorProfiler.cpp
    Editor/EditorRenderGraphViewer.cpp
    Editor/EditorResourceInspector.cpp
    Editor/EditorResourceInspectorSmoke.cpp
    Editor/NVMLMonitor.cpp
)

add_library(MetallicEditor STATIC
    ${METALLIC_EDITOR_SOURCES}
)

target_include_directories(MetallicEditor PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(MetallicEditor PUBLIC
    imgui
    imguizmo::imguizmo
    imnodes
    metallic::sdl3
    MetallicRuntimeRender
    MetallicRuntimeScene
)

target_compile_definitions(MetallicEditor PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

if(WIN32)
    target_compile_definitions(MetallicEditor PRIVATE NOMINMAX)
    target_compile_options(MetallicEditor PRIVATE /EHsc)
    target_sources(MetallicEditor PRIVATE Editor/WindowsDisplayLuminance.cpp)
    set_source_files_properties(Editor/WindowsDisplayLuminance.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    target_link_libraries(MetallicEditor PRIVATE Comdlg32 dxgi)
endif()

metallic_enable_stable_pch(MetallicEditor)
set_source_files_properties(
    Editor/EditorApplication.cpp
    Editor/EditorApplicationPanels.cpp
    Editor/EditorApplicationScene.cpp
    Editor/EditorApplicationViewport.cpp
    Editor/NVMLMonitor.cpp
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON
)
metallic_enable_unity_build(MetallicEditor)

if(WIN32)
    file(GLOB METALLIC_SLANG_RUNTIME_DLLS "${METALLIC_SLANG_ROOT}/bin/*.dll")
endif()

function(metallic_copy_win32_render_runtime target_name)
    if(NOT WIN32)
        return()
    endif()

    set(_runtime_files ${METALLIC_SLANG_RUNTIME_DLLS})
    if(TARGET SDL3-shared)
        list(APPEND _runtime_files "$<TARGET_FILE:SDL3-shared>")
    elseif(TARGET SDL3::SDL3-shared)
        list(APPEND _runtime_files "$<TARGET_FILE:SDL3::SDL3-shared>")
    endif()
    if(_runtime_files)
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${_runtime_files}
                "$<TARGET_FILE_DIR:${target_name}>"
            VERBATIM
        )
    endif()

    metallic_copy_streamline_runtime(${target_name})
    metallic_copy_dlss_nr_runtime(${target_name})
    metallic_copy_aftermath_runtime(${target_name})
endfunction()

if(WIN32 AND METALLIC_HAS_NSIGHT_GRAPHICS_CAPTURE)
    add_executable(MetallicNsightReplay Tools/NsightReplayMain.cpp)
    target_include_directories(MetallicNsightReplay PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_definitions(MetallicNsightReplay PRIVATE NOMINMAX)
endif()

add_executable(Metallic
    Main.cpp
)

target_include_directories(Metallic PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}"
)

target_link_libraries(Metallic PRIVATE
    MetallicEditor
)

target_compile_definitions(Metallic PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

if(WIN32)
    target_compile_definitions(Metallic PRIVATE NOMINMAX)
    target_compile_options(Metallic PRIVATE /EHsc)
    metallic_copy_win32_render_runtime(Metallic)
endif()
metallic_copy_openusd_runtime(Metallic)
metallic_copy_spdlog_runtime(Metallic)

set_property(GLOBAL PROPERTY USE_FOLDERS ON)
if(TARGET MetallicNsightReplay)
    add_dependencies(Metallic MetallicNsightReplay)
endif()

function(configure_metallic_editor_sample target_name)
    if(TARGET MetallicNsightReplay)
        add_dependencies(${target_name} MetallicNsightReplay)
    endif()
    target_include_directories(${target_name} PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}"
    )

    target_link_libraries(${target_name} PRIVATE
        imgui
        imguizmo::imguizmo
        imnodes
        metallic::sdl3
        MetallicRuntimeRender
        MetallicRuntimeScene
    )

    target_compile_definitions(${target_name} PRIVATE
        PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    )

    set_target_properties(${target_name} PROPERTIES FOLDER "Samples")

    if(WIN32)
        target_compile_definitions(${target_name} PRIVATE NOMINMAX)
        target_link_libraries(${target_name} PRIVATE Comdlg32)
        metallic_copy_win32_render_runtime(${target_name})
    endif()
    metallic_copy_openusd_runtime(${target_name})
    metallic_copy_spdlog_runtime(${target_name})
endfunction()

# Explicit image baseline capture. Keep it out of default and editor builds.
add_executable(MetallicCornellBoxGIBaseline EXCLUDE_FROM_ALL Tools/CornellBoxGIBaseline.cpp)
configure_metallic_editor_sample(MetallicCornellBoxGIBaseline)
if(MSVC)
    target_compile_options(MetallicCornellBoxGIBaseline PRIVATE /EHsc)
endif()

option(METALLIC_BUILD_CPU_JOB_PRODUCTION_BENCHMARKS "Build the legacy-adapter production editor A/B control" OFF)
if(METALLIC_BUILD_CPU_JOB_PRODUCTION_BENCHMARKS)
    add_executable(MetallicCPUJobsLegacy EXCLUDE_FROM_ALL Main.cpp
        "${CMAKE_SOURCE_DIR}/Tools/CPUJobs/LegacyMeshletSceneAdapter.cpp")
    target_link_libraries(MetallicCPUJobsLegacy PRIVATE MetallicEditor)
    configure_metallic_editor_sample(MetallicCPUJobsLegacy)
    target_compile_options(MetallicCPUJobsLegacy PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>)
    add_executable(MetallicMeshletCookLegacy EXCLUDE_FROM_ALL Tools/MeshletCookMain.cpp
        "${CMAKE_SOURCE_DIR}/Tools/CPUJobs/LegacyMeshletSceneAdapter.cpp")
    target_link_libraries(MetallicMeshletCookLegacy PRIVATE MetallicRuntimeScene)
    if(WIN32)
        target_compile_definitions(MetallicMeshletCookLegacy PRIVATE NOMINMAX)
        target_compile_options(MetallicMeshletCookLegacy PRIVATE /EHsc)
        target_link_libraries(MetallicMeshletCookLegacy PRIVATE Psapi)
    endif()
    metallic_copy_openusd_runtime(MetallicMeshletCookLegacy)
    metallic_copy_spdlog_runtime(MetallicMeshletCookLegacy)
endif()

add_executable(MetallicMaterialVisualizationSample
    Samples/MaterialVisualizationSampleMain.cpp
)
target_link_libraries(MetallicMaterialVisualizationSample PRIVATE MetallicEditor)
configure_metallic_editor_sample(MetallicMaterialVisualizationSample)

add_executable(LookDev
    LookDev/LookDevMain.cpp
)
target_link_libraries(LookDev PRIVATE MetallicEditor)
configure_metallic_editor_sample(LookDev)
if(WIN32)
    target_compile_options(LookDev PRIVATE /EHsc)
endif()

if(Python3_Interpreter_FOUND)
    add_executable(MetallicPCGWorld EXCLUDE_FROM_ALL
        LookDev/LookDevMain.cpp
    )
    target_link_libraries(MetallicPCGWorld PRIVATE MetallicEditor)
    configure_metallic_editor_sample(MetallicPCGWorld)
    target_compile_definitions(MetallicPCGWorld PRIVATE
        METALLIC_LOOKDEV_DEFAULT_SAMPLE="gpu-driven-ancient-rift-valley-4x4-daylight")
    target_compile_options(MetallicPCGWorld PRIVATE $<$<CXX_COMPILER_ID:MSVC>:/EHsc>)
    set_target_properties(MetallicPCGWorld PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endif()

add_executable(MetallicPathTracingSample
    Samples/PathTracingSampleMain.cpp
)
target_link_libraries(MetallicPathTracingSample PRIVATE MetallicEditor)
configure_metallic_editor_sample(MetallicPathTracingSample)

add_executable(MetallicRTXDISample
    Samples/RTXDISampleMain.cpp
)
target_link_libraries(MetallicRTXDISample PRIVATE MetallicEditor)
configure_metallic_editor_sample(MetallicRTXDISample)

add_executable(MetallicGPUDrivenSample
    Samples/GPUDrivenSampleMain.cpp
)
target_link_libraries(MetallicGPUDrivenSample PRIVATE MetallicEditor)
configure_metallic_editor_sample(MetallicGPUDrivenSample)

add_executable(MetallicVSMSample
    Samples/VSMSampleMain.cpp
)
target_link_libraries(MetallicVSMSample PRIVATE MetallicEditor)
configure_metallic_editor_sample(MetallicVSMSample)

add_executable(MetallicRTXCRSample
    Samples/RTXCRSampleMain.cpp
)
target_link_libraries(MetallicRTXCRSample PRIVATE MetallicEditor)
configure_metallic_editor_sample(MetallicRTXCRSample)

add_executable(MetallicGroomSample
    Samples/GroomSampleMain.cpp
)
target_link_libraries(MetallicGroomSample PRIVATE MetallicEditor)
configure_metallic_editor_sample(MetallicGroomSample)

# Optional character LookDev entry for the bundled Gemini sample and local assets.
add_executable(HighQualityCharacter EXCLUDE_FROM_ALL
    Samples/HighQualityCharacterSampleMain.cpp
)
target_link_libraries(HighQualityCharacter PRIVATE MetallicEditor)
configure_metallic_editor_sample(HighQualityCharacter)
if(WIN32)
    target_compile_options(HighQualityCharacter PRIVATE /EHsc)
endif()
set_target_properties(HighQualityCharacter PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")

if(TARGET RigLogic::riglogic4)
    add_executable(RigDnaBuilder EXCLUDE_FROM_ALL
        Tools/RigDnaBuilder.cpp
    )
    target_link_libraries(RigDnaBuilder PRIVATE RigLogic::riglogic4 nlohmann_json)
    if(WIN32)
        target_compile_definitions(RigDnaBuilder PRIVATE NOMINMAX)
        target_compile_options(RigDnaBuilder PRIVATE /EHsc /utf-8)
    endif()
    set_target_properties(RigDnaBuilder PROPERTIES
        VS_DEBUGGER_WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}")
endif()

# Manual diagnostics only; never a dependency of editor/sample/default builds.
add_executable(MetallicShaderPrintfProbe EXCLUDE_FROM_ALL Tools/ShaderPrintfProbe.cpp)
target_link_libraries(MetallicShaderPrintfProbe PRIVATE MetallicRuntimeRender)
target_include_directories(MetallicShaderPrintfProbe BEFORE PRIVATE "${METALLIC_SLANG_ROOT}/include")
target_compile_definitions(MetallicShaderPrintfProbe PRIVATE PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
if(WIN32)
    target_compile_definitions(MetallicShaderPrintfProbe PRIVATE NOMINMAX)
    target_compile_options(MetallicShaderPrintfProbe PRIVATE /EHsc /utf-8)
    metallic_copy_win32_render_runtime(MetallicShaderPrintfProbe)
endif()
metallic_copy_spdlog_runtime(MetallicShaderPrintfProbe)

# Explicit benchmark only: no editor/sample dependency or default warmup.
add_executable(MetallicShaderPipelineBench EXCLUDE_FROM_ALL Tools/ShaderPipelineBench.cpp)
# Resolve Volk's writable PFN globals before Streamline's identically named
# Vulkan exports. MSVC otherwise satisfies the tentative C definitions with
# interposer import thunks, which Volk then attempts to write during startup.
target_link_libraries(MetallicShaderPipelineBench PRIVATE MetallicRuntimeRender metallic::volk)
target_include_directories(MetallicShaderPipelineBench PRIVATE "${CMAKE_SOURCE_DIR}")
target_include_directories(MetallicShaderPipelineBench BEFORE PRIVATE "${METALLIC_SLANG_ROOT}/include")
target_compile_definitions(MetallicShaderPipelineBench PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    METALLIC_BENCH_BUILD_CONFIGURATION="$<CONFIG>"
    METALLIC_RTXCR_SHADER_INCLUDE_DIR="${METALLIC_RTXCR_SHADER_INCLUDE_DIR}")
if(WIN32)
    target_compile_definitions(MetallicShaderPipelineBench PRIVATE NOMINMAX)
    target_compile_options(MetallicShaderPipelineBench PRIVATE /EHsc /utf-8)
    metallic_copy_win32_render_runtime(MetallicShaderPipelineBench)
endif()
metallic_copy_spdlog_runtime(MetallicShaderPipelineBench)

# One definition for the runtime and every consumer; public RHI layouts are unchanged.
target_compile_definitions(MetallicRuntimeRender PUBLIC METALLIC_RHI_DIAGNOSTICS=$<BOOL:${METALLIC_RHI_DIAGNOSTICS}>)
