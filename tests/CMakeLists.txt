include(GoogleTest)

foreach(slang_case IN ITEMS existing custom disabled unsupported)
    add_test(NAME MetallicSlangBootstrap.${slang_case} COMMAND ${CMAKE_COMMAND}
        "-DCASE=${slang_case}" "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
        "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/slang-bootstrap"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SlangBootstrapTests.cmake")
    set_tests_properties(MetallicSlangBootstrap.${slang_case} PROPERTIES LABELS "build" TIMEOUT 30)
endforeach()
if(WIN32)
    add_test(NAME MetallicSlangBootstrap.partial COMMAND ${CMAKE_COMMAND}
        -DCASE=partial "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
        "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/slang-bootstrap"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/SlangBootstrapTests.cmake")
    set_tests_properties(MetallicSlangBootstrap.partial PROPERTIES LABELS "build" TIMEOUT 30)
endif()

add_test(NAME MetallicWorkingColorAudit COMMAND ${CMAKE_COMMAND}
    "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}" -P "${CMAKE_SOURCE_DIR}/Tools/CheckWorkingColor.cmake")
set_tests_properties(MetallicWorkingColorAudit PROPERTIES LABELS "shader;color;tools;cpu")
add_test(NAME MetallicShaderRegistryUsageAudit COMMAND ${CMAKE_COMMAND}
    "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}" -P "${CMAKE_SOURCE_DIR}/Tools/CheckShaderRegistry.cmake")
set_tests_properties(MetallicShaderRegistryUsageAudit PROPERTIES LABELS "shader;architecture;tools;cpu")
add_test(NAME MetallicComputeKernelUsageAudit COMMAND ${CMAKE_COMMAND}
    "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}" -P "${CMAKE_SOURCE_DIR}/Tools/CheckComputeKernel.cmake")
set_tests_properties(MetallicComputeKernelUsageAudit PROPERTIES LABELS "shader;architecture;tools;cpu")

find_package(Threads REQUIRED)
add_executable(MetallicShaderWarmupStartupTests
    editor/ShaderWarmupStartupTests.cpp
    "${CMAKE_SOURCE_DIR}/Tools/ShaderWarmup.cpp"
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Core/ShaderHotReloadCapture.cpp"
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Core/ShaderRegistryCompiler.cpp"
    "${CMAKE_SOURCE_DIR}/Tools/MaterialShaderWarmupRequests.cpp")
target_include_directories(MetallicShaderWarmupStartupTests PRIVATE
    "${CMAKE_SOURCE_DIR}" "${CMAKE_SOURCE_DIR}/Source")
target_compile_definitions(MetallicShaderWarmupStartupTests PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    METALLIC_RTXCR_SHADER_INCLUDE_DIR="${METALLIC_RTXCR_SHADER_INCLUDE_DIR}")
target_link_libraries(MetallicShaderWarmupStartupTests PRIVATE GTest::gtest_main spdlog::spdlog Threads::Threads MetallicMaterialValueCompiler)
if(MSVC)
    target_compile_options(MetallicShaderWarmupStartupTests PRIVATE /EHsc /utf-8)
endif()
metallic_copy_spdlog_runtime(MetallicShaderWarmupStartupTests)
add_test(NAME MetallicShaderWarmupStartupTests COMMAND MetallicShaderWarmupStartupTests)
set_tests_properties(MetallicShaderWarmupStartupTests PROPERTIES LABELS "editor;shader" TIMEOUT 30)


add_executable(MetallicShaderRequestsTests editor/ShaderRequestsTests.cpp editor/SPIRVStatisticsTests.cpp
    editor/ShaderPostprocessTests.cpp editor/ShaderArtifactOverrideTests.cpp editor/ShaderWarmupBatchTests.cpp
    editor/NativeShaderWarmupRequestsTests.cpp editor/CompilerProducerSealTests.cpp
    editor/SlangSourcePreparationTests.cpp)
target_include_directories(MetallicShaderRequestsTests PRIVATE "${CMAKE_SOURCE_DIR}/Source" "${CMAKE_SOURCE_DIR}")
target_compile_definitions(MetallicShaderRequestsTests PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    TEST_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}"
    METALLIC_RTXCR_SHADER_INCLUDE_DIR="${METALLIC_RTXCR_SHADER_INCLUDE_DIR}")
target_link_libraries(MetallicShaderRequestsTests PRIVATE MetallicShaderCompilerShared GTest::gtest_main)
if(MSVC)
    target_compile_options(MetallicShaderRequestsTests PRIVATE /EHsc /utf-8)
endif()
function(metallic_copy_test_slang_runtime target_name)
    if(NOT WIN32)
        return()
    endif()
    set(_slang_root "${CMAKE_SOURCE_DIR}/External/slang")
    if(DEFINED SLANG_ROOT)
        set(_slang_root "${SLANG_ROOT}")
    endif()
    file(GLOB _slang_dlls "${_slang_root}/bin/*.dll")
    if(_slang_dlls)
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                ${_slang_dlls}
                "$<TARGET_FILE_DIR:${target_name}>"
            VERBATIM
        )
    endif()
endfunction()

metallic_copy_test_slang_runtime(MetallicShaderRequestsTests)
metallic_copy_spdlog_runtime(MetallicShaderRequestsTests)
add_test(NAME MetallicShaderRequestsTests COMMAND MetallicShaderRequestsTests)
set_tests_properties(MetallicShaderRequestsTests PROPERTIES LABELS "editor;shader" TIMEOUT 300)


add_subdirectory(perf)
add_subdirectory(cpu)

if(METALLIC_ENABLE_NRD)
    add_executable(MetallicNRDTests rhi/NRDTests.cpp)
    target_link_libraries(MetallicNRDTests PRIVATE MetallicRuntimeRender MathLib GTest::gtest_main)
    target_include_directories(MetallicNRDTests PRIVATE "${CMAKE_SOURCE_DIR}")
    target_compile_definitions(MetallicNRDTests PRIVATE PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}")
    if(WIN32)
        target_compile_definitions(MetallicNRDTests PRIVATE NOMINMAX)
        metallic_copy_test_slang_runtime(MetallicNRDTests)
        metallic_copy_spdlog_runtime(MetallicNRDTests)
        metallic_copy_streamline_runtime(MetallicNRDTests)
    endif()
    add_test(NAME MetallicNRDTests COMMAND MetallicNRDTests --gtest_color=no)
    set_tests_properties(MetallicNRDTests PROPERTIES LABELS "rhi;nrd" TIMEOUT 300)
    add_test(NAME MetallicNRDWorkingColorRec709Adapter
        COMMAND MetallicNRDTests --gtest_color=no --gtest_filter=NRDWorkingColor.WideGamutMaterialAndLightingNoClipping)
    set_tests_properties(MetallicNRDWorkingColorRec709Adapter PROPERTIES
        LABELS "rhi;nrd;color"
        TIMEOUT 180
        ENVIRONMENT "METALLIC_WORKING_COLOR_SPACE=acescg;METALLIC_NRD_COLOR_SPACE=rec709")
    add_test(NAME MetallicNRDWorkingColorRec709
        COMMAND MetallicNRDTests --gtest_color=no --gtest_filter=NRDWorkingColor.WideGamutMaterialAndLightingNoClipping)
    set_tests_properties(MetallicNRDWorkingColorRec709 PROPERTIES
        LABELS "rhi;nrd;color"
        TIMEOUT 180
        ENVIRONMENT "METALLIC_WORKING_COLOR_SPACE=rec709")
endif()

add_executable(MetallicNsightLaunchOptionsTests editor/NsightLaunchOptionsTests.cpp)
target_include_directories(MetallicNsightLaunchOptionsTests PRIVATE "${CMAKE_SOURCE_DIR}/Source")
target_link_libraries(MetallicNsightLaunchOptionsTests PRIVATE GTest::gtest_main)
add_test(NAME MetallicNsightLaunchOptionsTests COMMAND MetallicNsightLaunchOptionsTests)
set_tests_properties(MetallicNsightLaunchOptionsTests PROPERTIES LABELS "editor;profiling")

if(WIN32)
    add_executable(MetallicNsightCaptureLaunchProbe editor/NsightCaptureLaunchProbe.cpp)
    add_executable(MetallicNsightCaptureLauncherTests editor/NsightCaptureLauncherTests.cpp)
    target_include_directories(MetallicNsightCaptureLauncherTests PRIVATE "${CMAKE_SOURCE_DIR}/Source")
    target_compile_definitions(MetallicNsightCaptureLauncherTests PRIVATE
        TEST_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}"
        NSIGHT_LAUNCH_PROBE_EXECUTABLE="$<TARGET_FILE:MetallicNsightCaptureLaunchProbe>")
    target_link_libraries(MetallicNsightCaptureLauncherTests PRIVATE GTest::gtest_main metallic::sdl3)
    add_dependencies(MetallicNsightCaptureLauncherTests MetallicNsightCaptureLaunchProbe)
    if(MSVC)
        target_compile_options(MetallicNsightCaptureLaunchProbe PRIVATE /EHsc /utf-8)
        target_compile_options(MetallicNsightCaptureLauncherTests PRIVATE /EHsc /utf-8)
    endif()
    add_test(NAME MetallicNsightCaptureLauncherTests COMMAND MetallicNsightCaptureLauncherTests)
    set_tests_properties(MetallicNsightCaptureLauncherTests PROPERTIES LABELS "editor;profiling" TIMEOUT 20)
endif()

option(METALLIC_NSIGHT_INTEGRATION_TESTS "Run installed Nsight host/GPU integration regressions" OFF)
if(WIN32 AND METALLIC_HAS_NSIGHT_GRAPHICS_CAPTURE AND METALLIC_NSIGHT_INTEGRATION_TESTS)
    foreach(nsight_case IN ITEMS disabled startup export collection invalid-metrics)
        if(nsight_case STREQUAL "startup" AND NOT METALLIC_HAS_STREAMLINE)
            continue()
        endif()
        add_test(NAME MetallicNsightGPUTrace.${nsight_case}
            COMMAND ${CMAKE_COMMAND}
                "-DEDITOR_EXECUTABLE=$<TARGET_FILE:LookDev>"
                "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/nsight-gputrace-${nsight_case}"
                "-DCASE=${nsight_case}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunNsightGPUTraceStartup.cmake")
        set_tests_properties(MetallicNsightGPUTrace.${nsight_case} PROPERTIES
            LABELS "editor;profiling;gpu" TIMEOUT 200 RESOURCE_LOCK MetallicEditor)
        if(nsight_case STREQUAL "collection")
            set_tests_properties(MetallicNsightGPUTrace.${nsight_case} PROPERTIES TIMEOUT 620)
        endif()
    endforeach()
endif()

if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.27)
    foreach(dependency_case IN ITEMS reuse boolean missing compiler configuration crt flags features riglogic ozz multiconfig presets)
        add_test(NAME MetallicDependencyCache.${dependency_case}
            COMMAND ${CMAKE_COMMAND}
                "-DCASE=${dependency_case}"
                "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/dependency-cache-tests"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/DependencyCacheTests.cmake")
        set_tests_properties(MetallicDependencyCache.${dependency_case} PROPERTIES LABELS "build")
    endforeach()
endif()
if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.25)
    add_test(NAME MetallicCompilerLauncherTests
        COMMAND ${CMAKE_COMMAND}
            "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/compiler-launcher-tests"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CompilerLauncherTests.cmake")
    set_tests_properties(MetallicCompilerLauncherTests PROPERTIES LABELS "build;cpu" TIMEOUT 60)
endif()

if(WIN32)
    add_test(NAME MetallicLookDevPathTracePipelineCacheSmoke
        COMMAND ${CMAKE_COMMAND}
            "-DLOOKDEV_EXECUTABLE=$<TARGET_FILE:LookDev>"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/lookdev-path-trace-pipeline-cache"
            "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunPathTracePipelineCacheSmoke.cmake")
    set_tests_properties(MetallicLookDevPathTracePipelineCacheSmoke PROPERTIES
        LABELS "editor;shader;gpu" TIMEOUT 1500 RESOURCE_LOCK MetallicEditor
        SKIP_REGULAR_EXPRESSION "SKIP:")
    add_test(NAME MetallicDLSSNRConfiguration
        COMMAND ${CMAKE_COMMAND}
            "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/dlss-nr-configuration"
            "-DTEST_GENERATOR=${CMAKE_GENERATOR}"
            "-DTEST_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/DLSSNRConfigurationTests.cmake")
    set_tests_properties(MetallicDLSSNRConfiguration PROPERTIES LABELS "build;dlss-nr" TIMEOUT 120)
    add_test(NAME MetallicStreamlineReflexConfiguration
        COMMAND ${CMAKE_COMMAND}
            "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/streamline-reflex-configuration"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/StreamlineReflexTests.cmake")
    set_tests_properties(MetallicStreamlineReflexConfiguration PROPERTIES LABELS "build;reflex")
    add_test(NAME MetallicNVIDIASDKConfiguration
        COMMAND ${CMAKE_COMMAND}
            "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/nvidia-sdk-configuration"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/NVIDIASDKConfigurationTests.cmake")
    set_tests_properties(MetallicNVIDIASDKConfiguration PROPERTIES LABELS "build;nvidia")
    add_test(NAME MetallicNsightGraphicsConfiguration
        COMMAND ${CMAKE_COMMAND}
            "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/nsight-graphics-configuration"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/NsightGraphicsConfigurationTests.cmake")
    set_tests_properties(MetallicNsightGraphicsConfiguration PROPERTIES LABELS "build;nvidia" TIMEOUT 60)
    if(METALLIC_HAS_NV_LOW_LATENCY)
        foreach(reflex_mode IN ITEMS off on boost)
            add_test(NAME MetallicEditorReflex.${reflex_mode}
                COMMAND ${CMAKE_COMMAND}
                    "-DEDITOR_EXECUTABLE=$<TARGET_FILE:Metallic>"
                    "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/editor-reflex-${reflex_mode}"
                    "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
                    "-DREFLEX_MODE=${reflex_mode}"
                    -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunReflexSmoke.cmake")
            set_tests_properties(MetallicEditorReflex.${reflex_mode} PROPERTIES
                LABELS "editor;reflex" TIMEOUT 180 RESOURCE_LOCK MetallicEditor
                SKIP_REGULAR_EXPRESSION "Reflex unavailable; skipping")
        endforeach()
    endif()
    if(METALLIC_ENABLE_STREAMLINE)
        add_test(NAME MetallicEditorDLSSCameraSmoke
            COMMAND ${CMAKE_COMMAND}
                "-DEDITOR_EXECUTABLE=$<TARGET_FILE:Metallic>"
                "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/editor-dlss-camera"
                "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunDLSSCameraSmoke.cmake"
        )
        set_tests_properties(MetallicEditorDLSSCameraSmoke PROPERTIES
            LABELS "editor;dlss" TIMEOUT 90 RESOURCE_LOCK MetallicEditor
        )
    endif()
    add_test(NAME MetallicLookDevMaterialInspectorSmoke
        COMMAND ${CMAKE_COMMAND}
            "-DLOOKDEV_EXECUTABLE=$<TARGET_FILE:LookDev>"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/lookdev-material-inspector"
            "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunMaterialInspectorSmoke.cmake"
    )
    add_test(NAME MetallicLookDevMaterialGraphSmoke
        COMMAND "${CMAKE_COMMAND}"
            "-DLOOKDEV_EXECUTABLE=$<TARGET_FILE:LookDev>"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/material-graph-smoke"
            "-DSOURCE_DIRECTORY=${PROJECT_SOURCE_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunMaterialGraphSmoke.cmake")
    set_tests_properties(MetallicLookDevMaterialGraphSmoke PROPERTIES TIMEOUT 270 RUN_SERIAL TRUE)
    set_tests_properties(MetallicLookDevMaterialInspectorSmoke PROPERTIES
        LABELS "editor" TIMEOUT 90 RESOURCE_LOCK MetallicEditor
    )
    add_test(NAME MetallicLookDevEditorDocumentsSmoke
        COMMAND "${CMAKE_COMMAND}"
            "-DLOOKDEV_EXECUTABLE=$<TARGET_FILE:LookDev>"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/lookdev-editor-documents"
            "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunEditorDocumentsSmoke.cmake")
    set_tests_properties(MetallicLookDevEditorDocumentsSmoke PROPERTIES
        LABELS "editor;lookdev;gpu" TIMEOUT 510 RESOURCE_LOCK MetallicEditor
    )
    # Local Painter references are generated explicitly, never a build dependency.
    if(EXISTS "${CMAKE_SOURCE_DIR}/build/MaterialValidation/PainterLookDev/Catalog.json")
        add_test(NAME MetallicLookDevPainterSceneSwitchSmoke
            COMMAND ${CMAKE_COMMAND}
                "-DLOOKDEV_EXECUTABLE=$<TARGET_FILE:LookDev>"
                "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/lookdev-painter-switch"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunPainterSceneSwitchSmoke.cmake"
        )
        set_tests_properties(MetallicLookDevPainterSceneSwitchSmoke PROPERTIES
            LABELS "editor;painter" TIMEOUT 660 RESOURCE_LOCK MetallicEditor
        )
    endif()
    if(EXISTS "${CMAKE_SOURCE_DIR}/build/MaterialValidation/WhiteStudio02/Catalog.json")
        add_test(NAME MetallicLookDevStudioSceneSwitchSmoke
            COMMAND ${CMAKE_COMMAND}
                "-DLOOKDEV_EXECUTABLE=$<TARGET_FILE:LookDev>"
                "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/lookdev-studio-switch"
                -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunStudioSceneSwitchSmoke.cmake"
        )
        set_tests_properties(MetallicLookDevStudioSceneSwitchSmoke PROPERTIES
            LABELS "editor;studio" TIMEOUT 660 RESOURCE_LOCK MetallicEditor
        )
    endif()
    add_test(NAME MetallicLookDevSceneSwitchSmoke
        COMMAND ${CMAKE_COMMAND}
            "-DLOOKDEV_EXECUTABLE=$<TARGET_FILE:LookDev>"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/lookdev-scene-switch"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunSceneSwitchSmoke.cmake"
    )
    set_tests_properties(MetallicLookDevSceneSwitchSmoke PROPERTIES
        LABELS "editor" TIMEOUT 180 RESOURCE_LOCK MetallicEditor
    )
    add_test(NAME MetallicLookDevVBufferSmoke
        COMMAND ${CMAKE_COMMAND}
            "-DLOOKDEV_EXECUTABLE=$<TARGET_FILE:LookDev>"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/lookdev-vbuffer"
            -DSAMPLE_ID=lookdev-vbuffer
            -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunSliderDebugSmoke.cmake"
    )
    set_tests_properties(MetallicLookDevVBufferSmoke PROPERTIES
        LABELS "editor" TIMEOUT 90 RESOURCE_LOCK MetallicEditor
    )
    add_test(NAME MetallicLookDevSliderSmoke
        COMMAND ${CMAKE_COMMAND}
            "-DLOOKDEV_EXECUTABLE=$<TARGET_FILE:LookDev>"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/lookdev-slider"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunSliderDebugSmoke.cmake"
    )
    set_tests_properties(MetallicLookDevSliderSmoke PROPERTIES
        LABELS "editor" TIMEOUT 90 RESOURCE_LOCK MetallicEditor
    )
    foreach(mode IN ITEMS Disabled Enabled)
        set(debug_control_args)
        if(mode STREQUAL "Enabled")
            list(APPEND debug_control_args --debug-control)
        endif()
        add_test(NAME MetallicEditorDebugControlPanel${mode}Smoke
            COMMAND ${CMAKE_COMMAND} -E env
                --unset=METALLIC_DEBUG_CONTROL --unset=METALLIC_DEBUG_LIMITS --unset=METALLIC_SHADER_TRACE
                METALLIC_SMOKE_TEST_DEBUG_CONTROL_PANEL=1
                "$<TARGET_FILE:Metallic>" --smoke-test ${debug_control_args})
        set_tests_properties(MetallicEditorDebugControlPanel${mode}Smoke PROPERTIES LABELS "editor" TIMEOUT 30)
    endforeach()
    add_test(NAME MetallicEditorFinalBlitSmoke
        COMMAND ${CMAKE_COMMAND}
            "-DEDITOR_EXECUTABLE=$<TARGET_FILE:Metallic>"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/editor-final-blit"
            -DFINAL_BLIT=ON
            -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunMultiViewportSmoke.cmake"
    )
    set_tests_properties(MetallicEditorFinalBlitSmoke PROPERTIES
        LABELS "editor"
        TIMEOUT 90
        RESOURCE_LOCK MetallicEditor
    )
    add_test(NAME MetallicEditorMultiViewportSmoke
        COMMAND ${CMAKE_COMMAND}
            "-DEDITOR_EXECUTABLE=$<TARGET_FILE:Metallic>"
            "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/editor-multi-viewport"
            -P "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunMultiViewportSmoke.cmake"
    )
    set_tests_properties(MetallicEditorMultiViewportSmoke PROPERTIES
        LABELS "editor"
        TIMEOUT 90
        RESOURCE_LOCK MetallicEditor
    )
endif()

add_executable(MetallicDebugTests debug/DebugCoreTests.cpp debug/ShaderTraceTests.cpp)
target_link_libraries(MetallicDebugTests PRIVATE MetallicDebugCore GTest::gtest_main)
if(WIN32)
    target_compile_definitions(MetallicDebugTests PRIVATE NOMINMAX)
endif()
add_test(NAME MetallicDebugTests COMMAND MetallicDebugTests --gtest_color=no)
set_tests_properties(MetallicDebugTests PROPERTIES LABELS "debug")
add_test(NAME MetallicCtlArgumentsTests COMMAND ${CMAKE_COMMAND}
    "-DMETALLIC_CTL_EXECUTABLE=$<TARGET_FILE:MetallicCtl>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/MetallicCtlArgumentsTests.cmake")
set_tests_properties(MetallicCtlArgumentsTests PROPERTIES LABELS "debug;tools" TIMEOUT 60)

add_executable(MetallicTaskTests
    task/TaskGraphTests.cpp
    task/ParallelForTests.cpp
)

target_include_directories(MetallicTaskTests PRIVATE
    "${CMAKE_SOURCE_DIR}/Source"
)

target_link_libraries(MetallicTaskTests PRIVATE
    MetallicRuntimeTask
    GTest::gtest_main
)

if(WIN32)
    target_compile_definitions(MetallicTaskTests PRIVATE NOMINMAX)
    target_compile_options(MetallicTaskTests PRIVATE /EHsc)
endif()

add_test(
    NAME MetallicTaskTests
    COMMAND MetallicTaskTests --gtest_color=no
)
set_tests_properties(MetallicTaskTests PROPERTIES
    LABELS "task"
)

add_executable(MetallicSceneTests
    scene/StreamCLASTemplateBoundsTests.cpp
    ${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Streamer/StreamCLASTemplateBounds.cpp
    scene/MaterialAssetTests.cpp
    scene/StrandAssetTests.cpp
    scene/MaterialGraphTests.cpp
    scene/glTFInstancingTests.cpp
    scene/GeometryAttributesTests.cpp
    scene/MeshletStreamReferenceCodecTests.cpp
    scene/MeshletStreamPrefetchTests.cpp
    scene/MeshletBuildParallelTests.cpp
    scene/MeshletReferenceSceneBuildTests.cpp
    scene/Main.cpp
    scene/SceneMeshletTests.cpp
    scene/SceneEditingAndEnvironmentTests.cpp
    scene/AstronomyTests.cpp
    scene/SceneGraphTests.cpp
    scene/TerrainHeightFieldTests.cpp
)

target_include_directories(MetallicSceneTests PRIVATE
    "${CMAKE_SOURCE_DIR}/Source"
)

target_link_libraries(MetallicSceneTests PRIVATE
    MetallicRuntimeScene
    GTest::gtest_main
)

target_compile_definitions(MetallicSceneTests PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

if(WIN32)
    target_compile_definitions(MetallicSceneTests PRIVATE NOMINMAX)
endif()
metallic_enable_stable_pch(MetallicSceneTests)
set_source_files_properties(
    scene/Main.cpp
    scene/SceneMeshletTests.cpp
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON
)
metallic_enable_unity_build(MetallicSceneTests)
metallic_copy_openusd_runtime(MetallicSceneTests)
metallic_copy_spdlog_runtime(MetallicSceneTests)

add_test(
    NAME MetallicSceneTests
    COMMAND MetallicSceneTests
)
set_tests_properties(MetallicSceneTests PROPERTIES
    LABELS "scene"
)

add_executable(MetallicGPUPageTests
    scene/GPUPageCodecTests.cpp
    rhi/GPUMemoryDecompressionTests.cpp
    ${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Streamer/MeshletStreamCLAS.cpp
    ${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Streamer/MeshletStreamPageLoader.cpp
)
target_link_libraries(MetallicGPUPageTests PRIVATE MetallicRuntimeScene volk GTest::gtest_main)
target_include_directories(MetallicGPUPageTests PRIVATE ${CMAKE_SOURCE_DIR}/External/volk)
target_compile_definitions(MetallicGPUPageTests PRIVATE PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}" NOMINMAX)
metallic_copy_spdlog_runtime(MetallicGPUPageTests)
metallic_copy_openusd_runtime(MetallicGPUPageTests)
add_test(NAME MetallicGPUPageTests COMMAND MetallicGPUPageTests)
set_tests_properties(MetallicGPUPageTests PROPERTIES LABELS "scene;rhi")

# Embed the offline report at build time; no server, Python or copied runtime assets.
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/rhi/harness/HtmlReport.html")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/rhi/harness/HtmlReport.html" METALLIC_REPORT_HTML)
# Keep each raw literal below MSVC's 16 KiB limit while preserving HTML bytes.
string(REPLACE "\n" "\n)METALLIC_REPORT\"\nR\"METALLIC_REPORT(" METALLIC_REPORT_HTML "${METALLIC_REPORT_HTML}")
configure_file(rhi/harness/HtmlReportTemplate.h.in "${CMAKE_CURRENT_BINARY_DIR}/generated/HtmlReportTemplate.h" @ONLY)

# Shared RHI test harness (Main, Testbench runner, HTML reporting, PNG/STB helpers).
# Compiled once and linked by every subsystem RHI test executable as well as the
# aggregate MetallicRHITests executable.
add_library(MetallicRHITestHarness STATIC
    rhi/Main.cpp
    rhi/RHITest.h
    rhi/harness/Requirements.cpp
    rhi/harness/Evidence.cpp
    rhi/harness/HtmlReport.cpp
    rhi/harness/HtmlReportTests.cpp
    rhi/harness/GTestHtmlReport.cpp
    rhi/harness/ValidationRecorder.cpp
    rhi/harness/VulkanDiagnostics.cpp
    rhi/harness/ProcessRunner.cpp
    rhi/harness/BufferSequence.cpp
    rhi/harness/SequenceShrinker.cpp
    rhi/harness/TraceRecorder.cpp
    rhi/harness/Runner.cpp
    rhi/harness/HarnessTests.cpp
    rhi/harness/SampleCases.cpp
    rhi/TestOutput.cpp
    rhi/stb/Stb.cpp
    "${CMAKE_SOURCE_DIR}/Source/Editor/EditorProfiler.cpp"
    "${CMAKE_SOURCE_DIR}/Source/Editor/EditorRenderGraphViewer.cpp"
)

target_include_directories(MetallicRHITestHarness PUBLIC
    "${CMAKE_CURRENT_BINARY_DIR}/generated"
    "${CMAKE_SOURCE_DIR}/Source"
    "${CMAKE_CURRENT_SOURCE_DIR}/rhi"
)

target_link_libraries(MetallicRHITestHarness PUBLIC
    libzstd_static
    imgui
    metallic::sdl3
    MetallicRuntimeRender
    GTest::gtest
)

target_compile_definitions(MetallicRHITestHarness PUBLIC
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

execute_process(COMMAND git rev-parse --short HEAD WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    OUTPUT_VARIABLE _testbench_revision OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
target_compile_definitions(MetallicRHITestHarness PUBLIC
    METALLIC_TESTBENCH_REVISION="${_testbench_revision}"
    METALLIC_TESTBENCH_COMPILER="${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}"
)

if(WIN32)
    target_link_libraries(MetallicRHITestHarness PUBLIC dxgi shell32)
    target_compile_definitions(MetallicRHITestHarness PUBLIC NOMINMAX)
    target_compile_options(MetallicRHITestHarness PUBLIC /EHsc)
endif()
set_source_files_properties(rhi/stb/Stb.cpp PROPERTIES
    SKIP_PRECOMPILE_HEADERS ON
    SKIP_UNITY_BUILD_INCLUSION ON
)
metallic_enable_stable_pch(MetallicRHITestHarness)
metallic_enable_unity_build(MetallicRHITestHarness)

function(metallic_deploy_rhi_test_runtime target_name)
    if(WIN32)
        metallic_copy_test_slang_runtime(${target_name})
        metallic_copy_streamline_runtime(${target_name})
        metallic_copy_dlss_nr_runtime(${target_name})
        metallic_copy_aftermath_runtime(${target_name})
    endif()
    metallic_copy_openusd_runtime(${target_name})
    metallic_copy_spdlog_runtime(${target_name})
endfunction()

set(METALLIC_RHI_SUBSYSTEM_OBJECT_TARGETS "")
set(METALLIC_RHI_SUBSYSTEM_EXECUTABLES "")

# Each subsystem compiles its test sources once into an OBJECT library reusing
# MetallicRHITestHarness's PCH, links its own fast standalone executable, and
# contributes its objects to the aggregate MetallicRHITests executable without
# recompiling.
function(add_metallic_rhi_subsystem_tests target_name)
    set(object_target "${target_name}Objects")
    add_library(${object_target} OBJECT ${ARGN})
    target_link_libraries(${object_target} PRIVATE MetallicRHITestHarness)
    if(METALLIC_USE_PCH AND NOT CMAKE_DISABLE_PRECOMPILE_HEADERS)
        target_precompile_headers(${object_target} REUSE_FROM MetallicRHITestHarness)
    endif()
    metallic_enable_unity_build(${object_target})

    add_executable(${target_name} $<TARGET_OBJECTS:${object_target}>)
    set_target_properties(${target_name} PROPERTIES LINKER_LANGUAGE CXX)
    target_link_libraries(${target_name} PRIVATE MetallicRHITestHarness)
    metallic_deploy_rhi_test_runtime(${target_name})

    set(_objects ${METALLIC_RHI_SUBSYSTEM_OBJECT_TARGETS})
    list(APPEND _objects "${object_target}")
    set(METALLIC_RHI_SUBSYSTEM_OBJECT_TARGETS "${_objects}" PARENT_SCOPE)
    set(_executables ${METALLIC_RHI_SUBSYSTEM_EXECUTABLES})
    list(APPEND _executables "${target_name}")
    set(METALLIC_RHI_SUBSYSTEM_EXECUTABLES "${_executables}" PARENT_SCOPE)
endfunction()

add_metallic_rhi_subsystem_tests(MetallicRHITestsCore
    rhi/GeneratedCommandsTests.cpp
    rhi/DebugControlTests.cpp
    rhi/harness/DiagnosticCases.cpp
    rhi/harness/ExtensionCases.cpp
    rhi/harness/CoreCases.cpp
    rhi/NativeDescriptorHeapTests.cpp
    rhi/BindlessBufferTests.cpp
    rhi/BindlessHeapConcurrencyTests.cpp
    rhi/DescriptorHeapCodePatternTests.cpp
    rhi/ResourceRegistryTests.cpp
    rhi/ComputeResourceRootTransportTests.cpp
    rhi/InlineComputeRootShaderTests.cpp
    rhi/TrustedSceneResourceTests.cpp
    rhi/ShaderRegistryTests.cpp
    rhi/ShaderRegistryNativePipelineTests.cpp
    rhi/NativeShaderWarmupTests.cpp
    rhi/PipelineRecipeTests.cpp
    rhi/PipelineCacheSaveTests.cpp
    rhi/PipelineCacheFeedbackTests.cpp
    rhi/ComputeCreationExperimentTests.cpp
    rhi/ShaderObjectBinaryTests.cpp
    rhi/ResourceMemoryInfoTests.cpp
    rhi/CommandSubmissionTests.cpp
    rhi/RHIRefinementTests.cpp
    rhi/ShaderToHumanTests.cpp
    rhi/TextureAliasingTests.cpp
    rhi/BufferAliasingTests.cpp
    rhi/ResourceTests.cpp
    rhi/MemoryBudgetTests.cpp
    rhi/ValidationTests.cpp
)

add_metallic_rhi_subsystem_tests(MetallicRHITestsRenderGraph
    rhi/DLSSMotionVectorTests.cpp
    rhi/DLSSNRTests.cpp
    rhi/AutoExposureTests.cpp
    rhi/GPUProfilingTests.cpp
    rhi/EditorProfilerTests.cpp
    rhi/RenderGraphViewerTests.cpp
    rhi/FrameContextTests.cpp
    rhi/ParallelRecordingTests.cpp
    rhi/JoinedSubmissionTests.cpp
    rhi/SchedulingBenchmarkTests.cpp
    rhi/FinalBlitTests.cpp
    rhi/RTXDIPostProcessTests.cpp
    rhi/DisplayOutputTests.cpp
    rhi/ColorSpaceTests.cpp
    rhi/EditorDisplayTests.cpp
    rhi/HistoryResourcesTests.cpp
    rhi/LightGridDebugPassTests.cpp
    rhi/RenderViewTests.cpp
    rhi/ShaderHotReloadTests.cpp
    rhi/RenderGraphTests.cpp
    rhi/RenderGraphPreviewTests.cpp
    rhi/RenderGraphWorkflowTests.cpp
    rhi/RenderGraphStreamRenderTests.cpp
    rhi/RenderGraphReadySetTests.cpp
    rhi/RenderGraphAccessPlanTests.cpp
    rhi/RenderGraphTextureAliasPlanTests.cpp
    rhi/RenderPassTransientTests.cpp
    rhi/RenderGraphTextureAliasingTests.cpp
    rhi/RenderGraphBufferAliasingTests.cpp
    rhi/RenderGraphAccelerationStructureTests.cpp
    rhi/SceneAccelerationStructurePassTests.cpp
    rhi/RenderGraphComputeStageTests.cpp
    rhi/TemporalAATests.cpp
    rhi/RenderingTests.cpp
)

add_metallic_rhi_subsystem_tests(MetallicRHITestsMaterial
    rhi/TextureFootprintTests.cpp
    rhi/OpenPBRLookDevTests.cpp
    rhi/OpenPBRSharcTests.cpp
    rhi/SliderDebugTests.cpp
    rhi/MaterialBinningTests.cpp
    rhi/StreamSkinningTests.cpp
    rhi/StreamAssemblyTests.cpp
    rhi/StreamVoxelTests.cpp
    rhi/StreamPatchSplitTests.cpp
    rhi/MaterialRuntimeTests.cpp
    rhi/MaterialProgramTests.cpp
    rhi/RayMaterialTests.cpp
    rhi/MaterialClosureTests.cpp
    rhi/MaterialSlabTests.cpp
    rhi/MaterialClosureSchedulingTests.cpp
    rhi/OpenPBRClosureTests.cpp
    rhi/OpenPBRFresnelTests.cpp
    rhi/TextureFeedbackSamplingTests.cpp
    rhi/TextureLodMetadataTests.cpp
    rhi/TextureFeedbackWaveTests.cpp
    rhi/OpenPBRTextureLutTests.cpp
    rhi/FiberMaterialTests.cpp
    rhi/MaterialAssetTests.cpp
    rhi/MaterialGraphTests.cpp
    rhi/MaterialBaselineTests.cpp
    rhi/MaterialValueProgramTests.cpp
    rhi/StudioLookDevTests.cpp
    rhi/MaterialValueIRTests.cpp
    rhi/MaterialCoverageTests.cpp
    rhi/MaterialCoverageBenchmarkTests.cpp
    rhi/DeferredTransmissionTests.cpp
    rhi/LookDevRenderPathTests.cpp
)

add_metallic_rhi_subsystem_tests(MetallicRHITestsLightingEnv
    rhi/EnvironmentImportanceTests.cpp
    rhi/ClusterLightGridTests.cpp
    rhi/ImportedVirtualLightTests.cpp
    rhi/PhotometricLightingTests.cpp
    rhi/PathTraceMathTests.cpp
    rhi/CelestialLightingTests.cpp
    rhi/AtmosphereTests.cpp
    rhi/VolumetricFogTests.cpp
    rhi/VolumetricFogLocalTests.cpp
    rhi/AtmosphereSeamTests.cpp
    rhi/AtmosphereSeamRenderingTests.cpp
    rhi/PhysicalEnvironmentRenderingTests.cpp
    rhi/PhysicalEnvironmentProviderTests.cpp
    rhi/DynamicWorldRenderingTests.cpp
    rhi/DynamicWorldStateTests.cpp
    rhi/CloudsTests.cpp
    rhi/VolumetricCloudViewTests.cpp
    rhi/FiniteCelestialTests.cpp
    rhi/EnvironmentPrefilterTests.cpp
    rhi/MeshDistanceFieldDebugTests.cpp
    rhi/GlobalDistanceFieldTests.cpp
    rhi/SurfaceCacheTests.cpp
    rhi/SphericalHarmonicsTests.cpp
    rhi/ReGIRVirtualLightTests.cpp
    rhi/RadianceCacheTests.cpp
    rhi/ScreenSpaceDiffuseGITests.cpp
)

add_metallic_rhi_subsystem_tests(MetallicRHITestsStreamingRT
    rhi/VisibilityBufferDeferredTests.cpp
    rhi/StreamMaterialTests.cpp
    rhi/ZorahFullFirstFrameTests.cpp
    rhi/GPUSceneSubsystemTests.cpp
    rhi/StreamMeshletLODTests.cpp
    rhi/StreamCLASCutTests.cpp
    rhi/WaveWorkDistributionTests.cpp
    rhi/TessellationTests.cpp
    rhi/TessellationSplitTests.cpp
    rhi/StreamMeshletLODSceneTests.cpp
    rhi/MiniZorahStreamAssetTests.cpp
    rhi/MiniZorahRoamingTests.cpp
    rhi/MiniZorahQualityTests.cpp
    rhi/RealtimePipelineTests.cpp
    rhi/HybridRasterTests.cpp
    rhi/StreamClusterCandidateTests.cpp
    rhi/StreamClusterClassificationTests.cpp
    rhi/StreamGroupRasterTests.cpp
    rhi/StreamIndexedMeshTests.cpp
    rhi/VisibilityDebugStabilityTests.cpp
    rhi/MiniZorahDebugStabilityTests.cpp
    rhi/GPUDrivenCullingTests.cpp
    rhi/HZBSPDTests.cpp
    rhi/SceneBindingTests.cpp
    rhi/SceneUploadTests.cpp
    rhi/Ktx2TextureTests.cpp
    rhi/RayTracingAccelerationStructureTests.cpp
    rhi/UnifiedTopLevelTests.cpp
    rhi/CLASCompactionTests.cpp
    rhi/ClusterBLASMoveTests.cpp
    rhi/SparseBufferTests.cpp
    rhi/GPUCLASAllocatorTests.cpp
    rhi/SceneCLASAttributesTests.cpp
    rhi/CLASTessellationTests.cpp
    rhi/IndirectCLASBuildTests.cpp
    rhi/TemplateCLASBuildTests.cpp
    rhi/CLASTemplateEncodingTests.cpp
    rhi/StreamTriangleDecodeTests.cpp
    rhi/StreamerTests.cpp
    rhi/StreamerConcurrencyTests.cpp
    rhi/StreamBLASAllocatorTests.cpp
    rhi/StreamRTRepresentationTests.cpp
    rhi/StreamRTRepresentationAdmissionTests.cpp
    rhi/StreamRTRepresentationImportanceTests.cpp
    rhi/GPUDecompressionTests.cpp
)

add_metallic_rhi_subsystem_tests(MetallicRHITestsGroomFur
    rhi/StrandRenderingTests.cpp
    rhi/StrandRenderingSimulationTests.cpp
    rhi/StrandRenderingPathTraceTests.cpp
    rhi/StrandRenderingLumenPortraitTests.cpp
    rhi/ShellFurRenderingTests.cpp
)

add_metallic_rhi_subsystem_tests(MetallicRHITestsVSM
    rhi/VirtualShadowMapTests.cpp
    rhi/VirtualShadowMapSceneTests.cpp
    rhi/VirtualShadowMapCompactBuildTests.cpp
    rhi/VirtualShadowMapPageHierarchyTests.cpp
    rhi/VirtualShadowMapAtomicRasterTests.cpp
    rhi/VirtualShadowMapQualityTests.cpp
    rhi/VirtualShadowMapTemporalTests.cpp
    rhi/VirtualShadowMapAllocatorTests.cpp
    rhi/VirtualShadowMapPhysicalPoolTests.cpp
    rhi/VirtualShadowMapBudgetTests.cpp
    rhi/VirtualShadowMapRemapTests.cpp
    rhi/VirtualShadowMapContentTests.cpp
    rhi/VirtualShadowMapPropagatedMappingTests.cpp
    rhi/VirtualShadowMapLODTests.cpp
    rhi/VirtualShadowMapAcceptanceTests.cpp
)

set_source_files_properties(
    rhi/FrameContextTests.cpp
    rhi/SurfaceCacheTests.cpp
    rhi/StreamerTests.cpp
    rhi/VirtualShadowMapSceneTests.cpp
    PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON
)

# Aggregate full-suite executable reusing all subsystem OBJECT libraries (zero
# duplicate compilation) for full-matrix runs, cross-subsystem testbench/Zorah/
# SHaRC suites, and existing scripts referencing MetallicRHITests.exe.
set(_metallic_rhi_all_objects "")
foreach(_obj_target IN LISTS METALLIC_RHI_SUBSYSTEM_OBJECT_TARGETS)
    list(APPEND _metallic_rhi_all_objects "$<TARGET_OBJECTS:${_obj_target}>")
endforeach()
add_executable(MetallicRHITests ${_metallic_rhi_all_objects})
set_target_properties(MetallicRHITests PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(MetallicRHITests PRIVATE MetallicRHITestHarness)
metallic_deploy_rhi_test_runtime(MetallicRHITests)

# Aggregate meta-target that builds all split subsystem test executables and the
# full MetallicRHITests executable in one command.
add_custom_target(MetallicRHITestsAll
    DEPENDS ${METALLIC_RHI_SUBSYSTEM_EXECUTABLES} MetallicRHITests
)

if(WIN32)
    set(METALLIC_TESTBENCH_LAYER_PATH "" CACHE PATH "Optional explicit Vulkan layer directory for isolated testbench processes")
    set(_testbench_layer_arguments)
    if(METALLIC_TESTBENCH_LAYER_PATH)
        list(APPEND _testbench_layer_arguments --tb-layer-path "${METALLIC_TESTBENCH_LAYER_PATH}")
    endif()
    add_test(NAME MetallicTestbench.Harness COMMAND MetallicRHITestsCore --tb-self-test)
    add_test(NAME MetallicTestbench.Contract COMMAND MetallicRHITests --tb-run --tb-suite contract --tb-require-all)
    add_test(NAME MetallicTestbench.Core COMMAND MetallicRHITests --tb-run --tb-suite core --tb-require-all ${_testbench_layer_arguments})
    add_test(NAME MetallicTestbench.Binding COMMAND MetallicRHITests --tb-run --tb-suite binding ${_testbench_layer_arguments})
    add_test(NAME MetallicTestbench.Sync COMMAND MetallicRHITests --tb-run --tb-suite sync --tb-validation sync ${_testbench_layer_arguments})
    add_test(NAME MetallicTestbench.SyncActivation COMMAND ${CMAKE_COMMAND}
        "-DEXECUTABLE=$<TARGET_FILE:MetallicRHITests>" "-DSOURCE=${CMAKE_SOURCE_DIR}"
        "-DLAYER_PATH=${METALLIC_TESTBENCH_LAYER_PATH}" -P "${CMAKE_CURRENT_SOURCE_DIR}/rhi/harness/VerifySyncProbe.cmake")
    set(METALLIC_TESTBENCH_REQUIRED_EXTENSIONS "" CACHE STRING "GoogleTest filter of extensions required on this reference machine")
    if(METALLIC_TESTBENCH_REQUIRED_EXTENSIONS)
        add_test(NAME MetallicTestbench.ExtensionsRequired COMMAND MetallicRHITests --tb-run --tb-suite extensions
            --tb-filter "${METALLIC_TESTBENCH_REQUIRED_EXTENSIONS}" --tb-require-all ${_testbench_layer_arguments})
        set_tests_properties(MetallicTestbench.ExtensionsRequired PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            LABELS "testbench;extensions-required" TIMEOUT 600 RESOURCE_LOCK MetallicGPU)
    endif()
    add_test(NAME MetallicTestbench.Extensions COMMAND MetallicRHITests --tb-run --tb-suite extensions ${_testbench_layer_arguments})
    add_test(NAME MetallicTestbench.Async COMMAND MetallicRHITests --tb-run --tb-suite async ${_testbench_layer_arguments})
    set_tests_properties(MetallicTestbench.Harness MetallicTestbench.Contract MetallicTestbench.Core MetallicTestbench.Async MetallicTestbench.Binding MetallicTestbench.Sync MetallicTestbench.SyncActivation MetallicTestbench.Extensions
        PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "testbench" TIMEOUT 180)
    set_tests_properties(MetallicTestbench.Extensions PROPERTIES TIMEOUT 600)
    set_tests_properties(MetallicTestbench.Core MetallicTestbench.Async MetallicTestbench.Binding MetallicTestbench.Sync MetallicTestbench.SyncActivation MetallicTestbench.Extensions PROPERTIES RESOURCE_LOCK MetallicGPU)
endif()

if(WIN32)
    set(METALLIC_TEST_SDL_RUNTIME_TARGET "")
    if(TARGET SDL3-shared)
        set(METALLIC_TEST_SDL_RUNTIME_TARGET SDL3-shared)
    elseif(TARGET SDL3::SDL3-shared)
        set(METALLIC_TEST_SDL_RUNTIME_TARGET SDL3::SDL3-shared)
    endif()

    if(METALLIC_TEST_SDL_RUNTIME_TARGET)
        # A POST_BUILD copy is skipped when MSBuild considers a test executable
        # up to date, leaving CTest unable to start after a cleaned DLL. This
        # utility target is deliberately always out of date and is shared by
        # every test executable, so building any focused test target restores
        # SDL3.dll in the common configuration output directory.
        add_custom_target(MetallicTestSDLRuntime
            COMMAND ${CMAKE_COMMAND} -E make_directory
                "$<TARGET_FILE_DIR:MetallicTaskTests>"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:${METALLIC_TEST_SDL_RUNTIME_TARGET}>"
                "$<TARGET_FILE_DIR:MetallicTaskTests>"
            DEPENDS ${METALLIC_TEST_SDL_RUNTIME_TARGET}
            COMMENT "Deploying SDL3 runtime for Metallic tests"
            VERBATIM
        )
        add_dependencies(MetallicTaskTests MetallicTestSDLRuntime)
        add_dependencies(MetallicSceneTests MetallicTestSDLRuntime)
        foreach(_rhi_test_exe IN LISTS METALLIC_RHI_SUBSYSTEM_EXECUTABLES)
            add_dependencies(${_rhi_test_exe} MetallicTestSDLRuntime)
        endforeach()
        add_dependencies(MetallicRHITests MetallicTestSDLRuntime)
        add_dependencies(MetallicNsightCaptureLauncherTests MetallicTestSDLRuntime)
        if(TARGET MetallicNRDTests)
            add_dependencies(MetallicNRDTests MetallicTestSDLRuntime)
        endif()
    endif()
endif()

add_test(
    NAME MetallicRHITests
    COMMAND MetallicRHITests
        --rhi-no-validation
        --rhi-no-html-report
        --output-dir "$<TARGET_FILE_DIR:MetallicRHITests>/rhi-test-output"
        --gtest_color=no
)
set_tests_properties(MetallicRHITests PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    LABELS "rhi;rhi-full"
    SKIP_RETURN_CODE 77
)

function(add_metallic_rhi_lane name executable filter labels timeout)
    add_test(
        NAME "${name}"
        COMMAND ${executable}
            --rhi-no-validation
            --rhi-no-html-report
            --gtest_fail_if_no_test_selected
            "--gtest_filter=${filter}"
            --output-dir "$<TARGET_FILE_DIR:${executable}>/rhi-test-output/${name}"
            --gtest_color=no
    )
    set_tests_properties("${name}" PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        LABELS "${labels}"
        SKIP_RETURN_CODE 77
        TIMEOUT "${timeout}"
    )
endfunction()

# Shared fast/full filter building blocks for disjoint subsystem executables.
# Because each subsystem executable contains a disjoint slice of test sources,
# applying the canonical fast/full filter preserves 100% of rhi-fast/rhi-full
# coverage with zero cross-lane overlap while letting each lane build/link only
# its own subsystem executable.
set(_metallic_rhi_fast_positive
    "RHIValidation.*:RHIResource.*:RHICommand.*:DeviceGeneratedCommands.*:PipelineRecipe.*:ColorSpace.*:ShaderArtifactFixture.*:RHIRendering.*render_graph*:RHIRendering.*render_pass*:RHIRendering.*final_blit*:RHIRendering.*rtxdi*:RHIRendering.*auto_exposure*:RHIRendering.*color_*:RHIRendering.*display_*:RHIRendering.*editor_*:RHIRendering.*frame_context*:RHIRendering.*material*:RHIRendering.*openpbr*:RHIRendering.*fiber*:RHIRendering.*lookdev*:RHIRendering.*slider_debug*:RHIRendering.*volumetric*:RHIRendering.*atmosphere*:RHIRendering.*cloud*:RHIRendering.*celestial*:RHIRendering.*environment*:RHIRendering.*dynamic_world*:RHIRendering.*photometric*:RHIRendering.*surface_cache*:RHIRendering.*distance_field*:RHIRendering.*radiance_cache*:RHIRendering.*regir*:RHIRendering.*spherical_harmonics*:RHIRendering.*stream_*:RHIRendering.*meshlet*:RHIRendering.*clas*:RHIRendering.*cluster_*:RHIRendering.*tessellation*:RHIRendering.*gpu_driven*:RHIRendering.*hzb*:RHIRendering.*hybrid_raster*:RHIRendering.*visibility*:RHIRendering.*unified_top*:RHIRendering.*ray_tracing*:RHIRendering.*ray_*:RHIRendering.*sparse_buffer*:RHIRendering.*native_strand*:RHIRendering.*groom*:RHIRendering.*shell_fur*")
set(_metallic_rhi_fast_heavy_exclude
    "*virtual_shadow_map*:*sharc*:*benchmark*:*minizorah*:*zorah*:RHIResource.material_program_guide_compile:*render_graph_openpbr_pathtracing_debug_views*:*render_graph_openpbr_pathtracing_sample_preview*:*render_graph_streamed_async_acceleration_structure*:*render_graph_gpu_driven_streamasset_pass_smoke*:*render_graph_visibility_hzb_second_frame_aliasing*:*render_graph_gpu_driven_composed_stream_render*:*render_graph_scene_path_trace_material_textures_preview*:*material_graph_scene*:*material_closure_openpbr_stages*:*material_program_binning_single_foreground*:*material_coverage_winner_shadow_ray*:*material_coverage_slab_winner_shadow_ray*:*material_program_binning_sparse*:*material_fiber_asset_rendering*:*material_closure_fused_split_ab*:*material_openpbr_native_equivalence*:*material_runtime_hdr_capture*:*material_value_closure_scene*:*material_value_lookdev*:*material_slab_furnace_sample_render*:*material_phase0_baseline*:*material_asset_phase0_equivalence*:*material_feature_policy_rendering*:*slider_debug_lookdev_capture*:*openpbr_lookdev_reference_capture*:*color_grading_lookdev_capture*:*lookdev_render_paths*:*physical_environment_raster_pt_cases*:*physical_environment_source_and_history*:*cloud_transport_weather_shadow_domains*:*atmosphere_actual_primary_ray_origin*:*celestial_raster_pt_fixed_slots*:*atmosphere_moon_longitude_seam*:*environment_importance_mip_dimensions*:*lumen_surface_cache_rect_diffuse*:*lumen_surface_cache_rect_regir*:*atmosphere_orbital_limb_lookup_reference*:*atmosphere_spectral_transport_limits*:*lumen_surface_cache_hardware_rect*:*dynamic_world_raster_pt_cases*:*volumetric_fog_homogeneous_transport*:*lumen_surface_cache_hardware_punctual*:*lumen_surface_cache_capture*:*stream_closest_shadow_hit*:*lumen_classified_reflections*:*stream_cluster_cull_classify_equivalence*:*stream_group_raster_boundaries*:RHIRendering.gpu_driven_sponza_*:*gpu_driven_temporal_occlusion_equivalence*:*hzb_spd_conservative_reduction*:*hzb_spd_visibility_equivalence_timing*:*visibility_buffer_bindless_decals*:*visibility_buffer_abeautiful_game_transmission*:*stream_indexed_mesh_raster_equivalence*:*tessellation_recursive_render*:*tessellation_displacement_render*:*composed_stream_raster_legacy*:*composed_stream_raster_plane*:*composed_stream_raster_cooperative*:*composed_stream_raster_work_bins*:*scene_clas_tessellation_templates_c*:*unified_top_level_partitioned*:*unified_top_level_standard_native*:*scene_clas_attributes_authored_tangents*:*scene_clas_attributes_native*:*stream_rt_representation_parallel_admission*:*stream_rt_representation_importance*:*hybrid_raster_depth_coverage_and_overflow*:*meshlet_lod_stream_scene_runtime_cut*:*stream_cluster_candidates_stable_parallel*:*groom_ray_tracing_lss_and_aabb_parity*:*groom_lumen_translucency_volume_cornell_compare*:*groom_portrait_lumen_skin_bounce_compare*:*groom_lumen_radiance_cache_cornell_compare*:*native_strand_visibility*:*shell_fur_textured_vsm_lumen_rendering*:*shell_fur_m2_lod_fins_dynamics_and_perf*:*groom_mesh_shader_lumen_l2_l3_parity*:*groom_pathtracing_lss_sample_smoke*:*groom_raster_vs_pathtrace_lss_compare*:*groom_lumen_screen_trace_hair_bounce_compare*:*groom_portrait_lumen_hair_taa_compat*")
set(_metallic_rhi_harness_core_tests
    "RHICommand.buffer_sequence:RHIValidation.buffer_range_cpu_contract:RHICommand.buffer_copy_offset_readback")
set(_metallic_rhi_full_positive "${_metallic_rhi_fast_positive}:RHIRendering.lumen_classified_reflections")
set(_metallic_rhi_full_exclude "*virtual_shadow_map*:*sharc*:*benchmark*:*minizorah*:*zorah*:${_metallic_rhi_harness_core_tests}")

# Disjoint Fast iteration CTest lanes (ctest -L rhi-fast, target <= 5 min, zero cross-lane overlap).
# Each subsystem lane invokes its own independent subsystem executable; tests registered
# directly inside MetallicRHITestHarness run exclusively in MetallicRHITests.Core.
add_metallic_rhi_lane(MetallicRHITests.Core
    MetallicRHITestsCore
    "${_metallic_rhi_fast_positive}-${_metallic_rhi_fast_heavy_exclude}"
    "rhi;rhi-fast;rhi-core" 300)
add_metallic_rhi_lane(MetallicRHITests.RenderGraph
    MetallicRHITestsRenderGraph
    "${_metallic_rhi_fast_positive}-${_metallic_rhi_fast_heavy_exclude}:${_metallic_rhi_harness_core_tests}"
    "rhi;rhi-fast;rhi-render-graph" 300)
add_metallic_rhi_lane(MetallicRHITests.Material
    MetallicRHITestsMaterial
    "${_metallic_rhi_fast_positive}-${_metallic_rhi_fast_heavy_exclude}:${_metallic_rhi_harness_core_tests}"
    "rhi;rhi-fast;rhi-material" 300)
add_metallic_rhi_lane(MetallicRHITests.LightingEnv
    MetallicRHITestsLightingEnv
    "${_metallic_rhi_fast_positive}-${_metallic_rhi_fast_heavy_exclude}:${_metallic_rhi_harness_core_tests}"
    "rhi;rhi-fast;rhi-lighting" 300)
add_metallic_rhi_lane(MetallicRHITests.StreamingRT
    MetallicRHITestsStreamingRT
    "${_metallic_rhi_fast_positive}-${_metallic_rhi_fast_heavy_exclude}:${_metallic_rhi_harness_core_tests}"
    "rhi;rhi-fast;rhi-streaming" 300)
add_metallic_rhi_lane(MetallicRHITests.GroomFur
    MetallicRHITestsGroomFur
    "RHIRendering.*native_strand*:RHIRendering.*groom*:RHIRendering.*shell_fur*:RHIResource.*groom*:RHIResource.*shell_fur*-*benchmark*:*groom_ray_tracing_lss_and_aabb_parity*:*groom_lumen_translucency_volume_cornell_compare*:*groom_portrait_lumen_skin_bounce_compare*:*groom_lumen_radiance_cache_cornell_compare*:*native_strand_visibility*:*shell_fur_textured_vsm_lumen_rendering*:*shell_fur_m2_lod_fins_dynamics_and_perf*:*groom_mesh_shader_lumen_l2_l3_parity*:*groom_pathtracing_lss_sample_smoke*:*groom_raster_vs_pathtrace_lss_compare*:*groom_lumen_screen_trace_hair_bounce_compare*:*groom_portrait_lumen_hair_taa_compat*"
    "rhi;rhi-fast;rhi-groom" 300)
add_metallic_rhi_lane(MetallicRHITests.VSM.Fast
    MetallicRHITestsVSM
    "RHIResource.*virtual_shadow_map*:RHIRendering.virtual_shadow_map_temporal_lifecycle:RHIRendering.virtual_shadow_map_temporal_jitter:RHIRendering.virtual_shadow_map_clean_direct_build:RHIRendering.virtual_shadow_map_physical_hzb:RHIRendering.virtual_shadow_map_demand_feedback_lifecycle:RHIRendering.virtual_shadow_map_atomic_micro_raster:RHIRendering.virtual_shadow_map_physical_pool:RHIRendering.virtual_shadow_map_filter_demand:RHIRendering.virtual_shadow_map_compact_build_arguments:RHIRendering.virtual_shadow_map_page_hierarchy:RHIRendering.virtual_shadow_map_directional_basis:RHIRendering.virtual_shadow_map_remap:RHIRendering.virtual_shadow_map_scroll_precision"
    "rhi;rhi-fast;rhi-vsm" 300)

# Companion Full subsystem lanes (heavy scenes, equivalence matrices, and extended coverage).
add_metallic_rhi_lane(MetallicRHITests.RenderGraph.Full
    MetallicRHITestsRenderGraph
    "${_metallic_rhi_full_positive}-${_metallic_rhi_full_exclude}"
    "rhi;rhi-full;rhi-render-graph" 300)
add_metallic_rhi_lane(MetallicRHITests.Material.Full
    MetallicRHITestsMaterial
    "${_metallic_rhi_full_positive}-${_metallic_rhi_full_exclude}"
    "rhi;rhi-full;rhi-material" 600)
add_metallic_rhi_lane(MetallicRHITests.LightingEnv.Full
    MetallicRHITestsLightingEnv
    "${_metallic_rhi_full_positive}-${_metallic_rhi_full_exclude}"
    "rhi;rhi-full;rhi-lighting" 420)
add_metallic_rhi_lane(MetallicRHITests.StreamingRT.Full
    MetallicRHITestsStreamingRT
    "${_metallic_rhi_full_positive}-${_metallic_rhi_full_exclude}"
    "rhi;rhi-full;rhi-streaming" 600)
add_metallic_rhi_lane(MetallicRHITests.GroomFur.Full
    MetallicRHITestsGroomFur
    "RHIRendering.*native_strand*:RHIRendering.*groom*:RHIRendering.*shell_fur*:RHIResource.*groom*:RHIResource.*shell_fur*-*benchmark*"
    "rhi;rhi-full;rhi-groom" 480)
add_metallic_rhi_lane(MetallicRHITests.VSM.Full
    MetallicRHITestsVSM
    "*virtual_shadow_map*"
    "rhi;rhi-full;rhi-vsm" 900)
add_metallic_rhi_lane(MetallicRHITests.SHaRC
    MetallicRHITests
    "*sharc*"
    "rhi;rhi-full;rhi-sharc" 300)
add_metallic_rhi_lane(MetallicRHITests.Zorah
    MetallicRHITests
    "*minizorah*:*zorah*"
    "rhi;rhi-full;rhi-zorah" 600)

add_test(NAME MetallicRHIFilterSelectionTests COMMAND ${CMAKE_COMMAND}
    "-DRHI_EXECUTABLE=$<TARGET_FILE:MetallicRHITests>"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/cmake/RHIFilterSelectionTests.cmake")
set_tests_properties(MetallicRHIFilterSelectionTests PROPERTIES LABELS "rhi;tools;cpu" TIMEOUT 180)

add_test(NAME MetallicResourceInspectorSmoke
    COMMAND ${CMAKE_COMMAND} -E env METALLIC_SMOKE_TEST_HIDDEN=1
        $<TARGET_FILE:Metallic> --skip-shader-warmup
        --resource-inspector-smoke "${CMAKE_CURRENT_BINARY_DIR}/resource-inspector-evidence")
set_tests_properties(MetallicResourceInspectorSmoke PROPERTIES
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "editor;rhi;resource-inspector" TIMEOUT 120)

if(METALLIC_HAS_DLSS_NR)
    add_test(NAME MetallicDLSSNRRuntimeTests COMMAND MetallicRHITestsRenderGraph
        --rhi-streamline --filter dlss_nr_runtime --rhi-no-validation --rhi-no-html-report
        --output-dir "$<TARGET_FILE_DIR:MetallicRHITestsRenderGraph>/dlss-nr-output")
    set_tests_properties(MetallicDLSSNRRuntimeTests PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "rhi;dlss-nr" SKIP_RETURN_CODE 77 TIMEOUT 120)
endif()

# Pure feature negotiation and property snapshot tests; no Vulkan loader, GPU, or optional SDK required.
add_executable(MetallicVulkanDeviceFeaturesTests
    rhi/VulkanDeviceFeaturesTests.cpp
    rhi/VulkanDevicePropertiesTests.cpp
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/GAPI/Vulkan/VulkanDeviceProperties.cpp")
target_include_directories(MetallicVulkanDeviceFeaturesTests PRIVATE "${CMAKE_SOURCE_DIR}/Source")
target_link_libraries(MetallicVulkanDeviceFeaturesTests PRIVATE metallic::volk GTest::gtest_main)
if(MSVC)
    target_compile_options(MetallicVulkanDeviceFeaturesTests PRIVATE /EHsc)
endif()
add_test(NAME MetallicVulkanDeviceFeaturesTests COMMAND MetallicVulkanDeviceFeaturesTests --gtest_color=no)
set_tests_properties(MetallicVulkanDeviceFeaturesTests PROPERTIES LABELS "rhi;device" TIMEOUT 30)

# Shader object binary persistence format tests; no Vulkan loader, GPU, or optional SDK required.
add_executable(MetallicShaderObjectCacheFileTests
    rhi/ShaderObjectCacheFileTests.cpp
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/GAPI/ShaderObjectCacheFile.cpp")
target_include_directories(MetallicShaderObjectCacheFileTests PRIVATE "${CMAKE_SOURCE_DIR}/Source")
target_link_libraries(MetallicShaderObjectCacheFileTests PRIVATE GTest::gtest_main Threads::Threads)
if(MSVC)
    target_compile_options(MetallicShaderObjectCacheFileTests PRIVATE /EHsc /utf-8)
endif()
add_test(NAME MetallicShaderObjectCacheFileTests COMMAND MetallicShaderObjectCacheFileTests --gtest_color=no)
set_tests_properties(MetallicShaderObjectCacheFileTests PROPERTIES LABELS "shader;cache" TIMEOUT 30)

add_executable(MetallicNativeBinaryCacheFileTests
    rhi/NativeBinaryCacheFileTests.cpp
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/GAPI/NativeBinaryCacheFile.cpp")
target_include_directories(MetallicNativeBinaryCacheFileTests PRIVATE "${CMAKE_SOURCE_DIR}/Source")
target_link_libraries(MetallicNativeBinaryCacheFileTests PRIVATE GTest::gtest_main Threads::Threads)
if(MSVC)
    target_compile_options(MetallicNativeBinaryCacheFileTests PRIVATE /EHsc /utf-8)
endif()
add_test(NAME MetallicNativeBinaryCacheFileTests COMMAND MetallicNativeBinaryCacheFileTests --gtest_color=no)
set_tests_properties(MetallicNativeBinaryCacheFileTests PROPERTIES LABELS "shader;cache;cpu" TIMEOUT 30)

# Deferred persistence scheduling is host-only and needs no renderer or GPU.
add_executable(MetallicDeferredShaderCacheWriterTests
    rhi/DeferredShaderCacheWriterTests.cpp
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Core/DeferredShaderCacheWriter.cpp")
target_include_directories(MetallicDeferredShaderCacheWriterTests PRIVATE "${CMAKE_SOURCE_DIR}/Source")
target_link_libraries(MetallicDeferredShaderCacheWriterTests PRIVATE GTest::gtest_main Threads::Threads)
if(MSVC)
    target_compile_options(MetallicDeferredShaderCacheWriterTests PRIVATE /EHsc /utf-8)
endif()
add_test(NAME MetallicDeferredShaderCacheWriterTests COMMAND MetallicDeferredShaderCacheWriterTests --gtest_color=no)
set_tests_properties(MetallicDeferredShaderCacheWriterTests PROPERTIES LABELS "shader;cache" TIMEOUT 30)

# Device-local object reuse and single-flight contracts are deterministic without a GPU.
add_executable(MetallicNativePipelineCacheTests
    rhi/NativePipelineCacheTests.cpp
    rhi/PipelineCreationHistoryTests.cpp
    rhi/NativeShaderWarmupScheduleTests.cpp
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Core/PipelineCreationHistory.cpp"
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Core/NativePipelineCache.cpp"
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Core/ShaderHotReloadCapture.cpp"
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/GAPI/ShaderSpecialization.cpp")
target_include_directories(MetallicNativePipelineCacheTests PRIVATE "${CMAKE_SOURCE_DIR}/Source")
target_link_libraries(MetallicNativePipelineCacheTests PRIVATE GTest::gtest_main Threads::Threads nlohmann_json)
if(MSVC)
    target_compile_options(MetallicNativePipelineCacheTests PRIVATE /EHsc /utf-8)
endif()
add_test(NAME MetallicNativePipelineCacheTests COMMAND MetallicNativePipelineCacheTests --gtest_color=no)
set_tests_properties(MetallicNativePipelineCacheTests PROPERTIES LABELS "shader;cache;cpu" TIMEOUT 30)

add_test(NAME MetallicShaderObjectBinaryProcessSmoke COMMAND ${CMAKE_COMMAND}
    "-DRHI_EXECUTABLE=$<TARGET_FILE:MetallicRHITestsCore>"
    "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/shader-object-binary-process"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/rhi/RunShaderObjectBinarySmoke.cmake")
set_tests_properties(MetallicShaderObjectBinaryProcessSmoke PROPERTIES LABELS "rhi;shader;cache"
    RESOURCE_LOCK MetallicGPU TIMEOUT 210)

add_test(NAME MetallicShaderObjectBinaryRenderingSmoke COMMAND ${CMAKE_COMMAND}
    "-DRHI_EXECUTABLE=$<TARGET_FILE:MetallicRHITests>"
    "-DTEST_DIRECTORY=${CMAKE_CURRENT_BINARY_DIR}/shader-object-binary-rendering"
    -P "${CMAKE_CURRENT_SOURCE_DIR}/rhi/RunShaderObjectBinaryRendering.cmake")
set_tests_properties(MetallicShaderObjectBinaryRenderingSmoke PROPERTIES LABELS "rhi;shader;cache"
    RESOURCE_LOCK MetallicGPU TIMEOUT 120)

# Small host-side tests for callback ownership and loss accounting; no Vulkan device.
add_executable(MetallicShaderPrintfTests
    rhi/ShaderPrintfTests.cpp
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/GAPI/Vulkan/VulkanShaderPrintf.cpp")
target_include_directories(MetallicShaderPrintfTests PRIVATE "${CMAKE_SOURCE_DIR}/Source")
target_link_libraries(MetallicShaderPrintfTests PRIVATE metallic::volk GTest::gtest_main)
if(MSVC)
    target_compile_options(MetallicShaderPrintfTests PRIVATE /EHsc)
endif()
add_test(NAME MetallicShaderPrintfTests COMMAND MetallicShaderPrintfTests --gtest_color=no)
set_tests_properties(MetallicShaderPrintfTests PROPERTIES LABELS "rhi;shader-printf" TIMEOUT 30)

option(METALLIC_REQUIRE_PYTHON_TESTS "Require Python for CPU tooling regressions" OFF)
if(METALLIC_REQUIRE_PYTHON_TESTS)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
else()
    find_package(Python3 QUIET COMPONENTS Interpreter)
endif()
if(Python3_Interpreter_FOUND)
    add_test(NAME MetallicAgentDebugTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/debug/TestMetallicAgent.py")
    set_tests_properties(MetallicAgentDebugTests PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "debug;tools;cpu" TIMEOUT 180)
    if(NOT METALLIC_REQUIRE_PYTHON_TESTS)
        set_tests_properties(MetallicAgentDebugTests PROPERTIES SKIP_RETURN_CODE 77)
    endif()
    # The CPU preset builds metallicctl but not the LookDev editor executable.
    # CTest includes a test when any one of its labels matches the preset.
    if(TARGET LookDev)
        set(lookdev_debug_test "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunLookDevDebugSmoke.py" --executable "$<TARGET_FILE:LookDev>")
        add_test(NAME MetallicLookDevDebugArguments COMMAND ${lookdev_debug_test} --arguments-only)
        set_tests_properties(MetallicLookDevDebugArguments PROPERTIES
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "editor;lookdev;cpu" TIMEOUT 120)
        if(WIN32 AND TARGET MetallicCtl)
            list(APPEND lookdev_debug_test --ctl "$<TARGET_FILE:MetallicCtl>")
        endif()
        add_test(NAME MetallicLookDevDebugSmoke COMMAND ${lookdev_debug_test} --path-trace)
        set_tests_properties(MetallicLookDevDebugSmoke PROPERTIES
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "editor;lookdev;gpu"
            SKIP_RETURN_CODE 77 RESOURCE_LOCK MetallicEditor TIMEOUT 1500)
        set(lookdev_record_test "${Python3_EXECUTABLE}" -B
            "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunLookDevRecordSmoke.py" --executable "$<TARGET_FILE:LookDev>")
        add_test(NAME MetallicLookDevRecordArguments COMMAND ${lookdev_record_test} --arguments-only)
        set_tests_properties(MetallicLookDevRecordArguments PROPERTIES
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "editor;lookdev;cpu" TIMEOUT 60)
        find_program(METALLIC_FFMPEG_EXECUTABLE NAMES ffmpeg)
        if(METALLIC_FFMPEG_EXECUTABLE)
            add_test(NAME MetallicLookDevRecordSmoke COMMAND ${lookdev_record_test}
                --ffmpeg "${METALLIC_FFMPEG_EXECUTABLE}")
            set_tests_properties(MetallicLookDevRecordSmoke PROPERTIES
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "editor;lookdev;gpu" RESOURCE_LOCK MetallicEditor TIMEOUT 1500)
        endif()
    endif()
    add_test(NAME MetallicProjectAssetTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/TestInitializeProject.py")
    set_tests_properties(MetallicProjectAssetTests PROPERTIES
        LABELS "scene;character;cpu" TIMEOUT 30)
    add_test(NAME MetallicGeminiCharacterTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/TestGeminiCharacter.py")
    set_tests_properties(MetallicGeminiCharacterTests PROPERTIES
        LABELS "scene;character;cpu" SKIP_RETURN_CODE 77 TIMEOUT 30)
    add_test(NAME MetallicTerrainLayerAssetTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/TestTerrainLayerAsset.py")
    set_tests_properties(MetallicTerrainLayerAssetTests PROPERTIES
        LABELS "terrain;cpu" SKIP_RETURN_CODE 77 TIMEOUT 30)
    if(TARGET Metallic)
        if(CMAKE_GENERATOR MATCHES "^Ninja")
            set(terrain_material_reimport_ninja "${CMAKE_MAKE_PROGRAM}")
        else()
            find_program(terrain_material_reimport_ninja NAMES ninja ninja-build)
        endif()
        if(terrain_material_reimport_ninja)
            set(terrain_material_reimport_command
                "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/RunTerrainMaterialReimportRegression.py"
                --cmake "${CMAKE_COMMAND}" --ninja "${terrain_material_reimport_ninja}"
                --cooker "$<TARGET_FILE:Metallic>"
                --output-root "${CMAKE_CURRENT_BINARY_DIR}/terrain-material-reimport")
            add_custom_target(MetallicTerrainMaterialReimportRegression
                COMMAND ${terrain_material_reimport_command}
                DEPENDS Metallic
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
                USES_TERMINAL
                VERBATIM)
            add_test(NAME MetallicTerrainMaterialReimportRegression COMMAND ${terrain_material_reimport_command})
            set_tests_properties(MetallicTerrainMaterialReimportRegression PROPERTIES
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "terrain;cpu"
                SKIP_RETURN_CODE 77 TIMEOUT 180)
        endif()
    endif()
    function(add_metallic_terrain_streaming_regression name tiles sample output timeout)
        if(NOT TARGET ${sample})
            return()
        endif()
        set(command
            "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/Tools/Perf/RunTerrainStreamingRegression.py"
            --executable "$<TARGET_FILE:MetallicRHITests>"
            --tiles-per-axis ${tiles}
            --output "${CMAKE_CURRENT_BINARY_DIR}/${output}")
        add_custom_target(${name}
            COMMAND ${command}
            DEPENDS MetallicRHITests ${sample}
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            USES_TERMINAL
            VERBATIM)
        add_test(NAME ${name} COMMAND ${command})
        set_tests_properties(${name} PROPERTIES
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "rhi;terrain" RESOURCE_LOCK MetallicGPU TIMEOUT ${timeout})
    endfunction()
    add_metallic_terrain_streaming_regression(MetallicTerrainStreamingRegression 4
        MetallicTerrainBlocks4x4VSMSample terrain-streaming-regression 600)
    add_metallic_terrain_streaming_regression(MetallicTerrain8x8StreamingRegression 8
        MetallicTerrainBlocks8x8VSMSample terrain-streaming-regression-8x8 1200)
    function(add_metallic_terrain_layer_regression name variant sample output_root)
        if(NOT TARGET ${sample})
            return()
        endif()
        set(command
            "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/Tools/Perf/TerrainLayerAcceptance.py" run
            --variant ${variant}
            --executable "$<TARGET_FILE:MetallicRHITests>"
            --output-root "${CMAKE_CURRENT_BINARY_DIR}/${output_root}")
        add_custom_target(${name}
            COMMAND ${command}
            DEPENDS MetallicRHITests ${sample}
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            USES_TERMINAL
            VERBATIM)
        add_test(NAME ${name} COMMAND ${command})
        set_tests_properties(${name} PROPERTIES
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "rhi;terrain"
            RESOURCE_LOCK MetallicGPU TIMEOUT 1800)
    endfunction()
    add_metallic_terrain_layer_regression(MetallicTerrainLayerRegression legacy
        MetallicTerrainLayers16x16VSMSample terrain-layer-regression)
    add_metallic_terrain_layer_regression(MetallicTerrainMultilayerRegression multilayer
        MetallicTerrainMultilayer16x16VSMSample terrain-multilayer-regression)
    if(TARGET MetallicTerrainRegionsSample)
        set(terrain_region_regression
            "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/Tools/Perf/TerrainRegionStreamingAcceptance.py" run
            --executable "$<TARGET_FILE:MetallicRHITests>"
            --output "${CMAKE_CURRENT_BINARY_DIR}/terrain-region-streaming-regression" --round-trip)
        add_custom_target(MetallicTerrainRegionStreamingRegression
            COMMAND ${terrain_region_regression}
            DEPENDS MetallicRHITests MetallicTerrainRegionsSample
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            USES_TERMINAL
            VERBATIM)
        add_test(NAME MetallicTerrainRegionStreamingRegression COMMAND ${terrain_region_regression})
        set_tests_properties(MetallicTerrainRegionStreamingRegression PROPERTIES
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "rhi;terrain"
            RESOURCE_LOCK MetallicGPU TIMEOUT 1200)
    endif()
    if(TARGET MetallicAncientRiftValley2x2Sample)
        set(ancient_rift_acceptance
            "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/Tools/Perf/AncientRiftValleyAcceptance.py" run
            --executable "$<TARGET_FILE:MetallicRHITests>"
            --output "${CMAKE_CURRENT_BINARY_DIR}/ancient-rift-valley-2x2")
        add_custom_target(MetallicAncientRiftValley2x2Regression
            COMMAND ${ancient_rift_acceptance}
            DEPENDS MetallicRHITests MetallicAncientRiftValley2x2Sample
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            USES_TERMINAL VERBATIM)
        add_test(NAME MetallicAncientRiftValley2x2Regression COMMAND ${ancient_rift_acceptance})
        set_tests_properties(MetallicAncientRiftValley2x2Regression PROPERTIES
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "rhi;terrain" RESOURCE_LOCK MetallicGPU TIMEOUT 2700)
        if(CMAKE_GENERATOR MATCHES "^Ninja")
            set(ancient_rift_reimport_ninja "${CMAKE_MAKE_PROGRAM}")
        else()
            find_program(ancient_rift_reimport_ninja NAMES ninja ninja-build)
        endif()
        if(ancient_rift_reimport_ninja)
            set(ancient_rift_reimport
                "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/RunAncientRiftValleyMaterialReimport.py"
                --cmake "${CMAKE_COMMAND}" --ninja "${ancient_rift_reimport_ninja}"
                --cooker "$<TARGET_FILE:MetallicMeshletCook>"
                --output-root "${CMAKE_CURRENT_BINARY_DIR}/ancient-rift-valley-material-reimport")
            add_custom_target(MetallicAncientRiftValley2x2MaterialReimportRegression
                COMMAND ${ancient_rift_reimport}
                DEPENDS MetallicMeshletCook
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
                USES_TERMINAL VERBATIM)
            add_test(NAME MetallicAncientRiftValley2x2MaterialReimportRegression COMMAND ${ancient_rift_reimport})
            set_tests_properties(MetallicAncientRiftValley2x2MaterialReimportRegression PROPERTIES
                WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "cpu;terrain" SKIP_RETURN_CODE 77 TIMEOUT 900)
        endif()
    endif()
    if(TARGET MetallicAncientRiftValley4x4Sample)
        set(ancient_rift_world_acceptance
            "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/Tools/Perf/AncientRiftValleyWorldAcceptance.py" run
            --executable "$<TARGET_FILE:MetallicRHITests>"
            --scene "${METALLIC_ANCIENT_RIFT_VALLEY_4X4_DIRECTORY}/ancient_rift_valley_4x4.gltf"
            --output "${CMAKE_CURRENT_BINARY_DIR}/ancient-rift-valley-4x4")
        add_custom_target(MetallicAncientRiftValley4x4Regression
            COMMAND ${ancient_rift_world_acceptance}
            DEPENDS MetallicRHITests MetallicAncientRiftValley4x4Sample
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            USES_TERMINAL VERBATIM)
        add_test(NAME MetallicAncientRiftValley4x4Regression COMMAND ${ancient_rift_world_acceptance})
        set_tests_properties(MetallicAncientRiftValley4x4Regression PROPERTIES
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "rhi;terrain" RESOURCE_LOCK MetallicGPU TIMEOUT 1800)
    endif()
    if(TARGET MetallicTerrainPlacement16x16VSMSample)
        add_test(NAME MetallicTerrainPlacementEditorSmoke
            COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/editor/RunTerrainPlacementSmoke.py"
                --executable "$<TARGET_FILE:Metallic>" --output "${CMAKE_CURRENT_BINARY_DIR}/terrain-placement-editor")
        set_tests_properties(MetallicTerrainPlacementEditorSmoke PROPERTIES
            WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "editor;rhi;terrain"
            RESOURCE_LOCK MetallicEditor TIMEOUT 1200)
    endif()
    add_test(NAME MetallicCIPresetTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestCIPreset.py"
            --build-dir "${CMAKE_BINARY_DIR}")
    set_tests_properties(MetallicCIPresetTests PROPERTIES LABELS "build;tools;cpu" TIMEOUT 30)
    add_test(NAME MetallicCPUWorkflowTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestCPUWorkflow.py")
    set_tests_properties(MetallicCPUWorkflowTests PROPERTIES LABELS "build;tools;cpu" TIMEOUT 30)
    add_test(NAME MetallicRequiredTestLaneTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestRunRequiredTests.py")
    set_tests_properties(MetallicRequiredTestLaneTests PROPERTIES LABELS "tools;cpu;skip-policy" TIMEOUT 60)
    add_test(NAME MetallicSceneSkipReceiptTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestSceneSkipReceipt.py"
            --executable "$<TARGET_FILE:MetallicSceneTests>")
    set_tests_properties(MetallicSceneSkipReceiptTests PROPERTIES LABELS "tools;cpu;skip-policy" TIMEOUT 30)
    add_test(NAME MetallicFinalBlitPipelineInventoryTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestFinalBlitPipelineInventory.py")
    set_tests_properties(MetallicFinalBlitPipelineInventoryTests PROPERTIES LABELS "tools;cpu;skip-policy" TIMEOUT 30)
    add_test(NAME MetallicTestResultSummaryTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestSummarizeTestResults.py")
    set_tests_properties(MetallicTestResultSummaryTests PROPERTIES LABELS "tools;cpu;skip-policy" TIMEOUT 30)
    add_test(NAME MetallicEditorSkipMatrixTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestEditorSkipMatrix.py")
    set_tests_properties(MetallicEditorSkipMatrixTests PROPERTIES LABELS "tools;cpu;skip-policy" TIMEOUT 30)
    add_test(NAME MetallicPathTraceSSAEvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestPathTraceSSA.py")
    set_tests_properties(MetallicPathTraceSSAEvidenceTests PROPERTIES LABELS "shader;perf;cpu" TIMEOUT 120)
    add_test(NAME MetallicPathTraceTraversalEvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestPathTraceTraversal.py")
    set_tests_properties(MetallicPathTraceTraversalEvidenceTests PROPERTIES LABELS "shader;perf;cpu" TIMEOUT 60)
    add_test(NAME MetallicVkGltfSEREvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestVkGltfSER.py")
    set_tests_properties(MetallicVkGltfSEREvidenceTests PROPERTIES LABELS "shader;perf;cpu" TIMEOUT 60)
    add_test(NAME MetallicSimpleBSDFGenericEvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestSimpleBSDFGeneric.py")
    set_tests_properties(MetallicSimpleBSDFGenericEvidenceTests PROPERTIES LABELS "shader;perf;cpu" TIMEOUT 60)
    add_test(NAME MetallicSimpleBSDFGPUEvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestSimpleBSDFGPU.py")
    set_tests_properties(MetallicSimpleBSDFGPUEvidenceTests PROPERTIES LABELS "shader;perf;cpu" TIMEOUT 60)
    add_test(NAME MetallicPathTraceFunctionBoundaryEvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestPathTraceFunctionBoundaries.py")
    set_tests_properties(MetallicPathTraceFunctionBoundaryEvidenceTests PROPERTIES LABELS "shader;perf;cpu" TIMEOUT 120)
    add_test(NAME MetallicPathTraceMaterialReadEvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestPathTraceMaterialReads.py")
    set_tests_properties(MetallicPathTraceMaterialReadEvidenceTests PROPERTIES LABELS "shader;perf;cpu" TIMEOUT 120)
    add_test(NAME MetallicPathTraceBackendNativeEvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestPathTraceBackendNative.py")
    set_tests_properties(MetallicPathTraceBackendNativeEvidenceTests PROPERTIES LABELS "shader;perf;cpu" TIMEOUT 60)
    add_test(NAME MetallicPathTraceBackendDispatchEvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestPathTraceBackendDispatch.py")
    set_tests_properties(MetallicPathTraceBackendDispatchEvidenceTests PROPERTIES LABELS "shader;perf;cpu" TIMEOUT 60)
    add_test(NAME MetallicPathTraceBackendRenderingEvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestPathTraceBackendRendering.py")
    set_tests_properties(MetallicPathTraceBackendRenderingEvidenceTests PROPERTIES LABELS "shader;perf;cpu" TIMEOUT 30)
    add_test(NAME MetallicPathTraceBackendEvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestPathTraceBackend.py")
    set_tests_properties(MetallicPathTraceBackendEvidenceTests PROPERTIES LABELS "shader;perf;cpu" TIMEOUT 60)
    add_test(NAME MetallicShaderPostprocessEvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/perf/TestMeasureShaderPostprocess.py")
    set_tests_properties(MetallicShaderPostprocessEvidenceTests PROPERTIES LABELS "shader;perf;cpu")
    add_test(NAME MetallicShaderModuleOwnershipTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/TestShaderModules.py")
    set_tests_properties(MetallicShaderModuleOwnershipTests PROPERTIES LABELS "shader;architecture;tools;cpu" TIMEOUT 30)
    add_test(NAME MetallicShaderModuleOwnershipAudit
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/Tools/CheckShaderModules.py" --root "${CMAKE_SOURCE_DIR}")
    set_tests_properties(MetallicShaderModuleOwnershipAudit PROPERTIES LABELS "shader;architecture;tools;cpu" TIMEOUT 30)
    add_test(NAME MetallicRepositoryConventionsTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/TestRepositoryConventions.py")
    set_tests_properties(MetallicRepositoryConventionsTests PROPERTIES LABELS "architecture;tools;cpu" TIMEOUT 30)
    add_test(NAME MetallicRepositoryConventionsAudit
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/Tools/CheckRepositoryConventions.py" --root "${CMAKE_SOURCE_DIR}")
    set_tests_properties(MetallicRepositoryConventionsAudit PROPERTIES LABELS "architecture;tools;cpu" TIMEOUT 60)
    add_test(NAME MetallicSceneStreamingBoundaryAudit
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/Tools/CheckSceneStreamingBoundary.py")
    set_tests_properties(MetallicSceneStreamingBoundaryAudit PROPERTIES LABELS "render;architecture;tools;cpu" TIMEOUT 30)
    add_test(NAME MetallicCIStaticAuditsTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/TestCIStaticAudits.py")
    set_tests_properties(MetallicCIStaticAuditsTests PROPERTIES LABELS "architecture;build;tools;cpu" TIMEOUT 60)
    add_test(NAME MetallicCompareRenderFramesTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/tools/TestCompareRenderFrames.py")
    set_tests_properties(MetallicCompareRenderFramesTests PROPERTIES LABELS "tools;cpu" TIMEOUT 30)
    add_test(NAME MetallicShaderPrintfEvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/rhi/TestShaderPrintfEvidence.py")
    set_tests_properties(MetallicShaderPrintfEvidenceTests PROPERTIES LABELS "tools;shader-printf" TIMEOUT 30)
    add_test(NAME MetallicShaderDebuggerP3Tests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/rhi/TestShaderDebugger.py")
    set_tests_properties(MetallicShaderDebuggerP3Tests PROPERTIES LABELS "tools;shader-trace" TIMEOUT 30)

    add_test(NAME MetallicShaderTraceP2EvidenceTests
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_SOURCE_DIR}/rhi/TestShaderTraceP2Evidence.py")
    set_tests_properties(MetallicShaderTraceP2EvidenceTests PROPERTIES LABELS "tools;shader-trace" TIMEOUT 30)
endif()

# Testbench and existing GPU/editor jobs must not contend under ctest -j.
# Pure CPU tests labeled "cpu" remain free to run in parallel without MetallicGPU.
get_property(_metallic_registered_tests DIRECTORY PROPERTY TESTS)
foreach(_test IN LISTS _metallic_registered_tests)
    get_property(_labels TEST "${_test}" PROPERTY LABELS)
    if(_labels MATCHES "(^|;)(rhi|editor)(;|$)" AND NOT _labels MATCHES "(^|;)cpu(;|$)")
        set_property(TEST "${_test}" APPEND PROPERTY RESOURCE_LOCK MetallicGPU)
    endif()
endforeach()

if(WIN32)
    # M4 bounded, legal command sequences; no optional SDKs or Python dependency.
    add_test(NAME MetallicTestbench.Property COMMAND MetallicRHITests --tb-run --tb-suite property
        --tb-validation sync --tb-repeat 4 --tb-seed 1592594996 --tb-require-all ${_testbench_layer_arguments})
    add_test(NAME MetallicTestbench.Shrinker COMMAND ${CMAKE_COMMAND}
        "-DEXECUTABLE=$<TARGET_FILE:MetallicRHITests>" "-DSOURCE=${CMAKE_SOURCE_DIR}"
        "-DLAYER_PATH=${METALLIC_TESTBENCH_LAYER_PATH}" -P "${CMAKE_CURRENT_SOURCE_DIR}/rhi/harness/VerifySequenceShrinker.cmake")
    set_tests_properties(MetallicTestbench.Property MetallicTestbench.Shrinker PROPERTIES
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "testbench" RESOURCE_LOCK MetallicGPU TIMEOUT 240)
    if(METALLIC_RHI_DIAGNOSTICS)
        add_test(NAME MetallicTestbench.Trace COMMAND ${CMAKE_COMMAND}
            "-DEXECUTABLE=$<TARGET_FILE:MetallicRHITests>" "-DSOURCE=${CMAKE_SOURCE_DIR}"
            "-DLAYER_PATH=${METALLIC_TESTBENCH_LAYER_PATH}" -P "${CMAKE_CURRENT_SOURCE_DIR}/rhi/harness/VerifyTrace.cmake")
        set_tests_properties(MetallicTestbench.Trace PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
            LABELS "testbench" RESOURCE_LOCK MetallicGPU TIMEOUT 300)
    endif()
endif()

# Pure-CPU RHI unit tests; no SDL_Init, Vulkan device, or MetallicGPU lock required.
add_executable(MetallicRHICPUTests
    rhi/DisplayLuminanceTests.cpp
    rhi/RHIHandleTests.cpp
    rhi/NativeDescriptorHeapSPIRVTests.cpp
    rhi/ShaderSpecializationTests.cpp
    rhi/RealtimeDecalTests.cpp
    rhi/CPUThreadProfileTests.cpp
    rhi/MeshletLODTests.cpp
    rhi/ShaderModuleTests.cpp
    rhi/OfflineShaderCompileTests.cpp
    rhi/ShaderHotReloadCPUTests.cpp
    rhi/EditorProfilerCPUTests.cpp
    rhi/TestOutput.cpp
    rhi/stb/Stb.cpp
    "${CMAKE_SOURCE_DIR}/Source/Editor/EditorProfiler.cpp"
)
target_include_directories(MetallicRHICPUTests PRIVATE
    "${CMAKE_SOURCE_DIR}/Source"
    "${CMAKE_CURRENT_SOURCE_DIR}/rhi"
)
target_link_libraries(MetallicRHICPUTests PRIVATE imgui MetallicRuntimeRender GTest::gtest_main)
target_compile_definitions(MetallicRHICPUTests PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    TEST_BINARY_DIR="${CMAKE_CURRENT_BINARY_DIR}"
)
if(WIN32)
    target_compile_definitions(MetallicRHICPUTests PRIVATE NOMINMAX)
    target_compile_options(MetallicRHICPUTests PRIVATE /EHsc /utf-8)
    metallic_copy_test_slang_runtime(MetallicRHICPUTests)
    if(TARGET MetallicTestSDLRuntime)
        add_dependencies(MetallicRHICPUTests MetallicTestSDLRuntime)
    endif()
endif()
metallic_copy_spdlog_runtime(MetallicRHICPUTests)
set_source_files_properties(rhi/stb/Stb.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
metallic_enable_unity_build(MetallicRHICPUTests)
add_test(NAME MetallicRHICPUTests COMMAND MetallicRHICPUTests --gtest_color=no)
set_tests_properties(MetallicRHICPUTests PROPERTIES WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}" LABELS "rhi;rhi-fast;cpu" TIMEOUT 120)

# CPU-only contracts for optional RHI instrumentation and nested captures.
add_executable(MetallicRHIObserverTests rhi/RHIObserverTests.cpp)
target_link_libraries(MetallicRHIObserverTests PRIVATE MetallicRuntimeRender GTest::gtest_main)
add_test(NAME MetallicRHIObserverTests COMMAND MetallicRHIObserverTests)
set_tests_properties(MetallicRHIObserverTests PROPERTIES LABELS "rhi;profiling;cpu")

add_executable(MetallicValidationTranslationTests rhi/ValidationTranslationTests.cpp)
target_link_libraries(MetallicValidationTranslationTests PRIVATE MetallicRuntimeRender GTest::gtest_main)
add_test(NAME MetallicValidationTranslationTests COMMAND MetallicValidationTranslationTests)
set_tests_properties(MetallicValidationTranslationTests PROPERTIES LABELS "rhi;validation;cpu")
