add_library(MetallicMaterialValueCompiler STATIC
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Material/MaterialValueProgram.cpp"
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Material/MaterialCoverageProgram.cpp")
target_include_directories(MetallicMaterialValueCompiler PUBLIC "${CMAKE_SOURCE_DIR}/Source")
target_link_libraries(MetallicMaterialValueCompiler PUBLIC MetallicRuntimeScene)
if(MSVC)
    target_compile_options(MetallicMaterialValueCompiler PRIVATE /utf-8 /EHsc)
    target_compile_definitions(MetallicMaterialValueCompiler PRIVATE NOMINMAX)
endif()

find_package(Threads REQUIRED)

# Only these sources produce or post-process cached SPIR-V. Their archive is
# the compiler build identity that seals the SPIR-V cache, so warmup drivers,
# request catalogs and registry glue live in MetallicShaderWarmupCore instead:
# editing them, or headers they include, must not invalidate every shader.
add_library(MetallicShaderCodegen STATIC EXCLUDE_FROM_ALL
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Core/SlangCompiler.cpp"
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/GAPI/Vulkan/VulkanShaderTarget.cpp"
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/GAPI/Vulkan/VulkanDescriptorHeapShaderStrides.cpp"
)
target_include_directories(MetallicShaderCodegen PUBLIC "${CMAKE_SOURCE_DIR}/Source")
target_link_libraries(MetallicShaderCodegen PUBLIC slang::slang spdlog::spdlog Threads::Threads ${CMAKE_DL_LIBS}
    PRIVATE nlohmann_json)
include("${CMAKE_SOURCE_DIR}/cmake/SetupSPIRVTools.cmake")
metallic_configure_spirv_tools(MetallicShaderCodegen)
# The stride query uses local Vulkan dispatch and only needs volk's headers.
# Linking its implementation here can reorder volk after the Streamline import
# library, whose Vulkan function exports collide with volk's global pointers.
# On Windows that makes volkInitializeCustom write to an import thunk in .text.
target_include_directories(MetallicShaderCodegen SYSTEM PRIVATE
    "$<TARGET_PROPERTY:metallic::volk,INTERFACE_INCLUDE_DIRECTORIES>")
target_compile_definitions(MetallicShaderCodegen PRIVATE
    "$<TARGET_PROPERTY:metallic::volk,INTERFACE_COMPILE_DEFINITIONS>")
target_compile_definitions(MetallicShaderCodegen PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)
if(MSVC)
    target_compile_options(MetallicShaderCodegen PRIVATE /utf-8 /EHsc)
    target_compile_definitions(MetallicShaderCodegen PRIVATE NOMINMAX)
endif()

add_library(MetallicShaderWarmupCore STATIC EXCLUDE_FROM_ALL
    "${CMAKE_SOURCE_DIR}/Tools/ShaderWarmup.cpp"
    "${CMAKE_SOURCE_DIR}/Tools/MaterialShaderWarmupRequests.cpp"
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Core/ShaderHotReloadCapture.cpp"
    "${CMAKE_SOURCE_DIR}/Source/Runtime/Render/Core/ShaderRegistryCompiler.cpp"
)
target_include_directories(MetallicShaderWarmupCore PUBLIC "${CMAKE_SOURCE_DIR}/Source")
target_link_libraries(MetallicShaderWarmupCore PUBLIC MetallicShaderCodegen slang::slang spdlog::spdlog Threads::Threads
    MetallicMaterialValueCompiler ${CMAKE_DL_LIBS})
target_compile_definitions(MetallicShaderWarmupCore PRIVATE
    PROJECT_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
    METALLIC_RTXCR_SHADER_INCLUDE_DIR="${METALLIC_RTXCR_SHADER_INCLUDE_DIR}"
)
if(MSVC)
    target_compile_options(MetallicShaderWarmupCore PRIVATE /utf-8 /EHsc)
    target_compile_definitions(MetallicShaderWarmupCore PRIVATE NOMINMAX)
endif()
# Applications call the shared implementation at startup. Building an
# application does not execute the separate manual warmup target.
include("${CMAKE_SOURCE_DIR}/cmake/ShaderCompilerBuildIdentity.cmake")
metallic_prepare_shader_compiler_identity()
add_executable(MetallicShaderCompiler EXCLUDE_FROM_ALL
    "${CMAKE_SOURCE_DIR}/Tools/ShaderWarmupMain.cpp")
target_link_libraries(MetallicShaderCompiler PRIVATE MetallicShaderCompilerShared)
metallic_copy_spdlog_runtime(MetallicShaderCompiler)
if(WIN32)
    file(GLOB _metallic_warmup_slang_dlls "${METALLIC_SLANG_ROOT}/bin/*.dll")
    add_custom_target(MetallicShaderCompilerRuntime
        COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:MetallicShaderCompiler>"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            ${_metallic_warmup_slang_dlls} "$<TARGET_FILE_DIR:MetallicShaderCompiler>"
        VERBATIM
    )
    add_dependencies(MetallicShaderCompiler MetallicShaderCompilerRuntime)
endif()

set(METALLIC_SHADER_WARMUP_ARGS "" CACHE STRING
    "Optional shader warmup arguments (semicolon-separated), e.g. --filter;FinalBlit")
add_custom_target(MetallicShaderWarmup
    COMMAND "$<TARGET_FILE:MetallicShaderCompiler>" ${METALLIC_SHADER_WARMUP_ARGS}
    DEPENDS MetallicShaderCompiler
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Warming the optional Metallic SPIR-V cache"
    USES_TERMINAL
    VERBATIM
)
