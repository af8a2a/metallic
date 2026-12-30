include_guard(GLOBAL)

# Enforce the 8 CI static source/shader/color/boundary/pipeline/unity audits during local and CI builds.
# Keeps MetallicShaderCodegen and ShaderCompilerBuildIdentity untouched so shader cache
# identity remains invariant.
option(METALLIC_ENFORCE_CI_AUDITS_ON_BUILD
    "Enforce CI static repository, color, shader, boundary, pipeline, and unity audits during every build"
    ON)

if(METALLIC_ENFORCE_CI_AUDITS_ON_BUILD AND NOT Python3_FOUND)
    message(FATAL_ERROR
        "METALLIC_ENFORCE_CI_AUDITS_ON_BUILD=ON requires Python 3 to run CI static audits "
        "(CheckRepositoryConventions.py, CheckShaderModules.py, CheckSceneStreamingBoundary.py, "
        "CheckPipelineInventory.py, CheckUnityBuildCollisions.py). "
        "Pass -DPython3_EXECUTABLE=<path> or set -DMETALLIC_ENFORCE_CI_AUDITS_ON_BUILD=OFF to opt out locally.")
endif()

# Always expose the 3 pure-CMake audits as standalone parallel custom targets.
add_custom_target(MetallicStaticAuditWorkingColor
    COMMAND "${CMAKE_COMMAND}"
        "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
        -P "${CMAKE_SOURCE_DIR}/Tools/CheckWorkingColor.cmake"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Running CI static audit: WorkingColor"
    VERBATIM
)

add_custom_target(MetallicStaticAuditShaderRegistry
    COMMAND "${CMAKE_COMMAND}"
        "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
        -P "${CMAKE_SOURCE_DIR}/Tools/CheckShaderRegistry.cmake"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Running CI static audit: ShaderRegistry"
    VERBATIM
)

add_custom_target(MetallicStaticAuditComputeKernel
    COMMAND "${CMAKE_COMMAND}"
        "-DSOURCE_DIRECTORY=${CMAKE_SOURCE_DIR}"
        -P "${CMAKE_SOURCE_DIR}/Tools/CheckComputeKernel.cmake"
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Running CI static audit: ComputeKernel"
    VERBATIM
)

set(_metallic_ci_static_audit_targets
    MetallicStaticAuditWorkingColor
    MetallicStaticAuditShaderRegistry
    MetallicStaticAuditComputeKernel
)

if(Python3_FOUND)
    add_custom_target(MetallicStaticAuditShaderModules
        COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_SOURCE_DIR}/Tools/CheckShaderModules.py"
            --root "${CMAKE_SOURCE_DIR}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        COMMENT "Running CI static audit: ShaderModuleOwnership"
        VERBATIM
    )

    add_custom_target(MetallicStaticAuditRepositoryConventions
        COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_SOURCE_DIR}/Tools/CheckRepositoryConventions.py"
            --root "${CMAKE_SOURCE_DIR}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        COMMENT "Running CI static audit: RepositoryConventions"
        VERBATIM
    )

    add_custom_target(MetallicStaticAuditSceneStreamingBoundary
        COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_SOURCE_DIR}/Tools/CheckSceneStreamingBoundary.py"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        COMMENT "Running CI static audit: SceneStreamingBoundary"
        VERBATIM
    )

    add_custom_target(MetallicStaticAuditPipelineInventory
        COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_SOURCE_DIR}/Tools/CheckPipelineInventory.py"
            --root "${CMAKE_SOURCE_DIR}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        COMMENT "Running CI static audit: PipelineInventory"
        VERBATIM
    )

    add_custom_target(MetallicStaticAuditUnityBuildCollisions
        COMMAND "${Python3_EXECUTABLE}" -B
            "${CMAKE_SOURCE_DIR}/Tools/CheckUnityBuildCollisions.py"
            --root "${CMAKE_SOURCE_DIR}"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        COMMENT "Running CI static audit: UnityBuildCollisions"
        VERBATIM
    )

    list(APPEND _metallic_ci_static_audit_targets
        MetallicStaticAuditShaderModules
        MetallicStaticAuditRepositoryConventions
        MetallicStaticAuditSceneStreamingBoundary
        MetallicStaticAuditPipelineInventory
        MetallicStaticAuditUnityBuildCollisions
    )
endif()

add_custom_target(MetallicCIStaticAudits
    DEPENDS ${_metallic_ci_static_audit_targets}
    COMMENT "CI static audit gate passed"
)

function(metallic_attach_ci_static_audits)
    if(NOT METALLIC_ENFORCE_CI_AUDITS_ON_BUILD)
        return()
    endif()

    # Strict build-time gate on core runtime/editor libraries and primary/test executables.
    # Deliberately excludes MetallicShaderCodegen, MetallicShaderWarmupCore,
    # MetallicShaderCompilerBuildIdentity, MetallicShaderCompiler, and MetallicShaderWarmup
    # so ShaderCompilerBuildIdentity and manual warmup isolation remain invariant.
    set(_gated_targets
        MetallicDebugCore
        MetallicRuntimeTask
        MetallicRuntimeScene
        MetallicRuntimeRender
        MetallicEditor
        MetallicMaterialValueCompiler
        Metallic
        MetallicCtl
        LookDev
        MetallicSceneTests
        MetallicTaskTests
        MetallicDebugTests
        MetallicRHITests
        MetallicShaderPipelineBench
        MetallicShaderWarmupStartupTests
        MetallicShaderRequestsTests
    )

    foreach(_target IN LISTS _gated_targets)
        if(TARGET "${_target}")
            add_dependencies("${_target}" MetallicCIStaticAudits)
        endif()
    endforeach()
endfunction()

cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL metallic_attach_ci_static_audits)
