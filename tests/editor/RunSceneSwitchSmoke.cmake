if(NOT DEFINED LOOKDEV_EXECUTABLE OR NOT DEFINED TEST_DIRECTORY)
    message(FATAL_ERROR "LOOKDEV_EXECUTABLE and TEST_DIRECTORY are required")
endif()
file(MAKE_DIRECTORY "${TEST_DIRECTORY}")
# Exceed a legacy 260-byte UTF-8 field while staying under 260 UTF-16
# characters on Windows. All caches and exports are private test inputs.
string(REPEAT "素材" 34 folder)
set(drop_directory "${TEST_DIRECTORY}/拖放_🌕/${folder}")
configure_file("${CMAKE_CURRENT_LIST_DIR}/../../Asset/meet_mat.glb" "${drop_directory}/材质球_🌕.glb" COPYONLY)
configure_file("${CMAKE_CURRENT_LIST_DIR}/../../Asset/ABeautifulGame/environment.hdr" "${drop_directory}/照明.hdr" COPYONLY)
configure_file("${CMAKE_CURRENT_LIST_DIR}/../../Pipelines/Samples/lookdev_vbuffer.metallic_graph.json"
    "${drop_directory}/对比.metallic_graph.json" COPYONLY)
set(ENV{METALLIC_SMOKE_TEST_DROP_DIRECTORY} "${drop_directory}")
file(REMOVE "${drop_directory}/deferred.metallic_graph.json" "${drop_directory}/pathtrace.metallic_graph.json"
    "${drop_directory}/预设/柔光.lookdev_preset.json" "${drop_directory}/预设/夜景🌕.lookdev_preset.json")
set(ENV{METALLIC_SMOKE_TEST_SCENE_SWITCH} 1)
set(ENV{METALLIC_DEBUG_VALIDATION} 1)
set(ENV{METALLIC_VK_INTERNAL_PIPELINE_CACHE} disabled)
execute_process(
    COMMAND "${LOOKDEV_EXECUTABLE}" --sample lookdev-abeautiful-game --smoke-test --debug-control
    WORKING_DIRECTORY "${TEST_DIRECTORY}"
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE errors ENCODING UTF-8 TIMEOUT 150
)
set(log "${output}\n${errors}")
file(WRITE "${TEST_DIRECTORY}/editor.log" "${log}")
if(NOT result STREQUAL "0" OR log MATCHES "Vulkan validation:|\\[error\\]" OR
    NOT log MATCHES "\\[Snapshot\\] Saved clean HD viewport PNG [^\n]*材质球_🌕_" OR
    NOT log MATCHES "\\[Smoke Scene Switch\\] Repeated automatic snapshot kept both PNG files" OR
    NOT log MATCHES "\\[Smoke Scene Switch\\] UTF-8 preset names, concurrent edits and watch passed" OR
    NOT log MATCHES "\\[Smoke Scene Switch\\] Cancel retained preset target and reload restored the dropped GLB" OR
    NOT log MATCHES "\\[Smoke Scene Switch\\] Protected template and standalone branch exports passed" OR
    NOT log MATCHES "\\[Smoke Scene Switch\\] UTF-8 scene, graph and HDRI drops and cancellation passed" OR
    NOT log MATCHES "\\[Smoke Scene Switch\\] Passed")
    message(FATAL_ERROR "LookDev scene switch smoke failed (${result}):\n${log}")
endif()
message(STATUS "LookDev scene switch smoke passed without Vulkan validation messages")
