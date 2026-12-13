cmake_minimum_required(VERSION 3.20)

if(NOT EXISTS "${METALLIC_CTL_EXECUTABLE}")
    message(FATAL_ERROR "Build MetallicCtl before running its argument tests")
endif()

execute_process(COMMAND "${METALLIC_CTL_EXECUTABLE}" --help
    RESULT_VARIABLE result OUTPUT_VARIABLE help ERROR_VARIABLE error TIMEOUT 5)
if(NOT result STREQUAL "0" OR NOT error STREQUAL "" OR
        NOT help MATCHES "Use rg graph to find active passes and declared checkpoint names" OR
        NOT help MATCHES "checkpointAvailability distinguishes declared, inactive, and notDeclared" OR
        NOT help MATCHES "Capture/probe can be unknown")
    message(FATAL_ERROR "CLI help did not advertise checkpoint discovery: ${help}${error}")
endif()

if(NOT help MATCHES "perf capabilities" OR NOT help MATCHES "perf case create" OR
        NOT help MATCHES "perf case list" OR NOT help MATCHES "perf collect" OR NOT help MATCHES "perf analyze")
    message(FATAL_ERROR "CLI help did not advertise perf commands: ${help}")
endif()

function(check_perf_error expected_code)
    # Invalid commands must be rejected before trying to discover or contact an engine.
    execute_process(COMMAND "${METALLIC_CTL_EXECUTABLE}" --json perf ${ARGN}
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 5)
    string(JSON code ERROR_VARIABLE json_error GET "${output}" error code)
    if(json_error OR NOT result STREQUAL "1" OR NOT code STREQUAL "${expected_code}" OR NOT error STREQUAL "")
        message(FATAL_ERROR "perf ${ARGN}: expected ${expected_code}, exit=${result}, stdout=${output}, stderr=${error}")
    endif()
endfunction()
check_perf_error(InvalidArgument)
check_perf_error(InvalidArgument capabilities extra)
check_perf_error(InvalidArgument capabilities --workload example)
check_perf_error(InvalidArgument capabilities --wait)
check_perf_error(InvalidArgument capabilities --capture unused-directory)
check_perf_error(Unsupported import)
check_perf_error(Unsupported case execute)
check_perf_error(InvalidArgument case create --state frozen)
check_perf_error(InvalidArgument case list --state frozen)
check_perf_error(InvalidArgument collect --backend debug)
check_perf_error(InvalidArgument collect --case example --resources raw)
check_perf_error(InvalidArgument analyze --case example)
check_perf_error(InvalidArgument analyze --spec unused --wait)
check_perf_error(InvalidArgument analyze --spec unused --pid 123)
check_perf_error(InvalidArgument analyze --spec unused --capture unused-directory)
check_perf_error(InvalidArgument analyze --spec unused --job 3)
check_perf_error(InvalidArgument analyze --spec unused --case example)
check_perf_error(InvalidArgument analyze --spec unused --out unused-file)
check_perf_error(InvalidArgument analyze --spec unused --session 7)

# Only the client reads the file. Reduce aligned totals before sorting the series.
set(timing_spec "${CMAKE_CURRENT_BINARY_DIR}/MetallicCtlArgumentsTimings.json")
set(payload [=[{"protocol":"metallic-workload-timings-v1","sampleFrames":8,"rounds":1,
"graphGpuMs":[4,5,6,7,8,9,10,11],"softwareEarlyMs":[1,1,1,1,1,0,0,0],"softwareLateMs":[0,0,0,0,1,1,1,1]}]=])
file(WRITE "${timing_spec}" "${payload}")
execute_process(COMMAND "${METALLIC_CTL_EXECUTABLE}" --json perf analyze --spec "${timing_spec}"
    RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 5)
string(JSON graph_median GET "${output}" result graphGpuMs median)
string(JSON total_median GET "${output}" result softwareTotalMs median)
string(JSON total_count GET "${output}" result softwareTotalMs samples value)
if(NOT result STREQUAL "0" OR NOT error STREQUAL "" OR NOT graph_median EQUAL 7.5 OR
        NOT total_median EQUAL 1 OR NOT total_count STREQUAL "8")
    message(FATAL_ERROR "Wrong perf timing reduction ${output} ${error}")
endif()
foreach(value IN ITEMS "-1" "null" "false" "\"4\"" "1e999")
    string(REPLACE "[4,5" "[${value},5" invalid "${payload}")
    file(WRITE "${timing_spec}" "${invalid}")
    check_perf_error(InvalidArgument analyze --spec "${timing_spec}")
endforeach()
string(REPLACE "[4,5" "[5" short "${payload}")
file(WRITE "${timing_spec}" "${short}")
check_perf_error(InvalidArgument analyze --spec "${timing_spec}")
string(REPLACE "Frames\":8" "Frames\":513" oversized "${payload}")
file(WRITE "${timing_spec}" "${oversized}")
check_perf_error(BudgetExceeded analyze --spec "${timing_spec}")
file(REMOVE "${timing_spec}")

foreach(command IN ITEMS capture probe inspect watch)
    execute_process(COMMAND "${METALLIC_CTL_EXECUTABLE}" --json "${command}" --frame 0
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 5)
    string(JSON code ERROR_VARIABLE json_error GET "${output}" error code)
    if(json_error OR NOT result STREQUAL "1" OR NOT code STREQUAL "Unsupported" OR NOT error STREQUAL "")
        message(FATAL_ERROR "${command} must reject historical GPU jobs before selecting a live engine")
    endif()
endforeach()

foreach(source IN ITEMS --job --capture)
    execute_process(COMMAND "${METALLIC_CTL_EXECUTABLE}" --json eval x "${source}" unused --frame 0
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 5)
    string(JSON code ERROR_VARIABLE json_error GET "${output}" error code)
    if(json_error OR NOT result STREQUAL "1" OR NOT code STREQUAL "Unsupported" OR NOT error STREQUAL "")
        message(FATAL_ERROR "Ambiguous frame selector with ${source}")
    endif()
endforeach()

set(case_count 0)
set(failures "")
function(check_arguments expected option value)
    # --help is reached only after the preceding arguments parse successfully.
    # No debug service, named pipe, capture files or GPU are used by these cases.
    execute_process(COMMAND "${METALLIC_CTL_EXECUTABLE}" --json "${option}" "${value}" --help
        RESULT_VARIABLE result OUTPUT_VARIABLE output ERROR_VARIABLE error TIMEOUT 5)
    if(expected STREQUAL "valid")
        if(NOT result STREQUAL "0" OR NOT output MATCHES "^metallicctl " OR NOT error STREQUAL "")
            list(APPEND failures "valid ${option} '${value}': exit=${result}, stdout=${output}, stderr=${error}")
        endif()
    else()
        string(JSON status ERROR_VARIABLE json_error GET "${output}" status)
        if(json_error)
            list(APPEND failures "invalid ${option} '${value}': no JSON error, exit=${result}, stdout=${output}, stderr=${error}")
        else()
            string(JSON code GET "${output}" error code)
            if(NOT result STREQUAL "1" OR NOT status STREQUAL "error" OR NOT code STREQUAL "InvalidArgument" OR NOT error STREQUAL "")
                list(APPEND failures "invalid ${option} '${value}': exit=${result}, stdout=${output}, stderr=${error}")
            endif()
        endif()
    endif()
    math(EXPR case_count "${case_count} + 1")
    set(case_count "${case_count}" PARENT_SCOPE)
    set(failures "${failures}" PARENT_SCOPE)
endfunction()

foreach(value IN ITEMS "0,0" "1,2" "1 2" " 1, 2 " "4294967295,4294967295")
    check_arguments(valid --pixel "${value}")
endforeach()
foreach(value IN ITEMS "0,0,1,1" "1 2 3 4" " 1, 2, 3, 4 " "4294967295,4294967295,4294967295,4294967295")
    check_arguments(valid --roi "${value}")
endforeach()
foreach(value IN ITEMS "" "0" "-1,0" "0,-1" "+1,0" "4294967296,0" "0,4294967296"
        "18446744073709551616,0" "0,0junk" "0,0,junk" "0,0,1" "0,0 1" "0,1.5")
    check_arguments(invalid --pixel "${value}")
endforeach()
foreach(value IN ITEMS "" "0,0" "0,0,1" "-1,0,1,1" "0,-1,1,1" "0,0,-1,1" "0,0,1,-1"
        "0,0,+1,1" "0,0,4294967296,1" "0,0,1,4294967296" "0,0,1,1junk" "0,0,1,1,junk"
        "0,0,1,1,2" "0,0,1,1 2")
    check_arguments(invalid --roi "${value}")
endforeach()

# Existing unsigned options keep their own uint32/uint64/budget boundaries.
check_arguments(valid --pid "4294967295")
check_arguments(invalid --pid "4294967296")
check_arguments(valid --count "18446744073709551615")
check_arguments(invalid --count "18446744073709551616")
check_arguments(invalid --count "-1")
check_arguments(valid --timeout-ms "300000")
check_arguments(invalid --timeout-ms "300001")

if(failures)
    list(LENGTH failures failure_count)
    message(FATAL_ERROR "${failure_count}/${case_count} CLI argument cases failed: ${failures}")
endif()
message(STATUS "${case_count} CLI argument cases passed (CPU only, no service/GPU)")
