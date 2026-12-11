cmake_minimum_required(VERSION 3.25)

if(NOT DEFINED SOURCE_DIRECTORY OR NOT DEFINED TEST_DIRECTORY)
    message(FATAL_ERROR "SOURCE_DIRECTORY and TEST_DIRECTORY are required")
endif()

set(cases
    default-embedded
    explicit-pdb-override
    sccache-auto-missing
    sccache-auto-found
    sccache-on-found
    sccache-on-missing
    sccache-on-incompatible-debug
    sccache-auto-incompatible-debug
    sccache-auto-external-launcher
    sccache-on-external-launcher
    sccache-invalid-mode
)

foreach(case IN LISTS cases)
    set(root "${TEST_DIRECTORY}/${case}")
    file(REMOVE_RECURSE "${root}")
    file(MAKE_DIRECTORY "${root}/mock-bin")
    file(WRITE "${root}/mock-bin/cl.exe" "mock-msvc-compiler")
    file(WRITE "${root}/mock-bin/custom-cache.exe" "mock-custom-launcher")
    if(case MATCHES "^(sccache-auto-found|sccache-on-found|sccache-on-incompatible-debug|sccache-auto-incompatible-debug|sccache-auto-external-launcher|sccache-on-external-launcher)$")
        if(WIN32)
            file(WRITE "${root}/mock-bin/sccache.exe" "mock-sccache")
        else()
            file(WRITE "${root}/mock-bin/sccache" "#!/bin/sh\n")
            file(CHMOD "${root}/mock-bin/sccache" PERMISSIONS OWNER_READ OWNER_WRITE OWNER_EXECUTE)
        endif()
    endif()

    file(WRITE "${root}/CMakeLists.txt" [=[
cmake_minimum_required(VERSION 3.25)
if(POLICY CMP0141)
    cmake_policy(SET CMP0141 NEW)
    set(CMAKE_POLICY_DEFAULT_CMP0141 NEW)
endif()
project(CompilerLauncherFixture NONE)

set(MSVC 1)
set(CMAKE_C_COMPILER "${CMAKE_CURRENT_SOURCE_DIR}/mock-bin/cl.exe")
set(CMAKE_CXX_COMPILER "${CMAKE_CURRENT_SOURCE_DIR}/mock-bin/cl.exe")

# Isolate find_program from host PATH so sccache availability is deterministic.
set(CMAKE_FIND_USE_SYSTEM_ENVIRONMENT_PATH OFF)
set(CMAKE_FIND_USE_SYSTEM_PATH OFF)
set(CMAKE_FIND_USE_PACKAGE_REGISTRY OFF)
set(CMAKE_PROGRAM_PATH "${CMAKE_CURRENT_SOURCE_DIR}/mock-bin")

include("${SOURCE_DIRECTORY}/cmake/CompilerLauncher.cmake")

if(CASE STREQUAL "default-embedded")
    if(NOT CMAKE_MSVC_DEBUG_INFORMATION_FORMAT STREQUAL "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
        message(FATAL_ERROR "Expected Embedded default, got: ${CMAKE_MSVC_DEBUG_INFORMATION_FORMAT}")
    endif()
    if(METALLIC_SCCACHE_ACTIVE)
        message(FATAL_ERROR "Expected sccache inactive by default")
    endif()
    if(DEFINED CMAKE_DISABLE_PRECOMPILE_HEADERS)
        message(FATAL_ERROR "PCH must stay enabled when sccache is inactive")
    endif()
    if(NOT CMAKE_CXX_COMPILER_LAUNCHER MATCHES "RunMsvcCompiler\\.cmake;--$")
        message(FATAL_ERROR "Unexpected default launcher: ${CMAKE_CXX_COMPILER_LAUNCHER}")
    endif()
elseif(CASE STREQUAL "explicit-pdb-override")
    if(NOT CMAKE_MSVC_DEBUG_INFORMATION_FORMAT STREQUAL "ProgramDatabase")
        message(FATAL_ERROR "Explicit debug format override was lost: ${CMAKE_MSVC_DEBUG_INFORMATION_FORMAT}")
    endif()
    if(METALLIC_SCCACHE_ACTIVE)
        message(FATAL_ERROR "Expected sccache inactive")
    endif()
elseif(CASE STREQUAL "sccache-auto-missing")
    if(METALLIC_SCCACHE_ACTIVE)
        message(FATAL_ERROR "AUTO mode must stay inactive when sccache is absent")
    endif()
    if(NOT CMAKE_MSVC_DEBUG_INFORMATION_FORMAT STREQUAL "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
        message(FATAL_ERROR "Expected Embedded debug format in AUTO missing mode")
    endif()
    if(DEFINED CMAKE_DISABLE_PRECOMPILE_HEADERS)
        message(FATAL_ERROR "PCH must stay enabled when sccache AUTO does not activate")
    endif()
elseif(CASE MATCHES "^(sccache-auto-found|sccache-on-found)$")
    if(NOT METALLIC_SCCACHE_ACTIVE)
        message(FATAL_ERROR "Expected sccache active in ${CASE}")
    endif()
    if(NOT EXISTS "${METALLIC_SCCACHE_EXECUTABLE}")
        message(FATAL_ERROR "Expected valid METALLIC_SCCACHE_EXECUTABLE, got: ${METALLIC_SCCACHE_EXECUTABLE}")
    endif()
    if(NOT CMAKE_MSVC_DEBUG_INFORMATION_FORMAT STREQUAL "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
        message(FATAL_ERROR "Expected Embedded debug format with sccache, got: ${CMAKE_MSVC_DEBUG_INFORMATION_FORMAT}")
    endif()
    if(NOT CMAKE_DISABLE_PRECOMPILE_HEADERS)
        message(FATAL_ERROR "Expected MSVC PCH disabled when sccache is active")
    endif()
    list(GET CMAKE_CXX_COMPILER_LAUNCHER -1 last_launcher)
    if(NOT last_launcher STREQUAL METALLIC_SCCACHE_EXECUTABLE)
        message(FATAL_ERROR "Expected sccache at end of launcher, got: ${CMAKE_CXX_COMPILER_LAUNCHER}")
    endif()
elseif(CASE STREQUAL "sccache-auto-incompatible-debug")
    if(METALLIC_SCCACHE_ACTIVE)
        message(FATAL_ERROR "AUTO mode must disable sccache for ProgramDatabase")
    endif()
    if(NOT CMAKE_MSVC_DEBUG_INFORMATION_FORMAT STREQUAL "ProgramDatabase")
        message(FATAL_ERROR "Explicit ProgramDatabase must be preserved in AUTO mode")
    endif()
    if(DEFINED CMAKE_DISABLE_PRECOMPILE_HEADERS)
        message(FATAL_ERROR "PCH must stay enabled when AUTO yields due to ProgramDatabase")
    endif()
elseif(CASE STREQUAL "sccache-auto-external-launcher")
    if(METALLIC_SCCACHE_ACTIVE)
        message(FATAL_ERROR "AUTO mode must yield to explicit CMAKE_CXX_COMPILER_LAUNCHER")
    endif()
    list(GET CMAKE_CXX_COMPILER_LAUNCHER -1 last_launcher)
    if(NOT last_launcher MATCHES "custom-cache\\.exe$")
        message(FATAL_ERROR "Explicit launcher was lost: ${CMAKE_CXX_COMPILER_LAUNCHER}")
    endif()
endif()
]=])

    set(extra_args)
    if(case STREQUAL "default-embedded")
        list(APPEND extra_args "-DMETALLIC_USE_SCCACHE=OFF")
    elseif(case STREQUAL "explicit-pdb-override")
        list(APPEND extra_args "-DMETALLIC_USE_SCCACHE=OFF" "-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=ProgramDatabase")
    elseif(case MATCHES "^(sccache-auto-missing|sccache-auto-found)$")
        list(APPEND extra_args "-DMETALLIC_USE_SCCACHE=AUTO")
    elseif(case MATCHES "^(sccache-on-found|sccache-on-missing)$")
        list(APPEND extra_args "-DMETALLIC_USE_SCCACHE=ON")
    elseif(case STREQUAL "sccache-on-incompatible-debug")
        list(APPEND extra_args "-DMETALLIC_USE_SCCACHE=ON" "-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=ProgramDatabase")
    elseif(case STREQUAL "sccache-auto-incompatible-debug")
        list(APPEND extra_args "-DMETALLIC_USE_SCCACHE=AUTO" "-DCMAKE_MSVC_DEBUG_INFORMATION_FORMAT=ProgramDatabase")
    elseif(case STREQUAL "sccache-auto-external-launcher")
        list(APPEND extra_args "-DMETALLIC_USE_SCCACHE=AUTO" "-DCMAKE_CXX_COMPILER_LAUNCHER=${root}/mock-bin/custom-cache.exe")
    elseif(case STREQUAL "sccache-on-external-launcher")
        list(APPEND extra_args "-DMETALLIC_USE_SCCACHE=ON" "-DCMAKE_CXX_COMPILER_LAUNCHER=${root}/mock-bin/custom-cache.exe")
    elseif(case STREQUAL "sccache-invalid-mode")
        list(APPEND extra_args "-DMETALLIC_USE_SCCACHE=MAYBE")
    endif()

    execute_process(
        COMMAND "${CMAKE_COMMAND}" -G Ninja -S "${root}" -B "${root}/build"
            "-DSOURCE_DIRECTORY=${SOURCE_DIRECTORY}" "-DCASE=${case}" ${extra_args}
        RESULT_VARIABLE result
        OUTPUT_VARIABLE output
        ERROR_VARIABLE errors
    )

    if(case MATCHES "^(sccache-on-missing|sccache-on-incompatible-debug|sccache-on-external-launcher|sccache-invalid-mode)$")
        if(result EQUAL 0)
            message(FATAL_ERROR "${case} unexpectedly succeeded:\n${output}\n${errors}")
        endif()
        if(case STREQUAL "sccache-on-incompatible-debug" AND NOT errors MATCHES "requires Embedded \\(/Z7\\)")
            message(FATAL_ERROR "${case} failed with unexpected error:\n${errors}")
        elseif(case STREQUAL "sccache-on-external-launcher" AND NOT errors MATCHES "Choose either METALLIC_USE_SCCACHE")
            message(FATAL_ERROR "${case} failed with unexpected error:\n${errors}")
        elseif(case STREQUAL "sccache-invalid-mode" AND NOT errors MATCHES "must be OFF, AUTO, or ON")
            message(FATAL_ERROR "${case} failed with unexpected error:\n${errors}")
        endif()
    else()
        if(NOT result EQUAL 0)
            message(FATAL_ERROR "${case} failed:\n${output}\n${errors}")
        endif()
    endif()
endforeach()

# Verify GenerateShaderCompilerBuildIdentity.cmake keeps allowCrossHostReuse=true
# under Embedded (/Z7) both without and with sccache in the launcher chain.
set(id_root "${TEST_DIRECTORY}/shader-identity-compat")
file(REMOVE_RECURSE "${id_root}")
file(MAKE_DIRECTORY "${id_root}/bin" "${id_root}/libs")
file(WRITE "${id_root}/bin/cl.exe" "mock-cl")
file(WRITE "${id_root}/bin/sccache.exe" "mock-sccache")
file(WRITE "${id_root}/MetallicShaderCodegen.lib" "mock-codegen-z7-archive")
foreach(lib IN ITEMS msvcrt.lib msvcprt.lib vcruntime.lib ucrt.lib kernel32.lib)
    file(WRITE "${id_root}/libs/${lib}" "mock-${lib}")
endforeach()
file(WRITE "${id_root}/LinkRisks.cmake"
    "set(identity_global_link [==[/machine:x64;/debug /INCREMENTAL]==])\n"
    "set(identity_global_ipo [==[]==])\n"
    "set(identity_target_ipo [==[]==])\n"
    "set(identity_target_compile [==[/utf-8;/EHsc]==])\n"
    "set(identity_target_link [==[/SUBSYSTEM:CONSOLE]==])\n")

set(_saved_lib "$ENV{LIB}")
set(ENV{LIB} "${id_root}/libs")
foreach(mode IN ITEMS z7_only z7_sccache)
    set(files "${id_root}/MetallicShaderCodegen.lib;${id_root}/bin/cl.exe;${SOURCE_DIRECTORY}/cmake/RunMsvcCompiler.cmake")
    set(launcher "${CMAKE_COMMAND};-DMETALLIC_COMPILER_FINGERPRINT=0123456789abcdef;-P;${SOURCE_DIRECTORY}/cmake/RunMsvcCompiler.cmake;--")
    if(mode STREQUAL "z7_sccache")
        list(APPEND files "${id_root}/bin/sccache.exe")
        list(APPEND launcher "${id_root}/bin/sccache.exe")
    endif()
    file(WRITE "${id_root}/Inputs_${mode}.cmake"
        "set(identity_files [==[${files}]==])\n"
        "set(identity_semantics [==[shader-compiler-build-v1;compiler=MSVC/19.52/MSVC;config=RelWithDebInfo;launcher=${launcher}]==])\n"
        "set(identity_runtime [==[MultiThreadedDLL]==])\n"
        "set(identity_compiler [==[${id_root}/bin/cl.exe]==])\n"
        "set(identity_supported [==[1/Ninja/TRUE/TRUE]==])\n")
    execute_process(
        COMMAND "${CMAKE_COMMAND}"
            "-DIDENTITY_INPUTS=${id_root}/Inputs_${mode}.cmake"
            "-DIDENTITY_RISKS=${id_root}/LinkRisks.cmake"
            "-DIDENTITY_OUTPUT=${id_root}/ShaderCompilerBuildIdentity_${mode}.cpp"
            "-DIDENTITY_DEPFILE=${id_root}/Identity_${mode}.d"
            -P "${SOURCE_DIRECTORY}/cmake/GenerateShaderCompilerBuildIdentity.cmake"
        RESULT_VARIABLE result
        OUTPUT_VARIABLE output
        ERROR_VARIABLE errors
    )
    if(NOT result EQUAL 0)
        message(FATAL_ERROR "GenerateShaderCompilerBuildIdentity failed for ${mode}:\n${output}\n${errors}")
    endif()
    file(READ "${id_root}/ShaderCompilerBuildIdentity_${mode}.cpp" generated_${mode})
    if(NOT generated_${mode} MATCHES "return \\{\"([0-9a-f]+)\", true\\};")
        message(FATAL_ERROR "Expected allowCrossHostReuse=true for ${mode}, got:\n${generated_${mode}}")
    endif()
    set(hash_${mode} "${CMAKE_MATCH_1}")
    string(LENGTH "${hash_${mode}}" hash_len_${mode})
    if(NOT hash_len_${mode} EQUAL 64)
        message(FATAL_ERROR "Expected 64-hex SHA-256 for ${mode}, got length ${hash_len_${mode}}: ${hash_${mode}}")
    endif()
endforeach()
set(ENV{LIB} "${_saved_lib}")

if(hash_z7_only STREQUAL hash_z7_sccache)
    message(FATAL_ERROR "Expected distinct shader compiler build identities with and without sccache")
endif()

# Verify CMakePresets.json base presets wire Embedded (/Z7) and optional sccache cleanly.
file(READ "${SOURCE_DIRECTORY}/CMakePresets.json" presets_json)
string(JSON preset_count LENGTH "${presets_json}" configurePresets)
math(EXPR preset_last "${preset_count} - 1")
set(found_ninja FALSE)
set(found_sccache FALSE)
foreach(idx RANGE 0 ${preset_last})
    string(JSON preset_name GET "${presets_json}" configurePresets ${idx} name)
    if(preset_name STREQUAL "metallic-ninja")
        set(found_ninja TRUE)
        string(JSON fmt GET "${presets_json}" configurePresets ${idx} cacheVariables CMAKE_MSVC_DEBUG_INFORMATION_FORMAT)
        string(JSON sccache_default GET "${presets_json}" configurePresets ${idx} cacheVariables METALLIC_USE_SCCACHE)
        if(NOT fmt STREQUAL "$<$<CONFIG:Debug,RelWithDebInfo>:Embedded>")
            message(FATAL_ERROR "metallic-ninja has unexpected CMAKE_MSVC_DEBUG_INFORMATION_FORMAT: ${fmt}")
        endif()
        if(NOT sccache_default STREQUAL "OFF")
            message(FATAL_ERROR "metallic-ninja has unexpected METALLIC_USE_SCCACHE default: ${sccache_default}")
        endif()
    elseif(preset_name STREQUAL "metallic-sccache")
        set(found_sccache TRUE)
        string(JSON sccache_mode GET "${presets_json}" configurePresets ${idx} cacheVariables METALLIC_USE_SCCACHE)
        if(NOT sccache_mode STREQUAL "AUTO")
            message(FATAL_ERROR "metallic-sccache has unexpected METALLIC_USE_SCCACHE: ${sccache_mode}")
        endif()
    endif()
endforeach()
if(NOT found_ninja OR NOT found_sccache)
    message(FATAL_ERROR "Expected metallic-ninja and metallic-sccache presets in CMakePresets.json")
endif()

message(STATUS "CompilerLauncher (/Z7, sccache modes) and ShaderCompilerBuildIdentity compatibility tests passed")
