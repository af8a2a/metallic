cmake_minimum_required(VERSION 3.23)
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(MetallicShaderMathHarness LANGUAGES CXX)
    enable_testing()
endif()

if(NOT TARGET slang::gfx)
    find_package(slang CONFIG REQUIRED HINTS "${SLANG_ROOT}" "${CMAKE_CURRENT_SOURCE_DIR}/../External/slang")
endif()

set(assets examples/SqrtDifference.slang src/Measure.slang report.html)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${assets})
file(READ examples/SqrtDifference.slang DEMO_SHADER)
file(READ src/Measure.slang MEASURE_SHADER)
file(READ report.html REPORT_TEMPLATE)
configure_file(src/Assets.hpp.in Assets.hpp @ONLY)

add_executable(MetallicShaderMathHarness src/Cli.cpp src/Gpu.cpp src/Analysis.cpp src/Html.cpp)
target_compile_features(MetallicShaderMathHarness PRIVATE cxx_std_23)
target_include_directories(MetallicShaderMathHarness PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(MetallicShaderMathHarness PRIVATE slang::slang slang::gfx)

# Optional real storage-image readback for the project FP16 survey.
add_executable(MetallicFP16ImageProbe EXCLUDE_FROM_ALL examples/metallic_fp16/ImageStore.cpp)
target_compile_features(MetallicFP16ImageProbe PRIVATE cxx_std_23)
target_include_directories(MetallicFP16ImageProbe PRIVATE src)
target_link_libraries(MetallicFP16ImageProbe PRIVATE slang::gfx slang::slang)
if(MSVC)
    target_compile_options(MetallicShaderMathHarness PRIVATE /utf-8 /W4)
endif()
if(WIN32)
    # Both executables share the same output directory and runtime files.
    add_dependencies(MetallicFP16ImageProbe MetallicShaderMathHarness)
    add_custom_command(TARGET MetallicShaderMathHarness POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            "$<TARGET_FILE:slang::slang>" "$<TARGET_FILE:slang::gfx>"
            "$<TARGET_FILE_DIR:MetallicShaderMathHarness>" VERBATIM)
endif()

find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME ShaderMathPrecision COMMAND "${Python3_EXECUTABLE}"
        "${CMAKE_CURRENT_SOURCE_DIR}/tests/verify.py" "$<TARGET_FILE:MetallicShaderMathHarness>")
endif()
