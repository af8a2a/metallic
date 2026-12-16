# One recipe shared by the in-tree fallback and the installed dependency build.
macro(metallic_sdl_options)
    foreach(feature IN ITEMS TESTS TEST_LIBRARY EXAMPLES RENDER RENDER_D3D RENDER_D3D11
            RENDER_D3D12 RENDER_GPU RENDER_VULKAN GPU GPU_OPENXR)
        set(SDL_${feature} OFF CACHE BOOL "" FORCE)
    endforeach()
    set(SDL_VULKAN ON CACHE BOOL "" FORCE)
endmacro()

macro(metallic_tbb_options)
    foreach(feature IN ITEMS TBB_TEST TBB_EXAMPLES TBB_STRICT TBBMALLOC_BUILD
            TBBMALLOC_PROXY_BUILD TBB4PY_BUILD TBB_ENABLE_IPO)
        set(${feature} OFF CACHE BOOL "" FORCE)
    endforeach()
endmacro()

macro(metallic_openusd_options)
    foreach(feature IN ITEMS BUILD_TESTS BUILD_EXAMPLES BUILD_TUTORIALS BUILD_USD_TOOLS
            BUILD_IMAGING BUILD_USD_IMAGING BUILD_USD_VALIDATION BUILD_EXEC BUILD_USDVIEW
            ENABLE_PYTHON_SUPPORT ENABLE_GL_SUPPORT ENABLE_METAL_SUPPORT ENABLE_VULKAN_SUPPORT
            ENABLE_MATERIALX_SUPPORT)
        set(PXR_${feature} OFF CACHE BOOL "" FORCE)
    endforeach()
    set(PXR_BUILD_MONOLITHIC ON CACHE BOOL "" FORCE)
    set(PXR_PREFER_SAFETY_OVER_SPEED ON CACHE BOOL "" FORCE)
endmacro()

macro(metallic_openriglogic_options)
    set(READ_ONLY_SOURCE_TREE ON CACHE BOOL "Prevent OpenRigLogic from modifying submodule source tree" FORCE)
    set(RL_LIBRARY_TYPE STATIC CACHE STRING "Build OpenRigLogic as a static library" FORCE)
    set(RL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(RL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(RL_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(RL_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(RL_BUILD_FUZZER OFF CACHE BOOL "" FORCE)
    set(RL_BUILD_PYTHON_WRAPPER "" CACHE STRING "" FORCE)
    set(TREAT_WARNINGS_AS_ERRORS OFF CACHE BOOL "" FORCE)
    # Keep SIMD portable without leaking /arch:AVX* into Metallic targets on MSVC.
    set(RL_BUILD_WITH_SSE ON CACHE BOOL "" FORCE)
    set(RL_BUILD_WITH_AVX OFF CACHE BOOL "" FORCE)
    set(RL_BUILD_WITH_AVX2 OFF CACHE BOOL "" FORCE)
    set(RL_BUILD_WITH_AVX512F OFF CACHE BOOL "" FORCE)
    set(RL_BUILD_WITH_FMA OFF CACHE BOOL "" FORCE)
    set(RL_BUILD_WITH_HALF_FLOATS OFF CACHE BOOL "" FORCE)
endmacro()

macro(metallic_ozz_options)
    set(ozz_build_tools OFF CACHE BOOL "" FORCE)
    set(ozz_build_fbx OFF CACHE BOOL "" FORCE)
    set(ozz_build_gltf OFF CACHE BOOL "" FORCE)
    set(ozz_build_data OFF CACHE BOOL "" FORCE)
    set(ozz_build_samples OFF CACHE BOOL "" FORCE)
    set(ozz_build_howtos OFF CACHE BOOL "" FORCE)
    set(ozz_build_tests OFF CACHE BOOL "" FORCE)
    set(ozz_build_simd_ref OFF CACHE BOOL "" FORCE)
    set(ozz_build_postfix OFF CACHE BOOL "" FORCE)
    set(ozz_build_msvc_rt_dll ON CACHE BOOL "Match Metallic /MD dynamic MSVC runtime" FORCE)
endmacro()

function(metallic_disable_ozz_werror)
    # Guard against warning-as-error failures on newer MSVC toolsets without touching submodule source.
    foreach(ozz_tgt IN ITEMS ozz_base ozz_animation ozz_animation_offline ozz_options ozz_geometry)
        if(TARGET ${ozz_tgt})
            set_target_properties(${ozz_tgt} PROPERTIES COMPILE_WARNING_AS_ERROR OFF)
        endif()
    endforeach()
endfunction()
