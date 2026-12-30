include_guard(GLOBAL)

option(METALLIC_INITIALIZE_ASSETS_ON_BUILD
    "Verify and restore the Lisbeth GF2 runtime before building the editor or character viewers" ON)

if(METALLIC_INITIALIZE_ASSETS_ON_BUILD AND NOT Python3_Interpreter_FOUND)
    message(FATAL_ERROR
        "Asset initialization requires Python 3. Set Python3_EXECUTABLE or disable METALLIC_INITIALIZE_ASSETS_ON_BUILD.")
endif()

if(Python3_Interpreter_FOUND)
    # A stamp would miss deleted files or same-size damage. All three consumers
    # share this always-run check, even when building several targets at once.
    add_custom_target(MetallicInitializeAssets
        COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_SOURCE_DIR}/scripts/InitializeProject.py"
        WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
        COMMENT "Verifying Lisbeth GF2 runtime assets"
        VERBATIM)
    if(METALLIC_INITIALIZE_ASSETS_ON_BUILD)
        foreach(target IN ITEMS Metallic LookDev HighQualityCharacter)
            add_dependencies(${target} MetallicInitializeAssets)
        endforeach()
    endif()
endif()
