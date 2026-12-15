    if (desc.moduleName == nullptr || desc.entryPointName == nullptr || desc.searchPath == nullptr ||
        (desc.additionalSearchPaths.size() > UINT32_MAX || desc.capabilities.size() > UINT32_MAX ||
         desc.macroDefines.size() > UINT32_MAX)) {
        return makeError(Error::InvalidArgument);
    }
    for (uint32_t index = 0; index < desc.additionalSearchPaths.size(); ++index) {
        if (desc.additionalSearchPaths[index] == nullptr ||
            desc.additionalSearchPaths[index][0] == '\0') {
            return makeError(Error::InvalidArgument);
        }
    }

    for (const auto& macro : desc.macroDefines) {
        if (macro.name != nullptr && std::string_view(macro.name) == "METALLIC_WORKING_SPACE_ACESCG") {
            log = "Working color space is process-wide; per-shader override is forbidden";
            return makeError(Error::InvalidArgument);
        }
        if (macro.name != nullptr && std::string_view(macro.name) == "METALLIC_NRD_COLOR_SPACE_WORKING") {
            log = "NRD color space mode is process-wide; per-shader override is forbidden";
            return makeError(Error::InvalidArgument);
        }
    }
    if (desc.linkProviders.size() > 256u) {
        log = "Too many Slang link providers in shader request.\n";
        return makeError(Error::InvalidArgument);
    }
    for (size_t providerIndex = 0; providerIndex < desc.linkProviders.size(); ++providerIndex) {
        const auto& provider = desc.linkProviders[providerIndex];
        if (provider.moduleName == nullptr || provider.moduleName[0] == '\0') {
            log = "Slang link provider requires a non-empty moduleName.\n";
            return makeError(Error::InvalidArgument);
        }
        if (std::string_view(provider.moduleName) == desc.moduleName) {
            log = "Slang link provider cannot duplicate the primary moduleName.\n";
            return makeError(Error::InvalidArgument);
        }
        for (size_t priorIndex = 0; priorIndex < providerIndex; ++priorIndex) {
            if (std::string_view(desc.linkProviders[priorIndex].moduleName) == provider.moduleName) {
                log = "Slang link providers contain a duplicate moduleName.\n";
                return makeError(Error::InvalidArgument);
            }
        }
        if (provider.sourceCode != nullptr) {
            if (provider.sourceCode[0] == '\0') {
                log = "In-memory Slang link provider sourceCode must be non-empty.\n";
                return makeError(Error::InvalidArgument);
            }
            if (provider.sourcePath != nullptr && provider.sourcePath[0] == '\0') {
                log = "In-memory Slang link provider sourcePath must be null or non-empty.\n";
                return makeError(Error::InvalidArgument);
            }
            const uint64_t expectedHash = slangLinkProviderContentHash(provider.sourceCode);
            if (provider.contentHash != 0 && provider.contentHash != expectedHash) {
                log = "In-memory Slang link provider contentHash does not match sourceCode bytes.\n";
                return makeError(Error::InvalidArgument);
            }
        } else {
            if (provider.sourcePath != nullptr || provider.contentHash != 0) {
                log = "File-backed Slang link provider must not set sourcePath or contentHash.\n";
                return makeError(Error::InvalidArgument);
            }
        }
    }
    const bool native = nativeDescriptorHeapEnabled(desc);
    SlangShaderDesc resolvedDesc = desc;
    resolvedDesc.descriptorHeapMode = native ? SlangDescriptorHeapMode::Native : SlangDescriptorHeapMode::Mapped;
    resolvedDesc.descriptorHeapStrides = {};
    if (native) {
        auto strides = desc.descriptorHeapStrides;
        if (!strides.resource && !strides.sampler) {
            strides = slangDescriptorHeapShaderStrides();
        }
        if (strides.resource < 8 || !strides.sampler ||
            strides.resource > INT32_MAX || strides.sampler > INT32_MAX) {
            log = "Native descriptor-heap compilation requires explicit resource/sampler strides "
                "or an initialized Vulkan device. Both strides must fit a positive Slang int32 option.\n";
            return makeError(Error::InvalidArgument);
        }
        resolvedDesc.descriptorHeapStrides = strides;
    }
    const SlangShaderDebugMode debugMode = slangShaderDebugMode();
    const auto effectiveOptimization = resolveOptimizationLevel(desc, debugMode);
    if (!effectiveOptimization) {
        log = "Invalid Slang optimization level; METALLIC_SLANG_OPTIMIZATION and explicit requests "
            "must select default, O0, O1, O2 or O3.\n";
        return makeError(Error::InvalidArgument);
    }
    const SlangOptimizationLevel optimizationLevel = compilerOptimizationLevel(*effectiveOptimization);
    const auto effectivePostprocess = resolvePostprocessMode(desc);
    if (!effectivePostprocess) {
        log = "Invalid SPIR-V postprocess mode; METALLIC_SPIRV_POSTPROCESS and explicit requests "
            "must select default, none, dead-branches or slang-dead-branches.\n";
        return makeError(Error::InvalidArgument);
    }
    if (*effectivePostprocess == SlangShaderPostprocessMode::DeadBranches ||
        *effectivePostprocess == SlangShaderPostprocessMode::SlangDeadBranches) {
        if (native) {
            log = "SPIR-V dead-branch cleanup currently supports only mapped descriptors; "
                "native descriptor-heap optimization is unsupported.\n";
            return makeError(Error::InvalidArgument);
        }
#if !METALLIC_HAS_SPIRV_TOOLS
        log = *effectivePostprocess == SlangShaderPostprocessMode::SlangDeadBranches
            ? "Slang downstream SPIR-V cleanup requires a build with the SPIRV-Tools validator.\n"
            : "SPIR-V dead-branch cleanup requires a build with SPIRV-Tools-opt.\n";
        return makeError(Error::InvalidArgument);
#endif
    }
    const auto& target = vulkanSpirvTarget();
    const uint64_t requestHash = shaderRequestHash(
        resolvedDesc, debugMode, optimizationLevel, target, *effectivePostprocess);
