#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Material/MaterialExecutable.h"
#include "Runtime/Render/Core/ShaderRegistry.h"

#include <algorithm>
#include <condition_variable>
#include <mutex>
#include <stdexcept>
#include <string_view>

namespace metallic::render {

ShaderRequest specializeSurfaceMaterialProgram(ShaderRequest request, SurfaceMaterialImplementation implementation)
{
    const char* concreteType = nullptr;
    switch (implementation) {
    case SurfaceMaterialImplementation::OpenPBR: concreteType = "OpenPBRMaterialProgram"; break;
    case SurfaceMaterialImplementation::DebugLambert: concreteType = "DebugLambertMaterialProgram"; break;
    case SurfaceMaterialImplementation::DebugMirror: concreteType = "DebugMirrorMaterialProgram"; break;
    }
    if (!concreteType) { throw std::invalid_argument("Unknown Surface Material implementation"); }
    std::erase_if(request.defines, [](const auto& define) { return define.first == "METALLIC_SURFACE_PROGRAM"; });
    request.defines.emplace_back("METALLIC_SURFACE_PROGRAM", concreteType);
    return request;
}

namespace {
struct ProgramCacheEntry
{
    const void* device;
    MaterialProgramKey key;
    std::weak_ptr<const MaterialExecutableArtifact> artifact;
};
struct ProgramInFlightKey
{
    const void* device;
    MaterialProgramKey key;
    bool operator==(const ProgramInFlightKey&) const = default;
};
std::mutex programCacheMutex;
std::condition_variable programCacheCv;
std::vector<ProgramCacheEntry> programCache;
std::vector<ProgramInFlightKey> programBuildsInFlight;
uint64_t cacheHits = 0, pipelineBuilds = 0, nextProgramGeneration = 1;
struct ProgramHash
{
    uint64_t value = 14695981039346656037ull;
    void add(uint64_t component)
    {
        for (uint32_t byte = 0; byte < 8; ++byte) {
            value = (value ^ ((component >> (byte * 8)) & 255u)) * 1099511628211ull;
        }
    }
    void add(std::string_view text)
    {
        add(text.size());
        for (unsigned char c : text) { add(c); }
    }
};
} // namespace

MaterialProgramCacheStats materialProgramCacheStats()
{
    std::lock_guard lock(programCacheMutex);
    std::erase_if(programCache, [](const auto& entry) { return entry.artifact.expired(); });
    return {cacheHits, pipelineBuilds, programCache.size()};
}

Result<> validateTrustedSceneResourceContract(const SlangShaderDesc& source,
    const ResourceComputeKernelDesc& layout, std::string& log)
{
    const SlangMacroDefine* trusted = nullptr;
    const SlangMacroDefine* inlineRoot = nullptr;
    uint32_t inlineRootCount = 0;
    for (const auto& define : source.macroDefines) {
        const std::string_view name = define.name ? define.name : "";
        if (name == "METALLIC_TRUSTED_SCENE_RESOURCE_BYTES") {
            if (trusted) {
                log += "Duplicate METALLIC_TRUSTED_SCENE_RESOURCE_BYTES definition\n";
                return makeError(Error::InvalidArgument);
            }
            trusted = &define;
        } else if (name == "METALLIC_INLINE_COMPUTE_ROOT") {
            inlineRoot = &define;
            ++inlineRootCount;
        }
    }
    if (!trusted) { return {}; }
    const std::string_view value = trusted->value ? trusted->value : "1";
    if (value == "0") { return {}; }
    bool validPacket = layout.resourceParameterSize == sizeof(SceneResourceParameters);
    if (layout.resourceParameterSize == sizeof(SceneRealtimeResourceParameters) &&
        source.moduleName && source.entryPointName) {
        // Deferred shading and its split sky/aerial/debug stages share the
        // SceneRealtimeResourceParameters packet and retain its trusted Scene prefix.
        const std::string_view mod(source.moduleName);
        const std::string_view entry(source.entryPointName);
        for (const auto program : {SceneShaderProgram::Deferred, SceneShaderProgram::DeferredBinned}) {
            const auto identity = sceneShaderIdentity(program);
            validPacket |= mod == identity.module && entry == identity.entry;
        }
        validPacket |=
            (mod == "Features/VisibilityBuffer/VisibilityBufferSky" &&
                (entry == "visibilityBufferSkyBinnedMain" || entry == "visibilityBufferSkyMain")) ||
            (mod == "Features/VisibilityBuffer/VisibilityBufferAerialComposite" &&
                entry == "visibilityBufferAerialCompositeMain") ||
            (mod == "Features/VisibilityBuffer/VisibilityBufferDebug" &&
                entry == "visibilityBufferDebugMain") ||
            (mod == "Features/VisibilityBuffer/VisibilityBufferOitShade" &&
                entry == "visibilityBufferOitShadeMain") ||
            (mod == "Features/VisibilityBuffer/VisibilityBufferToonOverlayShade" &&
                entry == "visibilityBufferToonOverlayShadeMain");
    }
    if (layout.resourceParameterSize == sizeof(ScenePrimarySplitResourceParameters) &&
        source.moduleName && source.entryPointName) {
        // Split primary-guides and Groom curve-ray path tracing share a 424-byte packet
        // retaining the trusted SceneResourceParameters prefix at offset 0.
        const std::string_view mod(source.moduleName);
        const std::string_view entry(source.entryPointName);
        validPacket |=
            (mod == "Features/PathTracing/OpenPBRPrimaryGuides" &&
                entry == "openPbrPrimaryGuidesMain") ||
            (mod == "Features/PathTracing/OpenPBRPathContinuation" &&
                entry == "openPbrPathContinuationMain") ||
            (mod == "Features/PathTracing/OpenPBRRayQueryPathTrace" &&
                entry == "openPbrRayQueryPathTraceMain") ||
            (mod == "Features/PathTracing/OpenPBRRayQueryPathTraceGuides" &&
                entry == "openPbrRayQueryPathTraceGuidesMain") ||
            (mod == "Features/PathTracing/ScenePathTrace" &&
                entry == "scenePathTraceMain") ||
            (mod == "Features/PathTracing/ScenePathTraceGuides" &&
                entry == "scenePathTraceGuidesMain");
    }
    if (layout.resourceParameterSize == sizeof(SceneWavefrontResourceParameters) &&
        source.moduleName && source.entryPointName) {
        // Wavefront material-sorted path tracing and its SHaRC update pass share
        // SceneWavefrontResourceParameters with the trusted Scene prefix at offset 0.
        const std::string_view mod(source.moduleName);
        const std::string_view entry(source.entryPointName);
        validPacket |=
            (mod == "Features/PathTracing/OpenPBRWavefrontPrimary" &&
                entry == "openPbrWavefrontPrimaryMain") ||
            (mod == "Features/PathTracing/OpenPBRWavefrontIntersect" &&
                entry == "openPbrWavefrontIntersectMain") ||
            (mod == "Features/PathTracing/OpenPBRWavefrontShadeOpaque" &&
                entry == "openPbrWavefrontShadeOpaqueMain") ||
            (mod == "Features/PathTracing/OpenPBRWavefrontShadeComplex" &&
                entry == "openPbrWavefrontShadeComplexMain") ||
            (mod == "Features/PathTracing/OpenPBRRayQueryPathTrace" &&
                entry == "openPbrRayQueryPathTraceMain");
    }
    if (layout.resourceParameterSize == sizeof(SceneRayMaterialResourceParameters) &&
        source.moduleName && source.entryPointName) {
        // M8 ray-hit classification consumer stages share SceneRayMaterialResourceParameters
        // with the trusted SceneResourceParameters prefix at offset 0.
        const std::string_view mod(source.moduleName);
        const std::string_view entry(source.entryPointName);
        validPacket |= mod == "Features/PathTracing/OpenPBRRayMaterialQueue" &&
            (entry == "openPbrRayMaterialPrimaryMain" ||
             entry == "openPbrRayMaterialTraceMain" ||
             entry == "openPbrRayMaterialShadeMain" ||
             entry == "openPbrRayMaterialResolveMain");
    }
    if (value != std::to_string(sizeof(SceneResourceParameters)) ||
        !validPacket ||
        layout.rootTransport != ParameterTransport::InlinePush ||
        inlineRootCount != 1 || !inlineRoot->value || std::string_view(inlineRoot->value) != "1") {
        log += "Trusted Scene parameters require a recognized Scene packet and unique METALLIC_INLINE_COMPUTE_ROOT=1 with InlinePush transport\n";
        return makeError(Error::InvalidArgument);
    }
    return {};
}

Result<> compileMaterialExecutable(Device& device, const SlangShaderDesc& source,
    const ResourceComputeKernelDesc& layout, ComputeKernel& program,
    std::shared_ptr<const MaterialExecutableArtifact>& artifact, std::string& log,
    MaterialProgramCompileOptions options)
{
    auto contract = validateTrustedSceneResourceContract(source, layout, log);
    if (!contract) { return contract; }
    // Always let Slang validate dependencies (its disk cache does the cheap
    // unchanged-source path). Source edits cannot hit a stale executable here.
    auto candidate = std::make_shared<MaterialExecutableArtifact>();
    candidate->parameterABI = options.parameterABI;
    try {
        candidate->specializationConstants = detail::canonicalShaderSpecializationConstants(layout.specializationConstants);
    } catch (const std::invalid_argument& failure) {
        log += failure.what();
        return makeError(Error::InvalidArgument);
    }
    auto compiled = ShaderRegistry::instance().getShader(source, log);
    if (!compiled) { return makeError(compiled.error()); }
    const bool trustedScene = std::any_of(source.macroDefines.begin(), source.macroDefines.end(), [](const auto& define) {
        return define.name && std::string_view(define.name) == "METALLIC_TRUSTED_SCENE_RESOURCE_BYTES" &&
            std::string_view(define.value ? define.value : "1") != "0";
    });
    if (trustedScene && compiled->fromArtifactOverride) {
        log += "Trusted Scene parameters require source-compiled shaders; artifact overrides must use checked Scene getters\n";
        return makeError(Error::InvalidArgument);
    }
    candidate->shader = std::move(*compiled);
    candidate->resources.assign(layout.bindings.begin(), layout.bindings.end());
    candidate->resourceParameterSize = layout.resourceParameterSize;
    candidate->requiresRayQuery = layout.requiresRayQuery;
    candidate->rootTransport = layout.rootTransport;
    candidate->indirectBindable = layout.indirectBindable;
    candidate->constantsSize = layout.pushConstantSize;
    ProgramHash definition, ir, specialization, capabilities;
    definition.add(source.moduleName ? source.moduleName : "");
    definition.add(source.entryPointName ? source.entryPointName : "");
    definition.add(candidate->parameterABI);
    for (auto word : candidate->shader.spirv) { ir.add(word); }
    specialization.add(definition.value);
    specialization.add(source.profileName ? source.profileName : "");
    specialization.add(uint64_t(slangShaderDebugMode()));
    for (const auto& define : source.macroDefines) {
        specialization.add(define.name ? define.name : "");
        specialization.add(define.value ? define.value : "");
    }
    specialization.add(candidate->constantsSize);
    specialization.add(layout.resourceParameterSize);
    specialization.add(uint64_t(layout.rootTransport));
    specialization.add(uint64_t(layout.indirectBindable ? 1u : 0u));
    for (const auto& binding : layout.bindings) {
        specialization.add(binding.binding.key()); specialization.add(uint64_t(binding.kind));
        specialization.add(binding.descriptorCount); specialization.add(binding.dataStride);
        specialization.add(binding.dataAlignment);
    }
    if (!candidate->specializationConstants.empty()) {
        specialization.add(uint64_t{0x5350454331ull});
        const auto bytes = detail::shaderSpecializationBytes(candidate->specializationConstants);
        specialization.add(bytes.size());
        for (const auto byte : bytes) { specialization.add(byte); }
    }
    capabilities.add(layout.requiresRayQuery);
    capabilities.add(uint64_t(source.descriptorHeapMode));
    for (const auto* capability : source.capabilities) { capabilities.add(capability ? capability : ""); }
    candidate->programKey = {.definitionHash = options.definitionHash ? options.definitionHash : definition.value,
        .irHash = ir.value, .specializationSignature = specialization.value, .domain = options.domain,
        .qualityProfile = options.qualityProfile, .targetCapabilities = capabilities.value};
    ProgramHash combined;
    combined.add(candidate->programKey.definitionHash); combined.add(ir.value); combined.add(specialization.value);
    combined.add(uint64_t(options.domain)); combined.add(options.qualityProfile); combined.add(capabilities.value);
    candidate->key = combined.value;

    // Weak ownership prevents cached Vulkan objects from outliving their Device.
    // Serialize identical (device, programKey) builds via per-key in-flight tracking
    // while allowing distinct shader permutations to compile pipelines concurrently.
    // Failed candidates never replace a published handle.
    const ProgramInFlightKey inFlightKey{device.identity(), candidate->programKey};
    auto findCached = [&]() -> std::shared_ptr<const MaterialExecutableArtifact> {
        std::erase_if(programCache, [](const auto& entry) { return entry.artifact.expired(); });
        for (const auto& entry : programCache) {
            if (entry.device != device.identity() || entry.key != candidate->programKey) { continue; }
            const auto cached = entry.artifact.lock();
            // Check full code/layout as well, so a hash collision cannot alias code.
            if (!cached || cached->shader.spirv != candidate->shader.spirv || cached->resources != candidate->resources ||
                cached->specializationConstants != candidate->specializationConstants ||
                cached->constantsSize != candidate->constantsSize ||
                cached->resourceParameterSize != candidate->resourceParameterSize || cached->requiresRayQuery != candidate->requiresRayQuery ||
                cached->rootTransport != candidate->rootTransport ||
                cached->indirectBindable != candidate->indirectBindable) {
                continue;
            }
            return cached;
        }
        return nullptr;
    };

    {
        std::unique_lock lock(programCacheMutex);
        for (;;) {
            if (auto cached = findCached()) {
                program = cached->executable;
                artifact = std::move(cached);
                ++cacheHits;
                return {};
            }
            if (std::find(programBuildsInFlight.begin(), programBuildsInFlight.end(), inFlightKey) == programBuildsInFlight.end()) {
                programBuildsInFlight.push_back(inFlightKey);
                break;
            }
            programCacheCv.wait(lock);
        }
    }

    struct InFlightBuildGuard {
        ProgramInFlightKey key;
        bool active = true;
        ~InFlightBuildGuard()
        {
            if (!active) { return; }
            {
                std::lock_guard lock(programCacheMutex);
                std::erase(programBuildsInFlight, key);
            }
            programCacheCv.notify_all();
        }
    } inFlightGuard{inFlightKey};

    auto description = layout;
    description.spirv = candidate->shader.spirv;
    description.bindings = candidate->resources;
    description.specializationConstants = candidate->specializationConstants;
    auto result = initializeResourceKernel(device, description, candidate->executable, candidate->encoder, log);
    if (!result) { return result; }

    {
        std::lock_guard lock(programCacheMutex);
        candidate->generation = nextProgramGeneration++;
        ++pipelineBuilds;
        program = candidate->executable;
        artifact = candidate;
        programCache.push_back({device.identity(), candidate->programKey, candidate});
        std::erase(programBuildsInFlight, inFlightKey);
        inFlightGuard.active = false;
    }
    programCacheCv.notify_all();
    return {};
}

Result<> initializeMaterialErrorProgram(Device& device, ComputeKernel& program, ComputeResourceEncoder& encoder, std::string& log)
{
    const ComputeResourceBindingDesc output{.binding = METALLIC_RESOURCE_MEMBER(OutputImageResourceParameters, output), .kind = ComputeResourceBindingKind::StorageImage};
    std::shared_ptr<const MaterialExecutableArtifact> artifact;
    auto result = compileMaterialExecutable(device,
        {.moduleName = "Features/Material/MaterialError", .entryPointName = "materialErrorMain",
            .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
        {.pushConstantSize = 4, .bindings = {&output, 1}, .requiresRayQuery = false, .resourceParameterSize = sizeof(OutputImageResourceParameters)},
        program, artifact, log);
    if (result) { encoder = artifact->encoder; }
    return result;
}

} // namespace metallic::render
