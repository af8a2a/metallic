#include "Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassInternal.h"

namespace metallic::render::builtin_pass {

using namespace openpbr;
using namespace scene_path_trace_detail;

Result<> ScenePathTracePass::compile(const RenderGraphCompileContext& context, std::string& log)
{
    if (pathDiagnosticsEnabled()) {
        const auto& pixels = properties().at("diagnosticPixels");
        if (visibilityDeferred_ || realtime_ || !useOpenPBRBsdf(properties()) || rayPipelineEnabled(properties()) ||
            cacheModeFromProperties(properties()) != kScenePathTraceCacheModeOff ||
            boolProperty(properties(), "accumulate", true) || exportDenoiserGuides(properties()) ||
            debugViewFromProperties(properties()) != kScenePathTraceDebugViewFinal ||
            uintProperty(properties(), "maxDepth", kDefaultPathTraceMaxDepth, 1, kMaxPathTraceMaxDepth) > 3u ||
            !pixels.is_array() || pixels.empty() || pixels.size() > 8u ||
            context.width < 104u || context.height < 16u * pixels.size()) {
            log = "Path diagnostics require standalone OpenPBR ray-query, final view, cache/accumulation/guides off, <=3 vertices and 1..8 pixels";
            return makeError(Error::InvalidArgument);
        }
        for (const auto& pixel : pixels) {
            if (!pixel.is_array() || pixel.size() != 2u || !pixel[0].is_number_unsigned() || !pixel[1].is_number_unsigned() ||
                pixel[0].get<uint32_t>() >= context.width || pixel[1].get<uint32_t>() >= context.height) {
                log = "Path diagnostic pixel is outside the render extent";
                return makeError(Error::InvalidArgument);
            }
            if (std::count(pixels.begin(), pixels.end(), pixel) != 1) {
                log = "Path diagnostic pixels must be unique";
                return makeError(Error::InvalidArgument);
            }
        }
    }
    if (diagnosticUsesVisibilityStream() && (visibilityDeferred_ || realtime_ ||
            cacheModeFromProperties(properties()) != kScenePathTraceCacheModeOff ||
            boolProperty(properties(), "accumulate", true) || exportDenoiserGuides(properties()))) {
        log = "Visibility-stream diagnostics require standalone path tracing with cache, accumulation and guides disabled";
        return makeError(Error::InvalidArgument);
    }
    if (!validateTraversalBackend(properties(), log)) { return makeError(Error::Unsupported); }
    if (!validateInlineComputeRoot(properties(), log)) { return makeError(Error::Unsupported); }
    if (!validateTrustedSceneParameters(properties(), log)) { return makeError(Error::Unsupported); }
    const bool inlineComputeRoot = inlineComputeRootEnabled(properties());
    const bool trustedSceneParameters = trustedSceneParametersEnabled(properties());
    const bool rayPipeline = rayPipelineEnabled(properties());
    const bool vkGltf = useVkGltfBsdf(properties());
    const bool simpleBSDF = useSimpleBSDF(properties());
    const bool gltfExperiment = vkGltf || simpleBSDF;
    const bool invocationReorder = boolProperty(properties(), "shaderExecutionReorder", false);
    const bool invocationReorderShadow = boolProperty(properties(), "shaderExecutionReorderShadow", true);
    if (!validatePrimaryGuideSplit(properties(), log)) { return makeError(Error::Unsupported); }
    if (!validateWavefrontPathTrace(properties(), log)) { return makeError(Error::Unsupported); }
    if (!validateRayMaterialQueue(properties(), log)) { return makeError(Error::Unsupported); }
    const bool splitPrimaryGuides = boolProperty(properties(), "splitPrimaryGuides", false);
    const bool wavefrontPathTrace = boolProperty(properties(), "wavefrontPathTrace", false);
    const bool rayMaterialQueue = boolProperty(properties(), "rayMaterialQueue", false);
    pendingRayMaterialStatus_ = {};
    if (wavefrontPathTrace && !context.device->capabilities().computeSubgroupBallotArithmetic) {
        log = "wavefrontPathTrace requires computeSubgroupBallotArithmetic capability";
        return makeError(Error::Unsupported);
    }
    if (context.device == nullptr || context.graphicsQueue == nullptr) {
        log = "ScenePathTracePass requires a device and graphics queue";
        return makeError(Error::InvalidArgument);
    }
    if (!validateTextureFeedbackWaveHistogram(properties(), log)) { return makeError(Error::Unsupported); }
    // Diagnostic-only permutation (default false; not adopted for production - see Documentation/TextureFeedbackWave.md).
    const bool textureFeedbackWave = boolProperty(properties(), "textureFeedbackWave", false) &&
        !visibilityDeferred_ && supportsInlineComputeRoot(properties()) && context.device->capabilities().shaderMaximalReconvergence &&
        context.device->capabilities().computeSubgroupBallotArithmetic;
    const bool textureFeedbackWaveHistogramRequested =
        boolProperty(properties(), "diagnosticTextureFeedbackWaveHistogram", false);
    if (textureFeedbackWaveHistogramRequested && !textureFeedbackWave) {
        log = "diagnosticTextureFeedbackWaveHistogram requires textureFeedbackWave, shaderMaximalReconvergence, and computeSubgroupBallotArithmetic";
        return makeError(Error::Unsupported);
    }
    const bool textureFeedbackWaveHistogram = textureFeedbackWaveHistogramRequested;
    if (!visibilityDeferred_ && (!context.device->capabilities().rayTracingAccelerationStructure ||
        !context.device->capabilities().rayQuery)) {
        log = "ScenePathTracePass requires rayTracingAccelerationStructure and rayQuery capabilities";
        return makeError(Error::Unsupported);
    }
    device_ = context.device;
    graphicsQueue_ = context.graphicsQueue;
    aerialCacheInitializedAllocation_.reset();
    cameraAerialVolume_.reset();
    cameraAerialVolumeView_.reset();
    cameraAerialVolumeInitialized_.reset();
    if (context.preparedScene && context.preparedScene->snapshot &&
        context.preparedScene->snapshot->pathTraceResources) {
        if (const auto binding = context.preparedScene->snapshot->pathTraceResources->materialBinding()) {
            if (const auto values = binding->values()) {
                if (auto r = materializeMaterialIncludes(*values, log); !r) { return r; }
            }
        }
    }
    if (usesCameraAtmosphere()) {
        const auto compileShadowKernel = [&](const char* module, const char* entry, ComputeKernel& kernel) {
            return ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = module, .entryPointName = entry, .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<AtmospherePrecomputeParams>(kAtmospherePrecomputeABI, ParameterTransport::InlinePush),
                    .debugName = entry}, kernel, log);
        };
        if (auto r = compileShadowKernel("Features/Environment/AerialPerspective", "shadowedAerialPerspectiveMain",
                shadowedAerialKernel_); !r) { return r; }
        if (auto r = compileShadowKernel("Features/Environment/SkyView", "shadowedSkyViewMain",
                shadowedSkyKernel_); !r) { return r; }
        if (auto r = ShaderRegistry::instance().getComputeKernel(*device_,
                {.moduleName = "Features/Environment/SkyViewDispatch",
                    .entryPointName = "skyViewDispatchMain", .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<SkyViewDispatchParams>(kSkyViewDispatchABI, ParameterTransport::InlinePush),
                    .debugName = "skyViewDispatchMain"}, skyDispatchKernel_, log); !r) { return r; }
        if (boolProperty(properties(), "independentViewClouds", false)) {
            constexpr uint32_t size = AtmosphereResourcesGPU::kAerialSize;
            auto volume = device_->createTexture({.type = TextureType::Texture3D,
                .usage = TextureUsageBits::Storage | TextureUsageBits::Sampled, .format = Format::RGBA16Sfloat,
                .width = size, .height = size, .depth = size * 2u, .mipCount = 1, .layerCount = 1,
                .memoryLocation = MemoryLocation::Device});
            if (!volume) { return makeError(volume.error()); }
            cameraAerialVolume_ = std::move(*volume);
            auto volumeView = device_->createTextureView(*cameraAerialVolume_, {.format = Format::RGBA16Sfloat,
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1}});
            if (!volumeView) { return makeError(volumeView.error()); }
            cameraAerialVolumeView_ = std::move(*volumeView);
            cameraAerialVolumeInitialized_ = std::make_shared<bool>(false);
        }
        if (reusesCameraAerial()) {
            if (auto r = ShaderRegistry::instance().getComputeKernel(*device_,
                    {.moduleName = "Features/Environment/AerialPerspectiveCache",
                        .entryPointName = "aerialPerspectiveCacheMain", .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                    {.parameters = parameterAbi<AerialPerspectiveCacheParams>(kAerialPerspectiveCacheABI, ParameterTransport::InlinePush),
                        .debugName = "aerialPerspectiveCacheMain"}, aerialCacheKernel_, log); !r) { return r; }
            aerialCacheInitializedAllocation_ = std::make_shared<uint64_t>(0);
        }
    }
    if (rayPipeline && !context.device->capabilities().rayTracingPipeline) {
        log += "Ray-pipeline path tracing requires the rayTracingPipeline capability\n";
        return makeError(Error::Unsupported);
    }
    if (invocationReorder && !context.device->capabilities().rayTracingInvocationReorder) {
        log += "SER requires enabled VK_EXT_ray_tracing_invocation_reorder\n";
        return makeError(Error::Unsupported);
    }
    if (!context.preparedScene || !context.preparedScene->snapshot ||
        !context.preparedScene->snapshot->pathTraceResources) {
        log = "Scene resources were not prepared by StreamerSubsystem";
        return makeError(Error::InvalidArgument);
    }
    preparedScene_ = context.preparedScene;
    dynamicMaterialParameters_ = context.dynamicMaterialParameters;
    sceneResources_ = *context.preparedScene->snapshot->pathTraceResources;
    if (!validateMaterialTarget(log)) { return makeError(Error::Unsupported); }
    const auto valuePrograms = sceneResources_.materialBinding()->values();
    const bool classified = visibilityDeferred_ && materialBinningEnabled(properties());
    const bool programBinning = classified && boolProperty(properties(), "programBinning", true);
    // In programBinning mode, every custom Value program (both OpenPBR Value and
    // Slab closures) compiles as its own standalone per-program executable, so the
    // built-in class shaders stay free of custom-material switch/lobe bloat.
    const bool baseUsesCustomMaterials = programBinning ? false : hasValuePrograms();
    const uint64_t baseValueKey = programBinning ? 0ull : (hasValuePrograms() ? valuePrograms->key() : 0ull);
    std::filesystem::path valueDirectory;
    if (baseUsesCustomMaterials && !valuePrograms->writeInclude(
            PROJECT_SOURCE_DIR "/.cache/materials", valueDirectory, log)) {
        return makeError(Error::Failure);
    }
    const std::string valueSearchPath = valueDirectory.string();
    Result<> result;
    const uint64_t resourceRevision = sceneResources_.revision();
    if (resourceRevision != sceneResourceRevision_) {
        sceneResourceRevision_ = resourceRevision;
        resetAccumulation_ = true;
        hasPreviousCamera_ = false;
    }
    const bool useOpenPBR = useOpenPBRBsdf(properties());
    const bool exportGuides = exportDenoiserGuides(properties());
    const bool singleSampleGuides = !realtime_ && !visibilityDeferred_ && (useOpenPBR || gltfExperiment) && exportGuides &&
        uintProperty(properties(), "samples", kDefaultPathTraceSamples, 1, kMaxPathTraceSamples) == 1;
    SceneShaderProgram shaderProgram;
    if (visibilityDeferred_) {
        shaderProgram = materialBinningEnabled(properties())
            ? SceneShaderProgram::DeferredBinned : SceneShaderProgram::Deferred;
    } else if (realtime_) {
        shaderProgram = SceneShaderProgram::RealtimeLighting;
    } else if (useOpenPBR) {
        shaderProgram = exportGuides
            ? SceneShaderProgram::OpenPBRPathTraceGuides : SceneShaderProgram::OpenPBRPathTrace;
    } else {
        shaderProgram = exportGuides ? SceneShaderProgram::PathTraceGuides : SceneShaderProgram::PathTrace;
    }
    const auto shaderIdentity = sceneShaderIdentity(shaderProgram);
    const char* moduleName = shaderIdentity.module;
    const char* entryPointName = shaderIdentity.entry;
    const uint32_t requestedCacheMode = realtime_ ? kScenePathTraceCacheModeOff : cacheModeFromProperties(properties());
    uint32_t cacheMode = requestedCacheMode;
    std::string cacheWarning;
    if (cacheMode != kScenePathTraceCacheModeOff) {
        if (exportGuides && !useOpenPBR) {
            cacheMode = kScenePathTraceCacheModeOff;
            cacheWarning =
                "ScenePathTracePass radiance cache with denoiser guides requires OpenPBR; cache disabled\n";
        }
    }
    cacheMode_ = cacheMode;
    if (!cacheWarning.empty()) {
        log += cacheWarning;
    }

    const bool exportLumenReceivers = visibilityDeferred_ && boolProperty(properties(), "exportLumenReceivers", false);
    const bool exportLumenPosition = exportLumenReceivers && boolProperty(properties(), "exportLumenPosition", true);
    const bool exportLumenDiffuse = exportLumenReceivers && boolProperty(properties(), "exportLumenDiffuse", true);
    const bool exportSubsurfaceBuffers = visibilityDeferred_ && boolProperty(properties(), "exportSubsurfaceBuffers", false);
    const bool retainEnvironmentDiffuse = visibilityDeferred_ && boolProperty(properties(), "retainEnvironmentDiffuse", false);
    const bool exportLumenPreviousPosition = visibilityDeferred_ && boolProperty(properties(), "exportLumenPreviousPosition", false);
    const bool exportLumenSpecular = visibilityDeferred_ && boolProperty(properties(), "exportLumenSpecular", false);
    const bool exportLumenDiffuseAlbedo = visibilityDeferred_ && boolProperty(properties(), "exportLumenDiffuseAlbedo", false);
    if ((exportLumenPreviousPosition || exportLumenSpecular || exportLumenDiffuseAlbedo) && !exportLumenReceivers) {
        log = "Deferred Lumen previous position, specular and diffuse albedo outputs require exportLumenReceivers";
        return makeError(Error::InvalidArgument);
    }
    const scene::Scene* compileScene =
        context.renderWorld != nullptr ? context.renderWorld->scene() : context.runtimeScene;
    const auto* rigSub = context.subsystem<CharacterRigSubsystem>();
    const bool hasCharacterWrinkles = visibilityDeferred_ && rigSub != nullptr &&
        (rigSub->status().loaded || rigSub->dynamicWrinklesBuffer(compileScene) != nullptr);
    if (pathDiagnosticsEnabled() && !diagnosticUsesVisibilityStream() &&
        GroomSubsystem::peekSceneSegmentCount(compileScene) > 0u) {
        log = "Standalone path diagnostics do not include groom ray tracing";
        return makeError(Error::InvalidArgument);
    }
    if (rayMaterialQueue && GroomSubsystem::peekSceneSegmentCount(compileScene) > 0u) {
        log = "rayMaterialQueue does not support procedural Groom curve segments";
        return makeError(Error::Unsupported);
    }
    const bool groomRayTracing = !visibilityDeferred_ && !realtime_ && !rayPipeline &&
        !pathDiagnosticsEnabled() && !splitPrimaryGuides && !rayMaterialQueue &&
        GroomSubsystem::peekSceneSegmentCount(compileScene) > 0u;
    const bool sceneHasFiber = sceneResources_.materialBinding()->hasFiberMaterials() || groomRayTracing;
    // The opaque-only PT variant removes transmission code. An editable world
    // needs it even when the first uploaded transmission factor happens to be 0.
    const bool sceneStrictlyOpaque = !context.dynamicMaterialParameters &&
        sceneResources_.materialBinding()->strictlyOpaqueSurface() && !groomRayTracing;
    const bool sceneHasAlphaCoverage = sceneResources_.materialBinding()->hasAlphaCoverage();
    const bool fastPathNoTerrainLayers = !usesTerrainVirtualTexture() &&
        sceneResources_.materialGeneration() != nullptr &&
        !anyMaterialsHaveTerrainLayers(sceneResources_.materialGeneration()->parameters());
    const bool physicalAtmosphere =
        (context.runtimeScene == nullptr && context.world() == nullptr) ||
        resolveWorldEnvironment(context.runtimeScene, context.world()).source ==
            environment::EnvironmentSource::PhysicalAtmosphere;
    const std::string shaderKey = std::string(moduleName) + "." + entryPointName +
        "|pathDiagnostics=" + (pathDiagnosticsEnabled() ? properties().at("diagnosticPixels").dump() : "off") +
        "|valuePrograms=" + std::to_string(baseValueKey) +
        "|programBinning=" + (programBinning ? "1" : "0") +
        "|characterWrinkles=" + (hasCharacterWrinkles ? "1" : "0") +
        "|coveragePrograms=" + std::to_string(materialCoverageShaderKey(valuePrograms.get())) +
        "|hasFiber=" + (sceneHasFiber ? "1" : "0") +
        "|groomRT=" + (groomRayTracing ? "1" : "0") +
        "|strictOpaque=" + (sceneStrictlyOpaque ? "1" : "0") +
        "|alphaCoverage=" + (sceneHasAlphaCoverage ? "1" : "0") +
        "|physicalAtmosphere=" + (physicalAtmosphere ? "1" : "0") +
        "|textureCount=" + std::to_string(sceneResources_.materialTextureCount()) +
        "|cache=" + std::to_string(cacheMode_) +
        "|singleSampleGuides=" + (singleSampleGuides ? "1" : "0") +
        "|rayPipeline=" + (rayPipeline ? "1" : "0") +
        "|vkGltf=" + (vkGltf ? "1" : "0") +
        "|simpleBSDF=" + (simpleBSDF ? "1" : "0") +
        "|invocationReorder=" + (invocationReorder ? "1" : "0") +
        "|splitPrimaryGuides=" + (splitPrimaryGuides ? "1" : "0") +
        "|wavefrontPathTrace=" + (wavefrontPathTrace ? "1" : "0") +
        "|rayMaterialQueue=" + (rayMaterialQueue ? "1" : "0") +
        "|inlineComputeRoot=" + (inlineComputeRoot ? "1" : "0") +
        "|trustedSceneParameters=" + (trustedSceneParameters ? "1" : "0") +
        "|textureFeedbackWave=" + (textureFeedbackWave ? "1" : "0") +
        "|textureFeedbackWaveHistogram=" + (textureFeedbackWaveHistogram ? "1" : "0") +
        "|halfPrecision=" + (boolProperty(properties(), "halfPrecision", true) ? "1" : "0") +
        "|stochasticTextureFiltering=" + (visibilityDeferred_ && boolProperty(properties(), "stochasticTextureFiltering", false) ? "1" : "0") +
        "|terrainVirtualTexture=" + (usesTerrainVirtualTexture() ? "1" : "0") +
        "|terrainVirtualTextureCompression=" + (usesTerrainVirtualTextureCompression() ? "1" : "0") +
        "|fastPathNoTerrainLayers=" + (fastPathNoTerrainLayers ? "1" : "0") +
        "|upscalerGuides=" + (boolProperty(properties(), "exportUpscalerGuides", false) ? "1" : "0") +
        (exportLumenReceivers ? "|lumenReceivers=1" : "") +
        (exportLumenReceivers && !exportLumenPosition ? "|lumenPosition=0" : "") +
        (exportLumenReceivers && !exportLumenDiffuse ? "|lumenDiffuse=0" : "") +
        (exportSubsurfaceBuffers ? "|subsurfaceBuffers=1" : "") +
        (retainEnvironmentDiffuse ? "|retainEnvironmentDiffuse=1" : "") +
        (exportLumenPreviousPosition ? "|lumenPreviousPosition=1" : "") +
        (exportLumenSpecular ? "|lumenSpecular=1" : "") +
        (exportLumenDiffuseAlbedo ? "|lumenDiffuseAlbedo=1" : "");
    if (useOpenPBR) {
        result = openPBRLuts_.prepare(*context.device, kLutPayloads, log);
        if (!result) {
            clearPrograms();
            compiledShaderKey_.clear();
            return result;
        }
    }
    if (compiledShaderKey_ != shaderKey) {
        clearPrograms();
        compiledShaderKey_.clear();
        resetAccumulation_ = true;
        hasPreviousCamera_ = false;
        sharcResourcesRevision_ = 0;
    }

    // Skip optional fast-path specialization variants during interactive shader
    // hot-reload: execute() falls back cleanly to classifiedPrograms_ with
    // identical shading while cutting VisibilityBufferDeferred reload work nearly in half.
    const bool compileFastPath = classified && !baseUsesCustomMaterials && !pathDiagnosticsEnabled() && !context.shaderReload;
    const bool compileTerrainFastPath = compileFastPath;
    if (context.shaderReload) {
        for (auto& program : fastPathClassifiedPrograms_) { program.clear(); }
        for (auto& program : fastPathTriPrograms_) { program.clear(); }
        for (auto& program : fastPathVoxelPrograms_) { program.clear(); }
        terrainFastPathProgram_.clear();
        aerialCompositeFastProgram_.clear();
    }
    if (classified && (!context.device->capabilities().computeSubgroupBallotArithmetic ||
        context.device->capabilities().subgroupSize != 32)) {
        log += "Deferred material classification requires native wave32; disable materialBinning on this device\n";
        return makeError(Error::Unsupported);
    }
    std::vector<bool> openPBRProgramNeedsTransmission(valuePrograms->programCount() + 1, false);
    if (programBinning && valuePrograms->openPBRValueProgramCount() > 0) {
        if (const auto generation = sceneResources_.materialGeneration()) {
            const auto& instances = valuePrograms->instances();
            const auto& params = generation->parameters();
            for (size_t i = 0; i < instances.size() && i < params.size(); ++i) {
                const uint32_t pid = instances[i].programId;
                if (pid != 0u && pid < openPBRProgramNeedsTransmission.size() &&
                    (params[i].glassParams[0] > 0.0f || params[i].textureParams[3] > 1.5f)) {
                    openPBRProgramNeedsTransmission[pid] = true;
                }
            }
        }
    }
    const auto standaloneProgramSpecBits = [&](const MaterialValueManifest& manifest) -> uint64_t {
        if (manifest.closureFamily != MaterialClosureFamily::OpenPBRCompositeClosure) { return 0ull; }
        const bool needsTransmission = openPBRProgramNeedsTransmission[manifest.programId] ||
            (manifest.lobeFeatureMask & kMaterialValueLobeVolumeColor) != 0u;
        const bool hasCoat = (manifest.lobeFeatureMask & (kMaterialValueLobeCoat | kMaterialValueLobeCoatNormal)) != 0u ||
            hasCharacterWrinkles;
        const bool hasFuzz = (manifest.lobeFeatureMask & kMaterialValueLobeFuzz) != 0u;
        const bool hasSss = (manifest.lobeFeatureMask & kMaterialValueLobeSubsurface) != 0u;
        const bool hasAniso = (manifest.lobeFeatureMask & kMaterialValueLobeAnisotropy) != 0u;
        const bool hasViewDirTs = (manifest.inputMask & kMaterialValueInputViewDirectionTS) != 0u;
        return 0x8000000000000000ull |
            (needsTransmission ? (1ull << 0u) : 0ull) |
            (hasCoat ? (1ull << 1u) : 0ull) |
            (hasFuzz ? (1ull << 2u) : 0ull) |
            (hasSss ? (1ull << 3u) : 0ull) |
            (hasAniso ? (1ull << 4u) : 0ull) |
            (hasCharacterWrinkles ? (1ull << 5u) : 0ull) |
            (hasViewDirTs ? (1ull << 6u) : 0ull);
    };
    const auto standaloneProgramCacheKey = [&](const MaterialValueManifest& manifest) -> uint64_t {
        const uint64_t spec = standaloneProgramSpecBits(manifest);
        return spec == 0ull ? manifest.programKey
            : ((manifest.programKey ^ spec) * 1099511628211ull);
    };
    const bool closureProgramsReady = !classified ||
        (compiledClosureValueKey_ == valuePrograms->key() &&
            std::all_of(valuePrograms->manifests().begin(), valuePrograms->manifests().end(),
                [&](const MaterialValueManifest& manifest) {
                    return (!programBinning && manifest.closureFamily == MaterialClosureFamily::OpenPBRCompositeClosure) ||
                        (manifest.programId < closurePrograms_.size() && closurePrograms_[manifest.programId].valid());
                }));
    const size_t wavefrontCacheSlot = cacheMode_ == kScenePathTraceCacheModeSharc ? 1u : 0u;
    const bool wavefrontReady = !wavefrontPathTrace ||
        (wavefrontPrimaryProgram_.valid() && wavefrontIntersectProgram_.valid() &&
            wavefrontShadeOpaquePrograms_[wavefrontCacheSlot].valid() &&
            wavefrontShadeComplexPrograms_[wavefrontCacheSlot].valid());
    const bool rayMaterialReady = !rayMaterialQueue ||
        (rayMaterialQueue_.valid() &&
            std::all_of(rayMaterialPrograms_.begin(), rayMaterialPrograms_.end(),
                [](const ComputeKernel& program) { return program.valid(); }));
    const bool baseReady = closureProgramsReady && wavefrontReady && rayMaterialReady &&
        ((wavefrontPathTrace || rayMaterialQueue) ? true : (rayPipeline ? rayProgram_.valid() : programs_[static_cast<size_t>(PathTracePermutation::Base)].valid())) &&
        (!splitPrimaryGuides || primaryGuidesProgram_.valid()) &&
        (!classified || std::all_of(classifiedPrograms_.begin(), classifiedPrograms_.end(),
            [](const ComputeKernel& program) { return program.valid(); })) &&
        (!compileFastPath || std::all_of(fastPathClassifiedPrograms_.begin(), fastPathClassifiedPrograms_.end(),
            [](const ComputeKernel& program) { return program.valid(); })) &&
        (!compileTerrainFastPath || terrainFastPathProgram_.valid()) &&
        (!visibilityDeferred_ || aerialCompositeProgram_.valid()) &&
        (!visibilityDeferred_ || classified || skyFlatProgram_.valid()) &&
        (!visibilityDeferred_ || !compileFastPath || aerialCompositeFastProgram_.valid());
    const bool sharcReady = cacheMode_ != kScenePathTraceCacheModeSharc ||
        (programs_[static_cast<size_t>(PathTracePermutation::SharcUpdate)].valid() &&
            (wavefrontPathTrace ? wavefrontReady : programs_[static_cast<size_t>(PathTracePermutation::SharcQuery)].valid()) &&
            sharcClearProgram_.valid() && sharcResolveProgram_.valid());
    if (baseReady && sharcReady) {
        // Legacy fixed/sparse schedules can reuse identical shaders.
        compiledProgramBinning_ = boolProperty(properties(), "programBinning", true);
        compiledTextureFeedbackWaveRequested_ = boolProperty(properties(), "textureFeedbackWave", false);
        compiledTextureFeedbackWaveHistogramRequested_ = textureFeedbackWaveHistogramRequested;
        return {};
    }

    if (textureFeedbackWave) {
        spdlog::info(
            "[ScenePathTracePass] Diagnostic-only textureFeedbackWave permutation enabled "
            "(histogram={}; default off, not adopted for production - see Documentation/TextureFeedbackWave.md)",
            textureFeedbackWaveHistogram ? "on" : "off");
    }

    SceneShaderOptions shaderOptions{
        .customMaterials = baseUsesCustomMaterials,
        .hasRTXCR = METALLIC_HAS_RTXCR != 0,
        .deferredFloat16 = boolProperty(properties(), "halfPrecision", true),
        .deferredStochasticFiltering = visibilityDeferred_ && boolProperty(properties(), "stochasticTextureFiltering", false),
        .terrainVirtualTexture = usesTerrainVirtualTexture(),
        .upscalerGuides = visibilityDeferred_ && boolProperty(properties(), "exportUpscalerGuides", false),
        .materialInclude = valueSearchPath,
        .rtxcrInclude = METALLIC_RTXCR_SHADER_INCLUDE_DIR,
    };

    if (!prepareMaterialCoverageShader(valuePrograms.get(), shaderOptions, log)) {
        return makeError(Error::Failure);
    }

    std::vector<ComputeResourceBindingDesc> baseBindings{
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lights), .kind = ComputeResourceBindingKind::StorageBuffer},
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.celestialLights), .kind = ComputeResourceBindingKind::StorageBuffer},
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.atmosphereParameters), .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true},
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.transmittance), .kind = ComputeResourceBindingKind::SampledImage, .optional = true},
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.multiScattering), .kind = ComputeResourceBindingKind::SampledImage, .optional = true},
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.skyView), .kind = ComputeResourceBindingKind::SampledImage, .optional = true},
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.aerialPerspective), .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true},
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environment.cloudShadow), .kind = ComputeResourceBindingKind::SampledImage, .optional = true},
        ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene),
            .kind = ComputeResourceBindingKind::AccelerationStructure,
        },
        ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, output),
            .kind = ComputeResourceBindingKind::StorageImage,
        },
        ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materials),
            .kind = ComputeResourceBindingKind::StorageBuffer,
        },
        ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, accumulationCurrent),
            .kind = ComputeResourceBindingKind::StorageImage,
        },
        ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, accumulationPrevious),
            .kind = ComputeResourceBindingKind::StorageImage,
        },
        ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialTextures),
            .kind = ComputeResourceBindingKind::SampledImage,
            .descriptorCount = sceneResources_.materialTextureCount(),
        },
        ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialSampler),
            .kind = ComputeResourceBindingKind::Sampler,
        },
        ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentMap),
            .kind = ComputeResourceBindingKind::SampledImage,
        },
        ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentPdf),
            .kind = ComputeResourceBindingKind::SampledImage,
        },
    };
    baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureSamplingMetadata), .kind = ComputeResourceBindingKind::StorageBuffer});
    baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandMip), .kind = ComputeResourceBindingKind::StorageBuffer});
    baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureDemandHits), .kind = ComputeResourceBindingKind::StorageBuffer});
    if (!visibilityDeferred_) { appendStreamRayLayout(baseBindings); }
    if (realtime_) {
        baseBindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentIrradianceSH), .kind = ComputeResourceBindingKind::StorageBuffer,
        });
        baseBindings.push_back({
            .binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, rectLights.lights),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true,
        });
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, rectLights.matrixLUT),
            .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, rectLights.amplitudeLUT),
            .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
        for (const auto binding : kLightGridMembers) {
            baseBindings.push_back({.binding = binding, .kind = ComputeResourceBindingKind::StorageBuffer});
        }
    }
    if (!realtime_) {
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, regirGrid), .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, lightsPdf), .kind = ComputeResourceBindingKind::SampledImage});
    }
    baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, view), .kind = ComputeResourceBindingKind::StorageBuffer});
    if (visibilityDeferred_) {
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, previousEnvironmentIrradianceSH), .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentSpecularTexture), .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, environmentSpecularSampler), .kind = ComputeResourceBindingKind::Sampler, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowVisibility), .kind = ComputeResourceBindingKind::SampledImage});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, shadowParameters), .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, moonShadowVisibility), .kind = ComputeResourceBindingKind::SampledImage});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, moonShadowParameters), .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, virtualShadows), .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, virtualShadowLights), .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, atmosphereWorldShadowFaces), .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, cameraAerialVolume), .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, cameraAerialSampler), .kind = ComputeResourceBindingKind::Sampler, .optional = true});
        // One shader/encoder layout serves both output policies.
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, upscalerMotion), .kind = ComputeResourceBindingKind::StorageImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, upscalerDepth), .kind = ComputeResourceBindingKind::StorageImage, .optional = true});
        if (exportLumenReceivers) {
            for (const auto& receiver : lumenReceiverOutputs(properties())) {
                baseBindings.push_back({.binding = receiver.member, .kind = ComputeResourceBindingKind::StorageImage});
            }
        }
        if (exportSubsurfaceBuffers) {
            // Dedicated storage slots that never collide with Lumen receiver outputs
            // (positionCurrent, normalCurrent, baseColorMetalness, noisyDiffuse, noisySpecular, positionPrevious).
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, emissive), .kind = ComputeResourceBindingKind::StorageImage});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, normalPrevious), .kind = ComputeResourceBindingKind::StorageImage});
        }
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, visibility), .kind = ComputeResourceBindingKind::SampledImage});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, visibilityDepth), .kind = ComputeResourceBindingKind::SampledImage});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rasterDomain), .kind = ComputeResourceBindingKind::SampledImage});
        for (const auto binding : kRasterGeometryMembers) {
            baseBindings.push_back({.binding = binding, .kind = ComputeResourceBindingKind::StorageBuffer});
        }
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, streamPageCount), .kind = ComputeResourceBindingKind::StorageBuffer});
        for (const auto member : kDecalBuffers) {
            baseBindings.push_back({.binding = member, .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        }
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, decals.sampler),
            .kind = ComputeResourceBindingKind::Sampler, .optional = true});
        for (const auto binding : kStreamGeometryMembers) {
            baseBindings.push_back({.binding = binding, .kind = ComputeResourceBindingKind::StorageBuffer});
        }
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamPrevPositions),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamPrevPageTable),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, upscalerAlphaBlendMask),
            .kind = ComputeResourceBindingKind::StorageImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, oitHead),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, oitNodes),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, oitTransparentLayer),
            .kind = ComputeResourceBindingKind::StorageImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, oitTransparentDepth),
            .kind = ComputeResourceBindingKind::StorageImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, characterWrinkles),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, toonSurfaceMask),
            .kind = ComputeResourceBindingKind::StorageImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, toonOverlayVisibility),
            .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, toonOverlayDepth),
            .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, toonOverlayLayer),
            .kind = ComputeResourceBindingKind::StorageImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamSkinInstances),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamSkinBones),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamSkinWeights),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamSkinPageTable),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamAssemblyTransforms),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamVoxelVisibleBricks),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamVoxelClusters),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamVoxelBricks),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamVoxelAttributes),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamVoxelInstances),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamVoxelDynamicInstances),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamRecomputeClusterOffsets),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, streamRecomputeNormals),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        if (materialBinningEnabled(properties())) {
            baseBindings.push_back({.binding = METALLIC_DATA_MEMBER(SceneResourceParameters, materialBins), .kind = ComputeResourceBindingKind::DataBuffer, .dataStride = 8, .dataAlignment = 8});
            baseBindings.push_back({.binding = METALLIC_DATA_MEMBER(SceneResourceParameters, materialTiles), .kind = ComputeResourceBindingKind::DataBuffer, .dataStride = 8, .dataAlignment = 8});
        }
    }
    if (useOpenPBR || realtime_) {
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, openPBRLutSampler), .kind = ComputeResourceBindingKind::Sampler});
    }
    if (useOpenPBR) {
        baseBindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, openPBRLut2D),
            .kind = ComputeResourceBindingKind::SampledImage,
            .descriptorCount = kOpenPBRLut2DCount,
        });
        baseBindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, openPBRLut3D),
            .kind = ComputeResourceBindingKind::SampledImage,
            .descriptorCount = kOpenPBRLut3DCount,
        });
    }
    if (exportGuides) {
        baseBindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideAlbedo),
            .kind = ComputeResourceBindingKind::StorageImage,
        });
        baseBindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideSpecularAlbedo),
            .kind = ComputeResourceBindingKind::StorageImage,
        });
        baseBindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideNormalRoughness),
            .kind = ComputeResourceBindingKind::StorageImage,
        });
        baseBindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideMotion),
            .kind = ComputeResourceBindingKind::StorageImage,
        });
        baseBindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideLinearDepth),
            .kind = ComputeResourceBindingKind::StorageImage,
        });
        baseBindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideSpecularHitDistance),
            .kind = ComputeResourceBindingKind::StorageImage,
        });
        baseBindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, guideDepth),
            .kind = ComputeResourceBindingKind::StorageImage,
        });
    }

    if (visibilityDeferred_) {
        std::erase_if(baseBindings, [](const auto& binding) {
            return binding.binding == METALLIC_RESOURCE_MEMBER(SceneResourceParameters, scene);
        });
    }
    if (usesTerrainVirtualTexture()) {
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTTable),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTColor),
            .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTNormalRoughness),
            .kind = ComputeResourceBindingKind::SampledImage, .optional = true});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTFeedback),
            .kind = ComputeResourceBindingKind::StorageBuffer, .optional = true});
        if (auto result = compileTerrainVirtualTextureBake(log); !result) { return result; }
        if (auto result = compileTerrainVirtualTextureFeedback(log); !result) { return result; }
    }
    baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialValues), .kind = ComputeResourceBindingKind::StorageBuffer});
    if (pathDiagnosticsEnabled()) {
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(ScenePathDiagnosticResourceParameters, pathDiagnostics),
            .kind = ComputeResourceBindingKind::StorageImage});
    }
    if (splitPrimaryGuides) {
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(ScenePrimarySplitResourceParameters, primaryHits),
            .kind = ComputeResourceBindingKind::StorageBuffer});
    }
    if (wavefrontPathTrace) {
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, rayQueueIn),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, rayQueueOut),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, opaqueHits),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, complexHits),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, pathStates),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, interiorStacks),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        if (groomRayTracing) {
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, groomSegments),
                .kind = ComputeResourceBindingKind::StorageBuffer});
            baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, groomMaterials),
                .kind = ComputeResourceBindingKind::StorageBuffer});
        }
    } else if (rayMaterialQueue) {
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialHits),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialRawHits),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialRays),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialPathStates),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialInteriorStacks),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialSampleAccum),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialBins),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialIndices),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialStatus),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialFrameStatus),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialParams),
            .kind = ComputeResourceBindingKind::StorageBuffer});
    } else if (groomRayTracing) {
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneGroomResourceParameters, groomSegments),
            .kind = ComputeResourceBindingKind::StorageBuffer});
        baseBindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneGroomResourceParameters, groomMaterials),
            .kind = ComputeResourceBindingKind::StorageBuffer});
    }
    if (rayPipeline) {
        std::vector<SlangMacroDefine> defines;
        if (singleSampleGuides) { defines.push_back({"METALLIC_PT_SINGLE_SAMPLE", "1"}); }
        std::array<ShaderCompileResult, 4> stages;
        constexpr std::array stageKinds{OpenPBRRayPipelineStage::RayGeneration, OpenPBRRayPipelineStage::Miss,
            OpenPBRRayPipelineStage::ClosestHit, OpenPBRRayPipelineStage::AnyHit};
        for (size_t index = 0; index < stages.size(); ++index) {
            auto request = simpleBSDF ? makeSimpleBSDFRayPipelineShaderRequest(exportGuides, singleSampleGuides,
                invocationReorder, stageKinds[index], invocationReorderShadow) : vkGltf ? makeVkGltfRayPipelineShaderRequest(exportGuides, singleSampleGuides,
                invocationReorder, stageKinds[index], invocationReorderShadow) : makeOpenPBRRayPipelineShaderRequest(shaderProgram, shaderOptions, defines, stageKinds[index]);
            if (gltfExperiment) { appendMaterialCoverageShaderRequest(request, shaderOptions); }
            const ShaderRequestView source(request);
            std::string diagnostics;
            auto compiled = ShaderRegistry::instance().getShader(source.desc(), diagnostics);
            if (!diagnostics.empty()) { log += diagnostics + '\n'; }
            if (!compiled) { return makeError(compiled.error()); }
            stages[index] = std::move(*compiled);
        }
        result = initializeResourceKernel(*context.device, ResourceRayTracingKernelDesc{
            .rayGenerationSpirv = stages[0].spirv, .missSpirv = stages[1].spirv,
            .closestHitSpirv = stages[2].spirv, .anyHitSpirv = stages[3].spirv,
            .pushConstantSize = sizeof(ScenePathTracePush), .bindings = baseBindings,
            .debugName = "ScenePathTracePass.ray-pipeline",
            .resourceParameterSize = sizeof(SceneResourceParameters),
            .specializationConstants = gltfExperiment ? std::span<const ShaderSpecializationConstant>{}
                : sceneShaderSpecializationConstants(shaderProgram, shaderOptions, defines),
            .enableInvocationReorder = invocationReorder},
            rayProgram_, rayEncoder_, log);
        if (!result) { return result; }
        compiledShaderKey_ = shaderKey;
        compiledClosureValueKey_ = valuePrograms->key();
        compiledPhysicalAtmosphere_ = physicalAtmosphere;
        compiledSceneHasFiber_ = sceneHasFiber;
        compiledSceneStrictlyOpaque_ = sceneStrictlyOpaque;
        compiledSceneHasAlphaCoverage_ = sceneHasAlphaCoverage;
        compiledSingleSampleGuides_ = singleSampleGuides;
        compiledInlineComputeRoot_ = false;
        compiledTrustedSceneParameters_ = false;
        compiledTextureFeedbackWaveRequested_ = boolProperty(properties(), "textureFeedbackWave", false);
        compiledTextureFeedbackWaveHistogramRequested_ = false;
        compiledSplitPrimaryGuides_ = false;
        compiledWavefrontPathTrace_ = false;
        compiledRayMaterialQueue_ = false;
        compiledRayPipeline_ = true;
        compiledVkGltf_ = vkGltf;
        compiledSimpleBSDF_ = simpleBSDF;
        compiledInvocationReorder_ = invocationReorder;
        compiledInvocationReorderShadow_ = invocationReorderShadow;
        return {};
    }
    const std::vector<ComputeResourceBindingDesc> cacheBindings = [baseBindings]() {
        std::vector<ComputeResourceBindingDesc> bindings = baseBindings;
        bindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, cacheParams),
            .kind = ComputeResourceBindingKind::StorageBuffer,
        });
        return bindings;
    }();

    uint32_t closureCacheHits = 0;
    uint32_t closureCacheMisses = 0;
    if (classified && (closurePrograms_.empty() || compiledClosureValueKey_ != valuePrograms->key())) {
        // A Slab-only edit can leave the binned OpenPBR shader key unchanged.
        // The full-screen debug kernel dispatches all closures in one shader.
        deferredDebugProgram_.clear();
        if (!closurePrograms_.empty()) {
            const ComputeKernel* oldBegin = closurePrograms_.data();
            const ComputeKernel* oldEnd = oldBegin + closurePrograms_.size();
            std::erase_if(materialExecutables_, [&](const auto& entry) {
                return entry.kernel == &deferredDebugProgram_ || (entry.kernel >= oldBegin && entry.kernel < oldEnd);
            });
        }
        materialProgramBinGeneration_ = 0;
        // Resize once before retaining element addresses in executable keys.
        closurePrograms_.assign(valuePrograms->programCount() + 1, ComputeKernel{});
        if (programBinning) {
            for (const auto& manifest : valuePrograms->manifests()) {
                const uint64_t cacheKey = standaloneProgramCacheKey(manifest);
                if (const auto cached = closureProgramCache_.find(cacheKey);
                    cached != closureProgramCache_.end() && cached->second.kernel.valid()) {
                    closurePrograms_[manifest.programId] = cached->second.kernel;
                    registerMaterialExecutable(&closurePrograms_[manifest.programId], cached->second.artifact);
                    ++closureCacheHits;
                }
            }
        }
    }

    struct PendingPermutationJob {
        PathTracePermutation permutation = PathTracePermutation::Base;
        std::vector<std::pair<std::string, std::string>> extraDefines;
        const std::vector<ComputeResourceBindingDesc>* bindings = nullptr;
        ComputeKernel* target = nullptr;
        MaterialProgramId definition = MaterialProgramId::OpenPBRComposite;
        std::string overrideModule;
        std::string overrideEntry;
        std::string overrideMaterialInclude;
        uint64_t closureProgramKey = 0;
        bool standaloneDeferredStage = false;
        bool indirectBindable = false;
        bool isBaseJob = false;
        std::optional<OpenPBRWavefrontStage> wavefrontStage;
        std::optional<OpenPBRRayMaterialStage> rayMaterialStage;
        Result<> result;
        std::string diagnostics;
        std::shared_ptr<const MaterialExecutableArtifact> artifact;
    };
    const bool deferredDgcIndirectBindable = classified && MaterialBinning::supportsDeviceGeneratedCommands(*context.device);
    std::vector<PendingPermutationJob> pendingJobs;
    if (!wavefrontPathTrace && !rayMaterialQueue && !programs_[static_cast<size_t>(PathTracePermutation::Base)].valid()) {
        PendingPermutationJob baseJob{
            .permutation = PathTracePermutation::Base,
            .bindings = &baseBindings,
            .target = &programs_[static_cast<size_t>(PathTracePermutation::Base)],
            .indirectBindable = deferredDgcIndirectBindable,
            .isBaseJob = true,
        };
        if (classified) {
            // Both fixed and sparse bins dispatch transmission through Base.
            // classifiedPrograms_ holds only the preceding classes (0 through 3).
            baseJob.extraDefines.emplace_back("MATERIAL_CLASS", "4");
        }
        pendingJobs.push_back(std::move(baseJob));
    }
    if (classified) {
        for (uint32_t type = 0; type < classifiedPrograms_.size(); ++type) {
            if (classifiedPrograms_[type].valid()) { continue; }
            if (type == 0) {
                pendingJobs.push_back(PendingPermutationJob{
                    .permutation = PathTracePermutation::Base,
                    .bindings = &baseBindings,
                    .target = &classifiedPrograms_[0],
                    .overrideModule = "Features/VisibilityBuffer/VisibilityBufferSky",
                    .overrideEntry = "visibilityBufferSkyBinnedMain",
                    .standaloneDeferredStage = true,
                    .indirectBindable = deferredDgcIndirectBindable,
                });
            } else {
                pendingJobs.push_back(PendingPermutationJob{
                    .permutation = PathTracePermutation::Base,
                    .extraDefines = {{"MATERIAL_CLASS", std::to_string(type)}},
                    .bindings = &baseBindings,
                    .target = &classifiedPrograms_[type],
                    .indirectBindable = deferredDgcIndirectBindable,
                });
            }
        }
    } else if (visibilityDeferred_ && !skyFlatProgram_.valid()) {
        pendingJobs.push_back(PendingPermutationJob{
            .permutation = PathTracePermutation::Base,
            .bindings = &baseBindings,
            .target = &skyFlatProgram_,
            .overrideModule = "Features/VisibilityBuffer/VisibilityBufferSky",
            .overrideEntry = "visibilityBufferSkyMain",
            .standaloneDeferredStage = true,
        });
    }
    if (visibilityDeferred_ && !aerialCompositeProgram_.valid()) {
        pendingJobs.push_back(PendingPermutationJob{
            .permutation = PathTracePermutation::Base,
            .bindings = &baseBindings,
            .target = &aerialCompositeProgram_,
            .overrideModule = "Features/VisibilityBuffer/VisibilityBufferAerialComposite",
            .overrideEntry = "visibilityBufferAerialCompositeMain",
            .standaloneDeferredStage = true,
        });
    }
    if (visibilityDeferred_ && compileFastPath && !aerialCompositeFastProgram_.valid()) {
        pendingJobs.push_back(PendingPermutationJob{
            .permutation = PathTracePermutation::Base,
            .extraDefines = {{"METALLIC_DEFERRED_FAST_PATH", "1"}},
            .bindings = &baseBindings,
            .target = &aerialCompositeFastProgram_,
            .overrideModule = "Features/VisibilityBuffer/VisibilityBufferAerialComposite",
            .overrideEntry = "visibilityBufferAerialCompositeMain",
            .standaloneDeferredStage = true,
        });
    }
    if (compileFastPath) {
        for (uint32_t type = 1; type < classifiedPrograms_.size(); ++type) {
            auto& fastProgram = fastPathClassifiedPrograms_[type - 1];
            if (!fastProgram.valid()) {
                std::vector<std::pair<std::string, std::string>> fastDefines{
                    {"MATERIAL_CLASS", std::to_string(type)},
                    {"METALLIC_DEFERRED_FAST_PATH", "1"},
                };
                if (fastPathNoTerrainLayers) {
                    fastDefines.emplace_back("METALLIC_DEFERRED_NO_TERRAIN_LAYERS", "1");
                }
                pendingJobs.push_back(PendingPermutationJob{
                    .permutation = PathTracePermutation::Base,
                    .extraDefines = std::move(fastDefines),
                    .bindings = &baseBindings,
                    .target = &fastProgram,
                    .indirectBindable = deferredDgcIndirectBindable,
                });
            }
        }
    }
    if (compileTerrainFastPath && !terrainFastPathProgram_.valid()) {
        pendingJobs.push_back(PendingPermutationJob{
            .permutation = PathTracePermutation::Base,
            .extraDefines = {{"MATERIAL_CLASS", "1"}, {"METALLIC_DEFERRED_FAST_PATH", "1"}, {"METALLIC_DEFERRED_TERRAIN_ONLY", "1"}},
            .bindings = &baseBindings,
            .target = &terrainFastPathProgram_,
            .indirectBindable = deferredDgcIndirectBindable,
        });
    }
    if (classified) {
        for (const auto& manifest : valuePrograms->manifests()) {
            const bool isOpenPBR = manifest.closureFamily == MaterialClosureFamily::OpenPBRCompositeClosure;
            if (isOpenPBR && !programBinning) { continue; }
            auto& program = closurePrograms_[manifest.programId];
            if (program.valid()) { continue; }
            ++closureCacheMisses;
            PendingPermutationJob closureJob{
                .permutation = PathTracePermutation::Base,
                .bindings = &baseBindings,
                .target = &program,
                .indirectBindable = deferredDgcIndirectBindable,
            };
            if (isOpenPBR) {
                const uint64_t spec = standaloneProgramSpecBits(manifest);
                const bool needsTransmission = (spec & (1ull << 0u)) != 0ull;
                const bool hasCoat = (spec & (1ull << 1u)) != 0ull;
                const bool hasFuzz = (spec & (1ull << 2u)) != 0ull;
                const bool hasSss = (spec & (1ull << 3u)) != 0ull;
                const bool hasAniso = (spec & (1ull << 4u)) != 0ull;
                const bool hasWrinkles = (spec & (1ull << 5u)) != 0ull;
                const bool hasViewDirTs = (spec & (1ull << 6u)) != 0ull;
                const bool hasCustomLayers = hasCoat || hasFuzz;
                closureJob.definition = MaterialProgramId::OpenPBRComposite;
                closureJob.extraDefines = {
                    {"MATERIAL_CLASS", needsTransmission ? "4" : "3"},
                    {"MATERIAL_PROGRAM_ID", "1"},
                    {"MATERIAL_CLOSURE_FAMILY", "0"},
                    {"METALLIC_OPENPBR_CUSTOM_LAYERS", hasCustomLayers ? "1" : "0"},
                    {"METALLIC_PROGRAM_HAS_COAT", hasCoat ? "1" : "0"},
                    {"METALLIC_PROGRAM_HAS_FUZZ", hasFuzz ? "1" : "0"},
                    {"METALLIC_PROGRAM_HAS_SSS", hasSss ? "1" : "0"},
                    {"METALLIC_PROGRAM_HAS_ANISO", hasAniso ? "1" : "0"},
                    {"METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES", hasWrinkles ? "1" : "0"},
                    {"METALLIC_PROGRAM_HAS_VIEW_DIR_TS", hasViewDirTs ? "1" : "0"},
                };
            } else {
                closureJob.definition = manifest.closureFamily == MaterialClosureFamily::SingleSlabClosure
                    ? MaterialProgramId::SingleSlab : MaterialProgramId::DualSlab;
                closureJob.extraDefines = {
                    {"MATERIAL_CLASS", "4"},
                    {"MATERIAL_PROGRAM_ID", programBinning ? "1" : std::to_string(manifest.programId)},
                    {"MATERIAL_CLOSURE_FAMILY", manifest.closureFamily == MaterialClosureFamily::SingleSlabClosure ? "1" : "2"},
                    {"METALLIC_OPENPBR_CUSTOM_LAYERS", "0"},
                    {"METALLIC_PROGRAM_HAS_SSS", "0"},
                    {"METALLIC_PROGRAM_HAS_CHARACTER_WRINKLES", "0"},
                };
            }
            if (programBinning) {
                std::filesystem::path programDir;
                if (!valuePrograms->writeProgramInclude(PROJECT_SOURCE_DIR "/.cache/materials", manifest.programId, programDir, log)) {
                    return makeError(Error::Failure);
                }
                closureJob.overrideMaterialInclude = programDir.string();
                closureJob.closureProgramKey = standaloneProgramCacheKey(manifest);
            }
            pendingJobs.push_back(std::move(closureJob));
        }
        if (programBinning && (closureCacheHits > 0 || closureCacheMisses > 0)) {
            spdlog::info("[MaterialClosureCache] hits={} misses={} cached={}",
                closureCacheHits, closureCacheMisses, closureProgramCache_.size());
        }
    }
    const std::vector<ComputeResourceBindingDesc> sharcBindings = [cacheBindings]() {
        std::vector<ComputeResourceBindingDesc> bindings = cacheBindings;
        bindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, sharcHashEntries),
            .kind = ComputeResourceBindingKind::StorageBuffer,
        });
        bindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, sharcAccumulation),
            .kind = ComputeResourceBindingKind::StorageBuffer,
        });
        bindings.push_back(ComputeResourceBindingDesc{
            .binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, sharcResolved),
            .kind = ComputeResourceBindingKind::StorageBuffer,
        });
        return bindings;
    }();
    if (cacheMode_ == kScenePathTraceCacheModeSharc) {
        if (!programs_[static_cast<size_t>(PathTracePermutation::SharcUpdate)].valid()) {
            pendingJobs.push_back(PendingPermutationJob{
                .permutation = PathTracePermutation::SharcUpdate,
                .extraDefines = {{"SHARC_UPDATE", "1"}},
                .bindings = &sharcBindings,
                .target = &programs_[static_cast<size_t>(PathTracePermutation::SharcUpdate)],
            });
        }
        if (!wavefrontPathTrace && !programs_[static_cast<size_t>(PathTracePermutation::SharcQuery)].valid()) {
            pendingJobs.push_back(PendingPermutationJob{
                .permutation = PathTracePermutation::SharcQuery,
                .extraDefines = {{"SHARC_QUERY", "1"}},
                .bindings = &sharcBindings,
                .target = &programs_[static_cast<size_t>(PathTracePermutation::SharcQuery)],
            });
        }
    }
    if (wavefrontPathTrace) {
        const bool wfSharc = cacheMode_ == kScenePathTraceCacheModeSharc;
        const auto* shadeBindings = wfSharc ? &sharcBindings : &baseBindings;
        std::vector<std::pair<std::string, std::string>> shadeDefines;
        if (wfSharc) { shadeDefines.emplace_back("SHARC_QUERY", "1"); }
        if (!wavefrontPrimaryProgram_.valid()) {
            pendingJobs.push_back(PendingPermutationJob{
                .permutation = PathTracePermutation::Base,
                .bindings = &baseBindings,
                .target = &wavefrontPrimaryProgram_,
                .wavefrontStage = OpenPBRWavefrontStage::Primary,
            });
        }
        if (!wavefrontIntersectProgram_.valid()) {
            pendingJobs.push_back(PendingPermutationJob{
                .permutation = PathTracePermutation::Base,
                .bindings = &baseBindings,
                .target = &wavefrontIntersectProgram_,
                .wavefrontStage = OpenPBRWavefrontStage::Intersect,
            });
        }
        if (!wavefrontShadeOpaquePrograms_[wavefrontCacheSlot].valid()) {
            pendingJobs.push_back(PendingPermutationJob{
                .permutation = wfSharc ? PathTracePermutation::SharcQuery : PathTracePermutation::Base,
                .extraDefines = shadeDefines,
                .bindings = shadeBindings,
                .target = &wavefrontShadeOpaquePrograms_[wavefrontCacheSlot],
                .wavefrontStage = OpenPBRWavefrontStage::ShadeOpaque,
            });
        }
        if (!wavefrontShadeComplexPrograms_[wavefrontCacheSlot].valid()) {
            pendingJobs.push_back(PendingPermutationJob{
                .permutation = wfSharc ? PathTracePermutation::SharcQuery : PathTracePermutation::Base,
                .extraDefines = shadeDefines,
                .bindings = shadeBindings,
                .target = &wavefrontShadeComplexPrograms_[wavefrontCacheSlot],
                .wavefrontStage = OpenPBRWavefrontStage::ShadeComplex,
            });
        }
    }
    if (rayMaterialQueue) {
        constexpr std::array stages{
            OpenPBRRayMaterialStage::Primary,
            OpenPBRRayMaterialStage::Trace,
            OpenPBRRayMaterialStage::Shade,
            OpenPBRRayMaterialStage::Resolve,
        };
        for (size_t index = 0; index < stages.size(); ++index) {
            if (!rayMaterialPrograms_[index].valid()) {
                pendingJobs.push_back(PendingPermutationJob{
                    .permutation = PathTracePermutation::Base,
                    .bindings = &baseBindings,
                    .target = &rayMaterialPrograms_[index],
                    .rayMaterialStage = stages[index],
                });
            }
        }
    }

    if (!pendingJobs.empty()) {
        auto* inheritedDependencyTracker = ScopedShaderDependencyCapture::current();
        const auto* inheritedPreparedShaders = ScopedPreparedHotReloadShaders::current();
        auto runJob = [&](PendingPermutationJob& job) {
            ScopedPreparedHotReloadShaders preparedScope(inheritedPreparedShaders);
            ScopedShaderDependencyCapture dependencyScope(inheritedDependencyTracker);
            std::vector<SlangMacroDefine> defines;
            defines.reserve(job.extraDefines.size() + 24);
            bool hasOpenPBRCustomLayersDefine = false;
            for (const auto& [name, value] : job.extraDefines) {
                if (name == "METALLIC_OPENPBR_CUSTOM_LAYERS") { hasOpenPBRCustomLayersDefine = true; }
                defines.push_back({name.c_str(), value.c_str()});
            }
            if (exportLumenReceivers) {
                defines.push_back({"METALLIC_DEFERRED_LUMEN_RECEIVERS", "1"});
                if (!exportLumenPosition) { defines.push_back({"METALLIC_DEFERRED_LUMEN_POSITION", "0"}); }
                if (!exportLumenDiffuse) { defines.push_back({"METALLIC_DEFERRED_LUMEN_DIFFUSE", "0"}); }
            }
            if (exportSubsurfaceBuffers) { defines.push_back({"METALLIC_DEFERRED_SUBSURFACE_BUFFERS", "1"}); }
            if (retainEnvironmentDiffuse) { defines.push_back({"METALLIC_DEFERRED_RETAIN_ENVIRONMENT_DIFFUSE", "1"}); }
            if (exportLumenPreviousPosition) { defines.push_back({"METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION", "1"}); }
            if (exportLumenSpecular) { defines.push_back({"METALLIC_DEFERRED_LUMEN_SPECULAR", "1"}); }
            if (exportLumenDiffuseAlbedo) { defines.push_back({"METALLIC_DEFERRED_LUMEN_AO_ALBEDO", "1"}); }
            std::array<std::pair<std::string, std::string>, 17> diagnosticDefines;
            if (pathDiagnosticsEnabled()) {
                const auto& pixels = properties().at("diagnosticPixels");
                defines.push_back({"METALLIC_PT_PATH_DIAGNOSTICS", "1"});
                diagnosticDefines[0] = {"METALLIC_PT_DIAGNOSTIC_COUNT", std::to_string(pixels.size())};
                for (size_t i = 0; i < 8u; ++i) {
                    diagnosticDefines[1 + i * 2] = {"METALLIC_PT_DIAGNOSTIC_X" + std::to_string(i), std::to_string(i < pixels.size() ? pixels[i][0].get<uint32_t>() : 0u)};
                    diagnosticDefines[2 + i * 2] = {"METALLIC_PT_DIAGNOSTIC_Y" + std::to_string(i), std::to_string(i < pixels.size() ? pixels[i][1].get<uint32_t>() : 0u)};
                }
                for (const auto& [name, value] : diagnosticDefines) {
                    defines.push_back({name.c_str(), value.c_str()});
                }
            }
            if (singleSampleGuides && job.permutation != PathTracePermutation::SharcUpdate) {
                defines.push_back({"METALLIC_PT_SINGLE_SAMPLE", "1"});
            }
            ShaderRequest request;
            std::span<const ShaderSpecializationConstant> specializationConstants{};
            if (job.wavefrontStage.has_value()) {
                request = makeOpenPBRWavefrontShaderRequest(shaderOptions, defines, *job.wavefrontStage);
                if (*job.wavefrontStage == OpenPBRWavefrontStage::ShadeOpaque ||
                    *job.wavefrontStage == OpenPBRWavefrontStage::ShadeComplex) {
                    specializationConstants = sceneShaderSpecializationConstants(shaderProgram, shaderOptions, defines);
                }
            } else if (job.rayMaterialStage.has_value()) {
                request = makeOpenPBRRayMaterialShaderRequest(shaderOptions, *job.rayMaterialStage);
            } else if (job.standaloneDeferredStage) {
                request = ShaderRequest{
                    .module = job.overrideModule,
                    .entry = job.overrideEntry,
                    .capabilities = {"spvGroupNonUniformBallot"},
                };
                for (const auto& define : defines) {
                    request.defines.emplace_back(define.name, define.value);
                }
            } else {
                SceneShaderOptions jobShaderOptions = shaderOptions;
                if (!job.overrideMaterialInclude.empty()) {
                    jobShaderOptions.customMaterials = true;
                    jobShaderOptions.materialInclude = job.overrideMaterialInclude;
                }
                const bool useSplitRequest = splitPrimaryGuides && job.permutation != PathTracePermutation::SharcUpdate;
                request = useSplitRequest
                    ? makeOpenPBRPrimarySplitShaderRequest(jobShaderOptions, defines, false)
                    : makeSceneShaderRequest(shaderProgram, jobShaderOptions, defines);
                specializationConstants = sceneShaderSpecializationConstants(shaderProgram, jobShaderOptions, defines);
            }
            const PathTraceShaderPolicy sourcePolicy{
                inlineComputeRoot, trustedSceneParameters, textureFeedbackWave, textureFeedbackWaveHistogram};
            applyPathTraceShaderPolicy(request, sourcePolicy);
            if (!job.standaloneDeferredStage) {
                if (!visibilityDeferred_ &&
                    shaderProgram == SceneShaderProgram::OpenPBRPathTrace &&
                    job.permutation == PathTracePermutation::Base &&
                    cacheMode_ == kScenePathTraceCacheModeOff &&
                    !exportGuides &&
                    !specializationConstants.empty()) {
                    // When neither SHaRC nor DLSS-RR guides are active on this pass, drop
                    // the four-way cache/guide specialization wrapper so Slang eliminates
                    // dead guide and SHaRC IR before Vulkan PSO compilation.
                    std::erase_if(request.defines, [](const auto& entry) {
                        return entry.first == "SHARC_QUERY" ||
                            entry.first == "METALLIC_PT_CACHE_QUERY_SPECIALIZATION" ||
                            entry.first == "METALLIC_PT_GUIDE_SPECIALIZATION";
                    });
                    specializationConstants = {};
                }
                const bool jobHasCustomMaterials = !job.overrideMaterialInclude.empty() || shaderOptions.customMaterials;
                const auto hasDefine = [&](std::string_view key) {
                    return std::any_of(request.defines.begin(), request.defines.end(),
                        [&](const auto& entry) { return entry.first == key; });
                };
                if (jobHasCustomMaterials && !hasOpenPBRCustomLayersDefine &&
                    valuePrograms->openPBRValueProgramCount() == 0 &&
                    !hasDefine("METALLIC_OPENPBR_CUSTOM_LAYERS")) {
                    request.defines.emplace_back("METALLIC_OPENPBR_CUSTOM_LAYERS", "0");
                }
                if (!visibilityDeferred_ && !sceneHasFiber && !hasDefine("METALLIC_SCENE_HAS_FIBER")) {
                    request.defines.emplace_back("METALLIC_SCENE_HAS_FIBER", "0");
                }
                if (groomRayTracing) {
                    if (!hasDefine("METALLIC_GROOM_RAY_TRACING")) {
                        request.defines.emplace_back("METALLIC_GROOM_RAY_TRACING", "1");
                    }
                    if (!hasDefine("METALLIC_GROOM_SEGMENTS_OFFSET")) {
                        request.defines.emplace_back("METALLIC_GROOM_SEGMENTS_OFFSET",
                            wavefrontPathTrace ? "440" : "416");
                    }
                    if (!hasDefine("METALLIC_GROOM_MATERIALS_OFFSET")) {
                        request.defines.emplace_back("METALLIC_GROOM_MATERIALS_OFFSET",
                            wavefrontPathTrace ? "444" : "420");
                    }
                }
                if (!visibilityDeferred_ && useOpenPBR && !rayPipeline && !sceneHasAlphaCoverage && !groomRayTracing &&
                    !hasDefine("METALLIC_SCENE_NO_ALPHA_COVERAGE")) {
                    request.defines.emplace_back("METALLIC_SCENE_NO_ALPHA_COVERAGE", "1");
                }
                if (!visibilityDeferred_ && useOpenPBR && !rayPipeline && sceneStrictlyOpaque) {
                    if (!hasDefine("METALLIC_SCENE_STRICT_OPAQUE_SHADOWS")) {
                        request.defines.emplace_back("METALLIC_SCENE_STRICT_OPAQUE_SHADOWS", "1");
                    }
                    if (!hasDefine("METALLIC_PT_OPAQUE_ONLY")) {
                        request.defines.emplace_back("METALLIC_PT_OPAQUE_ONLY", "1");
                    }
                }
                if (!physicalAtmosphere && !hasDefine("METALLIC_PHYSICAL_ATMOSPHERE")) {
                    request.defines.emplace_back("METALLIC_PHYSICAL_ATMOSPHERE", "0");
                }
                if (std::any_of(request.defines.begin(), request.defines.end(), [](const auto& entry) {
                        return entry.first == "METALLIC_DEFERRED_FAST_PATH" && entry.second == "1";
                    }) &&
                    std::find(request.capabilities.begin(), request.capabilities.end(), "spvGroupNonUniformArithmetic") ==
                        request.capabilities.end()) {
                    request.capabilities.emplace_back("spvGroupNonUniformArithmetic");
                }
            }
            const ShaderRequestView source(request);
            std::string debugName;
            if (job.wavefrontStage.has_value()) {
                switch (*job.wavefrontStage) {
                case OpenPBRWavefrontStage::Primary: debugName = "ScenePathTracePass.WavefrontPrimary"; break;
                case OpenPBRWavefrontStage::Intersect: debugName = "ScenePathTracePass.WavefrontIntersect"; break;
                case OpenPBRWavefrontStage::ShadeOpaque:
                    debugName = std::string("ScenePathTracePass.WavefrontShadeOpaque.") + toString(job.permutation); break;
                case OpenPBRWavefrontStage::ShadeComplex:
                    debugName = std::string("ScenePathTracePass.WavefrontShadeComplex.") + toString(job.permutation); break;
                }
            } else if (job.rayMaterialStage.has_value()) {
                switch (*job.rayMaterialStage) {
                case OpenPBRRayMaterialStage::Primary: debugName = "ScenePathTracePass.RayMaterialPrimary"; break;
                case OpenPBRRayMaterialStage::Trace: debugName = "ScenePathTracePass.RayMaterialTrace"; break;
                case OpenPBRRayMaterialStage::Shade: debugName = "ScenePathTracePass.RayMaterialShade"; break;
                case OpenPBRRayMaterialStage::Resolve: debugName = "ScenePathTracePass.RayMaterialResolve"; break;
                }
            } else if (job.standaloneDeferredStage) {
                debugName = std::string("ScenePathTracePass.") + job.overrideEntry;
            } else {
                debugName = std::string("ScenePathTracePass.") + toString(job.permutation);
            }
            job.result = compileMaterialExecutable(*context.device,
                source.desc(),
                {.pushConstantSize = sizeof(ScenePathTracePush), .bindings = *job.bindings,
                    .debugName = debugName.c_str(),
                    .requiresRayQuery = !visibilityDeferred_,
                    .resourceParameterSize = pathDiagnosticsEnabled() ? sizeof(ScenePathDiagnosticResourceParameters) :
                        wavefrontPathTrace ? sizeof(SceneWavefrontResourceParameters) :
                        rayMaterialQueue ? sizeof(SceneRayMaterialResourceParameters) :
                        splitPrimaryGuides ? sizeof(ScenePrimarySplitResourceParameters) :
                        groomRayTracing ? sizeof(SceneGroomResourceParameters) :
                        realtime_ ? sizeof(SceneRealtimeResourceParameters) : sizeof(SceneResourceParameters),
                    .specializationConstants = specializationConstants,
                    .rootTransport = sourcePolicy.rootTransport(),
                    .indirectBindable = job.indirectBindable},
                *job.target, job.artifact, job.diagnostics,
                {.definitionHash = useOpenPBR ? findMaterialProgram(job.definition)->key.definitionHash : 0,
                    .qualityProfile = visibilityDeferred_ && shaderOptions.deferredFloat16 ? 1u : 0u});
        };

        const size_t hardwareThreads = std::max<size_t>(1, std::thread::hardware_concurrency());
        const size_t workerCount = std::min<size_t>(pendingJobs.size(), std::clamp<size_t>(hardwareThreads, 1, 8));
        if (workerCount > 1) {
            std::atomic<size_t> nextJob{0};
            std::vector<std::jthread> workers;
            workers.reserve(workerCount);
            for (size_t worker = 0; worker < workerCount; ++worker) {
                workers.emplace_back([&] {
                    for (;;) {
                        const size_t idx = nextJob.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= pendingJobs.size()) { return; }
                        runJob(pendingJobs[idx]);
                    }
                });
            }
        } else {
            for (auto& job : pendingJobs) { runJob(job); }
        }

        for (auto& job : pendingJobs) {
            if (!job.diagnostics.empty()) { log += job.diagnostics + '\n'; }
            if (!job.result) {
                if (splitPrimaryGuides || wavefrontPathTrace || rayMaterialQueue || inlineComputeRoot || pathDiagnosticsEnabled() || exportLumenReceivers || exportSubsurfaceBuffers) {
                    clearPrograms();
                    compiledShaderKey_.clear();
                    return job.result;
                }
                if (job.isBaseJob && !context.shaderReload) {
                    clearPrograms();
                    log += "Initial material compilation failed; displaying the error material.\n";
                    std::string errorLog;
                    auto fallback = initializeMaterialErrorProgram(*context.device, errorProgram_, errorEncoder_, errorLog);
                    if (!fallback) { log += errorLog; return fallback; }
                    return {};
                }
                return job.result;
            }
            if (job.closureProgramKey != 0) {
                closureProgramCache_[job.closureProgramKey] = {*job.target, job.artifact};
            }
            registerMaterialExecutable(job.target, std::move(job.artifact));
        }
    }

    if (errorProgram_.valid()) { return {}; }
    if (splitPrimaryGuides && !primaryGuidesProgram_.valid()) {
        const SlangMacroDefine defines[] = {{"METALLIC_PT_SINGLE_SAMPLE", "1"}};
        auto request = makeOpenPBRPrimarySplitShaderRequest(shaderOptions, defines, true);
        const PathTraceShaderPolicy sourcePolicy{
            inlineComputeRoot, trustedSceneParameters, textureFeedbackWave, textureFeedbackWaveHistogram};
        applyPathTraceShaderPolicy(request, sourcePolicy);
        const ShaderRequestView source(request);
        std::shared_ptr<const MaterialExecutableArtifact> artifact;
        std::string diagnostics;
        result = compileMaterialExecutable(*context.device, source.desc(),
            {.pushConstantSize = sizeof(ScenePathTracePush), .bindings = baseBindings,
                .debugName = "ScenePathTracePass.PrimaryGuides",
                .resourceParameterSize = sizeof(ScenePrimarySplitResourceParameters),
                .rootTransport = sourcePolicy.rootTransport()},
            primaryGuidesProgram_, artifact, diagnostics,
            {.definitionHash = findMaterialProgram(MaterialProgramId::OpenPBRComposite)->key.definitionHash});
        if (!diagnostics.empty()) { log += diagnostics + '\n'; }
        if (!result) {
            clearPrograms();
            compiledShaderKey_.clear();
            return result;
        }
        registerMaterialExecutable(&primaryGuidesProgram_, std::move(artifact));
    }
    if (rayMaterialQueue && !rayMaterialQueue_.valid()) {
        result = rayMaterialQueue_.initialize(*context.device, log);
        if (!result) {
            clearPrograms();
            compiledShaderKey_.clear();
            return result;
        }
    }

    if (cacheMode_ == kScenePathTraceCacheModeSharc) {

        // SHaRC maintenance programs (clear + resolve).
        auto compileMaintenance =
            [&](SceneShaderProgram program, ComputeKernel& outProgram) -> Result<> {
            const auto request = makeSceneShaderRequest(program, shaderOptions);
            const ShaderRequestView source(request);
            const char* entryPointName = request.entry.c_str();
            ShaderCompileResult maintenanceCompile;
            Result<> maintenanceResult = ShaderRegistry::instance().getShader(source.desc(), maintenanceCompile.diagnostics).transform([&](auto value) { maintenanceCompile = std::move(value); });
            if (!maintenanceResult) {
                log += "compileSlangShaderToSpirv(";
                log += kSceneSharcMaintenanceShaderModuleName;
                log += ".";
                log += entryPointName;
                log += ") returned ";
                log += resultToString(maintenanceResult);
                if (!maintenanceCompile.diagnostics.empty()) {
                    log += ": ";
                    log += maintenanceCompile.diagnostics;
                }
                log += '\n';
                outProgram.clear();
                return maintenanceResult;
            }
            std::string programLog;
            const std::string maintenanceDebugName =
                std::string("ScenePathTracePass.") + entryPointName;
            maintenanceResult = outProgram.initialize(
                *context.device,
                ComputeKernelDesc{
                    .spirv = maintenanceCompile.spirv,
                    .parameters = parameterAbi<SharcMaintenanceParams>(kSharcMaintenanceABI, ParameterTransport::InlinePush),
                    .debugName = maintenanceDebugName.c_str(),
                },
                programLog);
            if (!programLog.empty()) {
                if (!log.empty() && log.back() != '\n') {
                    log += '\n';
                }
                log += programLog;
            }
            if (!maintenanceResult) {
                outProgram.clear();
            }
            return maintenanceResult;
        };
        if (!sharcClearProgram_.valid()) {
            result = compileMaintenance(SceneShaderProgram::SharcClear, sharcClearProgram_);
            if (!result) {
                return result;
            }
        }
        if (!sharcResolveProgram_.valid()) {
            result = compileMaintenance(useOpenPBRBsdf(properties()) ? SceneShaderProgram::OpenPBRSharcResolve : SceneShaderProgram::SharcResolve, sharcResolveProgram_);
            if (!result) {
                return result;
            }
        }
    }

    compiledShaderKey_ = shaderKey;
    compiledClosureValueKey_ = valuePrograms->key();
    compiledPhysicalAtmosphere_ = physicalAtmosphere;
    compiledSceneHasFiber_ = sceneHasFiber;
    compiledSceneStrictlyOpaque_ = sceneStrictlyOpaque;
    compiledSceneHasAlphaCoverage_ = sceneHasAlphaCoverage;
    compiledGroomRayTracing_ = groomRayTracing;
    compiledSingleSampleGuides_ = singleSampleGuides;
    compiledInlineComputeRoot_ = inlineComputeRoot;
    compiledTrustedSceneParameters_ = trustedSceneParameters;
    compiledTextureFeedbackWaveRequested_ = boolProperty(properties(), "textureFeedbackWave", false);
    compiledTextureFeedbackWaveHistogramRequested_ = textureFeedbackWaveHistogramRequested;
    compiledSplitPrimaryGuides_ = splitPrimaryGuides;
    compiledWavefrontPathTrace_ = wavefrontPathTrace;
    compiledRayMaterialQueue_ = rayMaterialQueue;
    compiledRayPipeline_ = false;
    compiledVkGltf_ = false;
    compiledSimpleBSDF_ = false;
    compiledInvocationReorder_ = false;
    compiledInvocationReorderShadow_ = true;
    compiledHalfPrecision_ = boolProperty(properties(), "halfPrecision", true);
    compiledStochasticFiltering_ = boolProperty(properties(), "stochasticTextureFiltering", false);
    compiledTerrainVirtualTexture_ = usesTerrainVirtualTexture();
    compiledTerrainVirtualTextureCompression_ = usesTerrainVirtualTextureCompression();
    compiledFastPathNoTerrainLayers_ = fastPathNoTerrainLayers;
    compiledMaterialBinning_ = boolProperty(properties(), "materialBinning", true);
    compiledProgramBinning_ = boolProperty(properties(), "programBinning", true);
    compiledCharacterWrinkles_ = hasCharacterWrinkles;
    compiledExportUpscalerGuides_ = visibilityDeferred_ && boolProperty(properties(), "exportUpscalerGuides", false);
    compiledExportLumenReceivers_ = exportLumenReceivers;
    compiledExportLumenPosition_ = boolProperty(properties(), "exportLumenPosition", true);
    compiledExportLumenDiffuse_ = boolProperty(properties(), "exportLumenDiffuse", true);
    compiledExportSubsurfaceBuffers_ = exportSubsurfaceBuffers;
    compiledShadeOitAlphaBlend_ = visibilityDeferred_ && boolProperty(properties(), "shadeOitAlphaBlend", false);
    compiledExportToonSurfaceMask_ = visibilityDeferred_ && boolProperty(properties(), "exportToonSurfaceMask", false);
    compiledShadeToonOverlay_ = visibilityDeferred_ && boolProperty(properties(), "shadeToonOverlay", false);
    compiledRetainEnvironmentDiffuse_ = retainEnvironmentDiffuse;
    compiledExportLumenPreviousPosition_ = exportLumenPreviousPosition;
    compiledExportLumenSpecular_ = exportLumenSpecular;
    compiledExportLumenDiffuseAlbedo_ = exportLumenDiffuseAlbedo;
    compiledShaderOptions_ = shaderOptions;
    compiledBaseBindings_ = baseBindings;
    if (compiledShadeOitAlphaBlend_) {
        if (auto oitRes = ensureDeferredOitProgram(log); !oitRes) {
            clearPrograms();
            compiledShaderKey_.clear();
            return oitRes;
        }
    }
    if (compiledShadeToonOverlay_) {
        if (auto toonRes = ensureDeferredToonOverlayProgram(log); !toonRes) {
            clearPrograms();
            compiledShaderKey_.clear();
            return toonRes;
        }
    }
    return {};
}

Result<> ScenePathTracePass::compileTerrainVirtualTextureBake(std::string& log)
{
    const bool compress = usesTerrainVirtualTextureCompression();
    if (compress && !device_->capabilities().textureCompressionBC) {
        log += "Terrain VT compression requires Vulkan textureCompressionBC\n";
        return makeError(Error::Unsupported);
    }
    auto request = makeSceneShaderRequest(SceneShaderProgram::Deferred, {});
    request.module = "Features/VisibilityBuffer/TerrainVirtualTextureBake";
    request.entry = "terrainVirtualTextureBakeMain";
    if (compress) { request.defines.emplace_back("METALLIC_TERRAIN_VT_BC", "1"); }
    auto shader = ShaderRegistry::instance().getShader(ShaderRequestView(request).desc(), log);
    if (!shader) { return makeError(shader.error()); }
    using Kind = ComputeResourceBindingKind;
    std::vector<ComputeResourceBindingDesc> bindings{
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materials), .kind = Kind::StorageBuffer},
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialSampler), .kind = Kind::Sampler},
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, materialTextures), .kind = Kind::SampledImage,
            .descriptorCount = sceneResources_.materialTextureCount()},
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, textureSamplingMetadata), .kind = Kind::StorageBuffer},
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTTable), .kind = Kind::StorageBuffer},
        ComputeResourceBindingDesc{.binding = METALLIC_DATA_MEMBER(SceneRealtimeResourceParameters, terrainVTHeightfield),
            .kind = Kind::DataBuffer, .dataStride = 16, .dataAlignment = 16},
    };
    if (compress) {
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTColorBlocks), .kind = Kind::StorageBuffer});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTNormalRoughnessBlocks), .kind = Kind::StorageBuffer});
    } else {
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTColorWrite), .kind = Kind::StorageImage});
        bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTNormalRoughnessWrite), .kind = Kind::StorageImage});
    }
    terrainVT_.reset();
    return initializeResourceKernel(*device_, ResourceComputeKernelDesc{.spirv = shader->spirv,
        .pushConstantSize = sizeof(ScenePathTracePush), .bindings = bindings, .debugName = "Terrain VT page update",
        .requiresRayQuery = false, .resourceParameterSize = sizeof(SceneRealtimeResourceParameters)},
        terrainVTBakeKernel_, terrainVTBakeEncoder_, log);
}

Result<> ScenePathTracePass::compileTerrainVirtualTextureFeedback(std::string& log)
{
    const ShaderRequest request{
        .module = "Features/VisibilityBuffer/TerrainVirtualTextureFeedback",
        .entry = "terrainVirtualTextureFeedbackCompactMain",
    };
    auto shader = ShaderRegistry::instance().getShader(ShaderRequestView(request).desc(), log);
    if (!shader) { return makeError(shader.error()); }
    const std::array bindings{
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTFeedback),
            .kind = ComputeResourceBindingKind::StorageBuffer},
        ComputeResourceBindingDesc{.binding = METALLIC_RESOURCE_MEMBER(SceneRealtimeResourceParameters, terrainVTFeedbackReadback),
            .kind = ComputeResourceBindingKind::StorageBuffer},
    };
    return initializeResourceKernel(*device_, {.spirv = shader->spirv, .bindings = bindings,
        .debugName = "Terrain VT feedback compaction", .requiresRayQuery = false,
        .resourceParameterSize = sizeof(SceneRealtimeResourceParameters)},
        terrainVTFeedbackKernel_, terrainVTFeedbackEncoder_, log);
}

bool ScenePathTracePass::validateWavefrontPathTrace(const RenderGraphProperties& properties, std::string& log) const
{
    if (!boolProperty(properties, "wavefrontPathTrace", false)) { return true; }
    const std::string cacheMode = stringProperty(properties, "cacheMode", "sharc");
    if (realtime_ || visibilityDeferred_ || !useOpenPBRBsdf(properties) ||
        !exportDenoiserGuides(properties) ||
        boolProperty(properties, "splitPrimaryGuides", false) ||
        uintProperty(properties, "samples", kDefaultPathTraceSamples, 1, kMaxPathTraceSamples) != 1 ||
        (cacheMode != "off" && cacheMode != "sharc")) {
        log += "wavefrontPathTrace requires OpenPBR path tracing, exportDenoiserGuides=true, samples=1, splitPrimaryGuides=false and cacheMode=off|sharc\n";
        return false;
    }
    return true;
}

Result<Buffer*> ScenePathTracePass::acquirePrimaryHitsBuffer(CommandBuffer& commands, uint32_t width, uint32_t height)
{
    const uint64_t pixels = uint64_t(width) * height;
    if (pixels == 0 || pixels > (std::numeric_limits<uint32_t>::max() - kOpenPBRPrimaryHitHeaderBytes) / kOpenPBRPrimaryHitStride) {
        return makeError(Error::InvalidArgument);
    }
    if (!primaryHitHeaderInit_) {
        std::unique_ptr<Buffer> header;
        auto created = device_->createBuffer(BufferDesc{
            .size = kOpenPBRPrimaryHitHeaderBytes,
            .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload,
        }).transform([&](auto buffer) { header = std::move(buffer); });
        if (!created || !header) { return makeError(created ? Error::Failure : created.error()); }
        void* mapped = header->map();
        if (!mapped) { return makeError(Error::Failure); }
        const std::array<uint32_t, 4> initialHeader{0u, 1u, 1u, 0u};
        std::memcpy(mapped, initialHeader.data(), sizeof(initialHeader));
        header->flush({0, sizeof(initialHeader)});
        header->unmap();
        primaryHitHeaderInit_ = std::move(header);
    }
    const uint64_t requiredBytes = kOpenPBRPrimaryHitHeaderBytes + pixels * kOpenPBRPrimaryHitStride;
    auto freeSlot = std::find_if(primaryHitPool_.begin(), primaryHitPool_.end(),
        [](const auto& buffer) { return buffer.use_count() == 1; });
    if (freeSlot == primaryHitPool_.end() || (*freeSlot)->desc().size < requiredBytes) {
        std::unique_ptr<Buffer> buffer;
        auto created = device_->createBuffer(BufferDesc{
            .size = requiredBytes,
            .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect | BufferUsageBits::TransferDestination,
            .memoryLocation = MemoryLocation::Device,
        }).transform([&](auto allocated) { buffer = std::move(allocated); });
        if (!created || !buffer) { return makeError(created ? Error::Failure : created.error()); }
        if (freeSlot == primaryHitPool_.end()) {
            primaryHitPool_.emplace_back(std::move(buffer));
            freeSlot = std::prev(primaryHitPool_.end());
        } else {
            *freeSlot = std::shared_ptr<Buffer>(std::move(buffer));
        }
    }
    if (auto retained = commands.retainResource(*freeSlot); !retained) { return makeError(retained.error()); }
    if (auto retained = commands.retainResource(primaryHitHeaderInit_->retainAllocation()); !retained) { return makeError(retained.error()); }
    return freeSlot->get();
}

Result<> ScenePathTracePass::appendSplitPrimaryStages(
    RenderGraphExecutionContext& context,
    const ScenePathTracePush& push,
    std::span<const ComputeDispatchBinding> primaryBindings,
    std::span<const ComputeDispatchBinding> continuationBindings,
    ComputeKernel& continuationProgram,
    Buffer* primaryHits,
    StageResources& resources,
    std::vector<RenderGraphStage>& stages,
    std::vector<RenderGraphStageUse>& primaryUses,
    std::vector<RenderGraphStageUse>& continuationUses,
    CPUProfileRecorder* profiler)
{
    using Access = RenderGraphResourceAccess;
    auto headerSlice = primaryHitHeaderInit_->slice({0, kOpenPBRPrimaryHitHeaderBytes});
    if (!headerSlice) { return makeError(headerSlice.error()); }
    resources.buffers.push_back({"primaryHitHeaderInit", *headerSlice, Access::BufferTransferRead});
    if (auto result = importBuffer(resources, "primaryHits", primaryHits); !result) { return result; }

    static constexpr std::array resetUses{
        RenderGraphStageUse{"primaryHitHeaderInit", Access::BufferTransferRead},
        RenderGraphStageUse{"primaryHits", Access::BufferTransferWrite},
    };
    primaryUses = {
        {"primaryHits", Access::BufferStorageReadWrite},
        {"output.color", Access::TextureStorageReadWrite},
        {"albedo", Access::TextureStorageWrite},
        {"specularAlbedo", Access::TextureStorageWrite},
        {"normalRoughness", Access::TextureStorageWrite},
        {"motionVectors", Access::TextureStorageWrite},
        {"linearDepth", Access::TextureStorageWrite},
        {"specularHitDistance", Access::TextureStorageWrite},
        {"depth", Access::TextureStorageWrite},
    };
    if (push.enableAccumulation != 0) {
        primaryUses.push_back({"historyCurrent", Access::TextureStorageReadWrite});
        primaryUses.push_back({"historyPrevious", Access::TextureStorageRead});
    }
    continuationUses = resources.uses;
    std::erase_if(continuationUses, [](const RenderGraphStageUse& use) {
        return use.resource == "albedo" || use.resource == "specularAlbedo" ||
            use.resource == "normalRoughness" || use.resource == "motionVectors" ||
            use.resource == "linearDepth" || use.resource == "depth";
    });
    continuationUses.push_back({"primaryHits", Access::BufferIndirectRead});
    continuationUses.push_back({"primaryHits", Access::BufferShaderRead});

    auto dstHeaderSlice = primaryHits->slice({0, kOpenPBRPrimaryHitHeaderBytes});
    if (!dstHeaderSlice) { return makeError(dstHeaderSlice.error()); }
    stages.push_back({"Reset primary hits", resetUses,
        [src = *headerSlice, dst = *dstHeaderSlice](CommandBuffer& commands) {
            return commands.copyBuffer(src, dst);
        }});
    stages.push_back({"Primary guides", primaryUses,
        [this, primaryBindings, &push, width = context.width(), height = context.height(), profiler](CommandBuffer& commands) {
            return dispatchResources(primaryGuidesProgram_, encoderFor(primaryGuidesProgram_), {
                .commandBuffer = &commands, .bindings = primaryBindings,
                .pushData = &push, .pushDataSize = sizeof(push),
                .groupCountX = (width + 7) / 8,
                .groupCountY = (height + 7) / 8,
                .groupCountZ = 1, .profiler = profiler,
            });
        }});
    stages.push_back({"Path continuation", continuationUses,
        [this, &continuationProgram, continuationBindings, &push, primaryHits, profiler](CommandBuffer& commands) {
            return dispatchResources(continuationProgram, encoderFor(continuationProgram), {
                .commandBuffer = &commands, .bindings = continuationBindings,
                .pushData = &push, .pushDataSize = sizeof(push),
                .indirectArguments = primaryHits,
                .indirectOffset = 0, .profiler = profiler,
            });
        }});
    return {};
}

Result<ScenePathTracePass::WavefrontBufferSet*> ScenePathTracePass::acquireWavefrontBuffers(CommandBuffer& commands, uint32_t width, uint32_t height)
{
    const uint64_t pixels = uint64_t(width) * height;
    if (pixels == 0 || pixels > (std::numeric_limits<uint32_t>::max() - kOpenPBRWavefrontQueueHeaderBytes) / kOpenPBRWavefrontPathStateStride) {
        return makeError(Error::InvalidArgument);
    }
    const uint64_t rayQueueBytes = kOpenPBRWavefrontQueueHeaderBytes + pixels * kOpenPBRWavefrontRayStride;
    const uint64_t hitQueueBytes = kOpenPBRWavefrontQueueHeaderBytes + pixels * kOpenPBRWavefrontHitStride;
    const uint64_t pathStateBytes = pixels * kOpenPBRWavefrontPathStateStride;
    const uint32_t stackCapacity = static_cast<uint32_t>(std::max<uint64_t>(pixels / 4u, 4096u));
    const uint64_t stackBytes = kOpenPBRWavefrontInteriorStackHeaderBytes + uint64_t(stackCapacity) * kOpenPBRWavefrontInteriorStackStride;

    if (!wavefrontHeaderInit_ || wavefrontHeaderInitStackCapacity_ != stackCapacity) {
        std::unique_ptr<Buffer> header;
        auto created = device_->createBuffer(BufferDesc{
            .size = 32,
            .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload,
        }).transform([&](auto buffer) { header = std::move(buffer); });
        if (!created || !header) { return makeError(created ? Error::Failure : created.error()); }
        void* mapped = header->map();
        if (!mapped) { return makeError(Error::Failure); }
        const std::array<uint32_t, 8> initialHeaders{0u, 1u, 1u, 0u, 0u, stackCapacity, 0u, 0u};
        std::memcpy(mapped, initialHeaders.data(), sizeof(initialHeaders));
        header->flush({0, sizeof(initialHeaders)});
        header->unmap();
        wavefrontHeaderInit_ = std::move(header);
        wavefrontHeaderInitStackCapacity_ = stackCapacity;
    }

    auto freeSlot = std::find_if(wavefrontBufferPool_.begin(), wavefrontBufferPool_.end(),
        [](const WavefrontBufferSet& set) { return set.freeForReuse(); });
    const bool needsAlloc = freeSlot == wavefrontBufferPool_.end() ||
        freeSlot->rayQueues[0]->desc().size < rayQueueBytes ||
        freeSlot->opaqueHits->desc().size < hitQueueBytes ||
        freeSlot->pathStates->desc().size < pathStateBytes ||
        freeSlot->interiorStacks->desc().size < stackBytes;
    if (needsAlloc) {
        auto makeDeviceBuf = [&](uint64_t size, BufferUsageBits usage) -> Result<std::shared_ptr<Buffer>> {
            std::unique_ptr<Buffer> buf;
            auto res = device_->createBuffer(BufferDesc{
                .size = size, .usage = usage, .memoryLocation = MemoryLocation::Device,
            }).transform([&](auto allocated) { buf = std::move(allocated); });
            if (!res || !buf) { return makeError(res ? Error::Failure : res.error()); }
            return std::shared_ptr<Buffer>(std::move(buf));
        };
        const auto queueUsage = BufferUsageBits::Storage | BufferUsageBits::Indirect | BufferUsageBits::TransferDestination;
        WavefrontBufferSet set;
        if (auto r = makeDeviceBuf(rayQueueBytes, queueUsage)) { set.rayQueues[0] = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeDeviceBuf(rayQueueBytes, queueUsage)) { set.rayQueues[1] = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeDeviceBuf(hitQueueBytes, queueUsage)) { set.opaqueHits = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeDeviceBuf(hitQueueBytes, queueUsage)) { set.complexHits = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeDeviceBuf(pathStateBytes, BufferUsageBits::Storage)) { set.pathStates = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeDeviceBuf(stackBytes, BufferUsageBits::Storage | BufferUsageBits::TransferDestination)) { set.interiorStacks = std::move(*r); } else { return makeError(r.error()); }
        set.stackCapacity = stackCapacity;
        if (freeSlot == wavefrontBufferPool_.end()) {
            wavefrontBufferPool_.push_back(std::move(set));
            freeSlot = std::prev(wavefrontBufferPool_.end());
        } else {
            *freeSlot = std::move(set);
        }
    }
    for (auto* ptr : {&freeSlot->rayQueues[0], &freeSlot->rayQueues[1], &freeSlot->opaqueHits,
                      &freeSlot->complexHits, &freeSlot->pathStates, &freeSlot->interiorStacks}) {
        if (auto r = commands.retainResource(*ptr); !r) { return makeError(r.error()); }
    }
    if (auto r = commands.retainResource(wavefrontHeaderInit_->retainAllocation()); !r) { return makeError(r.error()); }
    return &(*freeSlot);
}

void ScenePathTracePass::appendWavefrontBindings(std::vector<ComputeDispatchBinding>& dst,
    const WavefrontBufferSet& wf, uint32_t inQueueIndex, uint32_t outQueueIndex)
{
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, rayQueueIn),
        .buffer = wf.rayQueues[inQueueIndex].get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, rayQueueOut),
        .buffer = wf.rayQueues[outQueueIndex].get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, opaqueHits),
        .buffer = wf.opaqueHits.get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, complexHits),
        .buffer = wf.complexHits.get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, pathStates),
        .buffer = wf.pathStates.get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneWavefrontResourceParameters, interiorStacks),
        .buffer = wf.interiorStacks.get()});
}

Result<> ScenePathTracePass::appendWavefrontStages(
    RenderGraphExecutionContext& context,
    const ScenePathTracePush& push,
    const std::vector<ComputeDispatchBinding>& primaryBaseBindings,
    const std::vector<ComputeDispatchBinding>& shadeBaseBindings,
    ComputeKernel& opaqueProgram,
    ComputeKernel& complexProgram,
    const WavefrontBufferSet& wf,
    StageResources& resources,
    std::vector<RenderGraphStage>& stages,
    std::vector<std::vector<RenderGraphStageUse>>& stageUsesStorage,
    std::array<std::vector<ComputeDispatchBinding>, 2>& wfPrimaryBindings,
    std::array<std::vector<ComputeDispatchBinding>, 2>& wfShadeBindings,
    CPUProfileRecorder* profiler)
{
    using Access = RenderGraphResourceAccess;
    const uint32_t maxDepth = std::clamp(push.maxDepth, 1u, 32u);
    auto queueHeaderSrc = wavefrontHeaderInit_->slice({0, kOpenPBRWavefrontQueueHeaderBytes});
    auto stackHeaderSrc = wavefrontHeaderInit_->slice({16, kOpenPBRWavefrontInteriorStackHeaderBytes});
    if (!queueHeaderSrc || !stackHeaderSrc) { return makeError(Error::InvalidArgument); }

    resources.buffers.push_back({"wfHeaderInit", *wavefrontHeaderInit_->slice({0, 32}), Access::BufferTransferRead});
    if (auto r = importBuffer(resources, "wfRayQueue0", wf.rayQueues[0].get()); !r) { return r; }
    if (auto r = importBuffer(resources, "wfRayQueue1", wf.rayQueues[1].get()); !r) { return r; }
    if (auto r = importBuffer(resources, "wfOpaqueHits", wf.opaqueHits.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "wfComplexHits", wf.complexHits.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "wfPathStates", wf.pathStates.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "wfInteriorStacks", wf.interiorStacks.get()); !r) { return r; }

    // Build parity-0 (in=q1, out=q0) and parity-1 (in=q0, out=q1) binding vectors.
    wfPrimaryBindings[0] = primaryBaseBindings;
    appendWavefrontBindings(wfPrimaryBindings[0], wf, 1u, 0u);
    wfPrimaryBindings[1] = primaryBaseBindings;
    appendWavefrontBindings(wfPrimaryBindings[1], wf, 0u, 1u);
    wfShadeBindings[0] = shadeBaseBindings;
    appendWavefrontBindings(wfShadeBindings[0], wf, 1u, 0u);
    wfShadeBindings[1] = shadeBaseBindings;
    appendWavefrontBindings(wfShadeBindings[1], wf, 0u, 1u);

    // Pre-reserve stageUsesStorage so spans handed to RenderGraphStage never dangle.
    stageUsesStorage.reserve(stageUsesStorage.size() + size_t(maxDepth) * 4u + 4u);
    const auto addUses = [&](std::vector<RenderGraphStageUse> uses) -> std::span<const RenderGraphStageUse> {
        stageUsesStorage.push_back(std::move(uses));
        return stageUsesStorage.back();
    };

    // Base shading uses (everything in resources.uses except primary-only guide textures).
    std::vector<RenderGraphStageUse> baseShadeUses = resources.uses;
    std::erase_if(baseShadeUses, [](const RenderGraphStageUse& use) {
        return use.resource == "albedo" || use.resource == "specularAlbedo" ||
            use.resource == "normalRoughness" || use.resource == "motionVectors" ||
            use.resource == "linearDepth" || use.resource == "depth";
    });

    auto dstRay0Hdr = wf.rayQueues[0]->slice({0, kOpenPBRWavefrontQueueHeaderBytes});
    auto dstRay1Hdr = wf.rayQueues[1]->slice({0, kOpenPBRWavefrontQueueHeaderBytes});
    auto dstOpaqueHdr = wf.opaqueHits->slice({0, kOpenPBRWavefrontQueueHeaderBytes});
    auto dstComplexHdr = wf.complexHits->slice({0, kOpenPBRWavefrontQueueHeaderBytes});
    auto dstStackHdr = wf.interiorStacks->slice({0, kOpenPBRWavefrontInteriorStackHeaderBytes});
    if (!dstRay0Hdr || !dstRay1Hdr || !dstOpaqueHdr || !dstComplexHdr || !dstStackHdr) {
        return makeError(Error::InvalidArgument);
    }

    // Initial reset of all queue headers + interior stack allocator header.
    stages.push_back({"Wavefront reset init",
        addUses({
            {"wfHeaderInit", Access::BufferTransferRead},
            {"wfRayQueue0", Access::BufferTransferWrite},
            {"wfRayQueue1", Access::BufferTransferWrite},
            {"wfOpaqueHits", Access::BufferTransferWrite},
            {"wfComplexHits", Access::BufferTransferWrite},
            {"wfInteriorStacks", Access::BufferTransferWrite},
        }),
        [qSrc = *queueHeaderSrc, sSrc = *stackHeaderSrc,
         r0 = *dstRay0Hdr, r1 = *dstRay1Hdr, op = *dstOpaqueHdr, cx = *dstComplexHdr, st = *dstStackHdr](CommandBuffer& commands) -> Result<> {
            if (auto r = commands.copyBuffer(qSrc, r0); !r) { return r; }
            if (auto r = commands.copyBuffer(qSrc, r1); !r) { return r; }
            if (auto r = commands.copyBuffer(qSrc, op); !r) { return r; }
            if (auto r = commands.copyBuffer(qSrc, cx); !r) { return r; }
            return commands.copyBuffer(sSrc, st);
        }});

    // Bounce 0: Primary guides + sky miss writeout + 2-bin material classification.
    std::vector<RenderGraphStageUse> primaryUses{
        {"wfOpaqueHits", Access::BufferStorageReadWrite},
        {"wfComplexHits", Access::BufferStorageReadWrite},
        {"output.color", Access::TextureStorageReadWrite},
        {"albedo", Access::TextureStorageWrite},
        {"specularAlbedo", Access::TextureStorageWrite},
        {"normalRoughness", Access::TextureStorageWrite},
        {"motionVectors", Access::TextureStorageWrite},
        {"linearDepth", Access::TextureStorageWrite},
        {"specularHitDistance", Access::TextureStorageWrite},
        {"depth", Access::TextureStorageWrite},
    };
    if (push.enableAccumulation != 0) {
        primaryUses.push_back({"historyCurrent", Access::TextureStorageReadWrite});
        primaryUses.push_back({"historyPrevious", Access::TextureStorageRead});
    }
    stages.push_back({"Wavefront primary guides", addUses(std::move(primaryUses)),
        [this, &b = wfPrimaryBindings[0], &push, width = context.width(), height = context.height(), profiler](CommandBuffer& commands) {
            return dispatchResources(wavefrontPrimaryProgram_, encoderFor(wavefrontPrimaryProgram_), {
                .commandBuffer = &commands, .bindings = b,
                .pushData = &push, .pushDataSize = sizeof(push),
                .groupCountX = (width + 7) / 8,
                .groupCountY = (height + 7) / 8,
                .groupCountZ = 1, .profiler = profiler,
            });
        }});

    // Emit Bounce 0..maxDepth-1 material-sorted shade + intersect wavefront loop.
    for (uint32_t bounce = 0u; bounce < maxDepth; ++bounce) {
        const uint32_t parity = bounce & 1u; // b0: in=q1, out=q0 (parity 0); b1: in=q0, out=q1 (parity 1)
        const char* inRayName = parity == 0u ? "wfRayQueue1" : "wfRayQueue0";
        const char* outRayName = parity == 0u ? "wfRayQueue0" : "wfRayQueue1";
        const bool emitsNextRay = (bounce + 1u) < maxDepth;

        if (bounce > 0u) {
            std::vector<RenderGraphStageUse> resetUses{
                {"wfHeaderInit", Access::BufferTransferRead},
                {"wfOpaqueHits", Access::BufferTransferWrite},
                {"wfComplexHits", Access::BufferTransferWrite},
            };
            if (emitsNextRay) {
                resetUses.push_back({outRayName, Access::BufferTransferWrite});
            }
            const auto outHdr = parity == 0u ? *dstRay0Hdr : *dstRay1Hdr;
            stages.push_back({"Wavefront reset", addUses(std::move(resetUses)),
                [qSrc = *queueHeaderSrc, op = *dstOpaqueHdr, cx = *dstComplexHdr, outHdr, emitsNextRay](CommandBuffer& commands) -> Result<> {
                    if (auto r = commands.copyBuffer(qSrc, op); !r) { return r; }
                    if (auto r = commands.copyBuffer(qSrc, cx); !r) { return r; }
                    if (emitsNextRay) {
                        if (auto r = commands.copyBuffer(qSrc, outHdr); !r) { return r; }
                    }
                    return {};
                }});

            std::vector<RenderGraphStageUse> intersectUses{
                {inRayName, Access::BufferIndirectRead},
                {inRayName, Access::BufferShaderRead},
                {"wfPathStates", Access::BufferShaderRead},
                {"wfOpaqueHits", Access::BufferStorageReadWrite},
                {"wfComplexHits", Access::BufferStorageReadWrite},
                {"output.color", Access::TextureStorageReadWrite},
                {"specularHitDistance", Access::TextureStorageWrite},
            };
            if (push.enableAccumulation != 0) {
                intersectUses.push_back({"historyCurrent", Access::TextureStorageReadWrite});
                intersectUses.push_back({"historyPrevious", Access::TextureStorageRead});
            }
            Buffer* inRayBuf = wf.rayQueues[parity == 0u ? 1u : 0u].get();
            stages.push_back({"Wavefront intersect", addUses(std::move(intersectUses)),
                [this, &b = wfPrimaryBindings[parity], &push, inRayBuf, profiler](CommandBuffer& commands) {
                    return dispatchResources(wavefrontIntersectProgram_, encoderFor(wavefrontIntersectProgram_), {
                        .commandBuffer = &commands, .bindings = b,
                        .pushData = &push, .pushDataSize = sizeof(push),
                        .indirectArguments = inRayBuf, .indirectOffset = 0, .profiler = profiler,
                    });
                }});
        }

        // Material-sorted shade stage: ShadeOpaque and ShadeComplex process
        // strictly disjoint pixels (disjoint hit queues, disjoint pathStates
        // slots, disjoint output pixels) and append to outRayName atomically,
        // so dispatching both inside one RenderGraphStage overlaps them on
        // the GPU without an artificial full-pipeline barrier per bounce.
        std::vector<RenderGraphStageUse> shadeUses = baseShadeUses;
        shadeUses.push_back({"wfOpaqueHits", Access::BufferIndirectRead});
        shadeUses.push_back({"wfOpaqueHits", Access::BufferShaderRead});
        shadeUses.push_back({"wfComplexHits", Access::BufferIndirectRead});
        shadeUses.push_back({"wfComplexHits", Access::BufferShaderRead});
        if (bounce > 0u) { shadeUses.push_back({inRayName, Access::BufferShaderRead}); }
        shadeUses.push_back({"wfPathStates", Access::BufferStorageReadWrite});
        shadeUses.push_back({"wfInteriorStacks", Access::BufferStorageReadWrite});
        if (emitsNextRay) { shadeUses.push_back({outRayName, Access::BufferStorageReadWrite}); }
        stages.push_back({"Wavefront shade", addUses(std::move(shadeUses)),
            [this, &opaqueProgram, &complexProgram, &b = wfShadeBindings[parity], &push,
             opaqueHits = wf.opaqueHits.get(), complexHits = wf.complexHits.get(), profiler](CommandBuffer& commands) -> Result<> {
                if (auto r = dispatchResources(opaqueProgram, encoderFor(opaqueProgram), {
                    .commandBuffer = &commands, .bindings = b,
                    .pushData = &push, .pushDataSize = sizeof(push),
                    .indirectArguments = opaqueHits, .indirectOffset = 0, .profiler = profiler,
                }); !r) { return r; }
                return dispatchResources(complexProgram, encoderFor(complexProgram), {
                    .commandBuffer = &commands, .bindings = b,
                    .pushData = &push, .pushDataSize = sizeof(push),
                    .indirectArguments = complexHits, .indirectOffset = 0, .profiler = profiler,
                });
            }});
    }
    return {};
}

Result<ScenePathTracePass::RayMaterialBufferSet*> ScenePathTracePass::acquireRayMaterialBuffers(
    CommandBuffer& commands, uint32_t width, uint32_t height, uint32_t capacity,
    const MaterialBindingGeneration& binding)
{
    const auto generation = binding.generation();
    if (!generation) { return makeError(Error::InvalidArgument); }
    const uint64_t pixels = uint64_t(width) * uint64_t(height);
    if (pixels == 0u || pixels > 65535ull * 64ull || capacity > 65535u * 64u) {
        return makeError(Error::InvalidArgument);
    }

    const auto instances = generation->instances();
    const auto values = binding.values();
    std::vector<MaterialProgramKey> programKeys;
    programKeys.reserve(instances.size());
    for (size_t i = 0; i < instances.size(); ++i) {
        MaterialProgramKey key = instances[i].program->key;
        if (values && i < values->instances().size()) {
            const uint32_t valueProgramId = values->instances()[i].programId;
            if (valueProgramId != 0u && valueProgramId <= values->manifests().size()) {
                const auto& manifest = values->manifests()[valueProgramId - 1];
                key.irHash = manifest.irHash;
                key.specializationSignature = manifest.programKey;
            }
        }
        key.targetCapabilities = static_cast<uint64_t>(MaterialEvaluationTarget::RayHitWithFiber);
        programKeys.push_back(key);
    }
    const RayMaterialProgramTable table = buildRayMaterialProgramTable(programKeys);
    if (table.programs.empty() || table.programs.size() > 4096u || table.materialPrograms.empty()) {
        return makeError(Error::InvalidArgument);
    }

    const uint64_t hitsBytes = pixels * kOpenPBRRayMaterialHitStride;
    const uint64_t rawHitsBytes = pixels * kOpenPBRRayMaterialRawHitStride;
    const uint64_t raysBytes = pixels * kOpenPBRRayMaterialRayStride;
    const uint64_t pathStatesBytes = pixels * kOpenPBRRayMaterialPathStateStride;
    const uint64_t interiorStacksBytes = pixels * kOpenPBRRayMaterialInteriorStackStride;
    const uint64_t sampleAccumBytes = pixels * kOpenPBRRayMaterialSampleAccumStride;
    const uint64_t binsBytes = std::max<uint64_t>(uint64_t(table.programs.size()) * sizeof(RayMaterialBin), 16ull);
    const uint64_t indicesBytes = std::max<uint64_t>(uint64_t(capacity) * sizeof(uint32_t), 16ull);
    const uint64_t cursorsBytes = std::max<uint64_t>(uint64_t(table.programs.size()) * sizeof(uint32_t), 16ull);
    const uint64_t statusBytes = 16ull;
    const uint64_t paramsBytes = kOpenPBRRayMaterialParamsBytes;
    const uint64_t materialProgramBytes = std::max<uint64_t>(
        uint64_t(table.materialPrograms.size()) * sizeof(uint32_t), 16ull);

    auto freeSlot = std::find_if(rayMaterialBufferPool_.begin(), rayMaterialBufferPool_.end(),
        [](const RayMaterialBufferSet& set) { return set.freeForReuse(); });
    const bool needsAlloc = freeSlot == rayMaterialBufferPool_.end() ||
        freeSlot->hits->desc().size < hitsBytes ||
        freeSlot->rawHits->desc().size < rawHitsBytes ||
        freeSlot->rays->desc().size < raysBytes ||
        freeSlot->pathStates->desc().size < pathStatesBytes ||
        freeSlot->interiorStacks->desc().size < interiorStacksBytes ||
        freeSlot->sampleAccum->desc().size < sampleAccumBytes ||
        freeSlot->bins->desc().size < binsBytes ||
        freeSlot->indices->desc().size < indicesBytes ||
        freeSlot->cursors->desc().size < cursorsBytes ||
        freeSlot->status->desc().size < statusBytes ||
        freeSlot->params->desc().size < paramsBytes ||
        freeSlot->materialPrograms->desc().size < materialProgramBytes;

    if (needsAlloc) {
        auto makeBuf = [&](uint64_t size, MemoryLocation location) -> Result<std::shared_ptr<Buffer>> {
            std::unique_ptr<Buffer> buf;
            auto res = device_->createBuffer(BufferDesc{
                .size = size,
                .usage = BufferUsageBits::Storage,
                .memoryLocation = location,
            }).transform([&](auto allocated) { buf = std::move(allocated); });
            if (!res || !buf) { return makeError(res ? Error::Failure : res.error()); }
            return std::shared_ptr<Buffer>(std::move(buf));
        };
        RayMaterialBufferSet set;
        if (auto r = makeBuf(hitsBytes, MemoryLocation::Device)) { set.hits = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeBuf(rawHitsBytes, MemoryLocation::Device)) { set.rawHits = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeBuf(raysBytes, MemoryLocation::Device)) { set.rays = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeBuf(pathStatesBytes, MemoryLocation::Device)) { set.pathStates = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeBuf(interiorStacksBytes, MemoryLocation::Device)) { set.interiorStacks = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeBuf(sampleAccumBytes, MemoryLocation::Device)) { set.sampleAccum = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeBuf(binsBytes, MemoryLocation::Device)) { set.bins = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeBuf(indicesBytes, MemoryLocation::Device)) { set.indices = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeBuf(cursorsBytes, MemoryLocation::Device)) { set.cursors = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeBuf(statusBytes, MemoryLocation::Device)) { set.status = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeBuf(paramsBytes, MemoryLocation::HostUpload)) { set.params = std::move(*r); } else { return makeError(r.error()); }
        if (auto r = makeBuf(materialProgramBytes, MemoryLocation::HostUpload)) { set.materialPrograms = std::move(*r); } else { return makeError(r.error()); }
        if (freeSlot == rayMaterialBufferPool_.end()) {
            rayMaterialBufferPool_.push_back(std::move(set));
            freeSlot = std::prev(rayMaterialBufferPool_.end());
        } else {
            *freeSlot = std::move(set);
        }
    }

    const uint64_t genSerial = generation->serial();
    if (needsAlloc || freeSlot->programTableGeneration != genSerial) {
        void* mapped = freeSlot->materialPrograms->map();
        if (!mapped) { return makeError(Error::Failure); }
        const size_t copyBytes = table.materialPrograms.size() * sizeof(uint32_t);
        std::memcpy(mapped, table.materialPrograms.data(), copyBytes);
        freeSlot->materialPrograms->flush();
        freeSlot->materialPrograms->unmap();
        freeSlot->programTableGeneration = genSerial;
    }

    freeSlot->materialCount = static_cast<uint32_t>(table.materialPrograms.size());
    freeSlot->programCount = static_cast<uint32_t>(table.programs.size());
    freeSlot->capacity = capacity;

    const std::array<uint32_t, 8> dispatchParams{
        static_cast<uint32_t>(pixels),
        freeSlot->programCount,
        capacity,
        freeSlot->materialCount,
        static_cast<uint32_t>(genSerial),
        static_cast<uint32_t>(genSerial >> 32u),
        0u,
        0u,
    };
    {
        void* mapped = freeSlot->params->map();
        if (!mapped) { return makeError(Error::Failure); }
        std::memcpy(mapped, dispatchParams.data(), sizeof(dispatchParams));
        freeSlot->params->flush();
        freeSlot->params->unmap();
    }

    for (auto* ptr : {&freeSlot->hits, &freeSlot->rawHits, &freeSlot->rays, &freeSlot->pathStates,
                      &freeSlot->interiorStacks, &freeSlot->sampleAccum, &freeSlot->bins,
                      &freeSlot->indices, &freeSlot->cursors, &freeSlot->status,
                      &freeSlot->params, &freeSlot->materialPrograms}) {
        if (auto r = commands.retainResource(*ptr); !r) { return makeError(r.error()); }
    }
    return &(*freeSlot);
}

void ScenePathTracePass::appendRayMaterialBindings(std::vector<ComputeDispatchBinding>& dst,
    const RayMaterialBufferSet& rm, Buffer* frameStatusBuffer)
{
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialHits),
        .buffer = rm.hits.get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialRawHits),
        .buffer = rm.rawHits.get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialRays),
        .buffer = rm.rays.get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialPathStates),
        .buffer = rm.pathStates.get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialInteriorStacks),
        .buffer = rm.interiorStacks.get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialSampleAccum),
        .buffer = rm.sampleAccum.get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialBins),
        .buffer = rm.bins.get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialIndices),
        .buffer = rm.indices.get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialStatus),
        .buffer = rm.status.get()});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialFrameStatus),
        .buffer = frameStatusBuffer});
    dst.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneRayMaterialResourceParameters, rayMaterialParams),
        .buffer = rm.params.get()});
}

Result<> ScenePathTracePass::appendRayMaterialStages(
    RenderGraphExecutionContext& context,
    const ScenePathTracePush& push,
    const std::vector<ComputeDispatchBinding>& baseBindings,
    const RayMaterialBufferSet& rm,
    Buffer* frameStatusBuffer,
    uint32_t hitCount,
    uint64_t generation,
    StageResources& resources,
    std::vector<RenderGraphStage>& stages,
    std::vector<std::vector<RenderGraphStageUse>>& stageUsesStorage,
    std::vector<ComputeDispatchBinding>& rmBindings,
    CPUProfileRecorder* profiler)
{
    using Access = RenderGraphResourceAccess;
    const uint32_t samples = std::clamp(push.samples, 1u, 16u);
    const uint32_t maxDepth = std::clamp(push.maxDepth, 1u, 32u);
    const uint32_t width = context.width();
    const uint32_t height = context.height();
    const uint32_t pixelGroupsX = (width + 7u) / 8u;
    const uint32_t pixelGroupsY = (height + 7u) / 8u;
    const uint32_t traceGroups = std::max(1u, (hitCount + kOpenPBRRayMaterialGroupSize - 1u) / kOpenPBRRayMaterialGroupSize);
    const uint32_t shadeGroups = std::max(1u, (rm.capacity + kOpenPBRRayMaterialGroupSize - 1u) / kOpenPBRRayMaterialGroupSize);

    if (auto r = importBuffer(resources, "rmHits", rm.hits.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "rmRawHits", rm.rawHits.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "rmRays", rm.rays.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "rmPathStates", rm.pathStates.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "rmInteriorStacks", rm.interiorStacks.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "rmSampleAccum", rm.sampleAccum.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "rmBins", rm.bins.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "rmIndices", rm.indices.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "rmCursors", rm.cursors.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "rmStatus", rm.status.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "rmParams", rm.params.get()); !r) { return r; }
    if (auto r = importBuffer(resources, "rmMaterialPrograms", rm.materialPrograms.get()); !r) { return r; }

    rmBindings = baseBindings;
    appendRayMaterialBindings(rmBindings, rm, frameStatusBuffer);

    stageUsesStorage.reserve(stageUsesStorage.size() + size_t(samples) * (1u + size_t(maxDepth - 1u) * 3u) + 1u);
    const auto addUses = [&](std::vector<RenderGraphStageUse> uses) -> std::span<const RenderGraphStageUse> {
        stageUsesStorage.push_back(std::move(uses));
        return stageUsesStorage.back();
    };

    ComputeKernel& primaryProgram = rayMaterialPrograms_[static_cast<size_t>(OpenPBRRayMaterialStage::Primary)];
    ComputeKernel& traceProgram = rayMaterialPrograms_[static_cast<size_t>(OpenPBRRayMaterialStage::Trace)];
    ComputeKernel& shadeProgram = rayMaterialPrograms_[static_cast<size_t>(OpenPBRRayMaterialStage::Shade)];
    ComputeKernel& resolveProgram = rayMaterialPrograms_[static_cast<size_t>(OpenPBRRayMaterialStage::Resolve)];

    const uint32_t upperSettings = push.deferredSettings & 0xffff0000u;
    for (uint32_t sample = 0u; sample < samples; ++sample) {
        ScenePathTracePush primaryPush = push;
        primaryPush.deferredSettings = upperSettings | ((sample & 0xffu) << 8u);
        stages.push_back({"RayMaterial primary",
            addUses({
                {"rmParams", Access::BufferShaderRead},
                {"rmPathStates", Access::BufferStorageReadWrite},
                {"rmRays", Access::BufferStorageWrite},
                {"rmInteriorStacks", Access::BufferStorageReadWrite},
                {"rmSampleAccum", Access::BufferStorageReadWrite},
                {"output.rayMaterialQueueStatus", sample == 0u ? Access::BufferStorageReadWrite : Access::BufferShaderRead},
            }),
            [this, &primaryProgram, &rmBindings, primaryPush, pixelGroupsX, pixelGroupsY, profiler](CommandBuffer& commands) {
                return dispatchResources(primaryProgram, encoderFor(primaryProgram), {
                    .commandBuffer = &commands,
                    .bindings = rmBindings,
                    .pushData = &primaryPush,
                    .pushDataSize = sizeof(primaryPush),
                    .groupCountX = pixelGroupsX,
                    .groupCountY = pixelGroupsY,
                    .groupCountZ = 1,
                    .profiler = profiler,
                });
            }});

        for (uint32_t bounce = 1u; bounce < maxDepth; ++bounce) {
            ScenePathTracePush bouncePush = push;
            bouncePush.deferredSettings = upperSettings | (bounce & 0xffu) | ((sample & 0xffu) << 8u);

            stages.push_back({"RayMaterial trace",
                addUses({
                    {"rmParams", Access::BufferShaderRead},
                    {"output.rayMaterialQueueStatus", Access::BufferShaderRead},
                    {"rmRays", Access::BufferStorageReadWrite},
                    {"rmPathStates", Access::BufferStorageReadWrite},
                    {"rmInteriorStacks", Access::BufferShaderRead},
                    {"rmHits", Access::BufferStorageWrite},
                    {"rmRawHits", Access::BufferStorageWrite},
                }),
                [this, &traceProgram, &rmBindings, bouncePush, traceGroups, profiler](CommandBuffer& commands) {
                    return dispatchResources(traceProgram, encoderFor(traceProgram), {
                        .commandBuffer = &commands,
                        .bindings = rmBindings,
                        .pushData = &bouncePush,
                        .pushDataSize = sizeof(bouncePush),
                        .groupCountX = traceGroups,
                        .groupCountY = 1,
                        .groupCountZ = 1,
                        .profiler = profiler,
                    });
                }});

            stages.push_back({"RayMaterial classify",
                addUses({
                    {"rmHits", Access::BufferShaderRead},
                    {"rmMaterialPrograms", Access::BufferShaderRead},
                    {"rmBins", Access::BufferStorageReadWrite},
                    {"rmIndices", Access::BufferStorageReadWrite},
                    {"rmCursors", Access::BufferStorageReadWrite},
                    {"rmStatus", Access::BufferStorageReadWrite},
                }),
                [this, &rm, hitCount, generation](CommandBuffer& commands) -> Result<> {
                    auto registry = ResourceRegistry::forDevice(*device_);
                    if (!registry) { return makeError(registry.error()); }
                    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commands));
                    return rayMaterialQueue_.classify(commands, writer,
                        *rm.hits, *rm.materialPrograms, *rm.bins, *rm.indices, *rm.cursors, *rm.status,
                        hitCount, rm.materialCount, rm.programCount, rm.capacity, generation);
                }});

            stages.push_back({"RayMaterial shade",
                addUses({
                    {"rmParams", Access::BufferShaderRead},
                    {"rmStatus", Access::BufferShaderRead},
                    {"rmBins", Access::BufferShaderRead},
                    {"rmIndices", Access::BufferShaderRead},
                    {"rmRawHits", Access::BufferShaderRead},
                    {"rmRays", Access::BufferStorageReadWrite},
                    {"rmPathStates", Access::BufferStorageReadWrite},
                    {"rmInteriorStacks", Access::BufferStorageReadWrite},
                    {"output.rayMaterialQueueStatus", Access::BufferStorageReadWrite},
                }),
                [this, &shadeProgram, &rmBindings, bouncePush, shadeGroups, profiler](CommandBuffer& commands) {
                    return dispatchResources(shadeProgram, encoderFor(shadeProgram), {
                        .commandBuffer = &commands,
                        .bindings = rmBindings,
                        .pushData = &bouncePush,
                        .pushDataSize = sizeof(bouncePush),
                        .groupCountX = shadeGroups,
                        .groupCountY = 1,
                        .groupCountZ = 1,
                        .profiler = profiler,
                    });
                }});
        }
    }

    ScenePathTracePush resolvePush = push;
    resolvePush.deferredSettings = upperSettings;
    std::vector<RenderGraphStageUse> resolveUses{
        {"rmParams", Access::BufferShaderRead},
        {"rmPathStates", Access::BufferShaderRead},
        {"rmSampleAccum", Access::BufferShaderRead},
        {"output.rayMaterialQueueStatus", Access::BufferShaderRead},
        {"output.color", Access::TextureStorageReadWrite},
    };
    if (push.enableAccumulation != 0u) {
        resolveUses.push_back({"historyCurrent", Access::TextureStorageReadWrite});
        resolveUses.push_back({"historyPrevious", Access::TextureStorageRead});
    }
    stages.push_back({"RayMaterial resolve", addUses(std::move(resolveUses)),
        [this, &resolveProgram, &rmBindings, resolvePush, pixelGroupsX, pixelGroupsY, profiler](CommandBuffer& commands) {
            return dispatchResources(resolveProgram, encoderFor(resolveProgram), {
                .commandBuffer = &commands,
                .bindings = rmBindings,
                .pushData = &resolvePush,
                .pushDataSize = sizeof(resolvePush),
                .groupCountX = pixelGroupsX,
                .groupCountY = pixelGroupsY,
                .groupCountZ = 1,
                .profiler = profiler,
            });
        }});
    return {};
}

void ScenePathTracePass::clearPrograms()
{
    materialExecutables_.clear();
    materialProgramBins_.clear();
    materialInstanceProgramBins_.clear();
    materialClosureClassification_ = {};
    materialProgramBinGeneration_ = 0;
    errorProgram_.clear();
    errorEncoder_.clear();
    for (ComputeKernel& program : classifiedPrograms_) { program.clear(); }
    for (ComputeKernel& program : fastPathClassifiedPrograms_) { program.clear(); }
    for (ComputeKernel& program : fastPathTriPrograms_) { program.clear(); }
    for (ComputeKernel& program : fastPathVoxelPrograms_) { program.clear(); }
    terrainFastPathProgram_.clear();
    skyFlatProgram_.clear();
    aerialCompositeProgram_.clear();
    aerialCompositeFastProgram_.clear();
    deferredDebugProgram_.clear();
    oitShadeProgram_.clear();
    toonOverlayShadeProgram_.clear();
    compiledBaseBindings_.clear();
    lastDeferredFastPathMode_ = 0u;
    loggedDeferredFastPathDiagnostic_ = false;
    lastDeferredDgcActive_ = false;
    closurePrograms_.clear();
    closureProgramCache_.clear();
    compiledClosureValueKey_ = 0;
    for (ComputeKernel& program : programs_) {
        program.clear();
    }
    primaryGuidesProgram_.clear();
    wavefrontPrimaryProgram_.clear();
    wavefrontIntersectProgram_.clear();
    for (ComputeKernel& program : wavefrontShadeOpaquePrograms_) { program.clear(); }
    for (ComputeKernel& program : wavefrontShadeComplexPrograms_) { program.clear(); }
    for (ComputeKernel& program : rayMaterialPrograms_) { program.clear(); }
    rayMaterialQueue_.clear();
    pendingRayMaterialStatus_ = {};
    rayProgram_.clear();
    rayEncoder_.clear();
    sharcClearProgram_.clear();
    sharcResolveProgram_.clear();
    materialBinning_.clear();
}

Result<> ScenePathTracePass::ensureDeferredDebugProgram(std::string& log)
{
    if (deferredDebugProgram_.valid()) { return {}; }
    if (device_ == nullptr) { return makeError(Error::InvalidArgument); }
    const auto& values = sceneResources_.materialBinding()->values();
    const bool customMaterials = values->programCount() != 0;
    ShaderRequest request{
        .module = "Features/VisibilityBuffer/VisibilityBufferDebug",
        .entry = "visibilityBufferDebugMain",
        .capabilities = {"spvGroupNonUniformBallot"},
    };
    const auto flag = [](bool value) { return value ? "1" : "0"; };
    request.defines = {
        {"METALLIC_CUSTOM_MATERIALS", flag(customMaterials)},
        {"METALLIC_HAS_RTXCR", "0"},
        {"METALLIC_DEFERRED_LIGHT_GRID", "1"},
        {"METALLIC_REALTIME_DEFERRED", "1"},
    };
    if (compiledTerrainVirtualTexture_ && !compiledStochasticFiltering_) {
        request.defines.emplace_back("METALLIC_TERRAIN_VT", "1");
    }
    if (compiledStochasticFiltering_) {
        request.defines.emplace_back("METALLIC_DEFERRED_STOCHASTIC_FILTERING", "1");
    }
    if (compiledExportLumenReceivers_) {
        request.defines.emplace_back("METALLIC_DEFERRED_LUMEN_RECEIVERS", "1");
        if (!compiledExportLumenPosition_) { request.defines.emplace_back("METALLIC_DEFERRED_LUMEN_POSITION", "0"); }
        if (!compiledExportLumenDiffuse_) { request.defines.emplace_back("METALLIC_DEFERRED_LUMEN_DIFFUSE", "0"); }
    }
    if (compiledExportSubsurfaceBuffers_) { request.defines.emplace_back("METALLIC_DEFERRED_SUBSURFACE_BUFFERS", "1"); }
    if (compiledExportLumenPreviousPosition_) { request.defines.emplace_back("METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION", "1"); }
    if (compiledExportLumenSpecular_) { request.defines.emplace_back("METALLIC_DEFERRED_LUMEN_SPECULAR", "1"); }
    if (compiledExportLumenDiffuseAlbedo_) { request.defines.emplace_back("METALLIC_DEFERRED_LUMEN_AO_ALBEDO", "1"); }
    if (customMaterials) {
        std::filesystem::path directory;
        if (!values->writeInclude(PROJECT_SOURCE_DIR "/.cache/materials", directory, log)) {
            return makeError(Error::Failure);
        }
        request.searchPaths.push_back(directory.string());
    }
    appendMaterialCoverageShaderRequest(request, compiledShaderOptions_);
    const PathTraceShaderPolicy sourcePolicy{
        compiledInlineComputeRoot_, compiledTrustedSceneParameters_, compiledTextureFeedbackWaveRequested_,
        compiledTextureFeedbackWaveHistogramRequested_};
    applyPathTraceShaderPolicy(request, sourcePolicy);
    const ShaderRequestView source(request);
    std::shared_ptr<const MaterialExecutableArtifact> artifact;
    std::string diagnostics;
    auto compiled = compileMaterialExecutable(*device_,
        source.desc(),
        {.pushConstantSize = sizeof(ScenePathTracePush), .bindings = compiledBaseBindings_,
            .debugName = "ScenePathTracePass.DeferredDebug",
            .requiresRayQuery = false,
            .resourceParameterSize = sizeof(SceneRealtimeResourceParameters),
            .rootTransport = sourcePolicy.rootTransport()},
        deferredDebugProgram_, artifact, diagnostics,
        {.definitionHash = findMaterialProgram(MaterialProgramId::OpenPBRComposite)->key.definitionHash});
    if (!diagnostics.empty()) { log += diagnostics + '\n'; }
    if (compiled && artifact) { registerMaterialExecutable(&deferredDebugProgram_, std::move(artifact)); }
    return compiled;
}

Result<> ScenePathTracePass::ensureDeferredOitProgram(std::string& log)
{
    if (oitShadeProgram_.valid()) { return {}; }
    if (device_ == nullptr) { return makeError(Error::InvalidArgument); }
    const auto& values = sceneResources_.materialBinding()->values();
    const bool customMaterials = values->programCount() != 0;
    ShaderRequest request{
        .module = "Features/VisibilityBuffer/VisibilityBufferOitShade",
        .entry = "visibilityBufferOitShadeMain",
        .capabilities = {"spvGroupNonUniformBallot"},
    };
    const auto flag = [](bool value) { return value ? "1" : "0"; };
    request.defines = {
        {"METALLIC_CUSTOM_MATERIALS", flag(customMaterials)},
        {"METALLIC_HAS_RTXCR", "0"},
        {"METALLIC_DEFERRED_LIGHT_GRID", "1"},
        {"METALLIC_REALTIME_DEFERRED", "1"},
        {"METALLIC_OPENPBR_CUSTOM_LAYERS", "1"},
        {"METALLIC_DEFERRED_FP16", "0"},
    };
    if (!compiledPhysicalAtmosphere_) {
        request.defines.emplace_back("METALLIC_PHYSICAL_ATMOSPHERE", "0");
    }
    if (compiledStochasticFiltering_) {
        request.defines.emplace_back("METALLIC_DEFERRED_STOCHASTIC_FILTERING", "1");
    }
    if (customMaterials) {
        std::filesystem::path directory;
        if (!values->writeInclude(PROJECT_SOURCE_DIR "/.cache/materials", directory, log)) {
            return makeError(Error::Failure);
        }
        request.searchPaths.push_back(directory.string());
    }
    appendMaterialCoverageShaderRequest(request, compiledShaderOptions_);
    const PathTraceShaderPolicy sourcePolicy{
        compiledInlineComputeRoot_, compiledTrustedSceneParameters_, compiledTextureFeedbackWaveRequested_,
        compiledTextureFeedbackWaveHistogramRequested_};
    applyPathTraceShaderPolicy(request, sourcePolicy);
    const ShaderRequestView source(request);
    std::shared_ptr<const MaterialExecutableArtifact> artifact;
    std::string diagnostics;
    auto compiled = compileMaterialExecutable(*device_,
        source.desc(),
        {.pushConstantSize = sizeof(ScenePathTracePush), .bindings = compiledBaseBindings_,
            .debugName = "ScenePathTracePass.DeferredOitShade",
            .requiresRayQuery = false,
            .resourceParameterSize = sizeof(SceneRealtimeResourceParameters),
            .rootTransport = sourcePolicy.rootTransport()},
        oitShadeProgram_, artifact, diagnostics,
        {.definitionHash = findMaterialProgram(MaterialProgramId::OpenPBRComposite)->key.definitionHash});
    if (!diagnostics.empty()) { log += diagnostics + '\n'; }
    if (compiled && artifact) { registerMaterialExecutable(&oitShadeProgram_, std::move(artifact)); }
    return compiled;
}

Result<> ScenePathTracePass::ensureDeferredToonOverlayProgram(std::string& log)
{
    if (toonOverlayShadeProgram_.valid()) { return {}; }
    if (device_ == nullptr) { return makeError(Error::InvalidArgument); }
    const auto& values = sceneResources_.materialBinding()->values();
    const bool customMaterials = values->programCount() != 0;
    ShaderRequest request{
        .module = "Features/VisibilityBuffer/VisibilityBufferToonOverlayShade",
        .entry = "visibilityBufferToonOverlayShadeMain",
        .capabilities = {"spvGroupNonUniformBallot"},
    };
    const auto flag = [](bool value) { return value ? "1" : "0"; };
    request.defines = {
        {"METALLIC_CUSTOM_MATERIALS", flag(customMaterials)},
        {"METALLIC_HAS_RTXCR", "0"},
        {"METALLIC_DEFERRED_LIGHT_GRID", "1"},
        {"METALLIC_REALTIME_DEFERRED", "1"},
        {"METALLIC_OPENPBR_CUSTOM_LAYERS", "1"},
        {"METALLIC_DEFERRED_FP16", "0"},
    };
    if (!compiledPhysicalAtmosphere_) {
        request.defines.emplace_back("METALLIC_PHYSICAL_ATMOSPHERE", "0");
    }
    if (compiledStochasticFiltering_) {
        request.defines.emplace_back("METALLIC_DEFERRED_STOCHASTIC_FILTERING", "1");
    }
    if (customMaterials) {
        std::filesystem::path directory;
        if (!values->writeInclude(PROJECT_SOURCE_DIR "/.cache/materials", directory, log)) {
            return makeError(Error::Failure);
        }
        request.searchPaths.push_back(directory.string());
    }
    appendMaterialCoverageShaderRequest(request, compiledShaderOptions_);
    const PathTraceShaderPolicy sourcePolicy{
        compiledInlineComputeRoot_, compiledTrustedSceneParameters_, compiledTextureFeedbackWaveRequested_,
        compiledTextureFeedbackWaveHistogramRequested_};
    applyPathTraceShaderPolicy(request, sourcePolicy);
    const ShaderRequestView source(request);
    std::shared_ptr<const MaterialExecutableArtifact> artifact;
    std::string diagnostics;
    auto compiled = compileMaterialExecutable(*device_,
        source.desc(),
        {.pushConstantSize = sizeof(ScenePathTracePush), .bindings = compiledBaseBindings_,
            .debugName = "ScenePathTracePass.DeferredToonOverlayShade",
            .requiresRayQuery = false,
            .resourceParameterSize = sizeof(SceneRealtimeResourceParameters),
            .rootTransport = sourcePolicy.rootTransport()},
        toonOverlayShadeProgram_, artifact, diagnostics,
        {.definitionHash = findMaterialProgram(MaterialProgramId::OpenPBRComposite)->key.definitionHash});
    if (!diagnostics.empty()) { log += diagnostics + '\n'; }
    if (compiled && artifact) { registerMaterialExecutable(&toonOverlayShadeProgram_, std::move(artifact)); }
    return compiled;
}

std::unique_ptr<RenderGraphPass> createScenePathTracePass()
{
    return std::make_unique<ScenePathTracePass>();
}

std::unique_ptr<RenderGraphPass> createSceneRealtimeLightingPass()
{
    return std::make_unique<ScenePathTracePass>(true);
}

std::unique_ptr<RenderGraphPass> createVisibilityBufferDeferredPass()
{
    // Share material resources with the reference renderer; resolve raster
    // surfaces with direct lights, filtered IBL and optional graph shadow inputs.
    return std::make_unique<ScenePathTracePass>(true, true);
}

} // namespace metallic::render::builtin_pass
