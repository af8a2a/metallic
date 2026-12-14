#include "Runtime/Render/Core/NativeShaderWarmupRequests.h"
#include "Runtime/Render/Core/BuiltinShaderRequests.h"
#include "Runtime/Render/Core/PathTraceShaderPolicy.h"
#include "Runtime/Render/HZBSPD.h"

#include <gtest/gtest.h>

namespace metallic::render {
namespace {

bool containsPolicy(const std::vector<NativeComputeWarmupVariant>& variants,
    std::span<const ShaderSpecializationConstant> constants)
{
    return std::any_of(variants.begin(), variants.end(), [&](const auto& variant) {
        return variant.userPushDataSize == sizeof(GPUBufferSpan) && !variant.indirectBindable &&
            std::ranges::equal(variant.specializationConstants, constants);
    });
}

bool graphicsEntry(const ShaderRequest& request)
{
    // Explicitly account for source-only entries; do not make new unowned
    // compute requests silently pass catalog coverage by naming convention.
    const std::vector<std::pair<std::string_view, std::string_view>> entries{
        {"Features/PostProcess/EditorDisplay", "editorDisplayVertex"},
        {"Features/PostProcess/EditorDisplay", "editorDisplayFragment"},
        {"Features/PostProcess/EditorOutput", "editorOutputVertex"},
        {"Features/PostProcess/EditorOutput", "editorOutputPQFragment"},
        {"Features/PostProcess/StreamlineDLSSSupport", "streamlineDlssDepthVertexMain"},
        {"Features/PostProcess/StreamlineDLSSSupport", "streamlineDlssDepthFragmentMain"},
        {"Features/Samples/BunnyWireframe", "bunnyWireframeVertexMain"},
        {"Features/Samples/BunnyWireframe", "bunnyWireframeFragmentMain"},
        {"Features/Samples/ImageSample", "imageSampleVertexMain"},
        {"Features/Samples/ImageSample", "imageSampleFragmentMain"},
        {"Features/Samples/MaterialShaderObject", "materialShaderObjectVertexMain"},
        {"Features/Samples/MaterialShaderObject", "materialShaderObjectFragmentMain"},
        {"Features/Samples/MaterialShaderObject", "materialShaderObjectAlternateFragmentMain"},
        {"Features/VisibilityBuffer/VisibilityBufferComposite", "visibilityBufferCompositeVertexMain"},
        {"Features/VisibilityBuffer/VisibilityBufferComposite", "visibilityBufferCompositeFragmentMain"},
        {"Features/VisibilityBuffer/VisibilityHybridRaster", "hybridResolveVertexMain"},
        {"Features/VisibilityBuffer/VisibilityHybridRaster", "hybridResolveFragmentMain"},
        {"Features/Samples/Triangle", "triangleVertexMain"},
        {"Features/Samples/Triangle", "triangleFragmentMain"},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "gpuDrivenStreamAssetCompositeVertexMain"},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "gpuDrivenStreamAssetCompositeFragmentMain"},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "gpuDrivenStreamAssetFragmentMain"},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "gpuDrivenStreamAssetMeshMain"},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "streamTessellationMesh"},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "streamTessellationFragment"},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "streamTessellationTask"},
        {"Features/VirtualShadowMaps/VirtualShadowMaps", "vsmRasterMeshMain"},
        {"Features/VirtualShadowMaps/VirtualShadowMaps", "vsmDepthFragmentMain"},
        {"Features/VirtualShadowMaps/VirtualShadowMaps", "vsmClearMeshMain"},
        {"Features/VirtualShadowMaps/VirtualShadowMaps", "vsmClearFragmentMain"},
        {"Features/VirtualShadowMaps/VirtualShadowMaps", "vsmRasterWindowMeshMain"},
        {"Features/VirtualShadowMaps/VirtualShadowMaps", "vsmRasterPackedMeshMain"},
        {"Features/VirtualShadowMaps/VSMRaster", "vsmRasterMeshMain"},
        {"Features/VirtualShadowMaps/VSMDepthFragment", "vsmDepthFragmentMain"},
        {"Features/VirtualShadowMaps/VSMRaster", "vsmClearMeshMain"},
        {"Features/VirtualShadowMaps/VSMRaster", "vsmClearFragmentMain"},
        {"Features/VirtualShadowMaps/VSMRaster", "vsmRasterWindowMeshMain"},
        {"Features/VirtualShadowMaps/VSMRaster", "vsmRasterPackedMeshMain"},
    };
    return std::find(entries.begin(), entries.end(),
        std::pair<std::string_view, std::string_view>{request.module, request.entry}) != entries.end();
}

TEST(NativeShaderWarmupRequests, EveryBuiltinComputeHasAnOwnedABIWithoutChangingSourceCatalog)
{
    for (const auto include : {"", "test-rtxcr-include"}) {
        const auto requests = builtinShaderWarmupRequests(include);
        const auto original = requests;
        size_t computeCount = 0, graphicsCount = 0;
        for (const auto& request : requests) {
            SCOPED_TRACE(request.module + "." + request.entry);
            const auto variants = nativeComputeWarmupVariants(request);
            if (graphicsEntry(request)) {
                EXPECT_TRUE(variants.empty());
                ++graphicsCount;
            } else {
                ASSERT_FALSE(variants.empty());
                ++computeCount;
                for (const auto& variant : variants) {
                    EXPECT_GT(variant.userPushDataSize, 0u);
                    EXPECT_EQ(variant.userPushDataSize % 4, 0u);
                    EXPECT_FALSE(variant.indirectBindable);
                    EXPECT_EQ(std::count(variants.begin(), variants.end(), variant), 1);
                }
            }
        }
        EXPECT_GT(computeCount, 80u);
        EXPECT_GT(graphicsCount, 20u);
        EXPECT_EQ(requests, original);
    }
}

TEST(NativeShaderWarmupRequests, InlineLayoutsMatchRuntimeTypesIncludingSPDPipelineCapacity)
{
    struct Case { const char* module; const char* entry; uint32_t bytes; };
    const Case cases[]{
        {"Features/Debug/LightGridDebug", "lightGridDebugMain", sizeof(LightGridDebugParams)},
        {"Features/Debug/SliderDebug", "sliderDebugOverlayMain", sizeof(SliderDebugParams)},
        {"Features/Environment/EnvironmentLightingPrecompute", "environmentLightingPrecomputeMain", sizeof(EnvironmentLightingPrecomputeParams)},
        {"Features/Environment/CloudShadow", "cloudShadowMain", sizeof(AtmospherePrecomputeParams)},
        {"Features/Environment/CloudLightingLut", "cloudLightingLutMain", sizeof(AtmospherePrecomputeParams)},
        {"Features/Lighting/BuildReGIR", "buildReGIRMain", sizeof(BuildReGIRParams)},
        {"Features/Lighting/ClusterLightGrid", "clusterLightGridMain", sizeof(ClusterLightGridBuildParams)},
        {"Features/Lighting/PrepareLightsPdf", "prepareLightsPdfMain", sizeof(PrepareLightsPdfParams)},
        {"Features/PostProcess/AutoExposure", "autoExposureReduceMain", sizeof(AutoExposureParams)},
        {"Features/PostProcess/FinalBlit", "finalBlitMain", sizeof(FinalBlitParams)},
        {"Features/PostProcess/ColorResize", "colorResizeMain", sizeof(ColorResizeParams)},
        {"Features/ReSTIR/RTXDIComposite", "rtxdiCompositeMain", sizeof(RTXDICompositeParams)},
        {"Features/ReSTIR/RTXDIConfidence", "rtxdiConfidenceMain", sizeof(RTXDIConfidenceParams)},
        {"Features/PathTracing/SceneSharcMaintenance", "sharcResolveMain", sizeof(SharcMaintenanceParams)},
        {"Features/SmokeTests/RenderGraphBuffer", "renderGraphBufferWriteMain", sizeof(builtin_pass::RenderGraphBufferUserPush)},
        {"Features/PostProcess/StreamlineDLSSSupport", "streamlineDlssAlphaMain", sizeof(StreamlineDLSSAlphaUserPush)},
        {"Features/GPUDriven/HZBSPD", "hzbSpdMain", sizeof(builtin_pass::GPUDrivenPreviewUserPush)},
        {"Features/GPUDriven/GPUDrivenStreamAsset", "gpuDrivenStreamAssetInitializePageTableMain", sizeof(MeshletStreamUserPush)},
        {"Features/GPUDriven/GPUDrivenStreamWorkRaster", "streamClusterRasterWorkControlMain", sizeof(MeshletStreamUserPush)},
        {"Features/VisibilityBuffer/VisibilityHybridRaster", "hybridRasterMain", VisibilityHybridRasterizer::pipelineUserPushDataSize()},
        {"Features/VirtualShadowMaps/VirtualShadowMaps", "vsmResetMain", sizeof(ShadowPush)},
        {"Features/VirtualShadowMaps/VSMPageAlloc", "vsmResetMain", sizeof(ShadowPush)},
        {"Features/VirtualShadowMaps/VSMMark", "vsmMarkMain", sizeof(ShadowPush)},
        {"Features/VirtualShadowMaps/VSMBuild", "vsmBuildMain", sizeof(ShadowPush)},
        {"Features/VirtualShadowMaps/VSMProject", "vsmProjectMain", sizeof(ShadowPush)},
        {"Features/Environment/VolumetricCloudComposite", "cloudComposeMain", sizeof(GPUBufferSpan)},
        {"Features/VirtualShadowMaps/VirtualShadowMapTemporal", "vsmTemporalMain", sizeof(VirtualShadowMapTemporalParams)},
    };
    for (const auto& test : cases) {
        SCOPED_TRACE(test.entry);
        const auto variants = nativeComputeWarmupVariants({test.module, test.entry});
        ASSERT_EQ(variants.size(), 1u);
        EXPECT_EQ(variants[0].userPushDataSize, test.bytes);
        EXPECT_TRUE(variants[0].specializationConstants.empty());
    }
    EXPECT_NE(sizeof(HZBSPDUserPush), sizeof(builtin_pass::GPUDrivenPreviewUserPush));
}

TEST(NativeShaderWarmupRequests, AllRuntimeScenePoliciesSurviveSourceDeduplication)
{
    for (const bool rtxcr : {false, true}) {
        SceneShaderOptions options{.hasRTXCR = rtxcr, .rtxcrInclude = rtxcr ? "test-rtxcr-include" : ""};
        const SlangMacroDefine query{"SHARC_QUERY", "1"}, update{"SHARC_UPDATE", "1"}, single{"METALLIC_PT_SINGLE_SAMPLE", "1"};
        const std::vector<std::vector<SlangMacroDefine>> pathPolicies{{}, {query}, {update}};
        const auto check = [&](SceneShaderProgram program, const SceneShaderOptions& policy, std::span<const SlangMacroDefine> defines) {
            const auto request = makeSceneShaderRequest(program, policy, defines);
            SCOPED_TRACE(request.module + "." + request.entry);
            EXPECT_TRUE(containsPolicy(nativeComputeWarmupVariants(request), sceneShaderSpecializationConstants(program, policy, defines)));
        };
        for (const auto program : {SceneShaderProgram::PathTrace, SceneShaderProgram::PathTraceGuides,
                SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides}) {
            for (const auto& defines : pathPolicies) { check(program, options, defines); }
        }
        const SlangMacroDefine querySingle[]{query, single};
        check(SceneShaderProgram::OpenPBRPathTraceGuides, options, {&single, 1});
        check(SceneShaderProgram::OpenPBRPathTraceGuides, options, querySingle);
        for (const bool half : {false, true}) {
            options.deferredFloat16 = half;
            check(SceneShaderProgram::Deferred, options, {});
            for (uint32_t materialClass = 0; materialClass < 5; ++materialClass) {
                const auto value = std::to_string(materialClass);
                const SlangMacroDefine material{"MATERIAL_CLASS", value.c_str()};
                check(SceneShaderProgram::DeferredBinned, options, {&material, 1});
            }
        }
    }
}

TEST(NativeShaderWarmupRequests, CompletePathTracePoliciesOwnRuntimeLayoutsAndSpecializationTuples)
{
    for (const bool rtxcr : {false, true}) {
        const SceneShaderOptions options{.hasRTXCR = rtxcr, .rtxcrInclude = rtxcr ? "rtxcr" : ""};
        const auto catalog = builtinShaderWarmupRequests(options.rtxcrInclude);
        const SlangMacroDefine query{"SHARC_QUERY", "1"}, update{"SHARC_UPDATE", "1"};
        const SlangMacroDefine single{"METALLIC_PT_SINGLE_SAMPLE", "1"};
        for (const auto program : {SceneShaderProgram::PathTrace, SceneShaderProgram::PathTraceGuides,
                SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides}) {
            std::vector<std::vector<SlangMacroDefine>> permutations{{}, {query}, {update}};
            if (program == SceneShaderProgram::OpenPBRPathTraceGuides) {
                permutations.push_back({single});
                permutations.push_back({query, single});
            }
            for (const auto& defines : permutations) {
                for (const bool inlineRoot : {false, true}) {
                    const PathTraceShaderPolicy policy{.inlineComputeRoot = inlineRoot, .trustedSceneParameters = inlineRoot};
                    const auto request = makePathTraceShaderRequest(program, options, defines, policy);
                    SCOPED_TRACE(request.module + "." + request.entry);
                    const auto variants = nativeComputeWarmupVariants(request);
                    ASSERT_FALSE(variants.empty());
                    const auto constants = sceneShaderSpecializationConstants(program, options, defines);
                    EXPECT_TRUE(std::any_of(variants.begin(), variants.end(), [&](const auto& variant) {
                        return variant.userPushDataSize == (inlineRoot ? 24u : 12u) && !variant.indirectBindable &&
                            std::ranges::equal(variant.specializationConstants, constants);
                    }));
                    for (const auto& variant : variants) {
                        EXPECT_EQ(variant.userPushDataSize, inlineRoot ? 24u : 12u);
                        EXPECT_EQ(std::count(variants.begin(), variants.end(), variant), 1);
                    }
                    // Warmup catalog covers the active trusted inline transport;
                    // legacy DescriptorBuffer opt-out remains supported on demand.
                    if (inlineRoot && (program != SceneShaderProgram::PathTraceGuides || defines.empty())) {
                        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), request), 1);
                    } else if (!inlineRoot) {
                        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), request), 0);
                    }
                }
            }
        }
    }
}

TEST(NativeShaderWarmupRequests, DeferredRootsPreserveRuntimeLayoutsAndSpecializationTuples)
{
    const auto catalog = builtinShaderWarmupRequests("");
    for (const bool customMaterials : {false, true}) {
        SceneShaderOptions options{.customMaterials = customMaterials,
            .materialInclude = customMaterials ? "generated/material-content-key" : ""};
        for (const bool half : {false, true}) {
            options.deferredFloat16 = half;
            const auto check = [&](SceneShaderProgram program, std::span<const SlangMacroDefine> defines) {
                const auto descriptorRequest = makeSceneShaderRequest(program, options, defines);
                const auto constants = sceneShaderSpecializationConstants(program, options, defines);
                for (const bool inlineRoot : {false, true}) {
                    auto request = descriptorRequest;
                    applyPathTraceShaderPolicy(request,
                        {.inlineComputeRoot = inlineRoot, .trustedSceneParameters = inlineRoot});
                    const auto original = request;
                    if (!customMaterials) {
                        // Warm only the active trusted inline default source;
                        // legacy DescriptorBuffer opt-out remains supported on demand.
                        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), request), inlineRoot ? 1 : 0);
                    }
                    const auto variants = nativeComputeWarmupVariants(request);
                    SCOPED_TRACE(request.module + "." + request.entry);
                    ASSERT_FALSE(variants.empty());
                    const uint32_t pushBytes = inlineRoot ? sizeof(ComputeResourceParameters) : sizeof(GPUBufferSpan);
                    EXPECT_TRUE(std::any_of(variants.begin(), variants.end(), [&](const auto& variant) {
                        return variant.userPushDataSize == pushBytes && !variant.indirectBindable &&
                            std::ranges::equal(variant.specializationConstants, constants);
                    }));
                    for (const auto& variant : variants) {
                        EXPECT_EQ(variant.userPushDataSize, pushBytes);
                        EXPECT_EQ(std::count(variants.begin(), variants.end(), variant), 1);
                    }
                    EXPECT_EQ(request, original);
                    if (!inlineRoot) { EXPECT_EQ(request, descriptorRequest); }
                }
            };
            check(SceneShaderProgram::Deferred, {});
            // Include the background bin and the custom-material source, whose
            // static request must retain the same root ABI as the shared bins.
            for (uint32_t materialClass = 0; materialClass < 5; ++materialClass) {
                const auto value = std::to_string(materialClass);
                std::vector<SlangMacroDefine> defines{{"MATERIAL_CLASS", value.c_str()}};
                if (customMaterials && materialClass == 4) { defines.push_back({"MATERIAL_PROGRAM_ID", "17"}); }
                check(SceneShaderProgram::DeferredBinned, defines);
            }
        }
    }
}

TEST(NativeShaderWarmupRequests, DeferredRejectsWaveFeedbackAndMalformedRootContracts)
{
    for (const auto program : {SceneShaderProgram::Deferred, SceneShaderProgram::DeferredBinned}) {
        auto request = makeSceneShaderRequest(program, {});
        applyPathTraceShaderPolicy(request, {.inlineComputeRoot = true, .trustedSceneParameters = false});
        ASSERT_FALSE(nativeComputeWarmupVariants(request).empty());
        for (const std::string_view macro : {"METALLIC_INLINE_COMPUTE_ROOT", "METALLIC_TRUSTED_SCENE_RESOURCE_BYTES"}) {
            auto missing = request;
            std::erase_if(missing.defines, [&](const auto& define) { return define.first == macro; });
            EXPECT_TRUE(nativeComputeWarmupVariants(missing).empty());
            auto duplicated = request;
            duplicated.defines.emplace_back(macro, macro == "METALLIC_INLINE_COMPUTE_ROOT" ? "1" : "0");
            EXPECT_TRUE(nativeComputeWarmupVariants(duplicated).empty());
        }
        auto trusted = makeSceneShaderRequest(program, {});
        applyPathTraceShaderPolicy(trusted, {.inlineComputeRoot = true, .trustedSceneParameters = true});
        EXPECT_FALSE(nativeComputeWarmupVariants(trusted).empty());
        auto wave = request;
        wave.defines.emplace_back("METALLIC_TEXTURE_FEEDBACK_WAVE", "1");
        EXPECT_TRUE(nativeComputeWarmupVariants(wave).empty());
    }
}

TEST(NativeShaderWarmupRequests, MalformedPathTraceRootContractsAreNotGuessed)
{
    const auto request = makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, {});
    for (const auto& macro : {std::pair<std::string, std::string>{"METALLIC_INLINE_COMPUTE_ROOT", "1"},
            {"METALLIC_TRUSTED_SCENE_RESOURCE_BYTES", "416"}}) {
        auto duplicated = request;
        duplicated.defines.push_back(macro);
        EXPECT_TRUE(nativeComputeWarmupVariants(duplicated).empty());
    }
    auto wrongPacket = request;
    for (auto& [name, value] : wrongPacket.defines) {
        if (name == "METALLIC_TRUSTED_SCENE_RESOURCE_BYTES") { value = "396"; }
    }
    EXPECT_TRUE(nativeComputeWarmupVariants(wrongPacket).empty());
}

TEST(NativeShaderWarmupRequests, FoldedFamiliesHaveOnlyTheirClosedRuntimeTuples)
{
    const bool shared = sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
    const SceneShaderOptions options{.hasRTXCR = true, .rtxcrInclude = "test-rtxcr-include"};
    EXPECT_EQ(nativeComputeWarmupVariants(makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options)).size(), shared ? 4u : 1u);
    const SlangMacroDefine single{"METALLIC_PT_SINGLE_SAMPLE", "1"};
    EXPECT_EQ(nativeComputeWarmupVariants(makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, {&single, 1})).size(), shared ? 2u : 1u);
    // Std3's source contains three theoretical policies, but the current factory
    // keeps Plain OFF in its original static source. Only Plain QUERY and Guide
    // OFF share the specialized source; warming (false,false) there would build
    // an unused PSO and would not warm the actual Plain OFF request.
    const SlangMacroDefine query{"SHARC_QUERY", "1"};
    const auto plainOff = makeSceneShaderRequest(SceneShaderProgram::PathTrace, options);
    const auto plainQuery = makeSceneShaderRequest(SceneShaderProgram::PathTrace, options, {&query, 1});
    const auto guideOff = makeSceneShaderRequest(SceneShaderProgram::PathTraceGuides, options);
    EXPECT_NE(plainOff, plainQuery);
    EXPECT_EQ(plainQuery == guideOff, shared);
    const auto plainVariants = nativeComputeWarmupVariants(plainOff);
    ASSERT_EQ(plainVariants.size(), 1u);
    EXPECT_TRUE(plainVariants[0].specializationConstants.empty());
    const auto sharedVariants = nativeComputeWarmupVariants(guideOff);
    ASSERT_EQ(sharedVariants.size(), shared ? 2u : 1u);
    const auto queryVariants = nativeComputeWarmupVariants(plainQuery);
    EXPECT_TRUE(containsPolicy(queryVariants, sceneShaderSpecializationConstants(SceneShaderProgram::PathTrace, options, {&query, 1})));
    EXPECT_TRUE(containsPolicy(sharedVariants, sceneShaderSpecializationConstants(SceneShaderProgram::PathTraceGuides, options)));
    EXPECT_EQ(containsPolicy(sharedVariants, {}), !shared);
    EXPECT_EQ(nativeComputeWarmupVariants(makeSceneShaderRequest(SceneShaderProgram::Deferred, {})).size(), shared ? 2u : 1u);
    const SlangMacroDefine material{"MATERIAL_CLASS", "4"};
    EXPECT_EQ(nativeComputeWarmupVariants(makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, {}, {&material, 1})).size(), shared ? 8u : 1u);
}

TEST(NativeShaderWarmupRequests, CustomMaterialSourcesUseTheirRuntimeParameterRoot)
{
    const SceneShaderOptions options{.customMaterials = true, .hasRTXCR = true,
        .materialInclude = "generated/material-content-key", .rtxcrInclude = "rtxcr"};
    for (const auto program : {SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::DeferredBinned}) {
        const SlangMacroDefine custom[]{{"MATERIAL_CLASS", "4"}, {"MATERIAL_PROGRAM_ID", "17"}};
        const auto request = makeSceneShaderRequest(program, options, custom);
        const auto variants = nativeComputeWarmupVariants(request);
        ASSERT_EQ(variants.size(), 1u);
        EXPECT_TRUE(containsPolicy(variants, {}));
    }
}

TEST(NativeShaderWarmupRequests, UnknownEntriesAndMalformedSpecializedPoliciesAreNotGuessed)
{
    EXPECT_TRUE(nativeComputeWarmupVariants({"UserShader", "main"}).empty());
    EXPECT_TRUE(nativeComputeWarmupVariants({"Features/PostProcess/FinalBlit", "futureKernel"}).empty());
    const SceneShaderOptions options{.hasRTXCR = true, .rtxcrInclude = "rtxcr"};
    auto request = makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options);
    request.defines.emplace_back("METALLIC_PT_CACHE_QUERY_SPECIALIZATION", "1");
    EXPECT_TRUE(nativeComputeWarmupVariants(request).empty());
}

TEST(NativeShaderWarmupRequests, ExplicitSplitRequestsDoNotExpandOrdinaryCatalog)
{
    const SceneShaderOptions options{.hasRTXCR = true, .rtxcrInclude = "rtxcr"};
    const SlangMacroDefine single{"METALLIC_PT_SINGLE_SAMPLE", "1"};
    const auto catalog = builtinShaderWarmupRequests("rtxcr");
    for (const bool primary : {false, true}) {
        const auto request = makeOpenPBRPrimarySplitShaderRequest(options, {&single, 1}, primary);
        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), request), 0);
        const auto variants = nativeComputeWarmupVariants(request);
        if (primary) {
            ASSERT_EQ(variants.size(), 1u);
            EXPECT_TRUE(variants[0].specializationConstants.empty());
        } else {
            const SlangMacroDefine querySingle[]{{"SHARC_QUERY", "1"}, single};
            const bool shared = sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
            ASSERT_EQ(variants.size(), shared ? 2u : 1u);
            constexpr auto program = SceneShaderProgram::OpenPBRPathTraceGuides;
            EXPECT_TRUE(containsPolicy(variants, sceneShaderSpecializationConstants(program, options, {&single, 1})));
            if (shared) {
                EXPECT_TRUE(containsPolicy(variants, sceneShaderSpecializationConstants(program, options, querySingle)));
            }
        }
    }
}

TEST(NativeShaderWarmupRequests, NativeAcquisitionControlsPreserveTheRuntimeTupleSet)
{
    const SceneShaderOptions options{.hasRTXCR = true, .rtxcrInclude = "rtxcr"};
    auto request = makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options);
    const auto expected = nativeComputeWarmupVariants(request);
    request.optimizationLevel = SlangShaderOptimizationLevel::O2;
    request.descriptorHeapMode = SlangDescriptorHeapMode::Native;
    request.descriptorHeapStrides = {48, 16};
    EXPECT_EQ(nativeComputeWarmupVariants(request), expected);
}

TEST(NativeShaderWarmupRequests, DeferredLumenMacrosPreserveClassSpecializationSpirvSharing)
{
    const bool shared = sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
    const SceneShaderOptions options{.deferredFloat16 = true, .terrainVirtualTexture = true};
    std::array<ShaderRequest, 4> requests;
    std::array<std::vector<ShaderSpecializationConstant>, 4> policies;
    for (uint32_t cls = 1; cls <= 4; ++cls) {
        const std::string classValue = std::to_string(cls);
        const std::array<SlangMacroDefine, 4> defines{{
            {"MATERIAL_CLASS", classValue.c_str()},
            {"METALLIC_DEFERRED_LUMEN_RECEIVERS", "1"},
            {"METALLIC_DEFERRED_LUMEN_SPECULAR", "1"},
            {"METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION", "1"},
        }};
        EXPECT_EQ(deferredSpecializedMaterialClass(SceneShaderProgram::DeferredBinned, options, defines), shared ? cls : 0u);
        requests[cls - 1] = makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, options, defines);
        const auto policy = sceneShaderSpecializationConstants(SceneShaderProgram::DeferredBinned, options, defines);
        ASSERT_EQ(policy.size(), shared ? 3u : 0u);
        policies[cls - 1].assign(policy.begin(), policy.end());
    }
    for (size_t i = 1; i < requests.size(); ++i) {
        EXPECT_EQ(requests[i] == requests[0], shared);
        EXPECT_EQ(policies[i] != policies[0], shared);
    }
    const std::array<SlangMacroDefine, 3> fastDefines{{
        {"MATERIAL_CLASS", "1"},
        {"METALLIC_DEFERRED_FAST_PATH", "1"},
        {"METALLIC_DEFERRED_LUMEN_RECEIVERS", "1"},
    }};
    EXPECT_EQ(deferredSpecializedMaterialClass(SceneShaderProgram::DeferredBinned, options, fastDefines), 0u);
    EXPECT_TRUE(sceneShaderSpecializationConstants(SceneShaderProgram::DeferredBinned, options, fastDefines).empty());
}

TEST(NativeShaderWarmupRequests, RayMaterialQueueIsWarmedAndConsumerStagesOwnRuntimeABIs)
{
    const auto catalog = builtinShaderWarmupRequests("rtxcr");
    for (const char* entry : {"rayMaterialResetMain", "rayMaterialCountMain",
                              "rayMaterialPrefixMain", "rayMaterialScatterMain"}) {
        const ShaderRequest request{.module = "Features/PathTracing/RayMaterialQueue", .entry = entry};
        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), request), 1) << entry;
        const auto variants = nativeComputeWarmupVariants(request);
        ASSERT_EQ(variants.size(), 1u);
        EXPECT_EQ(variants[0].userPushDataSize, sizeof(GPUBufferSpan));
        EXPECT_TRUE(variants[0].specializationConstants.empty());
    }
    const SceneShaderOptions options{.hasRTXCR = true, .rtxcrInclude = "rtxcr"};
    for (const auto stage : {OpenPBRRayMaterialStage::Primary, OpenPBRRayMaterialStage::Trace,
                             OpenPBRRayMaterialStage::Shade, OpenPBRRayMaterialStage::Resolve}) {
        const auto descriptorRequest = makeOpenPBRRayMaterialShaderRequest(options, stage);
        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), descriptorRequest), 0);
        for (const bool inlineRoot : {false, true}) {
            auto request = descriptorRequest;
            applyPathTraceShaderPolicy(request, {.inlineComputeRoot = inlineRoot, .trustedSceneParameters = inlineRoot});
            const auto variants = nativeComputeWarmupVariants(request);
            ASSERT_EQ(variants.size(), 1u);
            EXPECT_EQ(variants[0].userPushDataSize, inlineRoot ? sizeof(ComputeResourceParameters) : sizeof(GPUBufferSpan));
            EXPECT_TRUE(variants[0].specializationConstants.empty());
        }
    }
}

} // namespace
} // namespace metallic::render
