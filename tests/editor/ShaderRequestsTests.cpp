#include "Runtime/Render/Core/BuiltinShaderRequests.h"
#include "Runtime/Render/Core/PathTraceShaderPolicy.h"
#include "Runtime/Render/Core/NamedResourceParameters.h"
#include "Runtime/Render/Core/ShaderResourceABI.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderPass/BuiltinPass/TerrainVirtualTextureJobs.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Tools/MaterialShaderWarmupRequests.h"
#include "Runtime/Render/Material/MaterialValueProgram.h"
#include "Runtime/Scene/scene.h"

#include <gtest/gtest.h>
#include <json.hpp>

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <thread>
#include <unordered_map>

using namespace metallic::render;

namespace {

SceneShaderOptions standardSceneOptions()
{
    const std::string rtxcrInclude = METALLIC_RTXCR_SHADER_INCLUDE_DIR;
    return {.hasRTXCR = !rtxcrInclude.empty(), .rtxcrInclude = rtxcrInclude};
}

bool contains(const std::vector<ShaderRequest>& catalog, const ShaderRequest& request)
{
    return std::find(catalog.begin(), catalog.end(), request) != catalog.end();
}

// The runtime warms trusted inline roots for PT and Deferred. Shader factories
// still expose the descriptor-buffer form for explicit opt-out graphs.
ShaderRequest defaultSceneRoot(ShaderRequest request)
{
    if (isPathTraceShaderRequest(request) || isDeferredShaderRequest(request)) {
        applyPathTraceShaderPolicy(request, {});
    }
    return request;
}

void checkSceneWarmupRoots(const std::vector<ShaderRequest>& catalog, bool hasRTXCR)
{
    size_t pathTrace = 0, deferred = 0;
    for (const auto& request : catalog) {
        if (isPathTraceShaderRequest(request)) { ++pathTrace; }
        else if (isDeferredShaderRequest(request)) { ++deferred; }
        else { continue; }
        const auto policy = parsePathTraceShaderPolicy(request);
        ASSERT_TRUE(policy) << request.entry;
        EXPECT_TRUE(policy->inlineComputeRoot && policy->trustedSceneParameters);
        EXPECT_FALSE(policy->textureFeedbackWave);
    }
    // Count the affected source families independently of VSM and editor
    // permutations. Specialization preserves distinct native policies.
    const bool aces = sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
    EXPECT_EQ(pathTrace, aces && hasRTXCR ? 6u : 11u);
    EXPECT_EQ(deferred, aces ? 3u : 11u);
}

// Independent old OpenPBR request construction for static fallback expectations.
ShaderRequest legacyOpenPBRFactoryRequest(SceneShaderProgram program, const SceneShaderOptions& options,
    std::span<const SlangMacroDefine> defines = {})
{
    const auto updates = std::count_if(defines.begin(), defines.end(), [](const auto& define) {
        return std::string_view(define.name) == "SHARC_UPDATE";
    });
    if (program == SceneShaderProgram::OpenPBRPathTraceGuides && updates == 1 &&
        std::any_of(defines.begin(), defines.end(), [](const auto& define) {
            return std::string_view(define.name) == "SHARC_UPDATE" && std::string_view(define.value) == "1";
        })) { program = SceneShaderProgram::OpenPBRPathTrace; }
    const auto identity = sceneShaderIdentity(program);
    const auto flag = [](bool value) { return value ? "1" : "0"; };
    ShaderRequest result{.module = identity.module, .entry = identity.entry,
        .capabilities = {"spvRayQueryKHR", "SPV_NV_cluster_acceleration_structure",
            "spvRayTracingClusterAccelerationStructureNV", "spvGroupNonUniformBallot"},
        .defines = {{"METALLIC_CUSTOM_MATERIALS", flag(options.customMaterials)},
            {"METALLIC_HAS_RTXCR", flag(options.hasRTXCR)},
            {"METALLIC_DEFERRED_LIGHT_GRID", "0"}, {"METALLIC_REALTIME_DEFERRED", "0"},
            {"METALLIC_DEFERRED_UPSCALER_GUIDES", "0"}}};
    for (const auto& define : defines) { result.defines.emplace_back(define.name, define.value); }
    if (options.customMaterials) { result.searchPaths.push_back(options.materialInclude); }
    if (options.hasRTXCR) { result.searchPaths.push_back(options.rtxcrInclude); }
    return result;
}

// Independent original standard request for full ordered fallback comparisons.
ShaderRequest legacyStandardPathFactoryRequest(SceneShaderProgram program, const SceneShaderOptions& options,
    std::span<const SlangMacroDefine> defines = {})
{
    const auto identity = sceneShaderIdentity(program);
    const auto flag = [](bool value) { return value ? "1" : "0"; };
    ShaderRequest result{.module = identity.module, .entry = identity.entry,
        .capabilities = {"spvRayQueryKHR", "SPV_NV_cluster_acceleration_structure",
            "spvRayTracingClusterAccelerationStructureNV", "spvGroupNonUniformBallot"},
        .defines = {{"METALLIC_CUSTOM_MATERIALS", flag(options.customMaterials)},
            {"METALLIC_HAS_RTXCR", flag(options.hasRTXCR)},
            {"METALLIC_DEFERRED_LIGHT_GRID", "0"}, {"METALLIC_REALTIME_DEFERRED", "0"},
            {"METALLIC_DEFERRED_UPSCALER_GUIDES", "0"}}};
    for (const auto& define : defines) { result.defines.emplace_back(define.name, define.value); }
    if (options.customMaterials) { result.searchPaths.push_back(options.materialInclude); }
    if (options.hasRTXCR) { result.searchPaths.push_back(options.rtxcrInclude); }
    return result;
}

ShaderRequest nativeHeapStrideProbe(DescriptorHeapShaderStrides strides = {})
{
    return {.module = "NativeHeapStrideProbe", .entry = "main",
        .searchPath = PROJECT_SOURCE_DIR "/tests/editor/shaders",
        .descriptorHeapMode = SlangDescriptorHeapMode::Native, .descriptorHeapStrides = strides};
}

std::string uniqueShaderCacheDirectory(const char* name)
{
    return (std::filesystem::path(TEST_BINARY_DIR) / "shader-request-cache" / name /
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())).string();
}

class ScopedOptimizationEnvironment {
public:
    ScopedOptimizationEnvironment()
    {
        if (const char* value = std::getenv("METALLIC_SLANG_OPTIMIZATION")) { original_ = value; }
        set(nullptr);
    }
    ~ScopedOptimizationEnvironment() { set(original_ ? original_->c_str() : nullptr); }

    void set(const char* value)
    {
#if defined(_WIN32)
        _putenv_s("METALLIC_SLANG_OPTIMIZATION", value ? value : "");
#else
        if (value) { setenv("METALLIC_SLANG_OPTIMIZATION", value, 1); }
        else { unsetenv("METALLIC_SLANG_OPTIMIZATION"); }
#endif
    }

private:
    std::optional<std::string> original_;
};

ShaderRequest optimizationProbe()
{
    return {.module = "OptimizationProbe", .entry = "main",
        .searchPath = PROJECT_SOURCE_DIR "/tests/editor/shaders"};
}

void expectNativeHeapStrides(const std::vector<uint32_t>& words, DescriptorHeapShaderStrides expected,
    bool requireImages = true, bool requireSamplers = true, bool requireBuffers = true)
{
    ASSERT_GE(words.size(), 5u);
    std::unordered_map<uint32_t, uint32_t> opaqueTypes;
    std::unordered_map<uint32_t, uint32_t> arrays;
    std::unordered_map<uint32_t, uint32_t> literalStrides;
    for (size_t offset = 5; offset < words.size();) {
        const uint32_t count = words[offset] >> 16, opcode = words[offset] & 0xffffu;
        ASSERT_GT(count, 0u);
        ASSERT_LE(offset + count, words.size());
        EXPECT_NE(opcode, 5129u); // OpConstantSizeOfEXT must never reach the cache or the driver.
        if (opcode == 25u || opcode == 26u || opcode == 5115u) { // Image, Sampler, BufferEXT
            ASSERT_GE(count, 2u);
            opaqueTypes.emplace(words[offset + 1], opcode);
        }
        if (opcode == 29u) { // OpTypeRuntimeArray
            ASSERT_EQ(count, 3u);
            arrays.emplace(words[offset + 1], words[offset + 2]);
        }
        if (opcode == 71u && count >= 4u && words[offset + 2] == 6u) { // OpDecorate ArrayStride
            ASSERT_EQ(count, 4u);
            literalStrides.emplace(words[offset + 1], words[offset + 3]);
        }
        if (opcode == 332u && count >= 3u) { // OpDecorateId
            EXPECT_NE(words[offset + 2], 6u); // Descriptor ArrayStride must be a literal, not an ID.
        }
        offset += count;
    }
    size_t bufferCount = 0, imageCount = 0, samplerCount = 0;
    for (const auto& [array, element] : arrays) {
        const auto type = opaqueTypes.find(element);
        if (type == opaqueTypes.end()) { continue; } // Ignore the buffer's ordinary data-element stride.
        SCOPED_TRACE(array);
        const auto stride = literalStrides.find(array);
        ASSERT_NE(stride, literalStrides.end());
        EXPECT_EQ(stride->second, type->second == 26u ? expected.sampler : expected.resource);
        if (type->second == 26u) { ++samplerCount; }
        else if (type->second == 25u) { ++imageCount; }
        else { ++bufferCount; }
    }
    if (requireBuffers) { EXPECT_GT(bufferCount, 0u); }
    if (requireImages) { EXPECT_GT(imageCount, 0u); }
    if (requireSamplers) { EXPECT_GT(samplerCount, 0u); }
}

class ShaderRequestCompileTest : public testing::Test {
protected:
    ScopedOptimizationEnvironment optimizationEnvironment_;

    void SetUp() override
    {
        oldMode_ = slangShaderDebugMode();
        oldStrides_ = slangDescriptorHeapShaderStrides();
        setSlangShaderDebugMode(SlangShaderDebugMode::Disabled);
    }
    void TearDown() override
    {
        setSlangShaderDebugMode(oldMode_);
        setSlangDescriptorHeapShaderStrides(oldStrides_);
    }
private:
    SlangShaderDebugMode oldMode_;
    DescriptorHeapShaderStrides oldStrides_;
};

TEST(ShaderRequests, OwnsStringsAcrossCopiesAndMoves)
{
    ShaderRequest original{.module = "A/LongModuleName", .entry = "main",
        .capabilities = {"spvRayQueryKHR"}, .defines = {{"CUSTOM_VALUE", "123"}}, .searchPaths = {"C:/Original"}};
    ShaderRequest copied = original;
    original.module.clear(); original.defines.clear(); original.searchPaths.clear();
    ShaderRequest moved = std::move(copied);
    const ShaderRequestView source(moved);
    const auto desc = source.desc();
    EXPECT_STREQ(desc.moduleName, "A/LongModuleName");
    ASSERT_EQ(desc.macroDefines.size(), 1u);
    EXPECT_STREQ(desc.macroDefines[0].name, "CUSTOM_VALUE");
    EXPECT_STREQ(desc.macroDefines[0].value, "123");
    EXPECT_STREQ(desc.additionalSearchPaths[0], "C:/Original");
    EXPECT_STREQ(desc.capabilities[0], "spvRayQueryKHR");
    EXPECT_STREQ(desc.profileName, kDefaultSlangProfileName);
}

TEST(ShaderRequests, OwnsNativeDescriptorHeapStridesAcrossCopiesAndMoves)
{
    auto original = nativeHeapStrideProbe({48, 16});
    auto copied = original;
    original.descriptorHeapStrides = {64, 32};
    const auto moved = std::move(copied);
    EXPECT_NE(original, moved);
    const ShaderRequestView source(moved);
    EXPECT_EQ(source.desc().descriptorHeapStrides, (DescriptorHeapShaderStrides{48, 16}));
}

TEST(ShaderRequests, OwnsOptimizationLevelAcrossCopiesAndMoves)
{
    auto original = optimizationProbe();
    original.optimizationLevel = SlangShaderOptimizationLevel::O2;
    auto copied = original;
    original.optimizationLevel = SlangShaderOptimizationLevel::O0;
    const auto moved = std::move(copied);
    EXPECT_NE(original, moved);
    const ShaderRequestView source(moved);
    EXPECT_EQ(source.desc().optimizationLevel, SlangShaderOptimizationLevel::O2);
}

TEST_F(ShaderRequestCompileTest, OptimizationLevelsSeparateTheCompilerCache)
{
    const std::string directory = uniqueShaderCacheDirectory("optimization-levels");
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str(), .outCacheHit = &hit};
    std::string diagnostics;
    auto request = optimizationProbe();
    for (const auto level : {SlangShaderOptimizationLevel::O0, SlangShaderOptimizationLevel::O1,
            SlangShaderOptimizationLevel::O2, SlangShaderOptimizationLevel::O3}) {
        SCOPED_TRACE(slangShaderOptimizationLevelName(level));
        request.optimizationLevel = level;
        const ShaderRequestView source(request);
        const auto compiled = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        EXPECT_FALSE(hit);
        EXPECT_EQ(slangShaderOptimizationLevel(source.desc()), level);
        const auto reused = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
        ASSERT_TRUE(reused) << diagnostics;
        EXPECT_TRUE(hit);
        EXPECT_EQ(compiled->spirv, reused->spirv);
    }
    request.optimizationLevel = SlangShaderOptimizationLevel::Default;
    const ShaderRequestView source(request);
    const auto defaultResult = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
    ASSERT_TRUE(defaultResult) << diagnostics;
    EXPECT_TRUE(hit); // Preserve the existing release default's effective O1 identity.
}

TEST_F(ShaderRequestCompileTest, CompilationMetricsBelongToTheCurrentInvocation)
{
    const std::string directory = uniqueShaderCacheDirectory("compilation-metrics");
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str()};
    const auto request = optimizationProbe();
    const ShaderRequestView source(request);
    std::string diagnostics;
    const auto compiled = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
    ASSERT_TRUE(compiled) << diagnostics;
    const auto& metrics = compiled->metrics;
    EXPECT_TRUE(metrics.compilerExecuted);
    EXPECT_FALSE(metrics.cacheHit);
    EXPECT_FALSE(metrics.detailedCompilerPerfRequested);
    const uint64_t phaseSum = metrics.cacheLookupTimeNanoseconds + metrics.compilerSetupTimeNanoseconds +
        metrics.moduleLoadTimeNanoseconds + metrics.dependencyTrackingTimeNanoseconds +
        metrics.entryPointCompositionTimeNanoseconds + metrics.linkTimeNanoseconds +
        metrics.codeGenerationTimeNanoseconds + metrics.targetFinalizeTimeNanoseconds +
        metrics.dependencyValidationTimeNanoseconds + metrics.cacheWriteTimeNanoseconds;
    EXPECT_LE(phaseSum, metrics.totalTimeNanoseconds);

    const auto cached = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
    ASSERT_TRUE(cached) << diagnostics;
    EXPECT_EQ(cached->spirv, compiled->spirv);
    const auto& reused = cached->metrics;
    EXPECT_TRUE(reused.cacheHit);
    EXPECT_FALSE(reused.compilerExecuted);
    EXPECT_EQ(reused.compilerSetupTimeNanoseconds, 0u);
    EXPECT_EQ(reused.moduleLoadTimeNanoseconds, 0u);
    EXPECT_EQ(reused.entryPointCompositionTimeNanoseconds, 0u);
    EXPECT_EQ(reused.linkTimeNanoseconds, 0u);
    EXPECT_EQ(reused.codeGenerationTimeNanoseconds, 0u);
    EXPECT_EQ(reused.targetFinalizeTimeNanoseconds, 0u);
    EXPECT_EQ(reused.dependencyValidationTimeNanoseconds, 0u);
    EXPECT_EQ(reused.cacheWriteTimeNanoseconds, 0u);
    EXPECT_EQ(reused.compilerReportedTotalTimeNanoseconds, 0u);
    EXPECT_EQ(reused.compilerReportedDownstreamTimeNanoseconds, 0u);
    EXPECT_FALSE(reused.compilerReportedTimingAvailable);
    EXPECT_LE(reused.cacheLookupTimeNanoseconds + reused.dependencyTrackingTimeNanoseconds,
        reused.totalTimeNanoseconds);
}

TEST_F(ShaderRequestCompileTest, DetailedCompilerProfilingPreservesBytecodeAndCacheIdentity)
{
    const std::string directory = uniqueShaderCacheDirectory("detailed-compiler-profiling");
    const auto request = optimizationProbe();
    const ShaderRequestView source(request);
    std::string diagnostics;
    const auto baseline = compileSlangShaderToSpirv(source.desc(), {.enableDiskCache = false}, diagnostics);
    ASSERT_TRUE(baseline) << diagnostics;
    const auto profiled = compileSlangShaderToSpirv(source.desc(),
        {.cacheDirectory = directory.c_str(), .reportDetailedCompilerPerf = true}, diagnostics);
    ASSERT_TRUE(profiled) << diagnostics;
    EXPECT_EQ(profiled->spirv, baseline->spirv);
    EXPECT_TRUE(profiled->metrics.compilerExecuted);
    EXPECT_TRUE(profiled->metrics.detailedCompilerPerfRequested);

    const auto normalHit = compileSlangShaderToSpirv(source.desc(),
        {.cacheDirectory = directory.c_str()}, diagnostics);
    ASSERT_TRUE(normalHit) << diagnostics;
    EXPECT_TRUE(normalHit->metrics.cacheHit);
    EXPECT_FALSE(normalHit->metrics.detailedCompilerPerfRequested);
    const auto requestedHit = compileSlangShaderToSpirv(source.desc(),
        {.cacheDirectory = directory.c_str(), .reportDetailedCompilerPerf = true}, diagnostics);
    ASSERT_TRUE(requestedHit) << diagnostics;
    EXPECT_TRUE(requestedHit->metrics.cacheHit);
    EXPECT_TRUE(requestedHit->metrics.detailedCompilerPerfRequested);
    EXPECT_FALSE(requestedHit->metrics.compilerExecuted);
}

TEST_F(ShaderRequestCompileTest, ReusedCompilerKeepsSourceEditsAndMacroPermutationsFresh)
{
    const std::filesystem::path root = uniqueShaderCacheDirectory("compiler-reuse");
    const auto implementation = root / "Modules/Reuse/Value.slang";
    std::filesystem::create_directories(implementation.parent_path());
    const auto write = [&](const std::filesystem::path& path, const char* source) {
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        stream << source;
        return static_cast<bool>(stream);
    };
    ASSERT_TRUE(write(root / "CompilerReuseProbe.slang",
        "module CompilerReuseProbe;\nimport CompilerReuseValues;\n"
        "RWStructuredBuffer<uint> outputBuffer;\n"
        "[shader(\"compute\")] [numthreads(1, 1, 1)]\n"
        "void main() { outputBuffer[0] = compilerReuseValue(); }\n"));
    ASSERT_TRUE(write(root / "Modules/CompilerReuseValues.slang",
        "module CompilerReuseValues;\n__include \"Reuse/Value.slang\";\n"));
    ASSERT_TRUE(write(implementation,
        "implementing CompilerReuseValues;\n"
        "#ifndef REUSE_SCALE\n#define REUSE_SCALE 2u\n#endif\n"
        "public uint compilerReuseValue() { return REUSE_SCALE * 3u; }\n"));
    const std::string sourceRoot = root.string();
    SlangShaderDesc desc{.moduleName = "CompilerReuseProbe", .entryPointName = "main",
        .searchPath = sourceRoot.c_str()};
    const SlangShaderCacheOptions options{.enableDiskCache = false};
    std::string diagnostics;
    const auto baseline = compileSlangShaderToSpirv(desc, options, diagnostics);
    ASSERT_TRUE(baseline) << diagnostics;

    // A content-only edit must reach a fresh request session even though the
    // thread's global compiler and the source file metadata are unchanged.
    const auto originalTime = std::filesystem::last_write_time(implementation);
    const auto originalSize = std::filesystem::file_size(implementation);
    ASSERT_TRUE(write(implementation,
        "implementing CompilerReuseValues;\n"
        "#ifndef REUSE_SCALE\n#define REUSE_SCALE 2u\n#endif\n"
        "public uint compilerReuseValue() { return REUSE_SCALE * 7u; }\n"));
    ASSERT_EQ(std::filesystem::file_size(implementation), originalSize);
    std::filesystem::last_write_time(implementation, originalTime);
    const auto edited = compileSlangShaderToSpirv(desc, options, diagnostics);
    ASSERT_TRUE(edited) << diagnostics;
    EXPECT_NE(edited->spirv, baseline->spirv);
    EXPECT_EQ(edited->dependencies, baseline->dependencies);

    const SlangMacroDefine macro{"REUSE_SCALE", "3u"};
    desc.macroDefines = {&macro, 1};
    const auto variant = compileSlangShaderToSpirv(desc, options, diagnostics);
    ASSERT_TRUE(variant) << diagnostics;
    EXPECT_NE(variant->spirv, edited->spirv);
    desc.macroDefines = {};
    const auto restored = compileSlangShaderToSpirv(desc, options, diagnostics);
    ASSERT_TRUE(restored) << diagnostics;
    EXPECT_EQ(restored->spirv, edited->spirv);

    ASSERT_TRUE(write(implementation,
        "implementing CompilerReuseValues;\npublic uint compilerReuseValue() { return ; }\n"));
    EXPECT_FALSE(compileSlangShaderToSpirv(desc, options, diagnostics));
    EXPECT_FALSE(diagnostics.empty());
    ASSERT_TRUE(write(implementation,
        "implementing CompilerReuseValues;\npublic uint compilerReuseValue() { return 19u; }\n"));
    const auto recovered = compileSlangShaderToSpirv(desc, options, diagnostics);
    ASSERT_TRUE(recovered) << diagnostics;
    EXPECT_NE(recovered->spirv, edited->spirv);
}

TEST_F(ShaderRequestCompileTest, ReusedCompilerReportsOnlyCurrentInvocationTiming)
{
    const auto request = optimizationProbe();
    const ShaderRequestView source(request);
    std::string diagnostics;
    std::vector<uint32_t> expected;
    bool timingAvailable = false;
    for (size_t iteration = 0; iteration < 8; ++iteration) {
        SCOPED_TRACE(iteration);
        const auto compiled = compileSlangShaderToSpirv(source.desc(),
            {.enableDiskCache = false}, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        EXPECT_TRUE(compiled->metrics.compilerExecuted);
        EXPECT_FALSE(compiled->metrics.cacheHit);
        if (iteration == 0) { expected = compiled->spirv; }
        else { EXPECT_EQ(compiled->spirv, expected); }
        const auto& metrics = compiled->metrics;
        if (metrics.compilerReportedTimingAvailable) {
            timingAvailable = true;
            // SDK compiler time is contained in this call's measured wall time.
            // Allow 1 ms for differences in the SDK's clock resolution.
            EXPECT_LE(metrics.compilerReportedTotalTimeNanoseconds,
                metrics.totalTimeNanoseconds + 1'000'000u);
            EXPECT_LE(metrics.compilerReportedDownstreamTimeNanoseconds,
                metrics.totalTimeNanoseconds + 1'000'000u);
        }
    }
    if (!timingAvailable) { GTEST_SKIP() << "Slang SDK elapsed-time counters are unavailable"; }
}

TEST_F(ShaderRequestCompileTest, OptimizationOverrideDefaultsAndDebugInformationStayIndependent)
{
    const auto request = optimizationProbe();
    const ShaderRequestView source(request);
    EXPECT_EQ(slangShaderOptimizationLevel(source.desc()), SlangShaderOptimizationLevel::O1);
    setSlangShaderDebugMode(SlangShaderDebugMode::ShaderDebug);
    EXPECT_EQ(slangShaderOptimizationLevel(source.desc()), SlangShaderOptimizationLevel::O0);
    optimizationEnvironment_.set("O2");
    EXPECT_EQ(slangShaderOptimizationLevel(source.desc()), SlangShaderOptimizationLevel::O2);
    std::string diagnostics;
    const auto debugOptimized = compileSlangShaderToSpirv(source.desc(), {.enableDiskCache = false}, diagnostics);
    ASSERT_TRUE(debugOptimized) << diagnostics;
    optimizationEnvironment_.set("default");
    EXPECT_EQ(slangShaderOptimizationLevel(source.desc()), SlangShaderOptimizationLevel::O0);
    setSlangShaderDebugMode(SlangShaderDebugMode::CaptureSymbols);
    EXPECT_EQ(slangShaderOptimizationLevel(source.desc()), SlangShaderOptimizationLevel::O1);
}

TEST_F(ShaderRequestCompileTest, EnvironmentAndExplicitOptimizationShareOnlyTheSameEffectiveCache)
{
    const std::string directory = uniqueShaderCacheDirectory("optimization-environment");
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str(), .outCacheHit = &hit};
    std::string diagnostics;
    auto request = optimizationProbe();
    const ShaderRequestView source(request);
    optimizationEnvironment_.set("o2");
    const auto fromEnvironment = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
    ASSERT_TRUE(fromEnvironment) << diagnostics;
    EXPECT_FALSE(hit);
    request.optimizationLevel = SlangShaderOptimizationLevel::O2;
    optimizationEnvironment_.set("O0");
    const auto explicitO2 = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
    ASSERT_TRUE(explicitO2) << diagnostics;
    EXPECT_TRUE(hit);
    EXPECT_EQ(fromEnvironment->spirv, explicitO2->spirv);
    request.optimizationLevel = SlangShaderOptimizationLevel::Default;
    const auto fromO0 = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
    ASSERT_TRUE(fromO0) << diagnostics;
    EXPECT_FALSE(hit);
    optimizationEnvironment_.set("O2");
    const auto reusedO2 = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
    ASSERT_TRUE(reusedO2) << diagnostics;
    EXPECT_TRUE(hit);
    EXPECT_EQ(fromEnvironment->spirv, reusedO2->spirv);
}

TEST_F(ShaderRequestCompileTest, InvalidOptimizationFailsWithoutCreatingCacheEntries)
{
    const std::string directory = uniqueShaderCacheDirectory("invalid-optimization");
    bool hit = true;
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str(), .outCacheHit = &hit};
    std::string diagnostics;
    auto request = optimizationProbe();
    const ShaderRequestView source(request);
    optimizationEnvironment_.set("O4");
    EXPECT_EQ(slangShaderOptimizationLevel(source.desc()), SlangShaderOptimizationLevel::Default);
    const auto invalidEnvironment = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
    ASSERT_FALSE(invalidEnvironment);
    EXPECT_EQ(invalidEnvironment.error(), Error::InvalidArgument);
    EXPECT_FALSE(hit);
    EXPECT_FALSE(diagnostics.empty());
    EXPECT_FALSE(std::filesystem::exists(directory));
    request.optimizationLevel = static_cast<SlangShaderOptimizationLevel>(255);
    const auto invalidRequest = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
    ASSERT_FALSE(invalidRequest);
    EXPECT_EQ(invalidRequest.error(), Error::InvalidArgument);
    EXPECT_FALSE(std::filesystem::exists(directory));
    request.optimizationLevel = SlangShaderOptimizationLevel::O1;
    const auto validExplicit = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
    ASSERT_TRUE(validExplicit) << diagnostics; // An explicit valid level ignores an invalid process default.
    EXPECT_FALSE(hit);
}

TEST_F(ShaderRequestCompileTest, NativeDescriptorHeapStridesSeparateTheCompilerCache)
{
    const std::string directory = uniqueShaderCacheDirectory("native-heap-strides");
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str(), .outCacheHit = &hit};
    std::string diagnostics;
    std::vector<std::vector<uint32_t>> binaries;
    for (const auto strides : {DescriptorHeapShaderStrides{48, 16},
            DescriptorHeapShaderStrides{64, 16}, DescriptorHeapShaderStrides{48, 32}}) {
        SCOPED_TRACE(strides.resource);
        SCOPED_TRACE(strides.sampler);
        const auto request = nativeHeapStrideProbe(strides);
        const ShaderRequestView source(request);
        const auto compiled = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        EXPECT_FALSE(hit); // Both sizes participate in cache identity, independently.
        expectNativeHeapStrides(compiled->spirv, strides);
        binaries.push_back(compiled->spirv);
        const auto reused = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
        ASSERT_TRUE(reused) << diagnostics;
        EXPECT_TRUE(hit);
        EXPECT_EQ(compiled->spirv, reused->spirv);
    }
    EXPECT_NE(binaries[0], binaries[1]);
    EXPECT_NE(binaries[0], binaries[2]);
}

TEST_F(ShaderRequestCompileTest, NativeDescriptorHeapStridesStayLiteralWithShaderDebugInformation)
{
    const auto request = nativeHeapStrideProbe({48, 16});
    const ShaderRequestView source(request);
    std::string diagnostics;
    for (const auto mode : {SlangShaderDebugMode::CaptureSymbols, SlangShaderDebugMode::ShaderDebug}) {
        SCOPED_TRACE(static_cast<int>(mode));
        setSlangShaderDebugMode(mode);
        const auto compiled = compileSlangShaderToSpirv(source.desc(), {.enableDiskCache = false}, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        expectNativeHeapStrides(compiled->spirv, {48, 16});
    }
}

TEST_F(ShaderRequestCompileTest, MappedDescriptorHeapIgnoresNativeStridesInTheCompilerCache)
{
    const std::string directory = uniqueShaderCacheDirectory("mapped-heap-strides");
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str(), .outCacheHit = &hit};
    std::string diagnostics;
    std::vector<uint32_t> reference;
    for (const auto strides : {DescriptorHeapShaderStrides{}, DescriptorHeapShaderStrides{48, 16},
            DescriptorHeapShaderStrides{64, 32}}) {
        auto request = nativeHeapStrideProbe(strides);
        request.descriptorHeapMode = SlangDescriptorHeapMode::Mapped;
        const ShaderRequestView source(request);
        const auto compiled = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        EXPECT_EQ(hit, !reference.empty());
        if (reference.empty()) { reference = compiled->spirv; }
        else { EXPECT_EQ(compiled->spirv, reference); }
    }
}

TEST_F(ShaderRequestCompileTest, NativeDescriptorHeapRequiresValidDeviceStrides)
{
    setSlangDescriptorHeapShaderStrides({});
    std::string diagnostics;
    const uint32_t tooLarge = uint32_t(std::numeric_limits<int32_t>::max()) + 1u;
    for (const auto strides : {DescriptorHeapShaderStrides{}, DescriptorHeapShaderStrides{48, 0},
            DescriptorHeapShaderStrides{0, 16}, DescriptorHeapShaderStrides{4, 16},
            DescriptorHeapShaderStrides{tooLarge, 16}, DescriptorHeapShaderStrides{48, tooLarge}}) {
        SCOPED_TRACE(strides.resource);
        SCOPED_TRACE(strides.sampler);
        const auto request = nativeHeapStrideProbe(strides);
        const ShaderRequestView source(request);
        const auto compiled = compileSlangShaderToSpirv(source.desc(), {.enableDiskCache = false}, diagnostics);
        EXPECT_FALSE(compiled);
        EXPECT_FALSE(diagnostics.empty());
    }
}

TEST_F(ShaderRequestCompileTest, NativeDescriptorHeapFallbackAndExplicitStridesShareTheCompilerCache)
{
    const std::string directory = uniqueShaderCacheDirectory("native-heap-device-policy");
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str(), .outCacheHit = &hit};
    std::string diagnostics;
    setSlangDescriptorHeapShaderStrides({48, 16});
    const auto implicit = nativeHeapStrideProbe();
    const ShaderRequestView implicitSource(implicit);
    const auto compiled = compileSlangShaderToSpirv(implicitSource.desc(), cache, diagnostics);
    ASSERT_TRUE(compiled) << diagnostics;
    EXPECT_FALSE(hit);
    expectNativeHeapStrides(compiled->spirv, {48, 16});
    setSlangDescriptorHeapShaderStrides({64, 32});
    const auto explicitRequest = nativeHeapStrideProbe({48, 16});
    const ShaderRequestView explicitSource(explicitRequest);
    const auto reused = compileSlangShaderToSpirv(explicitSource.desc(), cache, diagnostics);
    ASSERT_TRUE(reused) << diagnostics;
    EXPECT_TRUE(hit); // An explicit request takes priority over the current device's pair.
    EXPECT_EQ(compiled->spirv, reused->spirv);
    const auto otherDevice = compileSlangShaderToSpirv(implicitSource.desc(), cache, diagnostics);
    ASSERT_TRUE(otherDevice) << diagnostics;
    EXPECT_FALSE(hit);
    expectNativeHeapStrides(otherDevice->spirv, {64, 32});
    EXPECT_NE(compiled->spirv, otherDevice->spirv);
}

TEST_F(ShaderRequestCompileTest, NativeDescriptorHeapCapabilityRequiresTheSameDeviceStrides)
{
    setSlangDescriptorHeapShaderStrides({});
    auto request = nativeHeapStrideProbe();
    request.descriptorHeapMode = SlangDescriptorHeapMode::Mapped;
    request.capabilities = {"spvDescriptorHeapEXT"};
    const ShaderRequestView source(request);
    std::string diagnostics;
    EXPECT_FALSE(compileSlangShaderToSpirv(source.desc(), {.enableDiskCache = false}, diagnostics));
    request.descriptorHeapStrides = {48, 16};
    const auto compiled = compileSlangShaderToSpirv(source.desc(), {.enableDiskCache = false}, diagnostics);
    ASSERT_TRUE(compiled) << diagnostics;
    expectNativeHeapStrides(compiled->spirv, {48, 16});
}

TEST_F(ShaderRequestCompileTest, NativeWarmupExplicitStridesHitTheRuntimeDeviceCache)
{
    auto runtime = makeColorResizeShaderRequest();
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    const auto entry = std::find(catalog.begin(), catalog.end(), runtime);
    ASSERT_NE(entry, catalog.end());
    auto warmup = *entry;
    // Warmup enumerates device ABIs; runtime obtains the selected device ABI.
    warmup.descriptorHeapMode = SlangDescriptorHeapMode::Native;
    runtime.descriptorHeapMode = SlangDescriptorHeapMode::Native;
    const std::string directory = uniqueShaderCacheDirectory("native-warmup-runtime");
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str(), .outCacheHit = &hit};
    std::string diagnostics;
    for (const auto strides : {DescriptorHeapShaderStrides{48, 16}, DescriptorHeapShaderStrides{64, 32}}) {
        warmup.descriptorHeapStrides = strides;
        setSlangDescriptorHeapShaderStrides({});
        const ShaderRequestView warmupSource(warmup);
        const auto warmed = compileSlangShaderToSpirv(warmupSource.desc(), cache, diagnostics);
        ASSERT_TRUE(warmed) << diagnostics;
        EXPECT_FALSE(hit);
        expectNativeHeapStrides(warmed->spirv, strides, true, false, false);
        setSlangDescriptorHeapShaderStrides(strides);
        const ShaderRequestView runtimeSource(runtime);
        const auto reused = compileSlangShaderToSpirv(runtimeSource.desc(), cache, diagnostics);
        ASSERT_TRUE(reused) << diagnostics;
        EXPECT_TRUE(hit);
        EXPECT_EQ(warmed->spirv, reused->spirv);
    }
}

TEST(ShaderRequests, IncludesTheRuntimeCustomMaterialDefaultInItsOriginalPosition)
{
    const auto request = makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTrace, {});
    const std::vector<std::pair<std::string, std::string>> expected{
        {"METALLIC_CUSTOM_MATERIALS", "0"},
        {"METALLIC_HAS_RTXCR", "0"},
        {"METALLIC_DEFERRED_LIGHT_GRID", "0"},
        {"METALLIC_REALTIME_DEFERRED", "0"}, {"METALLIC_DEFERRED_UPSCALER_GUIDES", "0"},
    };
    EXPECT_EQ(request.defines, expected);
    EXPECT_EQ(request.capabilities, (std::vector<std::string>{"spvRayQueryKHR", "SPV_NV_cluster_acceleration_structure", "spvRayTracingClusterAccelerationStructureNV", "spvGroupNonUniformBallot"}));
}

TEST(ShaderRequests, PreservesCustomMaterialAndSDKSearchPrecedence)
{
    const SceneShaderOptions options{.customMaterials = true, .hasRTXCR = true,
        .materialInclude = "C:/Values", .rtxcrInclude = "C:/RTXCR"};
    const SlangMacroDefine cacheDefine{"SHARC_QUERY", "1"};
    const auto request = makeSceneShaderRequest(SceneShaderProgram::PathTrace, options, {&cacheDefine, 1});
    EXPECT_EQ(request.searchPaths, (std::vector<std::string>{"C:/Values", "C:/RTXCR"}));
    EXPECT_EQ(request.capabilities, (std::vector<std::string>{"spvRayQueryKHR", "SPV_NV_cluster_acceleration_structure", "spvRayTracingClusterAccelerationStructureNV", "spvGroupNonUniformBallot"}));
    EXPECT_EQ(request.defines.front(), (std::pair<std::string, std::string>{"METALLIC_CUSTOM_MATERIALS", "1"}));
    EXPECT_EQ(request.defines.back(), (std::pair<std::string, std::string>{"SHARC_QUERY", "1"}));
    const auto maintenance = makeSceneShaderRequest(SceneShaderProgram::SharcClear, options);
    EXPECT_TRUE(maintenance.defines.empty());
    EXPECT_TRUE(maintenance.searchPaths.empty());
    EXPECT_EQ(maintenance.capabilities, request.capabilities);
}

TEST(ShaderRequests, CoverageOnlyHasIndependentExecutableIdentity)
{
    SceneShaderOptions options{.customCoverage = true, .coverageInclude = "C:/Coverage/A"};
    for (const auto program : {SceneShaderProgram::PathTrace, SceneShaderProgram::PathTraceGuides,
        SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides,
        SceneShaderProgram::RealtimeLighting, SceneShaderProgram::Deferred, SceneShaderProgram::DeferredBinned}) {
        const auto request = makeSceneShaderRequest(program, options);
        EXPECT_NE(request, makeSceneShaderRequest(program, {}));
        EXPECT_NE(std::find(request.defines.begin(), request.defines.end(),
            std::pair<std::string, std::string>{"METALLIC_CUSTOM_COVERAGE", "1"}), request.defines.end());
        EXPECT_NE(std::find(request.defines.begin(), request.defines.end(),
            std::pair<std::string, std::string>{"METALLIC_CUSTOM_MATERIALS", "0"}), request.defines.end());
        EXPECT_EQ(request.searchPaths, (std::vector<std::string>{"C:/Coverage/A"}));
        auto changed = options;
        changed.coverageInclude = "C:/Coverage/B";
        EXPECT_NE(request, makeSceneShaderRequest(program, changed));
    }
    options.customMaterials = true;
    options.materialInclude = "C:/Surface";
    options.hasRTXCR = true;
    options.rtxcrInclude = "C:/RTXCR";
    EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::PathTrace, options).searchPaths,
        (std::vector<std::string>{"C:/Surface", "C:/Coverage/A", "C:/RTXCR"}));
    EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::SharcClear, options),
        makeSceneShaderRequest(SceneShaderProgram::SharcClear, {}));
}

TEST_F(ShaderRequestCompileTest, CoverageOnlyCodeEditsMissCacheWhileParameterEditsReuseIt)
{
    metallic::scene::RenderMaterial material;
    material.alphaMode = "MASK";
    material.valueProgram = R"({"version":1,"coverage":{"op":"parameter","index":0}})";
    std::string diagnostics;
    const auto first = MaterialValueProgramSet::create({&material, 1}, diagnostics);
    ASSERT_TRUE(first) << diagnostics;
    material.valueParameters[0] = 0.75f;
    const auto parameters = MaterialValueProgramSet::create({&material, 1}, diagnostics);
    ASSERT_TRUE(parameters) << diagnostics;
    EXPECT_EQ(first->coverageKey(), parameters->coverageKey());
    EXPECT_EQ(first->key(), parameters->key());
    material.valueProgram = R"({"version":1,"coverage":{"op":"mul","args":[{"op":"uv"},{"op":"parameter","index":0}]}})";
    const auto changed = MaterialValueProgramSet::create({&material, 1}, diagnostics);
    ASSERT_TRUE(changed) << diagnostics;
    EXPECT_EQ(first->key(), changed->key());
    EXPECT_NE(first->coverageKey(), changed->coverageKey());
    const std::filesystem::path root = uniqueShaderCacheDirectory("coverage-only");
    const auto cachePath = (root / "spirv").string();
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = cachePath.c_str(), .outCacheHit = &hit};
    std::vector<uint32_t> initialSpirv;
    uint32_t step = 0;
    for (const auto& programs : {first, parameters, changed}) {
        std::filesystem::path directory;
        ASSERT_TRUE(programs->writeCoverageInclude(root / "generated", directory, diagnostics)) << diagnostics;
        ShaderRequest request{.module = "MaterialCoverageCacheProbe", .entry = "main",
            .defines = {{"METALLIC_CUSTOM_COVERAGE", "1"}}, .searchPaths = {directory.string()},
            .searchPath = PROJECT_SOURCE_DIR "/tests/editor/shaders"};
        const ShaderRequestView view(request);
        const auto compiled = compileSlangShaderToSpirv(view.desc(), cache, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        EXPECT_EQ(hit, step == 1);
        if (step == 0) { initialSpirv = compiled->spirv; }
        else if (step == 1) { EXPECT_EQ(initialSpirv, compiled->spirv); }
        else { EXPECT_NE(initialSpirv, compiled->spirv); }
        ++step;
    }
}

TEST(ShaderRequests, DirectionalCacheNeverUsesSpatialKeyReprojection)
{
    const auto spatial = makeSceneShaderRequest(SceneShaderProgram::SharcResolve, {});
    const auto directional = makeSceneShaderRequest(SceneShaderProgram::OpenPBRSharcResolve, {});
    EXPECT_NE(spatial, directional);
    EXPECT_TRUE(spatial.defines.empty());
    EXPECT_EQ(directional.defines, (std::vector<std::pair<std::string, std::string>>{{"SHARC_BLEND_ADJACENT_LEVELS", "0"}}));
}

TEST(ShaderRequests, VSMStaticPageHZBWarmupMatchesUninstrumentedBuild)
{
    const auto requests = makeVirtualShadowMapRequests({.staticPageHZB = true});
    const auto hzb = std::ranges::find(requests, "vsmBuildStaticPageHZBMain", &ShaderRequest::entry);
    ASSERT_NE(hzb, requests.end());
    const std::pair<std::string, std::string> disabled{"VSM_WORKLOAD_DIAGNOSTICS", "0"};
    EXPECT_EQ(std::ranges::count(hzb->defines, disabled), 1);
}

TEST(ShaderRequests, DeferredDoesNotRequestRayTracingCapabilities)
{
    auto options = standardSceneOptions();
    for (auto program : {SceneShaderProgram::Deferred, SceneShaderProgram::DeferredBinned}) {
        const auto request = makeSceneShaderRequest(program, options);
        EXPECT_EQ(request.capabilities, (std::vector<std::string>{"spvGroupNonUniformBallot"}));
        EXPECT_TRUE(request.searchPaths.empty());
        EXPECT_EQ(std::find_if(request.defines.begin(), request.defines.end(), [](const auto& define) {
            return define.first == "METALLIC_STREAM_RAY_QUERIES" || define.first == "SCENE_RAYQUERY_ENABLE_POSITION_FETCH";
        }), request.defines.end());
    }
}

TEST(ShaderRequests, CatalogCoversProductionSceneVariantsWithoutDuplicateRequests)
{
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    EXPECT_TRUE(contains(catalog, makeColorResizeShaderRequest()));
    checkSceneWarmupRoots(catalog, !std::string_view(METALLIC_RTXCR_SHADER_INCLUDE_DIR).empty());
    for (const auto& request : catalog) {
        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), request), 1);
    }
    {
        auto options = standardSceneOptions();
        for (auto program : {SceneShaderProgram::PathTrace, SceneShaderProgram::PathTraceGuides,
                SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides,
                SceneShaderProgram::RealtimeLighting, SceneShaderProgram::SharcClear,
                SceneShaderProgram::SharcResolve, SceneShaderProgram::OpenPBRSharcResolve}) {
            EXPECT_TRUE(contains(catalog, defaultSceneRoot(makeSceneShaderRequest(program, options))));
        }
        for (const char* name : {"SHARC_UPDATE", "SHARC_QUERY"}) {
            const SlangMacroDefine define{name, "1"};
            EXPECT_TRUE(contains(catalog, makePathTraceShaderRequest(SceneShaderProgram::PathTrace, options, {&define, 1})));
            EXPECT_TRUE(contains(catalog, makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options, {&define, 1})));
            EXPECT_TRUE(contains(catalog, makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, {&define, 1})));
        }
    }
    {
        for (bool guides : {false, true}) {
            auto options = standardSceneOptions();
            options.upscalerGuides = guides;
            EXPECT_TRUE(contains(catalog, defaultSceneRoot(makeSceneShaderRequest(SceneShaderProgram::Deferred, options))));
            for (int materialClass = 0; materialClass < 5; ++materialClass) {
                const std::string value = std::to_string(materialClass);
                const SlangMacroDefine define{"MATERIAL_CLASS", value.c_str()};
                EXPECT_TRUE(contains(catalog, defaultSceneRoot(makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, options, {&define, 1}))));
            }
        }
    }
}

TEST(ShaderRequests, OrdinaryShadersExcludeNeuralTextureVariants)
{
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    EXPECT_TRUE(contains(catalog, makeSceneRayQueryRequest(SceneRayQueryProgram::RTXDI)));
    EXPECT_TRUE(contains(catalog, makeSceneRayQueryRequest(SceneRayQueryProgram::MaterialVisualization)));
    EXPECT_TRUE(contains(catalog, makeShadowShaderRequest()));
    EXPECT_TRUE(contains(catalog, makeVirtualShadowMapTemporalRequest()));
    for (const auto& request : catalog) {
        EXPECT_EQ(std::count(request.capabilities.begin(), request.capabilities.end(), "spvCooperativeVectorNV"), 0);
        for (const auto& define : request.defines) {
            EXPECT_EQ(define.first.find("NTC"), std::string::npos);
        }
    }
    for (const auto& request : {makeSceneRayQueryRequest(SceneRayQueryProgram::RTXDI),
            makeSceneRayQueryRequest(SceneRayQueryProgram::MaterialVisualization), makeShadowShaderRequest()}) {
        EXPECT_TRUE(request.defines.empty());
        EXPECT_TRUE(request.searchPaths.empty());
        EXPECT_EQ(request.capabilities, (std::vector<std::string>{"spvRayQueryKHR", "SPV_NV_cluster_acceleration_structure", "spvRayTracingClusterAccelerationStructureNV"}));
    }
}

TEST_F(ShaderRequestCompileTest, PrewarmedOpenPBRHitsTheRuntimeRequestCache)
{
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    const auto runtime = makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTrace, standardSceneOptions());
    const auto warmup = std::find(catalog.begin(), catalog.end(), runtime);
    ASSERT_NE(warmup, catalog.end());
    const auto directory = std::filesystem::path(TEST_BINARY_DIR) / "shader-request-cache" /
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string cacheDirectory = directory.string();
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = cacheDirectory.c_str(), .outCacheHit = &hit};
    std::string diagnostics;
    const ShaderRequestView warmupSource(*warmup);
    const ShaderRequestView runtimeSource(runtime);
    for (const auto mode : {SlangShaderDebugMode::Disabled,
            SlangShaderDebugMode::CaptureSymbols, SlangShaderDebugMode::ShaderDebug}) {
        SCOPED_TRACE(static_cast<int>(mode));
        setSlangShaderDebugMode(mode);
        const auto precompiled = compileSlangShaderToSpirv(warmupSource.desc(), cache, diagnostics);
        ASSERT_TRUE(precompiled) << diagnostics;
        EXPECT_FALSE(hit); // Each mode must have a separate cache identity.
        bool hasFunctionDebug = false;
        const auto& words = precompiled->spirv;
        for (size_t offset = 5; offset < words.size();) {
            const uint32_t count = words[offset] >> 16, opcode = words[offset] & 0xffffu;
            ASSERT_GT(count, 0u);
            ASSERT_LE(offset + count, words.size());
            if (opcode == 11 && count > 2) { // OpExtInstImport
                const std::string_view name(reinterpret_cast<const char*>(&words[offset + 2]),
                    (count - 2u) * sizeof(uint32_t));
                hasFunctionDebug |= name.starts_with("NonSemantic.Shader.DebugInfo");
            }
            offset += count;
        }
        // Default optimization may inline all calls; cache identity and debug metadata
        // must remain correct regardless of the optimized function graph.
        EXPECT_EQ(hasFunctionDebug, mode != SlangShaderDebugMode::Disabled);
        const auto reused = compileSlangShaderToSpirv(runtimeSource.desc(), cache, diagnostics);
        ASSERT_TRUE(reused) << diagnostics;
        EXPECT_TRUE(hit);
        EXPECT_EQ(precompiled->spirv, reused->spirv);
    }
}

TEST_F(ShaderRequestCompileTest, DeferredSPIRVIsRasterOnlyWithNativeFloat16)
{
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    for (const auto& request : catalog) {
        if (request.module != "Features/VisibilityBuffer/VisibilityBufferDeferred") { continue; }
        SCOPED_TRACE(request.entry);
        const ShaderRequestView source(request);
        std::string diagnostics;
        const auto compiled = compileSlangShaderToSpirv(source.desc(), {}, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        const auto& words = compiled->spirv;
        bool float16 = false;
        for (size_t offset = 5; offset < words.size();) {
            const uint32_t count = words[offset] >> 16, opcode = words[offset] & 0xffffu;
            ASSERT_GT(count, 0u);
            ASSERT_LE(offset + count, words.size());
            if (opcode == 17) { // OpCapability
                EXPECT_NE(words[offset + 1], 4472u); // RayQueryKHR
                EXPECT_NE(words[offset + 1], 4479u); // RayTracingKHR
            }
            EXPECT_NE(opcode, 4472u); // OpTypeRayQueryKHR
            EXPECT_NE(opcode, 5341u); // OpTypeAccelerationStructureKHR
            if (opcode == 22 && words[offset + 2] == 16u) { float16 = true; }
            offset += count;
        }
        const bool background = std::find(request.defines.begin(), request.defines.end(),
            std::pair<std::string, std::string>{"MATERIAL_CLASS", "0"}) != request.defines.end();
        const bool half = std::find(request.defines.begin(), request.defines.end(),
            std::pair<std::string, std::string>{"METALLIC_DEFERRED_FP16", "1"}) != request.defines.end();
        if (!background && half) { EXPECT_TRUE(float16); }
    }
}

TEST_F(ShaderRequestCompileTest, LocalMaterialProgramsWarmBeforeRuntimeCreatesTheInclude)
{
    const auto root = std::filesystem::path(TEST_BINARY_DIR) / "local-material-warmup" /
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto write = [&](const std::filesystem::path& path, const nlohmann::json& value) {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream file(path);
        file << value.dump();
        ASSERT_TRUE(file);
    };
    const std::string valueProgram = R"({"version":1,"roughness":{"op":"parameter","index":0}})";
    write(root / "Sample/Scene.gltf", nlohmann::json::object());
    write(root / "Sample/Scene.metallic_scene.json",
        {{"materials", {{{"properties", {{"valueProgram", valueProgram}}}}}}});
    write(root / "Sample/Graph.json", {{"nodes", {
        {{"type", "ScenePathTracePass"}, {"properties", {{"bsdf", "openpbr"}}}},
        {{"type", "VisibilityBufferDeferredPass"}, {"properties", {{"materialBinning", false}}}}
    }}});
    const nlohmann::json sample{{"id", "painter-test"}, {"name", "Test"}, {"description", ""}, {"environment", ""},
        {"scenePath", "Sample/Scene.gltf"}, {"graphPath", "Sample/Graph.json"}};
    // Duplicate catalogs must not cause duplicate compilation.
    write(root / "build/MaterialValidation/PainterLookDev/Catalog.json", {{"version", 1}, {"samples", {sample}}});
    auto studio = sample;
    studio["id"] = "studio-white-test";
    write(root / "build/MaterialValidation/WhiteStudio02/Catalog.json", {{"version", 1}, {"samples", {studio}}});
    const auto requests = metallic::tools::materialShaderWarmupRequests(root, METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    // Only the runtime's trusted inline root is prewarmed for each pass.
    ASSERT_EQ(requests.size(), 2u);
    metallic::scene::RenderMaterial material;
    material.valueProgram = valueProgram;
    std::string diagnostics;
    const auto runtimePrograms = MaterialValueProgramSet::create({&material, 1}, diagnostics);
    ASSERT_TRUE(runtimePrograms) << diagnostics;
    std::filesystem::path directory;
    ASSERT_TRUE(runtimePrograms->writeInclude(root / ".cache/materials", directory, diagnostics)) << diagnostics;
    const std::string cacheDirectory = (root / "spirv").string();
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = cacheDirectory.c_str(), .outCacheHit = &hit};
    for (const auto program : {SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::Deferred}) {
        auto options = standardSceneOptions();
        options.customMaterials = true;
        options.materialInclude = directory.string();
        const auto descriptor = makeSceneShaderRequest(program, options);
        EXPECT_FALSE(contains(requests, descriptor));
        const auto runtime = defaultSceneRoot(descriptor);
        const auto warmed = std::find(requests.begin(), requests.end(), runtime);
        ASSERT_NE(warmed, requests.end());
        const ShaderRequestView warmupSource(*warmed);
        const auto compiled = compileSlangShaderToSpirv(warmupSource.desc(), cache, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        EXPECT_FALSE(hit);
        const ShaderRequestView runtimeSource(runtime);
        const auto reused = compileSlangShaderToSpirv(runtimeSource.desc(), cache, diagnostics);
        ASSERT_TRUE(reused) << diagnostics;
        EXPECT_TRUE(hit);
        EXPECT_EQ(compiled->spirv, reused->spirv);
        if (program == SceneShaderProgram::OpenPBRPathTrace) {
            // The custom-material wrapper must expose component evaluation and
            // sampling in both SHaRC paths, including the guide entry point.
            for (const char* mode : {"SHARC_QUERY", "SHARC_UPDATE"}) {
                for (const auto entry : {SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides}) {
                    const SlangMacroDefine define{mode, "1"};
                    const auto request = makeSceneShaderRequest(entry, options, {&define, 1});
                    const ShaderRequestView source(request);
                    const auto cachedPath = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
                    ASSERT_TRUE(cachedPath) << mode << ": " << request.entry << '\n' << diagnostics;
                }
            }
        }
    }
    write(root / "Sample/Graph.json", {{"nodes", {
        {{"type", "VisibilityBufferDeferredPass"}, {"properties", {{"materialBinning", true}, {"programBinning", true}}}}
    }}});
    const auto binnedRequests = metallic::tools::materialShaderWarmupRequests(root, METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    ASSERT_EQ(binnedRequests.size(), 5u);
    auto binnedOptions = standardSceneOptions();
    binnedOptions.customMaterials = true;
    binnedOptions.materialInclude = directory.string();
    for (uint32_t materialClass = 0; materialClass < 5; ++materialClass) {
        const auto value = std::to_string(materialClass);
        const SlangMacroDefine define{"MATERIAL_CLASS", value.c_str()};
        const auto descriptorRequest = makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, binnedOptions, {&define, 1});
        for (const bool inlineRoot : {false, true}) {
            auto runtime = descriptorRequest;
            applyPathTraceShaderPolicy(runtime, {.inlineComputeRoot = inlineRoot, .trustedSceneParameters = inlineRoot});
            EXPECT_EQ(std::count(binnedRequests.begin(), binnedRequests.end(), runtime), inlineRoot ? 1 : 0);
        }
    }
    std::filesystem::remove(root / "Sample/Scene.gltf");
    EXPECT_TRUE(metallic::tools::materialShaderWarmupRequests(root, METALLIC_RTXCR_SHADER_INCLUDE_DIR).empty());
}

TEST(ShaderRequests, CoversStreamPrecisionViewAndDisplaySettings)
{
    const auto requests = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    auto scene = standardSceneOptions();
    EXPECT_TRUE(contains(requests, makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTrace, scene)));
    for (bool half : {false, true}) {
        scene.deferredFloat16 = half;
        EXPECT_TRUE(contains(requests, defaultSceneRoot(makeSceneShaderRequest(SceneShaderProgram::Deferred, scene))));
    }
    EXPECT_TRUE(contains(requests, makeEditorDisplayShaderRequest("editorDisplayFragment", false,
        true, true, std::to_string(203.0f))));
    EXPECT_TRUE(contains(requests, makeEditorDisplayShaderRequest("editorOutputPQFragment", true,
        false, false, std::to_string(80.0f))));
}

TEST(ShaderRequests, HDR10UsesDynamicResourcesOutsideImGuiABI)
{
    const auto imgui = makeEditorDisplayShaderRequest("editorDisplayFragment", true, false, false, "203.0");
    EXPECT_EQ(imgui.module, "Features/PostProcess/EditorDisplay");
    EXPECT_EQ(imgui.descriptorHeapMode, SlangDescriptorHeapMode::Mapped);
    for (const char* entry : {"editorOutputVertex", "editorOutputPQFragment"}) {
        const auto output = makeEditorDisplayShaderRequest(entry, true, false, false, "203.0");
        EXPECT_EQ(output.module, "Features/PostProcess/EditorOutput");
        EXPECT_EQ(output.descriptorHeapMode, SlangDescriptorHeapMode::Native);
        // PQ encodes absolute scRGB nits; UI paper white is already composed.
        EXPECT_EQ(output, makeEditorDisplayShaderRequest(entry, false, true, true, "80.0"));
    }
}

TEST(ShaderRequests, EditorDisplayVertexSharesAllFragmentDisplaySettings)
{
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    const auto vertex = makeEditorDisplayShaderRequest("editorDisplayVertex", false, false, false,
        std::to_string(80.0f));
    EXPECT_EQ(vertex.module, "Features/PostProcess/EditorDisplay");
    EXPECT_EQ(vertex.descriptorHeapMode, SlangDescriptorHeapMode::Mapped);
    EXPECT_TRUE(vertex.defines.empty());
    EXPECT_EQ(std::count(catalog.begin(), catalog.end(), vertex), 1);
    std::vector<ShaderRequest> fragments;
    for (bool hdr : {false, true}) {
        for (bool scRgb : {false, true}) {
            for (bool sRGB : {false, true}) {
                for (float white : {80.0f, 203.0f}) {
                    const auto whiteNits = std::to_string(white);
                    EXPECT_EQ(makeEditorDisplayShaderRequest("editorDisplayVertex", hdr, scRgb, sRGB, whiteNits), vertex);
                    const auto fragment = makeEditorDisplayShaderRequest("editorDisplayFragment", hdr, scRgb, sRGB, whiteNits);
                    const bool identityHdr = hdr && !scRgb && whiteNits == "80.000000";
                    const bool canonicalHdr = hdr && !identityHdr;
                    const bool canonicalAttachment = identityHdr || (!hdr && sRGB);
                    EXPECT_EQ(fragment.defines, (std::vector<std::pair<std::string, std::string>>{
                        {"DISPLAY_HDR", canonicalHdr ? "1" : "0"},
                        {"DISPLAY_SCRGB_IMAGE", scRgb ? "1" : "0"},
                        {"DISPLAY_SRGB_ATTACHMENT", canonicalAttachment ? "1" : "0"},
                        {"DISPLAY_WHITE_NITS", canonicalHdr == scRgb ? "203.000000" : whiteNits}}));
                    EXPECT_EQ(std::count(catalog.begin(), catalog.end(), fragment), 1);
                    if (!contains(fragments, fragment)) { fragments.push_back(fragment); }
                }
            }
        }
    }
    EXPECT_EQ(std::count_if(catalog.begin(), catalog.end(), [](const auto& request) {
        return request.module == "Features/PostProcess/EditorDisplay" && request.entry == "editorDisplayVertex";
    }), 1);
    EXPECT_EQ(fragments.size(), 8u);
    EXPECT_EQ(std::count_if(catalog.begin(), catalog.end(), [](const auto& request) {
        return request.module == "Features/PostProcess/EditorDisplay" && request.entry == "editorDisplayFragment";
    }), fragments.size());
}

TEST(ShaderRequests, EditorDisplayFragmentOnlyCanonicalizesKnownInactiveSettings)
{
    const auto sRGBOutput = makeEditorDisplayShaderRequest("editorDisplayFragment", false, false, true, "203.000000");
    EXPECT_EQ(makeEditorDisplayShaderRequest("editorDisplayFragment", true, false, false, "80.000000"), sRGBOutput);
    for (const char* white : {"80.0", "80", "8e1", "(40.0 * 2.0)"}) {
        const auto hdr = makeEditorDisplayShaderRequest("editorDisplayFragment", true, false, true, white);
        EXPECT_NE(hdr, sRGBOutput);
        EXPECT_EQ(hdr.defines, (std::vector<std::pair<std::string, std::string>>{
            {"DISPLAY_HDR", "1"}, {"DISPLAY_SCRGB_IMAGE", "0"},
            {"DISPLAY_SRGB_ATTACHMENT", "0"}, {"DISPLAY_WHITE_NITS", white}}));
    }
    const auto unknown = makeEditorDisplayShaderRequest("futureDisplayEntry", true, true, true, "80.000000");
    EXPECT_EQ(unknown.defines, (std::vector<std::pair<std::string, std::string>>{
        {"DISPLAY_HDR", "1"}, {"DISPLAY_SCRGB_IMAGE", "1"},
        {"DISPLAY_SRGB_ATTACHMENT", "1"}, {"DISPLAY_WHITE_NITS", "80.000000"}}));
    EXPECT_NE(makeEditorDisplayShaderRequest("editorDisplayFragment", false, true, false, "80.000000"),
        makeEditorDisplayShaderRequest("editorDisplayFragment", false, true, false, "203.000000"));
}

TEST(ShaderRequests, DeferredBackgroundOnlySharesUnambiguousUnusedPrecision)
{
    const SceneShaderOptions half{.customMaterials = true, .hasRTXCR = true,
        .deferredFloat16 = true, .upscalerGuides = true, .materialInclude = "C:/MaterialPrograms",
        .rtxcrInclude = "C:/RTXCR"};
    auto full = half;
    full.deferredFloat16 = false;
    const SlangMacroDefine background[]{{"BEFORE_CLASS", "3"}, {"MATERIAL_CLASS", "0"}, {"AFTER_CLASS", "7"}};
    const auto canonical = makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, half, background);
    EXPECT_EQ(canonical, makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, full, background));
    EXPECT_EQ(canonical.searchPaths, (std::vector<std::string>{half.materialInclude}));
    EXPECT_EQ((std::vector<std::pair<std::string, std::string>>(canonical.defines.end() - 4, canonical.defines.end())),
        (std::vector<std::pair<std::string, std::string>>{{"METALLIC_DEFERRED_FP16", "0"},
            {"BEFORE_CLASS", "3"}, {"MATERIAL_CLASS", "0"}, {"AFTER_CLASS", "7"}}));
    EXPECT_NE(makeSceneShaderRequest(SceneShaderProgram::Deferred, half, background),
        makeSceneShaderRequest(SceneShaderProgram::Deferred, full, background));
    EXPECT_NE(makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, half),
        makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, full));
    for (const char* value : {"00", "0u", "1", "2", "3", "4", "-1"}) {
        const SlangMacroDefine materialClass{"MATERIAL_CLASS", value};
        EXPECT_NE(makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, half, {&materialClass, 1}),
            makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, full, {&materialClass, 1}));
    }
    for (const auto& values : {std::pair{"0", "0"}, std::pair{"0", "1"}, std::pair{"1", "0"}}) {
        const SlangMacroDefine classes[]{{"MATERIAL_CLASS", values.first}, {"MATERIAL_CLASS", values.second}};
        EXPECT_NE(makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, half, classes),
            makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, full, classes));
    }
    for (const char* precision : {"0", "1"}) {
        const SlangMacroDefine overrides[]{{"MATERIAL_CLASS", "0"}, {"METALLIC_DEFERRED_FP16", precision}};
        const auto request = makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, half, overrides);
        EXPECT_NE(request, makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, full, overrides));
        EXPECT_EQ((std::vector<std::pair<std::string, std::string>>(request.defines.end() - 3, request.defines.end())),
            (std::vector<std::pair<std::string, std::string>>{{"METALLIC_DEFERRED_FP16", "1"},
                {"MATERIAL_CLASS", "0"}, {"METALLIC_DEFERRED_FP16", precision}}));
    }
}

TEST_F(ShaderRequestCompileTest, EditorDisplayCanonicalizationPreservesAllFinalBytecodeAndRuntimeCacheHits)
{
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    const std::string directory = uniqueShaderCacheDirectory("display-canonicalization");
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str(), .outCacheHit = &hit};
    std::string diagnostics;
    std::vector<ShaderRequest> compiledRequests;
    std::vector<std::vector<uint32_t>> uniqueBytecode;
    for (bool hdr : {false, true}) {
        for (bool scRgb : {false, true}) {
            for (bool sRGB : {false, true}) {
                for (float white : {80.0f, 203.0f}) {
                    SCOPED_TRACE(hdr);
                    SCOPED_TRACE(scRgb);
                    SCOPED_TRACE(sRGB);
                    SCOPED_TRACE(white);
                    const auto whiteNits = std::to_string(white);
                    const ShaderRequest original{.module = "Features/PostProcess/EditorDisplay", .entry = "editorDisplayFragment",
                        .defines = {{"DISPLAY_HDR", hdr ? "1" : "0"}, {"DISPLAY_SCRGB_IMAGE", scRgb ? "1" : "0"},
                            {"DISPLAY_SRGB_ATTACHMENT", sRGB ? "1" : "0"}, {"DISPLAY_WHITE_NITS", whiteNits}},
                        .descriptorHeapMode = SlangDescriptorHeapMode::Mapped, .optimizationLevel = SlangShaderOptimizationLevel::O1};
                    const ShaderRequestView originalSource(original);
                    const auto reference = compileSlangShaderToSpirv(originalSource.desc(), {.enableDiskCache = false}, diagnostics);
                    ASSERT_TRUE(reference) << diagnostics;
                    const auto runtime = makeEditorDisplayShaderRequest("editorDisplayFragment", hdr, scRgb, sRGB, whiteNits);
                    const auto warmup = std::find(catalog.begin(), catalog.end(), runtime);
                    ASSERT_NE(warmup, catalog.end());
                    const ShaderRequestView warmupSource(*warmup);
                    const auto compiled = ShaderRegistry::instance().getShader(warmupSource.desc(), cache, diagnostics);
                    ASSERT_TRUE(compiled) << diagnostics;
                    EXPECT_EQ(hit, contains(compiledRequests, runtime));
                    EXPECT_EQ(compiled->spirv, reference->spirv);
                    if (!contains(compiledRequests, runtime)) { compiledRequests.push_back(runtime); }
                    if (std::find(uniqueBytecode.begin(), uniqueBytecode.end(), reference->spirv) == uniqueBytecode.end()) {
                        uniqueBytecode.push_back(reference->spirv);
                    }
                    const ShaderRequestView runtimeSource(runtime);
                    const auto reused = ShaderRegistry::instance().getShader(runtimeSource.desc(), cache, diagnostics);
                    ASSERT_TRUE(reused) << diagnostics;
                    EXPECT_TRUE(hit);
                    EXPECT_EQ(reused->spirv, reference->spirv);
                    EXPECT_FALSE(reused->metrics.compilerExecuted);
                }
            }
        }
    }
    EXPECT_EQ(compiledRequests.size(), 8u);
    EXPECT_EQ(uniqueBytecode.size(), 8u);
}

TEST_F(ShaderRequestCompileTest, DeferredBackgroundCanonicalizationPreservesAllFinalBytecodeAndRuntimeCacheHits)
{
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    const std::string directory = uniqueShaderCacheDirectory("deferred-background-canonicalization");
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str(), .outCacheHit = &hit};
    std::string diagnostics;
    std::vector<ShaderRequest> compiledRequests;
    const SlangMacroDefine materialClass{"MATERIAL_CLASS", "0"};
    for (bool guides : {false, true}) {
        for (bool half : {false, true}) {
            SCOPED_TRACE(guides);
            SCOPED_TRACE(half);
            const SceneShaderOptions options{.deferredFloat16 = half, .upscalerGuides = guides};
                const auto runtime = defaultSceneRoot(makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, options, {&materialClass, 1}));
                auto original = runtime;
                original.descriptorHeapMode = SlangDescriptorHeapMode::Mapped;
                original.optimizationLevel = SlangShaderOptimizationLevel::O1;
                const auto precision = std::find_if(original.defines.begin(), original.defines.end(), [](const auto& define) {
                    return define.first == "METALLIC_DEFERRED_FP16";
                });
                ASSERT_NE(precision, original.defines.end());
                precision->second = half ? "1" : "0";
                const ShaderRequestView originalSource(original);
                const auto reference = compileSlangShaderToSpirv(originalSource.desc(), {.enableDiskCache = false}, diagnostics);
                ASSERT_TRUE(reference) << diagnostics;
                const auto warmup = std::find(catalog.begin(), catalog.end(), runtime);
                ASSERT_NE(warmup, catalog.end());
                auto canonical = *warmup;
                canonical.descriptorHeapMode = SlangDescriptorHeapMode::Mapped;
                const ShaderRequestView warmupSource(canonical);
                const auto compiled = ShaderRegistry::instance().getShader(warmupSource.desc(), cache, diagnostics);
                ASSERT_TRUE(compiled) << diagnostics;
                EXPECT_EQ(hit, contains(compiledRequests, runtime));
                EXPECT_EQ(compiled->spirv, reference->spirv);
                if (!contains(compiledRequests, runtime)) { compiledRequests.push_back(runtime); }
                auto mappedRuntime = runtime;
                mappedRuntime.descriptorHeapMode = SlangDescriptorHeapMode::Mapped;
                const ShaderRequestView runtimeSource(mappedRuntime);
                const auto reused = ShaderRegistry::instance().getShader(runtimeSource.desc(), cache, diagnostics);
                ASSERT_TRUE(reused) << diagnostics;
                EXPECT_TRUE(hit);
                EXPECT_EQ(reused->spirv, reference->spirv);
                EXPECT_FALSE(reused->metrics.compilerExecuted);
        }
    }
    EXPECT_EQ(compiledRequests.size(), 1u);
}

TEST(ShaderRequests, DLSSRRWarmupContainsCompleteDefaultGuideRequests)
{
    for (const auto& include : {std::string{}, std::string{"C:/RTXCR"}}) {
        const auto catalog = builtinShaderWarmupRequests(include);
        const SceneShaderOptions options{.hasRTXCR = !include.empty(), .rtxcrInclude = include};
        const SlangMacroDefine query{"SHARC_QUERY", "1"}, update{"SHARC_UPDATE", "1"};
        const SlangMacroDefine single{"METALLIC_PT_SINGLE_SAMPLE", "1"};
        // DLSS RR runs single-sample Base/Query, but trains with the ordinary
        // update source. Compare the entire ordered request, not its entry name.
        const std::vector<std::vector<SlangMacroDefine>> permutations{{single}, {query, single}, {update}};
        for (const auto& defines : permutations) {
            auto expected = makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, defines);
            expected.defines.emplace_back("METALLIC_INLINE_COMPUTE_ROOT", "1");
            expected.defines.emplace_back("METALLIC_TRUSTED_SCENE_RESOURCE_BYTES", "416");
            const auto runtime = makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, defines);
            EXPECT_EQ(runtime, expected);
            EXPECT_EQ(std::count(catalog.begin(), catalog.end(), runtime), 1);
            const auto legacy = makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, defines);
            EXPECT_NE(runtime, legacy);
            EXPECT_EQ(std::count(catalog.begin(), catalog.end(), legacy), 0);
        }
        checkSceneWarmupRoots(catalog, options.hasRTXCR);
        for (const auto& request : catalog) {
            EXPECT_EQ(std::count(catalog.begin(), catalog.end(), request), 1);
        }
    }
}

TEST(ShaderRequests, PathTraceSharedPolicyPreservesExplicitLegacyAndUntrustedRequests)
{
    const auto options = standardSceneOptions();
    const SlangMacroDefine single{"METALLIC_PT_SINGLE_SAMPLE", "1"};
    const auto program = SceneShaderProgram::OpenPBRPathTraceGuides;
    const PathTraceShaderPolicy legacy{.inlineComputeRoot = false, .trustedSceneParameters = false};
    EXPECT_EQ(makePathTraceShaderRequest(program, options, {&single, 1}, legacy),
        makeSceneShaderRequest(program, options, {&single, 1}));
    auto expected = makeSceneShaderRequest(program, options, {&single, 1});
    expected.defines.emplace_back("METALLIC_INLINE_COMPUTE_ROOT", "1");
    expected.defines.emplace_back("METALLIC_TRUSTED_SCENE_RESOURCE_BYTES", "0");
    const PathTraceShaderPolicy untrusted{.trustedSceneParameters = false};
    EXPECT_EQ(makePathTraceShaderRequest(program, options, {&single, 1}, untrusted), expected);
    EXPECT_EQ(legacy.rootTransport(), ParameterTransport::DescriptorBuffer);
    EXPECT_EQ(legacy.userPushDataSize(), 12u);
    EXPECT_EQ(untrusted.rootTransport(), ParameterTransport::InlinePush);
    EXPECT_EQ(untrusted.userPushDataSize(), 24u);
    EXPECT_EQ(PathTraceShaderPolicy{}.userPushDataSize(), 24u);
    const PathTraceShaderPolicy waveHist{.textureFeedbackWave = true, .textureFeedbackWaveHistogram = true};
    auto waveHistRequest = makePathTraceShaderRequest(program, options, {&single, 1}, waveHist);
    const auto parsed = parsePathTraceShaderPolicy(waveHistRequest);
    ASSERT_TRUE(parsed);
    EXPECT_TRUE(parsed->textureFeedbackWave);
    EXPECT_TRUE(parsed->textureFeedbackWaveHistogram);
    const PathTraceShaderPolicy invalidHist{.textureFeedbackWave = false, .textureFeedbackWaveHistogram = true};
    EXPECT_THROW((void)makePathTraceShaderRequest(program, options, {&single, 1}, invalidHist), std::invalid_argument);
    auto malformed = makePathTraceShaderRequest(program, options, {&single, 1});
    malformed.defines.emplace_back("METALLIC_TEXTURE_FEEDBACK_WAVE_HISTOGRAM", "1");
    EXPECT_FALSE(parsePathTraceShaderPolicy(malformed));
}

TEST(ShaderRequests, SingleSampleGuideWarmupRetainsBothRuntimePolicies)
{
    for (const auto& include : {std::string{}, std::string{"C:/RTXCR"}}) {
        const auto catalog = builtinShaderWarmupRequests(include);
        const SceneShaderOptions options{.hasRTXCR = !include.empty(), .rtxcrInclude = include};
        const SlangMacroDefine base[]{{"METALLIC_PT_SINGLE_SAMPLE", "1"}};
        const SlangMacroDefine query[]{{"SHARC_QUERY", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}};
        checkSceneWarmupRoots(catalog, options.hasRTXCR);
        const bool shared = options.hasRTXCR && sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
        const size_t singleRequests = shared ? 1u : 2u;
        ASSERT_GE(catalog.size(), singleRequests + 3u);
        const size_t prefixSize = catalog.size() - singleRequests - 2u;
        EXPECT_EQ(catalog[prefixSize - 1], makeVirtualShadowMapTemporalRequest());
        EXPECT_EQ(catalog[prefixSize], makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, base));
        EXPECT_EQ(catalog[prefixSize + (shared ? 0u : 1u)], makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, query));
        for (size_t i = 0; i < catalog.size(); ++i) {
            const auto singles = std::count_if(catalog[i].defines.begin(), catalog[i].defines.end(), [](const auto& define) {
                return define.first == "METALLIC_PT_SINGLE_SAMPLE";
            });
            EXPECT_EQ(singles, i >= prefixSize && i < prefixSize + singleRequests ? 1 : 0);
            if (singles != 0) {
                EXPECT_EQ(std::find(catalog[i].defines.begin(), catalog[i].defines.end(),
                    std::pair<std::string, std::string>{"SHARC_UPDATE", "1"}), catalog[i].defines.end());
            }
            EXPECT_EQ(std::count(catalog.begin(), catalog.end(), catalog[i]), 1);
        }
    }
}

TEST(ShaderRequests, SingleSampleGuideWarmupMatchesRuntimeOrderedDescriptors)
{
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    const auto options = standardSceneOptions();
    for (bool query : {false, true}) {
        // Mirror ScenePathTracePass's existing extraDefines-then-SINGLE suffix.
        std::vector<SlangMacroDefine> defines;
        if (query) { defines.push_back({"SHARC_QUERY", "1"}); }
        const auto multi = makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, defines);
        defines.push_back({"METALLIC_PT_SINGLE_SAMPLE", "1"});
        const auto runtime = makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, defines);
        const bool shared = options.hasRTXCR && sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
        ASSERT_GE(catalog.size(), 4u);
        EXPECT_EQ(catalog[catalog.size() - (shared || query ? 3u : 4u)], runtime);
        EXPECT_NE(runtime, multi);
        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), multi), 1);
        std::vector<std::pair<std::string, std::string>> expected{
            {"METALLIC_CUSTOM_MATERIALS", "0"},
            {"METALLIC_HAS_RTXCR", options.hasRTXCR ? "1" : "0"},
            {"METALLIC_DEFERRED_LIGHT_GRID", "0"}, {"METALLIC_REALTIME_DEFERRED", "0"},
            {"METALLIC_DEFERRED_UPSCALER_GUIDES", "0"}};
        if (shared || query) { expected.emplace_back("SHARC_QUERY", "1"); }
        expected.emplace_back("METALLIC_PT_SINGLE_SAMPLE", "1");
        if (shared) { expected.emplace_back("METALLIC_PT_SINGLE_CACHE_QUERY_SPECIALIZATION", "1"); }
        expected.emplace_back("METALLIC_INLINE_COMPUTE_ROOT", "1");
        expected.emplace_back("METALLIC_TRUSTED_SCENE_RESOURCE_BYTES", std::to_string(sizeof(SceneResourceParameters)));
        EXPECT_EQ(runtime.defines, expected);
        EXPECT_EQ(runtime.capabilities, (std::vector<std::string>{"spvRayQueryKHR", "SPV_NV_cluster_acceleration_structure",
            "spvRayTracingClusterAccelerationStructureNV", "spvGroupNonUniformBallot"}));
        EXPECT_EQ(runtime.searchPaths, options.hasRTXCR ? std::vector<std::string>{options.rtxcrInclude} : std::vector<std::string>{});
        EXPECT_EQ(runtime.profile, kDefaultSlangProfileName);
        EXPECT_EQ(runtime.descriptorHeapMode, SlangDescriptorHeapMode::Default);
        EXPECT_EQ(runtime.descriptorHeapStrides, (DescriptorHeapShaderStrides{}));
    }
}

TEST_F(ShaderRequestCompileTest, SingleSampleGuideWarmupHitsRuntimeCache)
{
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    const auto directory = uniqueShaderCacheDirectory("single-sample-guide-warmup");
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str(), .outCacheHit = &hit};
    for (bool query : {false, true}) {
        SCOPED_TRACE(query);
        std::vector<SlangMacroDefine> defines;
        if (query) { defines.push_back({"SHARC_QUERY", "1"}); }
        defines.push_back({"METALLIC_PT_SINGLE_SAMPLE", "1"});
        const auto runtime = makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, standardSceneOptions(), defines);
        const auto warmup = std::find(catalog.begin(), catalog.end(), runtime);
        ASSERT_NE(warmup, catalog.end());
        const ShaderRequestView warmupSource(*warmup), runtimeSource(runtime);
        std::string diagnostics;
        const auto compiled = compileSlangShaderToSpirv(warmupSource.desc(), cache, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        EXPECT_EQ(hit, query && singleGuideCacheQuerySpecializationValue(
            SceneShaderProgram::OpenPBRPathTraceGuides, standardSceneOptions(), defines) >= 0);
        const auto reused = compileSlangShaderToSpirv(runtimeSource.desc(), cache, diagnostics);
        ASSERT_TRUE(reused) << diagnostics;
        EXPECT_TRUE(hit);
        EXPECT_FALSE(reused->metrics.compilerExecuted);
        EXPECT_EQ(reused->spirv, compiled->spirv);
    }
}

TEST(ShaderRequests, HZBSPDWarmupAppendsRuntimeOrderedDescriptors)
{
    for (const auto& include : {std::string{}, std::string{"C:/RTXCR"}}) {
        const auto catalog = builtinShaderWarmupRequests(include);
        ASSERT_GE(catalog.size(), 2u);
        for (uint32_t wave = 0; wave < 2; ++wave) {
            const ShaderRequest runtime{.module = kHZBSPDModule, .entry = kHZBSPDEntryPoint,
                .defines = {{kHZBSPDWaveOpsDefine, wave ? "1" : "0"}}};
            const auto& warmup = catalog[catalog.size() - 2 + wave];
            EXPECT_EQ(warmup, runtime);
            EXPECT_TRUE(warmup.capabilities.empty());
            EXPECT_TRUE(warmup.searchPaths.empty());
            EXPECT_EQ(warmup.searchPath, PROJECT_SOURCE_DIR "/Shaders");
            EXPECT_EQ(warmup.profile, kDefaultSlangProfileName);
            EXPECT_EQ(warmup.descriptorHeapMode, SlangDescriptorHeapMode::Default);
            EXPECT_EQ(warmup.descriptorHeapStrides, (DescriptorHeapShaderStrides{}));
            EXPECT_EQ(warmup.optimizationLevel, SlangShaderOptimizationLevel::Default);
            EXPECT_EQ(std::count(catalog.begin(), catalog.end(), runtime), 1);
        }
        EXPECT_EQ(std::count_if(catalog.begin(), catalog.end(), [](const auto& request) {
            return request.module == kHZBSPDModule;
        }), 2);
    }
}

TEST(ShaderRequests, OpenPBRRayPipelineKeepsCanonicalSourceAndNativePolicies)
{
    const auto options = standardSceneOptions();
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    const bool specialized = options.hasRTXCR && sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
    for (const auto program : {SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides}) {
        const auto query = makeSceneShaderRequest(program, options);
        auto pipeline = makeOpenPBRRayPipelineShaderRequest(program, options);
        const bool plainSource = query.module == "Features/PathTracing/OpenPBRRayQueryPathTrace";
        EXPECT_EQ(pipeline.module, plainSource ? "Features/PathTracing/OpenPBRRayPipelinePathTrace" :
            "Features/PathTracing/OpenPBRRayPipelinePathTraceGuides");
        EXPECT_EQ(pipeline.entry, plainSource ? "openPbrRayPipelinePathTraceMain" : "openPbrRayPipelinePathTraceGuidesMain");
        EXPECT_FALSE(contains(catalog, pipeline));
        EXPECT_TRUE(contains(catalog, defaultSceneRoot(query)));
        ASSERT_EQ(pipeline.defines.back(), (std::pair<std::string, std::string>{"METALLIC_PT_RAY_PIPELINE", "1"}));
        ASSERT_EQ(pipeline.capabilities.back(), "spvRayTracingKHR");
        pipeline.defines.pop_back();
        pipeline.capabilities.pop_back();
        pipeline.module = query.module;
        pipeline.entry = query.entry;
        EXPECT_EQ(pipeline, query);
        const auto constants = sceneShaderSpecializationConstants(program, options);
        ASSERT_EQ(constants.size(), specialized ? 2u : 0u);
        if (specialized) {
            EXPECT_EQ(constants[0], (ShaderSpecializationConstant{0, ShaderSpecializationType::Bool32, 0}));
            EXPECT_EQ(constants[1], (ShaderSpecializationConstant{1, ShaderSpecializationType::Bool32,
                program == SceneShaderProgram::OpenPBRPathTraceGuides ? 1u : 0u}));
        }
    }
    const SlangMacroDefine single[]{{"METALLIC_PT_SINGLE_SAMPLE", "1"}};
    const auto pipeline = makeOpenPBRRayPipelineShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, single);
    EXPECT_EQ(pipeline.module, "Features/PathTracing/OpenPBRRayPipelinePathTraceGuides");
    EXPECT_EQ(pipeline.entry, "openPbrRayPipelinePathTraceGuidesMain");
    const auto constants = sceneShaderSpecializationConstants(SceneShaderProgram::OpenPBRPathTraceGuides, options, single);
    ASSERT_EQ(constants.size(), specialized ? 1u : 0u);
    if (specialized) { EXPECT_EQ(constants[0], (ShaderSpecializationConstant{0, ShaderSpecializationType::Bool32, 0})); }
}

TEST(ShaderRequests, OpenPBRRayPipelineHitStagesKeepCoverageRequestIdentity)
{
    auto options = standardSceneOptions();
    options.customMaterials = true;
    options.materialInclude = "generated/materials";
    const auto query = makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options);
    for (const auto [stage, entry] : {
            std::pair{OpenPBRRayPipelineStage::Miss, "openPbrRayPipelineMiss"},
            std::pair{OpenPBRRayPipelineStage::ClosestHit, "openPbrRayPipelineClosestHit"},
            std::pair{OpenPBRRayPipelineStage::AnyHit, "openPbrRayPipelineAnyHit"}}) {
        auto request = makeOpenPBRRayPipelineShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options, {}, stage);
        EXPECT_EQ(request.module, "Features/PathTracing/OpenPBRRayPipelineHit");
        EXPECT_EQ(request.entry, entry);
        ASSERT_EQ(request.defines.back(), (std::pair<std::string, std::string>{"METALLIC_PT_RAY_PIPELINE", "1"}));
        ASSERT_EQ(request.capabilities.back(), "spvRayTracingKHR");
        request.defines.pop_back();
        request.capabilities.pop_back();
        request.module = query.module;
        request.entry = query.entry;
        EXPECT_EQ(request, query);
    }
}

TEST(ShaderRequests, OpenPBRRayPipelineRejectsUnqualifiedOrOverriddenPolicies)
{
    const auto options = standardSceneOptions();
    for (const auto program : {SceneShaderProgram::PathTrace, SceneShaderProgram::Deferred, SceneShaderProgram::SharcClear}) {
        EXPECT_THROW(makeOpenPBRRayPipelineShaderRequest(program, options), std::invalid_argument);
    }
    for (const auto define : {SlangMacroDefine{"SHARC_QUERY", "1"}, SlangMacroDefine{"SHARC_UPDATE", "1"},
            SlangMacroDefine{"SHARC_QUERY", "0"}, SlangMacroDefine{"METALLIC_PT_SINGLE_SAMPLE", "0"},
            SlangMacroDefine{"METALLIC_PT_RAY_PIPELINE", "1"}, SlangMacroDefine{"METALLIC_PT_SPLIT_PRIMARY", "1"}}) {
        EXPECT_THROW(makeOpenPBRRayPipelineShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, {&define, 1}),
            std::invalid_argument);
    }
    const SlangMacroDefine single[]{{"METALLIC_PT_SINGLE_SAMPLE", "1"}};
    EXPECT_THROW(makeOpenPBRRayPipelineShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options, single), std::invalid_argument);
    const SlangMacroDefine duplicated[]{{"METALLIC_PT_SINGLE_SAMPLE", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}};
    EXPECT_THROW(makeOpenPBRRayPipelineShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, duplicated), std::invalid_argument);
    EXPECT_THROW(makeOpenPBRRayPipelineShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options, {},
        static_cast<OpenPBRRayPipelineStage>(99)), std::invalid_argument);
}

TEST(ShaderRequests, PrimaryGuideSplitIsOptInAndKeepsSingleSourcePolicy)
{
    const SlangMacroDefine single[]{{"METALLIC_PT_SINGLE_SAMPLE", "1"}};
    const auto options = standardSceneOptions();
    const auto fused = makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, single);
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    const auto primary = makeOpenPBRPrimarySplitShaderRequest(options, single, true);
    auto continuation = makeOpenPBRPrimarySplitShaderRequest(options, single, false);
    EXPECT_EQ(primary.module, "Features/PathTracing/OpenPBRPrimaryGuides");
    EXPECT_EQ(primary.entry, "openPbrPrimaryGuidesMain");
    EXPECT_EQ(continuation.module, "Features/PathTracing/OpenPBRPathContinuation");
    EXPECT_EQ(continuation.entry, "openPbrPathContinuationMain");
    EXPECT_FALSE(contains(catalog, primary));
    EXPECT_FALSE(contains(catalog, continuation));
    EXPECT_TRUE(contains(catalog, defaultSceneRoot(fused)));
    EXPECT_EQ(primary.defines, fused.defines);
    ASSERT_FALSE(continuation.defines.empty());
    EXPECT_EQ(continuation.defines.back(), (std::pair<std::string, std::string>{"METALLIC_PT_SPLIT_PRIMARY", "1"}));
    continuation.defines.pop_back();
    EXPECT_EQ(continuation.defines, fused.defines);
    EXPECT_EQ(primary.searchPaths, fused.searchPaths);
    EXPECT_EQ(continuation.capabilities, fused.capabilities);
    EXPECT_EQ(sizeof(SceneResourceParameters), 416u);
    EXPECT_EQ(offsetof(SceneResourceParameters, moonShadowParameters), 392u);
    EXPECT_EQ(offsetof(SceneResourceParameters, moonShadowVisibility), 396u);
    EXPECT_EQ(offsetof(SceneResourceParameters, virtualShadows), 400u);
    EXPECT_EQ(offsetof(SceneResourceParameters, virtualShadowLights), 404u);
    EXPECT_EQ(offsetof(SceneResourceParameters, environmentSpecularTexture), 408u);
    EXPECT_EQ(offsetof(SceneResourceParameters, environmentSpecularSampler), 412u);
    EXPECT_EQ(offsetof(ScenePrimarySplitResourceParameters, primaryHits), 416u);
    EXPECT_EQ(offsetof(ScenePrimarySplitResourceParameters, reserved), 420u);
    EXPECT_EQ(sizeof(ScenePrimarySplitResourceParameters), 424u);
    EXPECT_EQ(offsetof(ScenePathDiagnosticResourceParameters, pathDiagnostics), 416u);
    EXPECT_EQ(sizeof(ScenePathDiagnosticResourceParameters), 424u);
    EXPECT_EQ(kOpenPBRPrimaryHitHeaderBytes, 16u);
    EXPECT_EQ(kOpenPBRPrimaryHitStride, 32u);
    EXPECT_EQ(kOpenPBRPrimaryContinuationGroupSize, 64u);
}

TEST(ShaderRequests, PrimaryGuideSplitSupportsCacheOffAndSharcQueryAndRejectsUnqualifiedRequests)
{
    const auto options = standardSceneOptions();
    const SlangMacroDefine single[]{{"METALLIC_PT_SINGLE_SAMPLE", "1"}};
    const SlangMacroDefine query[]{{"SHARC_QUERY", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}};
    const SlangMacroDefine update[]{{"SHARC_UPDATE", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}};
    const SlangMacroDefine multi[]{{"METALLIC_PT_SINGLE_SAMPLE", "0"}};
    const auto primaryOff = makeOpenPBRPrimarySplitShaderRequest(options, single, true);
    const auto primaryQuery = makeOpenPBRPrimarySplitShaderRequest(options, query, true);
    EXPECT_EQ(primaryOff, primaryQuery);
    const auto contOff = makeOpenPBRPrimarySplitShaderRequest(options, single, false);
    const auto contQuery = makeOpenPBRPrimarySplitShaderRequest(options, query, false);
    const bool shared = options.hasRTXCR && sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
    EXPECT_EQ(contOff == contQuery, shared);
    for (bool primary : {true, false}) {
        EXPECT_THROW(makeOpenPBRPrimarySplitShaderRequest(options, {}, primary), std::invalid_argument);
        EXPECT_THROW(makeOpenPBRPrimarySplitShaderRequest(options, update, primary), std::invalid_argument);
        EXPECT_THROW(makeOpenPBRPrimarySplitShaderRequest(options, multi, primary), std::invalid_argument);
    }
}

TEST_F(ShaderRequestCompileTest, HZBSPDWarmupHitsRuntimeCache)
{
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    const auto directory = uniqueShaderCacheDirectory("hzb-spd-warmup");
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str(), .outCacheHit = &hit};
    for (const char* value : {"0", "1"}) {
        SCOPED_TRACE(value);
        // VisibilityBufferPass::createShader uses no mesh capabilities for SPD.
        const SlangMacroDefine macro{kHZBSPDWaveOpsDefine, value};
        const SlangShaderDesc runtime{.moduleName = kHZBSPDModule, .entryPointName = kHZBSPDEntryPoint,
            .searchPath = PROJECT_SOURCE_DIR "/Shaders", .macroDefines = {&macro, 1}};
        const ShaderRequest expected{.module = kHZBSPDModule, .entry = kHZBSPDEntryPoint,
            .defines = {{kHZBSPDWaveOpsDefine, value}}};
        const auto warmup = std::find(catalog.begin(), catalog.end(), expected);
        ASSERT_NE(warmup, catalog.end());
        const ShaderRequestView source(*warmup);
        std::string diagnostics;
        const auto compiled = compileSlangShaderToSpirv(source.desc(), cache, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        EXPECT_FALSE(hit);
        EXPECT_TRUE(compiled->metrics.compilerExecuted);
        const auto reused = compileSlangShaderToSpirv(runtime, cache, diagnostics);
        ASSERT_TRUE(reused) << diagnostics;
        EXPECT_TRUE(hit);
        EXPECT_FALSE(reused->metrics.compilerExecuted);
        EXPECT_EQ(reused->spirv, compiled->spirv);
    }
}

TEST(ShaderRequests, OpenPBRGuideTrainingSharesThePathTraceRequest)
{
    const SlangMacroDefine update{"SHARC_UPDATE", "1"};
    const auto options = standardSceneOptions();
    const auto path = makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options, {&update, 1});
    const auto guides = makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, {&update, 1});
    EXPECT_EQ(guides, path);
    const auto catalog = builtinShaderWarmupRequests(METALLIC_RTXCR_SHADER_INCLUDE_DIR);
    EXPECT_EQ(std::count(catalog.begin(), catalog.end(), path), 1);
    EXPECT_TRUE(contains(catalog, makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options)));
    const SlangMacroDefine query{"SHARC_QUERY", "1"};
    EXPECT_TRUE(contains(catalog, makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, {&query, 1})));
}

TEST(ShaderRequests, OpenPBRGuideTrainingPreservesCustomOptionsAndDefineOrder)
{
    const SceneShaderOptions options{.customMaterials = true, .hasRTXCR = true,
        .materialInclude = "C:/MaterialPrograms", .rtxcrInclude = "C:/RTXCR"};
    const SlangMacroDefine defines[]{{"BEFORE_UPDATE", "3"}, {"SHARC_UPDATE", "1"}, {"AFTER_UPDATE", "7"}};
    const auto path = makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options, defines);
    const auto guides = makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, defines);
    EXPECT_EQ(guides, path);
    ASSERT_GE(guides.defines.size(), 3u);
    EXPECT_EQ((std::vector<std::pair<std::string, std::string>>(guides.defines.end() - 3, guides.defines.end())),
        (std::vector<std::pair<std::string, std::string>>{{"BEFORE_UPDATE", "3"}, {"SHARC_UPDATE", "1"}, {"AFTER_UPDATE", "7"}}));
}

TEST(ShaderRequests, OpenPBRGuideTrainingOnlySharesAnUnambiguousUpdateDefine)
{
    const auto options = standardSceneOptions();
    const auto ordinary = legacyOpenPBRFactoryRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options);
    for (const char* value : {"0", "01", "true"}) {
        const SlangMacroDefine update{"SHARC_UPDATE", value};
        auto expected = ordinary;
        expected.defines.emplace_back(update.name, update.value);
        EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, {&update, 1}), expected);
    }
    for (const auto& values : {std::pair{"1", "0"}, std::pair{"0", "1"}, std::pair{"1", "1"}}) {
        const SlangMacroDefine updates[]{{"SHARC_UPDATE", values.first}, {"SHARC_UPDATE", values.second}};
        auto expected = ordinary;
        expected.defines.emplace_back(updates[0].name, updates[0].value);
        expected.defines.emplace_back(updates[1].name, updates[1].value);
        EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, updates), expected);
    }
}

} // namespace

TEST(ShaderRequests, DeferredRuntimeGuidesShareCompleteDescriptors)
{
    for (bool custom : {false, true}) {
        for (bool half : {false, true}) {
            for (auto program : {SceneShaderProgram::Deferred, SceneShaderProgram::DeferredBinned}) {
                const SceneShaderOptions off{.customMaterials = custom,
                    .deferredFloat16 = half, .upscalerGuides = false,
                    .materialInclude = custom ? "C:/GuidesContractMaterials" : ""};
                auto on = off;
                on.upscalerGuides = true;
                for (int materialClass = 0; materialClass < 5; ++materialClass) {
                    const auto value = std::to_string(materialClass);
                    const SlangMacroDefine define{"MATERIAL_CLASS", value.c_str()};
                    const auto a = makeSceneShaderRequest(program, off, {&define, 1});
                    const auto c = makeSceneShaderRequest(program, on, {&define, 1});
                    EXPECT_EQ(a, c);
                    EXPECT_EQ(std::count_if(c.defines.begin(), c.defines.end(), [](const auto& item) {
                        return item.first == "METALLIC_DEFERRED_UPSCALER_GUIDES";
                    }), 0);
                }
            }
        }
    }
}

TEST(ShaderRequests, DeferredRuntimeGuidesKeepCatalogAndOtherProgramAxes)
{
    for (const auto& include : {std::string{}, std::string{"C:/RTXCR"}}) {
        const auto catalog = builtinShaderWarmupRequests(include);
        checkSceneWarmupRoots(catalog, !include.empty());
        for (const auto& request : catalog) {
            EXPECT_EQ(std::count(catalog.begin(), catalog.end(), request), 1);
        }
    }
    SceneShaderOptions off;
    auto on = off;
    on.upscalerGuides = true;
    for (auto program : {SceneShaderProgram::PathTrace, SceneShaderProgram::PathTraceGuides,
            SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides,
            SceneShaderProgram::RealtimeLighting, SceneShaderProgram::SharcClear,
            SceneShaderProgram::SharcResolve, SceneShaderProgram::OpenPBRSharcResolve}) {
        EXPECT_EQ(makeSceneShaderRequest(program, off), makeSceneShaderRequest(program, on));
    }
    const auto base = makeSceneShaderRequest(SceneShaderProgram::Deferred, off);
    auto changed = off;
    changed.deferredFloat16 = false;
    EXPECT_EQ(base == makeSceneShaderRequest(SceneShaderProgram::Deferred, changed),
        sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg);
    const SlangMacroDefine dielectric{"MATERIAL_CLASS", "1"};
    const SlangMacroDefine metallic{"MATERIAL_CLASS", "2"};
    EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, off, {&dielectric, 1}) ==
        makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, off, {&metallic, 1}),
        sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg);
}

TEST(ShaderRequests, DeferredRuntimeGuidesKeepPushAndPacketLayout)
{
    using metallic::render::builtin_pass::ScenePathTracePush;
    using metallic::render::builtin_pass::kScenePathTraceExportUpscalerGuides;
    static_assert(sizeof(ScenePathTracePush) == 80);
    static_assert(offsetof(ScenePathTracePush, deferredSettings) == 72);
    static_assert(offsetof(ScenePathTracePush, textureFeedbackEnabled) == 76);
    EXPECT_EQ(ScenePathTracePush{}.textureFeedbackEnabled, 0u);
    static_assert(sizeof(metallic::render::SceneResourceParameters) == 416);
    static_assert(kScenePathTraceExportUpscalerGuides == (1u << 26u));
    static_assert((kScenePathTraceExportUpscalerGuides & ((1u << 26u) - 1u)) == 0);
    const auto binPush = kScenePathTraceExportUpscalerGuides | 4u;
    EXPECT_EQ(binPush & 0xffffu, 4u);
    EXPECT_EQ(binPush & kScenePathTraceExportUpscalerGuides, kScenePathTraceExportUpscalerGuides);
}


TEST(ShaderRequests, DeferredRuntimeGlobalViewAndGuidePoliciesShareCompleteDescriptors)
{
    for (bool custom : {false, true}) {
        for (bool half : {false, true}) {
            for (auto program : {SceneShaderProgram::Deferred, SceneShaderProgram::DeferredBinned}) {
                const SceneShaderOptions base{.customMaterials = custom, .deferredFloat16 = half,
                    .materialInclude = custom ? "C:/GlobalViewContractMaterials" : ""};
                for (int materialClass = 0; materialClass < 5; ++materialClass) {
                    const auto value = std::to_string(materialClass);
                    const SlangMacroDefine define{"MATERIAL_CLASS", value.c_str()};
                    const auto expected = makeSceneShaderRequest(program, base, {&define, 1});
                    for (bool guides : {false, true}) {
                        auto options = base;
                        options.upscalerGuides = guides;
                        const auto actual = makeSceneShaderRequest(program, options, {&define, 1});
                        EXPECT_EQ(actual, expected);
                        EXPECT_EQ(std::count_if(actual.defines.begin(), actual.defines.end(), [](const auto& item) {
                            return item.first == "METALLIC_GLOBAL_VIEW" || item.first == "METALLIC_DEFERRED_UPSCALER_GUIDES";
                        }), 0);
                    }
                }
            }
        }
    }
}

TEST(ShaderRequests, DeferredRuntimeGlobalViewKeepsOtherAxesAndDefineOrder)
{
    const SceneShaderOptions base;
    for (auto program : {SceneShaderProgram::PathTrace, SceneShaderProgram::PathTraceGuides,
            SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides,
            SceneShaderProgram::RealtimeLighting}) {
        const auto request = makeSceneShaderRequest(program, base);
        EXPECT_EQ(std::count_if(request.defines.begin(), request.defines.end(), [](const auto& item) {
            return item.first == "METALLIC_GLOBAL_VIEW";
        }), 0);
    }
    const auto deferred = makeSceneShaderRequest(SceneShaderProgram::Deferred, base);
    auto changed = base;
    changed.customMaterials = true;
    changed.materialInclude = "C:/GlobalViewContractMaterials";
    EXPECT_NE(deferred, makeSceneShaderRequest(SceneShaderProgram::Deferred, changed));
    changed = base;
    changed.deferredFloat16 = !base.deferredFloat16;
    EXPECT_EQ(deferred == makeSceneShaderRequest(SceneShaderProgram::Deferred, changed),
        sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg);
    const SlangMacroDefine dielectric{"MATERIAL_CLASS", "1"};
    const SlangMacroDefine metallic{"MATERIAL_CLASS", "2"};
    EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, base, {&dielectric, 1}) ==
        makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, base, {&metallic, 1}),
        sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg);
    const SlangMacroDefine extra[]{{"BEFORE_CLASS", "3"}, {"MATERIAL_CLASS", "2"}, {"AFTER_CLASS", "7"}};
    const auto ordered = makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, base, extra);
    const std::vector<std::pair<std::string, std::string>> expected{
        {"METALLIC_CUSTOM_MATERIALS", "0"}, {"METALLIC_HAS_RTXCR", "0"},
        {"METALLIC_DEFERRED_LIGHT_GRID", "1"}, {"METALLIC_REALTIME_DEFERRED", "1"},
        {"METALLIC_DEFERRED_FP16", base.deferredFloat16 ? "1" : "0"},
        {"BEFORE_CLASS", "3"}, {"MATERIAL_CLASS", "2"}, {"AFTER_CLASS", "7"}};
    EXPECT_EQ(ordered.defines, expected);
}

TEST(ShaderRequests, DeferredRuntimeGlobalViewKeepsPushPacketRootAndIndependentFlags)
{
    using metallic::render::builtin_pass::ScenePathTracePush;
    using metallic::render::builtin_pass::kScenePathTraceExportUpscalerGuides;
    using metallic::render::builtin_pass::kScenePathTraceUseGlobalView;
    static_assert(sizeof(ScenePathTracePush) == 80);
    static_assert(offsetof(ScenePathTracePush, deferredSettings) == 72);
    static_assert(sizeof(metallic::render::SceneResourceParameters) == 416);
    static_assert(sizeof(metallic::render::GPUBufferSpan) == 12);
    static_assert(kScenePathTraceExportUpscalerGuides == (1u << 26u));
    static_assert(kScenePathTraceUseGlobalView == (1u << 27u));
    static_assert((kScenePathTraceUseGlobalView & kScenePathTraceExportUpscalerGuides) == 0u);
    static_assert(((kScenePathTraceUseGlobalView | kScenePathTraceExportUpscalerGuides) & 0x03ffffffu) == 0u);
    for (uint32_t flags : {0u, kScenePathTraceExportUpscalerGuides, kScenePathTraceUseGlobalView,
            kScenePathTraceExportUpscalerGuides | kScenePathTraceUseGlobalView}) {
        const auto binPush = (flags & 0xffff0000u) | 4u;
        EXPECT_EQ(binPush & 0xffffu, 4u);
        EXPECT_EQ(binPush & 0xffff0000u, flags);
    }
}

TEST(ShaderRequests, DeferredRuntimePrecisionUsesOnlyCoveredBuiltinShapes)
{
    const bool runtimePrecision = sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
    const auto check = [&](SceneShaderProgram program, std::span<const SlangMacroDefine> defines) {
        const SceneShaderOptions base{.deferredFloat16 = false};
        const auto reference = makeSceneShaderRequest(program, base, defines);
        for (bool half : {false, true}) {
            for (bool guides : {false, true}) {
                auto options = base;
                options.deferredFloat16 = half;
                options.upscalerGuides = guides;
                const auto actual = makeSceneShaderRequest(program, options, defines);
                EXPECT_EQ(actual == reference, runtimePrecision || !half);
                std::vector<std::pair<std::string, std::string>> expected{
                    {"METALLIC_CUSTOM_MATERIALS", "0"}, {"METALLIC_HAS_RTXCR", "0"},
                    {"METALLIC_DEFERRED_LIGHT_GRID", "1"}, {"METALLIC_REALTIME_DEFERRED", "1"},
                    {runtimePrecision ? "METALLIC_DEFERRED_RUNTIME_PRECISION" : "METALLIC_DEFERRED_FP16",
                        runtimePrecision || half ? "1" : "0"}};
                if (runtimePrecision && program == SceneShaderProgram::DeferredBinned) {
                    expected.emplace_back("METALLIC_DEFERRED_CLASS_SPECIALIZATION", "1");
                } else {
                    for (const auto& define : defines) { expected.emplace_back(define.name, define.value); }
                }
                EXPECT_EQ(actual.defines, expected);
                EXPECT_EQ(actual.capabilities, (std::vector<std::string>{"spvGroupNonUniformBallot"}));
                EXPECT_TRUE(actual.searchPaths.empty());
                EXPECT_EQ(deferredPrecisionSpecializationValue(program, options, defines),
                    runtimePrecision ? (half ? 1 : 0) : -1);
                const auto policy = sceneShaderSpecializationConstants(program, options, defines);
                if (!runtimePrecision) {
                    EXPECT_TRUE(policy.empty());
                } else {
                    const bool flat = program == SceneShaderProgram::Deferred;
                    ASSERT_EQ(policy.size(), flat ? 1u : 3u);
                    EXPECT_EQ(policy[flat ? 0u : 2u], (ShaderSpecializationConstant{
                        flat ? 0u : 2u, ShaderSpecializationType::Bool32, half ? 1u : 0u}));
                    EXPECT_EQ(policy.data(), sceneShaderSpecializationConstants(program, options, defines).data());
                    auto opposite = options;
                    opposite.deferredFloat16 = !half;
                    const auto other = sceneShaderSpecializationConstants(program, opposite, defines);
                    EXPECT_NE(policy.data(), other.data());
                    EXPECT_NE(std::vector<ShaderSpecializationConstant>(policy.begin(), policy.end()),
                        std::vector<ShaderSpecializationConstant>(other.begin(), other.end()));
                }
            }
        }
    };
    check(SceneShaderProgram::Deferred, {});
    for (const char* value : {"1", "2", "3", "4"}) {
        const SlangMacroDefine define{"MATERIAL_CLASS", value};
        check(SceneShaderProgram::DeferredBinned, {&define, 1});
    }
}

TEST(ShaderRequests, DeferredPrecisionOtherShapesPreserveOldStaticDefines)
{
    const std::vector<std::vector<std::pair<std::string, std::string>>> lists{
        {}, {{"MATERIAL_CLASS", "0"}}, {{"MATERIAL_CLASS", "1"}},
        {{"MATERIAL_CLASS", "2"}}, {{"MATERIAL_CLASS", "3"}}, {{"MATERIAL_CLASS", "4"}},
        {{"MATERIAL_CLASS", "METALLIC_DEFERRED_FP16"}},
        {{"BEFORE", "METALLIC_DEFERRED_FP16"}},
        {{"MATERIAL_CLASS", "(1)"}}, {{"MATERIAL_CLASS", "00"}}, {{"MATERIAL_CLASS", "0u"}},
        {{"MATERIAL_CLASS", "5"}}, {{"MATERIAL_CLASS", "-1"}},
        {{"BEFORE", "3"}, {"MATERIAL_CLASS", "1"}, {"AFTER", "7"}},
        {{"MATERIAL_CLASS", "1"}, {"MATERIAL_CLASS", "1"}},
        {{"MATERIAL_CLASS", "1"}, {"MATERIAL_CLASS", "0"}}};
    for (bool custom : {false, true}) {
        for (auto program : {SceneShaderProgram::Deferred, SceneShaderProgram::DeferredBinned}) {
            for (bool half : {false, true}) {
                const SceneShaderOptions options{.customMaterials = custom,
                    .deferredFloat16 = half, .upscalerGuides = true,
                    .materialInclude = custom ? "C:/PrecisionDependentCustomSource" : ""};
                for (const auto& list : lists) {
                    const bool literalClass = list.size() == 1 && list[0].first == "MATERIAL_CLASS" &&
                        (list[0].second == "1" || list[0].second == "2" || list[0].second == "3" || list[0].second == "4");
                    if (!custom && ((program == SceneShaderProgram::Deferred && list.empty()) ||
                        (program == SceneShaderProgram::DeferredBinned && literalClass))) { continue; }
                    std::vector<SlangMacroDefine> defines;
                    for (const auto& [name, value] : list) { defines.push_back({name.c_str(), value.c_str()}); }
                    auto expected = makeSceneShaderRequest(program, options);
                    const auto classCount = std::count_if(list.begin(), list.end(), [](const auto& item) {
                        return item.first == "MATERIAL_CLASS";
                    });
                    const bool backgroundOnly = std::find(list.begin(), list.end(),
                        std::pair<std::string, std::string>{"MATERIAL_CLASS", "0"}) != list.end();
                    const bool staticHalf = half && !(program == SceneShaderProgram::DeferredBinned && classCount == 1 && backgroundOnly);
                    expected.defines = {{"METALLIC_CUSTOM_MATERIALS", custom ? "1" : "0"}, {"METALLIC_HAS_RTXCR", "0"},
                        {"METALLIC_DEFERRED_LIGHT_GRID", "1"}, {"METALLIC_REALTIME_DEFERRED", "1"},
                        {"METALLIC_DEFERRED_FP16", staticHalf ? "1" : "0"}};
                    expected.defines.insert(expected.defines.end(), list.begin(), list.end());
                    EXPECT_EQ(makeSceneShaderRequest(program, options, defines), expected);
                    EXPECT_EQ(deferredPrecisionSpecializationValue(program, options, defines), -1);
                    EXPECT_TRUE(sceneShaderSpecializationConstants(program, options, defines).empty());
                }
            }
        }
    }
}


TEST(ShaderRequests, DeferredExplicitStaticPrecisionPreservesCompleteOrderedOverrides)
{
    const std::vector<std::vector<std::pair<std::string, std::string>>> lists{
        {{"METALLIC_DEFERRED_FP16", "0"}},
        {{"METALLIC_DEFERRED_FP16", "1"}},
        {{"BEFORE", "3"}, {"MATERIAL_CLASS", "0"}, {"METALLIC_DEFERRED_FP16", "0"}, {"AFTER", "7"}},
        {{"METALLIC_DEFERRED_FP16", "0"}, {"MATERIAL_CLASS", "0"}, {"METALLIC_DEFERRED_FP16", "0"}},
        {{"METALLIC_DEFERRED_FP16", "1"}, {"MATERIAL_CLASS", "0"}, {"METALLIC_DEFERRED_FP16", "1"}},
        {{"METALLIC_DEFERRED_FP16", "0"}, {"MATERIAL_CLASS", "0"}, {"METALLIC_DEFERRED_FP16", "1"}},
        {{"METALLIC_DEFERRED_FP16", "1"}, {"MATERIAL_CLASS", "0"}, {"METALLIC_DEFERRED_FP16", "0"}},
        {{"BEFORE", "3"}, {"METALLIC_DEFERRED_FP16", "custom-token"}, {"AFTER", "7"}}};
    for (auto program : {SceneShaderProgram::Deferred, SceneShaderProgram::DeferredBinned}) {
        for (bool half : {false, true}) {
            const SceneShaderOptions options{.customMaterials = false, .hasRTXCR = true,
                .deferredFloat16 = half, .upscalerGuides = true,
                .materialInclude = "C:/PrecisionContractMaterials", .rtxcrInclude = "C:/RTXCR"};
            for (const auto& list : lists) {
                std::vector<SlangMacroDefine> defines;
                for (const auto& [name, value] : list) { defines.push_back({name.c_str(), value.c_str()}); }
                const auto actual = makeSceneShaderRequest(program, options, defines);
                auto expected = makeSceneShaderRequest(program, options);
                expected.defines = {{"METALLIC_CUSTOM_MATERIALS", "0"}, {"METALLIC_HAS_RTXCR", "0"},
                    {"METALLIC_DEFERRED_LIGHT_GRID", "1"}, {"METALLIC_REALTIME_DEFERRED", "1"},
                    {"METALLIC_DEFERRED_FP16", half ? "1" : "0"}};
                expected.defines.insert(expected.defines.end(), list.begin(), list.end());
                EXPECT_EQ(actual, expected);
                EXPECT_EQ(deferredPrecisionSpecializationValue(program, options, defines), -1);
                EXPECT_TRUE(sceneShaderSpecializationConstants(program, options, defines).empty());
            }
        }
    }
}

TEST(ShaderRequests, DeferredRuntimePrecisionMacroIsFactoryOwned)
{
    const std::vector<std::vector<std::pair<std::string, std::string>>> lists{
        {{"METALLIC_DEFERRED_RUNTIME_PRECISION", "0"}},
        {{"METALLIC_DEFERRED_RUNTIME_PRECISION", "1"}},
        {{"METALLIC_DEFERRED_RUNTIME_PRECISION", ""}},
        {{"METALLIC_DEFERRED_FP16", "0"}, {"METALLIC_DEFERRED_RUNTIME_PRECISION", "1"}},
        {{"METALLIC_DEFERRED_RUNTIME_PRECISION", "0"}, {"METALLIC_DEFERRED_RUNTIME_PRECISION", "1"}}};
    const SceneShaderOptions options;
    for (const auto& list : lists) {
        std::vector<SlangMacroDefine> defines;
        for (const auto& [name, value] : list) { defines.push_back({name.c_str(), value.c_str()}); }
        for (auto program : {SceneShaderProgram::Deferred, SceneShaderProgram::DeferredBinned}) {
            EXPECT_EQ(deferredPrecisionSpecializationValue(program, options, defines), -1);
            EXPECT_TRUE(sceneShaderSpecializationConstants(program, options, defines).empty());
            EXPECT_THROW(makeSceneShaderRequest(program, options, defines), std::invalid_argument);
        }
        for (auto program : {SceneShaderProgram::PathTrace, SceneShaderProgram::RealtimeLighting}) {
            auto expected = makeSceneShaderRequest(program, options);
            expected.defines.insert(expected.defines.end(), list.begin(), list.end());
            EXPECT_EQ(makeSceneShaderRequest(program, options, defines), expected);
        }
    }
}

TEST(ShaderRequests, DeferredStochasticFilteringCompileTimeMacroFollowsMaterialScope)
{
    const SceneShaderOptions base;
    auto stf = base;
    stf.deferredStochasticFiltering = true;
    const SlangMacroDefine bg{"MATERIAL_CLASS", "0"};
    const SlangMacroDefine dielectric{"MATERIAL_CLASS", "1"};
    const SlangMacroDefine bgOverride[]{bg, {"METALLIC_DEFERRED_STOCHASTIC_FILTERING", "1"}};

    // Default off emits no extra macro; non-deferred programs ignore the Deferred gate.
    for (auto program : {SceneShaderProgram::PathTrace, SceneShaderProgram::OpenPBRPathTrace,
            SceneShaderProgram::RealtimeLighting}) {
        EXPECT_EQ(makeSceneShaderRequest(program, base), makeSceneShaderRequest(program, stf));
    }

    // Background-only class zero skips STF unless explicitly requested.
    EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, base, {&bg, 1}),
        makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, stf, {&bg, 1}));
    const auto explicitBg = makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, stf, bgOverride);
    EXPECT_EQ(std::count(explicitBg.defines.begin(), explicitBg.defines.end(),
        std::pair<std::string, std::string>{"METALLIC_DEFERRED_STOCHASTIC_FILTERING", "1"}), 2);

    // Deferred flat and material classes keep closed specialization IDs with the macro appended.
    for (const auto& [program, extra] : {
            std::pair{SceneShaderProgram::Deferred, std::vector<SlangMacroDefine>{}},
            std::pair{SceneShaderProgram::DeferredBinned, std::vector<SlangMacroDefine>{dielectric}}}) {
        const auto enabled = makeSceneShaderRequest(program, stf, extra);
        EXPECT_NE(enabled, makeSceneShaderRequest(program, base, extra));
        EXPECT_EQ(std::count(enabled.defines.begin(), enabled.defines.end(),
            std::pair<std::string, std::string>{"METALLIC_DEFERRED_STOCHASTIC_FILTERING", "1"}), 1);
        EXPECT_EQ(sceneShaderSpecializationConstants(program, stf, extra).size(),
            sceneShaderSpecializationConstants(program, base, extra).size());
    }
}

TEST(TerrainVirtualTextureResidency, FillsRequestedPagesWithinBudget)
{
    using namespace metallic::render::builtin_pass;
    using Residency = TerrainVirtualTextureResidency;
    const auto pinned = planTerrainVirtualTextureUpdate({}, {}, Residency::kPinnedPageCount);
    ASSERT_TRUE(pinned);
    constexpr uint32_t firstPage = Residency::mipOffset(3);
    const std::array requested{firstPage, firstPage + 1, firstPage + 2, firstPage + 3, firstPage + 4, firstPage + 5};
    const std::array demand{
        TerrainVirtualTextureDemand{requested[5], 1},
        TerrainVirtualTextureDemand{requested[0], 6},
        TerrainVirtualTextureDemand{requested[4], 2},
        TerrainVirtualTextureDemand{requested[2], 4},
        TerrainVirtualTextureDemand{requested[3], 3},
        TerrainVirtualTextureDemand{requested[1], 5},
    };

    const auto first = planTerrainVirtualTextureUpdate(pinned->residency, demand, Residency::kDefaultPageBudget);
    ASSERT_TRUE(first);
    ASSERT_EQ(first->writeCount, 4u);
    for (uint32_t slot = 0; slot < first->writeCount; ++slot) {
        EXPECT_EQ(first->writes[slot].virtualPage, requested[slot]);
        EXPECT_EQ(first->writes[slot].physicalSlot, Residency::kPinnedPageCount + slot);
        EXPECT_EQ(first->residency.virtualToSlot[requested[slot]], Residency::kPinnedPageCount + slot + 1);
        EXPECT_EQ(pinned->residency.virtualToSlot[requested[slot]], 0u);
    }
    EXPECT_EQ(first->residency.virtualToSlot[requested[4]], 0u);
    EXPECT_EQ(first->residency.virtualToSlot[requested[5]], 0u);
    EXPECT_FALSE(planTerrainVirtualTextureUpdate(first->residency, demand, 0));

    const auto second = planTerrainVirtualTextureUpdate(first->residency, demand, 4);
    ASSERT_TRUE(second);
    EXPECT_EQ(second->writeCount, 2u);
    EXPECT_EQ(second->residency.virtualToSlot[requested[4]], Residency::kPinnedPageCount + 5);
    EXPECT_EQ(second->residency.virtualToSlot[requested[5]], Residency::kPinnedPageCount + 6);
    EXPECT_FALSE(planTerrainVirtualTextureUpdate(second->residency, demand, 4));
    EXPECT_FALSE(planTerrainVirtualTextureUpdate(second->residency, {}, 4));
}

TEST(TerrainVirtualTextureResidency, KeepsEqualDemandResidentsAndDefersReuseUntilRetired)
{
    using namespace metallic::render::builtin_pass;
    using Residency = TerrainVirtualTextureResidency;
    constexpr uint32_t capacity = Residency::kStreamedSlotCount;
    std::array<TerrainVirtualTextureDemand, capacity + 1> demand;
    for (uint32_t i = 0; i < capacity; ++i) { demand[i] = {64 + i, 7}; }
    const auto full = planTerrainVirtualTextureUpdate({}, std::span(demand).first(capacity), Residency::kPhysicalSlotCount);
    ASSERT_TRUE(full);
    ASSERT_EQ(full->writeCount, Residency::kPhysicalSlotCount);

    demand.back() = {0, 7};
    EXPECT_FALSE(planTerrainVirtualTextureUpdate(full->residency, demand, 4));

    demand[4] = {403, 9};
    demand[0].count = 1;
    constexpr uint32_t firstVictim = Residency::kPinnedPageCount + 4;
    constexpr uint32_t secondVictim = Residency::kPinnedPageCount;
    TerrainVirtualTextureProtectedSlots inFlight;
    inFlight.set();
    const auto unmapFirst = planTerrainVirtualTextureUpdate(full->residency, demand, 1, inFlight);
    ASSERT_TRUE(unmapFirst);
    EXPECT_EQ(unmapFirst->writeCount, 0u);
    EXPECT_EQ(unmapFirst->evictedSlots, TerrainVirtualTextureProtectedSlots{}.set(firstVictim));
    EXPECT_EQ(unmapFirst->residency.virtualToSlot[68], 0u);
    EXPECT_EQ(full->residency.virtualToSlot[68], firstVictim + 1);
    EXPECT_FALSE(planTerrainVirtualTextureUpdate(unmapFirst->residency, demand, 1, inFlight));

    inFlight.reset(firstVictim);
    const auto first = planTerrainVirtualTextureUpdate(unmapFirst->residency, demand, 1, inFlight);
    ASSERT_TRUE(first);
    ASSERT_EQ(first->writeCount, 1u);
    EXPECT_TRUE(first->evictedSlots.none());
    EXPECT_EQ(first->writes[0].virtualPage, 403u);
    EXPECT_EQ(first->writes[0].physicalSlot, firstVictim);
    EXPECT_EQ(first->residency.virtualToSlot[403], firstVictim + 1);

    const auto unmapSecond = planTerrainVirtualTextureUpdate(first->residency, demand, 1, inFlight);
    ASSERT_TRUE(unmapSecond);
    EXPECT_EQ(unmapSecond->writeCount, 0u);
    EXPECT_EQ(unmapSecond->evictedSlots, TerrainVirtualTextureProtectedSlots{}.set(secondVictim));
    inFlight.reset(secondVictim);
    const auto second = planTerrainVirtualTextureUpdate(unmapSecond->residency, demand, 1, inFlight);
    ASSERT_TRUE(second);
    ASSERT_EQ(second->writeCount, 1u);
    EXPECT_EQ(second->writes[0].virtualPage, 0u);
    EXPECT_EQ(second->writes[0].physicalSlot, secondVictim);
    EXPECT_EQ(second->residency.virtualToSlot[64], 0u);
    EXPECT_FALSE(planTerrainVirtualTextureUpdate(second->residency, demand, 4));
}

TEST(TerrainVirtualTextureResidency, AcceptsFullUnorderedFeedback)
{
    using namespace metallic::render::builtin_pass;
    constexpr uint32_t pageCount = TerrainVirtualTextureResidency::kVirtualPageCount;
    std::array<TerrainVirtualTextureDemand, pageCount> demand;
    for (uint32_t i = 0; i < pageCount; ++i) { demand[i] = {pageCount - 1 - i, 1}; }
    demand.back().count = UINT32_MAX;
    demand.front().count = UINT32_MAX - 1;

    const auto pinned = planTerrainVirtualTextureUpdate({}, {}, TerrainVirtualTextureResidency::kPinnedPageCount);
    ASSERT_TRUE(pinned);
    const auto update = planTerrainVirtualTextureUpdate(pinned->residency, demand, 4);
    ASSERT_TRUE(update);
    ASSERT_EQ(update->writeCount, 4u);
    using Residency = TerrainVirtualTextureResidency;
    EXPECT_EQ(update->writes[0].virtualPage, Residency::mipOffset(1));
    EXPECT_EQ(update->writes[1].virtualPage, 0u);
    EXPECT_EQ(update->writes[2].virtualPage, Residency::mipOffset(3));
    EXPECT_EQ(update->writes[3].virtualPage, Residency::mipOffset(3) + 1);
}

TEST(TerrainVirtualTextureResidency, RanksMissingParentsByChildCoverageWithoutCountingDirectFeedbackTwice)
{
    using namespace metallic::render::builtin_pass;
    using Residency = TerrainVirtualTextureResidency;
    constexpr uint32_t sharedParent = Residency::parentPage(0);
    constexpr uint32_t otherParent = Residency::parentPage(2);
    constexpr uint32_t broadCoarsePage = Residency::mipOffset(3) + 6;
    const auto pinned = planTerrainVirtualTextureUpdate({}, {}, Residency::kPinnedPageCount);
    ASSERT_TRUE(pinned);

    const std::array demand{
        TerrainVirtualTextureDemand{2, 4},
        TerrainVirtualTextureDemand{sharedParent, 3},
        TerrainVirtualTextureDemand{0, 5},
        TerrainVirtualTextureDemand{1, 6},
        TerrainVirtualTextureDemand{broadCoarsePage, 12},
    };
    const auto first = planTerrainVirtualTextureUpdate(pinned->residency, demand, 4);
    ASSERT_TRUE(first);
    ASSERT_EQ(first->writeCount, 4u);
    // The shared parent covers 11 visible samples. Its own count can overlap
    // those samples, so the distinct coarse page with 12 still wins.
    EXPECT_EQ(first->writes[0].virtualPage, broadCoarsePage);
    EXPECT_EQ(first->writes[1].virtualPage, sharedParent);
    EXPECT_EQ(first->writes[2].virtualPage, 1u);
    EXPECT_EQ(first->writes[3].virtualPage, 0u);
    const auto second = planTerrainVirtualTextureUpdate(first->residency, demand, 4);
    ASSERT_TRUE(second);
    ASSERT_EQ(second->writeCount, 2u);
    EXPECT_EQ(second->writes[0].virtualPage, otherParent);
    EXPECT_EQ(second->writes[1].virtualPage, 2u);
    EXPECT_FALSE(planTerrainVirtualTextureUpdate(second->residency, demand, 4));
}

TEST(TerrainVirtualTextureResidency, PinsCoarsePagesAndResolvesEveryPageWithNoFeedback)
{
    using namespace metallic::render::builtin_pass;
    using Residency = TerrainVirtualTextureResidency;
    const std::array offsets{0u, 1024u, 1280u, 1344u, 1360u, 1364u};
    for (uint32_t mip = 0; mip < offsets.size(); ++mip) {
        EXPECT_EQ(Residency::mipOffset(mip), offsets[mip]);
        EXPECT_EQ(Residency::pageMip(offsets[mip]), mip);
    }
    EXPECT_EQ(Residency::kVirtualPageCount, 1365u);
    EXPECT_FALSE(planTerrainVirtualTextureUpdate({}, {}, 0));
    const auto root = planTerrainVirtualTextureUpdate({}, {}, 1);
    ASSERT_TRUE(root);
    ASSERT_EQ(root->writeCount, 1u);
    EXPECT_EQ(root->writes[0].virtualPage, Residency::kRootPage);
    EXPECT_TRUE(std::ranges::all_of(root->resolvedPageTable, [](uint32_t packed) { return packed == 0x501u; }));

    const auto coarse = planTerrainVirtualTextureUpdate(root->residency, {}, 2);
    ASSERT_TRUE(coarse);
    ASSERT_EQ(coarse->writeCount, 2u);
    EXPECT_EQ(coarse->writes[0].virtualPage, offsets[4]);
    EXPECT_EQ(coarse->writes[1].virtualPage, offsets[4] + 1);
    EXPECT_EQ(coarse->resolvedPageTable[0], 0x402u);
    EXPECT_EQ(coarse->resolvedPageTable[31], 0x403u);
    EXPECT_EQ(coarse->resolvedPageTable[32 * 31], 0x501u);
    EXPECT_EQ(coarse->residency.virtualToSlot[0], 0u);
    EXPECT_EQ(coarse->resolvedPageTable[Residency::kRootPage], 0x501u);

    const auto complete = planTerrainVirtualTextureUpdate(coarse->residency, {}, 4);
    ASSERT_TRUE(complete);
    ASSERT_EQ(complete->writeCount, 2u);
    EXPECT_EQ(complete->resolvedPageTable[32 * 31], 0x404u);
    EXPECT_EQ(complete->resolvedPageTable[32 * 32 - 1], 0x405u);
    EXPECT_FALSE(planTerrainVirtualTextureUpdate(complete->residency, {}, 4));
}

TEST(TerrainVirtualTextureResidency, ReplacesEvictedAncestorInDescendantEntries)
{
    using namespace metallic::render::builtin_pass;
    using Residency = TerrainVirtualTextureResidency;
    constexpr uint32_t ancestor = Residency::mipOffset(1) + 16 * 3 + 2;
    constexpr uint32_t descendant = 32 * 7 + 5;
    const auto pinned = planTerrainVirtualTextureUpdate({}, {}, Residency::kPinnedPageCount);
    ASSERT_TRUE(pinned);
    TerrainVirtualTextureUpdate initial{.residency = pinned->residency};
    initial.residency.virtualToSlot[ancestor] = Residency::kPinnedPageCount + 1;
    terrain_virtual_texture::resolveTerrainVirtualTexturePageTable(initial);
    EXPECT_EQ(initial.resolvedPageTable[ancestor], 0x106u);
    EXPECT_EQ(initial.resolvedPageTable[descendant], 0x106u);
    EXPECT_EQ(initial.resolvedPageTable[descendant + 1], 0x402u);
    EXPECT_EQ(initial.residency.virtualToSlot[descendant], 0u);

    auto full = initial.residency;
    std::array<TerrainVirtualTextureDemand, Residency::kStreamedSlotCount> nextDemand;
    nextDemand[0] = {500, 2};
    for (uint32_t i = 1; i < nextDemand.size(); ++i) {
        nextDemand[i] = {500 + i, 1};
        full.virtualToSlot[500 + i] = Residency::kPinnedPageCount + i + 1;
    }
    const auto evicted = planTerrainVirtualTextureUpdate(full, nextDemand, 1);
    ASSERT_TRUE(evicted);
    EXPECT_EQ(evicted->writeCount, 0u);
    EXPECT_EQ(evicted->evictedSlots, TerrainVirtualTextureProtectedSlots{}.set(Residency::kPinnedPageCount));
    EXPECT_EQ(evicted->residency.virtualToSlot[ancestor], 0u);
    EXPECT_EQ(evicted->resolvedPageTable[ancestor], 0x402u);
    EXPECT_EQ(evicted->resolvedPageTable[descendant], 0x402u);
    EXPECT_EQ(evicted->residency.virtualToSlot[500], 0u);
    for (uint32_t page = Residency::kFirstPinnedPage; page < Residency::kVirtualPageCount; ++page) {
        EXPECT_EQ(evicted->residency.virtualToSlot[page], initial.residency.virtualToSlot[page]);
    }
}

TEST(TerrainVirtualTextureJobs, UsesInlinePlanningWithoutWorkers)
{
    using namespace metallic::render::builtin_pass;
    ASSERT_EQ(metallic::task::tryGetTaskSystem(), nullptr);
    const std::array demand{
        TerrainVirtualTextureDemand{17, 3},
        TerrainVirtualTextureDemand{9, 8},
    };
    const auto noBudget = scheduleTerrainVirtualTexturePlan({}, demand, 0);
    ASSERT_TRUE(noBudget);
    EXPECT_FALSE(*noBudget);

    auto job = scheduleTerrainVirtualTexturePlan({}, demand, 1);
    ASSERT_TRUE(job && *job);
    EXPECT_TRUE((*job)->isComplete());
    EXPECT_EQ((*job)->partitionCount(), 0u);
    const auto result = (*job)->takeResult();
    ASSERT_TRUE(result && *result);
    ASSERT_EQ((*result)->writeCount, 1u);
    EXPECT_EQ((*result)->writes[0].virtualPage, TerrainVirtualTextureResidency::kRootPage);
    EXPECT_EQ((*result)->writes[0].physicalSlot, 0u);
    EXPECT_EQ((*result)->resolvedPageTable[9], 0x501u);
}

TEST(TerrainVirtualTextureJobs, WorkerPartitionsMatchSerialEviction)
{
    using namespace metallic::render::builtin_pass;
    using namespace metallic::task;
    using Residency = TerrainVirtualTextureResidency;
    ASSERT_TRUE(initializeTaskSystem({.workerCount = 4}));
    struct TaskSystemScope {
        ~TaskSystemScope() { shutdownTaskSystem(); }
    } taskSystemScope;

    const auto pinned = planTerrainVirtualTextureUpdate({}, {}, Residency::kPinnedPageCount);
    ASSERT_TRUE(pinned);
    auto current = pinned->residency;
    for (uint32_t slot = Residency::kPinnedPageCount; slot < Residency::kPhysicalSlotCount; ++slot) {
        current.virtualToSlot[2 * slot] = slot + 1;
    }
    const std::array residentDemand{TerrainVirtualTextureDemand{2 * Residency::kPinnedPageCount, 5}};
    const auto idle = scheduleTerrainVirtualTexturePlan(current, residentDemand, 4);
    ASSERT_TRUE(idle);
    EXPECT_FALSE(*idle);

    // Include more requests than atlas slots and repeat priorities across
    // partitions so both the tie-break and victim choice affect the result.
    std::array<TerrainVirtualTextureDemand, 389> demand;
    for (uint32_t i = 0; i < demand.size(); ++i) {
        demand[(i * 149u) % demand.size()] = {(i * 97u) % Residency::kVirtualPageCount, (i % 19u) + 1u};
    }
    TerrainVirtualTextureProtectedSlots inFlight;
    inFlight.set(Residency::kPhysicalSlotCount - 1);
    for (uint32_t slot = Residency::kPhysicalSlotCount - 3; slot < Residency::kPhysicalSlotCount; ++slot) {
        current.virtualToSlot[2 * slot] = 0;
    }
    const auto expected = planTerrainVirtualTextureUpdate(current, demand, 4, inFlight);
    ASSERT_TRUE(expected);
    ASSERT_EQ(expected->writeCount, 2u);
    ASSERT_EQ(expected->evictedSlots.count(), 1u);
    auto job = scheduleTerrainVirtualTexturePlan(current, demand, 4, inFlight);
    ASSERT_TRUE(job && *job);
    EXPECT_EQ((*job)->partitionCount(), 4u);
    current.virtualToSlot.fill(0);
    demand.fill({});
    inFlight.reset();

    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!(*job)->isComplete() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_TRUE((*job)->isComplete());
    const auto result = (*job)->takeResult();
    ASSERT_TRUE(result && *result);
    ASSERT_EQ((*result)->writeCount, expected->writeCount);
    EXPECT_EQ((*result)->evictedSlots, expected->evictedSlots);
    EXPECT_EQ((*result)->residency.virtualToSlot, expected->residency.virtualToSlot);
    EXPECT_EQ((*result)->resolvedPageTable, expected->resolvedPageTable);
    for (uint32_t i = 0; i < (*result)->writeCount; ++i) {
        EXPECT_EQ((*result)->writes[i].virtualPage, expected->writes[i].virtualPage);
        EXPECT_EQ((*result)->writes[i].physicalSlot, expected->writes[i].physicalSlot);
    }
}

TEST(ShaderRequests, TerrainVirtualTextureUsesOnlyDeterministicDeferredShaderRequests)
{
    static_assert(sizeof(SceneRealtimeResourceParameters) == 624);
    static_assert(offsetof(SceneRealtimeResourceParameters, atmosphereWorldShadowFaces) == 452);
    static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTTable) == 456);
    static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTHeightfield) == 460);
    static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTColor) == 472);
    static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTNormalRoughness) == 476);
    static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTColorWrite) == 480);
    static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTNormalRoughnessWrite) == 484);
    static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTColorBlocks) == 488);
    static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTNormalRoughnessBlocks) == 492);
    static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTFeedback) == 496);
    static_assert(offsetof(SceneRealtimeResourceParameters, terrainVTFeedbackReadback) == 500);
    static_assert(offsetof(SceneRealtimeResourceParameters, toonSurfaceMask) == 544);
    static_assert(offsetof(SceneRealtimeResourceParameters, toonOverlayVisibility) == 548);
    static_assert(offsetof(SceneRealtimeResourceParameters, toonOverlayDepth) == 552);
    static_assert(offsetof(SceneRealtimeResourceParameters, toonOverlayLayer) == 556);
    static_assert(offsetof(SceneRealtimeResourceParameters, streamSkinInstances) == 560);
    static_assert(offsetof(SceneRealtimeResourceParameters, streamSkinBones) == 564);
    static_assert(offsetof(SceneRealtimeResourceParameters, streamSkinWeights) == 568);
    static_assert(offsetof(SceneRealtimeResourceParameters, streamSkinPageTable) == 572);
    static_assert(offsetof(SceneRealtimeResourceParameters, streamAssemblyTransforms) == 576);
    static_assert(offsetof(SceneRealtimeResourceParameters, streamVoxelVisibleBricks) == 580);
    static_assert(offsetof(SceneRealtimeResourceParameters, streamVoxelClusters) == 584);
    static_assert(offsetof(SceneRealtimeResourceParameters, streamVoxelBricks) == 588);
    static_assert(offsetof(SceneRealtimeResourceParameters, streamVoxelAttributes) == 592);
    static_assert(offsetof(SceneRealtimeResourceParameters, streamVoxelInstances) == 596);
    static_assert(offsetof(SceneRealtimeResourceParameters, streamVoxelDynamicInstances) == 600);
    static_assert(offsetof(SceneRealtimeResourceParameters, streamRecomputeClusterOffsets) == 604);
    static_assert(offsetof(SceneRealtimeResourceParameters, streamRecomputeNormals) == 608);

    const SceneShaderOptions base;
    auto vt = base;
    vt.terrainVirtualTexture = true;
    auto stochastic = base;
    stochastic.deferredStochasticFiltering = true;
    auto stochasticVT = stochastic;
    stochasticVT.terrainVirtualTexture = true;
    const SlangMacroDefine background{"MATERIAL_CLASS", "0"};
    const SlangMacroDefine dielectric{"MATERIAL_CLASS", "1"};
    for (const auto& [program, extra] : {
            std::pair{SceneShaderProgram::Deferred, std::vector<SlangMacroDefine>{}},
            std::pair{SceneShaderProgram::DeferredBinned, std::vector<SlangMacroDefine>{dielectric}}}) {
        const auto baseline = makeSceneShaderRequest(program, base, extra);
        const auto enabled = makeSceneShaderRequest(program, vt, extra);
        const std::pair<std::string, std::string> define{"METALLIC_TERRAIN_VT", "1"};
        EXPECT_EQ(std::count(baseline.defines.begin(), baseline.defines.end(), define), 0);
        EXPECT_EQ(std::count(enabled.defines.begin(), enabled.defines.end(), define), 1);
        EXPECT_EQ(makeSceneShaderRequest(program, stochasticVT, extra), makeSceneShaderRequest(program, stochastic, extra));
    }
    EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, vt, {&background, 1}),
        makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, base, {&background, 1}));
    for (auto program : {SceneShaderProgram::PathTrace, SceneShaderProgram::PathTraceGuides,
            SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides,
            SceneShaderProgram::RealtimeLighting, SceneShaderProgram::SharcClear, SceneShaderProgram::SharcResolve,
            SceneShaderProgram::OpenPBRSharcResolve}) {
        EXPECT_EQ(makeSceneShaderRequest(program, vt), makeSceneShaderRequest(program, base));
    }
}

TEST(ShaderRequests, DeferredRuntimePrecisionKeepsPushPacketRootAndAllHighFlags)
{
    using metallic::render::builtin_pass::ScenePathTracePush;
    using metallic::render::builtin_pass::kScenePathTraceExportUpscalerGuides;
    using metallic::render::builtin_pass::kScenePathTraceUseGlobalView;
    using metallic::render::builtin_pass::kScenePathTraceUseFP16Precision;
    static_assert(sizeof(ScenePathTracePush) == 80);
    static_assert(offsetof(ScenePathTracePush, deferredSettings) == 72);
    static_assert(sizeof(metallic::render::SceneResourceParameters) == 416);
    static_assert(sizeof(metallic::render::GPUBufferSpan) == 12);
    static_assert(kScenePathTraceExportUpscalerGuides == (1u << 26u));
    static_assert(kScenePathTraceUseGlobalView == (1u << 27u));
    static_assert(kScenePathTraceUseFP16Precision == (1u << 28u));
    static_assert((kScenePathTraceUseFP16Precision &
        (0x03ffffffu | kScenePathTraceExportUpscalerGuides | kScenePathTraceUseGlobalView)) == 0u);
    for (uint32_t policies = 0; policies < 8; ++policies) {
        const uint32_t flags = ((policies & 1u) ? kScenePathTraceExportUpscalerGuides : 0u) |
            ((policies & 2u) ? kScenePathTraceUseGlobalView : 0u) |
            ((policies & 4u) ? kScenePathTraceUseFP16Precision : 0u);
        for (uint32_t samples : {0u, 1u, 2u, 31u}) {
            for (uint32_t depth : {0u, 1u, 8u, 31u}) {
                const auto pushFlags = flags | (samples << 16u) | (depth << 21u);
                for (uint32_t bin : {0u, 4u, 65535u}) {
                    const auto binPush = (pushFlags & 0xffff0000u) | bin;
                    EXPECT_EQ(binPush & 0xffffu, bin);
                    EXPECT_EQ(binPush & 0xffff0000u, pushFlags);
                    EXPECT_EQ((binPush >> 16u) & 31u, samples);
                    EXPECT_EQ((binPush >> 21u) & 31u, depth);
                    EXPECT_EQ(binPush & kScenePathTraceUseFP16Precision, flags & kScenePathTraceUseFP16Precision);
                }
            }
        }
    }
}



TEST(ShaderRequests, DeferredClassSpecializationSharesSourceAndKeepsDistinctNativePolicies)
{
    const bool enabled = sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
    const uint32_t expectedMetalness[] = {0u, 1u, 0xffffffffu, 0xffffffffu};
    const uint32_t expectedOpaque[] = {1u, 1u, 1u, 0u};
    std::vector<ShaderRequest> sources;
    std::vector<std::vector<ShaderSpecializationConstant>> policies;
    std::vector<std::vector<ShaderSpecializationConstant>> precisionPolicies;
    for (uint32_t materialClass = 1; materialClass <= 4; ++materialClass) {
        const auto value = std::to_string(materialClass);
        const SlangMacroDefine define{"MATERIAL_CLASS", value.c_str()};
        const SceneShaderOptions base;
        sources.push_back(makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, base, {&define, 1}));
        const auto policy = sceneShaderSpecializationConstants(SceneShaderProgram::DeferredBinned, base, {&define, 1});
        policies.emplace_back(policy.begin(), policy.end());
        if (enabled) {
            ASSERT_EQ(policy.size(), 3u);
            EXPECT_EQ(policy[0].id, 0u);
            EXPECT_EQ(policy[0].type, ShaderSpecializationType::Int32);
            EXPECT_EQ(policy[0].bits, expectedMetalness[materialClass - 1]);
            EXPECT_EQ(policy[1].id, 1u);
            EXPECT_EQ(policy[1].type, ShaderSpecializationType::Bool32);
            EXPECT_EQ(policy[1].bits, expectedOpaque[materialClass - 1]);
            EXPECT_EQ(policy[2], (ShaderSpecializationConstant{2, ShaderSpecializationType::Bool32, 1}));
        } else {
            EXPECT_TRUE(policy.empty());
        }
        for (bool half : {false, true}) {
            for (bool guides : {false, true}) {
                auto options = base;
                options.deferredFloat16 = half;
                options.upscalerGuides = guides;
                const auto other = sceneShaderSpecializationConstants(SceneShaderProgram::DeferredBinned, options, {&define, 1});
                auto expected = policies.back();
                if (enabled) { expected[2].bits = half ? 1u : 0u; }
                EXPECT_EQ(std::vector<ShaderSpecializationConstant>(other.begin(), other.end()), expected);
                if (enabled) {
                    EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, options, {&define, 1}), sources.back());
                    EXPECT_EQ(other.data(), sceneShaderSpecializationConstants(
                        SceneShaderProgram::DeferredBinned, options, {&define, 1}).data());
                    EXPECT_EQ(other.data() == policy.data(), half);
                    if (!guides) { precisionPolicies.emplace_back(other.begin(), other.end()); }
                }
            }
        }
    }
    for (size_t i = 0; i < sources.size(); ++i) {
        for (size_t j = i + 1; j < sources.size(); ++j) {
            EXPECT_EQ(sources[i] == sources[j], enabled);
            if (enabled) { EXPECT_NE(policies[i], policies[j]); }
        }
    }
    if (enabled) {
        ASSERT_EQ(precisionPolicies.size(), 8u);
        for (size_t i = 0; i < precisionPolicies.size(); ++i) {
            for (size_t j = i + 1; j < precisionPolicies.size(); ++j) {
                EXPECT_NE(precisionPolicies[i], precisionPolicies[j]);
            }
        }
    }
}

TEST(ShaderRequests, DeferredClassSpecializationPreservesUncoveredSourceShapes)
{
    const std::vector<std::vector<std::pair<std::string, std::string>>> lists{
        {}, {{"MATERIAL_CLASS", "0"}}, {{"MATERIAL_CLASS", "5"}}, {{"MATERIAL_CLASS", "-1"}},
        {{"MATERIAL_CLASS", "(1)"}}, {{"MATERIAL_CLASS", "01"}}, {{"MATERIAL_CLASS", "1u"}},
        {{"MATERIAL_CLASS", "1"}, {"MATERIAL_CLASS", "1"}},
        {{"MATERIAL_CLASS", "4"}, {"MATERIAL_PROGRAM_ID", "37"}},
        {{"BEFORE", "2"}, {"MATERIAL_CLASS", "1"}, {"AFTER", "3"}},
        {{"MATERIAL_CLASS", "1"}, {"METALLIC_DEFERRED_FP16", "0"}}};
    for (const auto& list : lists) {
        std::vector<SlangMacroDefine> defines;
        for (const auto& [key, value] : list) { defines.push_back({key.c_str(), value.c_str()}); }
        for (auto program : {SceneShaderProgram::DeferredBinned, SceneShaderProgram::Deferred,
                SceneShaderProgram::PathTrace, SceneShaderProgram::OpenPBRPathTraceGuides}) {
            for (bool custom : {false, true}) {
                const SceneShaderOptions options{.customMaterials = custom, .materialInclude = custom ? "C:/CustomMaterials" : ""};
                const auto policy = sceneShaderSpecializationConstants(program, options, defines);
                if (program == SceneShaderProgram::Deferred && !custom && list.empty() &&
                    sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg) {
                    ASSERT_EQ(policy.size(), 1u);
                    EXPECT_EQ(policy[0], (ShaderSpecializationConstant{0, ShaderSpecializationType::Bool32, 1}));
                } else {
                    EXPECT_TRUE(policy.empty());
                }
                const auto request = makeSceneShaderRequest(program, options, defines);
                EXPECT_EQ(std::count_if(request.defines.begin(), request.defines.end(), [](const auto& d) {
                    return d.first == "METALLIC_DEFERRED_CLASS_SPECIALIZATION";
                }), 0);
            }
        }
    }
    const SlangMacroDefine literal{"MATERIAL_CLASS", "1"};
    const SceneShaderOptions custom{.customMaterials = true, .materialInclude = "C:/CustomMaterials"};
    EXPECT_TRUE(sceneShaderSpecializationConstants(SceneShaderProgram::DeferredBinned, custom, {&literal, 1}).empty());
    EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::DeferredBinned, custom, {&literal, 1}).defines.back(),
        (std::pair<std::string, std::string>{"MATERIAL_CLASS", "1"}));
}

TEST(ShaderRequests, DeferredClassSpecializationMarkerIsFactoryOwned)
{
    for (const char* value : {"0", "1", "", "2"}) {
        const SlangMacroDefine marker{"METALLIC_DEFERRED_CLASS_SPECIALIZATION", value};
        for (auto program : {SceneShaderProgram::Deferred, SceneShaderProgram::DeferredBinned}) {
            EXPECT_EQ(deferredPrecisionSpecializationValue(program, {}, {&marker, 1}), -1);
            EXPECT_TRUE(sceneShaderSpecializationConstants(program, {}, {&marker, 1}).empty());
            EXPECT_THROW(makeSceneShaderRequest(program, {}, {&marker, 1}), std::invalid_argument);
        }
    }
}


TEST(ShaderRequests, OpenPBRCacheQuerySharesOnlySourceAndKeepsDistinctNativePolicies)
{
    const bool enabled = sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
    const SceneShaderOptions options{.hasRTXCR = true, .rtxcrInclude = "C:/RTXCR"};
    const SlangMacroDefine query{"SHARC_QUERY", "1"};
    for (auto program : {SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides}) {
        const auto off = makeSceneShaderRequest(program, options);
        const auto on = makeSceneShaderRequest(program, options, {&query, 1});
        EXPECT_EQ(off == on, enabled);
        auto expected = legacyOpenPBRFactoryRequest(enabled ? SceneShaderProgram::OpenPBRPathTrace : program,
            options, {&query, 1});
        if (enabled) {
            expected.defines.emplace_back("METALLIC_PT_CACHE_QUERY_SPECIALIZATION", "1");
            expected.defines.emplace_back("METALLIC_PT_GUIDE_SPECIALIZATION", "1");
        }
        EXPECT_EQ(on, expected);
        const auto offPolicy = sceneShaderSpecializationConstants(program, options);
        const auto onPolicy = sceneShaderSpecializationConstants(program, options, {&query, 1});
        if (!enabled) {
            EXPECT_EQ(off, legacyOpenPBRFactoryRequest(program, options));
            EXPECT_TRUE(offPolicy.empty()); EXPECT_TRUE(onPolicy.empty());
            continue;
        }
        ASSERT_EQ(offPolicy.size(), 2u); ASSERT_EQ(onPolicy.size(), 2u);
        EXPECT_EQ(offPolicy[0], (ShaderSpecializationConstant{0, ShaderSpecializationType::Bool32, 0}));
        EXPECT_EQ(onPolicy[0], (ShaderSpecializationConstant{0, ShaderSpecializationType::Bool32, 1}));
        const uint32_t guide = program == SceneShaderProgram::OpenPBRPathTraceGuides ? 1u : 0u;
        EXPECT_EQ(offPolicy[1], (ShaderSpecializationConstant{1, ShaderSpecializationType::Bool32, guide}));
        EXPECT_EQ(onPolicy[1], (ShaderSpecializationConstant{1, ShaderSpecializationType::Bool32, guide}));
        EXPECT_NE(offPolicy.data(), onPolicy.data());
        EXPECT_EQ(offPolicy.data(), sceneShaderSpecializationConstants(program, options).data());
        auto ignored = options; ignored.deferredFloat16 = false; ignored.upscalerGuides = true;
        EXPECT_EQ(makeSceneShaderRequest(program, ignored), off);
        const auto repeated = sceneShaderSpecializationConstants(program, ignored, {&query, 1});
        EXPECT_EQ(std::vector<ShaderSpecializationConstant>(repeated.begin(), repeated.end()),
            std::vector<ShaderSpecializationConstant>(onPolicy.begin(), onPolicy.end()));
    }
    EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options) ==
        makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options), enabled);
    EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options, {&query, 1}) ==
        makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, {&query, 1}), enabled);
}

TEST(ShaderRequests, OpenPBRCacheQueryPreservesCompleteStaticFallbackDescriptors)
{
    const std::vector<std::vector<std::pair<std::string, std::string>>> lists{
        {}, {{"SHARC_QUERY", "1"}}, {{"SHARC_QUERY", "0"}}, {{"SHARC_QUERY", "01"}},
        {{"SHARC_QUERY", "true"}}, {{"SHARC_QUERY", "(1)"}}, {{"SHARC_QUERY", "1u"}},
        {{"SHARC_UPDATE", "1"}}, {{"SHARC_UPDATE", "0"}},
        {{"SHARC_QUERY", "1"}, {"SHARC_UPDATE", "1"}},
        {{"METALLIC_PT_SINGLE_SAMPLE", "0"}}, {{"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"SHARC_QUERY", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"SHARC_QUERY", "1"}, {"SHARC_QUERY", "1"}},
        {{"SHARC_QUERY", "1"}, {"SHARC_QUERY", "0"}},
        {{"BEFORE", "3"}, {"SHARC_QUERY", "1"}, {"AFTER", "7"}},
        {{"MATERIAL_CLASS", "1"}}, {{"SHARC_QUERY", "1"}, {"OTHER", "2"}}};
    for (bool custom : {false, true}) {
        for (bool rtxcr : {false, true}) {
            const SceneShaderOptions options{.customMaterials = custom, .hasRTXCR = rtxcr,
                .materialInclude = "C:/Custom", .rtxcrInclude = "C:/RTXCR"};
            for (auto program : {SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides}) {
                for (const auto& list : lists) {
                    const bool eligible = !custom && rtxcr &&
                        sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg &&
                        (list.empty() || (list.size() == 1 && list[0].first == "SHARC_QUERY" && list[0].second == "1"));
                    if (eligible) { continue; }
                    std::vector<SlangMacroDefine> defines;
                    for (const auto& [name, value] : list) { defines.push_back({name.c_str(), value.c_str()}); }
                    EXPECT_EQ(openPBRCacheQuerySpecializationValue(program, options, defines), -1);
                    const int32_t singlePolicy = singleGuideCacheQuerySpecializationValue(program, options, defines);
                    if (singlePolicy >= 0) {
                        const auto native = sceneShaderSpecializationConstants(program, options, defines);
                        ASSERT_EQ(native.size(), 1u);
                        EXPECT_EQ(native[0], (ShaderSpecializationConstant{0, ShaderSpecializationType::Bool32,
                            static_cast<uint32_t>(singlePolicy)}));
                    } else {
                        EXPECT_EQ(makeSceneShaderRequest(program, options, defines),
                            legacyOpenPBRFactoryRequest(program, options, defines));
                        EXPECT_TRUE(sceneShaderSpecializationConstants(program, options, defines).empty());
                    }
                }
            }
        }
    }
    for (auto program : {SceneShaderProgram::PathTrace, SceneShaderProgram::PathTraceGuides,
            SceneShaderProgram::RealtimeLighting, SceneShaderProgram::SharcClear}) {
        const SceneShaderOptions options{.hasRTXCR = true, .rtxcrInclude = "C:/RTXCR"};
        EXPECT_EQ(openPBRCacheQuerySpecializationValue(program, options, {}), -1);
        if (program != SceneShaderProgram::PathTrace) {
            const auto native = sceneShaderSpecializationConstants(program, options);
            if (program == SceneShaderProgram::PathTraceGuides && sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg) {
                ASSERT_EQ(native.size(), 2u);
                EXPECT_EQ(native[0], (ShaderSpecializationConstant{0, ShaderSpecializationType::Bool32, 0}));
                EXPECT_EQ(native[1], (ShaderSpecializationConstant{1, ShaderSpecializationType::Bool32, 1}));
            } else {
                EXPECT_TRUE(native.empty());
            }
        }
    }
}

TEST(ShaderRequests, OpenPBRCacheQueryMarkerIsFactoryOwned)
{
    for (const char* name : {"METALLIC_PT_CACHE_QUERY_SPECIALIZATION", "METALLIC_PT_GUIDE_SPECIALIZATION"}) {
        for (const char* value : {"0", "1", "", "2"}) {
            const SlangMacroDefine marker{name, value};
            for (auto program : {SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides}) {
                EXPECT_THROW(makeSceneShaderRequest(program, {}, {&marker, 1}), std::invalid_argument);
                const SceneShaderOptions options{.hasRTXCR = true, .rtxcrInclude = "C:/RTXCR"};
                EXPECT_THROW(makeSceneShaderRequest(program, options, {&marker, 1}), std::invalid_argument);
            }
        }
    }
}

TEST(ShaderRequests, OpenPBRCacheQueryCatalogRetainsAllRuntimePolicies)
{
    for (const auto& include : {std::string{}, std::string{"C:/RTXCR"}}) {
        const SceneShaderOptions options{.hasRTXCR = !include.empty(), .rtxcrInclude = include};
        const bool shared = options.hasRTXCR && sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
        const auto catalog = builtinShaderWarmupRequests(include);
        checkSceneWarmupRoots(catalog, options.hasRTXCR);
        EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options) ==
            makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options), shared);
        for (auto program : {SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides}) {
            const SlangMacroDefine query{"SHARC_QUERY", "1"}, update{"SHARC_UPDATE", "1"};
            const auto off = makeSceneShaderRequest(program, options);
            const auto on = makeSceneShaderRequest(program, options, {&query, 1});
            EXPECT_EQ(off == on, shared);
            EXPECT_EQ(std::count(catalog.begin(), catalog.end(), defaultSceneRoot(off)), 1);
            EXPECT_EQ(std::count(catalog.begin(), catalog.end(), defaultSceneRoot(on)), 1);
            EXPECT_EQ(makeSceneShaderRequest(program, options, {&update, 1}),
                legacyOpenPBRFactoryRequest(program, options, {&update, 1}));
            for (const auto& defines : {std::vector<SlangMacroDefine>{{"METALLIC_PT_SINGLE_SAMPLE", "1"}},
                    std::vector<SlangMacroDefine>{{"SHARC_QUERY", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}}}) {
                const auto single = makeSceneShaderRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, defines);
                EXPECT_EQ(openPBRCacheQuerySpecializationValue(SceneShaderProgram::OpenPBRPathTraceGuides, options, defines), -1);
                EXPECT_EQ(std::count(catalog.begin(), catalog.end(), defaultSceneRoot(single)), 1);
                const auto native = sceneShaderSpecializationConstants(SceneShaderProgram::OpenPBRPathTraceGuides, options, defines);
                if (shared) {
                    ASSERT_EQ(native.size(), 1u);
                    EXPECT_EQ(native[0].type, ShaderSpecializationType::Bool32);
                } else {
                    EXPECT_EQ(single, legacyOpenPBRFactoryRequest(SceneShaderProgram::OpenPBRPathTraceGuides, options, defines));
                    EXPECT_TRUE(native.empty());
                }
            }
        }
    }
}


TEST(ShaderRequests, StandardPathCacheQuerySharesOnlySourceAndKeepsDistinctNativePolicies)
{
    const auto program = SceneShaderProgram::PathTrace;
    const bool enabled = sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
    const SceneShaderOptions options{.hasRTXCR = true, .rtxcrInclude = "C:/RTXCR"};
    const SlangMacroDefine query{"SHARC_QUERY", "1"};
    const auto off = makeSceneShaderRequest(program, options);
    const auto on = makeSceneShaderRequest(program, options, {&query, 1});
    auto expected = legacyStandardPathFactoryRequest(program, options, {&query, 1});
    if (enabled) {
        expected.defines.emplace_back("METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION", "1");
        expected.defines.emplace_back("METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION", "1");
    }
    EXPECT_EQ(on, expected);
    EXPECT_EQ(off, legacyStandardPathFactoryRequest(program, options));
    EXPECT_EQ(off.defines.size(), 5u);
    EXPECT_NE(off, on);
    EXPECT_EQ(standardPathCacheQuerySpecializationValue(program, options, {}), -1);
    EXPECT_EQ(openPBRCacheQuerySpecializationValue(program, options, {}), -1);
    EXPECT_EQ(openPBRCacheQuerySpecializationValue(program, options, {&query, 1}), -1);
    const auto guides = makeSceneShaderRequest(SceneShaderProgram::PathTraceGuides, options);
    EXPECT_EQ(guides == on, enabled);
    EXPECT_NE(guides, off);
    const auto guidePolicy = sceneShaderSpecializationConstants(SceneShaderProgram::PathTraceGuides, options);
    const auto offPolicy = sceneShaderSpecializationConstants(program, options);
    const auto onPolicy = sceneShaderSpecializationConstants(program, options, {&query, 1});
    EXPECT_TRUE(offPolicy.empty());
    if (!enabled) {
        EXPECT_TRUE(onPolicy.empty()); EXPECT_TRUE(guidePolicy.empty());
        EXPECT_EQ(guides, legacyStandardPathFactoryRequest(SceneShaderProgram::PathTraceGuides, options));
        return;
    }
    ASSERT_EQ(onPolicy.size(), 2u); ASSERT_EQ(guidePolicy.size(), 2u);
    EXPECT_EQ(onPolicy[0], (ShaderSpecializationConstant{0, ShaderSpecializationType::Bool32, 1}));
    EXPECT_EQ(onPolicy[1], (ShaderSpecializationConstant{1, ShaderSpecializationType::Bool32, 0}));
    EXPECT_EQ(guidePolicy[0], (ShaderSpecializationConstant{0, ShaderSpecializationType::Bool32, 0}));
    EXPECT_EQ(guidePolicy[1], (ShaderSpecializationConstant{1, ShaderSpecializationType::Bool32, 1}));
    EXPECT_NE(guidePolicy.data(), onPolicy.data());
    EXPECT_EQ(guidePolicy.data(), sceneShaderSpecializationConstants(SceneShaderProgram::PathTraceGuides, options).data());
    EXPECT_EQ(onPolicy.data(), sceneShaderSpecializationConstants(program, options, {&query, 1}).data());
    auto ignored = options; ignored.deferredFloat16 = false; ignored.upscalerGuides = true;
    EXPECT_EQ(makeSceneShaderRequest(program, ignored), off);
    EXPECT_TRUE(sceneShaderSpecializationConstants(program, ignored).empty());
    const auto repeated = sceneShaderSpecializationConstants(program, ignored, {&query, 1});
    EXPECT_EQ(std::vector<ShaderSpecializationConstant>(repeated.begin(), repeated.end()),
        std::vector<ShaderSpecializationConstant>(onPolicy.begin(), onPolicy.end()));
}

TEST(ShaderRequests, StandardPathCacheQueryPreservesCompleteStaticFallbackDescriptors)
{
    const std::vector<std::vector<std::pair<std::string, std::string>>> lists{
        {}, {{"SHARC_QUERY", "1"}}, {{"SHARC_QUERY", "0"}}, {{"SHARC_QUERY", "01"}},
        {{"SHARC_QUERY", "true"}}, {{"SHARC_QUERY", "(1)"}}, {{"SHARC_QUERY", "1u"}}, {{"SHARC_QUERY", ""}},
        {{"SHARC_UPDATE", "1"}}, {{"SHARC_UPDATE", "0"}},
        {{"SHARC_QUERY", "1"}, {"SHARC_UPDATE", "0"}}, {{"SHARC_QUERY", "1"}, {"SHARC_UPDATE", "1"}},
        {{"METALLIC_PT_SINGLE_SAMPLE", "0"}}, {{"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"SHARC_QUERY", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "0"}},
        {{"SHARC_QUERY", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"SHARC_QUERY", "1"}, {"SHARC_QUERY", "1"}}, {{"SHARC_QUERY", "1"}, {"SHARC_QUERY", "0"}},
        {{"BEFORE", "3"}, {"SHARC_QUERY", "1"}, {"AFTER", "7"}},
        {{"MATERIAL_CLASS", "0"}}, {{"MATERIAL_CLASS", "4"}}, {{"MATERIAL_PROGRAM_ID", "1"}},
        {{"METALLIC_GLOBAL_VIEW", "0"}}, {{"METALLIC_DEFERRED_RUNTIME_PRECISION", "1"}},
        {{"SHARC_QUERY", "1"}, {"OTHER", "2"}}};
    for (bool custom : {false, true}) {
        for (bool rtxcr : {false, true}) {
            const SceneShaderOptions options{.customMaterials = custom, .hasRTXCR = rtxcr,
                .materialInclude = "C:/Custom", .rtxcrInclude = "C:/RTXCR"};
            for (auto program : {SceneShaderProgram::PathTrace, SceneShaderProgram::PathTraceGuides}) {
                for (const auto& list : lists) {
                    const bool eligible = !custom && rtxcr &&
                        sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg &&
                        ((program == SceneShaderProgram::PathTraceGuides && list.empty()) ||
                            (program == SceneShaderProgram::PathTrace && list.size() == 1 &&
                                list[0].first == "SHARC_QUERY" && list[0].second == "1"));
                    if (eligible) { continue; }
                    std::vector<SlangMacroDefine> defines;
                    for (const auto& [name, value] : list) { defines.push_back({name.c_str(), value.c_str()}); }
                    EXPECT_EQ(standardPathCacheQuerySpecializationValue(program, options, defines), -1);
                    EXPECT_EQ(makeSceneShaderRequest(program, options, defines),
                        legacyStandardPathFactoryRequest(program, options, defines));
                    EXPECT_TRUE(sceneShaderSpecializationConstants(program, options, defines).empty());
                }
            }
        }
    }
    for (auto program : {SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides,
            SceneShaderProgram::RealtimeLighting, SceneShaderProgram::Deferred, SceneShaderProgram::DeferredBinned,
            SceneShaderProgram::SharcClear, SceneShaderProgram::SharcResolve, SceneShaderProgram::OpenPBRSharcResolve}) {
        EXPECT_EQ(standardPathCacheQuerySpecializationValue(program, {.hasRTXCR = true}, {}), -1);
    }
}

TEST(ShaderRequests, StandardPathCacheQueryMarkerIsFactoryOwned)
{
    const auto program = SceneShaderProgram::PathTrace;
    for (const char* value : {"0", "1", "", "2", "-1"}) {
        const SlangMacroDefine marker{"METALLIC_STANDARD_PT_CACHE_QUERY_SPECIALIZATION", value};
        for (const auto& options : {SceneShaderOptions{}, SceneShaderOptions{.hasRTXCR = true, .rtxcrInclude = "C:/RTXCR"},
                SceneShaderOptions{.customMaterials = true, .hasRTXCR = true}}) {
            EXPECT_THROW(makeSceneShaderRequest(program, options, {&marker, 1}), std::invalid_argument);
            const SlangMacroDefine mixed[] = {{"SHARC_QUERY", "1"}, marker};
            EXPECT_THROW(makeSceneShaderRequest(program, options, mixed), std::invalid_argument);
            const SlangMacroDefine duplicate[] = {marker, marker};
            EXPECT_THROW(makeSceneShaderRequest(program, options, duplicate), std::invalid_argument);
            EXPECT_TRUE(sceneShaderSpecializationConstants(program, options, {&marker, 1}).empty());
            EXPECT_TRUE(sceneShaderSpecializationConstants(program, options, duplicate).empty());
        }
        // Preserve the parent factory's literal manual defines for other programs.
        // Such cross-program injection is not a supported specialization policy.
        const SceneShaderOptions options{.hasRTXCR = true, .rtxcrInclude = "C:/RTXCR"};
        EXPECT_EQ(makeSceneShaderRequest(SceneShaderProgram::PathTraceGuides, options, {&marker, 1}),
            legacyStandardPathFactoryRequest(SceneShaderProgram::PathTraceGuides, options, {&marker, 1}));
        for (auto other : {SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides}) {
            EXPECT_EQ(makeSceneShaderRequest(other, options, {&marker, 1}), legacyOpenPBRFactoryRequest(other, options, {&marker, 1}));
            EXPECT_TRUE(sceneShaderSpecializationConstants(other, options, {&marker, 1}).empty());
        }
    }

    for (auto standardProgram : {SceneShaderProgram::PathTrace, SceneShaderProgram::PathTraceGuides}) {
        for (const char* value : {"0", "1", "", "2", "-1"}) {
            const SlangMacroDefine marker{"METALLIC_STANDARD_PT_GUIDE_SPECIALIZATION", value};
            for (const auto& options : {SceneShaderOptions{}, SceneShaderOptions{.hasRTXCR = true, .rtxcrInclude = "C:/RTXCR"},
                    SceneShaderOptions{.customMaterials = true, .hasRTXCR = true}}) {
                EXPECT_THROW(makeSceneShaderRequest(standardProgram, options, {&marker, 1}), std::invalid_argument);
                const SlangMacroDefine mixed[] = {{"SHARC_QUERY", "1"}, marker};
                const SlangMacroDefine duplicate[] = {marker, marker};
                EXPECT_THROW(makeSceneShaderRequest(standardProgram, options, mixed), std::invalid_argument);
                EXPECT_THROW(makeSceneShaderRequest(standardProgram, options, duplicate), std::invalid_argument);
                EXPECT_EQ(standardPathCacheQuerySpecializationValue(standardProgram, options, mixed), -1);
                EXPECT_TRUE(sceneShaderSpecializationConstants(standardProgram, options, {&marker, 1}).empty());
                EXPECT_TRUE(sceneShaderSpecializationConstants(standardProgram, options, duplicate).empty());
            }
            const SceneShaderOptions options{.hasRTXCR = true, .rtxcrInclude = "C:/RTXCR"};
            for (auto other : {SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides}) {
                EXPECT_EQ(makeSceneShaderRequest(other, options, {&marker, 1}), legacyOpenPBRFactoryRequest(other, options, {&marker, 1}));
                EXPECT_TRUE(sceneShaderSpecializationConstants(other, options, {&marker, 1}).empty());
            }
        }
    }
}

TEST(ShaderRequests, StandardPathCacheQueryCatalogRetainsBothRuntimePolicies)
{
    const auto program = SceneShaderProgram::PathTrace;
    for (const auto& include : {std::string{}, std::string{"C:/RTXCR"}}) {
        const SceneShaderOptions options{.hasRTXCR = !include.empty(), .rtxcrInclude = include};
        const bool shared = options.hasRTXCR && sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
        const auto catalog = builtinShaderWarmupRequests(include);
        checkSceneWarmupRoots(catalog, options.hasRTXCR);
        const SlangMacroDefine query{"SHARC_QUERY", "1"}, update{"SHARC_UPDATE", "1"};
        const auto off = makeSceneShaderRequest(program, options);
        const auto on = makeSceneShaderRequest(program, options, {&query, 1});
        EXPECT_NE(off, on);
        EXPECT_EQ(off, legacyStandardPathFactoryRequest(program, options));
        EXPECT_TRUE(sceneShaderSpecializationConstants(program, options).empty());
        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), defaultSceneRoot(off)), 1);
        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), defaultSceneRoot(on)), 1);
        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), makePathTraceShaderRequest(program, options, {&update, 1})), 1);
        EXPECT_EQ(makeSceneShaderRequest(program, options, {&update, 1}), legacyStandardPathFactoryRequest(program, options, {&update, 1}));
        EXPECT_TRUE(sceneShaderSpecializationConstants(program, options, {&update, 1}).empty());
        const auto guides = makeSceneShaderRequest(SceneShaderProgram::PathTraceGuides, options);
        EXPECT_EQ(guides == on, shared);
        EXPECT_NE(guides, off);
        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), defaultSceneRoot(guides)), 1);
        const auto guidePolicy = sceneShaderSpecializationConstants(SceneShaderProgram::PathTraceGuides, options);
        if (shared) {
            ASSERT_EQ(guidePolicy.size(), 2u);
            EXPECT_EQ(guidePolicy[0], (ShaderSpecializationConstant{0, ShaderSpecializationType::Bool32, 0}));
            EXPECT_EQ(guidePolicy[1], (ShaderSpecializationConstant{1, ShaderSpecializationType::Bool32, 1}));
        } else {
            EXPECT_EQ(guides, legacyStandardPathFactoryRequest(SceneShaderProgram::PathTraceGuides, options));
            EXPECT_TRUE(guidePolicy.empty());
        }
        const auto guideQuery = makeSceneShaderRequest(SceneShaderProgram::PathTraceGuides, options, {&query, 1});
        EXPECT_EQ(guideQuery, legacyStandardPathFactoryRequest(SceneShaderProgram::PathTraceGuides, options, {&query, 1}));
        EXPECT_EQ(standardPathCacheQuerySpecializationValue(SceneShaderProgram::PathTraceGuides, options, {&query, 1}), -1);
        EXPECT_TRUE(sceneShaderSpecializationConstants(SceneShaderProgram::PathTraceGuides, options, {&query, 1}).empty());
        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), guideQuery), 0);
    }
}

TEST(ShaderRequests, SingleGuideCacheQuerySharesSourceWithIndependentBool0Policies)
{
    const auto program = SceneShaderProgram::OpenPBRPathTraceGuides;
    const SceneShaderOptions options{.hasRTXCR = true, .rtxcrInclude = "C:/RTXCR"};
    const bool enabled = sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
    const SlangMacroDefine offDefines[]{{"METALLIC_PT_SINGLE_SAMPLE", "1"}};
    const SlangMacroDefine onDefines[]{{"SHARC_QUERY", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}};
    const auto off = makeSceneShaderRequest(program, options, offDefines);
    const auto on = makeSceneShaderRequest(program, options, onDefines);
    auto expected = legacyOpenPBRFactoryRequest(program, options, onDefines);
    if (enabled) { expected.defines.emplace_back("METALLIC_PT_SINGLE_CACHE_QUERY_SPECIALIZATION", "1"); }
    EXPECT_EQ(on, expected);
    EXPECT_EQ(off == on, enabled);
    EXPECT_EQ(openPBRCacheQuerySpecializationValue(program, options, offDefines), -1);
    EXPECT_EQ(openPBRCacheQuerySpecializationValue(program, options, onDefines), -1);
    EXPECT_EQ(standardPathCacheQuerySpecializationValue(program, options, offDefines), -1);
    const auto offPolicy = sceneShaderSpecializationConstants(program, options, offDefines);
    const auto onPolicy = sceneShaderSpecializationConstants(program, options, onDefines);
    if (!enabled) {
        EXPECT_EQ(off, legacyOpenPBRFactoryRequest(program, options, offDefines));
        EXPECT_TRUE(offPolicy.empty()); EXPECT_TRUE(onPolicy.empty());
        return;
    }
    EXPECT_EQ(singleGuideCacheQuerySpecializationValue(program, options, offDefines), 0);
    EXPECT_EQ(singleGuideCacheQuerySpecializationValue(program, options, onDefines), 1);
    ASSERT_EQ(offPolicy.size(), 1u); ASSERT_EQ(onPolicy.size(), 1u);
    EXPECT_EQ(offPolicy[0], (ShaderSpecializationConstant{0, ShaderSpecializationType::Bool32, 0}));
    EXPECT_EQ(onPolicy[0], (ShaderSpecializationConstant{0, ShaderSpecializationType::Bool32, 1}));
    EXPECT_NE(offPolicy.data(), onPolicy.data());
    EXPECT_EQ(offPolicy.data(), sceneShaderSpecializationConstants(program, options, offDefines).data());
    auto ignored = options; ignored.deferredFloat16 = false; ignored.upscalerGuides = true;
    EXPECT_EQ(makeSceneShaderRequest(program, ignored, offDefines), off);
    EXPECT_EQ(sceneShaderSpecializationConstants(program, ignored, onDefines)[0], onPolicy[0]);
    const ShaderRequestView offView(off), onView(on);
    EXPECT_EQ(std::string_view(offView.desc().moduleName), std::string_view(onView.desc().moduleName));
    EXPECT_EQ(std::string_view(offView.desc().entryPointName), std::string_view(onView.desc().entryPointName));
}

TEST(ShaderRequests, SingleGuideCacheQueryRejectsEveryOtherOrderedShape)
{
    const std::vector<std::vector<std::pair<std::string, std::string>>> lists{
        {{"METALLIC_PT_SINGLE_SAMPLE", "1"}}, {{"SHARC_QUERY", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"METALLIC_PT_SINGLE_SAMPLE", "0"}}, {{"METALLIC_PT_SINGLE_SAMPLE", "01"}},
        {{"METALLIC_PT_SINGLE_SAMPLE", "1u"}}, {{"METALLIC_PT_SINGLE_SAMPLE", "true"}},
        {{"METALLIC_PT_SINGLE_SAMPLE", "(1)"}}, {{"METALLIC_PT_SINGLE_SAMPLE", ""}},
        {{"METALLIC_PT_SINGLE_SAMPLE", "1"}, {"SHARC_QUERY", "1"}},
        {{"SHARC_QUERY", "0"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"SHARC_QUERY", "01"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"SHARC_QUERY", "(1)"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"SHARC_QUERY", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "0"}},
        {{"METALLIC_PT_SINGLE_SAMPLE", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"SHARC_QUERY", "1"}, {"SHARC_QUERY", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"SHARC_UPDATE", "0"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"SHARC_UPDATE", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"MATERIAL_CLASS", "4"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"MATERIAL_PROGRAM_ID", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}},
        {{"METALLIC_PT_SINGLE_SAMPLE", "1"}, {"OTHER", "2"}}};
    for (bool custom : {false, true}) {
        for (bool rtxcr : {false, true}) {
            const SceneShaderOptions options{.customMaterials = custom, .hasRTXCR = rtxcr,
                .materialInclude = "C:/Custom", .rtxcrInclude = "C:/RTXCR"};
            for (auto program : {SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides}) {
                for (const auto& list : lists) {
                    std::vector<SlangMacroDefine> defines;
                    for (const auto& [name, value] : list) { defines.push_back({name.c_str(), value.c_str()}); }
                    const bool eligible = program == SceneShaderProgram::OpenPBRPathTraceGuides && !custom && rtxcr &&
                        sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg &&
                        (list == lists[0] || list == lists[1]);
                    EXPECT_EQ(openPBRCacheQuerySpecializationValue(program, options, defines), -1);
                    if (eligible) { continue; }
                    EXPECT_EQ(singleGuideCacheQuerySpecializationValue(program, options, defines), -1);
                    EXPECT_EQ(makeSceneShaderRequest(program, options, defines),
                        legacyOpenPBRFactoryRequest(program, options, defines));
                    EXPECT_TRUE(sceneShaderSpecializationConstants(program, options, defines).empty());
                }
            }
        }
    }
    for (auto program : {SceneShaderProgram::PathTrace, SceneShaderProgram::PathTraceGuides,
            SceneShaderProgram::RealtimeLighting, SceneShaderProgram::Deferred, SceneShaderProgram::DeferredBinned,
            SceneShaderProgram::SharcClear, SceneShaderProgram::SharcResolve, SceneShaderProgram::OpenPBRSharcResolve}) {
        const SlangMacroDefine single{"METALLIC_PT_SINGLE_SAMPLE", "1"};
        EXPECT_EQ(singleGuideCacheQuerySpecializationValue(program, {.hasRTXCR = true}, {&single, 1}), -1);
    }
}

TEST(ShaderRequests, SingleGuideCacheQueryMarkerIsFactoryOwned)
{
    for (const char* value : {"0", "1", "", "2", "-1"}) {
        const SlangMacroDefine marker{"METALLIC_PT_SINGLE_CACHE_QUERY_SPECIALIZATION", value};
        for (auto program : {SceneShaderProgram::OpenPBRPathTrace, SceneShaderProgram::OpenPBRPathTraceGuides}) {
            for (const auto& options : {SceneShaderOptions{}, SceneShaderOptions{.hasRTXCR = true, .rtxcrInclude = "C:/RTXCR"},
                    SceneShaderOptions{.customMaterials = true, .hasRTXCR = true}}) {
                EXPECT_THROW(makeSceneShaderRequest(program, options, {&marker, 1}), std::invalid_argument);
                const SlangMacroDefine mixed[]{{"METALLIC_PT_SINGLE_SAMPLE", "1"}, marker};
                const SlangMacroDefine duplicate[]{marker, marker};
                EXPECT_THROW(makeSceneShaderRequest(program, options, mixed), std::invalid_argument);
                EXPECT_THROW(makeSceneShaderRequest(program, options, duplicate), std::invalid_argument);
                EXPECT_TRUE(sceneShaderSpecializationConstants(program, options, mixed).empty());
                EXPECT_TRUE(sceneShaderSpecializationConstants(program, options, duplicate).empty());
            }
        }
    }
}

TEST(ShaderRequests, SingleGuideCacheQueryCatalogRetainsBothRuntimePolicies)
{
    const auto program = SceneShaderProgram::OpenPBRPathTraceGuides;
    for (const auto& include : {std::string{}, std::string{"C:/RTXCR"}}) {
        const SceneShaderOptions options{.hasRTXCR = !include.empty(), .rtxcrInclude = include};
        const bool shared = options.hasRTXCR && sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg;
        const auto catalog = builtinShaderWarmupRequests(include);
        checkSceneWarmupRoots(catalog, options.hasRTXCR);
        const SlangMacroDefine offDefines[]{{"METALLIC_PT_SINGLE_SAMPLE", "1"}};
        const SlangMacroDefine onDefines[]{{"SHARC_QUERY", "1"}, {"METALLIC_PT_SINGLE_SAMPLE", "1"}};
        const auto off = makeSceneShaderRequest(program, options, offDefines);
        const auto on = makeSceneShaderRequest(program, options, onDefines);
        EXPECT_EQ(off == on, shared);
        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), defaultSceneRoot(off)), 1);
        EXPECT_EQ(std::count(catalog.begin(), catalog.end(), defaultSceneRoot(on)), 1);
        for (const auto& shape : {std::span<const SlangMacroDefine>(offDefines), std::span<const SlangMacroDefine>(onDefines)}) {
            EXPECT_EQ(openPBRCacheQuerySpecializationValue(program, options, shape), -1);
            const auto policy = sceneShaderSpecializationConstants(program, options, shape);
            EXPECT_EQ(policy.size(), shared ? 1u : 0u);
        }
    }
}

TEST(ShaderRequests, VkGltfExperimentKeepsMaterialAndSERPoliciesIsolated)
{
    const auto plain = makeVkGltfRayPipelineShaderRequest(true, true, false);
    const auto ser = makeVkGltfRayPipelineShaderRequest(true, true, true);
    EXPECT_EQ(plain.module, "Features/PathTracing/VkGltfRayPipelinePathTrace");
    EXPECT_NE(plain, ser);
    EXPECT_TRUE(plain.searchPaths.empty());
    EXPECT_EQ(std::count(ser.capabilities.begin(), ser.capabilities.end(), "spvShaderInvocationReorderEXT"), 1);
    EXPECT_EQ(std::count(plain.capabilities.begin(), plain.capabilities.end(), "spvShaderInvocationReorderEXT"), 0);
    for (const auto& [name, value] : ser.defines) {
        EXPECT_EQ(name.find("OPENPBR"), std::string::npos);
        EXPECT_EQ(name.find("SHARC"), std::string::npos);
        if (name == "METALLIC_CUSTOM_MATERIALS" || name == "METALLIC_HAS_RTXCR") { EXPECT_EQ(value, "0"); }
    }
    for (auto stage : {OpenPBRRayPipelineStage::Miss, OpenPBRRayPipelineStage::ClosestHit, OpenPBRRayPipelineStage::AnyHit}) {
        EXPECT_EQ(makeVkGltfRayPipelineShaderRequest(true, true, true, stage),
            makeVkGltfRayPipelineShaderRequest(false, false, false, stage));
    }
    EXPECT_THROW(makeVkGltfRayPipelineShaderRequest(false, false, false, static_cast<OpenPBRRayPipelineStage>(99)), std::invalid_argument);
}

TEST(ShaderRequests, SimpleBSDFChangesOnlyRayGenerationSourcePolicy)
{
    for (bool guides : {false, true}) {
        for (bool single : {false, true}) {
            for (bool reorder : {false, true}) {
                for (auto stage : {OpenPBRRayPipelineStage::RayGeneration, OpenPBRRayPipelineStage::Miss,
                        OpenPBRRayPipelineStage::ClosestHit, OpenPBRRayPipelineStage::AnyHit}) {
                    const bool rayGeneration = stage == OpenPBRRayPipelineStage::RayGeneration;
                    const auto direct = makeVkGltfRayPipelineShaderRequest(guides, single, reorder, stage);
                    auto generic = makeSimpleBSDFRayPipelineShaderRequest(guides, single, reorder, stage);
                    EXPECT_EQ(std::count_if(direct.defines.begin(), direct.defines.end(), [](const auto& define) {
                        return define.first == "METALLIC_SIMPLE_BSDF";
                    }), 0);
                    EXPECT_EQ(std::count_if(generic.defines.begin(), generic.defines.end(), [](const auto& define) {
                        return define.first == "METALLIC_SIMPLE_BSDF" && define.second == "1";
                    }), rayGeneration ? 1 : 0);
                    EXPECT_EQ(std::count(generic.capabilities.begin(), generic.capabilities.end(),
                        "spvShaderInvocationReorderEXT"), rayGeneration && reorder ? 1 : 0);
                    EXPECT_EQ(std::count(generic.capabilities.begin(), generic.capabilities.end(), "spvRayTracingKHR"), 1);
                    EXPECT_TRUE(generic.searchPaths.empty());
                    // Native specialization remains owned by the pass, which
                    // supplies an empty span for both experimental models.
                    for (const auto& [name, value] : generic.defines) {
                        EXPECT_EQ(name.find("SPECIALIZATION"), std::string::npos);
                        EXPECT_EQ(name.find("OPENPBR"), std::string::npos);
                        EXPECT_EQ(name.find("SHARC"), std::string::npos);
                    }
                    if (rayGeneration) {
                        EXPECT_NE(generic, direct);
                        std::erase_if(generic.defines, [](const auto& define) { return define.first == "METALLIC_SIMPLE_BSDF"; });
                    }
                    EXPECT_EQ(generic, direct);
                }
            }
        }
    }
    EXPECT_THROW(makeSimpleBSDFRayPipelineShaderRequest(false, false, false,
        static_cast<OpenPBRRayPipelineStage>(99)), std::invalid_argument);
}

TEST(ShaderRequests, SimpleBSDFHitStagesRemainSharedAcrossAllPolicies)
{
    for (auto stage : {OpenPBRRayPipelineStage::Miss, OpenPBRRayPipelineStage::ClosestHit, OpenPBRRayPipelineStage::AnyHit}) {
        const auto original = makeVkGltfRayPipelineShaderRequest(false, false, false, stage);
        EXPECT_EQ(makeSimpleBSDFRayPipelineShaderRequest(true, true, true, stage), original);
        EXPECT_EQ(makeSimpleBSDFRayPipelineShaderRequest(false, false, false, stage), original);
    }
    const auto request = makeSimpleBSDFRayPipelineShaderRequest(true, true, true);
    const ShaderRequestView view(request);
    const auto desc = view.desc();
    EXPECT_EQ(std::count_if(desc.macroDefines.begin(), desc.macroDefines.end(), [](const auto& define) {
        return std::string_view(define.name) == "METALLIC_SIMPLE_BSDF" && std::string_view(define.value) == "1";
    }), 1);
    EXPECT_STREQ(desc.moduleName, "Features/PathTracing/VkGltfRayPipelinePathTrace");
    EXPECT_STREQ(desc.entryPointName, "vkGltfRayPipelinePathTraceMain");
}

TEST(ShaderRequests, VkGltfAndSimpleBSDFShadowSERPolicyIsolatesRayGenOnly)
{
    for (bool guides : {false, true}) {
        for (bool single : {false, true}) {
            const auto full = makeVkGltfRayPipelineShaderRequest(guides, single, true,
                OpenPBRRayPipelineStage::RayGeneration, true);
            const auto mainOnly = makeVkGltfRayPipelineShaderRequest(guides, single, true,
                OpenPBRRayPipelineStage::RayGeneration, false);
            const auto serOffNoShadow = makeVkGltfRayPipelineShaderRequest(guides, single, false,
                OpenPBRRayPipelineStage::RayGeneration, false);
            const auto serOffDefault = makeVkGltfRayPipelineShaderRequest(guides, single, false,
                OpenPBRRayPipelineStage::RayGeneration, true);

            EXPECT_EQ(serOffNoShadow, serOffDefault);
            EXPECT_NE(mainOnly, full);
            EXPECT_EQ(std::count_if(full.defines.begin(), full.defines.end(), [](const auto& define) {
                return define.first == "METALLIC_VKGLTF_SER_NO_SHADOW";
            }), 0);
            EXPECT_EQ(std::count_if(mainOnly.defines.begin(), mainOnly.defines.end(), [](const auto& define) {
                return define.first == "METALLIC_VKGLTF_SER_NO_SHADOW" && define.second == "1";
            }), 1);
            EXPECT_EQ(std::count(mainOnly.capabilities.begin(), mainOnly.capabilities.end(),
                "spvShaderInvocationReorderEXT"), 1);

            auto simpleMainOnly = makeSimpleBSDFRayPipelineShaderRequest(guides, single, true,
                OpenPBRRayPipelineStage::RayGeneration, false);
            EXPECT_EQ(std::count_if(simpleMainOnly.defines.begin(), simpleMainOnly.defines.end(), [](const auto& define) {
                return define.first == "METALLIC_VKGLTF_SER_NO_SHADOW" && define.second == "1";
            }), 1);
            EXPECT_EQ(std::count_if(simpleMainOnly.defines.begin(), simpleMainOnly.defines.end(), [](const auto& define) {
                return define.first == "METALLIC_SIMPLE_BSDF" && define.second == "1";
            }), 1);
            std::erase_if(simpleMainOnly.defines, [](const auto& define) { return define.first == "METALLIC_SIMPLE_BSDF"; });
            EXPECT_EQ(simpleMainOnly, mainOnly);

            for (auto stage : {OpenPBRRayPipelineStage::Miss, OpenPBRRayPipelineStage::ClosestHit, OpenPBRRayPipelineStage::AnyHit}) {
                const auto baseline = makeVkGltfRayPipelineShaderRequest(false, false, false, stage, true);
                EXPECT_EQ(makeVkGltfRayPipelineShaderRequest(guides, single, true, stage, false), baseline);
                EXPECT_EQ(makeSimpleBSDFRayPipelineShaderRequest(guides, single, true, stage, false), baseline);
            }
        }
    }
}

TEST_F(ShaderRequestCompileTest, CoverageOnlyWarmupTracksCodeButNotInstanceParameters)
{
    const auto root = std::filesystem::path(TEST_BINARY_DIR) / "coverage-only-warmup" /
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto write = [&](const std::filesystem::path& path, const nlohmann::json& value) {
        std::filesystem::create_directories(path.parent_path());
        std::ofstream file(path);
        file << value.dump();
        ASSERT_TRUE(file);
    };
    write(root / "Sample/Scene.gltf", nlohmann::json::object());
    write(root / "Sample/Graph.json", {{"nodes", {
        {{"type", "ScenePathTracePass"}, {"properties", {{"bsdf", "openpbr"}}}}
    }}});
    const nlohmann::json sample{{"id", "painter-coverage"}, {"name", "Coverage"}, {"description", ""}, {"environment", ""},
        {"scenePath", "Sample/Scene.gltf"}, {"graphPath", "Sample/Graph.json"}};
    write(root / "build/MaterialValidation/PainterLookDev/Catalog.json", {{"version", 1}, {"samples", {sample}}});
    metallic::scene::RenderMaterial material;
    material.alphaMode = "MASK";
    const auto writeMaterial = [&] {
        write(root / "Sample/Scene.metallic_scene.json", {{"materials", {{{"properties", {
            {"alphaMode", material.alphaMode}, {"valueProgram", material.valueProgram},
            {"valueParameters", material.valueParameters}}}}}}});
    };
    writeMaterial();
    EXPECT_TRUE(metallic::tools::materialShaderWarmupRequests(root, METALLIC_RTXCR_SHADER_INCLUDE_DIR).empty());
    std::vector<ShaderRequest> previous;
    const std::string cacheDirectory = (root / "spirv").string();
    bool hit = false;
    const SlangShaderCacheOptions cache{.cacheDirectory = cacheDirectory.c_str(), .outCacheHit = &hit};
    std::string diagnostics;
    for (const char* expression : {
        R"({"version":1,"coverage":{"op":"parameter","index":0}})",
        R"({"version":1,"coverage":{"op":"mul","args":[{"op":"alpha"},{"op":"parameter","index":0}]}})"}) {
        material.valueProgram = expression;
        writeMaterial();
        const auto requests = metallic::tools::materialShaderWarmupRequests(root, METALLIC_RTXCR_SHADER_INCLUDE_DIR);
        ASSERT_EQ(requests.size(), 1u);
        if (!previous.empty()) { EXPECT_NE(requests, previous); }
        const auto runtimePrograms = MaterialValueProgramSet::create({&material, 1}, diagnostics);
        ASSERT_TRUE(runtimePrograms) << diagnostics;
        EXPECT_EQ(runtimePrograms->programCount(), 0u);
        std::filesystem::path directory;
        ASSERT_TRUE(runtimePrograms->writeCoverageInclude(root / ".cache/materials", directory, diagnostics)) << diagnostics;
        auto options = standardSceneOptions();
        options.customCoverage = true;
        options.coverageInclude = directory.string();
        const auto runtime = makePathTraceShaderRequest(SceneShaderProgram::OpenPBRPathTrace, options);
        EXPECT_EQ(requests.front(), runtime);
        const ShaderRequestView warmupSource(requests.front());
        const auto compiled = compileSlangShaderToSpirv(warmupSource.desc(), cache, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        EXPECT_FALSE(hit);
        const ShaderRequestView runtimeSource(runtime);
        const auto reused = compileSlangShaderToSpirv(runtimeSource.desc(), cache, diagnostics);
        ASSERT_TRUE(reused) << diagnostics;
        EXPECT_TRUE(hit);
        EXPECT_EQ(compiled->spirv, reused->spirv);
        material.valueParameters[0] = 0.75f;
        writeMaterial();
        EXPECT_EQ(requests, metallic::tools::materialShaderWarmupRequests(root, METALLIC_RTXCR_SHADER_INCLUDE_DIR));
        previous = requests;
    }
}

TEST_F(ShaderRequestCompileTest, StrandLightingShaderRequestCompilesPortableAndCoopVec)
{
    const auto baseline = makeStrandLightingShaderRequest({.neural = false});
    EXPECT_EQ(baseline.module, "Features/Strands/NativeStrands");
    EXPECT_EQ(baseline.entry, "strandLightingMain");
    EXPECT_TRUE(baseline.defines.empty());
    EXPECT_TRUE(baseline.capabilities.empty());

    const auto portable = makeStrandLightingShaderRequest({
        .neural = true, .coopVec = false, .hiddenDim = 32u, .hiddenLayers = 2u});
    EXPECT_EQ(portable.capabilities, (std::vector<std::string>{"spvGroupNonUniformVote", "spvGroupNonUniformArithmetic"}));
    const auto coopVec = makeStrandLightingShaderRequest({
        .neural = true, .coopVec = true, .hiddenDim = 64u, .hiddenLayers = 4u});
    EXPECT_EQ(coopVec.capabilities, (std::vector<std::string>{
        "spvGroupNonUniformVote", "spvGroupNonUniformArithmetic", "spvCooperativeVectorNV"}));

    const std::string directory = uniqueShaderCacheDirectory("strand-neural-lighting");
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str()};
    std::string diagnostics;

    for (const StrandLightingShaderOptions& opts : {
             StrandLightingShaderOptions{.neural = false},
             StrandLightingShaderOptions{.neural = true, .coopVec = false, .hiddenDim = 16u, .hiddenLayers = 2u},
             StrandLightingShaderOptions{.neural = true, .coopVec = false, .hiddenDim = 32u, .hiddenLayers = 2u},
             StrandLightingShaderOptions{.neural = true, .coopVec = false, .hiddenDim = 64u, .hiddenLayers = 4u},
             StrandLightingShaderOptions{.neural = true, .coopVec = true, .hiddenDim = 16u, .hiddenLayers = 2u},
             StrandLightingShaderOptions{.neural = true, .coopVec = true, .hiddenDim = 32u, .hiddenLayers = 2u},
             StrandLightingShaderOptions{.neural = true, .coopVec = true, .hiddenDim = 64u, .hiddenLayers = 4u},
         }) {
        const auto req = makeStrandLightingShaderRequest(opts);
        const ShaderRequestView view(req);
        const auto compiled = compileSlangShaderToSpirv(view.desc(), cache, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        EXPECT_FALSE(compiled->spirv.empty());
    }

    for (const char* entry : {
             "strandOpticalContextClearMain",
             "strandOpticalContextSplatMain",
             "strandOpticalContextIntegrateMain",
         }) {
        ShaderRequest optReq{.module = "Features/Strands/StrandOpticalContext", .entry = entry};
        const ShaderRequestView view(optReq);
        const auto compiled = compileSlangShaderToSpirv(view.desc(), cache, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        EXPECT_FALSE(compiled->spirv.empty());
    }
}

TEST_F(ShaderRequestCompileTest, StrandLssAndOnlineTrainShaderRequestsCompile)
{
    const auto trace = makeStrandLssShadowTraceShaderRequest();
    EXPECT_EQ(trace.module, "Features/Strands/StrandLssShadowTrace");
    EXPECT_EQ(trace.capabilities, (std::vector<std::string>{"spvRayQueryKHR"}));

    const auto temporal = makeStrandLssTemporalShaderRequest();
    const auto spatial = makeStrandLssSpatialShaderRequest();
    EXPECT_EQ(temporal.module, "Features/Strands/StrandLssTemporal");
    EXPECT_EQ(spatial.module, "Features/Strands/StrandLssSpatial");

    const auto ptSample = makeStrandNeuralPtTrainSampleShaderRequest();
    EXPECT_EQ(ptSample.module, "Features/Strands/StrandNeuralPtTrainSample");
    EXPECT_EQ(ptSample.capabilities, (std::vector<std::string>{"spvRayQueryKHR"}));

    const auto train32 = makeStrandNeuralTrainShaderRequest({.hiddenDim = 32u, .hiddenLayers = 2u});
    EXPECT_EQ(train32.module, "Features/Strands/StrandNeuralTrain");
    EXPECT_EQ(train32.capabilities, (std::vector<std::string>{
        "spvGroupNonUniformVote", "spvCooperativeVectorNV", "spvCooperativeVectorTrainingNV"}));
    EXPECT_THROW(makeStrandNeuralTrainShaderRequest({.hiddenDim = 48u, .hiddenLayers = 2u}), std::invalid_argument);
    EXPECT_THROW(makeStrandNeuralTrainShaderRequest({.hiddenDim = 32u, .hiddenLayers = 3u}), std::invalid_argument);

    const auto adamW = makeStrandNeuralAdamWShaderRequest();
    EXPECT_EQ(adamW.module, "Features/Strands/StrandNeuralAdamW");

    const std::string directory = uniqueShaderCacheDirectory("strand-lss-online-train");
    const SlangShaderCacheOptions cache{.cacheDirectory = directory.c_str()};
    std::string diagnostics;

    for (const ShaderRequest& req : {
             trace,
             temporal,
             spatial,
             ptSample,
             makeStrandNeuralTrainShaderRequest({.hiddenDim = 16u, .hiddenLayers = 2u}),
             train32,
             makeStrandNeuralTrainShaderRequest({.hiddenDim = 64u, .hiddenLayers = 4u}),
             adamW,
         }) {
        SCOPED_TRACE(req.module + "::" + req.entry);
        const ShaderRequestView view(req);
        const auto compiled = compileSlangShaderToSpirv(view.desc(), cache, diagnostics);
        ASSERT_TRUE(compiled) << diagnostics;
        EXPECT_FALSE(compiled->spirv.empty());
    }
}
