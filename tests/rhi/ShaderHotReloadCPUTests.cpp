#include <gtest/gtest.h>

#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef TEST_BINARY_DIR
#define TEST_BINARY_DIR "."
#endif

namespace metallic::tests {
namespace {

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

constexpr uint16_t kSPIRVOpExtInstImport = 11u;

struct TempDirGuard {
    std::filesystem::path root;

    explicit TempDirGuard(std::string_view suiteTag, std::string_view caseName)
        : root(std::filesystem::absolute(
              std::filesystem::path(TEST_BINARY_DIR) /
              std::string(suiteTag) /
              (std::string(caseName) + "_" +
               std::to_string(Clock::now().time_since_epoch().count()))))
    {
    }

    ~TempDirGuard()
    {
        std::error_code ec;
        std::filesystem::remove_all(root, ec);
    }
};

struct ShaderHotReloadFixture {
    explicit ShaderHotReloadFixture(const std::filesystem::path& directory)
        : sourceDirectory(directory), dependencyPath(directory / "HotReloadValue.slang")
    {
        render::resetSlangShaderHotReloadTracking();
    }

    ~ShaderHotReloadFixture()
    {
        render::resetSlangShaderHotReloadTracking();
    }

    bool writeValue(uint32_t value) const
    {
        std::ofstream stream(dependencyPath, std::ios::binary | std::ios::trunc);
        stream << "static const uint kValue = " << value << "u;\n";
        stream.close();
        return static_cast<bool>(stream);
    }

    render::Result<> compile()
    {
        const std::string searchPath = sourceDirectory.string();
        return render::compileSlangShaderToSpirv(render::SlangShaderDesc{
                .moduleName = "HotReloadTest",
                .entryPointName = "main",
                .searchPath = searchPath.c_str(),
            }, render::SlangShaderCacheOptions{.enableDiskCache = false}, compiled.diagnostics)
            .transform([&](auto value) { compiled = std::move(value); });
    }

    bool initialize()
    {
        std::error_code error;
        std::filesystem::create_directories(sourceDirectory, error);
        if (error || !writeValue(100u)) {
            return false;
        }
        std::ofstream stream(sourceDirectory / "HotReloadTest.slang", std::ios::binary | std::ios::trunc);
        stream << "#include \"HotReloadValue.slang\"\n"
               << "RWStructuredBuffer<uint> outputBuffer;\n"
               << "[shader(\"compute\")] [numthreads(1, 1, 1)]\n"
               << "void main(uint3 id : SV_DispatchThreadID) { outputBuffer[id.x] = kValue; }\n";
        stream.close();
        return stream && compile().has_value();
    }

    std::vector<std::string> expectedChanges() const
    {
        return {std::filesystem::absolute(dependencyPath).lexically_normal().generic_string()};
    }

    testing::AssertionResult waitForChange() const
    {
        const auto deadline = Clock::now() + 5s;
        while (Clock::now() < deadline) {
            const auto changes = render::pollSlangShaderChanges();
            if (!changes.empty()) {
                if (changes == expectedChanges()) { return testing::AssertionSuccess(); }
                return testing::AssertionFailure() << "Expected " << testing::PrintToString(expectedChanges())
                    << ", received " << testing::PrintToString(changes);
            }
            std::this_thread::sleep_for(10ms);
        }
        return testing::AssertionFailure() << "Timed out after 5 s waiting for " << dependencyPath;
    }

    bool remainsQuiet(std::chrono::milliseconds duration) const
    {
        const auto deadline = Clock::now() + duration;
        do {
            if (!render::pollSlangShaderChanges().empty()) {
                return false;
            }
            std::this_thread::sleep_for(10ms);
        } while (Clock::now() < deadline);
        return true;
    }

    std::filesystem::path sourceDirectory;
    std::filesystem::path dependencyPath;
    render::ShaderCompileResult compiled;
};

bool spirvContainsExtendedInstructionSet(
    const std::vector<uint32_t>& spirv,
    std::string_view expectedSet)
{
    for (size_t wordIndex = 5; wordIndex < spirv.size();) {
        const uint32_t instruction = spirv[wordIndex];
        const uint16_t wordCount = static_cast<uint16_t>(instruction >> 16u);
        const uint16_t opcode = static_cast<uint16_t>(instruction & 0xffffu);
        if (wordCount == 0 || wordIndex + wordCount > spirv.size()) {
            return false;
        }
        if (opcode == kSPIRVOpExtInstImport && wordCount >= 3) {
            const char* begin = reinterpret_cast<const char*>(spirv.data() + wordIndex + 2);
            const char* limit = begin + static_cast<size_t>(wordCount - 2) * sizeof(uint32_t);
            const char* end = std::find(begin, limit, '\0');
            if (end != limit && std::string_view(begin, static_cast<size_t>(end - begin)) == expectedSet) {
                return true;
            }
        }
        wordIndex += wordCount;
    }
    return false;
}

bool spirvContainsCaptureDebugInfo(
    const std::vector<uint32_t>& spirv,
    std::string_view sourceName,
    std::string_view entryPointName)
{
    std::unordered_map<uint32_t, std::string_view> strings;
    std::unordered_set<uint32_t> sourceIds;
    const auto matchesSourceName = [&](std::string_view path) {
        if (path.size() < sourceName.size()) { return false; }
        const auto suffix = path.substr(path.size() - sourceName.size());
#ifdef _WIN32
        // Snapshot-backed Slang paths use canonical Windows case, while the
        // fixture and entry-point spelling remain authored identifiers.
        return std::equal(suffix.begin(), suffix.end(), sourceName.begin(), [](char left, char right) {
            const auto lower = [](char value) { return value >= 'A' && value <= 'Z' ? char(value + ('a' - 'A')) : value; };
            return lower(left) == lower(right);
        });
#else
        return suffix == sourceName;
#endif
    };
    uint32_t debugSet = 0;
    bool hasFunction = false;
    bool hasLine = false;
    for (size_t wordIndex = 5; wordIndex < spirv.size();) {
        const uint32_t wordCount = spirv[wordIndex] >> 16u;
        const uint32_t opcode = spirv[wordIndex] & 0xffffu;
        if (wordCount == 0 || wordIndex + wordCount > spirv.size()) {
            return false;
        }
        if ((opcode == 7u || opcode == 11u) && wordCount >= 3u) {
            const char* begin = reinterpret_cast<const char*>(spirv.data() + wordIndex + 2);
            const char* limit = begin + (wordCount - 2u) * sizeof(uint32_t);
            const char* end = std::find(begin, limit, '\0');
            if (end != limit) {
                const std::string_view text(begin, end - begin);
                if (opcode == 7u) {
                    strings.emplace(spirv[wordIndex + 1], text);
                } else if (text == "NonSemantic.Shader.DebugInfo.100") {
                    debugSet = spirv[wordIndex + 1];
                }
            }
        }
        // OpExtInst: DebugSource must embed text, not just a filesystem path.
        if (opcode == 12u && wordCount >= 7u && debugSet != 0 &&
            spirv[wordIndex + 3] == debugSet && spirv[wordIndex + 4] == 35u &&
            matchesSourceName(strings[spirv[wordIndex + 5]]) &&
            strings[spirv[wordIndex + 6]].find(entryPointName) != std::string_view::npos) {
            sourceIds.insert(spirv[wordIndex + 2]);
        }
        wordIndex += wordCount;
    }
    for (size_t wordIndex = 5; wordIndex < spirv.size();) {
        const uint32_t wordCount = spirv[wordIndex] >> 16u;
        const uint32_t opcode = spirv[wordIndex] & 0xffffu;
        if (opcode == 12u && wordCount >= 5u && spirv[wordIndex + 3] == debugSet) {
            // DebugFunction names the entry and ties it to the embedded source.
            hasFunction |= wordCount >= 8u && spirv[wordIndex + 4] == 20u &&
                strings[spirv[wordIndex + 5]] == entryPointName &&
                sourceIds.contains(spirv[wordIndex + 7]);
            hasLine |= wordCount >= 10u && spirv[wordIndex + 4] == 103u &&
                sourceIds.contains(spirv[wordIndex + 5]);
        }
        wordIndex += wordCount;
    }
    return hasFunction && hasLine;
}

TEST(RHICPU, slang_shader_background_hot_reload)
{
    TempDirGuard tempDir("rhi-cpu-hot-reload", "slang_shader_background_hot_reload");
    ShaderHotReloadFixture fixture(tempDir.root);
    ASSERT_TRUE(fixture.initialize())
        << "shader fixture initialization failed: " << fixture.compiled.diagnostics;
    ASSERT_TRUE(fixture.remainsQuiet(100ms))
        << "unchanged registered sources produced a background change";
    ASSERT_TRUE(fixture.writeValue(101u) && fixture.remainsQuiet(75ms) && fixture.waitForChange())
        << "background include detection did not preserve save debounce";
    ASSERT_TRUE(fixture.remainsQuiet(100ms) && fixture.waitForChange())
        << "unacknowledged background change did not preserve delayed retry";

    // The caller is still compiling the delivered 101 snapshot while the
    // worker discovers 102. Acknowledging 101 must not swallow 102.
    ASSERT_TRUE(fixture.writeValue(102u))
        << "could not write source during a simulated reload";
    std::this_thread::sleep_for(350ms);
    render::acknowledgeSlangShaderChanges();
    ASSERT_TRUE(fixture.waitForChange())
        << "acknowledgement swallowed an edit observed during reload";
    render::acknowledgeSlangShaderChanges();
    ASSERT_TRUE(fixture.remainsQuiet(200ms))
        << "acknowledged source continued to produce changes";

    std::error_code error;
    const auto writeTime = std::filesystem::last_write_time(fixture.dependencyPath, error);
    ASSERT_TRUE(!error && fixture.writeValue(103u))
        << "could not prepare same-size content-only edit";
    std::filesystem::last_write_time(fixture.dependencyPath, writeTime, error);
    ASSERT_TRUE(!error && fixture.waitForChange())
        << "background hash missed a same-size edit with a restored timestamp";
    render::acknowledgeSlangShaderChanges();

    const bool removed = std::filesystem::remove(fixture.dependencyPath, error);
    ASSERT_FALSE(error) << "Could not delete shader dependency " << fixture.dependencyPath
                        << " (" << error.value() << "): " << error.message();
    ASSERT_TRUE(removed) << "Shader dependency was already missing before deletion: " << fixture.dependencyPath;
    ASSERT_TRUE(fixture.waitForChange()) << "Deletion succeeded but the change notification failed";
    // A missing include causes reload failure; recreating it must recover
    // without acknowledging the failed reload or editing the main module.
    ASSERT_TRUE(fixture.writeValue(104u)) << "Could not recreate " << fixture.dependencyPath;
    ASSERT_TRUE(fixture.waitForChange()) << "Recreated include did not recover from an unacknowledged deletion";
    render::acknowledgeSlangShaderChanges();
}

TEST(RHICPU, slang_shader_background_reset_and_reregistration)
{
    TempDirGuard tempDir("rhi-cpu-hot-reload", "slang_shader_background_reset_and_reregistration");
    ShaderHotReloadFixture fixture(tempDir.root);
    ASSERT_TRUE(fixture.initialize() && fixture.writeValue(101u))
        << "shader reset fixture initialization failed";
    // Let the worker run while the frame consumer is absent, then discard
    // both queued changes and any scan still in flight.
    std::this_thread::sleep_for(350ms);
    render::resetSlangShaderHotReloadTracking();
    ASSERT_TRUE(fixture.remainsQuiet(200ms) && fixture.compile().has_value())
        << "reset retained old changes or prevented dependency registration";
    ASSERT_TRUE(fixture.remainsQuiet(200ms) && fixture.writeValue(102u) && fixture.waitForChange())
        << "re-registered dependency used a stale snapshot or stopped scanning";
    render::acknowledgeSlangShaderChanges();

    // Returning to the accepted source before acknowledgement still needs
    // a reload after the delivered version has been committed.
    ASSERT_TRUE(fixture.writeValue(103u) && fixture.waitForChange() && fixture.writeValue(102u))
        << "could not prepare an edit reverted during reload";
    std::this_thread::sleep_for(350ms);
    render::acknowledgeSlangShaderChanges();
    ASSERT_TRUE(fixture.waitForChange())
        << "revert during reload was lost after acknowledging the delivered version";
    render::acknowledgeSlangShaderChanges();
}

TEST(RHICPU, slang_shader_initial_failure_recovery)
{
    TempDirGuard tempDir("rhi-cpu-hot-reload", "slang_shader_initial_failure_recovery");
    ShaderHotReloadFixture fixture(tempDir.root);
    ASSERT_TRUE(fixture.initialize()) << "Could not create source fixture";
    render::resetSlangShaderHotReloadTracking();
    {
        std::ofstream stream(fixture.dependencyPath, std::ios::binary | std::ios::trunc);
        stream << "this is an intentional first-load syntax error;\n";
    }
    ASSERT_FALSE(fixture.compile().has_value()) << "Invalid initial include compiled successfully";
    ASSERT_FALSE(fixture.compiled.diagnostics.empty()) << "Invalid initial include produced no diagnostics";
    ASSERT_TRUE(fixture.writeValue(42u) && fixture.waitForChange() && fixture.compile().has_value())
        << "Fixing only a first-failed include did not recover: " << fixture.compiled.diagnostics;
}

TEST(RHICPU, slang_shader_disk_cache_and_source_invalidation)
{
    TempDirGuard tempDir("rhi-cpu-shader-disk-cache", "slang_shader_disk_cache_and_source_invalidation");

    struct ShaderDebugModeGuard {
        render::SlangShaderDebugMode previousMode = render::slangShaderDebugMode();

        ~ShaderDebugModeGuard()
        {
            render::setSlangShaderDebugMode(previousMode);
        }
    } shaderDebugModeGuard;
    render::setSlangShaderDebugMode(render::SlangShaderDebugMode::Disabled);

    struct ShaderHotReloadTrackingGuard {
        ShaderHotReloadTrackingGuard()
        {
            render::resetSlangShaderHotReloadTracking();
        }

        ~ShaderHotReloadTrackingGuard()
        {
            render::resetSlangShaderHotReloadTracking();
        }
    } shaderHotReloadTrackingGuard;

    const std::filesystem::path& testRoot = tempDir.root;
    std::error_code fileError;
    std::filesystem::remove_all(testRoot, fileError);
    ASSERT_FALSE(fileError) << "failed to clear shader cache test directory: " << fileError.message();

    const std::filesystem::path sourceDirectory = testRoot / "source";
    const std::filesystem::path cacheDirectory = testRoot / "cache";
    const std::filesystem::path sourcePath =
        sourceDirectory / "Features/Cache/ShaderCacheTest.slang";
    const std::filesystem::path dependencyPath =
        sourceDirectory / "Libraries/Math/ShaderCacheValue.slang";
    // Create the sibling output namespace before source watches are armed;
    // creating it during compilation correctly invalidates the parent proof.
    std::filesystem::create_directories(cacheDirectory, fileError);
    ASSERT_FALSE(fileError) << "failed to create shader cache directory: " << fileError.message();
    std::filesystem::create_directories(sourcePath.parent_path(), fileError);
    ASSERT_FALSE(fileError) << "failed to create shader cache test directory: " << fileError.message();
    std::filesystem::create_directories(dependencyPath.parent_path(), fileError);
    ASSERT_FALSE(fileError) << "failed to create shader library test directory: " << fileError.message();

    const std::string normalizedSourcePath =
        std::filesystem::absolute(sourcePath).lexically_normal().generic_string();
    const std::string normalizedDependencyPath =
        std::filesystem::absolute(dependencyPath).lexically_normal().generic_string();
    const auto writeShader = [&]() {
        std::ofstream stream(sourcePath, std::ios::binary | std::ios::trunc);
        stream << "module ShaderCacheTest;\n"
               << "import Libraries.Math.ShaderCacheValue;\n"
               << "RWStructuredBuffer<uint> outputBuffer;\n"
               << "[shader(\"compute\")]\n"
               << "[numthreads(1, 1, 1)]\n"
               << "void shaderCacheMain(uint3 dispatchId : SV_DispatchThreadID)\n"
               << "{\n"
               << "    outputBuffer[dispatchId.x] = kShaderCacheValue;\n"
               << "}\n";
        return static_cast<bool>(stream);
    };
    const auto writeDependency = [&](uint32_t value) {
        std::ofstream stream(dependencyPath, std::ios::binary | std::ios::trunc);
        stream << "module ShaderCacheValue;\n"
               << "public static const uint kShaderCacheValue = " << value << "u;\n";
        return static_cast<bool>(stream);
    };
    ASSERT_TRUE(writeShader() && writeDependency(1u))
        << "failed to write initial shader cache test source";

    const std::string sourceDirectoryString = sourceDirectory.string();
    const std::string cacheDirectoryString = cacheDirectory.string();
    const render::SlangShaderDesc shaderDesc{
        .moduleName = "Features/Cache/ShaderCacheTest",
        .entryPointName = "shaderCacheMain",
        .searchPath = sourceDirectoryString.c_str(),
    };
    bool cacheHit = false;
    const render::SlangShaderCacheOptions cacheOptions{
        .cacheDirectory = cacheDirectoryString.c_str(),
        .outCacheHit = &cacheHit,
    };

    render::ShaderCompileResult firstCompile;
    render::Result<> result = render::compileSlangShaderToSpirv(shaderDesc, cacheOptions, firstCompile.diagnostics)
        .transform([&](auto value) { firstCompile = std::move(value); });
    // Windows may deliver the fixture's initial file notifications while
    // its first snapshot is captured. Ordinary compilation correctly falls
    // back to fresh, non-persistent output in that case. Require a stable
    // capture before asserting that the next invocation must hit V3.
    constexpr std::string_view unstableCapture = "[ShaderCacheV3] Bypass reuse: Unstable snapshot capture:";
    for (size_t retry = 0; result && firstCompile.diagnostics.contains(unstableCapture) && retry < 2; ++retry) {
        spdlog::info("[ShaderCacheTest] retry initial source capture: {}", firstCompile.diagnostics);
        firstCompile = {};
        result = render::compileSlangShaderToSpirv(shaderDesc, cacheOptions, firstCompile.diagnostics)
            .transform([&](auto value) { firstCompile = std::move(value); });
    }
    ASSERT_FALSE(result && firstCompile.diagnostics.contains(unstableCapture))
        << "fixture source namespace never stabilized: " << firstCompile.diagnostics;
    ASSERT_TRUE(result && !firstCompile.spirv.empty() && !cacheHit)
        << "initial shader cache compile returned " << render::resultToString(result)
        << ": " << firstCompile.diagnostics;
    ASSERT_NE(
        std::find(firstCompile.dependencies.begin(), firstCompile.dependencies.end(), normalizedSourcePath),
        firstCompile.dependencies.end())
        << "initial shader compile did not publish its module dependency";
    ASSERT_NE(
        std::find(firstCompile.dependencies.begin(), firstCompile.dependencies.end(), normalizedDependencyPath),
        firstCompile.dependencies.end())
        << "initial shader compile did not publish its include dependency";

    render::resetSlangShaderHotReloadTracking();
    render::ShaderCompileResult cachedCompile;
    result = render::compileSlangShaderToSpirv(shaderDesc, cacheOptions, cachedCompile.diagnostics)
        .transform([&](auto value) { cachedCompile = std::move(value); });
    ASSERT_TRUE(result && cacheHit && cachedCompile.spirv == firstCompile.spirv)
        << "unchanged shader source did not hit the SPIR-V disk cache: " << cachedCompile.diagnostics;
    ASSERT_EQ(cachedCompile.dependencies, firstCompile.dependencies)
        << "cached shader compile did not restore the complete dependency list";
    ASSERT_TRUE(render::pollSlangShaderChanges(0).empty())
        << "cached shader dependency registration reported an unchanged file";

    ASSERT_TRUE(writeDependency(123456u)) << "failed to update shader cache dependency source";
    const std::vector<std::string> changedDependencies = render::pollSlangShaderChanges(0);
    ASSERT_EQ(changedDependencies.size(), 1u)
        << "included shader edit was not reported as the only hot-reload dependency change";
    ASSERT_EQ(changedDependencies.front(), normalizedDependencyPath)
        << "included shader edit was not reported as the only hot-reload dependency change";
    ASSERT_TRUE(render::pollSlangShaderChanges(0).empty())
        << "included shader edit ignored the default retry interval";
    const std::vector<std::string> retriedDependencies = render::pollSlangShaderChanges(0, 0);
    ASSERT_EQ(retriedDependencies, changedDependencies)
        << "unacknowledged shader edit was not reported again after its retry interval";
    render::acknowledgeSlangShaderChanges();
    ASSERT_TRUE(render::pollSlangShaderChanges(0, 0).empty())
        << "acknowledged shader edit remained pending";

    render::ShaderCompileResult changedCompile;
    result = render::compileSlangShaderToSpirv(shaderDesc, cacheOptions, changedCompile.diagnostics)
        .transform([&](auto value) { changedCompile = std::move(value); });
    ASSERT_TRUE(result && !changedCompile.spirv.empty() && !cacheHit && changedCompile.spirv != firstCompile.spirv)
        << "changed shader dependency did not invalidate the SPIR-V cache";

    render::ShaderCompileResult changedCachedCompile;
    result = render::compileSlangShaderToSpirv(shaderDesc, cacheOptions, changedCachedCompile.diagnostics)
        .transform([&](auto value) { changedCachedCompile = std::move(value); });
    ASSERT_TRUE(result && cacheHit && changedCachedCompile.spirv == changedCompile.spirv)
        << "rebuilt shader did not become the new disk cache entry";

    render::setSlangShaderDebugMode(render::SlangShaderDebugMode::CaptureSymbols);
    render::ShaderCompileResult symbolCompile;
    result = render::compileSlangShaderToSpirv(shaderDesc, cacheOptions, symbolCompile.diagnostics)
        .transform([&](auto value) { symbolCompile = std::move(value); });
    ASSERT_TRUE(
        result && !symbolCompile.spirv.empty() && !cacheHit &&
        spirvContainsCaptureDebugInfo(symbolCompile.spirv, "ShaderCacheTest.slang", "shaderCacheMain"))
        << "capture-symbol shader must embed source, function and line debug information";
    render::ShaderCompileResult cachedSymbolCompile;
    result = render::compileSlangShaderToSpirv(shaderDesc, cacheOptions, cachedSymbolCompile.diagnostics)
        .transform([&](auto value) { cachedSymbolCompile = std::move(value); });
    ASSERT_TRUE(result && cacheHit && cachedSymbolCompile.spirv == symbolCompile.spirv)
        << "capture-symbol shader did not use its isolated cache entry";

    render::setSlangShaderDebugMode(render::SlangShaderDebugMode::ShaderDebug);
    render::ShaderCompileResult unoptimizedDebugCompile;
    result = render::compileSlangShaderToSpirv(shaderDesc, cacheOptions, unoptimizedDebugCompile.diagnostics)
        .transform([&](auto value) { unoptimizedDebugCompile = std::move(value); });
    ASSERT_TRUE(
        result && !unoptimizedDebugCompile.spirv.empty() && !cacheHit &&
        spirvContainsExtendedInstructionSet(unoptimizedDebugCompile.spirv, "NonSemantic.Shader.DebugInfo.100"))
        << "unoptimized shader-debug compile did not emit NonSemantic debug information";

    size_t cacheFileCount = 0;
    for (const std::filesystem::directory_entry& entry :
         std::filesystem::directory_iterator(cacheDirectory)) {
        cacheFileCount += entry.is_regular_file() && entry.path().extension() == ".spv" ? 1u : 0u;
    }
    ASSERT_EQ(cacheFileCount, 3u)
        << "shader cache did not isolate normal, capture-symbol, and shader-debug modes";

    std::error_code stampError;
    const uintmax_t originalDependencySize = std::filesystem::file_size(dependencyPath, stampError);
    ASSERT_FALSE(stampError) << "failed to read shader dependency size before content-only edit";
    const std::filesystem::file_time_type originalDependencyWriteTime =
        std::filesystem::last_write_time(dependencyPath, stampError);
    ASSERT_FALSE(stampError) << "failed to read shader dependency timestamp before content-only edit";
    ASSERT_TRUE(writeDependency(654321u)) << "failed to rewrite shader dependency with same-size content";
    const uintmax_t rewrittenDependencySize = std::filesystem::file_size(dependencyPath, stampError);
    ASSERT_TRUE(!stampError && rewrittenDependencySize == originalDependencySize)
        << "shader dependency content-only edit did not preserve its file size";
    std::filesystem::last_write_time(dependencyPath, originalDependencyWriteTime, stampError);
    ASSERT_FALSE(stampError) << "failed to restore shader dependency timestamp after content-only edit";
    const std::vector<std::string> contentOnlyChanges = render::pollSlangShaderChanges(0);
    ASSERT_EQ(contentOnlyChanges.size(), 1u)
        << "same-size shader edit with restored timestamp was not detected";
    ASSERT_EQ(contentOnlyChanges.front(), normalizedDependencyPath)
        << "same-size shader edit with restored timestamp was not detected";
    render::acknowledgeSlangShaderChanges();

    render::resetSlangShaderHotReloadTracking();
    ASSERT_TRUE(writeDependency(765432u))
        << "failed to update dependency after resetting hot-reload tracking";
    ASSERT_TRUE(render::pollSlangShaderChanges(0).empty())
        << "resetSlangShaderHotReloadTracking did not clear registered dependencies";
}

TEST(RHICPU, slang_shader_validation_scope_dedup_and_invalidation)
{
    TempDirGuard tempDir("rhi-cpu-validation-scope", "slang_shader_validation_scope_dedup_and_invalidation");

    struct ShaderDebugModeGuard {
        render::SlangShaderDebugMode previousMode = render::slangShaderDebugMode();
        ~ShaderDebugModeGuard() { render::setSlangShaderDebugMode(previousMode); }
    } shaderDebugModeGuard;
    render::setSlangShaderDebugMode(render::SlangShaderDebugMode::Disabled);

    struct ShaderHotReloadTrackingGuard {
        ShaderHotReloadTrackingGuard() { render::resetSlangShaderHotReloadTracking(); }
        ~ShaderHotReloadTrackingGuard() { render::resetSlangShaderHotReloadTracking(); }
    } shaderHotReloadTrackingGuard;

    const std::filesystem::path sourceDirectory = tempDir.root / "source";
    const std::filesystem::path cacheDirectory = tempDir.root / "cache";
    const std::filesystem::path shaderAPath = sourceDirectory / "Features/Cache/ScopeShaderA.slang";
    const std::filesystem::path shaderBPath = sourceDirectory / "Features/Cache/ScopeShaderB.slang";
    const std::filesystem::path dependencyPath = sourceDirectory / "Libraries/Math/ScopeSharedValue.slang";

    std::error_code fileError;
    std::filesystem::create_directories(cacheDirectory, fileError);
    ASSERT_FALSE(fileError) << "failed to create validation scope cache dir: " << fileError.message();
    std::filesystem::create_directories(shaderAPath.parent_path(), fileError);
    ASSERT_FALSE(fileError) << "failed to create validation scope shader dir: " << fileError.message();
    std::filesystem::create_directories(dependencyPath.parent_path(), fileError);
    ASSERT_FALSE(fileError) << "failed to create validation scope dependency dir: " << fileError.message();

    const auto writeShader = [](const std::filesystem::path& path, const char* moduleName, const char* entry, uint32_t offset) {
        std::ofstream stream(path, std::ios::binary | std::ios::trunc);
        stream << "module " << moduleName << ";\n"
               << "import Libraries.Math.ScopeSharedValue;\n"
               << "RWStructuredBuffer<uint> outputBuffer;\n"
               << "[shader(\"compute\")]\n"
               << "[numthreads(1, 1, 1)]\n"
               << "void " << entry << "(uint3 dispatchId : SV_DispatchThreadID)\n"
               << "{\n"
               << "    outputBuffer[dispatchId.x] = kScopeValue + " << offset << "u;\n"
               << "}\n";
        return static_cast<bool>(stream);
    };
    const auto writeDependency = [&](uint32_t value) {
        std::ofstream stream(dependencyPath, std::ios::binary | std::ios::trunc);
        stream << "module ScopeSharedValue;\n"
               << "public static const uint kScopeValue = " << value << "u;\n";
        return static_cast<bool>(stream);
    };
    ASSERT_TRUE(writeShader(shaderAPath, "ScopeShaderA", "scopeMainA", 1u));
    ASSERT_TRUE(writeShader(shaderBPath, "ScopeShaderB", "scopeMainB", 2u));
    ASSERT_TRUE(writeDependency(111111u));

    const std::string sourceDirectoryString = sourceDirectory.string();
    const std::string cacheDirectoryString = cacheDirectory.string();
    const render::SlangShaderDesc descA{
        .moduleName = "Features/Cache/ScopeShaderA",
        .entryPointName = "scopeMainA",
        .searchPath = sourceDirectoryString.c_str(),
    };
    const render::SlangShaderDesc descB{
        .moduleName = "Features/Cache/ScopeShaderB",
        .entryPointName = "scopeMainB",
        .searchPath = sourceDirectoryString.c_str(),
    };

    constexpr std::string_view kUnstableCapture = "[ShaderCacheV3] Bypass reuse: Unstable snapshot capture:";
    const auto compileStable = [&](const render::SlangShaderDesc& desc, bool& outHit, render::ShaderCompileResult& outResult) {
        outHit = false;
        const render::SlangShaderCacheOptions options{
            .cacheDirectory = cacheDirectoryString.c_str(),
            .outCacheHit = &outHit,
        };
        render::Result<> res;
        for (size_t attempt = 0; attempt < 3; ++attempt) {
            outResult = {};
            outHit = false;
            res = render::compileSlangShaderToSpirv(desc, options, outResult.diagnostics)
                .transform([&](auto value) { outResult = std::move(value); });
            if (!res || !outResult.diagnostics.contains(kUnstableCapture)) {
                break;
            }
        }
        return res;
    };

    // 1. Seed disk & epoch memory caches outside any validation scope.
    bool cacheHit = false;
    render::ShaderCompileResult initialA;
    render::ShaderCompileResult initialB;
    ASSERT_TRUE(compileStable(descA, cacheHit, initialA)) << initialA.diagnostics;
    ASSERT_FALSE(initialA.spirv.empty());
    ASSERT_FALSE(cacheHit);
    ASSERT_TRUE(compileStable(descB, cacheHit, initialB)) << initialB.diagnostics;
    ASSERT_FALSE(initialB.spirv.empty());
    ASSERT_FALSE(cacheHit);

    // Populate the live epoch's memory cache via one ordinary disk-cache hit each.
    render::ShaderCompileResult warmA;
    render::ShaderCompileResult warmB;
    ASSERT_TRUE(compileStable(descA, cacheHit, warmA)) << warmA.diagnostics;
    ASSERT_TRUE(cacheHit && warmA.spirv == initialA.spirv);
    ASSERT_TRUE(compileStable(descB, cacheHit, warmB)) << warmB.diagnostics;
    ASSERT_TRUE(cacheHit && warmB.spirv == initialB.spirv);

    // 2. Inside one SlangShaderValidationScope (including nested scope and worker ThreadBinding),
    //    repeated hits reuse the live epoch and deduplicate dependency byte validation.
    render::ShaderCompileResult updatedA;
    render::ShaderCompileResult updatedB;
    {
        render::SlangShaderValidationScope outerScope;

        render::ShaderCompileResult scopedA;
        ASSERT_TRUE(compileStable(descA, cacheHit, scopedA)) << scopedA.diagnostics;
        ASSERT_TRUE(cacheHit && scopedA.spirv == initialA.spirv);
        ASSERT_TRUE(scopedA.metrics.sourceEpochReused);

        {
            render::SlangShaderValidationScope nestedScope;
            render::ShaderCompileResult scopedB;
            ASSERT_TRUE(compileStable(descB, cacheHit, scopedB)) << scopedB.diagnostics;
            ASSERT_TRUE(cacheHit && scopedB.spirv == initialB.spirv);
            ASSERT_TRUE(scopedB.metrics.sourceEpochReused);
        }

        bool workerHit = false;
        render::Result<> workerResult;
        render::ShaderCompileResult workerA;
        std::thread worker([&] {
            render::SlangShaderValidationScope::ThreadBinding binding(outerScope);
            workerResult = compileStable(descA, workerHit, workerA);
        });
        worker.join();
        ASSERT_TRUE(workerResult) << workerA.diagnostics;
        ASSERT_TRUE(workerHit && workerA.spirv == initialA.spirv);
        ASSERT_TRUE(workerA.metrics.sourceEpochReused);

        // 3. Editing the shared dependency mid-scope must trigger notification-based
        //    invalidation immediately within the same scope and recompile both shaders.
        ASSERT_TRUE(writeDependency(222222u));

        ASSERT_TRUE(compileStable(descA, cacheHit, updatedA)) << updatedA.diagnostics;
        ASSERT_FALSE(cacheHit) << "mid-scope dependency edit did not invalidate ShaderA";
        ASSERT_NE(updatedA.spirv, initialA.spirv);

        ASSERT_TRUE(compileStable(descB, cacheHit, updatedB)) << updatedB.diagnostics;
        ASSERT_FALSE(cacheHit) << "mid-scope dependency edit did not invalidate ShaderB";
        ASSERT_NE(updatedB.spirv, initialB.spirv);

        // Once rebuilt, subsequent calls in the same scope hit cache cleanly.
        render::ShaderCompileResult updatedCachedA;
        ASSERT_TRUE(compileStable(descA, cacheHit, updatedCachedA)) << updatedCachedA.diagnostics;
        ASSERT_TRUE(cacheHit && updatedCachedA.spirv == updatedA.spirv);
    }

    // 4. Across scope boundaries, a same-size content-only edit with restored timestamp
    //    must be detected by the new scope's fresh byte-level dependency validation.
    std::error_code stampError;
    const uintmax_t originalSize = std::filesystem::file_size(dependencyPath, stampError);
    ASSERT_FALSE(stampError);
    const auto originalWriteTime = std::filesystem::last_write_time(dependencyPath, stampError);
    ASSERT_FALSE(stampError);

    ASSERT_TRUE(writeDependency(333333u));
    const uintmax_t rewrittenSize = std::filesystem::file_size(dependencyPath, stampError);
    ASSERT_TRUE(!stampError && rewrittenSize == originalSize)
        << "same-size content edit did not preserve dependency file size";
    std::filesystem::last_write_time(dependencyPath, originalWriteTime, stampError);
    ASSERT_FALSE(stampError);

    {
        render::SlangShaderValidationScope nextScope;

        render::ShaderCompileResult thirdA;
        ASSERT_TRUE(compileStable(descA, cacheHit, thirdA)) << thirdA.diagnostics;
        ASSERT_FALSE(cacheHit) << "new validation scope failed to detect same-size/same-timestamp dependency edit";
        ASSERT_NE(thirdA.spirv, updatedA.spirv);

        render::ShaderCompileResult thirdB;
        ASSERT_TRUE(compileStable(descB, cacheHit, thirdB)) << thirdB.diagnostics;
        ASSERT_FALSE(cacheHit) << "new validation scope failed to invalidate second shader after dependency edit";
        ASSERT_NE(thirdB.spirv, updatedB.spirv);

        render::ShaderCompileResult thirdCachedA;
        ASSERT_TRUE(compileStable(descA, cacheHit, thirdCachedA)) << thirdCachedA.diagnostics;
        ASSERT_TRUE(cacheHit && thirdCachedA.spirv == thirdA.spirv);
    }
}

} // namespace
} // namespace metallic::tests
