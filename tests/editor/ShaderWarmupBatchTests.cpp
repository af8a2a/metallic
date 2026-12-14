#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/Core/SlangWarmupSchedule.h"
#include "Runtime/Render/Core/SlangModuleIRCache.h"
#include "Runtime/Render/Core/SlangSnapshotFileSystem.h"
#include "Runtime/Render/Core/SlangWarmupCacheTransaction.h"

#include <gtest/gtest.h>
#include <chrono>
#include <mutex>

namespace metallic::render {
struct ShaderRegistryIdentityTestAccess
{
    static void registerShader(const SlangShaderDesc& desc, const ShaderCompileResult& shader)
    {
        ShaderRegistry::instance().registerCompiledShader(desc, shader);
    }
    static PipelineRecipeShader recipe(std::span<const uint32_t> spirv)
    {
        return ShaderRegistry::instance().recipeShader(spirv);
    }
    static std::string deviceGroup(std::span<const uint32_t> spirv, uint64_t deviceHash)
    {
        auto& registry = ShaderRegistry::instance();
        registry.registerShaderModule(spirv, deviceHash);
        return registry.cacheGroup(deviceHash);
    }
};
} // namespace metallic::render

namespace {
using namespace metallic::render;
using namespace metallic::render::slang_snapshot;

class WarmupDirectory
{
public:
    WarmupDirectory()
    {
        static std::atomic<uint64_t> sequence{0};
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = fs::absolute(TEST_BINARY_DIR) / "ShaderWarmupBatchFixtures" /
            (std::to_string(stamp) + "-" + std::to_string(sequence++));
        if (fs::exists(path)) { throw std::runtime_error("Shader fixture directory already exists"); }
        fs::create_directories(path / "source");
        fs::create_directories(path / "cache");
    }
    ~WarmupDirectory()
    {
        resetSlangShaderHotReloadTracking();
        std::error_code error;
        fs::remove_all(path, error);
    }
    fs::path path;
};

void writeFile(const fs::path& path, std::span<const uint8_t> bytes)
{
    fs::create_directories(path.parent_path());
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    stream.close();
    if (!stream) { throw std::runtime_error("Shader fixture write failed"); }
}
void writeText(const fs::path& path, std::string_view text)
{
    writeFile(path, {reinterpret_cast<const uint8_t*>(text.data()), text.size()});
}
void deliver(SlangSnapshotFileSystem& snapshot, const fs::path& path)
{
    Slang::ComPtr<ISlangBlob> blob;
    ASSERT_TRUE(SLANG_SUCCEEDED(snapshot.loadFile(pathText(path).c_str(), blob.writeRef())));
}

#ifdef _WIN32
class WritableSourceMapping
{
public:
    explicit WritableSourceMapping(const fs::path& path)
    {
        file_ = CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) { throw std::runtime_error("Cannot open mapped source fixture"); }
        mapping_ = CreateFileMappingW(file_, nullptr, PAGE_READWRITE, 0, 0, nullptr);
        if (mapping_) { data_ = static_cast<uint8_t*>(MapViewOfFile(mapping_, FILE_MAP_WRITE, 0, 0, 0)); }
        if (!data_) {
            if (mapping_) { CloseHandle(mapping_); }
            CloseHandle(file_);
            throw std::runtime_error("Cannot map source fixture");
        }
    }
    ~WritableSourceMapping()
    {
        UnmapViewOfFile(data_);
        CloseHandle(mapping_);
        CloseHandle(file_);
    }
    void alterFirstByte() { data_[0] ^= 1; }
    WritableSourceMapping(const WritableSourceMapping&) = delete;
    WritableSourceMapping& operator=(const WritableSourceMapping&) = delete;
private:
    HANDLE file_ = INVALID_HANDLE_VALUE, mapping_ = nullptr;
    uint8_t* data_ = nullptr;
};
#endif

const std::vector<uint32_t> kMinimalCode{
    0x07230203, 0x00010600, 0, 5, 0,
    0x00020011, 1, 0x0003000e, 0, 1, 0x0005000f, 5, 3, 0x6e69616d, 0,
    0x00060010, 3, 17, 1, 1, 1, 0x00020013, 1, 0x00030021, 2, 1,
    0x00050036, 1, 3, 0, 2, 0x000200f8, 4, 0x000100fd, 0x00010038};

TEST(ShaderWarmupBatch, StreamingDeliversOriginalIndicesBeforeAcceptanceAndRejectsConsumerFailure)
{
    WarmupDirectory directory;
    const auto source = directory.path / "source", cache = directory.path / "cache";
    writeText(source / "StreamingA.slang", "module StreamingA; RWStructuredBuffer<uint> output;\n"
        "[shader(\"compute\")] [numthreads(1,1,1)] void probe(uint3 id : SV_DispatchThreadID) { output[id.x] = 17u; }\n");
    writeText(source / "StreamingB.slang", "module StreamingB; RWStructuredBuffer<uint> output;\n"
        "[shader(\"compute\")] [numthreads(1,1,1)] void probe(uint3 id : SV_DispatchThreadID) { output[id.x] = 29u; }\n");
    const ShaderRequest a{.module = "StreamingA", .entry = "probe", .searchPath = source.string(),
        .descriptorHeapMode = SlangDescriptorHeapMode::Mapped, .optimizationLevel = SlangShaderOptimizationLevel::O1};
    auto b = a;
    b.module = "StreamingB";
    const std::array requests{a, b, a};
    const auto cachePath = cache.string();
    std::mutex mutex;
    bool acceptanceStarted = false;
    std::array<size_t, 3> delivered{};
    std::array<std::vector<uint32_t>, 3> copies;
    SlangWarmupBatchOptions options{.cache = {.cacheDirectory = cachePath.c_str()}, .jobs = 2,
        .onProgress = [&](const SlangWarmupBatchProgress& progress) {
            if (progress.phase && (std::string_view(progress.phase) == "validating" ||
                std::string_view(progress.phase) == "finished")) {
                std::lock_guard lock(mutex);
                acceptanceStarted = true;
                EXPECT_EQ(delivered, (std::array<size_t, 3>{1, 1, 1}));
            }
        },
        .onShaderReady = [&](size_t index, const ShaderCompileResult& shader) {
            std::lock_guard lock(mutex);
            EXPECT_FALSE(acceptanceStarted);
            ASSERT_LT(index, delivered.size());
            EXPECT_FALSE(shader.spirv.empty());
            ++delivered[index];
            copies[index] = shader.spirv;
        }};
    std::string log;
    auto result = ShaderRegistry::instance().getWarmupShadersWithOverrides(requests, options, log);
    ASSERT_TRUE(result) << log;
    EXPECT_EQ(result->sources.existingCacheHits + result->sources.compilerExecutions, 2u);
    ASSERT_EQ(result->sources.shaders.size(), copies.size());
    for (size_t index = 0; index < copies.size(); ++index) { EXPECT_EQ(copies[index], result->sources.shaders[index].spirv); }
    EXPECT_EQ(copies[0], copies[2]);

    options.onProgress = {};
    options.onShaderReady = [](size_t, const ShaderCompileResult&) { throw std::runtime_error("consumer rejected provisional shader"); };
    EXPECT_FALSE(ShaderRegistry::instance().getWarmupShadersWithOverrides(requests, options, log));
    EXPECT_NE(log.find("consumer rejected provisional shader"), std::string::npos);

#ifdef _WIN32
    bool mutated = false;
    options.jobs = 1;
    options.onShaderReady = [&](size_t, const ShaderCompileResult&) {
        if (!mutated) {
            mutated = true;
            writeText(source / "StreamingA.slang", "module StreamingA; // changed after provisional completion\n");
        }
    };
    EXPECT_FALSE(ShaderRegistry::instance().getWarmupShadersWithOverrides(requests, options, log));
    EXPECT_TRUE(mutated);
#endif
}

TEST(ShaderWarmupBatch, SchedulingPrioritizesHeavyEntriesWithinSharedGroups)
{
    const SlangMacroDefine sharc{"SHARC_UPDATE", "1"};
    const SlangShaderDesc light{.moduleName = "Features/PathTracing/OpenPBRRayQueryPathTrace"};
    auto heavy = light;
    heavy.macroDefines = std::span(&sharc, 1);
    const SlangShaderDesc small{.moduleName = "Features/Other/Small"};
    const std::array requests{light, heavy, small};
    std::vector<WarmupGroupPlan> groups{{.requestIndices = {2}}, {.requestIndices = {0, 1}}};
    estimateAndSortWarmupGroups(requests, groups);
    ASSERT_EQ(groups.size(), 2u);
    EXPECT_EQ(groups[0].requestIndices, (std::vector<size_t>{1, 0}));
    EXPECT_EQ(groups[1].requestIndices, (std::vector<size_t>{2}));
}

TEST(ShaderWarmupBatch, RejectedOriginalAliasDoesNotRegisterRepresentativeIdentity)
{
#ifndef _WIN32
    GTEST_SKIP() << "Windows process environment policy injection";
#else
    struct OptimizationEnvironment {
        std::optional<std::string> previous;
        OptimizationEnvironment()
        {
            if (const char* value = std::getenv("METALLIC_SLANG_OPTIMIZATION")) { previous = value; }
            _putenv_s("METALLIC_SLANG_OPTIMIZATION", "O2");
        }
        ~OptimizationEnvironment()
        {
            _putenv_s("METALLIC_SLANG_OPTIMIZATION", previous ? previous->c_str() : "");
        }
    } environment;
    WarmupDirectory directory;
    const auto source = directory.path / "source";
    writeText(source / "UnacceptedAlias.slang", "module UnacceptedAlias; RWStructuredBuffer<uint> output;\n"
        "[shader(\"compute\")] [numthreads(1,1,1)] void probe(uint3 id : SV_DispatchThreadID) { output[id.x] = 371938u; }\n");
    const ShaderRequest automatic{.module = "UnacceptedAlias", .entry = "probe", .searchPath = source.string(),
        .descriptorHeapMode = SlangDescriptorHeapMode::Mapped};
    auto explicitPolicy = automatic;
    explicitPolicy.optimizationLevel = SlangShaderOptimizationLevel::O2;
    const std::array requests{automatic, explicitPolicy};
    const auto cachePath = (directory.path / "cache").string();
    bool changedPolicy = false;
    std::vector<uint32_t> provisional;
    const SlangWarmupBatchOptions options{.cache = {.cacheDirectory = cachePath.c_str()}, .jobs = 1,
        .onProgress = [&](const SlangWarmupBatchProgress& progress) {
            if (!changedPolicy && progress.phase && std::string_view(progress.phase) == "preparing") {
                changedPolicy = true;
                _putenv_s("METALLIC_SLANG_OPTIMIZATION", "O3");
            }
        },
        .onShaderReady = [&](size_t, const ShaderCompileResult& shader) {
            provisional = shader.spirv;
            EXPECT_TRUE(ShaderRegistryIdentityTestAccess::recipe(provisional).moduleName.empty());
        }};
    std::string log;
    EXPECT_FALSE(ShaderRegistry::instance().getWarmupShadersWithOverrides(requests, options, log));
    EXPECT_TRUE(changedPolicy);
    ASSERT_FALSE(provisional.empty());
    EXPECT_NE(log.find("Effective shader request identity changed"), std::string::npos);
    EXPECT_TRUE(ShaderRegistryIdentityTestAccess::recipe(provisional).moduleName.empty());
#endif
}

TEST(ShaderWarmupBatch, RealSlangColdAllHitMixedPrivateHeaderShadowAndOrdinaryCacheFailures)
{
#ifndef _WIN32
    GTEST_SKIP() << "Live epoch qualification uses Windows notifications; fresh fallback is covered separately";
#else
    WarmupDirectory directory;
    const auto source = directory.path / "source", cache = directory.path / "cache";
    writeText(source / "AOnly.h", "#define A_VALUE 17u\n");
    writeText(source / "BatchA.slang", "module BatchA;\n#include \"AOnly.h\"\nRWStructuredBuffer<uint> output;\n"
        "[shader(\"compute\")] [numthreads(1,1,1)] void probe(uint3 id : SV_DispatchThreadID) { output[id.x] = A_VALUE; }\n");
    writeText(source / "BatchB.slang", "module BatchB;\n#ifndef B_VALUE\n#define B_VALUE 29u\n#endif\nRWStructuredBuffer<uint> output;\n"
        "[shader(\"compute\")] [numthreads(1,1,1)] void probe(uint3 id : SV_DispatchThreadID) { output[id.x] = B_VALUE; }\n");
    const auto sourcePath = source.string(), cachePath = cache.string();
    const SlangShaderDesc a{.moduleName = "BatchA", .entryPointName = "probe", .searchPath = sourcePath.c_str(),
        .descriptorHeapMode = SlangDescriptorHeapMode::Mapped, .optimizationLevel = SlangShaderOptimizationLevel::O1,
        .postprocessMode = SlangShaderPostprocessMode::None};
    auto b = a; b.moduleName = "BatchB";
    std::array requests{a, b};
    std::mutex progressMutex;
    std::vector<SlangWarmupBatchProgress> progressEvents;
    bool throwFromProgress = false;
    const SlangWarmupBatchOptions options{.cache = {.cacheDirectory = cachePath.c_str()}, .jobs = 2,
        .onProgress = [&](const SlangWarmupBatchProgress& progress) {
            {
                std::lock_guard lock(progressMutex);
                progressEvents.push_back(progress);
            }
            if (throwFromProgress) { throw std::runtime_error("Diagnostic callback failure"); }
        }};
    const auto checkProgress = [&](std::array<bool, 2> expectedHits) {
        std::lock_guard lock(progressMutex);
        std::vector<std::string> phases;
        std::array<size_t, 2> completionCounts{};
        for (const auto& event : progressEvents) {
            ASSERT_NE(event.phase, nullptr);
            if (std::string_view(event.phase) == "request-complete") {
                // Results may arrive in either order, but only during compilation.
                ASSERT_FALSE(phases.empty());
                EXPECT_EQ(phases.back(), "compiling");
                ASSERT_LT(event.requestIndex, expectedHits.size());
                ++completionCounts[event.requestIndex];
                EXPECT_EQ(event.cacheHit, expectedHits[event.requestIndex]);
            } else {
                EXPECT_EQ(event.requestIndex, std::numeric_limits<size_t>::max());
                phases.emplace_back(event.phase);
            }
        }
        const std::vector<std::string> expectedPhases{
            "preparing", "capturing", "compiling", "validating", "publishing", "finished"};
        EXPECT_EQ(phases, expectedPhases);
        EXPECT_EQ(completionCounts[0], 1u);
        EXPECT_EQ(completionCounts[1], 1u);
        ASSERT_FALSE(progressEvents.empty());
        EXPECT_STREQ(progressEvents.back().phase, "finished");
        progressEvents.clear();
    };
    auto& registry = ShaderRegistry::instance();
    std::string log;
    auto cold = registry.getWarmupShaders(requests, options, log);
    ASSERT_TRUE(cold) << log;
    ASSERT_TRUE(cold->completedAllRequests && cold->completeSourceEpochValidated);
    EXPECT_EQ(cold->compilerExecutions, 2u); EXPECT_EQ(cold->existingCacheHits, 0u); EXPECT_EQ(cold->sessionGroups, 2u);
    checkProgress({false, false});
    auto allHit = registry.getWarmupShaders(requests, options, log);
    ASSERT_TRUE(allHit) << log;
    EXPECT_EQ(allHit->compilerExecutions, 0u); EXPECT_EQ(allHit->existingCacheHits, 2u);
    EXPECT_EQ(allHit->shaders[0].spirv, cold->shaders[0].spirv); EXPECT_EQ(allHit->shaders[1].spirv, cold->shaders[1].spirv);
    checkProgress({true, true});
    const SlangMacroDefine define{"B_VALUE", "41u"};
    b.macroDefines = std::span(&define, 1); requests[1] = b;
    // Exercise concurrent session groups and exceptions on every callback;
    // diagnostic failures must not change compilation or publication acceptance.
    throwFromProgress = true;
    auto mixed = registry.getWarmupShaders(requests, options, log);
    ASSERT_TRUE(mixed) << log;
    EXPECT_EQ(mixed->compilerExecutions, 1u); EXPECT_EQ(mixed->existingCacheHits, 1u);
    EXPECT_EQ(mixed->shaders[0].spirv, cold->shaders[0].spirv); EXPECT_NE(mixed->shaders[1].spirv, cold->shaders[1].spirv);
    checkProgress({true, false});
    bool hit = false;
    const SlangShaderCacheOptions ordinaryOptions{.cacheDirectory = cachePath.c_str(), .outCacheHit = &hit};
    auto ordinary = registry.getShader(a, ordinaryOptions, log);
    ASSERT_TRUE(ordinary) << log; ASSERT_TRUE(hit);
    EXPECT_FALSE(ordinary->metrics.compilerExecuted); EXPECT_EQ(ordinary->spirv, cold->shaders[0].spirv);
    EXPECT_FALSE(ordinary->metrics.sourceEpochReused);
    EXPECT_GT(ordinary->metrics.sourceEpochCaptureTimeNanoseconds, 0u);
    auto reused = registry.getShader(a, ordinaryOptions, log);
    ASSERT_TRUE(reused) << log; ASSERT_TRUE(hit);
    EXPECT_TRUE(reused->metrics.sourceEpochReused);
    EXPECT_EQ(reused->metrics.sourceEpochCaptureTimeNanoseconds, 0u);
    EXPECT_GT(reused->metrics.producerValidationTimeNanoseconds, 0u);
    EXPECT_GT(reused->metrics.sourceValidationTimeNanoseconds, 0u);
    EXPECT_FALSE(reused->metrics.compilerExecuted);
    EXPECT_EQ(reused->spirv, ordinary->spirv);
    const auto headerTime = fs::last_write_time(source / "AOnly.h");
    writeText(source / "AOnly.h", "#define A_VALUE 31u\n"); fs::last_write_time(source / "AOnly.h", headerTime);
    auto changed = registry.getShader(a, ordinaryOptions, log);
    ASSERT_TRUE(changed) << log; EXPECT_FALSE(hit); EXPECT_NE(changed->spirv, cold->shaders[0].spirv);
    EXPECT_FALSE(changed->metrics.sourceEpochReused);

    // Device warmup consumes this batch entry directly. A same-size edit with
    // a restored timestamp must invalidate it as well as the ordinary path.
    const SlangWarmupBatchOptions invalidationOptions{.cache = {.cacheDirectory = cachePath.c_str()}, .jobs = 1};
    writeText(source / "AOnly.h", "#define A_VALUE 47u\n"); fs::last_write_time(source / "AOnly.h", headerTime);
    auto changedBatch = registry.getWarmupShaders(std::span(&a, 1), invalidationOptions, log);
    ASSERT_TRUE(changedBatch) << log;
    ASSERT_TRUE(changedBatch->completedAllRequests && changedBatch->completeSourceEpochValidated);
    EXPECT_EQ(changedBatch->compilerExecutions, 1u); EXPECT_EQ(changedBatch->existingCacheHits, 0u);
    ASSERT_EQ(changedBatch->shaders.size(), 1u);
    EXPECT_NE(changedBatch->shaders[0].spirv, changed->spirv);
    auto changedBatchHit = registry.getWarmupShaders(std::span(&a, 1), invalidationOptions, log);
    ASSERT_TRUE(changedBatchHit) << log;
    EXPECT_EQ(changedBatchHit->compilerExecutions, 0u); EXPECT_EQ(changedBatchHit->existingCacheHits, 1u);
    EXPECT_EQ(changedBatchHit->shaders[0].spirv, changedBatch->shaders[0].spirv);
    auto changedOrdinaryHit = registry.getShader(a, ordinaryOptions, log);
    ASSERT_TRUE(changedOrdinaryHit) << log; EXPECT_TRUE(hit);
    EXPECT_EQ(changedOrdinaryHit->spirv, changedBatch->shaders[0].spirv);

    const auto first = directory.path / "first", second = directory.path / "second";
    fs::create_directories(first); fs::create_directories(second);
    writeText(second / "BatchValues.slang", "module BatchValues; public uint value() { return 17u; }\n");
    writeText(first / "BatchC.slang", "module BatchC; import BatchValues; RWStructuredBuffer<uint> output;\n"
        "[shader(\"compute\")] [numthreads(1,1,1)] void probe(uint3 id : SV_DispatchThreadID) { output[id.x] = value(); }\n");
    const auto firstPath = first.string(), secondPath = second.string(); const char* extra = secondPath.c_str();
    auto c = a; c.moduleName = "BatchC"; c.searchPath = firstPath.c_str(); c.additionalSearchPaths = std::span(&extra, 1);
    auto oldShadow = registry.getShader(c, ordinaryOptions, log); ASSERT_TRUE(oldShadow) << log;
    auto shadowHit = registry.getShader(c, ordinaryOptions, log); ASSERT_TRUE(shadowHit) << log; ASSERT_TRUE(hit);
    writeText(first / "BatchValues.slang", "module BatchValues; public uint value() { return 31u; }\n");
    auto shadow = registry.getShader(c, ordinaryOptions, log); ASSERT_TRUE(shadow) << log;
    EXPECT_FALSE(hit); EXPECT_NE(shadow->spirv, oldShadow->spirv);
    // Removing and then restoring the higher-priority module changes resolver
    // meaning without changing the request or either module's surviving bytes.
    ASSERT_TRUE(fs::remove(first / "BatchValues.slang"));
    auto removedShadowBatch = registry.getWarmupShaders(std::span(&c, 1), invalidationOptions, log);
    ASSERT_TRUE(removedShadowBatch) << log;
    ASSERT_TRUE(removedShadowBatch->completedAllRequests && removedShadowBatch->completeSourceEpochValidated);
    EXPECT_EQ(removedShadowBatch->compilerExecutions, 1u); EXPECT_EQ(removedShadowBatch->existingCacheHits, 0u);
    ASSERT_EQ(removedShadowBatch->shaders.size(), 1u);
    EXPECT_EQ(removedShadowBatch->shaders[0].spirv, oldShadow->spirv);
    writeText(first / "BatchValues.slang", "module BatchValues; public uint value() { return 31u; }\n");
    auto restoredShadowBatch = registry.getWarmupShaders(std::span(&c, 1), invalidationOptions, log);
    ASSERT_TRUE(restoredShadowBatch) << log;
    ASSERT_TRUE(restoredShadowBatch->completedAllRequests && restoredShadowBatch->completeSourceEpochValidated);
    EXPECT_EQ(restoredShadowBatch->compilerExecutions, 1u); EXPECT_EQ(restoredShadowBatch->existingCacheHits, 0u);
    ASSERT_EQ(restoredShadowBatch->shaders.size(), 1u);
    EXPECT_EQ(restoredShadowBatch->shaders[0].spirv, shadow->spirv);
    auto restoredOrdinaryHit = registry.getShader(c, ordinaryOptions, log);
    ASSERT_TRUE(restoredOrdinaryHit) << log; EXPECT_TRUE(hit);
    EXPECT_EQ(restoredOrdinaryHit->spirv, shadow->spirv);
    const auto blocked = directory.path / "cache-is-file"; writeText(blocked, "not a directory");
    const auto blockedPath = blocked.string();
    auto noCache = registry.getShader(c, {.cacheDirectory = blockedPath.c_str()}, log);
    ASSERT_TRUE(noCache) << log; EXPECT_FALSE(noCache->metrics.cacheHit); EXPECT_EQ(noCache->spirv, shadow->spirv);
    auto overlap = registry.getShader(c, {.cacheDirectory = firstPath.c_str()}, log);
    ASSERT_TRUE(overlap) << log; EXPECT_EQ(overlap->spirv, shadow->spirv);
    for (const auto& item : fs::recursive_directory_iterator(first)) { EXPECT_NE(item.path().extension(), ".spv"); }
#endif
}

TEST(ShaderWarmupBatch, IndependentModulesKeepPrivateDependenciesThroughMixedPublication)
{
#ifndef _WIN32
    GTEST_SKIP() << "Live epoch qualification uses Windows notifications";
#else
    for (const size_t jobs : {1u, 2u}) {
        for (const bool shareSessions : {false, true}) {
            SCOPED_TRACE(::testing::Message() << "jobs=" << jobs << ", shareSessions=" << shareSessions);
            WarmupDirectory directory;
            const auto source = directory.path / "source";
            const auto header = source / "AOnly.h", moduleA = source / "IndependentA.slang";
            constexpr std::string_view originalA = "module IndependentA;\n#include \"AOnly.h\"\nRWStructuredBuffer<uint> output;\n"
                "[shader(\"compute\")] [numthreads(1,1,1)] void probe(uint3 id : SV_DispatchThreadID) { output[id.x] = A_VALUE + 1u; }\n";
            constexpr std::string_view editedA = "module IndependentA;\n#include \"AOnly.h\"\nRWStructuredBuffer<uint> output;\n"
                "[shader(\"compute\")] [numthreads(1,1,1)] void probe(uint3 id : SV_DispatchThreadID) { output[id.x] = A_VALUE + 2u; }\n";
            static_assert(originalA.size() == editedA.size());
            writeText(header, "#define A_VALUE 17u\n");
            writeText(moduleA, originalA);
            writeText(source / "IndependentB.slang", "module IndependentB; RWStructuredBuffer<uint> output;\n"
                "[shader(\"compute\")] [numthreads(1,1,1)] void probe(uint3 id : SV_DispatchThreadID) { output[id.x] = 29u; }\n");
            const auto sourcePath = source.string(), cachePath = (directory.path / "cache").string();
            const SlangShaderDesc a{.moduleName = "IndependentA", .entryPointName = "probe", .searchPath = sourcePath.c_str(),
                .descriptorHeapMode = SlangDescriptorHeapMode::Mapped, .optimizationLevel = SlangShaderOptimizationLevel::O1,
                .postprocessMode = SlangShaderPostprocessMode::None};
            auto b = a;
            b.moduleName = "IndependentB";
            const std::array requests{a, b};
            auto& registry = ShaderRegistry::instance();
            std::mutex progressMutex;
            std::array<size_t, 2> completions{};
            std::array<bool, 2> hits{};
            const SlangWarmupBatchOptions options{.cache = {.cacheDirectory = cachePath.c_str()},
                .jobs = jobs, .shareSessions = shareSessions,
                .onProgress = [&](const SlangWarmupBatchProgress& progress) {
                    if (!progress.phase || std::string_view(progress.phase) != "request-complete") { return; }
                    std::lock_guard lock(progressMutex);
                    EXPECT_LT(progress.requestIndex, requests.size());
                    if (progress.requestIndex >= requests.size()) { return; }
                    ++completions[progress.requestIndex];
                    hits[progress.requestIndex] = progress.cacheHit;
                }};
            std::string log;
            const auto batch = [&](std::array<bool, 2> expectedHits) {
                completions = {};
                hits = {};
                auto result = registry.getWarmupShaders(requests, options, log);
                EXPECT_TRUE(result) << log;
                if (result) {
                    EXPECT_TRUE(result->completedAllRequests && result->completeSourceEpochValidated);
                    EXPECT_EQ(result->sessionGroups, 2u);
                    EXPECT_EQ(result->existingCacheHits, size_t(expectedHits[0]) + size_t(expectedHits[1]));
                    EXPECT_EQ(result->compilerExecutions, size_t(!expectedHits[0]) + size_t(!expectedHits[1]));
                    EXPECT_EQ(completions, (std::array<size_t, 2>{1u, 1u}));
                    EXPECT_EQ(hits, expectedHits);
                }
                return result;
            };
            const auto cold = batch({false, false});
            ASSERT_TRUE(cold) << log;
            ASSERT_EQ(cold->shaders.size(), 2u);
            const auto stableB = cold->shaders[1].spirv;

            bool ordinaryHit = false;
            const SlangShaderCacheOptions ordinaryOptions{.cacheDirectory = cachePath.c_str(), .outCacheHit = &ordinaryHit};
            for (const auto& request : requests) {
                const auto ordinary = registry.getShader(request, ordinaryOptions, log);
                ASSERT_TRUE(ordinary) << log;
                EXPECT_TRUE(ordinaryHit);
                EXPECT_FALSE(ordinary->metrics.compilerExecuted);
            }
            const auto allHit = batch({true, true});
            ASSERT_TRUE(allHit) << log;
            EXPECT_EQ(allHit->shaders[0].spirv, cold->shaders[0].spirv);
            EXPECT_EQ(allHit->shaders[1].spirv, stableB);

            const auto headerTime = fs::last_write_time(header);
            writeText(header, "#define A_VALUE 31u\n");
            fs::last_write_time(header, headerTime);
            const auto mixed = batch({false, true});
            ASSERT_TRUE(mixed) << log;
            EXPECT_NE(mixed->shaders[0].spirv, cold->shaders[0].spirv);
            EXPECT_EQ(mixed->shaders[1].spirv, stableB);
            const auto mixedHit = batch({true, true});
            ASSERT_TRUE(mixedHit) << log;
            EXPECT_EQ(mixedHit->shaders[0].spirv, mixed->shaders[0].spirv);

            // Mixed and all-hit publication must not add A's dependencies to B's
            // cache envelope. Ordinary compilation of A must remain batch-readable.
            writeText(header, "#define A_VALUE 47u\n");
            fs::last_write_time(header, headerTime);
            const auto unaffectedOrdinary = registry.getShader(b, ordinaryOptions, log);
            ASSERT_TRUE(unaffectedOrdinary) << log;
            EXPECT_TRUE(ordinaryHit);
            EXPECT_EQ(unaffectedOrdinary->spirv, stableB);
            const auto changedOrdinary = registry.getShader(a, ordinaryOptions, log);
            ASSERT_TRUE(changedOrdinary) << log;
            EXPECT_FALSE(ordinaryHit);
            EXPECT_NE(changedOrdinary->spirv, mixed->shaders[0].spirv);
            const auto ordinaryToBatch = batch({true, true});
            ASSERT_TRUE(ordinaryToBatch) << log;
            EXPECT_EQ(ordinaryToBatch->shaders[0].spirv, changedOrdinary->spirv);

            // Root-module edits have the same isolation contract as private
            // headers, even if byte count and timestamp are unchanged.
            const auto moduleTime = fs::last_write_time(moduleA);
            writeText(moduleA, editedA);
            fs::last_write_time(moduleA, moduleTime);
            const auto rootMixed = batch({false, true});
            ASSERT_TRUE(rootMixed) << log;
            EXPECT_NE(rootMixed->shaders[0].spirv, changedOrdinary->spirv);
            EXPECT_EQ(rootMixed->shaders[1].spirv, stableB);
            const auto finalHit = batch({true, true});
            ASSERT_TRUE(finalHit) << log;
            EXPECT_EQ(finalHit->shaders[0].spirv, rootMixed->shaders[0].spirv);
            EXPECT_EQ(finalHit->shaders[1].spirv, stableB);
        }
    }
#endif
}

TEST(ShaderWarmupBatch, IssuedTokensAcceptedHitUnionAndActualFilePublicationGates)
{
#ifndef _WIN32
    GTEST_SKIP() << "Windows notification epoch contract";
#else
    WarmupDirectory directory;
    const auto source = directory.path / "source", cache = directory.path / "cache";
    const auto a = source / "A.slang", b = source / "B.slang", header = source / "AOnly.h";
    writeText(a, "module A;\n#include \"AOnly.h\"\n"); writeText(b, "module B;\n"); writeText(header, "#define A_VALUE 17u\n");
    const Json graph{{"mappings", Json::array({{{"logical", pathText(source)}, {"physical", pathText(source)}}})}};
    constexpr uint64_t producer = 0x7103;
    slang_shader_cache::Bytes cacheA;
    {
        SlangSnapshotFileSystem snapshot(graph, 1);
        Slang::ComPtr<ISlangBlob> identity;
        ASSERT_TRUE(SLANG_SUCCEEDED(snapshot.getFileUniqueIdentity(pathText(a).c_str(), identity.writeRef())));
        const std::string token(static_cast<const char*>(identity->getBufferPointer()));
        ShaderSourceReadProof readProof; fs::file_time_type time;
        EXPECT_FALSE(snapshot.actualIssuedDependency(token.c_str(), readProof, time));
        deliver(snapshot, a); deliver(snapshot, header);
        ASSERT_TRUE(snapshot.actualIssuedDependency(token.c_str(), readProof, time));
        EXPECT_EQ(readProof.canonicalPath, pathText(a));
        EXPECT_FALSE(snapshot.actualIssuedDependency("999:foreign", readProof, time));
        cacheA = slang_shader_cache::encode(0xa, snapshot.sourceProof(producer), kMinimalCode);
    }
    for (const bool mixed : {false, true}) {
        SlangSnapshotFileSystem snapshot(graph, 2); std::string log;
        slang_shader_cache::CachedPayload decoded;
        ASSERT_TRUE(snapshot.decodeAndAcceptCache(cacheA, 0xa, producer, decoded, log)) << log;
        if (mixed) { deliver(snapshot, b); }
        const auto proof = snapshot.sourceProof(producer);
        EXPECT_TRUE(std::ranges::any_of(proof.actualReads, [&](const auto& item) { return item.canonicalPath == pathText(header); }));
        SlangWarmupCacheTransaction<SlangSnapshotFileSystem> transaction(snapshot, producer, cache / (mixed ? "mixed" : "all-hit"));
        ASSERT_TRUE(transaction.stage({1, 0xa, kMinimalCode, proof}, log));
        if (mixed) { ASSERT_TRUE(transaction.stage({2, 0xb, kMinimalCode, proof}, log)); }
        size_t registered = 0;
        ASSERT_TRUE(transaction.publish(mixed ? 2 : 1, [](const auto& path, std::span<const uint8_t> bytes) {
            writeFile(path, bytes); return true;
        }, [&](size_t) { ++registered; }, log)) << log;
        EXPECT_EQ(registered, mixed ? 2u : 1u);
    }
    {
        SlangSnapshotFileSystem snapshot(graph, 3);
        auto damaged = cacheA;
        slang_shader_cache::Cursor headerCursor{damaged, 24}; uint64_t proofSize = 0;
        ASSERT_TRUE(headerCursor.integer(proofSize, 8));
        damaged[48 + static_cast<size_t>(proofSize)] ^= 1;
        const auto checksum = slang_shader_cache::checksum(std::span<const uint8_t>(damaged).subspan(48));
        for (size_t byte = 0; byte < 8; ++byte) { damaged[40 + byte] = static_cast<uint8_t>(checksum >> (byte * 8)); }
        bool qualifierPassed = false;
        std::string log; slang_shader_cache::CachedPayload decoded;
        EXPECT_FALSE(slang_shader_cache::decode(damaged, 0xa, [&](const auto& old, auto& current) {
            qualifierPassed = snapshot.qualifyCachedProof(old, producer, current, log); return qualifierPassed;
        }, decoded));
        EXPECT_TRUE(qualifierPassed); // Valid proof and CRC, then bad SPIR-V.
        EXPECT_FALSE(snapshot.decodeAndAcceptCache(damaged, 0xa, producer, decoded, log));
        EXPECT_THROW(snapshot.sourceProof(producer), std::runtime_error);
        auto legacy = cacheA; legacy[8] = 2;
        size_t callbacks = 0;
        EXPECT_FALSE(slang_shader_cache::decode(legacy, 0xa, [&](const auto&, auto&) { ++callbacks; return true; }, decoded));
        EXPECT_EQ(callbacks, 0u);
    }
    {
        const auto oldTime = fs::last_write_time(header);
        writeText(header, "#define A_VALUE 31u\n"); fs::last_write_time(header, oldTime);
        SlangSnapshotFileSystem snapshot(graph, 4);
        const auto cached = read(cache / "mixed/000000000000000a.spv");
        std::string log; slang_shader_cache::CachedPayload decoded;
        EXPECT_FALSE(snapshot.decodeAndAcceptCache(cached, 0xa, producer, decoded, log));
        EXPECT_THROW(snapshot.sourceProof(producer), std::runtime_error);
    }
    {
        SlangSnapshotFileSystem snapshot(graph, 5); deliver(snapshot, b);
        const auto callback = +[](SlangPathType, const char*, void*) {};
        EXPECT_TRUE(SLANG_FAILED(snapshot.enumeratePathContents(pathText(directory.path / "outside/missing").c_str(), callback, nullptr)));
        EXPECT_THROW(snapshot.sourceProof(producer), std::runtime_error);
    }
    {
        SlangSnapshotFileSystem snapshot(graph, 6); deliver(snapshot, b);
        writeText(b, "module B; public uint value = 7;\n"); writeText(b, "module B;\n");
        std::string reason;
        bool advanced = false;
        for (size_t attempt = 0; attempt < 100; ++attempt) {
            if (!snapshot.validateNotifications(reason)) { advanced = true; break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        EXPECT_TRUE(advanced);
        EXPECT_FALSE(snapshot.validate(reason)); // Restored bytes still invalidate the old epoch.
        EXPECT_FALSE(snapshot.validateCacheHit(reason));
    }
    for (const std::string mode : {"normal", "writer-failure", "short", "trailing", "damaged", "corrupt-proof", "source-edit"}) {
        fs::create_directories(cache / mode);
        SlangSnapshotFileSystem snapshot(graph, 3); deliver(snapshot, b);
        SlangWarmupCacheTransaction<SlangSnapshotFileSystem> transaction(snapshot, producer, cache / mode);
        const auto proof = snapshot.sourceProof(producer);
        std::string log; ASSERT_TRUE(transaction.stage({1, 0xa, kMinimalCode, proof}, log));
        ASSERT_TRUE(transaction.stage({2, 0xb, kMinimalCode, proof}, log));
        size_t writes = 0, registered = 0;
        const bool published = transaction.publish(2, [&](const auto& path, std::span<const uint8_t> bytes) {
            ++writes;
            EXPECT_EQ(registered, 0u);
            if (writes == 2 && mode == "writer-failure") { return false; }
            slang_shader_cache::Bytes altered(bytes.begin(), bytes.end());
            if (writes == 2) {
                if (mode == "short") { altered.pop_back(); }
                else if (mode == "trailing") { altered.push_back(0); }
                else if (mode == "damaged" || mode == "corrupt-proof") {
                    if (mode == "damaged") { altered.back() ^= 1; }
                    else { altered[slang_shader_cache::kHeaderSize + 4] ^= 1; }
                    const auto checksum = slang_shader_cache::checksum(
                        std::span<const uint8_t>(altered).subspan(slang_shader_cache::kHeaderSize));
                    for (size_t byte = 0; byte < 8; ++byte) { altered[40 + byte] = static_cast<uint8_t>(checksum >> (8 * byte)); }
                }
            }
            writeFile(path, altered);
            if (writes == 2 && mode == "source-edit") {
                const auto timestamp = fs::last_write_time(b);
                writeText(b, "module B; public uint changed = 1;\n");
                fs::last_write_time(b, timestamp);
            }
            return true;
        }, [&](size_t) { EXPECT_EQ(writes, 2u); ++registered; }, log);
        EXPECT_EQ(published, mode == "normal") << mode << ": " << log;
        EXPECT_EQ(writes, 2u);
        EXPECT_EQ(registered, published ? 2u : 0u);
        EXPECT_EQ(transaction.published(), published);
        if (published) {
            EXPECT_EQ(read(cache / mode / "000000000000000a.spv"), slang_shader_cache::encode(0xa, proof, kMinimalCode));
            EXPECT_EQ(read(cache / mode / "000000000000000b.spv"), slang_shader_cache::encode(0xb, proof, kMinimalCode));
        }
    }
#endif
}

TEST(ShaderWarmupBatch, TransactionPreservesDistinctItemProofsWithoutBatchUnion)
{
#ifndef _WIN32
    GTEST_SKIP() << "Windows snapshot proof fixture";
#else
    WarmupDirectory directory;
    const auto source = directory.path / "source", cache = directory.path / "cache";
    const auto a = source / "A.slang", b = source / "B.slang", header = source / "AOnly.h";
    writeText(a, "module A;\n#include \"AOnly.h\"\n");
    writeText(b, "module B;\n");
    writeText(header, "#define A_VALUE 17u\n");
    const Json graph{{"mappings", Json::array({{{"logical", pathText(source)}, {"physical", pathText(source)}}})}};
    constexpr uint64_t producer = 0x7103;
    SlangSnapshotFileSystem snapshot(graph, 2);
    deliver(snapshot, a); deliver(snapshot, header); deliver(snapshot, b);
    ASSERT_EQ(snapshot.sourceProof(producer).actualReads.size(), 3u);
    auto scopeA = snapshot.createProvenanceView();
    auto scopeB = snapshot.createProvenanceView();
    deliver(*scopeA, a); deliver(*scopeA, header);
    const auto proofA = scopeA->sourceProof(producer);
    deliver(*scopeB, b);
    const auto proofB = scopeB->sourceProof(producer);
    ASSERT_EQ(proofA.actualReads.size(), 2u);
    ASSERT_EQ(proofB.actualReads.size(), 1u);
    SlangWarmupCacheTransaction<SlangSnapshotFileSystem> transaction(snapshot, producer, cache);
    std::string log;
    ASSERT_TRUE(transaction.stage({1, 0xa, kMinimalCode, proofA}, log));
    ASSERT_TRUE(transaction.stage({2, 0xb, kMinimalCode, proofB}, log));
    size_t writes = 0, registrations = 0;
    ASSERT_TRUE(transaction.publish(2, [&](const auto& path, std::span<const uint8_t> bytes) {
        ++writes;
        EXPECT_EQ(registrations, 0u);
        writeFile(path, bytes);
        return true;
    }, [&](size_t) {
        EXPECT_EQ(writes, 2u);
        ++registrations;
    }, log)) << log;
    EXPECT_EQ(registrations, 2u);
    const auto bytesA = read(cache / "000000000000000a.spv");
    const auto bytesB = read(cache / "000000000000000b.spv");
    EXPECT_EQ(bytesA, slang_shader_cache::encode(0xa, proofA, kMinimalCode));
    EXPECT_EQ(bytesB, slang_shader_cache::encode(0xb, proofB, kMinimalCode));
    slang_shader_cache::CachedPayload decoded;
    auto acceptedA = snapshot.createProvenanceView();
    ASSERT_TRUE(acceptedA->decodeAndAcceptCache(bytesA, 0xa, producer, decoded, log)) << log;
    EXPECT_EQ(scopeB->sourceProof(producer), proofB);

    const auto headerTime = fs::last_write_time(header);
    writeText(header, "#define A_VALUE 31u\n");
    fs::last_write_time(header, headerTime);
    EXPECT_FALSE(scopeA->validate(log));
    EXPECT_FALSE(scopeB->validate(log));
    SlangSnapshotFileSystem afterEdit(graph, 3);
    EXPECT_TRUE(afterEdit.decodeAndAcceptCache(bytesB, 0xb, producer, decoded, log)) << log;
    EXPECT_EQ(decoded.proof.actualReads, proofB.actualReads);
    EXPECT_FALSE(afterEdit.decodeAndAcceptCache(bytesA, 0xa, producer, decoded, log));
#endif
}

TEST(ShaderWarmupBatch, NamespaceEnumerationPreservesHiddenUnicodeAndEmptyDirectories)
{
#ifndef _WIN32
    GTEST_SKIP() << "Windows snapshot proof fixture";
#else
    for (const bool recursive : {false, true}) {
        WarmupDirectory directory;
        const auto source = directory.path / "source";
        const auto nested = fs::u8path(u8"子目录"), header = nested / fs::u8path(u8"输入.h");
        writeText(source / "Root.slang", "module Root;\n");
        writeText(source / header, "#define NESTED 2u\n");
        fs::create_directories(source / nested / "empty");
        // Set attributes at creation rather than changing them between two
        // captured epochs. The fixture is complete before watchers are queued.
        struct HiddenFile {
            HANDLE handle;
            ~HiddenFile() { if (handle != INVALID_HANDLE_VALUE) { CloseHandle(handle); } }
        } hidden{CreateFileW((source / ".hidden.h").c_str(), GENERIC_WRITE, FILE_SHARE_READ,
            nullptr, CREATE_NEW, FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM, nullptr)};
        ASSERT_NE(hidden.handle, INVALID_HANDLE_VALUE);
        constexpr std::string_view text = "#define VALUE 1u\n";
        DWORD written = 0;
        const BOOL success = WriteFile(hidden.handle, text.data(), static_cast<DWORD>(text.size()), &written, nullptr);
        ASSERT_TRUE(success);
        ASSERT_EQ(written, text.size());
        ASSERT_TRUE(FlushFileBuffers(hidden.handle));
        ASSERT_TRUE(CloseHandle(hidden.handle));
        hidden.handle = INVALID_HANDLE_VALUE;
        const DWORD attributes = GetFileAttributesW((source / ".hidden.h").c_str());
        ASSERT_NE(attributes, INVALID_FILE_ATTRIBUTES);
        ASSERT_EQ(attributes & (FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM), FILE_ATTRIBUTE_HIDDEN | FILE_ATTRIBUTE_SYSTEM);
        const Json graph{{"mappings", Json::array({{{"logical", pathText(source)}, {"physical", pathText(source)},
            {"recursive", recursive}, {"namespace_only", true}}})}};
        std::unique_ptr<SlangSnapshotFileSystem> snapshot;
        for (size_t attempt = 0; attempt < 8; ++attempt) {
            try {
                snapshot = std::make_unique<SlangSnapshotFileSystem>(graph, attempt + 1);
                break;
            } catch (const std::runtime_error& error) {
                // Fixture setup can finish delivering last-write/attribute
                // notifications after the first watcher is queued. Recapture
                // this unchanged fixture; every other failure remains fatal.
                if (attempt == 7 || !std::string_view(error.what()).starts_with(
                    "Unstable snapshot capture: source epoch notification advanced: ")) { throw; }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        }
        ASSERT_TRUE(snapshot);
        deliver(*snapshot, source / "Root.slang");
        // Delivered bytes alone do not list unrelated names. Enumeration makes
        // the answer depend on every captured name, so the root becomes complete.
        ASSERT_TRUE(snapshot->sourceProof(0x7103).roots.front().entries.empty());
        const auto callback = +[](SlangPathType, const char*, void*) {};
        ASSERT_TRUE(SLANG_SUCCEEDED(snapshot->enumeratePathContents(pathText(source).c_str(), callback, nullptr)));
        const auto proof = snapshot->sourceProof(0x7103);
        ASSERT_EQ(proof.roots.size(), 1u);
        EXPECT_TRUE(proof.roots.front().complete);
        const auto& entries = proof.roots.front().entries;
        EXPECT_EQ(entries.size(), recursive ? 5u : 3u);
        const auto expectEntry = [&](const fs::path& relative, ShaderNamespaceEntryKind kind) {
            const auto text = relative.generic_u8string();
            const std::string name(reinterpret_cast<const char*>(text.data()), text.size());
            EXPECT_TRUE(std::ranges::any_of(entries, [&](const auto& entry) {
                return entry.relativePath == name && entry.kind == kind;
            })) << name;
        };
        expectEntry("Root.slang", ShaderNamespaceEntryKind::File);
        expectEntry(".hidden.h", ShaderNamespaceEntryKind::File);
        expectEntry(nested, ShaderNamespaceEntryKind::Directory);
        if (recursive) {
            expectEntry(header, ShaderNamespaceEntryKind::File);
            expectEntry(nested / "empty", ShaderNamespaceEntryKind::Directory);
        }
    }
#endif
}

TEST(ShaderWarmupBatch, CachedProofIgnoresUnrelatedNamesButRejectsObservedChanges)
{
#ifndef _WIN32
    GTEST_SKIP() << "Windows snapshot proof fixture";
#else
    WarmupDirectory directory;
    const auto source = directory.path / "source";
    const auto input = source / "A.slang", probed = source / "Probed", shadow = source / "Shadow.h";
    writeText(input, "module A;\n");
    fs::create_directories(probed);
    const Json graph{{"mappings", Json::array({{{"logical", pathText(source)}, {"physical", pathText(source)}}})}};
    constexpr uint64_t producer = 0x7103;
    slang_shader_cache::Bytes cache;
    {
        SlangSnapshotFileSystem snapshot(graph, 1);
        deliver(snapshot, input);
        SlangPathType type;
        ASSERT_TRUE(SLANG_SUCCEEDED(snapshot.getPathType(pathText(probed).c_str(), &type)));
        ASSERT_TRUE(SLANG_FAILED(snapshot.getPathType(pathText(shadow).c_str(), &type)));
        const auto proof = snapshot.sourceProof(producer);
        ASSERT_EQ(proof.roots.size(), 1u);
        EXPECT_FALSE(proof.roots.front().complete);
        ASSERT_EQ(proof.roots.front().entries.size(), 1u);
        EXPECT_EQ(proof.roots.front().entries.front().relativePath, "Probed");
        EXPECT_EQ(proof.roots.front().entries.front().kind, ShaderNamespaceEntryKind::Directory);
        cache = slang_shader_cache::encode(0xa, proof, kMinimalCode);
    }
    const auto accepts = [&](size_t epoch) {
        SlangSnapshotFileSystem snapshot(graph, epoch);
        std::string log; slang_shader_cache::CachedPayload decoded;
        const bool accepted = snapshot.decodeAndAcceptCache(cache, 0xa, producer, decoded, log);
        if (accepted) { EXPECT_EQ(snapshot.sourceProof(producer).roots.front().entries.size(), 1u); }
        return accepted;
    };
    EXPECT_TRUE(accepts(2));
    // Unrelated additions below the root, including new directories, keep the hit.
    writeText(source / "Unrelated.cpp", "int unrelated;\n");
    fs::create_directories(source / "NewDirectory");
    writeText(source / "NewDirectory" / "Other.h", "#define OTHER 1\n");
    EXPECT_TRUE(accepts(3));
    // A positively observed name that disappears or changes kind rejects it.
    fs::remove(probed);
    EXPECT_FALSE(accepts(4));
    writeText(probed, "now a file\n");
    EXPECT_FALSE(accepts(5));
    fs::remove(probed);
    fs::create_directories(probed);
    EXPECT_TRUE(accepts(6));
    // A recorded miss that now resolves rejects it.
    writeText(shadow, "#define SHADOW 1\n");
    EXPECT_FALSE(accepts(7));

    // Enumeration answers depend on every name: additions reject that proof.
    slang_shader_cache::Bytes enumerated;
    {
        SlangSnapshotFileSystem snapshot(graph, 8);
        deliver(snapshot, input);
        const auto callback = +[](SlangPathType, const char*, void*) {};
        ASSERT_TRUE(SLANG_SUCCEEDED(snapshot.enumeratePathContents(pathText(probed).c_str(), callback, nullptr)));
        const auto proof = snapshot.sourceProof(producer);
        ASSERT_TRUE(proof.roots.front().complete);
        enumerated = slang_shader_cache::encode(0xb, proof, kMinimalCode);
    }
    const auto acceptsEnumerated = [&](size_t epoch) {
        SlangSnapshotFileSystem snapshot(graph, epoch);
        std::string log; slang_shader_cache::CachedPayload decoded;
        return snapshot.decodeAndAcceptCache(enumerated, 0xb, producer, decoded, log);
    };
    EXPECT_TRUE(acceptsEnumerated(9));
    writeText(source / "AddedAfterEnumeration.h", "#define ADDED 1\n");
    EXPECT_FALSE(acceptsEnumerated(10));
#endif
}

TEST(ShaderWarmupBatch, CacheHitValidationReadsOnlyInvocationDependencies)
{
#ifndef _WIN32
    GTEST_SKIP() << "Windows snapshot proof fixture";
#else
    for (const std::string changed : {"Unused.h", "Cached.h", "Delivered.h"}) {
        SCOPED_TRACE(changed);
        WarmupDirectory directory;
        const auto source = directory.path / "source";
        const auto input = source / "A.slang", cachedHeader = source / "Cached.h";
        const auto deliveredHeader = source / "Delivered.h", unused = source / "Unused.h";
        writeText(input, "module A;\n");
        for (const auto& path : {cachedHeader, deliveredHeader, unused}) { writeText(path, "#define VALUE 17u\n"); }
        const auto before = read(source / changed);
        WritableSourceMapping changedBytes(source / changed);
        // A root-only cwd mapping deliberately has no byte-change notification
        // filter. Keep a writable mapping open across the epoch to change bytes
        // without truncation or close-time attribute/timestamp notifications.
        const Json graph{{"mappings", Json::array({{{"logical", pathText(source)}, {"physical", pathText(source)},
            {"recursive", false}, {"namespace_only", true}}})}};
        constexpr uint64_t producer = 0x7103;
        SlangSnapshotFileSystem snapshot(graph, 1);
        deliver(snapshot, input); deliver(snapshot, cachedHeader);
        const auto cache = slang_shader_cache::encode(0xa, snapshot.sourceProof(producer), kMinimalCode);
        // Owner provenance includes an unrelated read. A hit view must use its
        // own accepted-cache and delivered reads, never the owner's union.
        deliver(snapshot, unused);
        auto invocation = snapshot.createProvenanceView();
        std::string reason;
        slang_shader_cache::CachedPayload decoded;
        ASSERT_TRUE(invocation->decodeAndAcceptCache(cache, 0xa, producer, decoded, reason)) << reason;
        deliver(*invocation, deliveredHeader);
        ASSERT_EQ(invocation->sourceProof(producer).actualReads.size(), 3u);
        changedBytes.alterFirstByte();
        auto expected = before;
        expected.front() ^= 1;
        ASSERT_EQ(read(source / changed), expected);
        ASSERT_TRUE(snapshot.validateNotifications(reason)) << reason;
        if (changed == "Unused.h") {
            EXPECT_TRUE(invocation->validateCacheHit(reason)) << reason;
            EXPECT_FALSE(invocation->validate(reason));
        } else {
            EXPECT_FALSE(invocation->validateCacheHit(reason));
        }
        EXPECT_NE(reason.find("physical bytes changed"), std::string::npos) << reason;
    }
#endif
}

TEST(ShaderWarmupBatch, CacheHitValidationChecksOriginalDependencyBytes)
{
#ifndef _WIN32
    GTEST_SKIP() << "Windows snapshot proof fixture";
#else
    WarmupDirectory directory;
    const auto logical = directory.path / "source", physical = directory.path / "frozen";
    const auto input = logical / "A.slang";
    writeText(input, "module A;\n");
    writeText(physical / "A.slang", "module A;\n");
    const auto before = read(input);
    WritableSourceMapping originalBytes(input);
    const Json graph{{"mappings", Json::array({{{"logical", pathText(logical)}, {"physical", pathText(physical)},
        {"recursive", false}, {"namespace_only", true}, {"monitor_original", true}}})}};
    SlangSnapshotFileSystem snapshot(graph, 1);
    auto invocation = snapshot.createProvenanceView();
    deliver(*invocation, input);
    originalBytes.alterFirstByte();
    auto expected = before;
    expected.front() ^= 1;
    ASSERT_EQ(read(input), expected);
    std::string reason;
    ASSERT_TRUE(snapshot.validateNotifications(reason)) << reason;
    EXPECT_FALSE(invocation->validateCacheHit(reason));
    EXPECT_NE(reason.find("original bytes changed"), std::string::npos) << reason;
#endif
}

TEST(ShaderWarmupBatch, CacheHitValidationRejectsNamespaceShadow)
{
#ifndef _WIN32
    GTEST_SKIP() << "Windows snapshot proof fixture";
#else
    WarmupDirectory directory;
    const auto source = directory.path / "source", input = source / "A.slang", missing = source / "Shadow.h";
    writeText(input, "module A;\n");
    const Json graph{{"mappings", Json::array({{{"logical", pathText(source)}, {"physical", pathText(source)},
        {"recursive", false}, {"namespace_only", true}}})}};
    SlangSnapshotFileSystem snapshot(graph, 1);
    auto invocation = snapshot.createProvenanceView();
    deliver(*invocation, input);
    SlangPathType type;
    ASSERT_TRUE(SLANG_FAILED(invocation->getPathType(pathText(missing).c_str(), &type)));
    ASSERT_EQ(invocation->sourceProof(0x7103).negativeLookupPaths.size(), 1u);
    writeText(missing, "#define VALUE 31u\n");
    std::string reason;
    EXPECT_FALSE(invocation->validateCacheHit(reason));
#endif
}

TEST(ShaderWarmupBatch, CacheHitValidationRejectsReparseReplacement)
{
#ifndef _WIN32
    GTEST_SKIP() << "Windows snapshot proof fixture";
#else
    WarmupDirectory directory;
    const auto source = directory.path / "source", input = source / "A.slang";
    const auto nested = source / "nested", target = directory.path / "target";
    writeText(input, "module A;\n");
    fs::create_directories(nested);
    fs::create_directories(target);
    const Json graph{{"mappings", Json::array({{{"logical", pathText(source)}, {"physical", pathText(source)},
        {"recursive", false}, {"namespace_only", true}}})}};
    SlangSnapshotFileSystem snapshot(graph, 1);
    auto invocation = snapshot.createProvenanceView();
    deliver(*invocation, input);
    ASSERT_TRUE(fs::remove(nested));
    if (!CreateSymbolicLinkW(nested.c_str(), target.c_str(),
        SYMBOLIC_LINK_FLAG_DIRECTORY | SYMBOLIC_LINK_FLAG_ALLOW_UNPRIVILEGED_CREATE)) {
        GTEST_SKIP() << "Windows directory symlink unavailable: " << GetLastError();
    }
    std::string reason;
    EXPECT_FALSE(invocation->validateCacheHit(reason));
#endif
}

TEST(ShaderWarmupBatch, GenericSnapshotsKeepPerFileProofQualification)
{
#ifndef _WIN32
    GTEST_SKIP() << "Windows snapshot proof fixture";
#else
    WarmupDirectory directory;
    const auto source = directory.path / "source";
    const auto input = source / "Batch.slang";
    writeText(input, "module Batch;\n");
    const Json graph{{"mappings", Json::array({{{"logical", pathText(source)}, {"physical", pathText(source)}}})}};
    constexpr uint64_t producer = 0x7103;
    ShaderNamespaceProof proof;
    {
        SlangSnapshotFileSystem actual(graph, 1);
        deliver(actual, input);
        proof = actual.sourceProof(producer);
    }
    // This compatible snapshot deliberately has no notification API. Its proof
    // qualification must still run for each actual persisted envelope.
    struct GenericSnapshot {
        ShaderNamespaceProof proof;
        size_t validations = 0, qualifications = 0;
        size_t failAtQualification = 0;
        bool validate(std::string&) { ++validations; return true; }
        ShaderNamespaceProof sourceProof(uint64_t) { return proof; }
        bool qualifyCachedProof(const ShaderNamespaceProof& cached, uint64_t,
            ShaderNamespaceProof& current, std::string&)
        {
            ++qualifications; current = proof;
            if (qualifications == failAtQualification) { return false; }
            return namespaceProofMatches(cached, current);
        }
    } snapshot{proof};
    SlangWarmupCacheTransaction<GenericSnapshot> transaction(snapshot, producer, directory.path / "cache");
    std::string log;
    ASSERT_TRUE(transaction.stage({1, 0xa, kMinimalCode, proof}, log));
    ASSERT_TRUE(transaction.stage({2, 0xb, kMinimalCode, proof}, log));
    size_t writes = 0, registered = 0;
    ASSERT_TRUE(transaction.publish(2, [&](const auto& path, std::span<const uint8_t> bytes) {
        ++writes; EXPECT_EQ(registered, 0u); writeFile(path, bytes); return true;
    }, [&](size_t) {
        EXPECT_EQ(writes, 2u); EXPECT_EQ(snapshot.validations, 3u); ++registered;
    }, log)) << log;
    EXPECT_EQ(registered, 2u);
    EXPECT_EQ(snapshot.qualifications, 3u);
    EXPECT_EQ(snapshot.validations, 3u);

    // Initial proof and the first persisted envelope qualify; rejection of the
    // second persisted envelope must prevent every normal registration.
    GenericSnapshot rejected{proof};
    rejected.failAtQualification = 3;
    SlangWarmupCacheTransaction<GenericSnapshot> failed(rejected, producer, directory.path / "generic-last-rejected");
    ASSERT_TRUE(failed.stage({1, 0xa, kMinimalCode, proof}, log));
    ASSERT_TRUE(failed.stage({2, 0xb, kMinimalCode, proof}, log));
    size_t failedWrites = 0, failedRegistrations = 0;
    EXPECT_FALSE(failed.publish(2, [&](const auto& path, std::span<const uint8_t> bytes) {
        ++failedWrites; EXPECT_EQ(failedRegistrations, 0u); writeFile(path, bytes); return true;
    }, [&](size_t) { ++failedRegistrations; }, log));
    EXPECT_EQ(failedWrites, 2u);
    EXPECT_EQ(rejected.qualifications, 3u);
    EXPECT_EQ(rejected.validations, 2u);
    EXPECT_EQ(failedRegistrations, 0u);
    EXPECT_FALSE(failed.published());
#endif
}

TEST(ShaderWarmupBatch, NormalIdentityRegistrationPreservesMetricsAndStickyAmbiguity)
{
    auto code = kMinimalCode; code[2] = 0x724911;
    ShaderCompileResult shader{.spirv = code}; shader.metrics.totalTimeNanoseconds = 111; shader.metrics.cacheHit = true;
    const SlangShaderDesc desc{.moduleName = "Features/PathTracing/IdentityFixture", .entryPointName = "sourceEntry",
        .descriptorHeapMode = SlangDescriptorHeapMode::Mapped, .optimizationLevel = SlangShaderOptimizationLevel::O1,
        .postprocessMode = SlangShaderPostprocessMode::None};
    ShaderRegistryIdentityTestAccess::registerShader(desc, shader);
    auto identity = ShaderRegistryIdentityTestAccess::recipe(code);
    EXPECT_EQ(identity.moduleName, desc.moduleName); EXPECT_EQ(identity.sourceEntryPoint, desc.entryPointName);
    EXPECT_EQ(identity.descriptorHeapMode, "mapped"); EXPECT_EQ(identity.optimizationLevel, "O1");
    EXPECT_EQ(identity.spirvPostprocess, "none"); EXPECT_FALSE(identity.sourceIdentityAmbiguous);
    ShaderRegistryIdentityTestAccess::registerShader(desc, shader);
    EXPECT_FALSE(ShaderRegistryIdentityTestAccess::recipe(code).sourceIdentityAmbiguous);
    EXPECT_EQ(ShaderRegistryIdentityTestAccess::deviceGroup(code, 0x7147), "ScenePathTracePass");
    auto different = desc; different.moduleName = "Features/GPUDriven/GPUDrivenStreamAsset";
    different.optimizationLevel = SlangShaderOptimizationLevel::O3;
    ShaderRegistryIdentityTestAccess::registerShader(different, shader);
    EXPECT_TRUE(ShaderRegistryIdentityTestAccess::recipe(code).sourceIdentityAmbiguous);
    EXPECT_EQ(ShaderRegistryIdentityTestAccess::recipe(code).moduleName, desc.moduleName);
    EXPECT_EQ(ShaderRegistryIdentityTestAccess::deviceGroup(code, 0x7147), "GPUDrivenStreamAssetPass");
    EXPECT_EQ(shader.metrics.totalTimeNanoseconds, 111u); EXPECT_TRUE(shader.metrics.cacheHit);
}

TEST(ShaderModuleIRCache, RequestOwnsLinkProvidersAndRejectsInvalidInputs)
{
    ShaderRequest original{
        .module = "Consumer",
        .entry = "computeMain",
        .defines = {{"EXTRA_BIAS", "1"}},
        .searchPath = PROJECT_SOURCE_DIR "/tests/editor/shaders",
        .descriptorHeapMode = SlangDescriptorHeapMode::Mapped,
        .optimizationLevel = SlangShaderOptimizationLevel::O1,
        .linkProviders = {
            ShaderLinkProvider::fromModule("FileProvider"),
            ShaderLinkProvider::fromSource("MemProvider", "module MemProvider;\nexport static const uint kScale = 7u;\n",
                "virtual/MemProvider.slang"),
        },
    };
    ShaderRequest copied = original;
    original.linkProviders.clear();
    const ShaderRequest moved = std::move(copied);
    const ShaderRequestView view(moved);
    const auto desc = view.desc();
    ASSERT_EQ(desc.linkProviders.size(), 2u);
    EXPECT_STREQ(desc.linkProviders[0].moduleName, "FileProvider");
    EXPECT_EQ(desc.linkProviders[0].sourceCode, nullptr);
    EXPECT_EQ(desc.linkProviders[0].contentHash, 0u);
    EXPECT_STREQ(desc.linkProviders[1].moduleName, "MemProvider");
    EXPECT_STREQ(desc.linkProviders[1].sourcePath, "virtual/MemProvider.slang");
    EXPECT_NE(desc.linkProviders[1].sourceCode, nullptr);
    EXPECT_EQ(desc.linkProviders[1].contentHash,
        slangLinkProviderContentHash("module MemProvider;\nexport static const uint kScale = 7u;\n"));

    std::string log;
    const auto idExplicitHash = slangShaderRequestIdentity(desc, log);
    ASSERT_TRUE(idExplicitHash) << log;

    // Zero contentHash computes the same canonical identity at the compiler boundary.
    ShaderRequest computedHashReq = moved;
    computedHashReq.linkProviders[1].contentHash = 0;
    const ShaderRequestView computedView(computedHashReq);
    const auto idComputedHash = slangShaderRequestIdentity(computedView.desc(), log);
    ASSERT_TRUE(idComputedHash) << log;
    EXPECT_EQ(*idExplicitHash, *idComputedHash);

    // Distinct provider source, virtual path, order, macro, profile, and descriptor ABI must change identity.
    auto diffSource = moved;
    diffSource.linkProviders[1] = ShaderLinkProvider::fromSource(
        "MemProvider", "module MemProvider;\nexport static const uint kScale = 9u;\n", "virtual/MemProvider.slang");
    const ShaderRequestView diffSourceView(diffSource);
    const auto idDiffSource = slangShaderRequestIdentity(diffSourceView.desc(), log);
    ASSERT_TRUE(idDiffSource) << log;
    EXPECT_NE(*idExplicitHash, *idDiffSource);

    auto diffOrder = moved;
    std::swap(diffOrder.linkProviders[0], diffOrder.linkProviders[1]);
    const ShaderRequestView diffOrderView(diffOrder);
    const auto idDiffOrder = slangShaderRequestIdentity(diffOrderView.desc(), log);
    ASSERT_TRUE(idDiffOrder) << log;
    EXPECT_NE(*idExplicitHash, *idDiffOrder);

    auto diffMacro = moved;
    diffMacro.defines = {{"EXTRA_BIAS", "2"}};
    const ShaderRequestView diffMacroView(diffMacro);
    const auto idDiffMacro = slangShaderRequestIdentity(diffMacroView.desc(), log);
    ASSERT_TRUE(idDiffMacro) << log;
    EXPECT_NE(*idExplicitHash, *idDiffMacro);

    auto nativeA = moved;
    nativeA.descriptorHeapMode = SlangDescriptorHeapMode::Native;
    nativeA.descriptorHeapStrides = {64, 32};
    const ShaderRequestView nativeAView(nativeA);
    const auto idNativeA = slangShaderRequestIdentity(nativeAView.desc(), log);
    ASSERT_TRUE(idNativeA) << log;
    EXPECT_NE(*idExplicitHash, *idNativeA);

    auto nativeB = nativeA;
    nativeB.descriptorHeapStrides = {128, 32};
    const ShaderRequestView nativeBView(nativeB);
    const auto idNativeB = slangShaderRequestIdentity(nativeBView.desc(), log);
    ASSERT_TRUE(idNativeB) << log;
    EXPECT_NE(*idNativeA, *idNativeB);

    // Boundary rejections: stale/mismatched hash, duplicate names, empty module/source, file-backed hash/path.
    auto expectInvalid = [&](SlangShaderDesc badDesc) {
        log.clear();
        const auto identity = slangShaderRequestIdentity(badDesc, log);
        EXPECT_FALSE(identity);
        EXPECT_EQ(identity.error(), Error::InvalidArgument);
        EXPECT_FALSE(log.empty());
    };
    SlangLinkProviderDesc mismatchedHash{.moduleName = "MemProvider", .sourceCode = "module MemProvider;\n", .contentHash = 12345u};
    auto bad = desc; bad.linkProviders = std::span(&mismatchedHash, 1); expectInvalid(bad);
    SlangLinkProviderDesc emptyName{.moduleName = ""};
    bad.linkProviders = std::span(&emptyName, 1); expectInvalid(bad);
    SlangLinkProviderDesc dupPrimary{.moduleName = "Consumer"};
    bad.linkProviders = std::span(&dupPrimary, 1); expectInvalid(bad);
    SlangLinkProviderDesc dupProviders[2]{{.moduleName = "Dup"}, {.moduleName = "Dup"}};
    bad.linkProviders = dupProviders; expectInvalid(bad);
    SlangLinkProviderDesc emptySource{.moduleName = "EmptySrc", .sourceCode = ""};
    bad.linkProviders = std::span(&emptySource, 1); expectInvalid(bad);
    SlangLinkProviderDesc fileWithHash{.moduleName = "FileWithHash", .contentHash = 99u};
    bad.linkProviders = std::span(&fileWithHash, 1); expectInvalid(bad);
    SlangLinkProviderDesc fileWithPath{.moduleName = "FileWithPath", .sourcePath = "virtual/x.slang"};
    bad.linkProviders = std::span(&fileWithPath, 1); expectInvalid(bad);
}

TEST(ShaderModuleIRCache, CodecRejectsMalformedAndStaleEnvelopes)
{
    ShaderNamespaceProof fileProof{
        .schemaVersion = 3,
        .compilerProducerIdentity = 0x123456789abcdef0ull,
        .roots = {{.absolutePath = "C:/Shaders", .exists = true, .recursive = true, .complete = false}},
        .actualReads = {{.canonicalPath = "C:/Shaders/Consumer.slang", .byteSize = 64, .contentHash = 0x42ull}},
    };
    ShaderNamespaceProof memProof = fileProof;
    memProof.actualReads.clear();
    const std::vector<uint8_t> sampleIR{0x53, 0x4c, 0x4e, 0x47, 0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x08};

    // File-backed module rejects empty actualReads; in-memory module allows empty actualReads.
    EXPECT_TRUE(slang_module_ir_cache::encode(0xaa, false, "C:/Shaders/Consumer.slang", memProof, sampleIR).empty());
    const auto fileEncoded = slang_module_ir_cache::encode(0xaa, false, "C:/Shaders/Consumer.slang", fileProof, sampleIR);
    ASSERT_FALSE(fileEncoded.empty());
    const auto memEncoded = slang_module_ir_cache::encode(0xbb, true, "__metallic_provider__/P.slang", memProof, sampleIR);
    ASSERT_FALSE(memEncoded.empty());

    slang_module_ir_cache::CachedModuleIRPayload decoded;
    const auto acceptSame = [](const ShaderNamespaceProof& cached, bool, ShaderNamespaceProof& current) {
        current = cached;
        return true;
    };
    ASSERT_TRUE(slang_module_ir_cache::decode(fileEncoded, 0xaa, acceptSame, decoded));
    EXPECT_FALSE(decoded.inMemorySource);
    EXPECT_EQ(decoded.recordedModulePath, "C:/Shaders/Consumer.slang");
    EXPECT_EQ(decoded.irBytes, sampleIR);

    ASSERT_TRUE(slang_module_ir_cache::decode(memEncoded, 0xbb, acceptSame, decoded));
    EXPECT_TRUE(decoded.inMemorySource);
    EXPECT_EQ(decoded.recordedModulePath, "__metallic_provider__/P.slang");
    EXPECT_EQ(decoded.irBytes, sampleIR);

    // Reject wrong key hash, corrupted checksum, truncated envelope, and stale proof.
    EXPECT_FALSE(slang_module_ir_cache::decode(fileEncoded, 0xac, acceptSame, decoded));
    auto corrupted = fileEncoded;
    corrupted.back() ^= 0xffu;
    EXPECT_FALSE(slang_module_ir_cache::decode(corrupted, 0xaa, acceptSame, decoded));
    EXPECT_FALSE(slang_module_ir_cache::decode(std::span(fileEncoded).subspan(0, fileEncoded.size() - 1), 0xaa, acceptSame, decoded));
    const auto rejectStale = [](const ShaderNamespaceProof&, bool, ShaderNamespaceProof&) { return false; };
    EXPECT_FALSE(slang_module_ir_cache::decode(fileEncoded, 0xaa, rejectStale, decoded));
}

TEST(ShaderModuleIRCache, ReusesConsumerIRAcrossProvidersWithBitExactSpirvAndInvalidatesOnAllChanges)
{
#ifndef _WIN32
    GTEST_SKIP() << "Persistent V3 source proof and module IR cache qualification require Windows notifications";
#else
    WarmupDirectory directory;
    const auto source = directory.path / "source";
    const auto cache = directory.path / "cache";
    const auto irCache = directory.path / "ir-cache";

    writeText(source / "SharedMath.slang",
        "#language slang 2026\n"
        "module SharedMath;\n"
        "public uint sharedBias() { return 10u; }\n");
    writeText(source / "ProviderHelper.slang",
        "#language slang 2026\n"
        "module ProviderHelper;\n"
        "public static const uint kHelperMultiplier = 3u;\n");
    writeText(source / "FileProvider.slang",
        "#language slang 2026\n"
        "module FileProvider;\n"
        "import ProviderHelper;\n"
        "export static const uint kProviderScale = kHelperMultiplier + 2u;\n");
    writeText(source / "Consumer.slang",
        "#language slang 2026\n"
        "module Consumer;\n"
        "import ShaderCore;\n"
        "import SharedMath;\n"
        "using Metallic;\n"
        "extern static const uint kProviderScale;\n"
        "struct ConsumerPush { uint outputBuffer; };\n"
        "#ifndef EXTRA_BIAS\n"
        "#define EXTRA_BIAS 0u\n"
        "#endif\n"
        "[shader(\"compute\")]\n"
        "[numthreads(1, 1, 1)]\n"
        "void computeMain(uint3 id : SV_DispatchThreadID, uniform ConsumerPush push)\n"
        "{\n"
        "    let output = resolveUniform(ResourceHandle<RWStructuredBuffer<uint>>(push.outputBuffer));\n"
        "    output[id.x] = sharedBias() * kProviderScale + EXTRA_BIAS;\n"
        "}\n");

    const std::string sourcePath = source.string();
    const std::string cachePath = cache.string();
    const std::string irCachePath = irCache.string();

    const auto compileFresh = [&](const ShaderRequest& request) -> std::vector<uint32_t> {
        const ShaderRequestView view(request);
        std::string log;
        const auto result = compileSlangShaderToSpirv(view.desc(), {.enableDiskCache = false}, log);
        EXPECT_TRUE(result) << log;
        return result ? result->spirv : std::vector<uint32_t>{};
    };

    const SlangShaderCacheOptions irOptions{
        .cacheDirectory = cachePath.c_str(),
        .enableDiskCache = true,
        .enableModuleIRCache = true,
        .moduleIRCacheDirectory = irCachePath.c_str(),
    };

    auto makeRequest = [&](ShaderLinkProvider provider,
                           std::vector<std::pair<std::string, std::string>> defines = {},
                           SlangDescriptorHeapMode heapMode = SlangDescriptorHeapMode::Mapped,
                           DescriptorHeapShaderStrides strides = {}) {
        return ShaderRequest{
            .module = "Consumer",
            .entry = "computeMain",
            .defines = std::move(defines),
            .searchPath = sourcePath,
            .descriptorHeapMode = heapMode,
            .descriptorHeapStrides = strides,
            .optimizationLevel = SlangShaderOptimizationLevel::O1,
            .linkProviders = {std::move(provider)},
        };
    };

    // 1. Cold compile with in-memory Provider v1 populates Consumer & Provider IR caches.
    const auto reqMemV1 = makeRequest(ShaderLinkProvider::fromSource(
        "MemProvider", "#language slang 2026\nmodule MemProvider;\nexport static const uint kProviderScale = 7u;\n"));
    std::string log;
    const auto memV1 = compileSlangShaderToSpirv(ShaderRequestView(reqMemV1).desc(), irOptions, log);
    ASSERT_TRUE(memV1) << log;
    EXPECT_FALSE(memV1->metrics.cacheHit);
    EXPECT_EQ(memV1->metrics.moduleIRCacheHits, 0u);
    EXPECT_EQ(memV1->metrics.moduleIRCacheMisses, 2u);
    EXPECT_GT(memV1->metrics.moduleIRSerializeTimeNanoseconds, 0u);
    EXPECT_EQ(memV1->spirv, compileFresh(reqMemV1));

    // 2. Switching in-memory provider source invalidates SPIR-V & Provider IR, while REUSING Consumer IR.
    const auto reqMemV2 = makeRequest(ShaderLinkProvider::fromSource(
        "MemProvider", "#language slang 2026\nmodule MemProvider;\nexport static const uint kProviderScale = 13u;\n"));
    const auto memV2 = compileSlangShaderToSpirv(ShaderRequestView(reqMemV2).desc(), irOptions, log);
    ASSERT_TRUE(memV2) << log;
    EXPECT_FALSE(memV2->metrics.cacheHit);
    EXPECT_EQ(memV2->metrics.moduleIRCacheHits, 1u);
    EXPECT_EQ(memV2->metrics.moduleIRCacheMisses, 1u);
    EXPECT_NE(memV2->spirv, memV1->spirv);
    EXPECT_EQ(memV2->spirv, compileFresh(reqMemV2));

    // 3. File-backed provider reuses Consumer IR, caches FileProvider IR, and hits SPIR-V cache on repeat.
    const auto reqFile = makeRequest(ShaderLinkProvider::fromModule("FileProvider"));
    const auto fileFirst = compileSlangShaderToSpirv(ShaderRequestView(reqFile).desc(), irOptions, log);
    ASSERT_TRUE(fileFirst) << log;
    EXPECT_FALSE(fileFirst->metrics.cacheHit);
    EXPECT_EQ(fileFirst->metrics.moduleIRCacheHits, 1u);
    EXPECT_EQ(fileFirst->metrics.moduleIRCacheMisses, 1u);
    EXPECT_EQ(fileFirst->spirv, compileFresh(reqFile));

    const auto fileWarm = compileSlangShaderToSpirv(ShaderRequestView(reqFile).desc(), irOptions, log);
    ASSERT_TRUE(fileWarm) << log;
    EXPECT_TRUE(fileWarm->metrics.cacheHit);
    EXPECT_FALSE(fileWarm->metrics.compilerExecuted);
    EXPECT_EQ(fileWarm->spirv, fileFirst->spirv);

    // 4. Editing FileProvider.slang invalidates SPIR-V and FileProvider IR while still reusing Consumer IR.
    writeText(source / "FileProvider.slang",
        "#language slang 2026\n"
        "module FileProvider;\n"
        "import ProviderHelper;\n"
        "export static const uint kProviderScale = kHelperMultiplier + 19u;\n");
    const auto fileEdited = compileSlangShaderToSpirv(ShaderRequestView(reqFile).desc(), irOptions, log);
    ASSERT_TRUE(fileEdited) << log;
    EXPECT_FALSE(fileEdited->metrics.cacheHit);
    EXPECT_EQ(fileEdited->metrics.moduleIRCacheHits, 1u);
    EXPECT_EQ(fileEdited->metrics.moduleIRCacheMisses, 1u);
    EXPECT_NE(fileEdited->spirv, fileFirst->spirv);
    EXPECT_EQ(fileEdited->spirv, compileFresh(reqFile));

    // 5. Editing ProviderHelper.slang (transitive dependency of FileProvider) invalidates SPIR-V and FileProvider IR.
    writeText(source / "ProviderHelper.slang",
        "#language slang 2026\n"
        "module ProviderHelper;\n"
        "public static const uint kHelperMultiplier = 29u;\n");
    const auto helperEditedForFile = compileSlangShaderToSpirv(ShaderRequestView(reqFile).desc(), irOptions, log);
    ASSERT_TRUE(helperEditedForFile) << log;
    EXPECT_FALSE(helperEditedForFile->metrics.cacheHit);
    EXPECT_EQ(helperEditedForFile->metrics.moduleIRCacheHits, 1u);
    EXPECT_EQ(helperEditedForFile->metrics.moduleIRCacheMisses, 1u);
    EXPECT_NE(helperEditedForFile->spirv, fileEdited->spirv);
    EXPECT_EQ(helperEditedForFile->spirv, compileFresh(reqFile));

    // 6. In-memory provider importing ProviderHelper.slang also invalidates when ProviderHelper.slang changes on disk.
    const auto reqMemImport = makeRequest(ShaderLinkProvider::fromSource(
        "MemImportProvider",
        "#language slang 2026\nmodule MemImportProvider;\nimport ProviderHelper;\n"
        "export static const uint kProviderScale = kHelperMultiplier + 41u;\n"));
    const auto memImportBefore = compileSlangShaderToSpirv(ShaderRequestView(reqMemImport).desc(), irOptions, log);
    ASSERT_TRUE(memImportBefore) << log;
    EXPECT_FALSE(memImportBefore->metrics.cacheHit);
    EXPECT_EQ(memImportBefore->metrics.moduleIRCacheHits, 1u);
    EXPECT_EQ(memImportBefore->metrics.moduleIRCacheMisses, 1u);
    EXPECT_EQ(memImportBefore->spirv, compileFresh(reqMemImport));

    writeText(source / "ProviderHelper.slang",
        "#language slang 2026\n"
        "module ProviderHelper;\n"
        "public static const uint kHelperMultiplier = 53u;\n");
    const auto memImportAfter = compileSlangShaderToSpirv(ShaderRequestView(reqMemImport).desc(), irOptions, log);
    ASSERT_TRUE(memImportAfter) << log;
    EXPECT_FALSE(memImportAfter->metrics.cacheHit);
    EXPECT_EQ(memImportAfter->metrics.moduleIRCacheHits, 1u);
    EXPECT_EQ(memImportAfter->metrics.moduleIRCacheMisses, 1u);
    EXPECT_NE(memImportAfter->spirv, memImportBefore->spirv);
    EXPECT_EQ(memImportAfter->spirv, compileFresh(reqMemImport));

    // 7. Editing SharedMath.slang (transitive dependency of Consumer) invalidates BOTH SPIR-V and Consumer IR.
    writeText(source / "SharedMath.slang",
        "#language slang 2026\n"
        "module SharedMath;\n"
        "public uint sharedBias() { return 77u; }\n");
    const auto consumerDepEdited = compileSlangShaderToSpirv(ShaderRequestView(reqMemV1).desc(), irOptions, log);
    ASSERT_TRUE(consumerDepEdited) << log;
    EXPECT_FALSE(consumerDepEdited->metrics.cacheHit);
    // Consumer IR must miss (SharedMath changed); MemProvider v1 has no dependency on SharedMath so it may hit.
    EXPECT_GE(consumerDepEdited->metrics.moduleIRCacheMisses, 1u);
    EXPECT_NE(consumerDepEdited->spirv, memV1->spirv);
    EXPECT_EQ(consumerDepEdited->spirv, compileFresh(reqMemV1));

    // 8. Macro and Native Descriptor ABI changes separate Module IR cache keys cleanly.
    const auto reqMacro = makeRequest(ShaderLinkProvider::fromModule("FileProvider"), {{"EXTRA_BIAS", "5u"}});
    const auto macroCompiled = compileSlangShaderToSpirv(ShaderRequestView(reqMacro).desc(), irOptions, log);
    ASSERT_TRUE(macroCompiled) << log;
    EXPECT_FALSE(macroCompiled->metrics.cacheHit);
    EXPECT_EQ(macroCompiled->metrics.moduleIRCacheHits, 0u);
    EXPECT_EQ(macroCompiled->metrics.moduleIRCacheMisses, 2u);
    EXPECT_EQ(macroCompiled->spirv, compileFresh(reqMacro));

    const auto reqNative64 = makeRequest(ShaderLinkProvider::fromModule("FileProvider"), {},
        SlangDescriptorHeapMode::Native, {.resource = 64, .sampler = 32});
    const auto native64 = compileSlangShaderToSpirv(ShaderRequestView(reqNative64).desc(), irOptions, log);
    ASSERT_TRUE(native64) << log;
    EXPECT_FALSE(native64->metrics.cacheHit);
    EXPECT_EQ(native64->metrics.moduleIRCacheHits, 0u);
    EXPECT_EQ(native64->metrics.moduleIRCacheMisses, 2u);
    EXPECT_EQ(native64->spirv, compileFresh(reqNative64));

    const auto reqNative128 = makeRequest(ShaderLinkProvider::fromModule("FileProvider"), {},
        SlangDescriptorHeapMode::Native, {.resource = 128, .sampler = 32});
    const auto native128 = compileSlangShaderToSpirv(ShaderRequestView(reqNative128).desc(), irOptions, log);
    ASSERT_TRUE(native128) << log;
    EXPECT_FALSE(native128->metrics.cacheHit);
    EXPECT_EQ(native128->metrics.moduleIRCacheHits, 0u);
    EXPECT_EQ(native128->metrics.moduleIRCacheMisses, 2u);
    EXPECT_NE(native128->spirv, native64->spirv);
    EXPECT_EQ(native128->spirv, compileFresh(reqNative128));

    // 9. Corrupted .mtlir files are rejected and recovered cleanly from source.
    size_t corruptedCount = 0;
    for (const auto& entry : fs::directory_iterator(irCache)) {
        if (entry.path().extension() == ".mtlir") {
            auto bytes = read(entry.path());
            if (!bytes.empty()) {
                bytes.back() ^= 0x5au;
                writeFile(entry.path(), bytes);
                ++corruptedCount;
            }
        }
    }
    ASSERT_GT(corruptedCount, 0u);
    const auto reqRecovered = makeRequest(ShaderLinkProvider::fromSource(
        "MemRecovery", "#language slang 2026\nmodule MemRecovery;\nexport static const uint kProviderScale = 97u;\n"));
    const auto recovered = compileSlangShaderToSpirv(ShaderRequestView(reqRecovered).desc(), irOptions, log);
    ASSERT_TRUE(recovered) << log;
    EXPECT_FALSE(recovered->metrics.cacheHit);
    EXPECT_EQ(recovered->metrics.moduleIRCacheHits, 0u);
    EXPECT_EQ(recovered->metrics.moduleIRCacheMisses, 2u);
    EXPECT_EQ(recovered->spirv, compileFresh(reqRecovered));
#endif
}
} // namespace
