#include "RHITest.h"
#include "Runtime/Render/Core/DeferredShaderCacheWriter.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanNative.h"

#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iterator>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>

namespace metallic::tests {
namespace {

using Clock = std::chrono::steady_clock;

uint64_t elapsedNanoseconds(Clock::time_point begin)
{
    return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
}

struct SaveSample {
    uint64_t callTimeNanoseconds = 0;
    uint64_t flushTimeNanoseconds = 0;
    render::PipelineCacheStats cache;
};

void writeSamples(std::ofstream& file, const std::vector<SaveSample>& samples)
{
    file << '[';
    for (size_t i = 0; i < samples.size(); ++i) {
        if (i != 0) { file << ','; }
        const auto& sample = samples[i];
        file << "{\"call_ns\":" << sample.callTimeNanoseconds
             << ",\"flush_ns\":" << sample.flushTimeNanoseconds
             << ",\"extract_ns\":" << sample.cache.lastExtractTimeNanoseconds
             << ",\"write_ns\":" << sample.cache.lastWriteTimeNanoseconds
             << ",\"save_ns\":" << sample.cache.lastSaveTimeNanoseconds
             << ",\"backend_bytes\":" << sample.cache.backendDataSize << '}';
    }
    file << ']';
}

bool ensureProbeSource(const std::filesystem::path& path, std::string_view content)
{
    std::error_code error;
    if (std::filesystem::is_regular_file(path, error) && !error) {
        std::ifstream existing(path, std::ios::binary);
        std::string current((std::istreambuf_iterator<char>(existing)), std::istreambuf_iterator<char>());
        if (existing && current == content) { return true; }
    }
    std::filesystem::create_directories(path.parent_path(), error);
    if (error) { return false; }
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    output.write(content.data(), std::streamsize(content.size()));
    return bool(output);
}

class PipelineCacheDeferredSaveTest final : public RHITest {
public:
    PipelineCacheDeferredSaveTest()
    {
        type = RHITestType::Resource;
        name = "pipeline_cache_deferred_save_and_snapshot";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        const auto baseDir = std::filesystem::absolute(context.outputDirectory / "pipeline-cache-save");
        const auto root = baseDir / std::to_string(Clock::now().time_since_epoch().count());
        const auto shaderRoot = baseDir / "shared-shaders";
        std::filesystem::create_directories(root);
        if (!ensureProbeSource(shaderRoot / "DeferredCacheProbe.slang",
                "#ifndef SAVE_THREADS\n#define SAVE_THREADS 31\n#endif\n"
                "[shader(\"compute\")] [numthreads(SAVE_THREADS, 1, 1)]\n"
                "void cacheProbeMain(uint3 id : SV_DispatchThreadID) {}\n")) {
            return RHITestResult::fail("could not write cache-save source fixture");
        }
        const std::string sourceRoot = shaderRoot.string();
        const std::string sourceCacheRoot = (baseDir / "shared-spirv").string();
        auto& registry = ShaderRegistry::instance();
        std::vector<std::unique_ptr<ShaderModule>> modules;
        std::string log;
        constexpr uint32_t kVariantCount = 10;
        for (uint32_t i = 0; i < kVariantCount; ++i) {
            const std::string threadCount = std::to_string(31 + i);
            const SlangMacroDefine macro{"SAVE_THREADS", threadCount.c_str()};
            auto code = registry.getShader({.moduleName = "DeferredCacheProbe", .entryPointName = "cacheProbeMain",
                .searchPath = sourceRoot.c_str(), .macroDefines = {&macro, 1}},
                {.cacheDirectory = sourceCacheRoot.c_str()}, log);
            if (!code) { return RHITestResult::fail("cache-save source compilation failed: " + log); }
            auto module = registry.getShaderModule(context.device, {.spirv = code->spirv});
            if (!module) { return RHITestResult::fail("cache-save shader module creation failed"); }
            modules.push_back(std::move(*module));
        }

        const char* useProductionEnv = std::getenv("METALLIC_TEST_PRODUCTION_PSO_CACHE");
        const bool useProductionFixture = useProductionEnv != nullptr && std::string_view(useProductionEnv) == "1";
        const std::filesystem::path productionFixture = PROJECT_SOURCE_DIR "/.cache/pso/ScenePathTracePass.pso";
        const auto syncPath = root / "synchronous.pso";
        const auto deferredPath = root / "deferred.pso";
        std::error_code fileError;
        bool fixtureAvailable = false;
        if (useProductionFixture) {
            fixtureAvailable = std::filesystem::is_regular_file(productionFixture, fileError);
            if (fileError == std::errc::no_such_file_or_directory) { fileError.clear(); }
            if (fileError) { return RHITestResult::fail("could not inspect optional production cache: " + fileError.message()); }
            if (fixtureAvailable) {
                // Keep the user's cache immutable; all native exports target these copies.
                std::filesystem::copy_file(productionFixture, syncPath, fileError);
                if (fileError) { return RHITestResult::fail("could not copy cache fixture: " + fileError.message()); }
                std::filesystem::copy_file(syncPath, deferredPath, fileError);
                if (fileError) { return RHITestResult::fail("could not duplicate cache fixture: " + fileError.message()); }
            }
        } else {
            // Build a small deterministic synthetic seed cache instead of copying and re-exporting
            // a multi-megabyte production .pso on every run. Set METALLIC_TEST_PRODUCTION_PSO_CACHE=1
            // to exercise the full production ScenePathTracePass.pso fixture.
            const SlangMacroDefine seedMacro{"SAVE_THREADS", "30"};
            auto seedCode = registry.getShader({.moduleName = "DeferredCacheProbe", .entryPointName = "cacheProbeMain",
                .searchPath = sourceRoot.c_str(), .macroDefines = {&seedMacro, 1}},
                {.cacheDirectory = sourceCacheRoot.c_str()}, log);
            if (!seedCode) { return RHITestResult::fail("cache-save seed shader compilation failed: " + log); }
            auto seedModule = registry.getShaderModule(context.device, {.spirv = seedCode->spirv});
            if (!seedModule) { return RHITestResult::fail("cache-save seed shader module creation failed"); }
            const auto seedPath = root / "seed.pso";
            const std::string seedPathString = seedPath.string();
            auto seedCache = context.device.createPipelineCache({.filePath = seedPathString.c_str(), .saveOnDestroy = false});
            if (!seedCache) { return RHITestResult::fail("synthetic seed cache creation failed"); }
            auto seedPipeline = context.device.createComputePipeline(
                {.computeShader = {seedModule->get()}, .pipelineCache = seedCache->get()});
            if (!seedPipeline || !(*seedCache)->save()) {
                return RHITestResult::fail("synthetic seed cache persistence failed");
            }
            std::filesystem::copy_file(seedPath, syncPath, fileError);
            if (fileError) { return RHITestResult::fail("could not copy synthetic seed cache: " + fileError.message()); }
            std::filesystem::copy_file(seedPath, deferredPath, fileError);
            if (fileError) { return RHITestResult::fail("could not duplicate synthetic seed cache: " + fileError.message()); }
            fixtureAvailable = true;
        }
        const std::string syncPathString = syncPath.string();
        const std::string deferredPathString = deferredPath.string();
        auto synchronous = context.device.createPipelineCache({.filePath = syncPathString.c_str(), .saveOnDestroy = false});
        auto deferred = context.device.createPipelineCache({.filePath = deferredPathString.c_str(), .saveOnDestroy = false});
        if (!synchronous || !deferred) { return RHITestResult::fail("cache-save fixture creation failed"); }
        const auto initialStats = (*synchronous)->stats();
        if (initialStats.storedPsoCount != (*deferred)->stats().storedPsoCount ||
            initialStats.backendDataSize != (*deferred)->stats().backendDataSize) {
            return RHITestResult::fail("matched cache fixtures did not load identical data");
        }
        const auto createVariant = [&](PipelineCache& cache, uint32_t variant) {
            return context.device.createComputePipeline({.computeShader = {modules[variant].get()}, .pipelineCache = &cache});
        };
        std::vector<uint64_t> hashes(kVariantCount);
        std::vector<SaveSample> syncSamples;
        std::vector<SaveSample> deferredSamples;
        for (uint32_t i = 0; i < 3; ++i) {
            auto pipeline = createVariant(**synchronous, i);
            if (!pipeline || (*pipeline)->pipelineCacheHit()) {
                return RHITestResult::fail("synchronous fixture did not create a new PSO variant");
            }
            hashes[i] = (*pipeline)->psoHash();
            const auto begin = Clock::now();
            const auto saved = (*synchronous)->save();
            const auto elapsed = elapsedNanoseconds(begin);
            const auto stats = (*synchronous)->stats();
            if (!saved || stats.persistedRevision != stats.dirtyRevision || stats.saveCount != i + 1) {
                return RHITestResult::fail("synchronous save did not persist its complete revision");
            }
            syncSamples.push_back({elapsed, 0, stats});
        }

        // A long quiet period isolates queue cost from timer scheduling; flush is
        // the explicit durability boundary. Production uses its default delay.
        // Failed callbacks can be retained until writer destruction, so every
        // captured resource is declared before the writer and outlives it.
        std::atomic_bool saved = false;
        std::atomic_uint burstSaves = 0;
        DeferredShaderCacheWriter writer(std::chrono::milliseconds(30'000), std::chrono::milliseconds(30'000));
        for (uint32_t i = 0; i < 3; ++i) {
            auto pipeline = createVariant(**deferred, i);
            if (!pipeline || (*pipeline)->pipelineCacheHit() || (*pipeline)->psoHash() != hashes[i]) {
                return RHITestResult::fail("deferred fixture changed the matched PSO workload");
            }
            const auto revision = (*deferred)->stats().dirtyRevision;
            saved = false;
            const auto begin = Clock::now();
            writer.request("deferred", revision, [&] {
                const bool succeeded = static_cast<bool>((*deferred)->save());
                saved = succeeded;
                return succeeded;
            });
            const auto enqueueElapsed = elapsedNanoseconds(begin);
            const auto flushBegin = Clock::now();
            writer.flush();
            const auto flushElapsed = elapsedNanoseconds(flushBegin);
            const auto stats = (*deferred)->stats();
            if (!saved.load() || stats.persistedRevision != stats.dirtyRevision || stats.saveCount != i + 1) {
                return RHITestResult::fail("deferred flush did not persist its complete revision");
            }
            deferredSamples.push_back({enqueueElapsed, flushElapsed, stats});
        }
        const auto beforeBurst = (*deferred)->stats().saveCount;
        for (uint32_t i = 3; i < 6; ++i) {
            auto pipeline = createVariant(**deferred, i);
            if (!pipeline || (*pipeline)->pipelineCacheHit()) { return RHITestResult::fail("burst PSO creation failed"); }
            hashes[i] = (*pipeline)->psoHash();
            writer.request("deferred", (*deferred)->stats().dirtyRevision, [&] {
                ++burstSaves;
                return static_cast<bool>((*deferred)->save());
            });
        }
        writer.flush();
        if (burstSaves != 1 || (*deferred)->stats().saveCount != beforeBurst + 1 ||
            (*deferred)->stats().persistedRevision != (*deferred)->stats().dirtyRevision) {
            return RHITestResult::fail("a burst of PSO requests was not coalesced into one complete save");
        }

        auto beforeConcurrent = createVariant(**deferred, 6);
        if (!beforeConcurrent || (*beforeConcurrent)->pipelineCacheHit()) {
            return RHITestResult::fail("concurrent-save seed PSO creation failed");
        }
        hashes[6] = (*beforeConcurrent)->psoHash();
        const auto seedRevision = (*deferred)->stats().dirtyRevision;
        const auto failuresBeforeConcurrent = (*deferred)->stats().saveFailureCount;
        std::promise<void> saveEntered;
        auto entered = saveEntered.get_future();
        auto saveJob = std::async(std::launch::async, [&] {
            saveEntered.set_value();
            return (*deferred)->save();
        });
        entered.wait();
        bool observedSaveInProgress = false;
        const auto observeDeadline = Clock::now() + std::chrono::milliseconds(100);
        while (Clock::now() < observeDeadline && saveJob.wait_for(std::chrono::milliseconds(0)) != std::future_status::ready) {
            if ((*deferred)->stats().saveInProgress) { observedSaveInProgress = true; break; }
            std::this_thread::yield();
        }
        for (uint32_t i = 7; i < kVariantCount; ++i) {
            auto pipeline = createVariant(**deferred, i);
            if (!pipeline || (*pipeline)->pipelineCacheHit()) {
                // Join before returning so no native cache can outlive its owner.
                saveJob.wait();
                return RHITestResult::fail("PSO creation concurrent with cache export failed");
            }
            hashes[i] = (*pipeline)->psoHash();
        }
        const bool concurrentSaveSucceeded = static_cast<bool>(saveJob.get());
        const auto afterConcurrent = (*deferred)->stats();
        if (observedSaveInProgress && concurrentSaveSucceeded &&
            (afterConcurrent.persistedRevision != seedRevision ||
             afterConcurrent.dirtyRevision <= afterConcurrent.persistedRevision)) {
            return RHITestResult::fail("concurrent save committed newer PSO identities outside its captured snapshot");
        }
        // Concurrent native growth can exhaust extraction retries. That attempt
        // must retain its dirty revision so a complete final save can recover.
        if (!(*deferred)->save()) { return RHITestResult::fail("final cache save after concurrent creation failed"); }
        const auto finalStats = (*deferred)->stats();
        if (!concurrentSaveSucceeded && finalStats.saveFailureCount != failuresBeforeConcurrent + 1) {
            return RHITestResult::fail("failed concurrent extraction did not record its retryable failure");
        }
        if (finalStats.saveInProgress || finalStats.dirtyRevision != finalStats.persistedRevision ||
            finalStats.storedPsoCount != initialStats.storedPsoCount + kVariantCount) {
            return RHITestResult::fail("concurrent export lost a newly created PSO or its dirty revision");
        }
        auto reloaded = context.device.createPipelineCache({.filePath = deferredPathString.c_str(), .saveOnDestroy = false});
        if (!reloaded || (*reloaded)->stats().loadStatus != PipelineCacheLoadStatus::Loaded ||
            (*reloaded)->stats().storedPsoCount != finalStats.storedPsoCount) {
            return RHITestResult::fail("deferred cache did not reload all persisted identities");
        }
        for (uint32_t i = 0; i < kVariantCount; ++i) {
            auto pipeline = createVariant(**reloaded, i);
            if (!pipeline || !(*pipeline)->pipelineCacheHit() || (*pipeline)->psoHash() != hashes[i]) {
                return RHITestResult::fail("reloaded cache missed a variant created during deferred/concurrent saving");
            }
        }

        // A failed atomic write must remain dirty and be retryable after repair.
        const auto blockedParent = root / "blocked-parent";
        { std::ofstream blocker(blockedParent); blocker << "owned test fixture"; }
        const std::string retryPath = (blockedParent / "retry.pso").string();
        auto retryCache = context.device.createPipelineCache({.filePath = retryPath.c_str(), .saveOnDestroy = false});
        if (!retryCache) { return RHITestResult::fail("retry cache creation failed"); }
        auto retryPipeline = createVariant(**retryCache, 0);
        if (!retryPipeline || (*retryCache)->save()) { return RHITestResult::fail("blocked cache write did not fail"); }
        const auto failedStats = (*retryCache)->stats();
        if (failedStats.saveFailureCount != 1 || failedStats.dirtyRevision == failedStats.persistedRevision ||
            failedStats.saveInProgress || failedStats.saveCount != 0) {
            return RHITestResult::fail("failed cache write discarded the dirty revision or retained its save lock");
        }
        std::filesystem::remove(blockedParent, fileError);
        if (fileError) { return RHITestResult::fail("could not repair owned cache fixture: " + fileError.message()); }
        std::filesystem::create_directory(blockedParent);
        if (!(*retryCache)->save() || (*retryCache)->stats().dirtyRevision != (*retryCache)->stats().persistedRevision) {
            return RHITestResult::fail("cache write did not recover after repairing its output directory");
        }

        const auto metricsPath = root / "save-metrics.json";
        std::ofstream metrics(metricsPath);
        metrics << "{\"fixture_available\":" << (fixtureAvailable ? "true" : "false")
                << ",\"fixture_loaded\":" << (initialStats.loadStatus == PipelineCacheLoadStatus::Loaded ? "true" : "false")
                << ",\"fixture_backend_bytes\":" << initialStats.backendDataSize << ",\"synchronous\":";
        writeSamples(metrics, syncSamples);
        metrics << ",\"deferred\":";
        writeSamples(metrics, deferredSamples);
        metrics << ",\"burst_save_count\":" << burstSaves.load()
                << ",\"observed_save_in_progress\":" << (observedSaveInProgress ? "true" : "false")
                << ",\"concurrent_save_succeeded\":" << (concurrentSaveSucceeded ? "true" : "false")
                << ",\"reloaded_variant_count\":" << kVariantCount << "}\n";
        if (!metrics) { return RHITestResult::fail("could not write cache-save timing evidence"); }
        return RHITestResult::pass("matched save/queue phase timings, burst coalescing, concurrent export, retry and all variants reloaded; " +
            metricsPath.string());
    }
};
METALLIC_REGISTER_RHI_TEST(PipelineCacheDeferredSaveTest);

class PipelineCacheConcurrentCreateTest final : public RHITest {
    struct NativeCreateOverlap {
        inline static NativeCreateOverlap* active = nullptr;
        VolkDeviceTable& functions;
        PFN_vkCreateComputePipelines create;
        std::mutex mutex;
        std::condition_variable condition;
        uint32_t entered = 0;
        bool released = false;
        bool overlap = false;
        std::chrono::milliseconds arrivalTimeout;
        bool failCreation;

        explicit NativeCreateOverlap(render::Device& device,
            std::chrono::milliseconds timeout = std::chrono::seconds(2), bool fail = false)
            : functions(*const_cast<VolkDeviceTable*>(render::vulkan::nativeDevice(device).functions)),
              create(functions.vkCreateComputePipelines), arrivalTimeout(timeout), failCreation(fail)
        {
            active = this;
            functions.vkCreateComputePipelines = enter;
        }

        ~NativeCreateOverlap()
        {
            functions.vkCreateComputePipelines = create;
            active = nullptr;
        }

        static VKAPI_ATTR VkResult VKAPI_CALL enter(VkDevice device, VkPipelineCache cache, uint32_t count,
            const VkComputePipelineCreateInfo* infos, const VkAllocationCallbacks* allocator, VkPipeline* pipelines)
        {
            auto& capture = *active;
            {
                std::unique_lock lock(capture.mutex);
                if (!capture.released) {
                    if (++capture.entered >= 2) {
                        capture.overlap = true;
                        capture.released = true;
                        capture.condition.notify_all();
                    } else if (!capture.condition.wait_for(lock, capture.arrivalTimeout, [&] { return capture.released; })) {
                        // Bound the failure when an application lock serializes
                        // callers; this is an arrival check, not a speed target.
                        capture.released = true;
                        capture.condition.notify_all();
                    }
                }
            }
            if (capture.failCreation) { return VK_ERROR_OUT_OF_HOST_MEMORY; }
            return capture.create(device, cache, count, infos, allocator, pipelines);
        }
    };

public:
    PipelineCacheConcurrentCreateTest()
    {
        type = RHITestType::Resource;
        name = "pipeline_cache_concurrent_create_save_and_stats";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kVariantCount = 4;
        constexpr uint32_t kWorkerCount = 4;
        constexpr uint32_t kRounds = 8;
        constexpr uint32_t kCreateCount = kWorkerCount * kRounds;
        const auto baseDir = std::filesystem::absolute(context.outputDirectory / "pipeline-cache-concurrent");
        const auto root = baseDir / std::to_string(Clock::now().time_since_epoch().count());
        const auto shaderRoot = baseDir / "shared-shaders";
        std::filesystem::create_directories(root);
        if (!ensureProbeSource(shaderRoot / "ConcurrentCacheProbe.slang",
                "[shader(\"compute\")] [numthreads(CACHE_THREADS, 1, 1)]\n"
                "void computeMain(uint3 id : SV_DispatchThreadID) {}\n")) {
            return RHITestResult::fail("could not write concurrent cache shader fixture");
        }
        const std::string sourceRoot = shaderRoot.string();
        const std::string spirvRoot = (baseDir / "shared-spirv").string();
        std::array<std::unique_ptr<ShaderModule>, kVariantCount> modules;
        for (uint32_t variant = 0; variant < kVariantCount; ++variant) {
            const std::string threads = std::to_string(41 + variant);
            const SlangMacroDefine macro{"CACHE_THREADS", threads.c_str()};
            std::string log;
            auto code = ShaderRegistry::instance().getShader({.moduleName = "ConcurrentCacheProbe",
                .entryPointName = "computeMain", .searchPath = sourceRoot.c_str(), .macroDefines = {&macro, 1}},
                {.cacheDirectory = spirvRoot.c_str()}, log);
            if (!code) { return RHITestResult::fail("concurrent cache shader compilation failed: " + log); }
            auto module = ShaderRegistry::instance().getShaderModule(context.device, {.spirv = code->spirv});
            if (!module) { return RHITestResult::fail("concurrent cache shader module creation failed"); }
            modules[variant] = std::move(*module);
        }
        const std::string cachePath = (root / "shared.pso").string();
        auto cache = context.device.createPipelineCache({.filePath = cachePath.c_str(), .saveOnDestroy = false});
        if (!cache || (*cache)->stats().storedPsoCount != 0) {
            return RHITestResult::fail("concurrent cache fixture must start empty");
        }
        const auto createVariant = [&](PipelineCache& target, uint32_t variant, PipelineCreationStats* output = nullptr) {
            return context.device.createComputePipeline({.computeShader = {modules[variant].get()},
                .usesBindlessHeap = context.device.capabilities().bindlessDescriptorHeap, .pipelineCache = &target}, output);
        };
        struct Creation {
            bool succeeded = false;
            bool hashHit = false;
            uint32_t variant = 0;
            uint64_t hash = 0;
            PipelineCreationStats stats;
            bool outputMatches = false;
        };
        std::array<Creation, kCreateCount> creations{};
        // Installed before workers start and restored after every worker joins.
        // Holding the first native entry open proves that another caller can
        // reach Vulkan without relying on how the driver schedules compilation.
        auto nativeCalls = std::make_unique<NativeCreateOverlap>(context.device);
        std::barrier roundBarrier(kWorkerCount + 1);
        std::array<std::future<void>, kWorkerCount> workers;
        for (uint32_t worker = 0; worker < kWorkerCount; ++worker) {
            workers[worker] = std::async(std::launch::async, [&, worker] {
                for (uint32_t round = 0; round < kRounds; ++round) {
                    // First race insertion of the same previously unseen hash,
                    // then exercise distinct native pipelines in the same cache.
                    auto& result = creations[round * kWorkerCount + worker];
                    result.variant = round < kVariantCount ? round : (round + worker) % kVariantCount;
                    roundBarrier.arrive_and_wait();
                    auto pipeline = createVariant(**cache, result.variant, &result.stats);
                    if (pipeline) {
                        result.succeeded = true;
                        result.hashHit = (*pipeline)->pipelineCacheHit();
                        result.hash = (*pipeline)->psoHash();
                        const auto owned = (*pipeline)->creationStats();
                        result.outputMatches = result.stats.nativeCreateTimeNanoseconds == owned.nativeCreateTimeNanoseconds &&
                            result.stats.driverDurationNanoseconds == owned.driverDurationNanoseconds &&
                            result.stats.cacheLockWaitTimeNanoseconds == owned.cacheLockWaitTimeNanoseconds &&
                            result.stats.feedbackValid == owned.feedbackValid && result.stats.nativeCacheHit == owned.nativeCacheHit;
                    }
                    roundBarrier.arrive_and_wait();
                }
            });
        }
        std::string error;
        const auto require = [&](bool condition, const char* message) {
            if (!condition && error.empty()) { error = message; }
        };
        uint64_t failedSaves = 0;
        uint64_t previousRevision = 0;
        for (uint32_t round = 0; round < kRounds; ++round) {
            roundBarrier.arrive_and_wait();
            const bool saved = static_cast<bool>((*cache)->save());
            failedSaves += uint64_t(!saved);
            const auto snapshot = (*cache)->stats();
            require(snapshot.persistedRevision <= snapshot.dirtyRevision && snapshot.dirtyRevision >= previousRevision,
                "concurrent metadata snapshot lost or overcommitted a revision");
            require(snapshot.missCount == snapshot.sessionPsoCount && snapshot.sessionPsoCount <= kVariantCount &&
                snapshot.hitCount + snapshot.missCount ==
                    snapshot.nativeHitCount + snapshot.nativeMissCount + snapshot.unknownFeedbackCount,
                "concurrent metadata snapshot has inconsistent hash or feedback counts");
            previousRevision = snapshot.dirtyRevision;
            if (saved && snapshot.saveCount != 0) {
                // Only this thread saves; loading its last completed snapshot
                // while workers create cannot include subsequently added hashes.
                auto persisted = context.device.createPipelineCache({.filePath = cachePath.c_str(), .saveOnDestroy = false});
                require(persisted && (*persisted)->stats().loadStatus == PipelineCacheLoadStatus::Loaded &&
                    (*persisted)->stats().storedPsoCount == snapshot.storedPsoCount,
                    "concurrent save produced an invalid or mismatched persistent hash snapshot");
            }
            roundBarrier.arrive_and_wait();
            const auto afterRound = (*cache)->stats();
            require(afterRound.hitCount + afterRound.missCount == (round + 1) * kWorkerCount,
                "concurrent pipeline creation lost an accounting update");
        }
        for (auto& worker : workers) { worker.get(); }
        require(nativeCalls->overlap, "same-cache compute callers could not enter Vulkan concurrently");
        nativeCalls.reset();
        // A growing driver cache may exhaust extraction retries. It must remain
        // dirty until this final quiescent save succeeds, without losing hashes.
        require(static_cast<bool>((*cache)->save()), "final concurrent cache save failed");
        const auto finalStats = (*cache)->stats();
        require(finalStats.sessionPsoCount == kVariantCount && finalStats.storedPsoCount == kVariantCount &&
            finalStats.missCount == kVariantCount && finalStats.hitCount == kCreateCount - kVariantCount &&
            finalStats.persistedRevision == finalStats.dirtyRevision && !finalStats.saveInProgress &&
            finalStats.saveFailureCount == failedSaves,
            "concurrent creation/save lost identities, hit counts, or final revision durability");
        uint64_t hashHits = 0;
        uint64_t nativeHits = 0;
        uint64_t nativeMisses = 0;
        uint64_t unknownFeedback = 0;
        uint64_t expectedRevision = 0;
        std::array<uint64_t, kVariantCount> hashes{};
        for (const auto& result : creations) {
            require(result.succeeded && result.outputMatches && result.stats.nativeCreateTimeNanoseconds > 0,
                "concurrent pipeline creation failed or lost its per-call timing");
            if (hashes[result.variant] == 0) { hashes[result.variant] = result.hash; }
            require(result.hash != 0 && result.hash == hashes[result.variant], "concurrent pipeline hash identity changed");
            hashHits += uint64_t(result.hashHit);
            nativeHits += uint64_t(result.stats.feedbackValid && result.stats.nativeCacheHit);
            nativeMisses += uint64_t(result.stats.feedbackValid && !result.stats.nativeCacheHit);
            unknownFeedback += uint64_t(!result.stats.feedbackValid);
            expectedRevision += uint64_t(!result.hashHit || (result.stats.feedbackValid && !result.stats.nativeCacheHit));
        }
        require(hashHits == finalStats.hitCount && nativeHits == finalStats.nativeHitCount &&
            nativeMisses == finalStats.nativeMissCount && unknownFeedback == finalStats.unknownFeedbackCount &&
            expectedRevision == finalStats.dirtyRevision,
            "per-call feedback does not match concurrent cache counters or dirty revisions");
        auto reloaded = context.device.createPipelineCache({.filePath = cachePath.c_str(), .saveOnDestroy = false});
        require(reloaded && (*reloaded)->stats().loadStatus == PipelineCacheLoadStatus::Loaded &&
            (*reloaded)->stats().storedPsoCount == kVariantCount && (*reloaded)->stats().dirtyRevision == 0,
            "final concurrent cache snapshot did not reload cleanly");
        if (reloaded) {
            for (uint32_t variant = 0; variant < kVariantCount; ++variant) {
                auto pipeline = createVariant(**reloaded, variant);
                require(pipeline && (*pipeline)->pipelineCacheHit() && (*pipeline)->psoHash() == hashes[variant],
                    "reloaded concurrent cache missed a persisted compute variant");
            }
        }
        // The A/B baseline deliberately serializes the same native arrivals.
        auto serialized = context.device.createPipelineCache({.saveOnDestroy = false, .serializeCreation = true});
        require(static_cast<bool>(serialized), "could not create serialized baseline cache");
        if (serialized) {
            NativeCreateOverlap capture(context.device, std::chrono::milliseconds(50));
            std::barrier start(3);
            std::array<PipelineCreationStats, 2> outputs{};
            std::array<std::future<bool>, 2> tasks;
            for (uint32_t worker = 0; worker < tasks.size(); ++worker) {
                tasks[worker] = std::async(std::launch::async, [&, worker] {
                    start.arrive_and_wait();
                    return static_cast<bool>(createVariant(**serialized, worker, &outputs[worker]));
                });
            }
            start.arrive_and_wait();
            for (auto& task : tasks) { require(task.get(), "serialized baseline creation failed"); }
            require(!capture.overlap && outputs[0].cacheLockWaitTimeNanoseconds +
                outputs[1].cacheLockWaitTimeNanoseconds > 0,
                "serialized baseline overlapped native calls or lost lock acquisition wait");
        }
        PipelineCreationStats failedStats{.nativeCreateTimeNanoseconds = 1, .feedbackValid = true};
        require(!context.device.createComputePipeline({}, &failedStats) &&
            failedStats.nativeCreateTimeNanoseconds == 0 && !failedStats.feedbackValid,
            "validation failure did not reset optional per-call feedback");
        failedStats = {.nativeCreateTimeNanoseconds = 1, .feedbackValid = true};
        require(!context.device.createGraphicsPipeline({}, &failedStats) &&
            failedStats.nativeCreateTimeNanoseconds == 0 && !failedStats.feedbackValid,
            "graphics validation failure did not reset optional per-call feedback");
        {
            NativeCreateOverlap failure(context.device, std::chrono::milliseconds(1), true);
            require(!createVariant(**cache, 0, &failedStats) && failedStats.nativeCreateTimeNanoseconds > 0 &&
                !failedStats.feedbackValid && failedStats.driverDurationNanoseconds == 0,
                "native creation failure did not retain independent timing with invalid feedback");
        }
        const std::string mergePath = (root / "merged.pso").string();
        auto merged = context.device.createPipelineCache({.filePath = mergePath.c_str(), .saveOnDestroy = false});
        require(static_cast<bool>(merged), "could not create merge destination cache");
        if (merged) {
            PipelineCache* invalid = merged->get();
            require(!(*merged)->merge({&invalid, 1}), "cache merge accepted its destination as a source");
            invalid = nullptr;
            require(!(*merged)->merge({&invalid, 1}), "cache merge accepted a null source");
            require(static_cast<bool>((*merged)->merge({})) && (*merged)->stats().dirtyRevision == 0,
                "empty cache merge changed metadata");
            std::array<std::unique_ptr<PipelineCache>, 2> shards;
            for (auto& shard : shards) {
                auto created = context.device.createPipelineCache({.saveOnDestroy = false});
                if (!created) { return RHITestResult::fail("could not create disjoint merge source cache"); }
                shard = std::move(*created);
            }
            for (uint32_t variant = 0; variant < kVariantCount; ++variant) {
                require(static_cast<bool>(createVariant(*shards[variant % shards.size()], variant)),
                    "could not populate disjoint merge source caches");
            }
            require(shards[0]->stats().sessionPsoCount == kVariantCount / 2 &&
                shards[1]->stats().sessionPsoCount == kVariantCount / 2,
                "merge sources must contain distinct subsets of known hashes");
            std::array<PipelineCache*, 2> sources{shards[0].get(), shards[1].get()};
            require(static_cast<bool>((*merged)->merge(sources)), "native cache merge failed");
            const auto mergedStats = (*merged)->stats();
            require(mergedStats.storedPsoCount == kVariantCount && mergedStats.sessionPsoCount == 0 &&
                mergedStats.hitCount == 0 && mergedStats.missCount == 0 && mergedStats.dirtyRevision == 1 &&
                static_cast<bool>((*merged)->save()), "cache merge lost identities, creation counts, or pending persistence");
            auto loadedMerge = context.device.createPipelineCache({.filePath = mergePath.c_str(), .saveOnDestroy = false});
            require(loadedMerge && (*loadedMerge)->stats().loadStatus == PipelineCacheLoadStatus::Loaded &&
                (*loadedMerge)->stats().storedPsoCount == kVariantCount,
                "merged cache identities did not survive save and reload");
            if (loadedMerge) {
                for (uint32_t variant = 0; variant < kVariantCount; ++variant) {
                    auto pipeline = createVariant(**loadedMerge, variant);
                    require(pipeline && (*pipeline)->pipelineCacheHit() && (*pipeline)->psoHash() == hashes[variant],
                        "reloaded merged cache missed a known variant");
                }
            }
        }
        if (!error.empty()) { return RHITestResult::fail(error); }
        return RHITestResult::pass("native-call overlap, broad-lock baseline, per-call failure feedback, concurrent save/stats and merged-cache reload");
    }
};
METALLIC_REGISTER_RHI_TEST(PipelineCacheConcurrentCreateTest);

class PipelineCacheOversizedRebuildTest final : public RHITest {
public:
    PipelineCacheOversizedRebuildTest()
    {
        type = RHITestType::Resource;
        name = "pipeline_cache_oversized_rebuild_and_retention";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        struct ScopedLimit {
            std::optional<std::string> previous;
            ScopedLimit()
            {
                if (const char* value = std::getenv("METALLIC_PSO_CACHE_MAX_BYTES")) { previous = value; }
                set(nullptr);
            }
            ~ScopedLimit() { set(previous ? previous->c_str() : nullptr); }
            void set(const char* value)
            {
#ifdef _WIN32
                _putenv_s("METALLIC_PSO_CACHE_MAX_BYTES", value ? value : "");
#else
                if (value) { setenv("METALLIC_PSO_CACHE_MAX_BYTES", value, 1); }
                else { unsetenv("METALLIC_PSO_CACHE_MAX_BYTES"); }
#endif
            }
        } limit;
        const auto baseDir = std::filesystem::absolute(context.outputDirectory / "pipeline-cache-rebuild");
        const auto root = baseDir / std::to_string(Clock::now().time_since_epoch().count());
        const auto shaderRoot = baseDir / "shared-shaders";
        std::filesystem::create_directories(root);
        if (!ensureProbeSource(shaderRoot / "CacheRebuildProbe.slang",
                "module CacheRebuildProbe;\n"
                "[shader(\"compute\")] [numthreads(REBUILD_THREADS, 1, 1)]\n"
                "void rebuildMain(uint3 id : SV_DispatchThreadID) {}\n")) {
            return RHITestResult::fail("could not write rebuild shader fixture");
        }
        const auto sourceRoot = shaderRoot.string();
        const auto sourceCacheRoot = (baseDir / "shared-spirv").string();
        std::array<std::unique_ptr<ShaderModule>, 2> modules;
        auto& registry = ShaderRegistry::instance();
        for (size_t index = 0; index < modules.size(); ++index) {
            const auto threads = std::to_string(37 + index);
            const SlangMacroDefine macro{"REBUILD_THREADS", threads.c_str()};
            std::string log;
            auto code = registry.getShader({.moduleName = "CacheRebuildProbe", .entryPointName = "rebuildMain",
                .searchPath = sourceRoot.c_str(), .macroDefines = {&macro, 1}},
                {.cacheDirectory = sourceCacheRoot.c_str()}, log);
            if (!code) { return RHITestResult::fail("rebuild shader compilation failed: " + log); }
            auto module = registry.getShaderModule(context.device, {.spirv = code->spirv});
            if (!module) { return RHITestResult::fail("rebuild shader module creation failed"); }
            modules[index] = std::move(*module);
        }
        const auto path = (root / "generation.pso").string();
        const auto createVariant = [&](PipelineCache& cache, size_t index) {
            return context.device.createComputePipeline({.computeShader = {modules[index].get()}, .pipelineCache = &cache});
        };
        const auto readBytes = [&] {
            std::ifstream input(path, std::ios::binary);
            return std::vector<char>(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
        };
        uint64_t oldHash = 0;
        {
            auto cache = context.device.createPipelineCache({.filePath = path.c_str(), .saveOnDestroy = false});
            if (!cache) { return RHITestResult::fail("could not create seed cache"); }
            auto pipeline = createVariant(**cache, 0);
            if (!pipeline || !(*cache)->save()) { return RHITestResult::fail("could not persist seed cache"); }
            oldHash = (*pipeline)->psoHash();
        }
        const auto original = readBytes();
        if (original.empty()) { return RHITestResult::fail("seed cache file is empty"); }
        const auto exactSize = std::to_string(original.size());
        for (const char* value : {static_cast<const char*>(nullptr), "", "0", "garbage", "-1", "+1",
                 "1 ", "18446744073709551616", exactSize.c_str()}) {
            limit.set(value);
            {
                auto cache = context.device.createPipelineCache({.filePath = path.c_str(), .saveOnDestroy = true});
                if (!cache || (*cache)->stats().loadStatus != PipelineCacheLoadStatus::Loaded ||
                    (*cache)->stats().storedPsoCount != 1) {
                    return RHITestResult::fail("disabled/invalid/exact-size limit changed normal loading");
                }
            }
            if (readBytes() != original) { return RHITestResult::fail("unchanged loaded cache rewrote its file"); }
        }
        limit.set("1");
        {
            auto cache = context.device.createPipelineCache({.filePath = path.c_str(), .saveOnDestroy = true});
            if (!cache || (*cache)->stats().storedPsoCount != 0 || (*cache)->stats().backendDataSize != 0 ||
                (*cache)->stats().dirtyRevision != 0 || !(*cache)->save() || (*cache)->stats().saveCount != 0) {
                return RHITestResult::fail("oversized cache did not start empty with no pending save");
            }
        }
        if (readBytes() != original) { return RHITestResult::fail("empty rebuild discarded the old cache file"); }
        uint64_t newHash = 0;
        {
            auto cache = context.device.createPipelineCache({.filePath = path.c_str(), .saveOnDestroy = false});
            if (!cache) { return RHITestResult::fail("could not create replacement generation"); }
            auto pipeline = createVariant(**cache, 1);
            if (!pipeline || (*pipeline)->pipelineCacheHit() || readBytes() != original) {
                return RHITestResult::fail("replacement creation loaded or modified the previous generation");
            }
            newHash = (*pipeline)->psoHash();
            if (newHash == oldHash || !(*cache)->save() || (*cache)->stats().storedPsoCount != 1) {
                return RHITestResult::fail("replacement save retained old hashes or failed");
            }
        }
        if (readBytes() == original) { return RHITestResult::fail("replacement generation was not persisted"); }
        limit.set(nullptr);
        auto cache = context.device.createPipelineCache({.filePath = path.c_str(), .saveOnDestroy = false});
        if (!cache || (*cache)->stats().loadStatus != PipelineCacheLoadStatus::Loaded ||
            (*cache)->stats().storedPsoCount != 1) {
            return RHITestResult::fail("replacement generation did not reload as one stored PSO");
        }
        auto newPipeline = createVariant(**cache, 1);
        auto oldPipeline = createVariant(**cache, 0);
        if (!newPipeline || !oldPipeline || !(*newPipeline)->pipelineCacheHit() ||
            (*newPipeline)->psoHash() != newHash || (*oldPipeline)->pipelineCacheHit() ||
            (*oldPipeline)->psoHash() != oldHash) {
            return RHITestResult::fail("replacement retained the old identity or lost the new identity");
        }
        return RHITestResult::pass("strict byte threshold, untouched empty rebuild and atomic single-generation replacement");
    }
};
METALLIC_REGISTER_RHI_TEST(PipelineCacheOversizedRebuildTest);

class ShaderRegistryDeferredTeardownTest final : public RHITest {
public:
    ShaderRegistryDeferredTeardownTest()
    {
        type = RHITestType::Resource;
        name = "shader_registry_deferred_save_device_teardown";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        const uint64_t nonce = static_cast<uint64_t>(Clock::now().time_since_epoch().count());
        const auto root = std::filesystem::absolute(context.outputDirectory / "registry-save-teardown" / std::to_string(nonce));
        std::filesystem::create_directories(root);
        const std::string moduleName = "DeferredLifetime" + std::to_string(nonce);
        {
            // Nonce constants survive optimization in the vertex output, giving
            // this test a new source identity and a newly owned Registry group.
            std::ofstream source(root / (moduleName + ".slang"));
            source << "[shader(\"vertex\")] float4 lifetimeVertexMain(uint id : SV_VertexID) : SV_Position {\n"
                   << "return float4(float(id & 1u) + asfloat(" << (0x3f000000u | uint32_t(nonce & 0x007fffffu))
                   << "u), float((id >> 1u) & 1u) + asfloat(" << (0x3f000000u | uint32_t((nonce >> 23u) & 0x007fffffu))
                   << "u), 0.0, 1.0); }\n"
                      "[shader(\"fragment\")] float4 lifetimeFragmentMain() : SV_Target { return float4(0.0, 1.0, 0.0, 1.0); }\n";
            if (!source) { return RHITestResult::fail("could not write teardown source fixture"); }
        }
        const std::string sourceRoot = root.string();
        const std::string sourceCacheRoot = (root / "spirv").string();
        auto& registry = ShaderRegistry::instance();
        std::string log;
        auto vertexCode = registry.getShader({.moduleName = moduleName.c_str(), .entryPointName = "lifetimeVertexMain",
            .searchPath = sourceRoot.c_str()}, {.cacheDirectory = sourceCacheRoot.c_str()}, log);
        auto fragmentCode = registry.getShader({.moduleName = moduleName.c_str(), .entryPointName = "lifetimeFragmentMain",
            .searchPath = sourceRoot.c_str()}, {.cacheDirectory = sourceCacheRoot.c_str()}, log);
        if (!vertexCode || !fragmentCode) { return RHITestResult::fail("teardown source compilation failed: " + log); }
        const DeviceDesc desc{.applicationName = "Registry deferred save teardown", .enableValidation = context.enableValidation};
        uint64_t savedHash = 0;
        std::string group;
        {
            auto device = createDevice(desc);
            if (!device) { return RHITestResult::fail("first teardown device creation failed"); }
            auto vertex = registry.getShaderModule(**device, {.spirv = vertexCode->spirv});
            auto fragment = registry.getShaderModule(**device, {.spirv = fragmentCode->spirv});
            if (!vertex || !fragment) { return RHITestResult::fail("first teardown shader creation failed"); }
            auto pipeline = registry.getGraphicsPipeline(**device, {.vertexShader = {vertex->get()},
                .fragmentShader = {fragment->get()}, .colorFormats = {Format::RGBA8Unorm}, .colorAttachmentCount = 1});
            if (!pipeline || (*pipeline)->pipelineCacheHit()) { return RHITestResult::fail("first teardown PSO was not cold"); }
            savedHash = (*pipeline)->psoHash();
            auto stats = registry.pipelineCacheStats(**device);
            if (!stats || stats->size() != 1 || stats->front().cache.dirtyRevision == 0) {
                return RHITestResult::fail("teardown device did not enqueue a new dirty PSO");
            }
            group = stats->front().group;
            // Deliberately omit flush: destruction must drain the device worker.
        }
        auto device = createDevice(desc);
        if (!device) { return RHITestResult::fail("second teardown device creation failed"); }
        auto vertex = registry.getShaderModule(**device, {.spirv = vertexCode->spirv});
        auto fragment = registry.getShaderModule(**device, {.spirv = fragmentCode->spirv});
        if (!vertex || !fragment) { return RHITestResult::fail("second teardown shader creation failed"); }
        auto pipeline = registry.getGraphicsPipeline(**device, {.vertexShader = {vertex->get()},
            .fragmentShader = {fragment->get()}, .colorFormats = {Format::RGBA8Unorm}, .colorAttachmentCount = 1});
        auto stats = registry.pipelineCacheStats(**device);
        if (!pipeline || !(*pipeline)->pipelineCacheHit() || (*pipeline)->psoHash() != savedHash ||
            !stats || stats->size() != 1 || stats->front().group != group ||
            stats->front().cache.loadStatus != PipelineCacheLoadStatus::Loaded || stats->front().cache.storedPsoCount != 1) {
            return RHITestResult::fail("device teardown did not persist a pending Registry cache before native destruction");
        }
        return RHITestResult::pass("pending worker save drained at device teardown and an independent device reloaded its PSO");
    }
};
METALLIC_REGISTER_RHI_TEST(ShaderRegistryDeferredTeardownTest);

} // namespace
} // namespace metallic::tests
