#include "Runtime/Render/Core/SamplePipelineCache.h"

#include "Runtime/Debug/DebugHash.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/GAPI/PipelineStateHash.h"
#include "Runtime/Render/GAPI/Vulkan/DescriptorHeapShaderABI.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanNative.h"
#include "Runtime/Render/RenderGraph/RenderGraphNode.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <system_error>
#include <thread>
#include <unordered_set>

#include <json.hpp>
#include <spdlog/spdlog.h>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#undef DeviceCapabilities
#endif

namespace metallic::render {
namespace {

using Json = nlohmann::json;
constexpr size_t kResidentPipelineLimit = 512;
constexpr uint32_t kManifestVersion = 2;

std::atomic<std::shared_ptr<SamplePipelineCache::Recording>> activeRecording;

std::filesystem::path sampleCacheRoot()
{
    if (const auto* path = std::getenv("METALLIC_SAMPLE_PSO_DIRECTORY"); path && *path) { return path; }
    return std::filesystem::path(PROJECT_SOURCE_DIR) / ".cache" / "sample-pso";
}

std::string hashWords(std::span<const uint32_t> spirv)
{
    return debug::debugSha256({reinterpret_cast<const uint8_t*>(spirv.data()), spirv.size_bytes()});
}

std::string recipeName(PipelineRecipeType type, uint64_t hash)
{
    return std::to_string(static_cast<uint32_t>(type)) + "-" + std::to_string(hash) + ".recipe.json";
}

bool recipePushDataAbiMatches(const PipelineRecipe& recipe, std::string& reason)
{
    reason.clear();
    if (!recipe.usesBindlessHeap) {
        if (recipe.bindlessUserPushDataSize != 0u) {
            reason = "non-bindless recipe declares non-zero bindlessUserPushDataSize";
            return false;
        }
        return true;
    }
    if (recipe.type == PipelineRecipeType::Compute) {
        if ((recipe.bindlessUserPushDataSize & 3u) != 0u) {
            reason = "unaligned bindlessUserPushDataSize";
            return false;
        }
        return vulkan::validateBindlessPushDataSize(
            recipe.computeShader.spirv,
            recipe.computeShader.entryPoint.c_str(),
            recipe.bindlessUserPushDataSize,
            reason);
    }
    if (recipe.type == PipelineRecipeType::Graphics) {
        for (const PipelineRecipeShader* stage : {
                 &recipe.vertexShader, &recipe.taskShader, &recipe.meshShader, &recipe.fragmentShader}) {
            if (stage->spirv.empty()) { continue; }
            uint32_t requiredBytes = 0;
            if (!vulkan::inspectSpirvPushConstantSize(
                    stage->spirv, stage->entryPoint.c_str(), requiredBytes, reason)) {
                return false;
            }
        }
        return true;
    }
    return true;
}

std::string recipeShaderLabel(const PipelineRecipe& recipe)
{
    if (recipe.type == PipelineRecipeType::Compute) {
        return !recipe.computeShader.sourceEntryPoint.empty()
            ? recipe.computeShader.sourceEntryPoint : recipe.computeShader.entryPoint;
    }
    for (const PipelineRecipeShader* stage : {
             &recipe.meshShader, &recipe.vertexShader, &recipe.fragmentShader, &recipe.taskShader}) {
        if (!stage->spirv.empty()) {
            return !stage->sourceEntryPoint.empty() ? stage->sourceEntryPoint : stage->entryPoint;
        }
    }
    return "<unnamed>";
}

Json shaderRequest(const SlangShaderDesc& desc, const std::string& identity)
{
    Json macros = Json::array();
    for (const auto& macro : desc.macroDefines) { macros.push_back({macro.name, macro.value ? macro.value : "1"}); }
    return {{"identity", identity}, {"module", desc.moduleName}, {"entry", desc.entryPointName},
        {"root", desc.searchPath}, {"profile", desc.profileName ? desc.profileName : kDefaultSlangProfileName},
        {"paths", std::vector<std::string>(desc.additionalSearchPaths.begin(), desc.additionalSearchPaths.end())},
        {"capabilities", std::vector<std::string>(desc.capabilities.begin(), desc.capabilities.end())}, {"macros", std::move(macros)},
        {"heap", static_cast<uint32_t>(desc.descriptorHeapMode)},
        {"resourceStride", desc.descriptorHeapStrides.resource}, {"samplerStride", desc.descriptorHeapStrides.sampler},
        {"optimization", static_cast<uint32_t>(desc.optimizationLevel)}, {"postprocess", static_cast<uint32_t>(desc.postprocessMode)}};
}

struct ParsedManifestShader {
    Json source;
    std::string identity;
    ShaderRequest request;
    SlangShaderPostprocessMode postprocess = SlangShaderPostprocessMode::SlangDeadBranches;
};

bool parseManifestShader(const Json& source, ParsedManifestShader& out, std::string& log)
{
    out = {};
    out.source = source;
    out.identity = source.at("identity").get<std::string>();
    out.request.module = source.at("module").get<std::string>();
    out.request.entry = source.at("entry").get<std::string>();
    out.request.searchPath = source.at("root").get<std::string>();
    out.request.profile = source.at("profile").get<std::string>();
    out.request.searchPaths = source.at("paths").get<std::vector<std::string>>();
    out.request.capabilities = source.at("capabilities").get<std::vector<std::string>>();
    out.request.defines = source.at("macros").get<std::vector<std::pair<std::string, std::string>>>();
    out.request.descriptorHeapStrides.resource = source.at("resourceStride").get<uint32_t>();
    out.request.descriptorHeapStrides.sampler = source.at("samplerStride").get<uint32_t>();
    const auto heap = source.at("heap").get<uint32_t>();
    const auto optimization = source.at("optimization").get<uint32_t>();
    const auto postprocess = source.at("postprocess").get<uint32_t>();
    if (heap > static_cast<uint32_t>(SlangDescriptorHeapMode::Native) ||
        optimization > static_cast<uint32_t>(SlangShaderOptimizationLevel::O3) ||
        postprocess > static_cast<uint32_t>(SlangShaderPostprocessMode::SlangDeadBranches)) {
        return false;
    }
    out.request.descriptorHeapMode = static_cast<SlangDescriptorHeapMode>(heap);
    out.request.optimizationLevel = static_cast<SlangShaderOptimizationLevel>(optimization);
    out.postprocess = static_cast<SlangShaderPostprocessMode>(postprocess);
    const ShaderRequestView view(out.request);
    auto desc = view.desc();
    desc.postprocessMode = out.postprocess;
    auto identity = slangShaderRequestIdentity(desc, log);
    return identity && debug::debugSha256(*identity) == out.identity;
}

Result<ShaderCompileResult> warmShader(const ParsedManifestShader& parsed, std::string& log)
{
    const ShaderRequestView view(parsed.request);
    auto desc = view.desc();
    desc.postprocessMode = parsed.postprocess;
    return ShaderRegistry::instance().getShader(desc, log);
}

void writeManifest(const std::filesystem::path& path, const Json& manifest)
{
    const auto temporary = path.parent_path() / ("manifest-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".tmp");
    try {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        output << manifest.dump(2) << '\n';
        output.close();
        if (!output) { throw std::runtime_error("Could not write sample PSO manifest"); }
#if defined(_WIN32)
        if (!MoveFileExW(temporary.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
            throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "Could not publish sample PSO manifest");
        }
#else
        std::filesystem::rename(temporary, path);
#endif
    } catch (...) {
        std::error_code error;
        std::filesystem::remove(temporary, error);
        throw;
    }
}

} // namespace

struct SamplePipelineCache::Prefetch {
    struct ParsedRecipe {
        std::string name;
        PipelineRecipe recipe;
    };
    std::filesystem::path directory;
    Json sourceRequests = Json::array();
    std::unordered_set<std::string> sourceIdentities;
    std::unordered_set<std::string> observedSourceIdentities;
    std::unordered_set<std::string> currentShaders;
    std::vector<ParsedRecipe> recipes;
    std::vector<std::string> evictedPipelineNames;
    std::vector<std::string> deferredNames;
    size_t shaderCompilations = 0;
    size_t skippedShaders = 0;
    size_t skippedPipelines = 0;
};

class SamplePipelineCache::Recording {
public:
    Device* device = nullptr;
    std::filesystem::path directory;
    std::string sampleId;
    std::mutex mutex;
    Json sourceRequests = Json::array();
    std::unordered_set<std::string> sourceIdentities;
    std::unordered_set<std::string> observedSourceIdentities;
    std::vector<std::string> pipelineNames;
    std::unordered_set<std::string> pipelineKeys;
    std::vector<PipelineRecipe> pending;
    bool dirty = false;
    std::vector<std::unique_ptr<ComputePipeline>> computePipelines;
    std::vector<std::unique_ptr<GraphicsPipeline>> graphicsPipelines;

    void warmup(const std::shared_ptr<Prefetch>& prefetched);
    void save();
};

std::shared_ptr<SamplePipelineCache::Prefetch> SamplePipelineCache::prefetch(std::string_view sampleId)
{
    if (sampleId.empty()) { return {}; }
    const auto begin = std::chrono::steady_clock::now();
    const auto root = sampleCacheRoot();
    std::error_code ec;
    if (!std::filesystem::exists(root, ec) || !std::filesystem::is_directory(root, ec)) {
        return {};
    }

    std::filesystem::path bestDir;
    Json bestManifest;
    std::filesystem::file_time_type bestTime{};
    bool foundBest = false;
    for (const auto& entry : std::filesystem::directory_iterator(root, ec)) {
        if (!entry.is_directory(ec)) { continue; }
        const auto manifestPath = entry.path() / "manifest.json";
        if (!std::filesystem::is_regular_file(manifestPath, ec)) { continue; }
        try {
            const auto manifest = Json::parse(std::ifstream(manifestPath));
            if (manifest.value("version", 0u) != kManifestVersion ||
                manifest.value("sample", std::string{}) != sampleId ||
                !manifest.contains("shaders") || !manifest.at("shaders").is_array() ||
                !manifest.contains("pipelines") || !manifest.at("pipelines").is_array()) {
                continue;
            }
            const auto writeTime = std::filesystem::last_write_time(manifestPath, ec);
            if (!foundBest || writeTime > bestTime) {
                foundBest = true;
                bestTime = writeTime;
                bestDir = entry.path();
                bestManifest = manifest;
            }
        } catch (...) {
            continue;
        }
    }
    if (!foundBest) { return {}; }

    auto result = std::make_shared<Prefetch>();
    result->directory = bestDir;
    auto& registry = ShaderRegistry::instance();
    const size_t workerBudget = std::clamp<size_t>(std::thread::hardware_concurrency(), 1u, 8u);

    std::vector<ParsedManifestShader> parsedShaders;
    parsedShaders.reserve(bestManifest.at("shaders").size());
    for (const auto& source : bestManifest.at("shaders")) {
        ParsedManifestShader parsed;
        std::string parseLog;
        if (!parseManifestShader(source, parsed, parseLog)) {
            ++result->skippedShaders;
            continue;
        }
        parsedShaders.push_back(std::move(parsed));
    }

    if (!parsedShaders.empty()) {
        std::vector<std::unique_ptr<ShaderRequestView>> views;
        std::vector<SlangShaderDesc> descs;
        views.reserve(parsedShaders.size());
        descs.reserve(parsedShaders.size());
        for (const auto& parsed : parsedShaders) {
            views.push_back(std::make_unique<ShaderRequestView>(parsed.request));
            auto desc = views.back()->desc();
            desc.postprocessMode = parsed.postprocess;
            descs.push_back(desc);
        }
        std::string batchLog;
        auto batch = registry.getWarmupShaders(descs, {.jobs = workerBudget, .shareSessions = true}, batchLog);
        if (batch && batch->shaders.size() == parsedShaders.size()) {
            for (size_t i = 0; i < parsedShaders.size(); ++i) {
                const auto& compiled = batch->shaders[i];
                result->shaderCompilations += compiled.metrics.compilerExecuted;
                result->currentShaders.insert(hashWords(compiled.spirv));
                if (result->sourceIdentities.insert(parsedShaders[i].identity).second) {
                    result->sourceRequests.push_back(parsedShaders[i].source);
                }
            }
        } else {
            std::vector<Result<ShaderCompileResult>> individual(parsedShaders.size(), makeError(Error::Failure));
            std::atomic<size_t> nextShader{0};
            const size_t threads = std::min(workerBudget, parsedShaders.size());
            std::vector<std::jthread> workers;
            workers.reserve(threads);
            for (size_t w = 0; w < threads; ++w) {
                workers.emplace_back([&] {
                    for (;;) {
                        const size_t idx = nextShader.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= parsedShaders.size()) { return; }
                        std::string shaderLog;
                        individual[idx] = warmShader(parsedShaders[idx], shaderLog);
                    }
                });
            }
            workers.clear();
            for (size_t i = 0; i < parsedShaders.size(); ++i) {
                if (!individual[i]) { ++result->skippedShaders; continue; }
                result->shaderCompilations += individual[i]->metrics.compilerExecuted;
                result->currentShaders.insert(hashWords(individual[i]->spirv));
                if (result->sourceIdentities.insert(parsedShaders[i].identity).second) {
                    result->sourceRequests.push_back(parsedShaders[i].source);
                }
            }
        }
    }

    const auto stageMatchesCurrent = [&](const PipelineRecipeShader& shader) -> bool {
        return shader.spirv.empty() || result->currentShaders.contains(hashWords(shader.spirv));
    };

    struct CandidateFile {
        std::string name;
        std::optional<PipelineRecipe> recipe;
        std::string shaderLabel;
        std::string evictionReason;
    };
    std::vector<CandidateFile> candidates;
    std::unordered_set<std::string> seenManifestNames;
    candidates.reserve(std::min<size_t>(bestManifest.at("pipelines").size(), kResidentPipelineLimit));
    for (const auto& entry : bestManifest.at("pipelines")) {
        const auto name = entry.get<std::string>();
        const std::filesystem::path filename(name);
        if (filename.empty() || filename != filename.filename() || filename.extension() != ".json") {
            ++result->skippedPipelines;
            continue;
        }
        if (!seenManifestNames.insert(name).second) { continue; }
        if (candidates.size() == kResidentPipelineLimit) {
            result->deferredNames.push_back(name);
            continue;
        }
        candidates.push_back(CandidateFile{.name = name});
    }

    if (!candidates.empty()) {
        const auto parseFile = [&](CandidateFile& candidate) {
            std::string recipeLog;
            auto recipe = readPipelineRecipe(bestDir / candidate.name, recipeLog);
            if (!recipe || candidate.name != recipeName(recipe->type, recipe->expectedPsoHash)) { return; }
            if (recipe->type == PipelineRecipeType::Compute) {
                if (recipe->computeShader.spirv.empty() || !stageMatchesCurrent(recipe->computeShader)) { return; }
            } else if (recipe->type == PipelineRecipeType::Graphics) {
                if (!stageMatchesCurrent(recipe->vertexShader) ||
                    !stageMatchesCurrent(recipe->taskShader) ||
                    !stageMatchesCurrent(recipe->meshShader) ||
                    !stageMatchesCurrent(recipe->fragmentShader)) {
                    return;
                }
            } else {
                return;
            }
            std::string pushReason;
            if (!recipePushDataAbiMatches(*recipe, pushReason)) {
                candidate.shaderLabel = recipeShaderLabel(*recipe);
                candidate.evictionReason = std::move(pushReason);
                return;
            }
            candidate.recipe = std::move(*recipe);
        };
        const size_t parseThreads = std::min(workerBudget, candidates.size());
        if (parseThreads > 1) {
            std::atomic<size_t> nextCandidate{0};
            std::vector<std::jthread> workers;
            workers.reserve(parseThreads);
            for (size_t w = 0; w < parseThreads; ++w) {
                workers.emplace_back([&] {
                    for (;;) {
                        const size_t idx = nextCandidate.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= candidates.size()) { return; }
                        parseFile(candidates[idx]);
                    }
                });
            }
        } else {
            for (auto& candidate : candidates) { parseFile(candidate); }
        }
    }

    result->recipes.reserve(candidates.size());
    for (auto& candidate : candidates) {
        if (candidate.recipe) {
            result->recipes.push_back({std::move(candidate.name), std::move(*candidate.recipe)});
        } else {
            if (!candidate.evictionReason.empty()) {
                spdlog::info("[Sample PSO] Evicting stale recipe '{}' ({}): {}",
                    candidate.name, candidate.shaderLabel, candidate.evictionReason);
            }
            result->evictedPipelineNames.push_back(std::move(candidate.name));
            ++result->skippedPipelines;
        }
    }

    spdlog::info("[Sample PSO] Prefetched '{}' shaders={} sourceCompiles={} recipes={} skippedShaders={} skippedPipelines={} ms={:.1f}",
        sampleId, result->sourceRequests.size(), result->shaderCompilations, result->recipes.size(),
        result->skippedShaders, result->skippedPipelines,
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
    return result;
}

void SamplePipelineCache::Recording::warmup(const std::shared_ptr<Prefetch>& prefetched)
{
    const auto begin = std::chrono::steady_clock::now();
    auto& registry = ShaderRegistry::instance();
    auto deferral = registry.deferPipelineCacheSaves(*device);
    const size_t workerBudget = std::clamp<size_t>(std::thread::hardware_concurrency(), 1u, 8u);

    struct PipelineWarmupJob {
        std::string name;
        PipelineRecipe recipe;
        std::unique_ptr<ShaderModule> computeModule;
        uint64_t estimatedDurationNs = 0;
        std::unique_ptr<ComputePipeline> computePipeline;
        std::unique_ptr<GraphicsPipeline> graphicsPipeline;
        bool succeeded = false;
    };

    size_t shaderCompilations = 0;
    size_t skippedShaders = 0;
    size_t skippedPipelines = 0;
    std::vector<PipelineWarmupJob> jobs;
    std::vector<std::string> evictedRecipeFiles;
    std::vector<std::string> deferredNames;

    if (prefetched && prefetched->directory == directory) {
        spdlog::info("[Sample PSO] Begin warmup '{}' from prefetched manifest '{}'", sampleId, (directory / "manifest.json").string());
        sourceRequests = prefetched->sourceRequests;
        sourceIdentities = prefetched->sourceIdentities;
        shaderCompilations = prefetched->shaderCompilations;
        skippedShaders = prefetched->skippedShaders;
        skippedPipelines = prefetched->skippedPipelines;
        evictedRecipeFiles = prefetched->evictedPipelineNames;
        deferredNames = prefetched->deferredNames;

        std::vector<std::optional<PipelineWarmupJob>> prepared(prefetched->recipes.size());
        const auto prepareFromPrefetch = [&](size_t idx) {
            const auto& item = prefetched->recipes[idx];
            if (item.recipe.type == PipelineRecipeType::Compute) {
                auto module = registry.getShaderModule(*device, {
                    .spirv = item.recipe.computeShader.spirv,
                    .debugName = item.recipe.computeShader.sourceEntryPoint.c_str(),
                });
                if (!module) { return; }
                const auto desc = item.recipe.computeDesc(module->get());
                if (detail::computePipelineStateHash(desc) != item.recipe.expectedPsoHash) { return; }
                uint64_t estimateNs = 0;
                if (auto est = registry.estimateComputePipelineWarmup(*device, desc)) {
                    estimateNs = est->historicalTimeNanoseconds;
                }
                prepared[idx] = PipelineWarmupJob{
                    .name = item.name,
                    .recipe = item.recipe,
                    .computeModule = std::move(*module),
                    .estimatedDurationNs = estimateNs,
                };
            } else if (item.recipe.type == PipelineRecipeType::Graphics) {
                prepared[idx] = PipelineWarmupJob{
                    .name = item.name,
                    .recipe = item.recipe,
                };
            }
        };
        const size_t prepThreads = std::min(workerBudget, prefetched->recipes.size());
        if (prepThreads > 1) {
            std::atomic<size_t> nextIdx{0};
            std::vector<std::jthread> workers;
            workers.reserve(prepThreads);
            for (size_t w = 0; w < prepThreads; ++w) {
                workers.emplace_back([&] {
                    for (;;) {
                        const size_t idx = nextIdx.fetch_add(1, std::memory_order_relaxed);
                        if (idx >= prefetched->recipes.size()) { return; }
                        prepareFromPrefetch(idx);
                    }
                });
            }
        } else {
            for (size_t idx = 0; idx < prefetched->recipes.size(); ++idx) { prepareFromPrefetch(idx); }
        }
        jobs.reserve(prepared.size());
        for (size_t idx = 0; idx < prepared.size(); ++idx) {
            if (prepared[idx]) {
                jobs.push_back(std::move(*prepared[idx]));
            } else {
                evictedRecipeFiles.push_back(prefetched->recipes[idx].name);
                ++skippedPipelines;
            }
        }
    } else {
        const auto path = directory / "manifest.json";
        if (!std::filesystem::exists(path)) {
            spdlog::info("[Sample PSO] Recording '{}' to '{}'", sampleId, path.string());
            return;
        }
        const auto manifest = Json::parse(std::ifstream(path));
        if (manifest.at("version") != kManifestVersion || manifest.at("sample") != sampleId ||
            !manifest.at("shaders").is_array() || !manifest.at("pipelines").is_array()) {
            throw std::runtime_error("Incompatible sample PSO manifest");
        }
        spdlog::info("[Sample PSO] Begin warmup '{}' from '{}'", sampleId, path.string());

        std::unordered_set<std::string> currentShaders;
        std::vector<ParsedManifestShader> parsedShaders;
        parsedShaders.reserve(manifest.at("shaders").size());
        for (const auto& source : manifest.at("shaders")) {
            ParsedManifestShader parsed;
            std::string parseLog;
            if (!parseManifestShader(source, parsed, parseLog)) {
                ++skippedShaders;
                continue;
            }
            parsedShaders.push_back(std::move(parsed));
        }

        if (!parsedShaders.empty()) {
            std::vector<std::unique_ptr<ShaderRequestView>> views;
            std::vector<SlangShaderDesc> descs;
            views.reserve(parsedShaders.size());
            descs.reserve(parsedShaders.size());
            for (const auto& parsed : parsedShaders) {
                views.push_back(std::make_unique<ShaderRequestView>(parsed.request));
                auto desc = views.back()->desc();
                desc.postprocessMode = parsed.postprocess;
                descs.push_back(desc);
            }
            std::string batchLog;
            auto batch = registry.getWarmupShaders(descs, {.jobs = workerBudget, .shareSessions = true}, batchLog);
            if (batch && batch->shaders.size() == parsedShaders.size()) {
                for (size_t i = 0; i < parsedShaders.size(); ++i) {
                    const auto& compiled = batch->shaders[i];
                    shaderCompilations += compiled.metrics.compilerExecuted;
                    currentShaders.insert(hashWords(compiled.spirv));
                    if (sourceIdentities.insert(parsedShaders[i].identity).second) {
                        sourceRequests.push_back(parsedShaders[i].source);
                    }
                }
            } else {
                // Fall back to parallel per-shader acquisition if any single entry in an
                // older manifest fails compilation, preserving warmup for all other shaders.
                std::vector<Result<ShaderCompileResult>> individual(parsedShaders.size(), makeError(Error::Failure));
                std::atomic<size_t> nextShader{0};
                const size_t threads = std::min(workerBudget, parsedShaders.size());
                std::vector<std::jthread> workers;
                workers.reserve(threads);
                for (size_t w = 0; w < threads; ++w) {
                    workers.emplace_back([&] {
                        for (;;) {
                            const size_t idx = nextShader.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= parsedShaders.size()) { return; }
                            std::string shaderLog;
                            individual[idx] = warmShader(parsedShaders[idx], shaderLog);
                        }
                    });
                }
                workers.clear();
                for (size_t i = 0; i < parsedShaders.size(); ++i) {
                    if (!individual[i]) { ++skippedShaders; continue; }
                    shaderCompilations += individual[i]->metrics.compilerExecuted;
                    currentShaders.insert(hashWords(individual[i]->spirv));
                    if (sourceIdentities.insert(parsedShaders[i].identity).second) {
                        sourceRequests.push_back(parsedShaders[i].source);
                    }
                }
            }
        }

        const auto stageMatchesCurrent = [&](const PipelineRecipeShader& shader) -> bool {
            return shader.spirv.empty() || currentShaders.contains(hashWords(shader.spirv));
        };

        struct CandidateRecipe {
            std::string name;
            std::optional<PipelineWarmupJob> job;
            std::string shaderLabel;
            std::string evictionReason;
        };
        std::vector<CandidateRecipe> candidates;
        std::unordered_set<std::string> seenManifestNames;
        candidates.reserve(std::min<size_t>(manifest.at("pipelines").size(), kResidentPipelineLimit));
        for (const auto& entry : manifest.at("pipelines")) {
            const auto name = entry.get<std::string>();
            const std::filesystem::path filename(name);
            if (filename.empty() || filename != filename.filename() || filename.extension() != ".json") {
                ++skippedPipelines;
                continue;
            }
            if (!seenManifestNames.insert(name).second || pipelineKeys.contains(name)) { continue; }
            if (candidates.size() == kResidentPipelineLimit) {
                deferredNames.push_back(name);
                continue;
            }
            candidates.push_back(CandidateRecipe{.name = name});
        }

        if (!candidates.empty()) {
            const auto parseCandidate = [&](CandidateRecipe& candidate) {
                std::string recipeLog;
                auto recipe = readPipelineRecipe(directory / candidate.name, recipeLog);
                if (!recipe || candidate.name != recipeName(recipe->type, recipe->expectedPsoHash)) { return; }
                if (recipe->type == PipelineRecipeType::Compute) {
                    if (recipe->computeShader.spirv.empty() || !stageMatchesCurrent(recipe->computeShader)) { return; }
                    std::string pushReason;
                    if (!recipePushDataAbiMatches(*recipe, pushReason)) {
                        candidate.shaderLabel = recipeShaderLabel(*recipe);
                        candidate.evictionReason = std::move(pushReason);
                        return;
                    }
                    auto module = registry.getShaderModule(*device, {
                        .spirv = recipe->computeShader.spirv,
                        .debugName = recipe->computeShader.sourceEntryPoint.c_str(),
                    });
                    if (!module) { return; }
                    const auto desc = recipe->computeDesc(module->get());
                    if (detail::computePipelineStateHash(desc) != recipe->expectedPsoHash) { return; }
                    uint64_t estimateNs = 0;
                    if (auto est = registry.estimateComputePipelineWarmup(*device, desc)) {
                        estimateNs = est->historicalTimeNanoseconds;
                    }
                    candidate.job = PipelineWarmupJob{
                        .name = candidate.name,
                        .recipe = std::move(*recipe),
                        .computeModule = std::move(*module),
                        .estimatedDurationNs = estimateNs,
                    };
                } else if (recipe->type == PipelineRecipeType::Graphics) {
                    if (!stageMatchesCurrent(recipe->vertexShader) ||
                        !stageMatchesCurrent(recipe->taskShader) ||
                        !stageMatchesCurrent(recipe->meshShader) ||
                        !stageMatchesCurrent(recipe->fragmentShader)) {
                        return;
                    }
                    std::string pushReason;
                    if (!recipePushDataAbiMatches(*recipe, pushReason)) {
                        candidate.shaderLabel = recipeShaderLabel(*recipe);
                        candidate.evictionReason = std::move(pushReason);
                        return;
                    }
                    candidate.job = PipelineWarmupJob{
                        .name = candidate.name,
                        .recipe = std::move(*recipe),
                    };
                }
            };
            const size_t parseThreads = std::min(workerBudget, candidates.size());
            if (parseThreads > 1) {
                std::atomic<size_t> nextCandidate{0};
                std::vector<std::jthread> workers;
                workers.reserve(parseThreads);
                for (size_t w = 0; w < parseThreads; ++w) {
                    workers.emplace_back([&] {
                        for (;;) {
                            const size_t idx = nextCandidate.fetch_add(1, std::memory_order_relaxed);
                            if (idx >= candidates.size()) { return; }
                            parseCandidate(candidates[idx]);
                        }
                    });
                }
            } else {
                for (auto& candidate : candidates) { parseCandidate(candidate); }
            }
        }

        jobs.reserve(candidates.size());
        for (auto& candidate : candidates) {
            if (candidate.job) {
                jobs.push_back(std::move(*candidate.job));
            } else {
                if (!candidate.evictionReason.empty()) {
                    spdlog::info("[Sample PSO] Evicting stale recipe '{}' ({}): {}",
                        candidate.name, candidate.shaderLabel, candidate.evictionReason);
                }
                evictedRecipeFiles.push_back(std::move(candidate.name));
                ++skippedPipelines;
            }
        }
    }

    if (!jobs.empty()) {
        // Schedule heaviest historical compute pipelines first (LPT) so long-pole
        // PSOs start immediately alongside smaller pipelines across worker threads.
        std::vector<size_t> order(jobs.size());
        for (size_t i = 0; i < jobs.size(); ++i) { order[i] = i; }
        std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
            if (jobs[a].estimatedDurationNs != jobs[b].estimatedDurationNs) {
                return jobs[a].estimatedDurationNs > jobs[b].estimatedDurationNs;
            }
            return a < b;
        });

        const auto executeJob = [&](PipelineWarmupJob& job) {
            if (job.recipe.type == PipelineRecipeType::Compute) {
                const auto desc = job.recipe.computeDesc(job.computeModule.get());
                auto pipeline = registry.getComputePipeline(*device, desc);
                if (!pipeline || (*pipeline)->psoHash() != job.recipe.expectedPsoHash) { return; }
                job.computePipeline = std::move(*pipeline);
                job.succeeded = true;
                return;
            }
            const auto makeModule = [&](const PipelineRecipeShader& shader) -> Result<std::unique_ptr<ShaderModule>> {
                if (shader.spirv.empty()) { return std::unique_ptr<ShaderModule>{}; }
                return registry.getShaderModule(*device, {.spirv = shader.spirv, .debugName = shader.sourceEntryPoint.c_str()});
            };
            auto vertex = makeModule(job.recipe.vertexShader);
            auto task = makeModule(job.recipe.taskShader);
            auto mesh = makeModule(job.recipe.meshShader);
            auto fragment = makeModule(job.recipe.fragmentShader);
            if (!vertex || !task || !mesh || !fragment) { return; }
            const auto desc = job.recipe.graphicsDesc(vertex->get(), task->get(), mesh->get(), fragment->get());
            if (detail::graphicsPipelineStateHash(desc) != job.recipe.expectedPsoHash) { return; }
            auto pipeline = registry.getGraphicsPipeline(*device, desc);
            if (!pipeline || (*pipeline)->psoHash() != job.recipe.expectedPsoHash) { return; }
            job.graphicsPipeline = std::move(*pipeline);
            job.succeeded = true;
        };

        const size_t pipelineThreads = std::min(workerBudget, jobs.size());
        if (pipelineThreads > 1) {
            std::atomic<size_t> nextOrder{0};
            std::vector<std::jthread> workers;
            workers.reserve(pipelineThreads);
            for (size_t w = 0; w < pipelineThreads; ++w) {
                workers.emplace_back([&] {
                    for (;;) {
                        const size_t slot = nextOrder.fetch_add(1, std::memory_order_relaxed);
                        if (slot >= order.size()) { return; }
                        executeJob(jobs[order[slot]]);
                    }
                });
            }
        } else {
            for (size_t idx : order) { executeJob(jobs[idx]); }
        }

        for (auto& job : jobs) {
            if (!job.succeeded) {
                evictedRecipeFiles.push_back(std::move(job.name));
                ++skippedPipelines;
                continue;
            }
            if (job.computePipeline) { computePipelines.push_back(std::move(job.computePipeline)); }
            if (job.graphicsPipeline) { graphicsPipelines.push_back(std::move(job.graphicsPipeline)); }
            pipelineKeys.insert(job.name);
            pipelineNames.push_back(std::move(job.name));
        }
    }
    for (auto& name : deferredNames) {
        pipelineKeys.insert(name);
        pipelineNames.push_back(std::move(name));
    }

    dirty = skippedShaders != 0 || skippedPipelines != 0;
    if (dirty || !evictedRecipeFiles.empty()) {
        size_t removedFiles = 0;
        for (const auto& evictedName : evictedRecipeFiles) {
            if (pipelineKeys.contains(evictedName)) { continue; }
            const std::filesystem::path filename(evictedName);
            if (filename.empty() || filename != filename.filename() || filename.extension() != ".json") { continue; }
            std::error_code removeError;
            if (std::filesystem::remove(directory / filename, removeError) && !removeError) {
                ++removedFiles;
            }
        }
        const auto manifestPath = directory / "manifest.json";
        try {
            if (pipelineNames.empty() || sourceRequests.empty()) {
                std::error_code removeError;
                std::filesystem::remove(manifestPath, removeError);
                spdlog::info("[Sample PSO] Cleared stale manifest '{}' (evictedFiles={})",
                    manifestPath.string(), removedFiles);
            } else {
                writeManifest(manifestPath, {{"version", kManifestVersion}, {"sample", sampleId},
                    {"shaders", sourceRequests}, {"pipelines", pipelineNames}});
                spdlog::info("[Sample PSO] Pruned stale manifest '{}' (shaders={}, pipelines={}, evictedFiles={})",
                    manifestPath.string(), sourceRequests.size(), pipelineNames.size(), removedFiles);
            }
            dirty = false;
        } catch (const std::exception& error) {
            spdlog::warn("[Sample PSO] Could not rewrite pruned manifest '{}': {}",
                manifestPath.string(), error.what());
        }
    }
    spdlog::info("[Sample PSO] End warmup '{}' shaders={} sourceCompiles={} compute={} graphics={} skippedShaders={} skippedPipelines={} budgetDeferred={} ms={:.1f}",
        sampleId, sourceRequests.size(), shaderCompilations, computePipelines.size(), graphicsPipelines.size(), skippedShaders,
        skippedPipelines, pipelineNames.size() - computePipelines.size() - graphicsPipelines.size(),
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
}

void SamplePipelineCache::Recording::save()
{
    std::lock_guard lock(mutex);
    if (!observedSourceIdentities.empty() && sourceRequests.is_array()) {
        Json activeRequests = Json::array();
        for (const auto& entry : sourceRequests) {
            const auto id = entry.value("identity", std::string{});
            if (!id.empty() && observedSourceIdentities.contains(id)) {
                activeRequests.push_back(entry);
            }
        }
        if (activeRequests.size() != sourceRequests.size()) {
            sourceRequests = std::move(activeRequests);
            dirty = true;
        }
    }
    if (!dirty || sourceRequests.empty()) { return; }
    std::filesystem::create_directories(directory);
    for (const auto& recipe : pending) {
        const auto name = recipeName(recipe.type, recipe.expectedPsoHash);
        std::string log;
        if (writePipelineRecipe(recipe, directory / name, log)) { pipelineNames.push_back(name); }
        else { spdlog::warn("[Sample PSO] {}", log); }
    }
    if (pipelineNames.empty()) { return; }
    writeManifest(directory / "manifest.json", {{"version", kManifestVersion}, {"sample", sampleId},
        {"shaders", sourceRequests}, {"pipelines", pipelineNames}});
    spdlog::info("[Sample PSO] Saved '{}' shaders={} pipelines={} directory='{}'", sampleId,
        sourceRequests.size(), pipelineNames.size(), directory.string());
}

SamplePipelineCache::SamplePipelineCache(std::shared_ptr<Recording> recording) : recording_(std::move(recording)) {}

std::unique_ptr<SamplePipelineCache> SamplePipelineCache::open(Device& device, std::string_view sampleId,
    const RenderGraph& graph, std::string_view scenePath, std::shared_ptr<Prefetch> prefetched)
{
    auto recording = std::make_shared<Recording>();
    recording->device = &device;
    recording->sampleId = sampleId;
    const auto native = vulkan::nativeDevice(device);
    const auto& adapter = native.properties->core;
    const auto& caps = device.capabilities();
    const auto strides = device.descriptorHeapShaderStrides();
    const auto key = Json{{"sample", sampleId}, {"scene", scenePath}, {"graph", serializeRenderGraphToString(graph)},
        {"vendor", adapter.vendorID}, {"device", adapter.deviceID}, {"driver", adapter.driverVersion},
        {"api", adapter.apiVersion}, {"heap", {strides.resource, strides.sampler}},
        {"features", {caps.bindlessDescriptorHeap, caps.shaderObject, caps.computeSubgroupBallotArithmetic, caps.meshShader,
            caps.taskShader, caps.rayQuery, caps.rayTracingPipeline, caps.clusterAccelerationStructure,
            native.descriptorHeapEnabled, native.shaderUntypedPointersEnabled,
            vulkan::deviceCapabilities(device).streamlineDlssSr}}};
    recording->directory = sampleCacheRoot() / debug::debugSha256(key.dump());
    try {
        recording->warmup(prefetched);
    } catch (const std::exception& error) {
        spdlog::warn("[Sample PSO] Ignoring manifest for '{}': {}", sampleId, error.what());
    }
    ShaderRegistry::setCompiledShaderHook(&SamplePipelineCache::recordShader);
    activeRecording.store(recording);
    return std::unique_ptr<SamplePipelineCache>(new SamplePipelineCache(std::move(recording)));
}

SamplePipelineCache::~SamplePipelineCache()
{
    auto expected = recording_;
    activeRecording.compare_exchange_strong(expected, {});
    try { recording_->save(); }
    catch (const std::exception& error) { spdlog::warn("[Sample PSO] Could not save '{}': {}", recording_->sampleId, error.what()); }
}

std::shared_ptr<SamplePipelineCache::Recording> SamplePipelineCache::active(const Device* device)
{
    auto recording = activeRecording.load();
    if (device && recording && recording->device != device) { return {}; }
    return recording;
}

void SamplePipelineCache::recordShader(const SlangShaderDesc& desc)
{
    const auto recording = active();
    if (!recording) { return; }
    std::string log;
    auto identity = slangShaderRequestIdentity(desc, log);
    if (!identity) { return; }
    const auto key = debug::debugSha256(*identity);
    std::lock_guard lock(recording->mutex);
    recording->observedSourceIdentities.insert(key);
    if (recording->sourceIdentities.insert(key).second) {
        recording->sourceRequests.push_back(shaderRequest(desc, key));
        recording->dirty = true;
    }
}

void SamplePipelineCache::recordPipeline(Recording& recording, PipelineRecipe recipe)
{
    std::lock_guard lock(recording.mutex);
    if (recording.pipelineKeys.insert(recipeName(recipe.type, recipe.expectedPsoHash)).second) {
        recording.pending.push_back(std::move(recipe));
        recording.dirty = true;
    }
}

bool SamplePipelineCache::wantsPipeline(Recording& recording, PipelineRecipeType type, uint64_t hash)
{
    if (type == PipelineRecipeType::RayTracing) { return false; }
    std::lock_guard lock(recording.mutex);
    return !recording.pipelineKeys.contains(recipeName(type, hash));
}

} // namespace metallic::render
