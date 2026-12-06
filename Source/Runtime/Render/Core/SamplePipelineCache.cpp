#include "Runtime/Render/Core/SamplePipelineCache.h"

#include "Runtime/Debug/DebugHash.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/ShaderRequests.h"
#include "Runtime/Render/GAPI/PipelineStateHash.h"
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
#include <Windows.h>
#endif

namespace metallic::render {
namespace {

using Json = nlohmann::json;
constexpr size_t kResidentPipelineLimit = 512;
constexpr uint32_t kManifestVersion = 1;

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

class SamplePipelineCache::Recording {
public:
    Device* device = nullptr;
    std::filesystem::path directory;
    std::string sampleId;
    std::mutex mutex;
    Json sourceRequests = Json::array();
    std::unordered_set<std::string> sourceIdentities;
    std::vector<std::string> pipelineNames;
    std::unordered_set<std::string> pipelineKeys;
    std::vector<PipelineRecipe> pending;
    bool dirty = false;
    std::vector<std::unique_ptr<ComputePipeline>> computePipelines;
    std::vector<std::unique_ptr<GraphicsPipeline>> graphicsPipelines;

    void warmup();
    void save();
};

void SamplePipelineCache::Recording::warmup()
{
    const auto begin = std::chrono::steady_clock::now();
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
    auto& registry = ShaderRegistry::instance();
    auto deferral = registry.deferPipelineCacheSaves(*device);
    const size_t workerBudget = std::clamp<size_t>(std::thread::hardware_concurrency(), 1u, 8u);

    std::unordered_set<std::string> currentShaders;
    size_t shaderCompilations = 0;
    size_t skippedShaders = 0;
    size_t skippedPipelines = 0;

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

    struct PipelineWarmupJob {
        std::string name;
        PipelineRecipe recipe;
        std::unique_ptr<ShaderModule> computeModule;
        uint64_t estimatedDurationNs = 0;
        std::unique_ptr<ComputePipeline> computePipeline;
        std::unique_ptr<GraphicsPipeline> graphicsPipeline;
        bool succeeded = false;
    };

    const auto stageMatchesCurrent = [&](const PipelineRecipeShader& shader) -> bool {
        return shader.spirv.empty() || currentShaders.contains(hashWords(shader.spirv));
    };

    struct CandidateRecipe {
        std::string name;
        std::optional<PipelineWarmupJob> job;
    };
    std::vector<CandidateRecipe> candidates;
    std::vector<std::string> deferredNames;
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

    std::vector<PipelineWarmupJob> jobs;
    jobs.reserve(candidates.size());
    for (auto& candidate : candidates) {
        if (candidate.job) {
            jobs.push_back(std::move(*candidate.job));
        } else {
            ++skippedPipelines;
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
            if (!job.succeeded) { ++skippedPipelines; continue; }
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
    spdlog::info("[Sample PSO] End warmup '{}' shaders={} sourceCompiles={} compute={} graphics={} skippedShaders={} skippedPipelines={} budgetDeferred={} ms={:.1f}",
        sampleId, sourceRequests.size(), shaderCompilations, computePipelines.size(), graphicsPipelines.size(), skippedShaders,
        skippedPipelines, pipelineNames.size() - computePipelines.size() - graphicsPipelines.size(),
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count());
}

void SamplePipelineCache::Recording::save()
{
    std::lock_guard lock(mutex);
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
    const RenderGraph& graph, std::string_view scenePath)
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
        recording->warmup();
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
