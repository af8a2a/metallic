#pragma once

#include "Runtime/Render/Core/PipelineRecipe.h"
#include "Runtime/Render/Core/SlangCompilerApi.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace metallic::render {

// Normalizes file paths from Slang dependencies and hot-reload polling into a
// canonical comparison key (forward slashes, ASCII lowercase on Windows).
inline std::string normalizeHotReloadDependencyPath(std::string_view path)
{
    std::string normalized;
    normalized.reserve(path.size());
    for (char c : path) {
        if (c == '\\') { c = '/'; }
#ifdef _WIN32
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
#endif
        normalized.push_back(c);
    }
    return normalized;
}

inline uint64_t hashHotReloadSpirvWords(std::span<const uint32_t> spirv) noexcept
{
    uint64_t hash = 14695981039346656037ull;
    const uint64_t byteSize = spirv.size() * sizeof(uint32_t);
    const auto mix = [&](const void* data, size_t size) {
        const auto* bytes = static_cast<const unsigned char*>(data);
        for (size_t i = 0; i < size; ++i) { hash = (hash ^ bytes[i]) * 1099511628211ull; }
    };
    mix(&byteSize, sizeof(byteSize));
    if (!spirv.empty()) { mix(spirv.data(), static_cast<size_t>(byteSize)); }
    return hash;
}

struct RecordedHotReloadShaderRequest {
    std::string identityKey;
    std::string moduleName;
    std::string entryPointName;
    std::string searchPath;
    std::string profileName;
    std::vector<std::string> additionalSearchPaths;
    std::vector<std::string> capabilities;
    std::vector<std::pair<std::string, std::string>> macroDefines;
    SlangDescriptorHeapMode descriptorHeapMode = SlangDescriptorHeapMode::Mapped;
    DescriptorHeapShaderStrides descriptorHeapStrides{};
    SlangShaderOptimizationLevel optimizationLevel = SlangShaderOptimizationLevel::Default;
    SlangShaderPostprocessMode postprocessMode = SlangShaderPostprocessMode::Default;
    uint64_t lastSpirvHash = 0;
    std::unordered_set<std::string> normalizedDependencies;
};

// Lightweight PipelineRecipe without retaining multi-megabyte SPIR-V payloads.
// Stage indices: 0=compute, 1=vertex, 2=task, 3=mesh, 4=fragment.
struct RecordedHotReloadPipelineTemplate {
    PipelineRecipe recipe;
    std::array<uint64_t, 5> stageSpirvHashes{};
};

struct ShaderHotReloadDependencyTracker {
    mutable std::mutex mutex;
    std::unordered_set<std::string> normalizedDependencies;
    std::unordered_map<std::string, RecordedHotReloadShaderRequest> requests;
    std::unordered_map<uint64_t, std::string> spirvHashToRequestIdentity;
    std::unordered_map<uint64_t, RecordedHotReloadPipelineTemplate> pipelines;

    void recordShader(const SlangShaderDesc& desc, const std::string& identityKey,
        uint64_t spirvHash, std::span<const std::string> dependencies)
    {
        RecordedHotReloadShaderRequest recorded;
        recorded.identityKey = identityKey;
        recorded.moduleName = desc.moduleName ? desc.moduleName : "";
        recorded.entryPointName = desc.entryPointName ? desc.entryPointName : "";
        recorded.searchPath = desc.searchPath ? desc.searchPath : "";
        recorded.profileName = desc.profileName ? desc.profileName : kDefaultSlangProfileName;
        recorded.additionalSearchPaths.reserve(desc.additionalSearchPaths.size());
        for (const char* path : desc.additionalSearchPaths) {
            if (path && path[0]) { recorded.additionalSearchPaths.emplace_back(path); }
        }
        recorded.capabilities.reserve(desc.capabilities.size());
        for (const char* cap : desc.capabilities) {
            if (cap && cap[0]) { recorded.capabilities.emplace_back(cap); }
        }
        recorded.macroDefines.reserve(desc.macroDefines.size());
        for (const SlangMacroDefine& macro : desc.macroDefines) {
            if (macro.name && macro.name[0]) {
                recorded.macroDefines.emplace_back(macro.name, macro.value ? macro.value : "1");
            }
        }
        recorded.descriptorHeapMode = desc.descriptorHeapMode;
        recorded.descriptorHeapStrides = desc.descriptorHeapStrides;
        recorded.optimizationLevel = desc.optimizationLevel;
        recorded.postprocessMode = desc.postprocessMode;
        recorded.lastSpirvHash = spirvHash;
        for (const std::string& dep : dependencies) {
            if (!dep.empty()) { recorded.normalizedDependencies.insert(normalizeHotReloadDependencyPath(dep)); }
        }

        std::lock_guard lock(mutex);
        for (const std::string& dep : recorded.normalizedDependencies) {
            normalizedDependencies.insert(dep);
        }
        if (spirvHash != 0) {
            spirvHashToRequestIdentity[spirvHash] = identityKey;
        }
        requests.insert_or_assign(identityKey, std::move(recorded));
    }

    void recordPipeline(PipelineRecipe recipe)
    {
        if (recipe.type == PipelineRecipeType::RayTracing) { return; }
        std::array<uint64_t, 5> hashes{};
        auto stripStage = [](PipelineRecipeShader& stage, uint64_t& outHash) {
            if (!stage.spirv.empty()) {
                outHash = hashHotReloadSpirvWords(stage.spirv);
                stage.spirv.clear();
                stage.spirv.shrink_to_fit();
            }
        };
        if (recipe.type == PipelineRecipeType::Compute) {
            stripStage(recipe.computeShader, hashes[0]);
        } else if (recipe.type == PipelineRecipeType::Graphics) {
            stripStage(recipe.vertexShader, hashes[1]);
            stripStage(recipe.taskShader, hashes[2]);
            stripStage(recipe.meshShader, hashes[3]);
            stripStage(recipe.fragmentShader, hashes[4]);
        }
        const uint64_t psoHash = recipe.expectedPsoHash;
        std::lock_guard lock(mutex);
        pipelines.insert_or_assign(psoHash, RecordedHotReloadPipelineTemplate{std::move(recipe), hashes});
    }

    [[nodiscard]] bool intersects(const std::unordered_set<std::string>& normalizedChangedFiles) const
    {
        if (normalizedChangedFiles.empty()) { return false; }
        std::lock_guard lock(mutex);
        if (normalizedDependencies.empty()) { return false; }
        if (normalizedChangedFiles.size() <= normalizedDependencies.size()) {
            for (const std::string& changed : normalizedChangedFiles) {
                if (normalizedDependencies.contains(changed)) { return true; }
            }
        } else {
            for (const std::string& dep : normalizedDependencies) {
                if (normalizedChangedFiles.contains(dep)) { return true; }
            }
        }
        return false;
    }

    void clear()
    {
        std::lock_guard lock(mutex);
        normalizedDependencies.clear();
        requests.clear();
        spirvHashToRequestIdentity.clear();
        pipelines.clear();
    }
};

struct PreparedHotReloadArtifacts {
    std::vector<std::string> changedFiles;
    uint64_t graphGeneration = 0;
    std::unordered_map<std::string, ShaderCompileResult> shaders;
    std::vector<std::unique_ptr<ComputePipeline>> computePipelines;
    std::vector<std::unique_ptr<GraphicsPipeline>> graphicsPipelines;
    size_t affectedPassCount = 0;
    size_t affectedSubsystemCount = 0;
    size_t recompiledShaderCount = 0;
    size_t precompiledPipelineCount = 0;
    double precompileMilliseconds = 0.0;
};

class ScopedShaderDependencyCapture {
public:
    explicit ScopedShaderDependencyCapture(ShaderHotReloadDependencyTracker* tracker) noexcept;
    ~ScopedShaderDependencyCapture() noexcept;
    ScopedShaderDependencyCapture(const ScopedShaderDependencyCapture&) = delete;
    ScopedShaderDependencyCapture& operator=(const ScopedShaderDependencyCapture&) = delete;
    [[nodiscard]] static ShaderHotReloadDependencyTracker* current() noexcept;

private:
    ShaderHotReloadDependencyTracker* previous_ = nullptr;
};

class ScopedPreparedHotReloadShaders {
public:
    explicit ScopedPreparedHotReloadShaders(const PreparedHotReloadArtifacts* prepared) noexcept;
    ~ScopedPreparedHotReloadShaders() noexcept;
    ScopedPreparedHotReloadShaders(const ScopedPreparedHotReloadShaders&) = delete;
    ScopedPreparedHotReloadShaders& operator=(const ScopedPreparedHotReloadShaders&) = delete;
    [[nodiscard]] static const PreparedHotReloadArtifacts* current() noexcept;

private:
    const PreparedHotReloadArtifacts* previous_ = nullptr;
};

} // namespace metallic::render
