#pragma once

#include "Runtime/Render/Core/PipelineRecipe.h"
#include "Runtime/Render/Core/SlangCompilerApi.h"
#include "Runtime/Render/GAPI/RHITypes.h"

#include <array>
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
std::string normalizeHotReloadDependencyPath(std::string_view path);

uint64_t hashHotReloadSpirvWords(std::span<const uint32_t> spirv) noexcept;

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
        uint64_t spirvHash, std::span<const std::string> dependencies);
    void recordPipeline(PipelineRecipe recipe);
    [[nodiscard]] bool intersects(const std::unordered_set<std::string>& normalizedChangedFiles) const;
    void clear();
};

struct PreparedHotReloadArtifacts {
    PreparedHotReloadArtifacts();
    ~PreparedHotReloadArtifacts();
    PreparedHotReloadArtifacts(PreparedHotReloadArtifacts&&) noexcept;
    PreparedHotReloadArtifacts& operator=(PreparedHotReloadArtifacts&&) noexcept;
    PreparedHotReloadArtifacts(const PreparedHotReloadArtifacts&) = delete;
    PreparedHotReloadArtifacts& operator=(const PreparedHotReloadArtifacts&) = delete;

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
