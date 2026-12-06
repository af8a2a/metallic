#pragma once

#include "Runtime/Render/Core/PipelineRecipe.h"
#include "Runtime/Render/Core/SlangCompiler.h"

#include <filesystem>
#include <memory>
#include <string_view>

namespace metallic::render {

class RenderGraph;

// One editor sample is recorded per process. Workers can finish an acquisition
// with a recorder they already obtained while the editor closes the session.
class SamplePipelineCache {
public:
    struct Prefetch;
    [[nodiscard]] static std::shared_ptr<Prefetch> prefetch(std::string_view sampleId);
    [[nodiscard]] static std::unique_ptr<SamplePipelineCache> open(Device& device,
        std::string_view sampleId, const RenderGraph& graph, std::string_view scenePath,
        std::shared_ptr<Prefetch> prefetched = {});
    ~SamplePipelineCache();
    SamplePipelineCache(const SamplePipelineCache&) = delete;
    SamplePipelineCache& operator=(const SamplePipelineCache&) = delete;

    class Recording;
    [[nodiscard]] static std::shared_ptr<Recording> active(const Device* device = nullptr);
    [[nodiscard]] static bool wantsPipeline(Recording& recording, PipelineRecipeType type, uint64_t hash);
    static void recordShader(const SlangShaderDesc& desc);
    static void recordPipeline(Recording& recording, PipelineRecipe recipe);

private:
    explicit SamplePipelineCache(std::shared_ptr<Recording> recording);
    std::shared_ptr<Recording> recording_;
};

} // namespace metallic::render
