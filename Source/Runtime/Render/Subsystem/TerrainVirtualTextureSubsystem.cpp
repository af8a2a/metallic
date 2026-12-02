#include "Runtime/Render/Subsystem/TerrainVirtualTextureSubsystem.h"

#include "Runtime/Render/RenderPass/BuiltinPass/TerrainVirtualTextureCache.h"

#include <cassert>
#include <utility>

namespace metallic::render {

Result<> TerrainVirtualTextureSubsystem::beginFrame(
    const RenderSubsystemFrameContext&, RenderChangeBits&, std::string& log)
{
    Result<> result;
    for (const auto& tracked : trackedCaches_) {
        auto cache = tracked.lock();
        if (!cache) { continue; }
        result = cache->beginFeedbackFrame();
        if (!result) {
            log = "Terrain VT feedback preparation failed: " + std::string(resultToString(result));
            break;
        }
    }
    trackedCaches_.clear();
    return result;
}

Result<> TerrainVirtualTextureSubsystem::recordPostGraph(const RenderSubsystemFrameContext& context, std::string& log)
{
    Result<> result;
    for (const auto& recorder : feedbackRecorders_) {
        assert(context.commandBuffer);
        result = recorder(*context.commandBuffer);
        if (!result) {
            log = "Terrain VT feedback recording failed: " + std::string(resultToString(result));
            break;
        }
    }
    // Abort cleanup may call this hook again after a recording error.
    feedbackRecorders_.clear();
    return result;
}

void TerrainVirtualTextureSubsystem::endFrame(const RenderSubsystemFrameContext&)
{
    feedbackRecorders_.clear();
}

void TerrainVirtualTextureSubsystem::onWorldChanged(RenderWorld*)
{
    trackedCaches_.clear();
}

void TerrainVirtualTextureSubsystem::trackCache(const std::shared_ptr<builtin_pass::TerrainVirtualTextureCache>& cache)
{
    trackedCaches_.push_back(cache);
}

void TerrainVirtualTextureSubsystem::enqueueFeedback(std::function<Result<>(CommandBuffer&)> recorder)
{
    feedbackRecorders_.push_back(std::move(recorder));
}

} // namespace metallic::render
