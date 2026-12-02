#pragma once

#include "Runtime/Render/Subsystem/RenderSubsystem.h"

#include <functional>
#include <memory>
#include <vector>

namespace metallic::render {
namespace builtin_pass {
struct TerrainVirtualTextureCache;
} // namespace builtin_pass

class TerrainVirtualTextureSubsystem final : public IRenderSubsystem {
public:
    static constexpr RenderSubsystemId kSubsystemId = "TerrainVirtualTexture";

    Result<> beginFrame(const RenderSubsystemFrameContext& context, RenderChangeBits& changes, std::string& log) override;
    Result<> recordPostGraph(const RenderSubsystemFrameContext& context, std::string& log) override;
    void endFrame(const RenderSubsystemFrameContext& context) override;
    void onWorldChanged(RenderWorld* world) override;

    // Called by the recording coordinator after selecting the cache for this frame.
    void trackCache(const std::shared_ptr<builtin_pass::TerrainVirtualTextureCache>& cache);
    void enqueueFeedback(std::function<Result<>(CommandBuffer&)> recorder);

private:
    std::vector<std::weak_ptr<builtin_pass::TerrainVirtualTextureCache>> trackedCaches_;
    std::vector<std::function<Result<>(CommandBuffer&)>> feedbackRecorders_;
};

} // namespace metallic::render
