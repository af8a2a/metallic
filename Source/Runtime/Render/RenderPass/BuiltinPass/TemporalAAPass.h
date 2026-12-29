#pragma once

#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/HistoryResources.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"

#include <array>
#include <cstdint>
#include <string>
#include <string_view>

namespace metallic::render::builtin_pass {

struct TemporalAAResolveDesc {
    TextureHandle inputColor;
    TextureHandle outputColor;
    TextureHandle motionVectors;
    TextureHandle depth;
    TextureHandle alphaBlendMask;
    std::string_view inputColorStageName = "inputColor";
    std::string_view outputColorStageName = "color";
    std::string_view motionStageName = "motionVectors";
    std::string_view depthStageName = "depth";
    std::string_view alphaBlendMaskStageName = "alphaBlendMask";
    std::string_view historyKey = "temporalAA.color";
    std::string_view stageLabel = "Temporal AA";
    bool preExposedHdr = false;
    float hdrPreExposure = 1.0f;
    float blendAlpha = 0.09f;
    float varianceGamma = 1.25f;
    float motionRejection = 0.65f;
    std::array<float, 2> jitter = {0.0f, 0.0f};
    bool forceReset = false;
    uint32_t resetSerial = 0u;
};

// Reusable single-pass TAA resolver (10x10 LDS, 3x3 closest-depth velocity dilation,
// 5-tap Catmull-Rom bicubic reprojection, and Karis-tonemapped YCoCg variance clipping).
// Shared by standalone TemporalAAPass and StreamlineDLSSSRPass's automatic fallback.
class TemporalAAResolver final {
public:
    Result<> compile(Device& device, std::string& log);
    void clear();
    void invalidateHistory();
    bool valid() const { return device_ != nullptr && kernel_.valid(); }

    Result<> execute(
        RenderGraphExecutionContext& context,
        const TemporalAAResolveDesc& desc,
        std::span<const RenderGraphStage> trailingStages = {});

private:
    Device* device_ = nullptr;
    ComputeKernel kernel_;
    HistoryResourceManager history_;
    bool hasHistoryState_ = false;
    bool lastPreExposedHdr_ = false;
    float lastHdrPreExposure_ = 1.0f;
    float previousSunIrradianceMax_ = 0.0f;
    Format lastFormat_ = Format::Unknown;
    uint32_t lastWidth_ = 0u;
    uint32_t lastHeight_ = 0u;
    uint32_t lastResetSerial_ = 0u;
    uint32_t lastCameraCutSerial_ = 0u;
    uint64_t lastFrame_ = 0u;
    uint64_t lastHistoryRevision_ = 0u;
};

} // namespace metallic::render::builtin_pass
