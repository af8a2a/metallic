#pragma once

#include <cstdint>

namespace metallic::render {

// Pipeline ABI shared by the DLSS support passes and native warmup.
struct StreamlineDLSSAlphaUserPush {
    uint32_t outputImage = 0;
};

struct StreamlineDLSSBiasMaskUserPush {
    uint32_t alphaBlendMask = 0;
    uint32_t motionVectors = 0;
    uint32_t depth = 0;
    uint32_t prevContam = 0;
    uint32_t prevDepth = 0;
    uint32_t outBiasMask = 0;
    uint32_t outCurrContam = 0;
    uint32_t outCurrDepth = 0;
    float antiGhostingStrength = 1.0f;
    float movingBlendBias = 0.62f;
    uint32_t historyValid = 0;
    uint32_t reserved = 0;
};
static_assert(sizeof(StreamlineDLSSBiasMaskUserPush) == 48);

} // namespace metallic::render
