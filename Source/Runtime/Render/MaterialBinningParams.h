#pragma once

#include "Runtime/Render/Core/ResourceRegistry.h"

namespace metallic::render {

inline constexpr uint64_t kMaterialBinningABI = 0x4d42494e00000009ull;

struct MaterialBinningParams {
    ShaderSampledImage visibility;
    GPUBufferSpan instances;
    GPUBufferSpan materials;
    GPUBufferSpan shadingMaterials;
    GPUBufferSpan bins;
    GPUBufferSpan tiles;
    GPUBufferSpan arguments;
    GPUBufferSpan streamRecords;
    GPUBufferSpan streamGroups;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t tileCount = 0;
    GPUBufferSpan materialProgramBins;
    uint32_t programBinCount = 0;
    GPUBufferSpan tileSummaries;
    GPUBufferSpan tilePixelBins;
    GPUBufferSpan voxelVisibleBricks;
};
static_assert(sizeof(MaterialBinningParams) == 164);
static_assert(offsetof(MaterialBinningParams, width) == 100);

inline constexpr uint64_t kMaterialDGCBuildABI = 0x4d44474300000001ull;

struct MaterialDGCTemplate {
    uint32_t execSetIndex = 0;
    uint32_t binIndex = 0;
    uint32_t pushWords[6] = {};
};
static_assert(sizeof(MaterialDGCTemplate) == 32);

struct MaterialDGCBuildParams {
    GPUBufferSpan arguments;
    GPUBufferSpan templates;
    GPUBufferSpan outCommands;
    GPUBufferSpan outCount;
    uint32_t sequenceCount = 0;
    uint32_t pushWordCount = 0;
};
static_assert(sizeof(MaterialDGCBuildParams) == 56);
static_assert(offsetof(MaterialDGCBuildParams, sequenceCount) == 48);

} // namespace metallic::render
