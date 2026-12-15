#pragma once

#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderSample.h"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

namespace metallic::tests::rg_test_detail {

inline constexpr const char* kShaderSearchPath = PROJECT_SOURCE_DIR "/Shaders";

struct TestTextureExtentExecutionState {
    uint32_t producerContextWidth = 0;
    uint32_t producerContextHeight = 0;
    uint32_t producerDisplayWidth = 0;
    uint32_t producerDisplayHeight = 0;
    uint32_t producerOutputWidth = 0;
    uint32_t producerOutputHeight = 0;
    uint32_t producerOutputLayers = 0;
    uint32_t producerViewLayers = 0;
    uint32_t relayContextWidth = 0;
    uint32_t relayContextHeight = 0;
    uint32_t relayDisplayWidth = 0;
    uint32_t relayDisplayHeight = 0;
    uint32_t relayInputWidth = 0;
    uint32_t relayInputHeight = 0;
    uint32_t relayOutputWidth = 0;
    uint32_t relayOutputHeight = 0;
    uint32_t consumerContextWidth = 0;
    uint32_t consumerContextHeight = 0;
    uint32_t consumerDisplayWidth = 0;
    uint32_t consumerDisplayHeight = 0;
    uint32_t consumerInputWidth = 0;
    uint32_t consumerInputHeight = 0;
    uint32_t consumerInputLayers = 0;
    uint32_t consumerInputViewLayers = 0;
    uint32_t consumerOutputWidth = 0;
    uint32_t consumerOutputHeight = 0;
};

struct TestShaderReloadState {
    bool failCompile = false;
    bool changeReflection = false;
    uint32_t nextInstanceId = 0;
    uint32_t compileCount = 0;
    uint32_t lastSuccessfulCompileInstanceId = 0;
    std::vector<uint32_t> destroyedInstanceIds;
};

struct TestTextureFeedbackState {
    std::weak_ptr<render::ScenePathTraceResources> resources;
    render::TextureFeedbackResources feedback;
    bool sharedFeedback = false;
};

extern std::weak_ptr<render::Buffer> testRetainedSceneBuffer;

render::EnvironmentSettings sampleEnvironmentSettings(const render::RenderSampleDesc& desc);
render::Result<> writeHostBuffer(render::Buffer& buffer, const void* data, uint64_t byteSize);
bool readHostBuffer(render::Buffer& buffer, void* outData, uint64_t byteSize);
uint32_t& testResizeCompileCount();
TestTextureExtentExecutionState& testTextureExtentExecutionState();
TestShaderReloadState& testShaderReloadState();
TestTextureFeedbackState& testTextureFeedbackState();
void registerTestPass();

uint32_t countBrightPixels(const std::vector<uint32_t>& pixels);
uint32_t countVisiblePixels(const std::vector<uint32_t>& pixels);
uint32_t countDistinctVisibleColorBins(const std::vector<uint32_t>& pixels);
uint64_t sumAbsoluteRgbDifference(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b);
uint32_t packRgba8(uint8_t r, uint8_t g, uint8_t b, uint8_t a);
bool writeAlphaMaskScene(
    const std::filesystem::path& directory,
    std::filesystem::path& outPath,
    std::string& outMessage,
    bool maskedDoubleSided = true,
    float backBlendAlpha = 1.0f);
bool writeTransmissionTextureScene(
    const std::filesystem::path& directory,
    std::filesystem::path& outPath,
    std::string& outMessage);

} // namespace metallic::tests::rg_test_detail
