#pragma once

#include "Runtime/Render/GAPI/RHITypes.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace metallic::render {
struct DebugResourceBinding;

inline constexpr uint32_t kImportancePdfMaxMipCount = 16;

struct ImportancePdfSize {
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t mipCount = 1;
};

ImportancePdfSize computeImportancePdfTextureSize(uint32_t maxItems);

class ImportancePdfTexture final {
public:
    ImportancePdfTexture();
    ~ImportancePdfTexture();

    ImportancePdfTexture(ImportancePdfTexture&&) noexcept;
    ImportancePdfTexture& operator=(ImportancePdfTexture&&) noexcept;

    ImportancePdfTexture(const ImportancePdfTexture&) = delete;
    ImportancePdfTexture& operator=(const ImportancePdfTexture&) = delete;

    Result<> initialize(
        Device& device,
        uint32_t sourceWidth,
        uint32_t sourceHeight,
        std::string_view debugName,
        std::string& log);
    void clear();

    [[nodiscard]] Result<> beginGpuBuild(CommandBuffer& commandBuffer);
    [[nodiscard]] Result<> synchronizeGpuBuild(CommandBuffer& commandBuffer);
    [[nodiscard]] Result<> endGpuBuild(CommandBuffer& commandBuffer);

    bool valid() const;
    Texture* texture() const;
    TextureView* view() const;
    TextureView* mipView(uint32_t mipLevel) const;
    uint32_t sourceWidth() const;
    uint32_t sourceHeight() const;
    uint32_t textureWidth() const;
    uint32_t textureHeight() const;
    uint32_t mipCount() const;
    uint64_t byteSize() const;
    void appendDebugBindings(std::vector<DebugResourceBinding>& bindings, const std::string& name) const;

private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

class ImportancePdfCompute final {
public:
    ImportancePdfCompute();
    ~ImportancePdfCompute();

    ImportancePdfCompute(ImportancePdfCompute&&) noexcept;
    ImportancePdfCompute& operator=(ImportancePdfCompute&&) noexcept;

    ImportancePdfCompute(const ImportancePdfCompute&) = delete;
    ImportancePdfCompute& operator=(const ImportancePdfCompute&) = delete;

    Result<> initialize(Device& device, std::string& log);
    Result<> buildLocalLights(
        CommandBuffer& commandBuffer,
        ImportancePdfTexture& localLightPdf,
        Buffer& punctualLights,
        uint32_t lightCount);
    Result<> buildRectLights(
        CommandBuffer& commandBuffer,
        ImportancePdfTexture& localLightPdf,
        Buffer& rectLights,
        uint32_t lightCount);
    Result<> buildEnvironment(
        CommandBuffer& commandBuffer,
        TextureView& environmentMap,
        ImportancePdfTexture& environmentPdf);
    void clear();
    bool valid() const;

private:
    Result<> buildLights(CommandBuffer& commandBuffer, ImportancePdfTexture& localLightPdf,
        Buffer& lights, uint32_t lightCount, bool rectLightDomain);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
