#pragma once

#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#define STBI_WINDOWS_UTF8
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace metallic::render {
// Owned and prepared only by StreamerSubsystem. Passes receive the sampled view.
struct StreamedImage : std::enable_shared_from_this<StreamedImage> {
    static std::string imageError(std::string_view label, Result<> result)
    {
        return std::string(label) + ": " + std::string(resultToString(result));
    }
    Result<> prepare(Device& device, const std::string& imagePath, std::string& log)
    {
        int imageWidth = 0;
        int imageHeight = 0;
        int channelCount = 0;
        stbi_uc* pixels = stbi_load(imagePath.c_str(), &imageWidth, &imageHeight, &channelCount, 4);
        if (pixels == nullptr || imageWidth <= 0 || imageHeight <= 0) {
            log = std::string("Streamer failed to load image '") + imagePath + "'";
            if (const char* reason = stbi_failure_reason()) {
                log += ": ";
                log += reason;
            }
            return makeError(Error::Failure);
        }

        imageWidth_ = static_cast<uint32_t>(imageWidth);
        imageHeight_ = static_cast<uint32_t>(imageHeight);
        const uint64_t imageByteSize =
            static_cast<uint64_t>(imageWidth_) * static_cast<uint64_t>(imageHeight_) * 4ull;

        Result<> result = device.createBuffer(BufferDesc{
                .size = imageByteSize,
                .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload,
            }).transform([&](auto rhiValue) { uploadBuffer_ = std::move(rhiValue); });
        if (!result || uploadBuffer_ == nullptr) {
            stbi_image_free(pixels);
            log += imageError("createBuffer(ImageSamplePass upload)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }

        void* mapped = uploadBuffer_->map();
        if (mapped == nullptr) {
            stbi_image_free(pixels);
            log = "ImageSamplePass failed to map upload buffer";
            return makeError(Error::Failure);
        }
        std::memcpy(mapped, pixels, static_cast<size_t>(imageByteSize));
        uploadBuffer_->flush({0, imageByteSize});
        uploadBuffer_->unmap();
        stbi_image_free(pixels);

        result = device.createTexture(TextureDesc{
                .type = TextureType::Texture2D,
                .usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination,
                .format = Format::RGBA8Unorm,
                .width = imageWidth_,
                .height = imageHeight_,
                .depth = 1,
                .mipCount = 1,
                .layerCount = 1,
                .memoryLocation = MemoryLocation::Device,
            }).transform([&](auto rhiValue) { imageTexture_ = std::move(rhiValue); });
        if (!result || imageTexture_ == nullptr) {
            log += imageError("createTexture(ImageSamplePass image)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }

        result = device.createTextureView(*imageTexture_,
            TextureViewDesc{
                .format = Format::RGBA8Unorm,
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            }).transform([&](auto rhiValue) { imageView_ = std::move(rhiValue); });
        if (!result || imageView_ == nullptr) {
            log += imageError("createTextureView(ImageSamplePass image)", result);
            log += '\n';
            return result ? makeError(Error::Failure) : result;
        }

        return {};
    }
    Result<> upload(CommandBuffer& commands)
    {
        if (!uploaded_) {
            TextureBarrierDesc toTransfer{
                .texture = imageTexture_.get(),
                .oldLayout = metallic::render::textureLayoutForResourceState(imageState_),
                .newLayout = TextureLayout::TransferDestination,
                .before = metallic::render::resourceSyncScope(imageState_, metallic::render::PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            };
            if (auto commandResult = commands.synchronize(BarrierDesc{
                .textures = {&toTransfer, 1},
            }); !commandResult) { return commandResult; }
            imageState_ = ResourceState::TransferDestination;

            if (auto commandResult = (uploadBuffer_.get())->slice().and_then([&](const auto& bufferSlice) { return commands.copyBufferToTexture(BufferTextureRegion{
                .texture = imageTexture_.get(),
                .buffer = bufferSlice,
                .width = imageWidth_,
                .height = imageHeight_,
                .depth = 1,
                .mipLevel = 0,
                .baseLayer = 0,
            }); }); !commandResult) { return commandResult; }

            TextureBarrierDesc toShaderRead{
                .texture = imageTexture_.get(),
                .oldLayout = metallic::render::textureLayoutForResourceState(imageState_),
                .newLayout = TextureLayout::ShaderRead,
                .before = metallic::render::resourceSyncScope(imageState_, metallic::render::PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            };
            if (auto commandResult = commands.synchronize(BarrierDesc{
                .textures = {&toShaderRead, 1},
            }); !commandResult) { return commandResult; }
            imageState_ = ResourceState::ShaderRead;
            uploaded_ = true;
            const auto result = commands.addSubmissionTransaction(std::make_shared<SubmissionTransaction>(nullptr,
                [image = shared_from_this()] { image->uploaded_ = false; image->imageState_ = ResourceState::Undefined; }));
            if (!result) { uploaded_ = false; imageState_ = ResourceState::Undefined; return result; }
        }
        return {};
    }
    std::unique_ptr<Buffer> uploadBuffer_;
    std::unique_ptr<Texture> imageTexture_;
    std::unique_ptr<TextureView> imageView_;
    uint32_t imageWidth_ = 0;
    uint32_t imageHeight_ = 0;
    ResourceState imageState_ = ResourceState::Undefined;
    bool uploaded_ = false;
};
} // namespace metallic::render
