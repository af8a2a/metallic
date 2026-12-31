#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/OpenEXRColor.h"
#include "Runtime/Render/Core/SceneColorConversion.h"
#include "Runtime/Render/Environment/OpenEXRDecode.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/Streamer/ScenePathTraceResources.h"
#include "Runtime/Render/Core/ComputeResourceEncoder.h"
#include "Runtime/Render/RenderPass/RuntimeSceneBinding.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Render/Streamer/Ktx2Texture.h"
#include "Runtime/Render/Streamer/TextureMipTransition.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include <optional>

#include "Runtime/IO/Utf8Path.h"

#define STBI_WINDOWS_UTF8
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <spdlog/spdlog.h>
#include "json.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <condition_variable>
#include <fstream>
#include <mutex>
#include <thread>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <stdexcept>
#include <utility>
#include <vector>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

namespace metallic::render {
namespace {

constexpr uint32_t kInvalidMaterialTextureIndex = std::numeric_limits<uint32_t>::max();

using SceneResourceLogClock = std::chrono::steady_clock;

double sceneResourceElapsedMilliseconds(SceneResourceLogClock::time_point begin)
{
    return std::chrono::duration<double, std::milli>(SceneResourceLogClock::now() - begin).count();
}

struct UploadCPUTimer {
    double& elapsed;
    SceneResourceLogClock::time_point begin = SceneResourceLogClock::now();
    ~UploadCPUTimer() { elapsed += sceneResourceElapsedMilliseconds(begin); }
};

double percentileMilliseconds(const std::vector<double>& samples, double fraction)
{
    if (samples.empty()) { return 0.0; }
    std::vector<double> sorted = samples;
    std::sort(sorted.begin(), sorted.end());
    const double clamped = std::clamp(fraction, 0.0, 1.0);
    const size_t rank = static_cast<size_t>(std::ceil(clamped * static_cast<double>(sorted.size())));
    return sorted[rank > 0 ? std::min(rank - 1, sorted.size() - 1) : 0];
}

constexpr uint64_t kDefaultUploadBatchByteLimit = 64ull * 1024ull * 1024ull;
constexpr uint64_t kMinUploadBatchByteLimit = 1ull * 1024ull * 1024ull;
constexpr uint64_t kMaxUploadBatchByteLimit = 64ull * 1024ull * 1024ull;
constexpr uint32_t kDefaultUploadBatchRegionLimit = 128;
constexpr uint32_t kMaxUploadBatchRegionLimit = 4096;

Result<> parseUploadBatchConfig(
    const RenderGraphProperties& properties,
    uint64_t& outByteLimit,
    uint32_t& outRegionLimit,
    bool& outMergeMipCopies,
    std::string& log)
{
    outByteLimit = kDefaultUploadBatchByteLimit;
    outRegionLimit = kDefaultUploadBatchRegionLimit;
    outMergeMipCopies = true;

    if (const auto iter = properties.find("materialTextureUploadBatchRegions"); iter != properties.end()) {
        if (!iter->is_number_integer()) {
            log = "materialTextureUploadBatchRegions must be an integer in [1, 4096]";
            return makeError(Error::InvalidArgument);
        }
        const int64_t value = iter->get<int64_t>();
        if (value < 1 || value > static_cast<int64_t>(kMaxUploadBatchRegionLimit)) {
            log = "materialTextureUploadBatchRegions out of range [1, 4096]: " + std::to_string(value);
            return makeError(Error::InvalidArgument);
        }
        outRegionLimit = static_cast<uint32_t>(value);
    }

    if (const auto iter = properties.find("materialTextureUploadBatchMiB"); iter != properties.end()) {
        if (!iter->is_number_integer()) {
            log = "materialTextureUploadBatchMiB must be an integer in [1, 64]";
            return makeError(Error::InvalidArgument);
        }
        const int64_t value = iter->get<int64_t>();
        if (value < 1 || value > 64) {
            log = "materialTextureUploadBatchMiB out of range [1, 64]: " + std::to_string(value);
            return makeError(Error::InvalidArgument);
        }
        outByteLimit = static_cast<uint64_t>(value) * 1024ull * 1024ull;
    }

    if (const auto iter = properties.find("materialTextureMergeMipCopies"); iter != properties.end()) {
        if (!iter->is_boolean()) {
            log = "materialTextureMergeMipCopies must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        outMergeMipCopies = iter->get<bool>();
    }
    return {};
}

class SceneResourceLogScope {
public:
    explicit SceneResourceLogScope(std::string label)
        : label_(std::move(label))
    {
        spdlog::info("[SceneResources] Begin {}", label_);
    }

    ~SceneResourceLogScope()
    {
        spdlog::info("[SceneResources] End {} in {:.2f} ms", label_, sceneResourceElapsedMilliseconds(begin_));
    }

private:
    std::string label_;
    SceneResourceLogClock::time_point begin_ = SceneResourceLogClock::now();
};

using ScenePathTraceGPUMaterial = SceneMaterialData;

struct ScenePathTraceGPUScene {
    std::vector<ScenePathTraceGPUMaterial> materials;
    std::vector<TerrainLayerMaterialData> terrainLayers;
};

struct ScenePathTraceTextureMipUpload {
    uint64_t bufferOffset = 0;
    uint32_t width = 1;
    uint32_t height = 1;
    uint64_t byteSize = 4;
};

struct ScenePathTraceMaterialTexture {
    uint64_t publicationRevision = 0;
    std::vector<ScenePathTraceTextureMipUpload> mipUploads;
    std::shared_ptr<Buffer> uploadBuffer;
    uint64_t uploadBufferOffset = 0;
    uint64_t uploadAllocationSize = 0;
    std::shared_ptr<Texture> texture;
    std::shared_ptr<TextureView> view;
    uint32_t width = 1;
    uint32_t height = 1;
    uint32_t mipCount = 1;
    uint32_t sourceWidth = 1;
    uint32_t sourceHeight = 1;
    uint32_t sourceMipCount = 1;
    uint32_t residentFirstMip = 0;
    uint64_t byteSize = 4;
    Format format = Format::RGBA8Unorm;
    std::optional<ColorPrimaries> exrResolvedPrimaries;
    ResourceState state = ResourceState::Undefined;
    bool uploaded = false;
};

Result<> createSharedTexture(Device& device, const TextureDesc& desc, std::shared_ptr<Texture>& output)
{
    std::unique_ptr<Texture> texture;
    auto result = device.createTexture(desc).transform([&](auto rhiValue) { texture = std::move(rhiValue); });
    output = std::move(texture);
    return result;
}
Result<> createSharedTextureView(
    Device& device,
    Texture& texture,
    const TextureViewDesc& desc,
    std::shared_ptr<TextureView>& output)
{
    std::unique_ptr<TextureView> view;
    auto result = device.createTextureView(texture, desc).transform([&](auto rhiValue) { view = std::move(rhiValue); });
    output = std::move(view);
    return result;
}

struct DecodedMaterialTexture {
    std::vector<uint8_t> pixels;
    uint32_t width = 0;
    uint32_t height = 0;
    Format format = Format::RGBA8Unorm;
    scene::RenderImage::EXRDecodeMetadata exrMetadata{};
    std::string label;
    const std::vector<scene::RenderImage::Mip>* preparedMips = nullptr;
};

struct ScenePathTraceBufferUpload {
    std::shared_ptr<Buffer> stagingBuffer;
    Buffer* destination = nullptr;
    uint64_t sourceOffset = 0;
    uint64_t byteSize = 0;
};


std::string resultMessage(std::string_view label, const Result<>& result)
{
    std::string message(label);
    message += " returned ";
    message += resultToString(result);
    return message;
}

class SceneUploadStagingArena {
public:
    static constexpr uint64_t kDefaultPageByteSize = 64ull * 1024ull * 1024ull;

    SceneUploadStagingArena() = default;
    SceneUploadStagingArena(SceneUploadStagingArena&&) noexcept = default;
    SceneUploadStagingArena& operator=(SceneUploadStagingArena&&) noexcept = default;

    ~SceneUploadStagingArena()
    {
        clear();
    }

    void setPageByteSize(uint64_t bytes)
    {
        pageByteSize_ = std::clamp(bytes, kMinUploadBatchByteLimit, kMaxUploadBatchByteLimit);
    }

    void setMemoryLocation(MemoryLocation location)
    {
        memoryLocation_ = location;
    }

    uint64_t pageByteSize() const noexcept { return pageByteSize_; }

    Result<> upload(
        Device& device,
        const void* data,
        uint64_t byteSize,
        uint64_t alignment,
        std::shared_ptr<Buffer>& outBuffer,
        uint64_t& outOffset,
        std::string& log,
        std::string_view label)
    {
        if (data == nullptr || byteSize == 0) {
            return makeError(Error::InvalidArgument);
        }
        void* mapped = nullptr;
        Result<> result = allocate(device, byteSize, alignment, outBuffer, outOffset, mapped, log, label);
        if (!result) {
            return result;
        }
        std::memcpy(mapped, data, static_cast<size_t>(byteSize));
        outBuffer->flush({outOffset, byteSize});
        return {};
    }

    Result<> allocate(
        Device& device,
        uint64_t byteSize,
        uint64_t alignment,
        std::shared_ptr<Buffer>& outBuffer,
        uint64_t& outOffset,
        void*& outMapped,
        std::string& log,
        std::string_view label)
    {
        if (byteSize == 0 || byteSize > std::numeric_limits<size_t>::max()) {
            return makeError(Error::InvalidArgument);
        }

        alignment = std::max<uint64_t>(alignment, 1ull);
        Page* selectedPage = nullptr;
        uint64_t selectedOffset = 0;
        for (const std::unique_ptr<Page>& page : pages_) {
            const uint64_t alignedOffset = alignUp(page->cursor, alignment);
            if (alignedOffset <= page->capacity &&
                byteSize <= page->capacity - alignedOffset) {
                selectedPage = page.get();
                selectedOffset = alignedOffset;
                break;
            }
        }

        if (selectedPage == nullptr) {
            const uint64_t pageSize = std::max(pageByteSize_, alignUp(byteSize, alignment));
            std::unique_ptr<Buffer> buffer;
            Result<> result = device.createBuffer(BufferDesc{
                    .size = pageSize,
                    .usage = BufferUsageBits::TransferSource,
                    .memoryLocation = memoryLocation_,
                    .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Copy,
                }).transform([&](auto rhiValue) { buffer = std::move(rhiValue); });
            if (!result || buffer == nullptr) {
                log += resultMessage(std::string("createBuffer(") + std::string(label) + ")", result);
                log += '\n';
                return result ? makeError(Error::Failure) : result;
            }

            auto page = std::make_unique<Page>();
            page->buffer = std::shared_ptr<Buffer>(std::move(buffer));
            page->capacity = pageSize;
            page->mapped = page->buffer->map();
            if (page->mapped == nullptr) {
                log = std::string(label) + " failed to map staging page";
                return makeError(Error::Failure);
            }
            selectedPage = page.get();
            selectedOffset = 0;
            pages_.push_back(std::move(page));
        }

        selectedPage->cursor = selectedOffset + byteSize;
        outBuffer = selectedPage->buffer;
        outOffset = selectedOffset;
        outMapped = static_cast<uint8_t*>(selectedPage->mapped) + selectedOffset;
        return {};
    }

    SceneUploadStagingArena takeUsedPages()
    {
        SceneUploadStagingArena used;
        for (auto& page : pages_) {
            if (page->cursor != 0) {
                used.pages_.push_back(std::move(page));
            }
        }
        std::erase(pages_, nullptr);
        return used;
    }

    void recycle(SceneUploadStagingArena&& completed)
    {
        for (auto& page : completed.pages_) {
            page->cursor = 0;
            pages_.push_back(std::move(page));
        }
        completed.pages_.clear();
    }

    void resetCursors(uint64_t maxRetainedBytes = UINT64_MAX)
    {
        uint64_t kept = 0;
        std::erase_if(pages_, [&](const std::unique_ptr<Page>& page) {
            if (kept + page->capacity <= maxRetainedBytes) {
                page->cursor = 0;
                kept += page->capacity;
                return false;
            }
            return true;
        });
    }

    uint64_t allocatedBytes() const
    {
        uint64_t bytes = 0;
        for (const auto& page : pages_) { bytes += page->capacity; }
        return bytes;
    }

    uint64_t usedBytes() const
    {
        uint64_t bytes = 0;
        for (const auto& page : pages_) { bytes += page->cursor; }
        return bytes;
    }

    void clear()
    {
        pages_.clear();
    }

private:
    struct Page {
        ~Page()
        {
            if (mapped != nullptr && buffer != nullptr) {
                buffer->unmap();
            }
        }

        std::shared_ptr<Buffer> buffer;
        void* mapped = nullptr;
        uint64_t capacity = 0;
        uint64_t cursor = 0;
    };

    static uint64_t alignUp(uint64_t value, uint64_t alignment)
    {
        const uint64_t remainder = value % alignment;
        if (remainder == 0) {
            return value;
        }
        return value + alignment - remainder;
    }

    uint64_t pageByteSize_ = kDefaultPageByteSize;
    MemoryLocation memoryLocation_ = MemoryLocation::HostUpload;
    std::vector<std::unique_ptr<Page>> pages_;
};



void appendScenePathTraceWarning(std::string& log, std::string_view message)
{
    if (!log.empty() && log.back() != '\n') {
        log += '\n';
    }
    log += "Warning: ";
    log += message;
    log += '\n';
}

void appendLogBlock(std::string& log, const std::string& message)
{
    if (message.empty()) {
        return;
    }
    if (!log.empty() && log.back() != '\n') {
        log += '\n';
    }
    log += message;
    if (log.back() != '\n') {
        log += '\n';
    }
}

Result<> uploadStorageBuffer(
    Device& device,
    const void* data,
    uint64_t byteSize,
    uint32_t structureStride,
    std::unique_ptr<Buffer>& outBuffer,
    std::string& log,
    std::string_view label,
    std::vector<ScenePathTraceBufferUpload>* pendingUploads = nullptr,
    SceneUploadStagingArena* stagingArena = nullptr,
    MaterialBufferAllocator allocator = nullptr)
{
    if (data == nullptr || byteSize == 0) {
        log = std::string(label) + " upload data is empty";
        return makeError(Error::InvalidArgument);
    }

    const bool deviceLocal = pendingUploads != nullptr;
    const BufferDesc description{
            .size = byteSize,
            .structureStride = structureStride,
            .usage = deviceLocal
                ? BufferUsageBits::Storage | BufferUsageBits::TransferDestination
                : BufferUsageBits::Storage,
            .memoryLocation = deviceLocal ? MemoryLocation::Device : MemoryLocation::HostUpload,
            .queueAccess = deviceLocal
                ? QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy
                : QueueAccessBits::Graphics,
        };
    Result<> result = (allocator ? allocator(device, description) : device.createBuffer(description))
        .transform([&](auto rhiValue) { outBuffer = std::move(rhiValue); });
    if (!result || outBuffer == nullptr) {
        log += resultMessage(std::string("createBuffer(") + std::string(label) + ")", result);
        log += '\n';
        return result ? makeError(Error::Failure) : result;
    }

    std::shared_ptr<Buffer> stagingBuffer;
    uint64_t stagingOffset = 0;
    Buffer* uploadBuffer = outBuffer.get();
    if (deviceLocal) {
        if (stagingArena == nullptr) {
            log = std::string(label) + " requires a staging arena for a device-local upload";
            return makeError(Error::InvalidArgument);
        }
        result = stagingArena->upload(
            device,
            data,
            byteSize,
            16,
            stagingBuffer,
            stagingOffset,
            log,
            label);
        if (!result) {
            return result;
        }
        uploadBuffer = stagingBuffer.get();
    }

    if (!deviceLocal) {
        void* mapped = uploadBuffer->map();
        if (mapped == nullptr) {
            log = std::string(label) + " failed to map upload buffer";
            return makeError(Error::Failure);
        }
        std::memcpy(mapped, data, static_cast<size_t>(byteSize));
        uploadBuffer->flush({0, byteSize});
        uploadBuffer->unmap();
    }
    if (deviceLocal) {
        pendingUploads->push_back(ScenePathTraceBufferUpload{
            .stagingBuffer = stagingBuffer,
            .destination = outBuffer.get(),
            .sourceOffset = stagingOffset,
            .byteSize = byteSize,
        });
    }
    return {};
}

Result<> uploadMaterialValues(Device& device, const MaterialValueProgramSet& values,
    std::unique_ptr<Buffer>& buffer, std::string& log, MaterialBufferAllocator allocator)
{
    if (values.programCount() == 0 && values.coverageProgramCount() == 0) { return {}; }
    const auto bytes = values.inputBytes();
    return uploadStorageBuffer(device, bytes.data(), bytes.size_bytes(),
        4, buffer, log, "Material Surface/Coverage inputs", nullptr, nullptr, allocator);
}

Result<> buildMaterialValues(Device& device, const scene::Scene& scene,
    std::shared_ptr<const MaterialValueProgramSet>& values, std::unique_ptr<Buffer>& buffer,
    std::string& log, MaterialBufferAllocator allocator = nullptr,
    std::span<const uint32_t> textureIndexMap = {},
    std::span<const uint32_t> textureFormatFlags = {})
{
    values = MaterialValueProgramSet::create(scene.materials(), log, textureIndexMap, textureFormatFlags);
    if (!values) { return makeError(Error::InvalidArgument); }
    return uploadMaterialValues(device, *values, buffer, log, allocator);
}

uint32_t mipCountForDimensions(uint32_t width, uint32_t height)
{
    uint32_t mipCount = 1;
    while (width > 1 || height > 1) {
        width = std::max(width / 2u, 1u);
        height = std::max(height / 2u, 1u);
        ++mipCount;
    }
    return mipCount;
}

uint64_t rgba8ByteSize(uint32_t width, uint32_t height)
{
    return static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4ull;
}

uint64_t rgba32fByteSize(uint32_t width, uint32_t height)
{
    return static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 16ull;
}

bool hasExrExtension(std::string_view uri)
{
    if (uri.size() < 4) { return false; }
    const std::string_view tail = uri.substr(uri.size() - 4);
    return tail[0] == '.' &&
        std::tolower(static_cast<unsigned char>(tail[1])) == 'e' &&
        std::tolower(static_cast<unsigned char>(tail[2])) == 'x' &&
        std::tolower(static_cast<unsigned char>(tail[3])) == 'r';
}

bool isExrMaterialSource(const std::vector<uint8_t>* encodedData, const std::filesystem::path& filePath)
{
    if (encodedData != nullptr && !encodedData->empty()) {
        return metallicIsOpenEXRMagic(encodedData->data(), encodedData->size());
    }
    if (!filePath.empty()) {
        if (hasExrExtension(io::pathUtf8(filePath))) { return true; }
        std::ifstream file(filePath, std::ios::binary);
        uint8_t magic[4]{};
        if (file.read(reinterpret_cast<char*>(magic), sizeof(magic))) {
            return metallicIsOpenEXRMagic(magic, sizeof(magic));
        }
    }
    return false;
}

MetallicEXRMetadata toCExrMetadata(const scene::RenderImage::EXRDecodeMetadata& src)
{
    MetallicEXRMetadata dst{};
    dst.hasChromaticities = src.hasChromaticities;
    dst.chromaticities = {
        src.chromaticities[0], src.chromaticities[1],
        src.chromaticities[2], src.chromaticities[3],
        src.chromaticities[4], src.chromaticities[5],
        src.chromaticities[6], src.chromaticities[7],
    };
    dst.hasWhiteLuminance = src.hasWhiteLuminance;
    dst.whiteLuminance = src.whiteLuminance;
    dst.hasAcesImageContainerFlag = src.hasAcesImageContainerFlag;
    dst.acesImageContainerFlag = src.acesImageContainerFlag;
    if (!src.colorSpaceName.empty()) {
        dst.hasColorSpaceName = true;
        const size_t copyLen = std::min(src.colorSpaceName.size(), sizeof(dst.colorSpaceName) - 1);
        std::memcpy(dst.colorSpaceName, src.colorSpaceName.data(), copyLen);
        dst.colorSpaceName[copyLen] = '\0';
    }
    dst.sawRgb = src.sawRgb;
    dst.sawAlpha = src.sawAlpha;
    dst.sawLuma = src.sawLuma;
    return dst;
}

scene::RenderImage::EXRDecodeMetadata fromCExrMetadata(const MetallicEXRMetadata& src)
{
    scene::RenderImage::EXRDecodeMetadata dst;
    dst.valid = true;
    dst.hasChromaticities = src.hasChromaticities;
    dst.chromaticities = {
        src.chromaticities.redX, src.chromaticities.redY,
        src.chromaticities.greenX, src.chromaticities.greenY,
        src.chromaticities.blueX, src.chromaticities.blueY,
        src.chromaticities.whiteX, src.chromaticities.whiteY,
    };
    dst.hasWhiteLuminance = src.hasWhiteLuminance;
    dst.whiteLuminance = src.whiteLuminance;
    dst.hasAcesImageContainerFlag = src.hasAcesImageContainerFlag;
    dst.acesImageContainerFlag = src.acesImageContainerFlag;
    if (src.hasColorSpaceName) {
        dst.colorSpaceName = src.colorSpaceName;
    }
    dst.sawRgb = src.sawRgb;
    dst.sawAlpha = src.sawAlpha;
    dst.sawLuma = src.sawLuma;
    return dst;
}

bool decodeExrBytesForMaterial(
    const uint8_t* encodedPtr,
    size_t encodedSize,
    std::string_view label,
    uint32_t& outWidth,
    uint32_t& outHeight,
    std::vector<uint8_t>& outPixels,
    scene::RenderImage::EXRDecodeMetadata& outMeta,
    std::string& outWarning)
{
    if (!metallicIsOpenEXRMagic(encodedPtr, encodedSize)) {
        outWarning = "failed to decode OpenEXR material texture '" + std::string(label) +
            "': invalid OpenEXR magic header";
        return false;
    }
    float* rgbaPixels = nullptr;
    uint32_t width = 0;
    uint32_t height = 0;
    MetallicEXRMetadata meta{};
    char errorBuf[256]{};
    if (!metallicDecodeOpenEXRMemoryWithMetadata(
            encodedPtr, encodedSize, &rgbaPixels, &width, &height, &meta, errorBuf, sizeof(errorBuf)) ||
        rgbaPixels == nullptr || width == 0 || height == 0) {
        if (rgbaPixels != nullptr) { metallicFreeOpenEXRPixels(rgbaPixels); }
        outWarning = "failed to decode OpenEXR material texture '" + std::string(label) + "'";
        if (errorBuf[0] != '\0') {
            outWarning += ": ";
            outWarning += errorBuf;
        }
        return false;
    }
    const uint64_t byteSize = rgba32fByteSize(width, height);
    if (byteSize > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        metallicFreeOpenEXRPixels(rgbaPixels);
        outWarning = "decoded OpenEXR material texture is too large";
        return false;
    }
    outWidth = width;
    outHeight = height;
    outMeta = fromCExrMetadata(meta);
    outPixels.resize(static_cast<size_t>(byteSize));
    std::memcpy(outPixels.data(), rgbaPixels, static_cast<size_t>(byteSize));
    metallicFreeOpenEXRPixels(rgbaPixels);
    return true;
}

bool decodeExrFileForMaterial(
    const std::filesystem::path& path,
    std::string_view label,
    uint32_t& outWidth,
    uint32_t& outHeight,
    std::vector<uint8_t>& outPixels,
    scene::RenderImage::EXRDecodeMetadata& outMeta,
    std::string& outWarning)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        outWarning = "failed to open OpenEXR material texture '" + io::pathUtf8(path) + "'";
        return false;
    }
    const std::streampos endPos = file.tellg();
    if (endPos <= 0 || static_cast<uint64_t>(endPos) > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        outWarning = "OpenEXR material texture '" + io::pathUtf8(path) + "' is empty or too large";
        return false;
    }
    std::vector<uint8_t> encoded(static_cast<size_t>(endPos));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(encoded.data()), static_cast<std::streamsize>(encoded.size()))) {
        outWarning = "failed to read OpenEXR material texture '" + io::pathUtf8(path) + "'";
        return false;
    }
    return decodeExrBytesForMaterial(
        encoded.data(), encoded.size(), label, outWidth, outHeight, outPixels, outMeta, outWarning);
}

std::vector<uint8_t> buildNextRgba32fMip(
    const uint8_t* sourcePixels,
    uint32_t sourceWidth,
    uint32_t sourceHeight)
{
    const uint32_t targetWidth = std::max(sourceWidth / 2u, 1u);
    const uint32_t targetHeight = std::max(sourceHeight / 2u, 1u);
    std::vector<uint8_t> target(static_cast<size_t>(rgba32fByteSize(targetWidth, targetHeight)));
    for (uint32_t y = 0; y < targetHeight; ++y) {
        for (uint32_t x = 0; x < targetWidth; ++x) {
            double sums[4]{};
            uint32_t sampleCount = 0;
            for (uint32_t offsetY = 0; offsetY < 2u; ++offsetY) {
                const uint32_t sourceY = std::min(y * 2u + offsetY, sourceHeight - 1u);
                for (uint32_t offsetX = 0; offsetX < 2u; ++offsetX) {
                    const uint32_t sourceX = std::min(x * 2u + offsetX, sourceWidth - 1u);
                    const size_t sourceOffset = static_cast<size_t>(sourceY * sourceWidth + sourceX) * 16u;
                    float sample[4]{};
                    std::memcpy(sample, sourcePixels + sourceOffset, sizeof(sample));
                    for (uint32_t c = 0; c < 4u; ++c) { sums[c] += static_cast<double>(sample[c]); }
                    ++sampleCount;
                }
            }
            float out[4]{};
            const double invCount = 1.0 / static_cast<double>(sampleCount);
            for (uint32_t c = 0; c < 4u; ++c) { out[c] = static_cast<float>(sums[c] * invCount); }
            const size_t targetOffset = static_cast<size_t>(y * targetWidth + x) * 16u;
            std::memcpy(target.data() + targetOffset, out, sizeof(out));
        }
    }
    return target;
}

std::vector<DecodedMaterialTexture> buildFloatMaterialMipChain(
    const uint8_t* pixels,
    uint32_t width,
    uint32_t height,
    std::string_view label)
{
    std::vector<DecodedMaterialTexture> mipChain;
    mipChain.reserve(mipCountForDimensions(width, height));

    DecodedMaterialTexture baseMip;
    baseMip.width = width;
    baseMip.height = height;
    baseMip.format = Format::RGBA32Sfloat;
    baseMip.label = std::string(label);
    const uint64_t baseByteSize = rgba32fByteSize(width, height);
    baseMip.pixels.assign(pixels, pixels + static_cast<size_t>(baseByteSize));
    mipChain.push_back(std::move(baseMip));

    while (mipChain.back().width > 1 || mipChain.back().height > 1) {
        const DecodedMaterialTexture& sourceMip = mipChain.back();
        DecodedMaterialTexture nextMip;
        nextMip.width = std::max(sourceMip.width / 2u, 1u);
        nextMip.height = std::max(sourceMip.height / 2u, 1u);
        nextMip.format = Format::RGBA32Sfloat;
        nextMip.label = std::string(label);
        nextMip.pixels = buildNextRgba32fMip(sourceMip.pixels.data(), sourceMip.width, sourceMip.height);
        mipChain.push_back(std::move(nextMip));
    }
    return mipChain;
}

std::vector<uint8_t> transformFloatPixelsRgb(
    const uint8_t* sourcePixels,
    uint32_t width,
    uint32_t height,
    const color::Matrix& matrix)
{
    const uint64_t byteSize = rgba32fByteSize(width, height);
    std::vector<uint8_t> out(static_cast<size_t>(byteSize));
    const size_t pixelCount = static_cast<size_t>(width) * static_cast<size_t>(height);
    for (size_t i = 0; i < pixelCount; ++i) {
        float px[4]{};
        std::memcpy(px, sourcePixels + i * 16u, sizeof(px));
        const color::RGB transformed = color::transform(matrix, {px[0], px[1], px[2]});
        const float dst[4]{transformed[0], transformed[1], transformed[2], px[3]};
        std::memcpy(out.data() + i * 16u, dst, sizeof(dst));
    }
    return out;
}

struct ImageColorUsage {
    bool usedAsColorWithoutOverride = false;
    bool usedAsColorWithExplicitOverride = false;
    bool usedAsData = false;
};

ImageColorUsage collectImageColorUsage(const scene::Scene& loadedScene, size_t imageIndex)
{
    ImageColorUsage usage;
    const auto recordTextureInfo = [&](const scene::RenderTextureInfo& info) {
        if (info.textureIndex < 0 || static_cast<size_t>(info.textureIndex) >= loadedScene.textures().size()) {
            return;
        }
        const int32_t texImage = loadedScene.textures()[static_cast<size_t>(info.textureIndex)].imageIndex;
        if (texImage < 0 || static_cast<size_t>(texImage) != imageIndex) { return; }
        if (info.colorMetadata.semantic == TextureSemantic::Data) {
            usage.usedAsData = true;
        } else if (info.colorMetadata.source.transfer == TransferFunction::sRGB) {
            usage.usedAsColorWithoutOverride = true;
        } else {
            usage.usedAsColorWithExplicitOverride = true;
        }
    };
    for (const scene::RenderMaterial& material : loadedScene.materials()) {
        for (const auto* info : {
                &material.baseColorTexture, &material.metallicRoughnessTexture, &material.normalTexture,
                &material.displacementTexture, &material.occlusionTexture, &material.emissiveTexture,
                &material.transmissionTexture, &material.thicknessTexture,
                &material.diffuseTransmissionTexture, &material.diffuseTransmissionColorTexture,
                &material.specularTexture, &material.specularColorTexture}) {
            recordTextureInfo(*info);
        }
        for (const auto& customTex : material.customTextures) {
            recordTextureInfo(customTex);
        }
        if (material.terrainLayers) {
            for (const auto& w : material.terrainLayers->weightMaps) { recordTextureInfo(w); }
            for (const auto& layer : material.terrainLayers->layers) {
                recordTextureInfo(layer.baseColor);
                recordTextureInfo(layer.normal);
                recordTextureInfo(layer.roughness);
            }
        }
    }
    for (const scene::RenderDecal& decal : loadedScene.decals()) {
        if (decal.baseColorTexture >= 0 &&
            static_cast<size_t>(decal.baseColorTexture) < loadedScene.textures().size() &&
            loadedScene.textures()[static_cast<size_t>(decal.baseColorTexture)].imageIndex == static_cast<int32_t>(imageIndex)) {
            usage.usedAsColorWithoutOverride = true;
        }
        if (decal.roughnessTexture >= 0 &&
            static_cast<size_t>(decal.roughnessTexture) < loadedScene.textures().size() &&
            loadedScene.textures()[static_cast<size_t>(decal.roughnessTexture)].imageIndex == static_cast<int32_t>(imageIndex)) {
            usage.usedAsData = true;
        }
    }
    return usage;
}

bool resolveExrMaterialTextureColor(
    const scene::Scene& loadedScene,
    size_t imageIndex,
    std::string_view label,
    const scene::RenderImage::EXRDecodeMetadata& exrMetadata,
    const uint8_t* basePixels,
    uint32_t width,
    uint32_t height,
    const std::vector<scene::RenderImage::Mip>* preparedMips,
    std::optional<ColorPrimaries>& outResolvedPrimaries,
    std::vector<scene::RenderImage::Mip>& outTransformedMips,
    std::vector<uint8_t>& outTransformedBase,
    std::string& log)
{
    outResolvedPrimaries.reset();
    outTransformedMips.clear();
    outTransformedBase.clear();
    if (!exrMetadata.valid) { return true; }

    const ImageColorUsage usage = collectImageColorUsage(loadedScene, imageIndex);
    if (!usage.usedAsColorWithoutOverride) { return true; }

    color::EXRChromaticities srcChroma{};
    std::string chromaError;
    if (!color::resolveEXRChromaticities(toCExrMetadata(exrMetadata), std::nullopt, srcChroma, &chromaError)) {
        appendScenePathTraceWarning(
            log, "OpenEXR material texture '" + std::string(label) + "': " + chromaError);
        return false;
    }

    if (const auto matched = color::matchKnownLinearColorSpace(srcChroma)) {
        outResolvedPrimaries = matched->primaries;
        return true;
    }

    // Custom chromaticities outside the 4-entry GPU primaries table (e.g. Display-P3):
    // convert linear RGB to the active working color space on CPU unless shared with a Data or explicit-override slot.
    if (usage.usedAsData || usage.usedAsColorWithExplicitOverride) {
        appendScenePathTraceWarning(
            log,
            "OpenEXR material texture '" + std::string(label) +
                "' with custom chromaticities is shared across incompatible color/data slots; preserving raw float channels");
        return true;
    }

    const SceneWorkingColorSpace workingSpace = sceneWorkingColorSpace();
    color::Matrix toWorking{};
    if (!color::computeChromaticitiesToWorkingMatrix(srcChroma, workingSpace, toWorking, &chromaError)) {
        appendScenePathTraceWarning(
            log, "OpenEXR material texture '" + std::string(label) + "': " + chromaError);
        return false;
    }
    if (preparedMips != nullptr && !preparedMips->empty()) {
        outTransformedMips.reserve(preparedMips->size());
        for (const auto& mip : *preparedMips) {
            if (mip.pixels.size() < rgba32fByteSize(mip.width, mip.height)) {
                appendScenePathTraceWarning(
                    log, "OpenEXR material texture '" + std::string(label) + "' has truncated float mip data");
                return false;
            }
            outTransformedMips.push_back(scene::RenderImage::Mip{
                .width = mip.width,
                .height = mip.height,
                .pixels = transformFloatPixelsRgb(mip.pixels.data(), mip.width, mip.height, toWorking),
            });
        }
    } else if (basePixels != nullptr) {
        outTransformedBase = transformFloatPixelsRgb(basePixels, width, height, toWorking);
    }
    outResolvedPrimaries = workingSpace == SceneWorkingColorSpace::ACEScg
        ? ColorPrimaries::ACESAP1 : ColorPrimaries::Rec709;
    return true;
}

std::vector<uint8_t> buildNextRgba8Mip(
    const uint8_t* sourcePixels,
    uint32_t sourceWidth,
    uint32_t sourceHeight)
{
    const uint32_t targetWidth = std::max(sourceWidth / 2u, 1u);
    const uint32_t targetHeight = std::max(sourceHeight / 2u, 1u);
    std::vector<uint8_t> target(static_cast<size_t>(rgba8ByteSize(targetWidth, targetHeight)));

    if (sourceWidth >= 2u && sourceHeight >= 2u && (sourceWidth & 1u) == 0u && (sourceHeight & 1u) == 0u) {
        const size_t sourceRowStride = static_cast<size_t>(sourceWidth) * 4u;
        for (uint32_t y = 0; y < targetHeight; ++y) {
            const uint8_t* row0 = sourcePixels + static_cast<size_t>(y * 2u) * sourceRowStride;
            const uint8_t* row1 = row0 + sourceRowStride;
            uint8_t* dst = target.data() + static_cast<size_t>(y) * targetWidth * 4u;
            for (uint32_t x = 0; x < targetWidth; ++x) {
                const uint8_t* p0 = row0 + static_cast<size_t>(x) * 8u;
                const uint8_t* p1 = row1 + static_cast<size_t>(x) * 8u;
                uint8_t* out = dst + static_cast<size_t>(x) * 4u;
                out[0] = static_cast<uint8_t>((uint32_t(p0[0]) + p0[4] + p1[0] + p1[4] + 2u) >> 2u);
                out[1] = static_cast<uint8_t>((uint32_t(p0[1]) + p0[5] + p1[1] + p1[5] + 2u) >> 2u);
                out[2] = static_cast<uint8_t>((uint32_t(p0[2]) + p0[6] + p1[2] + p1[6] + 2u) >> 2u);
                out[3] = static_cast<uint8_t>((uint32_t(p0[3]) + p0[7] + p1[3] + p1[7] + 2u) >> 2u);
            }
        }
        return target;
    }

    for (uint32_t y = 0; y < targetHeight; ++y) {
        for (uint32_t x = 0; x < targetWidth; ++x) {
            uint32_t sums[4] = {};
            uint32_t sampleCount = 0;
            for (uint32_t offsetY = 0; offsetY < 2; ++offsetY) {
                const uint32_t sourceY = std::min(y * 2u + offsetY, sourceHeight - 1u);
                for (uint32_t offsetX = 0; offsetX < 2; ++offsetX) {
                    const uint32_t sourceX = std::min(x * 2u + offsetX, sourceWidth - 1u);
                    const size_t sourceOffset =
                        static_cast<size_t>(sourceY * sourceWidth + sourceX) * 4u;
                    for (uint32_t component = 0; component < 4; ++component) {
                        sums[component] += sourcePixels[sourceOffset + component];
                    }
                    ++sampleCount;
                }
            }

            const size_t targetOffset = static_cast<size_t>(y * targetWidth + x) * 4u;
            for (uint32_t component = 0; component < 4; ++component) {
                target[targetOffset + component] =
                    static_cast<uint8_t>((sums[component] + sampleCount / 2u) / sampleCount);
            }
        }
    }
    return target;
}

std::vector<DecodedMaterialTexture> buildMaterialMipChain(
    const uint8_t* pixels,
    uint32_t width,
    uint32_t height,
    std::string_view label)
{
    std::vector<DecodedMaterialTexture> mipChain;
    mipChain.reserve(mipCountForDimensions(width, height));

    DecodedMaterialTexture baseMip;
    baseMip.width = width;
    baseMip.height = height;
    baseMip.label = std::string(label);
    const uint64_t baseByteSize = rgba8ByteSize(width, height);
    baseMip.pixels.assign(pixels, pixels + static_cast<size_t>(baseByteSize));
    mipChain.push_back(std::move(baseMip));

    while (mipChain.back().width > 1 || mipChain.back().height > 1) {
        const DecodedMaterialTexture& sourceMip = mipChain.back();
        DecodedMaterialTexture nextMip;
        nextMip.width = std::max(sourceMip.width / 2u, 1u);
        nextMip.height = std::max(sourceMip.height / 2u, 1u);
        nextMip.label = std::string(label);
        nextMip.pixels = buildNextRgba8Mip(
            sourceMip.pixels.data(),
            sourceMip.width,
            sourceMip.height);
        mipChain.push_back(std::move(nextMip));
    }
    return mipChain;
}

bool decodeSceneTexture(
    const scene::Scene& loadedScene,
    uint32_t textureIndex,
    DecodedMaterialTexture& outTexture,
    std::string& log)
{
    outTexture = DecodedMaterialTexture{};
    if (textureIndex >= loadedScene.textures().size()) {
        return false;
    }

    const scene::RenderTexture& texture = loadedScene.textures()[textureIndex];
    if (texture.imageIndex < 0 || static_cast<size_t>(texture.imageIndex) >= loadedScene.images().size()) {
        return false;
    }

    const scene::RenderImage& image = loadedScene.images()[static_cast<size_t>(texture.imageIndex)];
    outTexture.label = texture.name.empty() ? image.name : texture.name;
    if (!image.decodedMips.empty()) {
        outTexture.width = image.decodedMips.front().width;
        outTexture.height = image.decodedMips.front().height;
        outTexture.format = image.decodedFormat == scene::RenderImage::PixelFormat::RGBA32Sfloat
            ? Format::RGBA32Sfloat : Format::RGBA8Unorm;
        outTexture.exrMetadata = image.exrMetadata;
        outTexture.preparedMips = &image.decodedMips;
        return outTexture.width > 0 && outTexture.height > 0;
    }
    if (image.decodeAttempted) {
        appendScenePathTraceWarning(
            log,
            image.decodeWarning.empty() ? "failed to decode material texture" : image.decodeWarning);
        return false;
    }

    std::filesystem::path resolvedPath;
    if (image.encodedData.empty() && !image.uri.empty() && image.uri.rfind("data:", 0) != 0) {
        resolvedPath = io::pathFromUtf8(image.uri);
        if (resolvedPath.is_relative()) {
            resolvedPath = loadedScene.filename().parent_path() / resolvedPath;
        }
    }
    if (isExrMaterialSource(image.encodedData.empty() ? nullptr : &image.encodedData, resolvedPath)) {
        std::string exrWarning;
        const bool decodedExr = !image.encodedData.empty()
            ? decodeExrBytesForMaterial(
                  image.encodedData.data(), image.encodedData.size(), outTexture.label,
                  outTexture.width, outTexture.height, outTexture.pixels, outTexture.exrMetadata, exrWarning)
            : decodeExrFileForMaterial(
                  resolvedPath, outTexture.label,
                  outTexture.width, outTexture.height, outTexture.pixels, outTexture.exrMetadata, exrWarning);
        if (!decodedExr) {
            appendScenePathTraceWarning(log, exrWarning);
            return false;
        }
        outTexture.format = Format::RGBA32Sfloat;
        return true;
    }

    int width = 0;
    int height = 0;
    int channelCount = 0;
    stbi_uc* pixels = nullptr;
    if (!image.encodedData.empty()) {
        if (image.encodedData.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            appendScenePathTraceWarning(log, "embedded glTF image is too large to decode");
            return false;
        }
        pixels = stbi_load_from_memory(
            image.encodedData.data(),
            static_cast<int>(image.encodedData.size()),
            &width,
            &height,
            &channelCount,
            4);
    } else if (!image.uri.empty()) {
        if (image.uri.rfind("data:", 0) == 0) {
            appendScenePathTraceWarning(log, "data URI material textures are not supported yet");
            return false;
        }
        pixels = stbi_load(io::pathUtf8(resolvedPath).c_str(), &width, &height, &channelCount, 4);
    }

    if (pixels == nullptr || width <= 0 || height <= 0) {
        std::string message = "failed to decode material texture";
        if (!outTexture.label.empty()) {
            message += " '";
            message += outTexture.label;
            message += "'";
        }
        if (const char* reason = stbi_failure_reason()) {
            message += ": ";
            message += reason;
        }
        appendScenePathTraceWarning(log, message);
        return false;
    }

    const uint64_t byteSize = static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4ull;
    if (byteSize > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        stbi_image_free(pixels);
        appendScenePathTraceWarning(log, "decoded material texture is too large");
        return false;
    }
    outTexture.width = static_cast<uint32_t>(width);
    outTexture.height = static_cast<uint32_t>(height);
    outTexture.pixels.assign(pixels, pixels + static_cast<size_t>(byteSize));
    stbi_image_free(pixels);
    return true;
}

class CPUMaterialTexturePrefetch {
public:
    struct Request {
        std::string label;
        std::filesystem::path filePath;
        const std::vector<uint8_t>* encodedData = nullptr;
    };
    struct ResultItem {
        bool ready = false;
        bool ok = false;
        uint32_t width = 0;
        uint32_t height = 0;
        Format format = Format::RGBA8Unorm;
        scene::RenderImage::EXRDecodeMetadata exrMetadata{};
        std::string label;
        std::vector<scene::RenderImage::Mip> mips;
        std::string warning;
    };

    CPUMaterialTexturePrefetch(std::vector<Request> requests, uint32_t requestedWorkers)
        : requests_(std::move(requests)),
          results_(requests_.size()),
          maxInFlight_(std::max<size_t>(1u, std::min<size_t>(requests_.size(), std::clamp<size_t>(requestedWorkers, 1u, 8u) * 2u)))
    {
        if (requests_.empty()) { return; }
        const size_t workerCount = std::min<size_t>(requests_.size(), std::clamp<size_t>(requestedWorkers, 1u, 8u));
        workers_.reserve(workerCount);
        for (size_t i = 0; i < workerCount; ++i) {
            workers_.emplace_back([this] { workerLoop(); });
        }
    }

    ~CPUMaterialTexturePrefetch()
    {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        workers_.clear();
    }

    const ResultItem* front()
    {
        std::lock_guard lock(mutex_);
        if (head_ >= results_.size() || !results_[head_].ready) { return nullptr; }
        return &results_[head_];
    }

    void wait()
    {
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [&] { return head_ >= results_.size() || results_[head_].ready || stop_; });
    }

    void waitFor(std::chrono::duration<double, std::milli> timeout)
    {
        std::unique_lock lock(mutex_);
        cv_.wait_for(lock, timeout, [&] { return head_ >= results_.size() || results_[head_].ready || stop_; });
    }

    void pop()
    {
        {
            std::lock_guard lock(mutex_);
            if (head_ < results_.size()) {
                results_[head_].mips.clear();
                results_[head_].mips.shrink_to_fit();
                ++head_;
            }
        }
        cv_.notify_all();
    }

private:
    void workerLoop()
    {
        for (;;) {
            size_t slot = 0;
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, [&] {
                    return stop_ || nextDispatch_ >= requests_.size() || (nextDispatch_ - head_) < maxInFlight_;
                });
                if (stop_ || nextDispatch_ >= requests_.size()) { return; }
                slot = nextDispatch_++;
            }

            const auto& req = requests_[slot];
            ResultItem item;
            item.label = req.label;
            if (isExrMaterialSource(req.encodedData, req.filePath)) {
                uint32_t exrWidth = 0;
                uint32_t exrHeight = 0;
                std::vector<uint8_t> exrPixels;
                const bool decodedExr = (req.encodedData && !req.encodedData->empty())
                    ? decodeExrBytesForMaterial(
                          req.encodedData->data(), req.encodedData->size(), req.label,
                          exrWidth, exrHeight, exrPixels, item.exrMetadata, item.warning)
                    : decodeExrFileForMaterial(
                          req.filePath, req.label,
                          exrWidth, exrHeight, exrPixels, item.exrMetadata, item.warning);
                if (decodedExr && exrWidth > 0 && exrHeight > 0) {
                    auto chain = buildFloatMaterialMipChain(exrPixels.data(), exrWidth, exrHeight, req.label);
                    item.mips.reserve(chain.size());
                    for (auto& mip : chain) {
                        item.mips.push_back(scene::RenderImage::Mip{
                            .width = mip.width,
                            .height = mip.height,
                            .pixels = std::move(mip.pixels),
                        });
                    }
                    item.width = exrWidth;
                    item.height = exrHeight;
                    item.format = Format::RGBA32Sfloat;
                    item.ok = true;
                }
                item.ready = true;
                {
                    std::lock_guard lock(mutex_);
                    results_[slot] = std::move(item);
                }
                cv_.notify_all();
                continue;
            }
            int width = 0, height = 0, channelCount = 0;
            stbi_uc* pixels = nullptr;
            if (req.encodedData && !req.encodedData->empty()) {
                if (req.encodedData->size() <= static_cast<size_t>(std::numeric_limits<int>::max())) {
                    pixels = stbi_load_from_memory(req.encodedData->data(),
                        static_cast<int>(req.encodedData->size()), &width, &height, &channelCount, 4);
                } else {
                    item.warning = "embedded glTF image is too large to decode";
                }
            } else if (!req.filePath.empty()) {
                pixels = stbi_load(io::pathUtf8(req.filePath).c_str(), &width, &height, &channelCount, 4);
            }

            if (pixels && width > 0 && height > 0) {
                const uint64_t byteSize = static_cast<uint64_t>(width) * static_cast<uint64_t>(height) * 4ull;
                if (byteSize <= static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
                    auto chain = buildMaterialMipChain(pixels, static_cast<uint32_t>(width), static_cast<uint32_t>(height), req.label);
                    item.mips.reserve(chain.size());
                    for (auto& mip : chain) {
                        item.mips.push_back(scene::RenderImage::Mip{
                            .width = mip.width,
                            .height = mip.height,
                            .pixels = std::move(mip.pixels),
                        });
                    }
                    item.width = static_cast<uint32_t>(width);
                    item.height = static_cast<uint32_t>(height);
                    item.ok = true;
                } else {
                    item.warning = "decoded material texture is too large";
                }
            } else if (item.warning.empty()) {
                item.warning = "failed to decode material texture";
                if (!req.label.empty()) {
                    item.warning += " '";
                    item.warning += req.label;
                    item.warning += "'";
                }
            }
            if (pixels) { stbi_image_free(pixels); }
            item.ready = true;

            {
                std::lock_guard lock(mutex_);
                results_[slot] = std::move(item);
            }
            cv_.notify_all();
        }
    }

    std::vector<Request> requests_;
    std::vector<ResultItem> results_;
    size_t maxInFlight_ = 1;
    std::mutex mutex_;
    std::condition_variable cv_;
    size_t head_ = 0;
    size_t nextDispatch_ = 0;
    bool stop_ = false;
    std::vector<std::jthread> workers_;
};

// Persistent background decoder for runtime texture mip migrations. Reuses
// worker thread(s), Ktx2MipReader / ZSTD_DCtx, and cached decode scratch across
// batches, and copies decoded mip payloads directly into pre-allocated mapped
// staging memory off the main thread.
class Ktx2MigrationDecoder {
public:
    struct JobRequest {
        Ktx2TextureInfo info;
        uint32_t firstMip = 0;
        uint8_t* stagingMapped = nullptr;
        std::vector<ScenePathTraceTextureMipUpload> mipUploads;
    };

    struct JobResult {
        bool ready = false;
        std::string error;
        double workerMs = 0.0;
    };

    Ktx2MigrationDecoder() = default;
    Ktx2MigrationDecoder(const Ktx2MigrationDecoder&) = delete;
    Ktx2MigrationDecoder& operator=(const Ktx2MigrationDecoder&) = delete;

    ~Ktx2MigrationDecoder()
    {
        cancelBatch();
        for (auto& worker : workers_) { worker.request_stop(); }
        cv_.notify_all();
        workers_.clear();
    }

    void startBatch(std::vector<JobRequest> requests, uint32_t maxWorkers)
    {
        cancelBatch();
        if (requests.empty()) { return; }
        const size_t targetWorkers = std::min<size_t>(
            requests.size(), std::clamp<uint32_t>(maxWorkers, 1u, 2u));
        while (workers_.size() < targetWorkers) {
            workers_.emplace_back([this](std::stop_token stop) { workerLoop(stop); });
        }
        auto batch = std::make_shared<Batch>();
        batch->jobs.reserve(requests.size());
        for (auto& req : requests) {
            batch->jobs.push_back(Job{.request = std::move(req)});
        }
        {
            std::lock_guard lock(mutex_);
            activeBatch_ = std::move(batch);
        }
        cv_.notify_all();
    }

    const JobResult* front() const
    {
        std::lock_guard lock(mutex_);
        if (!activeBatch_ || activeBatch_->consumed >= activeBatch_->jobs.size()) { return nullptr; }
        const auto& job = activeBatch_->jobs[activeBatch_->consumed];
        return job.result.ready ? &job.result : nullptr;
    }

    void pop()
    {
        std::lock_guard lock(mutex_);
        if (activeBatch_ && activeBatch_->consumed < activeBatch_->jobs.size()) {
            ++activeBatch_->consumed;
        }
    }

    void finishBatch()
    {
        std::shared_ptr<Batch> remaining;
        {
            std::lock_guard lock(mutex_);
            if (!activeBatch_) { return; }
            if (activeBatch_->inFlightWorkers == 0 && activeBatch_->consumed >= activeBatch_->jobs.size()) {
                activeBatch_.reset();
                return;
            }
            remaining = std::move(activeBatch_);
            remaining->cancelled.store(true, std::memory_order_release);
        }
        cv_.notify_all();
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [&] { return remaining->inFlightWorkers == 0; });
    }

    void cancelBatch()
    {
        std::shared_ptr<Batch> batch;
        {
            std::lock_guard lock(mutex_);
            batch = std::move(activeBatch_);
            if (batch) {
                batch->cancelled.store(true, std::memory_order_release);
            }
        }
        if (!batch) { return; }
        cv_.notify_all();
        std::unique_lock lock(mutex_);
        cv_.wait(lock, [&] { return batch->inFlightWorkers == 0; });
    }

private:
    struct Job {
        JobRequest request;
        JobResult result;
    };

    struct Batch {
        std::vector<Job> jobs;
        size_t next = 0;
        size_t consumed = 0;
        uint32_t inFlightWorkers = 0;
        std::atomic<bool> cancelled{false};
    };

    void workerLoop(std::stop_token stop)
    {
        Ktx2MipReader reader;
        std::vector<uint8_t> mipScratch;
        for (;;) {
            std::shared_ptr<Batch> batch;
            size_t index = 0;
            {
                std::unique_lock lock(mutex_);
                cv_.wait(lock, stop, [&] {
                    return activeBatch_ &&
                        !activeBatch_->cancelled.load(std::memory_order_relaxed) &&
                        activeBatch_->next < activeBatch_->jobs.size();
                });
                if (stop.stop_requested()) { return; }
                batch = activeBatch_;
                index = batch->next++;
                ++batch->inFlightWorkers;
            }
            auto& job = batch->jobs[index];
            auto& result = job.result;
            const auto begin = SceneResourceLogClock::now();
            try {
                const uint32_t first = job.request.firstMip;
                if (job.request.stagingMapped == nullptr ||
                    first >= job.request.info.levels.size() ||
                    job.request.mipUploads.size() != job.request.info.levels.size() - first) {
                    result.error = "Invalid KTX2 migration staging target";
                } else if (reader.open(job.request.info, result.error)) {
                    const uint32_t mipCount = uint32_t(job.request.info.levels.size()) - first;
                    for (uint32_t mip = 0; mip < mipCount; ++mip) {
                        if (stop.stop_requested() || batch->cancelled.load(std::memory_order_acquire)) { break; }
                        // Decode into cached RAM so Zstd back-references never read write-combined staging.
                        if (!reader.decode(first + mip, mipScratch, result.error)) { break; }
                        const auto& upload = job.request.mipUploads[mip];
                        if (mipScratch.size() != upload.byteSize) {
                            result.error = "Decoded KTX2 mip size mismatch for migration staging";
                            break;
                        }
                        std::memcpy(job.request.stagingMapped + upload.bufferOffset,
                            mipScratch.data(), mipScratch.size());
                    }
                }
            } catch (const std::exception& exception) {
                result.error = exception.what();
            } catch (...) {
                result.error = "KTX2 migration decode failed with an unknown exception";
            }
            reader.close();
            result.workerMs = sceneResourceElapsedMilliseconds(begin);
            {
                std::lock_guard lock(mutex_);
                result.ready = true;
                --batch->inFlightWorkers;
            }
            cv_.notify_all();
        }
    }

    mutable std::mutex mutex_;
    std::condition_variable_any cv_;
    std::shared_ptr<Batch> activeBatch_;
    std::vector<std::jthread> workers_;
};

Result<> createMaterialTexture(
    Device& device,
    SceneUploadStagingArena& stagingArena,
    const uint8_t* pixels,
    uint32_t width,
    uint32_t height,
    std::string_view label,
    ScenePathTraceMaterialTexture& outTexture,
    std::string& log,
    const std::vector<scene::RenderImage::Mip>* preparedMips = nullptr,
    Format format = Format::RGBA8Unorm)
{
    if ((pixels == nullptr && (preparedMips == nullptr || preparedMips->empty())) ||
        width == 0 || height == 0 ||
        (format != Format::RGBA8Unorm && format != Format::RGBA32Sfloat)) {
        return makeError(Error::InvalidArgument);
    }

    outTexture = ScenePathTraceMaterialTexture{};
    outTexture.width = width;
    outTexture.height = height;
    outTexture.format = format;
    std::vector<DecodedMaterialTexture> generatedMipChain;
    if (preparedMips == nullptr || preparedMips->empty()) {
        generatedMipChain = format == Format::RGBA32Sfloat
            ? buildFloatMaterialMipChain(pixels, width, height, label)
            : buildMaterialMipChain(pixels, width, height, label);
    }
    const size_t mipCount = preparedMips != nullptr && !preparedMips->empty()
        ? preparedMips->size()
        : generatedMipChain.size();
    outTexture.mipCount = static_cast<uint32_t>(mipCount);
    outTexture.sourceWidth = width;
    outTexture.sourceHeight = height;
    outTexture.sourceMipCount = outTexture.mipCount;
    outTexture.mipUploads.reserve(mipCount);
    outTexture.byteSize = 0;
    const uint64_t uploadAlignment = std::max<uint64_t>(
        device.capabilities().textureUploadBufferOffsetAlignment,
        format == Format::RGBA32Sfloat ? 16ull : 1ull);
    uint64_t allocationSize = 0;
    for (uint32_t mipIndex = 0; mipIndex < mipCount; ++mipIndex) {
        const uint32_t mipWidth = preparedMips != nullptr && !preparedMips->empty()
            ? (*preparedMips)[mipIndex].width
            : generatedMipChain[mipIndex].width;
        const uint32_t mipHeight = preparedMips != nullptr && !preparedMips->empty()
            ? (*preparedMips)[mipIndex].height
            : generatedMipChain[mipIndex].height;
        const std::vector<uint8_t>& mipPixels = preparedMips != nullptr && !preparedMips->empty()
            ? (*preparedMips)[mipIndex].pixels
            : generatedMipChain[mipIndex].pixels;
        ScenePathTraceTextureMipUpload upload;
        upload.width = mipWidth;
        upload.height = mipHeight;
        upload.byteSize = format == Format::RGBA32Sfloat
            ? rgba32fByteSize(mipWidth, mipHeight)
            : rgba8ByteSize(mipWidth, mipHeight);
        upload.bufferOffset = (allocationSize + uploadAlignment - 1u) /
            uploadAlignment * uploadAlignment;
        if (mipPixels.size() < upload.byteSize ||
            upload.bufferOffset > std::numeric_limits<size_t>::max() - upload.byteSize) {
            return makeError(Error::InvalidArgument);
        }
        allocationSize = upload.bufferOffset + upload.byteSize;
        outTexture.byteSize += upload.byteSize;
        outTexture.mipUploads.push_back(std::move(upload));
    }

    std::string uploadLabel = "ScenePathTracePass texture upload ";
    uploadLabel += std::string(label);
    void* mapped = nullptr;
    Result<> result = stagingArena.allocate(
        device,
        allocationSize,
        uploadAlignment,
        outTexture.uploadBuffer,
        outTexture.uploadBufferOffset,
        mapped,
        log,
        uploadLabel);
    if (!result) {
        return result;
    }
    // Copy each existing mip directly to its final staging offset. There is no
    // packed CPU vector to initialize, grow, or copy a second time.
    for (size_t mipIndex = 0; mipIndex < mipCount; ++mipIndex) {
        const auto& mipPixels = preparedMips != nullptr && !preparedMips->empty()
            ? (*preparedMips)[mipIndex].pixels : generatedMipChain[mipIndex].pixels;
        const auto& upload = outTexture.mipUploads[mipIndex];
        std::memcpy(static_cast<uint8_t*>(mapped) + upload.bufferOffset,
            mipPixels.data(), static_cast<size_t>(upload.byteSize));
    }
    outTexture.uploadBuffer->flush({outTexture.uploadBufferOffset, allocationSize});
    outTexture.uploadAllocationSize = allocationSize;

    result = createSharedTexture(device,
        TextureDesc{
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination,
            .format = outTexture.format,
            .width = width,
            .height = height,
            .depth = 1,
            .mipCount = outTexture.mipCount,
            .layerCount = 1,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Copy,
            .memoryDomain = MemoryBudgetDomain::MaterialTextures,
        },
        outTexture.texture);
    if (!result || outTexture.texture == nullptr) {
        log += resultMessage(std::string("createTexture(ScenePathTracePass material texture ") + std::string(label) + ")", result);
        log += '\n';
        return result ? makeError(Error::Failure) : result;
    }

    result = createSharedTextureView(device,
        *outTexture.texture,
        TextureViewDesc{
            .format = outTexture.format,
            .range = {.baseMip = 0, .mipCount = outTexture.mipCount, .baseLayer = 0, .layerCount = 1},
        },
        outTexture.view);
    if (!result || outTexture.view == nullptr) {
        log += resultMessage(std::string("createTextureView(ScenePathTracePass material texture ") + std::string(label) + ")", result);
        log += '\n';
        return result ? makeError(Error::Failure) : result;
    }
    return {};
}

Result<> createKtxMaterialTexture(Device& device, SceneUploadStagingArena& arena,
    Ktx2MipReader& reader, std::vector<uint8_t>& bytes, SceneTextureLoadTiming& timing,
    const Ktx2TextureInfo& info, uint32_t firstMip, ScenePathTraceMaterialTexture& texture, std::string& log,
    const Ktx2PrefetchResult* prefetched = nullptr)
{
    UploadCPUTimer totalTimer{timing.totalMs};
    timing.path = io::pathUtf8(info.path);
    texture = {};
    const auto desc = info.textureDesc(firstMip);
    texture.width = desc.width; texture.height = desc.height; texture.mipCount = desc.mipCount;
    texture.sourceWidth = info.width; texture.sourceHeight = info.height;
    texture.sourceMipCount = uint32_t(info.levels.size()); texture.residentFirstMip = firstMip;
    texture.format = desc.format; texture.byteSize = info.tailBytes(firstMip);
    const uint64_t alignment = std::max<uint64_t>(16, device.capabilities().textureUploadBufferOffsetAlignment);
    uint64_t size = 0;
    for (uint32_t i = 0; i < desc.mipCount; ++i) {
        const uint64_t offset = (size + alignment - 1) / alignment * alignment;
        const uint64_t bytes = info.levels[firstMip+i].decodedBytes;
        texture.mipUploads.push_back({offset,std::max(desc.width >> i,1u),std::max(desc.height >> i,1u),bytes});
        size = offset + bytes;
    }
    auto phaseBegin = SceneResourceLogClock::now();
    Result<> result = createSharedTexture(device, desc, texture.texture);
    if (!result) { log = "Cannot allocate KTX2 texture: " + io::pathUtf8(info.path); return result; }
    result = createSharedTextureView(device, *texture.texture,
        {.format=desc.format,.range={.mipCount=desc.mipCount},.swizzle=info.swizzle}, texture.view);
    timing.imageCreateMs += sceneResourceElapsedMilliseconds(phaseBegin);
    if (!result) { return result; }
    void* mapped = nullptr;
    phaseBegin = SceneResourceLogClock::now();
    result = arena.allocate(device,size,alignment,texture.uploadBuffer,texture.uploadBufferOffset,mapped,log,"KTX2 mip tail");
    timing.stagingMs += sceneResourceElapsedMilliseconds(phaseBegin);
    if (!result) { return result; }
    const auto before = reader.stats();
    if (!prefetched && !reader.open(info, log)) { return makeError(Error::Failure); }
    for (uint32_t i = 0; i < desc.mipCount; ++i) {
        if (!prefetched && !reader.decode(firstMip+i,bytes,log)) { reader.close(); return makeError(Error::Failure); }
        const auto& source = prefetched ? prefetched->mips[i] : bytes;
        UploadCPUTimer copyTimer{timing.copyMs};
        std::memcpy(static_cast<uint8_t*>(mapped)+texture.mipUploads[i].bufferOffset,source.data(),source.size());
    }
    reader.close();
    timing.openMs = prefetched ? prefetched->stats.openMs : reader.stats().openMs - before.openMs;
    timing.readMs = prefetched ? prefetched->stats.readMs : reader.stats().readMs - before.readMs;
    timing.decodeMs = prefetched ? prefetched->stats.decodeMs : reader.stats().decodeMs - before.decodeMs;
    if (prefetched) { timing.totalMs += prefetched->workerMs; }
    phaseBegin = SceneResourceLogClock::now();
    texture.uploadBuffer->flush({texture.uploadBufferOffset, size});
    timing.flushMs += sceneResourceElapsedMilliseconds(phaseBegin);
    texture.uploadAllocationSize = size;
    return {};
}

void stampTextureFormat(SceneMaterialData::TextureInfo& info, const ScenePathTraceMaterialTexture& texture, bool normal)
{
    info.sourceLodTerm = makeTextureLodTerm(texture.sourceWidth, texture.sourceHeight);
    info.sourceMipCount = texture.sourceMipCount;
    // KTX2 vkFormat declares the transfer function: sRGB views decode in
    // hardware, while UNORM KTX2 and OpenEXR RGBA32Sfloat are already linear.
    // Legacy PNG views retain their existing shader-side sRGB conversion.
    const uint32_t originalFlags = uint32_t(info.transform0[3]);
    uint32_t flags = originalFlags;
    if (compressedBlockBytes(texture.format) != 0 || texture.format == Format::RGBA32Sfloat) { flags |= 1u; }
    if (normal && texture.format == Format::BC5Unorm) { flags |= 2u; }
    if (texture.format == Format::RGBA32Sfloat &&
        texture.exrResolvedPrimaries.has_value() &&
        (originalFlags & 4u) == 0u &&
        (originalFlags & 1u) == 0u) {
        flags = (flags & ~(3u << 3u)) | (static_cast<uint32_t>(*texture.exrResolvedPrimaries) << 3u);
    }
    info.transform0[3] = float(flags);
}

void stampTextureFormats(std::vector<ScenePathTraceGPUMaterial>& materials,
    const std::vector<ScenePathTraceMaterialTexture>& textures)
{
    for (auto& material : materials) {
        for (auto* info : {&material.baseColorTexture,&material.metallicRoughnessTexture,&material.normalTexture,
             &material.occlusionTexture,&material.emissiveTexture,&material.transmissionTexture,
             &material.thicknessTexture,&material.diffuseTransmissionTexture,&material.diffuseTransmissionColorTexture,&material.specularTexture,&material.specularColorTexture}) {
            const auto index = info->textureIndex;
            if (index >= textures.size()) { continue; }
            stampTextureFormat(*info, textures[index], info == &material.normalTexture);
        }
    }
}

std::vector<uint32_t> buildTextureFormatFlags(const std::vector<ScenePathTraceMaterialTexture>& textures)
{
    std::vector<uint32_t> flags(textures.size(), 0u);
    for (size_t i = 0; i < textures.size(); ++i) {
        uint32_t value = 0u;
        if (compressedBlockBytes(textures[i].format) != 0 || textures[i].format == Format::RGBA32Sfloat) { value |= 1u; }
        if (textures[i].format == Format::BC5Unorm) { value |= 2u; }
        flags[i] = value;
    }
    return flags;
}

uint32_t materialTextureIndex(
    int32_t textureIndex,
    const std::vector<uint32_t>& textureIndexMap)
{
    if (textureIndex < 0 || static_cast<size_t>(textureIndex) >= textureIndexMap.size()) {
        return kInvalidMaterialTextureIndex;
    }
    return textureIndexMap[static_cast<size_t>(textureIndex)];
}

ScenePathTraceGPUMaterial::TextureInfo makeGpuTextureInfo(
    const scene::RenderTextureInfo& textureInfo,
    const std::vector<uint32_t>& textureIndexMap,
    std::string& log,
    std::string_view textureLabel)
{
    ScenePathTraceGPUMaterial::TextureInfo gpuTextureInfo;
    gpuTextureInfo.textureIndex = materialTextureIndex(textureInfo.textureIndex, textureIndexMap);
    if (textureInfo.texCoord > 0) {
        if (gpuTextureInfo.textureIndex != kInvalidMaterialTextureIndex) {
            appendScenePathTraceWarning(
                log,
                std::string(textureLabel) + " requests TEXCOORD_" +
                    std::to_string(textureInfo.texCoord) +
                    "; ScenePathTracePass currently samples TEXCOORD_0");
        }
        gpuTextureInfo.texCoord = 0;
    }
    gpuTextureInfo.transform0[3] = float(textureColorFlags(textureInfo.colorMetadata));
    gpuTextureInfo.transform0[0] = textureInfo.uvTransform[0];
    gpuTextureInfo.transform0[1] = textureInfo.uvTransform[1];
    gpuTextureInfo.transform0[2] = textureInfo.uvTransform[2];
    gpuTextureInfo.transform1[0] = textureInfo.uvTransform[3];
    gpuTextureInfo.transform1[1] = textureInfo.uvTransform[4];
    gpuTextureInfo.transform1[2] = textureInfo.uvTransform[5];
    return gpuTextureInfo;
}

float alphaModeCode(const std::string& alphaMode)
{
    if (alphaMode == "MASK") {
        return 1.0f;
    }
    if (alphaMode == "BLEND") {
        return 2.0f;
    }
    return 0.0f;
}

ScenePathTraceGPUMaterial makeMaterial(
    const scene::RenderMaterial& authoredMaterial,
    const std::vector<uint32_t>& textureIndexMap,
    std::string& log)
{
    const auto material = resolveWorkingMaterial(authoredMaterial);
    ScenePathTraceGPUMaterial gpuMaterial;
    gpuMaterial.baseColor[0] = material.baseColorFactor.x;
    gpuMaterial.baseColor[1] = material.baseColorFactor.y;
    gpuMaterial.baseColor[2] = material.baseColorFactor.z;
    gpuMaterial.baseColor[3] = material.baseColorFactor.w;
    gpuMaterial.emissive[0] = material.emissiveFactor.x;
    gpuMaterial.emissive[1] = material.emissiveFactor.y;
    gpuMaterial.emissive[2] = material.emissiveFactor.z;
    gpuMaterial.emissive[3] = material.unlit ? 1.0f : 0.0f;
    gpuMaterial.specular[0] = material.specularColorFactor.x;
    gpuMaterial.specular[1] = material.specularColorFactor.y;
    gpuMaterial.specular[2] = material.specularColorFactor.z;
    gpuMaterial.specular[3] = material.specularFactor;
    gpuMaterial.params[0] = material.metallicFactor;
    gpuMaterial.params[1] = material.roughnessFactor;
    gpuMaterial.params[2] = material.alphaCutoff;
    gpuMaterial.params[3] = material.doubleSided ? 1.0f : 0.0f;
    gpuMaterial.textureParams[0] = material.normalTextureScale;
    gpuMaterial.textureParams[1] = material.occlusionTextureStrength;
    gpuMaterial.textureParams[2] = float(material.rtxcrHair
        ? (material.rtxcrHairFarField ? MaterialProgramId::RTXCRFarField : MaterialProgramId::RTXCRChiang)
        : MaterialProgramId::OpenPBRComposite);
    gpuMaterial.textureParams[3] = alphaModeCode(material.alphaMode);
    if (material.alphaMode == "BLEND") {
        std::string message =
            "alphaMode BLEND requires the OpenPBR continuation path; legacy shading modes do not composite partial alpha";
        if (!material.name.empty()) {
            message += " for material '";
            message += material.name;
            message += "'";
        }
        appendScenePathTraceWarning(log, message);
    }
    gpuMaterial.glassParams[0] = material.transmissionFactor;
    gpuMaterial.glassParams[1] = material.ior;
    gpuMaterial.glassParams[2] = material.thicknessFactor;
    gpuMaterial.glassParams[3] = material.attenuationDistance;
    gpuMaterial.attenuationColor[0] = material.attenuationColor.x;
    gpuMaterial.attenuationColor[1] = material.attenuationColor.y;
    gpuMaterial.attenuationColor[2] = material.attenuationColor.z;
    // Custom MASK values share one immutable Surface/Coverage input generation.
    gpuMaterial.attenuationColor[3] = material.alphaMode == "MASK" && !material.valueProgram.empty() ? 1.0f : 0.0f;
    gpuMaterial.diffuseTransmission[0] = material.diffuseTransmissionColor.x;
    gpuMaterial.diffuseTransmission[1] = material.diffuseTransmissionColor.y;
    gpuMaterial.diffuseTransmission[2] = material.diffuseTransmissionColor.z;
    gpuMaterial.diffuseTransmission[3] = material.diffuseTransmissionFactor;
    gpuMaterial.rtxcrHairBaseColor[0] = material.rtxcrHairBaseColor.x;
    gpuMaterial.rtxcrHairBaseColor[1] = material.rtxcrHairBaseColor.y;
    gpuMaterial.rtxcrHairBaseColor[2] = material.rtxcrHairBaseColor.z;
    gpuMaterial.rtxcrHairBaseColor[3] = material.rtxcrHair
        ? (material.rtxcrHairFarField ? 2.0f : 1.0f) : 0.0f;
    gpuMaterial.rtxcrHairParams0[0] = material.rtxcrHairLongitudinalRoughness;
    gpuMaterial.rtxcrHairParams0[1] = material.rtxcrHairAzimuthalRoughness;
    gpuMaterial.rtxcrHairParams0[2] = material.rtxcrHairIor;
    gpuMaterial.rtxcrHairParams0[3] = material.rtxcrHairCuticleAngleDegrees;
    gpuMaterial.rtxcrHairParams1[0] = material.rtxcrHairMelanin;
    gpuMaterial.rtxcrHairParams1[1] = material.rtxcrHairMelaninRedness;
    gpuMaterial.rtxcrHairParams1[2] = material.rtxcrHairDiffuseReflectionWeight;
    gpuMaterial.rtxcrHairParams1[3] = material.rtxcrHair
        ? (material.rtxcrHairAbsorptionModel == scene::RenderMaterial::HairAbsorptionModel::PhysicsMelanin ? 2.0f : 0.0f)
        : material.thinFabricGrazing;
    gpuMaterial.rtxcrHairDiffuseTint[0] = material.rtxcrHairDiffuseReflectionTint.x;
    gpuMaterial.rtxcrHairDiffuseTint[1] = material.rtxcrHairDiffuseReflectionTint.y;
    gpuMaterial.rtxcrHairDiffuseTint[2] = material.rtxcrHairDiffuseReflectionTint.z;
    gpuMaterial.rtxcrHairDiffuseTint[3] = material.rtxcrHair
        ? (material.rtxcrHairAbsorptionModel == scene::RenderMaterial::HairAbsorptionModel::Color ? 1.0f : 0.0f)
        : material.thinFabricDenier;
    const auto makeTextureInfo = [&](const scene::RenderTextureInfo& info,
                                     std::string_view label) {
        return makeGpuTextureInfo(
            info,
            textureIndexMap,
            log,
            label);
    };
    gpuMaterial.baseColorTexture = makeTextureInfo(material.baseColorTexture, "baseColorTexture");
    gpuMaterial.metallicRoughnessTexture = makeGpuTextureInfo(
        material.metallicRoughnessTexture,
        textureIndexMap,
        log,
        "metallicRoughnessTexture");
    gpuMaterial.normalTexture = makeTextureInfo(material.normalTexture, "normalTexture");
    gpuMaterial.occlusionTexture = makeTextureInfo(material.occlusionTexture, "occlusionTexture");
    gpuMaterial.emissiveTexture = makeTextureInfo(material.emissiveTexture, "emissiveTexture");
    gpuMaterial.transmissionTexture = makeTextureInfo(material.transmissionTexture, "transmissionTexture");
    gpuMaterial.thicknessTexture = makeTextureInfo(material.thicknessTexture, "thicknessTexture");
    gpuMaterial.diffuseTransmissionTexture = makeTextureInfo(
        material.diffuseTransmissionTexture,
        "diffuseTransmissionTexture");
    gpuMaterial.diffuseTransmissionColorTexture = makeTextureInfo(
        material.diffuseTransmissionColorTexture,
        "diffuseTransmissionColorTexture");
    gpuMaterial.specularTexture = makeTextureInfo(material.specularTexture, "specularTexture");
    gpuMaterial.specularColorTexture = makeTextureInfo(material.specularColorTexture, "specularColorTexture");
    gpuMaterial.terrainLayerBinding[2] = material.toonSurfaceMask & 0xffu;
    return gpuMaterial;
}

std::vector<ScenePathTraceGPUMaterial> buildGpuMaterials(
    const scene::Scene& loadedScene,
    const std::vector<uint32_t>& textureIndexMap,
    std::string& log)
{
    std::vector<ScenePathTraceGPUMaterial> materials;
    materials.reserve(std::max<size_t>(loadedScene.materials().size(), 1));
    if (loadedScene.materials().empty()) {
        materials.push_back(ScenePathTraceGPUMaterial{});
    } else {
        for (const scene::RenderMaterial& material : loadedScene.materials()) {
            materials.push_back(makeMaterial(
                material,
                textureIndexMap,
                log));
        }
    }

    return materials;
}

Result<> buildGpuTerrainBindings(const scene::Scene& loadedScene, const std::vector<uint32_t>& textureIndexMap,
    const std::vector<ScenePathTraceMaterialTexture>& textures, std::span<ScenePathTraceGPUMaterial> materials,
    std::vector<TerrainLayerMaterialData>& bindings, std::string& log)
{
    const auto makeTexture = [&](const scene::RenderTextureInfo& info, std::string_view label, bool normal = false) {
        auto texture = makeGpuTextureInfo(info, textureIndexMap, log, label);
        if (texture.textureIndex < textures.size()) { stampTextureFormat(texture, textures[texture.textureIndex], normal); }
        return texture;
    };
    for (size_t materialIndex = 0; materialIndex < loadedScene.materials().size(); ++materialIndex) {
        const auto& authored = loadedScene.materials()[materialIndex].terrainLayers;
        if (!authored) { continue; }
        const size_t offset = materials.size_bytes() + bindings.size() * sizeof(TerrainLayerMaterialData);
        if (offset > UINT32_MAX - sizeof(TerrainLayerMaterialData)) {
            appendLogBlock(log, "Terrain layer bindings exceed scene material buffer address space");
            return makeError(Error::InvalidArgument);
        }
        auto& binding = bindings.emplace_back();
        for (size_t i = 0; i < authored->weightMaps.size(); ++i) {
            binding.weightMaps[i] = makeTexture(authored->weightMaps[i], "terrain weights");
        }
        if (authored->weightMaps.size() == 2) {
            const uint32_t first = binding.weightMaps[0].textureIndex;
            const uint32_t second = binding.weightMaps[1].textureIndex;
            if (first == 0 || first >= textures.size() || second == 0 || second >= textures.size()) {
                appendLogBlock(log, "Both terrain weight maps must be available as scene textures");
                return makeError(Error::InvalidArgument);
            }
            const auto& a = textures[first];
            const auto& b = textures[second];
            if (a.sourceWidth != b.sourceWidth || a.sourceHeight != b.sourceHeight || a.sourceMipCount != b.sourceMipCount) {
                appendLogBlock(log, "Terrain weight maps require matching dimensions and source mip counts");
                return makeError(Error::InvalidArgument);
            }
        }
        binding.settings[0] = static_cast<uint32_t>(authored->layers.size());
        binding.settings[1] = authored->defaultLayerIndex;
        binding.settings[2] = static_cast<uint32_t>(authored->weightMaps.size());
        for (size_t i = 0; i < authored->layers.size(); ++i) {
            const auto& layer = authored->layers[i];
            binding.weightSlots[i] = 4 * layer.weightMap + layer.channel;
            auto& destination = binding.layers[i];
            destination = {
                .baseColor = makeTexture(layer.baseColor, "terrain base color"),
                .normal = makeTexture(layer.normal, "terrain normal", true),
            };
            if (layer.roughnessInNormalAlpha) {
                binding.settings[3] |= 1u << (kTerrainPackedRoughnessShift + i);
                // Stochastic samplers still address the two channels with separate random offsets.
                destination.roughness = destination.normal;
            } else {
                destination.roughness = makeTexture(layer.roughness, "terrain roughness");
            }
            if (const auto& projection = layer.triplanar) {
                binding.settings[3] |= 1u << i;
                destination.triplanar[0] = 1.0f / projection->worldTileSize[0];
                destination.triplanar[1] = 1.0f / projection->worldTileSize[1];
                destination.triplanar[2] = projection->normalStrength;
                destination.triplanar[3] = projection->baseColorTextureMix;
                const auto rgb = color::fromLinearRec709(projection->baseColorMeanLinear);
                std::ranges::copy(rgb, destination.triplanarBaseColor);
            }
        }
        materials[materialIndex].terrainLayerBinding[0] = static_cast<uint32_t>(offset);
    }
    if (!bindings.empty()) { materials[0].terrainLayerBinding[1] = static_cast<uint32_t>(materials.size()); }
    return {};
}

std::span<const std::byte> materialUploadBytes(const MaterialGeneration& generation,
    std::span<const TerrainLayerMaterialData> terrainBindings, std::vector<std::byte>& combined)
{
    const auto materialBytes = std::as_bytes(generation.parameters());
    if (terrainBindings.empty()) { return materialBytes; }
    const auto terrainBytes = std::as_bytes(terrainBindings);
    combined.resize(materialBytes.size() + terrainBytes.size());
    std::memcpy(combined.data(), materialBytes.data(), materialBytes.size());
    std::memcpy(combined.data() + materialBytes.size(), terrainBytes.data(), terrainBytes.size());
    return combined;
}

std::vector<bool> referencedMaterialTextures(const scene::Scene& loadedScene)
{
    std::vector<bool> referenced(loadedScene.textures().size(), loadedScene.hasStreamGeometry());
    const auto markIndex = [&referenced](int32_t index) {
        if (index >= 0 && static_cast<size_t>(index) < referenced.size()) { referenced[index] = true; }
    };
    const auto mark = [&](const scene::RenderTextureInfo& texture) { markIndex(texture.textureIndex); };
    for (const scene::RenderMaterial& material : loadedScene.materials()) {
        mark(material.baseColorTexture);
        mark(material.metallicRoughnessTexture);
        mark(material.normalTexture);
        mark(material.occlusionTexture);
        mark(material.emissiveTexture);
        mark(material.transmissionTexture);
        mark(material.thicknessTexture);
        mark(material.diffuseTransmissionTexture);
        mark(material.diffuseTransmissionColorTexture);
        mark(material.specularTexture);
        mark(material.specularColorTexture);
        mark(material.displacementTexture);
        for (const auto& customTexture : material.customTextures) { mark(customTexture); }
        if (const auto& bindings = material.terrainLayers) {
            for (const auto& map : bindings->weightMaps) { mark(map); }
            for (const auto& layer : bindings->layers) {
                mark(layer.baseColor);
                mark(layer.normal);
                mark(layer.roughness);
            }
        }
    }
    for (const auto& decal : loadedScene.decals()) {
        markIndex(decal.baseColorTexture);
        markIndex(decal.roughnessTexture);
    }
    return referenced;
}

constexpr size_t kStandardMaterialLayoutEntries = 21 + scene::kMaterialCustomTextureSlots;
using MaterialResourceLayout = std::array<int32_t, kStandardMaterialLayoutEntries + kMaxTerrainWeightMaps + 3 * kMaxTerrainMaterialLayers>;

std::vector<MaterialResourceLayout> materialResourceLayout(const scene::Scene& loadedScene)
{
    std::vector<MaterialResourceLayout> layout;
    layout.reserve(loadedScene.materials().size());
    for (const scene::RenderMaterial& material : loadedScene.materials()) {
        // Resource binding changes require a fresh texture/material snapshot.
        // Factor-only changes update the material generation in place.
        layout.push_back({
            material.baseColorTexture.textureIndex,
            material.metallicRoughnessTexture.textureIndex,
            material.normalTexture.textureIndex,
            material.occlusionTexture.textureIndex,
            material.emissiveTexture.textureIndex,
            material.transmissionTexture.textureIndex,
            material.thicknessTexture.textureIndex,
            material.diffuseTransmissionTexture.textureIndex,
            material.diffuseTransmissionColorTexture.textureIndex,
            material.specularTexture.textureIndex,
            material.specularColorTexture.textureIndex,
            material.alphaMode == "MASK" ? 1 : material.alphaMode == "BLEND" ? 2 : 0,
            material.baseColorTexture.texCoord,
            std::bit_cast<int32_t>(material.baseColorTexture.uvTransform[0]),
            std::bit_cast<int32_t>(material.baseColorTexture.uvTransform[1]),
            std::bit_cast<int32_t>(material.baseColorTexture.uvTransform[2]),
            std::bit_cast<int32_t>(material.baseColorTexture.uvTransform[3]),
            std::bit_cast<int32_t>(material.baseColorTexture.uvTransform[4]),
            std::bit_cast<int32_t>(material.baseColorTexture.uvTransform[5]),
            material.alphaMode == "MASK" && !material.valueProgram.empty() ? 1 : 0,
            material.displacementTexture.textureIndex,
            material.customTextures[0].textureIndex,
            material.customTextures[1].textureIndex,
            material.customTextures[2].textureIndex,
            material.customTextures[3].textureIndex,
            material.customTextures[4].textureIndex,
            material.customTextures[5].textureIndex,
            material.customTextures[6].textureIndex,
            material.customTextures[7].textureIndex,
        });
        auto& slots = layout.back();
        auto textureEntry = slots.begin() + kStandardMaterialLayoutEntries;
        std::fill(textureEntry, slots.end(), scene::kInvalidSceneIndex);
        if (const auto& bindings = material.terrainLayers) {
            for (const auto& map : bindings->weightMaps) { *textureEntry++ = map.textureIndex; }
            textureEntry = slots.begin() + kStandardMaterialLayoutEntries + kMaxTerrainWeightMaps;
            for (const auto& layer : bindings->layers) {
                *textureEntry++ = layer.baseColor.textureIndex;
                *textureEntry++ = layer.normal.textureIndex;
                *textureEntry++ = layer.roughness.textureIndex;
            }
        }
    }
    return layout;
}

} // namespace

struct ScenePathTraceResources::Impl {
    enum class AsyncPrepareStage : uint8_t {
        Idle,
        MaterialTextures,
        GPUPayload,
        Buffers,
        SubmitPartialUploads,
        SubmitUploads,
        WaitForGPU,
        Ready,
        Failed,
    };

    static constexpr uint32_t kMaxUploadBatchesInFlight = 3;

    struct UploadBatch {
        SceneUploadStagingArena staging;
        Queue* uploadQueue = nullptr;
        Queue* acquireQueue = nullptr;
        std::unique_ptr<CommandPool> uploadPool;
        std::unique_ptr<CommandBuffer> uploadCommands;
        std::unique_ptr<CommandPool> acquirePool;
        std::unique_ptr<CommandBuffer> acquireCommands;
        std::unique_ptr<Semaphore> timeline;
        uint64_t timelineCounter = 0;
        uint64_t copySignalValue = 0;
        uint64_t acquireSignalValue = 0;
        uint64_t completionValue = 0;
        SceneResourceLogClock::time_point copySubmitted{}, acquireSubmitted{};
        bool copyObserved = false, acquireObserved = false;
        uint64_t observedCompletionValue = 0;

        bool complete() const
        {
            return completionValue == 0 || (timeline != nullptr && timeline->currentValue() >= completionValue);
        }
    };

    // Physical images are versioned independently of the stable material IDs.
    // Every submitting frame retains its immutable generation, including views.
    struct TextureImageOwner {
        std::shared_ptr<Texture> texture;
        std::shared_ptr<TextureView> view; // Destroy the view before its image.
    };
    using TextureGeneration = std::vector<TextureImageOwner>;
    std::shared_ptr<TextureGeneration> textureGeneration;
    std::shared_ptr<const ComputeSampledImageSnapshot> materialTextureSnapshot;
    uint64_t materialTexturePublicationRevision = 0;
    GPUCompletionPoint texturePublication;
    struct TextureFeedbackBuffers {
        std::vector<TextureSamplingMetadata> metadata;
        std::shared_ptr<Buffer> seed;
        std::shared_ptr<Buffer> samplingMetadata;
        std::shared_ptr<Buffer> demandMip;
        std::shared_ptr<Buffer> demandHits;
        std::shared_ptr<Buffer> readback;
        uint32_t textureCount = 0;
        bool hasWaveHistogram = false;

        uint64_t demandHitsWordCount() const
        {
            return std::max<uint64_t>(textureCount, 1u) +
                (hasWaveHistogram ? TextureFeedbackWaveHistogramStats::kWordCount : 0u);
        }

        TextureFeedbackResources resources() const
        {
            return {samplingMetadata.get(), demandMip.get(), demandHits.get(), textureCount};
        }
    };
    struct TextureFeedback {
        TextureFeedbackBuffers buffers;
        GPUCompletionPoint completion;
        std::shared_ptr<SubmissionTransaction> readbackSubmission;
        uint64_t frame = 0;
        bool captureDemand = true;
    };
    struct RetiredTexture { std::weak_ptr<Texture> texture; uint64_t bytes = 0; };
    struct TextureRequest { uint32_t image = 0, slot = 0, mip = 0; uint64_t bytes = 0; };
    struct StagedMigrationTexture {
        std::shared_ptr<Buffer> uploadBuffer;
        uint64_t uploadBufferOffset = 0;
        uint64_t uploadAllocationSize = 0;
        std::vector<ScenePathTraceTextureMipUpload> mipUploads;
    };
    struct TextureMigrationUploadResources {
        static constexpr uint64_t kMaxStagingPageBytes = 8ull * 1024 * 1024;
        static constexpr uint64_t kMaxRetainedStagingBytes = 24ull * 1024 * 1024;
        static constexpr uint64_t kIdleStagingReleaseFrames = 240;

        SceneUploadStagingArena staging;
        std::unique_ptr<CommandPool> pool;
        std::unique_ptr<CommandBuffer> commands;
        RenderFrameContext frame;
        QueueSubmissionTracker tracker;
        std::unique_ptr<TimestampQueryPool> timestamps;
        uint64_t idleFrames = 0;

        TextureMigrationUploadResources()
        {
            staging.setPageByteSize(kMaxStagingPageBytes);
            // Keep runtime texture migration staging in host memory rather than
            // device-local BAR so persistent/reused upload pages never consume
            // VRAM or trigger WDDM device-local residency stalls.
            staging.setMemoryLocation(MemoryLocation::HostCached);
        }

        void reset()
        {
            (void)frame.wait();
            commands.reset();
            (void)frame.reset();
            timestamps.reset();
            (void)tracker.reset();
            pool.reset();
            staging.clear();
            idleFrames = 0;
        }
    };
    struct TextureMigration {
        std::vector<TextureRequest> requests;
        std::vector<StagedMigrationTexture> staged;
        std::vector<ScenePathTraceMaterialTexture> textures;
        bool submitted = false;
        uint64_t requestedFrame = 0, submittedFrame = 0;
        SceneResourceLogClock::time_point submittedAt;
    };
    TextureMigrationUploadResources migrationUpload;
    std::unique_ptr<Ktx2MigrationDecoder> migrationDecoder;
    std::unique_ptr<TextureMigration> textureMigration;
    std::vector<std::vector<uint64_t>> ktxMipAllocationBytes;
    std::vector<TextureFeedback> textureFeedback;
    std::vector<TextureFeedbackBuffers> freeTextureFeedback;
    std::vector<RetiredTexture> retiredTextures;
    TextureFeedbackBuffers emptyTextureFeedback;
    std::vector<bool> pinnedImages;
    std::vector<uint32_t> baseTextureMips, desiredTextureMips, textureHits;
    std::vector<uint64_t> textureLastSeen, textureLastChanged;
    std::vector<TextureMipTransition> textureMipTransitions;
    SceneResourceLogClock::time_point textureTransitionLastTime{};
    double textureTransitionSeconds = 0.0;
    bool textureTransitionsFrozen = false;
    uint64_t streamingFrame = 0, lastFeedbackFrame = 0, nextTextureRetry = 0;

    void refreshTextureGeneration()
    {
        emptyTextureFeedback = {};
        static std::atomic<uint64_t> nextPublicationRevision{1};
        materialTexturePublicationRevision = nextPublicationRevision.fetch_add(1, std::memory_order_relaxed);
        auto generation = std::make_shared<TextureGeneration>();
        generation->reserve(materialTextures.size());
        for (size_t slot = 0; slot < materialTextures.size(); ++slot) {
            // Both initial uploads and completed mip migrations install a new
            // image with a zero revision. Untouched slots retain their revision.
            if (materialTextures[slot].publicationRevision == 0) {
                materialTextures[slot].publicationRevision = materialTexturePublicationRevision;
            }
            generation->push_back({materialTextures[slot].texture,materialTextures[slot].view});
            materialTextureViews[slot] = materialTextures[slot].view.get();
        }
        auto snapshot = std::make_shared<ComputeSampledImageSnapshot>();
        snapshot->owner = generation;
        snapshot->views.reserve(generation->size());
        snapshot->slotPublicationRevisions.reserve(generation->size());
        for (const auto& image : materialTextures) {
            snapshot->views.push_back(image.view);
            snapshot->slotPublicationRevisions.push_back(image.publicationRevision);
        }
        textureGeneration = std::move(generation);
        materialTextureSnapshot = std::move(snapshot);
    }

    void initializeTextureStreaming()
    {
        baseTextureMips = desiredTextureMips = ktxFirstMips;
        textureHits.assign(ktxImages.size(), 0);
        textureLastSeen.assign(ktxImages.size(), 0);
        textureLastChanged.assign(ktxImages.size(), 0);
        ktxMipAllocationBytes.assign(ktxImages.size(), {});
        const uint64_t migrationPageBytes = std::clamp(
            textureStats.budgetBytes / 16,
            kMinUploadBatchByteLimit,
            TextureMigrationUploadResources::kMaxStagingPageBytes);
        migrationUpload.staging.setPageByteSize(migrationPageBytes);
        textureMipTransitions.resize(ktxFirstMips.size());
        for (size_t image = 0; image < ktxFirstMips.size(); ++image) {
            textureMipTransitions[image].reset(ktxFirstMips[image]);
        }
        textureTransitionLastTime = {};
        textureTransitionSeconds = 0.0;
        textureTransitionsFrozen = false;
        textureStats.streamingEnabled = true;
        textureStats.peakLiveAllocationBytes = textureStats.residentAllocationBytes;
        waveHistogramStats = {};
        waveHistogramStats.enabled = diagnosticWaveHistogram;
        refreshTextureGeneration();
    }

    void abortTextureMigration()
    {
        if (migrationDecoder) { migrationDecoder->cancelBatch(); }
        if (textureMigration && textureMigration->submitted) { (void)migrationUpload.frame.wait(); }
        textureMigration.reset();
        migrationUpload.reset();
        textureStats.pendingImages = 0;
        textureStats.pendingAllocationBytes = 0;
    }

    void resetTextureStreaming()
    {
        // Stop/join persistent decode workers before releasing any staging buffers.
        migrationDecoder.reset();
        if (textureMigration && textureMigration->submitted) { (void)migrationUpload.frame.wait(); }
        textureMigration.reset();
        migrationUpload.reset();
        ktxMipAllocationBytes.clear();
        textureFeedback.clear(); freeTextureFeedback.clear();
        retiredTextures.clear();
        emptyTextureFeedback = {};
        textureGeneration.reset();
        materialTextureSnapshot.reset();
        materialTexturePublicationRevision = 0;
        texturePublication = {};
        baseTextureMips.clear(); desiredTextureMips.clear(); textureHits.clear();
        textureLastSeen.clear(); textureLastChanged.clear(); pinnedImages.clear();
        textureMipTransitions.clear();
        textureTransitionLastTime = {};
        textureTransitionSeconds = 0.0;
        textureTransitionsFrozen = false;
        waveHistogramStats = {};
        streamingFrame = lastFeedbackFrame = nextTextureRetry = 0;
    }

    uint64_t cachedKtxMipAllocationBytes(uint32_t image, uint32_t mip)
    {
        if (image >= ktxImages.size() || !ktxImages[image] || mip >= ktxImages[image]->levels.size()) {
            return 0;
        }
        if (ktxMipAllocationBytes.size() != ktxImages.size()) {
            ktxMipAllocationBytes.assign(ktxImages.size(), {});
        }
        auto& perMip = ktxMipAllocationBytes[image];
        if (perMip.empty()) {
            perMip.assign(ktxImages[image]->levels.size(), 0);
        }
        if (perMip[mip] == 0) {
            uint64_t bytes = 0;
            if (device->textureAllocationSize(ktxImages[image]->textureDesc(mip))
                    .transform([&](auto rhiValue) { bytes = std::move(rhiValue); })) {
                perMip[mip] = bytes;
            }
        }
        return perMip[mip];
    }

    void consumeTextureFeedback(bool consumeDemand = true)
    {
        for (auto it = textureFeedback.begin(); it != textureFeedback.end();) {
            if (it->completion.isCancelled()) { it = textureFeedback.erase(it); continue; }
            if (!it->completion.isComplete()) { ++it; continue; }
            const bool readbackAccepted = it->readbackSubmission &&
                it->readbackSubmission->resolved() && !it->readbackSubmission->cancelled();
            if (it->captureDemand && readbackAccepted && !consumeDemand) { ++it; continue; }
            if (it->captureDemand && readbackAccepted && it->completion.isSubmitted() &&
                it->frame >= lastFeedbackFrame) {
                it->buffers.readback->invalidate();
                auto* words = static_cast<const uint32_t*>(it->buffers.readback->map());
                if (words) {
                    for (uint32_t image = 0; image < ktxImages.size(); ++image) {
                        const uint32_t slot = asyncImageTextureIndexMap[image];
                        if (!ktxImages[image] || slot >= it->buffers.textureCount || pinnedImages[image]) { continue; }
                        const uint32_t mip = words[slot], hits = words[it->buffers.textureCount + slot];
                        if (mip != UINT32_MAX && hits) {
                            const uint32_t finest = ktxImages[image]->firstMipForDimension(textureRefineDimension);
                            desiredTextureMips[image] = std::clamp(mip, std::min(finest, baseTextureMips[image]), baseTextureMips[image]);
                            textureLastSeen[image] = it->frame;
                            textureHits[image] = hits;
                            textureStats.feedbackTotalHits += hits;
                        }
                    }
                    if (it->buffers.hasWaveHistogram) {
                        const uint64_t count = std::max<uint64_t>(it->buffers.textureCount, 1u);
                        const uint64_t requiredBytes = (count + count + TextureFeedbackWaveHistogramStats::kWordCount) * sizeof(uint32_t);
                        if (it->buffers.readback->desc().size >= requiredBytes) {
                            const uint32_t* hist = words + count + count;
                            waveHistogramStats.enabled = true;
                            ++waveHistogramStats.capturedFrames;
                            waveHistogramStats.waveCalls += hist[0];
                            waveHistogramStats.laneCalls += hist[1];
                            waveHistogramStats.waveIterations += hist[2];
                            waveHistogramStats.subgroupSize = std::max(waveHistogramStats.subgroupSize, hist[3]);
                            for (uint32_t b = 0; b < TextureFeedbackWaveHistogramStats::kBucketCount; ++b) {
                                waveHistogramStats.distinctKeyWaves[b] += hist[4u + b];
                                waveHistogramStats.activeLaneWaves[b] += hist[4u + TextureFeedbackWaveHistogramStats::kBucketCount + b];
                            }
                        }
                    }
                    it->buffers.readback->unmap();
                    ++textureStats.feedbackFrames;
                    lastFeedbackFrame = it->frame;
                }
            }
            freeTextureFeedback.push_back(std::move(it->buffers));
            it = textureFeedback.erase(it);
        }
        std::erase_if(retiredTextures, [](const auto& retired) { return retired.texture.expired(); });
        textureStats.retiredAllocationBytes = 0;
        for (const auto& retired : retiredTextures) { textureStats.retiredAllocationBytes += retired.bytes; }
    }

    Result<> pumpTextureMigration(CPUProfileRecorder* profiler)
    {
        CPUProfileScope phase(profiler, "Poll migration completion");
        if (!textureMigration) { return {}; }
        auto& migration = *textureMigration;
        if (migration.submitted) {
            if (!migrationUpload.frame.completion().isComplete()) { return {}; }
            phase.next("Resolve upload timestamps");
            TextureUploadProfile upload;
            upload.sequence = textureStats.lastUpload.sequence + 1;
            upload.requestFrame = migration.requestedFrame;
            upload.submitFrame = migration.submittedFrame;
            upload.completionFrame = streamingFrame;
            upload.images = uint32_t(migration.textures.size());
            for (const auto& image : migration.textures) { upload.bytes += image.byteSize; }
            upload.completionObservedMilliseconds = sceneResourceElapsedMilliseconds(migration.submittedAt);
            if (migrationUpload.timestamps) {
                TimestampQueryResult values[2];
                const auto queryResult = migrationUpload.timestamps->readResults(0, {values, 2});
                if (queryResult && values[0].available && values[1].available) {
                    upload.gpuTimingAvailable = true;
                    upload.gpuMilliseconds = migrationUpload.timestamps->durationMilliseconds(values[0].value, values[1].value);
                }
            }
            textureStats.lastUpload = upload;
            phase.next("Publish texture generation");
            texturePublication = migrationUpload.frame.completion();
            for (size_t i = 0; i < migration.requests.size(); ++i) {
                const auto& request = migration.requests[i];
                auto& old = materialTextures[request.slot];
                retiredTextures.push_back({old.texture, old.texture->allocationSize()});
                textureStats.residentAllocationBytes -= old.texture->allocationSize();
                textureStats.residentPayloadBytes -= old.byteSize;
                textureStats.residentAllocationBytes += migration.textures[i].texture->allocationSize();
                textureStats.residentPayloadBytes += migration.textures[i].byteSize;
                if (request.mip < ktxFirstMips[request.image]) { ++textureStats.upgrades; }
                else { ++textureStats.downgrades; }
                textureMipTransitions[request.image].publish(request.mip, textureTransitionSeconds);
                old = std::move(migration.textures[i]);
                old.uploadBuffer.reset(); old.uploadAllocationSize = 0;
                ktxFirstMips[request.image] = request.mip;
                textureLastChanged[request.image] = streamingFrame;
            }
            textureStats.maxRequestLatencyFrames = std::max(textureStats.maxRequestLatencyFrames,
                streamingFrame - migration.requestedFrame);
            refreshTextureGeneration();
            textureMigration.reset();
            (void)migrationUpload.frame.reset();
            migrationUpload.staging.resetCursors(TextureMigrationUploadResources::kMaxRetainedStagingBytes);
            migrationUpload.idleFrames = 0;
            textureStats.pendingImages = 0; textureStats.pendingAllocationBytes = 0;
            return {};
        }
        phase.next("Prepare images and staging");
        const auto prepareStarted = SceneResourceLogClock::now();
        Result<> result;
        bool budgetChecked = false;
        bool budgetEnabled = false;
        uint64_t remainingAvailableBytes = 0;
        // Consume ready jobs only; workers already copied decoded payloads into
        // persistent Host staging, so main-thread prep only creates Device images.
        while (migration.textures.size() != migration.requests.size()) {
            const auto* decoded = migrationDecoder ? migrationDecoder->front() : nullptr;
            if (!decoded) { return {}; }
            if (!decoded->error.empty()) { return makeError(Error::Failure); }
            const size_t textureIndex = migration.textures.size();
            const auto& request = migration.requests[textureIndex];
            if (!budgetChecked) {
                const auto budget = device->memoryBudget();
                budgetEnabled = budget.policy.enabled;
                remainingAvailableBytes = budget.availableBytes;
                budgetChecked = true;
            }
            if (budgetEnabled && request.bytes > remainingAvailableBytes) { return makeError(Error::OutOfMemory); }
            const auto& info = *ktxImages[request.image];
            const auto desc = info.textureDesc(request.mip);
            auto& staged = migration.staged[textureIndex];
            ScenePathTraceMaterialTexture texture;
            texture.width = desc.width;
            texture.height = desc.height;
            texture.mipCount = desc.mipCount;
            texture.sourceWidth = info.width;
            texture.sourceHeight = info.height;
            texture.sourceMipCount = uint32_t(info.levels.size());
            texture.residentFirstMip = request.mip;
            texture.format = desc.format;
            texture.byteSize = info.tailBytes(request.mip);
            texture.mipUploads = std::move(staged.mipUploads);
            texture.uploadBuffer = std::move(staged.uploadBuffer);
            texture.uploadBufferOffset = staged.uploadBufferOffset;
            texture.uploadAllocationSize = staged.uploadAllocationSize;
            result = createSharedTexture(*device, desc, texture.texture);
            if (!result) { return result; }
            result = createSharedTextureView(*device, *texture.texture,
                {.format = desc.format, .range = {.mipCount = desc.mipCount}, .swizzle = info.swizzle}, texture.view);
            if (!result) { return result; }
            // Validate the actual requirement as well as the pre-allocation estimate.
            const uint64_t allocatedBytes = texture.texture->allocationSize();
            if (allocatedBytes > request.bytes) { return makeError(Error::OutOfMemory); }
            texture.uploadBuffer->flush({texture.uploadBufferOffset, texture.uploadAllocationSize});
            if (budgetEnabled) {
                remainingAvailableBytes -= std::min(remainingAvailableBytes, allocatedBytes);
            }
            migration.textures.push_back(std::move(texture));
            migrationDecoder->pop();
            if (migration.textures.size() != migration.requests.size() &&
                sceneResourceElapsedMilliseconds(prepareStarted) >= 1.0) { return {}; }
        }
        phase.next("Release decode workers");
        if (migrationDecoder) { migrationDecoder->finishBatch(); }
        phase.next("Upload command setup");
        if (!migrationUpload.pool) {
            if (!(result = device->createCommandPool(*graphicsQueue).transform([&](auto rhiValue) { migrationUpload.pool = std::move(rhiValue); })) ||
                !(result = migrationUpload.pool->createCommandBuffer().transform([&](auto rhiValue) { migrationUpload.commands = std::move(rhiValue); })) ||
                !(result = migrationUpload.tracker.initialize(*device, *graphicsQueue))) { return result; }
            if (graphicsQueue->timestampValidBits() != 0) {
                (void)device->createTimestampQueryPool(*graphicsQueue, {.queryCount = 2}).transform([&](auto rhiValue) {
                    migrationUpload.timestamps = std::move(rhiValue);
                });
            }
        } else {
            if (!(result = migrationUpload.pool->reset())) { return result; }
        }
        if (!(result = migrationUpload.frame.begin(streamingFrame)) ||
            !(result = migrationUpload.commands->begin(migrationUpload.frame.submissionContext()))) { return result; }
        if (migrationUpload.timestamps) {
            if (!(result = migrationUpload.commands->resetTimestampQueries(*migrationUpload.timestamps, 0, 2)) ||
                !(result = migrationUpload.commands->writeTimestamp(*migrationUpload.timestamps, 0, PipelineStageBits::TopOfPipe))) { return result; }
        }
        phase.next("Record texture copies");
        std::vector<TextureBarrierDesc> toTransferBarriers;
        toTransferBarriers.reserve(migration.textures.size());
        for (const auto& image : migration.textures) {
            if (image.uploaded || image.texture == nullptr || image.mipUploads.empty()) {
                return makeError(Error::InvalidArgument);
            }
            toTransferBarriers.push_back(TextureBarrierDesc{
                .texture = image.texture.get(),
                .oldLayout = textureLayoutForResourceState(image.state),
                .newLayout = TextureLayout::TransferDestination,
                .before = resourceSyncScope(image.state, PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .range = {.baseMip = 0, .mipCount = image.mipCount, .baseLayer = 0, .layerCount = 1},
            });
        }
        if (!toTransferBarriers.empty()) {
            if (auto commandResult = migrationUpload.commands->synchronize({.textures = toTransferBarriers}); !commandResult) { return commandResult; }
        }
        for (auto& image : migration.textures) {
            image.state = ResourceState::TransferDestination;
            if (!(result = recordTextureCopies(*migrationUpload.commands, image))) { return result; }
        }
        std::vector<TextureBarrierDesc> toShaderReadBarriers;
        toShaderReadBarriers.reserve(migration.textures.size());
        for (const auto& image : migration.textures) {
            toShaderReadBarriers.push_back(TextureBarrierDesc{
                .texture = image.texture.get(),
                .oldLayout = TextureLayout::TransferDestination,
                .newLayout = TextureLayout::ShaderRead,
                .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
                .range = {.mipCount = image.mipCount, .layerCount = 1},
            });
        }
        if (!toShaderReadBarriers.empty()) {
            if (auto commandResult = migrationUpload.commands->synchronize({.textures = toShaderReadBarriers}); !commandResult) { return commandResult; }
            for (auto& image : migration.textures) { image.state = ResourceState::ShaderRead; }
        }
        if (migrationUpload.timestamps && !(result = migrationUpload.commands->writeTimestamp(
            *migrationUpload.timestamps, 1, PipelineStageBits::BottomOfPipe))) { return result; }
        if (!(result = migrationUpload.commands->end())) { return result; }
        phase.next("Submit texture upload");
        CommandBuffer* commands[] = {migrationUpload.commands.get()};
        if (!(result = migrationUpload.tracker.submit({.commandBuffers = {commands, 1}}, migrationUpload.frame))) { return result; }
        migration.submitted = true;
        migration.submittedFrame = streamingFrame;
        migration.submittedAt = SceneResourceLogClock::now();
        for (const auto& image : migration.textures) { textureStats.streamingUploadBytes += image.byteSize; }
        return {};
    }

    void scheduleTextureMigration(CPUProfileRecorder* profiler)
    {
        if (textureMigration || streamingFrame < nextTextureRetry) { return; }
        const auto releaseIdleStaging = [&]() {
            if (migrationUpload.staging.allocatedBytes() != 0 &&
                ++migrationUpload.idleFrames >= TextureMigrationUploadResources::kIdleStagingReleaseFrames) {
                migrationUpload.staging.clear();
                migrationUpload.idleFrames = 0;
            }
        };
        constexpr uint64_t maxBatchBytes = 8ull * 1024 * 1024;
        // Allow a single 2K/4K BC7/BC5 mip tail (up to ~21.3 MiB) to refine when requested.
        constexpr uint64_t maxSingleImageBytes = 24ull * 1024 * 1024;
        // Keep real headroom for replacement tails; old + new coexist until retire.
        const uint64_t reserve = std::min<uint64_t>(16ull * 1024 * 1024, textureStats.budgetBytes / 8);
        const uint64_t steadyBudget = textureStats.budgetBytes - reserve;
        CPUProfileScope phase(profiler, "Candidates and allocation queries");
        const auto budget = device->memoryBudget();
        // Retired generations free themselves when their submitting frames finish;
        // temporary overlap must not evict another otherwise affordable image.
        const uint64_t availableAfterRetirement = budget.availableBytes + textureStats.retiredAllocationBytes;
        const bool pressure = textureStats.residentAllocationBytes > steadyBudget ||
            (budget.policy.enabled && availableAfterRetirement < reserve);
        bool reclaimCold = pressure;
        struct Candidate { TextureRequest request; double priority; };
        std::vector<Candidate> candidates;
        textureStats.refinedImages = textureStats.requestedImages = 0;
        for (uint32_t image = 0; image < ktxImages.size(); ++image) {
            if (!ktxImages[image] || pinnedImages[image]) { continue; }
            const uint32_t slot = asyncImageTextureIndexMap[image];
            if (slot == kInvalidMaterialTextureIndex) { continue; }
            const uint32_t current = ktxFirstMips[image], base = baseTextureMips[image];
            textureStats.refinedImages += current < base;
            const uint64_t age = streamingFrame - textureLastSeen[image];
            if (age >= std::min(16u, textureColdFrames) || desiredTextureMips[image] >= current) { continue; }
            ++textureStats.requestedImages;
            if (pressure) { ++textureStats.budgetDeferrals; continue; }
            // A separate cooldown prevents refine/evict oscillation around a view cut.
            if (streamingFrame - textureLastChanged[image] < std::min(30u, textureColdFrames)) { continue; }
            const uint32_t target = std::max(desiredTextureMips[image], current - 1);
            const uint64_t bytes = cachedKtxMipAllocationBytes(image, target);
            if (bytes == 0) { continue; }
            if (bytes > maxSingleImageBytes || Ktx2TexturePrefetch::requiredBytes(*ktxImages[image], target) > kTexturePrefetchBytes) { continue; }
            const uint64_t oldBytes = materialTextures[slot].texture->allocationSize();
            // A resident set can be below steadyBudget while the next real
            // upgrade cannot fit. Reclaim for that request, not for a full batch.
            reclaimCold |= textureStats.residentAllocationBytes - oldBytes + bytes > steadyBudget ||
                textureStats.residentAllocationBytes + bytes > textureStats.budgetBytes ||
                (budget.policy.enabled && bytes > availableAfterRetirement);
            const double priority = double(textureHits[image]) * (current - target) /
                double(std::max<uint64_t>(bytes - std::min(bytes,oldBytes),1));
            candidates.push_back({{image,slot,target,bytes},priority});
        }
        if (reclaimCold) {
            for (uint32_t image = 0; image < ktxImages.size(); ++image) {
                if (!ktxImages[image] || pinnedImages[image]) { continue; }
                const uint32_t slot = asyncImageTextureIndexMap[image];
                if (slot == kInvalidMaterialTextureIndex) { continue; }
                const uint32_t current = ktxFirstMips[image], base = baseTextureMips[image];
                const uint64_t coldFrames = std::min(30u, textureColdFrames);
                if (current >= base || streamingFrame - textureLastSeen[image] < coldFrames ||
                    streamingFrame - textureLastChanged[image] < coldFrames) { continue; }
                const uint64_t bytes = cachedKtxMipAllocationBytes(image, base);
                if (bytes == 0) { continue; }
                candidates.push_back({{image,slot,base,bytes},1e12 + double(materialTextures[slot].texture->allocationSize())});
            }
        }
        if (candidates.empty()) {
            releaseIdleStaging();
            return;
        }
        phase.next("Sort and admit candidates");
        std::stable_sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) { return a.priority > b.priority; });
        auto migration = std::make_unique<TextureMigration>();
        uint64_t bytes = 0, cpuBytes = 0;
        uint64_t projected = textureStats.residentAllocationBytes;
        const uint64_t live = projected + textureStats.retiredAllocationBytes;
        for (const auto& candidate : candidates) {
            const auto& request = candidate.request;
            const uint64_t workingBytes = Ktx2TexturePrefetch::requiredBytes(*ktxImages[request.image], request.mip);
            const bool singleOversizedFits = migration->requests.empty() && request.bytes <= maxSingleImageBytes;
            if ((!singleOversizedFits && (request.bytes > maxBatchBytes || bytes + request.bytes > maxBatchBytes)) ||
                cpuBytes + workingBytes > kTexturePrefetchBytes) { continue; }
            const uint64_t after = projected - materialTextures[request.slot].texture->allocationSize() + request.bytes;
            const bool upgrade = request.mip < ktxFirstMips[request.image];
            if (live + bytes + request.bytes > textureStats.budgetBytes || (upgrade && after > steadyBudget) ||
                (budget.policy.enabled && bytes + request.bytes > budget.availableBytes)) { ++textureStats.budgetDeferrals; continue; }
            bytes += request.bytes; cpuBytes += workingBytes; projected = after;
            migration->requests.push_back(request);
            if (migration->requests.size() == 8) { break; }
        }
        if (migration->requests.empty()) {
            releaseIdleStaging();
            return;
        }
        phase.next("Start decode workers");
        migrationUpload.idleFrames = 0;
        migrationUpload.staging.resetCursors(TextureMigrationUploadResources::kMaxRetainedStagingBytes);
        const uint64_t alignment = std::max<uint64_t>(16, device->capabilities().textureUploadBufferOffsetAlignment);
        migration->staged.reserve(migration->requests.size());
        std::vector<Ktx2MigrationDecoder::JobRequest> decodeJobs;
        decodeJobs.reserve(migration->requests.size());
        for (const auto& request : migration->requests) {
            const auto& info = *ktxImages[request.image];
            const auto desc = info.textureDesc(request.mip);
            StagedMigrationTexture staged;
            staged.mipUploads.reserve(desc.mipCount);
            uint64_t totalSize = 0;
            for (uint32_t mip = 0; mip < desc.mipCount; ++mip) {
                const uint64_t offset = (totalSize + alignment - 1) / alignment * alignment;
                const uint64_t mipBytes = info.levels[request.mip + mip].decodedBytes;
                staged.mipUploads.push_back({offset, std::max(desc.width >> mip, 1u), std::max(desc.height >> mip, 1u), mipBytes});
                totalSize = offset + mipBytes;
            }
            void* mapped = nullptr;
            std::string stagingLog;
            const auto stagingResult = migrationUpload.staging.allocate(*device, totalSize, alignment,
                staged.uploadBuffer, staged.uploadBufferOffset, mapped, stagingLog, "KTX2 mip tail");
            if (!stagingResult || mapped == nullptr) {
                migrationUpload.staging.resetCursors(TextureMigrationUploadResources::kMaxRetainedStagingBytes);
                nextTextureRetry = streamingFrame + 60;
                ++textureStats.budgetDeferrals;
                return;
            }
            staged.uploadAllocationSize = totalSize;
            decodeJobs.push_back(Ktx2MigrationDecoder::JobRequest{
                .info = info,
                .firstMip = request.mip,
                .stagingMapped = static_cast<uint8_t*>(mapped),
                .mipUploads = staged.mipUploads,
            });
            migration->staged.push_back(std::move(staged));
        }
        if (!migrationDecoder) {
            migrationDecoder = std::make_unique<Ktx2MigrationDecoder>();
        }
        migrationDecoder->startBatch(std::move(decodeJobs), std::min(textureLoadWorkers, 2u));
        migration->requestedFrame = streamingFrame;
        textureStats.pendingImages = uint32_t(migration->requests.size());
        textureStats.pendingAllocationBytes = bytes;
        textureStats.peakLiveAllocationBytes = std::max(textureStats.peakLiveAllocationBytes,live + bytes);
        textureMigration = std::move(migration);
    }

    TextureSamplingMetadata textureSamplingMetadata(uint32_t slot) const
    {
        const auto& texture = materialTextures[slot];
        return {.samplingFloor = 0.0f,
            .residentLodTerm = makeTextureLodTerm(texture.width, texture.height),
            .residentWidth = texture.width, .residentHeight = texture.height,
            .residentMipCount = texture.mipCount, .residentFirstMipAndFlags = texture.residentFirstMip};
    }

    Result<> createTextureFeedbackBuffers(TextureFeedbackBuffers& output, bool empty)
    {
        TextureFeedbackBuffers buffers;
        const uint64_t count = std::max<size_t>(materialTextures.size(), 1);
        buffers.textureCount = uint32_t(materialTextures.size());
        buffers.hasWaveHistogram = diagnosticWaveHistogram;
        const uint64_t hitsWords = buffers.demandHitsWordCount();
        const auto create = [&](uint64_t bytes, BufferUsageBits usage, MemoryLocation memory, std::shared_ptr<Buffer>& output) {
            return device->createBuffer({.size = bytes, .usage = usage, .memoryLocation = memory})
                .transform([&](auto value) { output = std::move(value); });
        };
        const auto usage = empty ? BufferUsageBits::Storage :
            BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination;
        const auto memory = empty ? MemoryLocation::HostUpload : MemoryLocation::Device;
        if (auto result = create(count * sizeof(TextureSamplingMetadata), usage, memory, buffers.samplingMetadata); !result) { return result; }
        if (auto result = create(count * sizeof(uint32_t), usage, memory, buffers.demandMip); !result) { return result; }
        if (auto result = create(hitsWords * sizeof(uint32_t), usage, memory, buffers.demandHits); !result) { return result; }
        if (!empty) {
            if (auto result = create(count * sizeof(TextureSamplingMetadata) + (count + hitsWords) * sizeof(uint32_t),
                BufferUsageBits::TransferSource, MemoryLocation::HostUpload, buffers.seed); !result) { return result; }
            if (auto result = create((count + hitsWords) * sizeof(uint32_t), BufferUsageBits::TransferDestination,
                MemoryLocation::HostReadback, buffers.readback); !result) { return result; }
            output = std::move(buffers);
            return {};
        }
        auto* metadata = static_cast<TextureSamplingMetadata*>(buffers.samplingMetadata->map());
        if (!metadata) { return makeError(Error::Failure); }
        for (uint32_t slot = 0; slot < count; ++slot) {
            metadata[slot] = slot < materialTextures.size() ? textureSamplingMetadata(slot) : TextureSamplingMetadata{};
        }
        buffers.samplingMetadata->flush(); buffers.samplingMetadata->unmap();
        struct InitBuffer {
            Buffer* buffer;
            uint64_t wordCount;
            uint32_t initial;
        };
        const std::array<InitBuffer, 2> initBuffers{{
            {buffers.demandMip.get(), count, UINT32_MAX},
            {buffers.demandHits.get(), hitsWords, 0u},
        }};
        for (const auto& entry : initBuffers) {
            auto* words = static_cast<uint32_t*>(entry.buffer->map());
            if (!words) { return makeError(Error::Failure); }
            std::fill_n(words, entry.wordCount, entry.initial);
            entry.buffer->flush(); entry.buffer->unmap();
        }
        output = std::move(buffers);
        return {};
    }

    Result<> beginTextureStreaming(
        CommandBuffer& commands,
        uint64_t frameIndex,
        TextureFeedbackResources& feedback,
        CPUProfileRecorder* profiler,
        bool freezePublication,
        bool* demandEnabled)
    {
        if (demandEnabled) { *demandEnabled = false; }
        if (!emptyTextureFeedback.samplingMetadata || emptyTextureFeedback.textureCount != materialTextures.size() ||
            emptyTextureFeedback.hasWaveHistogram != diagnosticWaveHistogram) {
            if (auto result = createTextureFeedbackBuffers(emptyTextureFeedback, true); !result) { return result; }
        }
        feedback = emptyTextureFeedback.resources();
        auto* frame = metallic::render::RenderFrameContext::from(commands);
        if (!frame) { return {}; }
        frame->retain(emptyTextureFeedback.samplingMetadata);
        frame->retain(emptyTextureFeedback.demandMip);
        frame->retain(emptyTextureFeedback.demandHits);
        frame->retain(textureGeneration);
        if (baseTextureMips.empty()) { return {}; }
        // Every consumer in a submitted frame shares one immutable metadata
        // generation and demand accumulation. A later consumer must not reset it.
        const auto prepared = std::find_if(textureFeedback.begin(), textureFeedback.end(), [&](const TextureFeedback& value) {
            return value.frame == frameIndex && value.completion.sameSubmission(frame->completion());
        });
        if (prepared != textureFeedback.end()) {
            feedback = prepared->buffers.resources();
            if (demandEnabled) { *demandEnabled = prepared->captureDemand; }
            return {};
        }
        const auto now = SceneResourceLogClock::now();
        if (textureTransitionLastTime != SceneResourceLogClock::time_point{} &&
            !freezePublication && !textureTransitionsFrozen) {
            textureTransitionSeconds += std::max(
                std::chrono::duration<double>(now - textureTransitionLastTime).count(), 0.0);
        }
        textureTransitionLastTime = now;
        textureTransitionsFrozen = freezePublication;
        CPUProfileScope phase(profiler, "Consume texture feedback");
        Result<> result;
        consumeTextureFeedback(!freezePublication);
        if (!freezePublication) {
            streamingFrame = frameIndex;
            phase.next("Texture migration");
            result = pumpTextureMigration(profiler);
            if (!result) {
                spdlog::warn("[TextureStreaming] Migration deferred: {}", resultToString(result));
                abortTextureMigration();
                nextTextureRetry = streamingFrame + 60;
                ++textureStats.budgetDeferrals;
                if (hasError(result,Error::DeviceLost)) { return result; }
            }
            phase.next("Retire texture generations");
            consumeTextureFeedback();
            phase.next("Schedule texture migration");
            scheduleTextureMigration(profiler);
        }
        phase.next("Prepare texture feedback");
        const bool captureDemand = !freezePublication &&
            std::count_if(textureFeedback.begin(), textureFeedback.end(),
                [](const TextureFeedback& entry) { return entry.captureDemand; }) < 4;
        TextureFeedbackBuffers buffers;
        if (!freeTextureFeedback.empty()) {
            buffers = std::move(freeTextureFeedback.back()); freeTextureFeedback.pop_back();
        }
        if (!buffers.samplingMetadata || buffers.textureCount != materialTextures.size() ||
            buffers.hasWaveHistogram != diagnosticWaveHistogram) {
            if (auto allocation = createTextureFeedbackBuffers(buffers, false); !allocation) { return allocation; }
        }
        const uint64_t count = std::max<size_t>(materialTextures.size(), 1);
        const uint64_t hitsWords = buffers.demandHitsWordCount();
        const uint64_t metadataBytes = count * sizeof(TextureSamplingMetadata), demandBytes = count * sizeof(uint32_t);
        buffers.metadata.resize(count);
        auto* metadata = buffers.metadata.data();
        auto* seed = static_cast<uint8_t*>(buffers.seed->map());
        if (!seed) { return makeError(Error::Failure); }
        auto* mip = reinterpret_cast<uint32_t*>(seed + metadataBytes);
        auto* hits = mip + count;
        for (uint32_t slot = 0; slot < count; ++slot) {
            metadata[slot] = slot < materialTextures.size() ? textureSamplingMetadata(slot) : TextureSamplingMetadata{};
        }
        for (uint32_t image = 0; image < ktxImages.size(); ++image) {
            const uint32_t slot = asyncImageTextureIndexMap[image];
            if (!ktxImages[image] || pinnedImages[image] || slot >= materialTextures.size()) { continue; }
            metadata[slot].samplingFloor = textureMipTransitions[image].samplingLodFloor(textureTransitionSeconds);
            if (captureDemand) { metadata[slot].residentFirstMipAndFlags |= kTextureDemandEnabled; }
        }
        // HostUpload may be uncached/write-combined. Finish all metadata reads
        // and updates in ordinary memory before writing the upload range once.
        std::memcpy(seed, metadata, metadataBytes);
        std::fill_n(mip, count, UINT32_MAX);
        std::fill_n(hits, hitsWords, 0u);
        buffers.seed->flush(); buffers.seed->unmap();
        TextureFeedback entry{.buffers = std::move(buffers), .completion = frame->completion(),
            .frame = frameIndex, .captureDemand = captureDemand};
        feedback = entry.buffers.resources();
        frame->retain(entry.buffers.seed);
        frame->retain(entry.buffers.samplingMetadata);
        frame->retain(entry.buffers.demandMip);
        frame->retain(entry.buffers.demandHits);
        frame->retain(entry.buffers.readback);
        frame->retain(textureGeneration);
        phase.next("Initialize Device texture feedback");
        const BufferBarrierDesc seedReady{.buffer = entry.buffers.seed.get(),
            .before = {PipelineStageBits::Host, AccessBits::HostWrite},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
        if (auto commandResult = commands.synchronize({.buffers = {&seedReady, 1}}); !commandResult) { return commandResult; }
        const std::array targets{feedback.samplingMetadata, feedback.demandMip, feedback.demandHits};
        const std::array offsets{uint64_t(0), metadataBytes, metadataBytes + demandBytes};
        for (size_t i = 0; i < targets.size(); ++i) {
            const BufferBarrierDesc initialize{.buffer = targets[i],
                .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
            if (auto commandResult = commands.synchronize({.buffers = {&initialize, 1}}); !commandResult) { return commandResult; }
            const auto source = entry.buffers.seed->slice({offsets[i], targets[i]->desc().size});
            if (!source) { return std::unexpected(source.error()); }
            const auto destination = targets[i]->slice({0, targets[i]->desc().size});
            if (!destination) { return std::unexpected(destination.error()); }
            if (auto commandResult = commands.copyBuffer(*source, *destination); !commandResult) { return commandResult; }
            const BufferBarrierDesc ready{.buffer = targets[i],
                .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::AllCommands, i == 0 ? AccessBits::ShaderRead : AccessBits::ShaderRead | AccessBits::ShaderWrite}};
            if (auto commandResult = commands.synchronize({.buffers = {&ready, 1}}); !commandResult) { return commandResult; }
        }
        textureFeedback.push_back(std::move(entry));
        if (demandEnabled) { *demandEnabled = captureDemand; }
        return {};
    }

    Result<> endTextureStreaming(
        CommandBuffer& commands,
        uint64_t frameIndex,
        CPUProfileRecorder* profiler)
    {
        auto* frame = metallic::render::RenderFrameContext::from(commands);
        if (!frame) { return {}; }
        const auto entry = std::find_if(textureFeedback.begin(), textureFeedback.end(), [&](const TextureFeedback& value) {
            return value.frame == frameIndex && value.completion.sameSubmission(frame->completion());
        });
        if (entry == textureFeedback.end() || !entry->captureDemand || entry->readbackSubmission) { return {}; }
        CPUProfileScope phase(profiler, "Copy texture feedback readback");
        const BufferBarrierDesc readbackReady{.buffer = entry->buffers.readback.get(),
            .before = {PipelineStageBits::Host, AccessBits::HostRead},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
        if (auto result = commands.synchronize({.buffers = {&readbackReady, 1}}); !result) { return result; }
        const std::array demands{entry->buffers.demandMip.get(), entry->buffers.demandHits.get()};
        uint64_t readbackOffset = 0;
        for (size_t i = 0; i < demands.size(); ++i) {
            const BufferBarrierDesc copy{.buffer = demands[i],
                .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite},
                .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
            if (auto result = commands.synchronize({.buffers = {&copy, 1}}); !result) { return result; }
            const auto source = demands[i]->slice({0, demands[i]->desc().size});
            if (!source) { return std::unexpected(source.error()); }
            const auto destination = entry->buffers.readback->slice({readbackOffset, demands[i]->desc().size});
            if (!destination) { return std::unexpected(destination.error()); }
            if (auto result = commands.copyBuffer(*source, *destination); !result) { return result; }
            readbackOffset += demands[i]->desc().size;
        }
        const BufferBarrierDesc hostReady{.buffer = entry->buffers.readback.get(),
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::Host, AccessBits::HostRead}};
        if (auto result = commands.synchronize({.buffers = {&hostReady, 1}}); !result) { return result; }
        // Both demand copies belong to this tail. An accepted frame prefix must
        // never make stale staging contents visible after a cancelled readback.
        auto submission = std::make_shared<SubmissionTransaction>(nullptr, nullptr);
        if (auto result = commands.addSubmissionTransaction(submission); !result) { return result; }
        entry->readbackSubmission = std::move(submission);
        return {};
    }

    uint64_t pendingUploadByteSize() const
    {
        uint64_t byteSize = pendingTextureBytes;
        for (const ScenePathTraceBufferUpload& upload : bufferUploads) {
            byteSize += upload.byteSize;
        }
        return std::max(byteSize, stagingArena.usedBytes());
    }

    uint32_t pendingUploadRegionCount() const
    {
        uint64_t regionCount = bufferUploads.size() + pendingTextureRegions;
        return static_cast<uint32_t>(std::min<uint64_t>(regionCount, UINT32_MAX));
    }

    uint64_t nextMaterialTextureUploadByteSize(const scene::Scene& loadedScene) const
    {
        if (asyncTextureCursor >= loadedScene.textures().size()) {
            return 0;
        }
        if (asyncTextureCursor >= asyncReferencedTextures.size() ||
            !asyncReferencedTextures[asyncTextureCursor]) {
            return 0;
        }
        const scene::RenderTexture& texture = loadedScene.textures()[asyncTextureCursor];
        if (texture.imageIndex < 0 ||
            static_cast<size_t>(texture.imageIndex) >= loadedScene.images().size()) {
            return 0;
        }
        const size_t imageIndex = static_cast<size_t>(texture.imageIndex);
        if (imageIndex < asyncImageTextureIndexMap.size() &&
            asyncImageTextureIndexMap[imageIndex] != kInvalidMaterialTextureIndex) {
            return 0;
        }
        if (imageIndex < ktxImages.size() && ktxImages[imageIndex]) {
            const auto& info = *ktxImages[imageIndex];
            return info.tailBytes(ktxFirstMips[imageIndex]) + info.levels.size() * 256;
        }
        uint64_t byteSize = 0;
        for (const scene::RenderImage::Mip& mip : loadedScene.images()[imageIndex].decodedMips) {
            byteSize += mip.pixels.size();
        }
        return byteSize;
    }

    uint32_t nextMaterialTextureUploadRegionCount(const scene::Scene& loadedScene) const
    {
        if (asyncTextureCursor >= loadedScene.textures().size()) {
            return 0;
        }
        if (asyncTextureCursor >= asyncReferencedTextures.size() ||
            !asyncReferencedTextures[asyncTextureCursor]) {
            return 0;
        }
        const scene::RenderTexture& texture = loadedScene.textures()[asyncTextureCursor];
        if (texture.imageIndex < 0 ||
            static_cast<size_t>(texture.imageIndex) >= loadedScene.images().size()) {
            return 0;
        }
        const size_t imageIndex = static_cast<size_t>(texture.imageIndex);
        if (imageIndex < asyncImageTextureIndexMap.size() &&
            asyncImageTextureIndexMap[imageIndex] != kInvalidMaterialTextureIndex) {
            return 0;
        }
        if (imageIndex < ktxImages.size() && ktxImages[imageIndex]) {
            return uint32_t(ktxImages[imageIndex]->levels.size()) - ktxFirstMips[imageIndex];
        }
        return static_cast<uint32_t>(std::min<size_t>(
            loadedScene.images()[imageIndex].decodedMips.size(),
            UINT32_MAX));
    }

    bool shouldFlushBefore(uint64_t additionalBytes, uint32_t additionalRegions) const
    {
        const uint64_t pendingBytes = pendingUploadByteSize();
        const uint32_t pendingRegions = pendingUploadRegionCount();
        if (pendingBytes == 0 && pendingRegions == 0) {
            return false;
        }
        const bool byteLimitExceeded = additionalBytes > uploadBatchByteLimit ||
            pendingBytes > uploadBatchByteLimit - additionalBytes;
        const bool regionLimitExceeded = additionalRegions > uploadBatchRegionLimit ||
            pendingRegions > uploadBatchRegionLimit - additionalRegions;
        return byteLimitExceeded || regionLimitExceeded;
    }

    bool uploadBatchLimitReached() const
    {
        return pendingUploadByteSize() >= uploadBatchByteLimit ||
            pendingUploadRegionCount() >= uploadBatchRegionLimit;
    }

    ~Impl()
    {
        clear();
    }

    Result<> acquireUploadBatch(
        Device& device,
        Queue& uploadQueue,
        Queue& graphicsQueue,
        bool requiresGraphicsAcquire,
        std::unique_ptr<UploadBatch>& outBatch,
        std::string& log)
    {
        Queue* const expectedAcquireQueue = requiresGraphicsAcquire ? &graphicsQueue : nullptr;
        for (auto iter = freeUploadBatches.begin(); iter != freeUploadBatches.end(); ++iter) {
            auto& candidate = *iter;
            if (!candidate || !candidate->complete() ||
                candidate->uploadQueue != &uploadQueue ||
                candidate->acquireQueue != expectedAcquireQueue ||
                candidate->uploadPool == nullptr || candidate->uploadCommands == nullptr ||
                candidate->timeline == nullptr ||
                (requiresGraphicsAcquire && (candidate->acquirePool == nullptr || candidate->acquireCommands == nullptr))) {
                continue;
            }
            Result<> resetResult = candidate->uploadPool->reset();
            if (resetResult && requiresGraphicsAcquire) {
                resetResult = candidate->acquirePool->reset();
            }
            if (!resetResult) {
                log += resultMessage("CommandPool::reset(reused scene texture upload batch)", resetResult);
                return resetResult;
            }
            candidate->copySignalValue = 0;
            candidate->acquireSignalValue = 0;
            candidate->completionValue = 0;
            candidate->copyObserved = false;
            candidate->acquireObserved = false;
            candidate->observedCompletionValue = 0;
            outBatch = std::move(candidate);
            freeUploadBatches.erase(iter);
            ++uploadStats.reusedBatches;
            return {};
        }

        auto batch = std::make_unique<UploadBatch>();
        batch->uploadQueue = &uploadQueue;
        batch->acquireQueue = expectedAcquireQueue;
        Result<> result = device.createCommandPool(uploadQueue).transform([&](auto rhiValue) { batch->uploadPool = std::move(rhiValue); });
        if (!result || batch->uploadPool == nullptr) {
            log += resultMessage("createCommandPool(scene texture uploads)", result);
            return result ? makeError(Error::Failure) : result;
        }
        result = batch->uploadPool->createCommandBuffer().transform([&](auto rhiValue) { batch->uploadCommands = std::move(rhiValue); });
        if (!result || batch->uploadCommands == nullptr) {
            log += resultMessage("createCommandBuffer(scene texture uploads)", result);
            return result ? makeError(Error::Failure) : result;
        }
        result = device.createSemaphore(SemaphoreDesc{.initialValue = 0}).transform([&](auto rhiValue) { batch->timeline = std::move(rhiValue); });
        if (!result || batch->timeline == nullptr) {
            log += resultMessage("createSemaphore(scene uploads)", result);
            return result ? makeError(Error::Failure) : result;
        }
        if (requiresGraphicsAcquire) {
            result = device.createCommandPool(graphicsQueue).transform([&](auto rhiValue) { batch->acquirePool = std::move(rhiValue); });
            if (!result || batch->acquirePool == nullptr) {
                log += resultMessage("createCommandPool(scene upload acquire)", result);
                return result ? makeError(Error::Failure) : result;
            }
            result = batch->acquirePool->createCommandBuffer().transform([&](auto rhiValue) { batch->acquireCommands = std::move(rhiValue); });
            if (!result || batch->acquireCommands == nullptr) {
                log += resultMessage("createCommandBuffer(scene upload acquire)", result);
                return result ? makeError(Error::Failure) : result;
            }
        }
        ++uploadStats.createdBatchSlots;
        outBatch = std::move(batch);
        return {};
    }

    Result<> submitTextureUploads(Device& device, Queue& graphicsQueue, std::string& log)
    {
        const uint64_t batchByteSize = pendingUploadByteSize();
        const uint32_t batchRegionCount = pendingUploadRegionCount();
        if (batchRegionCount == 0) {
            return {};
        }
        Queue* uploadQueue = device.getQueue(QueueType::Copy);
        if (uploadQueue == nullptr) {
            uploadQueue = &graphicsQueue;
        }
        const bool requiresGraphicsAcquire = uploadQueue != &graphicsQueue;

        auto phaseBegin = SceneResourceLogClock::now();
        std::unique_ptr<UploadBatch> acquiredBatch;
        Result<> result = acquireUploadBatch(device, *uploadQueue, graphicsQueue, requiresGraphicsAcquire, acquiredBatch, log);
        uploadStats.commandSetupMs += sceneResourceElapsedMilliseconds(phaseBegin);
        if (!result) {
            return result;
        }
        // Keep submitted command buffers, timelines and staging alive even if
        // creating or submitting the graphics acquire step subsequently fails.
        auto& batch = uploadBatches.emplace_back(std::move(acquiredBatch));
        batch->staging = stagingArena.takeUsedPages();

        phaseBegin = SceneResourceLogClock::now();
        result = batch->uploadCommands->begin();
        if (!result) {
            log += resultMessage("CommandBuffer::begin(scene texture uploads)", result);
            return result;
        }
        std::vector<TextureBarrierDesc> toTransferBarriers;
        toTransferBarriers.reserve(pendingTextures.size());
        for (const auto index : pendingTextures) {
            auto& texture = materialTextures[index];
            if (texture.uploaded) { continue; }
            if (texture.mipUploads.empty() || texture.texture == nullptr) {
                return makeError(Error::InvalidArgument);
            }
            toTransferBarriers.push_back(TextureBarrierDesc{
                .texture = texture.texture.get(),
                .oldLayout = textureLayoutForResourceState(texture.state),
                .newLayout = TextureLayout::TransferDestination,
                .before = resourceSyncScope(texture.state, PipelineStageBits::AllCommands),
                .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .range = {.baseMip = 0, .mipCount = texture.mipCount, .baseLayer = 0, .layerCount = 1},
            });
        }
        if (!toTransferBarriers.empty()) {
            result = batch->uploadCommands->synchronize(BarrierDesc{
                .textures = toTransferBarriers,
            });
            if (!result) {
                return result;
            }
            ++uploadStats.barrierCommands;
            for (const auto index : pendingTextures) {
                auto& texture = materialTextures[index];
                if (!texture.uploaded) {
                    texture.state = ResourceState::TransferDestination;
                }
            }
        }
        for (const auto index : pendingTextures) {
            result = recordTextureCopies(*batch->uploadCommands, materialTextures[index]);
            if (!result) {
                return result;
            }
        }
        for (const ScenePathTraceBufferUpload& upload : bufferUploads) {
            {
                auto sourceSlice = upload.stagingBuffer.get()->slice({upload.sourceOffset, upload.byteSize});
                if (!sourceSlice) { return std::unexpected(sourceSlice.error()); }
                auto destinationSlice = upload.destination->slice({0, upload.byteSize});
                if (!destinationSlice) { return std::unexpected(destinationSlice.error()); }
                if (auto commandResult = batch->uploadCommands->copyBuffer(*sourceSlice, *destinationSlice); !commandResult) { return commandResult; }
            }
        }
        if (!requiresGraphicsAcquire) {
            if (auto commandResult = transitionUploadsForRendering(*batch->uploadCommands); !commandResult) { return commandResult; }
        }
        result = batch->uploadCommands->end();
        if (!result) {
            log += resultMessage("CommandBuffer::end(scene texture uploads)", result);
            return result;
        }

        const uint64_t copySignalValue = ++batch->timelineCounter;
        const uint64_t acquireSignalValue = requiresGraphicsAcquire ? ++batch->timelineCounter : 0;

        CommandBuffer* commandBuffers[] = {batch->uploadCommands.get()};
        const SemaphoreSubmitDesc signal{
            .semaphore = batch->timeline.get(),
            .value = copySignalValue,
            .stages = requiresGraphicsAcquire ? PipelineStageBits::Transfer : PipelineStageBits::AllCommands,
        };
        uploadStats.recordMs += sceneResourceElapsedMilliseconds(phaseBegin);
        batch->copySubmitted = SceneResourceLogClock::now();
        result = uploadQueue->submit(QueueSubmitDesc{
            .commandBuffers = {commandBuffers, 1},
            .signalSemaphores = {&signal, 1},
        });
        uploadStats.copySubmitMs += sceneResourceElapsedMilliseconds(batch->copySubmitted);
        if (!result) {
            log += resultMessage("Queue::submit(scene texture uploads)", result);
            return result;
        }

        batch->copySignalValue = copySignalValue;
        batch->completionValue = copySignalValue;
        ++uploadStats.submittedBatches;
        if (!firstBatchSubmittedAt) {
            firstBatchSubmittedAt = batch->copySubmitted;
        }
        uploadStats.submittedBytes += batchByteSize;
        uploadStats.submittedRegions += batchRegionCount;
        uploadStats.inFlightBatches = static_cast<uint32_t>(uploadBatches.size());
        uploadStats.peakInFlightBatches = std::max(uploadStats.peakInFlightBatches, uploadStats.inFlightBatches);
        if (requiresGraphicsAcquire) {
            phaseBegin = SceneResourceLogClock::now();
            result = batch->acquireCommands->begin();
            if (!result) {
                log += resultMessage("CommandBuffer::begin(scene upload acquire)", result);
                return result;
            }
            if (auto commandResult = transitionUploadsForRendering(*batch->acquireCommands); !commandResult) { return commandResult; }
            result = batch->acquireCommands->end();
            if (!result) {
                log += resultMessage("CommandBuffer::end(scene upload acquire)", result);
                return result;
            }

            CommandBuffer* acquireCommandBuffers[] = {batch->acquireCommands.get()};
            const SemaphoreSubmitDesc wait{
                .semaphore = batch->timeline.get(),
                .value = copySignalValue,
                .stages = PipelineStageBits::AllCommands,
            };
            const SemaphoreSubmitDesc acquireSignal{
                .semaphore = batch->timeline.get(),
                .value = acquireSignalValue,
                .stages = PipelineStageBits::AllCommands,
            };
            uploadStats.recordMs += sceneResourceElapsedMilliseconds(phaseBegin);
            batch->acquireSubmitted = SceneResourceLogClock::now();
            result = graphicsQueue.submit(QueueSubmitDesc{
                .waitSemaphores = {&wait, 1},
                .commandBuffers = {acquireCommandBuffers, 1},
                .signalSemaphores = {&acquireSignal, 1},
            });
            uploadStats.acquireSubmitMs += sceneResourceElapsedMilliseconds(batch->acquireSubmitted);
            if (!result) {
                log += resultMessage("Queue::submit(scene upload acquire)", result);
                return result;
            }
            batch->acquireSignalValue = acquireSignalValue;
            batch->completionValue = acquireSignalValue;
        }
        // The batch arena owns every staging page until its acquire completes.
        // Remove only this batch's pending uploads so later batches cannot
        // record them again or have their data retired by an earlier batch.
        for (const auto index : pendingTextures) {
            auto& texture = materialTextures[index];
            if (texture.uploaded) {
                texture.uploadBuffer.reset();
            }
        }
        pendingTextures.clear();
        pendingTextureBytes = pendingTextureRegions = 0;
        bufferUploads.clear();
        spdlog::debug(
            "[SceneResources] Submitted scene upload batch bytes={} regions={} queue={} independentCopy={} inFlight={}/{}",
            batchByteSize,
            batchRegionCount,
            uploadQueue->type() == QueueType::Copy ? "copy" : "graphics",
            device.capabilities().independentCopyQueue,
            uploadBatches.size(), kMaxUploadBatchesInFlight);
        if (sceneResourceElapsedMilliseconds(lastUploadProgress) >= 1000) {
            spdlog::info("[SceneResources] Upload progress textures={}/{} batches={} bytes={} inFlight={}/{} open/read/decode={:.1f}/{:.1f}/{:.1f} ms",
                asyncTextureCursor, asyncReferencedTextures.size(), uploadStats.submittedBatches,
                uploadStats.submittedBytes, uploadBatches.size(), kMaxUploadBatchesInFlight,
                uploadStats.ktx.openMs, uploadStats.ktx.readMs, uploadStats.ktx.decodeMs);
            lastUploadProgress = SceneResourceLogClock::now();
            device.logMemoryBudget("texture upload progress");
        }
        return {};
    }

    bool textureUploadsReady()
    {
        retireCompletedTextureUploads();
        const bool ready = uploadBatches.empty();
        if (ready && prepared) { finishUploadProfile(); }
        return ready;
    }

    void updateCompletionPercentiles()
    {
        uploadStats.copyCompletionP50Ms = percentileMilliseconds(copyCompletionSamplesMs, 0.50);
        uploadStats.copyCompletionP95Ms = percentileMilliseconds(copyCompletionSamplesMs, 0.95);
        uploadStats.acquireCompletionP50Ms = percentileMilliseconds(acquireCompletionSamplesMs, 0.50);
        uploadStats.acquireCompletionP95Ms = percentileMilliseconds(acquireCompletionSamplesMs, 0.95);
    }

    void retireCompletedTextureUploads()
    {
        bool sampled = false;
        for (auto& batch : uploadBatches) {
            if (batch->completionValue == 0 || !batch->timeline) { continue; }
            const auto value = batch->timeline->currentValue();
            batch->observedCompletionValue = value;
            if (batch->copySignalValue != 0 && value >= batch->copySignalValue && !batch->copyObserved) {
                const auto ms = sceneResourceElapsedMilliseconds(batch->copySubmitted);
                uploadStats.copyCompletionObservedMs += ms;
                uploadStats.maxCopyCompletionObservedMs = std::max(uploadStats.maxCopyCompletionObservedMs, ms);
                ++uploadStats.copyCompletionSamples;
                copyCompletionSamplesMs.push_back(ms);
                batch->copyObserved = true;
                sampled = true;
            }
            if (batch->acquireSignalValue != 0 && value >= batch->acquireSignalValue && !batch->acquireObserved) {
                const auto ms = sceneResourceElapsedMilliseconds(batch->acquireSubmitted);
                uploadStats.acquireCompletionObservedMs += ms;
                uploadStats.maxAcquireCompletionObservedMs = std::max(uploadStats.maxAcquireCompletionObservedMs, ms);
                ++uploadStats.acquireCompletionSamples;
                acquireCompletionSamplesMs.push_back(ms);
                batch->acquireObserved = true;
                sampled = true;
            }
        }
        if (sampled) {
            updateCompletionPercentiles();
        }
        // Retire from the same observation used for timing. A second counter
        // query could complete acquire between queries and lose that sample.
        while (!uploadBatches.empty() && (uploadBatches.front()->completionValue == 0 ||
            uploadBatches.front()->observedCompletionValue >= uploadBatches.front()->completionValue)) {
            auto completedBatch = std::move(uploadBatches.front());
            uploadBatches.pop_front();
            stagingArena.recycle(std::move(completedBatch->staging));
            if (completedBatch->completionValue != 0) {
                ++uploadStats.completedBatches;
                completedBatch->copySignalValue = 0;
                completedBatch->acquireSignalValue = 0;
                completedBatch->completionValue = 0;
                completedBatch->copyObserved = false;
                completedBatch->acquireObserved = false;
                completedBatch->observedCompletionValue = 0;
                freeUploadBatches.push_back(std::move(completedBatch));
            }
        }
        uploadStats.inFlightBatches = static_cast<uint32_t>(uploadBatches.size());
    }

    void finishUploadProfile()
    {
        if (uploadProfileReported) { return; }
        uploadProfileReported = true;
        uploadStats.textureWallMs = sceneResourceElapsedMilliseconds(textureLoadBegin);
        uploadStats.firstBatchSubmitToReadyMs = firstBatchSubmittedAt
            ? sceneResourceElapsedMilliseconds(*firstBatchSubmittedAt)
            : 0.0;
        updateCompletionPercentiles();
        if (device) { device->logMemoryBudget("texture uploads completed"); }
        spdlog::info("[SceneResources] Upload profile wall={:.2f} firstBatchToReady={:.2f} maxPumpStep={:.2f} header={:.2f} plan={:.2f} build={:.2f} open={:.2f} read={:.2f} decode={:.2f} image={:.2f} staging={:.2f} memcpy={:.2f} flush={:.2f} ms",
            uploadStats.textureWallMs, uploadStats.firstBatchSubmitToReadyMs, uploadStats.maxPumpStepMs,
            uploadStats.textureHeaderMs, uploadStats.texturePlanMs, uploadStats.textureBuildMs,
            uploadStats.ktx.openMs, uploadStats.ktx.readMs, uploadStats.ktx.decodeMs, uploadStats.imageCreateMs,
            uploadStats.stagingMs, uploadStats.stagingCopyMs, uploadStats.stagingFlushMs);
        spdlog::info("[SceneResources] Upload profile setup={:.2f} record={:.2f} copySubmit={:.2f} acquireSubmit={:.2f} backpressure={:.2f} finalWait={:.2f} ms; batches={} regions={} copyCmds={} barriers={} slots={} reused={} opens={} mips={} decoders={} storedBytes={} decodedBytes={}",
            uploadStats.commandSetupMs, uploadStats.recordMs, uploadStats.copySubmitMs, uploadStats.acquireSubmitMs,
            uploadStats.backpressureMs, uploadStats.finalWaitMs, uploadStats.submittedBatches,
            uploadStats.submittedRegions, uploadStats.textureCopyCommands, uploadStats.barrierCommands,
            uploadStats.createdBatchSlots, uploadStats.reusedBatches, uploadStats.ktx.fileOpens,
            uploadStats.ktx.decodedMips, uploadStats.ktx.decoderCreations, uploadStats.ktx.storedBytes,
            uploadStats.ktx.decodedBytes);
        spdlog::info("[SceneResources] Host-observed completion latency (NOT GPU time): copy avg/p50/p95/max={:.2f}/{:.2f}/{:.2f}/{:.2f} acquire avg/p50/p95/max={:.2f}/{:.2f}/{:.2f}/{:.2f} ms",
            uploadStats.copyCompletionObservedMs / std::max<uint64_t>(1, uploadStats.copyCompletionSamples),
            uploadStats.copyCompletionP50Ms, uploadStats.copyCompletionP95Ms, uploadStats.maxCopyCompletionObservedMs,
            uploadStats.acquireCompletionObservedMs / std::max<uint64_t>(1, uploadStats.acquireCompletionSamples),
            uploadStats.acquireCompletionP50Ms, uploadStats.acquireCompletionP95Ms, uploadStats.maxAcquireCompletionObservedMs);
        spdlog::info("[SceneResources] CPU prefetch workers={} peakJobs={} peakBytes={}/{} decodeWait={:.2f} ms; build/open/read/decode are accumulated work, not wall time",
            uploadStats.prefetch.workers, uploadStats.prefetch.peakJobs, uploadStats.prefetch.peakBytes,
            uploadStats.prefetch.byteLimit, uploadStats.decodeWaitMs);
        for (const auto& t : uploadStats.slowestTextures) {
            spdlog::info("[SceneResources] Slow texture total={:.2f} open/read/decode={:.2f}/{:.2f}/{:.2f} image={:.2f} staging/copy/flush={:.2f}/{:.2f}/{:.2f} ms path='{}'",
                t.totalMs, t.openMs, t.readMs, t.decodeMs, t.imageCreateMs, t.stagingMs, t.copyMs, t.flushMs, t.path);
        }
    }

    void waitForTextureUploads()
    {
        for (const auto& batch : uploadBatches) {
            if (!batch->complete()) {
                (void)batch->timeline->wait(batch->completionValue);
            }
        }
        retireCompletedTextureUploads();
    }

    void abortAsyncPrepare()
    {
        ktxPrefetch.reset();
        cpuTexturePrefetch.reset();
        textureDecodePending = false;
        decodeWaitCpu = false;
        decodeWaitBegin.reset();
        waitForTextureUploads();
        uploadBatches.clear();
        freeUploadBatches.clear();
        pendingTextures.clear();
        pendingTextureBytes = pendingTextureRegions = 0;
        bufferUploads.clear();
        stagingArena.clear();
        asyncPrepareStage = AsyncPrepareStage::Failed;
        partialUploadResumeStage = AsyncPrepareStage::Idle;
    }

    Result<> planTextureResources(Device& device, const scene::Scene& scene, std::string& log)
    {
        auto phaseBegin = SceneResourceLogClock::now();
        textureStats = {};
        waveHistogramStats = {};
        device.logMemoryBudget("texture planning");
        ktxImages.clear(); ktxImages.resize(scene.images().size());
        ktxFirstMips.assign(scene.images().size(),0);
        pinnedImages.assign(scene.images().size(), false);
        const auto referenced = referencedMaterialTextures(scene);
        struct Probe { uint32_t imageIndex; std::filesystem::path path; std::string error; };
        std::vector<Probe> probes;
        std::vector<bool> visited(scene.images().size());
        for (size_t t = 0; t < scene.textures().size(); ++t) {
            if (!referenced[t]) { continue; }
            ++textureStats.logicalTextureCount;
            const auto imageIndex = scene.textures()[t].imageIndex;
            if (imageIndex < 0 || size_t(imageIndex) >= scene.images().size()) { continue; }
            if (visited[imageIndex]) { continue; }
            visited[imageIndex] = true;
            const auto& image = scene.images()[imageIndex];
            if (image.uri.empty() || image.uri.starts_with("data:")) { continue; }
            auto path = io::pathFromUtf8(image.uri);
            if (path.is_relative()) { path = scene.filename().parent_path()/path; }
            probes.push_back({uint32_t(imageIndex), std::move(path), {}});
        }
        std::atomic<size_t> nextProbe = 0;
        std::vector<std::jthread> probeWorkers;
        for (size_t worker = 0; worker < std::min<size_t>(textureLoadWorkers, probes.size()); ++worker) {
            probeWorkers.emplace_back([&] {
                for (size_t i = nextProbe.fetch_add(1); i < probes.size(); i = nextProbe.fetch_add(1)) {
                    auto& probe = probes[i];
                    try {
                        if (!isKtx2File(probe.path) && probe.path.extension() != ".ktx2") { continue; }
                        auto& info = ktxImages[probe.imageIndex];
                        info.emplace();
                        readKtx2TextureInfo(probe.path, *info, probe.error);
                    } catch (const std::exception& exception) { probe.error = exception.what(); }
                }
            });
        }
        probeWorkers.clear(); // Join all probes before allocation planning or error return.
        for (const auto& probe : probes) {
            if (!probe.error.empty()) { log = probe.error; return makeError(Error::InvalidArgument); }
            if (!ktxImages[probe.imageIndex]) { continue; }
            ++textureStats.ktxImageCount;
            const auto& mime = scene.images()[probe.imageIndex].mimeType;
            if (!mime.empty() && mime != "image/ktx2") { ++textureStats.mimeMismatchCount; }
        }
        std::vector<bool> protectedImages(ktxImages.size());
        for (const auto& material : scene.materials()) {
            const auto textureIndex = material.baseColorTexture.textureIndex;
            if (material.alphaMode != "MASK" || textureIndex < 0 || size_t(textureIndex) >= scene.textures().size()) { continue; }
            const auto imageIndex = scene.textures()[textureIndex].imageIndex;
            if (imageIndex >= 0 && size_t(imageIndex) < ktxImages.size() && ktxImages[imageIndex]) {
                protectedImages[imageIndex] = true;
            }
        }
        for (const auto& material : scene.materials()) {
            const auto pin = [&](int32_t texture) {
                if (texture < 0 || size_t(texture) >= scene.textures().size()) { return; }
                const auto image = scene.textures()[texture].imageIndex;
                if (image >= 0 && size_t(image) < pinnedImages.size()) { pinnedImages[image] = true; }
            };
            if (material.alphaMode != "OPAQUE") { pin(material.baseColorTexture.textureIndex); }
            // A factor-only edit may enable displacement without replacing the
            // texture generation. Keep authored height data stable in that case.
            pin(material.displacementTexture.textureIndex);
        }
        textureStats.maskImageCount = uint32_t(std::count(protectedImages.begin(), protectedImages.end(), true));
        textureStats.maskMaxDimension = textureMaskMaxDimension;
        uploadStats.textureHeaderMs += sceneResourceElapsedMilliseconds(phaseBegin);
        UploadCPUTimer planTimer{uploadStats.texturePlanMs};
        const auto sharedBudget = device.memoryBudget();
        // Dedicated images consume more driver heap space than the sum of
        // VkMemoryRequirements (observed with thousands of small BC tails).
        // Keep this conservative allowance separate from actual image bytes.
        const uint64_t imageCount = uint64_t(textureStats.ktxImageCount) + 1;
        const uint64_t overheadPerImage = sharedBudget.policy.enabled ? sharedBudget.policy.materialImageOverheadBytes : 0;
        const uint64_t dedicatedOverhead = overheadPerImage > UINT64_MAX / imageCount
            ? UINT64_MAX : overheadPerImage * imageCount;
        // Small material images share 16 MiB blocks. Leave two blocks for
        // alignment/tail slack; retain the conservative per-image estimate for
        // large-image policies that can exceed a pool block.
        const uint64_t heapOverhead = std::max(textureMaxDimension, textureMaskMaxDimension) <= 1024
            ? std::min(dedicatedOverhead, 32ull * 1024 * 1024) : dedicatedOverhead;
        const uint64_t textureAvailable = sharedBudget.availableBytes - std::min(sharedBudget.availableBytes, heapOverhead);
        const uint64_t effectiveBudget = sharedBudget.policy.enabled
            ? std::min(textureBudgetBytes, textureAvailable) : textureBudgetBytes;
        textureStats.configuredBudgetBytes = textureBudgetBytes;
        textureStats.sharedAvailableBytes = sharedBudget.availableBytes;
        textureStats.plannedHeapOverheadBytes = heapOverhead;
        const TextureDesc fallback{.usage=TextureUsageBits::Sampled|TextureUsageBits::TransferDestination,
            .format=Format::RGBA8Unorm,.queueAccess=QueueAccessBits::Graphics|QueueAccessBits::Copy};
        uint64_t fallbackBytes = 0;
        auto result = device.textureAllocationSize(fallback).transform([&](auto rhiValue) { fallbackBytes = std::move(rhiValue); });
        if (!result) { return result; }
        uint32_t cap = textureMaxDimension;
        for (;;) {
            uint64_t allocation = fallbackBytes, payload = 4;
            for (size_t i = 0; i < ktxImages.size(); ++i) {
                if (!ktxImages[i]) { continue; }
                const auto& info = *ktxImages[i];
                const uint32_t first = info.firstMipForDimension(protectedImages[i] && textureMaskMaxDimension != 0
                    ? std::max(cap, textureMaskMaxDimension) : cap);
                uint64_t bytes = 0;
                result = device.textureAllocationSize(info.textureDesc(first)).transform([&](auto rhiValue) { bytes = std::move(rhiValue); });
                if (!result) { log = "Unsupported texture allocation: " + io::pathUtf8(info.path); return result; }
                allocation += bytes; payload += info.tailBytes(first); ktxFirstMips[i] = first;
            }
            if (allocation <= effectiveBudget) {
                textureStats.plannedAllocationBytes = allocation; textureStats.plannedPayloadBytes = payload;
                textureStats.selectedMaxDimension = cap; textureStats.budgetBytes = effectiveBudget; break;
            }
            if (cap == 1) {
                log = "Unified GPU / material texture budget cannot hold minimum mip tails with MASK quality floor: required=" +
                    std::to_string(allocation) + " available=" + std::to_string(effectiveBudget);
                return makeError(Error::OutOfMemory);
            }
            cap = std::max(cap/2,1u);
        }
        spdlog::info("[SceneTextures] logical={} KTX2={} MIME-mismatch={} cap={} payload={} allocation={} budget={}",
            textureStats.logicalTextureCount,textureStats.ktxImageCount,textureStats.mimeMismatchCount,
            textureStats.selectedMaxDimension,textureStats.plannedPayloadBytes,textureStats.plannedAllocationBytes,effectiveBudget);
        spdlog::info("[SceneTextures] MASK images={} protectedCap={} ordinaryCap={}",
            textureStats.maskImageCount, textureMaskMaxDimension, cap);
        if (effectiveBudget < textureBudgetBytes) {
            spdlog::info("[SceneTextures] Unified budget limits textures configured={} available={} imageHeapAllowance={} effective={} selectedCap={}",
                textureBudgetBytes, sharedBudget.availableBytes, heapOverhead, effectiveBudget, cap);
        }
        return {};
    }

    void trackTexture(const ScenePathTraceMaterialTexture& texture)
    {
        textureStats.residentPayloadBytes += texture.byteSize;
        textureStats.residentAllocationBytes += texture.texture->allocationSize();
        ++textureStats.residentImageCount;
        uint64_t staging = stagingArena.allocatedBytes();
        for (const auto& batch : uploadBatches) { staging += batch->staging.allocatedBytes(); }
        textureStats.peakStagingBytes = std::max(textureStats.peakStagingBytes,staging);
    }

    Result<> buildMaterialTextures(Device& device, const scene::Scene& loadedScene,
        std::vector<uint32_t>& outTextureIndexMap, std::string& log)
    {
        auto result = beginMaterialTextureBuild(device,loadedScene,log);
        bool complete = false;
        while (result && !complete) {
            retireCompletedTextureUploads();
            if (uploadBatches.size() >= kMaxUploadBatchesInFlight) {
                UploadCPUTimer waitTimer{uploadStats.backpressureMs};
                result = uploadBatches.front()->timeline->wait(uploadBatches.front()->completionValue);
                continue;
            }
            if (shouldFlushBefore(nextMaterialTextureUploadByteSize(loadedScene),nextMaterialTextureUploadRegionCount(loadedScene))) {
                result = submitTextureUploads(device,*graphicsQueue,log); continue;
            }
            result = buildMaterialTextureStep(device,loadedScene,complete,log);
            if (result && textureDecodePending) {
                if (decodeWaitCpu && cpuTexturePrefetch) { cpuTexturePrefetch->wait(); }
                else if (ktxPrefetch) { ktxPrefetch->wait(); }
            }
            if (result && uploadBatchLimitReached()) { result = submitTextureUploads(device,*graphicsQueue,log); }
        }
        outTextureIndexMap = textureIndexMap;
        if (!result) {
            ktxPrefetch.reset();
            cpuTexturePrefetch.reset();
        }
        return result;
    }

    Result<> beginMaterialTextureBuild(
        Device& device,
        const scene::Scene& loadedScene,
        std::string& log)
    {
        textureLoadBegin = SceneResourceLogClock::now();
        lastUploadProgress = textureLoadBegin;
        ktxReader = std::make_unique<Ktx2MipReader>();
        decodedKtxScratch.clear();
        materialTextures.clear();
        materialTextureViews.clear();
        materialTextureCount = 0;
        textureIndexMap.assign(loadedScene.textures().size(), kInvalidMaterialTextureIndex);
        pendingTextures.clear();
        pendingTextureBytes = pendingTextureRegions = 0;
        asyncImageTextureIndexMap.assign(
            loadedScene.images().size(),
            kInvalidMaterialTextureIndex);
        asyncReferencedTextures = referencedMaterialTextures(loadedScene);
        asyncTextureCursor = 0;
        Result<> result = planTextureResources(device,loadedScene,log);
        if (!result) { return result; }

        std::vector<Ktx2PrefetchRequest> requests;
        prefetchedImages.assign(ktxImages.size(), false);
        std::vector<CPUMaterialTexturePrefetch::Request> cpuRequests;
        prefetchedCpuImages.assign(loadedScene.images().size(), false);
        // Admission follows logical texture order, so a later ready result can
        // never hold all credits ahead of an unscheduled earlier texture.
        for (size_t t = 0; t < loadedScene.textures().size(); ++t) {
            if (!asyncReferencedTextures[t]) { continue; }
            const auto image = loadedScene.textures()[t].imageIndex;
            if (image < 0 || size_t(image) >= loadedScene.images().size()) { continue; }
            if (size_t(image) < ktxImages.size() && ktxImages[image]) {
                if (prefetchedImages[image]) { continue; }
                if (Ktx2TexturePrefetch::requiredBytes(*ktxImages[image], ktxFirstMips[image]) > kTexturePrefetchBytes) { continue; }
                prefetchedImages[image] = true;
                requests.push_back({*ktxImages[image], ktxFirstMips[image]});
            } else if (!prefetchedCpuImages[image]) {
                const auto& img = loadedScene.images()[size_t(image)];
                if (!img.decodedMips.empty() || img.decodeAttempted) { continue; }
                const bool hasEncoded = !img.encodedData.empty();
                const bool hasFileUri = !img.uri.empty() && img.uri.rfind("data:", 0) != 0;
                if (!hasEncoded && !hasFileUri) { continue; }
                CPUMaterialTexturePrefetch::Request req;
                req.label = loadedScene.textures()[t].name.empty() ? img.name : loadedScene.textures()[t].name;
                if (hasEncoded) {
                    req.encodedData = &img.encodedData;
                } else {
                    req.filePath = io::pathFromUtf8(img.uri);
                    if (req.filePath.is_relative()) {
                        req.filePath = loadedScene.filename().parent_path() / req.filePath;
                    }
                }
                prefetchedCpuImages[image] = true;
                cpuRequests.push_back(std::move(req));
            }
        }
        ktxPrefetch = std::make_unique<Ktx2TexturePrefetch>(std::move(requests), textureLoadWorkers, kTexturePrefetchBytes);
        const uint32_t cpuDecodeWorkers = std::clamp<uint32_t>(std::max<uint32_t>(textureLoadWorkers, std::thread::hardware_concurrency()), 1u, 8u);
        cpuTexturePrefetch = cpuRequests.empty()
            ? nullptr
            : std::make_unique<CPUMaterialTexturePrefetch>(std::move(cpuRequests), cpuDecodeWorkers);

        const uint8_t fallbackPixels[4] = {255, 255, 255, 255};
        ScenePathTraceMaterialTexture fallbackTexture;
        result = createMaterialTexture(
            device,
            stagingArena,
            fallbackPixels,
            1,
            1,
            "fallback",
            fallbackTexture,
            log);
        if (!result) {
            return result;
        }
        trackTexture(fallbackTexture);
        pendingTextures.push_back(0);
        pendingTextureBytes += fallbackTexture.uploadAllocationSize;
        pendingTextureRegions += fallbackTexture.mipUploads.size();
        materialTextures.push_back(std::move(fallbackTexture));
        return {};
    }

    Result<> buildMaterialTextureStep(
        Device& device,
        const scene::Scene& loadedScene,
        bool& complete,
        std::string& log)
    {
        complete = false;
        textureDecodePending = false;
        decodeWaitCpu = false;
        if (asyncTextureCursor < loadedScene.textures().size()) {
            const uint32_t textureIndex = static_cast<uint32_t>(asyncTextureCursor++);
            const scene::RenderTexture& logicalTexture = loadedScene.textures()[textureIndex];
            if (textureIndex >= asyncReferencedTextures.size() ||
                !asyncReferencedTextures[textureIndex]) {
                return {};
            }
            if (logicalTexture.imageIndex >= 0 &&
                static_cast<size_t>(logicalTexture.imageIndex) < asyncImageTextureIndexMap.size()) {
                const uint32_t existingIndex =
                    asyncImageTextureIndexMap[static_cast<size_t>(logicalTexture.imageIndex)];
                if (existingIndex != kInvalidMaterialTextureIndex) {
                    textureIndexMap[textureIndex] = existingIndex;
                    return {};
                }
            }
            if (device.capabilities().maxBindlessSampledImages != 0 &&
                materialTextures.size() + 32 >= device.capabilities().maxBindlessSampledImages) {
                log = "ScenePathTracePass exceeded the material texture descriptor limit";
                return makeError(Error::Unsupported);
            }

            ScenePathTraceMaterialTexture materialTexture;
            Result<> result;
            const size_t imageIndex = logicalTexture.imageIndex < 0 ? SIZE_MAX : size_t(logicalTexture.imageIndex);
            if (imageIndex < ktxImages.size() && ktxImages[imageIndex]) {
                const Ktx2PrefetchResult* prefetched = nullptr;
                if (prefetchedImages[imageIndex]) {
                    prefetched = ktxPrefetch->front();
                    if (!prefetched) {
                        --asyncTextureCursor;
                        textureDecodePending = true;
                        if (!decodeWaitBegin) { decodeWaitBegin = SceneResourceLogClock::now(); }
                        return {};
                    }
                    if (decodeWaitBegin) {
                        uploadStats.decodeWaitMs += sceneResourceElapsedMilliseconds(*decodeWaitBegin);
                        decodeWaitBegin.reset();
                    }
                    if (!prefetched->error.empty()) {
                        log = prefetched->error;
                        ktxPrefetch.reset();
                        return makeError(Error::Failure);
                    }
                }
                SceneTextureLoadTiming timing;
                const auto before = ktxReader->stats();
                result = createKtxMaterialTexture(device,stagingArena,*ktxReader,decodedKtxScratch,timing,*ktxImages[imageIndex],
                    ktxFirstMips[imageIndex],materialTexture,log,prefetched);
                auto delta = prefetched ? prefetched->stats : ktxReader->stats();
                if (!prefetched) {
                    delta.fileOpens -= before.fileOpens; delta.decodedMips -= before.decodedMips;
                    delta.storedBytes -= before.storedBytes; delta.decodedBytes -= before.decodedBytes;
                    delta.decoderCreations -= before.decoderCreations; delta.openMs -= before.openMs;
                    delta.readMs -= before.readMs; delta.decodeMs -= before.decodeMs;
                }
                auto& stats = uploadStats.ktx;
                stats.fileOpens += delta.fileOpens; stats.decodedMips += delta.decodedMips;
                stats.storedBytes += delta.storedBytes; stats.decodedBytes += delta.decodedBytes;
                stats.decoderCreations += delta.decoderCreations; stats.openMs += delta.openMs;
                stats.readMs += delta.readMs; stats.decodeMs += delta.decodeMs;
                if (prefetched) {
                    uploadStats.prefetch = ktxPrefetch->stats();
                    ktxPrefetch->pop();
                }
                uploadStats.textureBuildMs += timing.totalMs;
                uploadStats.imageCreateMs += timing.imageCreateMs;
                uploadStats.stagingMs += timing.stagingMs;
                uploadStats.stagingCopyMs += timing.copyMs;
                uploadStats.stagingFlushMs += timing.flushMs;
                auto& slowest = uploadStats.slowestTextures;
                slowest.push_back(std::move(timing));
                std::sort(slowest.begin(), slowest.end(), [](const auto& a, const auto& b) { return a.totalMs > b.totalMs; });
                if (slowest.size() > 5) { slowest.resize(5); }
            } else {
                if (imageIndex < prefetchedCpuImages.size() && prefetchedCpuImages[imageIndex] && cpuTexturePrefetch) {
                    const auto* prefetchedCpu = cpuTexturePrefetch->front();
                    if (!prefetchedCpu) {
                        --asyncTextureCursor;
                        textureDecodePending = true;
                        decodeWaitCpu = true;
                        if (!decodeWaitBegin) { decodeWaitBegin = SceneResourceLogClock::now(); }
                        return {};
                    }
                    if (decodeWaitBegin) {
                        uploadStats.decodeWaitMs += sceneResourceElapsedMilliseconds(*decodeWaitBegin);
                        decodeWaitBegin.reset();
                    }
                    if (!prefetchedCpu->warning.empty()) {
                        appendScenePathTraceWarning(log, prefetchedCpu->warning);
                    }
                    if (!prefetchedCpu->ok || prefetchedCpu->mips.empty()) {
                        cpuTexturePrefetch->pop();
                        return {};
                    }
                    std::optional<ColorPrimaries> resolvedPrimaries;
                    std::vector<scene::RenderImage::Mip> transformedMips;
                    std::vector<uint8_t> transformedBase;
                    const std::vector<scene::RenderImage::Mip>* mipsToUpload = &prefetchedCpu->mips;
                    if (prefetchedCpu->format == Format::RGBA32Sfloat) {
                        if (!resolveExrMaterialTextureColor(
                                loadedScene, imageIndex, prefetchedCpu->label, prefetchedCpu->exrMetadata,
                                nullptr, prefetchedCpu->width, prefetchedCpu->height, &prefetchedCpu->mips,
                                resolvedPrimaries, transformedMips, transformedBase, log)) {
                            cpuTexturePrefetch->pop();
                            return {};
                        }
                        if (!transformedMips.empty()) { mipsToUpload = &transformedMips; }
                    }
                    result = createMaterialTexture(device, stagingArena, nullptr,
                        prefetchedCpu->width, prefetchedCpu->height, prefetchedCpu->label,
                        materialTexture, log, mipsToUpload, prefetchedCpu->format);
                    if (result) { materialTexture.exrResolvedPrimaries = resolvedPrimaries; }
                    cpuTexturePrefetch->pop();
                } else {
                    DecodedMaterialTexture decodedTexture;
                    if (!decodeSceneTexture(loadedScene,textureIndex,decodedTexture,log) ||
                        (decodedTexture.pixels.empty() && decodedTexture.preparedMips == nullptr)) { return {}; }
                    std::optional<ColorPrimaries> resolvedPrimaries;
                    std::vector<scene::RenderImage::Mip> transformedMips;
                    std::vector<uint8_t> transformedBase;
                    const std::vector<scene::RenderImage::Mip>* mipsToUpload = decodedTexture.preparedMips;
                    const uint8_t* pixelsToUpload = decodedTexture.pixels.empty() ? nullptr : decodedTexture.pixels.data();
                    if (decodedTexture.format == Format::RGBA32Sfloat) {
                        if (!resolveExrMaterialTextureColor(
                                loadedScene, imageIndex, decodedTexture.label, decodedTexture.exrMetadata,
                                pixelsToUpload, decodedTexture.width, decodedTexture.height, mipsToUpload,
                                resolvedPrimaries, transformedMips, transformedBase, log)) {
                            return {};
                        }
                        if (!transformedMips.empty()) { mipsToUpload = &transformedMips; }
                        else if (!transformedBase.empty()) { pixelsToUpload = transformedBase.data(); }
                    }
                    result = createMaterialTexture(device,stagingArena,pixelsToUpload,
                        decodedTexture.width,decodedTexture.height,decodedTexture.label,materialTexture,log,
                        mipsToUpload, decodedTexture.format);
                    if (result) { materialTexture.exrResolvedPrimaries = resolvedPrimaries; }
                }
            }
            if (!result) { ktxPrefetch.reset(); cpuTexturePrefetch.reset(); return result; }
            if (materialTexture.texture->allocationSize() > textureBudgetBytes -
                std::min(textureStats.residentAllocationBytes,textureBudgetBytes)) {
                log = "Material texture allocation exceeds budget";
                ktxPrefetch.reset();
                cpuTexturePrefetch.reset();
                return makeError(Error::OutOfMemory);
            }
            trackTexture(materialTexture);
            const uint32_t materialTextureIndex = static_cast<uint32_t>(materialTextures.size());
            textureIndexMap[textureIndex] = materialTextureIndex;
            if (logicalTexture.imageIndex >= 0 &&
                static_cast<size_t>(logicalTexture.imageIndex) < asyncImageTextureIndexMap.size()) {
                asyncImageTextureIndexMap[static_cast<size_t>(logicalTexture.imageIndex)] =
                    materialTextureIndex;
            }
            pendingTextures.push_back(materialTextureIndex);
            pendingTextureBytes += materialTexture.uploadAllocationSize;
            pendingTextureRegions += materialTexture.mipUploads.size();
            materialTextures.push_back(std::move(materialTexture));
            return {};
        }

        TextureView* fallbackView = materialTextures.front().view.get();
        if (fallbackView == nullptr) {
            return makeError(Error::Failure);
        }
        materialTextureViews.assign(materialTextures.size(),fallbackView);
        for (uint32_t textureIndex = 0; textureIndex < materialTextures.size(); ++textureIndex) {
            if (materialTextures[textureIndex].view == nullptr) {
                return makeError(Error::Failure);
            }
            materialTextureViews[textureIndex] = materialTextures[textureIndex].view.get();
        }
        materialTextureCount = static_cast<uint32_t>(materialTextures.size());
        ktxPrefetch.reset();
        cpuTexturePrefetch.reset();
        initializeTextureStreaming();
        complete = true;
        return {};
    }

    Result<> recordTextureCopies(CommandBuffer& commandBuffer, ScenePathTraceMaterialTexture& texture)
    {
        if (texture.uploaded) {
            return {};
        }
        if (texture.mipUploads.empty() || texture.texture == nullptr || texture.uploadBuffer == nullptr) {
            return makeError(Error::InvalidArgument);
        }

        const size_t mipCount = texture.mipUploads.size();
        if (mergeMipCopies && mipCount > 1) {
            std::array<BufferTextureRegion, 16> inlineRegions{};
            std::vector<BufferTextureRegion> heapRegions;
            BufferTextureRegion* regions = inlineRegions.data();
            if (mipCount > inlineRegions.size()) {
                heapRegions.resize(mipCount);
                regions = heapRegions.data();
            }
            for (uint32_t mipIndex = 0; mipIndex < mipCount; ++mipIndex) {
                const ScenePathTraceTextureMipUpload& upload = texture.mipUploads[mipIndex];
                if (upload.width == 0 || upload.height == 0) {
                    return makeError(Error::InvalidArgument);
                }
                auto bufferSlice = texture.uploadBuffer->slice({texture.uploadBufferOffset + upload.bufferOffset});
                if (!bufferSlice) {
                    return std::unexpected(bufferSlice.error());
                }
                regions[mipIndex] = BufferTextureRegion{
                    .texture = texture.texture.get(),
                    .buffer = *bufferSlice,
                    .width = upload.width,
                    .height = upload.height,
                    .depth = 1,
                    .mipLevel = mipIndex,
                    .baseLayer = 0,
                };
            }
            if (auto commandResult = commandBuffer.copyBufferToTextureRegions({regions, mipCount}); !commandResult) {
                return commandResult;
            }
            ++uploadStats.textureCopyCommands;
            uploadStats.textureCopyRegions += mipCount;
        } else {
            for (uint32_t mipIndex = 0; mipIndex < mipCount; ++mipIndex) {
                const ScenePathTraceTextureMipUpload& upload = texture.mipUploads[mipIndex];
                if (upload.width == 0 || upload.height == 0) {
                    return makeError(Error::InvalidArgument);
                }
                if (auto commandResult = texture.uploadBuffer->slice({texture.uploadBufferOffset + upload.bufferOffset}).and_then([&](const auto& bufferSlice) {
                    return commandBuffer.copyBufferToTexture(BufferTextureRegion{
                        .texture = texture.texture.get(),
                        .buffer = bufferSlice,
                        .width = upload.width,
                        .height = upload.height,
                        .depth = 1,
                        .mipLevel = mipIndex,
                        .baseLayer = 0,
                    });
                }); !commandResult) {
                    return commandResult;
                }
                ++uploadStats.textureCopyCommands;
                ++uploadStats.textureCopyRegions;
            }
        }

        texture.uploaded = true;
        return {};
    }

    Result<> uploadTexture(CommandBuffer& commandBuffer, ScenePathTraceMaterialTexture& texture)
    {
        if (texture.uploaded) {
            return {};
        }
        if (texture.mipUploads.empty() || texture.texture == nullptr) {
            return makeError(Error::InvalidArgument);
        }

        TextureBarrierDesc toTransfer{
            .texture = texture.texture.get(),
            .oldLayout = textureLayoutForResourceState(texture.state),
            .newLayout = TextureLayout::TransferDestination,
            .before = resourceSyncScope(texture.state, PipelineStageBits::AllCommands),
            .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .range = {.baseMip = 0, .mipCount = texture.mipCount, .baseLayer = 0, .layerCount = 1},
        };
        if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
            .textures = {&toTransfer, 1},
        }); !commandResult) { return commandResult; }
        ++uploadStats.barrierCommands;
        texture.state = ResourceState::TransferDestination;
        return recordTextureCopies(commandBuffer, texture);
    }

    Result<> transitionUploadsForRendering(CommandBuffer& commandBuffer)
    {
        std::vector<TextureBarrierDesc> textureBarriers;
        textureBarriers.reserve(pendingTextures.size());
        for (const auto index : pendingTextures) {
            auto& texture = materialTextures[index];
            if (texture.texture == nullptr || texture.state != ResourceState::TransferDestination) {
                continue;
            }
            textureBarriers.push_back(TextureBarrierDesc{
                .texture = texture.texture.get(),
                .oldLayout = TextureLayout::TransferDestination,
                .newLayout = TextureLayout::ShaderRead,
                .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
                .range = {.baseMip = 0, .mipCount = texture.mipCount, .baseLayer = 0, .layerCount = 1},
            });
        }

        std::vector<BufferBarrierDesc> bufferBarriers;
        bufferBarriers.reserve(bufferUploads.size());
        for (const ScenePathTraceBufferUpload& upload : bufferUploads) {
            bufferBarriers.push_back(BufferBarrierDesc{
                .buffer = upload.destination,
                .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                .range = {.offset = 0, .size = upload.byteSize},
            });
        }
        if (!textureBarriers.empty() || !bufferBarriers.empty()) {
            if (auto commandResult = commandBuffer.synchronize(BarrierDesc{
                .buffers = bufferBarriers,
                .textures = textureBarriers,
            }); !commandResult) { return commandResult; }
            ++uploadStats.barrierCommands;
            for (const auto index : pendingTextures) {
                auto& texture = materialTextures[index];
                if (texture.texture != nullptr && texture.state == ResourceState::TransferDestination) {
                    texture.state = ResourceState::ShaderRead;
                }
            }
        }
        return {};
    }

    Result<> uploadMaterialTextures(CommandBuffer& commandBuffer)
    {
        if (!uploadBatches.empty()) {
            (void)commandBuffer;
            retireCompletedTextureUploads();
            return {};
        }
        if (materialTextures.empty()) {
            return makeError(Error::InvalidArgument);
        }

        for (ScenePathTraceMaterialTexture& texture : materialTextures) {
            Result<> result = uploadTexture(commandBuffer, texture);
            if (!result) {
                return result;
            }
        }
        return {};
    }

    void resetGpuBuffers()
    {
        resetTextureStreaming();
        waitForTextureUploads();
        uploadBatches.clear();
        freeUploadBatches.clear();
        bufferUploads.clear();
        stagingArena.clear();
        materialBuffer.reset();
        materialBinding.reset();
        pendingMaterialGeneration.reset();
        pendingMaterialValues.reset();
        pendingValueBuffer.reset();
        materialTextures.clear();
        materialTextureViews.clear();
        materialTextureCount = 0;
    }

    void clear()
    {
        ktxPrefetch.reset();
        cpuTexturePrefetch.reset();
        prefetchedImages.clear();
        prefetchedCpuImages.clear();
        textureDecodePending = false;
        decodeWaitCpu = false;
        decodeWaitBegin.reset();
        resetGpuBuffers();
        ktxImages.clear();
        ktxFirstMips.clear();
        ktxReader.reset();
        decodedKtxScratch = {};
        textureStats = {};
        waveHistogramStats = {};
        diagnosticWaveHistogram = false;
        drawBounds = scene::Bounds{};
        scenePath.clear();
        prepared = false;
        uploadStats = {};
        copyCompletionSamplesMs.clear();
        acquireCompletionSamplesMs.clear();
        firstBatchSubmittedAt.reset();
        uploadProfileReported = false;
        backpressureBegin.reset();
        pendingTextures.clear();
        pendingTextureBytes = pendingTextureRegions = 0;
        asyncPrepareStage = AsyncPrepareStage::Idle;
        partialUploadResumeStage = AsyncPrepareStage::Idle;
        asyncScene = nullptr;
        asyncScenePath.clear();
        sourceResourceIdentity = 0;
        sourceStructuralRevision = 0;
        sourceGeometryTransformRevision = 0;
        sourceVisibilityRevision = 0;
        sourceMaterialRevision = 0;
        sourceMaterialResourceLayout.clear();
        asyncSourceResourceIdentity = 0;
        asyncSourceStructuralRevision = 0;
        asyncSourceGeometryTransformRevision = 0;
        asyncSourceVisibilityRevision = 0;
        asyncSourceMaterialRevision = 0;
        asyncGpuScene = ScenePathTraceGPUScene{};
        asyncReferencedTextures.clear();
        asyncBufferStep = 0;
    }

    bool valid() const
    {
        return prepared &&
            drawBounds.valid &&
            materialBinding != nullptr && materialBinding->buffer() != nullptr &&
            !materialTextures.empty() &&
            !materialTextureViews.empty() && materialTextureViews[0] != nullptr;
    }

    bool sourceTopologyMatches(const scene::Scene& sourceScene) const
    {
        return sourceResourceIdentity == sourceScene.resourceIdentity() &&
            (sourceMaterialRevision == sourceScene.materialRevision() ||
             sourceScene.onlyMaterialParametersChangedSince(sourceMaterialRevision) ||
             sourceMaterialResourceLayout == materialResourceLayout(sourceScene));
    }

    bool textureSettingsMatch(const RenderGraphProperties& properties) const
    {
        uint64_t requestedByteLimit = kDefaultUploadBatchByteLimit;
        uint32_t requestedRegionLimit = kDefaultUploadBatchRegionLimit;
        bool requestedMergeMipCopies = true;
        std::string ignoredLog;
        if (!parseUploadBatchConfig(properties, requestedByteLimit, requestedRegionLimit, requestedMergeMipCopies, ignoredLog)) {
            return false;
        }
        return textureRefineDimension == uint32_t(std::clamp(properties.value("materialTextureRefineDimension",512),1,4096)) &&
            textureColdFrames == uint32_t(std::clamp(properties.value("materialTextureColdFrames",180),2,36000)) &&
            textureMaskMaxDimension == uint32_t(std::clamp(properties.value("materialTextureMaskMaxDimension",0),0,32768)) &&
            textureMaxDimension == uint32_t(std::clamp(properties.value("materialTextureMaxDimension",512),1,32768)) &&
            textureBudgetBytes == uint64_t(std::clamp(properties.value("materialTextureBudgetMiB",2048),1,65536)) * 1024 * 1024 &&
            diagnosticWaveHistogram == properties.value("diagnosticTextureFeedbackWaveHistogram", false) &&
            uploadBatchByteLimit == requestedByteLimit &&
            uploadBatchRegionLimit == requestedRegionLimit &&
            mergeMipCopies == requestedMergeMipCopies;
    }

    void stampSource(const scene::Scene& sourceScene)
    {
        sourceResourceIdentity = sourceScene.resourceIdentity();
        sourceStructuralRevision =
            sourceScene.sceneGraph().structuralRevision();
        sourceGeometryTransformRevision = sourceScene.geometryTransformRevision();
        sourceVisibilityRevision = sourceScene.visibilityRevision();
        sourceMaterialRevision = sourceScene.materialRevision();
        sourceMaterialResourceLayout = materialResourceLayout(sourceScene);
    }

    Device* device = nullptr;
    Queue* graphicsQueue = nullptr;
    scene::Bounds drawBounds;
    std::filesystem::path scenePath;
    bool prepared = false;
    uint64_t revision = 0;
    uint64_t sourceResourceIdentity = 0;
    uint64_t sourceStructuralRevision = 0;
    uint64_t sourceGeometryTransformRevision = 0;
    uint64_t sourceVisibilityRevision = 0;
    uint64_t sourceMaterialRevision = 0;
    std::vector<MaterialResourceLayout> sourceMaterialResourceLayout;
    std::unique_ptr<Buffer> materialBuffer;
    std::shared_ptr<MaterialBindingGeneration> materialBinding;
    std::shared_ptr<const MaterialGeneration> pendingMaterialGeneration;
    std::shared_ptr<const MaterialValueProgramSet> pendingMaterialValues;
    std::unique_ptr<Buffer> pendingValueBuffer;
    SceneUploadStagingArena stagingArena;
    std::vector<ScenePathTraceBufferUpload> bufferUploads;
    std::vector<ScenePathTraceMaterialTexture> materialTextures;
    std::vector<uint32_t> pendingTextures;
    uint64_t pendingTextureBytes = 0, pendingTextureRegions = 0;
    std::vector<uint32_t> textureIndexMap;
    std::vector<uint32_t> asyncImageTextureIndexMap;
    std::vector<bool> asyncReferencedTextures;
    size_t asyncTextureCursor = 0;
    std::vector<TextureView*> materialTextureViews;
    std::vector<std::optional<Ktx2TextureInfo>> ktxImages;
    std::vector<uint32_t> ktxFirstMips;
    std::unique_ptr<Ktx2MipReader> ktxReader;
    static constexpr uint64_t kTexturePrefetchBytes = 64ull * 1024 * 1024;
    uint32_t textureLoadWorkers = 4;
    std::unique_ptr<Ktx2TexturePrefetch> ktxPrefetch;
    std::unique_ptr<CPUMaterialTexturePrefetch> cpuTexturePrefetch;
    std::vector<bool> prefetchedImages;
    std::vector<bool> prefetchedCpuImages;
    bool textureDecodePending = false;
    bool decodeWaitCpu = false;
    std::optional<SceneResourceLogClock::time_point> decodeWaitBegin;
    std::vector<uint8_t> decodedKtxScratch;
    SceneResourceLogClock::time_point textureLoadBegin{}, lastUploadProgress{};
    std::optional<SceneResourceLogClock::time_point> firstBatchSubmittedAt;
    std::optional<SceneResourceLogClock::time_point> backpressureBegin;
    SceneResourceLogClock::time_point finalWaitBegin{};
    bool uploadProfileReported = false;
    uint64_t uploadBatchByteLimit = kDefaultUploadBatchByteLimit;
    uint32_t uploadBatchRegionLimit = kDefaultUploadBatchRegionLimit;
    bool mergeMipCopies = true;
    uint64_t textureBudgetBytes = 2048ull * 1024 * 1024;
    uint32_t textureMaxDimension = 512;
    uint32_t textureMaskMaxDimension = 0;
    uint32_t textureRefineDimension = 512, textureColdFrames = 180;
    bool diagnosticWaveHistogram = false;
    SceneTextureStats textureStats;
    TextureFeedbackWaveHistogramStats waveHistogramStats;
    uint32_t materialTextureCount = 0;
    std::deque<std::unique_ptr<UploadBatch>> uploadBatches;
    std::vector<std::unique_ptr<UploadBatch>> freeUploadBatches;
    std::vector<double> copyCompletionSamplesMs;
    std::vector<double> acquireCompletionSamplesMs;
    SceneUploadStats uploadStats;
    AsyncPrepareStage asyncPrepareStage = AsyncPrepareStage::Idle;
    AsyncPrepareStage partialUploadResumeStage = AsyncPrepareStage::Idle;
    const scene::Scene* asyncScene = nullptr;
    std::filesystem::path asyncScenePath;
    uint64_t asyncSourceResourceIdentity = 0;
    uint64_t asyncSourceStructuralRevision = 0;
    uint64_t asyncSourceGeometryTransformRevision = 0;
    uint64_t asyncSourceVisibilityRevision = 0;
    uint64_t asyncSourceMaterialRevision = 0;
    ScenePathTraceGPUScene asyncGpuScene;
    uint32_t asyncBufferStep = 0;
};
ScenePathTraceResources::ScenePathTraceResources() :
    impl_(std::make_shared<Impl>())
{
}

ScenePathTraceResources::~ScenePathTraceResources() = default;

ScenePathTraceResources::ScenePathTraceResources(ScenePathTraceResources&&) noexcept = default;

ScenePathTraceResources& ScenePathTraceResources::operator=(ScenePathTraceResources&&) noexcept = default;

Result<> ScenePathTraceResources::prepare(
    Device& device, Queue& graphicsQueue, const RenderGraphProperties& properties,
    const scene::Scene* runtimeScene, std::string& log)
{
    if (!runtimeScene) { log = "Scene preparation requires a runtime scene"; return makeError(Error::InvalidArgument); }
    auto result = beginPrepareAsync(device, graphicsQueue, properties, *runtimeScene, log);
    bool complete = false;
    scene::SceneLoadProgress progress;
    while (result && !complete) {
        result = pumpPrepareAsync(std::numeric_limits<double>::max(), progress, log)
            .transform([&](bool value) { complete = value; });
        if (result && !complete) { std::this_thread::yield(); }
    }
    return result;
}

Result<> ScenePathTraceResources::beginPrepareAsync(
    Device& device,
    Queue& graphicsQueue,
    const RenderGraphProperties& properties,
    const scene::Scene& runtimeScene,
    std::string& log)
{
    const std::filesystem::path path = runtimeScene.filename();
    const scene::Scene* boundScene = &runtimeScene;
    if (!boundScene->valid() || !boundScene->bounds().valid) {
        log = "Asynchronous scene preparation requires a matching valid runtime scene";
        return makeError(Error::InvalidArgument);
    }
    uint64_t requestedByteLimit = kDefaultUploadBatchByteLimit;
    uint32_t requestedRegionLimit = kDefaultUploadBatchRegionLimit;
    bool requestedMergeMipCopies = true;
    if (auto configResult = parseUploadBatchConfig(properties, requestedByteLimit, requestedRegionLimit, requestedMergeMipCopies, log); !configResult) {
        return configResult;
    }
    if (impl_->valid() &&
        impl_->scenePath == path && impl_->textureSettingsMatch(properties) &&
        impl_->sourceTopologyMatches(*boundScene)) {
        return syncRuntimeScene(boundScene, log);
    }

    impl_->clear();
    impl_->device = &device;
    impl_->graphicsQueue = &graphicsQueue;
    impl_->asyncScene = boundScene;
    impl_->uploadBatchByteLimit = requestedByteLimit;
    impl_->uploadBatchRegionLimit = requestedRegionLimit;
    impl_->mergeMipCopies = requestedMergeMipCopies;
    impl_->stagingArena.setPageByteSize(requestedByteLimit);
    impl_->uploadStats.configuredBatchByteLimit = requestedByteLimit;
    impl_->uploadStats.configuredBatchRegionLimit = requestedRegionLimit;
    impl_->uploadStats.mergedMipCopies = requestedMergeMipCopies;
    impl_->textureBudgetBytes = uint64_t(std::clamp(properties.value("materialTextureBudgetMiB",2048),1,65536)) * 1024 * 1024;
    impl_->textureMaxDimension = uint32_t(std::clamp(properties.value("materialTextureMaxDimension",512),1,32768));
    impl_->textureMaskMaxDimension = uint32_t(std::clamp(properties.value("materialTextureMaskMaxDimension",0),0,32768));
    impl_->textureRefineDimension = uint32_t(std::clamp(properties.value("materialTextureRefineDimension",512),1,4096));
    impl_->textureColdFrames = uint32_t(std::clamp(properties.value("materialTextureColdFrames",180),2,36000));
    impl_->textureLoadWorkers = uint32_t(std::clamp(properties.value("materialTextureLoadWorkers",4),1,8));
    impl_->diagnosticWaveHistogram = properties.value("diagnosticTextureFeedbackWaveHistogram", false);
    impl_->asyncScenePath = path;
    impl_->asyncSourceResourceIdentity = boundScene->resourceIdentity();
    impl_->asyncSourceStructuralRevision =
        boundScene->sceneGraph().structuralRevision();
    impl_->asyncSourceGeometryTransformRevision = boundScene->geometryTransformRevision();
    impl_->asyncSourceVisibilityRevision = boundScene->visibilityRevision();
    impl_->asyncSourceMaterialRevision = boundScene->materialRevision();
    impl_->sourceMaterialResourceLayout = materialResourceLayout(*boundScene);
    if (!MaterialValueProgramSet::create(boundScene->materials(), log)) {
        impl_->asyncPrepareStage = Impl::AsyncPrepareStage::Failed;
        return makeError(Error::InvalidArgument);
    }
    Result<> result = impl_->beginMaterialTextureBuild(device, *boundScene, log);
    if (!result) {
        impl_->asyncPrepareStage = Impl::AsyncPrepareStage::Failed;
        return result;
    }
    impl_->asyncPrepareStage = Impl::AsyncPrepareStage::MaterialTextures;
    return {};
}

Result<bool> ScenePathTraceResources::pumpPrepareAsync(
    double budgetMilliseconds,
    scene::SceneLoadProgress& progress,
    std::string& log)
{
    bool complete{};
    complete = false;
    progress.status = scene::SceneLoadStatus::Running;
    if (impl_->asyncPrepareStage == Impl::AsyncPrepareStage::Ready || impl_->valid()) {
        complete = true;
        progress.status = scene::SceneLoadStatus::Succeeded;
        progress.phase = scene::SceneLoadPhase::Completed;
        progress.fraction = 1.0f;
        return complete;
    }
    if (impl_->asyncPrepareStage == Impl::AsyncPrepareStage::Idle ||
        impl_->asyncPrepareStage == Impl::AsyncPrepareStage::Failed ||
        impl_->device == nullptr ||
        impl_->graphicsQueue == nullptr ||
        impl_->asyncScene == nullptr) {
        progress.status = scene::SceneLoadStatus::Failed;
        progress.phase = scene::SceneLoadPhase::Failed;
        progress.error = log.empty() ? "Scene resource preparation is not active" : log;
        return makeError(Error::InvalidArgument);
    }
    if (impl_->asyncScene->resourceIdentity() !=
            impl_->asyncSourceResourceIdentity ||
        impl_->asyncScene->sceneGraph().structuralRevision() !=
            impl_->asyncSourceStructuralRevision ||
        impl_->asyncScene->visibilityRevision() !=
            impl_->asyncSourceVisibilityRevision ||
        impl_->asyncScene->materialRevision() != impl_->asyncSourceMaterialRevision) {
        log = "Scene topology or materials changed during asynchronous resource preparation.";
        impl_->abortAsyncPrepare();
        progress.status = scene::SceneLoadStatus::Failed;
        progress.phase = scene::SceneLoadPhase::Failed;
        progress.error = log;
        return makeError(Error::InvalidArgument);
    }

    const auto begin = SceneResourceLogClock::now();
    struct PumpStepTimer {
        double& maxMs;
        SceneResourceLogClock::time_point start;
        ~PumpStepTimer() { maxMs = std::max(maxMs, sceneResourceElapsedMilliseconds(start)); }
    } pumpStepTimer{impl_->uploadStats.maxPumpStepMs, begin};
    const double budget = std::max(budgetMilliseconds, 0.1);
    Result<> result;
    while (sceneResourceElapsedMilliseconds(begin) < budget) {
        impl_->retireCompletedTextureUploads();
        if (impl_->backpressureBegin && impl_->uploadBatches.size() < Impl::kMaxUploadBatchesInFlight) {
            impl_->uploadStats.backpressureMs += sceneResourceElapsedMilliseconds(*impl_->backpressureBegin);
            impl_->backpressureBegin.reset();
        }
        switch (impl_->asyncPrepareStage) {
        case Impl::AsyncPrepareStage::MaterialTextures: {
            if (impl_->uploadBatches.size() >= Impl::kMaxUploadBatchesInFlight) {
                if (!impl_->backpressureBegin) { impl_->backpressureBegin = SceneResourceLogClock::now(); }
                return complete;
            }
            const uint64_t nextUploadBytes =
                impl_->nextMaterialTextureUploadByteSize(*impl_->asyncScene);
            const uint32_t nextUploadRegions =
                impl_->nextMaterialTextureUploadRegionCount(*impl_->asyncScene);
            if (impl_->shouldFlushBefore(nextUploadBytes, nextUploadRegions)) {
                impl_->partialUploadResumeStage = Impl::AsyncPrepareStage::MaterialTextures;
                impl_->asyncPrepareStage = Impl::AsyncPrepareStage::SubmitPartialUploads;
                continue;
            }
            bool texturesComplete = false;
            result = impl_->buildMaterialTextureStep(
                *impl_->device,
                *impl_->asyncScene,
                texturesComplete,
                log);
            if (!result) {
                impl_->abortAsyncPrepare();
                return result.transform([&] { return std::move(complete); });
            }
            progress.phase = scene::SceneLoadPhase::GPUUpload;
            if (impl_->textureDecodePending) {
                if (budget >= 10.0 && impl_->decodeWaitCpu && impl_->cpuTexturePrefetch) {
                    const double remaining = budget - sceneResourceElapsedMilliseconds(begin);
                    if (remaining > 1.0) {
                        impl_->cpuTexturePrefetch->waitFor(std::chrono::duration<double, std::milli>(remaining));
                        continue;
                    }
                }
                return complete;
            }
            progress.completedUnits = impl_->asyncTextureCursor;
            progress.totalUnits = impl_->asyncScene->textures().size();
            progress.fraction = 0.65f + 0.10f * static_cast<float>(impl_->asyncTextureCursor) /
                static_cast<float>(std::max<size_t>(impl_->asyncScene->textures().size(), 1u));
            if (texturesComplete) {
                impl_->partialUploadResumeStage = Impl::AsyncPrepareStage::GPUPayload;
                impl_->asyncPrepareStage = impl_->pendingUploadByteSize() > 0
                    ? Impl::AsyncPrepareStage::SubmitPartialUploads
                    : Impl::AsyncPrepareStage::GPUPayload;
            } else if (impl_->uploadBatchLimitReached()) {
                impl_->partialUploadResumeStage = Impl::AsyncPrepareStage::MaterialTextures;
                impl_->asyncPrepareStage = Impl::AsyncPrepareStage::SubmitPartialUploads;
            }
            continue;
        }
        case Impl::AsyncPrepareStage::GPUPayload:
            impl_->asyncGpuScene.materials = buildGpuMaterials(*impl_->asyncScene,
                impl_->textureIndexMap, log);
            result = buildGpuTerrainBindings(*impl_->asyncScene, impl_->textureIndexMap, impl_->materialTextures,
                impl_->asyncGpuScene.materials, impl_->asyncGpuScene.terrainLayers, log);
            if (!result) {
                impl_->abortAsyncPrepare();
                return result.transform([&] { return std::move(complete); });
            }
            {
                const auto formatFlags = buildTextureFormatFlags(impl_->materialTextures);
                result = buildMaterialValues(*impl_->device, *impl_->asyncScene,
                    impl_->pendingMaterialValues, impl_->pendingValueBuffer, log, nullptr,
                    impl_->textureIndexMap, formatFlags);
                if (!result) {
                    impl_->abortAsyncPrepare();
                    return result.transform([&] { return std::move(complete); });
                }
            }
            impl_->asyncBufferStep = 0;
            impl_->asyncPrepareStage = Impl::AsyncPrepareStage::Buffers;
            continue;
        case Impl::AsyncPrepareStage::Buffers: {
            if (impl_->uploadBatches.size() >= Impl::kMaxUploadBatchesInFlight) {
                return complete;
            }
            const void* data = nullptr;
            uint64_t byteSize = 0;
            uint32_t stride = 0;
            std::unique_ptr<Buffer>* destination = nullptr;
            const char* label = nullptr;
            std::vector<std::byte> combinedMaterialPayload;
            switch (impl_->asyncBufferStep) {
            case 0: {
                stampTextureFormats(impl_->asyncGpuScene.materials,impl_->materialTextures);
                std::string materialLog;
                impl_->pendingMaterialGeneration = MaterialGeneration::create(
                    impl_->asyncGpuScene.materials, impl_->asyncSourceMaterialRevision, materialLog, impl_->asyncScene->materials());
                if (!impl_->pendingMaterialGeneration) {
                    appendLogBlock(log, materialLog);
                    impl_->abortAsyncPrepare();
                    return makeError(Error::InvalidArgument);
                }
                const auto bytes = materialUploadBytes(*impl_->pendingMaterialGeneration,
                    impl_->asyncGpuScene.terrainLayers, combinedMaterialPayload);
                data = bytes.data();
                byteSize = bytes.size_bytes();
                stride = sizeof(ScenePathTraceGPUMaterial);
                destination = &impl_->materialBuffer;
                label = "ScenePathTracePass materials";
                break;
            }
            default:
                impl_->asyncPrepareStage = Impl::AsyncPrepareStage::SubmitUploads;
                continue;
            }
            if (impl_->shouldFlushBefore(byteSize, 1)) {
                impl_->partialUploadResumeStage = Impl::AsyncPrepareStage::Buffers;
                impl_->asyncPrepareStage = Impl::AsyncPrepareStage::SubmitPartialUploads;
                continue;
            }
            result = uploadStorageBuffer(
                *impl_->device,
                data,
                byteSize,
                stride,
                *destination,
                log,
                label,
                &impl_->bufferUploads,
                &impl_->stagingArena);
            if (!result) {
                impl_->abortAsyncPrepare();
                return result.transform([&] { return std::move(complete); });
            }
            ++impl_->asyncBufferStep;
            progress.phase = scene::SceneLoadPhase::GPUUpload;
            progress.fraction = 0.88f + 0.03f * static_cast<float>(impl_->asyncBufferStep);
            if (impl_->uploadBatchLimitReached()) {
                impl_->partialUploadResumeStage = Impl::AsyncPrepareStage::Buffers;
                impl_->asyncPrepareStage = Impl::AsyncPrepareStage::SubmitPartialUploads;
            }
            continue;
        }
        case Impl::AsyncPrepareStage::SubmitPartialUploads:
            if (impl_->uploadBatches.size() >= Impl::kMaxUploadBatchesInFlight) {
                return complete;
            }
            result = impl_->submitTextureUploads(
                *impl_->device,
                *impl_->graphicsQueue,
                log);
            if (!result) {
                impl_->abortAsyncPrepare();
                return result.transform([&] { return std::move(complete); });
            }
            progress.phase = scene::SceneLoadPhase::GPUUpload;
            impl_->asyncPrepareStage = impl_->partialUploadResumeStage;
            impl_->partialUploadResumeStage = Impl::AsyncPrepareStage::Idle;
            continue;
        case Impl::AsyncPrepareStage::SubmitUploads:
            if (impl_->uploadBatches.size() >= Impl::kMaxUploadBatchesInFlight) {
                return complete;
            }
            result = impl_->submitTextureUploads(
                *impl_->device,
                *impl_->graphicsQueue,
                log);
            if (!result) {
                impl_->abortAsyncPrepare();
                return result.transform([&] { return std::move(complete); });
            }
            impl_->asyncPrepareStage = Impl::AsyncPrepareStage::WaitForGPU;
            impl_->finalWaitBegin = SceneResourceLogClock::now();
            progress.phase = scene::SceneLoadPhase::AccelerationStructures;
            progress.fraction = 0.94f;
            if (budget >= 10.0) { continue; }
            return complete;
        case Impl::AsyncPrepareStage::WaitForGPU:
            progress.phase = scene::SceneLoadPhase::AccelerationStructures;
            progress.fraction = 0.97f;
            if (!impl_->textureUploadsReady()) {
                if (budget >= 10.0) {
                    const double remaining = budget - sceneResourceElapsedMilliseconds(begin);
                    if (remaining > 1.0) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(1));
                        continue;
                    }
                }
                return complete;
            }
            impl_->retireCompletedTextureUploads();
            // All copy/acquire work has completed; keep no large idle staging
            // pages or recycled command pools attached to the prepared scene.
            impl_->freeUploadBatches.clear();
            impl_->stagingArena.clear();
            impl_->uploadStats.finalWaitMs += sceneResourceElapsedMilliseconds(impl_->finalWaitBegin);
            impl_->uploadStats.maxPumpStepMs = std::max(
                impl_->uploadStats.maxPumpStepMs, sceneResourceElapsedMilliseconds(begin));
            impl_->finishUploadProfile();
            spdlog::info("[SceneResources] Uploads completed batches={} bytes={} peakInFlight={}/{}",
                impl_->uploadStats.completedBatches, impl_->uploadStats.submittedBytes,
                impl_->uploadStats.peakInFlightBatches, Impl::kMaxUploadBatchesInFlight);
            impl_->drawBounds = impl_->asyncScene->bounds();
            impl_->scenePath = impl_->asyncScenePath;
            impl_->sourceResourceIdentity = impl_->asyncSourceResourceIdentity;
            impl_->sourceStructuralRevision = impl_->asyncSourceStructuralRevision;
            impl_->sourceGeometryTransformRevision = impl_->asyncSourceGeometryTransformRevision;
            impl_->sourceVisibilityRevision = impl_->asyncSourceVisibilityRevision;
            impl_->sourceMaterialRevision = impl_->asyncSourceMaterialRevision;
            impl_->materialBinding = std::make_shared<MaterialBindingGeneration>(
                std::move(impl_->pendingMaterialGeneration), std::move(impl_->materialBuffer),
                std::move(impl_->pendingMaterialValues), std::move(impl_->pendingValueBuffer));
            impl_->prepared = true;
            ++impl_->revision;
            impl_->asyncScene = nullptr;
            impl_->asyncGpuScene = ScenePathTraceGPUScene{};
            impl_->asyncPrepareStage = Impl::AsyncPrepareStage::Ready;
            complete = true;
            progress.status = scene::SceneLoadStatus::Succeeded;
            progress.phase = scene::SceneLoadPhase::Finalizing;
            progress.fraction = 0.97f;
            return complete;
        case Impl::AsyncPrepareStage::Ready:
        case Impl::AsyncPrepareStage::Idle:
        case Impl::AsyncPrepareStage::Failed:
            break;
        }
        break;
    }
    return complete;
}

bool ScenePathTraceResources::preparing() const
{
    return impl_ != nullptr &&
        impl_->asyncPrepareStage != Impl::AsyncPrepareStage::Idle &&
        impl_->asyncPrepareStage != Impl::AsyncPrepareStage::Ready &&
        impl_->asyncPrepareStage != Impl::AsyncPrepareStage::Failed;
}

Result<> ScenePathTraceResources::syncRuntimeScene(
    const scene::Scene* runtimeScene,
    std::string& log,
    MaterialBufferAllocator materialAllocator)
{
    log.clear();
    const scene::Scene* boundScene = runtimeSceneForPath(runtimeScene, impl_->scenePath);
    if (boundScene == nullptr || !impl_->valid()) {
        return {};
    }
    if (impl_->device == nullptr || impl_->graphicsQueue == nullptr) {
        log = "Scene resources have no device or graphics queue for a runtime scene update.";
        return makeError(Error::InvalidArgument);
    }
    if (!impl_->sourceTopologyMatches(*boundScene)) {
        Device& device = *impl_->device;
        Queue& graphicsQueue = *impl_->graphicsQueue;
        const RenderGraphProperties properties{
            {"path", io::pathUtf8(impl_->scenePath)},
            {"materialTextureMaxDimension", impl_->textureMaxDimension},
            {"materialTextureMaskMaxDimension", impl_->textureMaskMaxDimension},
            {"materialTextureRefineDimension", impl_->textureRefineDimension},
            {"materialTextureColdFrames", impl_->textureColdFrames},
            {"materialTextureBudgetMiB", impl_->textureBudgetBytes / (1024 * 1024)},
            {"materialTextureUploadBatchRegions", impl_->uploadBatchRegionLimit},
            {"materialTextureUploadBatchMiB", impl_->uploadBatchByteLimit / (1024 * 1024)},
            {"materialTextureMergeMipCopies", impl_->mergeMipCopies},
        };
        Result<> result = prepare(
            device,
            graphicsQueue,
            properties,
            boundScene,
            log);
        if (!result) {
            return result;
        }

        if (!impl_->valid()) {
            appendLogBlock(
                log,
                "Runtime scene topology rebuild did not produce valid scene resources.");
            impl_->clear();
            return makeError(Error::Failure);
        }
        return {};
    }
    if (impl_->sourceMaterialRevision != boundScene->materialRevision()) {
        const bool parametersOnly = boundScene->onlyMaterialParametersChangedSince(impl_->sourceMaterialRevision);
        std::shared_ptr<const MaterialValueProgramSet> candidateValues;
        std::shared_ptr<Buffer> candidateValueBuffer;
        if (parametersOnly) {
            const auto& previous = *impl_->materialBinding;
            candidateValues = MaterialValueProgramSet::updateParameters(previous.values(), boundScene->materials(), log);
            if (!candidateValues) { return makeError(Error::InvalidArgument); }
            if (candidateValues == previous.values()) {
                candidateValueBuffer = previous.valueBufferOwner();
            } else {
                std::unique_ptr<Buffer> valueBuffer;
                auto valueResult = uploadMaterialValues(*impl_->device, *candidateValues, valueBuffer, log, materialAllocator);
                if (!valueResult) { return valueResult; }
                candidateValueBuffer = std::move(valueBuffer);
            }
        } else {
            std::unique_ptr<Buffer> valueBuffer;
            const auto formatFlags = buildTextureFormatFlags(impl_->materialTextures);
            auto valueResult = buildMaterialValues(*impl_->device, *boundScene, candidateValues,
                valueBuffer, log, materialAllocator, impl_->textureIndexMap, formatFlags);
            if (!valueResult) { return valueResult; }
            candidateValueBuffer = std::move(valueBuffer);
        }
        std::vector<ScenePathTraceGPUMaterial> materials = buildGpuMaterials(
            *boundScene,
            impl_->textureIndexMap,
            log);
        stampTextureFormats(materials,impl_->materialTextures);
        std::vector<TerrainLayerMaterialData> terrainBindings;
        auto terrainResult = buildGpuTerrainBindings(*boundScene, impl_->textureIndexMap, impl_->materialTextures,
            materials, terrainBindings, log);
        if (!terrainResult) { return terrainResult; }
        std::string materialLog;
        auto candidate = parametersOnly
            ? impl_->materialBinding->generation()->withUpdatedParameters(materials, boundScene->materialRevision(), boundScene->materials())
            : MaterialGeneration::create(materials, boundScene->materialRevision(), materialLog, boundScene->materials());
        if (!candidate) {
            appendLogBlock(log, materialLog);
            return makeError(Error::InvalidArgument);
        }
        // Build both halves before publication. An allocation or mapping failure
        // must not replace the previous buffer while retaining its old revision.
        std::unique_ptr<Buffer> candidateBuffer;
        std::vector<std::byte> combinedMaterialPayload;
        const auto bytes = materialUploadBytes(*candidate, terrainBindings, combinedMaterialPayload);
        const Result<> result = uploadStorageBuffer(
            *impl_->device,
            bytes.data(),
            bytes.size_bytes(),
            sizeof(ScenePathTraceGPUMaterial),
            candidateBuffer,
            log,
            "ScenePathTracePass updated materials", nullptr, nullptr, materialAllocator);
        if (!result) {
            return result;
        }
        impl_->materialBinding = std::make_shared<MaterialBindingGeneration>(
            std::move(candidate), std::move(candidateBuffer), std::move(candidateValues), std::move(candidateValueBuffer));
        // Stream geometry independently observes transform and visibility revisions.
        impl_->sourceMaterialRevision = boundScene->materialRevision();
        ++impl_->revision;
    }
    if (impl_->sourceGeometryTransformRevision != boundScene->geometryTransformRevision()) {
        impl_->drawBounds = boundScene->bounds();
        impl_->stampSource(*boundScene);
        ++impl_->revision;
    }
    return {};
}

std::shared_ptr<const ComputeSampledImageSnapshot> ScenePathTraceResources::materialTextureSnapshot() const
{
    return impl_->materialTextureSnapshot;
}

uint64_t ScenePathTraceResources::materialTexturePublicationRevision() const
{
    return impl_->materialTexturePublicationRevision;
}

Result<> ScenePathTraceResources::uploadMaterialTextures(CommandBuffer& commandBuffer)
{
    if (auto* frame = metallic::render::RenderFrameContext::from(commandBuffer)) {
        frame->retain(impl_);
        // The shared scene swaps material bindings on a parameter update.
        // Even passes without texture feedback must keep their own buffers.
        frame->retain(impl_->materialBinding);
        frame->retain(impl_->textureGeneration);
        if (impl_->texturePublication.valid()) {
            auto result = frame->addDependency(impl_->texturePublication);
            if (!result) { return result; }
        }
    }
    return impl_->uploadMaterialTextures(commandBuffer);
}

Result<> ScenePathTraceResources::beginTextureStreaming(
    CommandBuffer& commands,
    uint64_t frameIndex,
    TextureFeedbackResources& feedback,
    CPUProfileRecorder* profiler,
    bool freezePublication,
    bool* captureDemand)
{
    if (auto* frame = metallic::render::RenderFrameContext::from(commands); frame && impl_->materialBinding) {
        frame->retain(impl_->materialBinding);
    }
    const auto result = impl_->beginTextureStreaming(commands, frameIndex, feedback, profiler, freezePublication, captureDemand);
    if (!result) { return result; }

    // Shader loads are trusted after their material slot check. Validate the
    // complete frame publication here, including cached and empty preparations.
    // Vulkan buffers keep one physical element when the logical count is zero.
    const uint64_t textureCount = impl_->materialTextureViews.size();
    const uint64_t physicalCount = std::max<uint64_t>(textureCount, 1);
    const uint64_t expectedDemandHitsWords = physicalCount +
        (impl_->diagnosticWaveHistogram ? TextureFeedbackWaveHistogramStats::kWordCount : 0u);
    const auto hasSize = [](const Buffer* buffer, uint64_t bytes) {
        return buffer != nullptr && buffer->desc().size == bytes;
    };
    if (feedback.textureCount != textureCount || impl_->materialTextureCount != textureCount ||
        !hasSize(feedback.samplingMetadata, physicalCount * sizeof(TextureSamplingMetadata)) ||
        !hasSize(feedback.demandMip, physicalCount * sizeof(uint32_t)) ||
        !hasSize(feedback.demandHits, expectedDemandHitsWords * sizeof(uint32_t))) {
        spdlog::error("[TextureStreaming] Texture sampling publication does not match {} bound texture slots", textureCount);
        feedback = {};
        if (captureDemand) { *captureDemand = false; }
        return makeError(Error::InvalidArgument);
    }
    return {};
}

std::string ScenePathTraceResources::diagnosticTextureResidencyIdentity(uint64_t frameIndex) const
{
    uint64_t hash = 14695981039346656037ull;
    const auto hashBytes = [&](const void* data, size_t size) {
        const auto* bytes = static_cast<const uint8_t*>(data);
        for (size_t i = 0; i < size; ++i) { hash = (hash ^ bytes[i]) * 1099511628211ull; }
    };
    const auto prepared = std::find_if(impl_->textureFeedback.begin(), impl_->textureFeedback.end(),
        [&](const auto& value) { return value.frame == frameIndex; });
    if (prepared != impl_->textureFeedback.end()) {
        hashBytes(prepared->buffers.metadata.data(), prepared->buffers.metadata.size() * sizeof(TextureSamplingMetadata));
    }
    hashBytes(impl_->ktxFirstMips.data(), impl_->ktxFirstMips.size() * sizeof(uint32_t));
    // Object identity is intentionally process-local. Immutable generations and
    // metadata equality establish that these variants sample the same textures.
    return std::to_string(reinterpret_cast<uintptr_t>(impl_->textureGeneration.get())) + ":" +
        std::to_string(reinterpret_cast<uintptr_t>(impl_->materialBinding.get())) + ":" +
        std::to_string(impl_->materialTextures.size()) + ":" + std::to_string(hash);
}

std::string ScenePathTraceResources::diagnosticTextureSemanticIdentity(uint64_t frameIndex) const
{
    const auto prepared = std::find_if(impl_->textureFeedback.begin(), impl_->textureFeedback.end(),
        [&](const auto& value) { return value.frame == frameIndex; });
    std::vector<TextureSamplingMetadata> metadataSnapshot;
    if (prepared != impl_->textureFeedback.end()) {
        metadataSnapshot = prepared->buffers.metadata;
    } else {
        // No streamable images uses the immutable HostUpload metadata bound by
        // beginTextureStreaming. Read that exact allocation, not reconstructed
        // desired mip state. The GPU only reads this buffer.
        auto& buffer = impl_->emptyTextureFeedback.samplingMetadata;
        if (!impl_->baseTextureMips.empty() || !buffer) {
            throw std::runtime_error("Texture semantic diagnostic has no published sampling metadata");
        }
        const auto* mapped = static_cast<const TextureSamplingMetadata*>(buffer->map());
        if (!mapped) { throw std::runtime_error("Texture semantic diagnostic metadata map failed"); }
        metadataSnapshot.assign(mapped, mapped + buffer->desc().size / sizeof(TextureSamplingMetadata));
        buffer->unmap();
    }
    using Json = nlohmann::json;
    Json evidence{{"schema","published-texture-source-mips-v1"},{"scene",io::pathUtf8(impl_->scenePath)},
        {"logicalTextureSlots",impl_->textureIndexMap},{"sourceImageSlots",impl_->asyncImageTextureIndexMap},
        {"sourceFirstMips",impl_->ktxFirstMips},{"samplingWords",Json::array()},
        {"slots",Json::array()},{"ktxSources",Json::array()}};
    for (const auto& metadata : metadataSnapshot) {
        evidence["samplingWords"].push_back({std::bit_cast<uint32_t>(metadata.samplingFloor),
            std::bit_cast<uint32_t>(metadata.residentLodTerm),metadata.residentWidth,metadata.residentHeight,
            metadata.residentMipCount,metadata.residentFirstMipAndFlags});
    }
    for (const auto& texture : impl_->materialTextures) {
        evidence["slots"].push_back({{"width",texture.width},{"height",texture.height},{"mipCount",texture.mipCount},
            {"sourceWidth",texture.sourceWidth},{"sourceHeight",texture.sourceHeight},{"sourceMipCount",texture.sourceMipCount},
            {"residentFirstMip",texture.residentFirstMip},{"format",uint32_t(texture.format)},{"uploaded",texture.uploaded}});
    }
    for (uint32_t image = 0; image < impl_->ktxImages.size(); ++image) {
        if (!impl_->ktxImages[image]) { continue; }
        const auto& source = *impl_->ktxImages[image];
        Json entry{{"image",image},{"path",io::pathUtf8(source.path)},{"width",source.width},{"height",source.height},
            {"format",uint32_t(source.format)},{"supercompression",source.supercompression},{"levels",Json::array()}};
        for (const auto& level : source.levels) {
            entry["levels"].push_back({level.offset,level.storedBytes,level.decodedBytes});
        }
        evidence["ktxSources"].push_back(std::move(entry));
    }
    return evidence.dump();
}

Result<> ScenePathTraceResources::endTextureStreaming(
    CommandBuffer& commands,
    uint64_t frameIndex,
    CPUProfileRecorder* profiler)
{
    return impl_->endTextureStreaming(commands, frameIndex, profiler);
}

void ScenePathTraceResources::clear()
{
    impl_->clear();
}

bool ScenePathTraceResources::valid() const
{
    return impl_ != nullptr && impl_->valid();
}

uint64_t ScenePathTraceResources::revision() const
{
    return impl_->revision;
}

const scene::Bounds& ScenePathTraceResources::bounds() const
{
    return impl_->drawBounds;
}

std::shared_ptr<const MaterialGeneration> ScenePathTraceResources::materialGeneration() const
{
    return impl_->materialBinding ? impl_->materialBinding->generation() : nullptr;
}

std::shared_ptr<MaterialBindingGeneration> ScenePathTraceResources::materialBinding() const
{
    return impl_->materialBinding;
}

Buffer* ScenePathTraceResources::materialBuffer() const
{
    return impl_->materialBinding ? impl_->materialBinding->buffer() : nullptr;
}

const std::vector<TextureView*>& ScenePathTraceResources::materialTextureViews() const
{
    return impl_->materialTextureViews;
}

const std::vector<uint32_t>& ScenePathTraceResources::materialTextureFirstMips() const
{
    return impl_->ktxFirstMips;
}

uint32_t ScenePathTraceResources::materialTextureCount() const
{
    return impl_->materialTextureCount;
}

bool ScenePathTraceResources::textureUploadsReady() const
{
    return impl_->textureUploadsReady();
}

SceneUploadStats ScenePathTraceResources::uploadStats() const
{
    return impl_->uploadStats;
}

SceneTextureStats ScenePathTraceResources::textureStats() const { return impl_->textureStats; }
TextureFeedbackWaveHistogramStats ScenePathTraceResources::textureFeedbackWaveHistogramStats() const { return impl_->waveHistogramStats; }
void ScenePathTraceResources::drainCompletedTextureFeedback() { impl_->consumeTextureFeedback(true); }
std::span<const uint32_t> ScenePathTraceResources::logicalTextureIndices() const { return impl_->textureIndexMap; }

SceneMaterialData::TextureInfo ScenePathTraceResources::decalTextureInfo(
    int32_t logicalTexture, TextureColorMetadata colorMetadata, std::span<uint32_t, 2> sourceExtent) const
{
    SceneMaterialData::TextureInfo info;
    info.textureIndex = materialTextureIndex(logicalTexture, impl_->textureIndexMap);
    info.transform0[3] = float(textureColorFlags(colorMetadata));
    if (info.textureIndex == kInvalidMaterialTextureIndex) {
        sourceExtent[0] = sourceExtent[1] = 0;
        return info;
    }
    const auto& texture = impl_->materialTextures[info.textureIndex];
    sourceExtent[0] = texture.sourceWidth;
    sourceExtent[1] = texture.sourceHeight;
    stampTextureFormat(info, texture, false);
    return info;
}

bool ScenePathTraceResources::gpuWorkComplete()
{
    const bool migrationComplete = !impl_->textureMigration || !impl_->textureMigration->submitted ||
        impl_->migrationUpload.frame.completion().isComplete();
    return migrationComplete && impl_->textureUploadsReady();
}

} // namespace metallic::render
