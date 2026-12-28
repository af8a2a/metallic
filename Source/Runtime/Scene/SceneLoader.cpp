#include "Runtime/Scene/SceneLoader.h"
#include "Runtime/IO/Utf8Path.h"
#include "Runtime/Scene/DeferredMeshletBuild.h"
#include "Runtime/Scene/MeshletStreamAsset.h"

#include "Runtime/Render/Environment/OpenEXRDecode.h"
#include "Runtime/Task/TaskSystem.h"

#include <spdlog/spdlog.h>

#define STBI_WINDOWS_UTF8
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace metallic::scene {
namespace {

using SceneLoadClock = std::chrono::steady_clock;

bool isTerminal(SceneLoadStatus status)
{
    return status == SceneLoadStatus::Succeeded ||
        status == SceneLoadStatus::Failed ||
        status == SceneLoadStatus::Cancelled;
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
    if (uri.size() < 4) {
        return false;
    }
    const std::string_view tail = uri.substr(uri.size() - 4);
    return tail[0] == '.' &&
        std::tolower(static_cast<unsigned char>(tail[1])) == 'e' &&
        std::tolower(static_cast<unsigned char>(tail[2])) == 'x' &&
        std::tolower(static_cast<unsigned char>(tail[3])) == 'r';
}

bool readFileBytes(
    const std::filesystem::path& path,
    std::vector<uint8_t>& outBytes,
    std::string& error)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file.is_open()) {
        error = "failed to open file '" + io::pathUtf8(path) + "'";
        return false;
    }
    const std::streampos endPos = file.tellg();
    if (endPos <= 0) {
        error = "file '" + io::pathUtf8(path) + "' is empty or unreadable";
        return false;
    }
    const auto byteCount = static_cast<uint64_t>(endPos);
    if (byteCount > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        error = "file '" + io::pathUtf8(path) + "' is too large to read";
        return false;
    }
    outBytes.resize(static_cast<size_t>(byteCount));
    file.seekg(0, std::ios::beg);
    if (!file.read(reinterpret_cast<char*>(outBytes.data()), static_cast<std::streamsize>(byteCount))) {
        outBytes.clear();
        error = "failed to read bytes from '" + io::pathUtf8(path) + "'";
        return false;
    }
    return true;
}

RenderImage::EXRDecodeMetadata convertEXRMetadata(const MetallicEXRMetadata& src)
{
    RenderImage::EXRDecodeMetadata dst;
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

std::filesystem::path imagePathForUri(
    const SceneDocument& scene,
    std::string uri)
{
#ifndef _WIN32
    std::replace(uri.begin(), uri.end(), '\\', '/');
#endif
    auto imagePath = io::pathFromUtf8(uri);
    if (imagePath.is_relative()) {
        imagePath = scene.filename().parent_path() / imagePath;
    }
    return imagePath;
}

template <typename ImageSourceT>
bool queryImageInfo(
    const SceneDocument& scene,
    const ImageSourceT& source,
    int& width,
    int& height,
    int& channels)
{
    if (!source.encodedData.empty() &&
        source.encodedData.size() <= static_cast<size_t>(std::numeric_limits<int>::max())) {
        return stbi_info_from_memory(
                   source.encodedData.data(),
                   static_cast<int>(source.encodedData.size()),
                   &width,
                   &height,
                   &channels) != 0;
    }
    if (!source.uri.empty() && source.uri.rfind("data:", 0) != 0) {
        const std::filesystem::path imagePath = imagePathForUri(scene, source.uri);
        return stbi_info(io::pathUtf8(imagePath).c_str(), &width, &height, &channels) != 0;
    }
    return false;
}

template <typename ImageSourceT>
bool isExrImageSource(const SceneDocument& scene, const ImageSourceT& source)
{
    if (!source.encodedData.empty()) {
        return metallicIsOpenEXRMagic(source.encodedData.data(), source.encodedData.size());
    }
    if (!source.uri.empty() && source.uri.rfind("data:", 0) != 0) {
        if (hasExrExtension(source.uri)) {
            return true;
        }
        const std::filesystem::path imagePath = imagePathForUri(scene, source.uri);
        std::ifstream file(imagePath, std::ios::binary);
        uint8_t magic[4]{};
        if (file.read(reinterpret_cast<char*>(magic), sizeof(magic))) {
            return metallicIsOpenEXRMagic(magic, sizeof(magic));
        }
    }
    return false;
}

uint64_t saturatedAdd(uint64_t left, uint64_t right)
{
    return left + std::min(right, std::numeric_limits<uint64_t>::max() - left);
}

uint64_t estimatedImageWorkingBytes(const SceneDocument& scene, const RenderImage& image)
{
    const auto sourceBytes = [&scene](const auto& source) -> uint64_t {
        int width = 0;
        int height = 0;
        int channels = 0;
        if (queryImageInfo(scene, source, width, height, channels) && width > 0 && height > 0) {
            return rgba8ByteSize(static_cast<uint32_t>(width), static_cast<uint32_t>(height));
        }
        if (!source.encodedData.empty()) {
            return std::max<uint64_t>(source.encodedData.size(), 1u);
        }
        if (!source.uri.empty() && source.uri.rfind("data:", 0) != 0) {
            std::error_code ec;
            const uint64_t fileBytes = std::filesystem::file_size(imagePathForUri(scene, source.uri), ec);
            if (!ec && fileBytes > 0) {
                return saturatedAdd(fileBytes, saturatedAdd(fileBytes, saturatedAdd(fileBytes, fileBytes)));
            }
        }
        return 1u;
    };
    if (!image.channelComposition.has_value()) {
        const uint64_t baseBytes = sourceBytes(image);
        // STB output and its vector copy coexist during decode. A complete mip
        // chain (including a 1D chain) fits within this same two-base-level peak.
        return saturatedAdd(baseBytes, baseBytes);
    }

    uint64_t retainedSourceBytes = 0;
    uint64_t largestSourceBytes = 4;
    uint64_t peakBytes = 0;
    for (const auto& source : image.channelComposition->sources) {
        const uint64_t bytes = sourceBytes(source);
        peakBytes = std::max(peakBytes, saturatedAdd(retainedSourceBytes, saturatedAdd(bytes, bytes)));
        retainedSourceBytes = saturatedAdd(retainedSourceBytes, bytes);
        largestSourceBytes = std::max(largestSourceBytes, bytes);
    }
    // Composition retains all sources and one target; the sources are released
    // before mip generation. Use each source's dimensions, which may differ.
    peakBytes = std::max(peakBytes, saturatedAdd(retainedSourceBytes, largestSourceBytes));
    return std::max(peakBytes, saturatedAdd(largestSourceBytes, largestSourceBytes));
}

std::vector<uint8_t> buildNextMip(
    const uint8_t* source,
    uint32_t sourceWidth,
    uint32_t sourceHeight,
    bool alphaWeightedRgb = false)
{
    const uint32_t width = std::max(sourceWidth / 2u, 1u);
    const uint32_t height = std::max(sourceHeight / 2u, 1u);
    std::vector<uint8_t> pixels(static_cast<size_t>(rgba8ByteSize(width, height)));
    if (sourceWidth >= 2u && sourceHeight >= 2u && (sourceWidth & 1u) == 0u && (sourceHeight & 1u) == 0u) {
        const size_t sourceRowStride = static_cast<size_t>(sourceWidth) * 4u;
        for (uint32_t y = 0; y < height; ++y) {
            const uint8_t* row0 = source + static_cast<size_t>(y * 2u) * sourceRowStride;
            const uint8_t* row1 = row0 + sourceRowStride;
            uint8_t* dst = pixels.data() + static_cast<size_t>(y) * width * 4u;
            for (uint32_t x = 0; x < width; ++x) {
                const uint8_t* p0 = row0 + static_cast<size_t>(x) * 8u;
                const uint8_t* p1 = row1 + static_cast<size_t>(x) * 8u;
                uint8_t* out = dst + static_cast<size_t>(x) * 4u;
                const uint32_t a0 = p0[3];
                const uint32_t a1 = p0[7];
                const uint32_t a2 = p1[3];
                const uint32_t a3 = p1[7];
                const uint32_t aSum = a0 + a1 + a2 + a3;
                if (alphaWeightedRgb && aSum > 0u && (a0 != a1 || a0 != a2 || a0 != a3)) {
                    const uint32_t halfA = aSum >> 1u;
                    out[0] = static_cast<uint8_t>((uint32_t(p0[0]) * a0 + uint32_t(p0[4]) * a1 + uint32_t(p1[0]) * a2 + uint32_t(p1[4]) * a3 + halfA) / aSum);
                    out[1] = static_cast<uint8_t>((uint32_t(p0[1]) * a0 + uint32_t(p0[5]) * a1 + uint32_t(p1[1]) * a2 + uint32_t(p1[5]) * a3 + halfA) / aSum);
                    out[2] = static_cast<uint8_t>((uint32_t(p0[2]) * a0 + uint32_t(p0[6]) * a1 + uint32_t(p1[2]) * a2 + uint32_t(p1[6]) * a3 + halfA) / aSum);
                } else {
                    out[0] = static_cast<uint8_t>((uint32_t(p0[0]) + p0[4] + p1[0] + p1[4] + 2u) >> 2u);
                    out[1] = static_cast<uint8_t>((uint32_t(p0[1]) + p0[5] + p1[1] + p1[5] + 2u) >> 2u);
                    out[2] = static_cast<uint8_t>((uint32_t(p0[2]) + p0[6] + p1[2] + p1[6] + 2u) >> 2u);
                }
                out[3] = static_cast<uint8_t>((aSum + 2u) >> 2u);
            }
        }
        return pixels;
    }
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            uint32_t sums[4]{};
            uint32_t weightedRgb[3]{};
            uint32_t sampleCount = 0;
            for (uint32_t offsetY = 0; offsetY < 2; ++offsetY) {
                const uint32_t sourceY = std::min(y * 2u + offsetY, sourceHeight - 1u);
                for (uint32_t offsetX = 0; offsetX < 2; ++offsetX) {
                    const uint32_t sourceX = std::min(x * 2u + offsetX, sourceWidth - 1u);
                    const size_t sourceOffset = static_cast<size_t>(sourceY * sourceWidth + sourceX) * 4u;
                    const uint32_t alpha = source[sourceOffset + 3u];
                    for (uint32_t component = 0; component < 3; ++component) {
                        sums[component] += source[sourceOffset + component];
                        weightedRgb[component] += source[sourceOffset + component] * alpha;
                    }
                    sums[3] += alpha;
                    ++sampleCount;
                }
            }
            const size_t targetOffset = static_cast<size_t>(y * width + x) * 4u;
            if (alphaWeightedRgb && sums[3] > 0u) {
                const uint32_t halfA = sums[3] >> 1u;
                for (uint32_t component = 0; component < 3; ++component) {
                    pixels[targetOffset + component] =
                        static_cast<uint8_t>((weightedRgb[component] + halfA) / sums[3]);
                }
            } else {
                for (uint32_t component = 0; component < 3; ++component) {
                    pixels[targetOffset + component] =
                        static_cast<uint8_t>((sums[component] + sampleCount / 2u) / sampleCount);
                }
            }
            pixels[targetOffset + 3u] =
                static_cast<uint8_t>((sums[3] + sampleCount / 2u) / sampleCount);
        }
    }
    return pixels;
}

std::vector<uint8_t> buildNextFloatMip(
    const uint8_t* source,
    uint32_t sourceWidth,
    uint32_t sourceHeight)
{
    const uint32_t width = std::max(sourceWidth / 2u, 1u);
    const uint32_t height = std::max(sourceHeight / 2u, 1u);
    std::vector<uint8_t> pixels(static_cast<size_t>(rgba32fByteSize(width, height)));
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            double sums[4]{};
            uint32_t sampleCount = 0;
            for (uint32_t offsetY = 0; offsetY < 2; ++offsetY) {
                const uint32_t sourceY = std::min(y * 2u + offsetY, sourceHeight - 1u);
                for (uint32_t offsetX = 0; offsetX < 2; ++offsetX) {
                    const uint32_t sourceX = std::min(x * 2u + offsetX, sourceWidth - 1u);
                    const size_t sourceOffset = static_cast<size_t>(sourceY * sourceWidth + sourceX) * 16u;
                    float sample[4]{};
                    std::memcpy(sample, source + sourceOffset, sizeof(sample));
                    for (uint32_t component = 0; component < 4; ++component) {
                        sums[component] += static_cast<double>(sample[component]);
                    }
                    ++sampleCount;
                }
            }
            float out[4]{};
            const double invCount = 1.0 / static_cast<double>(sampleCount);
            for (uint32_t component = 0; component < 4; ++component) {
                out[component] = static_cast<float>(sums[component] * invCount);
            }
            const size_t targetOffset = static_cast<size_t>(y * width + x) * 16u;
            std::memcpy(pixels.data() + targetOffset, out, sizeof(out));
        }
    }
    return pixels;
}

struct DecodedImageResult {
    std::vector<RenderImage::Mip> mips;
    RenderImage::PixelFormat format = RenderImage::PixelFormat::RGBA8Unorm;
    RenderImage::EXRDecodeMetadata exrMetadata{};
    std::string warning;
};

void appendDecodeWarning(std::string& warning, std::string message)
{
    if (message.empty()) {
        return;
    }
    if (!warning.empty() && warning.back() != '\n') {
        warning += '\n';
    }
    warning += std::move(message);
}

struct LoadedImageSource {
    uint32_t width = 0;
    uint32_t height = 0;
    RenderImage::PixelFormat format = RenderImage::PixelFormat::RGBA8Unorm;
    RenderImage::EXRDecodeMetadata exrMetadata{};
    std::vector<uint8_t> pixels;
};

template <typename ImageSourceT>
LoadedImageSource loadImageSource(
    const SceneDocument& scene,
    const ImageSourceT& source,
    std::string_view label,
    std::string& warning)
{
    LoadedImageSource result;
    if (isExrImageSource(scene, source)) {
        std::vector<uint8_t> fileBytes;
        const uint8_t* encodedPtr = nullptr;
        size_t encodedSize = 0;
        if (!source.encodedData.empty()) {
            encodedPtr = source.encodedData.data();
            encodedSize = source.encodedData.size();
        } else if (!source.uri.empty()) {
            std::string ioError;
            const std::filesystem::path imagePath = imagePathForUri(scene, source.uri);
            if (!readFileBytes(imagePath, fileBytes, ioError)) {
                appendDecodeWarning(warning, "failed to load OpenEXR image '" + std::string(label) + "': " + ioError);
                return result;
            }
            encodedPtr = fileBytes.data();
            encodedSize = fileBytes.size();
        }
        if (!metallicIsOpenEXRMagic(encodedPtr, encodedSize)) {
            appendDecodeWarning(
                warning,
                "failed to decode OpenEXR image '" + std::string(label) + "': invalid OpenEXR magic header");
            return result;
        }
        float* decodedRgba = nullptr;
        uint32_t width = 0;
        uint32_t height = 0;
        MetallicEXRMetadata exrMeta{};
        char decodeError[256]{};
        if (!metallicDecodeOpenEXRMemoryWithMetadata(
                encodedPtr,
                encodedSize,
                &decodedRgba,
                &width,
                &height,
                &exrMeta,
                decodeError,
                sizeof(decodeError)) ||
            decodedRgba == nullptr || width == 0 || height == 0) {
            if (decodedRgba != nullptr) {
                metallicFreeOpenEXRPixels(decodedRgba);
            }
            std::string message = "failed to decode OpenEXR image '" + std::string(label) + "'";
            if (decodeError[0] != '\0') {
                message += ": ";
                message += decodeError;
            }
            appendDecodeWarning(warning, std::move(message));
            return result;
        }
        const uint64_t byteSize = rgba32fByteSize(width, height);
        if (byteSize > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
            metallicFreeOpenEXRPixels(decodedRgba);
            appendDecodeWarning(warning, std::string(label) + " is too large");
            return result;
        }
        result.width = width;
        result.height = height;
        result.format = RenderImage::PixelFormat::RGBA32Sfloat;
        result.exrMetadata = convertEXRMetadata(exrMeta);
        result.pixels.resize(static_cast<size_t>(byteSize));
        std::memcpy(result.pixels.data(), decodedRgba, static_cast<size_t>(byteSize));
        metallicFreeOpenEXRPixels(decodedRgba);
        return result;
    }

    int width = 0;
    int height = 0;
    int channelCount = 0;
    stbi_uc* decoded = nullptr;
    if (!source.encodedData.empty()) {
        if (source.encodedData.size() > static_cast<size_t>(std::numeric_limits<int>::max())) {
            appendDecodeWarning(warning, std::string(label) + " is too large to decode");
            return result;
        }
        decoded = stbi_load_from_memory(
            source.encodedData.data(),
            static_cast<int>(source.encodedData.size()),
            &width,
            &height,
            &channelCount,
            4);
    } else if (!source.uri.empty()) {
        if (source.uri.rfind("data:", 0) == 0) {
            appendDecodeWarning(
                warning,
                "data URI material textures are not supported yet");
            return result;
        }
        const std::filesystem::path imagePath = imagePathForUri(scene, source.uri);
        decoded = stbi_load(io::pathUtf8(imagePath).c_str(), &width, &height, &channelCount, 4);
    }

    if (decoded == nullptr || width <= 0 || height <= 0) {
        std::string message = "failed to decode image '" + std::string(label) + "'";
        if (const char* reason = stbi_failure_reason()) {
            message += ": ";
            message += reason;
        }
        appendDecodeWarning(warning, std::move(message));
        if (decoded != nullptr) {
            stbi_image_free(decoded);
        }
        return result;
    }

    const uint64_t byteSize = rgba8ByteSize(
        static_cast<uint32_t>(width),
        static_cast<uint32_t>(height));
    if (byteSize > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        stbi_image_free(decoded);
        appendDecodeWarning(warning, std::string(label) + " is too large");
        return result;
    }

    result.width = static_cast<uint32_t>(width);
    result.height = static_cast<uint32_t>(height);
    result.pixels.assign(decoded, decoded + static_cast<size_t>(byteSize));
    stbi_image_free(decoded);
    return result;
}

void appendMipChain(
    DecodedImageResult& result,
    const std::atomic_bool& cancelled,
    task::TaskContext& context,
    bool alphaWeightedRgb = false)
{
    while (!result.mips.empty() &&
        (result.mips.back().width > 1 || result.mips.back().height > 1) &&
        !cancelled.load(std::memory_order_acquire) && !context.stopRequested()) {
        const RenderImage::Mip& source = result.mips.back();
        RenderImage::Mip mip;
        mip.width = std::max(source.width / 2u, 1u);
        mip.height = std::max(source.height / 2u, 1u);
        mip.pixels = result.format == RenderImage::PixelFormat::RGBA32Sfloat
            ? buildNextFloatMip(source.pixels.data(), source.width, source.height)
            : buildNextMip(source.pixels.data(), source.width, source.height, alphaWeightedRgb);
        result.mips.push_back(std::move(mip));
    }
}

bool isKtx2ImageSource(const RenderImage& image)
{
    if (image.mimeType == "image/ktx2") { return true; }
    if (image.uri.size() >= 5) {
        std::string tail = image.uri.substr(image.uri.size() - 5);
        for (char& ch : tail) { ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch))); }
        if (tail == ".ktx2") { return true; }
    }
    return false;
}

DecodedImageResult decodeImageBase(const SceneDocument& scene, size_t imageIndex)
{
    DecodedImageResult result;
    if (imageIndex >= scene.images().size()) {
        result.warning = "image index is out of range";
        return result;
    }

    const RenderImage& image = scene.images()[imageIndex];
    if (image.channelComposition.has_value()) {
        const RenderImage::ChannelComposition& composition = *image.channelComposition;
        std::vector<LoadedImageSource> sources;
        sources.reserve(composition.sources.size());
        uint32_t targetWidth = 0;
        uint32_t targetHeight = 0;
        for (const RenderImage::ChannelSource& source : composition.sources) {
            const std::string label = source.uri.empty() ? image.name : source.uri;
            LoadedImageSource loaded = loadImageSource(scene, source, label, result.warning);
            if (loaded.format == RenderImage::PixelFormat::RGBA32Sfloat) {
                appendDecodeWarning(
                    result.warning,
                    "8-bit channelComposition does not support float32 OpenEXR source '" + label + "'");
                return result;
            }
            if (targetWidth == 0 && !loaded.pixels.empty()) {
                targetWidth = loaded.width;
                targetHeight = loaded.height;
            }
            sources.push_back(std::move(loaded));
        }
        if (targetWidth == 0 || targetHeight == 0) {
            targetWidth = 1;
            targetHeight = 1;
        }

        RenderImage::Mip baseMip;
        baseMip.width = targetWidth;
        baseMip.height = targetHeight;
        baseMip.pixels.resize(static_cast<size_t>(rgba8ByteSize(targetWidth, targetHeight)));
        for (uint32_t y = 0; y < targetHeight; ++y) {
            for (uint32_t x = 0; x < targetWidth; ++x) {
                const size_t targetOffset =
                    (static_cast<size_t>(y) * targetWidth + x) * 4u;
                for (size_t channel = 0; channel < 4; ++channel) {
                    uint8_t value = composition.constants[channel];
                    const int32_t sourceIndex = composition.sourceIndices[channel];
                    if (sourceIndex >= 0 && static_cast<size_t>(sourceIndex) < sources.size()) {
                        const LoadedImageSource& source = sources[static_cast<size_t>(sourceIndex)];
                        if (!source.pixels.empty()) {
                            const uint32_t sourceX = std::min(
                                static_cast<uint32_t>(
                                    static_cast<uint64_t>(x) * source.width / targetWidth),
                                source.width - 1u);
                            const uint32_t sourceY = std::min(
                                static_cast<uint32_t>(
                                    static_cast<uint64_t>(y) * source.height / targetHeight),
                                source.height - 1u);
                            const uint8_t sourceChannel = std::min<uint8_t>(
                                composition.sourceChannels[channel],
                                3u);
                            const size_t sourceOffset =
                                (static_cast<size_t>(sourceY) * source.width + sourceX) * 4u;
                            value = source.pixels[sourceOffset + sourceChannel];
                        }
                    }
                    baseMip.pixels[targetOffset + channel] = value;
                }
            }
        }
        result.mips.push_back(std::move(baseMip));
        return result;
    }

    const std::string label = image.name.empty() ? image.uri : image.name;
    LoadedImageSource loaded = loadImageSource(scene, image, label, result.warning);
    if (loaded.pixels.empty()) {
        return result;
    }

    RenderImage::Mip baseMip;
    baseMip.width = loaded.width;
    baseMip.height = loaded.height;
    baseMip.pixels = std::move(loaded.pixels);
    result.format = loaded.format;
    result.exrMetadata = std::move(loaded.exrMetadata);
    result.mips.push_back(std::move(baseMip));
    return result;
}

// Encode memory admission in the graph instead of blocking TaskSystem workers.
// Reserve the larger stage peak from decode through mip publication, so queued
// base levels remain covered by the budget even when mip workers are busy.
struct ImageTaskBudget {
    struct Reservation {
        task::TaskNodeHandle finish;
        uint64_t bytes;
    };

    std::expected<void, task::TaskError> reserve(
        task::TaskGraph& graph,
        task::TaskNodeHandle start,
        task::TaskNodeHandle finish,
        uint64_t estimatedBytes)
    {
        if (byteLimit == 0) {
            return {};
        }
        // Oversized images consume the entire budget and therefore run alone.
        const uint64_t bytes = std::min(std::max(estimatedBytes, uint64_t{1}), byteLimit);
        if (reservedBytes > byteLimit - bytes) {
            const auto nextBarrier = graph.addTask(
                {.name = "ImageMemoryAvailable", .category = "SceneLoad"}, []() {});
            if (barrier.valid()) {
                if (auto dependency = graph.addDependency(barrier, nextBarrier); !dependency) {
                    return dependency;
                }
            }
            while (reservedBytes > byteLimit - bytes) {
                const auto reservation = reservations.front();
                if (auto dependency = graph.addDependency(reservation.finish, nextBarrier); !dependency) {
                    return dependency;
                }
                reservedBytes -= reservation.bytes;
                reservations.pop_front();
            }
            barrier = nextBarrier;
        }
        // Carry the entire release frontier forward. Depending only on the most
        // recently retired image is unsafe when differently sized jobs finish
        // out of order and reuse the same reserved bytes.
        if (barrier.valid()) {
            if (auto dependency = graph.addDependency(barrier, start); !dependency) {
                return dependency;
            }
        }
        reservedBytes += bytes;
        reservations.push_back({finish, bytes});
        return {};
    }

    uint64_t byteLimit = 0;
    uint64_t reservedBytes = 0;
    task::TaskNodeHandle barrier;
    std::deque<Reservation> reservations;
};

struct ImageStageMetrics {
    std::atomic_uint32_t active{0};
    std::atomic_uint32_t peak{0};
    std::atomic_int64_t workNanoseconds{0};
};

struct ImageStageScope {
    explicit ImageStageScope(ImageStageMetrics& metrics)
        : metrics(metrics), begin(SceneLoadClock::now())
    {
        const uint32_t active = metrics.active.fetch_add(1, std::memory_order_relaxed) + 1u;
        uint32_t peak = metrics.peak.load(std::memory_order_relaxed);
        while (peak < active &&
            !metrics.peak.compare_exchange_weak(peak, active, std::memory_order_relaxed)) {
        }
    }

    ~ImageStageScope()
    {
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(SceneLoadClock::now() - begin);
        metrics.workNanoseconds.fetch_add(elapsed.count(), std::memory_order_relaxed);
        metrics.active.fetch_sub(1, std::memory_order_relaxed);
    }

    ImageStageMetrics& metrics;
    SceneLoadClock::time_point begin;
};

struct ImagePipelineMetrics {
    ImageStageMetrics decode;
    ImageStageMetrics mips;
    SceneLoadClock::time_point begin;
};

} // namespace

struct SceneLoadHandle::State {
    struct MeshletPipeline;
    mutable std::mutex mutex;
    SceneLoadProgress progress;
    std::unique_ptr<SceneDocument> result;
    std::shared_ptr<SceneDocument> candidate;
    std::vector<std::shared_ptr<task::TaskGraphRun>> runs;
    std::atomic_bool cancelRequested{false};
    SceneLoadClock::time_point begin = SceneLoadClock::now();
    bool resultTaken = false;

    task::TaskOutcome submitGraph(task::TaskGraph&& graph, const std::shared_ptr<task::TaskSystem>& system)
    {
        {
            std::lock_guard lock(mutex);
            if (isTerminal(progress.status)) { return {}; }
        }
        auto submitted = system->submit(std::move(graph));
        if (!submitted) {
            std::lock_guard lock(mutex);
            if (!isTerminal(progress.status)) {
                progress.status = SceneLoadStatus::Failed;
                progress.phase = SceneLoadPhase::Failed;
                progress.error = submitted.error().message;
                candidate.reset();
                runs.clear();
            }
            return std::unexpected(submitted.error().message);
        }
        bool stop = false;
        {
            std::lock_guard lock(mutex);
            stop = isTerminal(progress.status);
            if (!stop) {
                // Keep only outstanding or failed graphs. The current callback
                // registers its successor before returning, so terminal-state
                // polling cannot mistake a gap between stages for completion.
                std::erase_if(runs, [](const auto& run) {
                    return run->isComplete() && run->snapshot().status == task::TaskGraphStatus::Succeeded;
                });
                runs.push_back(std::make_shared<task::TaskGraphRun>(std::move(*submitted)));
            }
        }
        if (stop) { (void)submitted->requestStop(); }
        return {};
    }
};

struct SceneLoadHandle::State::MeshletPipeline : std::enable_shared_from_this<MeshletPipeline> {
    struct PrimitiveBuild : std::enable_shared_from_this<PrimitiveBuild> {
        std::shared_ptr<MeshletPipeline> pipeline;
        std::unique_ptr<DeferredMeshletBuild> build;
        size_t primitiveIndex = 0;
        size_t admissionSlot = 0;
        uint32_t stageIndex = 0;

        task::TaskOutcome start()
        {
            if (pipeline->state->cancelRequested.load(std::memory_order_acquire)) { return {}; }
            build = pipeline->candidate->createDeferredMeshletBuild(
                primitiveIndex, pipeline->laneCounts[admissionSlot]);
            if (!build || build->complete()) {
                build.reset();
                return pipeline->finishPrimitive(primitiveIndex, admissionSlot);
            }
            return submitStage();
        }

        task::TaskOutcome submitStage()
        {
            auto self = shared_from_this();
            task::TaskGraph graph("SceneMeshletLOD " + std::to_string(primitiveIndex) +
                " stage " + std::to_string(stageIndex++));
            auto completion = build->addStage(graph,
                {.name = "MeshletLOD", .category = "SceneLoad", .userTag = primitiveIndex});
            if (!completion) { return std::unexpected(completion.error().message); }
            auto continuation = graph.addTask(
                {.name = "AdvancePrimitiveMeshlets", .category = "SceneLoad", .userTag = primitiveIndex},
                // The final publish depends on every prepare. TaskSystem also
                // drains prerequisites before skipping a dependent on failure
                // or stop, so this capture retains the job through every stage.
                [self](task::TaskContext& context) -> task::TaskOutcome {
                    if (context.stopRequested() ||
                        self->pipeline->state->cancelRequested.load(std::memory_order_acquire)) { return {}; }
                    self->build->advance();
                    if (self->build->complete()) {
                        // Release this primitive's temporary buffers before
                        // admitting the next primitive in the same slot.
                        self->build.reset();
                        return self->pipeline->finishPrimitive(self->primitiveIndex, self->admissionSlot);
                    }
                    return self->submitStage();
                });
            if (auto dependency = graph.addDependency(*completion, continuation); !dependency) {
                return std::unexpected(dependency.error().message);
            }
            return pipeline->state->submitGraph(std::move(graph), pipeline->system);
        }
    };

    MeshletPipeline(std::shared_ptr<State> loadState, std::shared_ptr<SceneDocument> scene,
        std::shared_ptr<task::TaskSystem> runtime, task::TaskGraph&& payloadGraph)
        : state(std::move(loadState)), candidate(std::move(scene)), system(std::move(runtime)),
          payload(std::move(payloadGraph)), primitiveCount(candidate->renderPrimitives().size())
    {
        const uint32_t defaultMeshletWorkers = std::max(1u, std::thread::hardware_concurrency() / 2u);
        const uint32_t workers = std::min(system->workerCount(), defaultMeshletWorkers);
        const size_t admitted = std::min<size_t>(primitiveCount, workers);
        for (size_t slot = 0; slot < admitted; ++slot) {
            laneCounts.push_back(workers / admitted + (slot < workers % admitted ? 1u : 0u));
        }
        nextPrimitive.store(admitted, std::memory_order_relaxed);
    }

    task::TaskOutcome start()
    {
        if (!primitiveCount) { return state->submitGraph(std::move(payload), system); }
        task::TaskGraph graph("SceneMeshletAdmission");
        for (size_t slot = 0; slot < laneCounts.size(); ++slot) { addStart(graph, slot, slot); }
        return state->submitGraph(std::move(graph), system);
    }

    void addStart(task::TaskGraph& graph, size_t primitiveIndex, size_t slot)
    {
        graph.addTask({.name = "BuildPrimitiveMeshlets", .category = "SceneLoad", .userTag = primitiveIndex},
            [self = shared_from_this(), primitiveIndex, slot]() -> task::TaskOutcome {
                auto operation = std::make_shared<PrimitiveBuild>();
                operation->pipeline = self;
                operation->primitiveIndex = primitiveIndex;
                operation->admissionSlot = slot;
                return operation->start();
            });
    }

    task::TaskOutcome finishPrimitive(size_t primitiveIndex, size_t slot)
    {
        if (state->cancelRequested.load(std::memory_order_acquire)) { return {}; }
        size_t count;
        {
            std::lock_guard lock(state->mutex);
            if (isTerminal(state->progress.status)) { return {}; }
            count = ++completed;
            state->progress.phase = SceneLoadPhase::Geometry;
            state->progress.fraction = std::max(state->progress.fraction,
                0.20f + 0.20f * static_cast<float>(count) / static_cast<float>(primitiveCount));
            state->progress.completedUnits = count;
            state->progress.totalUnits = primitiveCount;
            state->progress.currentItem = candidate->renderPrimitives()[primitiveIndex].name;
        }
        if (count == primitiveCount) { return state->submitGraph(std::move(payload), system); }
        const size_t next = nextPrimitive.fetch_add(1, std::memory_order_relaxed);
        if (next < primitiveCount) {
            task::TaskGraph graph("SceneMeshletAdmission");
            addStart(graph, next, slot);
            return state->submitGraph(std::move(graph), system);
        }
        return {};
    }

    std::shared_ptr<State> state;
    // Stages retain the candidate even after handle cancellation clears State.
    std::shared_ptr<SceneDocument> candidate;
    std::shared_ptr<task::TaskSystem> system;
    task::TaskGraph payload;
    size_t primitiveCount;
    // At most one builder per admission slot. Its scratch window shares this
    // fixed budget with the other slots; the sum never exceeds worker count.
    std::vector<uint32_t> laneCounts;
    std::atomic_size_t nextPrimitive{0};
    size_t completed = 0; // Guarded by State::mutex with geometry progress.
};

void SceneLoadHandle::refreshTerminalState() const
{
    if (state_ == nullptr) {
        return;
    }
    std::vector<std::shared_ptr<task::TaskGraphRun>> runs;
    {
        std::lock_guard lock(state_->mutex);
        if (isTerminal(state_->progress.status)) {
            return;
        }
        runs = state_->runs;
    }
    if (runs.empty() || std::any_of(runs.begin(), runs.end(), [](const auto& run) {
            return run == nullptr || !run->isComplete();
        })) {
        return;
    }

    std::vector<task::TaskGraphSnapshot> snapshots;
    snapshots.reserve(runs.size());
    for (const std::shared_ptr<task::TaskGraphRun>& run : runs) {
        snapshots.push_back(run->snapshot());
    }
    std::lock_guard lock(state_->mutex);
    if (isTerminal(state_->progress.status)) {
        return;
    }
    const bool graphCancelled = std::any_of(snapshots.begin(), snapshots.end(), [](const auto& snapshot) {
        return snapshot.status == task::TaskGraphStatus::Cancelled;
    });
    if (graphCancelled || state_->cancelRequested.load(std::memory_order_acquire)) {
        state_->progress.status = SceneLoadStatus::Cancelled;
        state_->progress.phase = SceneLoadPhase::Cancelled;
        state_->progress.currentItem.clear();
        state_->candidate.reset();
        state_->runs.clear();
        return;
    }
    const auto failed = std::find_if(snapshots.begin(), snapshots.end(), [](const auto& snapshot) {
        return snapshot.status == task::TaskGraphStatus::Failed;
    });
    if (failed != snapshots.end()) {
        state_->progress.status = SceneLoadStatus::Failed;
        state_->progress.phase = SceneLoadPhase::Failed;
        state_->candidate.reset();
        state_->runs.clear();
        for (const task::TaskNodeSnapshot& node : failed->nodes) {
            if (!node.error.empty()) {
                state_->progress.error = node.error;
                break;
            }
        }
    }
}

SceneLoadHandle::SceneLoadHandle(std::shared_ptr<State> state)
    : state_(std::move(state))
{
}

bool SceneLoadHandle::valid() const
{
    return state_ != nullptr;
}

bool SceneLoadHandle::complete() const
{
    if (state_ == nullptr) {
        return false;
    }
    refreshTerminalState();
    std::lock_guard lock(state_->mutex);
    return isTerminal(state_->progress.status);
}

SceneLoadProgress SceneLoadHandle::progress() const
{
    if (state_ == nullptr) {
        return {};
    }
    refreshTerminalState();
    std::lock_guard lock(state_->mutex);
    SceneLoadProgress progress = state_->progress;
    progress.elapsed = SceneLoadClock::now() - state_->begin;
    return progress;
}

bool SceneLoadHandle::cancel()
{
    if (state_ == nullptr) {
        return false;
    }
    std::vector<std::shared_ptr<task::TaskGraphRun>> runs;
    {
        std::lock_guard lock(state_->mutex);
        if (isTerminal(state_->progress.status)) {
            return false;
        }
        state_->cancelRequested.store(true, std::memory_order_release);
        state_->progress.status = SceneLoadStatus::Cancelled;
        state_->progress.phase = SceneLoadPhase::Cancelled;
        state_->progress.currentItem.clear();
        // Skipped task callbacks retain their captures. Break the state/run
        // cycle so intermediate base levels are freed when the graph drains.
        runs = std::move(state_->runs);
        state_->candidate.reset();
    }
    for (const std::shared_ptr<task::TaskGraphRun>& run : runs) {
        if (run != nullptr) {
            (void)run->requestStop();
        }
    }
    return true;
}

std::unique_ptr<SceneDocument> SceneLoadHandle::takeResult()
{
    if (state_ == nullptr) {
        return nullptr;
    }
    std::lock_guard lock(state_->mutex);
    if (state_->progress.status != SceneLoadStatus::Succeeded || state_->resultTaken) {
        return nullptr;
    }
    state_->resultTaken = true;
    return std::move(state_->result);
}

SceneLoadHandle SceneLoader::request(
    const std::filesystem::path& path,
    const SceneLoadOptions& options) const
{
    auto state = std::make_shared<SceneLoadHandle::State>();
    state->progress.status = SceneLoadStatus::Running;
    state->progress.phase = SceneLoadPhase::Queued;
    state->progress.currentItem = io::pathUtf8(path);

    const std::shared_ptr<task::TaskSystem> system = task::detail::tryAcquireTaskSystem();
    if (system == nullptr || !system->acceptingTasks()) {
        std::lock_guard lock(state->mutex);
        state->progress.status = SceneLoadStatus::Failed;
        state->progress.phase = SceneLoadPhase::Failed;
        state->progress.error = "TaskSystem is not initialized";
        return SceneLoadHandle(std::move(state));
    }

    const uint32_t workers = std::max(system->workerCount(), 1u);
    const uint32_t automaticConcurrency = std::min(8u, std::max(workers - 1u, 1u));
    const uint32_t decodeConcurrency = options.decodeConcurrency != 0
        ? std::min(options.decodeConcurrency, workers) : automaticConcurrency;
    const uint32_t mipConcurrency = options.mipConcurrency != 0
        ? std::min(options.mipConcurrency, workers) : automaticConcurrency;

    task::TaskGraph graph("SceneLoad");
    graph.addTask(
        task::TaskDesc{
            .name = "LoadSceneDocument",
            .category = "SceneLoad",
        },
        [state, path, system, options, decodeConcurrency, mipConcurrency](task::TaskContext& context) -> task::TaskOutcome {
            auto candidate = std::make_shared<SceneDocument>();
            const SceneLoadProgressCallback callback =
                [state, &context](const SceneLoadProgress& update) {
                    if (state->cancelRequested.load(std::memory_order_acquire) || context.stopRequested()) {
                        return false;
                    }
                    std::lock_guard lock(state->mutex);
                    if (isTerminal(state->progress.status)) {
                        return false;
                    }
                    const float previousFraction = state->progress.fraction;
                    state->progress = update;
                    state->progress.status = SceneLoadStatus::Running;
                    float mappedFraction = previousFraction;
                    if (update.phase == SceneLoadPhase::Parsing) {
                        mappedFraction = std::min(update.fraction, 0.10f);
                    } else if (update.phase == SceneLoadPhase::Geometry) {
                        mappedFraction = update.currentItem == "Meshlet cache"
                            ? 0.40f
                            : 0.20f;
                    }
                    state->progress.fraction = std::max(previousFraction, mappedFraction);
                    state->progress.elapsed = SceneLoadClock::now() - state->begin;
                    return true;
                };

            bool cachedGeometry = false;
            std::string cacheFailure;
            if (!options.streamAssetPath.empty()) {
                const auto source = SceneDocument::streamGeometrySource(path);
                if (!source.path.empty() && !source.requiresSourceTriangles) {
                    MeshletStreamAsset asset;
                    std::string reason;
                    cachedGeometry = asset.open(options.streamAssetPath, reason) &&
                        asset.isRuntimeCompatibleForSource(source.path, reason);
                    if (!cachedGeometry) {
                        cacheFailure = "Cannot use cooked geometry cache '" + io::nativePathUtf8(options.streamAssetPath) +
                            "' for '" + io::nativePathUtf8(source.path) + "': " + reason;
                    }
                }
            }
            const bool loaded = cachedGeometry
                ? candidate->loadStreamMetadata(path, callback)
                : candidate->loadDeferredMeshlets(path, callback);
            const bool cancelled = state->cancelRequested.load(std::memory_order_acquire) || context.stopRequested();
            if (cancelled) {
                std::lock_guard lock(state->mutex);
                state->progress.status = SceneLoadStatus::Cancelled;
                state->progress.phase = SceneLoadPhase::Cancelled;
                state->progress.currentItem.clear();
                return {};
            }
            if (!loaded) {
                std::lock_guard lock(state->mutex);
                state->progress.status = SceneLoadStatus::Failed;
                state->progress.phase = SceneLoadPhase::Failed;
                state->progress.error = !candidate->lastLoadResult().error.empty()
                    ? candidate->lastLoadResult().error
                    : candidate->documentWarning();
                if (state->progress.error.empty()) { state->progress.error = "Scene load failed"; }
                if (!cacheFailure.empty()) {
                    state->progress.error = cacheFailure + ". Source import failed: " + state->progress.error;
                }
                return std::unexpected(state->progress.error);
            }

            const bool predecodeStream = candidate->hasStreamGeometry() &&
                options.predecodeStreamImages &&
                !candidate->images().empty() &&
                std::any_of(candidate->images().begin(), candidate->images().end(),
                    [](const RenderImage& img) { return !isKtx2ImageSource(img); });
            if (candidate->hasStreamGeometry() && !predecodeStream) {
                std::lock_guard lock(state->mutex);
                if (!isTerminal(state->progress.status) && !state->cancelRequested.load(std::memory_order_acquire)) {
                    state->result = std::make_unique<SceneDocument>(std::move(*candidate));
                    state->progress.status = SceneLoadStatus::Succeeded;
                    state->progress.phase = SceneLoadPhase::Completed;
                    state->progress.fraction = 1.0f;
                    state->progress.completedUnits = state->progress.totalUnits = 1;
                    state->progress.currentItem.clear();
                    state->progress.elapsed = SceneLoadClock::now() - state->begin;
                }
                return {};
            }

            {
                std::lock_guard lock(state->mutex);
                if (isTerminal(state->progress.status)) {
                    return {};
                }
                state->candidate = candidate;
                state->progress.phase = candidate->hasDeferredMeshlets()
                    ? SceneLoadPhase::Geometry
                    : SceneLoadPhase::Images;
                state->progress.fraction = std::max(state->progress.fraction, 0.40f);
                state->progress.completedUnits = 0;
                state->progress.totalUnits = candidate->hasDeferredMeshlets()
                    ? candidate->renderPrimitives().size()
                    : candidate->images().size() * 2u;
                state->progress.currentItem.clear();
            }

            task::TaskGraph decodeGraph("SceneCPUPayload");
            const task::TaskNodeHandle geometryFinalize = decodeGraph.addTask(
                task::TaskDesc{
                    .name = "FinalizeSceneMeshlets",
                    .category = "SceneLoad",
                },
                [state, candidate]() {
                    if (state->cancelRequested.load(std::memory_order_acquire)) {
                        return;
                    }
                    (void)candidate->finalizeDeferredMeshlets();
                    std::lock_guard lock(state->mutex);
                    if (!isTerminal(state->progress.status)) {
                        state->progress.phase = SceneLoadPhase::Images;
                        state->progress.fraction = std::max(state->progress.fraction, 0.40f);
                        state->progress.completedUnits = 0;
                        state->progress.totalUnits = candidate->images().size() * 2u;
                    }
                });
            auto metrics = std::make_shared<ImagePipelineMetrics>();
            const auto imagesBegin = decodeGraph.addTask(
                {.name = "BeginSceneImages", .category = "SceneLoad"},
                [metrics]() { metrics->begin = SceneLoadClock::now(); });
            if (auto dependency = decodeGraph.addDependency(geometryFinalize, imagesBegin); !dependency) {
                return std::unexpected(dependency.error().message);
            }
            const auto completeImageStage = [state, candidate](size_t imageIndex, std::string_view stage) {
                std::lock_guard lock(state->mutex);
                if (!isTerminal(state->progress.status)) {
                    state->progress.phase = SceneLoadPhase::Images;
                    ++state->progress.completedUnits;
                    state->progress.totalUnits = candidate->images().size() * 2u;
                    state->progress.fraction = std::max(
                        state->progress.fraction,
                        0.40f + 0.25f * static_cast<float>(state->progress.completedUnits) /
                            static_cast<float>(state->progress.totalUnits));
                    state->progress.currentItem = std::string(stage) + candidate->images()[imageIndex].name;
                    state->progress.elapsed = SceneLoadClock::now() - state->begin;
                }
            };

            // Alpha-weight RGB mipmaps only for images exclusively used as MASK/BLEND baseColor
            // textures so transparent black texels never darken foliage mips while leaving normal,
            // roughness, and packed data textures bit-exact.
            std::vector<uint8_t> alphaWeightedImage(candidate->images().size(), 0u);
            std::vector<uint8_t> nonBaseColorImage(candidate->images().size(), 0u);
            const auto markImage = [&](int32_t textureIndex, std::vector<uint8_t>& mask) {
                if (textureIndex < 0 || static_cast<size_t>(textureIndex) >= candidate->textures().size()) {
                    return;
                }
                const int32_t imgIdx = candidate->textures()[static_cast<size_t>(textureIndex)].imageIndex;
                if (imgIdx >= 0 && static_cast<size_t>(imgIdx) < mask.size()) {
                    mask[static_cast<size_t>(imgIdx)] = 1u;
                }
            };
            for (const RenderMaterial& material : candidate->materials()) {
                if (material.alphaMode == "MASK" || material.alphaMode == "BLEND") {
                    markImage(material.baseColorTexture.textureIndex, alphaWeightedImage);
                } else {
                    markImage(material.baseColorTexture.textureIndex, nonBaseColorImage);
                }
                markImage(material.metallicRoughnessTexture.textureIndex, nonBaseColorImage);
                markImage(material.normalTexture.textureIndex, nonBaseColorImage);
                markImage(material.displacementTexture.textureIndex, nonBaseColorImage);
                markImage(material.occlusionTexture.textureIndex, nonBaseColorImage);
                markImage(material.emissiveTexture.textureIndex, nonBaseColorImage);
                markImage(material.transmissionTexture.textureIndex, nonBaseColorImage);
                markImage(material.thicknessTexture.textureIndex, nonBaseColorImage);
                markImage(material.diffuseTransmissionTexture.textureIndex, nonBaseColorImage);
                markImage(material.diffuseTransmissionColorTexture.textureIndex, nonBaseColorImage);
                markImage(material.specularTexture.textureIndex, nonBaseColorImage);
                markImage(material.specularColorTexture.textureIndex, nonBaseColorImage);
                for (const RenderTextureInfo& customTex : material.customTextures) {
                    markImage(customTex.textureIndex, nonBaseColorImage);
                }
            }
            for (size_t i = 0; i < alphaWeightedImage.size(); ++i) {
                if (nonBaseColorImage[i] != 0u) { alphaWeightedImage[i] = 0u; }
            }

            ImageTaskBudget budget{.byteLimit = options.maxDecodedBytesInFlight};
            std::vector<task::TaskNodeHandle> decodeTasks;
            std::vector<task::TaskNodeHandle> mipTasks;
            decodeTasks.reserve(candidate->images().size());
            mipTasks.reserve(candidate->images().size());
            for (size_t imageIndex = 0; imageIndex < candidate->images().size(); ++imageIndex) {
                if (predecodeStream && isKtx2ImageSource(candidate->images()[imageIndex])) {
                    continue;
                }
                const bool useAlphaWeightedMips = alphaWeightedImage[imageIndex] != 0u;
                const uint64_t estimatedBytes = estimatedImageWorkingBytes(*candidate, candidate->images()[imageIndex]);
                auto decoded = std::make_shared<DecodedImageResult>();
                const auto decodeTask = decodeGraph.addTask(
                    {.name = "DecodeImage", .category = "SceneLoad", .userTag = imageIndex},
                    [state, candidate, decoded, metrics, completeImageStage, imageIndex](task::TaskContext& context) {
                        if (state->cancelRequested.load(std::memory_order_acquire) || context.stopRequested()) {
                            return;
                        }
                        {
                            ImageStageScope scope(metrics->decode);
                            *decoded = decodeImageBase(*candidate, imageIndex);
                        }
                        completeImageStage(imageIndex, "Decode: ");
                    });
                const auto mipTask = decodeGraph.addTask(
                    {.name = "BuildImageMips", .category = "SceneLoad", .userTag = imageIndex},
                    [state, candidate, decoded, metrics, completeImageStage, imageIndex, useAlphaWeightedMips](task::TaskContext& context) {
                        if (state->cancelRequested.load(std::memory_order_acquire) || context.stopRequested()) {
                            return;
                        }
                        {
                            ImageStageScope scope(metrics->mips);
                            appendMipChain(*decoded, state->cancelRequested, context, useAlphaWeightedMips);
                        }
                        if (state->cancelRequested.load(std::memory_order_acquire) || context.stopRequested()) {
                            return;
                        }
                        // Publish only a complete chain; decoding never exposes a partial image.
                        (void)candidate->setImageDecodeResult(
                            imageIndex,
                            std::move(decoded->mips),
                            std::move(decoded->warning),
                            decoded->format,
                            std::move(decoded->exrMetadata));
                        completeImageStage(imageIndex, "Mips: ");
                    });
                if (auto dependency = decodeGraph.addDependency(imagesBegin, decodeTask); !dependency) {
                    return std::unexpected(dependency.error().message);
                }
                if (auto dependency = decodeGraph.addDependency(decodeTask, mipTask); !dependency) {
                    return std::unexpected(dependency.error().message);
                }
                // Separate dependency lanes bound each stage without occupying
                // a worker while waiting for a slot in the other stage.
                const size_t scheduledIndex = decodeTasks.size();
                if (scheduledIndex >= decodeConcurrency) {
                    if (auto dependency = decodeGraph.addDependency(decodeTasks[scheduledIndex - decodeConcurrency], decodeTask);
                        !dependency) {
                        return std::unexpected(dependency.error().message);
                    }
                }
                if (scheduledIndex >= mipConcurrency) {
                    if (auto dependency = decodeGraph.addDependency(mipTasks[scheduledIndex - mipConcurrency], mipTask);
                        !dependency) {
                        return std::unexpected(dependency.error().message);
                    }
                }
                if (auto reservation = budget.reserve(decodeGraph, decodeTask, mipTask, estimatedBytes); !reservation) {
                    return std::unexpected(reservation.error().message);
                }
                decodeTasks.push_back(decodeTask);
                mipTasks.push_back(mipTask);
            }

            const task::TaskNodeHandle finalizeTask = decodeGraph.addTask(
                task::TaskDesc{
                    .name = "FinalizeSceneImages",
                    .category = "SceneLoad",
                },
                [state, candidate, metrics, decodeConcurrency, mipConcurrency, options, system]() {
                    std::lock_guard lock(state->mutex);
                    if (state->cancelRequested.load(std::memory_order_acquire) ||
                        isTerminal(state->progress.status)) {
                        return;
                    }
                    spdlog::info(
                        "[SceneLoad] Images: count={}, elapsed={:.2f} ms, decode task sum={:.2f} ms, mip task sum={:.2f} ms, "
                        "decode peak/limit={}/{}, mip peak/limit={}/{}, workers={}, working budget={} bytes (0=unlimited)",
                        candidate->images().size(),
                        std::chrono::duration<double, std::milli>(SceneLoadClock::now() - metrics->begin).count(),
                        metrics->decode.workNanoseconds.load(std::memory_order_relaxed) / 1.0e6,
                        metrics->mips.workNanoseconds.load(std::memory_order_relaxed) / 1.0e6,
                        metrics->decode.peak.load(std::memory_order_relaxed), decodeConcurrency,
                        metrics->mips.peak.load(std::memory_order_relaxed), mipConcurrency,
                        system->workerCount(), options.maxDecodedBytesInFlight);
                    state->result = std::make_unique<SceneDocument>(std::move(*candidate));
                    state->candidate.reset();
                    state->progress.status = SceneLoadStatus::Succeeded;
                    state->progress.phase = SceneLoadPhase::Completed;
                    state->progress.fraction = 1.0f;
                    state->progress.completedUnits = 1;
                    state->progress.totalUnits = 1;
                    state->progress.currentItem.clear();
                    state->progress.elapsed = SceneLoadClock::now() - state->begin;
                });
            for (const task::TaskNodeHandle mipTask : mipTasks) {
                const auto dependency = decodeGraph.addDependency(mipTask, finalizeTask);
                if (!dependency) {
                    std::lock_guard lock(state->mutex);
                    state->progress.status = SceneLoadStatus::Failed;
                    state->progress.phase = SceneLoadPhase::Failed;
                    state->progress.error = dependency.error().message;
                    return std::unexpected(dependency.error().message);
                }
            }
            if (mipTasks.empty()) {
                const auto dependency = decodeGraph.addDependency(imagesBegin, finalizeTask);
                if (!dependency) {
                    return std::unexpected(dependency.error().message);
                }
            }

            if (candidate->hasDeferredMeshlets()) {
                auto pipeline = std::make_shared<SceneLoadHandle::State::MeshletPipeline>(
                    state, candidate, system, std::move(decodeGraph));
                return pipeline->start();
            }
            return state->submitGraph(std::move(decodeGraph), system);
        });

    auto submitted = system->submit(std::move(graph));
    if (!submitted) {
        std::lock_guard lock(state->mutex);
        state->progress.status = SceneLoadStatus::Failed;
        state->progress.phase = SceneLoadPhase::Failed;
        state->progress.error = submitted.error().message;
        return SceneLoadHandle(std::move(state));
    }
    {
        std::lock_guard lock(state->mutex);
        state->runs.push_back(std::make_shared<task::TaskGraphRun>(std::move(*submitted)));
    }
    return SceneLoadHandle(std::move(state));
}

const char* sceneLoadPhaseName(SceneLoadPhase phase)
{
    switch (phase) {
    case SceneLoadPhase::Idle: return "Idle";
    case SceneLoadPhase::Queued: return "Queued";
    case SceneLoadPhase::Parsing: return "Parsing";
    case SceneLoadPhase::Geometry: return "Geometry";
    case SceneLoadPhase::Images: return "Images";
    case SceneLoadPhase::GPUUpload: return "GPU Upload";
    case SceneLoadPhase::AccelerationStructures: return "Acceleration Structures";
    case SceneLoadPhase::Finalizing: return "Finalizing";
    case SceneLoadPhase::Completed: return "Completed";
    case SceneLoadPhase::Failed: return "Failed";
    case SceneLoadPhase::Cancelled: return "Cancelled";
    }
    return "Unknown";
}

const char* sceneLoadStatusName(SceneLoadStatus status)
{
    switch (status) {
    case SceneLoadStatus::Idle: return "Idle";
    case SceneLoadStatus::Running: return "Running";
    case SceneLoadStatus::Succeeded: return "Succeeded";
    case SceneLoadStatus::Failed: return "Failed";
    case SceneLoadStatus::Cancelled: return "Cancelled";
    }
    return "Unknown";
}

} // namespace metallic::scene
