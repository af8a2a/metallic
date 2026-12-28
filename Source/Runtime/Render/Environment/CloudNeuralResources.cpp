#include "Runtime/Render/Environment/CloudNeuralResources.h"

#include "Runtime/Render/Core/StaticTextureUpload.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanNative.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <utility>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

namespace metallic::render {
namespace {
namespace cloud_neural {

constexpr float kMaxFiniteHalf = 65504.0f;

struct CloudNeuralDeviceCache {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<const CloudNeuralResources>> byCanonicalPath;
};

CloudNeuralMlpMetadataV2 makeLegacyV1Metadata()
{
    CloudNeuralMlpMetadataV2 meta{};
    constexpr char kLegacyTag[] = "water_cumulus_v1";
    static_assert(sizeof(kLegacyTag) <= sizeof(meta.microphysicsTag));
    std::memcpy(meta.microphysicsTag.data(), kLegacyTag, sizeof(kLegacyTag));
    return meta;
}

bool validMicrophysicsTag(const std::array<char, 32>& tag)
{
    size_t terminator = tag.size();
    for (size_t i = 0; i < tag.size(); ++i) {
        if (tag[i] == '\0') {
            terminator = i;
            break;
        }
        const unsigned char c = static_cast<unsigned char>(tag[i]);
        if (c < 0x20u || c > 0x7Eu) { return false; }
    }
    return terminator < tag.size();
}

bool validateMetadataV2(const CloudNeuralMlpMetadataV2& meta, const std::filesystem::path& path, std::string& log)
{
    if (meta.featureSchemaVersion != kCloudNeuralFeatureSchemaV1 ||
        meta.outputSchemaVersion != kCloudNeuralOutputSchemaV1 ||
        meta.activationType != 0u ||
        meta.flags != 0u) {
        log = "Cloud neural MLP v2 schema/activation/flags unsupported at " + path.string();
        return false;
    }
    if (!std::isfinite(meta.expShift) ||
        !std::isfinite(meta.logitMin) || !std::isfinite(meta.logitMax) || !(meta.logitMin < meta.logitMax) ||
        !std::isfinite(meta.whiteFurnaceCap) || meta.whiteFurnaceCap < 0.5f || meta.whiteFurnaceCap > 2.0f ||
        !std::isfinite(meta.singleScatteringAlbedo) ||
        meta.singleScatteringAlbedo < 0.0f || meta.singleScatteringAlbedo > 1.0f ||
        !std::isfinite(meta.reservedOptics)) {
        log = "Cloud neural MLP v2 decode or optics scalars out of valid range at " + path.string();
        return false;
    }
    float phaseWeightSum = 0.0f;
    for (size_t i = 0; i < 3u; ++i) {
        if (!std::isfinite(meta.phaseWeights[i]) || meta.phaseWeights[i] < 0.0f) {
            log = "Cloud neural MLP v2 phase weights invalid at " + path.string();
            return false;
        }
        phaseWeightSum += meta.phaseWeights[i];
        if (!std::isfinite(meta.phaseG[i]) || meta.phaseG[i] < -0.999f || meta.phaseG[i] > 0.999f) {
            log = "Cloud neural MLP v2 phase asymmetry out of [-0.999, 0.999] at " + path.string();
            return false;
        }
    }
    if (std::abs(phaseWeightSum - 1.0f) > 1e-4f) {
        log = "Cloud neural MLP v2 phase weights must sum to 1.0 at " + path.string();
        return false;
    }
    if (!validMicrophysicsTag(meta.microphysicsTag)) {
        log = "Cloud neural MLP v2 microphysicsTag must be null-terminated printable ASCII at " + path.string();
        return false;
    }
    return true;
}

std::pair<uint32_t, uint32_t> expectedLayerDims(const CloudNeuralMlpSpec& spec, uint32_t layerIndex)
{
    if (layerIndex == 0u) {
        return {spec.hiddenDim, spec.inputDim};
    }
    if (layerIndex + 1u == spec.layerCount) {
        return {spec.outputDim, spec.hiddenDim};
    }
    return {spec.hiddenDim, spec.hiddenDim};
}

uint64_t expectedMlpFileBytes(const CloudNeuralMlpSpec& spec, uint32_t headerExtensionBytes)
{
    uint64_t totalParams = 0ull;
    for (uint32_t i = 0; i < spec.layerCount; ++i) {
        const auto [outDim, inDim] = expectedLayerDims(spec, i);
        totalParams += uint64_t(outDim) * uint64_t(inDim) + uint64_t(outDim);
    }
    return uint64_t(sizeof(CloudNeuralMlpFileHeader)) +
        uint64_t(headerExtensionBytes) +
        uint64_t(spec.layerCount) * uint64_t(sizeof(CloudNeuralMlpLayerHeader)) +
        totalParams * uint64_t(sizeof(float));
}

size_t alignUp(size_t value, size_t alignment)
{
    const size_t remainder = value % alignment;
    return remainder == 0 ? value : value + alignment - remainder;
}

uint16_t floatToHalf(float value)
{
    const uint32_t bits = std::bit_cast<uint32_t>(value);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t absBits = bits & 0x7FFFFFFFu;
    if (absBits >= 0x477FE000u) {
        return static_cast<uint16_t>(sign | 0x7BFFu);
    }
    if (absBits < 0x38800000u) {
        const uint32_t exponent = absBits >> 23;
        if (exponent < 102u) { return static_cast<uint16_t>(sign); }
        const uint32_t mantissa = (absBits & 0x007FFFFFu) | 0x00800000u;
        const uint32_t shift = 126u - exponent;
        const uint32_t halfMantissa = mantissa >> shift;
        const uint32_t remainder = mantissa & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1u);
        const uint32_t roundUp =
            (remainder > halfway || (remainder == halfway && (halfMantissa & 1u) != 0u)) ? 1u : 0u;
        return static_cast<uint16_t>(sign | (halfMantissa + roundUp));
    }
    const uint32_t shifted = absBits - 0x38000000u;
    const uint32_t roundBias = 0x00000FFFu + ((shifted >> 13) & 1u);
    return static_cast<uint16_t>(sign | ((shifted + roundBias) >> 13));
}

void appendHalfArray(std::vector<uint8_t>& dst, const std::vector<float>& src)
{
    const size_t base = dst.size();
    dst.resize(base + src.size() * sizeof(uint16_t));
    for (size_t i = 0; i < src.size(); ++i) {
        const uint16_t halfBits = floatToHalf(src[i]);
        std::memcpy(dst.data() + base + i * sizeof(uint16_t), &halfBits, sizeof(uint16_t));
    }
}

void storeLayerOffset(uint32_t layerIndex, uint32_t offset,
    std::array<uint32_t, 4>& offsets0, std::array<uint32_t, 4>& offsets1)
{
    if (layerIndex < 4u) {
        offsets0[layerIndex] = offset;
    } else {
        offsets1[layerIndex - 4u] = offset;
    }
}

Result<> uploadStaticStorageBuffer(Device& device, Queue& graphics, Queue* compute,
    const std::vector<uint8_t>& bytes, BufferUsageBits extraUsage,
    std::unique_ptr<Buffer>& outBuffer, std::string& log)
{
    if (bytes.empty()) {
        log = "Cloud neural weight buffer payload is empty";
        return makeError(Error::InvalidArgument);
    }
    auto staging = device.createBuffer({
        .size = bytes.size(),
        .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
    });
    if (!staging) {
        log = "Failed to allocate cloud neural weight staging buffer";
        return makeError(staging.error());
    }
    void* mapped = (*staging)->map();
    if (!mapped) {
        log = "Failed to map cloud neural weight staging buffer";
        return makeError(Error::Failure);
    }
    std::memcpy(mapped, bytes.data(), bytes.size());
    (*staging)->flush({0, bytes.size()});
    (*staging)->unmap();

    auto buffer = device.createBuffer({
        .size = bytes.size(),
        .structureStride = 0,
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination | extraUsage,
        .memoryLocation = MemoryLocation::Device,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
    });
    if (!buffer) {
        log = "Failed to allocate cloud neural device weight buffer";
        return makeError(buffer.error());
    }

    auto pool = device.createCommandPool(graphics);
    if (!pool) { return makeError(pool.error()); }
    auto commands = (*pool)->createCommandBuffer();
    if (!commands) { return makeError(commands.error()); }
    auto result = (*commands)->begin();
    if (!result) { return result; }
    auto srcSlice = (*staging)->slice({0, bytes.size()});
    if (!srcSlice) { return makeError(srcSlice.error()); }
    auto dstSlice = (*buffer)->slice({0, bytes.size()});
    if (!dstSlice) { return makeError(dstSlice.error()); }
    result = (*commands)->copyBuffer(*srcSlice, *dstSlice);
    if (!result) { return result; }
    BufferBarrierDesc barrier{
        .buffer = buffer->get(),
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
        .range = {.offset = 0, .size = bytes.size()},
    };
    result = (*commands)->synchronize(BarrierDesc{.buffers = {&barrier, 1}});
    if (!result) { return result; }
    result = (*commands)->end();
    if (!result) { return result; }
    result = submitStaticComputeUpload(device, graphics, **commands, compute);
    if (!result) { return result; }
    outBuffer = std::move(*buffer);
    return {};
}

Result<> uploadBindingsBuffer(Device& device, ResourceRegistry& registry, Queue& graphics, Queue* compute,
    const CloudNeuralMlpData& mlp, const CloudNeuralBackendResources& backend,
    std::unique_ptr<Buffer>& outBuffer, ResourceLease& outLease, std::string& log)
{
    GPUCloudNeuralBindings bindings{};
    bindings.weightOffsets0 = backend.weightOffsets0;
    bindings.weightOffsets1 = backend.weightOffsets1;
    bindings.biasOffsets0 = backend.biasOffsets0;
    bindings.biasOffsets1 = backend.biasOffsets1;
    bindings.phaseWeightsAlbedo = {
        mlp.metadata.phaseWeights[0],
        mlp.metadata.phaseWeights[1],
        mlp.metadata.phaseWeights[2],
        mlp.metadata.singleScatteringAlbedo,
    };
    bindings.phaseGAndCap = {
        mlp.metadata.phaseG[0],
        mlp.metadata.phaseG[1],
        mlp.metadata.phaseG[2],
        mlp.metadata.whiteFurnaceCap,
    };
    bindings.decodeParams = {
        mlp.metadata.expShift,
        mlp.metadata.logitMin,
        mlp.metadata.logitMax,
        0.0f,
    };
    bindings.bufferAndDims = {
        backend.lease.shaderIndex(),
        mlp.spec.hiddenDim,
        mlp.spec.hiddenLayerCount,
        mlp.metadata.flags,
    };

    std::vector<uint8_t> bytes(sizeof(GPUCloudNeuralBindings));
    std::memcpy(bytes.data(), &bindings, sizeof(GPUCloudNeuralBindings));
    auto result = uploadStaticStorageBuffer(device, graphics, compute, bytes, BufferUsageBits::None,
        outBuffer, log);
    if (!result) { return result; }
    auto lease = registry.storageBuffer(*outBuffer);
    if (!lease) {
        log = "Failed to register cloud neural bindings buffer descriptor";
        return makeError(lease.error());
    }
    outLease = std::move(*lease);
    return {};
}

Result<> buildPortableBackend(Device& device, ResourceRegistry& registry, Queue& graphics, Queue* compute,
    const CloudNeuralMlpData& mlp, CloudNeuralBackendResources& outBackend, std::string& log)
{
    outBackend.weightOffsets0 = {};
    outBackend.weightOffsets1 = {};
    outBackend.biasOffsets0 = {};
    outBackend.biasOffsets1 = {};
    std::vector<uint8_t> bytes;
    bytes.reserve(32768);
    for (uint32_t i = 0; i < mlp.spec.layerCount; ++i) {
        const auto& layer = mlp.layers[i];
        bytes.resize(alignUp(bytes.size(), 64u), 0u);
        if (bytes.size() > std::numeric_limits<uint32_t>::max()) {
            log = "Portable cloud neural weight buffer exceeded 32-bit byte offset";
            return makeError(Error::InvalidArgument);
        }
        storeLayerOffset(i, static_cast<uint32_t>(bytes.size()), outBackend.weightOffsets0, outBackend.weightOffsets1);
        appendHalfArray(bytes, layer.weights);

        bytes.resize(alignUp(bytes.size(), 16u), 0u);
        if (bytes.size() > std::numeric_limits<uint32_t>::max()) {
            log = "Portable cloud neural bias buffer exceeded 32-bit byte offset";
            return makeError(Error::InvalidArgument);
        }
        storeLayerOffset(i, static_cast<uint32_t>(bytes.size()), outBackend.biasOffsets0, outBackend.biasOffsets1);
        appendHalfArray(bytes, layer.biases);
    }
    bytes.resize(alignUp(bytes.size(), 16u), 0u);

    auto result = uploadStaticStorageBuffer(device, graphics, compute, bytes, BufferUsageBits::None,
        outBackend.buffer, log);
    if (!result) { return result; }
    auto lease = registry.storageBuffer(*outBackend.buffer);
    if (!lease) {
        log = "Failed to register portable cloud neural weight buffer descriptor";
        return makeError(lease.error());
    }
    outBackend.lease = std::move(*lease);
    return {};
}

#ifdef VK_NV_cooperative_vector
Result<> buildCoopVecBackend(Device& device, ResourceRegistry& registry, Queue& graphics, Queue* compute,
    const CloudNeuralMlpData& mlp, CloudNeuralBackendResources& outBackend, std::string& log)
{
    const auto native = vulkan::nativeDevice(device);
    if (native.device == VK_NULL_HANDLE || native.functions == nullptr ||
        native.functions->vkConvertCooperativeVectorMatrixNV == nullptr) {
        log = "Device reported cooperativeVector capability without vkConvertCooperativeVectorMatrixNV";
        return makeError(Error::Unsupported);
    }

    outBackend.weightOffsets0 = {};
    outBackend.weightOffsets1 = {};
    outBackend.biasOffsets0 = {};
    outBackend.biasOffsets1 = {};
    std::vector<uint8_t> bytes;
    bytes.reserve(65536);
    for (uint32_t i = 0; i < mlp.spec.layerCount; ++i) {
        const auto& layer = mlp.layers[i];
        size_t dstSize = 0;
        VkConvertCooperativeVectorMatrixInfoNV info{};
        info.sType = VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV;
        info.pNext = nullptr;
        info.srcSize = layer.weights.size() * sizeof(float);
        info.srcData.hostAddress = layer.weights.data();
        info.pDstSize = &dstSize;
        info.dstData.hostAddress = nullptr;
        info.srcComponentType = VK_COMPONENT_TYPE_FLOAT32_KHR;
        info.dstComponentType = VK_COMPONENT_TYPE_FLOAT16_KHR;
        info.numRows = layer.outDim;
        info.numColumns = layer.inDim;
        info.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
        info.srcStride = layer.inDim * sizeof(float);
        info.dstLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV;
        info.dstStride = 0;

        VkResult vkResult = native.functions->vkConvertCooperativeVectorMatrixNV(native.device, &info);
        if (vkResult != VK_SUCCESS || dstSize == 0) {
            log = "vkConvertCooperativeVectorMatrixNV size query failed for layer " + std::to_string(i) +
                " (VkResult=" + std::to_string(static_cast<int>(vkResult)) + ")";
            return makeError(Error::Failure);
        }

        std::vector<uint8_t> scratch(dstSize + 64u, 0u);
        const auto rawAddress = reinterpret_cast<uintptr_t>(scratch.data());
        const auto alignedAddress = (rawAddress + 63u) & ~uintptr_t(63u);
        auto* alignedDst = reinterpret_cast<uint8_t*>(alignedAddress);
        info.dstData.hostAddress = alignedDst;
        vkResult = native.functions->vkConvertCooperativeVectorMatrixNV(native.device, &info);
        if (vkResult != VK_SUCCESS) {
            log = "vkConvertCooperativeVectorMatrixNV conversion failed for layer " + std::to_string(i) +
                " (VkResult=" + std::to_string(static_cast<int>(vkResult)) + ")";
            return makeError(Error::Failure);
        }

        bytes.resize(alignUp(bytes.size(), 64u), 0u);
        if (bytes.size() > std::numeric_limits<uint32_t>::max() ||
            dstSize > std::numeric_limits<uint32_t>::max() - bytes.size()) {
            log = "CoopVec cloud neural weight buffer exceeded 32-bit byte offset";
            return makeError(Error::InvalidArgument);
        }
        storeLayerOffset(i, static_cast<uint32_t>(bytes.size()), outBackend.weightOffsets0, outBackend.weightOffsets1);
        bytes.insert(bytes.end(), alignedDst, alignedDst + dstSize);

        bytes.resize(alignUp(bytes.size(), 16u), 0u);
        if (bytes.size() > std::numeric_limits<uint32_t>::max()) {
            log = "CoopVec cloud neural bias buffer exceeded 32-bit byte offset";
            return makeError(Error::InvalidArgument);
        }
        storeLayerOffset(i, static_cast<uint32_t>(bytes.size()), outBackend.biasOffsets0, outBackend.biasOffsets1);
        appendHalfArray(bytes, layer.biases);
    }
    bytes.resize(alignUp(bytes.size(), 64u), 0u);

    auto result = uploadStaticStorageBuffer(device, graphics, compute, bytes,
        BufferUsageBits::ShaderDeviceAddress, outBackend.buffer, log);
    if (!result) { return result; }
    const auto nativeBuf = vulkan::nativeBuffer(*outBackend.buffer);
    if (nativeBuf.address != 0 && (nativeBuf.address & 63u) != 0) {
        log = "CoopVec cloud neural device weight buffer is not 64-byte aligned";
        outBackend.buffer.reset();
        return makeError(Error::Failure);
    }
    auto lease = registry.storageBuffer(*outBackend.buffer);
    if (!lease) {
        log = "Failed to register CoopVec cloud neural weight buffer descriptor";
        return makeError(lease.error());
    }
    outBackend.lease = std::move(*lease);
    return {};
}
#endif

} // namespace cloud_neural
} // namespace

std::filesystem::path defaultCloudNeuralMlpPath(CloudNeuralProfile profile)
{
    switch (profile) {
    case CloudNeuralProfile::Performance:
        return std::filesystem::path(PROJECT_SOURCE_DIR "/Asset/Atmosphere/CloudNeural/EnvironmentalCloudMlp_Perf.mcncloud.bin");
    case CloudNeuralProfile::Balanced:
        return std::filesystem::path(PROJECT_SOURCE_DIR "/Asset/Atmosphere/CloudNeural/EnvironmentalCloudMlp.mcncloud.bin");
    case CloudNeuralProfile::Quality:
        return std::filesystem::path(PROJECT_SOURCE_DIR "/Asset/Atmosphere/CloudNeural/EnvironmentalCloudMlp_Quality.mcncloud.bin");
    }
    return std::filesystem::path(PROJECT_SOURCE_DIR "/Asset/Atmosphere/CloudNeural/EnvironmentalCloudMlp.mcncloud.bin");
}

Result<CloudNeuralMlpData> loadCloudNeuralMlpFile(const std::filesystem::path& path, std::string& log)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        log = "Cloud neural MLP weights file not found or unreadable at " + path.string();
        return makeError(Error::InvalidArgument);
    }
    const std::streamoff rawFileSize = file.tellg();
    if (rawFileSize < static_cast<std::streamoff>(sizeof(CloudNeuralMlpFileHeader))) {
        log = "Cloud neural MLP weights file is truncated: " + path.string();
        return makeError(Error::InvalidArgument);
    }

    file.seekg(0, std::ios::beg);
    CloudNeuralMlpFileHeader header{};
    if (!file.read(reinterpret_cast<char*>(&header), sizeof(header))) {
        log = "Failed to read cloud neural MLP file header from " + path.string();
        return makeError(Error::Failure);
    }
    const bool supportedVersion = header.version == kCloudNeuralMlpVersion1 ||
        header.version == kCloudNeuralMlpVersion2;
    const bool validHiddenDim = header.hiddenDim >= kCloudNeuralMlpMinHiddenDim &&
        header.hiddenDim <= kCloudNeuralMlpMaxHiddenDim &&
        (header.hiddenDim % 16u) == 0u;
    const bool validDepth = header.hiddenLayerCount >= kCloudNeuralMlpMinHiddenLayers &&
        header.hiddenLayerCount <= kCloudNeuralMlpMaxHiddenLayers &&
        header.layerCount == header.hiddenLayerCount + 1u &&
        header.layerCount <= kCloudNeuralMlpMaxLayers;
    if (header.magic != kCloudNeuralMlpMagic ||
        !supportedVersion ||
        header.inputDim != kCloudNeuralMlpInputDim ||
        header.outputDim != kCloudNeuralMlpOutputDim ||
        !validHiddenDim ||
        !validDepth) {
        log = "Cloud neural MLP file header validation failed at " + path.string();
        return makeError(Error::InvalidArgument);
    }

    CloudNeuralMlpMetadataV2 metadata{};
    if (header.version == kCloudNeuralMlpVersion1) {
        if (header.headerExtensionBytes != 0u) {
            log = "Cloud neural MLP v1 file header must have zero headerExtensionBytes at " + path.string();
            return makeError(Error::InvalidArgument);
        }
        metadata = cloud_neural::makeLegacyV1Metadata();
    } else {
        if (header.headerExtensionBytes != sizeof(CloudNeuralMlpMetadataV2)) {
            log = "Cloud neural MLP v2 headerExtensionBytes mismatch at " + path.string() +
                " (expected " + std::to_string(sizeof(CloudNeuralMlpMetadataV2)) + ", got " +
                std::to_string(header.headerExtensionBytes) + ")";
            return makeError(Error::InvalidArgument);
        }
        if (static_cast<uint64_t>(rawFileSize) < sizeof(CloudNeuralMlpFileHeader) + header.headerExtensionBytes) {
            log = "Cloud neural MLP v2 file truncated before metadata end at " + path.string();
            return makeError(Error::InvalidArgument);
        }
        if (!file.read(reinterpret_cast<char*>(&metadata), sizeof(metadata))) {
            log = "Failed to read cloud neural MLP v2 metadata from " + path.string();
            return makeError(Error::Failure);
        }
        if (!cloud_neural::validateMetadataV2(metadata, path, log)) {
            return makeError(Error::InvalidArgument);
        }
    }

    CloudNeuralMlpSpec spec{
        .inputDim = header.inputDim,
        .hiddenDim = header.hiddenDim,
        .hiddenLayerCount = header.hiddenLayerCount,
        .outputDim = header.outputDim,
        .layerCount = header.layerCount,
        .featureSchemaVersion = metadata.featureSchemaVersion,
    };

    const uint64_t expectedBytes = cloud_neural::expectedMlpFileBytes(spec, header.headerExtensionBytes);
    if (static_cast<uint64_t>(rawFileSize) != expectedBytes) {
        log = "Cloud neural MLP weights file size mismatch at " + path.string() +
            " (expected " + std::to_string(expectedBytes) + " bytes, got " +
            std::to_string(static_cast<uint64_t>(rawFileSize)) + ")";
        return makeError(Error::InvalidArgument);
    }

    CloudNeuralMlpData data{};
    data.spec = spec;
    data.metadata = metadata;
    data.layers.resize(spec.layerCount);
    for (uint32_t i = 0; i < spec.layerCount; ++i) {
        CloudNeuralMlpLayerHeader layerHeader{};
        if (!file.read(reinterpret_cast<char*>(&layerHeader), sizeof(layerHeader))) {
            log = "Failed to read cloud neural MLP layer header " + std::to_string(i);
            return makeError(Error::Failure);
        }
        const auto [expectedOut, expectedIn] = cloud_neural::expectedLayerDims(spec, i);
        const uint32_t expectedWeights = expectedOut * expectedIn;
        if (layerHeader.outDim != expectedOut || layerHeader.inDim != expectedIn ||
            layerHeader.weightCount != expectedWeights || layerHeader.biasCount != expectedOut) {
            log = "Cloud neural MLP layer " + std::to_string(i) + " dimensions mismatch at " + path.string();
            return makeError(Error::InvalidArgument);
        }
        auto& layer = data.layers[i];
        layer.outDim = layerHeader.outDim;
        layer.inDim = layerHeader.inDim;
        layer.weights.resize(layerHeader.weightCount);
        layer.biases.resize(layerHeader.biasCount);
        if (!file.read(reinterpret_cast<char*>(layer.weights.data()),
                static_cast<std::streamsize>(layer.weights.size() * sizeof(float))) ||
            !file.read(reinterpret_cast<char*>(layer.biases.data()),
                static_cast<std::streamsize>(layer.biases.size() * sizeof(float)))) {
            log = "Failed to read cloud neural MLP layer " + std::to_string(i) + " tensor payload";
            return makeError(Error::Failure);
        }
        const auto validTensor = [](const std::vector<float>& values) {
            return std::ranges::all_of(values, [](float v) {
                return std::isfinite(v) && std::abs(v) <= cloud_neural::kMaxFiniteHalf;
            });
        };
        if (!validTensor(layer.weights) || !validTensor(layer.biases)) {
            log = "Cloud neural MLP layer " + std::to_string(i) +
                " contains non-finite or FP16-out-of-range values at " + path.string();
            return makeError(Error::InvalidArgument);
        }
    }
    return data;
}

Result<std::shared_ptr<const CloudNeuralResources>> cloudNeuralResourcesFromPath(
    Device& device, ResourceRegistry& registry, const std::filesystem::path& path, std::string& log)
{
    static const char kCacheKey = 0;
    auto state = device.sharedState(&kCacheKey, []() -> Result<std::shared_ptr<void>> {
        return std::make_shared<cloud_neural::CloudNeuralDeviceCache>();
    });
    if (!state) { return makeError(state.error()); }
    auto cache = std::static_pointer_cast<cloud_neural::CloudNeuralDeviceCache>(*state);

    std::error_code ec;
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(path, ec);
    const std::string cacheKey = (ec ? path.lexically_normal() : canonical).generic_string();

    std::scoped_lock lock(cache->mutex);
    if (const auto it = cache->byCanonicalPath.find(cacheKey); it != cache->byCanonicalPath.end()) {
        return it->second;
    }

    auto* graphics = device.getQueue(QueueType::Graphics);
    if (!graphics) {
        log = "Cloud neural weight upload requires a graphics queue";
        return makeError(Error::Unsupported);
    }
    auto* compute = device.getQueue(QueueType::Compute);
    auto mlp = loadCloudNeuralMlpFile(path, log);
    if (!mlp) { return makeError(mlp.error()); }

    auto resources = std::make_shared<CloudNeuralResources>();
    resources->spec = mlp->spec;
    resources->metadata = mlp->metadata;
    auto portableResult = cloud_neural::buildPortableBackend(device, registry, *graphics, compute, *mlp,
        resources->portable, log);
    if (!portableResult) { return makeError(portableResult.error()); }
    auto portableBindingsResult = cloud_neural::uploadBindingsBuffer(device, registry, *graphics, compute, *mlp,
        resources->portable, resources->portableBindingsBuffer, resources->portableBindingsLease, log);
    if (!portableBindingsResult) { return makeError(portableBindingsResult.error()); }

#ifdef VK_NV_cooperative_vector
    if (device.capabilities().cooperativeVector) {
        auto coopResult = cloud_neural::buildCoopVecBackend(device, registry, *graphics, compute, *mlp,
            resources->coopVec, log);
        if (!coopResult) { return makeError(coopResult.error()); }
        auto coopBindingsResult = cloud_neural::uploadBindingsBuffer(device, registry, *graphics, compute, *mlp,
            resources->coopVec, resources->coopVecBindingsBuffer, resources->coopVecBindingsLease, log);
        if (!coopBindingsResult) { return makeError(coopBindingsResult.error()); }
    }
#endif

    spdlog::info("[CloudNeural] Uploaded EVNCS {}x{} MLP '{}' (tag={}, portable={} B, coopVec={} B)",
        resources->spec.hiddenLayerCount, resources->spec.hiddenDim,
        path.filename().string(), resources->metadata.microphysicsTag.data(),
        resources->portable.buffer->desc().size,
        resources->coopVec.valid() ? resources->coopVec.buffer->desc().size : uint64_t{0});
    cache->byCanonicalPath.emplace(cacheKey, resources);
    return resources;
}

Result<std::shared_ptr<const CloudNeuralResources>> cloudNeuralResources(
    Device& device, ResourceRegistry& registry, CloudNeuralProfile profile, std::string& log)
{
    return cloudNeuralResourcesFromPath(device, registry, defaultCloudNeuralMlpPath(profile), log);
}

Result<std::shared_ptr<const CloudNeuralResources>> cloudNeuralResources(
    Device& device, ResourceRegistry& registry, std::string& log)
{
    return cloudNeuralResources(device, registry, CloudNeuralProfile::Balanced, log);
}

} // namespace metallic::render
