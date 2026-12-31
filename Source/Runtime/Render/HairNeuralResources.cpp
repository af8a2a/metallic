#include "Runtime/Render/HairNeuralResources.h"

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
namespace hair_neural {

constexpr float kMaxFiniteHalf = 65504.0f;

struct HairNeuralDeviceCache {
    std::mutex mutex;
    std::unordered_map<std::string, std::shared_ptr<const HairNeuralResources>> byCanonicalPath;
};

bool validMaterialTag(const std::array<char, 32>& tag)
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

bool validateHairMetadata(const HairNeuralMlpMetadata& meta, const std::filesystem::path& path, std::string& log)
{
    const bool validSchema =
        meta.featureSchemaVersion == kHairNeuralFeatureSchemaV2 ||
        meta.featureSchemaVersion == kHairNeuralFeatureSchemaV3 ||
        meta.featureSchemaVersion == kHairNeuralFeatureSchemaV4;
    if (!validSchema ||
        meta.outputMode != kHairNeuralOutputModeExp3 ||
        meta.activationType != 0u ||
        (meta.flags & ~kHairNeuralFlagFullGamut) != 0u) {
        log = "Hair neural MLP metadata schema/outputMode/activation/flags unsupported at " + path.string();
        return false;
    }
    if (!std::isfinite(meta.outputScale) || meta.outputScale < 0.5f || meta.outputScale > 2.0f ||
        !std::isfinite(meta.outputBias) ||
        !std::isfinite(meta.logitMin) || !std::isfinite(meta.logitMax) || !(meta.logitMin < meta.logitMax)) {
        log = "Hair neural MLP decode scalars out of valid range at " + path.string();
        return false;
    }
    if (!validMaterialTag(meta.materialTag)) {
        log = "Hair neural MLP materialTag must be null-terminated printable ASCII at " + path.string();
        return false;
    }
    return true;
}

std::pair<uint32_t, uint32_t> expectedHairLayerDims(const HairNeuralMlpSpec& spec, uint32_t layerIndex)
{
    if (layerIndex == 0u) {
        return {spec.hiddenDim, spec.inputDim};
    }
    if (layerIndex + 1u == spec.layerCount) {
        return {spec.outputDim, spec.hiddenDim};
    }
    return {spec.hiddenDim, spec.hiddenDim};
}

uint64_t expectedHairMlpFileBytes(const HairNeuralMlpSpec& spec, uint32_t metadataBytes)
{
    uint64_t totalParams = 0ull;
    for (uint32_t i = 0; i < spec.layerCount; ++i) {
        const auto [outDim, inDim] = expectedHairLayerDims(spec, i);
        totalParams += uint64_t(outDim) * uint64_t(inDim) + uint64_t(outDim);
    }
    return uint64_t(sizeof(HairNeuralMlpFileHeader)) +
        uint64_t(metadataBytes) +
        uint64_t(spec.layerCount) * uint64_t(sizeof(HairNeuralMlpLayerHeader)) +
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
        log = "Hair neural weight buffer payload is empty";
        return makeError(Error::InvalidArgument);
    }
    auto staging = device.createBuffer({
        .size = bytes.size(),
        .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
    });
    if (!staging) {
        log = "Failed to allocate hair neural weight staging buffer";
        return makeError(staging.error());
    }
    void* mapped = (*staging)->map();
    if (!mapped) {
        log = "Failed to map hair neural weight staging buffer";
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
        log = "Failed to allocate hair neural device weight buffer";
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

Result<> uploadHairBindingsBuffer(Device& device, ResourceRegistry& registry, Queue& graphics, Queue* compute,
    const HairNeuralMlpData& mlp, const HairNeuralBackendResources& backend,
    std::unique_ptr<Buffer>& outBuffer, ResourceLease& outLease, std::string& log)
{
    GPUHairNeuralBindings bindings{};
    bindings.weightOffsets0 = backend.weightOffsets0;
    bindings.weightOffsets1 = backend.weightOffsets1;
    bindings.biasOffsets0 = backend.biasOffsets0;
    bindings.biasOffsets1 = backend.biasOffsets1;
    bindings.decodeParams = {
        mlp.metadata.logitMin,
        mlp.metadata.logitMax,
        mlp.metadata.outputBias,  // expShift (3.0)
        mlp.metadata.outputScale, // whiteFurnaceCap (1.05)
    };
    bindings.bufferAndDims = {
        backend.lease.shaderIndex(),
        mlp.spec.hiddenDim,
        mlp.spec.hiddenLayerCount,
        mlp.metadata.flags,
    };

    std::vector<uint8_t> bytes(sizeof(GPUHairNeuralBindings));
    std::memcpy(bytes.data(), &bindings, sizeof(GPUHairNeuralBindings));
    auto result = uploadStaticStorageBuffer(device, graphics, compute, bytes, BufferUsageBits::None,
        outBuffer, log);
    if (!result) { return result; }
    auto lease = registry.storageBuffer(*outBuffer);
    if (!lease) {
        log = "Failed to register hair neural bindings buffer descriptor";
        return makeError(lease.error());
    }
    outLease = std::move(*lease);
    return {};
}

Result<> buildHairPortableBackend(Device& device, ResourceRegistry& registry, Queue& graphics, Queue* compute,
    const HairNeuralMlpData& mlp, HairNeuralBackendResources& outBackend, std::string& log)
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
            log = "Portable hair neural weight buffer exceeded 32-bit byte offset";
            return makeError(Error::InvalidArgument);
        }
        storeLayerOffset(i, static_cast<uint32_t>(bytes.size()), outBackend.weightOffsets0, outBackend.weightOffsets1);
        appendHalfArray(bytes, layer.weights);

        bytes.resize(alignUp(bytes.size(), 16u), 0u);
        if (bytes.size() > std::numeric_limits<uint32_t>::max()) {
            log = "Portable hair neural bias buffer exceeded 32-bit byte offset";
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
        log = "Failed to register portable hair neural weight buffer descriptor";
        return makeError(lease.error());
    }
    outBackend.lease = std::move(*lease);
    return {};
}

#ifdef VK_NV_cooperative_vector
Result<> buildHairCoopVecBackend(Device& device, ResourceRegistry& registry, Queue& graphics, Queue* compute,
    const HairNeuralMlpData& mlp, HairNeuralBackendResources& outBackend, std::string& log)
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
            log = "vkConvertCooperativeVectorMatrixNV size query failed for hair layer " + std::to_string(i) +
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
            log = "vkConvertCooperativeVectorMatrixNV conversion failed for hair layer " + std::to_string(i) +
                " (VkResult=" + std::to_string(static_cast<int>(vkResult)) + ")";
            return makeError(Error::Failure);
        }

        bytes.resize(alignUp(bytes.size(), 64u), 0u);
        if (bytes.size() > std::numeric_limits<uint32_t>::max() ||
            dstSize > std::numeric_limits<uint32_t>::max() - bytes.size()) {
            log = "CoopVec hair neural weight buffer exceeded 32-bit byte offset";
            return makeError(Error::InvalidArgument);
        }
        storeLayerOffset(i, static_cast<uint32_t>(bytes.size()), outBackend.weightOffsets0, outBackend.weightOffsets1);
        bytes.insert(bytes.end(), alignedDst, alignedDst + dstSize);

        bytes.resize(alignUp(bytes.size(), 16u), 0u);
        if (bytes.size() > std::numeric_limits<uint32_t>::max()) {
            log = "CoopVec hair neural bias buffer exceeded 32-bit byte offset";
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
        log = "CoopVec hair neural device weight buffer is not 64-byte aligned";
        outBackend.buffer.reset();
        return makeError(Error::Failure);
    }
    auto lease = registry.storageBuffer(*outBackend.buffer);
    if (!lease) {
        log = "Failed to register CoopVec hair neural weight buffer descriptor";
        return makeError(lease.error());
    }
    outBackend.lease = std::move(*lease);
    return {};
}
#endif

} // namespace hair_neural
} // namespace

std::filesystem::path defaultHairNeuralMlpPath(HairNeuralProfile profile)
{
    switch (profile) {
    case HairNeuralProfile::Performance:
        return std::filesystem::path(PROJECT_SOURCE_DIR "/Asset/Strands/HairNeural/HairMs_Perf.nmmlp.bin");
    case HairNeuralProfile::Balanced:
        return std::filesystem::path(PROJECT_SOURCE_DIR "/Asset/Strands/HairNeural/HairMs_Balanced.nmmlp.bin");
    case HairNeuralProfile::Quality:
        return std::filesystem::path(PROJECT_SOURCE_DIR "/Asset/Strands/HairNeural/HairMs_Quality.nmmlp.bin");
    }
    return std::filesystem::path(PROJECT_SOURCE_DIR "/Asset/Strands/HairNeural/HairMs_Balanced.nmmlp.bin");
}

Result<HairNeuralMlpData> loadHairNeuralMlpFile(const std::filesystem::path& path, std::string& log)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) {
        log = "Hair neural MLP weights file not found or unreadable at " + path.string();
        return makeError(Error::InvalidArgument);
    }
    const std::streamoff rawFileSize = file.tellg();
    if (rawFileSize < static_cast<std::streamoff>(sizeof(HairNeuralMlpFileHeader))) {
        log = "Hair neural MLP weights file is truncated: " + path.string();
        return makeError(Error::InvalidArgument);
    }

    file.seekg(0, std::ios::beg);
    HairNeuralMlpFileHeader header{};
    if (!file.read(reinterpret_cast<char*>(&header), sizeof(header))) {
        log = "Failed to read hair neural MLP file header from " + path.string();
        return makeError(Error::Failure);
    }
    const bool validHiddenDim = header.hiddenDim >= kHairNeuralMlpMinHiddenDim &&
        header.hiddenDim <= kHairNeuralMlpMaxHiddenDim &&
        (header.hiddenDim % 16u) == 0u;
    const bool validDepth = header.hiddenLayerCount >= kHairNeuralMlpMinHiddenLayers &&
        header.hiddenLayerCount <= kHairNeuralMlpMaxHiddenLayers &&
        header.layerCount == header.hiddenLayerCount + 1u &&
        header.layerCount <= kHairNeuralMlpMaxLayers;
    if (header.magic != kHairNeuralMlpMagic ||
        header.version != kHairNeuralMlpVersion ||
        header.inputDim != kHairNeuralMlpInputDim ||
        header.outputDim != kHairNeuralMlpOutputDim ||
        !validHiddenDim ||
        !validDepth ||
        header.metadataBytes != sizeof(HairNeuralMlpMetadata)) {
        log = "Hair neural MLP file header validation failed at " + path.string();
        return makeError(Error::InvalidArgument);
    }

    if (static_cast<uint64_t>(rawFileSize) < sizeof(HairNeuralMlpFileHeader) + header.metadataBytes) {
        log = "Hair neural MLP file truncated before metadata end at " + path.string();
        return makeError(Error::InvalidArgument);
    }

    HairNeuralMlpMetadata metadata{};
    if (!file.read(reinterpret_cast<char*>(&metadata), sizeof(metadata))) {
        log = "Failed to read hair neural MLP metadata from " + path.string();
        return makeError(Error::Failure);
    }
    if (!hair_neural::validateHairMetadata(metadata, path, log)) {
        return makeError(Error::InvalidArgument);
    }

    HairNeuralMlpSpec spec{
        .inputDim = header.inputDim,
        .hiddenDim = header.hiddenDim,
        .hiddenLayerCount = header.hiddenLayerCount,
        .outputDim = header.outputDim,
        .layerCount = header.layerCount,
        .featureSchemaVersion = metadata.featureSchemaVersion,
    };

    const uint64_t expectedBytes = hair_neural::expectedHairMlpFileBytes(spec, header.metadataBytes);
    if (static_cast<uint64_t>(rawFileSize) != expectedBytes) {
        log = "Hair neural MLP weights file size mismatch at " + path.string() +
            " (expected " + std::to_string(expectedBytes) + " bytes, got " +
            std::to_string(static_cast<uint64_t>(rawFileSize)) + ")";
        return makeError(Error::InvalidArgument);
    }

    HairNeuralMlpData data{};
    data.spec = spec;
    data.metadata = metadata;
    data.layers.resize(spec.layerCount);
    for (uint32_t i = 0; i < spec.layerCount; ++i) {
        HairNeuralMlpLayerHeader layerHeader{};
        if (!file.read(reinterpret_cast<char*>(&layerHeader), sizeof(layerHeader))) {
            log = "Failed to read hair neural MLP layer header " + std::to_string(i);
            return makeError(Error::Failure);
        }
        const auto [expectedOut, expectedIn] = hair_neural::expectedHairLayerDims(spec, i);
        const uint32_t expectedWeights = expectedOut * expectedIn;
        if (layerHeader.outDim != expectedOut || layerHeader.inDim != expectedIn ||
            layerHeader.weightCount != expectedWeights || layerHeader.biasCount != expectedOut) {
            log = "Hair neural MLP layer " + std::to_string(i) + " dimensions mismatch at " + path.string();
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
            log = "Failed to read hair neural MLP layer " + std::to_string(i) + " tensor payload";
            return makeError(Error::Failure);
        }
        const auto validTensor = [](const std::vector<float>& values) {
            return std::ranges::all_of(values, [](float v) {
                return std::isfinite(v) && std::abs(v) <= hair_neural::kMaxFiniteHalf;
            });
        };
        if (!validTensor(layer.weights) || !validTensor(layer.biases)) {
            log = "Hair neural MLP layer " + std::to_string(i) +
                " contains non-finite or FP16-out-of-range values at " + path.string();
            return makeError(Error::InvalidArgument);
        }
    }
    return data;
}

Result<> saveHairNeuralMlpFile(
    const std::filesystem::path& path,
    const HairNeuralMlpData& data,
    std::string& log)
{
    const bool validHiddenDim = data.spec.hiddenDim >= kHairNeuralMlpMinHiddenDim &&
        data.spec.hiddenDim <= kHairNeuralMlpMaxHiddenDim &&
        (data.spec.hiddenDim % 16u) == 0u;
    const bool validDepth = data.spec.hiddenLayerCount >= kHairNeuralMlpMinHiddenLayers &&
        data.spec.hiddenLayerCount <= kHairNeuralMlpMaxHiddenLayers &&
        data.spec.layerCount == data.spec.hiddenLayerCount + 1u &&
        data.spec.layerCount <= kHairNeuralMlpMaxLayers &&
        data.layers.size() == data.spec.layerCount;
    if (data.spec.inputDim != kHairNeuralMlpInputDim ||
        data.spec.outputDim != kHairNeuralMlpOutputDim ||
        !validHiddenDim || !validDepth) {
        log = "Hair neural MLP save rejected invalid spec for " + path.string();
        return makeError(Error::InvalidArgument);
    }
    if (!hair_neural::validateHairMetadata(data.metadata, path, log)) {
        return makeError(Error::InvalidArgument);
    }
    for (uint32_t i = 0; i < data.spec.layerCount; ++i) {
        const auto [expectedOut, expectedIn] = hair_neural::expectedHairLayerDims(data.spec, i);
        const auto& layer = data.layers[i];
        if (layer.outDim != expectedOut || layer.inDim != expectedIn ||
            layer.weights.size() != size_t(expectedOut) * size_t(expectedIn) ||
            layer.biases.size() != size_t(expectedOut)) {
            log = "Hair neural MLP save layer " + std::to_string(i) + " shape mismatch";
            return makeError(Error::InvalidArgument);
        }
        const auto validTensor = [](const std::vector<float>& values) {
            return std::ranges::all_of(values, [](float v) {
                return std::isfinite(v) && std::abs(v) <= hair_neural::kMaxFiniteHalf;
            });
        };
        if (!validTensor(layer.weights) || !validTensor(layer.biases)) {
            log = "Hair neural MLP save layer " + std::to_string(i) + " contains non-finite/FP16-OOB values";
            return makeError(Error::InvalidArgument);
        }
    }

    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
    }
    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        log = "Failed to open hair neural MLP output file for writing: " + path.string();
        return makeError(Error::Failure);
    }

    HairNeuralMlpFileHeader header{};
    header.magic = kHairNeuralMlpMagic;
    header.version = kHairNeuralMlpVersion;
    header.inputDim = data.spec.inputDim;
    header.hiddenDim = data.spec.hiddenDim;
    header.hiddenLayerCount = data.spec.hiddenLayerCount;
    header.outputDim = data.spec.outputDim;
    header.layerCount = data.spec.layerCount;
    header.metadataBytes = sizeof(HairNeuralMlpMetadata);
    file.write(reinterpret_cast<const char*>(&header), sizeof(header));
    file.write(reinterpret_cast<const char*>(&data.metadata), sizeof(data.metadata));
    for (uint32_t i = 0; i < data.spec.layerCount; ++i) {
        const auto& layer = data.layers[i];
        HairNeuralMlpLayerHeader lh{};
        lh.outDim = layer.outDim;
        lh.inDim = layer.inDim;
        lh.weightCount = static_cast<uint32_t>(layer.weights.size());
        lh.biasCount = static_cast<uint32_t>(layer.biases.size());
        file.write(reinterpret_cast<const char*>(&lh), sizeof(lh));
        file.write(reinterpret_cast<const char*>(layer.weights.data()),
            static_cast<std::streamsize>(layer.weights.size() * sizeof(float)));
        file.write(reinterpret_cast<const char*>(layer.biases.data()),
            static_cast<std::streamsize>(layer.biases.size() * sizeof(float)));
    }
    if (!file.good()) {
        log = "Failed writing hair neural MLP payload to " + path.string();
        return makeError(Error::Failure);
    }
    return {};
}

Result<std::shared_ptr<const HairNeuralResources>> hairNeuralResourcesFromPath(
    Device& device, ResourceRegistry& registry, const std::filesystem::path& path, std::string& log)
{
    static const char kCacheKey = 0;
    auto state = device.sharedState(&kCacheKey, []() -> Result<std::shared_ptr<void>> {
        return std::make_shared<hair_neural::HairNeuralDeviceCache>();
    });
    if (!state) { return makeError(state.error()); }
    auto cache = std::static_pointer_cast<hair_neural::HairNeuralDeviceCache>(*state);

    std::error_code ec;
    const std::filesystem::path canonical = std::filesystem::weakly_canonical(path, ec);
    const std::string cacheKey = (ec ? path.lexically_normal() : canonical).generic_string();

    std::scoped_lock lock(cache->mutex);
    if (const auto it = cache->byCanonicalPath.find(cacheKey); it != cache->byCanonicalPath.end()) {
        return it->second;
    }

    auto* graphics = device.getQueue(QueueType::Graphics);
    if (!graphics) {
        log = "Hair neural weight upload requires a graphics queue";
        return makeError(Error::Unsupported);
    }
    auto* compute = device.getQueue(QueueType::Compute);
    auto mlp = loadHairNeuralMlpFile(path, log);
    if (!mlp) { return makeError(mlp.error()); }

    auto resources = std::make_shared<HairNeuralResources>();
    resources->spec = mlp->spec;
    resources->metadata = mlp->metadata;
    resources->sourceData = *mlp;
    auto portableResult = hair_neural::buildHairPortableBackend(device, registry, *graphics, compute, *mlp,
        resources->portable, log);
    if (!portableResult) { return makeError(portableResult.error()); }
    auto portableBindingsResult = hair_neural::uploadHairBindingsBuffer(device, registry, *graphics, compute, *mlp,
        resources->portable, resources->portableBindingsBuffer, resources->portableBindingsLease, log);
    if (!portableBindingsResult) { return makeError(portableBindingsResult.error()); }

#ifdef VK_NV_cooperative_vector
    if (device.capabilities().cooperativeVector) {
        auto coopResult = hair_neural::buildHairCoopVecBackend(device, registry, *graphics, compute, *mlp,
            resources->coopVec, log);
        if (!coopResult) { return makeError(coopResult.error()); }
        auto coopBindingsResult = hair_neural::uploadHairBindingsBuffer(device, registry, *graphics, compute, *mlp,
            resources->coopVec, resources->coopVecBindingsBuffer, resources->coopVecBindingsLease, log);
        if (!coopBindingsResult) { return makeError(coopBindingsResult.error()); }
    }
#endif

    spdlog::info("[HairNeural] Uploaded {}x{} MLP '{}' (schema=v{}, tag={}, portable={} B, coopVec={} B)",
        resources->spec.hiddenLayerCount, resources->spec.hiddenDim,
        path.filename().string(), resources->spec.featureSchemaVersion, resources->metadata.materialTag.data(),
        resources->portable.buffer->desc().size,
        resources->coopVec.valid() ? resources->coopVec.buffer->desc().size : uint64_t{0});
    cache->byCanonicalPath.emplace(cacheKey, resources);
    return resources;
}

Result<std::shared_ptr<const HairNeuralResources>> hairNeuralResources(
    Device& device, ResourceRegistry& registry, HairNeuralProfile profile, std::string& log)
{
    return hairNeuralResourcesFromPath(device, registry, defaultHairNeuralMlpPath(profile), log);
}

#ifdef VK_NV_cooperative_vector
namespace {

VkComponentTypeKHR toVkHairCoopVecComponentType(HairCoopVecComponentType type)
{
    return type == HairCoopVecComponentType::Float32
        ? VK_COMPONENT_TYPE_FLOAT32_KHR
        : VK_COMPONENT_TYPE_FLOAT16_KHR;
}

VkCooperativeVectorMatrixLayoutNV toVkHairCoopVecLayout(HairCoopVecLayout layout)
{
    switch (layout) {
    case HairCoopVecLayout::RowMajor:
        return VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
    case HairCoopVecLayout::InferencingOptimal:
        return VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_INFERENCING_OPTIMAL_NV;
    case HairCoopVecLayout::TrainingOptimal:
        return VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_TRAINING_OPTIMAL_NV;
    }
    return VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
}

bool addressRangesOverlap(uint64_t aAddr, size_t aSize, uint64_t bAddr, size_t bSize)
{
    if (aSize == 0u || bSize == 0u) { return false; }
    const uint64_t aEnd = aAddr + static_cast<uint64_t>(aSize);
    const uint64_t bEnd = bAddr + static_cast<uint64_t>(bSize);
    return (aAddr < bEnd) && (bAddr < aEnd);
}

} // namespace
#endif

Result<size_t> queryHairCoopVecMatrixSize(
    Device& device,
    uint32_t rows,
    uint32_t cols,
    HairCoopVecComponentType compType,
    HairCoopVecLayout layout,
    std::string& log)
{
#ifdef VK_NV_cooperative_vector
    if (!device.capabilities().cooperativeVector) {
        log = "queryHairCoopVecMatrixSize requires VK_NV_cooperative_vector";
        return makeError(Error::Unsupported);
    }
    if (rows == 0u || cols == 0u) {
        log = "queryHairCoopVecMatrixSize requires non-zero dimensions";
        return makeError(Error::InvalidArgument);
    }
    const auto native = vulkan::nativeDevice(device);
    if (native.device == VK_NULL_HANDLE || native.functions == nullptr ||
        native.functions->vkConvertCooperativeVectorMatrixNV == nullptr) {
        log = "vkConvertCooperativeVectorMatrixNV function pointer unavailable";
        return makeError(Error::Unsupported);
    }
    const size_t elemBytes = compType == HairCoopVecComponentType::Float32 ? sizeof(float) : sizeof(uint16_t);
    size_t dstSize = 0u;
    VkConvertCooperativeVectorMatrixInfoNV info{};
    info.sType = VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV;
    info.srcSize = size_t(rows) * size_t(cols) * elemBytes;
    info.srcData.hostAddress = nullptr;
    info.pDstSize = &dstSize;
    info.dstData.hostAddress = nullptr;
    info.srcComponentType = toVkHairCoopVecComponentType(compType);
    info.dstComponentType = toVkHairCoopVecComponentType(compType);
    info.numRows = rows;
    info.numColumns = cols;
    info.srcLayout = VK_COOPERATIVE_VECTOR_MATRIX_LAYOUT_ROW_MAJOR_NV;
    info.srcStride = cols * elemBytes;
    info.dstLayout = toVkHairCoopVecLayout(layout);
    info.dstStride = layout == HairCoopVecLayout::RowMajor ? (cols * elemBytes) : 0u;

    const VkResult vr = native.functions->vkConvertCooperativeVectorMatrixNV(native.device, &info);
    if (vr != VK_SUCCESS || dstSize == 0u) {
        log = "vkConvertCooperativeVectorMatrixNV size query failed (VkResult=" +
            std::to_string(static_cast<int>(vr)) + ")";
        return makeError(Error::Failure);
    }
    return dstSize;
#else
    (void)device; (void)rows; (void)cols; (void)compType; (void)layout;
    log = "Built without VK_NV_cooperative_vector headers";
    return makeError(Error::Unsupported);
#endif
}

Result<std::vector<uint8_t>> convertHairCoopVecMatrixHost(
    Device& device,
    uint32_t rows,
    uint32_t cols,
    const void* srcData,
    size_t srcSize,
    uint32_t srcStride,
    HairCoopVecComponentType srcType,
    HairCoopVecLayout srcLayout,
    HairCoopVecComponentType dstType,
    HairCoopVecLayout dstLayout,
    std::string& log)
{
#ifdef VK_NV_cooperative_vector
    if (!device.capabilities().cooperativeVector) {
        log = "convertHairCoopVecMatrixHost requires VK_NV_cooperative_vector";
        return makeError(Error::Unsupported);
    }
    if (srcData == nullptr || srcSize == 0u || rows == 0u || cols == 0u) {
        log = "convertHairCoopVecMatrixHost received invalid source matrix";
        return makeError(Error::InvalidArgument);
    }
    const auto native = vulkan::nativeDevice(device);
    if (native.device == VK_NULL_HANDLE || native.functions == nullptr ||
        native.functions->vkConvertCooperativeVectorMatrixNV == nullptr) {
        log = "vkConvertCooperativeVectorMatrixNV function pointer unavailable";
        return makeError(Error::Unsupported);
    }
    const size_t dstElemBytes = dstType == HairCoopVecComponentType::Float32 ? sizeof(float) : sizeof(uint16_t);
    size_t dstSize = 0u;
    VkConvertCooperativeVectorMatrixInfoNV info{};
    info.sType = VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV;
    info.srcSize = srcSize;
    info.srcData.hostAddress = srcData;
    info.pDstSize = &dstSize;
    info.dstData.hostAddress = nullptr;
    info.srcComponentType = toVkHairCoopVecComponentType(srcType);
    info.dstComponentType = toVkHairCoopVecComponentType(dstType);
    info.numRows = rows;
    info.numColumns = cols;
    info.srcLayout = toVkHairCoopVecLayout(srcLayout);
    info.srcStride = srcStride;
    info.dstLayout = toVkHairCoopVecLayout(dstLayout);
    info.dstStride = dstLayout == HairCoopVecLayout::RowMajor ? (cols * dstElemBytes) : 0u;

    VkResult vr = native.functions->vkConvertCooperativeVectorMatrixNV(native.device, &info);
    if (vr != VK_SUCCESS || dstSize == 0u) {
        log = "vkConvertCooperativeVectorMatrixNV host size query failed (VkResult=" +
            std::to_string(static_cast<int>(vr)) + ")";
        return makeError(Error::Failure);
    }
    std::vector<uint8_t> scratch(dstSize + 64u, 0u);
    const uintptr_t rawAddr = reinterpret_cast<uintptr_t>(scratch.data());
    auto* alignedDst = reinterpret_cast<uint8_t*>((rawAddr + 63u) & ~uintptr_t(63u));
    info.dstData.hostAddress = alignedDst;
    vr = native.functions->vkConvertCooperativeVectorMatrixNV(native.device, &info);
    if (vr != VK_SUCCESS) {
        log = "vkConvertCooperativeVectorMatrixNV host conversion failed (VkResult=" +
            std::to_string(static_cast<int>(vr)) + ")";
        return makeError(Error::Failure);
    }
    return std::vector<uint8_t>(alignedDst, alignedDst + dstSize);
#else
    (void)device; (void)rows; (void)cols; (void)srcData; (void)srcSize; (void)srcStride;
    (void)srcType; (void)srcLayout; (void)dstType; (void)dstLayout;
    log = "Built without VK_NV_cooperative_vector headers";
    return makeError(Error::Unsupported);
#endif
}

Result<> cmdConvertHairCoopVecMatrices(
    CommandBuffer& commands,
    std::span<const HairCoopVecMatrixConvertItem> items)
{
#ifdef VK_NV_cooperative_vector
    if (items.empty()) { return {}; }
    vulkan::ExternalCommandScope scope(commands);
    if (!scope) { return makeError(Error::InvalidArgument); }
    const auto& fn = scope.functions();
    if (fn.vkCmdConvertCooperativeVectorMatrixNV == nullptr) {
        return makeError(Error::Unsupported);
    }

    // Partition items into minimal non-overlapping BDA batches to satisfy VUID-vkCmdConvertCooperativeVectorMatrixNV-None-10088.
    struct AddrRange {
        uint64_t addr;
        size_t size;
    };
    struct Batch {
        std::vector<size_t> indices;
        std::vector<AddrRange> ranges;
    };
    std::vector<Batch> batches;
    batches.reserve(2u);
    for (size_t i = 0; i < items.size(); ++i) {
        const auto& it = items[i];
        if (it.numRows == 0u || it.numCols == 0u || it.srcAddr == 0ull || it.dstAddr == 0ull) {
            return makeError(Error::InvalidArgument);
        }
        Batch* chosen = nullptr;
        for (auto& b : batches) {
            bool conflict = false;
            for (const auto& r : b.ranges) {
                if (addressRangesOverlap(it.srcAddr, it.srcSize, r.addr, r.size) ||
                    addressRangesOverlap(it.dstAddr, it.dstSize, r.addr, r.size)) {
                    conflict = true;
                    break;
                }
            }
            if (!conflict) {
                chosen = &b;
                break;
            }
        }
        if (chosen == nullptr) {
            batches.emplace_back();
            chosen = &batches.back();
        }
        chosen->indices.push_back(i);
        chosen->ranges.push_back({it.srcAddr, it.srcSize});
        chosen->ranges.push_back({it.dstAddr, it.dstSize});
    }

    std::vector<VkConvertCooperativeVectorMatrixInfoNV> vkInfos;
    std::vector<size_t> dstSizes;
    for (const auto& b : batches) {
        const size_t n = b.indices.size();
        vkInfos.resize(n);
        dstSizes.resize(n);
        for (size_t k = 0; k < n; ++k) {
            const auto& it = items[b.indices[k]];
            dstSizes[k] = it.dstSize;
            auto& info = vkInfos[k];
            info = {};
            info.sType = VK_STRUCTURE_TYPE_CONVERT_COOPERATIVE_VECTOR_MATRIX_INFO_NV;
            info.srcSize = it.srcSize;
            info.srcData.deviceAddress = static_cast<VkDeviceAddress>(it.srcAddr);
            info.pDstSize = &dstSizes[k];
            info.dstData.deviceAddress = static_cast<VkDeviceAddress>(it.dstAddr);
            info.srcComponentType = toVkHairCoopVecComponentType(it.srcType);
            info.dstComponentType = toVkHairCoopVecComponentType(it.dstType);
            info.numRows = it.numRows;
            info.numColumns = it.numCols;
            info.srcLayout = toVkHairCoopVecLayout(it.srcLayout);
            info.srcStride = it.srcStride;
            info.dstLayout = toVkHairCoopVecLayout(it.dstLayout);
            info.dstStride = it.dstStride;
        }
        fn.vkCmdConvertCooperativeVectorMatrixNV(
            scope.commandBuffer(), static_cast<uint32_t>(n), vkInfos.data());
    }
    return {};
#else
    (void)commands; (void)items;
    return makeError(Error::Unsupported);
#endif
}

Result<> cmdHairCoopVecConvertBarrier(CommandBuffer& commands, bool computeWriteToConvertRead)
{
    MemoryBarrierDesc barrier{};
    if (computeWriteToConvertRead) {
        barrier.before = {
            PipelineStageBits::ComputeShader | PipelineStageBits::CooperativeVectorConversion,
            AccessBits::ShaderWrite | AccessBits::ShaderRead | AccessBits::MemoryWrite,
        };
        barrier.after = {
            PipelineStageBits::CooperativeVectorConversion,
            AccessBits::MemoryRead | AccessBits::MemoryWrite,
        };
    } else {
        barrier.before = {
            PipelineStageBits::CooperativeVectorConversion,
            AccessBits::MemoryWrite | AccessBits::MemoryRead,
        };
        barrier.after = {
            PipelineStageBits::ComputeShader,
            AccessBits::ShaderRead | AccessBits::ShaderWrite,
        };
    }
    return commands.synchronize(BarrierDesc{.memory = {&barrier, 1}});
}

} // namespace metallic::render
