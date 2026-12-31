#pragma once

#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace metallic::render {

inline constexpr uint32_t kHairNeuralMlpMagic = 0x4C4D4D4Eu; // "NMML"
inline constexpr uint32_t kHairNeuralMlpVersion = 1u;
inline constexpr uint32_t kHairNeuralMlpInputDim = 16u;
inline constexpr uint32_t kHairNeuralMlpOutputDim = 8u;
inline constexpr uint32_t kHairNeuralMlpMinHiddenDim = 16u;
inline constexpr uint32_t kHairNeuralMlpMaxHiddenDim = 64u;
inline constexpr uint32_t kHairNeuralMlpMinHiddenLayers = 2u;
inline constexpr uint32_t kHairNeuralMlpMaxHiddenLayers = 4u;
inline constexpr uint32_t kHairNeuralMlpMaxLayers = 8u; // Fits weightOffsets0 + weightOffsets1.
inline constexpr uint32_t kHairNeuralFeatureSchemaV2 = 2u;
inline constexpr uint32_t kHairNeuralFeatureSchemaV3 = 3u;
inline constexpr uint32_t kHairNeuralFeatureSchemaV4 = 4u;
inline constexpr uint32_t kHairNeuralOutputModeExp3 = 2u; // HairMultiScatterExp3
inline constexpr uint32_t kHairNeuralFlagFullGamut = 1u;  // Trained across full RGB dyed + achromatic + white-furnace gamut

enum class HairNeuralProfile : uint32_t {
    Performance = 0u, // 2x16 (680 params, ~2.9 KiB)
    Balanced = 1u,    // 2x32 (1,864 params, ~7.6 KiB)
    Quality = 2u,     // 4x64 (14,088 params, ~56.5 KiB)
};

struct HairNeuralMlpFileHeader {
    uint32_t magic = 0;            // 0x4C4D4D4E ("NMML")
    uint32_t version = 0;          // 1u
    uint32_t inputDim = 0;         // 16u
    uint32_t hiddenDim = 0;        // 16, 32, 48, or 64
    uint32_t hiddenLayerCount = 0; // 2, 3, or 4
    uint32_t outputDim = 0;        // 8u
    uint32_t layerCount = 0;       // hiddenLayerCount + 1 (<= 8)
    uint32_t metadataBytes = 0;    // sizeof(HairNeuralMlpMetadata) (64u)
};
static_assert(sizeof(HairNeuralMlpFileHeader) == 32);

struct HairNeuralMlpMetadata {
    uint32_t featureSchemaVersion = kHairNeuralFeatureSchemaV2;
    uint32_t outputMode = kHairNeuralOutputModeExp3;
    uint32_t activationType = 0u; // 0u = ReLU hidden activations
    uint32_t flags = 0u;
    float outputScale = 1.05f;    // whiteFurnaceCap
    float outputBias = 3.0f;      // expShift for Exp3 decode
    float logitMin = -10.0f;
    float logitMax = 6.0f;
    std::array<char, 32> materialTag{};
};
static_assert(sizeof(HairNeuralMlpMetadata) == 64);

struct HairNeuralMlpLayerHeader {
    uint32_t outDim = 0;
    uint32_t inDim = 0;
    uint32_t weightCount = 0;
    uint32_t biasCount = 0;
};
static_assert(sizeof(HairNeuralMlpLayerHeader) == 16);

struct HairNeuralMlpSpec {
    uint32_t inputDim = kHairNeuralMlpInputDim;
    uint32_t hiddenDim = 32u;
    uint32_t hiddenLayerCount = 2u;
    uint32_t outputDim = kHairNeuralMlpOutputDim;
    uint32_t layerCount = 3u;
    uint32_t featureSchemaVersion = kHairNeuralFeatureSchemaV2;

    bool operator==(const HairNeuralMlpSpec&) const = default;
};

struct HairNeuralMlpLayer {
    uint32_t outDim = 0;
    uint32_t inDim = 0;
    std::vector<float> weights;
    std::vector<float> biases;
};

struct HairNeuralMlpData {
    HairNeuralMlpSpec spec;
    HairNeuralMlpMetadata metadata;
    std::vector<HairNeuralMlpLayer> layers; // length == spec.layerCount
};

// 96-byte device-static descriptor block for single-handle neural hair binding.
struct alignas(16) GPUHairNeuralBindings {
    std::array<uint32_t, 4> weightOffsets0{}; // offset  0: layers 0..3 weight byte offsets
    std::array<uint32_t, 4> weightOffsets1{}; // offset 16: layers 4..7 weight byte offsets
    std::array<uint32_t, 4> biasOffsets0{};   // offset 32: layers 0..3 bias byte offsets
    std::array<uint32_t, 4> biasOffsets1{};   // offset 48: layers 4..7 bias byte offsets
    std::array<float, 4> decodeParams{};      // offset 64: x=logitMin, y=logitMax, z=expShift, w=whiteFurnaceCap
    std::array<uint32_t, 4> bufferAndDims{};  // offset 80: x=weightBuffer bindless index, y=hiddenDim, z=hiddenLayers, w=flags
};
static_assert(sizeof(GPUHairNeuralBindings) == 96);
static_assert(offsetof(GPUHairNeuralBindings, weightOffsets0) == 0);
static_assert(offsetof(GPUHairNeuralBindings, weightOffsets1) == 16);
static_assert(offsetof(GPUHairNeuralBindings, biasOffsets0) == 32);
static_assert(offsetof(GPUHairNeuralBindings, biasOffsets1) == 48);
static_assert(offsetof(GPUHairNeuralBindings, decodeParams) == 64);
static_assert(offsetof(GPUHairNeuralBindings, bufferAndDims) == 80);

struct HairNeuralBackendResources {
    std::unique_ptr<Buffer> buffer;
    ResourceLease lease;
    std::array<uint32_t, 4> weightOffsets0{};
    std::array<uint32_t, 4> weightOffsets1{};
    std::array<uint32_t, 4> biasOffsets0{};
    std::array<uint32_t, 4> biasOffsets1{};

    bool valid() const { return buffer != nullptr && lease.valid(); }
};

struct HairNeuralResources {
    HairNeuralMlpSpec spec;
    HairNeuralMlpMetadata metadata;
    HairNeuralMlpData sourceData;
    HairNeuralBackendResources portable;
    HairNeuralBackendResources coopVec;
    // Device-static 96 B GPUHairNeuralBindings buffers (one per valid backend).
    std::unique_ptr<Buffer> portableBindingsBuffer;
    ResourceLease portableBindingsLease;
    std::unique_ptr<Buffer> coopVecBindingsBuffer;
    ResourceLease coopVecBindingsLease;
};

[[nodiscard]] std::filesystem::path defaultHairNeuralMlpPath(
    HairNeuralProfile profile = HairNeuralProfile::Balanced);

[[nodiscard]] Result<HairNeuralMlpData> loadHairNeuralMlpFile(
    const std::filesystem::path& path,
    std::string& log);

[[nodiscard]] Result<> saveHairNeuralMlpFile(
    const std::filesystem::path& path,
    const HairNeuralMlpData& data,
    std::string& log);

[[nodiscard]] Result<std::shared_ptr<const HairNeuralResources>> hairNeuralResources(
    Device& device,
    ResourceRegistry& registry,
    HairNeuralProfile profile,
    std::string& log);

[[nodiscard]] Result<std::shared_ptr<const HairNeuralResources>> hairNeuralResourcesFromPath(
    Device& device,
    ResourceRegistry& registry,
    const std::filesystem::path& path,
    std::string& log);

enum class HairCoopVecComponentType : uint8_t {
    Float16 = 0u,
    Float32 = 1u,
};

enum class HairCoopVecLayout : uint8_t {
    RowMajor = 0u,
    InferencingOptimal = 1u,
    TrainingOptimal = 2u,
};

struct HairCoopVecMatrixConvertItem {
    uint64_t srcAddr = 0ull;
    size_t srcSize = 0u;
    uint32_t srcStride = 0u;
    HairCoopVecComponentType srcType = HairCoopVecComponentType::Float32;
    HairCoopVecLayout srcLayout = HairCoopVecLayout::RowMajor;

    uint64_t dstAddr = 0ull;
    size_t dstSize = 0u;
    uint32_t dstStride = 0u;
    HairCoopVecComponentType dstType = HairCoopVecComponentType::Float16;
    HairCoopVecLayout dstLayout = HairCoopVecLayout::InferencingOptimal;

    uint32_t numRows = 0u;
    uint32_t numCols = 0u;
};

[[nodiscard]] Result<size_t> queryHairCoopVecMatrixSize(
    Device& device,
    uint32_t rows,
    uint32_t cols,
    HairCoopVecComponentType compType,
    HairCoopVecLayout layout,
    std::string& log);

[[nodiscard]] Result<std::vector<uint8_t>> convertHairCoopVecMatrixHost(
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
    std::string& log);

[[nodiscard]] Result<> cmdConvertHairCoopVecMatrices(
    CommandBuffer& commands,
    std::span<const HairCoopVecMatrixConvertItem> items);

[[nodiscard]] Result<> cmdHairCoopVecConvertBarrier(
    CommandBuffer& commands,
    bool computeWriteToConvertRead);

} // namespace metallic::render
