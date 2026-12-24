#pragma once

#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/GAPI/RHI.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

namespace metallic::render {

inline constexpr uint32_t kCloudNeuralMlpMagic = 0x444C434Du; // "MCLD"
inline constexpr uint32_t kCloudNeuralMlpVersion1 = 1u;
inline constexpr uint32_t kCloudNeuralMlpVersion2 = 2u;
inline constexpr uint32_t kCloudNeuralMlpInputDim = 16u;
inline constexpr uint32_t kCloudNeuralMlpOutputDim = 8u;
inline constexpr uint32_t kCloudNeuralMlpMinHiddenDim = 16u;
inline constexpr uint32_t kCloudNeuralMlpMaxHiddenDim = 64u;
inline constexpr uint32_t kCloudNeuralMlpMinHiddenLayers = 1u;
inline constexpr uint32_t kCloudNeuralMlpMaxHiddenLayers = 6u;
inline constexpr uint32_t kCloudNeuralMlpMaxLayers = 8u; // Fits weightOffsets0 + weightOffsets1.
inline constexpr uint32_t kCloudNeuralFeatureSchemaV1 = 1u;
inline constexpr uint32_t kCloudNeuralOutputSchemaV1 = 1u;

enum class CloudNeuralProfile : uint32_t {
    Performance = 0u, // 2x16 (680 params, 1.33 KiB FP16)
    Balanced = 1u,    // 2x32 (1,864 params, 3.64 KiB FP16)
    Quality = 2u,     // 4x64 (14,088 params, 27.52 KiB FP16)
};

struct CloudNeuralMlpFileHeader {
    uint32_t magic = 0;                // 0x444C434D ("MCLD")
    uint32_t version = 0;              // 1u (legacy) or 2u (self-describing + optics)
    uint32_t inputDim = 0;             // 16u for featureSchemaVersion == 1
    uint32_t hiddenDim = 0;            // 16, 32, 48, or 64 (multiple of 16 for CoopVec FP16)
    uint32_t hiddenLayerCount = 0;     // 1..6
    uint32_t outputDim = 0;            // 8u for outputSchemaVersion == 1
    uint32_t layerCount = 0;           // must equal hiddenLayerCount + 1 (<= 8)
    uint32_t headerExtensionBytes = 0; // v1: 0u; v2: sizeof(CloudNeuralMlpMetadataV2) (96u)
};
static_assert(sizeof(CloudNeuralMlpFileHeader) == 32);

struct CloudNeuralMlpMetadataV2 {
    uint32_t featureSchemaVersion = kCloudNeuralFeatureSchemaV1; // 1u = EVNCS 16D feature encoder
    uint32_t outputSchemaVersion = kCloudNeuralOutputSchemaV1;   // 1u = dual-head MS + (zen,hor,gnd) + 3 pad
    uint32_t activationType = 0u;                                // 0u = ReLU hidden + Exp3 output
    uint32_t flags = 0u;                                         // reserved bitmask (0u)
    float expShift = 3.0f;                                       // Exp3 shift: exp(clamp(z, logitMin, logitMax) - expShift)
    float logitMin = -12.0f;
    float logitMax = 8.0f;
    float whiteFurnaceCap = 1.05f;                               // ambient sum safety ceiling
    float singleScatteringAlbedo = 0.999f;                       // physical omega_0 used in MC & analytic SS
    std::array<float, 3> phaseWeights{0.45f, 0.40f, 0.15f};      // 3-lobe HG weights (sum == 1.0)
    std::array<float, 3> phaseG{0.85f, 0.30f, -0.30f};           // 3-lobe HG asymmetries in [-0.999, 0.999]
    float reservedOptics = 0.0f;
    std::array<char, 32> microphysicsTag{};                      // null-terminated printable ASCII
};
static_assert(sizeof(CloudNeuralMlpMetadataV2) == 96);

struct CloudNeuralMlpLayerHeader {
    uint32_t outDim = 0;
    uint32_t inDim = 0;
    uint32_t weightCount = 0;
    uint32_t biasCount = 0;
};
static_assert(sizeof(CloudNeuralMlpLayerHeader) == 16);

struct CloudNeuralMlpSpec {
    uint32_t inputDim = kCloudNeuralMlpInputDim;
    uint32_t hiddenDim = 32u;
    uint32_t hiddenLayerCount = 2u;
    uint32_t outputDim = kCloudNeuralMlpOutputDim;
    uint32_t layerCount = 3u;
    uint32_t featureSchemaVersion = kCloudNeuralFeatureSchemaV1;

    bool operator==(const CloudNeuralMlpSpec&) const = default;
};

struct CloudNeuralMlpLayer {
    uint32_t outDim = 0;
    uint32_t inDim = 0;
    std::vector<float> weights;
    std::vector<float> biases;
};

struct CloudNeuralMlpData {
    CloudNeuralMlpSpec spec;
    CloudNeuralMlpMetadataV2 metadata;
    std::vector<CloudNeuralMlpLayer> layers; // length == spec.layerCount
};

// 128-byte device-static descriptor block for single-handle neural binding (e.g. SkyView).
struct alignas(16) GPUCloudNeuralBindings {
    std::array<uint32_t, 4> weightOffsets0{};  // offset   0: layers 0..3 weight byte offsets
    std::array<uint32_t, 4> weightOffsets1{};  // offset  16: layers 4..7 weight byte offsets
    std::array<uint32_t, 4> biasOffsets0{};    // offset  32: layers 0..3 bias byte offsets
    std::array<uint32_t, 4> biasOffsets1{};    // offset  48: layers 4..7 bias byte offsets
    std::array<float, 4> phaseWeightsAlbedo{}; // offset  64: xyz = phaseWeights[0..2], w = singleScatteringAlbedo
    std::array<float, 4> phaseGAndCap{};       // offset  80: xyz = phaseG[0..2], w = whiteFurnaceCap
    std::array<float, 4> decodeParams{};       // offset  96: x = expShift, y = logitMin, z = logitMax, w = 0
    std::array<uint32_t, 4> bufferAndDims{};   // offset 112: x = weightBuffer bindless index, y = hiddenDim, z = hiddenLayerCount, w = flags
};
static_assert(sizeof(GPUCloudNeuralBindings) == 128);
static_assert(offsetof(GPUCloudNeuralBindings, weightOffsets0) == 0);
static_assert(offsetof(GPUCloudNeuralBindings, weightOffsets1) == 16);
static_assert(offsetof(GPUCloudNeuralBindings, biasOffsets0) == 32);
static_assert(offsetof(GPUCloudNeuralBindings, biasOffsets1) == 48);
static_assert(offsetof(GPUCloudNeuralBindings, phaseWeightsAlbedo) == 64);
static_assert(offsetof(GPUCloudNeuralBindings, phaseGAndCap) == 80);
static_assert(offsetof(GPUCloudNeuralBindings, decodeParams) == 96);
static_assert(offsetof(GPUCloudNeuralBindings, bufferAndDims) == 112);

struct CloudNeuralBackendResources {
    std::unique_ptr<Buffer> buffer;
    ResourceLease lease;
    std::array<uint32_t, 4> weightOffsets0{};
    std::array<uint32_t, 4> weightOffsets1{};
    std::array<uint32_t, 4> biasOffsets0{};
    std::array<uint32_t, 4> biasOffsets1{};

    bool valid() const { return buffer != nullptr && lease.valid(); }
};

struct CloudNeuralResources {
    CloudNeuralMlpSpec spec;
    CloudNeuralMlpMetadataV2 metadata;
    CloudNeuralBackendResources portable;
    CloudNeuralBackendResources coopVec;
    // Device-static 128 B GPUCloudNeuralBindings buffers (one per valid backend).
    std::unique_ptr<Buffer> portableBindingsBuffer;
    ResourceLease portableBindingsLease;
    std::unique_ptr<Buffer> coopVecBindingsBuffer;
    ResourceLease coopVecBindingsLease;
};

[[nodiscard]] std::filesystem::path defaultCloudNeuralMlpPath(
    CloudNeuralProfile profile = CloudNeuralProfile::Balanced);

[[nodiscard]] Result<CloudNeuralMlpData> loadCloudNeuralMlpFile(
    const std::filesystem::path& path,
    std::string& log);

[[nodiscard]] Result<std::shared_ptr<const CloudNeuralResources>> cloudNeuralResources(
    Device& device,
    ResourceRegistry& registry,
    std::string& log);

[[nodiscard]] Result<std::shared_ptr<const CloudNeuralResources>> cloudNeuralResources(
    Device& device,
    ResourceRegistry& registry,
    CloudNeuralProfile profile,
    std::string& log);

[[nodiscard]] Result<std::shared_ptr<const CloudNeuralResources>> cloudNeuralResourcesFromPath(
    Device& device,
    ResourceRegistry& registry,
    const std::filesystem::path& path,
    std::string& log);

} // namespace metallic::render
