#pragma once

#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Environment/AtmosphereKernelParameters.h"

#include <array>
#include <bit>
#include <memory>
#include <string>
#include <vector>

namespace metallic::render {
struct DebugResourceBinding;
class AtmospherePrecomputeKernels;
class ComputeKernel;

GPUAtmosphereParameters buildGPUAtmosphereParameters(const environment::EnvironmentSnapshot& environment,
    const std::array<double, 3>& observerWorldMetres);
inline bool atmosphereCloudNeuralEnabled(const GPUAtmosphereParameters& parameters)
{
    return (std::bit_cast<uint32_t>(parameters.voxelCloudMaxKm[3]) & 1u) != 0u;
}
inline uint32_t atmosphereCloudNeuralProfile(const GPUAtmosphereParameters& parameters)
{
    return (std::bit_cast<uint32_t>(parameters.voxelCloudMaxKm[3]) >> 1u) & 3u;
}
[[nodiscard]] Result<ComputeKernel> atmosphereNeuralSkyViewKernel(
    Device& device,
    bool shadowed,
    uint32_t hiddenDim,
    uint32_t hiddenLayerCount,
    bool coopVec,
    std::string& log);
// Piecewise-linear spectral reconstruction, CIE XYZ integration, then AP1.
// The 683 lm/W factor preserves the renderer's photometric irradiance units.
float3 atmosphereSpectrumToWorking(const float3& spectrum);
std::array<float, 3> atmosphereSpectrumToWorkingColor(std::array<float, 3> spectrum);

// One immutable publication. Record exactly once, then retain the instance for
// every frame which reads its resources; cancellation discards this instance.
class AtmosphereResourcesGPU {
public:
    static constexpr uint32_t kTransmittanceWidth = 256;
    static constexpr uint32_t kTransmittanceHeight = 64;
    static constexpr uint32_t kMultiScatteringSize = 32;
    static constexpr uint32_t kSkyViewWidth = 192;
    static constexpr uint32_t kSkyViewHeight = 108;
    static constexpr uint32_t kRadianceWidth = 512;
    static constexpr uint32_t kRadianceHeight = 256;
    static constexpr uint32_t kAerialSize = 32;
    static constexpr uint32_t kRadianceMipCount = 10;
    static constexpr uint32_t kCloudShadowSize = 256;
    static constexpr uint32_t kCloudNeuralEnvLutWidth = 9;

    // Independent ownership handle for the two static atmosphere medium LUTs
    // (Transmittance + MultiScattering), allowing callers to retain only those
    // two LUTs across physical environment evictions without keeping the rest
    // of an evicted publication alive.
    struct SharedMediumHandle {
        std::shared_ptr<void> transmittanceOwner;
        std::shared_ptr<void> multiScatteringOwner;
        Texture* transmittanceTexture = nullptr;
        TextureView* transmittanceView = nullptr;
        Texture* multiScatteringTexture = nullptr;
        TextureView* multiScatteringView = nullptr;
        Device* device = nullptr;
        GPUAtmosphereParameters parameters{};

        bool valid() const
        {
            return transmittanceOwner != nullptr && multiScatteringOwner != nullptr &&
                transmittanceTexture != nullptr && transmittanceView != nullptr &&
                multiScatteringTexture != nullptr && multiScatteringView != nullptr &&
                device != nullptr;
        }
    };

    AtmosphereResourcesGPU();
    ~AtmosphereResourcesGPU();
    AtmosphereResourcesGPU(const AtmosphereResourcesGPU&) = delete;
    AtmosphereResourcesGPU& operator=(const AtmosphereResourcesGPU&) = delete;
    // The executable kernels are independent of the observer and can be retained by all publications on this device.
    static Result<std::shared_ptr<const AtmospherePrecomputeKernels>> prepareKernels(Device& device, std::string& log);
    // A submitted publication (or same-frame prerequisite producer with explicit
    // expectedMediumParameters) with identical static medium can supply the two
    // medium LUTs. Their image owners remain retained independently of it.
    Result<> initialize(Device& device, std::string& log, const AtmosphereResourcesGPU* sharedMedium = nullptr,
        const GPUAtmosphereParameters* expectedMediumParameters = nullptr,
        std::shared_ptr<const AtmospherePrecomputeKernels> preparedKernels = {},
        bool allocateCloudNeuralEnvLut = false);
    Result<> initialize(Device& device, std::string& log, const SharedMediumHandle& sharedMedium,
        std::shared_ptr<const AtmospherePrecomputeKernels> preparedKernels = {},
        bool allocateCloudNeuralEnvLut = false);
    SharedMediumHandle sharedMediumHandle(const GPUAtmosphereParameters* overrideParameters = nullptr) const;
    Result<> record(CommandBuffer& commands, const environment::EnvironmentSnapshot& environment,
        const std::array<double, 3>& observerWorldMetres, std::string& log);
    Texture* radianceTexture() const;
    Texture* transmittanceTexture() const;
    Texture* multiScatteringTexture() const;
    Texture* skyViewTexture() const;
    Texture* cloudShadowTexture() const;
    Texture* cloudNeuralEnvLutTexture() const;
    TextureView* radianceView() const;
    TextureView* transmittanceView() const;
    TextureView* multiScatteringView() const;
    TextureView* skyView() const;
    TextureView* cloudShadowView() const;
    TextureView* cloudNeuralEnvLutView() const;
    Buffer* aerialBuffer() const;
    Buffer* parametersBuffer() const;
    const GPUAtmosphereParameters& parameters() const;
    bool sharesMedium() const;
    bool recorded() const;
    void appendDebugBindings(std::vector<DebugResourceBinding>& bindings, const std::string& prefix) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
