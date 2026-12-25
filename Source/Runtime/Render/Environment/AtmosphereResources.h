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

    // Independent ownership handle for wind-invariant cloud lighting LUTs
    // (3x1 CloudLightingLut + optional 9x1 CloudNeuralEnvironmentLut).
    struct SharedCloudLightingHandle {
        std::shared_ptr<void> cloudLightingOwner;
        std::shared_ptr<void> cloudNeuralEnvLutOwner;
        Texture* cloudLightingTexture = nullptr;
        TextureView* cloudLightingView = nullptr;
        uint32_t cloudLightingShaderIndex = UINT32_MAX;
        Texture* cloudNeuralEnvLutTexture = nullptr;
        TextureView* cloudNeuralEnvLutView = nullptr;
        Device* device = nullptr;
        bool hasNeuralEnvLut = false;

        bool valid() const
        {
            return cloudLightingOwner != nullptr && cloudLightingTexture != nullptr &&
                cloudLightingView != nullptr && cloudLightingShaderIndex != UINT32_MAX &&
                device != nullptr &&
                (!hasNeuralEnvLut || (cloudNeuralEnvLutOwner != nullptr &&
                    cloudNeuralEnvLutTexture != nullptr && cloudNeuralEnvLutView != nullptr));
        }
    };

    // Independent ownership handle for the 512x256 RGBA32F CloudShadow atlas
    // and its bindless sampled-image lease.
    struct SharedCloudShadowHandle {
        std::shared_ptr<void> owner;
        Texture* texture = nullptr;
        TextureView* view = nullptr;
        uint32_t shaderIndex = UINT32_MAX;
        Device* device = nullptr;

        bool valid() const
        {
            return owner != nullptr && texture != nullptr && view != nullptr &&
                shaderIndex != UINT32_MAX && device != nullptr;
        }
    };

    struct InitDesc {
        const AtmosphereResourcesGPU* sharedMediumPublication = nullptr;
        const GPUAtmosphereParameters* expectedMediumParameters = nullptr;
        SharedMediumHandle sharedMedium{};
        SharedCloudLightingHandle sharedCloudLighting{};
        SharedCloudShadowHandle sharedCloudShadow{};
        std::shared_ptr<const AtmospherePrecomputeKernels> preparedKernels{};
        bool allocateCloudNeuralEnvLut = false;
        bool allocateAerialBuffer = true;
        bool allocateParameterBuffer = true;
    };

    struct RecordOptions {
        Buffer* externalParametersBuffer = nullptr;
        const GPUAtmosphereParameters* prebuiltPatchedParameters = nullptr;
        bool skipMedium = false;
        bool skipCloudLighting = false;
        bool skipCloudShadow = false;
        bool skipAerial = false;
        bool needHostWriteBarrier = true;
        bool allowRerecord = false;
    };

    AtmosphereResourcesGPU();
    ~AtmosphereResourcesGPU();
    AtmosphereResourcesGPU(const AtmosphereResourcesGPU&) = delete;
    AtmosphereResourcesGPU& operator=(const AtmosphereResourcesGPU&) = delete;
    // The executable kernels are independent of the observer and can be retained by all publications on this device.
    static Result<std::shared_ptr<const AtmospherePrecomputeKernels>> prepareKernels(Device& device, std::string& log);
    static Result<> patchCloudParameterResources(
        Device& device,
        const environment::EnvironmentSnapshot& environment,
        GPUAtmosphereParameters& parameters,
        uint32_t cloudLightingShaderIndex,
        uint32_t cloudShadowShaderIndex,
        std::string& log);
    static Result<SharedCloudLightingHandle> createCloudLighting(
        Device& device,
        bool allocateNeuralEnvLut,
        std::string& log);
    static Result<> recordCloudLighting(
        CommandBuffer& commands,
        const AtmospherePrecomputeKernels& kernels,
        const SharedMediumHandle& medium,
        const SharedCloudLightingHandle& cloudLighting,
        Buffer& parametersBuffer,
        const GPUAtmosphereParameters& parameters,
        std::string& log);
    static Result<SharedCloudShadowHandle> createCloudShadow(Device& device, std::string& log);
    static Result<> recordCloudShadow(
        CommandBuffer& commands,
        const AtmospherePrecomputeKernels& kernels,
        const SharedMediumHandle& medium,
        const SharedCloudShadowHandle& cloudShadow,
        Buffer& parametersBuffer,
        uint32_t rowOffset,
        uint32_t rowCount,
        bool preservePriorRows,
        std::string& log);
    // A submitted publication (or same-frame prerequisite producer with explicit
    // expectedMediumParameters) with identical static medium can supply the two
    // medium LUTs. Their image owners remain retained independently of it.
    Result<> initialize(Device& device, const InitDesc& desc, std::string& log);
    Result<> initialize(Device& device, std::string& log, const AtmosphereResourcesGPU* sharedMedium = nullptr,
        const GPUAtmosphereParameters* expectedMediumParameters = nullptr,
        std::shared_ptr<const AtmospherePrecomputeKernels> preparedKernels = {},
        bool allocateCloudNeuralEnvLut = false);
    Result<> initialize(Device& device, std::string& log, const SharedMediumHandle& sharedMedium,
        std::shared_ptr<const AtmospherePrecomputeKernels> preparedKernels = {},
        bool allocateCloudNeuralEnvLut = false);
    Result<> ensureAerialBuffer(std::string& log);
    void setSharedMedium(const SharedMediumHandle& sharedMedium);
    void setSharedCloudLighting(const SharedCloudLightingHandle& sharedCloudLighting);
    void setSharedCloudShadow(const SharedCloudShadowHandle& sharedCloudShadow);
    void resetForReuse();
    SharedMediumHandle sharedMediumHandle(const GPUAtmosphereParameters* overrideParameters = nullptr) const;
    SharedCloudLightingHandle sharedCloudLightingHandle() const;
    SharedCloudShadowHandle sharedCloudShadowHandle() const;
    Result<> record(CommandBuffer& commands, const environment::EnvironmentSnapshot& environment,
        const std::array<double, 3>& observerWorldMetres, std::string& log,
        const RecordOptions& options = {});
    Texture* radianceTexture() const;
    Texture* transmittanceTexture() const;
    Texture* multiScatteringTexture() const;
    Texture* skyViewTexture() const;
    Texture* cloudShadowTexture() const;
    Texture* cloudLightingTexture() const;
    Texture* cloudNeuralEnvLutTexture() const;
    Texture* aerialVolumeTexture() const;
    TextureView* radianceView() const;
    TextureView* transmittanceView() const;
    TextureView* multiScatteringView() const;
    TextureView* skyView() const;
    TextureView* cloudShadowView() const;
    TextureView* cloudLightingView() const;
    TextureView* cloudNeuralEnvLutView() const;
    TextureView* aerialVolumeView() const;
    Buffer* aerialBuffer() const;
    Buffer* parametersBuffer() const;
    const GPUAtmosphereParameters& parameters() const;
    bool sharesMedium() const;
    bool hasAerialBuffer() const;
    bool recorded() const;
    void appendDebugBindings(std::vector<DebugResourceBinding>& bindings, const std::string& prefix) const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace metallic::render
