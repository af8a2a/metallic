#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Environment/AtmosphereResources.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/StaticTextureUpload.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Render/Environment/CloudNeuralResources.h"
#include "Runtime/Render/Environment/VolumetricCloudViewParameters.h"
#include "Runtime/Render/GAPI/TextureFormat.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <mutex>
#include <unordered_map>
#include <vector>

#ifndef PROJECT_SOURCE_DIR
#define PROJECT_SOURCE_DIR "."
#endif

namespace metallic::render {
namespace {

struct CloudShapeTexture {
    const char* file;
    Format format;
    uint32_t width, height, depth;
    uint32_t mipCount = 1;
    const char* mipTailFile = nullptr;
};

Result<ResourceLease> uploadCloudShapeTexture(Device& device, ResourceRegistry& registry,
    const CloudShapeTexture& desc, Queue& graphics, Queue* compute, Buffer& staging)
{
    auto texture = device.createTexture({.type = desc.depth > 1 ? TextureType::Texture3D : TextureType::Texture2D,
        .usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination, .format = desc.format,
        .width = desc.width, .height = desc.height, .depth = desc.depth, .mipCount = desc.mipCount,
        .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute});
    if (!texture) { return makeError(texture.error()); }
    // The shared weather field is also sampled by graphics-queue ray tracing pipelines.
    auto upload = uploadStaticComputeTexture(device, graphics, **texture, staging, compute, PipelineStageBits::AllCommands);
    if (!upload) { return makeError(upload.error()); }
    auto view = device.createTextureView(**texture, {.range = {.mipCount = desc.mipCount}});
    if (!view) { return makeError(view.error()); }
    return registry.sampledImage(**view);
}

Result<ResourceLease> loadCloudShapeTexture(Device& device, ResourceRegistry& registry,
    const CloudShapeTexture& desc, Queue& graphics, Queue* compute, std::string& log)
{
    const auto base = textureCopyFootprint(desc.format, desc.width, desc.height, desc.depth);
    if (!base) { return makeError(base.error()); }
    uint64_t tailBytes = 0;
    for (uint32_t mip = 1; mip < desc.mipCount; ++mip) {
        const auto level = textureCopyFootprint(desc.format, std::max(1u, desc.width >> mip),
            std::max(1u, desc.height >> mip), std::max(1u, desc.depth >> mip));
        if (!level) { return makeError(level.error()); }
        tailBytes += level->requiredBytes;
    }
    auto staging = device.createBuffer({.size = base->requiredBytes + tailBytes, .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload});
    if (!staging) { return makeError(staging.error()); }
    auto* bytes = static_cast<char*>((*staging)->map());
    if (!bytes) { return makeError(Error::Failure); }
    const auto read = [&](const char* filename, char* destination, uint64_t size) -> Result<> {
        const auto path = std::filesystem::path(PROJECT_SOURCE_DIR "/Asset/Atmosphere/CloudShape") / filename;
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        if (!file || file.tellg() != static_cast<std::streamoff>(size)) {
            log = "Expected a " + std::to_string(size) + "-byte cloud shape texture at " + path.string();
            return makeError(Error::InvalidArgument);
        }
        if (!file.seekg(0).read(destination, static_cast<std::streamsize>(size))) {
            log = "Failed to read cloud shape texture " + path.string();
            return makeError(Error::Failure);
        }
        return {};
    };
    auto result = read(desc.file, bytes, base->requiredBytes);
    if (result && tailBytes > 0) {
        result = read(desc.mipTailFile, bytes + base->requiredBytes, tailBytes);
    }
    if (!result) {
        (*staging)->unmap();
        return makeError(result.error());
    }
    (*staging)->flush();
    (*staging)->unmap();
    return uploadCloudShapeTexture(device, registry, desc, graphics, compute, **staging);
}

Result<AtmosphereUInt4> cloudShapeResources(Device& device, ResourceRegistry& registry, std::string& log)
{
    // Every immutable atmosphere publication on the device uses the same descriptor indices.
    // The device-owned leases retain the sampled views and allocations through their last use.
    using Leases = std::array<ResourceLease, 4>;
    static const char key = 0;
    auto state = device.sharedState(&key, [&]() -> Result<std::shared_ptr<void>> {
        constexpr CloudShapeTexture textures[]{
            {"Pattern.rgba16f", Format::RGBA16Sfloat, 256, 256, 1},
            {"Profile.rgba16f", Format::RGBA16Sfloat, 256, 256, 1},
            {"Noise.rgba8srgb", Format::RGBA8sRGB, 128, 128, 128, 8, "NoiseMips.rgba8srgb"},
        };
        auto* graphics = device.getQueue(QueueType::Graphics);
        if (!graphics) { log = "Cloud shape textures require a graphics upload queue"; return makeError(Error::Unsupported); }
        auto* compute = device.getQueue(QueueType::Compute);
        auto leases = std::make_shared<Leases>();
        for (size_t i = 0; i < std::size(textures); ++i) {
            auto lease = loadCloudShapeTexture(device, registry, textures[i], *graphics, compute, log);
            if (!lease) { return makeError(lease.error()); }
            (*leases)[i] = std::move(*lease);
        }
        auto sampler = registry.sampler({.mipFilter = SamplerFilter::Linear, .addressU = SamplerAddressMode::Repeat,
            .addressV = SamplerAddressMode::Repeat, .addressW = SamplerAddressMode::Repeat});
        if (!sampler) { return makeError(sampler.error()); }
        (*leases)[3] = std::move(*sampler);
        return leases;
    });
    if (!state) { return makeError(state.error()); }
    const auto& leases = *std::static_pointer_cast<Leases>(*state);
    return AtmosphereUInt4{leases[0].shaderIndex(), leases[1].shaderIndex(), leases[2].shaderIndex(), leases[3].shaderIndex()};
}

constexpr CloudShapeTexture kVoxelCloudDensity{nullptr, Format::R8Unorm, 96, 64, 96};
constexpr int kVoxelCloudCellSize = 8;
static_assert(kVoxelCloudDensity.width % kVoxelCloudCellSize == 0 &&
    kVoxelCloudDensity.height % kVoxelCloudCellSize == 0 && kVoxelCloudDensity.depth % kVoxelCloudCellSize == 0);
constexpr CloudShapeTexture kVoxelCloudStepGrid{nullptr, Format::RG32Sfloat,
    kVoxelCloudDensity.width / kVoxelCloudCellSize, kVoxelCloudDensity.height / kVoxelCloudCellSize,
    kVoxelCloudDensity.depth / kVoxelCloudCellSize};

struct VoxelCloudStepCell {
    float minBodyOrEmptyDistance;
    float maxBody;
};
static_assert(sizeof(VoxelCloudStepCell) == 2 * sizeof(float));

using VoxelCloudStepCells = std::array<VoxelCloudStepCell,
    kVoxelCloudStepGrid.width * kVoxelCloudStepGrid.height * kVoxelCloudStepGrid.depth>;

VoxelCloudStepCells buildVoxelCloudStepCells(const uint8_t* density)
{
    constexpr int width = kVoxelCloudStepGrid.width;
    constexpr int height = kVoxelCloudStepGrid.height;
    constexpr int depth = kVoxelCloudStepGrid.depth;
    constexpr int densityWidth = kVoxelCloudDensity.width;
    constexpr int densityHeight = kVoxelCloudDensity.height;
    constexpr int densityDepth = kVoxelCloudDensity.depth;
    const auto cellIndex = [](int x, int y, int z) { return static_cast<size_t>((z * height + y) * width + x); };
    // At either cell face, a trilinear sample can read the texel just across
    // that face. Include both halo planes and clamp to the density texture.
    const auto firstTexel = [](int cell) { return std::max(0, cell * kVoxelCloudCellSize - 1); };
    const auto lastTexel = [](int cell, int size) { return std::min(size - 1, (cell + 1) * kVoxelCloudCellSize); };
    VoxelCloudStepCells cells;
    std::vector<std::array<int, 3>> occupied;
    occupied.reserve(cells.size());
    for (int z = 0; z < depth; ++z) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                uint8_t minimum = 255;
                uint8_t maximum = 0;
                for (int tz = firstTexel(z); tz <= lastTexel(z, densityDepth); ++tz) {
                    for (int ty = firstTexel(y); ty <= lastTexel(y, densityHeight); ++ty) {
                        const auto* row = density + (tz * densityHeight + ty) * densityWidth;
                        for (int tx = firstTexel(x); tx <= lastTexel(x, densityWidth); ++tx) {
                            minimum = std::min(minimum, row[tx]);
                            maximum = std::max(maximum, row[tx]);
                        }
                    }
                }
                cells[cellIndex(x, y, z)] = {minimum / 255.0f, maximum / 255.0f};
                if (maximum != 0) { occupied.push_back({x, y, z}); }
            }
        }
    }

    // Empty cells store the minimum L-infinity gap between their closed box
    // and any occupied cell's box. Multiplying by the smallest world cell
    // dimension gives a lower bound on the distance to any nonzero texel support.
    const auto gap = [](int a, int b) { return std::max(0, std::abs(a - b) - 1); };
    for (int z = 0; z < depth; ++z) {
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                auto& cell = cells[cellIndex(x, y, z)];
                if (cell.maxBody > 0.0f) { continue; }
                int distance = std::max({width, height, depth});
                for (const auto& other : occupied) {
                    distance = std::min(distance, std::max({gap(x, other[0]), gap(y, other[1]), gap(z, other[2])}));
                }
                cell.minBodyOrEmptyDistance = static_cast<float>(distance);
            }
        }
    }
    return cells;
}

Result<AtmosphereUInt4> voxelCloudResources(Device& device, ResourceRegistry& registry, std::string& log)
{
    // The density and its derived step grid are immutable across cloud placements.
    using Leases = std::array<ResourceLease, 3>;
    static const char key = 0;
    auto state = device.sharedState(&key, [&]() -> Result<std::shared_ptr<void>> {
        auto* graphics = device.getQueue(QueueType::Graphics);
        if (!graphics) { log = "Voxel cloud texture requires a graphics upload queue"; return makeError(Error::Unsupported); }
        const auto& shape = kVoxelCloudDensity;
        auto staging = device.createBuffer({.size = uint64_t(shape.width) * shape.height * shape.depth,
            .usage = BufferUsageBits::TransferSource, .memoryLocation = MemoryLocation::HostUpload});
        if (!staging) { return makeError(staging.error()); }
        auto* density = static_cast<uint8_t*>((*staging)->map());
        if (!density) { return makeError(Error::Failure); }
        auto* voxel = density;

        struct Lobe { float3 centre, radii; float density; };
        const Lobe lobes[]{
            {{0.50f, 0.35f, 0.50f}, {0.39f, 0.21f, 0.33f}, 0.85f},
            {{0.29f, 0.44f, 0.54f}, {0.20f, 0.25f, 0.24f}, 0.90f},
            {{0.48f, 0.56f, 0.46f}, {0.25f, 0.33f, 0.27f}, 1.00f},
            {{0.63f, 0.57f, 0.52f}, {0.24f, 0.30f, 0.27f}, 0.89f},
            {{0.73f, 0.42f, 0.50f}, {0.19f, 0.19f, 0.20f}, 0.74f},
            {{0.50f, 0.79f, 0.47f}, {0.14f, 0.16f, 0.16f}, 0.83f},
            {{0.16f, 0.33f, 0.56f}, {0.12f, 0.12f, 0.15f}, 0.61f},
        };
        for (uint32_t z = 0; z < shape.depth; ++z) {
            for (uint32_t y = 0; y < shape.height; ++y) {
                for (uint32_t x = 0; x < shape.width; ++x) {
                    const float3 uv{(float(x) + 0.5f) / shape.width, (float(y) + 0.5f) / shape.height,
                        (float(z) + 0.5f) / shape.depth};
                    float body = 0.0f;
                    for (const auto& lobe : lobes) {
                        const float3 q = (uv - lobe.centre) / lobe.radii;
                        const float core = std::clamp((1.0f - dot(q, q)) / 0.66f, 0.0f, 1.0f);
                        body = std::max(body, lobe.density * core * core * (3.0f - 2.0f * core));
                    }
                    *voxel++ = static_cast<uint8_t>(std::lround(body * 255.0f));
                }
            }
        }
        const auto stepCells = buildVoxelCloudStepCells(density);
        (*staging)->flush();
        (*staging)->unmap();
        auto* compute = device.getQueue(QueueType::Compute);
        auto texture = uploadCloudShapeTexture(device, registry, shape, *graphics, compute, **staging);
        if (!texture) { return makeError(texture.error()); }
        auto gridStaging = device.createBuffer({.size = sizeof(stepCells), .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload});
        if (!gridStaging) { return makeError(gridStaging.error()); }
        void* gridData = (*gridStaging)->map();
        if (!gridData) { return makeError(Error::Failure); }
        std::memcpy(gridData, stepCells.data(), sizeof(stepCells));
        (*gridStaging)->flush();
        (*gridStaging)->unmap();
        auto grid = uploadCloudShapeTexture(device, registry, kVoxelCloudStepGrid, *graphics, compute, **gridStaging);
        if (!grid) { return makeError(grid.error()); }
        auto sampler = registry.sampler({});
        if (!sampler) { return makeError(sampler.error()); }
        return std::make_shared<Leases>(Leases{std::move(*texture), std::move(*sampler), std::move(*grid)});
    });
    if (!state) { return makeError(state.error()); }
    const auto& leases = *std::static_pointer_cast<Leases>(*state);
    return AtmosphereUInt4{leases[0].shaderIndex(), leases[1].shaderIndex(), leases[2].shaderIndex(), 0u};
}

} // namespace

float3 atmosphereSpectrumToWorking(const float3& s)
{
    // 1 nm trapezoidal integration over 360..830 nm of piecewise-linear
    // spectral basis functions at 680/550/440 nm (constant endpoint tails).
    // CMFs: Wyman, Sloan and Shirley, JCGT 2(2), 2013, equation 4/table 1.
    // https://jcgt.org/published/0002/02/01/paper.pdf
    const float3 xyz{
        683.0f * (32.2813132251f * s.x + 57.6281726163f * s.y + 16.8049788713f * s.z),
        683.0f * (18.3286150698f * s.x + 76.9932864076f * s.y + 11.6242660516f * s.z),
        683.0f * (0.00697408432f * s.x + 17.1338590149f * s.y + 89.7146153395f * s.z),
    };
    const auto result = color::transform(sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg ?
        color::kXYZToAP1 : color::kXYZToRec709, {xyz.x, xyz.y, xyz.z});
    return {result[0], result[1], result[2]};
}

GPUAtmosphereParameters buildGPUAtmosphereParameters(const environment::EnvironmentSnapshot& environment,
    const std::array<double, 3>& observerWorldMetres)
{
    const auto& a = environment.atmosphere;
    GPUAtmosphereParameters p{};
    for (uint32_t axis = 0; axis < 3; ++axis) {
        // Subtract before narrowing: an observer can share a very large world
        // origin with the planet without losing its local altitude.
        p.observerPlanetBottom[axis] = static_cast<float>((observerWorldMetres[axis] - a.planetCenter[axis]) * 0.001);
        p.observerWorldTop[axis] = static_cast<float>(observerWorldMetres[axis]);
    }
    p.observerPlanetBottom[3] = a.bottomRadiusKm;
    p.observerWorldTop[3] = a.topRadiusKm;
    p.rayleighScaleHeight = {a.rayleighScattering.x, a.rayleighScattering.y, a.rayleighScattering.z, a.rayleighScaleHeightKm};
    p.mieScatteringScaleHeight = {a.mieScattering.x, a.mieScattering.y, a.mieScattering.z, a.mieScaleHeightKm};
    p.mieExtinctionAnisotropy = {a.mieExtinction.x, a.mieExtinction.y, a.mieExtinction.z, a.mieAnisotropy};
    p.ozoneCenter = {a.ozoneAbsorption.x, a.ozoneAbsorption.y, a.ozoneAbsorption.z, a.ozoneCenterAltitudeKm};
    p.groundOzoneWidth = {a.groundAlbedo.x, a.groundAlbedo.y, a.groundAlbedo.z, a.ozoneWidthKm};
    auto source = [](const environment::CelestialLight& light, auto& direction, auto& spectrum) {
        const double length = std::sqrt(double(light.direction.x) * light.direction.x +
            double(light.direction.y) * light.direction.y + double(light.direction.z) * light.direction.z);
        direction = {static_cast<float>(-light.direction.x / length), static_cast<float>(-light.direction.y / length),
            static_cast<float>(-light.direction.z / length), light.angularRadius};
        spectrum = {light.topOfAtmosphereIrradiance.x, light.topOfAtmosphereIrradiance.y,
            light.topOfAtmosphereIrradiance.z, light.enabled ? 1.0f : 0.0f};
    };
    source(environment.celestial[0], p.sunDirectionRadius, p.sunIrradianceEnabled);
    source(environment.celestial[1], p.moonDirectionRadius, p.moonIrradianceEnabled);
    p.settings = {a.maxAerialDistanceKm, environment.source == environment::EnvironmentSource::PhysicalAtmosphere ? 1.0f : 0.0f,
        a.aerialPerspectiveStartDepthKm, 0.0f};
    const auto& weather = environment.weather;
    p.cloudLayer = {weather.cloudBaseAltitudeKm, weather.cloudTopAltitudeKm,
        weather.cloudCoverage, weather.cloudDensity * (1.0f + 0.5f * weather.precipitation)};
    p.cloudOptics = {weather.cloudExtinctionPerKm, 0.98f, 0.8f, weather.cloudEnabled ? 1.0f : 0.0f};
    p.cloudShapeTransform = {weather.cloudPatternOffsetKm.x, weather.cloudPatternOffsetKm.y, weather.cloudVerticalNoiseWorldSizeKm, 0.0f};
    if (weather.voxelCloud) {
        const auto& bounds = *weather.voxelCloud;
        const auto& offset = environment.voxelCloudWindOffsetMetres;
        const auto movingCornerKm = [&](const float3& corner, float w) -> AtmosphereFloat4 {
            return {float((corner.x + offset[0]) * 0.001f), corner.y * 0.001f,
                float((corner.z + offset[1]) * 0.001f), w};
        };
        p.voxelCloudMinKm = movingCornerKm(bounds.minimumMetres, 1.0f);
        p.voxelCloudMaxKm = movingCornerKm(bounds.maximumMetres, 0.0f);
    }
    const bool activeClouds = weather.cloudEnabled && weather.cloudCoverage > 0.0f &&
        weather.cloudDensity > 0.0f && weather.cloudExtinctionPerKm > 0.0f;
    const uint32_t neuralFlags = (activeClouds && weather.cloudShadingModel == environment::CloudShadingModel::Neural)
        ? (1u | ((weather.cloudNeuralProfile & 3u) << 1u)) : 0u;
    p.voxelCloudMaxKm[3] = std::bit_cast<float>(neuralFlags);
    const auto wind = environment::normalizedWeatherWindDirection(weather);
    // The two material noise layers move by integer UV periods when the wind
    // displacement wraps by eight layouts. Reduce before narrowing.
    const bool movingClouds = weather.cloudEnabled && weather.cloudCoverage > 0.0f && weather.cloudDensity > 0.0f &&
        weather.cloudExtinctionPerKm > 0.0f && weather.windSpeed > 0.0f;
    const double cloudElapsed = movingClouds ? environment.elapsedSeconds : 0.0;
    const double windKm = cloudElapsed * double(weather.windSpeed) * 0.001;
    const double windPeriodKm = 8.0 * weather.cloudPatternWorldSizeKm;
    p.cloudAdvection = {static_cast<float>(std::remainder(windKm * wind.x, windPeriodKm)), weather.cloudPatternWorldSizeKm,
        static_cast<float>(std::remainder(windKm * wind.y, windPeriodKm)), std::bit_cast<float>(weather.noiseSeed)};
    const double detailPeriodKm = weather.cloudDetailWorldSizeKm;
    if (detailPeriodKm > 0.0) {
        p.cloudDetailSampling = {weather.cloudDetailWorldSizeKm, weather.cloudDetailErosion,
            static_cast<float>(std::remainder(windKm * wind.x, detailPeriodKm) / detailPeriodKm),
            static_cast<float>(std::remainder(windKm * wind.y, detailPeriodKm) / detailPeriodKm)};
    } else {
        p.cloudDetailSampling = {0.0f, 1.0f - weather.cloudWarpStrength, 1.0f / weather.cloudWarpDetailScale - 1.0f, 0.0f};
    }
    const double observerRadius = std::sqrt(double(p.observerPlanetBottom[0]) * p.observerPlanetBottom[0] +
        double(p.observerPlanetBottom[1]) * p.observerPlanetBottom[1] + double(p.observerPlanetBottom[2]) * p.observerPlanetBottom[2]);
    // UE VolumetricCloudRendering.cpp: snap the sub-camera ground point in world
    // space, then align world zero to the light's two-texel tracing grid.
    const double3 centreKm(a.planetCenter[0] * 0.001, a.planetCenter[1] * 0.001, a.planetCenter[2] * 0.001);
    const double snapKm = std::min(20.0, (20.0 / 32.0) * weather.cloudShadowExtentKm);
    const auto snapGround = [&](uint32_t axis) {
        const double groundKm = a.planetCenter[axis] * 0.001 +
            double(p.observerPlanetBottom[axis]) * a.bottomRadiusKm / std::max(observerRadius, 1e-6);
        return std::floor((groundKm + 0.5 * snapKm) / snapKm) * snapKm;
    };
    const double3 snappedKm(snapGround(0), snapGround(1), snapGround(2));
    const float halfWidthKm = weather.cloudShadowExtentKm;
    p.cloudShadowCentre[3] = halfWidthKm;
    const auto shadowPlan = buildCelestialShadowPlan(environment, observerWorldMetres);
    const auto buildShadowProjection = [&](const AtmosphereFloat4& direction, AtmosphereFloat4& anchor, uint32_t slot) {
        const double3 forward(-direction[0], -direction[1], -direction[2]);
        const double3 up = std::abs(forward.y) > 0.99f ? double3(1, 0, 0) : double3(0, 1, 0);
        const double3 right = normalize(cross(forward, up));
        const double3 vertical = cross(right, forward);
        const double grid = 4.0 * halfWidthKm / (2 * AtmosphereResourcesGPU::kCloudShadowSize);
        const auto offset = [&](const double3& axis) {
            const double origin = -dot(snappedKm, axis);
            return origin - std::floor(origin / grid + 0.5) * grid;
        };
        const double3 planetKm = (snappedKm - centreKm) + right * offset(right) + vertical * offset(vertical);
        anchor[0] = static_cast<float>(planetKm.x);
        anchor[1] = static_cast<float>(planetKm.y);
        anchor[2] = static_cast<float>(planetKm.z);
        if ((shadowPlan.activeMask & (1u << slot)) == 0) { return; }

        const double3 atlasAnchor(anchor[0], anchor[1], anchor[2]);
        const double3 axis = normalize(forward);
        if (weather.voxelCloud) {
            // Use the same world-to-planet origin and translated bounds as the GPU intersection.
            const double3 minimum(p.voxelCloudMinKm[0], p.voxelCloudMinKm[1], p.voxelCloudMinKm[2]);
            const double3 maximum(p.voxelCloudMaxKm[0], p.voxelCloudMaxKm[1], p.voxelCloudMaxKm[2]);
            const double3 observerPlanet(p.observerPlanetBottom[0], p.observerPlanetBottom[1], p.observerPlanetBottom[2]);
            const double3 observerWorld(p.observerWorldTop[0] * 0.001f, p.observerWorldTop[1] * 0.001f,
                p.observerWorldTop[2] * 0.001f);
            const double3 halfSize = (maximum - minimum) * 0.5;
            const double3 centerFromAnchor = ((minimum + halfSize) - observerWorld) + (observerPlanet - atlasAnchor);
            const auto projectedRadius = [&](const double3& basis) {
                return std::abs(basis.x) * halfSize.x + std::abs(basis.y) * halfSize.y + std::abs(basis.z) * halfSize.z;
            };
            // Allow for fp32 rounding when the shader constructs its planet-relative ray origin.
            const double paddingKm = 8.0 * std::numeric_limits<float>::epsilon() *
                (observerRadius + length(centerFromAnchor) + halfWidthKm);
            if (std::abs(dot(centerFromAnchor, right)) > halfWidthKm + projectedRadius(right) + paddingKm ||
                std::abs(dot(centerFromAnchor, vertical)) > halfWidthKm + projectedRadius(vertical) + paddingKm) {
                return;
            }
            const double nearOffsetKm = projectedRadius(axis) - dot(centerFromAnchor, axis) + paddingKm;
            p.cloudShadowNearExtensionKm[slot] = static_cast<float>(std::max(0.0, nearOffsetKm - halfWidthKm));
            return;
        }
        // The closest point in the light-plane square to the projected planet center
        // gives the cloud sphere's nearest surface along the light axis.
        const double x = std::max(0.0, std::abs(dot(atlasAnchor, right)) - halfWidthKm);
        const double y = std::max(0.0, std::abs(dot(atlasAnchor, vertical)) - halfWidthKm);
        const double cloudTopRadiusKm = float(a.bottomRadiusKm + weather.cloudTopAltitudeKm);
        // Allow for the shader's float basis, origin and sphere-intersection arithmetic.
        const double paddedRadiusKm = cloudTopRadiusKm * (1.0 + 8.0 * std::numeric_limits<float>::epsilon());
        const double axisDistanceSquared = paddedRadiusKm * paddedRadiusKm - x * x - y * y;
        if (axisDistanceSquared <= 0.0) { return; }
        const double nearOffsetKm = dot(atlasAnchor, axis) + std::sqrt(axisDistanceSquared);
        p.cloudShadowNearExtensionKm[slot] = static_cast<float>(std::max(0.0, nearOffsetKm - halfWidthKm));
    };
    buildShadowProjection(p.sunDirectionRadius, p.cloudShadowCentre, 0);
    buildShadowProjection(p.moonDirectionRadius, p.cloudShadowMoonAnchor, 1);
    p.cloudShadowBudget = {float(shadowPlan.sampleCounts[0]), float(shadowPlan.sampleCounts[1]),
        float(shadowPlan.activeMask), shadowPlan.dominantIndex == 0xffffffffu ? -1.0f : float(shadowPlan.dominantIndex)};
    p.weatherComposition = {weather.aerosolDensity, weather.humidity, weather.precipitation,
        static_cast<float>(std::remainder(cloudElapsed, 1024.0))};
    const auto& astronomy = environment.evaluatedAstronomy;
    p.moonToSun = {astronomy.moonToSunDirection.x, astronomy.moonToSunDirection.y,
        astronomy.moonToSunDirection.z, astronomy.automatic ? 1.0f : 0.0f};
    p.moonPhase = {astronomy.moonPhaseAngleRadians, astronomy.moonIlluminatedFraction, astronomy.moonLambertPhase, 0.0f};
    p.cloudShapeResources.fill(UINT32_MAX);
    return p;
}

std::array<float, 3> atmosphereSpectrumToWorkingColor(std::array<float, 3> spectrum)
{
    const auto result = atmosphereSpectrumToWorking({spectrum[0], spectrum[1], spectrum[2]});
    return {result.x, result.y, result.z};
}

uint64_t neuralSkyViewKernelKey(bool shadowed, uint32_t hiddenDim, uint32_t hiddenLayerCount, bool coopVec)
{
    return (uint64_t(shadowed ? 1u : 0u) << 24u) |
        (uint64_t(coopVec ? 1u : 0u) << 16u) |
        (uint64_t(hiddenLayerCount & 0xFFu) << 8u) |
        uint64_t(hiddenDim & 0xFFu);
}

Result<ComputeKernel> compileNeuralSkyViewKernel(
    Device& device,
    bool shadowed,
    uint32_t hiddenDim,
    uint32_t hiddenLayerCount,
    bool coopVec,
    std::string& log)
{
    const std::string hiddenDimStr = std::to_string(hiddenDim);
    const std::string hiddenLayersStr = std::to_string(hiddenLayerCount);
    const std::array<SlangMacroDefine, 4> defines{{
        {"METALLIC_SKYVIEW_CLOUD_NEURAL", "1"},
        {"METALLIC_CLOUD_NEURAL_COOPVEC", coopVec ? "1" : "0"},
        {"METALLIC_CLOUD_NEURAL_HIDDEN_DIM", hiddenDimStr.c_str()},
        {"METALLIC_CLOUD_NEURAL_HIDDEN_LAYERS", hiddenLayersStr.c_str()},
    }};
    static constexpr std::array<const char*, 1> kCoopVecCapabilities{"spvCooperativeVectorNV"};
    const std::span<const char* const> capabilities = coopVec
        ? std::span<const char* const>(kCoopVecCapabilities)
        : std::span<const char* const>{};
    const char* entry = shadowed ? "shadowedSkyViewMain" : "skyViewMain";
    const char* debugName = shadowed
        ? (coopVec ? "SkyViewShadowedNeuralCoopVec" : "SkyViewShadowedNeuralPortable")
        : (coopVec ? "SkyViewNeuralCoopVec" : "SkyViewNeuralPortable");
    ComputeKernel kernel;
    auto result = ShaderRegistry::instance().getComputeKernel(
        device,
        SlangShaderDesc{
            .moduleName = "Features/Environment/SkyView",
            .entryPointName = entry,
            .searchPath = PROJECT_SOURCE_DIR "/Shaders",
            .capabilities = capabilities,
            .macroDefines = defines,
        },
        ComputeKernelDesc{
            .parameters = parameterAbi<AtmospherePrecomputeParams>(kAtmospherePrecomputeABI, ParameterTransport::InlinePush),
            .debugName = debugName,
        },
        kernel,
        log);
    if (!result) { return makeError(result.error()); }
    return kernel;
}

struct NeuralSkyViewKernelDeviceCache {
    std::mutex mutex;
    std::unordered_map<uint64_t, ComputeKernel> kernels;
};

Result<ComputeKernel> atmosphereNeuralSkyViewKernel(
    Device& device,
    bool shadowed,
    uint32_t hiddenDim,
    uint32_t hiddenLayerCount,
    bool coopVec,
    std::string& log)
{
    static const char kCacheKey = 0;
    auto state = device.sharedState(&kCacheKey, []() -> Result<std::shared_ptr<void>> {
        return std::make_shared<NeuralSkyViewKernelDeviceCache>();
    });
    if (!state) { return makeError(state.error()); }
    auto cache = std::static_pointer_cast<NeuralSkyViewKernelDeviceCache>(*state);
    const uint64_t key = neuralSkyViewKernelKey(shadowed, hiddenDim, hiddenLayerCount, coopVec);
    {
        std::scoped_lock lock(cache->mutex);
        if (const auto it = cache->kernels.find(key); it != cache->kernels.end() && it->second.valid()) {
            return it->second;
        }
    }
    auto compiled = compileNeuralSkyViewKernel(device, shadowed, hiddenDim, hiddenLayerCount, coopVec, log);
    if (!compiled) { return makeError(compiled.error()); }
    std::scoped_lock lock(cache->mutex);
    auto [it, inserted] = cache->kernels.emplace(key, std::move(*compiled));
    return it->second;
}

class AtmospherePrecomputeKernels {
    friend class AtmosphereResourcesGPU;
    const Device* device_ = nullptr;
    std::array<ComputeKernel, 7> kernels_;
    mutable std::mutex neuralMutex_;
    mutable ComputeKernel cloudNeuralEnvLutKernel_;
    mutable std::unordered_map<uint64_t, ComputeKernel> neuralSkyViewKernels_;

    Result<ComputeKernel> getCloudNeuralEnvLutKernel(Device& device, std::string& log) const
    {
        {
            std::scoped_lock lock(neuralMutex_);
            if (cloudNeuralEnvLutKernel_.valid()) { return cloudNeuralEnvLutKernel_; }
        }
        ComputeKernel compiled;
        auto result = ShaderRegistry::instance().getComputeKernel(
            device,
            SlangShaderDesc{
                .moduleName = "Features/Environment/CloudNeuralEnvironmentLut",
                .entryPointName = "cloudNeuralEnvironmentLutMain",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders",
            },
            ComputeKernelDesc{
                .parameters = parameterAbi<CloudNeuralEnvironmentLutParams>(kCloudNeuralEnvironmentLutABI),
                .debugName = "cloudNeuralEnvironmentLutMain",
            },
            compiled,
            log);
        if (!result) { return makeError(result.error()); }
        std::scoped_lock lock(neuralMutex_);
        if (!cloudNeuralEnvLutKernel_.valid()) { cloudNeuralEnvLutKernel_ = std::move(compiled); }
        return cloudNeuralEnvLutKernel_;
    }

    Result<ComputeKernel> getNeuralSkyViewKernel(
        Device& device,
        uint32_t hiddenDim,
        uint32_t hiddenLayerCount,
        bool coopVec,
        std::string& log) const
    {
        const uint64_t key = neuralSkyViewKernelKey(false, hiddenDim, hiddenLayerCount, coopVec);
        {
            std::scoped_lock lock(neuralMutex_);
            if (const auto it = neuralSkyViewKernels_.find(key); it != neuralSkyViewKernels_.end() && it->second.valid()) {
                return it->second;
            }
        }
        auto compiled = compileNeuralSkyViewKernel(device, false, hiddenDim, hiddenLayerCount, coopVec, log);
        if (!compiled) { return makeError(compiled.error()); }
        std::scoped_lock lock(neuralMutex_);
        auto [it, inserted] = neuralSkyViewKernels_.emplace(key, std::move(*compiled));
        return it->second;
    }
};

struct AtmosphereResourcesGPU::Impl {
    struct Image {
        std::unique_ptr<Texture> texture;
        std::unique_ptr<TextureView> view;
        std::vector<std::unique_ptr<TextureView>> mips;
        ResourceLease sampledLease;
    };
    Device* device = nullptr;
    std::shared_ptr<const AtmospherePrecomputeKernels> kernels;
    std::shared_ptr<Image> transmittance = std::make_shared<Image>();
    std::shared_ptr<Image> multiScattering = std::make_shared<Image>();
    Image skyView, radiance;
    std::shared_ptr<Image> cloudShadow = std::make_shared<Image>();
    std::shared_ptr<Image> cloudLighting;
    std::shared_ptr<Image> cloudNeuralEnvLut;
    std::unique_ptr<Buffer> aerial;
    std::unique_ptr<Texture> aerialVolume;
    std::unique_ptr<TextureView> aerialVolumeView;
    std::unique_ptr<Buffer> parameterBuffer;
    GPUAtmosphereParameters parameters{};
    bool recorded = false;
    bool sharedMedium = false;
    bool sharedCloudShadow = false;
    bool sharedCloudLighting = false;
    GPUAtmosphereParameters mediumParameters{};

    static Result<> createImageOnDevice(Device& targetDevice, Image& image, uint32_t width, uint32_t height,
        uint32_t mipCount, Format format = Format::RGBA16Sfloat)
    {
        auto result = targetDevice.createTexture(TextureDesc{
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage | TextureUsageBits::TransferSource,
            .format = format, .width = width, .height = height, .depth = 1,
            .mipCount = mipCount, .layerCount = 1, .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
        }).transform([&](auto value) { image.texture = std::move(value); });
        if (!result) { return result; }
        result = targetDevice.createTextureView(*image.texture, TextureViewDesc{.format = format,
            .range = {.baseMip = 0, .mipCount = mipCount, .baseLayer = 0, .layerCount = 1}})
            .transform([&](auto value) { image.view = std::move(value); });
        if (!result) { return result; }
        image.mips.resize(mipCount);
        for (uint32_t mip = 0; mip < mipCount; ++mip) {
            result = targetDevice.createTextureView(*image.texture, TextureViewDesc{.format = format,
                .range = {.baseMip = mip, .mipCount = 1, .baseLayer = 0, .layerCount = 1}})
                .transform([&](auto value) { image.mips[mip] = std::move(value); });
            if (!result) { return result; }
        }
        return {};
    }

    Result<> createImage(Image& image, uint32_t width, uint32_t height, uint32_t mipCount,
        Format format = Format::RGBA16Sfloat)
    {
        return createImageOnDevice(*device, image, width, height, mipCount, format);
    }

    static Result<> imageBarrier(CommandBuffer& commands, Image& image, uint32_t mip, TextureLayout before, TextureLayout after)
    {
        TextureBarrierDesc barrier{.texture = image.texture.get(), .oldLayout = before, .newLayout = after,
            .before = {before == TextureLayout::Undefined ? PipelineStageBits::None : PipelineStageBits::AllCommands,
                before == TextureLayout::Undefined ? AccessBits::None : AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
            .range = {.baseMip = mip, .mipCount = 1, .baseLayer = 0, .layerCount = 1}};
        return commands.synchronize(BarrierDesc{.textures = {&barrier, 1}});
    }
};

AtmosphereResourcesGPU::AtmosphereResourcesGPU() : impl_(std::make_unique<Impl>()) {}
AtmosphereResourcesGPU::~AtmosphereResourcesGPU() = default;

Result<> AtmosphereResourcesGPU::patchCloudParameterResources(
    Device& device,
    const environment::EnvironmentSnapshot& environment,
    GPUAtmosphereParameters& parameters,
    uint32_t cloudLightingShaderIndex,
    uint32_t cloudShadowShaderIndex,
    std::string& log)
{
    if (!environment.weather.cloudEnabled || parameters.cloudLayer[2] <= 0.0f ||
        parameters.cloudLayer[3] <= 0.0f || parameters.cloudOptics[0] <= 0.0f) {
        return {};
    }
    auto registry = ResourceRegistry::forDevice(device);
    if (!registry) { return makeError(registry.error()); }
    auto shapes = cloudShapeResources(device, **registry, log);
    if (!shapes) { return makeError(shapes.error()); }
    parameters.cloudShapeResources = *shapes;
    if (environment.weather.voxelCloud) {
        auto voxel = voxelCloudResources(device, **registry, log);
        if (!voxel) { return makeError(voxel.error()); }
        parameters.voxelCloudResources = *voxel;
    }
    if (cloudLightingShaderIndex != UINT32_MAX) {
        parameters.settings[3] = std::bit_cast<float>(cloudLightingShaderIndex);
    }
    if (cloudShadowShaderIndex != UINT32_MAX) {
        parameters.cloudShadowMoonAnchor[3] = std::bit_cast<float>(cloudShadowShaderIndex);
    }
    return {};
}

Result<AtmosphereResourcesGPU::SharedCloudLightingHandle> AtmosphereResourcesGPU::createCloudLighting(
    Device& device,
    bool allocateNeuralEnvLut,
    std::string& log)
{
    auto registry = ResourceRegistry::forDevice(device);
    if (!registry) { return makeError(registry.error()); }
    auto cloudLighting = std::make_shared<Impl::Image>();
    if (auto result = Impl::createImageOnDevice(device, *cloudLighting, 3, 1, 1, Format::RGBA32Sfloat); !result) {
        log = "Failed to allocate cloud lighting LUT image";
        return makeError(result.error());
    }
    auto sampled = (*registry)->sampledImage(*cloudLighting->view);
    if (!sampled) {
        log = "Failed to register cloud lighting LUT bindless view";
        return makeError(sampled.error());
    }
    cloudLighting->sampledLease = std::move(*sampled);

    std::shared_ptr<Impl::Image> neuralEnvLut;
    if (allocateNeuralEnvLut) {
        neuralEnvLut = std::make_shared<Impl::Image>();
        if (auto result = Impl::createImageOnDevice(device, *neuralEnvLut, kCloudNeuralEnvLutWidth, 1, 1, Format::RGBA32Sfloat); !result) {
            log = "Failed to allocate cloud neural environment LUT image";
            return makeError(result.error());
        }
    }
    return SharedCloudLightingHandle{
        .cloudLightingOwner = cloudLighting,
        .cloudNeuralEnvLutOwner = neuralEnvLut,
        .cloudLightingTexture = cloudLighting->texture.get(),
        .cloudLightingView = cloudLighting->view.get(),
        .cloudLightingShaderIndex = cloudLighting->sampledLease.shaderIndex(),
        .cloudNeuralEnvLutTexture = neuralEnvLut ? neuralEnvLut->texture.get() : nullptr,
        .cloudNeuralEnvLutView = neuralEnvLut ? neuralEnvLut->view.get() : nullptr,
        .device = &device,
        .hasNeuralEnvLut = allocateNeuralEnvLut,
    };
}

Result<> AtmosphereResourcesGPU::recordCloudLighting(
    CommandBuffer& commands,
    const AtmospherePrecomputeKernels& kernels,
    const SharedMediumHandle& medium,
    const SharedCloudLightingHandle& cloudLighting,
    Buffer& parametersBuffer,
    const GPUAtmosphereParameters& parameters,
    std::string& log)
{
    if (!medium.valid() || !cloudLighting.valid() ||
        kernels.device_ != medium.device || cloudLighting.device != medium.device) {
        log = "Invalid cloud lighting LUT precompute resources";
        return makeError(Error::InvalidArgument);
    }
    auto registry = ResourceRegistry::forDevice(*cloudLighting.device);
    if (!registry) { return makeError(registry.error()); }
    auto* lightingImage = static_cast<Impl::Image*>(cloudLighting.cloudLightingOwner.get());
    ParameterWriter writer(*cloudLighting.device, **registry, RenderFrameContext::from(commands));
    AtmospherePrecomputeParams params{};
    params.parameters = writer.bufferSpan(&parametersBuffer, 16, 16);
    params.transmittance = writer.sampledImage(medium.transmittanceView);
    params.multiScattering = writer.sampledImage(medium.multiScatteringView);
    if (auto result = Impl::imageBarrier(commands, *lightingImage, 0, TextureLayout::Undefined, TextureLayout::General); !result) {
        return result;
    }
    params.output = writer.storageImage(lightingImage->mips[0].get());
    params.dimensions = {3u, 1u, 1u, 0u};
    auto encoded = writer.encode(params, kAtmospherePrecomputeABI, ParameterTransport::InlinePush);
    if (!encoded) { return makeError(encoded.error()); }
    if (auto result = kernels.kernels_[6].dispatch(commands, *encoded, 1u, 1u, 1u); !result) { return result; }
    if (auto result = Impl::imageBarrier(commands, *lightingImage, 0, TextureLayout::General, TextureLayout::ShaderRead); !result) {
        return result;
    }

    if (cloudLighting.hasNeuralEnvLut && atmosphereCloudNeuralEnabled(parameters)) {
        auto envKernelResult = kernels.getCloudNeuralEnvLutKernel(*cloudLighting.device, log);
        if (!envKernelResult) { return makeError(envKernelResult.error()); }
        auto* neuralImage = static_cast<Impl::Image*>(cloudLighting.cloudNeuralEnvLutOwner.get());
        if (auto result = Impl::imageBarrier(commands, *neuralImage, 0, TextureLayout::Undefined, TextureLayout::General); !result) {
            return result;
        }
        CloudNeuralEnvironmentLutParams envParams{};
        envParams.atmosphereParameters = writer.buffer(&parametersBuffer);
        envParams.transmittanceLut = writer.sampledImageHandle(medium.transmittanceView);
        envParams.multiScatteringLut = writer.sampledImageHandle(medium.multiScatteringView);
        envParams.outputLut = writer.storageImageHandle(neuralImage->mips[0].get());
        auto envEncoded = writer.encode(envParams, kCloudNeuralEnvironmentLutABI);
        if (!envEncoded) { return makeError(envEncoded.error()); }
        if (auto result = envKernelResult->dispatch(commands, *envEncoded, 1u, 1u, 1u); !result) { return result; }
        if (auto result = Impl::imageBarrier(commands, *neuralImage, 0, TextureLayout::General, TextureLayout::ShaderRead); !result) {
            return result;
        }
    }
    return {};
}

Result<AtmosphereResourcesGPU::SharedCloudShadowHandle> AtmosphereResourcesGPU::createCloudShadow(
    Device& device,
    std::string& log)
{
    auto registry = ResourceRegistry::forDevice(device);
    if (!registry) { return makeError(registry.error()); }
    auto shadow = std::make_shared<Impl::Image>();
    if (auto result = Impl::createImageOnDevice(device, *shadow, 2 * kCloudShadowSize, kCloudShadowSize, 1, Format::RGBA32Sfloat); !result) {
        log = "Failed to allocate cloud shadow atlas image";
        return makeError(result.error());
    }
    auto sampled = (*registry)->sampledImage(*shadow->view);
    if (!sampled) {
        log = "Failed to register cloud shadow bindless view";
        return makeError(sampled.error());
    }
    shadow->sampledLease = std::move(*sampled);
    return SharedCloudShadowHandle{
        .owner = shadow,
        .texture = shadow->texture.get(),
        .view = shadow->view.get(),
        .shaderIndex = shadow->sampledLease.shaderIndex(),
        .device = &device,
    };
}

Result<> AtmosphereResourcesGPU::recordCloudShadow(
    CommandBuffer& commands,
    const AtmospherePrecomputeKernels& kernels,
    const SharedMediumHandle& medium,
    const SharedCloudShadowHandle& cloudShadow,
    Buffer& parametersBuffer,
    uint32_t rowOffset,
    uint32_t rowCount,
    bool preservePriorRows,
    std::string& log)
{
    if (!medium.valid() || !cloudShadow.valid() ||
        kernels.device_ != medium.device || cloudShadow.device != medium.device) {
        log = "Invalid cloud shadow precompute resources";
        return makeError(Error::InvalidArgument);
    }
    if (rowCount > 0u && (rowOffset >= kCloudShadowSize || rowOffset + rowCount > kCloudShadowSize)) {
        log = "Cloud shadow row-band slice out of bounds";
        return makeError(Error::InvalidArgument);
    }
    auto registry = ResourceRegistry::forDevice(*cloudShadow.device);
    if (!registry) { return makeError(registry.error()); }
    auto* shadowImage = static_cast<Impl::Image*>(cloudShadow.owner.get());
    const TextureLayout initialLayout = preservePriorRows ? TextureLayout::ShaderRead : TextureLayout::Undefined;
    if (auto result = Impl::imageBarrier(commands, *shadowImage, 0, initialLayout, TextureLayout::General); !result) {
        return result;
    }
    ParameterWriter writer(*cloudShadow.device, **registry, RenderFrameContext::from(commands));
    AtmospherePrecomputeParams params{};
    params.parameters = writer.bufferSpan(&parametersBuffer, 16, 16);
    params.transmittance = writer.sampledImage(medium.transmittanceView);
    params.multiScattering = writer.sampledImage(medium.multiScatteringView);
    params.output = writer.storageImage(shadowImage->mips[0].get());
    params.dimensions = {2u * kCloudShadowSize, kCloudShadowSize, 1u, 0u};
    params.aerialVolumePadding2 = rowCount > 0u
        ? ((rowOffset & 0xFFFFu) | ((rowCount & 0xFFFFu) << 16u))
        : 0u;
    auto encoded = writer.encode(params, kAtmospherePrecomputeABI, ParameterTransport::InlinePush);
    if (!encoded) { return makeError(encoded.error()); }
    const uint32_t dispatchWidth = 2u * kCloudShadowSize;
    const uint32_t dispatchHeight = rowCount > 0u ? rowCount : kCloudShadowSize;
    if (auto result = kernels.kernels_[5].dispatch(commands, *encoded,
            (dispatchWidth + 7u) / 8u, (dispatchHeight + 7u) / 8u, 1u); !result) {
        return result;
    }
    return Impl::imageBarrier(commands, *shadowImage, 0, TextureLayout::General, TextureLayout::ShaderRead);
}

Result<> AtmosphereResourcesGPU::initialize(Device& device, const InitDesc& desc, std::string& log)
{
    if (impl_->device != nullptr) { return makeError(Error::InvalidArgument); }
    impl_->device = &device;
    if (desc.sharedMedium.valid()) {
        if (desc.sharedMedium.device != &device) {
            log = "Shared atmosphere medium handle belongs to another device";
            return makeError(Error::InvalidArgument);
        }
        impl_->transmittance = std::static_pointer_cast<Impl::Image>(desc.sharedMedium.transmittanceOwner);
        impl_->multiScattering = std::static_pointer_cast<Impl::Image>(desc.sharedMedium.multiScatteringOwner);
        impl_->mediumParameters = desc.sharedMedium.parameters;
        impl_->sharedMedium = true;
    } else if (desc.sharedMediumPublication != nullptr) {
        const auto* sharedMedium = desc.sharedMediumPublication;
        if (sharedMedium->impl_->device != &device ||
            (!sharedMedium->impl_->recorded && desc.expectedMediumParameters == nullptr) ||
            sharedMedium->impl_->transmittance == nullptr ||
            sharedMedium->impl_->transmittance->texture == nullptr ||
            sharedMedium->impl_->multiScattering == nullptr ||
            sharedMedium->impl_->multiScattering->texture == nullptr) {
            log = "Shared atmosphere medium must be a recorded or same-frame initialized publication on the same device";
            return makeError(Error::InvalidArgument);
        }
        impl_->transmittance = sharedMedium->impl_->transmittance;
        impl_->multiScattering = sharedMedium->impl_->multiScattering;
        impl_->mediumParameters = desc.expectedMediumParameters != nullptr
            ? *desc.expectedMediumParameters : sharedMedium->impl_->parameters;
        impl_->sharedMedium = true;
    }
    if (desc.sharedCloudShadow.valid()) {
        if (desc.sharedCloudShadow.device != &device) {
            log = "Shared cloud shadow handle belongs to another device";
            return makeError(Error::InvalidArgument);
        }
        impl_->cloudShadow = std::static_pointer_cast<Impl::Image>(desc.sharedCloudShadow.owner);
        impl_->sharedCloudShadow = true;
    }
    if (desc.sharedCloudLighting.valid()) {
        if (desc.sharedCloudLighting.device != &device) {
            log = "Shared cloud lighting handle belongs to another device";
            return makeError(Error::InvalidArgument);
        }
        impl_->cloudLighting = std::static_pointer_cast<Impl::Image>(desc.sharedCloudLighting.cloudLightingOwner);
        impl_->cloudNeuralEnvLut = std::static_pointer_cast<Impl::Image>(desc.sharedCloudLighting.cloudNeuralEnvLutOwner);
        impl_->sharedCloudLighting = true;
    }

    auto preparedKernels = desc.preparedKernels;
    if (!preparedKernels) {
        auto prepared = prepareKernels(device, log);
        if (!prepared) { return makeError(prepared.error()); }
        preparedKernels = std::move(*prepared);
    }
    if (preparedKernels->device_ != &device) {
        log = "Atmosphere precompute kernels belong to another device";
        return makeError(Error::InvalidArgument);
    }
    impl_->kernels = std::move(preparedKernels);
    for (auto request : {std::array<uint32_t, 4>{0, kTransmittanceWidth, kTransmittanceHeight, 1},
        {1, kMultiScatteringSize, kMultiScatteringSize, 1}, {2, kSkyViewWidth, kSkyViewHeight, 1},
        {3, kRadianceWidth, kRadianceHeight, kRadianceMipCount}, {4, 2 * kCloudShadowSize, kCloudShadowSize, 1}}) {
        if (impl_->sharedMedium && request[0] < 2) { continue; }
        if (impl_->sharedCloudShadow && request[0] == 4) { continue; }
        auto* image = request[0] == 0 ? impl_->transmittance.get() : request[0] == 1 ? impl_->multiScattering.get() :
            request[0] == 2 ? &impl_->skyView : request[0] == 3 ? &impl_->radiance : impl_->cloudShadow.get();
        // Sky radiance and shadow-column optical depth can exceed FP16 for valid authored media.
        const auto format = request[0] >= 2 ? Format::RGBA32Sfloat : Format::RGBA16Sfloat;
        if (auto result = impl_->createImage(*image, request[1], request[2], request[3], format); !result) { return result; }
    }
    if (desc.allocateCloudNeuralEnvLut && (!impl_->cloudNeuralEnvLut || !impl_->cloudNeuralEnvLut->texture)) {
        impl_->cloudNeuralEnvLut = std::make_shared<Impl::Image>();
        if (auto result = impl_->createImage(*impl_->cloudNeuralEnvLut, kCloudNeuralEnvLutWidth, 1, 1, Format::RGBA32Sfloat); !result) {
            return result;
        }
    }
    if (desc.allocateAerialBuffer) {
        if (auto result = ensureAerialBuffer(log); !result) { return result; }
    }
    if (desc.allocateParameterBuffer) {
        auto result = device.createBuffer(BufferDesc{.size = sizeof(GPUAtmosphereParameters), .structureStride = 16,
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource, .memoryLocation = MemoryLocation::HostUpload,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute})
            .transform([&](auto value) { impl_->parameterBuffer = std::move(value); });
        if (!result) { return result; }
    }
    return {};
}

Result<> AtmosphereResourcesGPU::initialize(Device& device, std::string& log, const SharedMediumHandle& sharedMedium,
    std::shared_ptr<const AtmospherePrecomputeKernels> preparedKernels, bool allocateCloudNeuralEnvLut)
{
    if (!sharedMedium.valid() || sharedMedium.device != &device) {
        log = "Shared atmosphere medium handle is invalid or belongs to another device";
        return makeError(Error::InvalidArgument);
    }
    return initialize(device, InitDesc{
        .sharedMedium = sharedMedium,
        .preparedKernels = std::move(preparedKernels),
        .allocateCloudNeuralEnvLut = allocateCloudNeuralEnvLut,
    }, log);
}

Result<> AtmosphereResourcesGPU::initialize(Device& device, std::string& log, const AtmosphereResourcesGPU* sharedMedium,
    const GPUAtmosphereParameters* expectedMediumParameters, std::shared_ptr<const AtmospherePrecomputeKernels> preparedKernels,
    bool allocateCloudNeuralEnvLut)
{
    return initialize(device, InitDesc{
        .sharedMediumPublication = sharedMedium,
        .expectedMediumParameters = expectedMediumParameters,
        .preparedKernels = std::move(preparedKernels),
        .allocateCloudNeuralEnvLut = allocateCloudNeuralEnvLut,
    }, log);
}

Result<> AtmosphereResourcesGPU::ensureAerialBuffer(std::string& log)
{
    if (impl_->device == nullptr) {
        log = "AtmosphereResourcesGPU must be initialized before allocating aerial buffer";
        return makeError(Error::InvalidArgument);
    }
    if (impl_->aerial == nullptr) {
        auto result = impl_->device->createBuffer(BufferDesc{
            .size = uint64_t(kAerialSize) * kAerialSize * kAerialSize * 2 * 16,
            .structureStride = 16,
            .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
        }).transform([&](auto value) { impl_->aerial = std::move(value); });
        if (!result) { return result; }
    }
    if (impl_->aerialVolume == nullptr) {
        auto volResult = impl_->device->createTexture(TextureDesc{
            .type = TextureType::Texture3D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage | TextureUsageBits::TransferSource,
            .format = Format::RGBA16Sfloat,
            .width = kAerialSize,
            .height = kAerialSize,
            .depth = kAerialSize * 2u,
            .mipCount = 1u,
            .layerCount = 1u,
            .memoryLocation = MemoryLocation::Device,
            .queueAccess = QueueAccessBits::Graphics | QueueAccessBits::Compute | QueueAccessBits::Copy,
        }).transform([&](auto value) { impl_->aerialVolume = std::move(value); });
        if (!volResult) { return volResult; }
        auto viewResult = impl_->device->createTextureView(*impl_->aerialVolume, TextureViewDesc{
            .format = Format::RGBA16Sfloat,
            .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
        }).transform([&](auto value) { impl_->aerialVolumeView = std::move(value); });
        if (!viewResult) { return viewResult; }
    }
    return {};
}

void AtmosphereResourcesGPU::setSharedMedium(const SharedMediumHandle& sharedMedium)
{
    if (!sharedMedium.valid() || sharedMedium.device != impl_->device) { return; }
    impl_->transmittance = std::static_pointer_cast<Impl::Image>(sharedMedium.transmittanceOwner);
    impl_->multiScattering = std::static_pointer_cast<Impl::Image>(sharedMedium.multiScatteringOwner);
    impl_->mediumParameters = sharedMedium.parameters;
    impl_->sharedMedium = true;
}

void AtmosphereResourcesGPU::setSharedCloudLighting(const SharedCloudLightingHandle& sharedCloudLighting)
{
    if (sharedCloudLighting.valid() && sharedCloudLighting.device == impl_->device) {
        impl_->cloudLighting = std::static_pointer_cast<Impl::Image>(sharedCloudLighting.cloudLightingOwner);
        impl_->cloudNeuralEnvLut = std::static_pointer_cast<Impl::Image>(sharedCloudLighting.cloudNeuralEnvLutOwner);
        impl_->sharedCloudLighting = true;
    } else {
        impl_->cloudLighting.reset();
        impl_->cloudNeuralEnvLut.reset();
        impl_->sharedCloudLighting = false;
    }
}

void AtmosphereResourcesGPU::setSharedCloudShadow(const SharedCloudShadowHandle& sharedCloudShadow)
{
    if (!sharedCloudShadow.valid() || sharedCloudShadow.device != impl_->device) { return; }
    impl_->cloudShadow = std::static_pointer_cast<Impl::Image>(sharedCloudShadow.owner);
    impl_->sharedCloudShadow = true;
}

void AtmosphereResourcesGPU::resetForReuse()
{
    impl_->recorded = false;
}

AtmosphereResourcesGPU::SharedMediumHandle AtmosphereResourcesGPU::sharedMediumHandle(
    const GPUAtmosphereParameters* overrideParameters) const
{
    if (!impl_ || !impl_->device || !impl_->transmittance || !impl_->transmittance->texture ||
        !impl_->transmittance->view || !impl_->multiScattering || !impl_->multiScattering->texture ||
        !impl_->multiScattering->view) {
        return {};
    }
    return SharedMediumHandle{
        .transmittanceOwner = impl_->transmittance,
        .multiScatteringOwner = impl_->multiScattering,
        .transmittanceTexture = impl_->transmittance->texture.get(),
        .transmittanceView = impl_->transmittance->view.get(),
        .multiScatteringTexture = impl_->multiScattering->texture.get(),
        .multiScatteringView = impl_->multiScattering->view.get(),
        .device = impl_->device,
        .parameters = overrideParameters != nullptr ? *overrideParameters
            : (impl_->recorded ? impl_->parameters : impl_->mediumParameters),
    };
}

AtmosphereResourcesGPU::SharedCloudLightingHandle AtmosphereResourcesGPU::sharedCloudLightingHandle() const
{
    if (!impl_ || !impl_->device || !impl_->cloudLighting || !impl_->cloudLighting->texture ||
        !impl_->cloudLighting->view || !impl_->cloudLighting->sampledLease.valid()) {
        return {};
    }
    const bool hasNeural = impl_->cloudNeuralEnvLut && impl_->cloudNeuralEnvLut->texture && impl_->cloudNeuralEnvLut->view;
    return SharedCloudLightingHandle{
        .cloudLightingOwner = impl_->cloudLighting,
        .cloudNeuralEnvLutOwner = hasNeural ? impl_->cloudNeuralEnvLut : nullptr,
        .cloudLightingTexture = impl_->cloudLighting->texture.get(),
        .cloudLightingView = impl_->cloudLighting->view.get(),
        .cloudLightingShaderIndex = impl_->cloudLighting->sampledLease.shaderIndex(),
        .cloudNeuralEnvLutTexture = hasNeural ? impl_->cloudNeuralEnvLut->texture.get() : nullptr,
        .cloudNeuralEnvLutView = hasNeural ? impl_->cloudNeuralEnvLut->view.get() : nullptr,
        .device = impl_->device,
        .hasNeuralEnvLut = hasNeural,
    };
}

AtmosphereResourcesGPU::SharedCloudShadowHandle AtmosphereResourcesGPU::sharedCloudShadowHandle() const
{
    if (!impl_ || !impl_->device || !impl_->cloudShadow || !impl_->cloudShadow->texture ||
        !impl_->cloudShadow->view || !impl_->cloudShadow->sampledLease.valid()) {
        return {};
    }
    return SharedCloudShadowHandle{
        .owner = impl_->cloudShadow,
        .texture = impl_->cloudShadow->texture.get(),
        .view = impl_->cloudShadow->view.get(),
        .shaderIndex = impl_->cloudShadow->sampledLease.shaderIndex(),
        .device = impl_->device,
    };
}

Result<std::shared_ptr<const AtmospherePrecomputeKernels>> AtmosphereResourcesGPU::prepareKernels(
    Device& device, std::string& log)
{
    auto prepared = std::make_shared<AtmospherePrecomputeKernels>();
    prepared->device_ = &device;
    constexpr std::array<const char*, 7> modules{"Transmittance", "MultiScattering", "SkyView", "EnvironmentCapture", "AerialPerspective", "CloudShadow", "CloudLightingLut"};
    constexpr std::array<const char*, 7> entries{"transmittanceMain", "multiScatteringMain", "skyViewMain", "environmentCaptureMain", "aerialPerspectiveMain", "cloudShadowMain", "cloudLightingLutMain"};
    for (size_t index = 0; index < modules.size(); ++index) {
        const std::string module = std::string("Features/Environment/") + modules[index];
        auto result = ShaderRegistry::instance().getComputeKernel(device,
            SlangShaderDesc{.moduleName = module.c_str(), .entryPointName = entries[index], .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            ComputeKernelDesc{.parameters = parameterAbi<AtmospherePrecomputeParams>(kAtmospherePrecomputeABI, ParameterTransport::InlinePush),
                .debugName = modules[index]}, prepared->kernels_[index], log);
        if (!result) { return makeError(result.error()); }
    }
    return std::shared_ptr<const AtmospherePrecomputeKernels>(std::move(prepared));
}

Result<> AtmosphereResourcesGPU::record(CommandBuffer& commands, const environment::EnvironmentSnapshot& environment,
    const std::array<double, 3>& observerWorldMetres, std::string& log, const RecordOptions& options)
{
    if (impl_->device == nullptr || (impl_->recorded && !options.allowRerecord) ||
        !environment::validAtmosphereState(environment.atmosphere) ||
        !environment::validCelestialLight(environment.celestial[0]) || !environment::validCelestialLight(environment.celestial[1]) ||
        !environment::validWeatherState(environment.weather) || !std::isfinite(environment.elapsedSeconds) ||
        !environment::cloudRegionFitsAtmosphere(environment.source, environment.atmosphere, environment.weather) ||
        !std::all_of(observerWorldMetres.begin(), observerWorldMetres.end(), [](double value) { return std::isfinite(value); })) {
        log = "Invalid or already recorded immutable atmosphere publication";
        return makeError(Error::InvalidArgument);
    }
    const bool useExternalParams = options.externalParametersBuffer != nullptr;
    Buffer* activeParamBuffer = useExternalParams ? options.externalParametersBuffer : impl_->parameterBuffer.get();
    if (activeParamBuffer == nullptr) {
        log = "AtmosphereResourcesGPU requires an internal or external parameters buffer";
        return makeError(Error::InvalidArgument);
    }

    if (options.prebuiltPatchedParameters != nullptr) {
        impl_->parameters = *options.prebuiltPatchedParameters;
    } else {
        impl_->parameters = buildGPUAtmosphereParameters(environment, observerWorldMetres);
    }
    if (impl_->sharedMedium) {
        const auto& p = impl_->parameters;
        const auto& cached = impl_->mediumParameters;
        if (p.observerPlanetBottom[3] != cached.observerPlanetBottom[3] || p.observerWorldTop[3] != cached.observerWorldTop[3] ||
            p.rayleighScaleHeight != cached.rayleighScaleHeight || p.mieScatteringScaleHeight != cached.mieScatteringScaleHeight ||
            p.mieExtinctionAnisotropy != cached.mieExtinctionAnisotropy || p.ozoneCenter != cached.ozoneCenter ||
            p.groundOzoneWidth != cached.groundOzoneWidth) {
            log = "Shared atmosphere medium parameters do not match this publication";
            return makeError(Error::InvalidArgument);
        }
    }
    auto registry = ResourceRegistry::forDevice(*impl_->device);
    if (!registry) { return makeError(registry.error()); }
    const bool activeClouds = environment.weather.cloudEnabled && impl_->parameters.cloudLayer[2] > 0.0f &&
        impl_->parameters.cloudLayer[3] > 0.0f && impl_->parameters.cloudOptics[0] > 0.0f;
    const bool neuralClouds = activeClouds && atmosphereCloudNeuralEnabled(impl_->parameters);
    std::shared_ptr<const CloudNeuralResources> neuralResources;
    const CloudNeuralBackendResources* neuralBackend = nullptr;
    const ResourceLease* neuralBindingsLease = nullptr;
    ComputeKernel neuralEnvLutKernel;
    ComputeKernel neuralSkyViewKernel;
    if (activeClouds) {
        if (!useExternalParams || options.prebuiltPatchedParameters == nullptr) {
            if (!impl_->cloudLighting || !impl_->cloudLighting->texture) {
                impl_->cloudLighting = std::make_shared<Impl::Image>();
                if (auto result = impl_->createImage(*impl_->cloudLighting, 3, 1, 1, Format::RGBA32Sfloat); !result) { return result; }
            }
            if (!impl_->cloudLighting->sampledLease.valid()) {
                auto sampled = (*registry)->sampledImage(*impl_->cloudLighting->view);
                if (!sampled) { return makeError(sampled.error()); }
                impl_->cloudLighting->sampledLease = std::move(*sampled);
            }
            if (!impl_->cloudShadow->sampledLease.valid()) {
                auto shadow = (*registry)->sampledImage(*impl_->cloudShadow->view);
                if (!shadow) { return makeError(shadow.error()); }
                impl_->cloudShadow->sampledLease = std::move(*shadow);
            }
            if (auto result = patchCloudParameterResources(*impl_->device, environment, impl_->parameters,
                    impl_->cloudLighting->sampledLease.shaderIndex(),
                    impl_->cloudShadow->sampledLease.shaderIndex(), log); !result) {
                return result;
            }
        }
        if (neuralClouds) {
            if (!impl_->cloudNeuralEnvLut || !impl_->cloudNeuralEnvLut->texture) {
                impl_->cloudNeuralEnvLut = std::make_shared<Impl::Image>();
                if (auto result = impl_->createImage(*impl_->cloudNeuralEnvLut, kCloudNeuralEnvLutWidth, 1, 1, Format::RGBA32Sfloat); !result) {
                    return result;
                }
            }
            const auto profile = static_cast<CloudNeuralProfile>(std::min(atmosphereCloudNeuralProfile(impl_->parameters), 2u));
            auto neural = cloudNeuralResources(*impl_->device, **registry, profile, log);
            if (!neural) { return makeError(neural.error()); }
            neuralResources = std::move(*neural);
            const bool useCoopVec = impl_->device->capabilities().cooperativeVector &&
                neuralResources->coopVec.valid() && neuralResources->coopVecBindingsBuffer != nullptr &&
                neuralResources->coopVecBindingsLease.valid();
            neuralBackend = useCoopVec ? &neuralResources->coopVec : &neuralResources->portable;
            neuralBindingsLease = useCoopVec ? &neuralResources->coopVecBindingsLease : &neuralResources->portableBindingsLease;
            if (!neuralBackend->valid() || !neuralBindingsLease->valid()) {
                log = "Cloud neural backend resources are unavailable for SkyView";
                return makeError(Error::Failure);
            }
            if (!options.skipCloudLighting) {
                auto envKernelResult = impl_->kernels->getCloudNeuralEnvLutKernel(*impl_->device, log);
                if (!envKernelResult) { return makeError(envKernelResult.error()); }
                neuralEnvLutKernel = std::move(*envKernelResult);
            }
            auto skyKernelResult = impl_->kernels->getNeuralSkyViewKernel(*impl_->device,
                neuralResources->spec.hiddenDim, neuralResources->spec.hiddenLayerCount, useCoopVec, log);
            if (!skyKernelResult) { return makeError(skyKernelResult.error()); }
            neuralSkyViewKernel = std::move(*skyKernelResult);
        }
    }
    if (!useExternalParams) {
        void* mapped = activeParamBuffer->map();
        if (mapped == nullptr) { return makeError(Error::Failure); }
        std::memcpy(mapped, &impl_->parameters, sizeof(impl_->parameters));
        activeParamBuffer->flush({0, sizeof(impl_->parameters)});
        activeParamBuffer->unmap();
    }
    if (options.needHostWriteBarrier) {
        commands.hostWriteBarrier();
    }
    ParameterWriter writer(*impl_->device, **registry, RenderFrameContext::from(commands));
    AtmospherePrecomputeParams params{};
    params.parameters = writer.bufferSpan(activeParamBuffer, 16, 16);
    auto dispatch = [&](uint32_t kernel, uint32_t width, uint32_t height, uint32_t depth = 1) -> Result<> {
        auto encoded = writer.encode(params, kAtmospherePrecomputeABI, ParameterTransport::InlinePush);
        if (!encoded) { return makeError(encoded.error()); }
        return impl_->kernels->kernels_[kernel].dispatch(commands, *encoded, (width + 7) / 8, (height + 7) / 8, depth);
    };
    auto imageDispatch = [&](uint32_t kernel, Impl::Image& image, uint32_t width, uint32_t height, uint32_t mip = 0) -> Result<> {
        if (auto result = Impl::imageBarrier(commands, image, mip, TextureLayout::Undefined, TextureLayout::General); !result) { return result; }
        params.output = writer.storageImage(image.mips[mip].get());
        params.dimensions = {width, height, 1, mip == 0 ? 0u : 1u};
        if (auto result = dispatch(kernel, width, height); !result) { return result; }
        return Impl::imageBarrier(commands, image, mip, TextureLayout::General, TextureLayout::ShaderRead);
    };
    const bool skipMedium = impl_->sharedMedium || options.skipMedium;
    if (!skipMedium) {
        if (auto result = imageDispatch(0, *impl_->transmittance, kTransmittanceWidth, kTransmittanceHeight); !result) { return result; }
    }
    params.transmittance = writer.sampledImage(impl_->transmittance->view.get());
    if (!skipMedium) {
        if (auto result = imageDispatch(1, *impl_->multiScattering, kMultiScatteringSize, kMultiScatteringSize); !result) { return result; }
    }
    params.multiScattering = writer.sampledImage(impl_->multiScattering->view.get());
    if (!options.skipCloudLighting) {
        if (impl_->cloudLighting && impl_->cloudLighting->texture) {
            if (auto result = imageDispatch(6, *impl_->cloudLighting, 3, 1); !result) { return result; }
        }
        if (neuralClouds && impl_->cloudNeuralEnvLut && impl_->cloudNeuralEnvLut->texture) {
            if (auto result = Impl::imageBarrier(commands, *impl_->cloudNeuralEnvLut, 0, TextureLayout::Undefined, TextureLayout::General); !result) {
                return result;
            }
            CloudNeuralEnvironmentLutParams envParams{};
            envParams.atmosphereParameters = writer.buffer(activeParamBuffer);
            envParams.transmittanceLut = writer.sampledImageHandle(impl_->transmittance->view.get());
            envParams.multiScatteringLut = writer.sampledImageHandle(impl_->multiScattering->view.get());
            envParams.outputLut = writer.storageImageHandle(impl_->cloudNeuralEnvLut->mips[0].get());
            auto envEncoded = writer.encode(envParams, kCloudNeuralEnvironmentLutABI);
            if (!envEncoded) { return makeError(envEncoded.error()); }
            if (auto result = neuralEnvLutKernel.dispatch(commands, *envEncoded, 1u, 1u, 1u); !result) { return result; }
            if (auto result = Impl::imageBarrier(commands, *impl_->cloudNeuralEnvLut, 0, TextureLayout::General, TextureLayout::ShaderRead); !result) {
                return result;
            }
        }
    }
    if (!options.skipCloudShadow) {
        if (auto result = imageDispatch(5, *impl_->cloudShadow, 2 * kCloudShadowSize, kCloudShadowSize); !result) { return result; }
    }
    if (neuralClouds && neuralSkyViewKernel.valid()) {
        if (auto result = Impl::imageBarrier(commands, impl_->skyView, 0, TextureLayout::Undefined, TextureLayout::General); !result) {
            return result;
        }
        writer.retain(std::const_pointer_cast<CloudNeuralResources>(neuralResources));
        if (auto result = writer.use(neuralBackend->lease); !result) { return result; }
        if (auto result = writer.use(*neuralBindingsLease); !result) { return result; }
        params.output = writer.storageImage(impl_->skyView.mips[0].get());
        params.dimensions = {kSkyViewWidth, kSkyViewHeight, 1, 0u};
        params.cloudNeuralEnvLut = writer.sampledImage(impl_->cloudNeuralEnvLut->view.get());
        params.cloudNeuralBindings = neuralBindingsLease->shaderIndex();
        auto encoded = writer.encode(params, kAtmospherePrecomputeABI, ParameterTransport::InlinePush);
        if (!encoded) { return makeError(encoded.error()); }
        if (auto result = neuralSkyViewKernel.dispatch(commands, *encoded, (kSkyViewWidth + 7) / 8, (kSkyViewHeight + 7) / 8, 1); !result) {
            return result;
        }
        if (auto result = Impl::imageBarrier(commands, impl_->skyView, 0, TextureLayout::General, TextureLayout::ShaderRead); !result) {
            return result;
        }
        params.cloudNeuralEnvLut = {};
        params.cloudNeuralBindings = 0u;
    } else {
        if (auto result = imageDispatch(2, impl_->skyView, kSkyViewWidth, kSkyViewHeight); !result) { return result; }
    }
    params.skyView = writer.sampledImage(impl_->skyView.view.get());
    if (auto result = imageDispatch(3, impl_->radiance, kRadianceWidth, kRadianceHeight); !result) { return result; }
    for (uint32_t mip = 1; mip < kRadianceMipCount; ++mip) {
        params.sourceMip = writer.sampledImage(impl_->radiance.mips[mip - 1].get());
        if (auto result = imageDispatch(3, impl_->radiance, std::max(kRadianceWidth >> mip, 1u),
            std::max(kRadianceHeight >> mip, 1u), mip); !result) { return result; }
    }
    if (!options.skipAerial && impl_->aerial != nullptr) {
        if (impl_->aerialVolume != nullptr && impl_->aerialVolumeView != nullptr) {
            TextureBarrierDesc volPreBarrier{
                .texture = impl_->aerialVolume.get(),
                .oldLayout = TextureLayout::Undefined,
                .newLayout = TextureLayout::General,
                .before = {PipelineStageBits::AllCommands, AccessBits::MemoryRead | AccessBits::MemoryWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            };
            if (auto result = commands.synchronize(BarrierDesc{.textures = {&volPreBarrier, 1}}); !result) { return result; }
            params.aerialVolume = writer.storageImage(impl_->aerialVolumeView.get());
        }
        params.aerial = writer.bufferSpan(impl_->aerial.get(), 16, 16);
        params.dimensions = {kAerialSize, kAerialSize, kAerialSize, 0};
        if (auto result = dispatch(4, kAerialSize, kAerialSize, kAerialSize); !result) { return result; }
        BufferBarrierDesc barrier{.buffer = impl_->aerial.get(),
            .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
            .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead},
            .range = {.offset = 0, .size = impl_->aerial->desc().size}};
        if (impl_->aerialVolume != nullptr) {
            TextureBarrierDesc volPostBarrier{
                .texture = impl_->aerialVolume.get(),
                .oldLayout = TextureLayout::General,
                .newLayout = TextureLayout::ShaderRead,
                .before = {PipelineStageBits::AllCommands, AccessBits::MemoryWrite},
                .after = {PipelineStageBits::AllCommands, AccessBits::MemoryRead},
                .range = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1},
            };
            if (auto result = commands.synchronize(BarrierDesc{.textures = {&volPostBarrier, 1}, .buffers = {&barrier, 1}}); !result) { return result; }
        } else {
            if (auto result = commands.synchronize(BarrierDesc{.buffers = {&barrier, 1}}); !result) { return result; }
        }
    }
    impl_->recorded = true;
    return {};
}

void AtmosphereResourcesGPU::appendDebugBindings(std::vector<DebugResourceBinding>& bindings, const std::string& prefix) const
{
    if (!impl_->recorded) { return; }
    const auto add = [&](const char* name, Texture* texture) {
        if (texture != nullptr) {
            bindings.push_back({.id = prefix + name, .texture = texture, .state = ResourceState::ShaderRead});
        }
    };
    add("radiance", impl_->radiance.texture.get());
    add("transmittance", impl_->transmittance ? impl_->transmittance->texture.get() : nullptr);
    add("multiScattering", impl_->multiScattering ? impl_->multiScattering->texture.get() : nullptr);
    add("skyView", impl_->skyView.texture.get());
    add("cloudShadow", impl_->cloudShadow ? impl_->cloudShadow->texture.get() : nullptr);
    if (impl_->cloudLighting && impl_->cloudLighting->texture) { add("cloudLighting", impl_->cloudLighting->texture.get()); }
    if (impl_->cloudNeuralEnvLut && impl_->cloudNeuralEnvLut->texture) { add("cloudNeuralEnvLut", impl_->cloudNeuralEnvLut->texture.get()); }
    if (impl_->aerial) {
        bindings.push_back({.id = prefix + "aerialPerspective", .buffer = impl_->aerial.get(), .state = ResourceState::ShaderRead, .layout = "float4"});
    }
    if (impl_->parameterBuffer) {
        bindings.push_back({.id = prefix + "parameters", .buffer = impl_->parameterBuffer.get(), .state = ResourceState::ShaderRead, .layout = "raw"});
    }
}

Texture* AtmosphereResourcesGPU::radianceTexture() const { return impl_->radiance.texture.get(); }
Texture* AtmosphereResourcesGPU::transmittanceTexture() const { return impl_->transmittance ? impl_->transmittance->texture.get() : nullptr; }
Texture* AtmosphereResourcesGPU::multiScatteringTexture() const { return impl_->multiScattering ? impl_->multiScattering->texture.get() : nullptr; }
Texture* AtmosphereResourcesGPU::skyViewTexture() const { return impl_->skyView.texture.get(); }
Texture* AtmosphereResourcesGPU::cloudShadowTexture() const { return impl_->cloudShadow ? impl_->cloudShadow->texture.get() : nullptr; }
Texture* AtmosphereResourcesGPU::cloudLightingTexture() const { return impl_->cloudLighting ? impl_->cloudLighting->texture.get() : nullptr; }
Texture* AtmosphereResourcesGPU::cloudNeuralEnvLutTexture() const { return impl_->cloudNeuralEnvLut ? impl_->cloudNeuralEnvLut->texture.get() : nullptr; }
Texture* AtmosphereResourcesGPU::aerialVolumeTexture() const { return impl_->aerialVolume.get(); }
TextureView* AtmosphereResourcesGPU::radianceView() const { return impl_->radiance.view.get(); }
TextureView* AtmosphereResourcesGPU::transmittanceView() const { return impl_->transmittance ? impl_->transmittance->view.get() : nullptr; }
TextureView* AtmosphereResourcesGPU::multiScatteringView() const { return impl_->multiScattering ? impl_->multiScattering->view.get() : nullptr; }
TextureView* AtmosphereResourcesGPU::skyView() const { return impl_->skyView.view.get(); }
TextureView* AtmosphereResourcesGPU::cloudShadowView() const { return impl_->cloudShadow ? impl_->cloudShadow->view.get() : nullptr; }
TextureView* AtmosphereResourcesGPU::cloudLightingView() const { return impl_->cloudLighting ? impl_->cloudLighting->view.get() : nullptr; }
TextureView* AtmosphereResourcesGPU::cloudNeuralEnvLutView() const { return impl_->cloudNeuralEnvLut ? impl_->cloudNeuralEnvLut->view.get() : nullptr; }
TextureView* AtmosphereResourcesGPU::aerialVolumeView() const { return impl_->aerialVolumeView.get(); }
Buffer* AtmosphereResourcesGPU::aerialBuffer() const { return impl_->aerial.get(); }
Buffer* AtmosphereResourcesGPU::parametersBuffer() const { return impl_->parameterBuffer.get(); }
const GPUAtmosphereParameters& AtmosphereResourcesGPU::parameters() const { return impl_->parameters; }
bool AtmosphereResourcesGPU::sharesMedium() const { return impl_->sharedMedium; }
bool AtmosphereResourcesGPU::hasAerialBuffer() const { return impl_->aerial != nullptr; }
bool AtmosphereResourcesGPU::recorded() const { return impl_->recorded; }

} // namespace metallic::render
