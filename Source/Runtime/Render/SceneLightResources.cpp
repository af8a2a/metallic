#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/SceneLightResources.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Render/Environment/AtmosphereResources.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Render/ImportanceSampling.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <numbers>
#include <unordered_map>

namespace metallic::render {

struct SceneLightResources::SamplingState {
    ImportancePdfCompute compute;
    ImportancePdfTexture pdf;
    ReGIRLightSelector grid;
    bool cancelled = false;
};

Result<> SceneLightResources::buildSampling(Device& device, CommandBuffer& commands, RenderSubsystemHost& host,
    const ReGIRBuildParameters& parameters,
    uint32_t gridSize, uint32_t lightsPerCell, bool buildGrid, std::string& log)
{
    if (buffer_ == nullptr || parameters.lightCount != lightCount()) {
        return makeError(Error::InvalidArgument);
    }
    const auto size = computeImportancePdfTextureSize(std::max(lightCount(), 1u));
    if (sampling_ == nullptr || sampling_->cancelled || sampling_->pdf.textureWidth() != size.width ||
        sampling_->pdf.textureHeight() != size.height || sampling_->grid.layout().gridSize != gridSize ||
        sampling_->grid.layout().lightsPerCell != lightsPerCell) {
        auto next = std::make_shared<SamplingState>();
        Result<> result = next->compute.initialize(device, log);
        if (!result) { return result; }
        result = next->grid.initialize(device, log);
        if (!result) { return result; }
        result = next->pdf.initialize(device, size.width, size.height, "Physical light importance PDF", log);
        if (!result) { return result; }
        result = next->grid.ensureGrid(device, gridSize, lightsPerCell, log);
        if (!result) { return result; }
        host.retire(sampling_);
        sampling_ = std::move(next);
    }
    if (auto* frame = metallic::render::RenderFrameContext::from(commands)) { frame->retain(sampling_); }
    // PDF layout state is advanced while recording. If any later pass cancels
    // this recording, recreate it instead of assuming those GPU transitions ran.
    Result<> transaction = host.deferSubmission(commands, []() {},
        [state = sampling_]() { state->cancelled = true; }).transform([](auto) {});
    if (!transaction) { return transaction; }
    Result<> result = sampling_->compute.buildLocalLights(commands, sampling_->pdf, *buffer_, lightCount());
    if (!result || !buildGrid) { return result; }
    return sampling_->grid.build(commands, *sampling_->pdf.view(), *buffer_, parameters);
}

Buffer* SceneLightResources::reGIRBuffer() const
{
    return sampling_ != nullptr ? sampling_->grid.buffer() : nullptr;
}

TextureView* SceneLightResources::lightPdfView() const
{
    return sampling_ != nullptr ? sampling_->pdf.view() : nullptr;
}

scene::LightingSettings resolveSceneLighting(const scene::Scene* actualScene, const RenderWorld* world)
{
    if (world != nullptr && (actualScene == nullptr || actualScene == world->scene())) {
        return world->lighting();
    }
    scene::LightingSettings settings = actualScene != nullptr
        ? actualScene->authoredLighting() : scene::LightingSettings{};
    if (world != nullptr) {
        settings.exposureEV100 = world->lighting().exposureEV100;
        settings.autoExposure = world->lighting().autoExposure;
        for (const auto& light : world->lighting().lights) {
            if (!light.imported) { settings.lights.push_back(light); }
        }
        const auto& worldRectLights = world->lighting().rectLights;
        settings.rectLights.insert(settings.rectLights.end(), worldRectLights.begin(), worldRectLights.end());
    }
    return settings;
}

environment::EnvironmentSnapshot resolveWorldEnvironment(const scene::Scene* actualScene, const RenderWorld* world)
{
    if (world != nullptr && (actualScene == nullptr || actualScene == world->scene() ||
        (world->scene() == nullptr && world->hasWorldEnvironmentOverride()))) {
        return world->environmentSnapshot();
    }
    return actualScene != nullptr ? actualScene->environmentSnapshot() : environment::EnvironmentSnapshot{};
}

GPUCelestialLightRecords buildCelestialLightRecords(const environment::EnvironmentSnapshot& snapshot)
{
    GPUCelestialLightRecords records{};
    for (size_t index = 0; index < records.size(); ++index) {
        const auto& source = snapshot.celestial[index];
        const bool physical = snapshot.source == environment::EnvironmentSource::PhysicalAtmosphere;
        if (!source.enabled || !environment::validCelestialLight(source) || (!physical && source.illuminance <= 0.0f)) { continue; }
        const auto converted = color::fromLinearRec709({source.color.x, source.color.y, source.color.z});
        const double magnitude = std::sqrt(double(source.direction.x) * source.direction.x +
            double(source.direction.y) * source.direction.y + double(source.direction.z) * source.direction.z);
        GPUCelestialLight light;
        const auto topOfAtmosphere = physical ? atmosphereSpectrumToWorkingColor(
            {source.topOfAtmosphereIrradiance.x, source.topOfAtmosphereIrradiance.y, source.topOfAtmosphereIrradiance.z})
            : std::array<float, 3>{};
        for (size_t channel = 0; channel < 3; ++channel) {
            // Physical direct estimators apply position-dependent spectral
            // transmittance in shaders. The unattenuated value here supplies
            // selection/importance and keeps the fixed celestial wire ABI.
            light.irradiance[channel] = physical ? std::max(topOfAtmosphere[channel], 0.0f)
                : converted[channel] * source.illuminance;
        }
        if (!std::isfinite(light.irradiance[0]) || !std::isfinite(light.irradiance[1]) ||
            !std::isfinite(light.irradiance[2]) ||
            (light.irradiance[0] <= 0.0f && light.irradiance[1] <= 0.0f && light.irradiance[2] <= 0.0f)) { continue; }
        light.direction[0] = static_cast<float>(source.direction.x / magnitude);
        light.direction[1] = static_cast<float>(source.direction.y / magnitude);
        light.direction[2] = static_cast<float>(source.direction.z / magnitude);
        light.angularRadius = source.angularRadius;
        light.flags = kGPUCelestialLightEnabled | kGPUCelestialLightCastsShadow;
        // Integral of a uniform disk against the perpendicular receiver cosine.
        // A zero-radius source remains a delta light and has no finite disk radiance.
        if (source.angularRadius > 0.0f) {
            const double sine = std::sin(double(source.angularRadius));
            const double projectedSolidAngle = 3.14159265358979323846 * sine * sine;
            for (size_t channel = 0; channel < 3; ++channel) {
                light.diskRadiance[channel] = static_cast<float>(std::min(
                    double(light.irradiance[channel]) / projectedSolidAngle,
                    double(std::numeric_limits<float>::max())));
            }
        }
        light.shadowImportance = color::luminance({light.irradiance[0], light.irradiance[1], light.irradiance[2]});
        if (!std::isfinite(light.shadowImportance)) { light.shadowImportance = std::numeric_limits<float>::max(); }
        records[index] = light;
    }
    return records;
}

CelestialShadowPlan buildCelestialShadowPlan(const environment::EnvironmentSnapshot& snapshot,
    const std::array<double, 3>& observerWorldMetres)
{
    CelestialShadowPlan plan;
    std::array<double, 3> up{};
    double radiusSquared = 0.0;
    for (size_t axis = 0; axis < 3; ++axis) {
        up[axis] = observerWorldMetres[axis] - snapshot.atmosphere.planetCenter[axis];
        radiusSquared += up[axis] * up[axis];
    }
    if (!std::isfinite(radiusSquared) || radiusSquared < 1e-12) { return plan; }
    const double radius = std::sqrt(radiusSquared);
    for (auto& axis : up) { axis /= radius; }
    float dominantImportance = 0.0f;
    for (uint32_t slot = 0; slot < environment::kCelestialLightCount; ++slot) {
        const auto& light = snapshot.celestial[slot];
        if (!light.enabled || !environment::validCelestialLight(light)) { continue; }
        const double directionLength = std::sqrt(double(light.direction.x) * light.direction.x +
            double(light.direction.y) * light.direction.y + double(light.direction.z) * light.direction.z);
        const double elevation = -(up[0] * light.direction.x + up[1] * light.direction.y +
            up[2] * light.direction.z) / directionLength;
        const auto& s = light.topOfAtmosphereIrradiance;
        const double illuminance = snapshot.source == environment::EnvironmentSource::PhysicalAtmosphere
            ? 683.0 * (18.3286150698 * s.x + 76.9932864076 * s.y + 11.6242660516 * s.z)
            : light.illuminance;
        plan.importance[slot] = static_cast<float>(illuminance * std::max(elevation, 0.0));
        if (plan.importance[slot] > dominantImportance) {
            dominantImportance = plan.importance[slot];
            plan.dominantIndex = slot;
        }
    }
    if (dominantImportance <= 0.0f) { return plan; }
    for (uint32_t slot = 0; slot < environment::kCelestialLightCount; ++slot) {
        if (plan.importance[slot] >= dominantImportance * 0.0001f) {
            plan.activeMask |= 1u << slot;
            plan.sampleCounts[slot] = slot == plan.dominantIndex ? 48u : 12u;
        }
    }
    return plan;
}

std::vector<SceneLightRecord> buildSceneLightRecords(
    std::span<const scene::RenderLight> renderLights,
    std::span<const scene::PunctualLight> virtualLights)
{
    std::vector<SceneLightRecord> records;
    records.reserve(renderLights.size() + virtualLights.size());
    // Native imported lights keep their source slots for stable GPUScene IDs,
    // but resolve placement against the current scene snapshot at collection
    // time. A RenderWorld copy of the authored light can outlive a scene update.
    std::unordered_multimap<scene::SceneEntity, const scene::RenderLight*> importedSources;
    importedSources.reserve(renderLights.size());
    auto populate = [](SceneLightRecord& record, const scene::LightProperties& properties,
                        const float3& position, const float3& direction, const scene::PunctualLight* authored = nullptr,
                        const float4x4* sourceWorld = nullptr) {
        if (!scene::validLightProperties(properties)) { return; }
        const auto profile = authored ? authored->iesProfile : nullptr;
        const double intensity = profile && authored->useIESIntensity ? profile->peakCandela :
            scene::lightIntensitySI(properties.type, properties.intensityUnit,
                properties.intensity, properties.innerConeAngle, properties.outerConeAngle);
        if (intensity <= 0.0 || static_cast<float>(intensity) == 0.0f ||
            (properties.color.x == 0.0f && properties.color.y == 0.0f && properties.color.z == 0.0f) ||
            !std::isfinite(position.x) || !std::isfinite(position.y) || !std::isfinite(position.z) ||
            std::abs(properties.range) > std::numeric_limits<float>::max()) {
            return;
        }
        const float range = static_cast<float>(properties.range);
        // Do not turn a positive finite influence radius into an unbounded light
        // through float underflow (range zero means infinite influence).
        if (properties.range > 0.0 && range == 0.0f) { return; }
        GPUPunctualLight light;
        light.positionRange[0] = position.x;
        light.positionRange[1] = position.y;
        light.positionRange[2] = position.z;
        light.positionRange[3] = range;
        const double magnitude = std::sqrt(double(direction.x) * direction.x +
            double(direction.y) * direction.y + double(direction.z) * direction.z);
        if (!std::isfinite(magnitude) || magnitude < 1e-6f) { return; }
        const float3 normalized(static_cast<float>(direction.x / magnitude),
            static_cast<float>(direction.y / magnitude), static_cast<float>(direction.z / magnitude));
        light.directionType[0] = normalized.x;
        light.directionType[1] = normalized.y;
        light.directionType[2] = normalized.z;
        light.directionType[3] = properties.type == "point" ? 1.0f : 2.0f;
        const auto color = color::fromLinearRec709({properties.color.x, properties.color.y, properties.color.z});
        light.colorIntensity[0] = color[0];
        light.colorIntensity[1] = color[1];
        light.colorIntensity[2] = color[2];
        light.colorIntensity[3] = static_cast<float>(intensity);
        light.spot[0] = static_cast<float>(std::cos(properties.innerConeAngle));
        light.spot[1] = static_cast<float>(std::cos(properties.outerConeAngle));
        light.spot[2] = static_cast<float>(properties.sourceRadius);
        light.spot[3] = static_cast<float>(properties.volumetricScatteringIntensity);
        if (profile) {
            double roll = double(authored->iesRollDegrees) * (std::numbers::pi / 180.0);
            if (sourceWorld) {
                const auto right = [](const float3& forward) {
                    const auto referenceUp = std::abs(forward.y) < 0.999f
                        ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, -1.0f);
                    return normalize(cross(forward, referenceUp));
                };
                // Follow imported node rotations about the forward axis too.
                // The shader constructs the same world frame and applies roll.
                const float3 tangent = right(normalize(authored->imported->localDirection));
                const float4 transformed = *sourceWorld * float4(tangent, 0.0f);
                const float3 worldTangent(transformed.x, transformed.y, transformed.z);
                const float3 worldRight = right(normalized);
                const float x = dot(worldTangent, worldRight);
                const float y = -dot(worldTangent, cross(worldRight, normalized));
                if (x != 0.0f || y != 0.0f) { roll += std::atan2(double(y), double(x)); }
            }
            light.iesRollCos = static_cast<float>(std::cos(roll));
            light.iesRollSin = static_cast<float>(std::sin(roll));
            record.iesProfile = profile;
        }
        record.gpu = light;
        record.enabled = true;
        record.castVolumetricShadow = properties.castVolumetricShadow;
    };
    for (size_t index = 0; index < renderLights.size(); ++index) {
        const scene::RenderLight& light = renderLights[index];
        if (light.type != "point" && light.type != "spot") { continue; }
        SceneLightRecord& record = records.emplace_back();
        record.sourceRenderLightIndex = static_cast<int32_t>(index);
        record.sourceObject = light.object;
        record.stableId = (uint64_t(2) << 62) | uint64_t(entt::to_integral(light.object));
        if (light.virtualLightSceneIdentity != 0) {
            importedSources.emplace(light.object, &light);
        } else if (light.visible) {
            const auto& m = light.worldMatrix;
            populate(record, scene::LightProperties{
                .type = light.type, .color = light.color, .intensity = light.intensity,
                .range = light.range, .innerConeAngle = light.innerConeAngle,
                .outerConeAngle = light.outerConeAngle, .intensityUnit = light.intensityUnit,
                .sourceRadius = light.sourceRadius,
                .volumetricScatteringIntensity = light.volumetricScatteringIntensity,
                .castVolumetricShadow = light.castVolumetricShadow,
            }, float3(m.a03, m.a13, m.a23), light.type == "point"
                ? float3(0.0f, -1.0f, 0.0f) : float3(-m.a02, -m.a12, -m.a22));
        }
    }
    for (size_t index = 0; index < virtualLights.size(); ++index) {
        const scene::PunctualLight& light = virtualLights[index];
        if (light.properties.type != "point" && light.properties.type != "spot") { continue; }
        SceneLightRecord& record = records.emplace_back();
        record.sourceVirtualLightIndex = static_cast<int32_t>(index);
        record.stableId = light.stableId;
        if (light.imported) {
            const scene::ImportedLightBinding& binding = *light.imported;
            if (binding.sceneIdentity == 0 || binding.object == scene::kNullSceneEntity) { continue; }
            const scene::RenderLight* source = nullptr;
            const auto [first, last] = importedSources.equal_range(binding.object);
            for (auto candidate = first; candidate != last; ++candidate) {
                if (candidate->second->virtualLightSceneIdentity == binding.sceneIdentity) {
                    source = candidate->second;
                    break;
                }
            }
            // Never reinterpret an unresolved or cross-scene import as a free
            // light, nor fall back to the suppressed legacy source emission.
            if (source == nullptr) { continue; }
            record.sourceObject = source->object;
            if (!light.enabled || !source->visible) { continue; }
            const auto& m = source->worldMatrix;
            const float3& p = binding.localPosition;
            const float3& d = binding.localDirection;
            populate(record, light.properties,
                float3(m.a00 * p.x + m.a01 * p.y + m.a02 * p.z + m.a03,
                    m.a10 * p.x + m.a11 * p.y + m.a12 * p.z + m.a13,
                    m.a20 * p.x + m.a21 * p.y + m.a22 * p.z + m.a23),
                light.properties.type == "point" && !light.iesProfile ? float3(0.0f, -1.0f, 0.0f)
                    : float3(m.a00 * d.x + m.a01 * d.y + m.a02 * d.z,
                    m.a10 * d.x + m.a11 * d.y + m.a12 * d.z,
                    m.a20 * d.x + m.a21 * d.y + m.a22 * d.z), &light, &m);
        } else if (light.enabled) {
            populate(record, light.properties, light.position, light.properties.type == "point" && !light.iesProfile
                ? float3(0.0f, -1.0f, 0.0f) : light.direction, &light);
        }
    }
    return records;
}

std::vector<GPUPunctualLight> buildPunctualLightRecords(
    const scene::Scene* scene, const scene::LightingSettings& settings, std::vector<IESProfileAssignment>* assignments)
{
    const auto sceneRecords = buildSceneLightRecords(scene != nullptr
        ? std::span<const scene::RenderLight>(scene->lights())
        : std::span<const scene::RenderLight>(), settings.lights);
    std::vector<GPUPunctualLight> records(1);
    records.reserve(sceneRecords.size() + 1);
    records[0].positionRange[1] = std::exp2(-settings.exposureEV100);
    if (assignments) { assignments->clear(); }
    for (const SceneLightRecord& record : sceneRecords) {
        if (!record.enabled) { continue; }
        if (assignments && record.iesProfile) { assignments->push_back({records.size(), record.iesProfile}); }
        records.push_back(record.gpu);
    }
    records[0].positionRange[0] = static_cast<float>(records.size() - 1);
    return records;
}

namespace {

Result<std::unique_ptr<Buffer>> createLightBuffer(Device& device, std::span<const std::byte> records)
{
    const uint64_t bytes = records.size();
    auto buffer = device.createBuffer(BufferDesc{
        .size = bytes, .usage = BufferUsageBits::Storage, .memoryLocation = MemoryLocation::HostUpload,
    });
    if (!buffer) { return makeError(buffer.error()); }
    if (*buffer == nullptr) { return makeError(Error::Failure); }
    void* mapped = (*buffer)->map();
    if (mapped == nullptr) { return makeError(Error::Failure); }
    std::memcpy(mapped, records.data(), records.size());
    (*buffer)->flush({0, bytes});
    (*buffer)->unmap();
    return buffer;
}

struct IESProfileAllocation {
    std::shared_ptr<const scene::IESProfile> profile;
    ResourceLease lease;
};

struct IESProfileCache {
    std::mutex mutex;
    std::unordered_map<const scene::IESProfile*, std::weak_ptr<IESProfileAllocation>> allocations;
};

Result<ResourceLease> uploadIESProfile(Device& device, ResourceRegistry& registry, const scene::IESProfile& profile)
{
    const std::array<uint32_t, 2> dimensions{
        static_cast<uint32_t>(profile.verticalAngles.size()), static_cast<uint32_t>(profile.horizontalAngles.size())};
    // Shared with PhotometricLighting.slang: counts followed by degree tables
    // and normalized candela values in horizontal-plane order.
    std::vector<std::byte> bytes(sizeof(dimensions) + sizeof(float) * (profile.verticalAngles.size() +
        profile.horizontalAngles.size() + profile.candela.size()));
    std::memcpy(bytes.data(), dimensions.data(), sizeof(dimensions));
    auto* cursor = bytes.data() + sizeof(dimensions);
    for (const auto* values : {&profile.verticalAngles, &profile.horizontalAngles, &profile.candela}) {
        const size_t size = values->size() * sizeof(float);
        std::memcpy(cursor, values->data(), size);
        cursor += size;
    }
    auto buffer = createLightBuffer(device, bytes);
    if (!buffer) { return makeError(buffer.error()); }
    return registry.storageBuffer(**buffer);
}

} // namespace

class IESProfilePublication {
public:
    std::vector<std::shared_ptr<IESProfileAllocation>> allocations;
};

Result<std::shared_ptr<IESProfilePublication>> publishIESProfiles(Device& device,
    CommandBuffer& commands, std::span<GPUPunctualLight> lights, std::span<const IESProfileAssignment> assignments)
{
    if (assignments.empty()) { return std::shared_ptr<IESProfilePublication>{}; }
    auto registry = ResourceRegistry::forDevice(device);
    if (!registry) { return makeError(registry.error()); }
    static const char cacheKey = 0;
    auto state = device.sharedState(&cacheKey, []() -> Result<std::shared_ptr<void>> {
        return std::make_shared<IESProfileCache>();
    });
    if (!state) { return makeError(state.error()); }
    auto& cache = *static_cast<IESProfileCache*>(state->get());
    auto publication = std::make_shared<IESProfilePublication>();
    publication->allocations.reserve(assignments.size());
    {
        std::lock_guard lock(cache.mutex);
        std::erase_if(cache.allocations, [](const auto& entry) { return entry.second.expired(); });
        for (const auto& assignment : assignments) {
            auto& cached = cache.allocations[assignment.profile.get()];
            auto allocation = cached.lock();
            if (!allocation) {
                auto lease = uploadIESProfile(device, **registry, *assignment.profile);
                if (!lease) { return makeError(lease.error()); }
                allocation = std::make_shared<IESProfileAllocation>(IESProfileAllocation{
                    assignment.profile, std::move(*lease)});
                cached = allocation;
            }
            lights[assignment.lightIndex].iesProfile = allocation->lease.shaderIndex();
            publication->allocations.push_back(std::move(allocation));
        }
    }
    if (auto retained = commands.retainResource(publication); !retained) { return makeError(retained.error()); }
    return publication;
}

Result<std::vector<GPURectLight>> buildRectLightRecords(std::span<const scene::RectLight> lights)
{
    std::vector<GPURectLight> records;
    records.reserve(lights.size());
    for (const auto& light : lights) {
        if (!light.enabled || light.luminance == 0.0f) { continue; }
        const auto& d = light.direction;
        const double length = std::sqrt(double(d.x) * d.x + double(d.y) * d.y + double(d.z) * d.z);
        const float3 forward{float(d.x / length), float(d.y / length), float(d.z / length)};
        const float3 referenceUp = std::abs(forward.y) < 0.999f ? float3(0, 1, 0) : float3(0, 0, -1);
        // The LTC corners wind towards the light, opposite its emission axis.
        const float3 right = normalize(cross(forward, referenceUp));
        const float3 up = cross(right, forward);
        const double roll = double(light.rollDegrees) * 0.017453292519943295;
        const float c = static_cast<float>(std::cos(roll));
        const float s = static_cast<float>(std::sin(roll));
        const float3 halfWidth = (right * c - up * s) * (light.width * 0.5f);
        const float3 halfHeight = (up * c + right * s) * (light.height * 0.5f);
        const auto color = color::fromLinearRec709({light.color.x, light.color.y, light.color.z});
        GPURectLight record{
            .positionRange = {light.position.x, light.position.y, light.position.z, light.range},
            .direction = {forward.x, forward.y, forward.z, 0.0f},
            .halfWidth = {halfWidth.x, halfWidth.y, halfWidth.z, 0.0f},
            .halfHeight = {halfHeight.x, halfHeight.y, halfHeight.z, 0.0f},
            .radiance = {color[0] * light.luminance, color[1] * light.luminance, color[2] * light.luminance, 0.0f},
        };
        if (!std::isfinite(record.radiance[0]) || !std::isfinite(record.radiance[1]) ||
            !std::isfinite(record.radiance[2])) { return makeError(Error::InvalidArgument); }
        records.push_back(record);
    }
    return records;
}

Result<> SceneLightResources::update(Device& device, CommandBuffer& commands,
    RenderSubsystemHost& host, const scene::Scene* scene, const scene::LightingSettings& settings)
{
    if (!scene::validLightingSettings(settings)) { return makeError(Error::InvalidArgument); }
    std::vector<IESProfileAssignment> assignments;
    auto records = buildPunctualLightRecords(scene, settings, &assignments);
    auto profiles = publishIESProfiles(device, commands, records, assignments);
    if (!profiles) { return makeError(profiles.error()); }
    const uint64_t bytes = records.size() * sizeof(GPUPunctualLight);
    if (records.size() != records_.size() ||
        std::memcmp(records.data(), records_.data(), static_cast<size_t>(bytes)) != 0) {
        auto result = createLightBuffer(device, std::as_bytes(std::span{records}));
        if (!result) { return makeError(result.error()); }
        host.retire(buffer_);
        buffer_ = std::move(*result);
        records_ = std::move(records);
        ++revision_;
    }
    iesProfiles_ = std::move(*profiles);
    if (auto* frame = metallic::render::RenderFrameContext::from(commands)) { frame->retain(buffer_); }
    commands.hostWriteBarrier();
    return {};
}

} // namespace metallic::render
