#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Environment/CelestialPhotometry.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Environment/AtmosphereResources.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Scene/Scene.h"
#include "Runtime/Scene/SceneLighting.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace metallic::render {
namespace {

float computeEffectiveCelestialIrradianceMax(const environment::EnvironmentSnapshot& snapshot)
{
    std::array<float, 3> total{};
    if (snapshot.source == environment::EnvironmentSource::PhysicalAtmosphere) {
        for (const auto& source : snapshot.celestial) {
            if (!source.enabled || !environment::validCelestialLight(source)) { continue; }
            const float3 transmittance = environment::estimateSeaLevelTransmittance(
                snapshot.atmosphere, source.direction);
            const float3 toa = environment::effectiveCelestialTopOfAtmosphereIrradiance(source);
            const auto working = atmosphereSpectrumToWorkingColor({
                toa.x * transmittance.x,
                toa.y * transmittance.y,
                toa.z * transmittance.z,
            });
            for (size_t channel = 0; channel < 3; ++channel) {
                if (std::isfinite(working[channel]) && working[channel] > 0.0f) {
                    total[channel] += working[channel];
                }
            }
        }
    } else {
        const auto lights = buildCelestialLightRecords(snapshot);
        for (const auto& light : lights) {
            for (size_t channel = 0; channel < 3; ++channel) {
                if (std::isfinite(light.irradiance[channel]) && light.irradiance[channel] > 0.0f) {
                    total[channel] += light.irradiance[channel];
                }
            }
        }
    }
    return std::max({total[0], total[1], total[2]});
}

double smoothCloudDriftLimitMetres(const environment::WeatherState& weather)
{
    double referenceScaleMetres = double(weather.cloudPatternWorldSizeKm) * 1000.0;
    if (weather.voxelCloud) {
        const auto& box = *weather.voxelCloud;
        const double extentX = std::abs(double(box.maximumMetres.x) - double(box.minimumMetres.x));
        const double extentZ = std::abs(double(box.maximumMetres.z) - double(box.minimumMetres.z));
        if (extentX > 0.0) { referenceScaleMetres = std::min(referenceScaleMetres, extentX); }
        if (extentZ > 0.0) { referenceScaleMetres = std::min(referenceScaleMetres, extentZ); }
    }
    return std::min(50.0, 0.05 * referenceScaleMetres);
}

} // namespace

struct RenderWorld::State {
    scene::LightingSettings lighting;
    environment::WorldEnvironment worldEnvironment;
    environment::EnvironmentSnapshot evaluatedEnvironment = worldEnvironment.snapshot();
};

RenderWorld::RenderWorld()
    : state_(std::make_unique<State>())
    , environmentJulianDateUTC_(state_->worldEnvironment.time.julianDateUTC)
{
}

RenderWorld::~RenderWorld() = default;
RenderWorld::RenderWorld(RenderWorld&&) noexcept = default;
RenderWorld& RenderWorld::operator=(RenderWorld&&) noexcept = default;

const environment::WorldEnvironment& RenderWorld::worldEnvironment() const
{
    return state_->worldEnvironment;
}

environment::EnvironmentSnapshot RenderWorld::environmentSnapshot() const
{
    auto snapshot = state_->evaluatedEnvironment;
    snapshot.lightingRevision = lightingRevision_;
    return snapshot;
}

const scene::LightingSettings& RenderWorld::lighting() const
{
    return state_->lighting;
}

void RenderWorld::setScene(const scene::Scene* scene)
{
    const uint64_t resourceIdentity = scene != nullptr ? scene->resourceIdentity() : 0;
    const uint64_t graphLifetimeRevision = scene != nullptr ? scene->sceneGraph().lifetimeRevision() : 0;
    if (scene_ == scene && sceneResourceIdentity_ == resourceIdentity &&
        sceneGraphLifetimeRevision_ == graphLifetimeRevision) {
        return;
    }
    // Texture edits can replace GPU resource identity while the authored scene
    // remains alive. Only replacing the document/graph restarts its playback.
    if (scene_ == scene && sceneGraphLifetimeRevision_ == graphLifetimeRevision) {
        sceneResourceIdentity_ = resourceIdentity;
        return;
    }
    scene_ = scene;
    sceneResourceIdentity_ = resourceIdentity;
    sceneGraphLifetimeRevision_ = graphLifetimeRevision;
    environmentElapsedSeconds_ = 0.0;
    environmentJulianDateUTC_ = scene != nullptr ? scene->worldEnvironment().time.julianDateUTC
        : environment::EnvironmentTimeState{}.julianDateUTC;
    (void)setWorldEnvironment(scene != nullptr ? scene->worldEnvironment() : environment::WorldEnvironment{});
    updateEvaluatedEnvironment(nullptr);
    worldEnvironmentOverride_ = false;
    ++sceneRevision_;
    ++sceneContentRevision_;
    pendingChanges_ |= RenderChangeBits::Lighting |
        RenderChangeBits::Geometry |
        RenderChangeBits::Material |
        RenderChangeBits::InvalidateTemporalHistory;
}

void RenderWorld::notifySceneChanged(RenderChangeBits changes)
{
    publishSceneChange(changes, hasRenderChange(changes, RenderChangeBits::Geometry | RenderChangeBits::Material));
}

void RenderWorld::notifySceneTransformChanged(bool geometryChanged)
{
    // GPUScene consumes the current instance matrices independently of its
    // primitive and material fingerprints.
    publishSceneChange(RenderChangeBits::InvalidateTemporalHistory |
        (geometryChanged ? RenderChangeBits::Geometry : RenderChangeBits::Lighting), false);
}

void RenderWorld::notifySceneMaterialsChanged()
{
    // Authored edits already carry Scene::materialRevision(). A generic external
    // content notification would force validation of all primitive payloads.
    publishSceneChange(RenderChangeBits::Material | RenderChangeBits::InvalidateTemporalHistory, false);
}

void RenderWorld::publishSceneChange(RenderChangeBits changes, bool contentChanged)
{
    if (scene_ != nullptr && scene_->sceneGraph().lifetimeRevision() != sceneGraphLifetimeRevision_) {
        // Revert/clear can replace a SceneDocument at the same address without
        // going through the normal editor load completion path.
        setScene(scene_);
        pendingChanges_ |= changes;
        return;
    }
    sceneResourceIdentity_ = scene_ != nullptr ? scene_->resourceIdentity() : 0;
    ++sceneRevision_;
    if (contentChanged) { ++sceneContentRevision_; }
    if (hasRenderChange(changes, RenderChangeBits::Lighting)) { ++nonSunLightingRevision_; }
    pendingChanges_ |= changes;
}

void RenderWorld::setEnvironment(EnvironmentSettings settings)
{
    if (environment_ == settings) {
        return;
    }
    environment_ = std::move(settings);
    ++environmentRevision_;
    markLightingChanged();
}

RenderChangeBits RenderWorld::consumeChanges(bool* sunLightingOnly)
{
    if (sunLightingOnly != nullptr) {
        *sunLightingOnly = pendingSunLightingChange_ && pendingChanges_ == RenderChangeBits::None;
    }
    auto changes = pendingChanges_;
    if (pendingSunLightingChange_) {
        changes |= RenderChangeBits::Lighting | RenderChangeBits::InvalidateTemporalHistory;
    }
    pendingChanges_ = RenderChangeBits::None;
    pendingSunLightingChange_ = false;
    return changes;
}

void RenderWorld::markLightingChanged(bool sunOnly)
{
    ++lightingRevision_;
    if (sunOnly) {
        pendingSunLightingChange_ = true;
    } else {
        ++nonSunLightingRevision_;
        pendingChanges_ |= RenderChangeBits::Lighting | RenderChangeBits::InvalidateTemporalHistory;
    }
}

bool RenderWorld::setLighting(scene::LightingSettings lighting)
{
    if (!scene::validLightingSettings(lighting)) {
        return false;
    }
    scene::normalizePunctualLightIdentities(lighting);
    state_->lighting = std::move(lighting);
    markLightingChanged();
    return true;
}

bool RenderWorld::setWorldEnvironment(environment::WorldEnvironment environment)
{
    if (!environment::validWorldEnvironment(environment)) {
        return false;
    }
    const bool firstOverride = !worldEnvironmentOverride_;
    worldEnvironmentOverride_ = true;
    if (state_->worldEnvironment == environment) {
        if (firstOverride) {
            updateEvaluatedEnvironment(&state_->evaluatedEnvironment, true);
        }
        return firstOverride;
    }
    if (state_->worldEnvironment.time.julianDateUTC != environment.time.julianDateUTC) {
        environmentJulianDateUTC_ = environment.time.julianDateUTC;
    }
    const auto& previous = state_->worldEnvironment;
    const bool celestialOnly =
        previous.source == environment.source &&
        previous.atmosphere == environment.atmosphere &&
        previous.volumetricFog == environment.volumetricFog &&
        previous.weather == environment.weather;
    state_->worldEnvironment = std::move(environment);
    updateEvaluatedEnvironment(&state_->evaluatedEnvironment, true, celestialOnly);
    return true;
}

void RenderWorld::advanceWorldEnvironment(double deltaSeconds)
{
    if (!std::isfinite(deltaSeconds) || deltaSeconds <= 0.0) { return; }
    const double elapsed = environmentElapsedSeconds_ + deltaSeconds;
    if (!std::isfinite(elapsed) || elapsed > 1e12) { return; }
    environmentElapsedSeconds_ = elapsed;
    if (!state_->worldEnvironment.time.paused) {
        auto runtimeTime = state_->worldEnvironment.time;
        runtimeTime.julianDateUTC = environmentJulianDateUTC_ + deltaSeconds * runtimeTime.timeScale / 86400.0;
        if (std::isfinite(runtimeTime.julianDateUTC)) {
            environmentJulianDateUTC_ = std::clamp(runtimeTime.julianDateUTC,
                environment::kMinimumJulianDateUTC, environment::kMaximumJulianDateUTC);
        }
    }
    updateEvaluatedEnvironment(&state_->evaluatedEnvironment);
}

bool RenderWorld::setEnvironmentElapsedSeconds(double elapsedSeconds)
{
    if (!std::isfinite(elapsedSeconds) || elapsedSeconds < 0.0 || elapsedSeconds > 1e12 ||
        elapsedSeconds == environmentElapsedSeconds_) { return false; }
    environmentElapsedSeconds_ = elapsedSeconds;
    // Absolute capture/replay seeks start from the authored position.
    updateEvaluatedEnvironment(nullptr);
    return true;
}

void RenderWorld::updateEvaluatedEnvironment(const environment::EnvironmentSnapshot* previous, bool authoredChange,
    bool sunOnly)
{
    auto next = state_->worldEnvironment.snapshot(celestialRevision_, lightingRevision_, atmosphereRevision_,
        weatherRevision_, astronomyRevision_, environmentElapsedSeconds_, environmentJulianDateUTC_, previous);
    const bool celestialChanged = next.celestial != state_->evaluatedEnvironment.celestial ||
        next.authoredCelestial != state_->evaluatedEnvironment.authoredCelestial;
    const bool atmosphereChanged = next.source != state_->evaluatedEnvironment.source ||
        !(next.authoredAtmosphere == state_->evaluatedEnvironment.authoredAtmosphere) ||
        !(next.atmosphere == state_->evaluatedEnvironment.atmosphere);
    const bool astronomyChanged = !(next.time == state_->evaluatedEnvironment.time) ||
        !(next.astronomy == state_->evaluatedEnvironment.astronomy) ||
        (next.astronomy.mode != environment::AstronomyMode::Manual &&
         next.evaluatedAstronomy.julianDateUTC != state_->evaluatedEnvironment.evaluatedAstronomy.julianDateUTC);
    const bool authoredWeatherChanged = !(next.weather == state_->evaluatedEnvironment.weather);
    const bool weatherMotion = next.elapsedSeconds != state_->evaluatedEnvironment.elapsedSeconds &&
        environment::weatherMovesClouds(next.source, next.weather);
    const bool voxelCloudOffsetChanged =
        next.voxelCloudWindOffsetMetres != state_->evaluatedEnvironment.voxelCloudWindOffsetMetres;
    const bool weatherChanged = authoredWeatherChanged || weatherMotion || voxelCloudOffsetChanged;
    const double cloudDeltaSeconds = std::abs(next.elapsedSeconds - state_->evaluatedEnvironment.elapsedSeconds);
    const double cloudTravelMetres = cloudDeltaSeconds * double(std::max(next.weather.windSpeed, 0.0f));
    const bool smoothWeatherMotion = !authoredChange && previous != nullptr && !authoredWeatherChanged &&
        (weatherMotion || voxelCloudOffsetChanged) &&
        cloudTravelMetres <= smoothCloudDriftLimitMetres(next.weather);
    if (celestialChanged) { ++celestialRevision_; }
    if (atmosphereChanged) { ++atmosphereRevision_; }
    if (astronomyChanged) { ++astronomyRevision_; }
    if (weatherChanged) { ++weatherRevision_; }
    const bool environmentDiscontinuity = atmosphereChanged || (weatherChanged && !smoothWeatherMotion);
    if (environmentDiscontinuity) { ++environmentRevision_; }
    if (authoredChange || celestialChanged || atmosphereChanged || astronomyChanged || weatherChanged) {
        const bool smoothDynamicLightingOnly = !environmentDiscontinuity &&
            (authoredChange ? sunOnly : (previous != nullptr && (celestialChanged || astronomyChanged || smoothWeatherMotion)));
        markLightingChanged(smoothDynamicLightingOnly);
    }
    if (celestialChanged || atmosphereChanged) {
        sunIrradianceMax_ = computeEffectiveCelestialIrradianceMax(next);
    }
    next.celestialRevision = celestialRevision_;
    next.atmosphereRevision = atmosphereRevision_;
    next.astronomyRevision = astronomyRevision_;
    next.weatherRevision = weatherRevision_;
    next.lightingRevision = lightingRevision_;
    state_->evaluatedEnvironment = std::move(next);
}

} // namespace metallic::render
