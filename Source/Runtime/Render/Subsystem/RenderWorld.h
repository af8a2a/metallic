#pragma once

#include "Runtime/Render/Subsystem/RenderChangeBits.h"
#include "Runtime/Scene/SceneEnvironment.h"

#include <cstdint>
#include <memory>

namespace metallic::scene {
class Scene;
struct LightingSettings;
}

namespace metallic::environment {
struct WorldEnvironment;
struct EnvironmentSnapshot;
}

namespace metallic::render {

using EnvironmentSettings = scene::EnvironmentSettings;

class RenderWorld {
public:
    RenderWorld();
    ~RenderWorld();
    RenderWorld(RenderWorld&&) noexcept;
    RenderWorld& operator=(RenderWorld&&) noexcept;
    RenderWorld(const RenderWorld&) = delete;
    RenderWorld& operator=(const RenderWorld&) = delete;

    void setScene(const scene::Scene* scene);
    void notifySceneChanged(RenderChangeBits changes = RenderChangeBits::Lighting |
        RenderChangeBits::Geometry | RenderChangeBits::Material |
        RenderChangeBits::InvalidateTemporalHistory);
    void notifySceneTransformChanged(bool geometryChanged);
    void notifySceneMaterialsChanged();
    const scene::Scene* scene() const { return scene_; }

    void setEnvironment(EnvironmentSettings settings);
    const EnvironmentSettings& environment() const { return environment_; }
    bool setWorldEnvironment(environment::WorldEnvironment environment);
    bool hasWorldEnvironmentOverride() const { return worldEnvironmentOverride_; }
    const environment::WorldEnvironment& worldEnvironment() const;
    // Runtime time never writes back to the authored document. The host advances
    // it once per frame, before consumers acquire this immutable evaluation.
    void advanceWorldEnvironment(double deltaSeconds);
    bool setEnvironmentElapsedSeconds(double elapsedSeconds);
    double environmentElapsedSeconds() const { return environmentElapsedSeconds_; }
    double environmentJulianDateUTC() const { return environmentJulianDateUTC_; }
    environment::EnvironmentSnapshot environmentSnapshot() const;
    bool setLighting(scene::LightingSettings lighting);
    const scene::LightingSettings& lighting() const;
    uint64_t lightingRevision() const { return lightingRevision_; }
    uint64_t nonSunLightingRevision() const { return nonSunLightingRevision_; }
    float sunIrradianceMax() const { return sunIrradianceMax_; }

    uint64_t sceneRevision() const { return sceneRevision_; }
    // Only changes to geometry or material payloads require GPUScene content fingerprints.
    uint64_t sceneContentRevision() const { return sceneContentRevision_; }
    uint64_t environmentRevision() const { return environmentRevision_; }
    // Surface Cache and legacy consumers still receive all Lighting bits.
    RenderChangeBits consumeChanges(bool* sunLightingOnly = nullptr);

private:
    struct State;

    void publishSceneChange(RenderChangeBits changes, bool contentChanged);
    void markLightingChanged(bool sunOnly = false);
    void updateEvaluatedEnvironment(const environment::EnvironmentSnapshot* previous, bool authoredChange = false,
        bool sunOnly = false);
    const scene::Scene* scene_ = nullptr;
    uint64_t sceneResourceIdentity_ = 0;
    uint64_t sceneGraphLifetimeRevision_ = 0;
    EnvironmentSettings environment_;
    std::unique_ptr<State> state_;
    double environmentElapsedSeconds_ = 0.0;
    double environmentJulianDateUTC_ = 0.0;
    bool worldEnvironmentOverride_ = false;
    uint64_t celestialRevision_ = 1;
    uint64_t atmosphereRevision_ = 0;
    uint64_t weatherRevision_ = 0;
    uint64_t astronomyRevision_ = 0;
    uint64_t lightingRevision_ = 1;
    uint64_t nonSunLightingRevision_ = 1;
    float sunIrradianceMax_ = 0.0f;
    uint64_t sceneRevision_ = 1;
    uint64_t sceneContentRevision_ = 1;
    uint64_t environmentRevision_ = 1;
    RenderChangeBits pendingChanges_ = RenderChangeBits::None;
    bool pendingSunLightingChange_ = false;
};

} // namespace metallic::render
