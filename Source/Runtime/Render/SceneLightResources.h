#pragma once

#include "Runtime/Render/Subsystem/RenderSubsystem.h"
#include "Runtime/Render/ReGIR.h"
#include "Runtime/Scene/Scene.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace metallic::scene {
struct IESProfile;
struct LightingSettings;
struct PunctualLight;
struct RectLight;
}

namespace metallic::render {

class RenderWorld;

// A resolved/override scene owns its authored imports. Only independent manual
// world lights may accompany a different scene; same-scene world edits win.
scene::LightingSettings resolveSceneLighting(const scene::Scene* actualScene, const RenderWorld* world);

// Shared C++/Slang ABI. Element zero contains count and exposure; lights start at 1.
struct GPUPunctualLight {
    float positionRange[4] = {};
    float directionType[4] = {};
    float colorIntensity[4] = {};
    float spot[4] = {}; // Inner/outer cone cosine, VSM source radius (m), volumetric scattering intensity.
    uint32_t iesProfile = UINT32_MAX; // Raw buffer descriptor index.
    float iesRollCos = 1.0f;
    float iesRollSin = 0.0f;
    float iesPadding = 0.0f;
};
static_assert(sizeof(GPUPunctualLight) == 80 && offsetof(GPUPunctualLight, iesProfile) == 64);

// Stable local source slots: imported point/spot lights first, then virtual
// point/spot lights. Unsupported source types never enter this list. Inactive
// or invalid sources retain their slot and provenance, with enabled=false.
// Document-owned imports emit only from their native virtual slot, whose pose
// and visibility are resolved against the matching current RenderLight source.
struct SceneLightRecord {
    GPUPunctualLight gpu;
    std::shared_ptr<const scene::IESProfile> iesProfile;
    uint64_t stableId = 0;
    int32_t sourceRenderLightIndex = scene::kInvalidSceneIndex;
    int32_t sourceVirtualLightIndex = scene::kInvalidSceneIndex;
    scene::SceneEntity sourceObject = scene::kNullSceneEntity;
    bool enabled = false;
    bool castVolumetricShadow = false;
};

std::vector<SceneLightRecord> buildSceneLightRecords(
    std::span<const scene::RenderLight> renderLights,
    std::span<const scene::PunctualLight> virtualLights);

struct IESProfileAssignment {
    size_t lightIndex;
    std::shared_ptr<const scene::IESProfile> profile;
};

class IESProfilePublication;

// The light buffer owner and its recording both retain this publication. The
// light records only store indices in the device registry, not resource leases.
[[nodiscard]] Result<std::shared_ptr<IESProfilePublication>> publishIESProfiles(Device& device,
    CommandBuffer& commands, std::span<GPUPunctualLight> lights, std::span<const IESProfileAssignment> assignments);

std::vector<GPUPunctualLight> buildPunctualLightRecords(const scene::Scene* scene,
    const scene::LightingSettings& settings, std::vector<IESProfileAssignment>* assignments = nullptr);

struct GPURectLight {
    float positionRange[4];
    float direction[4];
    float halfWidth[4];
    float halfHeight[4];
    float radiance[4];
};
static_assert(sizeof(GPURectLight) == 80);

Result<std::vector<GPURectLight>> buildRectLightRecords(std::span<const scene::RectLight> lights);

class SceneLightResources {
public:
    Result<> update(Device& device, CommandBuffer& commands, RenderSubsystemHost& host,
        const scene::Scene* scene, const scene::LightingSettings& settings);
    // Camera-independent full-scene proposal: never use DrawSet/LightGrid's
    // camera-filtered candidates for secondary path vertices.
    Result<> buildSampling(Device& device, CommandBuffer& commands, RenderSubsystemHost& host,
        const ReGIRBuildParameters& parameters,
        uint32_t gridSize, uint32_t lightsPerCell, bool buildGrid, std::string& log);
    Buffer* buffer() const { return buffer_.get(); }
    Buffer* reGIRBuffer() const;
    TextureView* lightPdfView() const;
    uint32_t lightCount() const { return records_.empty() ? 0u : static_cast<uint32_t>(records_.size() - 1u); }
    uint64_t revision() const { return revision_; }

private:
    struct SamplingState;
    std::shared_ptr<SamplingState> sampling_;
    std::shared_ptr<IESProfilePublication> iesProfiles_;
    std::vector<GPUPunctualLight> records_;
    std::shared_ptr<Buffer> buffer_;
    uint64_t revision_ = 0;
};

} // namespace metallic::render
