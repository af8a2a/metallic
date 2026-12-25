#pragma once

#include <array>
#include <cstdint>
#include <json_fwd.hpp>
#include <optional>

namespace metallic::render {

struct ViewCamera {
    std::array<float, 3> eye{0.0f, 0.2f, 2.5f};
    std::array<float, 3> center{};
    std::array<float, 3> up{0.0f, 1.0f, 0.0f};
    float fovDegrees = 50.0f;
    float nearPlane = 0.05f;
    float farPlane = 1000.0f;
    float orthoHeight = 2.0f;
    bool orthographic = false;
    bool operator==(const ViewCamera&) const = default;
};

// GPU ABI shared with Modules/Core/ViewConstants.slang. Matrices can be
// derived from this unjittered camera without making the view depend on a pass.
struct alignas(16) ViewCameraConstants {
    float eye[4]{};
    float center[4]{};
    float upProjection[4]{};
    float viewport[4]{}; // aspect, render width, render height, vertical FOV radians
    float clipOrtho[4]{}; // near, far, orthographic height, reserved (always 1 for reversed Z)
};

// Precomputed orthonormal camera basis and reciprocal viewport/projection scales
// derived from ViewCameraConstants on CPU. Shared with Core/ViewConstants.slang.
struct alignas(16) ViewCameraBasis {
    float forward[4]{};      // xyz = unit forward,          w = 1.0f / max(renderWidth, 1)
    float rightHalfFov[4]{}; // xyz = right * halfWidth,     w = 1.0f / max(renderHeight, 1)
    float upHalfFov[4]{};    // xyz = up * halfHeight,       w = orthographic ? 1.0f : 0.0f
    float projection[4]{};   // x = 1/(halfWidth*denomX), y = 1/(halfHeight^2), z = coneWidth, w = coneSpread
};

struct alignas(16) ViewConstants {
    ViewCameraConstants current;
    ViewCameraConstants previous;
    float jitter[4]{}; // current xy, previous xy, in render pixels
    uint32_t frame[4]{}; // frame index, previous valid, temporal jitter enabled, camera cut serial
    float outputSize[4]{}; // display width, height, reciprocal width, reciprocal height
    ViewCameraBasis currentBasis;
    ViewCameraBasis previousBasis;
};
static_assert(sizeof(ViewCameraConstants) == 80 && sizeof(ViewCameraBasis) == 64 && sizeof(ViewConstants) == 336);

ViewCameraBasis computeViewCameraBasis(const ViewCameraConstants& camera);
void populateViewConstantsBases(ViewConstants& view);

// Adapter for existing raster/shading parameter blocks with this camera layout.
template<class T>
void applyViewCamera(const ViewCameraConstants& view, T& target)
{
    for (uint32_t i = 0; i < 4; ++i) {
        target.eye[i] = view.eye[i];
        target.center[i] = view.center[i];
        target.upProjection[i] = view.upProjection[i];
        target.viewport[i] = view.viewport[i];
        target.clipOrtho[i] = view.clipOrtho[i];
    }
}

class RenderView {
public:
    // Stored fixed extent, retained while adaptive resolution follows presentation.
    static constexpr uint32_t kMaxRenderDimension = 8192;
    uint32_t renderWidth() const { return renderWidth_; }
    uint32_t renderHeight() const { return renderHeight_; }
    // Resolve adaptive dimensions against the actual viewport pixel extent.
    uint32_t renderWidth(uint32_t presentationWidth) const
    {
        return adaptiveResolution_ ? (presentationWidth != 0 ? presentationWidth : 1u) : renderWidth_;
    }
    uint32_t renderHeight(uint32_t presentationHeight) const
    {
        return adaptiveResolution_ ? (presentationHeight != 0 ? presentationHeight : 1u) : renderHeight_;
    }
    bool adaptiveResolution() const { return adaptiveResolution_; }
    void setAdaptiveResolution(bool enabled);
    bool setRenderResolution(uint32_t width, uint32_t height);
    bool setRenderResolutionProperties(const nlohmann::json& properties);
    nlohmann::json renderResolutionProperties() const;
    const ViewCamera& camera() const { return camera_; }
    bool setCamera(const ViewCamera& camera);
    bool setCameraProperties(const nlohmann::json& properties);
    nlohmann::json cameraProperties() const;
    void setTemporalJitter(bool enabled) { temporalJitter_ = enabled; }
    bool temporalJitter() const { return temporalJitter_; }
    // Raw previews have no temporal reconstruction to remove sample jitter.
    // Keep the user's temporal setting separate from this presentation policy.
    void setTemporalJitterSuppressed(bool suppressed) { temporalJitterSuppressed_ = suppressed; }
    // Match subpixel samples across independent captures without rewinding
    // frame IDs used by temporal resources, submissions and GPU profiling.
    void setCaptureJitterSample(std::optional<uint32_t> sample) { captureJitterSample_ = sample; }
    void cameraCut() { ++cutSerial_; }
    uint32_t cutSerial() const { return cutSerial_; }
    uint64_t revision() const { return revision_; }
    ViewConstants constants(uint64_t frameIndex, uint32_t renderWidth, uint32_t renderHeight,
        uint32_t outputWidth, uint32_t outputHeight, const ViewConstants* previous = nullptr) const;

private:
    uint32_t renderWidth_ = 1920;
    uint32_t renderHeight_ = 1080;
    bool adaptiveResolution_ = false;
    ViewCamera camera_;
    bool temporalJitter_ = false;
    bool temporalJitterSuppressed_ = false;
    std::optional<uint32_t> captureJitterSample_;
    uint32_t cutSerial_ = 1;
    uint64_t revision_ = 1;
};

} // namespace metallic::render
