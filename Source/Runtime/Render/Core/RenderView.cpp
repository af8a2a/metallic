#include "Runtime/Render/Core/RenderView.h"

#include <json.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace metallic::render {

bool RenderView::setRenderResolution(uint32_t width, uint32_t height)
{
    if (width == 0 || height == 0 || width > kMaxRenderDimension || height > kMaxRenderDimension) {
        return false;
    }
    if (adaptiveResolution_ || renderWidth_ != width || renderHeight_ != height) {
        renderWidth_ = width;
        renderHeight_ = height;
        adaptiveResolution_ = false;
        ++revision_;
        cameraCut();
    }
    return true;
}

void RenderView::setAdaptiveResolution(bool enabled)
{
    if (adaptiveResolution_ != enabled) {
        adaptiveResolution_ = enabled;
        ++revision_;
        cameraCut();
    }
}

bool RenderView::setRenderResolutionProperties(const nlohmann::json& properties)
{
    if (!properties.is_object()) { return false; }
    const auto validDimension = [](const nlohmann::json& value) {
        return value.is_number_integer() && value >= 1 && value <= kMaxRenderDimension;
    };
    const auto width = properties.value("width", nlohmann::json(1920));
    const auto height = properties.value("height", nlohmann::json(1080));
    const auto adaptive = properties.value("adaptive", nlohmann::json(false));
    if (!validDimension(width) || !validDimension(height) || !adaptive.is_boolean()) { return false; }
    // Apply atomically, without temporarily leaving adaptive mode on identical input.
    if (renderWidth_ != width.get<uint32_t>() || renderHeight_ != height.get<uint32_t>() ||
        adaptiveResolution_ != adaptive.get<bool>()) {
        renderWidth_ = width.get<uint32_t>();
        renderHeight_ = height.get<uint32_t>();
        adaptiveResolution_ = adaptive.get<bool>();
        ++revision_;
        cameraCut();
    }
    return true;
}

nlohmann::json RenderView::renderResolutionProperties() const
{
    return {{"width", renderWidth_}, {"height", renderHeight_}, {"adaptive", adaptiveResolution_}};
}

bool RenderView::setCamera(const ViewCamera& camera)
{
    const auto finite = [](const auto& values) {
        return std::all_of(values.begin(), values.end(), [](float x) { return std::isfinite(x); });
    };
    float distanceSquared = 0.0f, upLengthSquared = 0.0f, directionUp = 0.0f;
    for (size_t i = 0; i < 3; ++i) {
        distanceSquared += (camera.eye[i] - camera.center[i]) * (camera.eye[i] - camera.center[i]);
        upLengthSquared += camera.up[i] * camera.up[i];
        directionUp += (camera.center[i] - camera.eye[i]) * camera.up[i];
    }
    if (!finite(camera.eye) || !finite(camera.center) || !finite(camera.up) ||
        distanceSquared < 1e-12f || upLengthSquared < 1e-12f ||
        directionUp * directionUp >= distanceSquared * upLengthSquared * 0.999999f ||
        !std::isfinite(camera.fovDegrees) || camera.fovDegrees < 1.0f || camera.fovDegrees > 179.0f ||
        !std::isfinite(camera.nearPlane) || !std::isfinite(camera.farPlane) ||
        camera.nearPlane <= 0.0f || camera.farPlane <= camera.nearPlane ||
        !std::isfinite(camera.orthoHeight) || camera.orthoHeight <= 0.0f) { return false; }
    if (camera_ != camera) {
        if (camera_.orthographic != camera.orthographic ||
            camera_.nearPlane != camera.nearPlane || camera_.farPlane != camera.farPlane) { cameraCut(); }
        camera_ = camera;
        ++revision_;
    }
    return true;
}

bool RenderView::setCameraProperties(const nlohmann::json& properties)
{
    if (!properties.is_object()) { return false; }
    try {
        ViewCamera camera = camera_;
        camera.eye = properties.value("eye", camera.eye);
        camera.center = properties.value("center", camera.center);
        camera.up = properties.value("up", camera.up);
        camera.fovDegrees = properties.value("fovDegrees", camera.fovDegrees);
        camera.nearPlane = properties.value("znear", camera.nearPlane);
        camera.farPlane = properties.value("zfar", camera.farPlane);
        camera.orthoHeight = properties.value("orthoHeight", camera.orthoHeight);
        const auto projection = properties.value("projection", std::string(camera.orthographic ? "orthographic" : "perspective"));
        if (projection != "perspective" && projection != "orthographic") { return false; }
        camera.orthographic = projection == "orthographic";
        // Legacy reversedZ properties are ignored: every Metallic view uses reversed Z.
        return setCamera(camera);
    } catch (const nlohmann::json::exception&) { return false; }
}

nlohmann::json RenderView::cameraProperties() const
{
    return {{"eye", camera_.eye}, {"center", camera_.center}, {"up", camera_.up},
        {"fovDegrees", camera_.fovDegrees}, {"znear", camera_.nearPlane}, {"zfar", camera_.farPlane},
        {"orthoHeight", camera_.orthoHeight}, {"projection", camera_.orthographic ? "orthographic" : "perspective"}};
}

ViewCameraBasis computeViewCameraBasis(const ViewCameraConstants& camera)
{
    const auto safeNorm = [](float x, float y, float z, float fx, float fy, float fz) -> std::array<float, 3> {
        const float lenSq = x * x + y * y + z * z;
        if (lenSq > 1e-8f) {
            const float inv = 1.0f / std::sqrt(lenSq);
            return {x * inv, y * inv, z * inv};
        }
        return {fx, fy, fz};
    };
    const auto forward = safeNorm(
        camera.center[0] - camera.eye[0],
        camera.center[1] - camera.eye[1],
        camera.center[2] - camera.eye[2],
        0.0f, 0.0f, -1.0f);
    const auto cameraUp = safeNorm(
        camera.upProjection[0], camera.upProjection[1], camera.upProjection[2],
        0.0f, 1.0f, 0.0f);
    const auto right = safeNorm(
        forward[1] * cameraUp[2] - forward[2] * cameraUp[1],
        forward[2] * cameraUp[0] - forward[0] * cameraUp[2],
        forward[0] * cameraUp[1] - forward[1] * cameraUp[0],
        1.0f, 0.0f, 0.0f);
    const auto up = safeNorm(
        right[1] * forward[2] - right[2] * forward[1],
        right[2] * forward[0] - right[0] * forward[2],
        right[0] * forward[1] - right[1] * forward[0],
        0.0f, 1.0f, 0.0f);

    const float aspect = std::max(camera.viewport[0], 0.001f);
    const float width = std::max(camera.viewport[1], 1.0f);
    const float height = std::max(camera.viewport[2], 1.0f);
    const float invWidth = 1.0f / width;
    const float invHeight = 1.0f / height;
    const bool orthographic = camera.upProjection[3] > 0.5f;
    float halfHeight = 0.0001f;
    if (orthographic) {
        halfHeight = std::max(camera.clipOrtho[2] * 0.5f, 0.0001f);
    } else {
        const float fovRadians = std::clamp(camera.viewport[3], 0.017453292f, 3.12413936f);
        halfHeight = std::max(std::tan(fovRadians * 0.5f), 0.0001f);
    }
    const float halfWidth = aspect * halfHeight;
    const float denomX = std::max(halfWidth, 0.0001f);

    const uint32_t renderW = std::max(static_cast<uint32_t>(width), 1u);
    const uint32_t renderH = std::max(static_cast<uint32_t>(height), 1u);
    const float pixelScale = std::max(camera.viewport[0] / float(renderW), 1.0f / float(renderH));
    const float coneWidth = orthographic ? camera.clipOrtho[2] * pixelScale : 0.0f;
    const float coneSpread = orthographic ? 0.0f : 2.0f * std::tan(camera.viewport[3] * 0.5f) * pixelScale;

    ViewCameraBasis basis{};
    basis.forward[0] = forward[0];
    basis.forward[1] = forward[1];
    basis.forward[2] = forward[2];
    basis.forward[3] = invWidth;

    basis.rightHalfFov[0] = right[0] * halfWidth;
    basis.rightHalfFov[1] = right[1] * halfWidth;
    basis.rightHalfFov[2] = right[2] * halfWidth;
    basis.rightHalfFov[3] = invHeight;

    basis.upHalfFov[0] = up[0] * halfHeight;
    basis.upHalfFov[1] = up[1] * halfHeight;
    basis.upHalfFov[2] = up[2] * halfHeight;
    basis.upHalfFov[3] = orthographic ? 1.0f : 0.0f;

    basis.projection[0] = 1.0f / (halfWidth * denomX);
    basis.projection[1] = 1.0f / (halfHeight * halfHeight);
    basis.projection[2] = coneWidth;
    basis.projection[3] = coneSpread;
    return basis;
}

void populateViewConstantsBases(ViewConstants& view)
{
    view.currentBasis = computeViewCameraBasis(view.current);
    view.previousBasis = computeViewCameraBasis(view.previous);
}

ViewConstants RenderView::constants(uint64_t frameIndex, uint32_t renderWidth, uint32_t renderHeight,
    uint32_t outputWidth, uint32_t outputHeight, const ViewConstants* previous) const
{
    ViewConstants view;
    std::copy(camera_.eye.begin(), camera_.eye.end(), view.current.eye);
    std::copy(camera_.center.begin(), camera_.center.end(), view.current.center);
    std::copy(camera_.up.begin(), camera_.up.end(), view.current.upProjection);
    view.current.upProjection[3] = camera_.orthographic ? 1.0f : 0.0f;
    view.current.viewport[0] = float(std::max(renderWidth, 1u)) / float(std::max(renderHeight, 1u));
    view.current.viewport[1] = float(renderWidth);
    view.current.viewport[2] = float(renderHeight);
    view.current.viewport[3] = camera_.fovDegrees * 0.017453292519943295f;
    view.current.clipOrtho[0] = camera_.nearPlane;
    view.current.clipOrtho[1] = camera_.farPlane;
    view.current.clipOrtho[2] = camera_.orthoHeight;
    view.current.clipOrtho[3] = 1.0f;
    view.frame[0] = static_cast<uint32_t>(frameIndex);
    const bool jitterEnabled = temporalJitter_ && !temporalJitterSuppressed_;
    view.frame[2] = jitterEnabled ? 1u : 0u;
    view.frame[3] = cutSerial_;
    view.outputSize[0] = float(outputWidth);
    view.outputSize[1] = float(outputHeight);
    view.outputSize[2] = 1.0f / float(std::max(outputWidth, 1u));
    view.outputSize[3] = 1.0f / float(std::max(outputHeight, 1u));
    if (jitterEnabled) {
        const auto radicalInverse = [](uint64_t index, uint32_t base) {
            float value = 0.0f, scale = 1.0f / float(base);
            while (index != 0) { value += float(index % base) * scale; index /= base; scale /= float(base); }
            return value;
        };
        const uint32_t sample = captureJitterSample_.value_or(static_cast<uint32_t>(frameIndex)) % 1024u + 1u;
        view.jitter[0] = radicalInverse(sample, 2) - 0.5f;
        view.jitter[1] = radicalInverse(sample, 3) - 0.5f;
    }
    view.frame[1] = previous != nullptr && previous->frame[0] + 1 == view.frame[0] &&
        previous->frame[2] == view.frame[2] && previous->frame[3] == cutSerial_ &&
        previous->current.viewport[1] == view.current.viewport[1] && previous->current.viewport[2] == view.current.viewport[2] &&
        previous->outputSize[0] == view.outputSize[0] && previous->outputSize[1] == view.outputSize[1];
    view.previous = view.frame[1] ? previous->current : view.current;
    view.jitter[2] = view.frame[1] ? previous->jitter[0] : view.jitter[0];
    view.jitter[3] = view.frame[1] ? previous->jitter[1] : view.jitter[1];
    view.currentBasis = computeViewCameraBasis(view.current);
    view.previousBasis = view.frame[1] ? previous->currentBasis : view.currentBasis;
    return view;
}

} // namespace metallic::render
