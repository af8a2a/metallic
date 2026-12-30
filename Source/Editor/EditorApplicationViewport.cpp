#include "Editor/EditorApplicationInternal.h"
#include "Editor/WorldItemBounds.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanStreamline.h"
#include "Runtime/Render/Profiling/NsightEvents.h"
#include "Runtime/Render/Profiling/TracyProfiler.h"
#include "Runtime/Render/RenderGraph/RenderGraphRealtimeGI.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenRadianceCacheStats.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenScreenProbePlacement.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Subsystem/CharacterRigSubsystem.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Scene/TerrainHeightField.h"
#include "imgui_internal.h"
#include "ImGuizmo.h"
#include <SDL3/SDL.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace metallic {

using namespace editor_app_detail;

namespace editor_app_detail {

bool isVec3Property(const render::RenderGraphProperties& value)
{
    if (!value.is_array() || value.size() < 3) {
        return false;
    }
    return value[0].is_number() && value[1].is_number() && value[2].is_number();
}

void storeVec3Property(render::RenderGraphProperties& object, const char* key, const float values[3])
{
    object[key] = {values[0], values[1], values[2]};
}

void storeVec3Property(render::RenderGraphProperties& object, const char* key, const float3& values)
{
    object[key] = {values.x, values.y, values.z};
}

void readVec3Property(const render::RenderGraphProperties& object, const char* key, float outValues[3])
{
    const render::RenderGraphProperties& value = object.at(key);
    outValues[0] = value[0].get<float>();
    outValues[1] = value[1].get<float>();
    outValues[2] = value[2].get<float>();
}

float3 readVec3Property3(const render::RenderGraphProperties& object, const char* key)
{
    float values[3] = {};
    readVec3Property(object, key, values);
    return float3(values[0], values[1], values[2]);
}

void cameraDefaultsFromBounds(const scene::Bounds& bounds, float eye[3], float center[3])
{
    if (bounds.valid) {
        const float3 boundsCenter = bounds.center();
        const float distance = std::max(bounds.radius() * 2.0f, 0.1f);
        center[0] = boundsCenter.x;
        center[1] = boundsCenter.y;
        center[2] = boundsCenter.z;
        eye[0] = boundsCenter.x;
        eye[1] = boundsCenter.y;
        eye[2] = boundsCenter.z + distance;
        return;
    }

    center[0] = -0.0168404f;
    center[1] = 0.110154f;
    center[2] = -0.00153695f;
    eye[0] = center[0];
    eye[1] = center[1];
    eye[2] = 0.22f;
}

void ensureFloatProperty(
    render::RenderGraphProperties& object,
    const char* key,
    float fallback)
{
    auto iter = object.find(key);
    if (iter == object.end() || !iter->is_number()) {
        object[key] = fallback;
    }
}

void ensureBoolProperty(
    render::RenderGraphProperties& object,
    const char* key,
    bool fallback)
{
    auto iter = object.find(key);
    if (iter == object.end() || !iter->is_boolean()) {
        object[key] = fallback;
    }
}

void ensureVec3Property(
    render::RenderGraphProperties& object,
    const char* key,
    const float fallback[3])
{
    auto iter = object.find(key);
    if (iter == object.end() || !isVec3Property(*iter)) {
        storeVec3Property(object, key, fallback);
    }
}

void ensureCameraProperties(render::RenderGraphProperties& properties, const scene::Bounds& bounds)
{
    if (!properties.is_object()) {
        properties = render::RenderGraphProperties::object();
    }

    render::RenderGraphProperties& camera = properties["camera"];
    if (!camera.is_object()) {
        camera = render::RenderGraphProperties::object();
    }

    float defaultEye[3] = {};
    float defaultCenter[3] = {};
    cameraDefaultsFromBounds(bounds, defaultEye, defaultCenter);
    const float defaultUp[3] = {0.0f, 1.0f, 0.0f};

    auto projectionIter = camera.find("projection");
    if (projectionIter == camera.end() || !projectionIter->is_string() ||
        (*projectionIter != "perspective" && *projectionIter != "orthographic")) {
        camera["projection"] = "perspective";
    }
    ensureFloatProperty(camera, "fovDegrees", 60.0f);
    ensureFloatProperty(camera, "znear", 0.1f);
    ensureFloatProperty(camera, "zfar", 10000.0f);
    camera.erase("reversedZ");
    ensureVec3Property(camera, "eye", defaultEye);
    ensureVec3Property(camera, "center", defaultCenter);
    ensureVec3Property(camera, "up", defaultUp);
}

float propertyFloatOr(const render::RenderGraphProperties& object, const char* key, float fallback)
{
    auto iter = object.find(key);
    if (iter == object.end() || !iter->is_number()) {
        return fallback;
    }
    const float value = iter->get<float>();
    return std::isfinite(value) ? value : fallback;
}

float3 normalizedOr(const float3& value, const float3& fallback)
{
    const float len = length(value);
    if (len <= 0.000001f || !std::isfinite(len)) {
        return fallback;
    }
    return value / len;
}

float3 perpendicularTo(const float3& axis)
{
    const float3 reference = std::abs(axis.x) < 0.9f
        ? float3(1.0f, 0.0f, 0.0f)
        : float3(0.0f, 0.0f, 1.0f);
    return normalizedOr(reference - axis * dot(reference, axis), float3(1.0f, 0.0f, 0.0f));
}


float cameraDefaultOrthoHeight(const render::RenderGraphProperties& camera, float distance)
{
    constexpr float kPi = 3.14159265358979323846f;
    const float fovRadians = std::clamp(
        propertyFloatOr(camera, "fovDegrees", 60.0f),
        1.0f,
        179.0f) * (kPi / 180.0f);
    return std::max(2.0f * std::max(distance, 0.001f) * std::tan(fovRadians * 0.5f), 0.0001f);
}

float cameraOrthoHeight(const render::RenderGraphProperties& camera, float distance)
{
    return std::max(
        propertyFloatOr(camera, "orthoHeight", cameraDefaultOrthoHeight(camera, distance)),
        0.0001f);
}

CameraFrame cameraFrameFrom(const render::RenderGraphProperties& camera)
{
    CameraFrame frame;
    frame.eye = readVec3Property3(camera, "eye");
    frame.center = readVec3Property3(camera, "center");
    frame.up = normalizedOr(readVec3Property3(camera, "up"), float3(0.0f, 1.0f, 0.0f));
    const float3 view = frame.center - frame.eye;
    frame.distance = length(view);
    frame.forward = normalizedOr(view, float3(0.0f, 0.0f, -1.0f));
    frame.right = normalizedOr(cross(frame.forward, frame.up), perpendicularTo(frame.forward));
    frame.viewUp = normalizedOr(cross(frame.right, frame.forward), frame.up);
    return frame;
}


ViewportCameraMatrices viewportCameraMatrices(
    const render::RenderGraphProperties& camera,
    float viewportWidth,
    float viewportHeight)
{
    constexpr float kPi = 3.14159265358979323846f;
    ViewportCameraMatrices result;
    result.frame = cameraFrameFrom(camera);
    result.view.a00 = result.frame.right.x;
    result.view.a01 = result.frame.right.y;
    result.view.a02 = result.frame.right.z;
    result.view.a03 = -dot(result.frame.right, result.frame.eye);
    result.view.a10 = result.frame.viewUp.x;
    result.view.a11 = result.frame.viewUp.y;
    result.view.a12 = result.frame.viewUp.z;
    result.view.a13 = -dot(result.frame.viewUp, result.frame.eye);
    result.view.a20 = -result.frame.forward.x;
    result.view.a21 = -result.frame.forward.y;
    result.view.a22 = -result.frame.forward.z;
    result.view.a23 = dot(result.frame.forward, result.frame.eye);

    const float znear = std::max(propertyFloatOr(camera, "znear", 0.1f), 0.00001f);
    const float zfar = std::max(propertyFloatOr(camera, "zfar", 10000.0f), znear + 0.00001f);
    result.nearPlane = znear;
    result.farPlane = zfar;
    const uint32_t projectionFlags = PROJ_REVERSED_Z;
    const float aspect = std::max(viewportWidth / std::max(viewportHeight, 1.0f), 0.001f);
    result.orthographic = camera.value("projection", std::string("perspective")) == "orthographic";
    if (result.orthographic) {
        const float height = cameraOrthoHeight(camera, result.frame.distance);
        const float width = height * aspect;
        result.projection.SetupByOrthoProjection(
            -width * 0.5f,
            width * 0.5f,
            -height * 0.5f,
            height * 0.5f,
            znear,
            zfar,
            projectionFlags);
    } else {
        const float fov = std::clamp(propertyFloatOr(camera, "fovDegrees", 60.0f), 1.0f, 179.0f);
        result.projection.SetupByHalfFovy(fov * (kPi / 360.0f), aspect, znear, zfar, projectionFlags);
    }
    return result;
}

float affineDeterminant(const float4x4& matrix)
{
    const float3 column0(matrix.a00, matrix.a10, matrix.a20);
    const float3 column1(matrix.a01, matrix.a11, matrix.a21);
    const float3 column2(matrix.a02, matrix.a12, matrix.a22);
    return dot(column0, cross(column1, column2));
}

bool matrixIsFinite(const float4x4& matrix)
{
    for (size_t index = 0; index < 16; ++index) {
        if (!std::isfinite(matrix.a[index])) {
            return false;
        }
    }
    return true;
}

bool matrixHasShear(const float4x4& matrix)
{
    const float3 column0(matrix.a00, matrix.a10, matrix.a20);
    const float3 column1(matrix.a01, matrix.a11, matrix.a21);
    const float3 column2(matrix.a02, matrix.a12, matrix.a22);
    const float length0 = length(column0);
    const float length1 = length(column1);
    const float length2 = length(column2);
    if (std::min({length0, length1, length2}) <= 0.000001f) {
        return false;
    }
    constexpr float kShearEpsilon = 0.0005f;
    return std::abs(dot(column0 / length0, column1 / length1)) > kShearEpsilon ||
        std::abs(dot(column0 / length0, column2 / length2)) > kShearEpsilon ||
        std::abs(dot(column1 / length1, column2 / length2)) > kShearEpsilon;
}

bool matrixHasNonUniformScale(const float4x4& matrix)
{
    const float length0 = length(float3(matrix.a00, matrix.a10, matrix.a20));
    const float length1 = length(float3(matrix.a01, matrix.a11, matrix.a21));
    const float length2 = length(float3(matrix.a02, matrix.a12, matrix.a22));
    const float maximum = std::max({length0, length1, length2});
    const float minimum = std::min({length0, length1, length2});
    return !std::isfinite(maximum) || maximum <= 0.000001f ||
        maximum - minimum > maximum * 0.0005f;
}

std::pair<uint32_t, uint32_t> constrainedPreviewExtent(
    float width,
    float height,
    uint32_t maximumDimension,
    const render::RenderView& view)
{
    width = std::max(width, 1.0f);
    height = std::max(height, 1.0f);
    const float scale = std::min({
        1.0f,
        static_cast<float>(maximumDimension) / width,
        static_cast<float>(maximumDimension) / height,
    });
    uint32_t previewWidth = std::max(static_cast<uint32_t>(std::floor(width * scale)), 1u);
    uint32_t previewHeight = std::max(static_cast<uint32_t>(std::floor(height * scale)), 1u);
    if (!view.adaptiveResolution()) {
        // FinalBlit renders into the part of the panel occupied by the fixed view.
        const uint64_t renderWidth = view.renderWidth();
        const uint64_t renderHeight = view.renderHeight();
        if (previewWidth * renderHeight > previewHeight * renderWidth) {
            previewWidth = std::max(static_cast<uint32_t>((previewHeight * renderWidth + renderHeight / 2) / renderHeight), 1u);
        } else {
            previewHeight = std::max(static_cast<uint32_t>((previewWidth * renderHeight + renderWidth / 2) / renderWidth), 1u);
        }
    }
    return {previewWidth, previewHeight};
}

bool isWithinViewportDepth(float viewDepth, const ViewportCameraMatrices& matrices)
{
    return viewDepth >= matrices.nearPlane && viewDepth <= matrices.farPlane;
}

ImVec2 viewportPosition(float normalizedX, float normalizedY, const ImVec2& min, const ImVec2& max)
{
    return ImVec2(
        min.x + (normalizedX * 0.5f + 0.5f) * (max.x - min.x),
        min.y + (1.0f - (normalizedY * 0.5f + 0.5f)) * (max.y - min.y));
}

bool projectWorldToViewport(
    const float3& worldPosition,
    const ViewportCameraMatrices& matrices,
    const ImVec2& min,
    const ImVec2& max,
    ImVec2& screenPosition)
{
    const float4 viewPosition = matrices.view * float4(worldPosition, 1.0f);
    if (!isWithinViewportDepth(-viewPosition.z, matrices)) {
        return false;
    }
    const float4 clipPosition = matrices.projection * viewPosition;
    if (!std::isfinite(clipPosition.w) || std::abs(clipPosition.w) <= 0.000001f) {
        return false;
    }
    const float normalizedX = clipPosition.x / clipPosition.w;
    const float normalizedY = clipPosition.y / clipPosition.w;
    if (!std::isfinite(normalizedX) || !std::isfinite(normalizedY) ||
        normalizedX < -1.0f || normalizedX > 1.0f ||
        normalizedY < -1.0f || normalizedY > 1.0f) {
        return false;
    }
    screenPosition = viewportPosition(normalizedX, normalizedY, min, max);
    return true;
}

float4 boundsCorner(const scene::Bounds& bounds, uint32_t index)
{
    return float4(
        (index & 1u) ? bounds.max.x : bounds.min.x,
        (index & 2u) ? bounds.max.y : bounds.min.y,
        (index & 4u) ? bounds.max.z : bounds.min.z,
        1.0f);
}

void includeSceneObjectBounds(const scene::Scene& scene, const scene::ConstSceneObject& object, scene::Bounds& bounds)
{
    if (const auto* mesh = object.tryGetComponent<scene::MeshComponent>()) {
        for (const int32_t index : mesh->renderNodeIndices) {
            const auto& instance = scene.renderNodes()[index];
            const auto& localBounds = scene.renderPrimitives()[instance.renderPrimitiveIndex].localBounds;
            if (!localBounds.valid) { continue; }
            for (uint32_t corner = 0; corner < 8; ++corner) {
                const auto point = instance.worldMatrix * boundsCorner(localBounds, corner);
                bounds.include(float3(point.x, point.y, point.z));
            }
        }
    }
    for (const auto child : object.getComponent<scene::RelationshipComponent>().children) {
        includeSceneObjectBounds(scene, scene.sceneGraph().object(child), bounds);
    }
}

bool clipViewportEdge(float4& start, float4& end)
{
    const auto distances = [](const float4& point) {
        return std::array{point.w + point.x, point.w - point.x, point.w + point.y, point.w - point.y,
            point.z - ML_NDC_NEAR_NO_REVERSE * point.w, point.w - point.z};
    };
    const auto startDistances = distances(start);
    const auto endDistances = distances(end);
    float enter = 0.0f;
    float exit = 1.0f;
    // Clip before dividing by w so edges crossing the near plane retain their visible segment.
    for (size_t plane = 0; plane < startDistances.size(); ++plane) {
        const float a = startDistances[plane];
        const float b = endDistances[plane];
        if (a < 0.0f && b < 0.0f) { return false; }
        if (a < 0.0f) { enter = std::max(enter, a / (a - b)); }
        else if (b < 0.0f) { exit = std::min(exit, a / (a - b)); }
    }
    if (enter >= exit) { return false; }
    const float4 delta = end - start;
    if (exit < 1.0f) { end = start + delta * exit; }
    if (enter > 0.0f) { start += delta * enter; }
    return start.w > 0.0f && end.w > 0.0f;
}


CameraViewDimensions cameraViewDimensions(
    const render::RenderGraphProperties& camera,
    const CameraFrame& frame,
    float viewportWidth,
    float viewportHeight)
{
    const float aspect = std::max(viewportWidth / std::max(viewportHeight, 1.0f), 0.001f);
    const std::string projection = camera["projection"].get<std::string>();
    const float height = projection == "orthographic"
        ? cameraOrthoHeight(camera, frame.distance)
        : cameraDefaultOrthoHeight(camera, frame.distance);
    return CameraViewDimensions{
        .width = std::max(height * aspect, 0.0001f),
        .height = height,
    };
}

bool translateCamera(render::RenderGraphProperties& camera, const float3& offset)
{
    const float amount = length(offset);
    if (amount <= 0.000001f || !std::isfinite(amount)) {
        return false;
    }

    CameraFrame frame = cameraFrameFrom(camera);
    storeVec3Property(camera, "eye", frame.eye + offset);
    storeVec3Property(camera, "center", frame.center + offset);
    storeVec3Property(camera, "up", frame.up);
    return true;
}

bool orbitCamera(float deltaX, float deltaY, float width, float height, float eye[3], const float center[3], float up[3])
{
    if (deltaX == 0.0f && deltaY == 0.0f) {
        return false;
    }

    constexpr float kPi = 3.14159265358979323846f;
    constexpr float kPolePad = 0.001f;
    const float2 displacement(
        deltaX / std::max(width, 1.0f),
        deltaY / std::max(height, 1.0f));

    const float3 worldUp(0.0f, 1.0f, 0.0f);
    const float3 cameraUp(up[0], up[1], up[2]);
    const float3 origin(center[0], center[1], center[2]);
    const float3 position(eye[0], eye[1], eye[2]);
    const float radius = length(position - origin);
    if (radius <= 0.000001f || !std::isfinite(radius)) {
        return false;
    }

    const float3 direction = (position - origin) / radius;
    const float cosElev = std::clamp(dot(direction, worldUp), -1.0f, 1.0f);
    float3 horizontal = direction - worldUp * cosElev;
    const float sinElev = length(horizontal);
    const float elev = std::atan2(sinElev, cosElev);
    // At either pole the screen's up direction supplies the missing azimuth.
    horizontal = sinElev < 0.000001f
        ? normalize((cameraUp - worldUp * cameraUp.y) * -cosElev)
        : horizontal / sinElev;
    const float3 levelRight = cross(worldUp, horizontal);
    const float3 levelUp = cross(direction, levelRight);

    const float yaw = -displacement.x * 2.0f * kPi;
    const float yawC = std::cos(yaw);
    const float yawS = std::sin(yaw);
    horizontal = horizontal * yawC + levelRight * yawS;

    const float pitch = -displacement.y * 2.0f * kPi;
    const float newElev = std::clamp(elev - pitch, kPolePad, kPi - kPolePad);
    const float3 newDirection = worldUp * std::cos(newElev) + horizontal * std::sin(newElev);
    const float3 newRight = cross(worldUp, horizontal);
    const float3 newLevelUp = cross(newDirection, newRight);
    // Carry the existing roll onto the new world-up frame.
    const float3 newUp = normalize(newLevelUp * dot(cameraUp, levelUp) + newRight * dot(cameraUp, levelRight));

    const float3 newEye = origin + newDirection * radius;
    eye[0] = newEye.x;
    eye[1] = newEye.y;
    eye[2] = newEye.z;
    up[0] = newUp.x;
    up[1] = newUp.y;
    up[2] = newUp.z;
    return true;
}

bool dollyCamera(float wheel, render::RenderGraphProperties& camera)
{
    if (wheel == 0.0f) {
        return false;
    }

    float eye[3] = {};
    float center[3] = {};
    readVec3Property(camera, "eye", eye);
    readVec3Property(camera, "center", center);

    const std::string projection = camera["projection"].get<std::string>();
    constexpr float kWheelZoomRate = 0.1f;
    const float factor = std::pow(1.0f - kWheelZoomRate, wheel);

    if (projection == "orthographic") {
        const float3 eyeVec(eye[0], eye[1], eye[2]);
        const float3 centerVec(center[0], center[1], center[2]);
        const float distance = std::max(length(eyeVec - centerVec), 0.001f);
        constexpr float kPi = 3.14159265358979323846f;
        const float fovRadians = std::clamp(
            propertyFloatOr(camera, "fovDegrees", 60.0f),
            1.0f,
            179.0f) * (kPi / 180.0f);
        const float defaultHeight = std::max(2.0f * distance * std::tan(fovRadians * 0.5f), 0.0001f);
        const float currentHeight = std::max(propertyFloatOr(camera, "orthoHeight", defaultHeight), 0.0001f);
        camera["orthoHeight"] = std::max(currentHeight * factor, 0.0001f);
        return true;
    }

    const float3 offset(float3(eye[0], eye[1], eye[2]) - float3(center[0], center[1], center[2]));
    const float distance = length(offset);
    if (distance <= 0.000001f || !std::isfinite(distance)) {
        return false;
    }

    const float newDistance = std::max(distance * factor, 0.0001f);
    const float3 newEye = float3(center[0], center[1], center[2]) + (offset / distance) * newDistance;
    eye[0] = newEye.x;
    eye[1] = newEye.y;
    eye[2] = newEye.z;
    storeVec3Property(camera, "eye", eye);
    return true;
}

bool dragDollyCamera(
    float deltaX,
    float deltaY,
    float width,
    float height,
    render::RenderGraphProperties& camera)
{
    if (deltaX == 0.0f && deltaY == 0.0f) {
        return false;
    }

    const float2 displacement(
        deltaX / std::max(width, 1.0f),
        deltaY / std::max(height, 1.0f));
    const float amount = std::abs(displacement.x) > std::abs(displacement.y)
        ? displacement.x
        : -displacement.y;
    if (amount == 0.0f) {
        return false;
    }

    const std::string projection = camera["projection"].get<std::string>();
    if (projection == "orthographic") {
        const CameraFrame frame = cameraFrameFrom(camera);
        const float currentHeight = cameraOrthoHeight(camera, frame.distance);
        camera["orthoHeight"] = std::max(currentHeight * std::max(1.0f - amount, 0.0001f), 0.0001f);
        return true;
    }

    CameraFrame frame = cameraFrameFrom(camera);
    if (frame.distance <= 0.000001f || !std::isfinite(frame.distance) || amount >= kMaxDollyDisplacement) {
        return false;
    }

    const float3 movement = (frame.center - frame.eye) * amount;
    const float movementLength = length(movement);
    if (movementLength <= 0.000001f || !std::isfinite(movementLength)) {
        return false;
    }

    storeVec3Property(camera, "eye", frame.eye + movement);
    storeVec3Property(camera, "up", frame.up);
    return true;
}

bool panCamera(
    float deltaX,
    float deltaY,
    float width,
    float height,
    render::RenderGraphProperties& camera)
{
    if (deltaX == 0.0f && deltaY == 0.0f) {
        return false;
    }

    const CameraFrame frame = cameraFrameFrom(camera);
    const CameraViewDimensions view = cameraViewDimensions(camera, frame, width, height);
    const float2 displacement(
        deltaX / std::max(width, 1.0f),
        deltaY / std::max(height, 1.0f));
    const float3 offset =
        frame.right * (-displacement.x * view.width) +
        frame.viewUp * (displacement.y * view.height);
    return translateCamera(camera, offset);
}

bool keyboardMoveCamera(float rightAmount, float forwardAmount, render::RenderGraphProperties& camera)
{
    if (rightAmount == 0.0f && forwardAmount == 0.0f) {
        return false;
    }

    const CameraFrame frame = cameraFrameFrom(camera);
    const float3 offset = frame.right * rightAmount + frame.forward * forwardAmount;
    return translateCamera(camera, offset);
}


} // namespace editor_app_detail

render::RenderGraphNode* EditorApplication::activePreviewRenderGraphNode()
{
    render::RenderGraphNode* node = findRenderGraphNodeForOutput(renderGraph_, activePreviewOutput_);
    if (node == nullptr) {
        node = findRenderGraphNodeForOutput(renderGraph_, renderGraph_.firstOutputName());
    }
    // Keep the source pass's runtime settings available through FinalBlit.
    if (node != nullptr && node->type == "FinalBlitPass") {
        for (const render::RenderGraphEdge& edge : renderGraph_.edges()) {
            if (edge.dstPass == node->name && edge.dstField == "source") {
                return renderGraph_.findNode(edge.srcPass);
            }
        }
    }
    return node;
}

render::RenderGraphProperties EditorApplication::viewportCameraProperties() const
{
    return {{"camera", viewportView_.cameraProperties()}};
}

void EditorApplication::initializeViewportView()
{
    pendingVisibilityPreviewNodeId_ = 0;
    visibilityPreviewOutput_.clear();
    visibilityPreviewReturnOutput_.clear();
    viewportView_.setCamera(render::ViewCamera{});
    auto properties = renderGraph_.viewProperties();
    if (properties.empty()) {
        // Import legacy graph cameras once. Viewport input never targets a pass.
        for (const auto& node : renderGraph_.nodes()) {
            const auto legacy = effectiveNodeProperties(node);
            if (render::renderGraphUsesLocalView(legacy)) { continue; }
            if (!properties.contains("camera") && legacy.contains("camera")) {
                properties["camera"] = legacy["camera"];
            }
            if (legacy.value("temporalJitter", false) || legacy.value("exportDlssRrGuides", false) ||
                legacy.value("exportUpscalerGuides", false)) { properties["temporalJitter"] = true; }
        }
    }
    viewportView_.setCameraProperties(properties.value("camera", render::RenderGraphProperties::object()));
    viewportView_.setRenderResolution(1920, 1080);
    if (!viewportView_.setRenderResolutionProperties(
            properties.value("renderResolution", render::RenderGraphProperties::object()))) {
        spdlog::warn("Invalid view render resolution; using 1920x1080");
    }
    viewportView_.setTemporalJitter(properties.value("temporalJitter", false));
    viewportView_.setTemporalJitterSuppressed(false);
    viewportView_.cameraCut();
}

void EditorApplication::updateVisibilityPreview(const render::RenderGraphNode& node)
{
    if (node.type != "VisibilityBufferPass") { return; }
    const auto properties = effectiveNodeProperties(node);
    const std::string mode = properties.value("visualization", "meshlet");
    const std::string output = node.name + ".color";
    if (mode == "none" || mode == "off") {
        // Only undo our own preview switch; an explicit output selection wins.
        if (visibilityPreviewOutput_ != output || activePreviewOutput_ != output) { return; }
        std::string restore = visibilityPreviewReturnOutput_;
        if (findRenderGraphNodeForOutput(renderGraph_, restore) == nullptr) {
            restore = renderGraph_.firstOutputName();
        }
        visibilityPreviewOutput_.clear();
        visibilityPreviewReturnOutput_.clear();
        setActivePreviewOutput(std::move(restore));
        return;
    }

    // Changing debug modes keeps the original return target, including custom
    // intermediate previews. Graph edges and the presentation output stay intact.
    const std::string restore = activePreviewOutput_ == visibilityPreviewOutput_
        ? visibilityPreviewReturnOutput_ : activePreviewOutput_;
    setActivePreviewOutput(output);
    visibilityPreviewOutput_ = output;
    visibilityPreviewReturnOutput_ = restore;
}


void EditorApplication::applyViewportCameraProperties(render::RenderGraphProperties properties, const char* status,
    bool constrainToTerrain)
{
    const auto camera = properties.find("camera");
    if (camera == properties.end()) { return; }
    if (const float clearance = scene_.terrainCameraClearance(); constrainToTerrain && clearance > 0.0f) {
        auto eye = readVec3Property3(*camera, "eye");
        const auto surface = scene_.terrainHeightField()->sample(eye.x, eye.z);
        if (surface && eye.y < surface->position.y + clearance) {
            const float lift = surface->position.y + clearance - eye.y;
            auto center = readVec3Property3(*camera, "center");
            eye.y += lift;
            center.y += lift;
            storeVec3Property(*camera, "eye", eye);
            storeVec3Property(*camera, "center", center);
        }
    }
    if (!viewportView_.setCameraProperties(*camera)) { return; }
    // Progressive accumulators cannot reproject; temporal passes use ViewConstants history.
    historyResources_.invalidateAll(render::HistoryInvalidationReason::CameraMotion);
    viewportPreviewNeedsRender_ = true;
    if (status != nullptr) { renderGraphStatus_ = status; }
}


void EditorApplication::drawViewportGizmo(const ImVec2& min, const ImVec2& max)
{
    viewportGizmoCapturingMouse_ = false;
    const scene::ConstSceneObject object = selectedSceneObject();
    const bool terrainAnchor = scene_.terrainPlacementForObject(object.entity()) != nullptr;
    const auto* instance = selectedRenderNode();
    const auto* decal = selectedDecal();
    const auto worldItem = selectedWorldItem();
    const auto* editingPrimitive = std::get_if<PrimitiveTransformEditValue>(&gizmoStartValue_);
    const auto* editingDecal = std::get_if<DecalTransformEditValue>(&gizmoStartValue_);
    const auto* editingWorldItem = std::get_if<WorldItemTransformEditValue>(&gizmoStartValue_);
    const int32_t editingRenderNodeIndex = editingPrimitive ? editingPrimitive->renderNodeIndex : scene::kInvalidSceneIndex;

    if (gizmoWasUsing_ &&
        (gizmoEditingObject_ != object.entity() ||
            editingRenderNodeIndex != sceneSelection_.renderNodeIndex ||
            (editingDecal ? sceneSelection_.decalId != editingDecal->id : decal != nullptr) ||
            (editingWorldItem ? worldItem != editingWorldItem->item : worldItem.has_value()) ||
            gizmoEditingSceneLifetime_ != scene_.sceneGraph().lifetimeRevision())) {
        finishViewportGizmoTransaction();
    }
    if (!viewportInteractionEnabled_ || inspectorTransformEditing_ ||
        inspectorPropertyEditing_ || (!decal && !worldItem && (!object ||
            object.hasComponent<scene::GeneratedComponent>() ||
            !object.hasComponent<scene::SourceNodeComponent>()))) {
        finishViewportGizmoTransaction();
        return;
    }

    const scene::TransformComponent* transform =
        object.tryGetComponent<scene::TransformComponent>();
    if (!decal && !worldItem && transform == nullptr) {
        finishViewportGizmoTransaction();
        return;
    }
    const auto item = worldItem ? worldItemTransform(*worldItem) : std::nullopt;
    const auto itemMatrix = item ? editor::worldItemGizmoMatrix(*item) : float4x4::Identity();
    const auto& local = worldItem ? itemMatrix : decal ? decal->worldFromDecal :
        instance ? instance->localTransform : transform->localMatrix;
    const auto& world = worldItem ? itemMatrix :
        decal ? decal->worldFromDecal : instance ? instance->worldMatrix : transform->worldMatrix;
    const float minimumDeterminant = decal || instance || worldItem ? 0.0f : 0.0000001f;
    const float localDeterminant = affineDeterminant(local);
    const bool singular = !matrixIsFinite(local) ||
        !std::isfinite(localDeterminant) || std::abs(localDeterminant) <= minimumDeterminant;
    const bool shear = !singular && matrixHasShear(local);
    const bool reflection = !singular && localDeterminant < 0.0f;
    const float worldDeterminant = affineDeterminant(world);
    const bool worldInvalid = !matrixIsFinite(world) ||
        !std::isfinite(worldDeterminant) || std::abs(worldDeterminant) <= minimumDeterminant;
    const bool worldShear = !worldInvalid && matrixHasShear(world);
    const bool worldReflection = !worldInvalid && worldDeterminant < 0.0f;
    const float4x4* parentMatrix = nullptr;
    bool parentSingular = false;
    if (instance) {
        parentMatrix = &transform->worldMatrix;
    } else if (object && !object.hasComponent<scene::RootComponent>()) {
        if (const scene::RelationshipComponent* relationship =
            object.tryGetComponent<scene::RelationshipComponent>();
            relationship != nullptr && relationship->parent != scene::kNullSceneEntity) {
            const scene::ConstSceneObject parent =
                scene_.sceneGraph().object(relationship->parent);
            const scene::TransformComponent* parentTransform =
                parent.tryGetComponent<scene::TransformComponent>();
            if (parentTransform == nullptr) {
                parentSingular = true;
            } else {
                parentMatrix = &parentTransform->worldMatrix;
            }
        }
    }
    bool parentDistortsLinearTransform = false;
    if (parentMatrix) {
        const float parentDeterminant = affineDeterminant(*parentMatrix);
        parentSingular = !std::isfinite(parentDeterminant) ||
            std::abs(parentDeterminant) <= (instance ? 0.0f : 0.0000001f);
        parentDistortsLinearTransform = !parentSingular &&
            (parentDeterminant < 0.0f || matrixHasShear(*parentMatrix) || matrixHasNonUniformScale(*parentMatrix));
    }
    const auto gizmoOperation = gizmoOperation_;
    const bool editsLinearTransform = gizmoOperation != GizmoOperation::Translate;
    // An instance override stores a full affine matrix, including shear from conversion through its owner.
    const bool unsafeLinearEdit = editsLinearTransform &&
        (worldShear || worldReflection || (!instance && (shear || reflection || parentDistortsLinearTransform)));
    const bool operationBlocked = singular || worldInvalid || parentSingular || unsafeLinearEdit;
    if (operationBlocked) {
        const char* reason = singular
            ? "Gizmo disabled: singular local transform"
            : (worldInvalid
                    ? "Gizmo disabled: invalid world transform"
                    : (parentSingular
                            ? "Gizmo disabled: singular parent transform"
                            : instance
                                ? "Rotate/scale disabled: the primitive's world transform contains reflection or shear"
                                : "Rotate/scale disabled: hierarchy contains reflection, shear, or non-uniform parent scale"));
        ImGui::GetWindowDrawList()->AddText(
            ImVec2(min.x + 10.0f, max.y - 28.0f * mainScale_),
            IM_COL32(255, 190, 90, 255),
            reason);
        finishViewportGizmoTransaction();
        return;
    }

    render::RenderGraphProperties properties = viewportCameraProperties();
    ensureCameraProperties(properties, scene_.bounds());
    const ViewportCameraMatrices matrices = viewportCameraMatrices(
        properties["camera"],
        static_cast<float>(viewportView_.renderWidth(viewportTextureWidth_)),
        static_cast<float>(viewportView_.renderHeight(viewportTextureHeight_)));
    const float3 origin(world.a03, world.a13, world.a23);
    float3 pivot = origin;
    float3 localCenter(0.0f);
    if (instance) {
        const auto& primitive = scene_.renderPrimitives()[instance->renderPrimitiveIndex];
        localCenter = primitive.localBounds.center();
        const auto center = world * float4(localCenter, 1.0f);
        pivot = float3(center.x, center.y, center.z);
    }
    // ImGuizmo's clip-Z check does not reject pivots behind a reversed-Z view.
    if (!isWithinViewportDepth(-(matrices.view * float4(pivot, 1.0f)).z, matrices)) {
        finishViewportGizmoTransaction();
        return;
    }
    if (gizmoSmokeInput_) {
        ImVec2 center;
        if (projectWorldToViewport(pivot, matrices, min, max, center)) {
            gizmoSmokeInput_->center = std::array{center.x, center.y};
            gizmoSmokeInput_->gizmoExtent = std::max(max.x - min.x, max.y - min.y);
        }
    }
    ImDrawList* drawList = ImGui::GetWindowDrawList();
    ImGuizmo::SetDrawlist(drawList);
    ImGuizmo::SetRect(min.x, min.y, max.x - min.x, max.y - min.y);
    ImGuizmo::SetOrthographic(matrices.orthographic);

    const auto capabilities = item ? editor::worldItemGizmoCapabilities(*item) : editor::WorldItemGizmoCapabilities{};
    ImGuizmo::OPERATION operation = ImGuizmo::TRANSLATE;
    if (gizmoOperation == GizmoOperation::Rotate) {
        operation = item && gizmoLocal_ && !capabilities.rotateRoll
            ? ImGuizmo::ROTATE_X | ImGuizmo::ROTATE_Y | ImGuizmo::ROTATE_SCREEN
            : ImGuizmo::ROTATE;
    } else if (gizmoOperation == GizmoOperation::Scale) {
        operation = ImGuizmo::SCALE;
    }
    const ImGuizmo::MODE mode = !terrainAnchor && (gizmoOperation == GizmoOperation::Scale || gizmoLocal_)
        ? ImGuizmo::LOCAL
        : ImGuizmo::WORLD;
    const bool useSnap = snapEnabled_ || ImGui::GetIO().KeyCtrl;
    const float step = gizmoOperation == GizmoOperation::Translate
        ? translateSnap_
        : (gizmoOperation == GizmoOperation::Rotate ? rotateSnap_ : scaleSnap_);
    const float snap[3] = {step, step, step};
    float4x4 editedWorld = world;
    editedWorld.a03 = pivot.x;
    editedWorld.a13 = pivot.y;
    editedWorld.a23 = pivot.z;
    const bool cameraDragging = viewportCameraDragButton_ != kNoViewportCameraDragButton;
    if (cameraDragging) { ImGuizmo::Enable(false); }
    const bool maskScaleDepth = item && gizmoOperation == GizmoOperation::Scale &&
        !capabilities.scaleDepth;
    if (terrainAnchor || maskScaleDepth) { ImGuizmo::SetAxisMask(false, terrainAnchor, maskScaleDepth); }
    const int firstVertex = drawList->VtxBuffer.Size;
    if (worldItem) {
        ImGuizmo::PushID(worldItemTypeLabel(worldItem->type));
        ImGuizmo::PushID(reinterpret_cast<const void*>(static_cast<uintptr_t>(worldItem->id)));
    } else {
        if (decal) { ImGuizmo::PushID("DecalProjector"); }
        ImGuizmo::PushID(decal ? static_cast<int>(decal->id) : static_cast<int>(object.entity()));
    }
    if (instance) { ImGuizmo::PushID(sceneSelection_.renderNodeIndex); }
    const bool manipulated = ImGuizmo::Manipulate(
        matrices.view.a,
        matrices.projection.a,
        operation,
        mode,
        editedWorld.a,
        nullptr,
        useSnap ? snap : nullptr);
    const bool usingNow = ImGuizmo::IsUsing();
    const bool overNow = !cameraDragging && ImGuizmo::IsOver();
    if (terrainAnchor || maskScaleDepth) { ImGuizmo::SetAxisMask(false, false, false); }
    if (instance) { ImGuizmo::PopID(); }
    ImGuizmo::PopID();
    if (decal || worldItem) { ImGuizmo::PopID(); }
    if (cameraDragging) { ImGuizmo::Enable(true); }
    if (gizmoSmokeInput_) { gizmoSmokeInput_->drewGizmo = drawList->VtxBuffer.Size != firstVertex; }
    if (usingNow && !gizmoWasUsing_) {
        if (worldItem) {
            gizmoStartValue_ = WorldItemTransformEditValue{*worldItem, *item, gizmoOperation};
        } else if (decal) {
            gizmoStartValue_ = DecalTransformEditValue{decal->id, decal->worldFromDecal};
        } else if (instance) {
            gizmoStartValue_ = PrimitiveTransformEditValue{sceneSelection_.renderNodeIndex, instance->localTransform};
        } else {
            gizmoStartValue_ = transform->localMatrix;
        }
        gizmoEditingObject_ = object.entity();
        gizmoEditingSceneLifetime_ = scene_.sceneGraph().lifetimeRevision();
    }
    if (manipulated) {
        if (instance) {
            const auto pivotOffset = editedWorld * float4(localCenter, 0.0f);
            editedWorld.a03 -= pivotOffset.x;
            editedWorld.a13 -= pivotOffset.y;
            editedWorld.a23 -= pivotOffset.z;
        }
        std::string reason;
        if (!setSelectedObjectWorldMatrix(editedWorld, gizmoOperation, reason) && !reason.empty()) {
            sceneStatus_ = reason;
        }
    }
    if (!usingNow && gizmoWasUsing_) { finishViewportGizmoTransaction(); }
    viewportGizmoCapturingMouse_ = usingNow || overNow || ImGuizmo::IsUsingAny();
    gizmoWasUsing_ = usingNow;
}

void EditorApplication::drawViewportGizmoBounds(const ImVec2& min, const ImVec2& max)
{
    if (!gizmoBoundsVisible_ || !viewportInteractionEnabled_) { return; }

    scene::Bounds bounds;
    std::vector<WorldItemBoundsEdge> worldEdges;
    float4x4 worldFromBounds = float4x4::Identity();
    ImU32 color = IM_COL32(124, 209, 255, 235);
    if (const auto item = selectedWorldItem()) {
        const size_t index = *findWorldItemIndex(*item);
        color = IM_COL32(255, 178, 106, 235);
        switch (item->type) {
        case scene::WorldItemType::LocalFogVolume:
            appendWorldItemBounds(worldEdges, scene_.worldEnvironment().volumetricFog.localVolumes[index]);
            color = IM_COL32(191, 163, 255, 235);
            break;
        case scene::WorldItemType::PunctualLight:
            appendWorldItemBounds(worldEdges, scene_.lighting().lights[index]);
            break;
        case scene::WorldItemType::RectLight:
            appendWorldItemBounds(worldEdges, scene_.lighting().rectLights[index]);
            break;
        }
    } else if (const auto* decal = selectedDecal()) {
        bounds = {.min = float3(-0.5f), .max = float3(0.5f), .valid = true};
        worldFromBounds = decal->worldFromDecal;
        color = IM_COL32(255, 207, 92, 240);
    } else if (const auto* instance = selectedRenderNode()) {
        bounds = scene_.renderPrimitives()[instance->renderPrimitiveIndex].localBounds;
        worldFromBounds = instance->worldMatrix;
    } else if (const auto object = selectedSceneObject()) {
        includeSceneObjectBounds(scene_, object, bounds);
    }
    if (!bounds.valid && worldEdges.empty()) { return; }

    auto properties = viewportCameraProperties();
    ensureCameraProperties(properties, scene_.bounds());
    const auto matrices = viewportCameraMatrices(properties["camera"],
        static_cast<float>(viewportView_.renderWidth(viewportTextureWidth_)),
        static_cast<float>(viewportView_.renderHeight(viewportTextureHeight_)));
    const auto clipFromWorld = matrices.projection * matrices.view;
    const auto project = [&](const float4& clip) {
        return viewportPosition(std::clamp(clip.x / clip.w, -1.0f, 1.0f),
            std::clamp(clip.y / clip.w, -1.0f, 1.0f), min, max);
    };
    auto* drawList = ImGui::GetWindowDrawList();
    drawList->PushClipRect(min, max, true);
    const auto drawEdge = [&](float4 start, float4 end) {
        if (!clipViewportEdge(start, end)) { return; }
        const auto a = project(start);
        const auto b = project(end);
        if (!std::isfinite(a.x) || !std::isfinite(a.y) || !std::isfinite(b.x) || !std::isfinite(b.y) ||
            (a.x == b.x && a.y == b.y)) { return; }
        drawList->AddLine(a, b, IM_COL32(19, 22, 29, 200), 3.5f * mainScale_);
        drawList->AddLine(a, b, color, 1.5f * mainScale_);
        if (gizmoSmokeInput_) { gizmoSmokeInput_->boundsEdges.push_back({a.x, a.y, b.x, b.y}); }
    };
    if (bounds.valid) {
        const auto clipFromBounds = clipFromWorld * worldFromBounds;
        std::array<float4, 8> corners;
        for (uint32_t i = 0; i < corners.size(); ++i) { corners[i] = clipFromBounds * boundsCorner(bounds, i); }
        constexpr std::array<std::array<uint32_t, 2>, 12> edges{{
            {0, 1}, {2, 3}, {4, 5}, {6, 7},
            {0, 2}, {1, 3}, {4, 6}, {5, 7},
            {0, 4}, {1, 5}, {2, 6}, {3, 7},
        }};
        for (const auto& [first, second] : edges) { drawEdge(corners[first], corners[second]); }
    } else {
        for (const auto& edge : worldEdges) {
            drawEdge(clipFromWorld * float4(edge.start, 1.0f), clipFromWorld * float4(edge.end, 1.0f));
        }
    }
    drawList->PopClipRect();
}

void EditorApplication::drawViewportObjectHandles(const ImVec2& min, const ImVec2& max)
{
    viewportHoveredObject_ = scene::kNullSceneEntity;
    if (!viewportInteractionEnabled_ || !scene_.valid()) {
        return;
    }

    render::RenderGraphProperties properties = viewportCameraProperties();
    ensureCameraProperties(properties, scene_.bounds());
    const ViewportCameraMatrices matrices = viewportCameraMatrices(
        properties["camera"],
        static_cast<float>(viewportView_.renderWidth(viewportTextureWidth_)),
        static_cast<float>(viewportView_.renderHeight(viewportTextureHeight_)));
    const scene::ConstSceneObject selectedObject = selectedSceneObject();
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const float radius = 9.0f * mainScale_;
    float nearestDistanceSquared = radius * radius;
    ImDrawList* drawList = ImGui::GetWindowDrawList();

    const auto drawHandle = [&](scene::SceneEntity entity, ImU32 color, const char* label) {
        const scene::ConstSceneObject object = scene_.sceneGraph().object(entity);
        if (!object || object.hasComponent<scene::GeneratedComponent>() ||
            !object.hasComponent<scene::ActiveSceneComponent>()) {
            return;
        }
        const scene::TransformComponent* transform =
            object.tryGetComponent<scene::TransformComponent>();
        if (transform == nullptr) {
            return;
        }
        ImVec2 screenPosition;
        if (!projectWorldToViewport(
                float3(
                    transform->worldMatrix.a03,
                    transform->worldMatrix.a13,
                    transform->worldMatrix.a23),
                matrices,
                min,
                max,
                screenPosition)) {
            return;
        }

        const float deltaX = mouse.x - screenPosition.x;
        const float deltaY = mouse.y - screenPosition.y;
        const float distanceSquared = deltaX * deltaX + deltaY * deltaY;
        const bool hovered = viewportHovered_ && distanceSquared <= radius * radius;
        if (hovered && distanceSquared <= nearestDistanceSquared) {
            nearestDistanceSquared = distanceSquared;
            viewportHoveredObject_ = entity;
        }

        const bool selected = selectedObject && selectedObject.entity() == entity;
        drawList->AddCircleFilled(
            screenPosition,
            radius,
            hovered ? IM_COL32(255, 225, 110, 245) : color,
            20);
        drawList->AddCircle(
            screenPosition,
            radius + (selected ? 3.0f : 1.0f) * mainScale_,
            selected ? IM_COL32(255, 210, 70, 255) : IM_COL32(20, 22, 28, 230),
            20,
            selected ? 2.0f * mainScale_ : 1.0f * mainScale_);
        const ImVec2 textSize = ImGui::CalcTextSize(label);
        drawList->AddText(
            ImVec2(screenPosition.x - textSize.x * 0.5f, screenPosition.y - textSize.y * 0.5f),
            IM_COL32(20, 22, 28, 255),
            label);
    };

    for (const scene::RenderLight& light : scene_.lights()) {
        if (light.visible) {
            drawHandle(light.object, IM_COL32(255, 196, 72, 230), "L");
        }
    }
    for (const scene::RenderCamera& camera : scene_.cameras()) {
        if (!camera.fallback && camera.visible) {
            drawHandle(camera.object, IM_COL32(92, 184, 255, 230), "C");
        }
    }
    if (selectedObject) {
        for (const scene::SceneEntity entity : selectedObject.getComponent<scene::RelationshipComponent>().children) {
            const auto child = scene_.sceneGraph().object(entity);
            if (child.hasComponent<scene::SourceNodeComponent>() &&
                !child.hasComponent<scene::CameraComponent>() && !child.hasComponent<scene::LightComponent>() &&
                child.getComponent<scene::VisibilityComponent>().worldVisible) {
                drawHandle(entity, IM_COL32(166, 155, 224, 230), child.hasComponent<scene::MeshComponent>() ? "M" : "N");
            }
        }
    }
}

std::optional<scene::ScenePickRay> EditorApplication::viewportPickRay(
    const ImVec2& mouse, const ImVec2& min, const ImVec2& max) const
{
    render::RenderGraphProperties properties = viewportCameraProperties();
    ensureCameraProperties(properties, scene_.bounds());
    const render::RenderGraphProperties& camera = properties["camera"];
    const float width = static_cast<float>(viewportView_.renderWidth(viewportTextureWidth_));
    const float height = static_cast<float>(viewportView_.renderHeight(viewportTextureHeight_));
    const ViewportCameraMatrices matrices = viewportCameraMatrices(camera, width, height);
    const float normalizedX = ((mouse.x - min.x) / std::max(max.x - min.x, 1.0f)) * 2.0f - 1.0f;
    const float normalizedY = 1.0f - ((mouse.y - min.y) / std::max(max.y - min.y, 1.0f)) * 2.0f;
    const float aspect = width / height;
    float3 rayOrigin = matrices.frame.eye;
    float3 rayDirection = matrices.frame.forward;
    if (matrices.orthographic) {
        const float orthoHeight = cameraOrthoHeight(camera, matrices.frame.distance);
        rayOrigin += matrices.frame.right * (normalizedX * orthoHeight * aspect * 0.5f) +
            matrices.frame.viewUp * (normalizedY * orthoHeight * 0.5f);
    } else {
        constexpr float kPi = 3.14159265358979323846f;
        const float tangent = std::tan(
            std::clamp(propertyFloatOr(camera, "fovDegrees", 60.0f), 1.0f, 179.0f) *
            (kPi / 360.0f));
        rayDirection = normalizedOr(
            matrices.frame.forward +
                matrices.frame.right * (normalizedX * tangent * aspect) +
                matrices.frame.viewUp * (normalizedY * tangent),
            matrices.frame.forward);
    }
    const float viewDepthAtOrigin = dot(rayOrigin - matrices.frame.eye, matrices.frame.forward);
    const float viewDepthPerDistance = dot(rayDirection, matrices.frame.forward);
    if (!std::isfinite(viewDepthPerDistance) || viewDepthPerDistance <= 0.000001f) {
        return std::nullopt;
    }
    const float minimumPickDistance = std::max(
        (matrices.nearPlane - viewDepthAtOrigin) / viewDepthPerDistance, 0.0f);
    const float maximumPickDistance = (matrices.farPlane - viewDepthAtOrigin) / viewDepthPerDistance;
    if (!std::isfinite(minimumPickDistance) || !std::isfinite(maximumPickDistance) ||
        maximumPickDistance < minimumPickDistance) {
        return std::nullopt;
    }
    return scene::ScenePickRay{.origin = rayOrigin, .direction = rayDirection,
        .minimumDistance = minimumPickDistance, .maximumDistance = maximumPickDistance};
}

void EditorApplication::placeTerrainObject(scene::TerrainPlacementKind kind, const scene::ScenePickRay& ray)
{
    const auto hit = scene_.terrainHeightField()->raycast(ray);
    if (!hit) {
        sceneStatus_ = "No terrain surface at the cursor.";
        return;
    }
    scene::ScenePickRay foregroundRay = ray;
    foregroundRay.maximumDistance = hit->distance - 0.001f;
    if (scenePicker_.pick(scene_, foregroundRay).hit()) {
        sceneStatus_ = "A scene object covers the terrain at the cursor.";
        return;
    }

    finishActiveTransformTransactions();
    std::string error;
    const auto id = scene_.addTerrainPlacement(kind, hit->position.x, hit->position.z, error);
    if (!id) {
        sceneStatus_ = std::move(error);
        return;
    }
    const auto object = scene_.terrainPlacementObject(*id);
    const auto lifetime = scene_.sceneGraph().lifetimeRevision();
    pushSceneEditCommand(object, lifetime,
        TerrainPlacementEditValue{*id, false}, TerrainPlacementEditValue{*id, true});
    sceneSelection_ = SceneSelection{.type = SceneSelectionType::Node, .object = object,
        .sceneLifetimeRevision = lifetime};
    notifyScenePropertiesChanged();
    sceneStatus_ = kind == scene::TerrainPlacementKind::Rock ? "Placed rock on terrain." : "Placed vegetation on terrain.";
}

void EditorApplication::selectViewportObject(const ImVec2& min, const ImVec2& max)
{
    if (!viewportInteractionEnabled_ || !viewportHovered_ || !scene_.valid() ||
        !ImGui::IsMouseClicked(ImGuiMouseButton_Left) || ImGui::GetIO().KeyAlt ||
        viewportCameraDragButton_ != kNoViewportCameraDragButton ||
        viewportGizmoCapturingMouse_ || gizmoWasUsing_ || ImGuizmo::IsUsingAny()) {
        return;
    }
    const ImVec2 mouse = ImGui::GetIO().MousePos;

    if (terrainPlacementKind_) {
        if (const auto ray = viewportPickRay(mouse, min, max)) { placeTerrainObject(*terrainPlacementKind_, *ray); }
        return;
    }

    if (viewportHoveredObject_ != scene::kNullSceneEntity) {
        const scene::ConstSceneObject object =
            scene_.sceneGraph().object(viewportHoveredObject_);
        if (!object || !object.hasComponent<scene::ActiveSceneComponent>()) {
            viewportHoveredObject_ = scene::kNullSceneEntity;
            return;
        }
        SceneSelection selection{
            .type = SceneSelectionType::Node,
            .object = viewportHoveredObject_,
            .sceneLifetimeRevision = scene_.sceneGraph().lifetimeRevision(),
        };
        if (const scene::SourceNodeComponent* source =
                object.tryGetComponent<scene::SourceNodeComponent>()) {
            selection.index = source->nodeIndex;
            selection.nodeIndex = source->nodeIndex;
        }
        if (const scene::MeshComponent* mesh = object.tryGetComponent<scene::MeshComponent>()) {
            selection.meshIndex = mesh->meshIndex;
        }
        if (const scene::LightComponent* light = object.tryGetComponent<scene::LightComponent>();
            light != nullptr && light->renderLightIndex >= 0 &&
            static_cast<size_t>(light->renderLightIndex) < scene_.lights().size()) {
            selection.type = SceneSelectionType::Light;
            selection.index = light->renderLightIndex;
        } else if (const scene::CameraComponent* camera =
                       object.tryGetComponent<scene::CameraComponent>();
            camera != nullptr && camera->renderCameraIndex >= 0 &&
            static_cast<size_t>(camera->renderCameraIndex) < scene_.cameras().size()) {
            selection.type = SceneSelectionType::Camera;
            selection.index = camera->renderCameraIndex;
        }
        sceneSelection_ = selection;
        return;
    }

    const auto ray = viewportPickRay(mouse, min, max);
    if (!ray) {
        sceneSelection_ = SceneSelection{};
        return;
    }

    const scene::ScenePickResult pick = scenePicker_.pick(scene_, *ray);
    if (!pick.hit()) {
        sceneSelection_ = SceneSelection{};
        return;
    }
    const scene::ConstSceneObject object = scene_.sceneGraph().object(pick.object);
    if (!object || !object.hasComponent<scene::ActiveSceneComponent>()) {
        sceneSelection_ = SceneSelection{};
        return;
    }
    SceneSelection selection{
        .type = SceneSelectionType::Node,
        .object = pick.object,
        .sceneLifetimeRevision = scene_.sceneGraph().lifetimeRevision(),
        .index = pick.nodeIndex,
        .nodeIndex = pick.nodeIndex,
    };
    if (const scene::MeshComponent* mesh = object.tryGetComponent<scene::MeshComponent>()) {
        selection.meshIndex = mesh->meshIndex;
    } else if (pick.renderPrimitiveIndex >= 0 &&
        static_cast<size_t>(pick.renderPrimitiveIndex) < scene_.renderPrimitives().size()) {
        selection.meshIndex = scene_.renderPrimitives()[
            static_cast<size_t>(pick.renderPrimitiveIndex)].meshIndex;
    }
    sceneSelection_ = selection;
}

namespace {

constexpr uint64_t kLumenBudgetSurfaceCacheOffset = 0u;
constexpr uint64_t kLumenBudgetSurfaceCacheBytes = 3u * sizeof(uint32_t);
constexpr uint64_t kLumenBudgetRadiosityOffset = 16u;
constexpr uint64_t kLumenBudgetRadiosityBytes = 4u * sizeof(uint32_t);
constexpr uint64_t kLumenBudgetRadianceCacheOffset = 32u;
constexpr uint64_t kLumenBudgetRadianceCacheBytes =
    render::builtin_pass::kLumenRadianceCacheStatsWordCount * sizeof(uint32_t);
constexpr uint64_t kLumenBudgetStagingBytes = kLumenBudgetRadianceCacheOffset + kLumenBudgetRadianceCacheBytes;

bool lumenPassHasOutput(const render::RenderGraphNode* node, std::string_view fieldName)
{
    if (node == nullptr) { return false; }
    auto pass = render::createRenderGraphPass(node->type);
    if (pass == nullptr) { return false; }
    pass->setProperties(effectiveNodeProperties(*node));
    const render::RenderPassReflection reflection = pass->reflect(render::RenderGraphCompileContext{});
    for (const auto& field : reflection.fields()) {
        if (field.visibility == render::RenderGraphFieldVisibility::Output && field.name == fieldName) {
            return true;
        }
    }
    return false;
}

render::builtin_pass::LumenRadianceCacheUpdateStats unpackRadianceCacheStats(const std::array<uint32_t, 8>& words)
{
    render::builtin_pass::LumenRadianceCacheUpdateStats stats{};
    static_assert(sizeof(stats) == sizeof(words));
    std::memcpy(&stats, words.data(), sizeof(stats));
    return stats;
}

} // namespace

void EditorApplication::drawLumenDebugViews()
{
    const auto findPass = [this](std::string_view type) -> const render::RenderGraphNode* {
        for (const auto& node : renderGraph_.nodes()) {
            if (node.type == type) { return &node; }
        }
        return nullptr;
    };
    const auto* scene = findPass("LumenSceneVisualizePass");
    const auto* probes = findPass("LumenProbeVisualizePass");
    const auto* gather = findPass("LumenScreenProbeGatherPass");
    if (gather == nullptr) { gather = findPass("LumenReSTIRGatherPass"); }
    const auto* temporal = findPass("LumenTemporalGatherPass");
    const auto* reflections = findPass("LumenReflectionPass");
    const auto* radianceCache = findPass("LumenRadianceCachePass");
    const auto* surfaceCache = findPass("LumenSurfaceCachePass");
    const auto* radiosity = findPass("LumenRadiosityPass");
    if (scene == nullptr && probes == nullptr && gather == nullptr && temporal == nullptr &&
        reflections == nullptr && radianceCache == nullptr && surfaceCache == nullptr && radiosity == nullptr) {
        return;
    }
    if (render::detail::usesSceneRealtimeGI(renderGraph_) && viewportRealtimeGIScene_ == 0) {
        return;
    }

    bool anyBudgetAlert = false;
    if (lumenBudgetStatsOpen_) {
        if (lumenBudgetStats_.radianceCacheValid) {
            const auto rc = unpackRadianceCacheStats(lumenBudgetStats_.radianceCacheWords);
            anyBudgetAlert = anyBudgetAlert || rc.atlasSaturated() || rc.budgetPressured() ||
                (rc.maxNumProbes > 0u && rc.allocatedProbes >= rc.maxNumProbes - 1u) ||
                (rc.traceBudget > 0u && (rc.minNewProbeTraceCost > rc.traceBudget / 2u || rc.tracedProbes > rc.traceBudget));
        }
        if (lumenBudgetStats_.radiosityValid && lumenBudgetStats_.radiosityBudget > 0u) {
            anyBudgetAlert = anyBudgetAlert ||
                lumenBudgetStats_.radiosityUpdated >= lumenBudgetStats_.radiosityBudget ||
                lumenBudgetStats_.radiosityResetOrRetired >= lumenBudgetStats_.radiosityBudget;
        }
        if (lumenBudgetStats_.surfaceCacheValid) {
            anyBudgetAlert = anyBudgetAlert ||
                (lumenBudgetStats_.surfaceCacheRelightBudget > 0u &&
                    lumenBudgetStats_.surfaceCacheRelitCards >= lumenBudgetStats_.surfaceCacheRelightBudget) ||
                (lumenBudgetStats_.surfaceCacheAtlasCapacity > 0u &&
                    lumenBudgetStats_.surfaceCacheCapturedCards >= lumenBudgetStats_.surfaceCacheAtlasCapacity);
        }
    }

    ImGui::SameLine();
    if (anyBudgetAlert) {
        ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.68f, 0.18f, 0.18f, 1.0f));
        ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.80f, 0.24f, 0.24f, 1.0f));
    }
    if (ImGui::Button(anyBudgetAlert ? "Lumen (!)" : "Lumen")) { ImGui::OpenPopup("Lumen Debug Views"); }
    if (anyBudgetAlert) { ImGui::PopStyleColor(2); }
    ImGui::SetItemTooltip(anyBudgetAlert
        ? "Lumen budget/saturation warning active! Click to inspect views or toggle Lumen Budget Stats."
        : "Preview the Lumen Scene, probe traces, reflections, indirect lighting and GPU budgets");
    if (!ImGui::BeginPopup("Lumen Debug Views")) { return; }

    const auto restoreAutoDedicatedReflections = [this]() {
        if (autoEnabledDedicatedReflectionRaysNodeId_ == 0u) { return; }
        if (renderGraph_.findNode(autoEnabledDedicatedReflectionRaysNodeId_) != nullptr) {
            renderGraph_.setNodeRuntimeProperty(
                autoEnabledDedicatedReflectionRaysNodeId_, "exportDedicatedReflectionRays", false);
            renderGraph_.markDirty();
        }
        autoEnabledDedicatedReflectionRaysNodeId_ = 0u;
    };

    const auto view = [this, &restoreAutoDedicatedReflections](const render::RenderGraphNode* node,
                          std::string_view field, const char* label, const char* tooltip = nullptr) {
        if (node == nullptr) { return; }
        auto output = render::makeRenderGraphFieldName(node->name, field);
        if (ImGui::MenuItem(label, nullptr, activePreviewOutput_ == output)) {
            restoreAutoDedicatedReflections();
            setActivePreviewOutput(std::move(output));
        }
        if (tooltip != nullptr) { ImGui::SetItemTooltip("%s", tooltip); }
    };
    const auto presentation = renderGraph_.presentationOutputName();
    if (!presentation.empty() && ImGui::MenuItem("Final Output", nullptr, activePreviewOutput_ == presentation)) {
        restoreAutoDedicatedReflections();
        if (graphExecutor_ != nullptr && graphExecutor_->compiled() &&
            ((scene != nullptr && graphExecutor_->outputResource(render::makeRenderGraphFieldName(scene->name, "scene"))) ||
             (probes != nullptr && graphExecutor_->outputResource(render::makeRenderGraphFieldName(probes->name, "placement"))))) {
            renderGraph_.markDirty();
        }
        setActivePreviewOutput(presentation);
    }

    if (scene != nullptr) {
        ImGui::SeparatorText("Lumen Scene");
        view(scene, "overview", "Overview (3-Tile)",
            "Geometry Normals, Lumen Scene, and Surface Cache in UE6 rounded 3-tile layout.");
        view(scene, "scene", "Lumen Scene");
        view(scene, "geometryNormals", "Geometry Normals");
        view(scene, "surfaceCache", "Surface Cache", "Magenta marks a geometry hit with missing card coverage.");
        view(scene, "radiosityNumFrames", "Radiosity Num Frames (Mode 24)",
            "Radiosity accumulated frame count (0..4) with 1/8-texel UV grid overlay. Connect cardIndirect.");
        view(scene, "cardAlbedoView", "Surface Cache Albedo",
            "Encoded Surface Cache diffuse albedo at software trace hits (sky separated).");
        view(scene, "cardDirectView", "Surface Cache Direct Irradiance",
            "Surface Cache direct irradiance at software trace hits (sky separated).");
        view(scene, "cardEmissiveView", "Surface Cache Emissive",
            "Surface Cache emissive radiance at software trace hits (sky separated).");
    }

    if (probes != nullptr) {
        ImGui::SeparatorText("Screen Probes & 3D Traces");
        view(probes, "placement", "Probe Placement", "Yellow marks uniform probes. Magenta marks adaptive probes.");
        view(probes, "traceSource", "Probe Trace Source", "Red marks Screen, green Mesh SDF, blue GDF, and cyan World Radiance Cache.\n"
            "Orange marks unavailable GDF, violet partial coverage, and magenta the step limit.");
        view(probes, "probeTraceOverlay", "3D Probe Traces (Cursor)",
            "Depth-tested 3D probe rays at the cursor tile (press L in viewport to freeze/unlock).\n"
            "Red=Screen, Green=MeshSDF, Blue=GDF, Cyan=WRC, Amber=Miss.");
        const auto probeProps = effectiveNodeProperties(*probes);
        bool locked = probeProps.value("lockTraces", false);
        if (ImGui::MenuItem("Lock 3D Probe Traces", "L", &locked)) {
            renderGraph_.setNodeRuntimeProperty(probes->id, "lockTraces", locked);
        }
        ImGui::SetItemTooltip("Freeze the captured 3D probe rays in world space so you can orbit the camera around them.");
        view(probes, "rawRadiance", "Raw Probe Radiance");
        view(probes, "filteredRadiance", "Filtered Probe Radiance");
        view(probes, "hitDistance", "Probe Hit Distance", "Black to white over the Distance Range (4 m by default).");
        if (ImGui::BeginMenu("Probe Slot")) {
            uint32_t activeSlot = 0;
            for (const auto* properties : {&probes->properties, &probes->runtimeProperties}) {
                const auto slotProperty = properties->find("probeSlot");
                if (slotProperty != properties->end() && slotProperty->is_number_integer()) {
                    activeSlot = slotProperty->get<uint32_t>();
                }
            }
            for (uint32_t slot = 0; slot <= 8; ++slot) {
                const auto label = slot == 0 ? std::string("Uniform") : "Adaptive " + std::to_string(slot);
                if (ImGui::MenuItem(label.c_str(), nullptr, activeSlot == slot)) {
                    renderGraph_.setNodeRuntimeProperty(probes->id, "probeSlot", slot);
                }
            }
            ImGui::EndMenu();
        }
        view(probes, "historyWeightView", "History Weight");
    }

    if (gather != nullptr || temporal != nullptr || reflections != nullptr) {
        ImGui::SeparatorText("Gather, Temporal & Reflections");
        const bool restirGather = gather != nullptr && gather->type == "LumenReSTIRGatherPass";
        view(gather, "indirectDiffuse", restirGather ? "ReSTIR Final Gather" : "Final Gather");
        if (restirGather && lumenPassHasOutput(gather, "resolveVariance")) {
            view(gather, "resolveVariance", "ReSTIR Resolve Variance",
                "Spatial/upsample Welford relative variance feeding Temporal bilateral filtering.");
        }
        if (restirGather && lumenPassHasOutput(gather, "reservoirDebug")) {
            view(gather, "reservoirDebug", "ReSTIR Debug (HitDist / M / Variance)",
                "R=HitDistance/MaxDist, G=Reservoir M/MaxM, B=Luminance.");
        }
        view(temporal, "indirectDiffuse", "Temporal GI");
        if (temporal != nullptr && lumenPassHasOutput(temporal, "fastUpdateAmount")) {
            view(temporal, "fastUpdateAmount", "Fast Update Amount",
                "Current diffuse fast-update amount before applying temporal history.");
        }
        if (probes == nullptr && temporal != nullptr) {
            view(temporal, "historyWeight", "Temporal History Weight");
        }
        if (reflections != nullptr) {
            const auto dedicatedOutput = render::makeRenderGraphFieldName(reflections->name, "dedicatedReflectionRays");
            if (ImGui::MenuItem("Dedicated Reflection Rays", nullptr, activePreviewOutput_ == dedicatedOutput)) {
                const auto reflProps = effectiveNodeProperties(*reflections);
                if (!reflProps.value("exportDedicatedReflectionRays", false)) {
                    renderGraph_.setNodeRuntimeProperty(reflections->id, "exportDedicatedReflectionRays", true);
                    renderGraph_.markDirty();
                    autoEnabledDedicatedReflectionRaysNodeId_ = reflections->id;
                }
                setActivePreviewOutput(dedicatedOutput);
            }
            ImGui::SetItemTooltip("Shows pixels tracing dedicated reflection rays (Red=active reflection ray, Gray=diffuse base).");
        }
    }

    if (radianceCache != nullptr || surfaceCache != nullptr || radiosity != nullptr) {
        ImGui::SeparatorText("Caches & Budgets");
        view(radianceCache, "cacheRadiance", "World Radiance Cache Atlas");
        view(surfaceCache, "lighting", "Surface Cache Lighting Atlas");
        view(surfaceCache, "albedo", "Surface Cache Albedo Atlas");
        view(radiosity, "indirectIrradiance", "Radiosity Indirect Atlas");
        ImGui::Separator();
        bool statsOpen = lumenBudgetStatsOpen_;
        if (ImGui::MenuItem("Lumen Budget Stats", nullptr, &statsOpen)) {
            lumenBudgetStatsOpen_ = statsOpen;
            if (lumenBudgetStatsOpen_ && graphExecutor_ != nullptr && graphExecutor_->compiled()) {
                for (const auto* node : {surfaceCache, radiosity, radianceCache}) {
                    if (node == nullptr || !lumenPassHasOutput(node, "updateStatistics")) { continue; }
                    const auto field = render::makeRenderGraphFieldName(node->name, "updateStatistics");
                    if (!graphExecutor_->isExportedOutput(field)) {
                        renderGraph_.markDirty();
                        break;
                    }
                }
            }
        }
        ImGui::SetItemTooltip("Async zero-stall GPU readback of Radiance Cache, Radiosity, and Surface Cache budgets with UE6 red threshold warnings.");
    }
    ImGui::EndPopup();
}

void EditorApplication::pollLumenBudgetStats()
{
    for (auto& slot : lumenBudgetReadbackSlots_) {
        if (!slot.pending || !slot.staging) { continue; }
        if (slot.completion.valid()) {
            if (slot.completion.isCancelled()) {
                slot.pending = false;
                continue;
            }
            if (!slot.completion.isComplete()) {
                continue;
            }
        }
        slot.staging->invalidate();
        const auto* bytes = static_cast<const uint8_t*>(slot.staging->map());
        if (bytes != nullptr) {
            if (slot.hasSurfaceCache) {
                uint32_t words[3]{};
                std::memcpy(words, bytes + kLumenBudgetSurfaceCacheOffset, kLumenBudgetSurfaceCacheBytes);
                lumenBudgetStats_.surfaceCacheValid = true;
                lumenBudgetStats_.surfaceCacheFullCapture = words[0];
                lumenBudgetStats_.surfaceCacheCapturedCards = words[1];
                lumenBudgetStats_.surfaceCacheRelitCards = words[2];
                lumenBudgetStats_.surfaceCacheAtlasCapacity = slot.surfaceCacheAtlasCapacity;
                lumenBudgetStats_.surfaceCacheRelightBudget = slot.surfaceCacheRelightBudget;
            } else {
                lumenBudgetStats_.surfaceCacheValid = false;
            }
            if (slot.hasRadiosity) {
                uint32_t words[4]{};
                std::memcpy(words, bytes + kLumenBudgetRadiosityOffset, kLumenBudgetRadiosityBytes);
                lumenBudgetStats_.radiosityValid = true;
                lumenBudgetStats_.radiosityUpdated = words[0];
                lumenBudgetStats_.radiosityResetOrRetired = words[1];
                lumenBudgetStats_.radiosityResidentCards = words[2];
                lumenBudgetStats_.radiosityBudget = words[3];
            } else {
                lumenBudgetStats_.radiosityValid = false;
            }
            if (slot.hasRadianceCache) {
                std::memcpy(lumenBudgetStats_.radianceCacheWords.data(),
                    bytes + kLumenBudgetRadianceCacheOffset, kLumenBudgetRadianceCacheBytes);
                lumenBudgetStats_.radianceCacheValid = true;
            } else {
                lumenBudgetStats_.radianceCacheValid = false;
            }
            slot.staging->unmap();
        }
        slot.pending = false;
    }
}

void EditorApplication::recordLumenBudgetStatsReadback(render::CommandBuffer& commands, uint32_t frameSlot)
{
    pollLumenBudgetStats();
    if (!lumenBudgetStatsOpen_ || device_ == nullptr || graphExecutor_ == nullptr || !graphExecutor_->compiled()) {
        return;
    }
    auto& slot = lumenBudgetReadbackSlots_[frameSlot % kFrameSlotCount];
    if (slot.pending) {
        return;
    }

    const auto findPass = [this](std::string_view type) -> const render::RenderGraphNode* {
        for (const auto& node : renderGraph_.nodes()) {
            if (node.type == type) { return &node; }
        }
        return nullptr;
    };
    const auto* surfaceCache = findPass("LumenSurfaceCachePass");
    const auto* radiosity = findPass("LumenRadiosityPass");
    const auto* radianceCache = findPass("LumenRadianceCachePass");

    if (!slot.staging) {
        auto created = device_->createBuffer(render::BufferDesc{
            .size = kLumenBudgetStagingBytes,
            .usage = render::BufferUsageBits::TransferDestination,
            .memoryLocation = render::MemoryLocation::HostReadback,
        });
        if (!created) { return; }
        slot.staging = std::move(*created);
    }

    const auto copyStats = [&](const render::RenderGraphNode* node, uint64_t dstOffset, uint64_t byteCount) -> bool {
        if (node == nullptr) { return false; }
        const std::string fieldName = render::makeRenderGraphFieldName(node->name, "updateStatistics");
        if (!graphExecutor_->isExportedOutput(fieldName)) { return false; }
        const auto* resource = graphExecutor_->outputResource(fieldName);
        if (resource == nullptr || resource->type != render::RenderGraphResourceType::Buffer ||
            resource->buffer == nullptr || resource->bufferDesc.size < byteCount ||
            !render::hasFlag(resource->bufferDesc.usage, render::BufferUsageBits::TransferSource)) {
            return false;
        }
        if (!graphExecutor_->transitionOutput(commands, fieldName, render::ResourceState::TransferSource)) {
            return false;
        }
        const auto srcSlice = resource->buffer->slice({0u, byteCount});
        const auto dstSlice = slot.staging->slice({dstOffset, byteCount});
        if (!srcSlice || !dstSlice) { return false; }
        return bool(commands.copyBuffer(*srcSlice, *dstSlice));
    };

    slot.hasSurfaceCache = copyStats(surfaceCache, kLumenBudgetSurfaceCacheOffset, kLumenBudgetSurfaceCacheBytes);
    if (slot.hasSurfaceCache && surfaceCache != nullptr) {
        const auto props = effectiveNodeProperties(*surfaceCache);
        const uint32_t atlasSize = std::max(props.value("atlasSize", 512u), 1u);
        const uint32_t tileRes = std::max(props.value("tileResolution", 32u), 1u);
        const uint32_t tilesPerAxis = atlasSize / tileRes;
        slot.surfaceCacheAtlasCapacity = tilesPerAxis * tilesPerAxis;
        const uint32_t maxStochastic = props.value("maxStochasticDirectLightingCardsPerFrame", 0u);
        const uint32_t maxDirect = props.value("maxDirectLightingCardsPerFrame", 0u);
        slot.surfaceCacheRelightBudget = maxStochastic > 0u ? maxStochastic : maxDirect;
    } else {
        slot.surfaceCacheAtlasCapacity = 0u;
        slot.surfaceCacheRelightBudget = 0u;
    }
    slot.hasRadiosity = copyStats(radiosity, kLumenBudgetRadiosityOffset, kLumenBudgetRadiosityBytes);
    slot.hasRadianceCache = copyStats(radianceCache, kLumenBudgetRadianceCacheOffset, kLumenBudgetRadianceCacheBytes);

    if (slot.hasSurfaceCache || slot.hasRadiosity || slot.hasRadianceCache) {
        const render::BufferBarrierDesc hostBarrier{
            .buffer = slot.staging.get(),
            .before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
            .after = {render::PipelineStageBits::Host, render::AccessBits::HostRead},
            .range = {0u, kLumenBudgetStagingBytes},
        };
        if (commands.synchronize({.buffers = {&hostBarrier, 1}}) && commands.retainResource(slot.staging)) {
            slot.completion = frameSlots_[frameSlot % kFrameSlotCount].context.completion();
            slot.pending = true;
        }
    }
}

void EditorApplication::drawLumenBudgetStatsOverlay(const ImVec2& min, const ImVec2& max)
{
    if (!lumenBudgetStatsOpen_) { return; }
    pollLumenBudgetStats();

    const auto hasPass = [this](std::string_view type) {
        return std::ranges::any_of(renderGraph_.nodes(),
            [type](const auto& node) { return node.type == type; });
    };
    const bool hasRC = hasPass("LumenRadianceCachePass");
    const bool hasRad = hasPass("LumenRadiosityPass");
    const bool hasSC = hasPass("LumenSurfaceCachePass");
    if (!hasRC && !hasRad && !hasSC) { return; }
    if (render::detail::usesSceneRealtimeGI(renderGraph_) && viewportRealtimeGIScene_ == 0) { return; }

    struct StatLine {
        std::string text;
        ImU32 color;
    };
    const ImU32 kNormal = IM_COL32(226, 232, 240, 255);
    const ImU32 kMuted = IM_COL32(150, 162, 180, 255);
    const ImU32 kWarn = IM_COL32(250, 204, 21, 255);
    const ImU32 kAlert = IM_COL32(255, 86, 86, 255);
    const ImU32 kSection = IM_COL32(125, 196, 255, 255);

    std::vector<StatLine> lines;
    bool anyAlert = false;
    char buf[160]{};

    if (hasRC) {
        lines.push_back({"Radiance Cache", kSection});
        if (lumenBudgetStats_.radianceCacheValid) {
            const auto rc = unpackRadianceCacheStats(lumenBudgetStats_.radianceCacheWords);
            const bool atlasAlert = rc.atlasSaturated() || (rc.maxNumProbes > 0u && rc.allocatedProbes >= rc.maxNumProbes - 1u);
            const bool minCostAlert = rc.budgetPressured() || (rc.traceBudget > 0u && rc.minNewProbeTraceCost > rc.traceBudget / 2u);
            const bool tracedAlert = rc.traceBudget > 0u && rc.tracedProbes > rc.traceBudget;
            const bool tracedWarn = !tracedAlert && rc.traceBudget > 0u && rc.tracedProbes >= (rc.traceBudget * 3u) / 4u;
            anyAlert = anyAlert || atlasAlert || minCostAlert || tracedAlert;

            const float pct = rc.maxNumProbes > 0u ? 100.0f * float(rc.allocatedProbes) / float(rc.maxNumProbes) : 0.0f;
            std::snprintf(buf, sizeof(buf), "  Probes: %u / %u (%.1f%%)%s",
                rc.allocatedProbes, rc.maxNumProbes, pct, atlasAlert ? " [SATURATED]" : "");
            lines.push_back({buf, atlasAlert ? kAlert : kNormal});

            std::snprintf(buf, sizeof(buf), "  Traced: %u / %u (max %u)%s",
                rc.tracedProbes, rc.traceBudget, rc.maxProbesToTrace, tracedAlert ? " [OVER]" : "");
            lines.push_back({buf, tracedAlert ? kAlert : (tracedWarn ? kWarn : kNormal)});

            std::snprintf(buf, sizeof(buf), "  MinNewCost: %u | Bucket: %u%s",
                rc.minNewProbeTraceCost, rc.priorityBucket, minCostAlert ? " [PRESSURE]" : "");
            lines.push_back({buf, minCostAlert ? kAlert : kNormal});

            std::snprintf(buf, sizeof(buf), "  History: %s | GlobalLight: %s",
                rc.historyValid() ? "Valid" : "Reset",
                rc.globalLightingChanged() ? "Refreshing" : "Steady");
            lines.push_back({buf, rc.globalLightingChanged() ? kWarn : kMuted});
        } else {
            lines.push_back({"  Waiting for async counter readback...", kMuted});
        }
    }

    if (hasRad) {
        lines.push_back({"Radiosity", kSection});
        if (lumenBudgetStats_.radiosityValid) {
            const bool budgetSat = lumenBudgetStats_.radiosityBudget > 0u &&
                lumenBudgetStats_.radiosityUpdated >= lumenBudgetStats_.radiosityBudget;
            const bool resetAlert = lumenBudgetStats_.radiosityBudget > 0u &&
                lumenBudgetStats_.radiosityResetOrRetired >= lumenBudgetStats_.radiosityBudget;
            const bool resetWarn = !resetAlert && lumenBudgetStats_.radiosityResidentCards > 0u &&
                lumenBudgetStats_.radiosityResetOrRetired > lumenBudgetStats_.radiosityResidentCards / 4u;
            anyAlert = anyAlert || budgetSat || resetAlert;

            std::snprintf(buf, sizeof(buf), "  Updated: %u / %u | Resident: %u%s",
                lumenBudgetStats_.radiosityUpdated, lumenBudgetStats_.radiosityBudget,
                lumenBudgetStats_.radiosityResidentCards, budgetSat ? " [BUDGET]" : "");
            lines.push_back({buf, budgetSat ? kAlert : kNormal});

            std::snprintf(buf, sizeof(buf), "  Reset/Retired: %u%s",
                lumenBudgetStats_.radiosityResetOrRetired, resetAlert ? " [OVERFLOW]" : "");
            lines.push_back({buf, resetAlert ? kAlert : (resetWarn ? kWarn : kNormal)});
        } else {
            lines.push_back({"  Requires persistentCards=true", kMuted});
        }
    }

    if (hasSC) {
        lines.push_back({"Surface Cache", kSection});
        if (lumenBudgetStats_.surfaceCacheValid) {
            const bool relightSat = lumenBudgetStats_.surfaceCacheRelightBudget > 0u &&
                lumenBudgetStats_.surfaceCacheRelitCards >= lumenBudgetStats_.surfaceCacheRelightBudget;
            const bool capSat = lumenBudgetStats_.surfaceCacheAtlasCapacity > 0u &&
                lumenBudgetStats_.surfaceCacheCapturedCards >= lumenBudgetStats_.surfaceCacheAtlasCapacity;
            anyAlert = anyAlert || relightSat || capSat;

            if (lumenBudgetStats_.surfaceCacheRelightBudget > 0u) {
                std::snprintf(buf, sizeof(buf), "  Captured: %u | Relit: %u / %u%s",
                    lumenBudgetStats_.surfaceCacheCapturedCards, lumenBudgetStats_.surfaceCacheRelitCards,
                    lumenBudgetStats_.surfaceCacheRelightBudget, (relightSat || capSat) ? " [BUDGET]" : "");
            } else {
                std::snprintf(buf, sizeof(buf), "  Captured: %u | Relit: %u%s",
                    lumenBudgetStats_.surfaceCacheCapturedCards, lumenBudgetStats_.surfaceCacheRelitCards,
                    capSat ? " [FULL]" : "");
            }
            lines.push_back({buf, (relightSat || capSat) ? kAlert : kNormal});

            std::snprintf(buf, sizeof(buf), "  Full Capture: %s",
                lumenBudgetStats_.surfaceCacheFullCapture != 0u ? "YES" : "No");
            lines.push_back({buf, lumenBudgetStats_.surfaceCacheFullCapture != 0u ? kWarn : kMuted});
        } else {
            lines.push_back({"  Requires persistentCards=true", kMuted});
        }
    }

    const float pad = 10.0f * mainScale_;
    const float lineHeight = ImGui::GetTextLineHeightWithSpacing();
    const char* title = anyAlert ? "Lumen Budget Stats [ALERT]" : "Lumen Budget Stats";
    float maxTextWidth = ImGui::CalcTextSize(title).x;
    for (const auto& line : lines) {
        maxTextWidth = std::max(maxTextWidth, ImGui::CalcTextSize(line.text.c_str()).x);
    }
    const float boxWidth = maxTextWidth + pad * 2.0f;
    const float boxHeight = pad * 2.0f + lineHeight * float(lines.size() + 1u) + 4.0f * mainScale_;
    const ImVec2 boxMax(max.x - 12.0f * mainScale_, min.y + 12.0f * mainScale_ + boxHeight);
    const ImVec2 boxMin(std::max(min.x + 12.0f * mainScale_, boxMax.x - boxWidth), min.y + 12.0f * mainScale_);

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->AddRectFilled(boxMin, boxMax, IM_COL32(10, 13, 18, 212), 6.0f * mainScale_);
    drawList->AddRect(boxMin, boxMax, anyAlert ? kAlert : IM_COL32(72, 86, 108, 220), 6.0f * mainScale_, 0,
        (anyAlert ? 2.0f : 1.0f) * mainScale_);

    float y = boxMin.y + pad;
    drawList->AddText(ImVec2(boxMin.x + pad, y), anyAlert ? kAlert : IM_COL32(240, 245, 255, 255), title);
    y += lineHeight + 2.0f * mainScale_;
    drawList->AddLine(ImVec2(boxMin.x + pad, y - 3.0f * mainScale_),
        ImVec2(boxMax.x - pad, y - 3.0f * mainScale_), IM_COL32(68, 78, 96, 180));
    for (const auto& line : lines) {
        drawList->AddText(ImVec2(boxMin.x + pad, y), line.color, line.text.c_str());
        y += lineHeight;
    }
}

void EditorApplication::updateLumenProbeTraceCursor(const ImVec2& min, const ImVec2& max)
{
    const auto* previewNode = findRenderGraphNodeForOutput(renderGraph_, activePreviewOutput_);
    if (previewNode == nullptr || previewNode->type != "LumenProbeVisualizePass") { return; }
    if (activePreviewOutput_ != render::makeRenderGraphFieldName(previewNode->name, "probeTraceOverlay")) { return; }

    const uint32_t renderWidth = viewportView_.renderWidth(viewportTextureWidth_);
    const uint32_t renderHeight = viewportView_.renderHeight(viewportTextureHeight_);
    const uint32_t probeWidth = std::max(render::builtin_pass::lumenScreenProbeTiles(renderWidth), 1u);
    const uint32_t probeHeight = std::max(render::builtin_pass::lumenScreenProbeTiles(renderHeight), 1u);

    const auto props = effectiveNodeProperties(*previewNode);
    bool locked = props.value("lockTraces", false);
    const ImGuiIO& io = ImGui::GetIO();
    if (viewportHovered_ && !io.WantTextInput && !io.KeyCtrl && !io.KeyAlt &&
        ImGui::IsKeyPressed(ImGuiKey_L, false)) {
        locked = !locked;
        renderGraph_.setNodeRuntimeProperty(previewNode->id, "lockTraces", locked);
    }

    int tileX = props.value("cursorTileX", -1);
    int tileY = props.value("cursorTileY", -1);
    if (tileX < 0 || tileX >= int(probeWidth)) { tileX = int(probeWidth / 2u); }
    if (tileY < 0 || tileY >= int(probeHeight)) { tileY = int(probeHeight / 2u); }

    const float imageW = std::max(max.x - min.x, 1.0f);
    const float imageH = std::max(max.y - min.y, 1.0f);
    const bool cameraDragging = viewportCameraDragButton_ != kNoViewportCameraDragButton ||
        ImGui::IsMouseDown(ImGuiMouseButton_Right) || ImGui::IsMouseDown(ImGuiMouseButton_Middle) || io.KeyAlt;
    if (!locked && viewportHovered_ && !cameraDragging && !ImGuizmo::IsUsingAny()) {
        const float u = std::clamp((io.MousePos.x - min.x) / imageW, 0.0f, 0.999999f);
        const float v = std::clamp((io.MousePos.y - min.y) / imageH, 0.0f, 0.999999f);
        const int nextTileX = std::clamp(int(u * float(renderWidth)) / int(render::builtin_pass::kLumenScreenProbeDownsampleFactor),
            0, int(probeWidth) - 1);
        const int nextTileY = std::clamp(int(v * float(renderHeight)) / int(render::builtin_pass::kLumenScreenProbeDownsampleFactor),
            0, int(probeHeight) - 1);
        if (nextTileX != tileX || nextTileY != tileY) {
            tileX = nextTileX;
            tileY = nextTileY;
            renderGraph_.setNodeRuntimeProperty(previewNode->id, "cursorTileX", tileX);
            renderGraph_.setNodeRuntimeProperty(previewNode->id, "cursorTileY", tileY);
        }
    }

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    if (!locked && renderWidth > 0u && renderHeight > 0u) {
        const float tileScale = float(render::builtin_pass::kLumenScreenProbeDownsampleFactor);
        const ImVec2 tileMin(
            min.x + (float(tileX) * tileScale / float(renderWidth)) * imageW,
            min.y + (float(tileY) * tileScale / float(renderHeight)) * imageH);
        const ImVec2 tileMax(
            min.x + (std::min(float(tileX + 1) * tileScale, float(renderWidth)) / float(renderWidth)) * imageW,
            min.y + (std::min(float(tileY + 1) * tileScale, float(renderHeight)) / float(renderHeight)) * imageH);
        drawList->AddRect(tileMin, tileMax, IM_COL32(255, 235, 80, 220), 0.0f, 0, 1.5f * mainScale_);
    }

    char statusBuf[128]{};
    std::snprintf(statusBuf, sizeof(statusBuf), "3D Probe Traces | Tile (%d, %d) | %s",
        tileX, tileY, locked ? "LOCKED (L to unlock)" : "LIVE (L to lock)");
    const char* legend = "Red: Screen  |  Green: MeshSDF  |  Blue: GDF  |  Cyan: WRC  |  Amber: Miss";
    const float pad = 8.0f * mainScale_;
    const float lineH = ImGui::GetTextLineHeightWithSpacing();
    const float boxW = std::max(ImGui::CalcTextSize(statusBuf).x, ImGui::CalcTextSize(legend).x) + pad * 2.0f;
    const float boxH = pad * 2.0f + lineH * 2.0f;
    const ImVec2 boxMin(min.x + 12.0f * mainScale_, std::max(min.y + 12.0f * mainScale_, max.y - 12.0f * mainScale_ - boxH));
    const ImVec2 boxMax(boxMin.x + boxW, boxMin.y + boxH);
    drawList->AddRectFilled(boxMin, boxMax, IM_COL32(10, 13, 18, 210), 5.0f * mainScale_);
    drawList->AddRect(boxMin, boxMax, locked ? IM_COL32(250, 204, 21, 230) : IM_COL32(80, 96, 120, 210), 5.0f * mainScale_);
    drawList->AddText(ImVec2(boxMin.x + pad, boxMin.y + pad),
        locked ? IM_COL32(250, 204, 21, 255) : IM_COL32(235, 240, 248, 255), statusBuf);
    drawList->AddText(ImVec2(boxMin.x + pad, boxMin.y + pad + lineH), IM_COL32(180, 192, 210, 255), legend);
}

void EditorApplication::drawViewportPanel()
{
    // The graph editor is drawn after this panel. Apply its preview changes on
    // the next frame, before ImGui records an image using the old descriptor.
    if (pendingVisibilityPreviewNodeId_ != 0) {
        const auto* node = renderGraph_.findNode(pendingVisibilityPreviewNodeId_);
        pendingVisibilityPreviewNodeId_ = 0;
        if (node != nullptr) { updateVisibilityPreview(*node); }
    }
    ImGui::Begin("Viewport");

    const auto selectedItem = selectedWorldItem();
    const auto item = selectedItem ? worldItemTransform(*selectedItem) : std::nullopt;
    const auto capabilities = item ? editor::worldItemGizmoCapabilities(*item) : editor::WorldItemGizmoCapabilities{};
    const bool terrainAnchor = scene_.terrainPlacementForObject(selectedSceneObject().entity()) != nullptr;
    const bool canRotate = !terrainAnchor && (!item || capabilities.rotate);
    const bool canScale = !terrainAnchor && (!item || capabilities.scale);
    if ((!canRotate && gizmoOperation_ == GizmoOperation::Rotate) ||
        (!canScale && gizmoOperation_ == GizmoOperation::Scale)) {
        gizmoOperation_ = GizmoOperation::Translate;
    }
    const bool gizmoTransactionActive = inspectorTransformEditing_ ||
        inspectorPropertyEditing_ || gizmoWasUsing_ ||
        ImGuizmo::IsUsingAny();
    ImGui::BeginDisabled(gizmoTransactionActive);
    const auto drawToolButton = [this](const char* label, GizmoOperation operation) {
        const bool selected = !terrainPlacementKind_ && gizmoOperation_ == operation;
        if (selected) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
        }
        if (ImGui::Button(label)) {
            gizmoOperation_ = operation;
            terrainPlacementKind_.reset();
        }
        if (selected) {
            ImGui::PopStyleColor();
        }
    };
    drawToolButton("W Move", GizmoOperation::Translate);
    ImGui::SameLine();
    ImGui::BeginDisabled(!canRotate);
    drawToolButton("E Rotate", GizmoOperation::Rotate);
    if (!canRotate && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("%s", terrainAnchor ? "Terrain anchors align to the surface normal." :
            "An omnidirectional point light without an IES profile has no editable orientation.");
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::BeginDisabled(!canScale);
    drawToolButton("R Scale", GizmoOperation::Scale);
    if (!canScale && ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip("%s", terrainAnchor ? "Terrain placements use the prototype mesh size." :
            "Set a finite light range in the Inspector to scale its influence.");
    }
    ImGui::EndDisabled();
    ImGui::SameLine();
    const bool scaling = gizmoOperation_ == GizmoOperation::Scale;
    ImGui::BeginDisabled(scaling || terrainAnchor);
    if (ImGui::Button(!terrainAnchor && (scaling || gizmoLocal_) ? "Local" : "World")) {
        gizmoLocal_ = !gizmoLocal_;
    }
    ImGui::EndDisabled();
    ImGui::EndDisabled();
    ImGui::SameLine();
    ImGui::Checkbox("Bounds", &gizmoBoundsVisible_);
    ImGui::SetItemTooltip("Show the selected object's bounds or influence volume.");
    ImGui::SameLine();
    ImGui::Checkbox("Snap", &snapEnabled_);
    ImGui::SameLine();
    ImGui::SetNextItemWidth(72.0f * mainScale_);
    float* snapValue = gizmoOperation_ == GizmoOperation::Translate
        ? &translateSnap_
        : (gizmoOperation_ == GizmoOperation::Rotate ? &rotateSnap_ : &scaleSnap_);
    ImGui::DragFloat("##SnapStep", snapValue, 0.05f, 0.001f, 1000.0f, "%.3f");
    ImGui::SameLine();
    const bool adaptiveResolution = viewportView_.adaptiveResolution();
    const std::string resolutionLabel = std::string(adaptiveResolution ? "Render: Auto " : "Render: ") +
        std::to_string(viewportView_.renderWidth(graphExecutor_ != nullptr ? graphExecutor_->width() : 0u)) + "x" +
        std::to_string(viewportView_.renderHeight(graphExecutor_ != nullptr ? graphExecutor_->height() : 0u));
    if (ImGui::Button(resolutionLabel.c_str())) {
        customRenderResolution_[0] = static_cast<int>(viewportView_.renderWidth());
        customRenderResolution_[1] = static_cast<int>(viewportView_.renderHeight());
        ImGui::OpenPopup("Render Resolution");
    }
    ImGui::SetItemTooltip("Auto follows the viewport pixel size. Fixed resolutions keep their aspect ratio. "
        "Save and undo resolution changes in the Render Graph Editor.");
    if (ImGui::BeginPopup("Render Resolution")) {
        const auto saveResolution = [this]() {
            auto properties = renderGraph_.viewProperties();
            properties["renderResolution"] = viewportView_.renderResolutionProperties();
            renderGraph_.setViewProperties(std::move(properties));
            recordRenderGraphEdit();
            ImGui::CloseCurrentPopup();
        };
        const auto applyResolution = [this, &saveResolution](uint32_t width, uint32_t height) {
            if (viewportView_.setRenderResolution(width, height)) { saveResolution(); }
        };
        if (ImGui::Selectable("Auto (Viewport size)", adaptiveResolution)) {
            viewportView_.setAdaptiveResolution(true);
            saveResolution();
        }
        ImGui::Separator();
        struct ResolutionPreset { const char* label; uint32_t width; uint32_t height; };
        constexpr ResolutionPreset presets[] = {
            {"1080P (1920 x 1080)", 1920, 1080},
            {"2K (2560 x 1440)", 2560, 1440},
            {"4K (3840 x 2160)", 3840, 2160},
        };
        for (const auto& preset : presets) {
            if (ImGui::Selectable(preset.label, !adaptiveResolution && viewportView_.renderWidth() == preset.width &&
                    viewportView_.renderHeight() == preset.height)) {
                applyResolution(preset.width, preset.height);
            }
        }
        ImGui::SeparatorText("Custom resolution");
        ImGui::SetNextItemWidth(240.0f * mainScale_);
        ImGui::InputInt2("Width / Height", customRenderResolution_);
        const int limit = static_cast<int>(render::RenderView::kMaxRenderDimension);
        const bool valid = customRenderResolution_[0] > 0 && customRenderResolution_[1] > 0 &&
            customRenderResolution_[0] <= limit && customRenderResolution_[1] <= limit;
        ImGui::TextDisabled("Each dimension: 1 - %d", limit);
        ImGui::BeginDisabled(!valid);
        if (ImGui::Button("Apply")) {
            applyResolution(static_cast<uint32_t>(customRenderResolution_[0]),
                static_cast<uint32_t>(customRenderResolution_[1]));
        }
        ImGui::EndDisabled();
        ImGui::EndPopup();
    }
    drawLumenDebugViews();
    drawSliderDebugControls();
    if (scene_.supportsTerrainPlacement()) {
        const char* label = !terrainPlacementKind_ ? "Place on Terrain" :
            *terrainPlacementKind_ == scene::TerrainPlacementKind::Rock ? "Place Rock" : "Place Vegetation";
        ImGui::SameLine();
        ImGui::BeginDisabled(gizmoTransactionActive);
        if (terrainPlacementKind_) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImGui::GetStyleColorVec4(ImGuiCol_ButtonActive));
        }
        if (ImGui::Button(label)) { ImGui::OpenPopup("Terrain Placement"); }
        if (terrainPlacementKind_) { ImGui::PopStyleColor(); }
        ImGui::SetItemTooltip("Choose an object, then left-click the terrain. Press Escape to return to selection.");
        if (ImGui::BeginPopup("Terrain Placement")) {
            if (ImGui::MenuItem("Select", "Esc", !terrainPlacementKind_)) { terrainPlacementKind_.reset(); }
            if (ImGui::MenuItem("Rock", nullptr, terrainPlacementKind_ == scene::TerrainPlacementKind::Rock)) {
                terrainPlacementKind_ = scene::TerrainPlacementKind::Rock;
            }
            if (ImGui::MenuItem("Vegetation", nullptr, terrainPlacementKind_ == scene::TerrainPlacementKind::Vegetation)) {
                terrainPlacementKind_ = scene::TerrainPlacementKind::Vegetation;
            }
            ImGui::EndPopup();
        }
        ImGui::EndDisabled();
        if (terrainPlacementKind_ && ImGui::IsWindowFocused() && !ImGui::GetIO().WantTextInput &&
            !ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup) && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
            terrainPlacementKind_.reset();
        }
    }
    if (viewportCompileFailed_) {
        ImGui::SameLine();
        if (ImGui::Button("Retry scene load")) { renderGraph_.markDirty(); }
        ImGui::SetItemTooltip("Scene preparation failed. Free GPU memory or adjust settings, then retry. See Console for details.");
    }
    if (auto* charRig = subsystemHost_.get<render::CharacterRigSubsystem>();
        charRig != nullptr && charRig->hasActiveRigForScene(&scene_)) {
        if (pendingAutoPlayControl_) {
            pendingAutoPlayControl_ = false;
            setCharacterPlayControlMode(true, /*snapOverShoulderCamera=*/true);
        }
        ImGui::SameLine();
        const bool wasPlayControl = characterPlayControlMode_;
        if (wasPlayControl) {
            ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.14f, 0.52f, 0.38f, 1.0f));
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, ImVec4(0.18f, 0.62f, 0.45f, 1.0f));
        }
        if (ImGui::Button(wasPlayControl ? "Play Ctrl: ON [Esc]" : "Play Ctrl [F4]")) {
            setCharacterPlayControlMode(!wasPlayControl, /*snapOverShoulderCamera=*/false);
        }
        if (wasPlayControl) {
            ImGui::PopStyleColor(2);
        }
        ImGui::SetItemTooltip(
            "M6.2 Third-Person Character Play Control (WASD/Arrows=Move, Shift=Run, Ctrl=Sprint, C=Strafe Lock, "
            "LMB/RMB Drag=Orbit, SDL3 Gamepad supported, Esc/F4=Exit).");
    } else if (characterPlayControlMode_) {
        characterPlayControlMode_ = false;
    }

    ImVec2 available = ImGui::GetContentRegionAvail();
    available.x = std::max(available.x, 1.0f);
    available.y = std::max(available.y, 1.0f);
    const ImVec2 panelMin = ImGui::GetCursorScreenPos();
    const ImVec2 panelMax(panelMin.x + available.x, panelMin.y + available.y);
    const float panelWidth = panelMax.x - panelMin.x;
    const float panelHeight = panelMax.y - panelMin.y;
    constexpr uint32_t kSmokeTestPreviewSize = 256;
    const ImVec2 framebufferScale = ImGui::GetWindowViewport()->FramebufferScale;
    auto [previewWidth, previewHeight] = constrainedPreviewExtent(
        panelWidth * framebufferScale.x,
        panelHeight * framebufferScale.y,
        smokeTest_ && smokeCleanSnapshotPath_.empty() &&
            !environmentFlagEnabled("METALLIC_SMOKE_TEST_MINIZORAH_SWITCH") &&
            !environmentFlagEnabled("METALLIC_SMOKE_TEST_NSIGHT_CAPTURE")
            ? kSmokeTestPreviewSize : std::numeric_limits<uint32_t>::max(),
        viewportView_);
    if (smokeTest_ && !smokeCleanSnapshotPath_.empty()) {
        previewWidth = 1920u;
        previewHeight = 1080u;
    }
    if (smokeTest_ && environmentFlagEnabled("METALLIC_SMOKE_TEST_MINIZORAH_SWITCH")) {
        previewWidth = 1564;
        previewHeight = 708;
    }
    if (smokeTest_ && environmentFlagEnabled("METALLIC_SMOKE_TEST_ZORAH_FULL_SWITCH")) {
        previewWidth = 1404;
        previewHeight = 674;
    }
    if (fullRoamActive_ && fullRoamWidth_ && fullRoamHeight_) {
        previewWidth = fullRoamWidth_; previewHeight = fullRoamHeight_;
    }
    const bool hasRhiPreview = updateViewportPreview(previewWidth, previewHeight);
    const uint32_t displayWidth = hasRhiPreview && viewportTextureWidth_ > 0
        ? viewportTextureWidth_
        : previewWidth;
    const uint32_t displayHeight = hasRhiPreview && viewportTextureHeight_ > 0
        ? viewportTextureHeight_
        : previewHeight;
    const float previewAspect = (static_cast<float>(displayWidth) / framebufferScale.x) /
        (static_cast<float>(displayHeight) / framebufferScale.y);
    float imageWidth = panelWidth;
    float imageHeight = imageWidth / previewAspect;
    if (imageHeight > panelHeight) {
        imageHeight = panelHeight;
        imageWidth = imageHeight * previewAspect;
    }
    const ImVec2 min(
        panelMin.x + (panelWidth - imageWidth) * 0.5f,
        panelMin.y + (panelHeight - imageHeight) * 0.5f);
    const ImVec2 max(min.x + imageWidth, min.y + imageHeight);
    if (gizmoSmokeInput_) { gizmoSmokeInput_->viewportImage = std::array{min.x, min.y, max.x, max.y}; }
    const float width = max.x - min.x;
    const float height = max.y - min.y;
    const auto* sceneStreamer = subsystemHost_.get<render::StreamerSubsystem>();
    const auto streamReadiness = sceneStreamer ? sceneStreamer->sceneReadiness() : render::StreamSceneReadiness{};
    const bool loadingStream = !streamReadiness.ready;
    const bool loadingScene = pendingSceneLoad_.valid() || pendingSceneResourcePreparation_ || loadingStream;
    const bool previewMatchesRequestedExtent = hasRhiPreview &&
        graphExecutor_->width() == previewWidth && graphExecutor_->height() == previewHeight;
    const bool popupOpen = ImGui::IsPopupOpen("", ImGuiPopupFlags_AnyPopup);
    viewportInteractionEnabled_ = previewMatchesRequestedExtent && !loadingScene && !popupOpen && !fullRoamActive_;
    const ImVec2 mouse = ImGui::GetIO().MousePos;
    const bool mouseInsideImage = mouse.x >= min.x && mouse.x < max.x &&
        mouse.y >= min.y && mouse.y < max.y;
    viewportHovered_ = viewportInteractionEnabled_ && mouseInsideImage &&
        ImGui::IsWindowHovered();

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    drawList->PushClipRect(panelMin, panelMax, true);
    drawList->AddRectFilled(panelMin, panelMax, IM_COL32(12, 14, 18, 255));
    drawList->AddRectFilled(min, max, IM_COL32(16, 18, 22, 255));

    if (hasRhiPreview) {
        const auto* preview = graphExecutor_->outputResource(activePreviewOutput_.empty()
            ? renderGraph_.firstOutputName() : activePreviewOutput_);
        const bool scRgbImage = preview && preview->colorEncoding == render::DisplayColorEncoding::scRGB;
        if (scRgbImage) {
            imguiBackend_.beginScRgbImage(*drawList, ImGui::GetWindowViewport());
        }
        drawList->AddImage(
            static_cast<ImTextureID>(viewportDescriptor_),
            min,
            max,
            ImVec2(0.0f, 0.0f),
            ImVec2(1.0f, 1.0f));
        if (scRgbImage) { drawList->AddCallback(ImDrawCallback_ResetRenderState, nullptr); }
    } else {
        const float gridStep = 32.0f * mainScale_;
        for (float x = min.x; x < max.x; x += gridStep) {
            drawList->AddLine(ImVec2(x, min.y), ImVec2(x, max.y), IM_COL32(32, 37, 45, 255));
        }
        for (float y = min.y; y < max.y; y += gridStep) {
            drawList->AddLine(ImVec2(min.x, y), ImVec2(max.x, y), IM_COL32(32, 37, 45, 255));
        }

        const ImVec2 center(min.x + width * 0.5f, min.y + height * 0.52f);
        const float radius = std::max(std::min(width, height) * 0.28f, 24.0f * mainScale_);
        const ImVec2 p0(center.x, center.y - radius);
        const ImVec2 p1(center.x - radius * 0.9f, center.y + radius * 0.72f);
        const ImVec2 p2(center.x + radius * 0.9f, center.y + radius * 0.72f);

        drawList->AddTriangleFilled(p0, p1, p2, IM_COL32(71, 140, 255, 255));
        drawList->AddTriangle(p0, p1, p2, IM_COL32(225, 237, 255, 255), 2.0f * mainScale_);
    }

    drawList->AddRect(min, max, IM_COL32(58, 67, 80, 255));
    const bool sliderCapturingMouse = hasRhiPreview && drawSliderDebugOverlay(min, max);
    if (!hasRhiPreview) { sliderDragNodeId_ = 0; }

    ImGui::Dummy(available);
    viewportHovered_ = !sliderCapturingMouse && viewportInteractionEnabled_ && mouseInsideImage &&
        ImGui::IsItemHovered();
    if (!sliderCapturingMouse) {
        if (characterPlayControlMode_) {
            handleCharacterPlayControlInput(min, max);
            drawCharacterMotionTrajectoryOverlay(min, max);
        } else {
            // Use the same camera for the overlays and the render graph later in this frame.
            handleViewportCameraControls(min, max);
            drawCharacterMotionTrajectoryOverlay(min, max);
            if (terrainPlacementKind_) {
                viewportHoveredObject_ = scene::kNullSceneEntity;
                viewportGizmoCapturingMouse_ = false;
                if (viewportHovered_ && viewportCameraDragButton_ == kNoViewportCameraDragButton) {
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                }
            } else {
                drawViewportObjectHandles(min, max);
                drawViewportGizmo(min, max);
                drawViewportGizmoBounds(min, max);
            }
        }
    }
    if (hasRhiPreview) {
        updateLumenProbeTraceCursor(min, max);
        drawLumenBudgetStatsOverlay(min, max);
    }

    if (loadingScene) {
        // Continue executing the graph and collecting feedback behind a loading
        // surface until every primitive has a complete fallback representation.
        if (loadingStream) { drawList->AddRectFilled(min, max, IM_COL32(16, 18, 22, 255)); }
        const scene::SceneLoadProgress progress = loadingStream ? scene::SceneLoadProgress{} :
            pendingSceneResourcePreparation_ ? pendingSceneResourceProgress_ : pendingSceneLoad_.progress();
        const float panelWidth = std::min(width * 0.70f, 520.0f * mainScale_);
        const float panelHeight = 72.0f * mainScale_;
        const ImVec2 panelMin(
            min.x + (width - panelWidth) * 0.5f,
            min.y + 24.0f * mainScale_);
        const ImVec2 panelMax(panelMin.x + panelWidth, panelMin.y + panelHeight);
        drawList->AddRectFilled(panelMin, panelMax, IM_COL32(10, 12, 16, 220), 5.0f * mainScale_);
        drawList->AddRect(panelMin, panelMax, IM_COL32(100, 115, 138, 255), 5.0f * mainScale_);
        const std::string label = loadingStream ? "Preparing scene - " +
            std::to_string(static_cast<uint32_t>(streamReadiness.fraction() * 100.f)) + "%" :
            std::string("Loading scene - ") + scene::sceneLoadPhaseName(progress.phase);
        drawList->AddText(
            ImVec2(panelMin.x + 12.0f * mainScale_, panelMin.y + 10.0f * mainScale_),
            IM_COL32(235, 238, 242, 255),
            label.c_str());
        const ImVec2 barMin(
            panelMin.x + 12.0f * mainScale_,
            panelMin.y + 42.0f * mainScale_);
        const ImVec2 barMax(
            panelMax.x - 12.0f * mainScale_,
            panelMin.y + 58.0f * mainScale_);
        drawList->AddRectFilled(barMin, barMax, IM_COL32(35, 40, 48, 255), 3.0f * mainScale_);
        const ImVec2 fillMax(
            barMin.x + (barMax.x - barMin.x) * scene::clampSceneLoadFraction(
                loadingStream ? streamReadiness.fraction() : progress.fraction),
            barMax.y);
        drawList->AddRectFilled(barMin, fillMax, IM_COL32(71, 140, 255, 255), 3.0f * mainScale_);
    }
    drawList->PopClipRect();

    const ImGuiIO& io = ImGui::GetIO();
    const bool cameraGestureActive =
        viewportCameraDragButton_ != kNoViewportCameraDragButton ||
        ImGui::IsMouseDown(ImGuiMouseButton_Right) ||
        ImGui::IsMouseDown(ImGuiMouseButton_Middle) ||
        (io.KeyAlt && ImGui::IsMouseDown(ImGuiMouseButton_Left));
    const bool transformEditing = gizmoWasUsing_ || inspectorTransformEditing_ ||
        inspectorPropertyEditing_ || ImGuizmo::IsUsingAny();
    if (viewportHovered_ && !io.WantTextInput && !io.KeyCtrl && !io.KeyAlt &&
        !cameraGestureActive && !transformEditing) {
        if (ImGui::IsKeyPressed(ImGuiKey_F4, false)) {
            if (auto* charRig = subsystemHost_.get<render::CharacterRigSubsystem>();
                charRig != nullptr && charRig->hasActiveRigForScene(&scene_)) {
                setCharacterPlayControlMode(!characterPlayControlMode_);
            }
        } else if (!characterPlayControlMode_) {
            if (ImGui::IsKeyPressed(ImGuiKey_W, false)) {
                gizmoOperation_ = GizmoOperation::Translate;
                terrainPlacementKind_.reset();
            } else if (canRotate && ImGui::IsKeyPressed(ImGuiKey_E, false)) {
                gizmoOperation_ = GizmoOperation::Rotate;
                terrainPlacementKind_.reset();
            } else if (canScale && ImGui::IsKeyPressed(ImGuiKey_R, false)) {
                gizmoOperation_ = GizmoOperation::Scale;
                terrainPlacementKind_.reset();
            } else if (!scaling && !terrainAnchor && ImGui::IsKeyPressed(ImGuiKey_X, false)) {
                gizmoLocal_ = !gizmoLocal_;
            }
        }
    }
    if (!sliderCapturingMouse && !characterPlayControlMode_) {
        selectViewportObject(min, max);
    }

    ImGui::End();
}

void EditorApplication::handleViewportCameraControls(const ImVec2& min, const ImVec2& max)
{
    if (!viewportInteractionEnabled_) {
        viewportCameraDragButton_ = kNoViewportCameraDragButton;
        return;
    }

    const ImVec2 size(max.x - min.x, max.y - min.y);
    ImGuiIO& io = ImGui::GetIO();
    const bool hovered = viewportHovered_;
    const bool gizmoDragging = gizmoWasUsing_ || ImGuizmo::IsUsingAny();
    const bool alt = ImGui::IsKeyDown(ImGuiKey_LeftAlt) || ImGui::IsKeyDown(ImGuiKey_RightAlt);

    if (hovered && !gizmoDragging) {
        if (alt && ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
            viewportCameraDragButton_ = ImGuiMouseButton_Left;
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Right)) {
            viewportCameraDragButton_ = ImGuiMouseButton_Right;
        } else if (ImGui::IsMouseClicked(ImGuiMouseButton_Middle)) {
            viewportCameraDragButton_ = ImGuiMouseButton_Middle;
        }
    }

    if (viewportCameraDragButton_ != kNoViewportCameraDragButton &&
        !ImGui::IsMouseDown(viewportCameraDragButton_)) {
        viewportCameraDragButton_ = kNoViewportCameraDragButton;
    }

    render::RenderGraphProperties properties = viewportCameraProperties();
    ensureCameraProperties(properties, scene_.bounds());
    render::RenderGraphProperties& camera = properties["camera"];
    bool changed = false;

    if (!gizmoDragging && io.MouseWheel != 0.0f) {
        if (viewportCameraDragButton_ == ImGuiMouseButton_Right) {
            viewportCameraSpeed_ = std::clamp(
                viewportCameraSpeed_ * std::pow(kViewportCameraWheelSpeedStep, io.MouseWheel),
                kMinViewportCameraSpeed,
                kMaxViewportCameraSpeed);
            ImGui::SetTooltip("Camera speed: %.2fx", viewportCameraSpeed_);
        } else if (hovered) {
            changed = dollyCamera(io.MouseWheel, camera) || changed;
        }
    }

    if (viewportCameraDragButton_ == ImGuiMouseButton_Right && !io.WantTextInput) {
        if (!alt) {
            const bool shift = ImGui::IsKeyDown(ImGuiKey_LeftShift) || ImGui::IsKeyDown(ImGuiKey_RightShift);
            const bool ctrl = ImGui::IsKeyDown(ImGuiKey_LeftCtrl) || ImGui::IsKeyDown(ImGuiKey_RightCtrl);
            float speedMultiplier = viewportCameraSpeed_;
            if (shift) {
                speedMultiplier *= kFastCameraMoveMultiplier;
            }
            if (ctrl) {
                speedMultiplier *= kSlowCameraMoveMultiplier;
            }

            const CameraFrame frame = cameraFrameFrom(camera);
            const float baseSpeed = std::max(frame.distance, 0.1f) * kKeyboardMoveRate * speedMultiplier;
            const float step = baseSpeed * std::max(io.DeltaTime, 0.0f);
            float forwardAmount = 0.0f;
            float rightAmount = 0.0f;
            if (ImGui::IsKeyDown(ImGuiKey_W)) {
                forwardAmount += step;
            }
            if (ImGui::IsKeyDown(ImGuiKey_S)) {
                forwardAmount -= step;
            }
            if (ImGui::IsKeyDown(ImGuiKey_D)) {
                rightAmount += step;
            }
            if (ImGui::IsKeyDown(ImGuiKey_A)) {
                rightAmount -= step;
            }
            changed = keyboardMoveCamera(rightAmount, forwardAmount, camera) || changed;
        }
    }

    if (viewportCameraDragButton_ != kNoViewportCameraDragButton) {
        const ImVec2 delta = io.MouseDelta;
        if (delta.x != 0.0f || delta.y != 0.0f) {
            if (viewportCameraDragButton_ == ImGuiMouseButton_Left) {
                float eye[3] = {};
                float center[3] = {};
                float up[3] = {};
                readVec3Property(camera, "eye", eye);
                readVec3Property(camera, "center", center);
                readVec3Property(camera, "up", up);
                if (orbitCamera(delta.x, delta.y, size.x, size.y, eye, center, up)) {
                    storeVec3Property(camera, "eye", eye);
                    storeVec3Property(camera, "up", up);
                    changed = true;
                }
            } else if (viewportCameraDragButton_ == ImGuiMouseButton_Right) {
                float eye[3] = {};
                float center[3] = {};
                float up[3] = {};
                readVec3Property(camera, "eye", eye);
                readVec3Property(camera, "center", center);
                readVec3Property(camera, "up", up);
                if (orbitCamera(delta.x, delta.y, size.x, size.y, center, eye, up)) {
                    storeVec3Property(camera, "center", center);
                    storeVec3Property(camera, "up", up);
                    changed = true;
                }
            } else if (viewportCameraDragButton_ == ImGuiMouseButton_Middle) {
                const float renderWidth = static_cast<float>(viewportView_.renderWidth(viewportTextureWidth_));
                const float renderHeight = static_cast<float>(viewportView_.renderHeight(viewportTextureHeight_));
                changed = panCamera(delta.x * renderWidth / std::max(size.x, 1.0f),
                    delta.y * renderHeight / std::max(size.y, 1.0f), renderWidth, renderHeight, camera) || changed;
            }
        }
        ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeAll);
    }

    if (changed) {
        applyViewportCameraProperties(std::move(properties), "Updated render camera from viewport", true);
    }
}

void EditorApplication::setCharacterPlayControlMode(bool enabled, bool snapOverShoulderCamera)
{
    auto* rig = subsystemHost_.get<render::CharacterRigSubsystem>();
    if (enabled && (rig == nullptr || !rig->hasActiveRigForScene(&scene_))) {
        characterPlayControlMode_ = false;
        return;
    }
    characterPlayControlMode_ = enabled;
    if (rig == nullptr) {
        return;
    }
    if (enabled) {
        if (rig->controls().motionControlMode == render::CharacterMotionControlMode::Off ||
            rig->controls().motionControlMode == render::CharacterMotionControlMode::AutoTrajectoryDemo) {
            rig->setMotionControlMode(render::CharacterMotionControlMode::ThirdPersonPlay, /*resetPose=*/false);
        }
        if (snapOverShoulderCamera) {
            characterCameraControls_.activePreset = render::CharacterCameraPreset::FullBodyFront;
            characterCameraControls_.focalLengthMm = 38.0f;
            characterCameraControls_.orbitAzimuthOffsetDeg = 165.0f;
            characterCameraControls_.orbitElevationOffsetDeg = 8.0f;
            characterCameraControls_.distanceScale = 1.05f;
        }
        characterCameraControls_.followCharacterRoot = true;
        characterCameraControls_.followCharacterHeading = false;
        characterCameraControls_.turntableEnabled = false;
        applyCharacterCameraControls(/*cameraCut=*/snapOverShoulderCamera);
        playControlSmoothedKbXZ_ = float2(0.0f, 0.0f);
        sceneStatus_ = "Entered M6.2 Character Play Control (WASD/Gamepad=Move, Shift=Run, C=Strafe, LMB/RMB Drag=Orbit, Esc=Exit).";
    } else {
        playControlSmoothedKbXZ_ = float2(0.0f, 0.0f);
        rig->clearMotionControlLiveInput();
        sceneStatus_ = "Exited Character Play Control mode.";
    }
    viewportPreviewNeedsRender_ = true;
}

void EditorApplication::handleCharacterPlayControlInput(const ImVec2& min, const ImVec2& max)
{
    auto* rig = subsystemHost_.get<render::CharacterRigSubsystem>();
    if (rig == nullptr || !rig->hasActiveRigForScene(&scene_)) {
        characterPlayControlMode_ = false;
        return;
    }

    ImGuiIO& io = ImGui::GetIO();
    const float dt = std::clamp(io.DeltaTime, 1.0f / 240.0f, 0.1f);
    if (!io.WantTextInput && ImGui::IsKeyPressed(ImGuiKey_Escape, false)) {
        setCharacterPlayControlMode(false);
        return;
    }

    // 1. Auto-detect / maintain native SDL3 Gamepad connection (hot-plug safe)
    if (characterControlGamepad_ != nullptr && !SDL_GamepadConnected(characterControlGamepad_)) {
        SDL_CloseGamepad(characterControlGamepad_);
        characterControlGamepad_ = nullptr;
    }
    if (characterControlGamepad_ == nullptr) {
        int gpCount = 0;
        if (SDL_JoystickID* ids = SDL_GetGamepads(&gpCount); ids != nullptr) {
            if (gpCount > 0) {
                characterControlGamepad_ = SDL_OpenGamepad(ids[0]);
            }
            SDL_free(ids);
        }
    }
    const bool gpConnected = (characterControlGamepad_ != nullptr);

    // 2. Orbit camera with Mouse Drag (LMB / RMB in viewport) OR Gamepad Right Stick, zoom with wheel
    bool camChanged = false;
    const bool dragOrbit = viewportHovered_ && (ImGui::IsMouseDown(ImGuiMouseButton_Left) || ImGui::IsMouseDown(ImGuiMouseButton_Right));
    if (dragOrbit && (std::abs(io.MouseDelta.x) > 0.01f || std::abs(io.MouseDelta.y) > 0.01f)) {
        characterCameraControls_.orbitAzimuthOffsetDeg = render::wrapAngleDeg180(
            characterCameraControls_.orbitAzimuthOffsetDeg - io.MouseDelta.x * 0.28f);
        characterCameraControls_.orbitElevationOffsetDeg = std::clamp(
            characterCameraControls_.orbitElevationOffsetDeg + io.MouseDelta.y * 0.20f, -20.0f, 52.0f);
        camChanged = true;
    }
    if (viewportHovered_ && std::abs(io.MouseWheel) > 1e-4f) {
        characterCameraControls_.distanceScale = std::clamp(
            characterCameraControls_.distanceScale * std::pow(0.90f, io.MouseWheel), 0.55f, 2.20f);
        camChanged = true;
    }

    float gpMoveX = 0.0f, gpMoveY = 0.0f;
    bool gpSprint = false;
    bool gpStrafe = false;
    if (gpConnected) {
        auto readAxis = [&](SDL_GamepadAxis axis) -> float {
            const float v = static_cast<float>(SDL_GetGamepadAxis(characterControlGamepad_, axis)) / 32767.0f;
            return std::clamp(v, -1.0f, 1.0f);
        };
        const float lx = readAxis(SDL_GAMEPAD_AXIS_LEFTX);
        const float ly = -readAxis(SDL_GAMEPAD_AXIS_LEFTY); // Up on stick = +forward
        const float lMag = std::hypot(lx, ly);
        if (lMag > 0.14f) {
            const float norm = std::clamp((lMag - 0.14f) / 0.86f, 0.0f, 1.0f);
            gpMoveX = (lx / lMag) * norm;
            gpMoveY = (ly / lMag) * norm;
        }
        const float rx = readAxis(SDL_GAMEPAD_AXIS_RIGHTX);
        const float ry = readAxis(SDL_GAMEPAD_AXIS_RIGHTY);
        if (std::hypot(rx, ry) > 0.16f) {
            characterCameraControls_.orbitAzimuthOffsetDeg = render::wrapAngleDeg180(
                characterCameraControls_.orbitAzimuthOffsetDeg - rx * 135.0f * dt);
            characterCameraControls_.orbitElevationOffsetDeg = std::clamp(
                characterCameraControls_.orbitElevationOffsetDeg + ry * 85.0f * dt, -20.0f, 52.0f);
            camChanged = true;
        }
        gpSprint = SDL_GetGamepadButton(characterControlGamepad_, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER) ||
            SDL_GetGamepadButton(characterControlGamepad_, SDL_GAMEPAD_BUTTON_LEFT_STICK);
        gpStrafe = readAxis(SDL_GAMEPAD_AXIS_LEFT_TRIGGER) > 0.35f;
    }

    if (camChanged) {
        characterCameraControls_.followCharacterRoot = true;
        applyCharacterCameraControls(/*cameraCut=*/false);
    }

    // 3. Keyboard WASD / Arrow movement + Shift Run / Ctrl Sprint / C Strafe Lock-On
    // Note: RMB drag is strictly reserved for smooth camera orbiting (never hijacks Strafe or resets locomotion!)
    float kbRight = 0.0f;
    float kbFwd = 0.0f;
    bool kbRun = false;
    bool kbSprint = false;
    bool kbStrafe = false;
    if (!io.WantTextInput) {
        if (ImGui::IsKeyDown(ImGuiKey_W) || ImGui::IsKeyDown(ImGuiKey_UpArrow))    { kbFwd += 1.0f; }
        if (ImGui::IsKeyDown(ImGuiKey_S) || ImGui::IsKeyDown(ImGuiKey_DownArrow))  { kbFwd -= 1.0f; }
        if (ImGui::IsKeyDown(ImGuiKey_D) || ImGui::IsKeyDown(ImGuiKey_RightArrow)) { kbRight += 1.0f; }
        if (ImGui::IsKeyDown(ImGuiKey_A) || ImGui::IsKeyDown(ImGuiKey_LeftArrow))  { kbRight -= 1.0f; }
        kbRun = ImGui::IsKeyDown(ImGuiKey_LeftShift) || ImGui::IsKeyDown(ImGuiKey_RightShift);
        kbSprint = kbRun && (ImGui::IsKeyDown(ImGuiKey_LeftCtrl) || ImGui::IsKeyDown(ImGuiKey_RightCtrl));
        kbStrafe = ImGui::IsKeyDown(ImGuiKey_C);
    }

    // Responsive asymmetric keyboard WASD filter:
    // - Crisp 25ms start-from-rest & stop braking (instant tap response, zero sluggishness!)
    // - Smooth 65ms direction filtering while already moving (absorbs uneven W+D diagonal release edges!)
    const float kbRawMag = std::hypot(kbRight, kbFwd);
    const float kbPrevMag = std::hypot(playControlSmoothedKbXZ_.x, playControlSmoothedKbXZ_.y);
    const float2 kbTargetXZ = (kbRawMag > 1.0f)
        ? float2(kbRight / kbRawMag, kbFwd / kbRawMag)
        : float2(kbRight, kbFwd);
    const float kbTau = (kbRawMag > 0.05f && kbPrevMag > 0.25f) ? 0.065f : 0.025f;
    const float kbAlpha = 1.0f - std::exp(-dt / kbTau);
    playControlSmoothedKbXZ_ = playControlSmoothedKbXZ_ + (kbTargetXZ - playControlSmoothedKbXZ_) * kbAlpha;
    if (kbRawMag < 0.01f && std::hypot(playControlSmoothedKbXZ_.x, playControlSmoothedKbXZ_.y) < 0.04f) {
        playControlSmoothedKbXZ_ = float2(0.0f, 0.0f);
    }

    const bool useKbInput = (kbRawMag > 0.05f) ||
        (std::hypot(playControlSmoothedKbXZ_.x, playControlSmoothedKbXZ_.y) > 0.04f && std::hypot(gpMoveX, gpMoveY) < 0.05f);
    float moveRight = useKbInput ? playControlSmoothedKbXZ_.x : gpMoveX;
    float moveFwd = useKbInput ? playControlSmoothedKbXZ_.y : gpMoveY;
    const float mag = std::hypot(moveRight, moveFwd);
    if (mag > 1.0f) {
        moveRight /= mag;
        moveFwd /= mag;
    }

    // 4. Project camera-relative input onto world XZ plane using live viewport camera basis
    render::RenderGraphProperties properties = viewportCameraProperties();
    ensureCameraProperties(properties, scene_.bounds());
    const render::RenderGraphProperties& camera = properties["camera"];
    float eye[3] = {0.0f, 1.5f, 3.0f};
    float center[3] = {0.0f, 1.0f, 0.0f};
    readVec3Property(camera, "eye", eye);
    readVec3Property(camera, "center", center);
    float3 camFwd(center[0] - eye[0], 0.0f, center[2] - eye[2]);
    const float fwdLen = std::hypot(camFwd.x, camFwd.z);
    if (fwdLen > 1e-4f) {
        camFwd.x /= fwdLen;
        camFwd.z /= fwdLen;
    } else {
        camFwd = float3(0.0f, 0.0f, -1.0f);
    }
    // Right-handed Y-up: camRight = cross(camFwd, +Y) = (-camFwd.z, 0, camFwd.x)
    const float3 camRight(-camFwd.z, 0.0f, camFwd.x);
    const float2 worldMoveXZ(
        camFwd.x * moveFwd + camRight.x * moveRight,
        camFwd.z * moveFwd + camRight.z * moveRight);
    const float camYawDeg = std::atan2(camFwd.x, camFwd.z) * (180.0f / 3.14159265f);

    const bool strafeActive = kbStrafe || gpStrafe ||
        (rig->controls().motionControlMode == render::CharacterMotionControlMode::StrafeLockOn);
    if (strafeActive && rig->controls().motionControlMode == render::CharacterMotionControlMode::ThirdPersonPlay) {
        rig->controls().motionControlMode = render::CharacterMotionControlMode::StrafeLockOn;
    } else if (!kbStrafe && !gpStrafe &&
               rig->controls().motionControlMode == render::CharacterMotionControlMode::StrafeLockOn &&
               characterPlayControlMode_) {
        rig->controls().motionControlMode = render::CharacterMotionControlMode::ThirdPersonPlay;
    }

    render::CharacterMotionGait reqGait = render::CharacterMotionGait::Idle;
    if (mag > 0.05f) {
        if (kbSprint || gpSprint) {
            reqGait = render::CharacterMotionGait::Sprint;
        } else if (kbRun || (gpConnected && mag > 0.78f)) {
            reqGait = render::CharacterMotionGait::Run;
        } else {
            reqGait = render::CharacterMotionGait::Walk;
        }
    }

    rig->setMotionControlLiveInput(worldMoveXZ, camYawDeg, strafeActive, reqGait, gpConnected);
    viewportPreviewNeedsRender_ = true;
    (void)min;
    (void)max;
}

void EditorApplication::drawCharacterMotionTrajectoryOverlay(const ImVec2& min, const ImVec2& max)
{
    const auto* rig = subsystemHost_.get<render::CharacterRigSubsystem>();
    if (rig == nullptr || !rig->hasActiveRigForScene(&scene_)) {
        return;
    }
    const auto& ctrl = rig->controls();
    if (!ctrl.motionControlDebugTrajectory && !characterPlayControlMode_) {
        return;
    }
    const render::CharacterRigStatus st = rig->status();
    if (!st.motionControlActive && !characterPlayControlMode_) {
        return;
    }

    ImDrawList* drawList = ImGui::GetWindowDrawList();
    if (drawList == nullptr) {
        return;
    }

    if (ctrl.motionControlDebugTrajectory && (max.x - min.x) > 1.0f && (max.y - min.y) > 1.0f) {
        render::RenderGraphProperties properties = viewportCameraProperties();
        ensureCameraProperties(properties, scene_.bounds());
        const ViewportCameraMatrices matrices = viewportCameraMatrices(properties["camera"], max.x - min.x, max.y - min.y);
        {
            const float lift = 0.015f;
            // 1. Draw cyan Simulation Bone ground ring (radius = 0.24 m)
            const float3 simP = st.simBoneWorldPos + float3(0.0f, lift, 0.0f);
            constexpr int kSegs = 20;
            constexpr float kRingR = 0.24f;
            ImVec2 prevPt{};
            bool hasPrev = false;
            for (int i = 0; i <= kSegs; ++i) {
                const float ang = (2.0f * 3.14159265f * static_cast<float>(i)) / static_cast<float>(kSegs);
                const float3 ringW(simP.x + std::cos(ang) * kRingR, simP.y, simP.z + std::sin(ang) * kRingR);
                ImVec2 scr{};
                if (projectWorldToViewport(ringW, matrices, min, max, scr)) {
                    if (hasPrev) {
                        drawList->AddLine(prevPt, scr, IM_COL32(72, 232, 255, 210), 2.0f * mainScale_);
                    }
                    prevPt = scr;
                    hasPrev = true;
                } else {
                    hasPrev = false;
                }
            }

            // 2. Draw predicted future trajectory spline (+0.20s -> +0.40s -> +0.60s) with facing arrows
            std::array<float3, 4> trajPts = {
                simP,
                st.predictedTrajectoryWorldPos[0] + float3(0.0f, lift, 0.0f),
                st.predictedTrajectoryWorldPos[1] + float3(0.0f, lift, 0.0f),
                st.predictedTrajectoryWorldPos[2] + float3(0.0f, lift, 0.0f),
            };
            static constexpr ImU32 kNodeColors[3] = {
                IM_COL32(82, 245, 165, 245),
                IM_COL32(72, 215, 255, 245),
                IM_COL32(255, 198, 86, 245),
            };
            static constexpr const char* kNodeTags[3] = {"+0.2s", "+0.4s", "+0.6s"};

            for (size_t i = 0u; i < 3u; ++i) {
                ImVec2 sA{}, sB{};
                if (projectWorldToViewport(trajPts[i], matrices, min, max, sA) &&
                    projectWorldToViewport(trajPts[i + 1u], matrices, min, max, sB)) {
                    drawList->AddLine(sA, sB, kNodeColors[i], 3.0f * mainScale_);
                    drawList->AddCircleFilled(sB, 5.0f * mainScale_, kNodeColors[i]);
                    // Facing direction tick at each horizon node
                    const float yawR = st.predictedTrajectoryYawDeg[i] * (3.14159265f / 180.0f);
                    const float3 tipW = trajPts[i + 1u] + float3(std::sin(yawR) * 0.20f, 0.0f, std::cos(yawR) * 0.20f);
                    ImVec2 sTip{};
                    if (projectWorldToViewport(tipW, matrices, min, max, sTip)) {
                        drawList->AddLine(sB, sTip, IM_COL32(255, 255, 255, 220), 1.8f * mainScale_);
                    }
                    drawList->AddText(ImVec2(sB.x + 7.0f * mainScale_, sB.y - 8.0f * mainScale_), kNodeColors[i], kNodeTags[i]);
                }
            }
        }
    }

    // 3. Compact translucent top-left HUD pill
    const float hudPad = 10.0f * mainScale_;
    const ImVec2 hudMin(min.x + hudPad, min.y + hudPad);
    char line1[192];
    char line2[192];
    const float simSpd = std::hypot(st.simBoneWorldVel.x, st.simBoneWorldVel.z);
    std::snprintf(line1, sizeof(line1), "%s | %s (%.2f m/s) | Lag: %.1fmm | DeadBlend: %s (%u cuts)",
        characterPlayControlMode_ ? "PLAY CTRL" : "M6.2 TRAJECTORY",
        render::characterMotionGaitLabel(st.motionControlGait),
        simSpd,
        st.simToRootLagMm,
        ctrl.deadBlendingEnabled ? (st.deadBlendingActive ? "ACTIVE" : "READY") : "OFF",
        st.deadBlendCutCount);
    if (st.motionBackendKind == render::CharacterMotionBackendKind::LearnedMotionMatching && st.lmmModelLoaded) {
        std::snprintf(line2, sizeof(line2), "LMM (%.2fMiB): Decomp %.0fus Step %.0fus Proj %.0fus | %s",
            static_cast<double>(st.lmmTotalWeightBytes) / (1024.0 * 1024.0),
            st.lmmLastDecompUs,
            st.lmmLastStepperUs,
            st.lmmLastProjectorUs,
            characterPlayControlMode_ ? "WASD | Shift Run | C Strafe | Esc Exit" : "F4 Play");
    } else if (st.motionBackendKind == render::CharacterMotionBackendKind::ClassicMotionMatching && st.motionDbLoaded) {
        std::snprintf(line2, sizeof(line2), "MM: %s @ %.2fs (Prune %.0f%%, %.1fus) | %s",
            st.motionMatchedClipName.empty() ? "-" : st.motionMatchedClipName.c_str(),
            st.motionMatchedClipTimeSec,
            st.motionLastPrunedPct,
            st.motionLastSearchUs,
            characterPlayControlMode_ ? "WASD | Shift Run | C Strafe | Esc Exit" : "F4 Play");
    } else {
        std::snprintf(line2, sizeof(line2), "Backend: %s | %s",
            st.motionSynthesisBackendName.c_str(),
            characterPlayControlMode_ ? "WASD Move | Shift Run | C Strafe | Drag Orbit | Esc Exit" : "Press F4 for WASD/Gamepad Play");
    }
    const ImVec2 t1 = ImGui::CalcTextSize(line1);
    const ImVec2 t2 = ImGui::CalcTextSize(line2);
    const ImVec2 hudMax(
        hudMin.x + std::max(t1.x, t2.x) + 18.0f * mainScale_,
        hudMin.y + t1.y + t2.y + 18.0f * mainScale_);
    drawList->AddRectFilled(hudMin, hudMax, IM_COL32(12, 16, 24, 205), 6.0f * mainScale_);
    drawList->AddRect(hudMin, hudMax,
        characterPlayControlMode_ ? IM_COL32(72, 232, 175, 220) : IM_COL32(84, 156, 224, 190), 6.0f * mainScale_);
    drawList->AddText(ImVec2(hudMin.x + 9.0f * mainScale_, hudMin.y + 6.0f * mainScale_), IM_COL32(130, 248, 210, 255), line1);
    drawList->AddText(ImVec2(hudMin.x + 9.0f * mainScale_, hudMin.y + 10.0f * mainScale_ + t1.y), IM_COL32(205, 215, 228, 235), line2);
}

bool EditorApplication::updateViewportPreview(uint32_t width, uint32_t height)
{
    if (device_ == nullptr || graphExecutor_ == nullptr || !imguiRendererInitialized_) {
        return false;
    }
    if ((pendingSceneLoad_.valid() || pendingSceneResourcePreparation_) &&
        !scene_.valid() && !viewportPreviewValid_) {
        return false;
    }

    const uint64_t realtimeGIScene = render::detail::usesSceneRealtimeGI(renderGraph_) &&
        device_->capabilities().shaderStorageImageExtendedFormats ?
        render::detail::realtimeGISceneIdentity(renderWorld_.scene(), renderWorld_,
            render::detail::sceneRealtimeGIAllowsPhysicalAtmosphere(renderGraph_)) : 0;
    if (realtimeGIScene != viewportRealtimeGIScene_) {
        viewportCompileFailed_ = false;
        viewportRealtimeGIScene_ = realtimeGIScene;
    }
    if (realtimeGIScene == 0 && render::detail::hasSceneRealtimeGIRoute(renderGraph_) &&
        render::detail::isRealtimeGIOutput(activePreviewOutput_)) {
        activePreviewOutput_ = renderGraph_.presentationOutputName();
        copyToBuffer(activePreviewOutput_, previewOutputBuffer_, sizeof(previewOutputBuffer_));
        viewportPreviewValid_ = false;
    }

    if (!activePreviewOutput_.empty() &&
        findRenderGraphNodeForOutput(renderGraph_, activePreviewOutput_) == nullptr) {
        activePreviewOutput_ = renderGraph_.firstOutputName();
        copyToBuffer(activePreviewOutput_, previewOutputBuffer_, sizeof(previewOutputBuffer_));
        viewportPreviewValid_ = false;
    }
    const std::string previewOutput = activePreviewOutput_.empty()
        ? renderGraph_.firstOutputName()
        : activePreviewOutput_;
    if (previewOutput.empty()) {
        renderGraphStatus_ = "No active preview output";
        return false;
    }

    // Consume a failed compile request once. New graph/settings/output/extent
    // requests (or explicit retry) can try again without an allocation storm.
    if (viewportCompileFailed_ && !renderGraph_.dirty() &&
        failedPreviewWidth_ == width && failedPreviewHeight_ == height &&
        failedPreviewOutput_ == previewOutput) {
        return false;
    }
    viewportCompileFailed_ = false;

    // Diagnostic raster outputs bypass temporal reconstruction. Apply their
    // sampling policy to the global View before any pass records this frame.
    // This also covers manual output selection and preserves the saved DLSS setting.
    const auto* previewNode = findRenderGraphNodeForOutput(renderGraph_, previewOutput);
    const bool rawVisibilityPreview = previewNode != nullptr && previewNode->type == "VisibilityBufferPass";
    const bool dlssSrSupported = render::vulkan::deviceCapabilities(*device_).streamlineDlssSr;
    const bool bindlessSupported = device_->capabilities().bindlessDescriptorHeap;
    const bool nativeView = std::ranges::any_of(renderGraph_.nodes(), [dlssSrSupported, bindlessSupported](const auto& node) {
        if (node.type == "TemporalAAPass") {
            const auto props = effectiveNodeProperties(node);
            const auto enabled = props.find("enabled");
            return enabled != props.end() && *enabled == false;
        }
        if (node.type != "StreamlineDLSSSRPass") { return false; }
        const auto props = effectiveNodeProperties(node);
        const auto fallback = props.find("fallbackToInput");
        if (fallback == props.end() || *fallback != true) { return false; }
        const auto mode = props.find("mode");
        if (mode != props.end() && (*mode == "Off" || *mode == "off")) { return true; }
        if (!dlssSrSupported) {
            if (!bindlessSupported) { return true; }
            const auto taa = props.find("temporalAAFallback");
            return taa != props.end() && *taa == false;
        }
        return false;
    });
    viewportView_.setTemporalJitterSuppressed(rawVisibilityPreview || nativeView);

    const bool textureSizeMatches =
        viewportDescriptor_ != 0 &&
        graphExecutor_->width() == width &&
        graphExecutor_->height() == height;
    const bool previewResourceAvailable = graphExecutor_->compiled() &&
        graphExecutor_->isExportedOutput(previewOutput) &&
        graphExecutor_->outputResource(previewOutput) != nullptr;

    if (viewportPreviewValid_ &&
        textureSizeMatches &&
        previewResourceAvailable &&
        !renderGraph_.dirty()) {
        pendingViewportPreviewWidth_ = width;
        pendingViewportPreviewHeight_ = height;
        viewportResizeStableFrameCount_ = 0;
        viewportPreviewNeedsRender_ = true;
        return true;
    }

    const bool canReusePreviewDuringResize =
        viewportPreviewValid_ &&
        viewportDescriptor_ != 0 &&
        previewResourceAvailable &&
        !textureSizeMatches &&
        !renderGraph_.dirty();
    if (canReusePreviewDuringResize) {
        if (pendingViewportPreviewWidth_ != width || pendingViewportPreviewHeight_ != height) {
            pendingViewportPreviewWidth_ = width;
            pendingViewportPreviewHeight_ = height;
            viewportResizeStableFrameCount_ = 0;
            viewportPreviewNeedsRender_ = true;
            return true;
        }

        if (viewportResizeStableFrameCount_ < kViewportResizeSettleFrames) {
            ++viewportResizeStableFrameCount_;
            viewportPreviewNeedsRender_ = true;
            return true;
        }
    }

    StartupLogScope previewScope(
        "Viewport preview prepare " + std::to_string(width) + "x" + std::to_string(height));
    destroyViewportTexture();

    std::string log;
    render::RenderGraphCompileOptions compileOptions;
    compileOptions.extraOutputs.push_back(previewOutput);
    if (lumenBudgetStatsOpen_ && !(render::detail::usesSceneRealtimeGI(renderGraph_) && realtimeGIScene == 0)) {
        for (const auto& node : renderGraph_.nodes()) {
            if (node.type != "LumenSurfaceCachePass" && node.type != "LumenRadiosityPass" &&
                node.type != "LumenRadianceCachePass") {
                continue;
            }
            if (!lumenPassHasOutput(&node, "updateStatistics")) { continue; }
            const std::string statsOutput = render::makeRenderGraphFieldName(node.name, "updateStatistics");
            if (std::ranges::find(compileOptions.extraOutputs, statsOutput) == compileOptions.extraOutputs.end()) {
                compileOptions.extraOutputs.push_back(statsOutput);
            }
        }
    }
    compileOptions.enablePreviewOutputAccess = true;
    const char* textureAliasing = std::getenv("METALLIC_RENDER_GRAPH_TEXTURE_ALIASING");
    compileOptions.enableTextureAliasing = textureAliasing != nullptr && std::string_view(textureAliasing) == "1";
    const char* bufferAliasing = std::getenv("METALLIC_RENDER_GRAPH_BUFFER_ALIASING");
    compileOptions.enableBufferAliasing = bufferAliasing != nullptr && std::string_view(bufferAliasing) == "1";
    // Keep capture usages/streaming allocations stable across inspector toggles.
    // Explicit aliasing experiments retain their opt-in allocation policy; first
    // attachment then requests the necessary non-aliased resource rebuild.
    compileOptions.enableDebugReadback = !compileOptions.enableTextureAliasing && !compileOptions.enableBufferAliasing;
    compileOptions.displayOutput = displayOutput_;
    render::Result<> result;
    {
        StartupLogScope scope("RenderGraph compile for preview output '" + previewOutput + "'");
        result = graphExecutor_->compile(*device_, renderGraph_, width, height, compileOptions, log);
    }
    renderGraphStatus_ = log;
    if (!result) {
        viewportCompileFailed_ = true;
        failedPreviewWidth_ = width;
        failedPreviewHeight_ = height;
        failedPreviewOutput_ = previewOutput;
        renderGraph_.clearDirty();
        spdlog::error(
            "RenderGraph compile failed with Result {}: {}",
            render::resultToString(result),
            log);
        return false;
    }

    {
        StartupLogScope scope("Bind viewport preview output '" + previewOutput + "'");
        if (!bindViewportPreviewOutput(previewOutput)) {
            return false;
        }
    }

    viewportTextureWidth_ = width;
    viewportTextureHeight_ = height;
    viewportPreviewValid_ = true;
    viewportPreviewNeedsRender_ = true;
    pendingViewportPreviewWidth_ = width;
    pendingViewportPreviewHeight_ = height;
    viewportResizeStableFrameCount_ = 0;
    return true;
}
void EditorApplication::destroyViewportDescriptor()
{
    if (viewportDescriptor_ != 0 && imguiRendererInitialized_) {
        const render::Result<> result = frameSubmissions_.wait();
        if (!result) {
            spdlog::error("Viewport descriptor retirement failed: {}", render::resultToString(result));
            running_ = false;
            return;
        }
        imguiBackend_.removeTexture(viewportDescriptor_);
    }
    viewportDescriptor_ = 0;
}

void EditorApplication::destroyViewportTexture()
{
    destroyViewportDescriptor();
    for (auto& slot : lumenBudgetReadbackSlots_) {
        slot.pending = false;
        slot.completion = {};
        slot.staging.reset();
    }
    lumenBudgetStats_ = {};
    historyResources_.invalidateAll();
    viewportTextureWidth_ = 0;
    viewportTextureHeight_ = 0;
    pendingViewportPreviewWidth_ = 0;
    pendingViewportPreviewHeight_ = 0;
    viewportResizeStableFrameCount_ = 0;
    viewportPreviewValid_ = false;
    viewportPreviewNeedsRender_ = false;
}

bool EditorApplication::renderGraphPreview()
{
    FrameSlot& frame = frameSlots_[currentFrameSlot_];
    if (!viewportPreviewValid_ || !viewportPreviewNeedsRender_) {
        return true;
    }
    if (graphExecutor_ == nullptr || frame.commandBuffer == nullptr) {
        return false;
    }

    auto profileScope = profiler_.scope("RenderGraph Preview");
    if (!renderGraph_.dirty()) {
        graphExecutor_->syncRuntimeProperties(renderGraph_);
    }

    frame.commandBuffer->beginDebugLabel(render::DebugLabelDesc{
        .name = "RenderGraph Preview",
        .color = render::ColorValue{0.78f, 0.36f, 0.92f, 1.0f},
    });
    render::Result<> result = graphExecutor_->execute(render::RenderGraphSubmitDesc{.graphicsQueue = graphicsQueue_,
        .computeQueue = device_->getQueue(render::QueueType::Compute), .historyResources = &historyResources_,
        .recordingWorkerLimit = cpuJobRecordingWorkerLimit_, .captureWorkerIntervals = profiler_.recordingTimelineFrame()});
    profiler_.addRenderGraphStats(graphExecutor_->executionStats());
    if (result) { historyFrameIndex_ = graphExecutor_->executionStats().executionId + 1; }
    if (smokeTest_ && result) {
        spdlog::info("[Smoke] Async software raster branches: {}", graphExecutor_->executionStats().asyncComputeBranches);
    }
    frame.commandBuffer->endDebugLabel();
    if (!result) {
        renderGraphStatus_ = std::string("RenderGraph execute failed: ") + render::resultToString(result);
        spdlog::error("{}", renderGraphStatus_);
        viewportPreviewValid_ = false;
        viewportPreviewNeedsRender_ = false;
        return false;
    }

    result = graphExecutor_->transitionOutput(
        *frame.commandBuffer,
        activePreviewOutput_.empty() ? renderGraph_.firstOutputName() : activePreviewOutput_,
        render::ResourceState::ShaderRead);
    if (!result) {
        renderGraphStatus_ = std::string("RenderGraph output transition failed: ") + render::resultToString(result);
        spdlog::error("{}", renderGraphStatus_);
        viewportPreviewValid_ = false;
        viewportPreviewNeedsRender_ = false;
        return false;
    }

    recordLumenBudgetStatsReadback(*frame.commandBuffer, currentFrameSlot_);

    renderGraph_.clearDirty();
    viewportPreviewNeedsRender_ = false;
    return true;
}


} // namespace metallic
