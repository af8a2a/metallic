#pragma once

#include "StreamLODSettings.h"

#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/ResourceMember.h"
#include "Runtime/Render/Core/NamedResourceParameters.h"
#include "Runtime/Render/RenderGraph/RenderGraphTypes.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"

namespace metallic::render::builtin_pass {

inline void appendStreamRayLayout(std::vector<ComputeResourceBindingDesc>& bindings)
{
    for (const auto member : {
            METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamPages),
            METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamPageTable),
            METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamInstances),
            METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamHeader),
            METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamChanges),
            METALLIC_RESOURCE_MEMBER(SceneResourceParameters, streamPageCount)}) {
        bindings.push_back({.binding = member, .kind = ComputeResourceBindingKind::StorageBuffer});
    }
}

inline void appendStreamRayBindings(std::vector<ComputeDispatchBinding>& bindings,
    const MeshletStreamDeferredGPUResourcesView& stream, Buffer* changes)
{
    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamPages), .buffer = stream.pageBuffer});
    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamPageTable), .buffer = stream.pageTableBuffer});
    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamInstances), .buffer = stream.instanceBuffer});
    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamHeader), .buffer = stream.activeHeaderBuffer});
    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, streamPageCount), .buffer = stream.paramsBuffer});
    bindings.push_back({.binding = METALLIC_RESOURCE_MEMBER(SceneResourceParameters, rayStreamChanges), .buffer = changes});
}

// Streaming selection must use the exact camera that generates primary rays.
inline void describeStreamRayView(const ViewCameraConstants& camera, uint32_t width, uint32_t height,
    uint32_t displayHeight, const RenderGraphProperties& properties, MeshletStreamFrameDesc& view)
{
    view.width = width;
    view.height = height;
    // The runtime converts this display-pixel error to render pixels after
    // clamping and applying bias. Keep dynamic-resolution scaling there.
    view.displayHeight = displayHeight;
    view.lodPixelError = properties.value("lodPixelError", 1.5f);
    view.lodBias = properties.value("lodBias", 0.0f);
    applyStreamRayLODSettings(properties, view);
    view.camera.eye = float3(camera.eye[0], camera.eye[1], camera.eye[2]);
    view.camera.center = float3(camera.center[0], camera.center[1], camera.center[2]);
    view.camera.up = float3(camera.upProjection[0], camera.upProjection[1], camera.upProjection[2]);
    view.camera.fovDegrees = camera.viewport[3] * (180.0f / 3.14159265358979323846f);
    view.camera.znear = camera.clipOrtho[0];
    view.camera.zfar = camera.clipOrtho[1];
    view.camera.orthographic = camera.upProjection[3] != 0.0f;
    view.camera.orthoHeight = camera.clipOrtho[2];
}

template<typename Push>
void describeStreamRayView(const Push& push, uint32_t displayHeight,
    const RenderGraphProperties& properties, MeshletStreamFrameDesc& view)
{
    ViewCameraConstants camera{};
    std::copy_n(push.eye, 4, camera.eye);
    std::copy_n(push.center, 4, camera.center);
    std::copy_n(push.upProjection, 4, camera.upProjection);
    std::copy_n(push.viewport, 4, camera.viewport);
    std::copy_n(push.clipOrtho, 4, camera.clipOrtho);
    describeStreamRayView(camera, push.width, push.height, displayHeight, properties, view);
}

} // namespace metallic::render::builtin_pass
