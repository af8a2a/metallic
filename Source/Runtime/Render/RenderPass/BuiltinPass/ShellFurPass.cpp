#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Scene/SceneLighting.h"
#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ShellFurParameters.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/SceneLightResources.h"
#include "Runtime/Render/Shadow/VirtualShadowMapWorld.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Render/Subsystem/ShellFurSubsystem.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <numbers>
#include <string>
#include <vector>

namespace metallic::render::builtin_pass {
namespace {

float shellFurFloat(const RenderGraphProperties& props, const char* key, float def, float lo, float hi)
{
    const float v = props.value(key, def);
    return std::isfinite(v) ? std::clamp(v, lo, hi) : def;
}

float3 shellFurVec3(const RenderGraphProperties& props, const char* key, float3 def)
{
    if (!props.contains(key) || !props[key].is_array() || props[key].size() != 3) {
        return def;
    }
    const auto& arr = props[key];
    if (!arr[0].is_number() || !arr[1].is_number() || !arr[2].is_number()) {
        return def;
    }
    return float3(arr[0].get<float>(), arr[1].get<float>(), arr[2].get<float>());
}

float3 unit3(float3 v, float3 fallback)
{
    const float l2 = v.x * v.x + v.y * v.y + v.z * v.z;
    if (l2 <= 1e-12f || !std::isfinite(l2)) {
        return fallback;
    }
    const float inv = 1.0f / std::sqrt(l2);
    return float3(v.x * inv, v.y * inv, v.z * inv);
}

bool readHostBuffer(Buffer* buffer, void* dst, size_t bytes)
{
    if (buffer == nullptr || dst == nullptr || bytes == 0u || buffer->desc().size < bytes) {
        return false;
    }
    buffer->invalidate({.offset = 0u, .size = bytes});
    void* mapped = buffer->map();
    if (mapped == nullptr) {
        return false;
    }
    std::memcpy(dst, mapped, bytes);
    buffer->unmap();
    return true;
}

struct CameraBasisInput {
    float3 eye{0.0f, 0.2f, 2.5f};
    float3 center{0.0f, 0.0f, 0.0f};
    float3 upHint{0.0f, 1.0f, 0.0f};
    float aspect = 1.0f;
    float fovY = 0.78539816f;
    float nearZ = 0.01f;
    float farZ = 1000.0f;
    float orthoHeight = 2.0f;
    bool ortho = false;
};

void fillCameraMatrices(const CameraBasisInput& in, float r0[4], float r1[4], float r2[4], float r3[4],
                        float eyeNear[4], float rightTan[4], float upAspect[4], float forwardFar[4])
{
    const float3 forward = unit3(in.center - in.eye, float3(0.0f, 0.0f, -1.0f));
    const float3 upRef = unit3(in.upHint, float3(0.0f, 1.0f, 0.0f));
    const float3 right = unit3(cross(forward, upRef), float3(1.0f, 0.0f, 0.0f));
    const float3 up = unit3(cross(right, forward), float3(0.0f, 1.0f, 0.0f));

    const float zNear = std::max(in.nearZ, 0.0001f);
    const float zFar = std::max(in.farZ, zNear + 0.0001f);
    const float aspect = std::max(in.aspect, 0.001f);
    const float fov = std::clamp(in.fovY, 0.017453292f, 3.12413936f);
    const float tanHalf = std::tan(fov * 0.5f);

    if (eyeNear != nullptr) {
        eyeNear[0] = in.eye.x; eyeNear[1] = in.eye.y; eyeNear[2] = in.eye.z; eyeNear[3] = zNear;
        rightTan[0] = right.x; rightTan[1] = right.y; rightTan[2] = right.z;
        rightTan[3] = in.ortho ? (-std::max(in.orthoHeight * 0.5f, 0.0001f)) : tanHalf;
        upAspect[0] = up.x; upAspect[1] = up.y; upAspect[2] = up.z; upAspect[3] = aspect;
        forwardFar[0] = forward.x; forwardFar[1] = forward.y; forwardFar[2] = forward.z; forwardFar[3] = zFar;
    }

    const float eyeR = dot(in.eye, right);
    const float eyeU = dot(in.eye, up);
    const float eyeF = dot(in.eye, forward);

    if (in.ortho) {
        const float halfH = std::max(in.orthoHeight * 0.5f, 0.0001f);
        const float sx = 1.0f / (halfH * aspect);
        const float sy = -1.0f / halfH; // Vulkan clip-Y flip matching VisibilityBufferPass
        const float invRange = 1.0f / (zFar - zNear);
        r0[0] = right.x * sx; r0[1] = right.y * sx; r0[2] = right.z * sx; r0[3] = -eyeR * sx;
        r1[0] = up.x * sy;    r1[1] = up.y * sy;    r1[2] = up.z * sy;    r1[3] = -eyeU * sy;
        r2[0] = -forward.x * invRange; r2[1] = -forward.y * invRange; r2[2] = -forward.z * invRange;
        r2[3] = (zFar + eyeF) * invRange;
        r3[0] = 0.0f; r3[1] = 0.0f; r3[2] = 0.0f; r3[3] = 1.0f;
    } else {
        const float yScale = 1.0f / tanHalf;
        const float sx = yScale / aspect;
        const float sy = -yScale; // Vulkan clip-Y flip matching VisibilityBufferPass
        const float invRange = 1.0f / (zFar - zNear);
        r0[0] = right.x * sx; r0[1] = right.y * sx; r0[2] = right.z * sx; r0[3] = -eyeR * sx;
        r1[0] = up.x * sy;    r1[1] = up.y * sy;    r1[2] = up.z * sy;    r1[3] = -eyeU * sy;
        // Reversed-Z perspective: clip.z = zNear * (zFar - viewZ) / (zFar - zNear), clip.w = viewZ.
        r2[0] = -forward.x * zNear * invRange;
        r2[1] = -forward.y * zNear * invRange;
        r2[2] = -forward.z * zNear * invRange;
        r2[3] = zNear * (zFar + eyeF) * invRange;
        r3[0] = forward.x; r3[1] = forward.y; r3[2] = forward.z; r3[3] = -eyeF;
    }
}

CameraBasisInput cameraFromViewCamera(const ViewCameraConstants& vc, uint32_t width, uint32_t height)
{
    CameraBasisInput out{};
    out.eye = float3(vc.eye[0], vc.eye[1], vc.eye[2]);
    out.center = float3(vc.center[0], vc.center[1], vc.center[2]);
    out.upHint = float3(vc.upProjection[0], vc.upProjection[1], vc.upProjection[2]);
    out.ortho = vc.upProjection[3] > 0.5f;
    out.aspect = vc.viewport[0] > 0.001f ? vc.viewport[0] : (height > 0u ? float(width) / float(height) : 1.0f);
    out.fovY = vc.viewport[3] > 0.01f ? vc.viewport[3] : 0.78539816f;
    out.nearZ = vc.clipOrtho[0] > 0.0f ? vc.clipOrtho[0] : 0.01f;
    out.farZ = vc.clipOrtho[1] > out.nearZ ? vc.clipOrtho[1] : 1000.0f;
    out.orthoHeight = vc.clipOrtho[2] > 0.0f ? vc.clipOrtho[2] : 2.0f;
    return out;
}

CameraBasisInput cameraFromRasterInfo(const VisibilityBufferFrameInfo& info, uint32_t width, uint32_t height)
{
    CameraBasisInput out{};
    out.eye = float3(info.eye[0], info.eye[1], info.eye[2]);
    out.center = float3(info.center[0], info.center[1], info.center[2]);
    out.upHint = float3(info.upProjection[0], info.upProjection[1], info.upProjection[2]);
    out.ortho = info.upProjection[3] > 0.5f;
    out.aspect = info.viewport[0] > 0.001f ? info.viewport[0] : (height > 0u ? float(width) / float(height) : 1.0f);
    out.fovY = info.viewport[3] > 0.01f ? info.viewport[3] : 0.78539816f;
    out.nearZ = info.clipOrtho[0] > 0.0f ? info.clipOrtho[0] : 0.01f;
    out.farZ = info.clipOrtho[1] > out.nearZ ? info.clipOrtho[1] : 1000.0f;
    out.orthoHeight = info.clipOrtho[2] > 0.0f ? info.clipOrtho[2] : 2.0f;
    return out;
}

void buildShellFurCamera(
    const RenderGraphExecutionContext& context,
    ShellFurCamera& outCam,
    std::array<float, 2>& outJitter,
    std::array<float, 2>& outPrevJitter,
    uint64_t& outFrameIndex)
{
    CameraBasisInput curr{};
    CameraBasisInput prev{};
    outJitter = {0.0f, 0.0f};
    outPrevJitter = {0.0f, 0.0f};
    outFrameIndex = context.frameIndex();

    bool hasRasterInfo = false;
    if (auto rasterInfo = context.inputBuffer("rasterInfo");
        rasterInfo.valid() && rasterInfo.desc().size >= sizeof(VisibilityBufferFrameInfo) &&
        rasterInfo.desc().memoryLocation == MemoryLocation::HostUpload) {
        VisibilityBufferFrameInfo info{};
        if (readHostBuffer(rasterInfo.buffer(), &info, sizeof(info))) {
            curr = cameraFromRasterInfo(info, context.width(), context.height());
            outJitter = {info.jitter[0], info.jitter[1]};
            outFrameIndex = info.frameIndex;
            hasRasterInfo = true;
        }
    }

    if (const auto* vc = context.viewConstants(); vc != nullptr) {
        if (!hasRasterInfo) {
            curr = cameraFromViewCamera(vc->current, context.width(), context.height());
            outJitter = {vc->jitter[0], vc->jitter[1]};
        }
        prev = cameraFromViewCamera(vc->previous, context.width(), context.height());
        outPrevJitter = {vc->jitter[2], vc->jitter[3]};
    } else {
        prev = curr;
    }

    fillCameraMatrices(
        curr,
        outCam.viewProjRow0, outCam.viewProjRow1, outCam.viewProjRow2, outCam.viewProjRow3,
        outCam.eyeNear, outCam.rightTan, outCam.upAspect, outCam.forwardFar);
    fillCameraMatrices(
        prev,
        outCam.prevViewProjRow0, outCam.prevViewProjRow1, outCam.prevViewProjRow2, outCam.prevViewProjRow3,
        nullptr, nullptr, nullptr, nullptr);
}

ShellFurOverrideConfig parseOverrideConfig(const RenderGraphProperties& props, scene::ShellFurRenderMode defaultMode)
{
    ShellFurOverrideConfig cfg{};
    cfg.autoAttachPrimaryMesh = props.value("autoAttachPrimaryMesh", true);
    cfg.overrideParameters = props.value("overrideParameters", true);
    cfg.targetRenderNode = props.value("targetRenderNode", -1);

    auto& d = cfg.defaults;
    d.id = 1u;
    d.renderMode = defaultMode;
    const std::string shadingStr = props.value("shadingModel", std::string("rtxcrFarField"));
    d.shadingModel = (shadingStr == "kajiyaKayFuzz")
        ? scene::ShellFurShadingModel::KajiyaKayFuzz
        : scene::ShellFurShadingModel::RTXCRFarField;
    d.shellCount = static_cast<uint32_t>(std::clamp(props.value("shellCount", 24), 1, int(kShellFurMaxShellCount)));
    d.furLength = shellFurFloat(props, "furLength", 0.045f, 0.001f, 0.5f);
    d.shellDistributionPower = shellFurFloat(props, "shellDistributionPower", 1.15f, 0.35f, 3.0f);
    d.strandDensity = shellFurFloat(props, "strandDensity", 140.0f, 8.0f, 800.0f);
    d.strandRadius = shellFurFloat(props, "strandRadius", 0.50f, 0.08f, 0.95f);
    d.taperPower = shellFurFloat(props, "taperPower", 0.85f, 0.15f, 3.0f);
    d.clumpScale = shellFurFloat(props, "clumpScale", 18.0f, 1.0f, 128.0f);
    d.clumpStrength = shellFurFloat(props, "clumpStrength", 0.38f, 0.0f, 1.0f);
    d.curlAmplitude = shellFurFloat(props, "curlAmplitude", 0.008f, 0.0f, 0.08f);
    d.curlFrequency = shellFurFloat(props, "curlFrequency", 10.0f, 0.0f, 40.0f);
    d.combStrength = shellFurFloat(props, "combStrength", 0.45f, 0.0f, 2.0f);
    d.combDirection = shellFurVec3(props, "combDirection", float3(0.0f, -1.0f, 0.0f));
    d.gravity = shellFurVec3(props, "gravity", float3(0.0f, -0.018f, 0.0f));
    d.windStrength = shellFurFloat(props, "windStrength", 0.004f, 0.0f, 0.05f);
    d.windFrequency = shellFurFloat(props, "windFrequency", 1.6f, 0.0f, 10.0f);
    d.rootColor = shellFurVec3(props, "rootColor", float3(0.14f, 0.09f, 0.06f));
    d.tipColor = shellFurVec3(props, "tipColor", float3(0.58f, 0.44f, 0.30f));
    d.colorCurve = shellFurFloat(props, "colorCurve", 1.15f, 0.2f, 4.0f);
    d.colorVariation = shellFurFloat(props, "colorVariation", 0.18f, 0.0f, 0.8f);
    d.roughness = shellFurFloat(props, "roughness", 0.32f, 0.06f, 0.95f);
    d.azimuthalRoughness = shellFurFloat(props, "azimuthalRoughness", 0.38f, 0.08f, 0.95f);
    d.aoRoot = shellFurFloat(props, "aoRoot", 0.22f, 0.0f, 1.0f);
    d.aoPower = shellFurFloat(props, "aoPower", 1.35f, 0.2f, 4.0f);
    d.selfShadowDensity = shellFurFloat(props, "selfShadowDensity", 2.2f, 0.0f, 8.0f);
    d.backscatterStrength = shellFurFloat(props, "backscatterStrength", 0.55f, 0.0f, 3.0f);
    d.microParallaxSteps = shellFurFloat(props, "microParallaxSteps", 2.0f, 0.0f, 4.0f);
    d.colorMapStrength = shellFurFloat(props, "colorMapStrength", 1.0f, 0.0f, 1.0f);
    d.windDirection = shellFurVec3(props, "windDirection", float3(1.0f, 0.08f, 0.35f));
    d.windTurbulence = shellFurFloat(props, "windTurbulence", 0.45f, 0.0f, 4.0f);
    d.stiffness = shellFurFloat(props, "stiffness", 28.0f, 1.0f, 500.0f);
    d.damping = shellFurFloat(props, "damping", 6.5f, 0.0f, 100.0f);
    d.inertiaScale = shellFurFloat(props, "inertiaScale", 1.0f, 0.0f, 10.0f);
    d.maxDisplacement = shellFurFloat(props, "maxDisplacement", 0.85f, 0.0f, 3.0f);
    d.enableFins = props.value("enableFins", true);
    d.finGrazingThreshold = shellFurFloat(props, "finGrazingThreshold", 0.42f, 0.05f, 0.95f);
    d.finOpacity = shellFurFloat(props, "finOpacity", 0.85f, 0.0f, 2.0f);
    d.lodFullScreenPixels = shellFurFloat(props, "lodFullScreenPixels", 16.0f, 2.0f, 128.0f);
    d.lodCullScreenPixels = shellFurFloat(props, "lodCullScreenPixels", 0.45f, 0.0f, 16.0f);
    d.enableProxySimplification = props.value("enableProxySimplification", true);
    d.proxyTargetTriangles = static_cast<uint32_t>(std::clamp(props.value("proxyTargetTriangles", 16000), 64, 500000));
    d.proxyMaxError = shellFurFloat(props, "proxyMaxError", 0.015f, 0.0001f, 0.5f);
    d.guardHairStrength = shellFurFloat(props, "guardHairStrength", 0.55f, 0.0f, 1.0f);
    d.guardHairDensityRatio = shellFurFloat(props, "guardHairDensityRatio", 0.42f, 0.15f, 0.85f);
    d.guardHairTipBoost = shellFurFloat(props, "guardHairTipBoost", 0.35f, 0.0f, 1.0f);
    d.uvFilterStrength = shellFurFloat(props, "uvFilterStrength", 1.0f, 0.0f, 1.0f);
    if (props.contains("lengthDensityMap") && props["lengthDensityMap"].is_string()) {
        d.lengthDensityMap = props["lengthDensityMap"].get<std::string>();
    }
    if (props.contains("combFlowMap") && props["combFlowMap"].is_string()) {
        d.combFlowMap = props["combFlowMap"].get<std::string>();
    }
    if (props.contains("colorTintMap") && props["colorTintMap"].is_string()) {
        d.colorTintMap = props["colorTintMap"].get<std::string>();
    }
    d.visible = true;
    return cfg;
}

Result<std::shared_ptr<Buffer>> uploadTransientHostBuffer(
    Device& device,
    CommandBuffer& commands,
    const void* data,
    uint64_t bytes);

Result<> bindShellFurTextures(
    Device& device,
    CommandBuffer& commands,
    ParameterWriter& writer,
    const ShellFurSnapshot* snap,
    ShellFurPassParams& params)
{
    params.furTextureSampler = writer.samplerHandle({
        .addressU = SamplerAddressMode::Repeat,
        .addressV = SamplerAddressMode::Repeat,
    });
    params.furTextureCount = 0u;
    if (snap == nullptr || snap->textureViews.empty()) {
        return {};
    }
    std::vector<uint32_t> handles;
    handles.reserve(snap->textureViews.size());
    for (size_t i = 0; i < snap->textureViews.size(); ++i) {
        const auto& view = snap->textureViews[i];
        if (!view) {
            handles.push_back(0xFFFFFFFFu);
            continue;
        }
        if (i < snap->textures.size() && snap->textures[i]) {
            if (auto r = commands.retainResource(snap->textures[i]); !r) { return r; }
        }
        if (auto r = commands.retainResource(view); !r) { return r; }
        const auto handle = writer.sampledImageHandle(view.get());
        handles.push_back(handle.index);
    }
    auto handleBuf = uploadTransientHostBuffer(device, commands, handles.data(), handles.size() * sizeof(uint32_t));
    if (!handleBuf) {
        return makeError(handleBuf.error());
    }
    params.furTextureHandles = writer.bufferSpan<uint32_t>(handleBuf->get());
    params.furTextureCount = static_cast<uint32_t>(handles.size());
    return {};
}

void collectShellFurSceneLights(const RenderWorld* world, std::vector<ShellFurSceneLight>& outLights)
{
    outLights.clear();
    if (world == nullptr) {
        return;
    }

    // 1. Celestial directional lights (Sun/Moon), retaining slot index for 3D World VSM lookup.
    const auto celestials = buildCelestialLightRecords(world->environmentSnapshot());
    for (size_t slot = 0; slot < celestials.size() && outLights.size() < kShellFurMaxSceneLights; ++slot) {
        const GPUCelestialLight& c = celestials[slot];
        if ((c.flags & kGPUCelestialLightEnabled) == 0u) {
            continue;
        }
        const float lum = color::luminance({c.irradiance[0], c.irradiance[1], c.irradiance[2]});
        if (!std::isfinite(lum) || lum <= 0.0f) {
            continue;
        }
        ShellFurSceneLight l{};
        l.directionType[0] = c.direction[0];
        l.directionType[1] = c.direction[1];
        l.directionType[2] = c.direction[2];
        l.directionType[3] = 0.0f;
        l.colorShadow[0] = c.irradiance[0];
        l.colorShadow[1] = c.irradiance[1];
        l.colorShadow[2] = c.irradiance[2];
        l.colorShadow[3] = static_cast<float>(slot + 1u);
        outLights.push_back(l);
    }

    // 2. Local punctual lights (point / spot)
    const scene::LightingSettings lighting = resolveSceneLighting(world->scene(), world);
    const auto punctuals = buildPunctualLightRecords(world->scene(), lighting);
    for (size_t i = 1; i < punctuals.size() && outLights.size() < kShellFurMaxSceneLights; ++i) {
        const GPUPunctualLight& pl = punctuals[i];
        if (pl.directionType[3] < 0.5f) {
            continue;
        }
        const float3 rgb{
            pl.colorIntensity[0] * pl.colorIntensity[3],
            pl.colorIntensity[1] * pl.colorIntensity[3],
            pl.colorIntensity[2] * pl.colorIntensity[3],
        };
        const float lum = color::luminance({rgb.x, rgb.y, rgb.z});
        if (!std::isfinite(lum) || lum <= 0.0f) {
            continue;
        }
        ShellFurSceneLight l{};
        std::memcpy(l.positionRange, pl.positionRange, sizeof(l.positionRange));
        std::memcpy(l.directionType, pl.directionType, sizeof(l.directionType));
        l.colorShadow[0] = rgb.x;
        l.colorShadow[1] = rgb.y;
        l.colorShadow[2] = rgb.z;
        l.colorShadow[3] = static_cast<float>(i); // local slot = i-1 -> +1
        l.spotOrHalfWidth[0] = pl.spot[0];
        l.spotOrHalfWidth[1] = pl.spot[1];
        outLights.push_back(l);
    }

    // 3. Rect area lights (approximated as directional-facing point emitters with area flux)
    if (auto rects = buildRectLightRecords(lighting.rectLights); rects) {
        for (const GPURectLight& rl : *rects) {
            if (outLights.size() >= kShellFurMaxSceneLights) {
                break;
            }
            const float3 hw{rl.halfWidth[0], rl.halfWidth[1], rl.halfWidth[2]};
            const float3 hh{rl.halfHeight[0], rl.halfHeight[1], rl.halfHeight[2]};
            const float area = (2.0f * std::sqrt(dot(hw, hw))) * (2.0f * std::sqrt(dot(hh, hh)));
            const float lum = color::luminance({rl.radiance[0], rl.radiance[1], rl.radiance[2]});
            if (!std::isfinite(lum) || lum <= 0.0f || area <= 0.0f) {
                continue;
            }
            ShellFurSceneLight l{};
            std::memcpy(l.positionRange, rl.positionRange, sizeof(l.positionRange));
            l.directionType[0] = rl.direction[0];
            l.directionType[1] = rl.direction[1];
            l.directionType[2] = rl.direction[2];
            l.directionType[3] = 1.0f; // point-like area emitter
            l.colorShadow[0] = rl.radiance[0] * area * (1.0f / std::numbers::pi_v<float>);
            l.colorShadow[1] = rl.radiance[1] * area * (1.0f / std::numbers::pi_v<float>);
            l.colorShadow[2] = rl.radiance[2] * area * (1.0f / std::numbers::pi_v<float>);
            l.colorShadow[3] = 0.0f;
            outLights.push_back(l);
        }
    }
}

Result<std::shared_ptr<Buffer>> uploadTransientHostBuffer(
    Device& device,
    CommandBuffer& commands,
    const void* data,
    uint64_t bytes)
{
    const uint64_t allocBytes = std::max<uint64_t>(bytes, 16u);
    auto created = device.createBuffer(BufferDesc{
        .size = allocBytes,
        .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress | BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload,
    });
    if (!created || !*created) {
        return makeError(created ? Error::Failure : created.error());
    }
    std::shared_ptr<Buffer> buf(std::move(*created));
    void* mapped = buf->map();
    if (mapped == nullptr) {
        return makeError(Error::Failure);
    }
    if (data != nullptr && bytes > 0u) {
        std::memcpy(mapped, data, static_cast<size_t>(bytes));
    } else {
        std::memset(mapped, 0, static_cast<size_t>(allocBytes));
    }
    buf->flush({.offset = 0u, .size = allocBytes});
    buf->unmap();
    if (auto r = commands.retainResource(buf); !r) {
        return makeError(r.error());
    }
    return buf;
}

uint32_t parseDebugView(const RenderGraphProperties& props)
{
    const std::string mode = props.value("debugView", std::string("shaded"));
    if (mode == "shellHeight") { return 1u; }
    if (mode == "hairTangent") { return 2u; }
    if (mode == "selfShadow") { return 3u; }
    if (mode == "coverage") { return 4u; }
    if (mode == "lodHeatmap") { return 5u; }
    if (mode == "finsOnly") { return 6u; }
    if (mode == "overdraw") { return 7u; }
    return 0u;
}

Result<> prepareGpuStatsBuffer(
    Device& device,
    CommandBuffer& cmd,
    ParameterWriter& writer,
    const ShellFurSnapshot* snap,
    bool collectStats,
    ShellFurPassParams& params)
{
    if (!collectStats || snap == nullptr || !snap->gpuStatsBuffer || !snap->gpuStatsReadbackBuffer) {
        return {};
    }
    const ShellFurGPUStats zeros{};
    auto zeroBuf = uploadTransientHostBuffer(device, cmd, &zeros, sizeof(zeros));
    if (!zeroBuf) {
        return makeError(zeroBuf.error());
    }
    auto srcSlice = (*zeroBuf)->slice({.offset = 0u, .size = sizeof(zeros)});
    auto dstSlice = snap->gpuStatsBuffer->slice({.offset = 0u, .size = sizeof(zeros)});
    if (!srcSlice || !dstSlice) {
        return makeError(Error::InvalidArgument);
    }
    if (auto r = cmd.retainResource(snap->gpuStatsBuffer); !r) { return r; }
    if (auto r = cmd.copyBuffer(*srcSlice, *dstSlice); !r) { return r; }
    const BufferBarrierDesc toShader{
        .buffer = snap->gpuStatsBuffer.get(),
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization, AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    if (auto r = cmd.synchronize({.buffers = {&toShader, 1}}); !r) { return r; }
    params.statsBuffer = writer.buffer(snap->gpuStatsBuffer.get());
    params.hasStatsBuffer = 1u;
    return {};
}

Result<> readbackGpuStatsBuffer(
    CommandBuffer& cmd,
    const ShellFurSnapshot* snap,
    bool collectStats)
{
    if (!collectStats || snap == nullptr || !snap->gpuStatsBuffer || !snap->gpuStatsReadbackBuffer) {
        return {};
    }
    const BufferBarrierDesc toTransfer{
        .buffer = snap->gpuStatsBuffer.get(),
        .before = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
    };
    if (auto r = cmd.synchronize({.buffers = {&toTransfer, 1}}); !r) { return r; }
    auto srcSlice = snap->gpuStatsBuffer->slice({.offset = 0u, .size = sizeof(ShellFurGPUStats)});
    auto dstSlice = snap->gpuStatsReadbackBuffer->slice({.offset = 0u, .size = sizeof(ShellFurGPUStats)});
    if (!srcSlice || !dstSlice) {
        return makeError(Error::InvalidArgument);
    }
    if (auto r = cmd.retainResource(snap->gpuStatsReadbackBuffer); !r) { return r; }
    return cmd.copyBuffer(*srcSlice, *dstSlice);
}

// Persistent previous-frame conservative Reversed-Z min-depth HZB pyramid for Task Shader occlusion culling.
struct ShellFurHZBHistory {
    std::shared_ptr<Texture> texture;
    std::shared_ptr<TextureView> fullView;
    std::vector<std::shared_ptr<TextureView>> mipViews;
    uint32_t frameWidth = 0;
    uint32_t frameHeight = 0;
    uint32_t hzbWidth = 0;
    uint32_t hzbHeight = 0;
    uint32_t mipCount = 0;
    bool valid = false;
    TextureLayout currentLayout = TextureLayout::Undefined;

    void reset()
    {
        mipViews.clear();
        fullView.reset();
        texture.reset();
        frameWidth = 0;
        frameHeight = 0;
        hzbWidth = 0;
        hzbHeight = 0;
        mipCount = 0;
        valid = false;
        currentLayout = TextureLayout::Undefined;
    }

    Result<> ensureAllocated(Device& device, uint32_t fw, uint32_t fh)
    {
        if (fw == 0u || fh == 0u) { return {}; }
        if (texture && frameWidth == fw && frameHeight == fh) {
            return {};
        }
        reset();
        hzbWidth = std::max(1u, (fw + 1u) / 2u);
        hzbHeight = std::max(1u, (fh + 1u) / 2u);
        uint32_t maxDim = std::max(hzbWidth, hzbHeight);
        mipCount = 1u;
        while (maxDim > 1u) {
            maxDim >>= 1u;
            ++mipCount;
        }
        auto texRes = device.createTexture(TextureDesc{
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
            .format = Format::R32Sfloat,
            .width = hzbWidth,
            .height = hzbHeight,
            .depth = 1u,
            .mipCount = mipCount,
            .layerCount = 1u,
            .memoryLocation = MemoryLocation::Device,
        });
        if (!texRes || !*texRes) {
            return makeError(texRes ? Error::Failure : texRes.error());
        }
        texture = std::shared_ptr<Texture>(std::move(*texRes));
        auto fullRes = device.createTextureView(*texture, TextureViewDesc{
            .format = Format::R32Sfloat,
            .range = {.baseMip = 0u, .mipCount = mipCount, .baseLayer = 0u, .layerCount = 1u},
        });
        if (!fullRes || !*fullRes) {
            reset();
            return makeError(fullRes ? Error::Failure : fullRes.error());
        }
        fullView = std::shared_ptr<TextureView>(std::move(*fullRes));

        mipViews.reserve(mipCount);
        for (uint32_t m = 0u; m < mipCount; ++m) {
            auto mv = device.createTextureView(*texture, TextureViewDesc{
                .format = Format::R32Sfloat,
                .range = {.baseMip = m, .mipCount = 1u, .baseLayer = 0u, .layerCount = 1u},
            });
            if (!mv || !*mv) {
                reset();
                return makeError(mv ? Error::Failure : mv.error());
            }
            mipViews.emplace_back(std::move(*mv));
        }
        frameWidth = fw;
        frameHeight = fh;
        valid = false;
        currentLayout = TextureLayout::Undefined;
        return {};
    }

    Result<> bindPreviousForCulling(
        CommandBuffer& cmd,
        ParameterWriter& writer,
        bool enableHzb,
        ShellFurPassParams& params) const
    {
        if (!enableHzb || !valid || !texture || !fullView || currentLayout != TextureLayout::ShaderRead) {
            return {};
        }
        if (auto r = cmd.retainResource(texture); !r) { return r; }
        if (auto r = cmd.retainResource(fullView); !r) { return r; }
        params.prevHzb = writer.sampledImageHandle(fullView.get());
        params.hasPrevHzb = 1u;
        params.hzbSizeMipCount[0] = hzbWidth;
        params.hzbSizeMipCount[1] = hzbHeight;
        params.hzbSizeMipCount[2] = mipCount;
        params.hzbSizeMipCount[3] = 0u;
        return {};
    }

    Result<> buildFromOpaqueDepth(
        Device& device,
        CommandBuffer& cmd,
        ResourceRegistry& registry,
        ComputePipeline& hzbPipeline,
        TextureView* opaqueDepthView,
        uint32_t fw,
        uint32_t fh)
    {
        if (opaqueDepthView == nullptr || fw == 0u || fh == 0u) {
            return {};
        }
        if (auto r = ensureAllocated(device, fw, fh); !r) {
            return r;
        }
        if (auto r = cmd.retainResource(texture); !r) { return r; }
        if (auto r = cmd.retainResource(fullView); !r) { return r; }
        for (const auto& mv : mipViews) {
            if (auto r = cmd.retainResource(mv); !r) { return r; }
        }

        // Ensure opaqueDepth is visible to ComputeShader and transition all HZB mips to General for writing.
        const MemoryBarrierDesc depthToCompute{
            .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::DepthStencilWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
        };
        const TextureBarrierDesc toGeneral{
            .texture = texture.get(),
            .oldLayout = currentLayout,
            .newLayout = TextureLayout::General,
            .before = (currentLayout == TextureLayout::ShaderRead)
                ? SyncScope{PipelineStageBits::PreRasterization | PipelineStageBits::ComputeShader, AccessBits::ShaderRead}
                : SyncScope{},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .range = {.baseMip = 0u, .mipCount = mipCount, .baseLayer = 0u, .layerCount = 1u},
        };
        if (auto r = cmd.synchronize({.textures = {&toGeneral, 1}, .memory = {&depthToCompute, 1}}); !r) {
            return r;
        }

        uint32_t curSrcW = fw;
        uint32_t curSrcH = fh;
        TextureView* curSrcView = opaqueDepthView;
        for (uint32_t m = 0u; m < mipCount; ++m) {
            const uint32_t dstW = std::max(1u, hzbWidth >> m);
            const uint32_t dstH = std::max(1u, hzbHeight >> m);

            ParameterWriter writer(device, registry, RenderFrameContext::from(cmd));
            ShellFurHZBBuildParams hp{};
            hp.srcDepth = writer.sampledImageHandle(curSrcView);
            hp.dstMip = writer.storageImageHandle(mipViews[m].get());
            hp.srcWidth = curSrcW;
            hp.srcHeight = curSrcH;
            hp.dstWidth = dstW;
            hp.dstHeight = dstH;

            auto encoded = writer.encode(hp, kShellFurHzbABI);
            if (!encoded) { return makeError(encoded.error()); }
            if (auto r = encoded->bindResources(cmd); !r) { return r; }
            const auto root = encoded->root();
            if (auto r = cmd.bindExecution(hzbPipeline.execution(), &root, sizeof(root)); !r) { return r; }
            if (auto r = cmd.dispatch((dstW + 7u) / 8u, (dstH + 7u) / 8u, 1u); !r) { return r; }

            // Transition completed mip m from General -> ShaderRead so both next mip (Compute) and next frame (Task) can read it.
            const TextureBarrierDesc mipReady{
                .texture = texture.get(),
                .oldLayout = TextureLayout::General,
                .newLayout = TextureLayout::ShaderRead,
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::ComputeShader | PipelineStageBits::PreRasterization, AccessBits::ShaderRead},
                .range = {.baseMip = m, .mipCount = 1u, .baseLayer = 0u, .layerCount = 1u},
            };
            if (auto r = cmd.synchronize({.textures = {&mipReady, 1}}); !r) { return r; }

            curSrcW = dstW;
            curSrcH = dstH;
            curSrcView = mipViews[m].get();
        }
        currentLayout = TextureLayout::ShaderRead;
        valid = true;
        return {};
    }
};

// Lightweight half-res RGBA16F opaqueColor + linearDepth mip pyramid for SS-FurBounce (wood/alcove bounce + contact AO).
struct ShellFurBouncePyramid {
    static constexpr uint32_t kMaxMips = 6u;

    std::shared_ptr<Texture> texture;
    std::shared_ptr<TextureView> fullView;
    std::vector<std::shared_ptr<TextureView>> mipViews;
    ComputeKernel downsampleKernel;
    uint32_t frameWidth = 0u;
    uint32_t frameHeight = 0u;
    uint32_t baseWidth = 0u;
    uint32_t baseHeight = 0u;
    uint32_t mipCount = 0u;
    TextureLayout currentLayout = TextureLayout::Undefined;
    bool valid = false;

    void reset()
    {
        mipViews.clear();
        fullView.reset();
        texture.reset();
        frameWidth = 0u;
        frameHeight = 0u;
        baseWidth = 0u;
        baseHeight = 0u;
        mipCount = 0u;
        currentLayout = TextureLayout::Undefined;
        valid = false;
    }

    Result<> compile(Device& device, std::string& log)
    {
        return ShaderRegistry::instance().getComputeKernel(
            device,
            {.moduleName = "Features/ShellFur/ShellFur",
             .entryPointName = "shellFurBounceDownsampleMain",
             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<ShellFurBounceBuildParams>(kShellFurBounceABI),
             .debugName = "ShellFurBounceDownsample"},
            downsampleKernel,
            log);
    }

    Result<> ensureAllocated(Device& device, uint32_t fw, uint32_t fh)
    {
        if (fw == 0u || fh == 0u) {
            return makeError(Error::InvalidArgument);
        }
        if (texture && frameWidth == fw && frameHeight == fh) {
            return {};
        }
        reset();
        baseWidth = std::max(1u, fw / 2u);
        baseHeight = std::max(1u, fh / 2u);
        uint32_t mips = 1u;
        uint32_t w = baseWidth;
        uint32_t h = baseHeight;
        while ((w > 1u || h > 1u) && mips < kMaxMips) {
            w = std::max(1u, w >> 1u);
            h = std::max(1u, h >> 1u);
            ++mips;
        }
        mipCount = mips;

        auto texRes = device.createTexture(TextureDesc{
            .type = TextureType::Texture2D,
            .usage = TextureUsageBits::Sampled | TextureUsageBits::Storage,
            .format = Format::RGBA16Sfloat,
            .width = baseWidth,
            .height = baseHeight,
            .depth = 1u,
            .mipCount = mipCount,
            .layerCount = 1u,
            .memoryLocation = MemoryLocation::Device,
        });
        if (!texRes || !*texRes) {
            reset();
            return makeError(texRes ? Error::Failure : texRes.error());
        }
        texture = std::shared_ptr<Texture>(std::move(*texRes));
        auto fullRes = device.createTextureView(*texture, TextureViewDesc{
            .format = Format::RGBA16Sfloat,
            .range = {.baseMip = 0u, .mipCount = mipCount, .baseLayer = 0u, .layerCount = 1u},
        });
        if (!fullRes || !*fullRes) {
            reset();
            return makeError(fullRes ? Error::Failure : fullRes.error());
        }
        fullView = std::shared_ptr<TextureView>(std::move(*fullRes));

        mipViews.reserve(mipCount);
        for (uint32_t m = 0u; m < mipCount; ++m) {
            auto mv = device.createTextureView(*texture, TextureViewDesc{
                .format = Format::RGBA16Sfloat,
                .range = {.baseMip = m, .mipCount = 1u, .baseLayer = 0u, .layerCount = 1u},
            });
            if (!mv || !*mv) {
                reset();
                return makeError(mv ? Error::Failure : mv.error());
            }
            mipViews.emplace_back(std::move(*mv));
        }
        frameWidth = fw;
        frameHeight = fh;
        currentLayout = TextureLayout::Undefined;
        valid = false;
        return {};
    }

    Result<> buildFromOpaque(
        Device& device,
        CommandBuffer& cmd,
        ResourceRegistry& registry,
        TextureView* opaqueColorView,
        TextureView* opaqueDepthView,
        Buffer* cameraBuffer,
        uint32_t fw,
        uint32_t fh,
        float maxRadiance)
    {
        if (opaqueColorView == nullptr || opaqueDepthView == nullptr || cameraBuffer == nullptr ||
            fw == 0u || fh == 0u || !downsampleKernel.valid()) {
            valid = false;
            return {};
        }
        if (auto r = ensureAllocated(device, fw, fh); !r) {
            return r;
        }
        if (auto r = cmd.retainResource(texture); !r) { return r; }
        if (auto r = cmd.retainResource(fullView); !r) { return r; }
        for (const auto& mv : mipViews) {
            if (auto r = cmd.retainResource(mv); !r) { return r; }
        }

        const MemoryBarrierDesc inputsToCompute{
            .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ColorWrite | AccessBits::DepthStencilWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
        };
        const TextureBarrierDesc toGeneral{
            .texture = texture.get(),
            .oldLayout = currentLayout,
            .newLayout = TextureLayout::General,
            .before = (currentLayout == TextureLayout::ShaderRead)
                ? SyncScope{PipelineStageBits::FragmentShader | PipelineStageBits::ComputeShader, AccessBits::ShaderRead}
                : SyncScope{},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .range = {.baseMip = 0u, .mipCount = mipCount, .baseLayer = 0u, .layerCount = 1u},
        };
        if (auto r = cmd.synchronize({.textures = {&toGeneral, 1}, .memory = {&inputsToCompute, 1}}); !r) {
            return r;
        }

        uint32_t curSrcW = fw;
        uint32_t curSrcH = fh;
        TextureView* curSrcColor = opaqueColorView;
        for (uint32_t m = 0u; m < mipCount; ++m) {
            const uint32_t dstW = std::max(1u, baseWidth >> m);
            const uint32_t dstH = std::max(1u, baseHeight >> m);

            ParameterWriter writer(device, registry, RenderFrameContext::from(cmd));
            ShellFurBounceBuildParams bp{};
            bp.camera = writer.bufferSpan<ShellFurCamera>(cameraBuffer);
            bp.srcColor = writer.sampledImageHandle(curSrcColor);
            bp.srcDepth = writer.sampledImageHandle(opaqueDepthView);
            bp.dstMip = writer.storageImageHandle(mipViews[m].get());
            bp.mipLevel = m;
            bp.srcWidth = curSrcW;
            bp.srcHeight = curSrcH;
            bp.dstWidth = dstW;
            bp.dstHeight = dstH;
            bp.maxRadiance = maxRadiance;

            auto encoded = writer.encode(bp, kShellFurBounceABI);
            if (!encoded) { return makeError(encoded.error()); }
            if (auto r = downsampleKernel.dispatch(cmd, *encoded, (dstW + 7u) / 8u, (dstH + 7u) / 8u, 1u); !r) {
                return r;
            }

            const TextureBarrierDesc mipReady{
                .texture = texture.get(),
                .oldLayout = TextureLayout::General,
                .newLayout = TextureLayout::ShaderRead,
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
                .range = {.baseMip = m, .mipCount = 1u, .baseLayer = 0u, .layerCount = 1u},
            };
            if (auto r = cmd.synchronize({.textures = {&mipReady, 1}}); !r) {
                return r;
            }

            curSrcW = dstW;
            curSrcH = dstH;
            curSrcColor = mipViews[m].get();
        }
        currentLayout = TextureLayout::ShaderRead;
        valid = true;
        return {};
    }

    Result<> bindForShading(
        CommandBuffer& cmd,
        ParameterWriter& writer,
        float strength,
        float contactAo,
        float radiusM,
        float maxRadiance,
        ShellFurPassParams& params) const
    {
        if (!valid || !texture || !fullView || currentLayout != TextureLayout::ShaderRead) {
            return {};
        }
        if (auto r = cmd.retainResource(texture); !r) { return r; }
        if (auto r = cmd.retainResource(fullView); !r) { return r; }
        params.ssBouncePyramid = writer.sampledImageHandle(fullView.get());
        params.ssBounceSampler = writer.samplerHandle({
            .addressU = SamplerAddressMode::ClampToEdge,
            .addressV = SamplerAddressMode::ClampToEdge,
        });
        params.hasSsBounce = 1u;
        params.ssBounceMipCount = mipCount;
        params.ssBounceParams[0] = strength;
        params.ssBounceParams[1] = contactAo;
        params.ssBounceParams[2] = radiusM;
        params.ssBounceParams[3] = maxRadiance;
        return {};
    }
};

// Zero-overhead-when-disabled per-pixel fragment overdraw counter + 256-bin GPU histogram readback.
class ShellFurOverdrawTracker {
public:
    static constexpr size_t kReadbackSlots = 2u;

    Result<> compile(Device& device, std::string& log)
    {
        if (auto r = ShaderRegistry::instance().getComputeKernel(
                device,
                {.moduleName = "Features/ShellFur/ShellFur",
                 .entryPointName = "shellFurOverdrawClearMain",
                 .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<ShellFurOverdrawParams>(kShellFurOverdrawABI),
                 .debugName = "ShellFurOverdrawClear"},
                clearKernel_,
                log); !r) {
            return r;
        }
        return ShaderRegistry::instance().getComputeKernel(
            device,
            {.moduleName = "Features/ShellFur/ShellFur",
             .entryPointName = "shellFurOverdrawReduceMain",
             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<ShellFurOverdrawParams>(kShellFurOverdrawABI),
             .debugName = "ShellFurOverdrawReduce"},
            reduceKernel_,
            log);
    }

    std::shared_ptr<Buffer> overdrawBuffer() const { return overdrawBuffer_; }

    Result<> beginFrame(
        Device& device,
        CommandBuffer& cmd,
        ResourceRegistry& registry,
        ParameterWriter& passWriter,
        ShellFurPassParams& passParams,
        ShellFurSubsystem* furSub,
        bool isBlendPass,
        uint32_t w,
        uint32_t h)
    {
        if (w == 0u || h == 0u) {
            return {};
        }
        if (auto r = ensureAllocated(device, w, h); !r) {
            return r;
        }
        publishCompletedSlot(furSub, isBlendPass);

        if (auto r = cmd.retainResource(overdrawBuffer_); !r) { return r; }
        if (auto r = cmd.retainResource(overdrawDepthBuffer_); !r) { return r; }
        if (auto r = cmd.retainResource(histogramBuffer_); !r) { return r; }

        const uint32_t pixelCount = w * h;
        ParameterWriter clearWriter(device, registry, RenderFrameContext::from(cmd));
        ShellFurOverdrawParams op{};
        op.overdrawBuffer = clearWriter.buffer(overdrawBuffer_.get());
        op.overdrawDepthBuffer = clearWriter.buffer(overdrawDepthBuffer_.get());
        op.histogramBuffer = clearWriter.buffer(histogramBuffer_.get());
        op.pixelCount = pixelCount;
        op.statsUintCount = kShellFurOverdrawStatsUints;
        auto encoded = clearWriter.encode(op, kShellFurOverdrawABI);
        if (!encoded) {
            return makeError(encoded.error());
        }
        const uint32_t clearGroups = (std::max(pixelCount, kShellFurOverdrawStatsUints) + 255u) / 256u;
        if (auto r = clearKernel_.dispatch(cmd, *encoded, clearGroups, 1u, 1u); !r) {
            return r;
        }

        const std::array<BufferBarrierDesc, 3> afterClear = {
            BufferBarrierDesc{
                .buffer = overdrawBuffer_.get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::FragmentShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
            },
            BufferBarrierDesc{
                .buffer = overdrawDepthBuffer_.get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::FragmentShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
            },
            BufferBarrierDesc{
                .buffer = histogramBuffer_.get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
            },
        };
        if (auto r = cmd.synchronize({.buffers = {afterClear.data(), afterClear.size()}}); !r) {
            return r;
        }

        passParams.overdrawBuffer = passWriter.buffer(overdrawBuffer_.get());
        passParams.overdrawDepthBuffer = passWriter.buffer(overdrawDepthBuffer_.get());
        passParams.hasOverdrawBuffer = 1u;
        return {};
    }

    Result<> endFrame(
        Device& device,
        CommandBuffer& cmd,
        ResourceRegistry& registry,
        uint32_t w,
        uint32_t h,
        uint64_t frameIndex)
    {
        if (!overdrawBuffer_ || !histogramBuffer_ || w == 0u || h == 0u) {
            return {};
        }

        const BufferBarrierDesc fragToRead{
            .buffer = overdrawBuffer_.get(),
            .before = {PipelineStageBits::FragmentShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
        };
        if (auto r = cmd.synchronize({.buffers = {&fragToRead, 1}}); !r) {
            return r;
        }

        const uint32_t pixelCount = w * h;
        ParameterWriter reduceWriter(device, registry, RenderFrameContext::from(cmd));
        ShellFurOverdrawParams op{};
        op.overdrawBuffer = reduceWriter.buffer(overdrawBuffer_.get());
        op.overdrawDepthBuffer = reduceWriter.buffer(overdrawDepthBuffer_.get());
        op.histogramBuffer = reduceWriter.buffer(histogramBuffer_.get());
        op.pixelCount = pixelCount;
        op.statsUintCount = kShellFurOverdrawStatsUints;
        auto encoded = reduceWriter.encode(op, kShellFurOverdrawABI);
        if (!encoded) {
            return makeError(encoded.error());
        }
        const uint32_t reduceGroups = (pixelCount + 255u) / 256u;
        if (auto r = reduceKernel_.dispatch(cmd, *encoded, reduceGroups, 1u, 1u); !r) {
            return r;
        }

        const BufferBarrierDesc reduceToCopy{
            .buffer = histogramBuffer_.get(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead},
        };
        if (auto r = cmd.synchronize({.buffers = {&reduceToCopy, 1}}); !r) {
            return r;
        }

        ReadbackSlot& slot = readbackSlots_[slotCursor_];
        const uint64_t statsBytes = static_cast<uint64_t>(kShellFurOverdrawStatsUints) * sizeof(uint32_t);
        auto srcSlice = histogramBuffer_->slice({.offset = 0u, .size = statsBytes});
        auto dstSlice = slot.buffer->slice({.offset = 0u, .size = statsBytes});
        if (!srcSlice || !dstSlice) {
            return makeError(Error::InvalidArgument);
        }
        if (auto r = cmd.retainResource(slot.buffer); !r) { return r; }
        if (auto r = cmd.copyBuffer(*srcSlice, *dstSlice); !r) { return r; }

        slot.width = w;
        slot.height = h;
        slot.frameIndex = frameIndex;
        slot.pending = true;
        slotCursor_ = (slotCursor_ + 1u) % kReadbackSlots;
        return {};
    }

private:
    struct ReadbackSlot {
        std::shared_ptr<Buffer> buffer;
        uint32_t width = 0;
        uint32_t height = 0;
        uint64_t frameIndex = 0;
        bool pending = false;
    };

    Result<> ensureAllocated(Device& device, uint32_t w, uint32_t h)
    {
        const uint64_t pixelBytes = static_cast<uint64_t>(w) * static_cast<uint64_t>(h) * sizeof(uint32_t);
        if (!overdrawBuffer_ || !overdrawDepthBuffer_ || width_ != w || height_ != h) {
            const BufferDesc perPixelDesc{
                .size = std::max<uint64_t>(pixelBytes, 16u),
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::Device,
            };
            auto odRes = device.createBuffer(perPixelDesc);
            if (!odRes || !*odRes) {
                return makeError(odRes ? Error::Failure : odRes.error());
            }
            auto odDepthRes = device.createBuffer(perPixelDesc);
            if (!odDepthRes || !*odDepthRes) {
                return makeError(odDepthRes ? Error::Failure : odDepthRes.error());
            }
            overdrawBuffer_ = std::shared_ptr<Buffer>(std::move(*odRes));
            overdrawDepthBuffer_ = std::shared_ptr<Buffer>(std::move(*odDepthRes));
            width_ = w;
            height_ = h;
            for (auto& slot : readbackSlots_) {
                slot.pending = false;
            }
        }
        const uint64_t statsBytes = static_cast<uint64_t>(kShellFurOverdrawStatsUints) * sizeof(uint32_t);
        if (!histogramBuffer_) {
            auto histRes = device.createBuffer(BufferDesc{
                .size = statsBytes,
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource | BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::Device,
            });
            if (!histRes || !*histRes) {
                return makeError(histRes ? Error::Failure : histRes.error());
            }
            histogramBuffer_ = std::shared_ptr<Buffer>(std::move(*histRes));
        }
        for (auto& slot : readbackSlots_) {
            if (!slot.buffer) {
                auto rbRes = device.createBuffer(BufferDesc{
                    .size = statsBytes,
                    .usage = BufferUsageBits::TransferDestination,
                    .memoryLocation = MemoryLocation::HostReadback,
                });
                if (!rbRes || !*rbRes) {
                    return makeError(rbRes ? Error::Failure : rbRes.error());
                }
                slot.buffer = std::shared_ptr<Buffer>(std::move(*rbRes));
                slot.pending = false;
            }
        }
        return {};
    }

    void publishCompletedSlot(ShellFurSubsystem* furSub, bool isBlendPass)
    {
        ReadbackSlot& slot = readbackSlots_[slotCursor_];
        if (!slot.pending || !slot.buffer || slot.width == 0u || slot.height == 0u) {
            return;
        }
        slot.pending = false;

        std::array<uint32_t, kShellFurOverdrawStatsUints> data{};
        if (!readHostBuffer(slot.buffer.get(), data.data(), data.size() * sizeof(uint32_t))) {
            return;
        }

        ShellFurOverdrawStats stats{};
        stats.width = slot.width;
        stats.height = slot.height;
        stats.totalPixels = data[259] != 0u ? data[259] : (slot.width * slot.height);
        stats.totalInvocations = data[256];
        stats.coveredPixels = data[257];
        stats.maxOverdraw = data[258];
        stats.averageOverdraw = (stats.coveredPixels > 0u)
            ? static_cast<float>(double(stats.totalInvocations) / double(stats.coveredPixels))
            : 0.0f;
        stats.fullFrameAverageOverdraw = (stats.totalPixels > 0u)
            ? static_cast<float>(double(stats.totalInvocations) / double(stats.totalPixels))
            : 0.0f;

        auto percentileOverCovered = [&](double q) -> uint32_t {
            if (stats.coveredPixels == 0u) {
                return 0u;
            }
            const uint64_t target = std::clamp<uint64_t>(
                static_cast<uint64_t>(std::ceil(q * double(stats.coveredPixels))),
                1u,
                stats.coveredPixels);
            uint64_t accum = 0u;
            for (uint32_t bin = 1u; bin < kShellFurOverdrawHistogramBins; ++bin) {
                accum += data[bin];
                if (accum >= target) {
                    return bin;
                }
            }
            return stats.maxOverdraw;
        };

        stats.p50Overdraw = percentileOverCovered(0.50);
        stats.p95Overdraw = percentileOverCovered(0.95);
        stats.p99Overdraw = percentileOverCovered(0.99);
        stats.valid = true;

        if (furSub != nullptr) {
            furSub->setLastOverdrawStats(isBlendPass, stats);
        }

        const double coveredPct = (stats.totalPixels > 0u)
            ? (100.0 * double(stats.coveredPixels) / double(stats.totalPixels))
            : 0.0;
        spdlog::info(
            "[ShellFurOverdraw] pass={} frame={} {}x{} covered={}/{} ({:.2f}%) invocations={} avg={:.2f} fullAvg={:.2f} p50={} p95={} p99={} max={}",
            isBlendPass ? "ShellFurBlendPass" : "ShellFurVisibilityPass",
            slot.frameIndex,
            stats.width,
            stats.height,
            stats.coveredPixels,
            stats.totalPixels,
            coveredPct,
            stats.totalInvocations,
            stats.averageOverdraw,
            stats.fullFrameAverageOverdraw,
            stats.p50Overdraw,
            stats.p95Overdraw,
            stats.p99Overdraw,
            stats.maxOverdraw);
    }

    ComputeKernel clearKernel_;
    ComputeKernel reduceKernel_;
    std::shared_ptr<Buffer> overdrawBuffer_;
    std::shared_ptr<Buffer> overdrawDepthBuffer_;
    std::shared_ptr<Buffer> histogramBuffer_;
    std::array<ReadbackSlot, kReadbackSlots> readbackSlots_{};
    size_t slotCursor_ = 0u;
    uint32_t width_ = 0u;
    uint32_t height_ = 0u;
};

// GPU-driven Compute Pre-Cull + Current-Frame Per-Layer HZB + Compacted Indirect Draw Mesh Tasks.
// Eliminates redundant per-layer Task Shader culling (26x on Blend) and provides global outer->inner + front->back order on Deferred.
class ShellFurIndirectCuller {
public:
    Result<> compile(Device& device, std::string& log)
    {
        auto compileK = [&](const char* entry, const char* dbg, ComputeKernel& out) -> Result<> {
            return ShaderRegistry::instance().getComputeKernel(
                device,
                {.moduleName = "Features/ShellFur/ShellFur",
                 .entryPointName = entry,
                 .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
                {.parameters = parameterAbi<ShellFurPreCullParams>(kShellFurPreCullABI),
                 .debugName = dbg},
                out,
                log);
        };
        if (auto r = compileK("shellFurPreCullClearMain", "ShellFurPreCullClear", clearKernel_); !r) { return r; }
        if (auto r = compileK("shellFurPreCullClustersMain", "ShellFurPreCullClusters", clusterKernel_); !r) { return r; }
        if (auto r = compileK("shellFurFinPreCullMain", "ShellFurFinPreCull", finKernel_); !r) { return r; }
        if (auto r = compileK("shellFurPreCullCountBucketsMain", "ShellFurPreCullCountBuckets", countKernel_); !r) { return r; }
        if (auto r = compileK("shellFurPreCullBuildOffsetsMain", "ShellFurPreCullBuildOffsets", offsetsKernel_); !r) { return r; }
        return compileK("shellFurPreCullScatterMain", "ShellFurPreCullScatter", scatterKernel_);
    }

    Result<> execute(
        Device& device,
        CommandBuffer& cmd,
        ResourceRegistry& registry,
        ParameterWriter& passWriter,
        ShellFurPassParams& passParams,
        const ShellFurSnapshot& snap,
        Buffer* cameraBuffer,
        const ShellFurHZBHistory& hzb,
        uint32_t maxShellCount,
        uint32_t renderModeOverride = 0xFFFFFFFFu,
        uint32_t hybridSplitMode = 0u,
        float hybridSplitFrac = 0.62f)
    {
        const uint32_t clusterCount = snap.clusterCount;
        const uint32_t finClusterCount = snap.finClusterCount;
        const uint32_t clampedMaxShells = std::clamp(maxShellCount, 1u, kShellFurMaxShellCount);
        const uint32_t maxShellTasks = std::max<uint32_t>(clusterCount * clampedMaxShells, 1u);
        if (auto r = ensureAllocated(device, clusterCount, finClusterCount, maxShellTasks); !r) {
            return r;
        }

        if (auto r = cmd.retainResource(visibleClustersBuffer_); !r) { return r; }
        if (auto r = cmd.retainResource(shellTasksBuffer_); !r) { return r; }
        if (auto r = cmd.retainResource(visibleFinClustersBuffer_); !r) { return r; }
        if (auto r = cmd.retainResource(stateBuffer_); !r) { return r; }

        ParameterWriter preWriter(device, registry, RenderFrameContext::from(cmd));
        ShellFurPreCullParams pc{};
        pc.clusters = preWriter.bufferSpan<ShellFurCluster>(snap.clustersBuffer.get());
        if (snap.finClustersBuffer && finClusterCount > 0u) {
            pc.finClusters = preWriter.bufferSpan<ShellFurFinCluster>(snap.finClustersBuffer.get());
        }
        pc.instances = preWriter.bufferSpan<ShellFurInstanceGPU>(snap.instancesBuffer.get());
        pc.camera = preWriter.bufferSpan<ShellFurCamera>(cameraBuffer);
        if (passParams.enableHzbCull != 0u && hzb.valid && hzb.fullView && hzb.currentLayout == TextureLayout::ShaderRead) {
            if (auto r = cmd.retainResource(hzb.texture); !r) { return r; }
            if (auto r = cmd.retainResource(hzb.fullView); !r) { return r; }
            pc.hzbTexture = preWriter.sampledImageHandle(hzb.fullView.get());
            pc.hasHzb = 1u;
            pc.hzbSizeMipCount[0] = hzb.hzbWidth;
            pc.hzbSizeMipCount[1] = hzb.hzbHeight;
            pc.hzbSizeMipCount[2] = hzb.mipCount;
            pc.hzbSizeMipCount[3] = 0u;
        }
        pc.visibleClustersBuffer = preWriter.buffer(visibleClustersBuffer_.get());
        pc.shellTasksBuffer = preWriter.buffer(shellTasksBuffer_.get());
        pc.visibleFinClustersBuffer = preWriter.buffer(visibleFinClustersBuffer_.get());
        pc.stateBuffer = preWriter.buffer(stateBuffer_.get());
        const bool isCorePrepass = (hybridSplitMode == 1u);
        if (!isCorePrepass && passParams.hasStatsBuffer != 0u && snap.gpuStatsBuffer) {
            pc.statsBuffer = preWriter.buffer(snap.gpuStatsBuffer.get());
            pc.hasStatsBuffer = 1u;
        }
        pc.width = passParams.width;
        pc.height = passParams.height;
        pc.clusterCount = clusterCount;
        pc.finClusterCount = finClusterCount;
        pc.instanceCount = snap.instanceCount;
        pc.maxShellCount = clampedMaxShells;
        pc.renderMode = (renderModeOverride != 0xFFFFFFFFu) ? renderModeOverride : passParams.renderMode;
        pc.enableAdaptiveLod = passParams.enableAdaptiveLod;
        pc.enableFins = isCorePrepass ? 0u : passParams.enableFins;
        pc.enableNormalConeCull = passParams.enableNormalConeCull;
        pc.enableHzbCull = passParams.enableHzbCull;
        pc.debugView = passParams.debugView;
        pc.maxShellTaskCapacity = maxShellTaskCapacity_;
        pc.hybridSplitMode = hybridSplitMode;
        if (hybridSplitMode != 0u) {
            pc.hybridSplitFracBits = std::bit_cast<uint32_t>(std::clamp(hybridSplitFrac, 0.15f, 0.85f));
        }

        auto encoded = preWriter.encode(pc, kShellFurPreCullABI);
        if (!encoded) {
            return makeError(encoded.error());
        }

        // Pass 0: Clear state, bucket counters, viewZ extrema, and indirect commands.
        const uint32_t clearGroups = (kShellFurPreCullStateUints + 255u) / 256u;
        if (auto r = clearKernel_.dispatch(cmd, *encoded, clearGroups, 1u, 1u); !r) { return r; }
        const BufferBarrierDesc afterClear{
            .buffer = stateBuffer_.get(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        };
        if (auto r = cmd.synchronize({.buffers = {&afterClear, 1}}); !r) { return r; }

        // Pass 1 + 1b: Per-cluster shell pre-cull (with per-shell-height current-frame HZB) & fin cluster pre-cull.
        if (clusterCount > 0u) {
            if (auto r = clusterKernel_.dispatch(cmd, *encoded, (clusterCount + 63u) / 64u, 1u, 1u); !r) { return r; }
        }
        if (pc.enableFins != 0u && finClusterCount > 0u) {
            if (auto r = finKernel_.dispatch(cmd, *encoded, (finClusterCount + 63u) / 64u, 1u, 1u); !r) { return r; }
        }

        const std::array<BufferBarrierDesc, 2> afterPass1 = {
            BufferBarrierDesc{
                .buffer = stateBuffer_.get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::ComputeShader | PipelineStageBits::DrawIndirect,
                          AccessBits::ShaderRead | AccessBits::ShaderWrite | AccessBits::IndirectRead},
            },
            BufferBarrierDesc{
                .buffer = visibleClustersBuffer_.get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead},
            },
        };
        if (auto r = cmd.synchronize({.buffers = {afterPass1.data(), afterPass1.size()}}); !r) { return r; }

        auto scatterSlice = stateBuffer_->slice({.offset = kShellFurStateScatterCmdOffset * sizeof(uint32_t), .size = 12u});
        if (!scatterSlice) { return makeError(Error::InvalidArgument); }

        // Pass 2: Count per-bucket tasks (Blend: inner->outer; Deferred: outer->inner + 4-quartile front->back).
        if (auto r = countKernel_.dispatchIndirect(cmd, *encoded, *scatterSlice); !r) { return r; }
        const BufferBarrierDesc afterCount{
            .buffer = stateBuffer_.get(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        };
        if (auto r = cmd.synchronize({.buffers = {&afterCount, 1}}); !r) { return r; }

        // Pass 3: Single-workgroup 256-bucket exclusive prefix sum + indirect MeshTask command emission.
        if (auto r = offsetsKernel_.dispatch(cmd, *encoded, 1u, 1u, 1u); !r) { return r; }
        const BufferBarrierDesc afterOffsets{
            .buffer = stateBuffer_.get(),
            .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        };
        if (auto r = cmd.synchronize({.buffers = {&afterOffsets, 1}}); !r) { return r; }

        // Pass 4: Scatter compacted ordered (cluster, layer) tasks into shellTasksBuffer.
        if (auto r = scatterKernel_.dispatchIndirect(cmd, *encoded, *scatterSlice); !r) { return r; }

        const std::array<BufferBarrierDesc, 3> readyForDraw = {
            BufferBarrierDesc{
                .buffer = stateBuffer_.get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::DrawIndirect | PipelineStageBits::PreRasterization,
                          AccessBits::IndirectRead | AccessBits::ShaderRead},
            },
            BufferBarrierDesc{
                .buffer = shellTasksBuffer_.get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::PreRasterization, AccessBits::ShaderRead},
            },
            BufferBarrierDesc{
                .buffer = visibleFinClustersBuffer_.get(),
                .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                .after = {PipelineStageBits::PreRasterization, AccessBits::ShaderRead},
            },
        };
        if (auto r = cmd.synchronize({.buffers = {readyForDraw.data(), readyForDraw.size()}}); !r) { return r; }

        passParams.indirectShellTasks = passWriter.bufferSpan<uint32_t>(shellTasksBuffer_.get());
        passParams.visibleFinClusters = passWriter.bufferSpan<uint32_t>(visibleFinClustersBuffer_.get());
        passParams.indirectMeta = passWriter.bufferSpan<uint32_t>(
            stateBuffer_.get(),
            BufferRange{.offset = kShellFurStateMetaOffset * sizeof(uint32_t), .size = 4u * sizeof(uint32_t)});
        passParams.useIndirectPreCull = 1u;
        return {};
    }

    Result<BufferSlice> shellIndirectSlice() const
    {
        if (!stateBuffer_) { return makeError(Error::InvalidArgument); }
        return stateBuffer_->slice({.offset = kShellFurStateShellCmdOffset * sizeof(uint32_t), .size = 12u});
    }

    Result<BufferSlice> finIndirectSlice() const
    {
        if (!stateBuffer_) { return makeError(Error::InvalidArgument); }
        return stateBuffer_->slice({.offset = kShellFurStateFinCmdOffset * sizeof(uint32_t), .size = 12u});
    }

private:
    Result<> ensureAllocated(Device& device, uint32_t clusterCount, uint32_t finClusterCount, uint32_t maxShellTasks)
    {
        const uint32_t reqClusters = std::max(clusterCount, 1u);
        const uint32_t reqFins = std::max(finClusterCount, 1u);
        const uint32_t reqTasks = std::max(maxShellTasks, 1u);

        if (!visibleClustersBuffer_ || clusterCapacity_ < reqClusters) {
            const uint32_t cap = std::max(reqClusters, clusterCapacity_ * 2u);
            auto res = device.createBuffer(BufferDesc{
                .size = static_cast<uint64_t>(cap) * 4u * sizeof(uint32_t),
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::Device,
            });
            if (!res || !*res) { return makeError(res ? Error::Failure : res.error()); }
            visibleClustersBuffer_ = std::shared_ptr<Buffer>(std::move(*res));
            clusterCapacity_ = cap;
        }
        if (!shellTasksBuffer_ || maxShellTaskCapacity_ < reqTasks) {
            const uint32_t cap = std::max(reqTasks, maxShellTaskCapacity_ * 2u);
            auto res = device.createBuffer(BufferDesc{
                .size = static_cast<uint64_t>(cap) * 2u * sizeof(uint32_t),
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            });
            if (!res || !*res) { return makeError(res ? Error::Failure : res.error()); }
            shellTasksBuffer_ = std::shared_ptr<Buffer>(std::move(*res));
            maxShellTaskCapacity_ = cap;
        }
        if (!visibleFinClustersBuffer_ || finCapacity_ < reqFins) {
            const uint32_t cap = std::max(reqFins, finCapacity_ * 2u);
            auto res = device.createBuffer(BufferDesc{
                .size = static_cast<uint64_t>(cap) * sizeof(uint32_t),
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage | BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            });
            if (!res || !*res) { return makeError(res ? Error::Failure : res.error()); }
            visibleFinClustersBuffer_ = std::shared_ptr<Buffer>(std::move(*res));
            finCapacity_ = cap;
        }
        if (!stateBuffer_) {
            auto res = device.createBuffer(BufferDesc{
                .size = static_cast<uint64_t>(kShellFurPreCullStateUints) * sizeof(uint32_t),
                .structureStride = sizeof(uint32_t),
                .usage = BufferUsageBits::Storage | BufferUsageBits::Indirect | BufferUsageBits::ShaderDeviceAddress,
                .memoryLocation = MemoryLocation::Device,
            });
            if (!res || !*res) { return makeError(res ? Error::Failure : res.error()); }
            stateBuffer_ = std::shared_ptr<Buffer>(std::move(*res));
        }
        return {};
    }

    ComputeKernel clearKernel_;
    ComputeKernel clusterKernel_;
    ComputeKernel finKernel_;
    ComputeKernel countKernel_;
    ComputeKernel offsetsKernel_;
    ComputeKernel scatterKernel_;
    std::shared_ptr<Buffer> visibleClustersBuffer_;
    std::shared_ptr<Buffer> shellTasksBuffer_;
    std::shared_ptr<Buffer> visibleFinClustersBuffer_;
    std::shared_ptr<Buffer> stateBuffer_;
    uint32_t clusterCapacity_ = 0u;
    uint32_t finCapacity_ = 0u;
    uint32_t maxShellTaskCapacity_ = 0u;
};

Result<> compileShellFurShaderStage(
    Device& device,
    const char* entryPoint,
    bool meshStage,
    std::unique_ptr<ShaderModule>& outMod,
    std::string& log)
{
    static constexpr const char* kMeshCaps[] = {"spvMeshShadingEXT", "spvGroupNonUniformBallot"};
    static constexpr const char* kBasicCaps[] = {"spvGroupNonUniformBallot"};
    SlangShaderDesc sd{
        .moduleName = "Features/ShellFur/ShellFur",
        .entryPointName = entryPoint,
        .searchPath = PROJECT_SOURCE_DIR "/Shaders",
        .capabilities = meshStage
            ? std::span<const char* const>{kMeshCaps, std::size(kMeshCaps)}
            : std::span<const char* const>{kBasicCaps, std::size(kBasicCaps)},
    };
    auto compiled = ShaderRegistry::instance().getShader(sd, log);
    if (!compiled) {
        return makeError(compiled.error());
    }
    auto mod = ShaderRegistry::instance().getShaderModule(device, {.spirv = compiled->spirv, .debugName = entryPoint});
    if (!mod) {
        return makeError(mod.error());
    }
    outMod = std::move(*mod);
    return {};
}

void bindLightingEnvironmentAndShadows(
    RenderGraphExecutionContext& context,
    Device& device,
    CommandBuffer& commands,
    ParameterWriter& writer,
    ShellFurPassParams& params)
{
    const auto& props = context.properties();
    params.debugView = parseDebugView(props);
    params.lumenGiParams[2] = shellFurFloat(props, "alphaScale", 1.0f, 0.25f, 2.5f);

    // Real-time scene lights
    std::vector<ShellFurSceneLight> lights;
    if (props.value("useSceneLights", true)) {
        collectShellFurSceneLights(context.world(), lights);
    }
    if (!lights.empty()) {
        if (auto lightBuf = uploadTransientHostBuffer(
                device, commands, lights.data(), lights.size() * sizeof(ShellFurSceneLight));
            lightBuf) {
            params.sceneLights = writer.bufferSpan<ShellFurSceneLight>(lightBuf->get());
            params.sceneLightCount = static_cast<uint32_t>(lights.size());
        }
    }

    // Fallback studio key light + ambient fill
    const float3 keyDir = unit3(shellFurVec3(props, "keyLightDirection", float3(0.55f, 0.72f, 0.42f)), float3(0.55f, 0.72f, 0.42f));
    params.keyLightDir[0] = keyDir.x;
    params.keyLightDir[1] = keyDir.y;
    params.keyLightDir[2] = keyDir.z;
    params.keyLightDir[3] = shellFurFloat(props, "fallbackKeyIntensity", 2.8f, 0.0f, 30.0f);

    const float3 ambFill = shellFurVec3(props, "ambientFill", float3(0.28f, 0.30f, 0.34f));
    params.ambientFill[0] = ambFill.x;
    params.ambientFill[1] = ambFill.y;
    params.ambientFill[2] = ambFill.z;
    params.ambientFill[3] = 1.0f;

    // 3D World-space VSM shadow faces
    if (auto worldShadows = context.inputBuffer("worldShadowFaces");
        worldShadows.valid() && worldShadows.desc().size >= sizeof(VirtualShadowMapWorldFace)) {
        params.worldShadowFaces = writer.buffer(worldShadows.buffer());
        params.hasWorldShadows = 1u;
    }

    // Environment Lighting Subsystem (HDRI L2 SH + 8-mip GGX prefiltered specular)
    if (props.value("useEnvironmentLighting", true)) {
        if (const auto* envRes = context.resources<EnvironmentResourceSet>()) {
            const auto& env = envRes->lighting;
            if (env.settings.enabled) {
                const float envScale = shellFurFloat(props, "envIntensity", 1.0f, 0.0f, 10.0f);
                params.envParams[0] = env.settings.intensity * envScale;
                params.envParams[1] = env.settings.rotationDegrees * (std::numbers::pi_v<float> / 180.0f);
                params.envParams[2] = shellFurFloat(props, "envSpecularScale", 1.0f, 0.0f, 5.0f);
                params.envParams[3] = 1.0f;
                if (env.sphericalHarmonicsBuffer != nullptr) {
                    params.envIrradianceSH = writer.bufferSpan<float[4]>(env.sphericalHarmonicsBuffer);
                    params.hasEnvIBL = 1u;
                }
                if (env.prefilteredSpecularView != nullptr && env.prefilteredSpecularSampler != nullptr) {
                    params.envPrefilteredTex = writer.sampledImageHandle(env.prefilteredSpecularView);
                    params.envPrefilteredSampler = writer.samplerHandle(*env.prefilteredSpecularSampler);
                    params.hasEnvPrefilteredTex = 1u;
                }
            }
        }
    }

    // Optional Lumen TranslucencyVolume 3D SH1 GI
    const auto giAmbient = context.inputTexture("giAmbient");
    const auto giDirectional = context.inputTexture("giDirectional");
    const auto giGrid = context.inputBuffer("giGrid");
    if (giAmbient.valid() && giDirectional.valid() && giGrid.valid() &&
        giAmbient.desc().depth > 0u && giGrid.desc().size >= sizeof(params.lumenGiGridZ)) {
        if (readHostBuffer(giGrid.buffer(), params.lumenGiGridZ, sizeof(params.lumenGiGridZ))) {
            params.lumenGiAmbient = writer.sampledImageHandle(giAmbient.view());
            params.lumenGiDirectional = writer.sampledImageHandle(giDirectional.view());
            params.lumenGiSampler = writer.samplerHandle({});
            params.hasLumenGi = 1u;
            params.lumenGiParams[0] = static_cast<float>(giAmbient.desc().depth);
            params.lumenGiParams[1] = shellFurFloat(props, "lumenGiIntensity", 1.0f, 0.0f, 5.0f);
        }
    }
}

void pushCommonSettings(std::vector<RenderGraphRuntimeSetting>& settings)
{
    settings.push_back(runtimeBoolSetting("autoAttachPrimaryMesh", "Auto-Attach to Primary Scene Mesh", true, true));
    settings.push_back(runtimeBoolSetting("overrideParameters", "Override Scene Fur Parameters", true, true));
    settings.push_back(runtimeIntSetting("shellCount", "Shell Layer Count", 24, 1, int(kShellFurMaxShellCount)));
    settings.push_back(runtimeFloatSetting("furLength", "Fur Length (m)", 0.045f, 0.002f, 0.25f));
    settings.push_back(runtimeFloatSetting("strandDensity", "Strand Density", 140.0f, 16.0f, 400.0f));
    settings.push_back(runtimeFloatSetting("strandRadius", "Strand Radius", 0.50f, 0.1f, 0.9f));
    settings.push_back(runtimeFloatSetting("clumpStrength", "Clump Strength", 0.38f, 0.0f, 1.0f));
    settings.push_back(runtimeFloatSetting("combStrength", "Comb Bend Strength", 0.45f, 0.0f, 1.5f));
    settings.push_back(runtimeFloatSetting("microParallaxSteps", "Inter-Shell Micro-Parallax Steps", 2.0f, 0.0f, 4.0f));
    settings.push_back(runtimeFloatSetting("guardHairStrength", "Guard Hair Strength (Dual-Freq)", 0.55f, 0.0f, 1.0f));
    settings.push_back(runtimeFloatSetting("guardHairDensityRatio", "Guard Hair Freq Ratio", 0.42f, 0.15f, 0.85f));
    settings.push_back(runtimeFloatSetting("guardHairTipBoost", "Guard Hair Tip Sheen Boost", 0.35f, 0.0f, 1.0f));
    settings.push_back(runtimeFloatSetting("uvFilterStrength", "UV Derivative Anti-Flicker Filter", 1.0f, 0.0f, 1.0f));
    settings.push_back(runtimeFloatSetting("colorMapStrength", "Color Tint Map Strength", 1.0f, 0.0f, 1.0f));
    settings.push_back(runtimeFloatSetting("alphaScale", "Alpha / Coverage Scale", 1.0f, 0.25f, 2.5f));
    settings.push_back(runtimeBoolSetting("enableAdaptiveLod", "Screen-Space Adaptive Shell LOD", true, true));
    settings.push_back(runtimeBoolSetting("enableNormalConeCull", "Cluster Normal-Cone Backface Cull", true, true));
    settings.push_back(runtimeBoolSetting("enableHzbCull", "Current-Frame HZB Occlusion Cull", true, true));
    settings.push_back(runtimeBoolSetting("useIndirectPreCull", "Compute Pre-Cull + Indirect Draw", true, true));
    settings.push_back(runtimeBoolSetting("enableProxySimplification", "High-Density Proxy Meshlet LOD", true, true));
    settings.push_back(runtimeIntSetting("proxyTargetTriangles", "Proxy Target Triangles", 16000, 1024, 200000));
    settings.push_back(runtimeBoolSetting("enableFins", "Grazing-Angle Silhouette Fins", true, true));
    settings.push_back(runtimeFloatSetting("finGrazingThreshold", "Fin Grazing Threshold", 0.42f, 0.05f, 0.95f));
    settings.push_back(runtimeFloatSetting("finOpacity", "Fin Opacity", 0.85f, 0.0f, 2.0f));
    settings.push_back(runtimeFloatSetting("windStrength", "Wind Strength (m)", 0.004f, 0.0f, 0.08f));
    settings.push_back(runtimeFloatSetting("windTurbulence", "Wind Turbulence", 0.45f, 0.0f, 4.0f));
    settings.push_back(runtimeFloatSetting("stiffness", "Spring Stiffness", 28.0f, 1.0f, 200.0f));
    settings.push_back(runtimeFloatSetting("damping", "Spring Damping", 6.5f, 0.0f, 50.0f));
    settings.push_back(runtimeFloatSetting("inertiaScale", "Motion Inertia Scale", 1.0f, 0.0f, 5.0f));
    settings.push_back(runtimeEnumSetting("shadingModel", "Shading Model", "rtxcrFarField",
                                          {{"RTXCR Far-Field BCSDF", "rtxcrFarField"},
                                           {"Kajiya-Kay + Fuzz", "kajiyaKayFuzz"}}));
    settings.push_back(runtimeEnumSetting("debugView", "Debug Visualization", "shaded",
                                          {{"Shaded", "shaded"},
                                           {"Shell Height", "shellHeight"},
                                           {"Hair Tangent", "hairTangent"},
                                           {"Self-Shadow", "selfShadow"},
                                           {"Coverage", "coverage"},
                                           {"LOD Heatmap", "lodHeatmap"},
                                           {"Fins Only", "finsOnly"},
                                           {"Overdraw Heatmap", "overdraw"}}));
    settings.push_back(runtimeBoolSetting("collectOverdrawStats", "Collect Per-Pixel Overdraw Stats", false, false));
}

// ============================================================================
// Pass 1: ShellFurVisibilityPass (Path 1: Deferred Stochastic Cutout Raster)
// ============================================================================
class ShellFurVisibilityPass final : public RenderGraphPass {
public:
    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{ShellFurSubsystem::kSubsystemId};
        return required;
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        std::vector<RenderGraphRuntimeSetting> s;
        pushCommonSettings(s);
        return s;
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection r;
        r.addTextureInput("opaqueDepth", "Optional opaque reversed-Z depth (VBuffer.depth)")
            .sampledRead()
            .setOptional();
        r.addBufferInput("rasterInfo", "Optional VBuffer frame camera & Halton jitter")
            .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo))
            .shaderRead()
            .setOptional();

        auto& vis0 = r.addTextureOutput("furVis0", "Compact Fur Visibility Buffer 0 (instance, normal, tangent, variation)")
                         .colorWrite()
                         .transient(RenderGraphInitialization::FullOverwrite);
        vis0.format = Format::RGBA32Uint;
        vis0.usage = vis0.usage | TextureUsageBits::Sampled;

        auto& vis1 = r.addTextureOutput("furVis1", "Compact Fur Visibility Buffer 1 (worldPos.xyz, shellHeight)")
                         .colorWrite()
                         .transient(RenderGraphInitialization::FullOverwrite);
        vis1.format = Format::RGBA32Sfloat;
        vis1.usage = vis1.usage | TextureUsageBits::Sampled;

        auto& depth = r.addTextureOutput("furDepth", "Merged reversed-Z opaque + fur hardware depth")
                          .depthStencilWrite()
                          .transient(RenderGraphInitialization::FullOverwrite);
        depth.format = Format::D32Sfloat;
        depth.usage = depth.usage | TextureUsageBits::Sampled;
        return r;
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        device_ = context.device;
        if (device_ == nullptr) { return makeError(Error::InvalidArgument); }
        const auto& caps = device_->capabilities();
        if (!caps.taskShader || !caps.meshShader || !caps.bindlessDescriptorHeap) {
            log = "ShellFurVisibilityPass requires taskShader, meshShader, and bindlessDescriptorHeap";
            return makeError(Error::Unsupported);
        }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurSeedVertMain", false, seedVS_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurDepthSeedFragMain", false, seedFS_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurTaskMain", true, taskShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurMeshMain", true, meshShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurMeshIndirectMain", true, meshIndirectShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurDeferredFragmentMain", false, fragShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurDeferredOverdrawFragmentMain", false, fragOverdrawShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurFinTaskMain", true, finTaskShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurFinMeshMain", true, finMeshShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurFinDeferredFragmentMain", false, finFragShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurFinDeferredOverdrawFragmentMain", false, finFragOverdrawShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurHzbDownsampleMain", false, hzbShader_, log); !r) { return r; }
        auto hzbPipe = ShaderRegistry::instance().getComputePipeline(*device_, ComputePipelineDesc{
            .computeShader = {hzbShader_.get()},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(GPUBufferSpan),
        });
        if (!hzbPipe) {
            log = "ShellFurVisibilityPass failed to create HZB downsample pipeline";
            return makeError(hzbPipe.error());
        }
        hzbPipeline_ = std::move(*hzbPipe);

        // Depth seed pipeline: writes only SV_Depth (ColorWriteMaskBits::None on both color attachments).
        ColorBlendState seedBlend{};
        seedBlend.attachments[0].colorWriteMask = ColorWriteMaskBits::None;
        seedBlend.attachments[1].colorWriteMask = ColorWriteMaskBits::None;
        auto seedPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .vertexShader = {seedVS_.get()},
            .fragmentShader = {seedFS_.get()},
            .colorFormats = {Format::RGBA32Uint, Format::RGBA32Sfloat},
            .colorAttachmentCount = 2u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::Always},
            .colorBlend = seedBlend,
            .usesBindlessHeap = true,
        });
        if (!seedPipe) {
            log = "ShellFurVisibilityPass failed to create depth seed pipeline";
            return makeError(seedPipe.error());
        }
        seedPipeline_ = std::move(*seedPipe);

        // Deferred stochastic cutout shell pipeline: outer->inner Early-Z Reversed-Z.
        auto furPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .taskShader = {taskShader_.get()},
            .meshShader = {meshShader_.get()},
            .fragmentShader = {fragShader_.get()},
            .colorFormats = {Format::RGBA32Uint, Format::RGBA32Sfloat},
            .colorAttachmentCount = 2u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::Back, .frontFace = FrontFace::CounterClockwise},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::GreaterEqual},
            .usesBindlessHeap = true,
        });
        if (!furPipe) {
            log = "ShellFurVisibilityPass failed to create mesh raster pipeline";
            return makeError(furPipe.error());
        }
        furPipeline_ = std::move(*furPipe);

        // Deferred stochastic Silhouette Fin pipeline: double-sided grazing contour fins sharing Fur V-Buffer.
        auto finPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .taskShader = {finTaskShader_.get()},
            .meshShader = {finMeshShader_.get()},
            .fragmentShader = {finFragShader_.get()},
            .colorFormats = {Format::RGBA32Uint, Format::RGBA32Sfloat},
            .colorAttachmentCount = 2u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::GreaterEqual},
            .usesBindlessHeap = true,
        });
        if (!finPipe) {
            log = "ShellFurVisibilityPass failed to create silhouette fin pipeline";
            return makeError(finPipe.error());
        }
        finPipeline_ = std::move(*finPipe);
        auto furOdPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .taskShader = {taskShader_.get()},
            .meshShader = {meshShader_.get()},
            .fragmentShader = {fragOverdrawShader_.get()},
            .colorFormats = {Format::RGBA32Uint, Format::RGBA32Sfloat},
            .colorAttachmentCount = 2u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::Back, .frontFace = FrontFace::CounterClockwise},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::GreaterEqual},
            .usesBindlessHeap = true,
        });
        if (!furOdPipe) {
            log = "ShellFurVisibilityPass failed to create overdraw mesh raster pipeline";
            return makeError(furOdPipe.error());
        }
        furOverdrawPipeline_ = std::move(*furOdPipe);

        auto finOdPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .taskShader = {finTaskShader_.get()},
            .meshShader = {finMeshShader_.get()},
            .fragmentShader = {finFragOverdrawShader_.get()},
            .colorFormats = {Format::RGBA32Uint, Format::RGBA32Sfloat},
            .colorAttachmentCount = 2u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::GreaterEqual},
            .usesBindlessHeap = true,
        });
        if (!finOdPipe) {
            log = "ShellFurVisibilityPass failed to create overdraw silhouette fin pipeline";
            return makeError(finOdPipe.error());
        }
        finOverdrawPipeline_ = std::move(*finOdPipe);
        // Mesh-Shader-Only Indirect pipelines (no Task Shader) fed by Compute Pre-Cull.
        auto furIndPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .meshShader = {meshIndirectShader_.get()},
            .fragmentShader = {fragShader_.get()},
            .colorFormats = {Format::RGBA32Uint, Format::RGBA32Sfloat},
            .colorAttachmentCount = 2u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::Back, .frontFace = FrontFace::CounterClockwise},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::GreaterEqual},
            .usesBindlessHeap = true,
        });
        if (!furIndPipe) {
            log = "ShellFurVisibilityPass failed to create indirect mesh raster pipeline";
            return makeError(furIndPipe.error());
        }
        furIndirectPipeline_ = std::move(*furIndPipe);

        auto furIndOdPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .meshShader = {meshIndirectShader_.get()},
            .fragmentShader = {fragOverdrawShader_.get()},
            .colorFormats = {Format::RGBA32Uint, Format::RGBA32Sfloat},
            .colorAttachmentCount = 2u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::Back, .frontFace = FrontFace::CounterClockwise},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::GreaterEqual},
            .usesBindlessHeap = true,
        });
        if (!furIndOdPipe) {
            log = "ShellFurVisibilityPass failed to create indirect overdraw mesh raster pipeline";
            return makeError(furIndOdPipe.error());
        }
        furIndirectOverdrawPipeline_ = std::move(*furIndOdPipe);

        if (auto r = indirectCuller_.compile(*device_, log); !r) { return r; }
        if (auto r = overdrawTracker_.compile(*device_, log); !r) { return r; }
        return {};
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto vis0 = context.outputTexture("furVis0");
        auto vis1 = context.outputTexture("furVis1");
        auto furDepth = context.outputTexture("furDepth");
        if (!vis0.valid() || !vis1.valid() || !furDepth.valid()) {
            return makeError(Error::InvalidArgument);
        }

        auto* furSub = const_cast<ShellFurSubsystem*>(context.subsystem<ShellFurSubsystem>());
        if (furSub != nullptr) {
            furSub->setLookDevOverride(parseOverrideConfig(context.properties(), scene::ShellFurRenderMode::DeferredStochastic));
        }
        const ShellFurSnapshot* snap = furSub != nullptr ? &furSub->snapshot() : nullptr;

        CommandBuffer& cmd = context.commandBuffer();
        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) {
            return makeError(Error::Failure);
        }

        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(cmd));
        ShellFurPassParams params{};
        params.width = context.width();
        params.height = context.height();
        params.renderMode = 0u; // DeferredStochastic
        params.enableAdaptiveLod = context.properties().value("enableAdaptiveLod", true) ? 1u : 0u;
        params.enableFins = context.properties().value("enableFins", true) ? 1u : 0u;
        params.enableNormalConeCull = context.properties().value("enableNormalConeCull", true) ? 1u : 0u;
        params.enableHzbCull = context.properties().value("enableHzbCull", true) ? 1u : 0u;
        params.debugView = parseDebugView(context.properties());
        params.lumenGiParams[2] = shellFurFloat(context.properties(), "alphaScale", 1.0f, 0.25f, 2.5f);
        const bool collectStats = context.properties().value("collectGpuStats", false);

        auto opaqueDepth = context.inputTexture("opaqueDepth");
        if (opaqueDepth.valid()) {
            params.opaqueDepth = writer.sampledImageHandle(opaqueDepth.view());
            params.hasOpaqueDepth = 1u;
        }

        ShellFurCamera cam{};
        std::array<float, 2> jitter{};
        std::array<float, 2> prevJitter{};
        uint64_t frameIdx = 0u;
        buildShellFurCamera(context, cam, jitter, prevJitter, frameIdx);
        params.frameIndex = static_cast<uint32_t>(frameIdx);
        params.jitter[0] = jitter[0];
        params.jitter[1] = jitter[1];
        params.jitter[2] = prevJitter[0];
        params.jitter[3] = prevJitter[1];

        auto camBuf = uploadTransientHostBuffer(*device_, cmd, &cam, sizeof(cam));
        if (!camBuf) {
            return makeError(camBuf.error());
        }
        params.camera = writer.bufferSpan<ShellFurCamera>(camBuf->get());

        uint32_t clusterCount = 0u;
        uint32_t finClusterCount = 0u;
        uint32_t maxShellCount = 1u;
        if (snap != nullptr && snap->valid()) {
            params.vertices = writer.bufferSpan<ShellFurVertex>(snap->verticesBuffer.get());
            params.meshletVertices = writer.bufferSpan<uint32_t>(snap->meshletVerticesBuffer.get());
            params.meshletTriangles = writer.bufferSpan<uint32_t>(snap->meshletTrianglesBuffer.get());
            params.clusters = writer.bufferSpan<ShellFurCluster>(snap->clustersBuffer.get());
            if (snap->finEdgesBuffer && snap->finClustersBuffer && snap->finClusterCount > 0u) {
                params.finEdges = writer.bufferSpan<ShellFurFinEdge>(snap->finEdgesBuffer.get());
                params.finClusters = writer.bufferSpan<ShellFurFinCluster>(snap->finClustersBuffer.get());
                params.finClusterCount = snap->finClusterCount;
                finClusterCount = snap->finClusterCount;
            }
            params.instances = writer.bufferSpan<ShellFurInstanceGPU>(snap->instancesBuffer.get());
            params.clusterCount = snap->clusterCount;
            params.instanceCount = snap->instanceCount;
            clusterCount = snap->clusterCount;
            maxShellCount = std::clamp(snap->maxShellCount, 1u, kShellFurMaxShellCount);
        }
        if (auto r = bindShellFurTextures(*device_, cmd, writer, snap, params); !r) {
            return r;
        }
        // Build current-frame Reversed-Z min-depth HZB pyramid directly from opaqueDepth before culling.
        if (params.enableHzbCull != 0u && opaqueDepth.valid() && hzbPipeline_) {
            if (auto r = hzbHistory_.buildFromOpaqueDepth(
                    *device_, cmd, **registry, *hzbPipeline_, opaqueDepth.view(), context.width(), context.height()); !r) {
                return r;
            }
        }
        if (auto r = hzbHistory_.bindPreviousForCulling(cmd, writer, params.enableHzbCull != 0u, params); !r) {
            return r;
        }
        if (auto r = prepareGpuStatsBuffer(*device_, cmd, writer, snap, collectStats, params); !r) {
            return r;
        }
        const bool useIndirect =
            context.properties().value("useIndirectPreCull", true) &&
            snap != nullptr && snap->valid() && clusterCount > 0u;
        if (useIndirect) {
            if (auto r = indirectCuller_.execute(
                    *device_, cmd, **registry, writer, params, *snap, camBuf->get(), hzbHistory_, maxShellCount); !r) {
                return r;
            }
        }
        const bool trackOverdraw =
            (params.debugView == 7u) || context.properties().value("collectOverdrawStats", false);
        if (trackOverdraw) {
            if (auto r = overdrawTracker_.beginFrame(
                    *device_, cmd, **registry, writer, params, furSub, /*isBlendPass=*/false,
                    context.width(), context.height()); !r) {
                return r;
            }
            if (furSub != nullptr) {
                furSub->setDeferredOverdrawBuffer(overdrawTracker_.overdrawBuffer(), context.width(), context.height());
            }
        } else if (furSub != nullptr) {
            furSub->setDeferredOverdrawBuffer(nullptr, 0u, 0u);
        }

        auto encoded = writer.encode(params, kShellFurABI);
        if (!encoded) {
            return makeError(encoded.error());
        }
        if (auto r = encoded->bindResources(cmd); !r) {
            return r;
        }
        const auto root = encoded->root();

        const Rect area{0, 0, context.width(), context.height()};
        std::array<RenderingAttachmentDesc, 2> colorAtts = {
            RenderingAttachmentDesc{
                .view = vis0.view(),
                .layout = TextureLayout::ColorAttachment,
                .loadOp = LoadOp::Clear,
                .storeOp = StoreOp::Store,
                .clearColor = {0.0f, 0.0f, 0.0f, 0.0f},
            },
            RenderingAttachmentDesc{
                .view = vis1.view(),
                .layout = TextureLayout::ColorAttachment,
                .loadOp = LoadOp::Clear,
                .storeOp = StoreOp::Store,
                .clearColor = {0.0f, 0.0f, 0.0f, 0.0f},
            },
        };
        RenderingAttachmentDesc depthAtt{
            .view = furDepth.view(),
            .layout = TextureLayout::DepthStencilAttachment,
            .loadOp = LoadOp::Clear,
            .storeOp = StoreOp::Store,
            .clearDepth = 0.0f, // Reversed-Z far
        };

        if (auto r = cmd.beginRendering(RenderingDesc{
                .renderArea = area,
                .colorAttachments = {colorAtts.data(), colorAtts.size()},
                .depthStencilAttachment = &depthAtt,
            }); !r) {
            return r;
        }
        Result<> drawResult;
        drawResult = cmd.setViewport({0.0f, 0.0f, float(context.width()), float(context.height()), 0.0f, 1.0f});
        if (drawResult) {
            cmd.setScissor(area);
        }
        // Step 1: Seed reversed-Z hardware depth from opaqueDepth.
        if (drawResult && params.hasOpaqueDepth != 0u) {
            drawResult = cmd.bindExecution(seedPipeline_->execution(), &root, sizeof(root));
            if (drawResult) {
                drawResult = cmd.draw(3u);
            }
        }
        // Step 2: Emit shell layers (Direct Mesh-Shader-Only Indirect in global outer->inner + front->back order, or Task->Mesh fallback).
        if (drawResult && clusterCount > 0u) {
            if (params.useIndirectPreCull != 0u) {
                const auto& activePipe = (trackOverdraw && furIndirectOverdrawPipeline_) ? furIndirectOverdrawPipeline_ : furIndirectPipeline_;
                drawResult = cmd.bindExecution(activePipe->execution(), &root, sizeof(root));
                if (drawResult) {
                    auto slice = indirectCuller_.shellIndirectSlice();
                    drawResult = slice ? cmd.drawMeshTasksIndirect(*slice) : makeError(slice.error());
                }
            } else {
                const auto& activeFurPipe = (trackOverdraw && furOverdrawPipeline_) ? furOverdrawPipeline_ : furPipeline_;
                drawResult = cmd.bindExecution(activeFurPipe->execution(), &root, sizeof(root));
                if (drawResult) {
                    drawResult = cmd.drawMeshTasks(clusterCount, 1u, 1u);
                }
            }
        }
        // Step 3: Emit grazing-angle Silhouette Fins into the same Fur V-Buffer.
        if (drawResult && params.enableFins != 0u && finClusterCount > 0u) {
            const auto& activeFinPipe = (trackOverdraw && finOverdrawPipeline_) ? finOverdrawPipeline_ : finPipeline_;
            drawResult = cmd.bindExecution(activeFinPipe->execution(), &root, sizeof(root));
            if (drawResult) {
                if (params.useIndirectPreCull != 0u) {
                    auto slice = indirectCuller_.finIndirectSlice();
                    drawResult = slice ? cmd.drawMeshTasksIndirect(*slice) : makeError(slice.error());
                } else {
                    drawResult = cmd.drawMeshTasks(finClusterCount, 1u, 1u);
                }
            }
        }
        cmd.endRendering();
        if (drawResult && trackOverdraw) {
            drawResult = overdrawTracker_.endFrame(
                *device_, cmd, **registry, context.width(), context.height(), frameIdx);
        }
        if (drawResult) {
            drawResult = readbackGpuStatsBuffer(cmd, snap, collectStats);
        }
        return drawResult;
    }

private:
    Device* device_ = nullptr;
    std::unique_ptr<ShaderModule> seedVS_;
    std::unique_ptr<ShaderModule> seedFS_;
    std::unique_ptr<ShaderModule> taskShader_;
    std::unique_ptr<ShaderModule> meshShader_;
    std::unique_ptr<ShaderModule> meshIndirectShader_;
    std::unique_ptr<ShaderModule> fragShader_;
    std::unique_ptr<ShaderModule> fragOverdrawShader_;
    std::unique_ptr<ShaderModule> finTaskShader_;
    std::unique_ptr<ShaderModule> finMeshShader_;
    std::unique_ptr<ShaderModule> finFragShader_;
    std::unique_ptr<ShaderModule> finFragOverdrawShader_;
    std::unique_ptr<ShaderModule> hzbShader_;
    std::unique_ptr<GraphicsPipeline> seedPipeline_;
    std::unique_ptr<GraphicsPipeline> furPipeline_;
    std::unique_ptr<GraphicsPipeline> furOverdrawPipeline_;
    std::unique_ptr<GraphicsPipeline> furIndirectPipeline_;
    std::unique_ptr<GraphicsPipeline> furIndirectOverdrawPipeline_;
    std::unique_ptr<GraphicsPipeline> finPipeline_;
    std::unique_ptr<GraphicsPipeline> finOverdrawPipeline_;
    std::unique_ptr<ComputePipeline> hzbPipeline_;
    ShellFurHZBHistory hzbHistory_;
    ShellFurIndirectCuller indirectCuller_;
    ShellFurOverdrawTracker overdrawTracker_;
};

// ============================================================================
// Pass 2: ShellFurLightingPass (Path 1: O(1) Deferred Fur Lighting + DLSS Guides)
// ============================================================================
class ShellFurLightingPass final : public RenderGraphPass {
public:
    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{
            ShellFurSubsystem::kSubsystemId,
            EnvironmentLightingSubsystem::kSubsystemId,
        };
        return required;
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        std::vector<RenderGraphRuntimeSetting> s;
        s.push_back(runtimeBoolSetting("useSceneLights", "Use Real-Time Scene Lights", true, true));
        s.push_back(runtimeBoolSetting("useEnvironmentLighting", "Use Environment IBL", true, true));
        s.push_back(runtimeFloatSetting("envIntensity", "Environment IBL Scale", 1.0f, 0.0f, 5.0f));
        s.push_back(runtimeFloatSetting("envSpecularScale", "Environment Specular Scale", 1.0f, 0.0f, 5.0f));
        s.push_back(runtimeFloatSetting("lumenGiIntensity", "Lumen Translucency GI Scale", 1.0f, 0.0f, 5.0f));
        s.push_back(runtimeEnumSetting("debugView", "Debug Visualization", "shaded",
                                       {{"Shaded", "shaded"},
                                        {"Shell Height", "shellHeight"},
                                        {"Hair Tangent", "hairTangent"},
                                        {"Self-Shadow", "selfShadow"},
                                        {"Coverage", "coverage"},
                                        {"LOD Heatmap", "lodHeatmap"},
                                        {"Fins Only", "finsOnly"},
                                        {"Overdraw Heatmap", "overdraw"}}));
        return s;
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection r;
        r.addTextureInput("furVis0", "Fur visibility buffer 0").sampledRead().format = Format::RGBA32Uint;
        r.addTextureInput("furVis1", "Fur visibility buffer 1").sampledRead().format = Format::RGBA32Sfloat;
        r.addTextureInput("furDepth", "Merged reversed-Z fur depth").sampledRead();
        r.addTextureInput("opaqueColor", "Scene-linear opaque color").sampledRead().setOptional();
        r.addTextureInput("opaqueDepth", "Optional opaque standard deviceDepth [0,1]").sampledRead().setOptional();
        r.addTextureInput("opaqueMotion", "Optional opaque unjittered UV motion vectors").sampledRead().setOptional();
        r.addBufferInput("rasterInfo", "Optional VBuffer frame camera & Halton jitter")
            .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo))
            .shaderRead()
            .setOptional();
        r.addBufferInput("worldShadowFaces", "Optional 3D world-space VSM shadow faces")
            .buffer(0, sizeof(VirtualShadowMapWorldFace))
            .storageRead()
            .setOptional();
        for (const char* name : {"giAmbient", "giDirectional"}) {
            auto& field = r.addTextureInput(name, "Optional LumenTranslucencyVolume 3D SH1 GI")
                              .texture3D(0, 0, 0)
                              .sampledRead()
                              .setOptional();
            field.format = Format::RGBA16Sfloat;
            field.matchOutputExtent = false;
        }
        auto& giGrid = r.addBufferInput("giGrid", "Optional LumenTranslucencyVolume log-depth grid")
                           .buffer(16, 16)
                           .shaderRead()
                           .setOptional();
        giGrid.memoryLocation = MemoryLocation::HostUpload;

        auto& outColor = r.addTextureOutput("color", "Composited HDR scene-linear color")
                             .storageWrite()
                             .transient(RenderGraphInitialization::FullOverwrite);
        outColor.format = preExposedHdrEnabled() ? Format::RGBA16Sfloat : Format::RGBA32Sfloat;
        outColor.colorEncoding = DisplayColorEncoding::SceneLinear;
        outColor.usage = outColor.usage | TextureUsageBits::Sampled | TextureUsageBits::TransferSource;

        auto& outDepth = r.addTextureOutput("deviceDepth", "Standard [0,1] depth for DLSS-SR / DLAA")
                             .storageWrite()
                             .transient(RenderGraphInitialization::FullOverwrite);
        outDepth.format = Format::R32Sfloat;
        outDepth.usage = outDepth.usage | TextureUsageBits::Sampled;

        auto& outMotion = r.addTextureOutput("motionVectors", "Unjittered UV motion vectors for DLSS-SR / DLAA")
                              .storageWrite()
                              .transient(RenderGraphInitialization::FullOverwrite);
        outMotion.format = Format::RG16Sfloat;
        outMotion.usage = outMotion.usage | TextureUsageBits::Sampled;
        return r;
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        float preExposure = 1.0f;
        if (preExposedHdrEnabled()) {
            if (const auto* opaque = context.input("opaqueColor");
                opaque != nullptr && std::isfinite(opaque->hdrPreExposure) && opaque->hdrPreExposure > 0.0f) {
                preExposure = opaque->hdrPreExposure;
            } else {
                preExposure = computeSceneHdrPreExposure(context.world(), context.runtimeScene());
            }
        }
        if (auto* color = context.output("color")) {
            color->hdrPreExposure = preExposure;
        }
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        device_ = context.device;
        if (device_ == nullptr) { return makeError(Error::InvalidArgument); }
        const auto preExposedHdr = properties().find("preExposedHdr");
        if (preExposedHdr != properties().end() && !preExposedHdr->is_boolean()) {
            log = "ShellFurLightingPass preExposedHdr must be a boolean";
            return makeError(Error::InvalidArgument);
        }
        return ShaderRegistry::instance().getComputeKernel(
            *device_,
            {.moduleName = "Features/ShellFur/ShellFur",
             .entryPointName = "shellFurLightingComputeMain",
             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<ShellFurPassParams>(kShellFurABI), .debugName = "ShellFurLighting"},
            lightingKernel_,
            log);
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto furVis0 = context.inputTexture("furVis0");
        auto furVis1 = context.inputTexture("furVis1");
        auto furDepth = context.inputTexture("furDepth");
        auto outColor = context.outputTexture("color");
        auto outDepth = context.outputTexture("deviceDepth");
        auto outMotion = context.outputTexture("motionVectors");
        if (!furVis0.valid() || !furVis1.valid() || !furDepth.valid() ||
            !outColor.valid() || !outDepth.valid() || !outMotion.valid()) {
            return makeError(Error::InvalidArgument);
        }

        CommandBuffer& cmd = context.commandBuffer();
        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) {
            return makeError(Error::Failure);
        }

        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(cmd));
        ShellFurPassParams params{};
        params.width = context.width();
        params.height = context.height();
        params.renderMode = 0u;

        params.furVis0 = writer.sampledImageHandle(furVis0.view());
        params.furVis1 = writer.sampledImageHandle(furVis1.view());
        params.furDepth = writer.sampledImageHandle(furDepth.view());
        params.outColor = writer.storageImageHandle(outColor.view());
        params.outDeviceDepth = writer.storageImageHandle(outDepth.view());
        params.outMotionVectors = writer.storageImageHandle(outMotion.view());

        if (auto opaqueColor = context.inputTexture("opaqueColor"); opaqueColor.valid()) {
            params.opaqueColor = writer.sampledImageHandle(opaqueColor.view());
            params.hasOpaqueColor = 1u;
        }
        const bool preExposed = preExposedHdrEnabled();
        float hdrPreExposure = 1.0f;
        if (preExposed) {
            if (const auto* opaqueRes = context.input("opaqueColor");
                opaqueRes != nullptr && std::isfinite(opaqueRes->hdrPreExposure) && opaqueRes->hdrPreExposure > 0.0f) {
                hdrPreExposure = opaqueRes->hdrPreExposure;
            } else {
                hdrPreExposure = computeSceneHdrPreExposure(context.world(), context.runtimeScene());
            }
        }
        params.preExposedHdr = preExposed ? 1u : 0u;
        params.hdrPreExposure = hdrPreExposure;
        if (auto opaqueDepth = context.inputTexture("opaqueDepth"); opaqueDepth.valid()) {
            params.opaqueDepth = writer.sampledImageHandle(opaqueDepth.view());
            params.hasOpaqueDepth = 1u;
        }
        if (auto opaqueMotion = context.inputTexture("opaqueMotion"); opaqueMotion.valid()) {
            params.opaqueMotion = writer.sampledImageHandle(opaqueMotion.view());
            params.hasOpaqueMotion = 1u;
        }

        ShellFurCamera cam{};
        std::array<float, 2> jitter{};
        std::array<float, 2> prevJitter{};
        uint64_t frameIdx = 0u;
        buildShellFurCamera(context, cam, jitter, prevJitter, frameIdx);
        params.frameIndex = static_cast<uint32_t>(frameIdx);
        params.jitter[0] = jitter[0];
        params.jitter[1] = jitter[1];
        params.jitter[2] = prevJitter[0];
        params.jitter[3] = prevJitter[1];

        auto camBuf = uploadTransientHostBuffer(*device_, cmd, &cam, sizeof(cam));
        if (!camBuf) {
            return makeError(camBuf.error());
        }
        params.camera = writer.bufferSpan<ShellFurCamera>(camBuf->get());

        const ShellFurSnapshot* furSnap = nullptr;
        if (const auto* furSub = context.subsystem<ShellFurSubsystem>(); furSub != nullptr && furSub->snapshot().valid()) {
            furSnap = &furSub->snapshot();
            params.instances = writer.bufferSpan<ShellFurInstanceGPU>(furSnap->instancesBuffer.get());
            params.instanceCount = furSnap->instanceCount;
        }
        if (auto r = bindShellFurTextures(*device_, cmd, writer, furSnap, params); !r) {
            return r;
        }

        bindLightingEnvironmentAndShadows(context, *device_, cmd, writer, params);
        if (params.debugView == 7u) {
            if (const auto* furSub = context.subsystem<ShellFurSubsystem>(); furSub != nullptr) {
                if (auto odBuf = furSub->deferredOverdrawBuffer(context.width(), context.height())) {
                    if (auto r = cmd.retainResource(odBuf); !r) { return r; }
                    params.overdrawBuffer = writer.buffer(odBuf.get());
                    params.hasOverdrawBuffer = 1u;
                }
            }
        }

        auto encoded = writer.encode(params, kShellFurABI);
        if (!encoded) {
            return makeError(encoded.error());
        }
        const uint32_t gx = (context.width() + 7u) / 8u;
        const uint32_t gy = (context.height() + 7u) / 8u;
        return lightingKernel_.dispatch(cmd, *encoded, gx, gy, 1u);
    }

private:
    bool preExposedHdrEnabled() const
    {
        const auto it = properties().find("preExposedHdr");
        return it != properties().end() && *it == true;
    }
    Device* device_ = nullptr;
    ComputeKernel lightingKernel_;
};

// ============================================================================
// Pass 3: ShellFurBlendPass (Path 2: Hardware Premultiplied Alpha-Blended Shells)
// Uses newly added RHI ColorBlendState (inner->outer shell ordering via Mesh Shader).
// ============================================================================
class ShellFurBlendPass final : public RenderGraphPass {
public:
    std::span<const RenderSubsystemId> requiredSubsystems() const override
    {
        static constexpr std::array required{
            ShellFurSubsystem::kSubsystemId,
            EnvironmentLightingSubsystem::kSubsystemId,
        };
        return required;
    }

    std::vector<RenderGraphRuntimeSetting> runtimeSettings() const override
    {
        std::vector<RenderGraphRuntimeSetting> s;
        pushCommonSettings(s);
        s.push_back(runtimeBoolSetting("useSceneLights", "Use Real-Time Scene Lights", true, true));
        s.push_back(runtimeBoolSetting("useEnvironmentLighting", "Use Environment IBL", true, true));
        s.push_back(runtimeFloatSetting("envIntensity", "Environment IBL Scale", 1.0f, 0.0f, 5.0f));
        s.push_back(runtimeFloatSetting("envSpecularScale", "Environment Specular Scale", 1.0f, 0.0f, 5.0f));
        s.push_back(runtimeFloatSetting("lumenGiIntensity", "Lumen Translucency GI Scale", 1.0f, 0.0f, 5.0f));
        s.push_back(runtimeBoolSetting("ssBounceEnabled", "Screen-Space Color Bounce & Contact AO", true, true));
        s.push_back(runtimeFloatSetting("ssBounceStrength", "SS Color Bounce Strength", 1.0f, 0.0f, 4.0f));
        s.push_back(runtimeFloatSetting("ssContactAoStrength", "SS Contact AO Strength", 0.45f, 0.0f, 1.0f));
        s.push_back(runtimeFloatSetting("ssBounceRadius", "SS Bounce World Radius (m)", 0.45f, 0.05f, 2.0f));
        s.push_back(runtimeBoolSetting("hybridCoreBlend", "Hybrid Deferred-Core + Alpha-Tip", true, true));
        s.push_back(runtimeFloatSetting("hybridCoreSplitFraction", "Hybrid Core Shell Fraction", 0.62f, 0.15f, 0.85f));
        s.push_back(runtimeFloatSetting("hybridCoreCoverageThreshold", "Hybrid Core Coverage Threshold", 0.42f, 0.15f, 0.90f));
        return s;
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection r;
        r.addTextureInput("opaqueColor", "Scene-linear opaque color").sampledRead().setOptional();
        r.addTextureInput("opaqueDepth", "Optional opaque reversed-Z depth (VBuffer.depth)")
            .sampledRead()
            .setOptional();
        r.addBufferInput("rasterInfo", "Optional VBuffer frame camera & Halton jitter")
            .buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo))
            .shaderRead()
            .setOptional();
        r.addBufferInput("worldShadowFaces", "Optional 3D world-space VSM shadow faces")
            .buffer(0, sizeof(VirtualShadowMapWorldFace))
            .storageRead()
            .setOptional();
        for (const char* name : {"giAmbient", "giDirectional"}) {
            auto& field = r.addTextureInput(name, "Optional LumenTranslucencyVolume 3D SH1 GI")
                              .texture3D(0, 0, 0)
                              .sampledRead()
                              .setOptional();
            field.format = Format::RGBA16Sfloat;
            field.matchOutputExtent = false;
        }
        auto& giGrid = r.addBufferInput("giGrid", "Optional LumenTranslucencyVolume log-depth grid")
                           .buffer(16, 16)
                           .shaderRead()
                           .setOptional();
        giGrid.memoryLocation = MemoryLocation::HostUpload;

        auto& outColor = r.addTextureOutput("color", "Hardware alpha-blended HDR scene-linear color")
                             .colorWrite()
                             .transient(RenderGraphInitialization::FullOverwrite);
        outColor.format = Format::RGBA32Sfloat;
        outColor.colorEncoding = DisplayColorEncoding::SceneLinear;
        outColor.usage = outColor.usage | TextureUsageBits::Sampled | TextureUsageBits::TransferSource;

        auto& depth = r.addTextureOutput("depth", "Seeded reversed-Z opaque depth buffer")
                          .depthStencilWrite()
                          .transient(RenderGraphInitialization::FullOverwrite);
        depth.format = Format::D32Sfloat;
        depth.usage = depth.usage | TextureUsageBits::Sampled;
        return r;
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        device_ = context.device;
        if (device_ == nullptr) { return makeError(Error::InvalidArgument); }
        const auto& caps = device_->capabilities();
        if (!caps.taskShader || !caps.meshShader || !caps.bindlessDescriptorHeap) {
            log = "ShellFurBlendPass requires taskShader, meshShader, and bindlessDescriptorHeap";
            return makeError(Error::Unsupported);
        }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurSeedVertMain", false, seedVS_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurColorDepthSeedFragMain", false, seedFS_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurDepthSeedFragMain", false, depthSeedFS_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurTaskMain", true, taskShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurMeshMain", true, meshShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurMeshIndirectMain", true, meshIndirectShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurBlendFragmentMain", false, fragShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurBlendOverdrawFragmentMain", false, fragOverdrawShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurHybridCoreFragmentMain", false, hybridCoreFS_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurHybridCoreOverdrawFragmentMain", false, hybridCoreOdFS_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurHybridCoreLightingFragMain", false, hybridCoreLightingFS_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurFinTaskMain", true, finTaskShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurFinMeshMain", true, finMeshShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurFinBlendFragmentMain", false, finFragShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurFinBlendOverdrawFragmentMain", false, finFragOverdrawShader_, log); !r) { return r; }
        if (auto r = compileShellFurShaderStage(*device_, "shellFurHzbDownsampleMain", false, hzbShader_, log); !r) { return r; }
        auto hzbPipe = ShaderRegistry::instance().getComputePipeline(*device_, ComputePipelineDesc{
            .computeShader = {hzbShader_.get()},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(GPUBufferSpan),
        });
        if (!hzbPipe) {
            log = "ShellFurBlendPass failed to create HZB downsample pipeline";
            return makeError(hzbPipe.error());
        }
        hzbPipeline_ = std::move(*hzbPipe);

        auto seedPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .vertexShader = {seedVS_.get()},
            .fragmentShader = {seedFS_.get()},
            .colorFormats = {Format::RGBA32Sfloat},
            .colorAttachmentCount = 1u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::Always},
            .usesBindlessHeap = true,
        });
        if (!seedPipe) {
            log = "ShellFurBlendPass failed to create color+depth seed pipeline";
            return makeError(seedPipe.error());
        }
        seedPipeline_ = std::move(*seedPipe);

        // Hardware Premultiplied Alpha-Blend pipeline using RHI ColorBlendState.
        ColorBlendState blendState{};
        blendState.attachments[0] = ColorBlendAttachmentState::premultipliedAlphaBlend();

        auto blendPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .taskShader = {taskShader_.get()},
            .meshShader = {meshShader_.get()},
            .fragmentShader = {fragShader_.get()},
            .colorFormats = {Format::RGBA32Sfloat},
            .colorAttachmentCount = 1u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::Back, .frontFace = FrontFace::CounterClockwise},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = false, .depthCompareOp = CompareOp::GreaterEqual},
            .colorBlend = blendState,
            .usesBindlessHeap = true,
        });
        if (!blendPipe) {
            log = "ShellFurBlendPass failed to create alpha-blended shell pipeline";
            return makeError(blendPipe.error());
        }
        blendPipeline_ = std::move(*blendPipe);

        auto finBlendPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .taskShader = {finTaskShader_.get()},
            .meshShader = {finMeshShader_.get()},
            .fragmentShader = {finFragShader_.get()},
            .colorFormats = {Format::RGBA32Sfloat},
            .colorAttachmentCount = 1u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = false, .depthCompareOp = CompareOp::GreaterEqual},
            .colorBlend = blendState,
            .usesBindlessHeap = true,
        });
        if (!finBlendPipe) {
            log = "ShellFurBlendPass failed to create alpha-blended silhouette fin pipeline";
            return makeError(finBlendPipe.error());
        }
        finBlendPipeline_ = std::move(*finBlendPipe);
        auto blendOdPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .taskShader = {taskShader_.get()},
            .meshShader = {meshShader_.get()},
            .fragmentShader = {fragOverdrawShader_.get()},
            .colorFormats = {Format::RGBA32Sfloat},
            .colorAttachmentCount = 1u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::Back, .frontFace = FrontFace::CounterClockwise},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = false, .depthCompareOp = CompareOp::GreaterEqual},
            .colorBlend = blendState,
            .usesBindlessHeap = true,
        });
        if (!blendOdPipe) {
            log = "ShellFurBlendPass failed to create overdraw alpha-blended shell pipeline";
            return makeError(blendOdPipe.error());
        }
        blendOverdrawPipeline_ = std::move(*blendOdPipe);

        auto finBlendOdPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .taskShader = {finTaskShader_.get()},
            .meshShader = {finMeshShader_.get()},
            .fragmentShader = {finFragOverdrawShader_.get()},
            .colorFormats = {Format::RGBA32Sfloat},
            .colorAttachmentCount = 1u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = false, .depthCompareOp = CompareOp::GreaterEqual},
            .colorBlend = blendState,
            .usesBindlessHeap = true,
        });
        if (!finBlendOdPipe) {
            log = "ShellFurBlendPass failed to create overdraw alpha-blended silhouette fin pipeline";
            return makeError(finBlendOdPipe.error());
        }
        finBlendOverdrawPipeline_ = std::move(*finBlendOdPipe);
        // Mesh-Shader-Only Indirect pipelines (no Task Shader) fed by Compute Pre-Cull in global inner->outer order.
        auto blendIndPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .meshShader = {meshIndirectShader_.get()},
            .fragmentShader = {fragShader_.get()},
            .colorFormats = {Format::RGBA32Sfloat},
            .colorAttachmentCount = 1u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::Back, .frontFace = FrontFace::CounterClockwise},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = false, .depthCompareOp = CompareOp::GreaterEqual},
            .colorBlend = blendState,
            .usesBindlessHeap = true,
        });
        if (!blendIndPipe) {
            log = "ShellFurBlendPass failed to create indirect alpha-blended shell pipeline";
            return makeError(blendIndPipe.error());
        }
        blendIndirectPipeline_ = std::move(*blendIndPipe);

        auto blendIndOdPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .meshShader = {meshIndirectShader_.get()},
            .fragmentShader = {fragOverdrawShader_.get()},
            .colorFormats = {Format::RGBA32Sfloat},
            .colorAttachmentCount = 1u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::Back, .frontFace = FrontFace::CounterClockwise},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = false, .depthCompareOp = CompareOp::GreaterEqual},
            .colorBlend = blendState,
            .usesBindlessHeap = true,
        });
        if (!blendIndOdPipe) {
            log = "ShellFurBlendPass failed to create indirect overdraw alpha-blended shell pipeline";
            return makeError(blendIndOdPipe.error());
        }
        blendIndirectOverdrawPipeline_ = std::move(*blendIndOdPipe);

        if (auto r = compileShellFurShaderStage(*device_, "shellFurOverdrawBlendFragMain", false, overdrawFS_, log); !r) {
            return r;
        }
        auto overdrawVisPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .vertexShader = {seedVS_.get()},
            .fragmentShader = {overdrawFS_.get()},
            .colorFormats = {Format::RGBA32Sfloat},
            .colorAttachmentCount = 1u,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = false, .depthWriteEnable = false},
            .usesBindlessHeap = true,
        });
        if (!overdrawVisPipe) {
            log = "ShellFurBlendPass failed to create overdraw heatmap pipeline";
            return makeError(overdrawVisPipe.error());
        }
        overdrawVisPipeline_ = std::move(*overdrawVisPipe);

        // Hybrid Deferred-Core + Alpha-Tip pipelines:
        // 1. Core depth seed (ColorWriteMask::None on coreVis0/1, writes reversed-Z opaqueDepth).
        ColorBlendState coreSeedBlend{};
        coreSeedBlend.attachments[0].colorWriteMask = ColorWriteMaskBits::None;
        coreSeedBlend.attachments[1].colorWriteMask = ColorWriteMaskBits::None;
        auto coreDepthSeedPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .vertexShader = {seedVS_.get()},
            .fragmentShader = {depthSeedFS_.get()},
            .colorFormats = {Format::RGBA32Uint, Format::RGBA32Sfloat},
            .colorAttachmentCount = 2u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::Always},
            .colorBlend = coreSeedBlend,
            .usesBindlessHeap = true,
        });
        if (!coreDepthSeedPipe) {
            log = "ShellFurBlendPass failed to create hybrid core depth seed pipeline";
            return makeError(coreDepthSeedPipe.error());
        }
        coreDepthSeedPipeline_ = std::move(*coreDepthSeedPipe);

        // 2. Hybrid Core V-Buffer capture (outer->inner, depthWrite=true, zero lighting ALU).
        auto hybridCorePipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .meshShader = {meshIndirectShader_.get()},
            .fragmentShader = {hybridCoreFS_.get()},
            .colorFormats = {Format::RGBA32Uint, Format::RGBA32Sfloat},
            .colorAttachmentCount = 2u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::Back, .frontFace = FrontFace::CounterClockwise},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::GreaterEqual},
            .usesBindlessHeap = true,
        });
        if (!hybridCorePipe) {
            log = "ShellFurBlendPass failed to create hybrid core V-Buffer pipeline";
            return makeError(hybridCorePipe.error());
        }
        hybridCoreIndirectPipeline_ = std::move(*hybridCorePipe);

        auto hybridCoreOdPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .meshShader = {meshIndirectShader_.get()},
            .fragmentShader = {hybridCoreOdFS_.get()},
            .colorFormats = {Format::RGBA32Uint, Format::RGBA32Sfloat},
            .colorAttachmentCount = 2u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::Back, .frontFace = FrontFace::CounterClockwise},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::GreaterEqual},
            .usesBindlessHeap = true,
        });
        if (!hybridCoreOdPipe) {
            log = "ShellFurBlendPass failed to create hybrid core overdraw pipeline";
            return makeError(hybridCoreOdPipe.error());
        }
        hybridCoreIndirectOverdrawPipeline_ = std::move(*hybridCoreOdPipe);

        // 3. Fullscreen O(1) Core Lighting directly into outColor inside RenderPass 2 (saves full-frame color load/store).
        auto hybridCoreLightPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .vertexShader = {seedVS_.get()},
            .fragmentShader = {hybridCoreLightingFS_.get()},
            .colorFormats = {Format::RGBA32Sfloat},
            .colorAttachmentCount = 1u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = false, .depthWriteEnable = false},
            .usesBindlessHeap = true,
        });
        if (!hybridCoreLightPipe) {
            log = "ShellFurBlendPass failed to create hybrid core lighting pipeline";
            return makeError(hybridCoreLightPipe.error());
        }
        hybridCoreLightingPipeline_ = std::move(*hybridCoreLightPipe);

        // 4. Alpha-Tip Shells & Silhouette Fins with strict CompareOp::Greater against coreDepth (zero double-blending, full Early-Z).
        auto blendIndTipPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .meshShader = {meshIndirectShader_.get()},
            .fragmentShader = {fragShader_.get()},
            .colorFormats = {Format::RGBA32Sfloat},
            .colorAttachmentCount = 1u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::Back, .frontFace = FrontFace::CounterClockwise},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = false, .depthCompareOp = CompareOp::Greater},
            .colorBlend = blendState,
            .usesBindlessHeap = true,
        });
        if (!blendIndTipPipe) {
            log = "ShellFurBlendPass failed to create hybrid alpha-tip shell pipeline";
            return makeError(blendIndTipPipe.error());
        }
        blendIndirectTipPipeline_ = std::move(*blendIndTipPipe);

        auto blendIndTipOdPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .meshShader = {meshIndirectShader_.get()},
            .fragmentShader = {fragOverdrawShader_.get()},
            .colorFormats = {Format::RGBA32Sfloat},
            .colorAttachmentCount = 1u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::Back, .frontFace = FrontFace::CounterClockwise},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = false, .depthCompareOp = CompareOp::Greater},
            .colorBlend = blendState,
            .usesBindlessHeap = true,
        });
        if (!blendIndTipOdPipe) {
            log = "ShellFurBlendPass failed to create hybrid alpha-tip overdraw pipeline";
            return makeError(blendIndTipOdPipe.error());
        }
        blendIndirectTipOverdrawPipeline_ = std::move(*blendIndTipOdPipe);

        auto finTipPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .taskShader = {finTaskShader_.get()},
            .meshShader = {finMeshShader_.get()},
            .fragmentShader = {finFragShader_.get()},
            .colorFormats = {Format::RGBA32Sfloat},
            .colorAttachmentCount = 1u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = false, .depthCompareOp = CompareOp::Greater},
            .colorBlend = blendState,
            .usesBindlessHeap = true,
        });
        if (!finTipPipe) {
            log = "ShellFurBlendPass failed to create hybrid alpha-tip fin pipeline";
            return makeError(finTipPipe.error());
        }
        finBlendTipPipeline_ = std::move(*finTipPipe);

        auto finTipOdPipe = ShaderRegistry::instance().getGraphicsPipeline(*device_, GraphicsPipelineDesc{
            .taskShader = {finTaskShader_.get()},
            .meshShader = {finMeshShader_.get()},
            .fragmentShader = {finFragOverdrawShader_.get()},
            .colorFormats = {Format::RGBA32Sfloat},
            .colorAttachmentCount = 1u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = false, .depthCompareOp = CompareOp::Greater},
            .colorBlend = blendState,
            .usesBindlessHeap = true,
        });
        if (!finTipOdPipe) {
            log = "ShellFurBlendPass failed to create hybrid alpha-tip fin overdraw pipeline";
            return makeError(finTipOdPipe.error());
        }
        finBlendTipOverdrawPipeline_ = std::move(*finTipOdPipe);

        if (auto r = coreIndirectCuller_.compile(*device_, log); !r) { return r; }
        if (auto r = indirectCuller_.compile(*device_, log); !r) { return r; }
        if (auto r = bouncePyramid_.compile(*device_, log); !r) { return r; }
        if (auto r = overdrawTracker_.compile(*device_, log); !r) { return r; }
        return {};
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto outColor = context.outputTexture("color");
        auto outDepth = context.outputTexture("depth");
        if (!outColor.valid() || !outDepth.valid()) {
            return makeError(Error::InvalidArgument);
        }

        auto* furSub = const_cast<ShellFurSubsystem*>(context.subsystem<ShellFurSubsystem>());
        if (furSub != nullptr) {
            furSub->setLookDevOverride(parseOverrideConfig(context.properties(), scene::ShellFurRenderMode::ForwardAlphaBlend));
        }
        const ShellFurSnapshot* snap = furSub != nullptr ? &furSub->snapshot() : nullptr;

        CommandBuffer& cmd = context.commandBuffer();
        auto registry = ResourceRegistry::forDevice(*device_);
        if (!registry) {
            return makeError(Error::Failure);
        }

        ParameterWriter writer(*device_, **registry, RenderFrameContext::from(cmd));
        ShellFurPassParams params{};
        params.width = context.width();
        params.height = context.height();
        params.renderMode = 1u; // ForwardAlphaBlend (inner->outer)
        params.enableAdaptiveLod = context.properties().value("enableAdaptiveLod", true) ? 1u : 0u;
        params.enableFins = context.properties().value("enableFins", true) ? 1u : 0u;
        params.enableNormalConeCull = context.properties().value("enableNormalConeCull", true) ? 1u : 0u;
        params.enableHzbCull = context.properties().value("enableHzbCull", true) ? 1u : 0u;
        const bool collectStats = context.properties().value("collectGpuStats", false);

        if (auto opaqueColor = context.inputTexture("opaqueColor"); opaqueColor.valid()) {
            params.opaqueColor = writer.sampledImageHandle(opaqueColor.view());
            params.hasOpaqueColor = 1u;
        }
        params.hdrPreExposure = 1.0f;
        if (auto opaqueDepth = context.inputTexture("opaqueDepth"); opaqueDepth.valid()) {
            params.opaqueDepth = writer.sampledImageHandle(opaqueDepth.view());
            params.hasOpaqueDepth = 1u;
        }

        ShellFurCamera cam{};
        std::array<float, 2> jitter{};
        std::array<float, 2> prevJitter{};
        uint64_t frameIdx = 0u;
        buildShellFurCamera(context, cam, jitter, prevJitter, frameIdx);
        params.frameIndex = static_cast<uint32_t>(frameIdx);
        params.jitter[0] = jitter[0];
        params.jitter[1] = jitter[1];
        params.jitter[2] = prevJitter[0];
        params.jitter[3] = prevJitter[1];

        auto camBuf = uploadTransientHostBuffer(*device_, cmd, &cam, sizeof(cam));
        if (!camBuf) {
            return makeError(camBuf.error());
        }
        params.camera = writer.bufferSpan<ShellFurCamera>(camBuf->get());

        uint32_t clusterCount = 0u;
        uint32_t finClusterCount = 0u;
        uint32_t maxShellCount = 0u;
        if (snap != nullptr && snap->valid()) {
            params.vertices = writer.bufferSpan<ShellFurVertex>(snap->verticesBuffer.get());
            params.meshletVertices = writer.bufferSpan<uint32_t>(snap->meshletVerticesBuffer.get());
            params.meshletTriangles = writer.bufferSpan<uint32_t>(snap->meshletTrianglesBuffer.get());
            params.clusters = writer.bufferSpan<ShellFurCluster>(snap->clustersBuffer.get());
            if (snap->finEdgesBuffer && snap->finClustersBuffer && snap->finClusterCount > 0u) {
                params.finEdges = writer.bufferSpan<ShellFurFinEdge>(snap->finEdgesBuffer.get());
                params.finClusters = writer.bufferSpan<ShellFurFinCluster>(snap->finClustersBuffer.get());
                params.finClusterCount = snap->finClusterCount;
                finClusterCount = snap->finClusterCount;
            }
            params.instances = writer.bufferSpan<ShellFurInstanceGPU>(snap->instancesBuffer.get());
            params.clusterCount = snap->clusterCount;
            params.instanceCount = snap->instanceCount;
            clusterCount = snap->clusterCount;
            maxShellCount = std::clamp(snap->maxShellCount, 1u, kShellFurMaxShellCount);
        }
        if (auto r = bindShellFurTextures(*device_, cmd, writer, snap, params); !r) {
            return r;
        }
        // Build current-frame Reversed-Z min-depth HZB pyramid directly from opaqueDepth before culling.
        if (params.enableHzbCull != 0u && params.hasOpaqueDepth != 0u && hzbPipeline_) {
            if (auto opaqueDepth = context.inputTexture("opaqueDepth"); opaqueDepth.valid()) {
                if (auto r = hzbHistory_.buildFromOpaqueDepth(
                        *device_, cmd, **registry, *hzbPipeline_, opaqueDepth.view(), context.width(), context.height()); !r) {
                    return r;
                }
            }
        }
        if (auto r = hzbHistory_.bindPreviousForCulling(cmd, writer, params.enableHzbCull != 0u, params); !r) {
            return r;
        }
        if (auto r = prepareGpuStatsBuffer(*device_, cmd, writer, snap, collectStats, params); !r) {
            return r;
        }

        bindLightingEnvironmentAndShadows(context, *device_, cmd, writer, params);
        const bool ssBounceEnabled = context.properties().value("ssBounceEnabled", true);
        const float ssBounceStrength = shellFurFloat(context.properties(), "ssBounceStrength", 1.0f, 0.0f, 4.0f);
        const float ssContactAoStrength = shellFurFloat(context.properties(), "ssContactAoStrength", 0.45f, 0.0f, 1.0f);
        const float ssBounceRadius = shellFurFloat(context.properties(), "ssBounceRadius", 0.45f, 0.05f, 2.0f);
        const float ssBounceMaxRad = 6.0f;
        if (ssBounceEnabled && (ssBounceStrength > 0.0f || ssContactAoStrength > 0.0f) &&
            params.hasLumenGi == 0u && params.hasOpaqueColor != 0u && params.hasOpaqueDepth != 0u) {
            auto opaqueColor = context.inputTexture("opaqueColor");
            auto opaqueDepth = context.inputTexture("opaqueDepth");
            if (opaqueColor.valid() && opaqueDepth.valid()) {
                if (auto r = bouncePyramid_.buildFromOpaque(
                        *device_, cmd, **registry, opaqueColor.view(), opaqueDepth.view(),
                        camBuf->get(), context.width(), context.height(), ssBounceMaxRad); !r) {
                    return r;
                }
                if (auto r = bouncePyramid_.bindForShading(
                        cmd, writer, ssBounceStrength, ssContactAoStrength, ssBounceRadius, ssBounceMaxRad, params); !r) {
                    return r;
                }
            }
        }
        const bool useIndirect =
            context.properties().value("useIndirectPreCull", true) &&
            snap != nullptr && snap->valid() && clusterCount > 0u;
        const bool useHybridCore =
            useIndirect &&
            context.properties().value("hybridCoreBlend", true) &&
            (params.debugView <= 3u || params.debugView == 7u);
        params.hybridCoreBlend = useHybridCore ? 1u : 0u;
        const float hybridSplitFrac = shellFurFloat(context.properties(), "hybridCoreSplitFraction", 0.62f, 0.15f, 0.85f);
        params.lumenGiParams[3] = shellFurFloat(context.properties(), "hybridCoreCoverageThreshold", 0.42f, 0.15f, 0.90f);

        const bool trackOverdraw =
            (params.debugView == 7u) || context.properties().value("collectOverdrawStats", false);
        if (trackOverdraw) {
            if (auto r = overdrawTracker_.beginFrame(
                    *device_, cmd, **registry, writer, params, furSub, /*isBlendPass=*/true,
                    context.width(), context.height()); !r) {
                return r;
            }
        }

        const Rect area{0, 0, context.width(), context.height()};
        Result<> drawResult{};
        if (useHybridCore) {
            if (auto r = ensureHybridCoreBuffers(context.width(), context.height()); !r) {
                return r;
            }
            if (auto r = cmd.retainResource(coreVis0_); !r) { return r; }
            if (auto r = cmd.retainResource(coreVis0View_); !r) { return r; }
            if (auto r = cmd.retainResource(coreVis1_); !r) { return r; }
            if (auto r = cmd.retainResource(coreVis1View_); !r) { return r; }

            // Sub-pass 1: Disjoint Core Pre-Cull (0..splitSlot, outer->inner + 4-quartile front->back) &
            // Sub-pass 2: Disjoint Alpha-Tip Pre-Cull (splitSlot+1..maxSlot, inner->outer) using single opaqueDepth HZB!
            ShellFurPassParams coreParams = params;
            if (auto r = coreIndirectCuller_.execute(
                    *device_, cmd, **registry, writer, coreParams, *snap, camBuf->get(), hzbHistory_,
                    maxShellCount, /*renderModeOverride=*/0u, /*hybridSplitMode=*/1u, hybridSplitFrac); !r) {
                return r;
            }
            if (auto r = indirectCuller_.execute(
                    *device_, cmd, **registry, writer, params, *snap, camBuf->get(), hzbHistory_,
                    maxShellCount, /*renderModeOverride=*/1u, /*hybridSplitMode=*/2u, hybridSplitFrac); !r) {
                return r;
            }
            auto coreEncoded = writer.encode(coreParams, kShellFurABI);
            if (!coreEncoded) {
                return makeError(coreEncoded.error());
            }
            if (auto r = coreEncoded->bindResources(cmd); !r) {
                return r;
            }
            const auto coreRoot = coreEncoded->root();

            const SyncScope prevCoreVisScope = (coreVisLayout_ == TextureLayout::ShaderRead)
                ? SyncScope{PipelineStageBits::FragmentShader, AccessBits::ShaderRead}
                : SyncScope{};
            const std::array<TextureBarrierDesc, 2> coreVisToWrite = {
                TextureBarrierDesc{
                    .texture = coreVis0_.get(),
                    .oldLayout = coreVisLayout_,
                    .newLayout = TextureLayout::ColorAttachment,
                    .before = prevCoreVisScope,
                    .after = {PipelineStageBits::ColorAttachment, AccessBits::ColorWrite},
                },
                TextureBarrierDesc{
                    .texture = coreVis1_.get(),
                    .oldLayout = coreVisLayout_,
                    .newLayout = TextureLayout::ColorAttachment,
                    .before = prevCoreVisScope,
                    .after = {PipelineStageBits::ColorAttachment, AccessBits::ColorWrite},
                },
            };
            if (auto r = cmd.synchronize({.textures = {coreVisToWrite.data(), coreVisToWrite.size()}}); !r) {
                return r;
            }
            coreVisLayout_ = TextureLayout::ColorAttachment;

            std::array<RenderingAttachmentDesc, 2> coreColorAtts = {
                RenderingAttachmentDesc{
                    .view = coreVis0View_.get(),
                    .layout = TextureLayout::ColorAttachment,
                    .loadOp = LoadOp::Clear,
                    .storeOp = StoreOp::Store,
                    .clearColor = {0.0f, 0.0f, 0.0f, 0.0f},
                },
                RenderingAttachmentDesc{
                    .view = coreVis1View_.get(),
                    .layout = TextureLayout::ColorAttachment,
                    .loadOp = LoadOp::Clear,
                    .storeOp = StoreOp::Store,
                    .clearColor = {0.0f, 0.0f, 0.0f, 0.0f},
                },
            };
            RenderingAttachmentDesc coreDepthAtt{
                .view = outDepth.view(),
                .layout = TextureLayout::DepthStencilAttachment,
                .loadOp = LoadOp::Clear,
                .storeOp = StoreOp::Store,
                .clearDepth = 0.0f,
            };
            if (auto r = cmd.beginRendering(RenderingDesc{
                    .renderArea = area,
                    .colorAttachments = {coreColorAtts.data(), coreColorAtts.size()},
                    .depthStencilAttachment = &coreDepthAtt,
                }); !r) {
                return r;
            }
            drawResult = cmd.setViewport({0.0f, 0.0f, float(context.width()), float(context.height()), 0.0f, 1.0f});
            if (drawResult) {
                cmd.setScissor(area);
            }
            // 1a. Seed reversed-Z depth from opaqueDepth.
            if (drawResult && params.hasOpaqueDepth != 0u) {
                drawResult = cmd.bindExecution(coreDepthSeedPipeline_->execution(), &coreRoot, sizeof(coreRoot));
                if (drawResult) {
                    drawResult = cmd.draw(3u);
                }
            }
            // 1b. Rasterize disjoint inner core shells (0..splitSlot, outer->inner Early-Z, zero lighting ALU).
            if (drawResult) {
                const auto& activeCorePipe = (trackOverdraw && hybridCoreIndirectOverdrawPipeline_)
                    ? hybridCoreIndirectOverdrawPipeline_
                    : hybridCoreIndirectPipeline_;
                drawResult = cmd.bindExecution(activeCorePipe->execution(), &coreRoot, sizeof(coreRoot));
                if (drawResult) {
                    auto slice = coreIndirectCuller_.shellIndirectSlice();
                    drawResult = slice ? cmd.drawMeshTasksIndirect(*slice) : makeError(slice.error());
                }
            }
            cmd.endRendering();
            if (!drawResult) {
                return drawResult;
            }

            // Transition coreVis0/1 for fullscreen O(1) lighting read and synchronize coreDepth for Alpha-Tip Early-Z.
            const std::array<TextureBarrierDesc, 3> postCoreBarriers = {
                TextureBarrierDesc{
                    .texture = coreVis0_.get(),
                    .oldLayout = TextureLayout::ColorAttachment,
                    .newLayout = TextureLayout::ShaderRead,
                    .before = {PipelineStageBits::ColorAttachment, AccessBits::ColorWrite},
                    .after = {PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
                },
                TextureBarrierDesc{
                    .texture = coreVis1_.get(),
                    .oldLayout = TextureLayout::ColorAttachment,
                    .newLayout = TextureLayout::ShaderRead,
                    .before = {PipelineStageBits::ColorAttachment, AccessBits::ColorWrite},
                    .after = {PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
                },
                TextureBarrierDesc{
                    .texture = outDepth.texture(),
                    .oldLayout = TextureLayout::DepthStencilAttachment,
                    .newLayout = TextureLayout::DepthStencilAttachment,
                    .before = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilWrite},
                    .after = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilRead},
                },
            };
            if (auto r = cmd.synchronize({.textures = {postCoreBarriers.data(), postCoreBarriers.size()}}); !r) {
                return r;
            }
            coreVisLayout_ = TextureLayout::ShaderRead;

            params.furVis0 = writer.sampledImageHandle(coreVis0View_.get());
            params.furVis1 = writer.sampledImageHandle(coreVis1View_.get());
            auto encoded = writer.encode(params, kShellFurABI);
            if (!encoded) {
                return makeError(encoded.error());
            }
            if (auto r = encoded->bindResources(cmd); !r) {
                return r;
            }
            const auto root = encoded->root();

            RenderingAttachmentDesc colorAtt{
                .view = outColor.view(),
                .layout = TextureLayout::ColorAttachment,
                .loadOp = LoadOp::DontCare,
                .storeOp = StoreOp::Store,
            };
            RenderingAttachmentDesc tipDepthAtt{
                .view = outDepth.view(),
                .layout = TextureLayout::DepthStencilAttachment,
                .loadOp = LoadOp::Load,
                .storeOp = StoreOp::Store,
            };
            if (auto r = cmd.beginRendering(RenderingDesc{
                    .renderArea = area,
                    .colorAttachments = {&colorAtt, 1},
                    .depthStencilAttachment = &tipDepthAtt,
                }); !r) {
                return r;
            }
            drawResult = cmd.setViewport({0.0f, 0.0f, float(context.width()), float(context.height()), 0.0f, 1.0f});
            if (drawResult) {
                cmd.setScissor(area);
            }
            // 2a. Fullscreen O(1) Core Deferred Lighting directly into outColor (zero extra color attachment load/store).
            if (drawResult) {
                drawResult = cmd.bindExecution(hybridCoreLightingPipeline_->execution(), &root, sizeof(root));
                if (drawResult) {
                    drawResult = cmd.draw(3u);
                }
            }
            // 2b. Grazing Silhouette Fins strictly in front of coreDepth (CompareOp::Greater).
            if (drawResult && params.enableFins != 0u && finClusterCount > 0u) {
                const auto& activeFinPipe = (trackOverdraw && finBlendTipOverdrawPipeline_)
                    ? finBlendTipOverdrawPipeline_
                    : finBlendTipPipeline_;
                drawResult = cmd.bindExecution(activeFinPipe->execution(), &root, sizeof(root));
                if (drawResult) {
                    auto slice = indirectCuller_.finIndirectSlice();
                    drawResult = slice ? cmd.drawMeshTasksIndirect(*slice) : makeError(slice.error());
                }
            }
            // 2c. Soft Alpha-Blended Outer Tips strictly in front of coreDepth (CompareOp::Greater, hardware Early-Z kills core).
            if (drawResult && clusterCount > 0u && maxShellCount > 0u) {
                const auto& activeTipPipe = (trackOverdraw && blendIndirectTipOverdrawPipeline_)
                    ? blendIndirectTipOverdrawPipeline_
                    : blendIndirectTipPipeline_;
                drawResult = cmd.bindExecution(activeTipPipe->execution(), &root, sizeof(root));
                if (drawResult) {
                    auto slice = indirectCuller_.shellIndirectSlice();
                    drawResult = slice ? cmd.drawMeshTasksIndirect(*slice) : makeError(slice.error());
                }
            }
            cmd.endRendering();
        } else {
            if (useIndirect) {
                if (auto r = indirectCuller_.execute(
                        *device_, cmd, **registry, writer, params, *snap, camBuf->get(), hzbHistory_, maxShellCount); !r) {
                    return r;
                }
            }
            auto encoded = writer.encode(params, kShellFurABI);
            if (!encoded) {
                return makeError(encoded.error());
            }
            if (auto r = encoded->bindResources(cmd); !r) {
                return r;
            }
            const auto root = encoded->root();

            RenderingAttachmentDesc colorAtt{
                .view = outColor.view(),
                .layout = TextureLayout::ColorAttachment,
                .loadOp = LoadOp::Clear,
                .storeOp = StoreOp::Store,
                .clearColor = {0.0f, 0.0f, 0.0f, 1.0f},
            };
            RenderingAttachmentDesc depthAtt{
                .view = outDepth.view(),
                .layout = TextureLayout::DepthStencilAttachment,
                .loadOp = LoadOp::Clear,
                .storeOp = StoreOp::Store,
                .clearDepth = 0.0f,
            };

            if (auto r = cmd.beginRendering(RenderingDesc{
                    .renderArea = area,
                    .colorAttachments = {&colorAtt, 1},
                    .depthStencilAttachment = &depthAtt,
                }); !r) {
                return r;
            }
            drawResult = cmd.setViewport({0.0f, 0.0f, float(context.width()), float(context.height()), 0.0f, 1.0f});
            if (drawResult) {
                cmd.setScissor(area);
            }
            // Step 1: Seed opaque HDR color & reversed-Z depth.
            if (drawResult && (params.hasOpaqueColor != 0u || params.hasOpaqueDepth != 0u)) {
                drawResult = cmd.bindExecution(seedPipeline_->execution(), &root, sizeof(root));
                if (drawResult) {
                    drawResult = cmd.draw(3u);
                }
            }
            // Step 2: Hardware Premultiplied Alpha-Blended Grazing Silhouette Fins (drawn before shells so outer tips blend cleanly over fin roots).
            if (drawResult && params.enableFins != 0u && finClusterCount > 0u) {
                const auto& activeFinBlendPipe =
                    (trackOverdraw && finBlendOverdrawPipeline_) ? finBlendOverdrawPipeline_ : finBlendPipeline_;
                drawResult = cmd.bindExecution(activeFinBlendPipe->execution(), &root, sizeof(root));
                if (drawResult) {
                    if (params.useIndirectPreCull != 0u) {
                        auto slice = indirectCuller_.finIndirectSlice();
                        drawResult = slice ? cmd.drawMeshTasksIndirect(*slice) : makeError(slice.error());
                    } else {
                        drawResult = cmd.drawMeshTasks(finClusterCount, 1u, 1u);
                    }
                }
            }
            // Step 3: Hardware Premultiplied Alpha-Blended Shells (height-monotonic global inner -> outer).
            if (drawResult && clusterCount > 0u && maxShellCount > 0u) {
                if (params.useIndirectPreCull != 0u) {
                    const auto& activePipe = (trackOverdraw && blendIndirectOverdrawPipeline_)
                        ? blendIndirectOverdrawPipeline_
                        : blendIndirectPipeline_;
                    drawResult = cmd.bindExecution(activePipe->execution(), &root, sizeof(root));
                    if (drawResult) {
                        auto slice = indirectCuller_.shellIndirectSlice();
                        drawResult = slice ? cmd.drawMeshTasksIndirect(*slice) : makeError(slice.error());
                    }
                } else {
                    const auto& activeBlendPipe =
                        (trackOverdraw && blendOverdrawPipeline_) ? blendOverdrawPipeline_ : blendPipeline_;
                    drawResult = cmd.bindExecution(activeBlendPipe->execution(), &root, sizeof(root));
                    if (drawResult) {
                        drawResult = cmd.drawMeshTasks(clusterCount, maxShellCount, 1u);
                    }
                }
            }
            cmd.endRendering();
        }
        if (drawResult && trackOverdraw) {
            drawResult = overdrawTracker_.endFrame(
                *device_, cmd, **registry, context.width(), context.height(), frameIdx);
        }
        if (drawResult && params.debugView == 7u && overdrawVisPipeline_) {
            auto visEncoded = writer.encode(params, kShellFurABI);
            if (!visEncoded) {
                return makeError(visEncoded.error());
            }
            const TextureBarrierDesc colorToVis{
                .texture = outColor.texture(),
                .oldLayout = TextureLayout::ColorAttachment,
                .newLayout = TextureLayout::ColorAttachment,
                .before = {PipelineStageBits::ColorAttachment, AccessBits::ColorWrite},
                .after = {PipelineStageBits::ColorAttachment, AccessBits::ColorWrite},
            };
            drawResult = cmd.synchronize({.textures = {&colorToVis, 1}});
            if (drawResult) {
                drawResult = visEncoded->bindResources(cmd);
            }
            if (drawResult) {
                const auto visRoot = visEncoded->root();
                RenderingAttachmentDesc visAtt{
                    .view = outColor.view(),
                    .layout = TextureLayout::ColorAttachment,
                    .loadOp = LoadOp::DontCare,
                    .storeOp = StoreOp::Store,
                };
                drawResult = cmd.beginRendering(RenderingDesc{
                    .renderArea = area,
                    .colorAttachments = {&visAtt, 1},
                });
                if (drawResult) {
                    drawResult = cmd.setViewport({0.0f, 0.0f, float(context.width()), float(context.height()), 0.0f, 1.0f});
                    if (drawResult) {
                        cmd.setScissor(area);
                        drawResult = cmd.bindExecution(overdrawVisPipeline_->execution(), &visRoot, sizeof(visRoot));
                    }
                    if (drawResult) {
                        drawResult = cmd.draw(3u);
                    }
                    cmd.endRendering();
                }
            }
        }
        if (drawResult) {
            drawResult = readbackGpuStatsBuffer(cmd, snap, collectStats);
        }
        return drawResult;
    }

private:
    Result<> ensureHybridCoreBuffers(uint32_t width, uint32_t height)
    {
        if (width == 0u || height == 0u) { return makeError(Error::InvalidArgument); }
        if (coreVis0_ && coreVis1_ && coreVisWidth_ == width && coreVisHeight_ == height) {
            return {};
        }
        coreVis0View_.reset();
        coreVis1View_.reset();
        coreVis0_.reset();
        coreVis1_.reset();
        coreVisWidth_ = 0u;
        coreVisHeight_ = 0u;
        coreVisLayout_ = TextureLayout::Undefined;

        auto makeTex = [&](Format fmt, std::shared_ptr<Texture>& outTex, std::shared_ptr<TextureView>& outView) -> Result<> {
            auto t = device_->createTexture(TextureDesc{
                .type = TextureType::Texture2D,
                .usage = TextureUsageBits::ColorAttachment | TextureUsageBits::Sampled,
                .format = fmt,
                .width = width,
                .height = height,
                .depth = 1u,
                .mipCount = 1u,
                .layerCount = 1u,
                .memoryLocation = MemoryLocation::Device,
            });
            if (!t || !*t) { return makeError(t ? Error::Failure : t.error()); }
            outTex = std::shared_ptr<Texture>(std::move(*t));
            auto v = device_->createTextureView(*outTex, TextureViewDesc{.format = fmt});
            if (!v || !*v) { return makeError(v ? Error::Failure : v.error()); }
            outView = std::shared_ptr<TextureView>(std::move(*v));
            return {};
        };
        if (auto r = makeTex(Format::RGBA32Uint, coreVis0_, coreVis0View_); !r) { return r; }
        if (auto r = makeTex(Format::RGBA32Sfloat, coreVis1_, coreVis1View_); !r) { return r; }
        coreVisWidth_ = width;
        coreVisHeight_ = height;
        coreVisLayout_ = TextureLayout::Undefined;
        return {};
    }

    Device* device_ = nullptr;
    std::unique_ptr<ShaderModule> seedVS_;
    std::unique_ptr<ShaderModule> seedFS_;
    std::unique_ptr<ShaderModule> depthSeedFS_;
    std::unique_ptr<ShaderModule> taskShader_;
    std::unique_ptr<ShaderModule> meshShader_;
    std::unique_ptr<ShaderModule> meshIndirectShader_;
    std::unique_ptr<ShaderModule> fragShader_;
    std::unique_ptr<ShaderModule> fragOverdrawShader_;
    std::unique_ptr<ShaderModule> hybridCoreFS_;
    std::unique_ptr<ShaderModule> hybridCoreOdFS_;
    std::unique_ptr<ShaderModule> hybridCoreLightingFS_;
    std::unique_ptr<ShaderModule> finTaskShader_;
    std::unique_ptr<ShaderModule> finMeshShader_;
    std::unique_ptr<ShaderModule> finFragShader_;
    std::unique_ptr<ShaderModule> finFragOverdrawShader_;
    std::unique_ptr<ShaderModule> hzbShader_;
    std::unique_ptr<ShaderModule> overdrawFS_;
    std::unique_ptr<GraphicsPipeline> seedPipeline_;
    std::unique_ptr<GraphicsPipeline> coreDepthSeedPipeline_;
    std::unique_ptr<GraphicsPipeline> hybridCoreIndirectPipeline_;
    std::unique_ptr<GraphicsPipeline> hybridCoreIndirectOverdrawPipeline_;
    std::unique_ptr<GraphicsPipeline> hybridCoreLightingPipeline_;
    std::unique_ptr<GraphicsPipeline> blendPipeline_;
    std::unique_ptr<GraphicsPipeline> blendOverdrawPipeline_;
    std::unique_ptr<GraphicsPipeline> blendIndirectPipeline_;
    std::unique_ptr<GraphicsPipeline> blendIndirectOverdrawPipeline_;
    std::unique_ptr<GraphicsPipeline> blendIndirectTipPipeline_;
    std::unique_ptr<GraphicsPipeline> blendIndirectTipOverdrawPipeline_;
    std::unique_ptr<GraphicsPipeline> finBlendPipeline_;
    std::unique_ptr<GraphicsPipeline> finBlendOverdrawPipeline_;
    std::unique_ptr<GraphicsPipeline> finBlendTipPipeline_;
    std::unique_ptr<GraphicsPipeline> finBlendTipOverdrawPipeline_;
    std::unique_ptr<GraphicsPipeline> overdrawVisPipeline_;
    std::unique_ptr<ComputePipeline> hzbPipeline_;
    ShellFurHZBHistory hzbHistory_;
    ShellFurBouncePyramid bouncePyramid_;
    ShellFurIndirectCuller coreIndirectCuller_;
    ShellFurIndirectCuller indirectCuller_;
    ShellFurOverdrawTracker overdrawTracker_;
    std::shared_ptr<Texture> coreVis0_;
    std::shared_ptr<TextureView> coreVis0View_;
    std::shared_ptr<Texture> coreVis1_;
    std::shared_ptr<TextureView> coreVis1View_;
    uint32_t coreVisWidth_ = 0u;
    uint32_t coreVisHeight_ = 0u;
    TextureLayout coreVisLayout_ = TextureLayout::Undefined;
};

class ShellFurVSMShadowCasterImpl final : public ShellFurVSMShadowCaster {
public:
    Result<> record(
        Device& device,
        CommandBuffer& cmd,
        ResourceRegistry& registry,
        const ShellFurSnapshot& snap,
        std::span<const ShellFurVSMShadowFaceTarget> faces,
        uint32_t shadowShellCount,
        float shadowDensityScale,
        std::string& log) override
    {
        if (faces.empty() || !snap.valid()) {
            return {};
        }
        const auto& caps = device.capabilities();
        if (!caps.taskShader || !caps.meshShader || !caps.bindlessDescriptorHeap) {
            return {};
        }
        if (auto r = ensurePipeline(device, log); !r) {
            return r;
        }

        Texture* atlas = faces[0].atlas;
        TextureView* atlasView = faces[0].atlasView;
        if (atlas == nullptr || atlasView == nullptr) {
            return {};
        }
        const uint32_t atlasWidth = atlas->desc().width;
        const uint32_t atlasHeight = atlas->desc().height;
        const uint32_t layerCount = std::max(atlas->desc().layerCount, 1u);
        if (atlasWidth == 0u || atlasHeight == 0u) {
            return {};
        }

        if (auto r = cmd.retainResource(snap.verticesBuffer); !r) { return r; }
        if (auto r = cmd.retainResource(snap.meshletVerticesBuffer); !r) { return r; }
        if (auto r = cmd.retainResource(snap.meshletTrianglesBuffer); !r) { return r; }
        if (auto r = cmd.retainResource(snap.clustersBuffer); !r) { return r; }
        if (auto r = cmd.retainResource(snap.instancesBuffer); !r) { return r; }

        // Upload bindless fur texture handle table once across all VSM faces.
        std::shared_ptr<Buffer> handleBuf;
        uint32_t furTextureCount = 0u;
        {
            ParameterWriter texWriter(device, registry, RenderFrameContext::from(cmd));
            if (!snap.textureViews.empty()) {
                std::vector<uint32_t> handles;
                handles.reserve(snap.textureViews.size());
                for (size_t i = 0; i < snap.textureViews.size(); ++i) {
                    const auto& view = snap.textureViews[i];
                    if (!view) {
                        handles.push_back(0xFFFFFFFFu);
                        continue;
                    }
                    if (i < snap.textures.size() && snap.textures[i]) {
                        if (auto r = cmd.retainResource(snap.textures[i]); !r) { return r; }
                    }
                    if (auto r = cmd.retainResource(view); !r) { return r; }
                    handles.push_back(texWriter.sampledImageHandle(view.get()).index);
                }
                auto bufRes = uploadTransientHostBuffer(device, cmd, handles.data(), handles.size() * sizeof(uint32_t));
                if (!bufRes) {
                    log = "ShellFurVsmShadowCaster failed to upload fur texture handle buffer";
                    return makeError(bufRes.error());
                }
                handleBuf = std::move(*bufRes);
                furTextureCount = static_cast<uint32_t>(handles.size());
            }
        }

        struct PreparedFaceDraw {
            EncodedParameters encoded;
            uint32_t clipmapLevels = 0u;
        };
        std::vector<PreparedFaceDraw> draws;
        draws.reserve(faces.size());

        const uint32_t clampedShells = std::clamp(shadowShellCount, 1u, 6u);
        const float clampedDensity = std::isfinite(shadowDensityScale) ? std::clamp(shadowDensityScale, 0.2f, 3.0f) : 1.15f;

        for (const auto& face : faces) {
            if (face.atlas != atlas || face.atlasView != atlasView ||
                face.pageTable == nullptr || face.projections == nullptr ||
                face.physicalPagesX == 0u || face.physicalPagesY == 0u ||
                face.pageSize == 0u || face.clipmapCount == 0u) {
                continue;
            }
            ParameterWriter writer(device, registry, RenderFrameContext::from(cmd));
            ShellFurVSMShadowParams params{};
            params.vertices = writer.bufferSpan<ShellFurVertex>(snap.verticesBuffer.get());
            params.meshletVertices = writer.bufferSpan<uint32_t>(snap.meshletVerticesBuffer.get());
            params.meshletTriangles = writer.bufferSpan<uint32_t>(snap.meshletTrianglesBuffer.get());
            params.clusters = writer.bufferSpan<ShellFurCluster>(snap.clustersBuffer.get());
            params.instances = writer.bufferSpan<ShellFurInstanceGPU>(snap.instancesBuffer.get());
            params.furTextureSampler = writer.samplerHandle({
                .addressU = SamplerAddressMode::Repeat,
                .addressV = SamplerAddressMode::Repeat,
            });
            if (handleBuf && furTextureCount > 0u) {
                params.furTextureHandles = writer.bufferSpan<uint32_t>(handleBuf.get());
                params.furTextureCount = furTextureCount;
            }
            params.vsmPages = writer.buffer(face.pageTable);
            params.vsmProjections = writer.buffer(face.projections);
            params.clusterCount = snap.clusterCount;
            params.instanceCount = snap.instanceCount;
            params.physicalPagesX = face.physicalPagesX;
            params.physicalPagesY = face.physicalPagesY;
            params.clipmapCount = face.clipmapCount;
            params.pageSize = face.pageSize;
            params.isLocalLight = face.isLocalLight ? 1u : 0u;
            params.shadowShellCount = clampedShells;
            params.shadowDensityScale = clampedDensity;

            auto encoded = writer.encode(params, kShellFurVsmShadowABI);
            if (!encoded) {
                log = "ShellFurVsmShadowCaster failed to encode ShellFurVSMShadowParams";
                return makeError(encoded.error());
            }
            draws.push_back(PreparedFaceDraw{
                .encoded = std::move(*encoded),
                .clipmapLevels = face.clipmapCount + 1u,
            });
        }

        if (draws.empty()) {
            return {};
        }

        // Transition VSM shared physical pool atlas from ShaderRead -> DepthStencilAttachment,
        // rasterize fuzzy fur silhouettes into dirty physical pages, and transition back to ShaderRead.
        const TextureBarrierDesc beginBarrier{
            .texture = atlas,
            .oldLayout = TextureLayout::ShaderRead,
            .newLayout = TextureLayout::DepthStencilAttachment,
            .before = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
            .after = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilRead | AccessBits::DepthStencilWrite},
            .range = {.baseMip = 0u, .mipCount = 1u, .baseLayer = 0u, .layerCount = layerCount},
        };
        if (auto r = cmd.synchronize({.textures = {&beginBarrier, 1}}); !r) {
            return r;
        }

        const Rect area{.width = atlasWidth, .height = atlasHeight};
        const RenderingAttachmentDesc depthAttachment{
            .view = atlasView,
            .layout = TextureLayout::DepthStencilAttachment,
            .loadOp = LoadOp::Load,
            .storeOp = StoreOp::Store,
        };
        if (auto r = cmd.beginRendering({
                .renderArea = area,
                .depthStencilAttachment = &depthAttachment,
                .layerCount = layerCount,
            }); !r) {
            return r;
        }
        if (auto r = cmd.setViewport({.width = float(atlasWidth), .height = float(atlasHeight), .maxDepth = 1.0f}); !r) {
            (void)cmd.endRendering();
            return r;
        }
        cmd.setScissor(area);

        for (auto& draw : draws) {
            if (auto r = draw.encoded.bindResources(cmd); !r) {
                (void)cmd.endRendering();
                return r;
            }
            const auto root = draw.encoded.root();
            if (auto r = cmd.bindExecution(pipeline_->execution(), &root, sizeof(root)); !r) {
                (void)cmd.endRendering();
                return r;
            }
            if (auto r = cmd.drawMeshTasks(snap.clusterCount, draw.clipmapLevels, 1u); !r) {
                (void)cmd.endRendering();
                return r;
            }
        }

        cmd.endRendering();

        const TextureBarrierDesc endBarrier{
            .texture = atlas,
            .oldLayout = TextureLayout::DepthStencilAttachment,
            .newLayout = TextureLayout::ShaderRead,
            .before = {PipelineStageBits::DepthStencil, AccessBits::DepthStencilWrite},
            .after = {PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader, AccessBits::ShaderRead},
            .range = {.baseMip = 0u, .mipCount = 1u, .baseLayer = 0u, .layerCount = layerCount},
        };
        return cmd.synchronize({.textures = {&endBarrier, 1}});
    }

private:
    Result<> ensurePipeline(Device& device, std::string& log)
    {
        if (device_ == &device && pipeline_ != nullptr) {
            return {};
        }
        taskShader_.reset();
        meshShader_.reset();
        fragShader_.reset();
        pipeline_.reset();
        device_ = &device;

        if (auto r = compileShellFurShaderStage(device, "shellFurVsmShadowTaskMain", true, taskShader_, log); !r) {
            return r;
        }
        if (auto r = compileShellFurShaderStage(device, "shellFurVsmShadowMeshMain", true, meshShader_, log); !r) {
            return r;
        }
        if (auto r = compileShellFurShaderStage(device, "shellFurVsmShadowFragMain", false, fragShader_, log); !r) {
            return r;
        }
        auto pipe = ShaderRegistry::instance().getGraphicsPipeline(device, GraphicsPipelineDesc{
            .taskShader = {taskShader_.get()},
            .meshShader = {meshShader_.get()},
            .fragmentShader = {fragShader_.get()},
            .colorAttachmentCount = 0u,
            .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::GreaterEqual},
            .usesBindlessHeap = true,
        });
        if (!pipe) {
            log = "ShellFurVsmShadowCaster failed to create depth-only VSM fur shadow pipeline";
            return makeError(pipe.error());
        }
        pipeline_ = std::move(*pipe);
        return {};
    }

    Device* device_ = nullptr;
    std::unique_ptr<ShaderModule> taskShader_;
    std::unique_ptr<ShaderModule> meshShader_;
    std::unique_ptr<ShaderModule> fragShader_;
    std::unique_ptr<GraphicsPipeline> pipeline_;
};

} // namespace

std::unique_ptr<ShellFurVSMShadowCaster> createShellFurVSMShadowCaster()
{
    return std::make_unique<ShellFurVSMShadowCasterImpl>();
}

std::unique_ptr<RenderGraphPass> createShellFurVisibilityPass()
{
    return std::make_unique<ShellFurVisibilityPass>();
}

std::unique_ptr<RenderGraphPass> createShellFurLightingPass()
{
    return std::make_unique<ShellFurLightingPass>();
}

std::unique_ptr<RenderGraphPass> createShellFurBlendPass()
{
    return std::make_unique<ShellFurBlendPass>();
}

} // namespace metallic::render::builtin_pass
