#include "RHITest.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Debug/DebugHash.h"
#include "harness/ValidationRecorder.h"
#include "harness/VulkanDiagnostics.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Environment/CelestialLighting.h"
#include "Runtime/Render/GPUDrivenRaster.h"
#include "Runtime/Render/Profiling/CPUProfile.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/ScreenSpaceShadows.h"
#include "Runtime/Render/Shadow/VirtualShadowMapCasters.h"
#include "Runtime/Render/Shadow/VirtualShadowMaps.h"
#include "Runtime/Render/Shadow/VirtualShadowMapLights.h"
#include "Runtime/Render/Shadow/VirtualShadowMapProfiling.h"
#include "Runtime/Render/Shadow/VirtualShadowMapResolution.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/SceneDocument.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace metallic::tests {
namespace {

using namespace render;
using Json = nlohmann::json;
using Point = std::array<double, 3>;
constexpr uint32_t kWidth = 257, kHeight = 193;
constexpr size_t kPixels = size_t(kWidth) * kHeight;
constexpr uint32_t kPageSize = 128, kPagesPerAxis = 16, kClipmapCount = 4;
constexpr float kFirstExtent = 4;

void require(bool condition, const std::string& message)
{
    if (!condition) { throw std::runtime_error(message); }
}

template<class T>
void require(const Result<T>& result, const std::string& message)
{
    require(bool(result), message + (result ? "" : ": " + std::string(resultToString(result))));
}

Point add(Point a, Point b)
{
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

Point scale(Point a, double amount)
{
    return {a[0] * amount, a[1] * amount, a[2] * amount};
}

double dot(Point a, Point b)
{
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Point cross(Point a, Point b)
{
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
}

Point normalized(Point value)
{
    return scale(value, 1 / std::sqrt(dot(value, value)));
}

Point point(const float* value)
{
    return {value[0], value[1], value[2]};
}

class VSMDepthFixturePass final : public RasterPass {
public:
    RenderGraphSceneDependency sceneDependency() const override
    {
        return {RenderGraphSceneSource::Input, {"depth", "rasterInfo"}};
    }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        reflection.addBindlessSampledInput("depth").format = Format::D32Sfloat;
        reflection.addBufferInput("rasterInfo").buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo))
            .shaderRead().memoryLocation = MemoryLocation::HostUpload;
        reflection.addTextureOutput("depth").depthStencilWrite()
            .transient(RenderGraphInitialization::FullOverwrite).format = Format::D32Sfloat;
        reflection.addBufferOutput("rasterInfo").buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo))
            .shaderRead().memoryLocation = MemoryLocation::HostUpload;
        return reflection;
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        const char* entries[]{"vsmDepthFixtureVertexMain", "vsmDepthFixtureFragmentMain"};
        for (size_t index = 0; index < shaders_.size(); ++index) {
            auto compiled = compileSlangShaderToSpirv({.moduleName = "VirtualShadowMapDepthFixture",
                .entryPointName = entries[index], .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"}, log);
            if (!compiled) { return std::unexpected(compiled.error()); }
            auto shader = context.device->createShaderModule({.spirv = compiled->spirv});
            if (!shader) { return std::unexpected(shader.error()); }
            shaders_[index] = std::move(*shader);
        }
        return context.device->createGraphicsPipeline({.vertexShader = {shaders_[0].get()},
            .fragmentShader = {shaders_[1].get()}, .depthStencilFormat = Format::D32Sfloat,
            .rasterization = {.cullMode = CullMode::None},
            .depthStencil = {.depthTestEnable = true, .depthWriteEnable = true, .depthCompareOp = CompareOp::Always},
            .usesBindlessHeap = true})
            .transform([&](auto pipeline) { pipeline_ = std::move(pipeline); });
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        VisibilityBufferFrameInfo info;
        auto* input = context.inputBuffer("rasterInfo").buffer();
        const void* mapped = input->map();
        if (!mapped) { return makeError(Error::Failure); }
        std::memcpy(&info, mapped, sizeof(info));
        input->unmap();
        const bool standard = context.properties().value("standardDepth", false);
        info.clipOrtho[3] = standard ? 0.0f : 1.0f;
        auto* output = context.outputBuffer("rasterInfo").buffer();
        void* destination = output->map();
        if (!destination) { return makeError(Error::Failure); }
        std::memcpy(destination, &info, sizeof(info));
        output->flush();
        output->unmap();

        auto& commands = context.commandBuffer();
        const Rect area{.width = context.width(), .height = context.height()};
        const RenderingAttachmentDesc depth{.view = context.outputTexture("depth").view(),
            .layout = TextureLayout::DepthStencilAttachment, .loadOp = LoadOp::DontCare, .storeOp = StoreOp::Store};
        if (auto result = commands.beginRendering({.renderArea = area, .depthStencilAttachment = &depth}); !result) { return result; }
        if (auto result = commands.setViewport({.width = float(area.width), .height = float(area.height), .maxDepth = 1}); !result) { return result; }
        commands.setScissor(area);
        const uint32_t push[]{context.bindlessInput("depth")->shaderIndex, standard ? 1u : 0u};
        if (auto result = commands.bindExecution(pipeline_->execution(), push, sizeof(push)); !result) { return result; }
        if (auto result = commands.draw(3); !result) { return result; }
        commands.endRendering();
        return {};
    }

private:
    std::array<std::unique_ptr<ShaderModule>, 2> shaders_;
    std::unique_ptr<GraphicsPipeline> pipeline_;
};

// Graph-owned readback survives until the next graph compilation. Each snapshot
// is copied after PreviewRenderer has waited for its GPU submission.
struct EvidenceState {
    Buffer* readback = nullptr;
    std::map<std::string, Buffer*> namedReadbacks;
    VisibilityBufferFrameInfo camera;
};

std::shared_ptr<EvidenceState> activeEvidence;

struct ReadbackLayout {
    uint64_t shadow = 0;
    uint64_t debug = (kPixels + 3) & ~uint64_t(3);
    uint64_t rasterDepth = debug + kPixels * 4;
    uint64_t receiverDepth = rasterDepth + kPixels * 4;
    uint64_t statistics = receiverDepth + kPixels * 4;
    uint64_t parameters = statistics + 32 * sizeof(uint32_t);
    uint64_t size = parameters + sizeof(ScreenSpaceShadowParameters);
};

constexpr ReadbackLayout kReadback;
constexpr uint64_t kResolutionDiagnosticSize = 8 * sizeof(uint32_t);

class VSMEvidencePass final : public UnsafePass {
public:
    explicit VSMEvidencePass(std::shared_ptr<EvidenceState> state) : state_(std::move(state)) {}

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        reflection.addTextureInput("shadow").transferRead().format = Format::R8Unorm;
        reflection.addTextureInput("debug").transferRead().format = Format::RGBA8Unorm;
        reflection.addTextureInput("rasterDepth").transferRead().format = Format::D32Sfloat;
        reflection.addTextureInput("receiverDepth").transferRead().format = Format::D32Sfloat;
        reflection.addBufferInput("statistics").buffer(32 * sizeof(uint32_t), sizeof(uint32_t)).transferRead();
        reflection.addBufferInput("parameters").buffer(sizeof(ScreenSpaceShadowParameters), sizeof(ScreenSpaceShadowParameters)).transferRead();
        reflection.addBufferInput("rasterInfo").buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo))
            .shaderRead().memoryLocation = MemoryLocation::HostUpload;
        const bool captureResolution = properties().value("captureResolution", false);
        if (captureResolution) {
            reflection.addBufferInput("resolutionDiagnostics").buffer(kResolutionDiagnosticSize).transferRead();
        }
        reflection.addBufferOutput("data").buffer(kReadback.size +
            (captureResolution ? kResolutionDiagnosticSize : 0)).transferWrite().hostReadback();
        reflection.addTextureOutput("color").transferWrite().format = Format::RGBA8Unorm;
        return reflection;
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto& commands = context.commandBuffer();
        auto* buffer = context.outputBuffer("data").buffer();
        state_->readback = buffer;
        if (context.properties().contains("evidenceName")) {
            state_->namedReadbacks[context.properties().at("evidenceName").get<std::string>()] = buffer;
        }
        const char* fields[]{"shadow", "debug", "rasterDepth", "receiverDepth"};
        const uint64_t offsets[]{kReadback.shadow, kReadback.debug, kReadback.rasterDepth, kReadback.receiverDepth};
        const uint64_t sizes[]{kPixels, kPixels * 4, kPixels * 4, kPixels * 4};
        for (size_t index = 0; index < std::size(fields); ++index) {
            auto slice = buffer->slice({offsets[index], sizes[index]});
            if (!slice) { return std::unexpected(slice.error()); }
            if (auto result = commands.copyTextureToBuffer({.texture = context.inputTexture(fields[index]).texture(),
                .buffer = *slice, .width = kWidth, .height = kHeight}); !result) { return result; }
        }
        const char* bufferFields[]{"statistics", "parameters"};
        const uint64_t bufferOffsets[]{kReadback.statistics, kReadback.parameters};
        const uint64_t bufferSizes[]{32 * sizeof(uint32_t), sizeof(ScreenSpaceShadowParameters)};
        for (size_t index = 0; index < std::size(bufferFields); ++index) {
            auto source = context.inputBuffer(bufferFields[index]).buffer()->slice({0, bufferSizes[index]});
            if (!source) { return std::unexpected(source.error()); }
            auto destination = buffer->slice({bufferOffsets[index], bufferSizes[index]});
            if (!destination) { return std::unexpected(destination.error()); }
            if (auto result = commands.copyBuffer(*source, *destination); !result) { return result; }
        }
        if (context.properties().value("captureResolution", false)) {
            auto source = context.inputBuffer("resolutionDiagnostics").buffer()->slice({0, kResolutionDiagnosticSize});
            auto destination = buffer->slice({kReadback.size, kResolutionDiagnosticSize});
            if (!source) { return std::unexpected(source.error()); }
            if (!destination) { return std::unexpected(destination.error()); }
            if (auto result = commands.copyBuffer(*source, *destination); !result) { return result; }
        }
        auto* infoBuffer = context.inputBuffer("rasterInfo").buffer();
        const void* info = infoBuffer->map();
        if (!info) { return makeError(Error::Failure); }
        std::memcpy(&state_->camera, info, sizeof(state_->camera));
        infoBuffer->unmap();
        return commands.copyTexture({.source = context.inputTexture("debug").texture(),
            .destination = context.outputTexture("color").texture(), .width = kWidth, .height = kHeight, .depth = 1});
    }

private:
    std::shared_ptr<EvidenceState> state_;
};

void registerFixturePasses()
{
    static const bool registered = [] {
        return registerRenderGraphPassType("VSMDepthFixturePass", "Test-only actual raster depth conversion",
            [] { return std::make_unique<VSMDepthFixturePass>(); }) &&
            registerRenderGraphPassType("VSMEvidencePass", "Test-only VSM image and statistics readback",
            [] { return std::make_unique<VSMEvidencePass>(activeEvidence); });
    }();
    require(registered, "Register VSM fixture passes");
}

void requireValidPreview(const Json& capture)
{
    require(!capture.at("captureFailed").get<bool>(), "Preview validation message capture failed");
    for (const auto& message : capture.at("messages")) {
        const auto id = message.at("id").get<std::string>();
        // Match the legacy RHI test runner's VUID failures and also fail
        // synchronization hazards, while preserving all diagnostics in JSON.
        require(id.find("VUID-") == std::string::npos && id.find("SYNC-HAZARD") == std::string::npos,
            "Preview validation: " + id + ": " + message.at("text").get<std::string>());
    }
}

void renderAndRequire(RenderGraphPreviewRenderer& preview, RenderGraph& graph,
    std::string_view output = {})
{
    const auto result = preview.render(graph, kWidth, kHeight,
        output.empty() ? graph.firstOutputName() : output);
    require(result, "VSM graph render: " + preview.lastLog());
    require(preview.lastLog().find("Initial material compilation failed") == std::string::npos,
        "VSM fixture cannot accept the error-material fallback:\n" + preview.lastLog());
}

std::filesystem::path writeFixture(const std::filesystem::path& directory, bool caster)
{
    std::filesystem::create_directories(directory);
    const float attributes[]{
        -1,0,-1, 1,0,-1, 1,0,1, -1,0,1,
        0,1,0, 0,1,0, 0,1,0, 0,1,0,
        0,0, 1,0, 1,1, 0,1};
    const uint16_t indices[]{0,2,1,0,3,2};
    {
        std::ofstream binary(directory / "Scene.bin", std::ios::binary);
        binary.write(reinterpret_cast<const char*>(attributes), sizeof(attributes));
        binary.write(reinterpret_cast<const char*>(indices), sizeof(indices));
        require(bool(binary), "Write VSM fixture geometry");
    }
    Json nodes = Json::array({{{"name", "Receiver"}, {"mesh", 0}, {"scale", {20,1,20}}}});
    Json nodeIndices = Json::array({0});
    if (caster) {
        nodes.push_back({{"name", "OffscreenCaster"}, {"mesh", 0}, {"translation", {-8,8,0}}, {"scale", {1.5,1,1.5}}});
        nodeIndices.push_back(1);
    }
    Json gltf;
    gltf["asset"] = {{"version", "2.0"}};
    gltf["scene"] = 0;
    gltf["scenes"] = Json::array({Json{{"nodes", nodeIndices}}});
    gltf["nodes"] = std::move(nodes);
    gltf["buffers"] = Json::array({Json{{"uri", "Scene.bin"}, {"byteLength", sizeof(attributes) + sizeof(indices)}}});
    gltf["bufferViews"] = Json::array({
        Json{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", 48}},
        Json{{"buffer", 0}, {"byteOffset", 48}, {"byteLength", 48}},
        Json{{"buffer", 0}, {"byteOffset", 96}, {"byteLength", 32}},
        Json{{"buffer", 0}, {"byteOffset", 128}, {"byteLength", 12}}});
    gltf["accessors"] = Json::array({
        Json{{"bufferView", 0}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}, {"min", {-1,0,-1}}, {"max", {1,0,1}}},
        Json{{"bufferView", 1}, {"componentType", 5126}, {"count", 4}, {"type", "VEC3"}},
        Json{{"bufferView", 2}, {"componentType", 5126}, {"count", 4}, {"type", "VEC2"}},
        Json{{"bufferView", 3}, {"componentType", 5123}, {"count", 6}, {"type", "SCALAR"}}});
    Json primitive;
    primitive["attributes"] = {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}};
    primitive["indices"] = 3;
    primitive["material"] = 0;
    Json mesh;
    mesh["primitives"] = Json::array({std::move(primitive)});
    gltf["meshes"] = Json::array({std::move(mesh)});
    Json material;
    material["name"] = "OpaqueDoubleSided";
    material["doubleSided"] = true;
    material["pbrMetallicRoughness"] = {{"baseColorFactor", {.7,.7,.7,1}}, {"metallicFactor", 0}, {"roughnessFactor", .8}};
    gltf["materials"] = Json::array({std::move(material)});
    const auto path = directory / "Scene.gltf";
    std::ofstream output(path);
    output << gltf.dump(2) << '\n';
    require(bool(output), "Write VSM fixture glTF");
    return path;
}

std::filesystem::path writeMaskFixture(const std::filesystem::path& directory)
{
    // Keep the opaque fixture's shared mesh unchanged. Only this separate
    // source assigns the offscreen caster its own fully rejected material.
    const auto path = writeFixture(directory, true);
    Json gltf;
    {
        std::ifstream input(path);
        input >> gltf;
    }
    Json casterMesh = gltf["meshes"][0];
    casterMesh["primitives"][0]["material"] = 1;
    gltf["meshes"].push_back(std::move(casterMesh));
    gltf["nodes"][1]["mesh"] = 1;
    Json casterMaterial = gltf["materials"][0];
    casterMaterial["name"] = "RejectedMaskCaster";
    casterMaterial["alphaMode"] = "MASK";
    casterMaterial["alphaCutoff"] = .5;
    casterMaterial["pbrMetallicRoughness"]["baseColorFactor"][3] = 0;
    gltf["materials"].push_back(std::move(casterMaterial));
    std::ofstream output(path);
    output << gltf.dump(2) << '\n';
    require(bool(output), "Write independent VSM MASK fixture");
    return path;
}

struct Case {
    bool orthographic = false;
    bool standardDepth = false;
    float cameraShift = 0;
    uint32_t pool = 256;
    std::string name;
    uint32_t maxWorkItems = 65535;
};

RenderGraph makeGraph(const std::filesystem::path& source, const std::filesystem::path& cache, const Case& test)
{
    RenderGraph graph;
    const Json camera{{"eye", {test.cameraShift, 4, 6}}, {"center", {test.cameraShift, 0, 0}}, {"up", {0,1,0}},
        {"fovDegrees", 50}, {"znear", .1}, {"zfar", 100}, {"orthoHeight", 7},
        {"projection", test.orthographic ? "orthographic" : "perspective"}};
    graph.setViewProperties({{"camera", camera}, {"temporalJitter", false},
        {"renderResolution", {{"width", kWidth}, {"height", kHeight}, {"adaptive", false}}}});
    graph.addNode("VisibilityBufferPass", "Raster", {{"path", source.generic_string()}, {"streamAssetPath", cache.generic_string()},
        {"autoBuildStreamAsset", false}, {"maxResidentPages", 32}, {"maxLockedFallbackPages", 32},
        {"maxActiveGroups", 128}, {"maxGpuPageRequests", 128}, {"maxTraversalWorkers", 32}, {"maxTraversalWorkItems", 256},
        {"autoLod", false}, {"lodLevel", 0}, {"instanceHzbCull", false}, {"meshletHzbCull", false},
        {"meshletNormalConeCull", false}, {"hybridRaster", false}, {"enableClas", false}, {"enableClusterRtx", false}, {"camera", camera}});
    graph.addNode("VSMDepthFixturePass", "Receiver", {{"standardDepth", test.standardDepth}});
    graph.addEdge("Raster.depth", "Receiver.depth");
    graph.addEdge("Raster.rasterInfo", "Receiver.rasterInfo");
    // These page-boundary and cache-eviction fixtures require the finest cut.
    // Receiver-matched resolution is covered by virtual_shadow_map_filter_demand.
    graph.addNode("VirtualShadowMapPass", "Shadows", {{"pageSize", kPageSize}, {"virtualPagesPerAxis", kPagesPerAxis},
        {"clipmapCount", kClipmapCount}, {"firstClipmapExtent", kFirstExtent}, {"physicalPageCount", test.pool},
        {"maxWorkItems", test.maxWorkItems}, {"shadowBias", .002}, {"shadowDebug", true}, {"receiverFootprint", false}});
    graph.addEdge("Receiver.depth", "Shadows.depth");
    graph.addEdge("Receiver.rasterInfo", "Shadows.rasterInfo");
    graph.addNode("VSMEvidencePass", "Evidence");
    graph.addEdge("Raster.depth", "Evidence.rasterDepth");
    graph.addEdge("Receiver.depth", "Evidence.receiverDepth");
    graph.addEdge("Receiver.rasterInfo", "Evidence.rasterInfo");
    graph.addEdge("Shadows.shadow", "Evidence.shadow");
    graph.addEdge("Shadows.debug", "Evidence.debug");
    graph.addEdge("Shadows.statistics", "Evidence.statistics");
    graph.addEdge("Shadows.parameters", "Evidence.parameters");
    graph.markOutput("Evidence.color");
    return graph;
}

struct Snapshot {
    std::vector<uint8_t> shadow;
    std::vector<uint32_t> debug;
    std::vector<float> rasterDepth, receiverDepth;
    std::array<uint32_t, 32> statistics{};
    std::array<uint32_t, 8> resolution{};
    VisibilityBufferFrameInfo camera;
    ScreenSpaceShadowParameters parameters;
};

Snapshot snapshot(const EvidenceState& evidence, const std::string& name = {}, bool captureResolution = false)
{
    auto* readback = name.empty() ? evidence.readback : evidence.namedReadbacks.at(name);
    require(readback != nullptr, "VSM evidence pass did not execute");
    require(evidence.camera.width == kWidth && evidence.camera.height == kHeight &&
        evidence.camera.viewport[1] == float(kWidth) && evidence.camera.viewport[2] == float(kHeight),
        "VSM fixture raster extent differs from the requested receiver extent");
    Snapshot result;
    result.shadow.resize(kPixels); result.debug.resize(kPixels);
    result.rasterDepth.resize(kPixels); result.receiverDepth.resize(kPixels);
    readback->invalidate();
    const auto* mapped = static_cast<const std::byte*>(readback->map());
    require(mapped != nullptr, "Map VSM scene evidence");
    std::memcpy(result.shadow.data(), mapped + kReadback.shadow, kPixels);
    std::memcpy(result.debug.data(), mapped + kReadback.debug, kPixels * 4);
    std::memcpy(result.rasterDepth.data(), mapped + kReadback.rasterDepth, kPixels * 4);
    std::memcpy(result.receiverDepth.data(), mapped + kReadback.receiverDepth, kPixels * 4);
    std::memcpy(result.statistics.data(), mapped + kReadback.statistics, sizeof(result.statistics));
    std::memcpy(&result.parameters, mapped + kReadback.parameters, sizeof(result.parameters));
    if (captureResolution) { std::memcpy(result.resolution.data(), mapped + kReadback.size, sizeof(result.resolution)); }
    readback->unmap();
    require(result.parameters.view.current.viewport[1] == float(kWidth) &&
        result.parameters.view.current.viewport[2] == float(kHeight),
        "VSM shadow view extent differs from its raster metadata");
    result.camera = evidence.camera;
    return result;
}

struct FloorHit {
    Point position;
    double expectedDepth = 0;
    bool visible = false;
};

// Independent camera-ray / authored plane intersection. The reference does not
// use VSM projection data, page tables, physical tiles, or allocation logic.
FloorHit floorHit(const VisibilityBufferFrameInfo& camera, uint32_t x, uint32_t y)
{
    const Point eye = point(camera.eye);
    const Point forward = normalized(add(point(camera.center), scale(eye, -1)));
    const Point right = normalized(cross(forward, point(camera.upProjection)));
    const Point up = cross(right, forward);
    const double nx = 2 * (double(x) + .5 + camera.jitter[0]) / kWidth - 1;
    const double ny = 1 - 2 * (double(y) + .5 + camera.jitter[1]) / kHeight;
    Point origin = eye, direction = forward;
    const bool orthographic = camera.upProjection[3] > .5f;
    const double halfHeight = orthographic ? camera.clipOrtho[2] * .5 : std::tan(camera.viewport[3] * .5);
    const Point lateral = add(scale(right, nx * camera.viewport[0] * halfHeight), scale(up, ny * halfHeight));
    if (orthographic) { origin = add(origin, lateral); }
    else { direction = add(direction, lateral); }
    const double distance = -origin[1] / direction[1];
    FloorHit result;
    result.position = add(origin, scale(direction, distance));
    const double viewZ = dot(add(result.position, scale(eye, -1)), forward);
    const double nearPlane = camera.clipOrtho[0], farPlane = camera.clipOrtho[1];
    result.visible = distance > 0 && std::abs(result.position[0]) < 20 && std::abs(result.position[2]) < 20 &&
        viewZ >= nearPlane && viewZ <= farPlane;
    result.expectedDepth = orthographic ? (farPlane - viewZ) / (farPlane - nearPlane) :
        nearPlane * (farPlane - viewZ) / (viewZ * (farPlane - nearPlane));
    return result;
}

void requireCasterOffscreen(const VisibilityBufferFrameInfo& camera)
{
    const Point eye = point(camera.eye);
    const Point forward = normalized(add(point(camera.center), scale(eye, -1)));
    const Point right = normalized(cross(forward, point(camera.upProjection)));
    for (double x : {-9.5, -6.5}) {
        for (double z : {-1.5, 1.5}) {
            const Point delta = add(Point{x,8,z}, scale(eye, -1));
            const double halfWidth = camera.viewport[0] * (camera.upProjection[3] > .5f ? camera.clipOrtho[2] * .5 :
                dot(delta, forward) * std::tan(camera.viewport[3] * .5));
            require(dot(delta, right) < -halfWidth, "Caster fixture entered the camera frustum");
        }
    }
}

uint32_t rgba(uint8_t r, uint8_t g, uint8_t b)
{
    return uint32_t(r) | uint32_t(g) << 8 | uint32_t(b) << 16 | 0xff000000u;
}

void saveImage(const std::filesystem::path& path, const std::vector<uint32_t>& pixels)
{
    std::string log;
    require(saveRgba8Png(path, reinterpret_cast<const uint8_t*>(pixels.data()), kWidth, kHeight, log), log);
}

Json verifyAndSave(const std::filesystem::path& directory, const std::string& name,
    const Snapshot& image, const Case& test, bool hasCaster)
{
    requireCasterOffscreen(image.camera);
    size_t checked = 0, mismatched = 0, shadowed = 0, lit = 0, edgeExcluded = 0, depthMismatch = 0;
    size_t finePixels = 0, coarsePixels = 0, pageBoundaryPixels = 0, clipmapBoundaryPixels = 0;
    std::set<uint8_t> levels;
    std::vector<uint32_t> reference(kPixels), error(kPixels), shadow(kPixels), depth(kPixels);
    for (uint32_t y = 0; y < kHeight; ++y) {
        for (uint32_t x = 0; x < kWidth; ++x) {
            const size_t index = size_t(y) * kWidth + x;
            const auto hit = floorHit(image.camera, x, y);
            const uint8_t actual = image.shadow[index];
            shadow[index] = rgba(actual, actual, actual);
            const uint8_t depthShade = uint8_t(std::clamp(image.rasterDepth[index] * 2500.0f, 0.0f, 255.0f));
            depth[index] = rgba(depthShade, depthShade, depthShade);
            const uint8_t red = uint8_t(image.debug[index]), green = uint8_t(image.debug[index] >> 8), blue = uint8_t(image.debug[index] >> 16);
            const bool coarse = blue > 200 && red < 30 && green < 30;
            const bool fine = green > 100 && green < 160 && blue < 30;
            if (coarse) { ++coarsePixels; }
            if (fine) { ++finePixels; levels.insert(red); }
            // Shadow from the horizontal quad at y=8 along travel direction
            // normalize(1,-1,0): its footprint on y=0 is exactly [-1.5,1.5]^2.
            const bool blocked = hasCaster && std::abs(hit.position[0]) < 1.5 && std::abs(hit.position[2]) < 1.5;
            reference[index] = blocked ? rgba(0,0,0) : rgba(255,255,255);
            error[index] = rgba(0,0,0);
            if (!hit.visible) { continue; }
            const float conversion = test.standardDepth ? 1.0f - image.rasterDepth[index] : image.rasterDepth[index];
            depthMismatch += std::abs(image.rasterDepth[index] - hit.expectedDepth) > 2e-5 ||
                image.receiverDepth[index] != conversion;
            // Exclude geometric shadow edges by a conservative world-space
            // texel margin. Coarse projection covers the complete 40 m fixture.
            const double margin = coarse ? .9 : .08;
            const bool nearEdge = hasCaster &&
                ((std::abs(std::abs(hit.position[0]) - 1.5) < margin && std::abs(hit.position[2]) < 1.5 + margin) ||
                 (std::abs(std::abs(hit.position[2]) - 1.5) < margin && std::abs(hit.position[0]) < 1.5 + margin));
            if (nearEdge) { ++edgeExcluded; error[index] = rgba(80,80,80); continue; }
            ++checked;
            if (blocked) { ++shadowed; } else { ++lit; }
            const bool mismatch = actual != (blocked ? 0 : 255);
            if (mismatch) { ++mismatched; error[index] = rgba(255,0,0); }
            // In this light basis x=-world.z, and the clipmap center snaps to
            // whole pages. Decode the actual selected level from its debug
            // palette, then test its page grid without relaxing the oracle.
            if (fine) {
                const int level = int(std::lround(double(red) * kClipmapCount / 255.0)) - 1;
                const double pageWidth = std::ldexp(2.0 * kFirstExtent / kPagesPerAxis, level);
                const double pageCoordinate = hit.position[2] / pageWidth;
                if (std::abs(pageCoordinate - std::round(pageCoordinate)) < .05) { ++pageBoundaryPixels; }
            }
            if (x > 0 && image.debug[index] != image.debug[index - 1] && fine) { ++clipmapBoundaryPixels; }
            if (y > 0 && image.debug[index] != image.debug[index - kWidth] && fine) { ++clipmapBoundaryPixels; }
        }
    }
    saveImage(directory / (name + "-Shadow.png"), shadow);
    saveImage(directory / (name + "-Reference.png"), reference);
    saveImage(directory / (name + "-Difference.png"), error);
    saveImage(directory / (name + "-Levels.png"), image.debug);
    saveImage(directory / (name + "-RasterDepth.png"), depth);
    const Json report{{"name", name}, {"statistics", image.statistics}, {"standardReceiverDepth", test.standardDepth},
        {"projection", test.orthographic ? "orthographic" : "perspective"}, {"cameraShift", test.cameraShift},
        {"physicalPageCapacity", test.pool}, {"hasCaster", hasCaster}, {"checked", checked}, {"mismatched", mismatched},
        {"maxWorkItems", test.maxWorkItems},
        {"lit", lit}, {"shadowed", shadowed}, {"edgeExcluded", edgeExcluded}, {"depthMismatch", depthMismatch},
        {"finePixels", finePixels}, {"coarsePixels", coarsePixels}, {"fineLevelCodes", levels},
        {"pageBoundaryPixels", pageBoundaryPixels}, {"clipmapBoundaryPixels", clipmapBoundaryPixels}};
    std::ofstream(directory / (name + ".json")) << report.dump(2) << '\n';
    require(depthMismatch == 0, name + ": actual raster/depth conversion disagrees with authored receiver plane");
    require(checked > 10000 && lit > 10000 && (!hasCaster || shadowed > 60), name + ": reference coverage too small");
    require(mismatched == 0, name + ": hard shadow differs from independent light-ray reference at " + std::to_string(mismatched) + " stable pixels");
    require(image.camera.clipOrtho[3] == (test.standardDepth ? 0 : 1) &&
        image.parameters.view.current.clipOrtho[3] == image.camera.clipOrtho[3], name + ": receiver depth mode metadata lost");
    require(image.statistics[9] == 0 && image.statistics[14] == 0,
        name + ": outside-all receiver or unexpectedly disabled VSM");
    if (test.maxWorkItems == 1) {
        require(image.statistics[3] > 1 && image.statistics[4] == 1 && image.statistics[5] > 0,
            name + ": bounded work overflow was not exercised");
    } else {
        require(image.statistics[5] == 0, name + ": unexpected work overflow");
    }
    require(image.statistics[0] > 1 && image.statistics[6] > 10000 && image.statistics[11] == kClipmapCount &&
        image.statistics[12] == test.pool, name + ": demand/receiver/clipmap/pool statistics invalid");
    if (test.pool == 1 || test.maxWorkItems == 1) {
        require(image.statistics[7] > 10000 && coarsePixels > 10000,
            name + ": overflow did not use the guaranteed coarse page");
        if (test.pool == 1) {
            require(image.statistics[1] == 0 && image.statistics[2] > 0,
                name + ": tiny pool allocation did not report overflow");
        }
    } else {
        require(pageBoundaryPixels > 100, name + ": virtual page boundary coverage not exercised");
        require(image.statistics[1] > 0 && finePixels > 10000 && levels.size() >= 2 && clipmapBoundaryPixels > 20,
            name + ": fine pages and clipmap boundary coverage not exercised");
    }
    return report;
}

Json verifyDeferred(const std::filesystem::path& directory, RenderGraphPreviewRenderer& preview,
    const std::filesystem::path& source, const std::filesystem::path& cache)
{
    activeEvidence = std::make_shared<EvidenceState>();
    auto graph = makeGraph(source, cache, Case{});
    graph.addNode("VisibilityBufferDeferredPass", "Deferred", {{"lightingMode", "realtime"}, {"debugView", "final"},
        {"materialBinning", false}, {"shadow.enabled", false}, {"accumulate", false}});
    graph.addEdge("Raster.visibility", "Deferred.visibility");
    graph.addEdge("Raster.depth", "Deferred.depth");
    graph.addEdge("Raster.rasterInfo", "Deferred.rasterInfo");
    graph.addEdge("Shadows.shadow", "Deferred.shadow");
    graph.addEdge("Shadows.parameters", "Deferred.shadowParameters");
    graph.addNode("FinalBlitPass", "Output");
    graph.addEdge("Deferred.color", "Output.source");
    graph.markOutput("Output.color");
    for (uint32_t frame = 0; frame < 8; ++frame) {
        renderAndRequire(preview, graph, "Output.color");
    }
    const auto shadowOn = preview.pixels();
    const auto evidenceOn = snapshot(*activeEvidence);
    saveImage(directory / "Deferred-ShadowOn.png", shadowOn);
    require(evidenceOn.parameters.control[0] == 1 && evidenceOn.parameters.control[1] == 1 &&
        evidenceOn.parameters.control[2] == kCelestialLightSourceTag, "Deferred VSM did not publish the enabled Sun identity");
    require(graph.setNodeRuntimeProperty(graph.findNode("Shadows")->id, "enabled", false), "Disable VSM for deferred control");
    for (uint32_t frame = 0; frame < 2; ++frame) {
        renderAndRequire(preview, graph, "Output.color");
    }
    const auto shadowOff = preview.pixels();
    const auto evidenceOff = snapshot(*activeEvidence);
    saveImage(directory / "Deferred-ShadowOff.png", shadowOff);
    require(evidenceOff.parameters.control[0] == 0, "Deferred VSM control did not disable the Sun shadow");
    require(evidenceOn.rasterDepth == evidenceOff.rasterDepth, "Deferred shadow toggle changed receiver geometry");
    size_t shadowRegion = 0, shadowDarker = 0, litRegion = 0, litChanged = 0;
    std::vector<uint32_t> difference(kPixels);
    for (uint32_t y = 0; y < kHeight; ++y) {
        for (uint32_t x = 0; x < kWidth; ++x) {
            const size_t index = size_t(y) * kWidth + x;
            const auto hit = floorHit(evidenceOn.camera, x, y);
            int on = 0, off = 0, maxDifference = 0;
            for (uint32_t channel = 0; channel < 3; ++channel) {
                const int a = int((shadowOn[index] >> (channel * 8)) & 255u);
                const int b = int((shadowOff[index] >> (channel * 8)) & 255u);
                on += a; off += b; maxDifference = std::max(maxDifference, std::abs(a - b));
            }
            difference[index] = rgba(uint8_t(maxDifference), uint8_t(maxDifference), uint8_t(maxDifference));
            if (!hit.visible) { continue; }
            if (std::abs(hit.position[0]) < 1.3 && std::abs(hit.position[2]) < 1.3) {
                ++shadowRegion;
                shadowDarker += off > on + 30;
            } else if (std::abs(hit.position[0]) > 1.8 || std::abs(hit.position[2]) > 1.8) {
                ++litRegion;
                litChanged += maxDifference > 2;
            }
        }
    }
    saveImage(directory / "Deferred-Difference.png", difference);
    const Json report{{"shadowRegionPixels", shadowRegion}, {"shadowDarkerPixels", shadowDarker},
        {"litRegionPixels", litRegion}, {"litChangedPixels", litChanged}, {"deviceRayQueryEnabled", false}};
    std::ofstream(directory / "Deferred.json") << report.dump(2) << '\n';
    require(shadowRegion > 100 && shadowDarker == shadowRegion, "VSM shadow did not darken the deferred Sun direct-light region");
    require(litRegion > 10000 && litChanged == 0, "VSM toggle changed deferred lighting outside the shadow region");
    return report;
}

struct ScopedVSMPreviewDevice {
    std::unique_ptr<Device> owned;
    Device* pointer = nullptr;
    Device* get() const { return pointer; }
    Device& operator*() const { return *pointer; }
};

Result<ScopedVSMPreviewDevice> acquireVsmPreviewDevice(
    const RHITestContext& context, bench::ValidationRecorder& validation)
{
    auto shared = acquireSharedPreviewDevice(
        context.enableValidation, false, false, context.enableValidation, validation.sink());
    if (!shared) {
        return std::unexpected(shared.error());
    }
    if (*shared != nullptr) {
        return ScopedVSMPreviewDevice{.owned = nullptr, .pointer = *shared};
    }
    auto created = createDevice(RenderGraphPreviewRenderer::defaultDeviceDesc(
        context.enableValidation, false, false, context.enableValidation, validation.sink()));
    if (!created) {
        return std::unexpected(created.error());
    }
    Device* pointer = created->get();
    return ScopedVSMPreviewDevice{.owned = std::move(*created), .pointer = pointer};
}

Json verifyMaskScene(RHITestContext& context, const std::filesystem::path& directory,
    const std::filesystem::path& source, const std::filesystem::path& cache,
    bool metadataOnly, bench::ValidationRecorder& validation, Device* sharedDevice = nullptr)
{
    scene::SceneDocument scene;
    require(metadataOnly ? scene.loadStreamMetadata(source) : scene.load(source), scene.lastLoadResult().error);
    require(scene.hasStreamGeometry() == metadataOnly && scene.materials().size() == 2 &&
        scene.materials()[0].alphaMode == "OPAQUE" && scene.materials()[1].alphaMode == "MASK" &&
        scene.materials()[1].baseColorFactor.w == 0 && scene.renderNodes()[1].materialIndex == 1,
        "MASK fixture did not preserve its opaque receiver and separate rejected caster");
    RenderGraphPreviewRenderer preview;
    preview.bindRuntimeScene(&scene);
    validation.phase("MASK Preview initialize");
    if (sharedDevice != nullptr) {
        require(preview.initializeWithDevice(*sharedDevice), "MASK preview initialize");
    } else {
        require(initializeSharedPreview(preview, context.enableValidation, false, false, context.enableValidation, validation.sink()),
            "MASK preview initialize");
    }
    preview.setEnvironment({.enabled = false});
    auto lighting = scene.lighting();
    lighting.autoExposure.enabled = false; lighting.exposureEV100 = 0;
    require(preview.setLighting(lighting), "Set MASK fixture lighting");
    environment::WorldEnvironment world;
    world.sun.enabled = true; world.sun.illuminance = 3; world.sun.angularRadius = 0;
    world.sun.direction = float3(1, -1, 0); world.moon.enabled = false;
    require(preview.setWorldEnvironment(world), "Set MASK fixture Sun");
    Json report = Json::array();
    for (uint32_t pool : {256u, 1u}) {
        const Case test{false, false, 0, pool, pool == 1 ? "MaskRejectedCoarse" : "MaskRejectedFine"};
        const std::string name = std::string(metadataOnly ? "Stream-" : "Resident-") + test.name;
        validation.phase(name);
        activeEvidence = std::make_shared<EvidenceState>();
        auto graph = makeGraph(source, cache, test);
        for (uint32_t frame = 0; frame < 8; ++frame) { renderAndRequire(preview, graph); }
        auto& device = *preview.subsystemHost()->device();
        require(!device.capabilities().rayQuery && !device.capabilities().rayTracingAccelerationStructure,
            "MASK fixture accidentally enabled ray tracing");
        require(!context.enableValidation || bench::activeValidation(device) == bench::Validation::Synchronization,
            "MASK preview synchronization validation did not activate");
        const auto image = snapshot(*activeEvidence);
        report.push_back(verifyAndSave(directory, name, image, test, false));
        require(metadataOnly ? image.statistics[10] >= 128 : image.statistics[10] == 4,
            name + ": MASK did not exercise its intended caster source");
        require(std::all_of(image.shadow.begin(), image.shadow.end(), [](uint8_t visibility) { return visibility == 255; }),
            name + ": a rejected MASK caster or an empty depth sample produced a shadow");
        const auto captured = validation.snapshot();
        std::ofstream(directory / "PreviewValidation.json") << captured.dump(2) << '\n';
        requireValidPreview(captured);
    }
    return report;
}

class VirtualShadowMapSceneTest final : public RHITest {
public:
    VirtualShadowMapSceneTest() { type = RHITestType::Rendering; name = "virtual_shadow_map_scene"; }

    RHITestResult run(RHITestContext& context) override
    {
        bench::ValidationRecorder validation;
        const auto directory = std::filesystem::absolute(context.outputDirectory) / "VirtualShadowMapScene";
        try {
            registerFixturePasses();
            std::filesystem::create_directories(directory);
            std::array<std::filesystem::path, 2> sources, caches;
            std::string log;
            for (uint32_t caster = 0; caster < 2; ++caster) {
                const auto fixtureDirectory = directory / (caster ? "Caster" : "ReceiverOnly");
                sources[caster] = writeFixture(fixtureDirectory, caster != 0);
                caches[caster] = fixtureDirectory / "Scene.meshstream.bin";
                require(scene::buildMeshletStreamAssetOffline({.sourcePath = sources[caster], .outputPath = caches[caster],
                    .compressionMode = scene::MeshletStreamPayloadCompression::Reference}, log), log);
            }
            const auto maskSource = writeMaskFixture(directory / "MaskCaster");
            const auto maskCache = maskSource.parent_path() / "Scene.meshstream.bin";
            require(scene::buildMeshletStreamAssetOffline({.sourcePath = maskSource, .outputPath = maskCache,
                .compressionMode = scene::MeshletStreamPayloadCompression::Reference}, log), log);
            std::vector<Case> cases;
            for (bool orthographic : {false, true}) {
                for (bool standard : {false, true}) {
                    const std::string name = std::string(orthographic ? "Ortho" : "Perspective") + (standard ? "Standard" : "Reversed");
                    cases.push_back({orthographic, standard, 0, 256, name});
                    cases.push_back({orthographic, standard, .51f, 256, name + "Shifted"});
                    cases.push_back({orthographic, standard, 0, 1, name + "PoolOverflow"});
                    cases.push_back({orthographic, standard, 0, 256, name + "WorkOverflow", 1});
                }
            }
            cases.push_back({true, false, 19, 1, "OrthoSceneEdge"});
            Json report{{"scope", "P1 actual glTF visibility depth to VSM hard shadows; no RT device features and no temporal VSM cache"},
                {"width", kWidth}, {"height", kHeight}, {"cases", Json::array()}, {"validationEnabled", context.enableValidation},
                {"standardDepthSource", "GPU fullscreen D32 conversion 1-depth from actual VisibilityBuffer depth, with matching camera metadata"},
                {"rasterGeometry", "Both camera-raster paths use cooked StreamAsset geometry; resident/metadata-only distinguish VSM caster acquisition"}};
            validation.phase("Preview initialize");
            auto createdSharedDevice = acquireVsmPreviewDevice(context, validation);
            if (hasError(createdSharedDevice, Error::Unsupported)) {
                return RHITestResult::skip("VSM scene requires Vulkan mesh shaders and native bindless descriptors");
            }
            require(createdSharedDevice, "VSM shared preview device initialize");
            auto sharedDevice = std::move(*createdSharedDevice);
            std::map<std::string, Snapshot> decoded;
            for (bool metadataOnly : {false, true}) {
                std::map<std::string, Snapshot> receiverOnly;
                for (uint32_t caster = 0; caster < 2; ++caster) {
                    scene::SceneDocument scene;
                    require(metadataOnly ? scene.loadStreamMetadata(sources[caster]) : scene.load(sources[caster]), scene.lastLoadResult().error);
                    require(scene.hasStreamGeometry() == metadataOnly, "Fixture scene did not select the intended caster source");
                    RenderGraphPreviewRenderer preview;
                    preview.bindRuntimeScene(&scene);
                    validation.phase("Preview initialize");
                    require(preview.initializeWithDevice(*sharedDevice), "VSM preview initialize: " + preview.lastLog());
                    preview.setEnvironment({.enabled = false});
                    auto lighting = scene.lighting();
                    lighting.autoExposure.enabled = false; lighting.exposureEV100 = 0;
                    require(preview.setLighting(lighting), "Set fixture lighting");
                    environment::WorldEnvironment world;
                    world.sun.enabled = true; world.sun.illuminance = 3; world.sun.angularRadius = 0;
                    world.sun.direction = float3(1, -1, 0);
                    world.moon.enabled = false;
                    require(preview.setWorldEnvironment(world), "Set fixture Sun");
                    std::map<std::string, std::vector<uint8_t>> coarsePool;
                    for (const auto& test : cases) {
                        // Receiver-only is a focused offscreen-caster control;
                        // full parameter coverage belongs to the caster scene.
                        const bool sceneEdge = test.name == "OrthoSceneEdge";
                        if (caster && sceneEdge) { continue; }
                        if (!caster && !sceneEdge &&
                            (test.standardDepth || test.cameraShift != 0 || test.pool == 1 || test.maxWorkItems == 1)) { continue; }
                        activeEvidence = std::make_shared<EvidenceState>();
                        auto graph = makeGraph(sources[caster], caches[caster], test);
                        validation.phase(test.name);
                        for (uint32_t frame = 0; frame < 8; ++frame) {
                            renderAndRequire(preview, graph);
                        }
                        // The subsystem host receives its Device during graph
                        // compilation, not PreviewRenderer::initialize().
                        auto& device = *preview.subsystemHost()->device();
                        const auto& capabilities = device.capabilities();
                        require(!capabilities.rayQuery && !capabilities.rayTracingAccelerationStructure,
                            "VSM scene fixture accidentally enabled ray tracing");
                        const auto activeValidation = bench::activeValidation(device);
                        require(!context.enableValidation || activeValidation == bench::Validation::Synchronization,
                            "Preview synchronization validation was requested but did not activate");
                        report["activePreviewValidation"] = bench::name(activeValidation);
                        const auto captured = validation.snapshot();
                        std::ofstream(directory / "PreviewValidation.json") << captured.dump(2) << '\n';
                        requireValidPreview(captured);
                        auto image = snapshot(*activeEvidence);
                        const std::string name = std::string(metadataOnly ? "Stream-" : "Resident-") +
                            (caster ? "Caster-" : "ReceiverOnly-") + test.name;
                        report["cases"].push_back(verifyAndSave(directory, name, image, test, caster != 0));
                        require(metadataOnly ? image.statistics[10] >= 128 : image.statistics[10] == (caster ? 4 : 2),
                            name + ": triangle capacity proves the wrong caster source was exercised");
                        if (test.pool == 1) { coarsePool[test.name] = image.shadow; }
                        if (test.maxWorkItems == 1) {
                            const auto baselineName = test.name.substr(0, test.name.size() - std::string_view("WorkOverflow").size()) + "PoolOverflow";
                            require(image.shadow == coarsePool.at(baselineName),
                                name + ": work overflow differs from the independently complete coarse-page result");
                        }
                        std::ofstream(directory / "VirtualShadowMapScene.json") << report.dump(2) << '\n';
                        if (!caster) { receiverOnly[test.name] = image; continue; }
                        if (const auto control = receiverOnly.find(test.name); control != receiverOnly.end()) {
                            require(image.rasterDepth == control->second.rasterDepth,
                                name + ": offscreen caster changed main-view geometry depth");
                            size_t changed = 0;
                            for (size_t index = 0; index < kPixels; ++index) { changed += image.shadow[index] != control->second.shadow[index]; }
                            require(changed > 100, name + ": offscreen caster did not affect shadows");
                            report["offscreenCasterChangedPixels"][name] = changed;
                        }
                        if (!metadataOnly) { decoded[test.name] = image; }
                        else {
                            require(image.rasterDepth == decoded.at(test.name).rasterDepth, name + ": decoded/stream receiver geometry differs");
                            size_t differences = 0;
                            for (size_t index = 0; index < kPixels; ++index) { differences += image.shadow[index] != decoded.at(test.name).shadow[index]; }
                            report["residentStreamDifferentPixels"][test.name] = differences;
                            require(differences == 0, name + ": resident and StreamAsset caster paths disagree");
                        }
                        if (!test.standardDepth && test.pool == 256 && test.maxWorkItems != 1 && test.cameraShift == 0) {
                            renderAndRequire(preview, graph);
                            const auto repeated = snapshot(*activeEvidence);
                            require(repeated.shadow == image.shadow && repeated.debug == image.debug &&
                                std::equal(image.statistics.begin(), image.statistics.begin() + 16, repeated.statistics.begin()),
                                name + ": uncached fixed scene is not deterministic across frames");
                        }
                    }
                    if (!metadataOnly && caster) {
                        report["deferred"] = verifyDeferred(directory, preview, sources[caster], caches[caster]);
                    }
                }
            }
            report["mask"] = Json::array();
            for (bool metadataOnly : {false, true}) {
                for (auto& item : verifyMaskScene(context, directory, maskSource, maskCache, metadataOnly, validation, sharedDevice.get())) {
                    report["mask"].push_back(std::move(item));
                }
            }
            activeEvidence.reset();
            report["previewValidation"] = validation.snapshot();
            std::ofstream(directory / "PreviewValidation.json") << report["previewValidation"].dump(2) << '\n';
            requireValidPreview(report["previewValidation"]);
            report["passed"] = true;
            std::ofstream(directory / "VirtualShadowMapScene.json") << report.dump(2) << '\n';
            return RHITestResult::pass("Real glTF raster depth, offscreen caster, resident/StreamAsset, perspective/orthographic, standard/reversed receivers, page/clipmap boundaries and coarse-page pool overflow; PNG/JSON exported");
        } catch (const std::exception& error) {
            activeEvidence.reset();
            std::ofstream(directory / "PreviewValidation.json") << validation.snapshot().dump(2) << '\n';
            return RHITestResult::fail(error.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapSceneTest);

std::filesystem::path writeCacheFixture(const std::filesystem::path& directory)
{
    const auto path = writeMaskFixture(directory);
    Json gltf;
    { std::ifstream input(path); input >> gltf; }
    gltf["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"][3] = 1;
    std::ofstream output(path);
    output << gltf.dump(2) << '\n';
    require(bool(output), "Write VSM cache fixture");
    return path;
}

void addCacheEvidence(RenderGraph& graph, const std::string& shadow, const std::string& evidence)
{
    graph.addNode("VSMEvidencePass", evidence, {{"evidenceName", shadow}});
    graph.addEdge("Raster.depth", evidence + ".rasterDepth");
    graph.addEdge("Receiver.depth", evidence + ".receiverDepth");
    graph.addEdge("Receiver.rasterInfo", evidence + ".rasterInfo");
    graph.addEdge(shadow + ".shadow", evidence + ".shadow");
    graph.addEdge(shadow + ".debug", evidence + ".debug");
    graph.addEdge(shadow + ".statistics", evidence + ".statistics");
    graph.addEdge(shadow + ".parameters", evidence + ".parameters");
    graph.markOutput(evidence + ".color");
}

RenderGraph makeCacheGraph(const std::filesystem::path& source, const std::filesystem::path& cache)
{
    auto graph = makeGraph(source, cache, Case{.pool = 512});
    auto settings = graph.findNode("Shadows")->properties;
    settings["cacheEnabled"] = true;
    settings["forceRedraw"] = false;
    settings["lightIndex"] = 0;
    require(graph.setNodeProperties(graph.findNode("Shadows")->id, settings), "Set cached Sun");
    require(graph.setNodeProperties(graph.findNode("Evidence")->id, {{"evidenceName", "Shadows"}}), "Name cached Sun evidence");
    for (const auto& name : {"SunReference", "Moon", "MoonReference"}) {
        auto lightSettings = settings;
        lightSettings["lightIndex"] = std::string_view(name).starts_with("Moon") ? 1 : 0;
        lightSettings["forceRedraw"] = std::string_view(name).ends_with("Reference");
        graph.addNode("VirtualShadowMapPass", name, lightSettings);
        graph.addEdge("Receiver.depth", std::string(name) + ".depth");
        graph.addEdge("Receiver.rasterInfo", std::string(name) + ".rasterInfo");
        addCacheEvidence(graph, name, std::string(name) + "Evidence");
    }
    return graph;
}

void saveVisibility(const std::filesystem::path& path, const std::vector<uint8_t>& visibility)
{
    std::vector<uint32_t> image(kPixels);
    for (size_t index = 0; index < kPixels; ++index) {
        image[index] = rgba(visibility[index], visibility[index], visibility[index]);
    }
    saveImage(path, image);
}

struct CacheFrame {
    Snapshot sun, moon, sunReference, moonReference;
};

CacheFrame compareCacheFrame(RenderGraphPreviewRenderer& preview, RenderGraph& graph,
    const std::filesystem::path& directory, const std::string& name, Json& report, bool allowWorkOverflow = false)
{
    renderAndRequire(preview, graph);
    CacheFrame frame{snapshot(*activeEvidence, "Shadows"), snapshot(*activeEvidence, "Moon"),
        snapshot(*activeEvidence, "SunReference"), snapshot(*activeEvidence, "MoonReference")};
    Json step{{"name", name}, {"sun", frame.sun.statistics}, {"moon", frame.moon.statistics},
        {"sunReference", frame.sunReference.statistics}, {"moonReference", frame.moonReference.statistics}};
    for (const auto& [label, cached, reference] : {
        std::tuple{"Sun", &frame.sun, &frame.sunReference}, std::tuple{"Moon", &frame.moon, &frame.moonReference}}) {
        size_t mismatches = 0;
        for (size_t index = 0; index < kPixels; ++index) { mismatches += cached->shadow[index] != reference->shadow[index]; }
        step[std::string(label) + "Mismatches"] = mismatches;
        saveVisibility(directory / (name + "-" + label + "-Cache.png"), cached->shadow);
        saveVisibility(directory / (name + "-" + label + "-Redraw.png"), reference->shadow);
        saveImage(directory / (name + "-" + label + "-Levels.png"), cached->debug);
        require(cached->rasterDepth == reference->rasterDepth, name + ": cache/reference receiver depth differs");
        require(cached->statistics[27] == 1 && reference->statistics[26] == 1,
            name + ": cache/reference settings did not reach the GPU");
        require(cached->statistics[9] == 0 && (allowWorkOverflow || cached->statistics[5] == 0),
            name + ": invalid cache receiver or unexpected work overflow");
    }
    report["frames"].push_back(step);
    std::ofstream(directory / "VirtualShadowMapCache.json") << report.dump(2) << '\n';
    require(frame.sun.shadow == frame.sunReference.shadow && frame.moon.shadow == frame.moonReference.shadow,
        name + ": cached visibility differs from a forced redraw");
    require(frame.sun.parameters.control[2] == kCelestialLightSourceTag &&
        frame.moon.parameters.control[2] == (kCelestialLightSourceTag | 1u), name + ": Sun/Moon shadow identity mismatch");
    return frame;
}

void requireCacheReused(const Snapshot& image, const std::string& name)
{
    require(image.statistics[16] == 0 && image.statistics[17] > 0 && image.statistics[21] == 0,
        name + ": a stable complete cache redrew depth");
}

size_t visibilityDifference(const Snapshot& first, const Snapshot& second)
{
    size_t differences = 0;
    for (size_t index = 0; index < kPixels; ++index) { differences += first.shadow[index] != second.shadow[index]; }
    return differences;
}

void configureCachePreview(RenderGraphPreviewRenderer& preview, scene::SceneDocument& scene,
    RenderView& view, RHITestContext& context, bench::ValidationRecorder& validation,
    const environment::WorldEnvironment& world, Device* sharedDevice = nullptr)
{
    preview.bindRuntimeScene(&scene);
    require(view.setRenderResolution(kWidth, kHeight), "Set cache render extent");
    require(view.setCamera({.eye = {0,4,6}, .center = {0,0,0}, .fovDegrees = 50,
        .nearPlane = .1f, .farPlane = 100, .orthoHeight = 7}), "Set cache camera");
    preview.bindRenderView(&view);
    if (sharedDevice != nullptr) {
        require(preview.initializeWithDevice(*sharedDevice), "Initialize cache preview");
    } else {
        require(initializeSharedPreview(preview, context.enableValidation, false, false, context.enableValidation, validation.sink()),
            "Initialize cache preview");
    }
    preview.setEnvironment({.enabled = false});
    auto lighting = scene.lighting();
    lighting.autoExposure.enabled = false; lighting.exposureEV100 = 0;
    require(preview.setLighting(lighting), "Set cache lighting");
    require(preview.setWorldEnvironment(world), "Set cache Sun/Moon");
}

Json verifyCacheConsumers(RenderGraphPreviewRenderer& preview, const std::filesystem::path& source,
    const std::filesystem::path& cache, const std::filesystem::path& directory)
{
    Json report;
    for (bool binned : {false, true}) {
        // A graph has one presentation output. Compile each consumer in its
        // own graph so both use the ordinary FinalBlit presentation contract.
        activeEvidence = std::make_shared<EvidenceState>();
        auto graph = makeCacheGraph(source, cache);
        const std::string consumer = binned ? "Binned" : "Flat";
        graph.addNode("VisibilityBufferDeferredPass", consumer, {{"lightingMode", "realtime"}, {"debugView", "final"},
            {"materialBinning", binned}, {"shadow.enabled", false}, {"accumulate", false}});
        graph.addEdge("Raster.visibility", consumer + ".visibility");
        graph.addEdge("Raster.depth", consumer + ".depth");
        graph.addEdge("Raster.rasterInfo", consumer + ".rasterInfo");
        graph.addEdge("Shadows.shadow", consumer + ".shadow");
        graph.addEdge("Shadows.parameters", consumer + ".shadowParameters");
        graph.addEdge("Moon.shadow", consumer + ".moonShadow");
        graph.addEdge("Moon.parameters", consumer + ".moonShadowParameters");
        graph.addNode("FinalBlitPass", consumer + "Output");
        graph.addEdge(consumer + ".color", consumer + "Output.source");
        graph.markOutput(consumer + "Output.color");
        std::array<std::vector<uint32_t>, 3> images;
        for (uint32_t mode = 0; mode < 3; ++mode) {
            require(graph.setNodeRuntimeProperty(graph.findNode("Shadows")->id, "enabled", mode != 1), "Set Sun consumer control");
            require(graph.setNodeRuntimeProperty(graph.findNode("Moon")->id, "enabled", mode != 2), "Set Moon consumer control");
            for (uint32_t frame = 0; frame < 3; ++frame) { renderAndRequire(preview, graph, consumer + "Output.color"); }
            images[mode] = preview.pixels();
            saveImage(directory / ("Consumer-" + consumer + "-" + std::to_string(mode) + ".png"), images[mode]);
        }
        std::array<size_t, 2> changed{};
        for (uint32_t mode = 1; mode < 3; ++mode) {
            for (size_t pixel = 0; pixel < kPixels; ++pixel) { changed[mode - 1] += images[mode][pixel] != images[0][pixel]; }
            require(changed[mode - 1] > 100, consumer + ": independently disabling a celestial shadow did not affect lighting");
        }
        report[consumer] = {{"sunChangedPixels", changed[0]}, {"moonChangedPixels", changed[1]}};
    }
    return report;
}

// Bind every recording to a real frame. In particular, accepting an unrelated
// prefix must not make a cancelled VSM tail eligible for cache publication.
struct CacheCommands {
    RenderFrameContext frame;
    QueueSubmissionTracker tracker;
    std::unique_ptr<CommandPool> pool;
    std::unique_ptr<CommandBuffer> commands;
    std::unique_ptr<CommandBuffer> prefix;
    uint64_t index = 0;

    explicit CacheCommands(Device& device)
    {
        auto& queue = *device.getQueue(QueueType::Graphics);
        require(tracker.initialize(device, queue), "Cache submission tracker");
        require(device.createCommandPool(queue).transform([&](auto value) { pool = std::move(value); }), "Cache command pool");
        require(pool->createCommandBuffer().transform([&](auto value) { commands = std::move(value); }), "Cache commands");
        require(pool->createCommandBuffer().transform([&](auto value) { prefix = std::move(value); }), "Cache prefix commands");
    }
    ~CacheCommands()
    {
        frame.cancel();
        if (frame.completion().isSubmitted()) { (void)frame.wait(); }
        if (pool) { (void)pool->reset(); }
        (void)frame.reset();
    }
    void begin()
    {
        require(frame.begin(index++), "Begin cache frame");
        require(pool->reset(), "Reset cache pool");
        require(commands->begin(frame.submissionContext()), "Begin cache recording");
    }
    void finish(uint32_t cancelMode = 0)
    {
        require(commands->end(), "End cache recording");
        if (cancelMode == 2) {
            require(prefix->begin(frame.submissionContext()), "Begin unrelated prefix");
            require(prefix->end(), "End unrelated prefix");
            CommandBuffer* accepted[]{prefix.get()};
            require(tracker.submitSegment({.commandBuffers = accepted}, frame), "Submit unrelated prefix");
        }
        if (cancelMode != 0) {
            frame.cancel();
            if (cancelMode == 2) {
                require(frame.completion().isSubmitted(), "Partial cancellation lacks accepted prefix");
                require(frame.wait(), "Wait accepted prefix");
            }
            return;
        }
        CommandBuffer* buffers[]{commands.get()};
        require(tracker.submit({.commandBuffers = buffers}, frame), "Submit cache recording");
        require(frame.wait(), "Wait cache recording");
    }
};

Json verifyCacheCancellation(Device& device, scene::SceneDocument& scene, const Snapshot& receiver,
    const std::filesystem::path& directory, const std::filesystem::path& receiverOnlySource)
{
    std::unique_ptr<Texture> depth;
    std::unique_ptr<TextureView> depthView;
    require(device.createTexture({.usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination,
        .format = Format::D32Sfloat, .width = kWidth, .height = kHeight})
        .transform([&](auto value) { depth = std::move(value); }), "Actual raster depth upload texture");
    require(device.createTextureView(*depth, {.format = Format::D32Sfloat})
        .transform([&](auto value) { depthView = std::move(value); }), "Actual raster depth upload view");
    auto upload = device.createBuffer({.size = kPixels * sizeof(float), .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload});
    require(upload, "Actual raster depth upload buffer");
    auto* mapped = (*upload)->map();
    require(mapped != nullptr, "Map actual raster depth upload");
    std::memcpy(mapped, receiver.rasterDepth.data(), kPixels * sizeof(float));
    (*upload)->flush(); (*upload)->unmap();
    constexpr uint64_t statisticsOffset = (kPixels + 3) & ~uint64_t(3);
    auto readback = device.createBuffer({.size = statisticsOffset + 32 * sizeof(uint32_t),
        .usage = BufferUsageBits::TransferDestination, .memoryLocation = MemoryLocation::HostReadback});
    require(readback, "Cancellation result readback");
    VirtualShadowMaps cached, reference;
    CacheCommands gpu(device);
    gpu.begin();
    const TextureBarrierDesc uploadBegin{.texture = depth.get(), .oldLayout = TextureLayout::Undefined,
        .newLayout = TextureLayout::TransferDestination, .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
    require(gpu.commands->synchronize({.textures = {&uploadBegin, 1}}), "Actual depth upload barrier");
    require((*upload)->slice().and_then([&](const auto& slice) {
        return gpu.commands->copyBufferToTexture({.texture = depth.get(), .buffer = slice, .width = kWidth, .height = kHeight});
    }), "Upload actual raster receiver depth");
    const TextureBarrierDesc uploadEnd{.texture = depth.get(), .oldLayout = TextureLayout::TransferDestination,
        .newLayout = TextureLayout::ShaderRead, .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
    require(gpu.commands->synchronize({.textures = {&uploadEnd, 1}}), "Uploaded receiver depth ready");
    gpu.finish();

    GPUCelestialLight light;
    light.direction[0] = std::sqrt(.5f); light.direction[1] = -std::sqrt(.5f);
    light.flags = kGPUCelestialLightEnabled | kGPUCelestialLightCastsShadow;
    light.irradiance[0] = light.irradiance[1] = light.irradiance[2] = 3;
    VirtualShadowMapSettings settings;
    settings.physicalPageCount = 512;
    settings.cacheEnabled = true;
    std::string log;
    auto record = [&](VirtualShadowMaps& renderer, bool force, uint32_t cancelMode) {
        gpu.begin();
        auto view = receiver.parameters.view;
        view.frame[0] = uint32_t(gpu.index);
        auto casters = prepareVirtualShadowMapCasters(device, *gpu.commands, scene, nullptr, log);
        require(casters, "Cancellation caster preparation: " + log);
        settings.forceRedraw = force;
        auto result = renderer.record(device, *gpu.commands, *depthView, view, light, *casters,
            scene.materials(), {}, settings, log);
        require(result, "Cancellation shadow record: " + log);
        const TextureBarrierDesc shadowRead{.texture = result->texture, .oldLayout = TextureLayout::ShaderRead,
            .newLayout = TextureLayout::TransferSource, .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
        const BufferBarrierDesc statsRead{.buffer = result->statistics,
            .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite},
            .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
        require(gpu.commands->synchronize({.textures = {&shadowRead, 1}, .buffers = {&statsRead, 1}}), "Cancellation readback barrier");
        require((*readback)->slice({0, kPixels}).and_then([&](const auto& slice) {
            return gpu.commands->copyTextureToBuffer({.texture = result->texture, .buffer = slice, .width = kWidth, .height = kHeight});
        }), "Cancellation shadow readback");
        auto source = result->statistics->slice({0, 32 * sizeof(uint32_t)});
        auto destination = (*readback)->slice({statisticsOffset, 32 * sizeof(uint32_t)});
        require(source, "Cancellation statistics source"); require(destination, "Cancellation statistics destination");
        require(gpu.commands->copyBuffer(*source, *destination), "Cancellation statistics readback");
        const TextureBarrierDesc shadowRestore{.texture = result->texture, .oldLayout = TextureLayout::TransferSource,
            .newLayout = TextureLayout::ShaderRead, .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead}};
        const BufferBarrierDesc statsRestore{.buffer = result->statistics,
            .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
            .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
        require(gpu.commands->synchronize({.textures = {&shadowRestore, 1}, .buffers = {&statsRestore, 1}}), "Restore cache result states");
        gpu.finish(cancelMode);
        Snapshot image;
        if (cancelMode == 0) {
            (*readback)->invalidate();
            const auto* bytes = static_cast<const uint8_t*>((*readback)->map());
            require(bytes != nullptr, "Map cancellation readback");
            image.shadow.assign(bytes, bytes + kPixels);
            std::memcpy(image.statistics.data(), bytes + statisticsOffset, sizeof(image.statistics));
            (*readback)->unmap();
        }
        return image;
    };
    const auto original = scene.nodes()[1].localMatrix;
    Json report;
    (void)record(cached, false, 0);
    auto stable = record(cached, false, 0);
    requireCacheReused(stable, "Low-level stable cache");
    (void)record(reference, true, 0);
    for (uint32_t cancelMode : {1u, 2u}) {
        float4x4 translation;
        translation.SetupByTranslation(float3(float(cancelMode) * 1.25f, 0, 0));
        require(scene.setNodeLocalMatrix(1, translation * original), "Move cancellation caster");
        (void)record(cached, false, cancelMode);
        const auto retry = record(cached, false, 0);
        const auto redraw = record(reference, true, 0);
        const std::string name = cancelMode == 1 ? "CancelledRecording" : "AcceptedPrefixCancelledTail";
        saveVisibility(directory / (name + "-Retry.png"), retry.shadow);
        saveVisibility(directory / (name + "-Redraw.png"), redraw.shadow);
        report[name] = {{"retryStatistics", retry.statistics}, {"redrawStatistics", redraw.statistics},
            {"equal", retry.shadow == redraw.shadow}, {"acceptedPrefix", cancelMode == 2}};
        std::ofstream(directory / "Cancellation.json") << report.dump(2) << '\n';
        require(retry.shadow == redraw.shadow, name + ": retry reused unsubmitted depth");
        require(retry.statistics[16] > 0 && retry.statistics[28] > 0, name + ": cancelled dirty pages were not discarded and redrawn");
        requireCacheReused(record(cached, false, 0), name + " stable retry");
    }
    require(scene.setNodeLocalMatrix(1, original), "Restore cancellation caster");
    const auto originalSource = scene.sourcePath();
    require(scene.load(receiverOnlySource), "Replace scene after cancellation");
    const auto replaced = record(cached, false, 0);
    const auto replacedReference = record(reference, true, 0);
    saveVisibility(directory / "SceneReplacement.png", replaced.shadow);
    report["SceneReplacement"] = {{"statistics", replaced.statistics}, {"equal", replaced.shadow == replacedReference.shadow}};
    require(replaced.shadow == replacedReference.shadow &&
        std::all_of(replaced.shadow.begin(), replaced.shadow.end(), [](auto value) { return value == 255; }),
        "Scene replacement retained removed caster depth");
    require(replaced.statistics[22] > 0, "Scene replacement did not reset cache identity");
    require(scene.load(originalSource), "Restore original scene after cancellation");
    std::ofstream(directory / "Cancellation.json") << report.dump(2) << '\n';
    return report;
}

class VirtualShadowMapCacheTest final : public RHITest {
public:
    VirtualShadowMapCacheTest() { type = RHITestType::Rendering; name = "virtual_shadow_map_cache"; }

    RHITestResult run(RHITestContext& context) override
    {
        bench::ValidationRecorder validation;
        const auto directory = std::filesystem::absolute(context.outputDirectory) / "VirtualShadowMapCache";
        Json report{{"scope", "P2 real raster receivers; independent cached and force-redraw Sun/Moon; exact hard-shadow equality"},
            {"width", kWidth}, {"height", kHeight}, {"frames", Json::array()}, {"validationEnabled", context.enableValidation},
            {"jitter", false}, {"passed", false}};
        try {
            registerFixturePasses();
            std::filesystem::create_directories(directory);
            const auto source = writeCacheFixture(directory / "Caster");
            const auto receiverSource = writeFixture(directory / "ReceiverOnly", false);
            const auto cache = source.parent_path() / "Scene.meshstream.bin";
            std::string log;
            require(scene::buildMeshletStreamAssetOffline({.sourcePath = source, .outputPath = cache,
                .compressionMode = scene::MeshletStreamPayloadCompression::Reference}, log), "Cook cache fixture: " + log);
            auto createdSharedDevice = acquireVsmPreviewDevice(context, validation);
            require(createdSharedDevice, "Create shared VSM cache device");
            auto sharedDevice = std::move(*createdSharedDevice);
            for (bool metadataOnly : {false, true}) {
                const std::string mode = metadataOnly ? "Stream" : "Resident";
                const auto modeDirectory = directory / mode;
                std::filesystem::create_directories(modeDirectory);
                scene::SceneDocument scene;
                require(metadataOnly ? scene.loadStreamMetadata(source) : scene.load(source), "Load cache fixture");
                require(scene.hasStreamGeometry() == metadataOnly, "Cache fixture selected the wrong caster source");
                environment::WorldEnvironment world;
                world.sun.enabled = true; world.sun.direction = float3(1, -1, 0);
                world.sun.illuminance = 3; world.sun.angularRadius = 0; world.sun.color = float3(1, .3f, .15f);
                world.moon.enabled = true; world.moon.direction = float3(1, -1, -.3f);
                world.moon.illuminance = 3; world.moon.angularRadius = 0; world.moon.color = float3(.15f, .3f, 1);
                RenderView view;
                RenderGraphPreviewRenderer preview;
                configureCachePreview(preview, scene, view, context, validation, world, sharedDevice.get());
                activeEvidence = std::make_shared<EvidenceState>();
                auto graph = makeCacheGraph(source, cache);
                auto compare = [&](const std::string& name, bool allowWorkOverflow = false) {
                    validation.phase(mode + "-" + name);
                    return compareCacheFrame(preview, graph, modeDirectory, mode + "-" + name, report, allowWorkOverflow);
                };
                auto initial = compare("Initial");
                auto* device = preview.subsystemHost()->device();
                require(!device->capabilities().rayTracingPipeline && !device->capabilities().rayQuery,
                    "VSM cache fixture unexpectedly enabled ray tracing");
                report[mode + "Validation"] = bench::name(bench::activeValidation(*device));
                require(metadataOnly ? initial.sun.statistics[10] >= 128 : initial.sun.statistics[10] == 4,
                    "P2 caster source capacity is incorrect");
                require(initial.sun.statistics[16] > 0 && initial.moon.statistics[16] > 0, "Initial cache did not render fine pages");
                for (uint32_t frame = 0; frame < 3; ++frame) {
                    auto stable = compare("Stable" + std::to_string(frame));
                    requireCacheReused(stable.sun, "Stable Sun"); requireCacheReused(stable.moon, "Stable Moon");
                }
                world.sun.illuminance = 4; world.sun.color = float3(.5f, 1, .2f);
                world.moon.illuminance = 5; world.moon.color = float3(.2f, .5f, 1);
                require(preview.setWorldEnvironment(world), "Change light radiometry");
                auto radiometry = compare("LightColorIntensity");
                requireCacheReused(radiometry.sun, "Sun radiometry"); requireCacheReused(radiometry.moon, "Moon radiometry");
                require(radiometry.sun.shadow == initial.sun.shadow && radiometry.moon.shadow == initial.moon.shadow,
                    "Light color/intensity changed geometric visibility");

                auto material = scene.materials()[1];
                material.baseColorFactor.x = .25f;
                require(scene.setMaterialProperties(1, material), "Change caster RGB only");
                auto rgb = compare("MaterialRGB");
                requireCacheReused(rgb.sun, "Caster RGB Sun"); requireCacheReused(rgb.moon, "Caster RGB Moon");

                const auto originalCamera = view.camera();
                auto camera = originalCamera;
                camera.eye[0] += .55f; camera.center[0] += .55f;
                camera.eye[2] += .55f; camera.center[2] += .55f;
                for (const auto& name : {"Moon", "MoonReference"}) {
                    require(graph.setNodeRuntimeProperty(graph.findNode(name)->id, "continuousDirectionalBasis", true),
                        "Enable continuous Moon basis");
                }
                const auto basisToggle = compare("MoonContinuousBasis");
                require(basisToggle.moon.statistics[16] > 0 && basisToggle.moon.statistics[21] == 1,
                    "Changing Moon basis did not redraw depth");
                requireCacheReused(basisToggle.sun, "Changing Moon basis must preserve Sun cache");
                require(view.setCamera(camera), "Scroll continuous-basis cache");
                const auto basisShift = compare("ContinuousBasisCameraPageShift");
                require(basisShift.moon.statistics[19] > 0 && basisShift.moon.statistics[17] > 0,
                    "Camera shift did not retain and remap continuous-basis Moon pages");
                requireCacheReused(compare("ContinuousBasisCameraStable").moon, "Stable continuous-basis Moon");
                require(view.setCamera(originalCamera), "Restore camera after continuous-basis scroll");
                for (const auto& name : {"Moon", "MoonReference"}) {
                    require(graph.setNodeRuntimeProperty(graph.findNode(name)->id, "continuousDirectionalBasis", false),
                        "Restore legacy Moon basis");
                }
                (void)compare("MoonLegacyBasisRestored");

                require(view.setCamera(camera), "Shift cache camera across page boundaries");
                auto shifted = compare("CameraPageShift");
                require(shifted.sun.statistics[19] > 0 && shifted.sun.statistics[17] > 0,
                    "Camera shift did not retain and remap Sun pages");
                require(shifted.moon.statistics[19] > 0 && shifted.moon.statistics[17] > 0,
                    "Camera shift did not retain and remap Moon pages");
                // A horizontal translation over the same plane can preserve
                // every depth value, so verify the actual raster camera ABI.
                require(std::abs(shifted.sun.camera.eye[0] - camera.eye[0]) < 1e-6f &&
                    std::abs(shifted.sun.camera.eye[2] - camera.eye[2]) < 1e-6f,
                    "External camera edit did not reach actual raster metadata");
                require(view.setCamera(originalCamera), "Return camera to cached page region");
                auto returned = compare("CameraPageReturn");
                require(returned.sun.statistics[19] > 0 && returned.sun.statistics[17] > 0 &&
                    returned.moon.statistics[19] > 0 && returned.moon.statistics[17] > 0,
                    "Returning camera did not reuse remapped page contents");
                require(returned.sun.shadow == initial.sun.shadow && returned.moon.shadow == initial.moon.shadow,
                    "Camera return did not reproduce its original visibility");
                require(view.setCamera(camera), "Shift camera again for invalidation controls");
                shifted = compare("CameraPageShiftAgain");
                const auto originalMatrix = scene.nodes()[1].localMatrix;
                float4x4 translation;
                translation.SetupByTranslation(float3(2.0f, 0, 0));
                require(scene.setNodeLocalMatrix(1, translation * originalMatrix), "Move cached offscreen caster");
                auto moved = compare("CasterMoved");
                require(visibilityDifference(moved.sun, shifted.sun) > 100, "Moved caster did not change visible shadows");
                require(moved.sun.statistics[18] > 0 && moved.moon.statistics[18] > 0,
                    "Moved caster did not invalidate old and new bounds");
                require(moved.sun.statistics[17] > 0 && moved.moon.statistics[17] > 0,
                    "Local caster movement unnecessarily discarded all cached fine pages");

                require(scene.setObjectVisible(scene.objectForNode(1).entity(), false), "Hide cached caster");
                auto hidden = compare("CasterHidden");
                require(std::all_of(hidden.sun.shadow.begin(), hidden.sun.shadow.end(), [](auto value) { return value == 255; }) &&
                    std::all_of(hidden.moon.shadow.begin(), hidden.moon.shadow.end(), [](auto value) { return value == 255; }),
                    "Hidden caster retained stale Sun/Moon shadows");
                require(hidden.sun.statistics[18] > 0 && hidden.moon.statistics[18] > 0, "Hidden caster old bounds were not invalidated");
                require(scene.setObjectVisible(scene.objectForNode(1).entity(), true), "Show cached caster");
                (void)compare("CasterShown");
                material.baseColorFactor.w = 0;
                require(scene.setMaterialProperties(1, material), "Reject cached MASK caster");
                auto rejected = compare("CoverageRejected");
                require(rejected.sun.shadow == hidden.sun.shadow && rejected.moon.shadow == hidden.moon.shadow,
                    "Coverage change retained opaque cached depth");
                require(rejected.sun.statistics[18] > 0 && rejected.moon.statistics[18] > 0, "Coverage change did not invalidate caster bounds");
                material.baseColorFactor.w = 1;
                require(scene.setMaterialProperties(1, material), "Restore cached MASK caster");
                (void)compare("CoverageRestored");
                world.sun.direction = float3(.9f, -1, 0);
                require(preview.setWorldEnvironment(world), "Change Sun direction only");
                auto sunDirection = compare("SunDirection");
                require(sunDirection.sun.statistics[16] > 0 && sunDirection.sun.statistics[21] == 1, "Sun direction did not redraw depth");
                requireCacheReused(sunDirection.moon, "Sun direction must preserve Moon cache");
                world.moon.direction = float3(.9f, -1, -.25f);
                require(preview.setWorldEnvironment(world), "Change Moon direction only");
                auto moonDirection = compare("MoonDirection");
                require(moonDirection.moon.statistics[16] > 0 && moonDirection.moon.statistics[21] == 1, "Moon direction did not redraw depth");
                requireCacheReused(moonDirection.sun, "Moon direction must preserve Sun cache");

                for (const auto& name : {"Shadows", "SunReference"}) {
                    require(graph.setNodeRuntimeProperty(graph.findNode(name)->id, "maxWorkItems", 1), "Constrain dirty-page work");
                }
                translation.SetupByTranslation(float3(2.75f, 0, 0));
                require(scene.setNodeLocalMatrix(1, translation * originalMatrix), "Dirty pages for work overflow");
                auto workOverflow = compare("DirtyWorkOverflow", true);
                require(workOverflow.sun.statistics[5] > 0 && workOverflow.sun.statistics[7] == workOverflow.sun.statistics[6],
                    "Dirty work overflow did not use complete coarse coverage");
                auto overflowRetry = compare("DirtyWorkOverflowNextFrame", true);
                require(overflowRetry.sun.statistics[5] > 0 && overflowRetry.sun.statistics[16] > 0 &&
                    overflowRetry.sun.statistics[21] == 0 && overflowRetry.sun.statistics[7] == overflowRetry.sun.statistics[6],
                    "Incomplete fine pages became valid or stable coarse depth was redrawn after work overflow");
                for (const auto& name : {"Shadows", "SunReference"}) {
                    require(graph.setNodeRuntimeProperty(graph.findNode(name)->id, "maxWorkItems", 65535), "Restore dirty-page work budget");
                }
                auto workRecovered = compare("DirtyWorkRecovered");
                require(workRecovered.sun.statistics[16] > 0 && workRecovered.sun.statistics[7] < workRecovered.sun.statistics[6],
                    "Fine-page cache did not recover after restoring work budget");
                auto workStable = compare("DirtyWorkRecoveredStable");
                requireCacheReused(workStable.sun, "Recovered Sun cache");
                requireCacheReused(workStable.moon, "Recovered Moon cache");

                for (const auto& name : {"Moon", "MoonReference"}) {
                    require(graph.setNodeRuntimeProperty(graph.findNode(name)->id, "physicalPageCount", 1), "Constrain Moon pool");
                }
                auto overflow = compare("IndependentMoonPoolOverflow");
                require(overflow.moon.statistics[2] > 0 && overflow.moon.statistics[7] > 0 && overflow.moon.statistics[12] == 1,
                    "Moon pool overflow did not use complete coarse fallback");
                requireCacheReused(overflow.sun, "Moon pool change must preserve Sun cache");
                auto overflowStable = compare("IndependentMoonPoolStable");
                require(overflowStable.moon.statistics[21] == 0, "Stable coarse-only Moon cache redrew depth");
                requireCacheReused(overflowStable.sun, "Moon pool overflow must preserve Sun cache");

                for (const auto& name : {"Shadows", "SunReference"}) {
                    require(graph.setNodeRuntimeProperty(graph.findNode(name)->id, "physicalPageCount", 64), "Constrain Sun eviction pool");
                }
                auto fullPool = compare("SunEvictionPoolFilled");
                require(fullPool.sun.statistics[2] > 0 && fullPool.sun.statistics[24] == 63,
                    "Eviction fixture did not fill all fine physical slots");
                // Rotate around a fixed eye: all clipmap origins stay fixed,
                // so new allocations in this full pool must evict retained
                // unrequested owners, rather than use pages lost by scrolling.
                auto rotatedCamera = camera;
                rotatedCamera.center[0] += 2;
                require(view.setCamera(rotatedCamera), "Rotate receivers into unrequested cached pages");
                auto evicted = compare("SunEvictionDemandChanged");
                require(evicted.sun.statistics[19] == 0 && evicted.sun.statistics[20] > 0 && evicted.sun.statistics[17] > 0,
                    "Changing demand in a full fixed-origin pool did not exercise eviction and reuse");
                require(view.setCamera(camera), "Return receivers after page eviction");
                auto evictionReturn = compare("SunEvictionReturn");
                require(evictionReturn.sun.statistics[17] > 0 && evictionReturn.sun.statistics[20] > 0,
                    "Returning demand did not reuse retained pages and recover evicted pages");
                require(evictionReturn.sun.shadow == fullPool.sun.shadow, "Returning after eviction changed the original visibility");

                // Restore the authored view and caster before exercising the
                // actual direct-light consumers and low-level cancellation.
                require(view.setCamera(originalCamera), "Restore consumer camera");
                require(scene.setNodeLocalMatrix(1, originalMatrix), "Restore consumer caster");
                world.sun.direction = float3(1, -1, 0); world.moon.direction = float3(1, -1, -.3f);
                require(preview.setWorldEnvironment(world), "Restore consumer directions");
                auto restored = compare("Restored");
                if (!metadataOnly) {
                    report["cancellation"] = verifyCacheCancellation(*device, scene, restored.sun, modeDirectory, receiverSource);
                    // The low-level replacement test reloads this document;
                    // republish its lifetime before restoring authored lights.
                    preview.bindRuntimeScene(&scene);
                    require(preview.setWorldEnvironment(world), "Restore Sun/Moon after scene replacement");
                    report["consumers"] = verifyCacheConsumers(preview, source, cache, modeDirectory);
                }
                requireValidPreview(validation.snapshot());
            }
            activeEvidence.reset();
            report["previewValidation"] = validation.snapshot();
            requireValidPreview(report["previewValidation"]);
            report["passed"] = true;
            std::ofstream(directory / "VirtualShadowMapCache.json") << report.dump(2) << '\n';
            std::ofstream(directory / "PreviewValidation.json") << report["previewValidation"].dump(2) << '\n';
            return RHITestResult::pass("VSM cache/redraw image equality, resident/StreamAsset invalidation, Sun/Moon isolation, cancellation and flat/binned consumers; PNG/JSON exported");
        } catch (const std::exception& error) {
            activeEvidence.reset();
            report["error"] = error.what();
            report["previewValidation"] = validation.snapshot();
            std::ofstream(directory / "VirtualShadowMapCache.json") << report.dump(2) << '\n';
            std::ofstream(directory / "PreviewValidation.json") << report["previewValidation"].dump(2) << '\n';
            return RHITestResult::fail(error.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapCacheTest);

constexpr uint32_t kLocalCapacity = 8, kLocalLayers = kLocalCapacity * 6;
constexpr uint64_t kLocalShadowStride = (kPixels + 3) & ~uint64_t(3);
constexpr uint64_t kLocalDebugOffset = kLocalShadowStride * kLocalLayers;
constexpr uint64_t kLocalDepthOffset = kLocalDebugOffset + kPixels * 4 * kLocalLayers;
constexpr uint64_t kLocalStatsOffset = kLocalDepthOffset + kPixels * 4;
constexpr uint64_t kLocalLightsOffset = kLocalStatsOffset + kLocalLayers * kVirtualShadowMapFaceStatisticsSize;
constexpr uint64_t kLocalTableSize = sizeof(VirtualShadowMapLightsHeader) + kLocalCapacity * sizeof(VirtualShadowMapLightEntry);
constexpr uint64_t kLocalReadbackSize = kLocalLightsOffset + kLocalTableSize;
constexpr uint64_t kLocalBudgetDiagnosticSize = (8 + kLocalLayers * 8) * sizeof(uint32_t);

class VSMLocalEvidencePass final : public UnsafePass {
public:
    explicit VSMLocalEvidencePass(std::shared_ptr<EvidenceState> state) : state_(std::move(state)) {}
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        auto& shadow = reflection.addTextureInput("shadows").transferRead();
        shadow.format = Format::R8Unorm; shadow.layerCount = kLocalLayers;
        auto& debug = reflection.addTextureInput("debug").transferRead();
        debug.format = Format::RGBA8Unorm; debug.layerCount = kLocalLayers;
        reflection.addTextureInput("depth").transferRead().format = Format::D32Sfloat;
        reflection.addBufferInput("statistics").buffer(kLocalLayers * kVirtualShadowMapFaceStatisticsSize).transferRead();
        reflection.addBufferInput("lights").buffer(kLocalTableSize).transferRead();
        reflection.addBufferInput("rasterInfo").buffer(sizeof(VisibilityBufferFrameInfo), sizeof(VisibilityBufferFrameInfo))
            .shaderRead().memoryLocation = MemoryLocation::HostUpload;
        const bool captureBudget = properties().value("captureBudget", false);
        if (captureBudget) {
            reflection.addBufferInput("memory").buffer(64).transferRead();
            reflection.addBufferInput("budgetDiagnostics").buffer(kLocalBudgetDiagnosticSize).transferRead();
            reflection.addBufferInput("resolutionDiagnostics").buffer(kResolutionDiagnosticSize).transferRead();
        }
        reflection.addBufferOutput("data").buffer(kLocalReadbackSize +
            (captureBudget ? 64 + kLocalBudgetDiagnosticSize + kResolutionDiagnosticSize : 0)).transferWrite().hostReadback();
        reflection.addTextureOutput("color").transferWrite().format = Format::RGBA8Unorm;
        return reflection;
    }
    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto& commands = context.commandBuffer();
        auto* buffer = context.outputBuffer("data").buffer();
        state_->namedReadbacks[context.properties().at("evidenceName").get<std::string>()] = buffer;
        for (uint32_t layer = 0; layer < kLocalLayers; ++layer) {
            for (bool debug : {false, true}) {
                const uint64_t offset = debug ? kLocalDebugOffset + layer * kPixels * 4 : layer * kLocalShadowStride;
                auto slice = buffer->slice({offset, kPixels * (debug ? 4 : 1)});
                if (!slice) { return std::unexpected(slice.error()); }
                if (auto result = commands.copyTextureToBuffer({.texture = context.inputTexture(debug ? "debug" : "shadows").texture(),
                    .buffer = *slice, .width = kWidth, .height = kHeight, .baseLayer = layer}); !result) { return result; }
            }
        }
        auto depth = buffer->slice({kLocalDepthOffset, kPixels * 4});
        if (!depth) { return std::unexpected(depth.error()); }
        if (auto result = commands.copyTextureToBuffer({.texture = context.inputTexture("depth").texture(),
            .buffer = *depth, .width = kWidth, .height = kHeight}); !result) { return result; }
        for (const auto& [name, offset, size] : {std::tuple{"statistics", kLocalStatsOffset, uint64_t(kLocalLayers * kVirtualShadowMapFaceStatisticsSize)},
            std::tuple{"lights", kLocalLightsOffset, kLocalTableSize}}) {
            auto source = context.inputBuffer(name).buffer()->slice({0, size});
            auto destination = buffer->slice({offset, size});
            if (!source) { return std::unexpected(source.error()); }
            if (!destination) { return std::unexpected(destination.error()); }
            if (auto result = commands.copyBuffer(*source, *destination); !result) { return result; }
        }
        if (context.properties().value("captureBudget", false)) {
            for (const auto& [name, offset, size] : {std::tuple{"memory", kLocalReadbackSize, uint64_t(64)},
                std::tuple{"budgetDiagnostics", kLocalReadbackSize + 64, kLocalBudgetDiagnosticSize},
                std::tuple{"resolutionDiagnostics", kLocalReadbackSize + 64 + kLocalBudgetDiagnosticSize, kResolutionDiagnosticSize}}) {
                auto source = context.inputBuffer(name).buffer()->slice({0, size});
                auto destination = buffer->slice({offset, size});
                if (!source) { return std::unexpected(source.error()); }
                if (!destination) { return std::unexpected(destination.error()); }
                if (auto result = commands.copyBuffer(*source, *destination); !result) { return result; }
            }
        }
        auto* info = context.inputBuffer("rasterInfo").buffer();
        const void* mapped = info->map();
        if (!mapped) { return makeError(Error::Failure); }
        std::memcpy(&state_->camera, mapped, sizeof(state_->camera));
        info->unmap();
        return commands.copyTexture({.source = context.inputTexture("debug").texture(),
            .destination = context.outputTexture("color").texture(), .width = kWidth, .height = kHeight,
            .sourceBaseLayer = 12});
    }
private:
    std::shared_ptr<EvidenceState> state_;
};

struct LocalSnapshot {
    VirtualShadowMapLightsHeader header{};
    std::array<VirtualShadowMapLightEntry, kLocalCapacity> entries{};
    std::array<std::array<uint32_t, 32>, kLocalLayers> statistics{};
    std::array<std::vector<uint8_t>, kLocalLayers> shadows;
    std::array<std::vector<uint32_t>, kLocalLayers> debug;
    std::vector<float> depth;
    VisibilityBufferFrameInfo camera;
    std::array<uint64_t, 8> memory{};
    std::array<uint32_t, 8> budgetHeader{};
    std::array<std::array<uint32_t, 8>, kLocalLayers> budgetFaces{};
    std::array<uint32_t, 8> resolution{};
};

LocalSnapshot localSnapshot(const std::string& name, bool captureBudget = false)
{
    LocalSnapshot result;
    auto* buffer = activeEvidence->namedReadbacks.at(name);
    buffer->invalidate();
    const auto* mapped = static_cast<const std::byte*>(buffer->map());
    require(mapped != nullptr, "Map local-light array evidence");
    for (uint32_t layer = 0; layer < kLocalLayers; ++layer) {
        result.shadows[layer].resize(kPixels); result.debug[layer].resize(kPixels);
        std::memcpy(result.shadows[layer].data(), mapped + layer * kLocalShadowStride, kPixels);
        std::memcpy(result.debug[layer].data(), mapped + kLocalDebugOffset + layer * kPixels * 4, kPixels * 4);
    }
    result.depth.resize(kPixels);
    std::memcpy(result.depth.data(), mapped + kLocalDepthOffset, kPixels * 4);
    std::memcpy(result.statistics.data(), mapped + kLocalStatsOffset, sizeof(result.statistics));
    std::memcpy(&result.header, mapped + kLocalLightsOffset, sizeof(result.header));
    std::memcpy(result.entries.data(), mapped + kLocalLightsOffset + sizeof(result.header), sizeof(result.entries));
    if (captureBudget) {
        std::memcpy(result.memory.data(), mapped + kLocalReadbackSize, sizeof(result.memory));
        std::memcpy(result.budgetHeader.data(), mapped + kLocalReadbackSize + 64, sizeof(result.budgetHeader));
        std::memcpy(result.budgetFaces.data(), mapped + kLocalReadbackSize + 64 + sizeof(result.budgetHeader), sizeof(result.budgetFaces));
        std::memcpy(result.resolution.data(), mapped + kLocalReadbackSize + 64 + kLocalBudgetDiagnosticSize, sizeof(result.resolution));
    }
    buffer->unmap();
    result.camera = activeEvidence->camera;
    require(result.header.version == kVirtualShadowMapLightsVersion && result.header.capacity == kLocalCapacity &&
        result.header.count <= kLocalCapacity, "Local light publication ABI mismatch");
    require(result.camera.width == kWidth && result.camera.height == kHeight, "Local light raster resolution mismatch");
    return result;
}

struct AuthoredTriangle { Point a, b, c; };
struct LocalFixture {
    std::vector<AuthoredTriangle> triangles;
    std::filesystem::path source, cache;
};

void addFixtureQuad(LocalFixture& fixture, Point center, Point u, Point v)
{
    const Point a = add(add(center, scale(u, -1)), scale(v, -1));
    const Point b = add(add(center, u), scale(v, -1));
    const Point c = add(add(center, u), v), d = add(add(center, scale(u, -1)), v);
    fixture.triangles.push_back({a,b,c}); fixture.triangles.push_back({a,c,d});
}

LocalFixture writeLocalFixture(const std::filesystem::path& directory, bool room, bool nearCrossing = false)
{
    std::filesystem::create_directories(directory);
    LocalFixture fixture;
    if (!room) {
        addFixtureQuad(fixture, {0,0,0}, {8,0,0}, {0,0,-8});
        if (nearCrossing) {
            fixture.triangles.push_back({{-2,3.2,-1},{2,2,-1},{0,2,2}});
            addFixtureQuad(fixture, {0,2.9,0}, {.08,0,0}, {0,0,.08});
        }
        else { addFixtureQuad(fixture, {0,1.5,0}, {.8,0,0}, {0,0,.8}); }
    } else {
        for (uint32_t axis = 0; axis < 3; ++axis) {
            for (double sign : {-1., 1.}) {
                Point center{}, u{}, v{}; center[axis] = sign * 6;
                u[(axis + 1) % 3] = 6; v[(axis + 2) % 3] = 6;
                addFixtureQuad(fixture, center, u, v);
                center[axis] = sign * 2;
                addFixtureQuad(fixture, center, scale(u, .1), scale(v, .1));
            }
        }
        // Each cube seam has a blocker whose shadow crosses the face boundary.
        // Its normal points away from the light, so both faces see the same quad.
        for (uint32_t first = 0; first < 3; ++first) {
            for (uint32_t second = first + 1; second < 3; ++second) {
                for (double a : {-1., 1.}) { for (double b : {-1., 1.}) {
                    Point center{}, u{}, v{}; center[first] = a * 2; center[second] = b * 2;
                    u[first] = .45 * a; u[second] = -.45 * b; v[3 - first - second] = .65;
                    addFixtureQuad(fixture, center, u, v);
                }}
            }
        }
    }
    std::vector<float> positions, normals, uv;
    std::vector<uint32_t> indices;
    Point minimum{1e30,1e30,1e30}, maximum{-1e30,-1e30,-1e30};
    for (const auto& triangle : fixture.triangles) {
        const Point normal = normalized(cross(add(triangle.b, scale(triangle.a, -1)), add(triangle.c, scale(triangle.a, -1))));
        for (Point vertex : {triangle.a, triangle.b, triangle.c}) {
            for (uint32_t axis = 0; axis < 3; ++axis) {
                positions.push_back(float(vertex[axis])); normals.push_back(float(normal[axis]));
                minimum[axis] = std::min(minimum[axis], vertex[axis]); maximum[axis] = std::max(maximum[axis], vertex[axis]);
            }
            uv.insert(uv.end(), {0,0}); indices.push_back(uint32_t(indices.size()));
        }
    }
    const uint64_t positionBytes = positions.size() * 4, normalBytes = normals.size() * 4, uvBytes = uv.size() * 4;
    {
        std::ofstream binary(directory / "Scene.bin", std::ios::binary);
        for (const auto& values : {positions, normals, uv}) { binary.write(reinterpret_cast<const char*>(values.data()), values.size() * 4); }
        binary.write(reinterpret_cast<const char*>(indices.data()), indices.size() * 4);
        require(bool(binary), "Write local-light authored triangles");
    }
    Json gltf;
    gltf["asset"] = {{"version", "2.0"}}; gltf["scene"] = 0;
    gltf["scenes"] = Json::array({Json{{"nodes", {0}}}});
    gltf["nodes"] = Json::array({Json{{"name", "AuthoredGeometry"}, {"mesh", 0}}});
    gltf["buffers"] = Json::array({Json{{"uri", "Scene.bin"}, {"byteLength", positionBytes + normalBytes + uvBytes + indices.size() * 4}}});
    gltf["bufferViews"] = Json::array();
    uint64_t offset = 0;
    for (uint64_t bytes : {positionBytes, normalBytes, uvBytes, uint64_t(indices.size() * 4)}) {
        gltf["bufferViews"].push_back({{"buffer", 0}, {"byteOffset", offset}, {"byteLength", bytes}}); offset += bytes;
    }
    gltf["accessors"] = Json::array({
        Json{{"bufferView",0},{"componentType",5126},{"count",indices.size()},{"type","VEC3"},{"min",minimum},{"max",maximum}},
        Json{{"bufferView",1},{"componentType",5126},{"count",indices.size()},{"type","VEC3"}},
        Json{{"bufferView",2},{"componentType",5126},{"count",indices.size()},{"type","VEC2"}},
        Json{{"bufferView",3},{"componentType",5125},{"count",indices.size()},{"type","SCALAR"}}});
    Json primitive{{"attributes",{{"POSITION",0},{"NORMAL",1},{"TEXCOORD_0",2}}},{"indices",3},{"material",0}};
    gltf["meshes"] = Json::array({Json{{"primitives", Json::array({primitive})}}});
    Json material{{"name","LocalShadowOpaque"},{"doubleSided",true}};
    material["pbrMetallicRoughness"] = {{"baseColorFactor",{.7,.7,.7,1}},{"metallicFactor",0},{"roughnessFactor",1}};
    gltf["materials"] = Json::array({material});
    fixture.source = directory / "Scene.gltf"; fixture.cache = directory / "Scene.meshstream.bin";
    std::ofstream(fixture.source) << gltf.dump(2) << '\n';
    std::string log;
    const auto cooked = scene::buildMeshletStreamAssetOffline({.sourcePath = fixture.source, .outputPath = fixture.cache,
        .compressionMode = scene::MeshletStreamPayloadCompression::Reference}, log);
    require(cooked, "Cook local-light fixture: " + log);
    return fixture;
}

RenderGraph makeLocalGraph(const LocalFixture& fixture, float nearPlane = .001f)
{
    RenderGraph graph;
    graph.setName("VirtualShadowMapLocalLights");
    graph.setViewProperties({{"temporalJitter",false},
        {"renderResolution",{{"width",kWidth},{"height",kHeight},{"adaptive",false}}}});
    graph.addNode("VisibilityBufferPass", "Raster", {{"path",fixture.source.generic_string()}, {"streamAssetPath",fixture.cache.generic_string()},
        {"autoBuildStreamAsset",false},{"maxResidentPages",64},{"maxLockedFallbackPages",64},
        {"maxActiveGroups",256},{"maxGpuPageRequests",256},{"maxTraversalWorkers",64},{"maxTraversalWorkItems",512},
        {"autoLod",false},{"lodLevel",0},{"instanceHzbCull",false},{"meshletHzbCull",false},
        {"meshletNormalConeCull",false},{"hybridRaster",false},{"enableClas",false},{"enableClusterRtx",false}});
    for (const char* name : {"Cached", "Redraw"}) {
        // Keep the fixed-resolution geometry/seam oracle and its edge margins.
        // Filter-demand and quality tests exercise receiver-matched resolution.
        // Cache invalidation and consumer additivity require fixed face quotas;
        // the demand-budget test separately exercises the omitted default.
        graph.addNode("VirtualShadowMapLightsPass", name, {{"lightCapacity",kLocalCapacity},{"physicalPageBudget",512},
            {"demandDrivenBudget",false},{"maxPagePoolLoadFactor",0},
            {"pageSize",kPageSize},{"virtualPagesPerAxis",kPagesPerAxis},{"clipmapCount",kClipmapCount},
            {"maxWorkItems",65535},{"shadowBias",.002},{"nearPlane",nearPlane},{"cacheEnabled",true},
            {"forceRedraw",std::string_view(name) == "Redraw"},{"receiverFootprint",false}});
        graph.addEdge("Raster.depth",std::string(name) + ".depth");
        graph.addEdge("Raster.rasterInfo",std::string(name) + ".rasterInfo");
        const std::string evidence = std::string(name) + "Evidence";
        graph.addNode("VSMLocalEvidencePass", evidence, {{"evidenceName",name}});
        for (const char* field : {"shadows","debug","lights","statistics"}) {
            graph.addEdge(std::string(name) + "." + field, evidence + "." + field);
        }
        graph.addEdge("Raster.depth",evidence + ".depth"); graph.addEdge("Raster.rasterInfo",evidence + ".rasterInfo");
        graph.markOutput(evidence + ".color");
    }
    return graph;
}

double triangleDistance(Point origin, Point direction, const AuthoredTriangle& triangle)
{
    const Point e1 = add(triangle.b, scale(triangle.a, -1)), e2 = add(triangle.c, scale(triangle.a, -1));
    const Point p = cross(direction, e2);
    const double determinant = dot(e1, p);
    if (std::abs(determinant) < 1e-12) { return 1e30; }
    const Point t = add(origin, scale(triangle.a, -1));
    const double u = dot(t, p) / determinant;
    const Point q = cross(t, e1);
    const double v = dot(direction, q) / determinant, distance = dot(e2, q) / determinant;
    // A ray exactly on the room's shared edge can round u+v to
    // 1.0000000000000002 for both adjacent walls. Keep that closed boundary;
    // this tolerance is in double barycentrics, not a screen-pixel exclusion.
    constexpr double kBarycentricRoundoff = 1e-12;
    return u >= -kBarycentricRoundoff && v >= -kBarycentricRoundoff &&
        u + v <= 1 + kBarycentricRoundoff && distance > 1e-7 ? distance : 1e30;
}

struct LocalHit { Point position{}, normal{}; double depth = 0; bool valid = false; };

LocalHit localCameraHit(const VisibilityBufferFrameInfo& camera, uint32_t x, uint32_t y, const LocalFixture& fixture)
{
    const Point eye = point(camera.eye), forward = normalized(add(point(camera.center),scale(eye,-1)));
    const Point right = normalized(cross(forward,point(camera.upProjection))), up = cross(right,forward);
    const bool orthographic = camera.upProjection[3] > .5f;
    const double halfHeight = orthographic ? camera.clipOrtho[2] * .5 : std::tan(camera.viewport[3] * .5);
    const Point lateral = add(scale(right,(2 * (x + .5 + camera.jitter[0]) / kWidth - 1) * camera.viewport[0] * halfHeight),
        scale(up,(1 - 2 * (y + .5 + camera.jitter[1]) / kHeight) * halfHeight));
    const Point origin = orthographic ? add(eye,lateral) : eye, direction = orthographic ? forward : add(forward,lateral);
    LocalHit result; double nearest = 1e30;
    for (const auto& triangle : fixture.triangles) {
        const double distance = triangleDistance(origin,direction,triangle);
        const Point position = add(origin,scale(direction,distance));
        const double viewZ = dot(add(position,scale(eye,-1)),forward);
        if (distance >= nearest || viewZ < camera.clipOrtho[0] || viewZ > camera.clipOrtho[1]) { continue; }
        nearest = distance; result.valid = true; result.position = position;
        result.normal = normalized(cross(add(triangle.b,scale(triangle.a,-1)),add(triangle.c,scale(triangle.a,-1))));
        const double n = camera.clipOrtho[0], f = camera.clipOrtho[1];
        result.depth = orthographic ? (f-viewZ)/(f-n) : n*(f-viewZ)/(viewZ*(f-n));
    }
    return result;
}

uint32_t pointFace(Point direction)
{
    uint32_t axis = 0;
    if (std::abs(direction[1]) > std::abs(direction[axis])) { axis = 1; }
    if (std::abs(direction[2]) > std::abs(direction[axis])) { axis = 2; }
    return axis * 2 + (direction[axis] < 0 ? 1 : 0);
}

bool localOccluded(Point receiver, const scene::PunctualLight& light, const LocalFixture& fixture, double nearPlane)
{
    const Point origin{light.position.x,light.position.y,light.position.z};
    const Point ray = add(receiver,scale(origin,-1));
    const Point lightDirection{light.direction.x,light.direction.y,light.direction.z};
    for (const auto& triangle : fixture.triangles) {
        const double t = triangleDistance(origin,ray,triangle);
        if (t >= 1 - .004 / std::sqrt(dot(ray,ray))) { continue; }
        const Point fromLight = scale(ray,t);
        const double projected = light.properties.type == "point" ?
            std::max({std::abs(fromLight[0]),std::abs(fromLight[1]),std::abs(fromLight[2])}) : dot(fromLight,normalized(lightDirection));
        if (projected >= nearPlane) { return true; }
    }
    return false;
}

uint64_t localEntryId(const VirtualShadowMapLightEntry& entry)
{
    return uint64_t(entry.stableId[0]) | (uint64_t(entry.stableId[1]) << 32);
}

const VirtualShadowMapLightEntry& localEntry(const LocalSnapshot& image, uint64_t id)
{
    for (uint32_t index = 0; index < image.header.count; ++index) {
        if (localEntryId(image.entries[index]) == id) { return image.entries[index]; }
    }
    throw std::runtime_error("Published light table lost stable identity " + std::to_string(id));
}

Json verifyLocalOracle(const LocalSnapshot& image, const LocalFixture& fixture, const scene::LightingSettings& lighting,
    const std::filesystem::path& directory, const std::string& name, double nearPlane)
{
    Json report = Json::array();
    std::vector<LocalHit> hits(kPixels);
    size_t depthMismatches = 0, visible = 0;
    Json depthErrors=Json::array();
    for (uint32_t y = 0; y < kHeight; ++y) { for (uint32_t x = 0; x < kWidth; ++x) {
        const size_t pixel = size_t(y)*kWidth+x;
        hits[pixel] = localCameraHit(image.camera,x,y,fixture);
        visible += hits[pixel].valid;
        if (std::abs(image.depth[pixel] - hits[pixel].depth) > 2e-5) {
            ++depthMismatches;
            depthErrors.push_back({{"pixel",{x,y}},{"actual",image.depth[pixel]},{"expected",hits[pixel].depth},
                {"position",hits[pixel].position}});
        }
    }}
    if (depthMismatches) {
        std::ofstream(directory/(name+"-DepthErrors.json")) << Json{{"errors",depthErrors},
            {"eye",{image.camera.eye[0],image.camera.eye[1],image.camera.eye[2]}},
            {"center",{image.camera.center[0],image.camera.center[1],image.camera.center[2]}},
            {"up",{image.camera.upProjection[0],image.camera.upProjection[1],image.camera.upProjection[2]}},
            {"viewport",{image.camera.viewport[0],image.camera.viewport[1],image.camera.viewport[2],image.camera.viewport[3]}}}.dump(2) << '\n';
    }
    require(visible > 1000 && depthMismatches == 0, name + ": actual raster depth differs from authored triangle rays: " + std::to_string(depthMismatches));
    for (const auto& light : lighting.lights) {
        const auto& entry = localEntry(image,light.stableId);
        require(entry.kind == (light.properties.type == "point" ? 2u : 1u), name + ": wrong published light kind");
        require(entry.faceCount == (entry.kind == 2 ? 6u : 1u), name + ": incomplete point-face publication");
        if (entry.status != kVirtualShadowMapLightAdmitted) { continue; }
        size_t checked=0,mismatches=0,shadowed=0,edgeExcluded=0,seamChecked=0,seamShadowed=0;
        size_t coarseChecked=0,coarseEdgeExcluded=0;
        std::set<uint32_t> faces;
        std::vector<uint8_t> actual(kPixels,255), reference(kPixels,255);
        std::vector<uint32_t> error(kPixels,rgba(0,0,0));
        const Point origin{light.position.x,light.position.y,light.position.z};
        const Point direction = normalized(Point{light.direction.x,light.direction.y,light.direction.z});
        for (size_t pixel=0; pixel<kPixels; ++pixel) {
            const auto& hit = hits[pixel]; if (!hit.valid) { continue; }
            const Point fromLight = add(hit.position,scale(origin,-1));
            const double distance = std::sqrt(dot(fromLight,fromLight));
            if (light.properties.range > 0 && distance >= light.properties.range) { continue; }
            if (entry.kind == 1 && dot(normalized(fromLight),direction) <= std::cos(light.properties.outerConeAngle) + .002) { continue; }
            const uint32_t face = entry.kind == 2 ? pointFace(fromLight) : 0;
            const double projected = entry.kind == 2 ? std::abs(fromLight[face/2]) : dot(fromLight,direction);
            if (projected <= nearPlane + .01) { continue; }
            actual[pixel] = image.shadows[entry.baseLayer+face][pixel];
            const bool blocked = localOccluded(hit.position,light,fixture,nearPlane);
            reference[pixel] = blocked ? 0 : 255;
            // Raster sample coverage differs within one texel of a geometric
            // shadow edge. Exclude only those edges using world-space rays;
            // cube-face seams themselves are never excluded.
            const Point tangent = normalized(cross(hit.normal,std::abs(hit.normal[1]) < .9 ? Point{0,1,0} : Point{1,0,0}));
            const Point bitangent = cross(hit.normal,tangent);
            const uint32_t debug=image.debug[entry.baseLayer+face][pixel];
            const bool coarse=(debug&255)<30 && ((debug>>8)&255)<30 && ((debug>>16)&255)>200;
            const double margin = coarse ? .24 : .035;
            bool edge = false;
            for (Point offset : {scale(tangent,margin),scale(tangent,-margin),scale(bitangent,margin),scale(bitangent,-margin)}) {
                edge |= localOccluded(add(hit.position,offset),light,fixture,nearPlane) != blocked;
            }
            if (edge) { ++edgeExcluded; coarseEdgeExcluded+=coarse; error[pixel]=rgba(50,50,50); continue; }
            ++checked; shadowed += blocked; faces.insert(face);
            coarseChecked+=coarse;
            std::array<double,3> magnitudes{std::abs(fromLight[0]),std::abs(fromLight[1]),std::abs(fromLight[2])};
            std::sort(magnitudes.begin(),magnitudes.end());
            const bool seam = entry.kind == 2 && magnitudes[2] - magnitudes[1] < .06;
            seamChecked += seam; seamShadowed += seam && blocked;
            const bool mismatch = actual[pixel] != reference[pixel]; mismatches += mismatch;
            error[pixel] = mismatch ? rgba(255,0,255) : seam ? rgba(0,160,255) : rgba(0,60,0);
        }
        const std::string label = name + "-" + light.name;
        saveVisibility(directory/(label+"-GPU.png"),actual); saveVisibility(directory/(label+"-CPU.png"),reference);
        saveImage(directory/(label+"-Error.png"),error);
        if (mismatches != 0) {
            for (uint32_t face=0; face<entry.faceCount; ++face) {
                saveImage(directory/(label+"-Face"+std::to_string(face)+"-Debug.png"),image.debug[entry.baseLayer+face]);
            }
        }
        report.push_back({{"light",light.name},{"stableId",light.stableId},{"checked",checked},{"shadowed",shadowed},
            {"mismatches",mismatches},{"shadowEdgeExcluded",edgeExcluded},{"coarseChecked",coarseChecked},
            {"coarseShadowEdgeExcluded",coarseEdgeExcluded},{"fineEdgeMarginMetres",.035},{"coarseEdgeMarginMetres",.24},
            {"seamChecked",seamChecked},{"seamShadowed",seamShadowed},{"faces",faces}});
        std::ofstream(directory/(name+"-Oracle.json")) << report.dump(2) << '\n';
        require(checked > 100 && mismatches == 0, label + ": light-ray oracle mismatch count " + std::to_string(mismatches));
    }
    return report;
}

LocalSnapshot compareLocalFrame(RenderGraphPreviewRenderer& preview, RenderGraph& graph, const LocalFixture& fixture,
    const scene::LightingSettings& lighting, const std::filesystem::path& directory, const std::string& name, Json& report,
    double nearPlane = .001)
{
    renderAndRequire(preview,graph,"CachedEvidence.color");
    auto cached = localSnapshot("Cached"), redraw = localSnapshot("Redraw");
    size_t mismatches = 0;
    for (uint32_t layer=0; layer<kLocalLayers; ++layer) {
        for (size_t pixel=0; pixel<kPixels; ++pixel) { mismatches += cached.shadows[layer][pixel] != redraw.shadows[layer][pixel]; }
    }
    Json frame{{"name",name},{"cacheRedrawMismatches",mismatches},{"admitted",cached.header.admittedCount},
        {"dropped",cached.header.budgetDroppedCount},{"statistics",cached.statistics}};
    report["frames"].push_back(frame);
    std::ofstream(directory/"VirtualShadowMapLocalLights.json") << report.dump(2) << '\n';
    require(mismatches == 0 && cached.depth == redraw.depth, name + ": cached local-light arrays differ from forced redraw");
    for (uint32_t index=0; index<cached.header.count; ++index) {
        const auto& entry = cached.entries[index];
        require(entry.baseLayer == index*6, name+": table layer does not match its source entry");
        if (entry.status == kVirtualShadowMapLightAdmitted) {
            for (uint32_t face=0; face<entry.faceCount; ++face) {
                require(cached.statistics[entry.baseLayer+face][27] == 1 && redraw.statistics[entry.baseLayer+face][26] == 1,
                    name+": cache/force-redraw control did not reach every admitted face");
            }
        }
    }
    report["frames"].back()["oracle"] = verifyLocalOracle(cached,fixture,lighting,directory,name,nearPlane);
    return cached;
}

void requireLocalReused(const LocalSnapshot& image, uint64_t identity, const std::string& name)
{
    const auto& entry = localEntry(image,identity);
    for (uint32_t face=0; face<entry.faceCount; ++face) {
        const auto& statistics = image.statistics[entry.baseLayer+face];
        require(statistics[16] == 0 && statistics[21] == 0, name+": stable light face redrew depth");
    }
}

void requireSharedBudget(const LocalSnapshot& image, uint32_t capacity, bool demandDriven, const std::string& phase)
{
    std::map<std::pair<uint64_t, uint32_t>, uint32_t> orderedFaces;
    for (uint32_t index = 0; index < image.header.count; ++index) {
        const auto& entry = image.entries[index];
        uint32_t lightGrant = 0;
        for (uint32_t face = 0; face < entry.faceCount; ++face) {
            const uint32_t layer = entry.baseLayer + face;
            const auto& stats = image.statistics[layer];
            const auto& budget = image.budgetFaces[layer];
            if (entry.status != kVirtualShadowMapLightAdmitted) {
                require(stats == std::array<uint32_t, 32>{} && budget == std::array<uint32_t, 8>{},
                    phase + ": unadmitted face retained statistics or a grant");
                continue;
            }
            orderedFaces[{localEntryId(entry), face}] = layer;
            require(stats[0] == stats[1] + stats[2] && stats[12] == stats[1] + 1 && stats[12] <= capacity,
                phase + ": requested/admitted/rejected grant accounting");
            require(stats[5] == 0 && stats[9] == 0, phase + ": raster work overflow or invalid coarse coverage");
            require(budget[0] == 1 && budget[1] == stats[0] && budget[2] == stats[0] &&
                budget[3] == stats[12] && budget[5] == 0 && budget[6] == stats[2],
                phase + ": diagnostics do not describe the executed current-frame request and grant");
            lightGrant += stats[12];
        }
        require(lightGrant == entry.pageBudget, phase + ": light budget differs from its face grants");
    }
    const uint32_t faceCount = uint32_t(orderedFaces.size());
    require(capacity >= faceCount, phase + ": whole-light admission exceeded coarse capacity");
    std::vector<uint32_t> targets, expectedFine(faceCount, 0);
    for (const auto& [identity, layer] : orderedFaces) {
        targets.push_back(image.statistics[layer][0]);
    }
    const uint32_t available = capacity - faceCount;
    if (demandDriven) {
        // Independent reference: hand out one page per eligible face per round.
        // This checks max-min fairness and stable-ID remainder order without
        // reproducing the GPU allocator's binary-search water-level algorithm.
        uint32_t remaining = available;
        while (remaining != 0) {
            bool progressed = false;
            for (uint32_t face = 0; face < faceCount && remaining != 0; ++face) {
                if (expectedFine[face] == targets[face]) { continue; }
                ++expectedFine[face]; --remaining; progressed = true;
            }
            if (!progressed) { break; }
        }
    } else if (faceCount != 0) {
        for (uint32_t face = 0; face < faceCount; ++face) {
            expectedFine[face] = std::min(targets[face], available / faceCount + uint32_t(face < available % faceCount));
        }
    }
    uint32_t assigned = 0, newFine = 0, reusedFine = 0, face = 0;
    for (const auto& [identity, layer] : orderedFaces) {
        const auto& stats = image.statistics[layer];
        const auto& budget = image.budgetFaces[layer];
        const uint32_t equalGrant = 1 + std::min(targets[face], available / faceCount + uint32_t(face < available % faceCount));
        require(stats[1] == expectedFine[face] && budget[4] == equalGrant,
            phase + ": GPU grant differs from independent current-demand allocation");
        assigned += stats[12]; newFine += stats[20]; reusedFine += stats[17]; ++face;
    }
    require(image.budgetHeader == std::array<uint32_t, 8>{2, uint32_t(demandDriven), faceCount, faceCount,
        capacity, assigned, newFine, reusedFine} && assigned <= capacity,
        phase + ": shared-pool header does not match executed face grants and cache work");
}

scene::PunctualLight localLight(std::string name, bool spot, Point position)
{
    scene::PunctualLight light; light.name = std::move(name);
    light.position = float3(float(position[0]),float(position[1]),float(position[2]));
    light.direction = float3(0,-1,0); light.properties.type = spot ? "spot" : "point";
    light.properties.range = 20; light.properties.intensity = 80;
    light.properties.outerConeAngle = 1.0; light.properties.innerConeAngle = .5;
    return light;
}

std::vector<float> localHDR(const RenderGraphPreviewRenderer& preview)
{
    const auto& bytes=preview.readbackBytes();
    std::vector<float> values;
    if (preview.readbackFormat()==Format::RGBA32Sfloat) {
        values.resize(bytes.size()/4); std::memcpy(values.data(),bytes.data(),bytes.size());
    } else if (preview.readbackFormat()==Format::RGBA16Sfloat) {
        for (size_t offset=0; offset<bytes.size(); offset+=2) {
            uint16_t bits; std::memcpy(&bits,bytes.data()+offset,2);
            const uint32_t exponent=(bits>>10)&31, mantissa=bits&1023;
            require(exponent!=31,"Local consumer produced nonfinite HDR");
            const float value=exponent==0 ? std::ldexp(float(mantissa),-24) : std::ldexp(float(1024+mantissa),int(exponent)-25);
            values.push_back(bits&0x8000 ? -value : value);
        }
    }
    require(values.size()==kPixels*4,"Local consumer requires full linear floating-point readback");
    require(std::all_of(values.begin(),values.end(),[](float v) { return std::isfinite(v); }),"Local consumer nonfinite HDR");
    return values;
}

Json verifyLocalConsumers(RenderGraphPreviewRenderer& preview, scene::SceneDocument& scene,
    const LocalFixture& fixture, const std::filesystem::path& directory)
{
    const auto authored=scene.lighting();
    require(authored.lights.size()==2,"Local consumer needs exactly one point and one spot");
    Json report;
    for (bool binned : {false,true}) {
        const std::string label=binned ? "Binned" : "Flat";
        activeEvidence=std::make_shared<EvidenceState>();
        auto graph=makeLocalGraph(fixture);
        graph.addNode("VisibilityBufferDeferredPass","Deferred",{{"lightingMode","realtime"},{"debugView","final"},
            {"materialBinning",binned},{"shadow.enabled",false},{"accumulate",false},{"outputLinear",true}});
        for (const char* field : {"visibility","depth","rasterInfo"}) { graph.addEdge(std::string("Raster.")+field,std::string("Deferred.")+field); }
        graph.addEdge("Cached.shadows","Deferred.virtualShadows");
        graph.addEdge("Cached.lights","Deferred.virtualShadowLights");
        graph.markOutput("Deferred.color");
        preview.setRawReadbackEnabled(true);
        std::array<std::vector<float>,7> images;
        LocalSnapshot masks;
        const char* modes[]{"AllCached","AllRedraw","AllUnshadowed","FirstOnly","SecondOnly","FirstUnshadowed","SecondUnshadowed"};
        for (uint32_t mode=0; mode<std::size(modes); ++mode) {
            auto lighting=authored;
            // Keep both lights enabled and geometrically identical, so the
            // page allocation stays fixed while isolating direct contributions.
            if (mode==3 || mode==5) { lighting.lights[1].properties.intensity=1e-10; }
            if (mode==4 || mode==6) { lighting.lights[0].properties.intensity=1e-10; }
            (void)scene.setLighting(lighting); (void)preview.setLighting(scene.lighting());
            const bool unshadowed=mode==2 || mode>=5;
            (void)graph.setNodeRuntimeProperty(graph.findNode("Cached")->id,"physicalPageBudget",unshadowed ? 0 : 512);
            (void)graph.setNodeRuntimeProperty(graph.findNode("Cached")->id,"forceRedraw",mode==1);
            renderAndRequire(preview,graph,"Deferred.color");
            images[mode]=localHDR(preview);
            if (mode==0) { masks=localSnapshot("Cached"); }
            saveImage(directory/("Consumer-"+label+"-"+modes[mode]+".png"),preview.pixels());
        }
        require(images[0]==images[1],label+": actual Deferred cache/force HDR differs");
        size_t sumErrors=0,allChanged=0;
        double maximumSumError=0;
        const double tolerance=preview.readbackFormat()==Format::RGBA16Sfloat ? .002 : 2e-5;
        for (size_t pixel=0; pixel<kPixels; ++pixel) {
            bool changed=false;
            for (uint32_t channel=0; channel<3; ++channel) {
                const size_t index=pixel*4+channel;
                const double difference=std::abs(double(images[0][index])-images[3][index]-images[4][index]);
                maximumSumError=std::max(maximumSumError,difference);
                sumErrors+=difference>tolerance*std::max(1.,std::abs(double(images[0][index])));
                changed|=std::abs(images[0][index]-images[2][index])>tolerance;
            }
            allChanged+=changed;
        }
        Json controls=Json::array();
        for (uint32_t lightIndex=0; lightIndex<2; ++lightIndex) {
            const auto& light=authored.lights[lightIndex]; const auto& entry=localEntry(masks,light.stableId);
            size_t changed=0,lit=0,leaks=0;
            for (uint32_t y=0; y<kHeight; ++y) { for (uint32_t x=0; x<kWidth; ++x) {
                const size_t pixel=size_t(y)*kWidth+x; const auto hit=localCameraHit(masks.camera,x,y,fixture);
                if (!hit.valid) { continue; }
                const Point delta=add(hit.position,Point{-light.position.x,-light.position.y,-light.position.z});
                const uint32_t face=entry.kind==2 ? pointFace(delta) : 0;
                bool different=false;
                for (uint32_t channel=0; channel<3; ++channel) {
                    const size_t index=pixel*4+channel;
                    different|=std::abs(images[3+lightIndex][index]-images[5+lightIndex][index])>
                        tolerance*std::max(1.,std::abs(double(images[5+lightIndex][index])));
                }
                if (masks.shadows[entry.baseLayer+face][pixel]==255) { ++lit; leaks+=different; }
                else { changed+=different; }
            }}
            controls.push_back({{"light",light.name},{"changedShadowedPixels",changed},{"litPixels",lit},{"changedLitPixels",leaks}});
            require(changed>50 && lit>1000 && leaks==0,label+": per-light direct visibility was absent or applied to a different light");
        }
        report[label]={{"sumErrors",sumErrors},{"maximumSumError",maximumSumError},{"allShadowChangedPixels",allChanged},{"controls",controls}};
        require(sumErrors==0 && allChanged>100,label+": overlapping local-light contributions are not additive or shadows were not consumed");

        auto reordered = authored;
        std::reverse(reordered.lights.begin(), reordered.lights.end());
        require(scene.setLighting(reordered), "Reorder consumer source slots");
        (void)preview.setLighting(scene.lighting());
        require(graph.setNodeRuntimeProperty(graph.findNode("Cached")->id, "physicalPageBudget", 512), "Restore reordered consumer budget");
        require(graph.setNodeRuntimeProperty(graph.findNode("Cached")->id, "forceRedraw", false), "Restore reordered cache");
        renderAndRequire(preview, graph, "Deferred.color");
        const auto reorderedHDR = localHDR(preview);
        const auto reorderedMasks = localSnapshot("Cached");
        for (const auto& light : authored.lights) {
            const auto& before = localEntry(masks, light.stableId);
            const auto& after = localEntry(reorderedMasks, light.stableId);
            require(before.source != after.source && before.faceCount == after.faceCount, label + ": reordered source identity was not exercised");
            for (uint32_t face = 0; face < before.faceCount; ++face) {
                require(masks.shadows[before.baseLayer + face] == reorderedMasks.shadows[after.baseLayer + face],
                    label + ": source reordering changed a stable light's shadow mask");
            }
        }
        // Reordering direct lights changes floating-point accumulation order.
        // Keep the established HDR format tolerance; stable-ID visibility above
        // remains exact, as does same-frame projection equivalence elsewhere.
        for (size_t index = 0; index < reorderedHDR.size(); ++index) {
            require(std::abs(reorderedHDR[index] - images[0][index]) <= tolerance * std::max(1., std::abs(double(images[0][index]))),
                label + ": source reordering changed Deferred lighting");
        }
        report[label]["sourceReorder"] = "Stable-ID shadow masks exact; HDR uses the existing format-dependent accumulation tolerance";

        // Keep all four source slots enabled while isolating each celestial's
        // ordinary, measurable illumination. Tiny other contributions preserve
        // table admission; they are not counted as lighting coverage.
        for (auto& light : reordered.lights) { light.properties.intensity = 1e-10; }
        require(scene.setLighting(reordered), "Isolate celestial consumer contributions");
        (void)preview.setLighting(scene.lighting());
        environment::WorldEnvironment world;
        world.sun.enabled = world.moon.enabled = true;
        world.sun.direction = float3(1, -1, 0); world.moon.direction = float3(-.6f, -1, .2f);
        for (uint32_t celestial = 0; celestial < 2; ++celestial) {
            world.sun.illuminance = celestial == 0 ? 3 : 1e-10f;
            world.moon.illuminance = celestial == 1 ? 3 : 1e-10f;
            (void)preview.setWorldEnvironment(world);
            std::array<std::vector<float>, 2> hdr;
            LocalSnapshot celestialMasks;
            for (uint32_t unshadowed = 0; unshadowed < 2; ++unshadowed) {
                require(graph.setNodeRuntimeProperty(graph.findNode("Cached")->id, "physicalPageBudget", unshadowed ? 0 : 512),
                    "Set celestial consumer budget");
                renderAndRequire(preview, graph, "Deferred.color");
                hdr[unshadowed] = localHDR(preview);
                if (!unshadowed) { celestialMasks = localSnapshot("Cached"); }
            }
            require(celestialMasks.header.count == 4 && celestialMasks.header.admittedCount == 4, label + ": mixed consumer omitted a source");
            const auto entry = std::find_if(celestialMasks.entries.begin(), celestialMasks.entries.begin() + celestialMasks.header.count,
                [&](const auto& value) { return value.source == (kCelestialLightSourceTag | celestial); });
            require(entry != celestialMasks.entries.begin() + celestialMasks.header.count && entry->kind == 0,
                label + ": celestial source lookup omitted Sun or Moon");
            size_t lit = 0, changed = 0, leaks = 0;
            for (size_t pixel = 0; pixel < kPixels; ++pixel) {
                if (celestialMasks.depth[pixel] == 0) { continue; }
                bool different = false;
                for (uint32_t channel = 0; channel < 3; ++channel) {
                    const size_t index = pixel * 4 + channel;
                    different |= std::abs(hdr[0][index] - hdr[1][index]) > tolerance * std::max(1., std::abs(double(hdr[1][index])));
                }
                if (celestialMasks.shadows[entry->baseLayer][pixel] == 255) { ++lit; leaks += different; }
                else { changed += different; }
            }
            report[label]["celestials"].push_back({{"source",celestial},{"changedShadowedPixels",changed},{"litPixels",lit},{"changedLitPixels",leaks}});
            std::ofstream(directory/"Consumers.json") << report.dump(2) << '\n';
            require(changed > 50 && lit > 1000 && leaks == 0, label + ": celestial visibility was absent or applied to another source");
        }
        world.sun.enabled = world.moon.enabled = false;
        (void)preview.setWorldEnvironment(world);
        (void)scene.setLighting(authored); (void)preview.setLighting(scene.lighting());
        std::ofstream(directory/"Consumers.json") << report.dump(2) << '\n';
    }
    (void)scene.setLighting(authored); (void)preview.setLighting(scene.lighting());
    preview.setRawReadbackEnabled(false);
    return report;
}

class VirtualShadowMapLocalLightsTest final : public RHITest {
public:
    VirtualShadowMapLocalLightsTest() { type=RHITestType::Rendering; name="virtual_shadow_map_local_lights"; }
    RHITestResult run(RHITestContext& context) override
    {
        bench::ValidationRecorder validation;
        const auto directory = std::filesystem::absolute(context.outputDirectory)/"VirtualShadowMapLocalLights";
        Json report{{"scope","P3 real raster receivers and independent authored triangle light rays"},{"passed",false},{"frames",Json::array()}};
        try {
            static const bool registered = registerRenderGraphPassType("VSMLocalEvidencePass","Test-only local VSM array readback",
                [] { return std::make_unique<VSMLocalEvidencePass>(activeEvidence); });
            require(registered,"Register local VSM evidence pass");
            std::filesystem::create_directories(directory);
            const auto floor = writeLocalFixture(directory/"Floor",false);
            const auto room = writeLocalFixture(directory/"Room",true);
            const auto nearFixture = writeLocalFixture(directory/"NearCrossing",false,true);
            auto createdSharedDevice = acquireVsmPreviewDevice(context, validation);
            require(createdSharedDevice, "Create shared VSM local-lights device");
            auto sharedDevice = std::move(*createdSharedDevice);
            for (bool metadataOnly : {false,true}) {
                const std::string mode = metadataOnly ? "Stream" : "Resident";
                for (const LocalFixture* fixture : {&floor,&room,&nearFixture}) {
                    const bool isRoom = fixture == &room, isNear = fixture == &nearFixture;
                    const std::string prefix = mode + (isRoom ? "-Room" : isNear ? "-Near" : "-Floor");
                    const auto output = directory/prefix; std::filesystem::create_directories(output);
                    scene::SceneDocument scene;
                    require(metadataOnly ? scene.loadStreamMetadata(fixture->source) : scene.load(fixture->source),"Load local VSM fixture");
                    environment::WorldEnvironment world; world.sun.enabled=false; world.moon.enabled=false;
                    RenderView view; RenderGraphPreviewRenderer preview;
                    configureCachePreview(preview,scene,view,context,validation,world,sharedDevice.get());
                    scene::LightingSettings lighting; lighting.autoExposure.enabled=false;
                    if (isRoom) { lighting.lights.push_back(localLight("Point",false,{0,0,0})); }
                    else if (isNear) { lighting.lights.push_back(localLight("NearSpot",true,{0,3,0})); }
                    else {
                        lighting.lights.push_back(localLight("Point",false,{-1,4,0}));
                        lighting.lights.push_back(localLight("Spot",true,{1,4,0}));
                    }
                    auto publishLighting = [&] {
                        require(scene.setLighting(lighting),"Publish local light edits");
                        lighting=scene.lighting();
                        (void)preview.setLighting(lighting);
                    };
                    publishLighting();
                    activeEvidence=std::make_shared<EvidenceState>();
                    const float nearPlane=isNear ? .25f : .001f;
                    auto graph=makeLocalGraph(*fixture,nearPlane);
                    LocalFixture oracleFixture=*fixture;
                    auto compare=[&](const std::string& step) {
                        validation.phase(prefix+"-"+step);
                        return compareLocalFrame(preview,graph,oracleFixture,scene.lighting(),output,prefix+"-"+step,report,nearPlane);
                    };
                    if (isRoom) {
                        uint32_t viewIndex=0; size_t seamChecked=0,seamShadowed=0;
                        auto renderView=[&](Point eye,Point target,Point up) {
                            ViewCamera camera;
                            for (uint32_t axis=0; axis<3; ++axis) { camera.eye[axis]=float(eye[axis]); camera.center[axis]=float(target[axis]); camera.up[axis]=float(up[axis]); }
                            camera.fovDegrees=65; camera.nearPlane=.05f; camera.farPlane=30;
                            (void)view.setCamera(camera);
                            const auto image=compare("View"+std::to_string(viewIndex++));
                            for (const auto& oracle : report["frames"].back()["oracle"]) {
                                seamChecked+=oracle["seamChecked"].get<size_t>(); seamShadowed+=oracle["seamShadowed"].get<size_t>();
                            }
                            if (viewIndex==1) {
                                const auto stable=compare("Stable");
                                requireLocalReused(stable,lighting.lights[0].stableId,"Room stable point");
                            }
                        };
                        for (uint32_t axis=0; axis<3; ++axis) { for (double sign : {-1.,1.}) {
                            Point eye{},target{},up{}; eye[(axis+1)%3]=3; target[axis]=6*sign; up[(axis+2)%3]=1;
                            renderView(eye,target,up);
                        }}
                        for (uint32_t first=0; first<3; ++first) { for (uint32_t second=first+1; second<3; ++second) {
                            for (double a : {-1.,1.}) { for (double b : {-1.,1.}) {
                                Point eye{},target{},up{}; const uint32_t third=3-first-second;
                                eye[third]=3; target[first]=6*a; target[second]=6*b; up[third]=1;
                                renderView(eye,target,up);
                            }}
                        }}
                        require(seamChecked>100 && seamShadowed>100,"Room fixture did not check shadowed cube seams");
                        report[prefix+"Seams"]={{"checked",seamChecked},{"shadowed",seamShadowed}};
                    } else {
                        auto initial=compare("Initial");
                        auto stable=compare("Stable");
                        for (const auto& light : lighting.lights) { requireLocalReused(stable,light.stableId,"Stable local light"); }
                        if (isNear) {
                            require(initial.statistics[localEntry(initial,lighting.lights[0].stableId).baseLayer][29]>0,
                                "Explicit local near-plane receiver limit was not counted");
                            report[prefix+"NearPlaneContract"]="Receivers inside the configured near plane are counted; casters inside it are explicitly truncated";
                            for (double angle : {1e-8,1.5707963267948966}) {
                                lighting.lights[0].properties.innerConeAngle=0;
                                lighting.lights[0].properties.outerConeAngle=angle;
                                publishLighting();
                                const auto rejected=preview.render(graph,kWidth,kHeight,"CachedEvidence.color");
                                report[prefix+"UnsupportedCones"].push_back({{"outerHalfAngle",angle},{"result",resultToString(rejected)},
                                    {"log",preview.lastLog()}});
                                require(!rejected && rejected.error()==Error::Unsupported,
                                    "Unrepresentable or 180-degree spot projection was silently clamped");
                            }
                        }
                        if (!isNear) {
                            const uint64_t pointId=lighting.lights[0].stableId,spotId=lighting.lights[1].stableId;
                            const auto originalLighting=lighting;
                            auto requireRedrawn=[&](const LocalSnapshot& image,uint64_t id,const std::string& label) {
                                const auto& entry=localEntry(image,id);
                                for (uint32_t face=0; face<entry.faceCount; ++face) {
                                    require(image.statistics[entry.baseLayer+face][21]==1,label+": changed projection retained old coarse depth");
                                }
                            };
                            for (auto& light : lighting.lights) { light.enabled = false; }
                            publishLighting();
                            require(compare("AllLightsAbsent").header.admittedCount == 0,
                                "Dormant local lights were still published as admitted");
                            lighting = originalLighting; publishLighting();
                            const auto resumed = compare("AllLightsReturned");
                            requireLocalReused(resumed, pointId, "Returning point after an empty frame");
                            requireLocalReused(resumed, spotId, "Returning spot after an empty frame");

                            for (const char* node : {"Cached", "Redraw"}) {
                                require(graph.setNodeRuntimeProperty(graph.findNode(node)->id, "maxLightCacheAge", 1),
                                    "Shorten the inactive light cache lifetime");
                            }
                            lighting.lights[1].enabled = false; publishLighting();
                            (void)compare("SpotAbsent");
                            (void)compare("SpotExpired");
                            lighting = originalLighting; publishLighting();
                            requireRedrawn(compare("ExpiredSpotReturned"), spotId, "Expired spot");
                            for (const char* node : {"Cached", "Redraw"}) {
                                require(graph.setNodeRuntimeProperty(graph.findNode(node)->id, "maxLightCacheAge",
                                    VirtualShadowMapSettings{}.maxLightCacheAge), "Restore the default inactive light cache lifetime");
                            }
                            lighting.lights[0].position.x+=.6f; publishLighting();
                            auto movedPoint=compare("PointMoved");
                            requireRedrawn(movedPoint,pointId,"Moved point"); requireLocalReused(movedPoint,spotId,"Point move preserves spot");
                            lighting=originalLighting; publishLighting();
                            auto restoredPoint=compare("PointRestored");
                            requireRedrawn(restoredPoint,pointId,"Restored point"); requireLocalReused(restoredPoint,spotId,"Point restore preserves spot");
                            lighting.lights[1].direction=float3(.18f,-1,.12f); publishLighting();
                            auto turnedSpot=compare("SpotDirection");
                            requireRedrawn(turnedSpot,spotId,"Turned spot"); requireLocalReused(turnedSpot,pointId,"Spot direction preserves point");
                            lighting.lights[1].properties.outerConeAngle=.85;
                            lighting.lights[1].properties.innerConeAngle=.4; publishLighting();
                            auto coneSpot=compare("SpotCone");
                            requireRedrawn(coneSpot,spotId,"Changed spot cone"); requireLocalReused(coneSpot,pointId,"Spot cone preserves point");
                            lighting.lights[1].properties.range=12; publishLighting();
                            auto rangedSpot=compare("SpotRange");
                            requireRedrawn(rangedSpot,spotId,"Changed spot range"); requireLocalReused(rangedSpot,pointId,"Spot range preserves point");
                            lighting=originalLighting; publishLighting();
                            auto restoredSpot=compare("SpotRestored");
                            requireRedrawn(restoredSpot,spotId,"Restored spot"); requireLocalReused(restoredSpot,pointId,"Spot restore preserves point");

                            // This fixture uses one authored mesh. Move both the
                            // receiver and blocker, and independently transform
                            // the CPU triangles; no GPU-derived geometry enters
                            // the old/new perspective dirty-bounds oracle.
                            const auto originalMatrix=scene.nodes()[0].localMatrix;
                            const Point translation{.35,0,.2};
                            float4x4 transform; transform.SetupByTranslation(float3(.35f,0,.2f));
                            require(scene.setNodeLocalMatrix(0,transform*originalMatrix),"Translate local fixture geometry");
                            for (auto& triangle : oracleFixture.triangles) {
                                triangle.a=add(triangle.a,translation); triangle.b=add(triangle.b,translation); triangle.c=add(triangle.c,translation);
                            }
                            const auto movedGeometry=compare("GeometryTranslated");
                            for (uint64_t id : {pointId,spotId}) {
                                const auto& entry=localEntry(movedGeometry,id); uint32_t invalidated=0;
                                for (uint32_t face=0; face<entry.faceCount; ++face) { invalidated+=movedGeometry.statistics[entry.baseLayer+face][18]; }
                                require(invalidated>0,"Translated local caster old/new bounds did not invalidate cached perspective pages");
                            }
                            for (const char* node : {"Cached","Redraw"}) {
                                require(graph.setNodeRuntimeProperty(graph.findNode(node)->id,"maxWorkItems",1),"Constrain local fine-page work");
                            }
                            require(scene.setNodeLocalMatrix(0,originalMatrix),"Restore geometry while fine-page work is constrained");
                            oracleFixture=*fixture;
                            auto requireOverflow=[&](const LocalSnapshot& image,bool retry) {
                                for (uint64_t id : {pointId,spotId}) {
                                    const auto& entry=localEntry(image,id); uint32_t overflow=0;
                                    for (uint32_t face=0; face<entry.faceCount; ++face) {
                                        const auto& statistics=image.statistics[entry.baseLayer+face]; overflow+=statistics[5];
                                        if (statistics[5]>0) {
                                            const auto& pixels=image.debug[entry.baseLayer+face];
                                            const auto coarse=std::count(pixels.begin(),pixels.end(),rgba(0,0,255));
                                            const auto fine=std::count_if(pixels.begin(),pixels.end(),[](uint32_t p) { return (p & 0x0000ff00u)!=0; });
                                            // stats6 counts all screen receivers before range/face
                                            // selection. Only this face's queried pixels must be coarse.
                                            require(coarse>0 && coarse==statistics[7] && fine==0,
                                                "Local fine work overflow did not query complete coarse coverage");
                                            require(!retry || statistics[21]==0,"Local overflow retry unnecessarily redrew valid coarse depth");
                                        }
                                    }
                                    require(overflow>0,"Local-light work budget fixture did not overflow");
                                }
                            };
                            requireOverflow(compare("DirtyWorkOverflow"),false);
                            requireOverflow(compare("DirtyWorkOverflowRetry"),true);
                            for (const char* node : {"Cached","Redraw"}) {
                                require(graph.setNodeRuntimeProperty(graph.findNode(node)->id,"maxWorkItems",65535),"Restore local fine-page work budget");
                            }
                            auto recovered=compare("DirtyWorkRecovered");
                            for (uint64_t id : {pointId,spotId}) {
                                const auto& entry=localEntry(recovered,id); uint32_t fineReceivers=0;
                                for (uint32_t face=0; face<entry.faceCount; ++face) {
                                    const auto& statistics=recovered.statistics[entry.baseLayer+face];
                                    require(statistics[5]==0,"Local fine work did not recover");
                                    const auto& pixels=recovered.debug[entry.baseLayer+face];
                                    fineReceivers+=uint32_t(std::count_if(pixels.begin(),pixels.end(),[](uint32_t p) { return (p & 0x0000ff00u)!=0; }));
                                }
                                require(fineReceivers>0,"Recovered local light remained entirely at coarse resolution");
                            }
                            const auto recoveredStable=compare("DirtyWorkRecoveredStable");
                            requireLocalReused(recoveredStable,pointId,"Recovered point"); requireLocalReused(recoveredStable,spotId,"Recovered spot");
                            std::swap(lighting.lights[0],lighting.lights[1]);
                            publishLighting();
                            auto reordered=compare("Reordered");
                            requireLocalReused(reordered,pointId,"Reordered point"); requireLocalReused(reordered,spotId,"Reordered spot");
                            auto clone=lighting.lights[0]; clone.name="CopiedSpot"; clone.position.x=-2;
                            lighting.lights.push_back(clone); publishLighting();
                            const uint64_t cloneId=lighting.lights.back().stableId;
                            require(cloneId!=spotId && cloneId!=pointId,"Copied light did not acquire a new runtime identity");
                            auto added=compare("CopiedLightAdded");
                            require(added.statistics[localEntry(added,cloneId).baseLayer][21]==1,"New identity inherited stale coarse cache");
                            auto addedStable=compare("CopiedLightStable");
                            requireLocalReused(addedStable,pointId,"Stable after add point"); requireLocalReused(addedStable,spotId,"Stable after add spot");
                            lighting.lights.pop_back(); publishLighting();
                            (void)compare("CopiedLightRemoved");
                            auto removedStable=compare("RemovedStable");
                            requireLocalReused(removedStable,pointId,"Stable after remove point"); requireLocalReused(removedStable,spotId,"Stable after remove spot");
                            lighting.lights[0].properties.color=float3(.2f,.6f,1); lighting.lights[0].properties.intensity*=2;
                            publishLighting();
                            auto radiometry=compare("Radiometry");
                            requireLocalReused(radiometry,pointId,"Radiometry point"); requireLocalReused(radiometry,spotId,"Radiometry spot");
                            for (uint32_t budget : {7u,6u,0u,512u}) {
                                for (const char* node : {"Cached","Redraw"}) {
                                    require(graph.setNodeRuntimeProperty(graph.findNode(node)->id,"physicalPageBudget",budget),"Change global local-light budget");
                                }
                                const auto constrained=compare("Budget"+std::to_string(budget));
                                require(constrained.header.admittedCount==(budget>=7 ? 2u : budget==6 ? 1u : 0u),"Whole-light coarse admission count mismatch");
                                require(constrained.header.budgetDroppedCount==(budget>=7 ? 0u : budget==6 ? 1u : 2u),"Budget rejection was not explicitly published");
                                if (budget==7) {
                                    require(localEntry(constrained,pointId).pageBudget==6 && localEntry(constrained,spotId).pageBudget==1,
                                        "Point coarse budget was split or an incomplete face set was admitted");
                                }
                            }
                            report[prefix+"Consumers"]=verifyLocalConsumers(preview,scene,*fixture,output);
                        }
                    }
                    requireValidPreview(validation.snapshot());
                }
            }
            activeEvidence.reset(); report["validation"]=validation.snapshot(); requireValidPreview(report["validation"]);
            report["passed"]=true;
            std::ofstream(directory/"VirtualShadowMapLocalLights.json") << report.dump(2) << '\n';
            return RHITestResult::pass("Local spot/point real-depth ray oracle, six faces/seams, stable identities, cache/redraw and whole-light budgets; PNG/JSON exported");
        } catch (const std::exception& error) {
            activeEvidence.reset(); report["error"]=error.what(); report["validation"]=validation.snapshot();
            std::ofstream(directory/"VirtualShadowMapLocalLights.json") << report.dump(2) << '\n';
            return RHITestResult::fail(error.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapLocalLightsTest);

class VirtualShadowMapDemandBudgetTest final : public RHITest
{
public:
    VirtualShadowMapDemandBudgetTest() { type = RHITestType::Rendering; name = "virtual_shadow_map_demand_budget"; }

    RHITestResult run(RHITestContext& context) override
    {
        const auto directory = std::filesystem::absolute(context.outputDirectory) / "VirtualShadowMapDemandBudget";
        Json report{{"passed", false}, {"width", kWidth}, {"height", kHeight}, {"settlingFrames", 16}, {"slackStableFrames", 10},
            {"scope", "Same-frame GPU demand and shared physical-pool grants, independent allocation/geometry and cache correctness; diagnostic only"},
            {"limits", "Resident floor fixture; point-face/seam and stream regressions remain in virtual_shadow_map_local_lights. Submission cancellation is covered separately by virtual_shadow_map_demand_feedback_lifecycle."},
            {"defaultPropertyOmitted", false}, {"defaultEquivalentFrames", 0},
            {"frames", Json::array()}, {"oracles", Json::array()}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / "VirtualShadowMapDemandBudget.json") << report.dump(2) << '\n'; };
        try {
            std::filesystem::create_directories(directory);
            static const bool registered = registerRenderGraphPassType("VSMDemandBudgetEvidencePass",
                "Test-only demand budget, memory and local shadow readback",
                [] { return std::make_unique<VSMLocalEvidencePass>(activeEvidence); });
            require(registered, "Register demand-budget evidence pass");
            const auto defaultPass = createRenderGraphPass("VirtualShadowMapLightsPass");
            require(defaultPass != nullptr, "Create default VSM lights pass");
            const auto runtimeSettings = defaultPass->runtimeSettings();
            const auto defaultSetting = std::find_if(runtimeSettings.begin(), runtimeSettings.end(),
                [](const auto& setting) { return setting.key == "demandDrivenBudget"; });
            require(defaultSetting != runtimeSettings.end() && defaultSetting->defaultValue == true,
                "Demand-driven budget is not enabled in the registered runtime setting");
            report["defaultRuntimeSetting"] = defaultSetting->defaultValue;
            const auto fixture = writeLocalFixture(directory / "Floor", false);
            scene::SceneDocument scene;
            require(scene.load(fixture.source), "Load demand-budget fixture");
            environment::WorldEnvironment world; world.sun.enabled = false; world.moon.enabled = false;
            RenderView view;
            RenderGraphPreviewRenderer preview;
            configureCachePreview(preview, scene, view, context, validation, world);
            scene::LightingSettings lighting;
            lighting.autoExposure.enabled = false;
            lighting.lights.push_back(localLight("Point", false, {-1,4,0}));
            lighting.lights.push_back(localLight("HotSpot", true, {1,4,0}));
            lighting.lights.push_back(localLight("EmptySpot", true, {100,4,0}));
            lighting.lights.back().properties.range = 1;
            const auto publish = [&] {
                require(scene.setLighting(lighting), "Publish demand-budget light edits");
                lighting = scene.lighting();
                require(preview.setLighting(lighting), "Publish demand-budget preview lighting");
            };
            publish();
            const uint64_t pointId = lighting.lights[0].stableId, hotId = lighting.lights[1].stableId,
                emptyId = lighting.lights[2].stableId;
            activeEvidence = std::make_shared<EvidenceState>();
            const auto templateGraph = makeLocalGraph(fixture);
            RenderGraph graph;
            graph.setName("VirtualShadowMapDemandBudget");
            graph.setViewProperties({{"temporalJitter",false},
                {"renderResolution",{{"width",kWidth},{"height",kHeight},{"adaptive",false}}}});
            graph.addNode("VisibilityBufferPass", "Raster", templateGraph.findNode("Raster")->properties);
            constexpr std::array arms{"Equal", "EqualRedraw", "Demand", "DemandRedraw", "Reference", "Default"};
            constexpr uint32_t pressureBudget = 64, referenceBudget = 4096;
            for (uint32_t arm = 0; arm < arms.size(); ++arm) {
                const std::string name = arms[arm], evidenceName = name + "Evidence";
                auto settings = templateGraph.findNode("Cached")->properties;
                settings["physicalPageBudget"] = referenceBudget;
                if (arm == 5) { settings.erase("demandDrivenBudget"); }
                else { settings["demandDrivenBudget"] = arm == 2 || arm == 3; }
                settings["forceRedraw"] = arm == 1 || arm == 3;
                settings["filter"] = "hard";
                settings["smrtTemporalEnabled"] = false;
                settings["smrtRayCount"] = 2;
                settings["smrtSamplesPerRay"] = 2;
                settings["smrtMaxRayLength"] = .5;
                graph.addNode("VirtualShadowMapLightsPass", name, settings);
                graph.addEdge("Raster.depth", name + ".depth");
                graph.addEdge("Raster.rasterInfo", name + ".rasterInfo");
                graph.addNode("VSMDemandBudgetEvidencePass", evidenceName,
                    {{"evidenceName",name},{"captureBudget",true}});
                for (const char* field : {"shadows", "debug", "lights", "statistics", "memory", "budgetDiagnostics", "resolutionDiagnostics"}) {
                    graph.addEdge(name + "." + field, evidenceName + "." + field);
                }
                graph.addEdge("Raster.depth", evidenceName + ".depth");
                graph.addEdge("Raster.rasterInfo", evidenceName + ".rasterInfo");
                graph.markOutput(evidenceName + ".color");
            }
            const auto omittedDefault = [&] {
                const auto* node = graph.findNode("Default");
                return !node->properties.contains("demandDrivenBudget") && !node->runtimeProperties.contains("demandDrivenBudget");
            };
            report["defaultPropertyOmitted"] = omittedDefault();
            require(omittedDefault(), "Default arm explicitly authors the demand budget property");
            uint32_t totalBudget = referenceBudget, frameIndex = 0;
            bool enabled = true;
            std::string filter = "hard";
            using Images = std::array<LocalSnapshot, arms.size()>;
            using FaceKey = std::pair<uint64_t, uint32_t>;
            using FaceState = std::map<FaceKey, std::array<uint32_t, 2>>;
            const auto faceState = [](const LocalSnapshot& image) {
                FaceState result;
                for (uint32_t index = 0; index < image.header.count; ++index) {
                    const auto& entry = image.entries[index];
                    if (entry.status != kVirtualShadowMapLightAdmitted) { continue; }
                    for (uint32_t face = 0; face < entry.faceCount; ++face) {
                        const auto& stats = image.statistics[entry.baseLayer + face];
                        result[{localEntryId(entry), face}] = {stats[12], stats[23]};
                    }
                }
                return result;
            };
            const auto totals = [](const LocalSnapshot& image) {
                std::array<uint64_t, 32> result{};
                for (const auto& face : image.statistics) {
                    for (uint32_t word = 0; word < result.size(); ++word) { result[word] += face[word]; }
                }
                return result;
            };
            const auto property = [&](const char* key, const Json& value) {
                for (const char* arm : arms) {
                    require(graph.setNodeRuntimeProperty(graph.findNode(arm)->id, key, value), "Set demand-budget property");
                }
            };
            const auto budget = [&](uint32_t value) {
                totalBudget = value;
                for (uint32_t arm = 0; arm < arms.size(); ++arm) {
                    if (arm == 4) { continue; }
                    require(graph.setNodeRuntimeProperty(graph.findNode(arms[arm])->id, "physicalPageBudget", value),
                        "Set demand-budget pressure");
                }
            };
            const auto capture = [&](const std::string& phase) {
                require(omittedDefault(), phase + ": default arm acquired an explicit demand budget property");
                validation.phase(phase);
                renderAndRequire(preview, graph, "DemandEvidence.color");
                Images images;
                Json row{{"frame", frameIndex++}, {"phase",phase}, {"filter",filter}, {"budget",totalBudget},
                    {"enabled",enabled}, {"arms",Json::object()}};
                for (uint32_t arm = 0; arm < arms.size(); ++arm) {
                    images[arm] = localSnapshot(arms[arm], true);
                    const auto& image = images[arm];
                    auto& data = row["arms"][arms[arm]];
                    data = {{"budgetHeader",image.budgetHeader}, {"memory",image.memory},
                        {"totals",totals(image)}, {"admitted",image.header.admittedCount},
                        {"dropped",image.header.budgetDroppedCount}, {"entries",Json::array()}};
                    for (uint32_t index = 0; index < image.header.count; ++index) {
                        const auto& entry = image.entries[index];
                        Json item{{"stableId",localEntryId(entry)}, {"source",entry.source}, {"kind",entry.kind},
                            {"status",entry.status}, {"pageBudget",entry.pageBudget}, {"faces",Json::array()}};
                        for (uint32_t face = 0; face < entry.faceCount; ++face) {
                            const auto layer = entry.baseLayer + face;
                            item["faces"].push_back({{"face",face}, {"statistics",image.statistics[layer]},
                                {"budget",image.budgetFaces[layer]}, {"shadowSHA256",debug::debugSha256(image.shadows[layer])}});
                        }
                        data["entries"].push_back(std::move(item));
                    }
                }
                report["frames"].push_back(std::move(row));
                auto& recorded = report["frames"].back();
                for (uint32_t arm = 0; arm < arms.size(); ++arm) {
                    const auto& image = images[arm];
                    const uint32_t limit = arm == 4 ? referenceBudget : totalBudget;
                    requireSharedBudget(image, limit, arm == 2 || arm == 3 || arm == 5, phase + "-" + arms[arm]);
                    require(image.depth == images[0].depth, phase + ": allocation policy changed primary depth");
                }
                const auto& defaultImage = images[5];
                const auto& explicitDemand = images[2];
                const bool defaultShadowExact = defaultImage.shadows == explicitDemand.shadows;
                const bool defaultStateExact = defaultImage.budgetHeader == explicitDemand.budgetHeader &&
                    defaultImage.budgetFaces == explicitDemand.budgetFaces && defaultImage.statistics == explicitDemand.statistics &&
                    defaultImage.memory == explicitDemand.memory &&
                    std::memcmp(&defaultImage.header, &explicitDemand.header, sizeof(defaultImage.header)) == 0 &&
                    std::memcmp(defaultImage.entries.data(), explicitDemand.entries.data(), sizeof(defaultImage.entries)) == 0;
                recorded["defaultShadowByteExact"] = defaultShadowExact;
                recorded["defaultStateExact"] = defaultStateExact;
                require(defaultShadowExact && defaultStateExact, phase + ": omitted default differs from explicit demand budgets");
                report["defaultEquivalentFrames"] = frameIndex;
                for (uint32_t cached : {0u, 2u}) {
                    const auto& image = images[cached];
                    const auto& redrawn = images[cached + 1];
                    require(image.shadows == redrawn.shadows, phase + ": cached and forced-redraw shadows differ");
                    for (uint32_t layer = 0; layer < kLocalLayers; ++layer) {
                        require(image.statistics[layer][12] == redrawn.statistics[layer][12],
                            phase + ": paired GPU allocators selected different grants");
                    }
                }
                for (uint32_t arm : {0u, 2u, 5u}) {
                    uint64_t differences = 0;
                    for (uint32_t layer = 0; layer < kLocalLayers; ++layer) {
                        for (size_t pixel = 0; pixel < kPixels; ++pixel) {
                            differences += images[arm].shadows[layer][pixel] != images[4].shadows[layer][pixel];
                        }
                    }
                    recorded["arms"][arms[arm]]["changedPixelsVsHighBudget"] = differences;
                }
                return images;
            };
            const auto oracle = [&](const Images& images, const std::string& phase) {
                require(filter == "hard", "Demand-budget triangle oracle requires hard shadows");
                auto oracleLighting = scene.lighting();
                std::erase_if(oracleLighting.lights, [&](const auto& light) { return light.stableId == emptyId; });
                for (uint32_t arm : {0u, 2u, 4u}) {
                    report["oracles"].push_back({{"phase",phase}, {"arm",arms[arm]},
                        {"result",verifyLocalOracle(images[arm], fixture, oracleLighting, directory,
                            phase + "-" + arms[arm], .001)}});
                }
            };
            const auto settled = [&](const std::string& phase) {
                Images images;
                for (uint32_t frame = 0; frame < 16; ++frame) { images = capture(phase + "-Settle" + std::to_string(frame)); }
                const auto stable = faceState(images[2]);
                const auto atlasBytes = images[2].memory[0], atlasPages = images[2].memory[5];
                for (uint32_t arm : {2u, 5u}) {
                    require(images[arm].budgetHeader[3] == images[arm].budgetHeader[2],
                        phase + "-" + arms[arm] + ": admitted faces did not publish current GPU demand");
                }
                for (uint32_t frame = 0; frame < 3; ++frame) {
                    images = capture(phase + "-Stable" + std::to_string(frame));
                    require(faceState(images[2]) == stable, phase + ": stable quotas or cache epochs oscillate");
                    require(images[2].budgetHeader[6] == 0 && images[2].budgetHeader[7] == totals(images[2])[1],
                        phase + ": stable demand allocated fine pages or failed to reuse admitted depth");
                    require(images[2].memory[0] == atlasBytes && images[2].memory[5] == atlasPages,
                        phase + ": stable demand changed retained atlas memory");
                    for (uint32_t arm : {0u, 2u, 4u, 5u}) {
                        for (uint32_t index = 0; index < images[arm].header.count; ++index) {
                            const auto& entry = images[arm].entries[index];
                            if (entry.status == kVirtualShadowMapLightAdmitted) {
                                requireLocalReused(images[arm], localEntryId(entry), phase + "-" + arms[arm]);
                            }
                        }
                    }
                }
                save();
                return images;
            };

            auto images = capture("SlackCold");
            require(images[2].budgetHeader[3] == 8 && images[2].shadows == images[0].shadows,
                "Cold shared demand was delayed or changed the fully admitted equal-budget image");
            require(images[2].header.admittedCount == 3 && images[2].budgetHeader[2] == 8 &&
                localEntry(images[2], pointId).faceCount == 6 && totals(images[2])[0] > 0 && totals(images[2])[2] == 0,
                "Slack fixture did not admit the complete point and spot demand");
            const auto slackState = faceState(images[2]);
            const auto slackShadows = images[2].shadows;
            const auto slackAtlasBytes = images[2].memory[0], slackAtlasPages = images[2].memory[5];
            // Both policies share the same atlas shape. When all requests fit,
            // their current grants, images and stable residency must coincide.
            for (uint32_t frame = 0; frame < 10; ++frame) {
                const std::string phase = "SlackStable" + std::to_string(frame);
                images = capture(phase);
                const bool exact = images[2].shadows == images[0].shadows && images[2].shadows == slackShadows;
                report["frames"].back()["slackEqualDemandByteExact"] = exact;
                require(images[2].budgetHeader[3] == 8 && images[2].budgetHeader[6] == 0,
                    phase + ": current demand was not published or stable pages were reallocated");
                require(faceState(images[2]) == slackState && images[2].memory[0] == slackAtlasBytes &&
                    images[2].memory[5] == slackAtlasPages, phase + ": satisfied demand changed the atlas layout or cache epochs");
                require(totals(images[2])[2] == 0 && exact, phase + ": satisfied demand changed the equal-budget image");
                for (uint64_t id : {pointId, hotId, emptyId}) { requireLocalReused(images[2], id, phase); }
                const auto& point = localEntry(images[2], pointId);
                uint32_t emptyFaces = 0, busyFaces = 0;
                for (uint32_t face = 0; face < point.faceCount; ++face) {
                    const auto& stats = images[2].statistics[point.baseLayer + face];
                    if (stats[0] == 0) { ++emptyFaces; require(stats[12] == 1, phase + ": empty point face reserved fine grants"); }
                    else { ++busyFaces; }
                }
                const auto& emptySpot = localEntry(images[2], emptyId);
                require(point.faceCount == 6 && emptyFaces > 0 && busyFaces > 0 && emptySpot.pageBudget == 1 &&
                    images[2].statistics[emptySpot.baseLayer][0] == 0,
                    phase + ": slack fixture lost its six-face imbalance or empty spot coverage");
            }
            oracle(images, "Slack");

            budget(pressureBudget);
            (void)capture("PressureTransition");
            images = settled("Pressure");
            const auto& equalEmpty = localEntry(images[0], emptyId);
            const auto& demandEmpty = localEntry(images[2], emptyId);
            require(equalEmpty.pageBudget == 1 && demandEmpty.pageBudget == 1 &&
                images[2].statistics[demandEmpty.baseLayer][0] == 0, "Empty light reserved fine-page grants");
            require(totals(images[2])[1] > totals(images[0])[1] && totals(images[2])[2] < totals(images[0])[2],
                "Hot-light fixture did not improve fine admission at the same total budget");
            const auto& demandPoint = localEntry(images[2], pointId);
            require(demandPoint.faceCount == 6, "Demand allocation split the point light");
            uint32_t emptyPointFaces = 0, busyPointFaces = 0;
            for (uint32_t face = 0; face < 6; ++face) {
                const auto& stats = images[2].statistics[demandPoint.baseLayer + face];
                if (stats[0] == 0) { ++emptyPointFaces; require(stats[12] == 1, "Empty point face retained fine pages"); }
                else { ++busyPointFaces; }
            }
            require(emptyPointFaces > 0 && busyPointFaces > 0, "Point fixture did not exercise face demand imbalance");
            require(totals(images[4])[2] == 0, "High-budget reference did not admit all fine demand");
            oracle(images, "Pressure");

            const auto beforeReorder = faceState(images[2]);
            std::reverse(lighting.lights.begin(), lighting.lights.end()); publish();
            images = capture("Reordered");
            require(faceState(images[2]) == beforeReorder, "Source-slot reordering lost stable face quota or cache identity");
            for (uint64_t id : {pointId, hotId, emptyId}) { requireLocalReused(images[2], id, "Reordered demand"); }
            oracle(images, "Reordered");

            budget(8);
            images = capture("CoarseOnlyTransition");
            require(images[2].header.admittedCount == 3, "Eight-page budget did not admit complete point and spots");
            images = settled("CoarseOnly");
            require(totals(images[2])[12] == 8 && totals(images[2])[1] == 0, "Coarse-only global budget leaked fine pages");
            oracle(images, "CoarseOnly");
            budget(0);
            images = capture("ZeroBudget");
            require(images[2].header.admittedCount == 0 && images[2].header.budgetDroppedCount == 3,
                "Zero budget did not publish whole-light rejection");
            budget(pressureBudget);
            (void)capture("BudgetRestoredTransition");
            images = settled("BudgetRestored");
            oracle(images, "BudgetRestored");

            const auto empty = [&]() -> scene::PunctualLight& {
                return *std::find_if(lighting.lights.begin(), lighting.lights.end(),
                    [&](const auto& light) { return light.stableId == emptyId; });
            };
            empty().enabled = false; publish();
            images = capture("EmptyDisabledTransition");
            require(localEntry(images[2], emptyId).status == kVirtualShadowMapLightDisabled, "Disabled light retained admission");
            (void)settled("EmptyDisabled");
            empty().enabled = true; publish();
            (void)capture("EmptyEnabledTransition");
            images = settled("EmptyEnabled");
            require(localEntry(images[2], emptyId).pageBudget == 1, "Re-enabled empty light did not reconverge");
            std::erase_if(lighting.lights, [&](const auto& light) { return light.stableId == emptyId; }); publish();
            (void)capture("EmptyRemovedTransition");
            images = settled("EmptyRemoved");
            require(images[2].header.count == 4 && images[2].header.admittedCount == 2,
                "Removed light remained in the public source-slot table");

            auto& hot = *std::find_if(lighting.lights.begin(), lighting.lights.end(),
                [&](const auto& light) { return light.stableId == hotId; });
            hot.position.x -= 1.5f; publish();
            images = capture("HotMovedTransition");
            require(images[2].statistics[localEntry(images[2], hotId).baseLayer][21] == 1,
                "Moved hot light reused stale coarse depth");
            images = settled("HotMoved");
            oracle(images, "HotMoved");

            enabled = false; property("enabled", false);
            images = capture("PassDisabled");
            require(images[2].header.admittedCount == 0 && totals(images[2])[12] == 0, "Disabled pass retained physical quotas");
            enabled = true; property("enabled", true);
            (void)capture("PassEnabledTransition");
            images = settled("PassEnabled");
            oracle(images, "PassEnabled");

            for (const char* kind : {"spot", "point"}) {
                auto& converted = *std::find_if(lighting.lights.begin(), lighting.lights.end(),
                    [&](const auto& light) { return light.stableId == pointId; });
                converted.properties.type = kind;
                // Reuse the fixture's verified spot projection for this identity
                // transition, then restore the original six-face point position.
                const auto& spotControl = *std::find_if(lighting.lights.begin(), lighting.lights.end(),
                    [&](const auto& light) { return light.stableId == hotId; });
                converted.position = std::string_view(kind) == "spot" ? spotControl.position : float3(-1,4,0);
                converted.direction = spotControl.direction;
                converted.properties.outerConeAngle = spotControl.properties.outerConeAngle;
                converted.properties.innerConeAngle = spotControl.properties.innerConeAngle;
                converted.properties.range = spotControl.properties.range;
                publish();
                const std::string phase = std::string("PointIdentityAs-") + kind;
                images = capture(phase + "-Transition");
                const auto& entry = localEntry(images[2], pointId);
                const uint32_t expectedFaces = std::string_view(kind) == "point" ? 6u : 1u;
                require(entry.faceCount == expectedFaces, phase + ": light kind did not change its full face set");
                for (uint32_t face = 0; face < entry.faceCount; ++face) {
                    require(images[2].budgetFaces[entry.baseLayer + face][0] == 1 &&
                        images[2].statistics[entry.baseLayer + face][21] == 1,
                        phase + ": converted light did not immediately publish new demand and redraw coarse depth");
                }
                images = settled(phase);
                oracle(images, phase);
            }

            filter = "pcf"; property("filter", filter); property("pcfRadius", 1.0);
            (void)capture("PCFTransition");
            images = settled("PCF");
            require(totals(images[2])[30] > 0, "PCF demand did not execute filtered queries");
            filter = "smrt"; property("filter", filter);
            for (auto& light : lighting.lights) { light.properties.sourceRadius = .05; }
            publish();
            (void)capture("SMRTTransition");
            images = settled("SMRT");
            require(totals(images[2])[30] > 0, "SMRT demand did not execute filtered queries");
            report["validation"] = validation.snapshot();
            requireValidPreview(report["validation"]);
            report["passed"] = true;
            save();
            activeEvidence.reset();
            return RHITestResult::pass("Omitted-default/explicit-demand equivalence, demand/equal cached-redraw pairs, ample-budget byte equality, independent same-frame GPU grant oracle, hot/empty lights, six point faces, stable residency, budget changes, source identity and Hard/PCF/SMRT verified");
        } catch (const std::exception& error) {
            report["error"] = error.what();
            report["validation"] = validation.snapshot();
            save();
            activeEvidence.reset();
            return RHITestResult::fail(error.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapDemandBudgetTest);

class VirtualShadowMapResolutionPressureTest final : public RHITest
{
public:
    VirtualShadowMapResolutionPressureTest() { type = RHITestType::Rendering; name = "virtual_shadow_map_resolution_pressure"; }

    RHITestResult run(RHITestContext& context) override
    {
        const auto directory = std::filesystem::absolute(context.outputDirectory) / "VirtualShadowMapResolutionPressure";
        Json report{{"passed",false}, {"frames",Json::array()}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / "ResolutionPressure.json") << report.dump(2) << '\n'; };
        try {
            static const bool registered = registerRenderGraphPassType("VSMResolutionPressureEvidencePass",
                "Test-only shared VSM pressure and receiver demand readback",
                [] { return std::make_unique<VSMLocalEvidencePass>(activeEvidence); });
            require(registered, "Register VSM pressure evidence pass");
            registerFixturePasses();
            const auto fixture = writeLocalFixture(directory / "Floor", false);
            scene::SceneDocument scene;
            require(scene.load(fixture.source), "Load pressure fixture");
            environment::WorldEnvironment world;
            world.sun.enabled = true; world.sun.direction = float3(1, -1, 0); world.sun.illuminance = 3;
            world.moon.enabled = false;
            RenderView view;
            RenderGraphPreviewRenderer preview;
            configureCachePreview(preview, scene, view, context, validation, world);
            const auto floorCamera = view.camera();
            scene::LightingSettings lighting;
            lighting.autoExposure.enabled = false;
            lighting.lights.push_back(localLight("Point", false, {-1,4,0}));
            lighting.lights.push_back(localLight("Spot", true, {1,4,0}));
            require(scene.setLighting(lighting), "Set pressure fixture lights");
            require(preview.setLighting(scene.lighting()), "Publish pressure fixture lights");
            activeEvidence = std::make_shared<EvidenceState>();
            const auto floorGraph = makeLocalGraph(fixture);
            RenderGraph graph;
            graph.setName("VirtualShadowMapResolutionPressure");
            graph.setViewProperties({{"temporalJitter",false},
                {"renderResolution",{{"width",kWidth},{"height",kHeight},{"adaptive",false}}}});
            graph.addNode("VisibilityBufferPass", "Raster", floorGraph.findNode("Raster")->properties);
            uint32_t capacity = 32;
            auto settings = floorGraph.findNode("Cached")->properties;
            settings["physicalPageBudget"] = capacity;
            settings["demandDrivenBudget"] = true;
            settings.erase("maxPagePoolLoadFactor");
            graph.addNode("VirtualShadowMapLightsPass", "VSM", settings);
            graph.addNode("VSMResolutionPressureEvidencePass", "Evidence", {{"evidenceName","Pressure"},{"captureBudget",true}});
            for (const char* field : {"shadows", "debug", "lights", "statistics", "memory", "budgetDiagnostics", "resolutionDiagnostics"}) {
                graph.addEdge(std::string("VSM.") + field, std::string("Evidence.") + field);
            }
            for (const char* node : {"VSM", "Evidence"}) {
                graph.addEdge("Raster.depth", std::string(node) + ".depth");
                graph.addEdge("Raster.rasterInfo", std::string(node) + ".rasterInfo");
            }
            graph.markOutput("Evidence.color");
            constexpr uint32_t singleCapacity = 16;
            graph.addNode("VirtualShadowMapPass", "Sun", {{"physicalPageCount",singleCapacity},{"pageSize",32},
                {"virtualPagesPerAxis",kPagesPerAxis},{"clipmapCount",kClipmapCount},{"firstClipmapExtent",kFirstExtent},
                {"receiverFootprint",true},{"shadowBias",.002},{"shadowDebug",true}});
            graph.addEdge("Raster.depth", "Sun.depth");
            graph.addEdge("Raster.rasterInfo", "Sun.rasterInfo");
            graph.addNode("VSMEvidencePass", "SunEvidence", {{"evidenceName","Sun"},{"captureResolution",true}});
            for (const char* field : {"shadow","debug","parameters","statistics","resolutionDiagnostics"}) {
                graph.addEdge(std::string("Sun.") + field, std::string("SunEvidence.") + field);
            }
            graph.addEdge("Raster.depth", "SunEvidence.rasterDepth");
            graph.addEdge("Raster.depth", "SunEvidence.receiverDepth");
            graph.addEdge("Raster.rasterInfo", "SunEvidence.rasterInfo");
            graph.markOutput("SunEvidence.color");
            struct Frame {
                std::array<uint32_t, 3> fine{}; // Directional, spot, point.
                uint32_t requested = 0;
                float bias = 0;
                uint32_t lowSamples = 0;
                uint32_t singleRequested = 0;
                float singleBias = 0;
            };
            Frame previous;
            const auto capture = [&](const std::string& phase, bool expectFeedback, bool inspectFilter = false) {
                validation.phase(phase);
                renderAndRequire(preview, graph, "Evidence.color");
                const auto image = localSnapshot("Pressure", true);
                const auto sun = snapshot(*activeEvidence, "Sun", true);
                const auto& diagnostic = image.resolution;
                Frame frame;
                frame.singleRequested = sun.statistics[0] + 1;
                frame.singleBias = std::bit_cast<float>(sun.resolution[5]);
                require(sun.resolution[0] == 1, phase + ": missing single-light pressure diagnostics");
                if (expectFeedback) {
                    require(sun.resolution[1] == 1 && sun.resolution[2] == previous.singleRequested &&
                        sun.resolution[3] == singleCapacity && std::bit_cast<float>(sun.resolution[4]) == previous.singleBias,
                        phase + ": single-light feedback did not match its own completed allocation");
                } else {
                    require(sun.resolution == std::array<uint32_t, 8>{1}, phase + ": stale single-light pressure state");
                }
                frame.bias = std::bit_cast<float>(diagnostic[5]);
                frame.lowSamples = diagnostic[6];
                require(image.header.admittedCount == 3 && image.budgetHeader[2] == 8, phase + ": incomplete mixed-light admission");
                for (uint32_t index = 0; index < image.header.count; ++index) {
                    const auto& entry = image.entries[index];
                    if (entry.status != kVirtualShadowMapLightAdmitted) { continue; }
                    for (uint32_t face = 0; face < entry.faceCount; ++face) {
                        frame.fine.at(entry.kind) += image.statistics[entry.baseLayer + face][0];
                    }
                    if (entry.kind == 0 && (phase == "Cold" || phase == "Hot5")) {
                        saveImage(directory / (phase + "-DirectionalLevels.png"), image.debug[entry.baseLayer]);
                    }
                    if (inspectFilter && entry.kind == 0) {
                        const auto& shadow = image.shadows[entry.baseLayer];
                        uint32_t lit = 0, partial = 0;
                        for (size_t pixel = 0; pixel < kPixels; ++pixel) {
                            if (image.depth[pixel] <= 0) { continue; }
                            lit += shadow[pixel] == 255;
                            partial += shadow[pixel] > 0 && shadow[pixel] < 255;
                        }
                        require(lit > 0 && partial > 0, phase + ": filter produced no lit receivers or no partial visibility");
                        saveVisibility(directory / (phase + "-SunShadow.png"), shadow);
                    }
                }
                frame.requested = image.budgetHeader[2] + frame.fine[0] + frame.fine[1] + frame.fine[2];
                report["frames"].push_back({{"phase",phase},{"fineRequestsByKind",frame.fine},{"requested",frame.requested},
                    {"granted",image.budgetHeader[5]},{"feedback",diagnostic},{"appliedBias",frame.bias},
                    {"singleRequested",frame.singleRequested},{"singleFeedback",sun.resolution},{"singleAppliedBias",frame.singleBias}});
                if (phase == "Hot5") {
                    require(std::ranges::find(sun.shadow, 0) != sun.shadow.end() && std::ranges::find(sun.shadow, 255) != sun.shadow.end(),
                        "Single-light pressure frame did not contain both shadowed and lit pixels");
                    saveVisibility(directory / "SingleSun-Shadow.png", sun.shadow);
                }
                require(diagnostic[0] == 1 && std::isfinite(frame.bias) && frame.bias >= 0 && frame.bias <= 2,
                    phase + ": invalid pressure diagnostics or out-of-range bias");
                if (expectFeedback) {
                    require(diagnostic[1] == 1 && diagnostic[2] == previous.requested && diagnostic[3] == capacity &&
                        std::bit_cast<float>(diagnostic[4]) == previous.bias,
                        phase + ": feedback does not describe the completed allocation at its recording bias");
                    const float load = float(previous.requested) / float(capacity);
                    const float targetLoad = .85f * VirtualShadowMapResolutionController::kRecoveryLoadScale;
                    float target = load > 0 ? std::max(0.f, previous.bias + std::log2(load / targetLoad)) : 0.f;
                    float expected = previous.bias;
                    if (load > .85f) {
                        target = std::max(previous.bias, target);
                        expected = std::lerp(previous.bias, target, .5f);
                    } else if (load <= targetLoad && frame.lowSamples > 10) {
                        target = std::min(previous.bias, target);
                        const float next = std::lerp(previous.bias, target, .1f);
                        expected = std::abs(next - target) < VirtualShadowMapResolutionController::kBiasSnapEpsilon ? target : next;
                    }
                    expected = std::clamp(expected, 0.f, 2.f);
                    require(std::abs(frame.bias - expected) < 1e-5f, phase + ": applied bias differs from the pressure response");
                } else {
                    require(diagnostic[1] == 0, phase + ": cold or disabled controller consumed a sample");
                }
                previous = frame;
                return frame;
            };
            const auto cold = capture("Cold", false);
            require(cold.bias == 0 && cold.requested > capacity, "Cold fixture did not overcommit the shared pool");
            Frame hot;
            for (uint32_t index = 0; index < 6; ++index) { hot = capture("Hot" + std::to_string(index), true); }
            require(hot.bias > 1 && hot.lowSamples == 0, "Sustained pressure did not coarsen shadow resolution");
            require(cold.singleRequested > singleCapacity && hot.singleBias > 0 && hot.singleRequested < cold.singleRequested,
                "Standalone pool pressure did not reduce footprint-matched directional requests");
            for (size_t kind = 0; kind < hot.fine.size(); ++kind) {
                require(hot.fine[kind] < cold.fine[kind], "Resolution bias did not reduce fine demand for light kind " + std::to_string(kind));
            }
            auto skyCamera = floorCamera;
            skyCamera.center = {0,10,12};
            require(view.setCamera(skyCamera), "Rotate camera away from pressure receivers");
            const auto sky = capture("Sky", true);
            require(sky.requested == 8 && sky.lowSamples == 0, "Sky view must request only the admitted coarse pages");
            for (uint32_t count = 1; count <= 11; ++count) {
                const auto recovering = capture("Low" + std::to_string(count), true);
                require(recovering.lowSamples == count, "Recovery delay did not count completed low-pressure samples");
                if (count <= 10) { require(recovering.bias == sky.bias, "Resolution recovered before the ten-sample hold ended"); }
                else { require(recovering.bias < sky.bias, "Resolution did not recover after the ten-sample hold"); }
            }
            require(graph.setNodeRuntimeProperty(graph.findNode("VSM")->id, "maxPagePoolLoadFactor", 0), "Disable pressure feedback");
            require(graph.setNodeRuntimeProperty(graph.findNode("Sun")->id, "maxResolutionLodBias", 0), "Disable standalone pressure bias");
            require(view.setCamera(floorCamera), "Restore floor receivers");
            for (uint32_t index = 0; index < 2; ++index) {
                const auto fixed = capture("Disabled" + std::to_string(index), false);
                require(fixed.bias == 0 && fixed.fine == cold.fine, "Disabled feedback did not restore full-resolution demand");
                require(fixed.singleRequested == cold.singleRequested, "Disabled standalone bias did not restore receiver demand");
            }
            require(graph.setNodeRuntimeProperty(graph.findNode("VSM")->id, "maxPagePoolLoadFactor", .85), "Re-enable pool feedback");
            require(graph.setNodeRuntimeProperty(graph.findNode("Sun")->id, "maxResolutionLodBias", 2), "Re-enable standalone bias");
            capacity = (cold.requested + 1) / 2;
            require(graph.setNodeRuntimeProperty(graph.findNode("VSM")->id, "physicalPageBudget", capacity), "Set moderate pressure budget");
            const auto restarted = capture("Restart", false);
            require(restarted.bias == 0 && restarted.singleRequested == cold.singleRequested, "Re-enabled pressure started with stale feedback");
            bool reducedDemand = false;
            for (uint32_t index = 0; index < 4; ++index) {
                const auto moderate = capture("Moderate" + std::to_string(index), true);
                if (index == 0) {
                    require(moderate.bias > 0 && moderate.bias < 2, "Moderate pressure did not produce an unsaturated bias");
                }
                reducedDemand |= moderate.requested < restarted.requested;
            }
            require(reducedDemand, "Moderate pressure did not reduce actual page requests");
            world.sun.angularRadius = .06f;
            require(preview.setWorldEnvironment(world), "Set finite sun radius for filtered pressure");
            lighting = scene.lighting();
            for (auto& light : lighting.lights) { light.properties.sourceRadius = .2f; }
            require(scene.setLighting(lighting), "Set local source radii for filtered pressure");
            require(preview.setLighting(scene.lighting()), "Publish filtered pressure lights");
            const auto poolNode = graph.findNode("VSM")->id;
            capacity = 32;
            require(graph.setNodeRuntimeProperty(poolNode, "physicalPageBudget", capacity), "Restore high filter pressure");
            require(graph.setNodeRuntimeProperty(poolNode, "smrtTemporalEnabled", false), "Fix SMRT ray phases");
            require(graph.setNodeRuntimeProperty(poolNode, "smrtRayCount", 4), "Set SMRT ray count");
            require(graph.setNodeRuntimeProperty(poolNode, "smrtSamplesPerRay", 8), "Set SMRT samples per ray");
            for (const std::string filter : {"pcf", "smrt"}) {
                require(graph.setNodeRuntimeProperty(poolNode, "filter", filter), "Set pressure filter");
                require(graph.setNodeRuntimeProperty(poolNode, "maxPagePoolLoadFactor", 0), "Disable filtered pool feedback");
                require(graph.setNodeRuntimeProperty(graph.findNode("Sun")->id, "maxResolutionLodBias", 0), "Reset standalone feedback");
                const auto fixed = capture(filter + "-Fixed", false, true);
                require(graph.setNodeRuntimeProperty(poolNode, "maxPagePoolLoadFactor", .85), "Enable filtered pool feedback");
                require(graph.setNodeRuntimeProperty(graph.findNode("Sun")->id, "maxResolutionLodBias", 2), "Restart standalone feedback");
                const auto initial = capture(filter + "-Cold", false);
                const auto adjusted = capture(filter + "-Pressure", true, true);
                require(fixed.bias == 0 && initial.fine == fixed.fine && adjusted.bias > 0 && adjusted.requested < fixed.requested,
                    filter + ": feedback did not reduce fine page demand at the same filter and source sizes");
            }
            report["validation"] = validation.snapshot();
            requireValidPreview(report["validation"]);
            report["passed"] = true;
            save();
            activeEvidence.reset();
            return RHITestResult::pass("Shared-pool pressure reduced directional, spot and point requests; low pressure held then restored resolution");
        } catch (const std::exception& error) {
            report["error"] = error.what(); report["validation"] = validation.snapshot();
            save();
            activeEvidence.reset();
            return RHITestResult::fail(error.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapResolutionPressureTest);

class VSMRasterBudgetEvidencePass final : public UnsafePass
{
public:
    explicit VSMRasterBudgetEvidencePass(std::shared_ptr<EvidenceState> state) : state_(std::move(state)) {}

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        for (const char* field : {"resolutionDiagnostics", "rasterResolutionDiagnostics"}) {
            reflection.addBufferInput(field).buffer(kResolutionDiagnosticSize).transferRead();
        }
        reflection.addBufferOutput("data").buffer(2 * kResolutionDiagnosticSize).transferWrite().hostReadback();
        return reflection;
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        auto* buffer = context.outputBuffer("data").buffer();
        state_->namedReadbacks[context.properties().at("evidenceName").get<std::string>()] = buffer;
        uint64_t offset = 0;
        for (const char* field : {"resolutionDiagnostics", "rasterResolutionDiagnostics"}) {
            auto source = context.inputBuffer(field).buffer()->slice({0, kResolutionDiagnosticSize});
            auto destination = buffer->slice({offset, kResolutionDiagnosticSize});
            if (!source) { return std::unexpected(source.error()); }
            if (!destination) { return std::unexpected(destination.error()); }
            if (auto result = context.commandBuffer().copyBuffer(*source, *destination); !result) { return result; }
            offset += kResolutionDiagnosticSize;
        }
        return {};
    }

private:
    std::shared_ptr<EvidenceState> state_;
};

class VirtualShadowMapRasterBudgetFeedbackTest final : public RHITest
{
public:
    VirtualShadowMapRasterBudgetFeedbackTest() { type = RHITestType::Rendering; name = "virtual_shadow_map_raster_budget_feedback"; }

    RHITestResult run(RHITestContext& context) override
    {
        const auto directory = std::filesystem::absolute(context.outputDirectory) / "VirtualShadowMapRasterBudgetFeedback";
        Json report{{"passed", false}, {"frames", Json::array()}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / "RasterBudgetFeedback.json") << report.dump(2) << '\n'; };
        try {
            static const bool registered = registerRenderGraphPassType("VSMRasterBudgetEvidencePass",
                "Test-only VSM raster and page budget readback",
                [] { return std::make_unique<VSMRasterBudgetEvidencePass>(activeEvidence); });
            require(registered, "Register raster budget evidence pass");
            const auto fixture = writeLocalFixture(directory / "Floor", false);
            scene::SceneDocument scene;
            require(scene.load(fixture.source), "Load raster budget fixture");
            environment::WorldEnvironment world;
            world.sun.enabled = true; world.sun.direction = float3(1, -1, 0); world.sun.illuminance = 3;
            world.moon.enabled = false;
            RenderView view;
            RenderGraphPreviewRenderer preview;
            configureCachePreview(preview, scene, view, context, validation, world);
            auto lighting = scene.lighting();
            lighting.lights.push_back(localLight("Spot", true, {1, 4, 0}));
            require(scene.setLighting(lighting) && preview.setLighting(scene.lighting()), "Publish raster budget spot light");

            activeEvidence = std::make_shared<EvidenceState>();
            const auto floorGraph = makeLocalGraph(fixture);
            RenderGraph graph;
            graph.setName("VirtualShadowMapRasterBudgetFeedback");
            graph.setViewProperties({{"temporalJitter", false},
                {"renderResolution", {{"width", kWidth}, {"height", kHeight}, {"adaptive", false}}}});
            graph.addNode("VisibilityBufferPass", "Raster", floorGraph.findNode("Raster")->properties);
            auto sharedSettings = floorGraph.findNode("Cached")->properties;
            constexpr float maxBias = 2.f, rasterBudget = 1e-6f, loadFactor = .85f;
            sharedSettings["physicalPageBudget"] = 32;
            sharedSettings["forceRedraw"] = true;
            sharedSettings["receiverFootprint"] = true;
            sharedSettings["rasterTimeBudgetMs"] = rasterBudget;
            graph.addNode("VirtualShadowMapLightsPass", "Shared", sharedSettings);
            graph.addNode("VirtualShadowMapPass", "Sun", {{"physicalPageCount", 16}, {"pageSize", 32},
                {"virtualPagesPerAxis", kPagesPerAxis}, {"clipmapCount", kClipmapCount}, {"firstClipmapExtent", kFirstExtent},
                {"cacheEnabled", true}, {"forceRedraw", true}, {"receiverFootprint", true}, {"maxPagePoolLoadFactor", 0},
                {"rasterTimeBudgetMs", rasterBudget}});
            constexpr std::array names{"Shared", "Sun"};
            for (const char* name : names) {
                const std::string pass{name}, evidence = pass + "Budget";
                graph.addNode("VSMRasterBudgetEvidencePass", evidence, {{"evidenceName", name}});
                graph.addEdge("Raster.depth", pass + ".depth");
                graph.addEdge("Raster.rasterInfo", pass + ".rasterInfo");
                graph.addEdge(pass + ".resolutionDiagnostics", evidence + ".resolutionDiagnostics");
                graph.addEdge(pass + ".rasterResolutionDiagnostics", evidence + ".rasterResolutionDiagnostics");
                graph.markOutput(evidence + ".data");
            }
            graph.markOutput("Sun.shadow");
            preview.setRawReadbackEnabled(true);

            struct Diagnostics {
                std::array<uint32_t, 8> page;
                std::array<uint32_t, 8> raster;
            };
            const auto property = [&](const char* key, const Json& value) {
                for (const char* name : names) {
                    require(graph.setNodeRuntimeProperty(graph.findNode(name)->id, key, value), "Set raster budget property");
                }
            };
            const auto capture = [&](const char* phase) {
                validation.phase(phase);
                renderAndRequire(preview, graph, "Sun.shadow");
                std::array<Diagnostics, names.size()> frame{};
                auto& row = report["frames"].emplace_back(Json{{"phase", phase}});
                for (size_t i = 0; i < names.size(); ++i) {
                    auto* buffer = activeEvidence->namedReadbacks.at(names[i]);
                    buffer->invalidate();
                    const auto* mapped = static_cast<const std::byte*>(buffer->map());
                    require(mapped != nullptr, "Map raster budget diagnostics");
                    std::memcpy(frame[i].page.data(), mapped, kResolutionDiagnosticSize);
                    std::memcpy(frame[i].raster.data(), mapped + kResolutionDiagnosticSize, kResolutionDiagnosticSize);
                    buffer->unmap();
                    row[names[i]] = {{"page", frame[i].page}, {"raster", frame[i].raster},
                        {"sampledMs", std::bit_cast<float>(frame[i].raster[3])}};
                }
                save();
                return frame;
            };
            const auto expectCold = [&](const auto& frame) {
                for (const auto& [page, raster] : frame) {
                    require(page[5] == 0 && raster[0] == 1 && raster[1] == 1 && raster[2] == 0 &&
                        raster[5] == 0 && std::bit_cast<float>(raster[7]) == rasterBudget,
                        "Cold raster budget used an unavailable timing sample");
                }
            };
            const auto expectFirstSample = [&](const Diagnostics& sample) {
                const auto& raster = sample.raster;
                const float milliseconds = std::bit_cast<float>(raster[3]);
                require(raster[1] == 1 && raster[2] == 1 && std::isfinite(milliseconds) && milliseconds > 0.f &&
                    raster[4] == 0, "Production raster feedback did not receive timing and bias from the first submitted frame");
                const float expected = milliseconds > rasterBudget ? .5f *
                    std::clamp(std::log2(milliseconds / (.95f * rasterBudget)), 0.f, maxBias) : 0.f;
                const float rasterBias = std::bit_cast<float>(raster[5]);
                require(std::abs(rasterBias - expected) < 1e-5f, "Raster response differs from the measured sample");
                return rasterBias;
            };

            const auto cold = capture("RasterCold");
            auto& device = *preview.subsystemHost()->device();
            if (!device.capabilities().timestampQueries || device.getQueue(QueueType::Graphics)->timestampValidBits() == 0) {
                activeEvidence.reset();
                return RHITestResult::skip("Raster budget feedback requires graphics timestamps");
            }
            expectCold(cold);
            for (const auto& sample : capture("RasterOnly")) {
                const float rasterBias = expectFirstSample(sample);
                require(sample.page[1] == 0 && std::bit_cast<float>(sample.page[5]) == rasterBias,
                    "Raster-only bias was not applied when pool feedback was disabled");
            }

            property("maxResolutionLodBias", 0);
            (void)capture("Reset");
            require(graph.setNodeRuntimeProperty(graph.findNode("Shared")->id, "batchBuildRaster", false),
                "Measure separate raster intervals for the shared pool's serial faces");
            property("maxResolutionLodBias", maxBias);
            property("maxPagePoolLoadFactor", loadFactor);
            expectCold(capture("CombinedCold"));
            for (const auto& sample : capture("Combined")) {
                const float rasterBias = expectFirstSample(sample);
                const auto& page = sample.page;
                require(page[1] == 1 && page[3] != 0 && page[4] == 0,
                    "Pool and raster feedback did not both observe the cold submitted frame");
                const float load = float(page[2]) / float(page[3]);
                require(load > loadFactor, "Mixed budget fixture did not exercise page pressure");
                const float pageBias = std::clamp(.5f * std::log2(load / loadFactor), 0.f, maxBias);
                require(std::abs(std::bit_cast<float>(page[5]) - std::max(pageBias, rasterBias)) < 1e-5f,
                    "Effective bias must be the higher of page pressure and raster cost");
            }
            property("rasterTimeBudgetMs", 0);
            for (const auto& [page, raster] : capture("RasterDisabled")) {
                require(raster[1] == 0 && raster[2] == 0 && raster[5] == 0 &&
                    page[1] == 1 && std::bit_cast<float>(page[5]) > 0.f,
                    "Disabling raster feedback also changed available page feedback");
            }
            const auto& shadow = preview.readbackBytes();
            require(preview.readbackFormat() == Format::R8Unorm && shadow.size() == kPixels &&
                std::ranges::find(shadow, std::byte{0}) != shadow.end() &&
                std::ranges::find(shadow, std::byte{255}) != shadow.end(), "Raster budget fixture lost visible shadows");
            const auto* pixels = reinterpret_cast<const uint8_t*>(shadow.data());
            saveVisibility(directory / "SunShadow.png", std::vector<uint8_t>(pixels, pixels + kPixels));
            report["validation"] = validation.snapshot();
            requireValidPreview(report["validation"]);
            report["passed"] = true;
            save();
            activeEvidence.reset();
            return RHITestResult::pass("Shared and standalone raster timings drive receiver bias alongside page pressure");
        } catch (const std::exception& error) {
            report["error"] = error.what(); report["validation"] = validation.snapshot();
            save(); activeEvidence.reset();
            return RHITestResult::fail(error.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapRasterBudgetFeedbackTest);

class VirtualShadowMapDemandFeedbackLifecycleTest final : public RHITest
{
public:
    VirtualShadowMapDemandFeedbackLifecycleTest()
    {
        type = RHITestType::Rendering;
        name = "virtual_shadow_map_demand_feedback_lifecycle";
    }

    RHITestResult run(RHITestContext& context) override
    {
        const auto directory = std::filesystem::absolute(context.outputDirectory) / "VirtualShadowMapDemandFeedbackLifecycle";
        Json report{{"passed",false}, {"scope","Shared-pool allocation and publication follow the accepted command transaction; successful retries publish current demand immediately"},
            {"primingFrames",2},
            {"limits","Equal-mode submissions initialize graph resources before cancellation. This covers a whole unsubmitted allocation/publication batch and an unrelated accepted prefix with cancelled tail; arbitrary intra-VSM segmentation and cold graph-layout rollback remain outside this test."},
            {"cases",Json::array()}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / "VirtualShadowMapDemandFeedbackLifecycle.json") << report.dump(2) << '\n'; };
        try {
            std::filesystem::create_directories(directory);
            static const bool registered = registerRenderGraphPassType("VSMFeedbackLifetimeEvidencePass",
                "Test-only external-command shared VSM allocation readback",
                [] { return std::make_unique<VSMLocalEvidencePass>(activeEvidence); });
            require(registered, "Register feedback-lifetime evidence pass");
            registerBuiltInRenderGraphPasses();
            std::unique_ptr<Device> device;
            require(createDevice({.applicationName = "VSM demand feedback lifecycle",
                .enableValidation = context.enableValidation, .enableSynchronizationValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true, .enableShaderObject = true, .enableMeshShader = true,
                .enableTaskShader = true, .enableTaskShaderSubgroupBallot = true, .enableGeometryShader = true,
                .enableSubgroupSizeControl = true, .enableComputeFullSubgroups = true, .preferredTaskSubgroupSize = 32,
                .validationSink = validation.sink(), .enableAsyncCompute = true, .enableAftermath = false})
                .transform([&](auto value) { device = std::move(value); }), "Create feedback-lifetime device");
            const auto fixture = writeLocalFixture(directory / "Floor", false);
            scene::SceneDocument scene;
            require(scene.load(fixture.source), "Load feedback-lifetime fixture");
            environment::WorldEnvironment world;
            world.sun.enabled = false; world.moon.enabled = false;
            // SceneDocument returns false for an unchanged, already valid value.
            (void)scene.setWorldEnvironment(world);
            require(scene.worldEnvironment() == world, "Disable feedback-lifetime celestials");
            scene::LightingSettings lighting;
            lighting.autoExposure.enabled = false;
            lighting.lights.push_back(localLight("Point", false, {-1,4,0}));
            require(scene.setLighting(lighting), "Set feedback-lifetime point light");
            const auto templateGraph = makeLocalGraph(fixture);
            for (uint32_t cancellation : {1u, 2u}) {
                const std::string label = cancellation == 1 ? "UnsubmittedWholeFrame" : "AcceptedPrefixCancelledTail";
                validation.phase(label);
                if (device->getQueue(QueueType::Graphics)->timestampValidBits() != 0) {
                    CacheCommands timingCommands(*device);
                    VirtualShadowMapRasterFeedback timing;
                    const auto recordTiming = [&](uint32_t cancelMode, float appliedBias) {
                        timingCommands.begin();
                        require(timing.prepare(*device, *timingCommands.commands, 1, appliedBias), "Prepare raster feedback queries");
                        require(timing.timestamp(*timingCommands.commands), "Write raster begin query");
                        require(timing.timestamp(*timingCommands.commands), "Write raster end query");
                        const auto pending = timing.poll();
                        require(pending && !pending->has_value(), "Unsubmitted raster timing was consumed");
                        timingCommands.finish(cancelMode);
                    };
                    recordTiming(cancellation, 2.f);
                    const auto cancelled = timing.poll();
                    require(cancelled && !cancelled->has_value(), label + ": consumed a cancelled raster measurement");
                    recordTiming(0, 0.5f);
                    const auto accepted = timing.poll();
                    require(accepted && accepted->has_value() && (**accepted).appliedBias == 0.5f && (**accepted).milliseconds >= 0,
                        label + ": did not consume the next submitted raster measurement");
                    const auto repeated = timing.poll();
                    require(repeated && !repeated->has_value(), label + ": consumed the same raster measurement twice");
                }
                activeEvidence = std::make_shared<EvidenceState>();
                RenderGraph graph;
                graph.setName("VirtualShadowMapDemandFeedbackLifecycle");
                graph.setViewProperties({{"temporalJitter",false},
                    {"renderResolution",{{"width",kWidth},{"height",kHeight},{"adaptive",false}}}});
                graph.addNode("VisibilityBufferPass", "Raster", templateGraph.findNode("Raster")->properties);
                auto settings = templateGraph.findNode("Cached")->properties;
                settings["physicalPageBudget"] = 64;
                settings["demandDrivenBudget"] = false;
                graph.addNode("VirtualShadowMapLightsPass", "Demand", settings);
                graph.addEdge("Raster.depth", "Demand.depth");
                graph.addEdge("Raster.rasterInfo", "Demand.rasterInfo");
                graph.addNode("VSMFeedbackLifetimeEvidencePass", "Evidence", {{"evidenceName","Demand"},{"captureBudget",true}});
                for (const char* field : {"shadows", "debug", "lights", "statistics", "memory", "budgetDiagnostics", "resolutionDiagnostics"}) {
                    graph.addEdge(std::string("Demand.") + field, std::string("Evidence.") + field);
                }
                graph.addEdge("Raster.depth", "Evidence.depth");
                graph.addEdge("Raster.rasterInfo", "Evidence.rasterInfo");
                graph.markOutput("Evidence.color");
                RenderView view;
                require(view.setRenderResolution(kWidth, kHeight), "Set feedback-lifetime extent");
                require(view.setCamera({.eye = {0,4,6}, .center = {0,0,0}, .fovDegrees = 50,
                    .nearPlane = .1f, .farPlane = 100, .orthoHeight = 7}), "Set feedback-lifetime camera");
                // Binding a SceneDocument does not publish its virtual lights
                // into RenderWorld; the preview's setLighting normally owns it.
                RenderWorld renderWorld;
                renderWorld.setScene(&scene);
                require(renderWorld.setLighting(scene.lighting()), "Publish feedback-lifetime world light");
                renderWorld.setEnvironment({.enabled = false});
                RenderGraphExecutor executor;
                executor.bindRenderView(&view);
                executor.bindRenderWorld(&renderWorld);
                executor.bindRuntimeScene(&scene);
                std::string log;
                require(executor.compile(*device, graph, kWidth, kHeight, log), "Compile feedback-lifetime graph: " + log);
                graph.clearDirty();
                // The whole real graph, including allocation and publication, goes in
                // the tail. Only an unrelated empty command is ever accepted in
                // the partial case. Its completed aggregate frame is not proof
                // that the shared pool's recorded state reached the GPU.
                CacheCommands gpu(*device);
                const auto record = [&](uint32_t cancelMode) {
                    gpu.begin();
                    require(executor.execute(*gpu.commands), "Record feedback-lifetime graph");
                    gpu.finish(cancelMode);
                };
                report["cases"].push_back({{"name",label}, {"priming",Json::array()}, {"frames",Json::array()}});
                auto& output = report["cases"].back();
                const auto appendImage = [&](const LocalSnapshot& image, Json& rows, uint32_t index) {
                    uint64_t requested = 0, receivers = 0;
                    for (const auto& stats : image.statistics) { requested += stats[0]; receivers += stats[6]; }
                    rows.push_back({{"index",index}, {"admittedLights",image.header.admittedCount},
                        {"budgetHeader",image.budgetHeader}, {"budgetFaces",image.budgetFaces},
                        {"statistics",image.statistics}, {"memory",image.memory},
                        {"requestedFine",requested}, {"receiverCount",receivers}});
                    save();
                    require(image.header.admittedCount == 1 && image.budgetHeader[2] == 6,
                        label + ": real point-light six-face path was not executed");
                    require(requested > 0 && receivers > 0, label + ": cancellation case had no real receiver demand");
                    const auto& entry = localEntry(image, scene.lighting().lights.front().stableId);
                    for (uint32_t face = 0; face < entry.faceCount; ++face) {
                        require(image.budgetFaces[entry.baseLayer + face][7] == uint32_t(gpu.index - 1),
                            label + ": successful publication used an earlier or cancelled frame's demand");
                    }
                };
                // A completed Equal frame establishes image layouts and scene
                // uploads. Both policies already publish current demand on GPU.
                // Recompiling after cancellation would discard the pass state
                // whose submission transaction this test needs to exercise.
                LocalSnapshot primed;
                for (uint32_t prime = 0; prime < 2; ++prime) {
                    validation.phase(label + "-EqualPrime" + std::to_string(prime));
                    record(0);
                    const auto image = localSnapshot("Demand", true);
                    appendImage(image, output["priming"], prime);
                    requireSharedBudget(image, 64, false, label + "-Prime");
                    primed = image;
                }
                require(graph.setNodeRuntimeProperty(graph.findNode("Demand")->id, "demandDrivenBudget", true),
                    "Enable demand allocation after graph initialization");
                require(executor.syncRuntimeProperties(graph), "Synchronize allocation policy without recompiling the pass");
                validation.phase(label + "-CancelledFirstDemand");
                record(cancellation);
                const bool aggregateSubmitted = gpu.frame.completion().isSubmitted();
                const bool aggregateCancelled = gpu.frame.completion().isCancelled();
                require(cancellation == 2 ? aggregateSubmitted && !aggregateCancelled : !aggregateSubmitted && aggregateCancelled,
                    label + ": cancellation did not establish the intended aggregate completion state");
                output["aggregateSubmitted"] = aggregateSubmitted;
                output["aggregateCancelled"] = aggregateCancelled;
                const auto cancelled = localSnapshot("Demand", true);
                const bool cancelledOutputUnchanged = cancelled.budgetHeader == primed.budgetHeader &&
                    cancelled.budgetFaces == primed.budgetFaces && cancelled.statistics == primed.statistics &&
                    cancelled.shadows == primed.shadows && cancelled.depth == primed.depth &&
                    std::memcmp(&cancelled.header, &primed.header, sizeof(primed.header)) == 0 &&
                    std::memcmp(cancelled.entries.data(), primed.entries.data(), sizeof(primed.entries)) == 0;
                output["cancelledOutputUnchanged"] = cancelledOutputUnchanged;
                require(cancelledOutputUnchanged, label + ": unsubmitted allocation/publication changed completed output");
                LocalSnapshot firstRetry;
                for (uint32_t retry = 0; retry < 2; ++retry) {
                    validation.phase(label + "-Retry" + std::to_string(retry));
                    record(0);
                    const auto image = localSnapshot("Demand", true);
                    appendImage(image, output["frames"], retry);
                    requireSharedBudget(image, 64, true, label + "-Retry" + std::to_string(retry));
                    output["frames"].back()["oracle"] = verifyLocalOracle(image, fixture, scene.lighting(), directory,
                        label + "-Retry" + std::to_string(retry), .001);
                    if (retry == 0) { firstRetry = image; }
                    else {
                        require(image.shadows == firstRetry.shadows, label + ": recovered cache changed the accepted retry image");
                        requireLocalReused(image, scene.lighting().lights.front().stableId, label + "-RecoveredStable");
                    }
                }
                require(graph.setNodeRuntimeProperty(graph.findNode("Demand")->id, "maxPagePoolLoadFactor", .85),
                    "Enable pressure sampling on the warmed pool");
                require(executor.syncRuntimeProperties(graph), "Synchronize pressure feedback setting");
                record(cancellation);
                record(0);
                const auto coldRetry = localSnapshot("Demand", true);
                require(coldRetry.resolution == std::array<uint32_t, 8>{1},
                    label + ": a cancelled pressure sample changed the accepted retry resolution");
                record(0);
                const auto resumed = localSnapshot("Demand", true);
                uint32_t requested = coldRetry.budgetHeader[2];
                for (const auto& face : coldRetry.statistics) { requested += face[0]; }
                require(resumed.resolution[1] == 1 && resumed.resolution[2] == requested &&
                    resumed.resolution[3] == 64 && std::bit_cast<float>(resumed.resolution[5]) > 0,
                    label + ": the first accepted pressure sample did not drive the following frame");
                output["pressureRetry"] = coldRetry.resolution;
                output["pressureResumed"] = resumed.resolution;
            }
            activeEvidence.reset();
            report["validation"] = validation.snapshot();
            requireValidPreview(report["validation"]);
            report["passed"] = true;
            save();
            return RHITestResult::pass("Cancelled shared allocations leave completed output unchanged; the first accepted retry publishes six current face grants, matches geometry, and yields stable cached shadows");
        } catch (const std::exception& error) {
            activeEvidence.reset();
            report["error"] = error.what(); report["validation"] = validation.snapshot();
            save();
            return RHITestResult::fail(error.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapDemandFeedbackLifecycleTest);

struct ProfilingReadbackLayout
{
    uint32_t layers, faces;
    uint64_t shadowStride = (kPixels + 3) & ~uint64_t(3);
    uint64_t debug, depth, statistics, workload, buildDiagnostics, size;

    ProfilingReadbackLayout(uint32_t layerCount, uint32_t faceCount, bool collectWork)
        : layers(layerCount), faces(faceCount), debug(shadowStride * layers),
          depth(debug + kPixels * 4 * layers), statistics(depth + kPixels * 4),
          workload((statistics + faces * kVirtualShadowMapFaceStatisticsSize + 7) & ~uint64_t(7)),
          buildDiagnostics(workload + (collectWork ? faces * kVirtualShadowMapWorkloadSize : 0)),
          size(buildDiagnostics + (collectWork ? faces * kVirtualShadowMapBuildDiagnosticSize : 0)) {}
};

class VSMProfilingEvidencePass final : public UnsafePass
{
public:
    explicit VSMProfilingEvidencePass(std::shared_ptr<EvidenceState> state) : state_(std::move(state)) {}

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        const bool collectWork = properties().value("collectWork", false);
        const ProfilingReadbackLayout layout(properties().value("layers", 1u), properties().value("faces", 1u), collectWork);
        RenderPassReflection reflection;
        auto& shadow = reflection.addTextureInput("shadow").transferRead();
        shadow.format = Format::R8Unorm; shadow.layerCount = layout.layers;
        auto& debug = reflection.addTextureInput("debug").transferRead();
        debug.format = Format::RGBA8Unorm; debug.layerCount = layout.layers;
        reflection.addTextureInput("depth").transferRead().format = Format::D32Sfloat;
        reflection.addBufferInput("statistics").buffer(layout.faces * kVirtualShadowMapFaceStatisticsSize).transferRead();
        if (collectWork) {
            reflection.addBufferInput("workload").buffer(layout.faces * kVirtualShadowMapWorkloadSize).transferRead();
            reflection.addBufferInput("buildDiagnostics").buffer(layout.faces * kVirtualShadowMapBuildDiagnosticSize).transferRead();
        }
        reflection.addBufferOutput("data").buffer(layout.size).transferWrite().hostReadback();
        reflection.addTextureOutput("color").transferWrite().format = Format::RGBA8Unorm;
        return reflection;
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        const bool collectWork = context.properties().value("collectWork", false);
        const ProfilingReadbackLayout layout(context.properties().value("layers", 1u), context.properties().value("faces", 1u), collectWork);
        auto& commands = context.commandBuffer();
        auto* buffer = context.outputBuffer("data").buffer();
        state_->namedReadbacks[context.properties().at("evidenceName").get<std::string>()] = buffer;
        for (uint32_t layer = 0; layer < layout.layers; ++layer) {
            for (bool debug : {false, true}) {
                const uint64_t offset = debug ? layout.debug + layer * kPixels * 4 : layer * layout.shadowStride;
                auto slice = buffer->slice({offset, kPixels * (debug ? 4 : 1)});
                if (!slice) { return std::unexpected(slice.error()); }
                if (auto result = commands.copyTextureToBuffer({.texture = context.inputTexture(debug ? "debug" : "shadow").texture(),
                    .buffer = *slice, .width = kWidth, .height = kHeight, .baseLayer = layer}); !result) { return result; }
            }
        }
        auto depth = buffer->slice({layout.depth, kPixels * 4});
        if (!depth) { return std::unexpected(depth.error()); }
        if (auto result = commands.copyTextureToBuffer({.texture = context.inputTexture("depth").texture(),
            .buffer = *depth, .width = kWidth, .height = kHeight}); !result) { return result; }
        const std::array names{"statistics", "workload", "buildDiagnostics"};
        const std::array strides{kVirtualShadowMapFaceStatisticsSize, kVirtualShadowMapWorkloadSize, kVirtualShadowMapBuildDiagnosticSize};
        const std::array offsets{layout.statistics, layout.workload, layout.buildDiagnostics};
        for (uint32_t index = 0; index < names.size(); ++index) {
            if (index != 0 && !collectWork) { continue; }
            const uint64_t size = uint64_t(layout.faces) * strides[index];
            auto source = context.inputBuffer(names[index]).buffer()->slice({0, size});
            auto destination = buffer->slice({offsets[index], size});
            if (!source) { return std::unexpected(source.error()); }
            if (!destination) { return std::unexpected(destination.error()); }
            if (auto result = commands.copyBuffer(*source, *destination); !result) { return result; }
        }
        return commands.copyTexture({.source = context.inputTexture("debug").texture(),
            .destination = context.outputTexture("color").texture(), .width = kWidth, .height = kHeight});
    }
private:
    std::shared_ptr<EvidenceState> state_;
};

struct ProfilingSnapshot
{
    std::vector<uint8_t> shadow;
    std::vector<uint32_t> debug, depth;
    std::vector<std::array<uint32_t, 32>> statistics;
    std::vector<std::array<uint64_t, kVirtualShadowMapWorkCounterCount>> workload;
    std::vector<std::array<uint64_t, kVirtualShadowMapBuildDiagnosticCounterCount>> buildDiagnostics;
};

ProfilingSnapshot profilingSnapshot(const std::string& name, const ProfilingReadbackLayout& layout, bool collectWork)
{
    ProfilingSnapshot result;
    auto* buffer = activeEvidence->namedReadbacks.at(name);
    buffer->invalidate();
    const auto* bytes = static_cast<const std::byte*>(buffer->map());
    require(bytes != nullptr, "Map VSM profiling evidence");
    result.shadow.resize(kPixels * layout.layers); result.debug.resize(kPixels * layout.layers); result.depth.resize(kPixels);
    result.statistics.resize(layout.faces);
    for (uint32_t layer = 0; layer < layout.layers; ++layer) {
        std::memcpy(result.shadow.data() + layer * kPixels, bytes + layer * layout.shadowStride, kPixels);
    }
    std::memcpy(result.debug.data(), bytes + layout.debug, result.debug.size() * 4);
    std::memcpy(result.depth.data(), bytes + layout.depth, kPixels * 4);
    std::memcpy(result.statistics.data(), bytes + layout.statistics, layout.faces * kVirtualShadowMapFaceStatisticsSize);
    if (collectWork) {
        result.workload.resize(layout.faces);
        std::memcpy(result.workload.data(), bytes + layout.workload, layout.faces * kVirtualShadowMapWorkloadSize);
        result.buildDiagnostics.resize(layout.faces);
        std::memcpy(result.buildDiagnostics.data(), bytes + layout.buildDiagnostics, layout.faces * kVirtualShadowMapBuildDiagnosticSize);
    }
    buffer->unmap();
    return result;
}

void requireBuildDiagnosticInvariants(const ProfilingSnapshot& snapshot, const std::string& label)
{
    require(snapshot.buildDiagnostics.size() == snapshot.statistics.size(), label + ": missing build diagnostic faces");
    for (size_t face = 0; face < snapshot.statistics.size(); ++face) {
        const auto& stats = snapshot.statistics[face];
        const auto& counters = snapshot.buildDiagnostics[face];
        const std::string prefix = label + "/face" + std::to_string(face);
        if (stats[11] == 0 || stats[16] == 0) {
            require(std::ranges::all_of(counters, [](uint64_t value) { return value == 0; }),
                prefix + ": inactive or warm face wrote build diagnostics");
            continue;
        }
        const uint64_t groups = counters[kVSMBuildDiagnosticClusterGroups];
        const uint64_t valid = counters[kVSMBuildDiagnosticClusterBoundsValidGroups];
        const uint64_t surviving = counters[kVSMBuildDiagnosticClusterSurvivingGroups];
        const uint64_t levels = counters[kVSMBuildDiagnosticClusterLevelTests];
        const uint64_t pages = counters[kVSMBuildDiagnosticClusterPageTests], hits = counters[kVSMBuildDiagnosticClusterPageHits];
        const uint64_t near = counters[kVSMBuildDiagnosticClusterNearPlaneKeeps];
        const uint64_t outside = counters[kVSMBuildDiagnosticClusterOutsideLevels], empty = counters[kVSMBuildDiagnosticClusterEmptyLevels];
        const uint64_t bitsetLevels = counters[kVSMBuildDiagnosticClusterBitsetLevelTests];
        const uint64_t words = counters[kVSMBuildDiagnosticClusterBitsetWordTests];
        require(valid <= groups && surviving <= valid, prefix + ": invalid cluster group counts");
        require(levels == valid * stats[11], prefix + ": bounds-valid groups did not test every face level, groups=" +
            std::to_string(groups) + " valid=" + std::to_string(valid) + " clipmaps=" + std::to_string(stats[11]) +
            " levels=" + std::to_string(levels) + " bitset=" + std::to_string(bitsetLevels) + " surviving=" + std::to_string(surviving));
        require(hits + near + outside + empty == levels, prefix + ": cluster level outcomes do not partition tests");
        require(bitsetLevels == levels, prefix + ": production build did not use the cluster bitset");
        require(counters[kVSMBuildDiagnosticClusterPageScanHistogram] + counters[kVSMBuildDiagnosticClusterBitsetScanHistogram] == near + outside,
            prefix + ": zero-length scans differ from near/outside outcomes");
        for (bool bitset : {false, true}) {
            const uint32_t base = bitset ? kVSMBuildDiagnosticClusterBitsetScanHistogram : kVSMBuildDiagnosticClusterPageScanHistogram;
            const uint64_t maximumScan = bitset ? 512 : 16384;
            uint64_t histogramCount = 0, minimumLoads = 0, maximumLoads = 0;
            for (uint32_t bin = 0; bin < kVirtualShadowMapBuildDiagnosticHistogramCount; ++bin) {
                const uint64_t count = counters[base + bin];
                const uint64_t lower = bin == 0 ? 0 : uint64_t(1) << (bin - 1);
                const uint64_t upper = bin == 0 ? 0 : std::min(maximumScan, (uint64_t(1) << bin) - 1);
                require(lower <= maximumScan || count == 0, prefix + ": scan histogram exceeds the maximum rectangle");
                histogramCount += count;
                minimumLoads += count * lower;
                maximumLoads += count * upper;
            }
            require(histogramCount == (bitset ? bitsetLevels : levels - bitsetLevels),
                prefix + ": scan histogram does not cover its selected level tests");
            const uint64_t actualLoads = bitset ? words : pages;
            require(minimumLoads <= actualLoads && actualLoads <= maximumLoads,
                prefix + ": actual page/word scans exceed histogram bounds");
        }
        if (stats[10] > 0) { require(groups > 0, prefix + ": dirty face with casters did not enter cluster precheck"); }
    }
}

void registerProfilingEvidencePass()
{
    static const bool registered = registerRenderGraphPassType("VSMProfilingEvidencePass", "Test-only VSM profiling readback",
        [] { return std::make_unique<VSMProfilingEvidencePass>(activeEvidence); });
    require(registered, "Register VSM profiling evidence pass");
}

class VirtualShadowMapProfilingTest final : public RHITest
{
public:
    VirtualShadowMapProfilingTest() { name = "virtual_shadow_map_profiling"; type = RHITestType::Rendering; }

    RHITestResult run(RHITestContext& context) override
    {
        bench::ValidationRecorder validation;
        const auto directory = std::filesystem::absolute(context.outputDirectory) / "VirtualShadowMapProfiling";
        Json report{{"passed", false}, {"frames", Json::array()}, {"timestampChecks", Json::array()}, {"counterNames", kVirtualShadowMapWorkCounterNames},
            {"buildDiagnosticCounterNames", kVirtualShadowMapBuildDiagnosticCounterNames}};
        try {
            std::filesystem::create_directories(directory);
            registerProfilingEvidencePass();
            require(!VirtualShadowMapSettings{}.profileBuildSubstages, "Build substage attribution must default off");
            const auto fixture = writeLocalFixture(directory / "Fixture", false);
            constexpr std::array modes{"Off", "Timing", "Work", "Both"};
            constexpr std::array stages{"VSM reset", "VSM mark", "VSM allocator", "VSM build", "VSM raster", "VSM projection", "VSM one-pass projection"};
            constexpr std::array buildStages{"VSM build direct", "VSM build compact", "VSM build compact sync",
                "VSM build indirect", "VSM build finalize sync", "VSM build finalize", "VSM build finalize publish"};
            struct ProfileCase { uint32_t variant, timedArm; };
            constexpr std::array<ProfileCase, 7> cases{{
                {0, UINT32_MAX}, {1, 1}, {1, 3}, {2, 1}, {2, 3}, {3, UINT32_MAX}, {4, UINT32_MAX}}};
            auto createdSharedDevice = acquireVsmPreviewDevice(context, validation);
            require(createdSharedDevice, "Create shared VSM profiling device");
            auto sharedDevice = std::move(*createdSharedDevice);
            for (const auto profileCase : cases) {
                const uint32_t variant = profileCase.variant;
                const bool local = variant == 1 || variant == 2, compact = variant == 2, streamed = variant == 3, tiny = variant == 4;
                const bool compactBuild = variant == 2, splitBuild = !tiny;
                const std::string baseLabel = local ? (compact ? "CompactSMRT" : "LegacyPCF") : streamed ? "StreamSingleHard" :
                    tiny ? "TinySingleHard" : "SingleHard";
                const std::string timedArm = local ? modes[profileCase.timedArm] : "all";
                const std::string label = baseLabel + (local ? "-" + timedArm : "");
                // Serial graph nodes share a bounded timestamp pool. Keep all
                // four arms advancing together, but measure each eight-face
                // arm in a fresh run so diagnostic scopes fit that pool.
                const auto timingEnabled = [&](uint32_t mode) {
                    return (mode & 1) != 0 && (profileCase.timedArm == UINT32_MAX || profileCase.timedArm == mode);
                };
                // Small allocations exercise reset's diagnostic-driven dispatch size.
                // These short scans do not prove reuse of previously nonzero high histogram bins.
                const uint32_t pagesPerAxis = tiny ? 2 : kPagesPerAxis;
                constexpr uint32_t capacity = 4;
                const uint32_t faces = local ? capacity * 6 : 1, layers = local ? (compact ? capacity : faces) : 1;
                scene::SceneDocument scene;
                require(streamed ? scene.loadStreamMetadata(fixture.source) : scene.load(fixture.source), "Load profiling fixture");
                require(scene.hasStreamGeometry() == streamed, "Profiling fixture selected the wrong caster source");
                environment::WorldEnvironment world;
                world.sun.enabled = true; world.sun.direction = float3(1, -1, 0); world.sun.angularRadius = .01f;
                world.sun.illuminance = 3;
                world.moon.enabled = false;
                RenderView view;
                RenderGraphPreviewRenderer preview;
                configureCachePreview(preview, scene, view, context, validation, world, sharedDevice.get());
                scene::LightingSettings lighting; lighting.autoExposure.enabled = false;
                lighting.lights = {localLight("Point", false, {-1, 4, 0}), localLight("Spot", true, {1, 4, 0})};
                for (auto& light : lighting.lights) { light.properties.sourceRadius = .05f; }
                require(scene.setLighting(lighting), "Publish profiling lights");
                require(preview.setLighting(scene.lighting()), "Set profiling lights");
                activeEvidence = std::make_shared<EvidenceState>();
                RenderGraph graph;
                graph.setViewProperties({{"temporalJitter", false},
                    {"renderResolution", {{"width", kWidth}, {"height", kHeight}, {"adaptive", false}}}});
                graph.addNode("VisibilityBufferPass", "Raster", {{"path", fixture.source.generic_string()}, {"streamAssetPath", fixture.cache.generic_string()},
                    {"autoBuildStreamAsset", false}, {"maxResidentPages", 64}, {"maxLockedFallbackPages", 64},
                    {"maxActiveGroups", 256}, {"maxGpuPageRequests", 256}, {"maxTraversalWorkers", 64}, {"maxTraversalWorkItems", 512},
                    {"autoLod", false}, {"lodLevel", 0}, {"instanceHzbCull", false}, {"meshletHzbCull", false},
                    {"meshletNormalConeCull", false}, {"hybridRaster", false}, {"enableClas", false}, {"enableClusterRtx", false}});
                for (uint32_t mode = 0; mode < modes.size(); ++mode) {
                    const std::string name = modes[mode], evidence = name + "Evidence";
                    const bool timing = timingEnabled(mode), work = (mode & 2) != 0;
                    // Isolate instrumentation from both budget reallocation and
                    // resolution feedback. Changing the requested clipmap after
                    // a cold overflow legitimately dirties a stationary warm face.
                    graph.addNode(local ? "VirtualShadowMapLightsPass" : "VirtualShadowMapPass", name,
                        {{"lightCapacity", capacity}, {"compactOutputs", compact}, {"physicalPageBudget", 512}, {"physicalPageCount", tiny ? 4 : 512},
                         {"demandDrivenBudget", false}, {"maxPagePoolLoadFactor", 0.0f},
                         {"pageSize", kPageSize}, {"virtualPagesPerAxis", pagesPerAxis}, {"clipmapCount", kClipmapCount},
                         {"firstClipmapExtent", kFirstExtent}, {"maxWorkItems", 65535}, {"shadowBias", .002}, {"shadowDebug", true},
                         {"cacheEnabled", true}, {"receiverFootprint", false}, {"filter", compact ? "smrt" : local ? "pcf" : "hard"},
                         {"smrtRayCount", 2}, {"smrtSamplesPerRay", 2}, {"smrtTemporalEnabled", false},
                         {"benchmarkGPUProfile", timing}, {"benchmarkGPUWork", work}, {"benchmarkCompactBuild", compactBuild},
                         {"benchmarkBuildSubstages", timing && splitBuild}});
                    graph.addEdge("Raster.depth", name + ".depth"); graph.addEdge("Raster.rasterInfo", name + ".rasterInfo");
                    graph.addNode("VSMProfilingEvidencePass", evidence,
                        {{"layers", layers}, {"faces", faces}, {"collectWork", work}, {"evidenceName", name}});
                    graph.addEdge(name + (local ? ".shadows" : ".shadow"), evidence + ".shadow");
                    graph.addEdge(name + ".debug", evidence + ".debug"); graph.addEdge("Raster.depth", evidence + ".depth");
                    graph.addEdge(name + ".statistics", evidence + ".statistics");
                    if (work) {
                        graph.addEdge(name + ".workload", evidence + ".workload");
                        graph.addEdge(name + ".buildDiagnostics", evidence + ".buildDiagnostics");
                    }
                    graph.markOutput(evidence + ".color");
                }
                const auto originalMatrix = scene.nodes()[0].localMatrix;
                for (uint32_t frame = 0; frame < 4; ++frame) {
                    const std::string phase = std::array{"Cold", "Warm", "Dirty", "Overflow"}[frame];
                    validation.phase(label + "-" + phase);
                    if (frame == 2) {
                        float4x4 translation; translation.SetupByTranslation(float3(.35f, 0, .2f));
                        require(scene.setNodeLocalMatrix(0, translation * originalMatrix), "Move profiling caster");
                    } else if (frame == 3) {
                        for (const char* mode : modes) {
                            require(graph.setNodeRuntimeProperty(graph.findNode(mode)->id, "maxWorkItems", 1), "Constrain profiling raster work");
                        }
                        require(scene.setNodeLocalMatrix(0, originalMatrix), "Restore profiling caster under overflow");
                    }
                    renderAndRequire(preview, graph, "OffEvidence.color");
                    auto completed = preview.collectCompletedGpuExecutionStats();
                    require(completed, "Read profiling timestamps");
                    Json timestampCheck{{"variant", label}, {"phase", phase}, {"timedArm", timedArm},
                        {"completedFrames", completed->size()}, {"frames", Json::array()}};
                    for (const auto& completedFrame : *completed) {
                        Json frameCheck{{"executionId", completedFrame.executionId},
                            {"gpuTimingAvailable", completedFrame.gpuTimingAvailable},
                            {"profilingOverflow", completedFrame.profilingOverflow}, {"nodes", Json::array()}};
                        for (const auto& node : completedFrame.nodes) {
                            const auto missing = std::count_if(node.sections.begin(), node.sections.end(), [](const auto& section) {
                                return !section.cpuOnly && !section.gpuTimingAvailable;
                            });
                            frameCheck["nodes"].push_back({{"name", node.name}, {"sections", node.sections.size()},
                                {"gpuTimingAvailable", node.gpuTimingAvailable}, {"missingGPUSections", missing}});
                        }
                        timestampCheck["frames"].push_back(std::move(frameCheck));
                    }
                    report["timestampChecks"].push_back(std::move(timestampCheck));
                    require(completed->size() == 1 && completed->front().gpuTimingAvailable && !completed->front().profilingOverflow,
                        label + "-" + phase + ": missing or overflowed profiling timestamp frame; see timestampChecks");
                    const auto& timings = completed->front();
                    std::array<ProfilingSnapshot, 4> snapshots;
                    report["frames"].push_back({{"variant", label}, {"phase", phase}, {"timedArm", timedArm},
                        {"timings", Json::object()}, {"arms", Json::object()}});
                    auto& entry = report["frames"].back();
                    for (uint32_t mode = 0; mode < modes.size(); ++mode) {
                        const bool timing = timingEnabled(mode), work = (mode & 2) != 0;
                        snapshots[mode] = profilingSnapshot(modes[mode], {layers, faces, work}, work);
                        entry["arms"][modes[mode]] = {{"statistics", snapshots[mode].statistics}, {"workload", snapshots[mode].workload},
                            {"buildDiagnostics", snapshots[mode].buildDiagnostics},
                            {"nonzeroDepthPixels", std::count_if(snapshots[mode].depth.begin(), snapshots[mode].depth.end(), [](uint32_t value) { return value != 0; })}};
                        const auto node = std::ranges::find(timings.nodes, modes[mode], &RenderGraphNodeExecutionStat::name);
                        require(node != timings.nodes.end(), "Missing profiling graph node");
                        const size_t activeFaces = std::count_if(snapshots[mode].statistics.begin(), snapshots[mode].statistics.end(),
                            [](const auto& stats) { return stats[11] != 0; });
                        require(activeFaces == (local ? 8u : 1u), "Profiling fixture omitted an admitted face");
                        Json durations = Json::object();
                        for (const char* stage : stages) {
                            size_t count = 0; double total = 0;
                            for (const auto& section : node->sections) {
                                if (section.name != stage) { continue; }
                                ++count;
                                require(!section.cpuOnly && section.gpuTimingAvailable && std::isfinite(section.gpuMilliseconds) && section.gpuMilliseconds >= 0,
                                    std::string("Invalid GPU stage timing: ") + stage);
                                require(section.parent == UINT32_MAX || section.parent < node->sections.size(), "Invalid GPU stage parent");
                                total += section.gpuMilliseconds;
                            }
                            const std::string_view stageName(stage);
                            const size_t expected = stageName == "VSM one-pass projection" ? (local ? 1u : 0u) :
                                stageName == "VSM projection" && local ? 0u :
                                local && (stageName == "VSM build" || stageName == "VSM raster") ? 1u : activeFaces;
                            require(count == (timing ? expected : 0), std::string("GPU stage toggle/count mismatch: ") + stage);
                            durations[stage] = {{"count", count}, {"gpuMs", total}};
                        }
                        std::vector<double> childTimes(node->sections.size(), 0);
                        std::vector<uint32_t> childCounts(node->sections.size(), 0);
                        for (size_t stageIndex = 0; stageIndex < buildStages.size(); ++stageIndex) {
                            const char* stage = buildStages[stageIndex];
                            const bool branch = stageIndex >= 4 || (compactBuild ? stageIndex != 0 : stageIndex == 0);
                            size_t count = 0; double total = 0;
                            for (size_t index = 0; index < node->sections.size(); ++index) {
                                const auto& section = node->sections[index];
                                if (section.name != stage) { continue; }
                                ++count;
                                require(!section.cpuOnly && section.gpuTimingAvailable && std::isfinite(section.gpuMilliseconds) && section.gpuMilliseconds >= 0,
                                    std::string("Invalid build substage timing: ") + stage);
                                require(section.parent < index && node->sections[section.parent].name == "VSM build",
                                    "Build substage is not a direct child of the aggregate build interval");
                                childTimes[section.parent] += section.gpuMilliseconds;
                                ++childCounts[section.parent];
                                total += section.gpuMilliseconds;
                            }
                            require(count == (timing && splitBuild && branch ? (local ? 1u : activeFaces) : 0u),
                                std::string("Build substage toggle/branch/count mismatch: ") + stage);
                            durations[stage] = {{"count", count}, {"gpuMs", total}};
                        }
                        for (size_t index = 0; index < node->sections.size(); ++index) {
                            const auto& section = node->sections[index];
                            if (section.name != "VSM build") { continue; }
                            require(childCounts[index] == (splitBuild ? (compactBuild ? 6u : 4u) : 0u),
                                "Incomplete build substage intervals");
                            require(childTimes[index] <= section.gpuMilliseconds + std::max(1e-5, section.gpuMilliseconds * 1e-5),
                                "Build substages exceed their aggregate interval");
                        }
                        entry["timings"][modes[mode]] = std::move(durations);
                        if (mode != 0) {
                            require(snapshots[mode].shadow == snapshots[0].shadow && snapshots[mode].debug == snapshots[0].debug &&
                                snapshots[mode].depth == snapshots[0].depth && snapshots[mode].statistics == snapshots[0].statistics,
                                label + "-" + phase + ": instrumentation changed images or the 32-word statistics ABI");
                        }
                        if (work) { requireBuildDiagnosticInvariants(snapshots[mode], label + "-" + phase + "-" + modes[mode]); }
                    }
                    for (uint32_t face = 0; face < faces; ++face) {
                        for (uint32_t counter = 0; counter < kVirtualShadowMapWorkCounterCount; ++counter) {
                            // Shared mark-cache collisions can change repeated OR counts with execution order.
                            if (counter == kVSMWorkMarkPageRequests) { continue; }
                            require(snapshots[2].workload[face][counter] == snapshots[3].workload[face][counter],
                                label + "-" + phase + "/face" + std::to_string(face) + ": GPU timing changed " +
                                std::string(kVirtualShadowMapWorkCounterNames[counter]) + " from " +
                                std::to_string(snapshots[2].workload[face][counter]) + " to " +
                                std::to_string(snapshots[3].workload[face][counter]));
                        }
                        for (uint32_t mode : {2u, 3u}) {
                            const auto& work = snapshots[mode].workload[face];
                            if (frame == 0) {
                                // A fresh pool has no prior owners, including on point
                                // faces that request only their coarse page.
                                require(work[kVSMWorkAllocatorLRUEvictions] == 0 && work[kVSMWorkAllocatorLRUEvictionAgeFrames] == 0,
                                    label + "/face" + std::to_string(face) + ": cold allocation evicted a physical page");
                            }
                            require(work[kVSMWorkMarkPageRequests] <= work[kVSMWorkMarkLevelTests],
                                "Mark requests exceed one possible page write per tested level");
                            if (snapshots[mode].statistics[face][0] > 0) {
                                require(work[kVSMWorkMarkPageRequests] > 0, "Requested fine pages have no mark atomic writes");
                            }
                        }
                    }
                    require(snapshots[2].buildDiagnostics == snapshots[3].buildDiagnostics, "GPU timing changed build diagnostics");
                    std::array<uint64_t, kVirtualShadowMapWorkCounterCount> totals{};
                    uint64_t dirtyPages = 0, overflow = 0, defaultBitsetLevels = 0, triangleBitsetWords = 0;
                    for (uint32_t face = 0; face < faces; ++face) {
                        for (uint32_t index = 0; index < totals.size(); ++index) { totals[index] += snapshots[3].workload[face][index]; }
                        dirtyPages += snapshots[3].statistics[face][16]; overflow += snapshots[3].statistics[face][5];
                        defaultBitsetLevels += snapshots[3].buildDiagnostics[face][kVSMBuildDiagnosticClusterBitsetLevelTests];
                        triangleBitsetWords += snapshots[3].buildDiagnostics[face][kVSMBuildDiagnosticTriangleBitsetWordTests];
                    }
                    entry["statistics"] = snapshots[3].statistics; entry["workload"] = snapshots[3].workload; entry["totals"] = totals;
                    entry["buildDiagnostics"] = snapshots[3].buildDiagnostics;
                    entry["defaultBitsetTestedLevels"] = defaultBitsetLevels;
                    entry["defaultTriangleBitsetWordTests"] = triangleBitsetWords;
                    std::ofstream(directory / "VirtualShadowMapProfiling.json") << report.dump(2) << '\n';
                    for (uint32_t face = 0; face < faces; ++face) {
                        const auto& counters = snapshots[3].workload[face];
                        const auto& stats = snapshots[3].statistics[face];
                        if (stats[11] == 0) {
                            require(std::ranges::all_of(counters, [](uint64_t value) { return value == 0; }), "Inactive face published workload");
                        }
                        require(counters[kVSMWorkBuildDecodedTriangles] <= counters[kVSMWorkBuildActiveTriangleSlots], "Decoded more build triangles than active slots");
                        require(counters[kVSMWorkRasterFineGroups] == stats[4], "Fine raster groups disagree with admitted work");
                        require(counters[kVSMWorkBuildPageTests] == 0 &&
                            snapshots[3].buildDiagnostics[face][kVSMBuildDiagnosticTriangleBitsetPageHits] == stats[3],
                            "Production triangle bitset did not replace metadata reads with exact emitted page hits");
                        if (frame == 1) {
                            require(stats[16] == 0 && stats[21] == 0 && counters[kVSMWorkBuildActiveTriangleSlots] == 0 &&
                                counters[kVSMWorkRasterCoarseGroups] == 0 && counters[kVSMWorkRasterFineGroups] == 0 &&
                                counters[kVSMWorkRasterDecodedTriangles] == 0 && counters[kVSMWorkRasterOutputPrimitives] == 0 &&
                                counters[kVSMWorkRasterClearedPages] == 0, "Warm cache reported depth rendering work");
                        }
                    }
                    require(totals[kVSMWorkMarkReceiverDispatches] > 0 && totals[kVSMWorkProjectionReceivers] > 0 &&
                        totals[kVSMWorkProjectionAtlasLoads] > 0, "Profiling fixture has no receiver/projection work");
                    require((compact && totals[kVSMWorkProjectionRays] > 0) || (!compact && totals[kVSMWorkProjectionRays] == 0), "SMRT ray workload does not match filter");
                    if (frame != 1) { require(dirtyPages > 0 && totals[kVSMWorkBuildDecodedTriangles] > 0, "Cold/dirty fixture did not build depth work"); }
                    require(frame == 1 ? defaultBitsetLevels == 0 : defaultBitsetLevels > 0,
                        label + "-" + phase + ": production default did not select the actual bitset build path");
                    require(frame == 1 ? triangleBitsetWords == 0 : triangleBitsetWords > 0,
                        label + "-" + phase + ": production default did not enumerate triangle bitsets");
                    if (frame == 3) { require(overflow > 0, "Profiling overflow fixture did not overflow"); }
                }
                auto incompatible = graph.findNode("Off")->properties;
                incompatible["benchmarkCPUProfile"] = true;
                incompatible["benchmarkGPUProfile"] = true;
                require(graph.setNodeProperties(graph.findNode("Off")->id, incompatible), "Set incompatible profiling controls");
                const auto rejected = preview.render(graph, kWidth, kHeight, "OffEvidence.color");
                report[label + "CPUProfileRejection"] = preview.lastLog();
                require(!rejected && preview.lastLog().find("profiling must run separately") != std::string::npos,
                    label + ": simultaneous CPU attribution and detailed GPU timing was not explicitly rejected. " + preview.lastLog());
                requireValidPreview(validation.snapshot());
            }
            activeEvidence.reset(); report["validation"] = validation.snapshot(); report["passed"] = true;
            std::ofstream(directory / "VirtualShadowMapProfiling.json") << report.dump(2) << '\n';
            return RHITestResult::pass("Independent VSM timing/work toggles preserve images and statistics; six stages and cold/warm/dirty/overflow workloads verified for single/legacy/compact lights");
        } catch (const std::exception& error) {
            activeEvidence.reset(); report["error"] = error.what(); report["validation"] = validation.snapshot();
            std::ofstream(directory / "VirtualShadowMapProfiling.json") << report.dump(2) << '\n';
            return RHITestResult::fail(error.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapProfilingTest);

enum class VirtualShadowMapEquivalenceMode { Production, ProductionRoom, CompactBuild };

class VirtualShadowMapEquivalenceTest : public RHITest
{
public:
    explicit VirtualShadowMapEquivalenceTest(VirtualShadowMapEquivalenceMode mode) : mode_(mode)
    {
        name = mode == VirtualShadowMapEquivalenceMode::Production ? "virtual_shadow_map_production_coverage" :
            mode == VirtualShadowMapEquivalenceMode::ProductionRoom ? "virtual_shadow_map_production_room" :
            "virtual_shadow_map_compact_build_equivalence";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        bench::ValidationRecorder validation;
        const bool focusedRoom = mode_ == VirtualShadowMapEquivalenceMode::ProductionRoom;
        const bool compactBuildComparison = mode_ == VirtualShadowMapEquivalenceMode::CompactBuild;
        const bool production = !compactBuildComparison;
        const std::string reportName = focusedRoom ? "VirtualShadowMapProductionRoom" :
            production ? "VirtualShadowMapProductionCoverage" : "VirtualShadowMapCompactBuildEquivalence";
        const auto directory = std::filesystem::absolute(context.outputDirectory) / reportName;
        Json report{{"passed", false}, {"frames", Json::array()}, {"counterNames", kVirtualShadowMapWorkCounterNames},
            {"buildDiagnosticCounterNames", kVirtualShadowMapBuildDiagnosticCounterNames},
            {"scope", focusedRoom ? "Focused resident/stream Room PCF Cold/Warm production invariants" :
                "Full production/experimental workload matrix"}};
        const auto save = [&] { std::ofstream(directory / (reportName + ".json")) << report.dump(2) << '\n'; };
        try {
            std::filesystem::create_directories(directory);
            registerProfilingEvidencePass();
            const auto floor = writeLocalFixture(directory / "Floor", false);
            const auto near = writeLocalFixture(directory / "Near", false, true);
            const auto room = writeLocalFixture(directory / "Room", true);
            LocalFixture offscreen;
            offscreen.source = writeFixture(directory / "Offscreen", true);
            offscreen.cache = directory / "Offscreen/Scene.meshstream.bin";
            // A distant independent instance exercises cluster rejection without
            // replacing the off-camera caster that shadows the visible floor.
            Json document;
            { std::ifstream input(offscreen.source); input >> document; }
            document["nodes"].push_back({{"name", "DistantCaster"}, {"mesh", 0}, {"translation", {128,0,128}}});
            document["scenes"][0]["nodes"].push_back(2);
            { std::ofstream output(offscreen.source); output << document.dump(2) << '\n'; }
            std::string log;
            require(scene::buildMeshletStreamAssetOffline({.sourcePath = offscreen.source, .outputPath = offscreen.cache,
                .compressionMode = scene::MeshletStreamPayloadCompression::Reference}, log), "Cook optimization offscreen fixture: " + log);

            constexpr uint32_t capacity = 4;
            uint32_t states = 0, compactAll = 0, compactPartial = 0, compactWarm = 0;
            std::array<uint32_t, 12> clipmapStates{};
            std::array<uint32_t, 8> pageSizeStates{};
            std::array<uint64_t, 2> directionalReceivers{}, localReceivers{}, bitsetWords{};
            auto createdSharedDevice = acquireVsmPreviewDevice(context, validation);
            require(createdSharedDevice, "Create shared VSM equivalence device");
            auto sharedDevice = std::move(*createdSharedDevice);
            for (bool streamed : {false, true}) {
                for (const LocalFixture* fixture : std::array<const LocalFixture*, 4>{&floor, &near, &offscreen, &room}) {
                    if (focusedRoom && fixture != &room) { continue; }
                    const bool mainMatrix = fixture == &floor, nearCase = fixture == &near, roomCase = fixture == &room;
                    std::vector<std::string> filters;
                    if (mainMatrix) {
                        if (compactBuildComparison) {
                            filters = streamed
                                ? std::vector<std::string>{"smrt", "single-hard"}
                                : std::vector<std::string>{"pcf", "smrt", "single-hard", "single-hard-31"};
                        } else {
                            filters = streamed
                                ? std::vector<std::string>{"pcf", "smrt", "single-hard"}
                                : std::vector<std::string>{"pcf", "smrt", "single-hard", "single-hard-31", "single-hard-33", "smrt-one", "smrt-max"};
                        }
                    } else if (compactBuildComparison && streamed && nearCase) {
                        continue;
                    } else {
                        filters = std::vector<std::string>{nearCase ? "smrt" : roomCase ? "pcf" : "hard"};
                    }
                    if (!compactBuildComparison && mainMatrix && !streamed) {
                        // Representative clipmap bounds (min=1, non-trivial=2, mid=8, max=12; default=4 in smrt).
                        for (uint32_t count : {1u, 2u, 8u, 12u}) { filters.push_back("smrt-level-" + std::to_string(count)); }
                    }
                    if (production && mainMatrix && !streamed) {
                        // Boundary page sizes (tiny full-redraw 1 & 2, mid 16; default 128 in smrt).
                        for (uint32_t shift : {0u, 1u, 4u}) { filters.push_back("smrt-page-" + std::to_string(shift)); }
                    }
                    for (const auto& filter : filters) {
                        const bool single = filter.starts_with("single-");
                        const bool markClipmapSweep = filter.starts_with("smrt-level-");
                        const bool markPageSizeSweep = filter.starts_with("smrt-page-");
                        const uint32_t pageShift = markPageSizeSweep ? uint32_t(std::stoul(filter.substr(10))) : 7u;
                        const uint32_t pageSize = markPageSizeSweep ? 1u << pageShift : kPageSize;
                        const uint32_t clipmapCount = markClipmapSweep ? uint32_t(std::stoul(filter.substr(11))) :
                            filter == "smrt-max" ? 12u : kClipmapCount;
                        const std::vector<const char*> arms = production ? std::vector<const char*>{"Production"} :
                            std::vector<const char*>{"Direct", "Compact"};
                        const uint32_t pagesPerAxis = filter == "single-hard-31" ? 31 : filter == "single-hard-33" ? 33 : kPagesPerAxis;
                        const uint32_t faces = single ? 1 : capacity * 6, layers = single ? 1 : capacity;
                        const std::string label = std::string(streamed ? "Stream-" : "Resident-") +
                            (mainMatrix ? "Floor-" : nearCase ? "Near-" : roomCase ? "Room-" : "Offscreen-") + filter;
                        scene::SceneDocument scene;
                        require(streamed ? scene.loadStreamMetadata(fixture->source) : scene.load(fixture->source), "Load optimization fixture");
                        require(scene.hasStreamGeometry() == streamed, "Optimization fixture selected wrong caster source");
                        environment::WorldEnvironment world;
                        world.sun.enabled = true; world.sun.direction = float3(1,-1,0); world.sun.angularRadius = .01f;
                        world.sun.illuminance = 3; world.moon.enabled = false;
                        RenderView view;
                        RenderGraphPreviewRenderer preview;
                        configureCachePreview(preview, scene, view, context, validation, world, sharedDevice.get());
                        if (roomCase) {
                            require(view.setCamera({.eye = {0,0,3}, .center = {6,6,0}, .fovDegrees = 65,
                                .nearPlane = .05f, .farPlane = 30}), "Set point seam optimization view");
                        }
                        scene::LightingSettings lighting; lighting.autoExposure.enabled = false;
                        lighting.lights = {localLight("Point", false, roomCase ? Point{0,0,0} : nearCase ? Point{0,3,0} : Point{-1,4,0}),
                            localLight("Spot", true, nearCase ? Point{0,3,0} : Point{1,4,0})};
                        for (auto& light : lighting.lights) { light.properties.sourceRadius = .05f; }
                        require(scene.setLighting(lighting), "Publish optimization lights");
                        require(preview.setLighting(scene.lighting()), "Set optimization lights");
                        activeEvidence = std::make_shared<EvidenceState>();
                        RenderGraph graph;
                        graph.setViewProperties({{"temporalJitter", false},
                            {"renderResolution", {{"width", kWidth}, {"height", kHeight}, {"adaptive", false}}}});
                        graph.addNode("VisibilityBufferPass", "Raster", {{"path", fixture->source.generic_string()},
                            {"streamAssetPath", fixture->cache.generic_string()}, {"autoBuildStreamAsset", false},
                            {"maxResidentPages", 64}, {"maxLockedFallbackPages", 64}, {"maxActiveGroups", 256},
                            {"maxGpuPageRequests", 256}, {"maxTraversalWorkers", 64}, {"maxTraversalWorkItems", 512},
                            {"autoLod", false}, {"lodLevel", 0}, {"instanceHzbCull", false}, {"meshletHzbCull", false},
                            {"meshletNormalConeCull", false}, {"hybridRaster", false}, {"enableClas", false}, {"enableClusterRtx", false}});
                        for (uint32_t arm = 0; arm < arms.size(); ++arm) {
                            const std::string name = arms[arm], evidence = name + "Evidence";
                            Json settings{{"lightCapacity", capacity}, {"compactOutputs", true}, {"physicalPageBudget", 512}, {"physicalPageCount", 512},
                                 {"pageSize", pageSize}, {"virtualPagesPerAxis", pagesPerAxis}, {"clipmapCount", clipmapCount},
                                 {"firstClipmapExtent", kFirstExtent}, {"maxWorkItems", 65535}, {"shadowBias", .002},
                                 {"cacheEnabled", true}, {"receiverFootprint", true},
                                 {"filter", filter == "smrt-max" || filter == "smrt-one" || markClipmapSweep || markPageSizeSweep ? "smrt" : single ? "hard" : filter}, {"pcfRadius", 1.5},
                                 {"nearPlane", nearCase ? .25 : .001}, {"smrtRayCount", filter == "smrt-one" ? 1 : 2},
                                 {"smrtSamplesPerRay", filter == "smrt-max" ? 32 : 8},
                                 {"smrtTemporalEnabled", false}, {"benchmarkGPUWork", true},
                                 {"demandDrivenBudget", false}};
                            if (compactBuildComparison) { settings["benchmarkCompactBuild"] = arm == 1; }
                            graph.addNode(single ? "VirtualShadowMapPass" : "VirtualShadowMapLightsPass", name, settings);
                            graph.addEdge("Raster.depth", name + ".depth"); graph.addEdge("Raster.rasterInfo", name + ".rasterInfo");
                            graph.addNode("VSMProfilingEvidencePass", evidence,
                                {{"layers", layers}, {"faces", faces}, {"collectWork", true}, {"evidenceName", name}});
                            graph.addEdge(name + (single ? ".shadow" : ".shadows"), evidence + ".shadow");
                            graph.addEdge(name + ".debug", evidence + ".debug");
                            graph.addEdge("Raster.depth", evidence + ".depth");
                            graph.addEdge(name + ".statistics", evidence + ".statistics");
                            graph.addEdge(name + ".workload", evidence + ".workload");
                            graph.addEdge(name + ".buildDiagnostics", evidence + ".buildDiagnostics");
                            graph.markOutput(evidence + ".color");
                        }
                        const auto original = scene.nodes()[0].localMatrix;
                        const uint32_t frameCount = mainMatrix && !markClipmapSweep && !markPageSizeSweep ? 5 : 2;
                        for (uint32_t frame = 0; frame < frameCount; ++frame) {
                            const std::string phase = std::array{"Cold", "Warm", "Dirty", "Overflow", "Recover"}[frame];
                            validation.phase(label + "-" + phase);
                            if (frame == 2) {
                                float4x4 translation; translation.SetupByTranslation(float3(.35f,0,.2f));
                                require(scene.setNodeLocalMatrix(0, translation * original), "Move optimization caster");
                            } else if (frame >= 3) {
                                for (const char* arm : arms) {
                                    require(graph.setNodeRuntimeProperty(graph.findNode(arm)->id, "maxWorkItems", frame == 3 ? 1 : 65535),
                                        "Change optimization overflow limit");
                                }
                                if (frame == 3) { require(scene.setNodeLocalMatrix(0, original), "Restore optimization caster"); }
                            }
                            renderAndRequire(preview, graph, std::string(arms.front()) + "Evidence.color");
                            std::vector<ProfilingSnapshot> snapshots(arms.size());
                            std::vector<std::array<uint64_t, kVirtualShadowMapWorkCounterCount>> work(arms.size());
                            report["frames"].push_back({{"variant", label}, {"phase", phase}, {"clipmapCount", clipmapCount}, {"pageSize",pageSize},
                                {"arms", Json::object()}});
                            auto& entry = report["frames"].back();
                            for (uint32_t arm = 0; arm < arms.size(); ++arm) {
                                snapshots[arm] = profilingSnapshot(arms[arm], {layers, faces, true}, true);
                                const auto& snapshot = snapshots[arm];
                                for (const auto& face : snapshot.workload) {
                                    for (uint32_t counter = 0; counter < work[arm].size(); ++counter) { work[arm][counter] += face[counter]; }
                                }
                                entry["arms"][arms[arm]] = {{"statistics", snapshot.statistics}, {"workload", snapshot.workload},
                                    {"buildDiagnostics", snapshot.buildDiagnostics},
                                    {"workTotals", work[arm]}, {"shadowSha256", debug::debugSha256(snapshot.shadow)},
                                    {"debugSha256", debug::debugSha256(std::span(reinterpret_cast<const uint8_t*>(snapshot.debug.data()), snapshot.debug.size() * 4))},
                                    {"depthSha256", debug::debugSha256(std::span(reinterpret_cast<const uint8_t*>(snapshot.depth.data()), snapshot.depth.size() * 4))}};
                                require(snapshot.statistics[0][11] == clipmapCount,
                                    label + "-" + phase + ": GPU directional clipmap count differs from its compiled bound");
                                requireBuildDiagnosticInvariants(snapshot, label + "-" + phase + "-" + arms[arm]);
                                for (uint32_t face = 0; face < faces; ++face) {
                                    const auto& counts = snapshot.workload[face];
                                    const auto& stats = snapshot.statistics[face];
                                    require(counts[kVSMWorkMarkPageRequests] <= counts[kVSMWorkMarkLevelTests] &&
                                        (stats[0] == 0 || counts[kVSMWorkMarkPageRequests] > 0), label + ": invalid Mark request count");
                                    require(counts[kVSMWorkBuildPageTests] == 0 &&
                                        snapshot.buildDiagnostics[face][kVSMBuildDiagnosticTriangleBitsetPageHits] == stats[3],
                                        label + ": production triangle enumeration did not use the dirty-page bitset");
                                    require(stats[4] == std::min(stats[3], frame == 3 ? 1u : 65535u) && stats[5] == stats[3] - stats[4],
                                        label + ": work capacity/overflow accounting mismatch");
                                }
                                if (arm != 0) {
                                    const auto& baseline = snapshots[0];
                                    if (snapshot.shadow != baseline.shadow) {
                                        const auto mismatch = std::mismatch(snapshot.shadow.begin(), snapshot.shadow.end(), baseline.shadow.begin());
                                        const size_t index = size_t(mismatch.first - snapshot.shadow.begin());
                                        const size_t pixel = index % kPixels;
                                        entry["arms"][arms[arm]]["firstShadowMismatch"] = {{"layer", index / kPixels},
                                            {"x", pixel % kWidth}, {"y", pixel / kWidth},
                                            {"actual", *mismatch.first}, {"direct", *mismatch.second}};
                                        save();
                                    }
                                    require(snapshot.shadow == baseline.shadow && snapshot.debug == baseline.debug &&
                                        snapshot.depth == baseline.depth && snapshot.statistics == baseline.statistics &&
                                        snapshot.buildDiagnostics == baseline.buildDiagnostics,
                                        label + "-" + phase + ": experimental path changed GPU results");
                                    for (uint32_t face = 0; face < faces; ++face) {
                                        for (uint32_t counter = 0; counter < kVirtualShadowMapWorkCounterCount; ++counter) {
                                            if (counter == kVSMWorkMarkPageRequests) { continue; }
                                            require(snapshot.workload[face][counter] == baseline.workload[face][counter],
                                                label + ": experimental path or control selected unexpected deterministic work");
                                        }
                                    }
                                }
                            }
                            const auto& candidate = snapshots[production ? 0 : 1];
                            directionalReceivers[single ? 0 : 1] += candidate.workload[0][kVSMWorkMarkReceiverDispatches];
                            if (!single) {
                                for (uint32_t face = 12; face < faces; ++face) {
                                    localReceivers[(face - 12) / 6] += candidate.workload[face][kVSMWorkMarkReceiverDispatches];
                                }
                            }
                            for (uint32_t face = 0; face < faces; ++face) {
                                const auto& diagnostics = candidate.buildDiagnostics[face];
                                bitsetWords[single ? 0 : 1] += diagnostics[kVSMBuildDiagnosticTriangleBitsetWordTests];
                                const uint64_t groups = diagnostics[kVSMBuildDiagnosticClusterGroups];
                                const uint64_t surviving = diagnostics[kVSMBuildDiagnosticClusterSurvivingGroups];
                                compactAll += groups > 0 && surviving == groups;
                                compactPartial += surviving > 0 && surviving < groups;
                                if (compactBuildComparison && frame == 1 && candidate.statistics[face][11] > 0) {
                                    require(groups == 0 && surviving == 0 && candidate.workload[face][kVSMWorkBuildActiveTriangleSlots] == 0,
                                        label + ": warm compact build retained candidate work");
                                    ++compactWarm;
                                }
                            }
                            ++states;
                            if (markClipmapSweep) { ++clipmapStates[clipmapCount - 1]; }
                            if (markPageSizeSweep) { ++pageSizeStates[pageShift]; }
                            uint64_t dirty = 0, overflow = 0, nearRejected = 0;
                            for (const auto& stats : snapshots[0].statistics) { dirty += stats[16]; overflow += stats[5]; nearRejected += stats[29]; }
                            require(work[0][kVSMWorkProjectionReceivers] > 0 && work[0][kVSMWorkProjectionAtlasLoads] > 0,
                                label + ": optimization fixture lacks actual projection work");
                            if (frame == 1) {
                                if (markPageSizeSweep && pageSize <= 2) {
                                    // Directional cache reuse requires bounds inside the coarse
                                    // projection with an NDC margin of 2/pageSize. At sizes 1/2
                                    // that interval is empty, so the established path redraws.
                                    const auto& sun = snapshots[0].statistics[0];
                                    require(sun[22] == 1 && sun[16] == sun[1] && sun[16] > 0 && sun[21] == 1,
                                        label + ": tiny-page directional projection did not take its required full redraw");
                                } else {
                                    require(dirty == 0 && work[0][kVSMWorkBuildDecodedTriangles] == 0, label + ": warm cache rebuilt depth");
                                }
                            }
                            if (frame == 3) { require(overflow > 0, label + ": overflow case did not overflow"); }
                            if (nearCase) { require(nearRejected > 0, label + ": near-plane exclusion was not exercised"); }
                            entry[production ? "invariantsPassed" : "equal"] = true;
                        }
                        requireValidPreview(validation.snapshot());
                    }
                }
            }
            report["completedStates"] = states;
            report["clipmapSweepStatesByCount"] = clipmapStates;
            report["pageSizeSweepStatesByShift"] = pageSizeStates;
            report["directionalReceiversByPass"] = directionalReceivers;
            report["localReceiversByType"] = localReceivers;
            report["triangleBitsetWordsByPass"] = bitsetWords;
            require(states == (focusedRoom ? 4u : production ? 76u : 40u),
                "Incomplete production/experimental workload matrix");
            if (focusedRoom) {
                require(directionalReceivers[1] > 0 && localReceivers[0] > 0 && localReceivers[1] > 0 && bitsetWords[1] > 0,
                    "Focused Room matrix missed directional/point/spot receivers or bitset enumeration");
            } else {
                require(directionalReceivers[0] > 0 && directionalReceivers[1] > 0 && localReceivers[0] > 0 && localReceivers[1] > 0 &&
                    bitsetWords[0] > 0 && bitsetWords[1] > 0, "Matrix missed a production pass, local-light fallback or bitset enumeration");
            }
            if (!compactBuildComparison && !focusedRoom) {
                for (uint32_t count : {1u, 2u, 8u, 12u}) {
                    require(clipmapStates[count - 1] == 2u, "Incomplete representative clipmap bound sweep");
                }
            }
            if (production && !focusedRoom) {
                for (uint32_t shift : {0u, 1u, 4u}) {
                    require(pageSizeStates[shift] == 2u, "Incomplete representative page-size bound sweep");
                }
            }
            if (compactBuildComparison) {
                report["allSurviveFaces"] = compactAll; report["partialSurviveFaces"] = compactPartial; report["warmFaces"] = compactWarm;
                require(compactAll > 0 && compactPartial > 0 && compactWarm > 0, "Compact build missed surviving or empty work");
            }
            activeEvidence.reset(); report["validation"] = validation.snapshot(); report["passed"] = true; save();
            return RHITestResult::pass(focusedRoom ?
                "Production Room PCF covers resident/stream Cold/Warm states" : production ?
                "Production VSM covers both passes, local lights, clipmap/page bounds, resident/stream geometry and cache/overflow transitions" :
                "Experimental VSM path preserves production GPU results and deterministic work across the workload matrix");
        } catch (const std::exception& error) {
            activeEvidence.reset(); report["error"] = error.what(); report["validation"] = validation.snapshot(); save();
            return RHITestResult::fail(error.what());
        }
    }
private:
    const VirtualShadowMapEquivalenceMode mode_;
};

class VirtualShadowMapProductionCoverageTest final : public VirtualShadowMapEquivalenceTest
{
public:
    VirtualShadowMapProductionCoverageTest() : VirtualShadowMapEquivalenceTest(VirtualShadowMapEquivalenceMode::Production) {}
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapProductionCoverageTest);

class VirtualShadowMapProductionRoomTest final : public VirtualShadowMapEquivalenceTest
{
public:
    VirtualShadowMapProductionRoomTest() : VirtualShadowMapEquivalenceTest(VirtualShadowMapEquivalenceMode::ProductionRoom) {}
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapProductionRoomTest);

class VirtualShadowMapMarkClipmapMutationTest : public RHITest
{
public:
    explicit VirtualShadowMapMarkClipmapMutationTest(bool pageSizeMutation = false) : pageSizeMutation_(pageSizeMutation)
    {
        type = RHITestType::Rendering;
        name = pageSizeMutation_ ? "virtual_shadow_map_mark_page_size_mutation" : "virtual_shadow_map_mark_clipmap_mutation";
    }

    RHITestResult run(RHITestContext& context) override
    {
        const std::string reportName = pageSizeMutation_ ? "VirtualShadowMapMarkPageSizeMutation" : "VirtualShadowMapMarkClipmapMutation";
        const auto directory = std::filesystem::absolute(context.outputDirectory) / reportName;
        const std::array<uint32_t, 4> values = pageSizeMutation_ ? std::array{1u,128u,16u,1u} : std::array{1u,12u,6u,1u};
        Json report{{"passed",false}, {pageSizeMutation_ ? "pageSizes" : "counts",values}, {"frames",Json::array()},
            {"scope","Persistent production renderer versus a fresh renderer at each configuration; direct SMRT calls with real raster receivers and Programs cache-miss evidence"}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / (reportName + ".json")) << report.dump(2) << '\n'; };
        try {
            std::filesystem::create_directories(directory);
            registerFixturePasses();
            const auto fixture = writeLocalFixture(directory / "Floor", false);
            scene::SceneDocument scene;
            require(scene.load(fixture.source), "Load clipmap mutation fixture");
            environment::WorldEnvironment world;
            world.sun.enabled = true; world.moon.enabled = false;
            world.sun.direction = float3(1,-1,0); world.sun.illuminance = 3;
            RenderView camera;
            RenderGraphPreviewRenderer preview;
            configureCachePreview(preview, scene, camera, context, validation, world);
            activeEvidence = std::make_shared<EvidenceState>();
            auto graph = makeGraph(fixture.source, fixture.cache, Case{});
            renderAndRequire(preview, graph, "Evidence.color");
            const auto receiver = snapshot(*activeEvidence);
            require(std::count_if(receiver.rasterDepth.begin(), receiver.rasterDepth.end(), [](float value) { return value > 0; }) > 10000,
                "Clipmap mutation fixture lacks real raster receivers");
            auto& device = *preview.subsystemHost()->device();

            std::unique_ptr<Texture> depth;
            std::unique_ptr<TextureView> depthView;
            require(device.createTexture({.usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination | TextureUsageBits::TransferSource,
                .format = Format::D32Sfloat, .width = kWidth, .height = kHeight})
                .transform([&](auto value) { depth = std::move(value); }), "Create mutation receiver depth");
            require(device.createTextureView(*depth, {.format = Format::D32Sfloat})
                .transform([&](auto value) { depthView = std::move(value); }), "Create mutation receiver view");
            auto upload = device.createBuffer({.size = kPixels * sizeof(float), .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload});
            require(upload, "Create mutation depth upload");
            auto* mapped = (*upload)->map();
            require(mapped != nullptr, "Map mutation depth upload");
            std::memcpy(mapped, receiver.rasterDepth.data(), kPixels * sizeof(float));
            (*upload)->flush(); (*upload)->unmap();
            const ProfilingReadbackLayout layout(1, 1, true);
            auto readback = device.createBuffer({.size = layout.size, .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback});
            require(readback, "Create mutation readback");
            activeEvidence->namedReadbacks["MutationReadback"] = readback->get();

            // Keep production state across all mutations. A fresh renderer at
            // each step independently checks resource and program invalidation.
            VirtualShadowMaps persistent;
            CacheCommands gpu(device);
            gpu.begin();
            const TextureBarrierDesc uploadBegin{.texture = depth.get(), .oldLayout = TextureLayout::Undefined,
                .newLayout = TextureLayout::TransferDestination, .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
            require(gpu.commands->synchronize({.textures = {&uploadBegin, 1}}), "Prepare mutation depth upload");
            require((*upload)->slice().and_then([&](const auto& slice) {
                return gpu.commands->copyBufferToTexture({.texture = depth.get(), .buffer = slice, .width = kWidth, .height = kHeight});
            }), "Upload actual mutation receiver depth");
            const TextureBarrierDesc uploadEnd{.texture = depth.get(), .oldLayout = TextureLayout::TransferDestination,
                .newLayout = TextureLayout::ShaderRead, .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
            require(gpu.commands->synchronize({.textures = {&uploadEnd, 1}}), "Publish mutation receiver depth");
            gpu.finish();

            GPUCelestialLight light;
            light.direction[0] = std::sqrt(.5f); light.direction[1] = -std::sqrt(.5f);
            light.angularRadius = .01f;
            light.flags = kGPUCelestialLightEnabled | kGPUCelestialLightCastsShadow;
            light.irradiance[0] = light.irradiance[1] = light.irradiance[2] = 3;
            VirtualShadowMapSettings settings;
            settings.physicalPageCount = 512;
            settings.firstClipmapExtent = kFirstExtent;
            settings.cacheEnabled = true;
            settings.collectGPUWork = true;
            settings.filter = VirtualShadowMapFilter::SMRT;
            settings.smrtRayCount = 2; settings.smrtSamplesPerRay = 8;
            std::string log;
            const auto record = [&](VirtualShadowMaps& renderer, uint32_t frameIndex) {
                gpu.begin();
                auto view = receiver.parameters.view;
                view.frame[0] = frameIndex;
                auto casters = prepareVirtualShadowMapCasters(device, *gpu.commands, scene, nullptr, log);
                require(casters, "Prepare mutation casters: " + log);
                CPUProfileRecorder cpu;
                auto result = renderer.record(device, *gpu.commands, *depthView, view, light, *casters,
                    scene.materials(), {}, settings, log, false, nullptr, &cpu);
                require(result, "Record persistent clipmap mutation: " + log);
                uint32_t cacheCounters = 0;
                uint64_t cacheMiss = 0;
                for (const auto& section : cpu.sections) {
                    if (section.name != "Prepare VSM pipeline cache") { continue; }
                    for (const auto& work : section.cpuWork) {
                        if (work.name == "cacheMiss") { ++cacheCounters; cacheMiss = work.value; }
                    }
                }
                require(cacheCounters == 1, "Missing unique Programs cache-miss counter");
                const std::array textures{result->texture, result->debugTexture, depth.get()};
                std::array<TextureBarrierDesc, 3> textureReads;
                for (uint32_t index = 0; index < textures.size(); ++index) {
                    textureReads[index] = {.texture = textures[index], .oldLayout = TextureLayout::ShaderRead,
                        .newLayout = TextureLayout::TransferSource, .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
                        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                }
                const BufferBarrierDesc statsRead{.buffer = result->statistics,
                    .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                require(gpu.commands->synchronize({.textures = textureReads, .buffers = {&statsRead, 1}}), "Prepare mutation readback");
                const std::array textureOffsets{uint64_t(0), layout.debug, layout.depth};
                for (uint32_t index = 0; index < textures.size(); ++index) {
                    const uint64_t size = kPixels * (index == 0 ? 1 : 4);
                    require((*readback)->slice({textureOffsets[index], size}).and_then([&](const auto& slice) {
                        return gpu.commands->copyTextureToBuffer({.texture = textures[index], .buffer = slice, .width = kWidth, .height = kHeight});
                    }), "Read mutation GPU image");
                }
                const std::array sizes{kVirtualShadowMapFaceStatisticsSize, kVirtualShadowMapWorkloadSize, kVirtualShadowMapBuildDiagnosticSize};
                const std::array offsets{layout.statistics, layout.workload, layout.buildDiagnostics};
                uint64_t sourceOffset = 0;
                for (uint32_t index = 0; index < sizes.size(); ++index) {
                    auto source = result->statistics->slice({sourceOffset, sizes[index]});
                    auto destination = (*readback)->slice({offsets[index], sizes[index]});
                    require(source, "Mutation counter source"); require(destination, "Mutation counter destination");
                    require(gpu.commands->copyBuffer(*source, *destination), "Read mutation GPU counters");
                    sourceOffset += sizes[index];
                }
                for (auto& barrier : textureReads) {
                    barrier.oldLayout = TextureLayout::TransferSource; barrier.newLayout = TextureLayout::ShaderRead;
                    barrier.before = {PipelineStageBits::Transfer, AccessBits::TransferRead};
                    barrier.after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead};
                }
                const BufferBarrierDesc statsRestore{.buffer = result->statistics,
                    .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                    .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
                require(gpu.commands->synchronize({.textures = textureReads, .buffers = {&statsRestore, 1}}), "Restore mutation resource states");
                gpu.finish();
                return std::pair{profilingSnapshot("MutationReadback", layout, true), cacheMiss};
            };
            uint32_t stage = 0, previousEpoch = 0;
            for (uint32_t value : values) {
                VirtualShadowMaps fresh;
                if (pageSizeMutation_) { settings.pageSize = value; }
                else { settings.clipmapCount = value; }
                for (uint32_t frame = 0; frame < 2; ++frame) {
                    const std::string label = "Step" + std::to_string(stage) + "-" + (frame == 0 ? "Transition" : "Warm");
                    validation.phase(label);
                    const auto [a, persistentMiss] = record(persistent, stage * 2 + frame);
                    const auto [b, freshMiss] = record(fresh, stage * 2 + frame);
                    auto persistentStatistics = a.statistics;
                    auto freshStatistics = b.statistics;
                    // A new renderer starts a new epoch history; compare all other
                    // statistics and assert each epoch's lifecycle separately.
                    require(a.statistics[0][23] == previousEpoch + (a.statistics[0][22] != 0 ? 1u : 0u),
                        label + ": persistent cache epoch did not follow actual invalidation");
                    require(b.statistics[0][23] == (frame == 0 || b.statistics[0][22] == 0 ? 1u : 2u),
                        label + ": fresh reference cache epoch did not follow actual invalidation");
                    previousEpoch = a.statistics[0][23];
                    persistentStatistics[0][23] = freshStatistics[0][23] = 0;
                    const bool exact = a.shadow == b.shadow && a.debug == b.debug && a.depth == b.depth &&
                        persistentStatistics == freshStatistics && a.buildDiagnostics == b.buildDiagnostics;
                    report["frames"].push_back({{"phase",label}, {"clipmapCount",settings.clipmapCount}, {"pageSize",settings.pageSize}, {"persistentProgramCacheMiss",persistentMiss},
                        {"freshProgramCacheMiss",freshMiss}, {"exact",exact}, {"persistentStatistics",a.statistics},
                        {"freshStatistics",b.statistics}, {"persistentWork",a.workload}, {"freshWork",b.workload},
                        {"persistentShadowSHA256",debug::debugSha256(a.shadow)}, {"freshShadowSHA256",debug::debugSha256(b.shadow)}});
                    save();
                    require(persistentMiss == uint64_t(frame == 0) && freshMiss == uint64_t(frame == 0),
                        label + ": production Programs did not invalidate on mutation or reuse the unchanged specialization");
                    require(exact && a.statistics[0][11] == settings.clipmapCount,
                        label + ": Mark specialization mutation changed GPU results or used a stale level count");
                    require(a.workload[0][kVSMWorkMarkReceiverDispatches] > 0 && a.workload[0][kVSMWorkProjectionRays] > 0,
                        label + ": mutation did not execute real SMRT receiver work");
                    for (uint32_t counter = 0; counter < kVirtualShadowMapWorkCounterCount; ++counter) {
                        if (counter == kVSMWorkMarkPageRequests) { continue; }
                        require(a.workload[0][counter] == b.workload[0][counter], label + ": mutation changed deterministic GPU work");
                    }
                    if (frame != 0) {
                        if (pageSizeMutation_ && settings.pageSize <= 2) {
                            // The 2/pageSize coarse-projection reuse margin leaves no
                            // interior at these sizes, independently of Programs reuse.
                            const auto& stats = a.statistics[0];
                            require(stats[22] == 1 && stats[16] == stats[1] && stats[16] > 0 && stats[21] == 1,
                                label + ": tiny-page directional projection did not take its required full redraw");
                        } else {
                            require(a.statistics[0][16] == 0 && a.statistics[0][21] == 0,
                                label + ": unchanged count did not reuse shadow depth");
                        }
                    }
                }
                ++stage;
            }
            report["validation"] = validation.snapshot();
            requireValidPreview(report["validation"]);
            report["passed"] = true;
            save();
            activeEvidence.reset();
            return RHITestResult::pass(pageSizeMutation_ ?
                "Persistent and fresh production VSM objects preserve SMRT outputs and select Programs across page sizes 1,128,16,1" :
                "Persistent and fresh production VSM objects preserve SMRT outputs and select Programs across clipmap counts 1,12,6,1");
        } catch (const std::exception& error) {
            activeEvidence.reset(); report["error"] = error.what(); report["validation"] = validation.snapshot(); save();
            return RHITestResult::fail(error.what());
        }
    }
private:
    const bool pageSizeMutation_;
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapMarkClipmapMutationTest);

class VirtualShadowMapMarkPageSizeMutationTest final : public VirtualShadowMapMarkClipmapMutationTest
{
public:
    VirtualShadowMapMarkPageSizeMutationTest() : VirtualShadowMapMarkClipmapMutationTest(true) {}
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapMarkPageSizeMutationTest);

class VirtualShadowMapProjectionStatisticsMutationTest final : public RHITest
{
public:
    VirtualShadowMapProjectionStatisticsMutationTest()
    {
        type = RHITestType::Rendering;
        name = "virtual_shadow_map_projection_statistics_mutation";
    }

    RHITestResult run(RHITestContext& context) override
    {
        const std::string reportName = "VirtualShadowMapProjectionStatisticsMutation";
        const auto directory = std::filesystem::absolute(context.outputDirectory) / reportName;
        Json report{{"passed", false}, {"frames", Json::array()}, {"cacheEnabled", false},
            {"scope", "Persistent Programs versus a fresh renderer through PCF radius and requested-statistics transitions; depth caching disabled to isolate program identity"}};
        bench::ValidationRecorder validation;
        const auto save = [&] { std::ofstream(directory / (reportName + ".json")) << report.dump(2) << '\n'; };
        try {
            std::filesystem::create_directories(directory);
            registerFixturePasses();
            const auto fixture = writeLocalFixture(directory / "Floor", false);
            scene::SceneDocument scene;
            require(scene.load(fixture.source), "Load projection-statistics mutation fixture");
            environment::WorldEnvironment world;
            world.sun.enabled = true; world.moon.enabled = false;
            world.sun.direction = float3(1,-1,0); world.sun.illuminance = 3;
            RenderView camera;
            RenderGraphPreviewRenderer preview;
            configureCachePreview(preview, scene, camera, context, validation, world);
            activeEvidence = std::make_shared<EvidenceState>();
            auto graph = makeGraph(fixture.source, fixture.cache, Case{});
            renderAndRequire(preview, graph, "Evidence.color");
            const auto receiver = snapshot(*activeEvidence);
            require(std::count_if(receiver.rasterDepth.begin(), receiver.rasterDepth.end(), [](float value) { return value > 0; }) > 10000,
                "Projection-statistics mutation fixture lacks real raster receivers");
            auto& device = *preview.subsystemHost()->device();

            std::unique_ptr<Texture> depth;
            std::unique_ptr<TextureView> depthView;
            require(device.createTexture({.usage = TextureUsageBits::Sampled | TextureUsageBits::TransferDestination | TextureUsageBits::TransferSource,
                .format = Format::D32Sfloat, .width = kWidth, .height = kHeight})
                .transform([&](auto value) { depth = std::move(value); }), "Create mutation receiver depth");
            require(device.createTextureView(*depth, {.format = Format::D32Sfloat})
                .transform([&](auto value) { depthView = std::move(value); }), "Create mutation receiver view");
            auto upload = device.createBuffer({.size = kPixels * sizeof(float), .usage = BufferUsageBits::TransferSource,
                .memoryLocation = MemoryLocation::HostUpload});
            require(upload, "Create mutation depth upload");
            auto* mapped = (*upload)->map();
            require(mapped != nullptr, "Map mutation depth upload");
            std::memcpy(mapped, receiver.rasterDepth.data(), kPixels * sizeof(float));
            (*upload)->flush(); (*upload)->unmap();
            const ProfilingReadbackLayout layout(1, 1, true);
            auto readback = device.createBuffer({.size = layout.size, .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback});
            require(readback, "Create mutation readback");
            activeEvidence->namedReadbacks["MutationReadback"] = readback->get();

            // Keep production state across all mutations. A fresh renderer at
            // each step independently checks resource and program invalidation.
            VirtualShadowMaps persistent;
            CacheCommands gpu(device);
            gpu.begin();
            const TextureBarrierDesc uploadBegin{.texture = depth.get(), .oldLayout = TextureLayout::Undefined,
                .newLayout = TextureLayout::TransferDestination, .after = {PipelineStageBits::Transfer, AccessBits::TransferWrite}};
            require(gpu.commands->synchronize({.textures = {&uploadBegin, 1}}), "Prepare mutation depth upload");
            require((*upload)->slice().and_then([&](const auto& slice) {
                return gpu.commands->copyBufferToTexture({.texture = depth.get(), .buffer = slice, .width = kWidth, .height = kHeight});
            }), "Upload actual mutation receiver depth");
            const TextureBarrierDesc uploadEnd{.texture = depth.get(), .oldLayout = TextureLayout::TransferDestination,
                .newLayout = TextureLayout::ShaderRead, .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead}};
            require(gpu.commands->synchronize({.textures = {&uploadEnd, 1}}), "Publish mutation receiver depth");
            gpu.finish();

            GPUCelestialLight light;
            light.direction[0] = std::sqrt(.5f); light.direction[1] = -std::sqrt(.5f);
            light.angularRadius = .01f;
            light.flags = kGPUCelestialLightEnabled | kGPUCelestialLightCastsShadow;
            light.irradiance[0] = light.irradiance[1] = light.irradiance[2] = 3;
            VirtualShadowMapSettings settings;
            settings.physicalPageCount = 512;
            settings.firstClipmapExtent = kFirstExtent;
            settings.cacheEnabled = false;
            settings.collectGPUWork = true;
            settings.filter = VirtualShadowMapFilter::PCF;
            std::string log;
            const auto record = [&](VirtualShadowMaps& renderer, uint32_t frameIndex) {
                gpu.begin();
                auto view = receiver.parameters.view;
                view.frame[0] = frameIndex;
                auto casters = prepareVirtualShadowMapCasters(device, *gpu.commands, scene, nullptr, log);
                require(casters, "Prepare mutation casters: " + log);
                CPUProfileRecorder cpu;
                auto result = renderer.record(device, *gpu.commands, *depthView, view, light, *casters,
                    scene.materials(), {}, settings, log, false, nullptr, &cpu);
                require(result, "Record projection-statistics mutation: " + log);
                uint32_t cacheCounters = 0;
                uint64_t cacheMiss = 0;
                for (const auto& section : cpu.sections) {
                    if (section.name != "Prepare VSM pipeline cache") { continue; }
                    for (const auto& work : section.cpuWork) {
                        if (work.name == "cacheMiss") { ++cacheCounters; cacheMiss = work.value; }
                    }
                }
                require(cacheCounters == 1, "Missing unique Programs cache-miss counter");
                const std::array textures{result->texture, result->debugTexture, depth.get()};
                std::array<TextureBarrierDesc, 3> textureReads;
                for (uint32_t index = 0; index < textures.size(); ++index) {
                    textureReads[index] = {.texture = textures[index], .oldLayout = TextureLayout::ShaderRead,
                        .newLayout = TextureLayout::TransferSource, .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead},
                        .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                }
                const BufferBarrierDesc statsRead{.buffer = result->statistics,
                    .before = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite},
                    .after = {PipelineStageBits::Transfer, AccessBits::TransferRead}};
                require(gpu.commands->synchronize({.textures = textureReads, .buffers = {&statsRead, 1}}), "Prepare mutation readback");
                const std::array textureOffsets{uint64_t(0), layout.debug, layout.depth};
                for (uint32_t index = 0; index < textures.size(); ++index) {
                    const uint64_t size = kPixels * (index == 0 ? 1 : 4);
                    require((*readback)->slice({textureOffsets[index], size}).and_then([&](const auto& slice) {
                        return gpu.commands->copyTextureToBuffer({.texture = textures[index], .buffer = slice, .width = kWidth, .height = kHeight});
                    }), "Read mutation GPU image");
                }
                const std::array sizes{kVirtualShadowMapFaceStatisticsSize, kVirtualShadowMapWorkloadSize, kVirtualShadowMapBuildDiagnosticSize};
                const std::array offsets{layout.statistics, layout.workload, layout.buildDiagnostics};
                uint64_t sourceOffset = 0;
                for (uint32_t index = 0; index < sizes.size(); ++index) {
                    auto source = result->statistics->slice({sourceOffset, sizes[index]});
                    auto destination = (*readback)->slice({offsets[index], sizes[index]});
                    require(source, "Mutation counter source"); require(destination, "Mutation counter destination");
                    require(gpu.commands->copyBuffer(*source, *destination), "Read mutation GPU counters");
                    sourceOffset += sizes[index];
                }
                for (auto& barrier : textureReads) {
                    barrier.oldLayout = TextureLayout::TransferSource; barrier.newLayout = TextureLayout::ShaderRead;
                    barrier.before = {PipelineStageBits::Transfer, AccessBits::TransferRead};
                    barrier.after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead};
                }
                const BufferBarrierDesc statsRestore{.buffer = result->statistics,
                    .before = {PipelineStageBits::Transfer, AccessBits::TransferRead},
                    .after = {PipelineStageBits::AllCommands, AccessBits::ShaderRead | AccessBits::ShaderWrite}};
                require(gpu.commands->synchronize({.textures = textureReads, .buffers = {&statsRestore, 1}}), "Restore mutation resource states");
                gpu.finish();
                return std::pair{profilingSnapshot("MutationReadback", layout, true), cacheMiss};
            };
            struct Configuration
            {
                bool requested;
                float radius;
                uint32_t effectiveFilter;
                bool grouped;
            };
            // Only radius changes in the first three steps. It changes the
            // effective PCF/Hard permutation without changing the requested flag.
            // The last step isolates the requested key while grouping stays off.
            const std::array configurations{
                Configuration{true, 1.5f, 1u, false}, Configuration{true, 0.f, 0u, true},
                Configuration{true, 1.5f, 1u, false}, Configuration{false, 1.5f, 1u, false}};
            report["configurations"] = Json::array();
            for (uint32_t step = 0; step < configurations.size(); ++step) {
                const auto& configuration = configurations[step];
                settings.optimizeProjectionStatistics = configuration.requested;
                settings.pcfRadius = configuration.radius;
                report["configurations"].push_back({{"requestedProjectionStatistics", configuration.requested},
                    {"pcfRadius", configuration.radius}, {"expectedEffectiveFilter", configuration.effectiveFilter},
                    {"expectedGroupedProjectionStatistics", configuration.grouped}});
                VirtualShadowMaps fresh;
                for (uint32_t frame = 0; frame < 2; ++frame) {
                    const std::string label = "Step" + std::to_string(step) + "-" + (frame == 0 ? "Transition" : "Warm");
                    validation.phase(label);
                    const auto [a, persistentMiss] = record(persistent, step * 2 + frame);
                    const auto [b, freshMiss] = record(fresh, step * 2 + frame);
                    const bool exact = a.shadow == b.shadow && a.debug == b.debug && a.depth == b.depth &&
                        a.statistics == b.statistics && a.buildDiagnostics == b.buildDiagnostics;
                    report["frames"].push_back({{"phase", label}, {"step", step}, {"frame", frame},
                        {"requestedProjectionStatistics", configuration.requested}, {"pcfRadius", configuration.radius},
                        {"expectedEffectiveFilter", configuration.effectiveFilter}, {"expectedGroupedProjectionStatistics", configuration.grouped},
                        {"persistentProgramCacheMiss", persistentMiss}, {"freshProgramCacheMiss", freshMiss}, {"exact", exact},
                        {"persistentStatistics", a.statistics}, {"freshStatistics", b.statistics},
                        {"persistentWork", a.workload}, {"freshWork", b.workload},
                        {"persistentBuildDiagnostics", a.buildDiagnostics}, {"freshBuildDiagnostics", b.buildDiagnostics},
                        {"persistentShadowSHA256", debug::debugSha256(a.shadow)}, {"freshShadowSHA256", debug::debugSha256(b.shadow)},
                        {"persistentDebugSHA256", debug::debugSha256(std::span(reinterpret_cast<const uint8_t*>(a.debug.data()), a.debug.size() * sizeof(uint32_t)))},
                        {"freshDebugSHA256", debug::debugSha256(std::span(reinterpret_cast<const uint8_t*>(b.debug.data()), b.debug.size() * sizeof(uint32_t)))},
                        {"persistentDepthSHA256", debug::debugSha256(std::span(reinterpret_cast<const uint8_t*>(a.depth.data()), a.depth.size() * sizeof(uint32_t)))},
                        {"freshDepthSHA256", debug::debugSha256(std::span(reinterpret_cast<const uint8_t*>(b.depth.data()), b.depth.size() * sizeof(uint32_t)))}});
                    save();
                    require(persistentMiss == uint64_t(frame == 0) && freshMiss == uint64_t(frame == 0),
                        label + ": Programs did not invalidate on actual/requested specialization or reuse the unchanged key");
                    require(exact && a.statistics[0][11] == settings.clipmapCount,
                        label + ": projection-statistics mutation changed actual GPU output or public counters");
                    // record() resets the depth cache when disabled. Its epoch
                    // stays one while the independent Programs cache persists.
                    require(a.statistics[0][23] == 1 && b.statistics[0][23] == 1,
                        label + ": disabled depth cache retained an epoch");
                    require(a.workload[0][kVSMWorkMarkReceiverDispatches] > 0 &&
                        a.workload[0][kVSMWorkProjectionReceivers] > 0 && a.workload[0][kVSMWorkProjectionRays] == 0,
                        label + ": mutation lacks real PCF/Hard receiver work");
                    require(configuration.effectiveFilter == 0u ? a.statistics[0][30] == 0u : a.statistics[0][30] > 0u,
                        label + ": zero-radius normalization or filtered queries did not execute");
                    for (uint32_t counter = 0; counter < kVirtualShadowMapWorkCounterCount; ++counter) {
                        if (counter == kVSMWorkMarkPageRequests || counter == kVSMWorkMarkReceiverMaskAtomicOrs) { continue; }
                        require(a.workload[0][counter] == b.workload[0][counter],
                            label + ": specialization mutation changed deterministic GPU work");
                    }
                }
            }
            require(report["frames"].size() == 8, "Projection-statistics mutation did not complete four transitions and warm controls");
            report["validation"] = validation.snapshot();
            requireValidPreview(report["validation"]);
            report["passed"] = true;
            save();
            activeEvidence.reset();
            return RHITestResult::pass("Persistent and fresh production Programs preserve PCF/Hard outputs across radius and requested-statistics key transitions");
        } catch (const std::exception& error) {
            activeEvidence.reset(); report["error"] = error.what(); report["validation"] = validation.snapshot(); save();
            return RHITestResult::fail(error.what());
        }
    }
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapProjectionStatisticsMutationTest);

class VirtualShadowMapCompactBuildEquivalenceTest final : public VirtualShadowMapEquivalenceTest
{
public:
    VirtualShadowMapCompactBuildEquivalenceTest() : VirtualShadowMapEquivalenceTest(VirtualShadowMapEquivalenceMode::CompactBuild) {}
};

METALLIC_REGISTER_RHI_TEST(VirtualShadowMapCompactBuildEquivalenceTest);

} // namespace
} // namespace metallic::tests
