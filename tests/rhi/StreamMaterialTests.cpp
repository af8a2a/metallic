#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "RHITest.h"
#include "harness/Fixtures.h"
#include "SharedPreviewDevice.h"
#include "harness/Ktx2Fixture.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Material/MaterialAsset.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <map>
#include <set>
#include <span>
#include <stdexcept>
#include <cstdlib>
#include <cstring>
#include "meshoptimizer.h"

namespace metallic::tests {
namespace {
using namespace render;
using Json = nlohmann::json;
void require(bool value, const std::string& message)
{
    if (!value) { throw std::runtime_error(message); }
}

std::filesystem::path materialFixture(const std::filesystem::path& directory, bool glossy = false)
{
    std::filesystem::create_directories(directory);
    // Oblique authored normals/tangents distinguish linear from normal transforms.
    float vertices[] = {
        -.45f,-.7f,0, .45f,-.7f,0, .45f,.7f,0, -.45f,.7f,0,
        .3f,.4f,.8660254f, .3f,.4f,.8660254f, .3f,.4f,.8660254f, .3f,.4f,.8660254f,
        0,0, 2,0, 2,2, 0,2,
        .8f,-.6f,0,1, .8f,-.6f,0,1, .8f,-.6f,0,1, .8f,-.6f,0,1};
    if (glossy) {
        // Aim the mapped normal at the metal lobe on the front side.
        const std::array normal{.1f, .1f, .9899495f};
        const std::array tangent{.7071068f, -.7071068f, 0.f, 1.f};
        for (uint32_t i = 0; i < 4; ++i) {
            std::copy(normal.begin(), normal.end(), vertices + 12 + 3 * i);
            std::copy(tangent.begin(), tangent.end(), vertices + 32 + 4 * i);
        }
    }
    const uint16_t indices[] = {0,1,2,0,2,3};
    { std::ofstream out(directory / "Z4.bin", std::ios::binary);
        out.write(reinterpret_cast<const char*>(vertices), sizeof(vertices));
        out.write(reinterpret_cast<const char*>(indices), sizeof(indices));
        out.close();
        require(out.good(), "Could not write material fixture vertex data");
    }
    std::array<uint8_t, 16 * 16 * 4> pixels{};
    for (uint32_t y = 0; y < 16; ++y) {
        for (uint32_t x = 0; x < 16; ++x) {
            const uint32_t i = (y * 16 + x) * 4;
            pixels[i] = uint8_t(40 + x * 12); pixels[i + 1] = uint8_t(40 + y * 12); pixels[i + 2] = 160;
            pixels[i + 3] = ((x / 4 + y / 4) & 1) ? 255 : 0;
        }
    }
    std::string log;
    require(saveRgba8Png(directory / "Z4Color.png", pixels.data(), 16, 16, log), log);
    for (size_t i = 0; i < pixels.size(); i += 4) { pixels[i] = 170; pixels[i + 1] = 190; pixels[i + 2] = 238; pixels[i + 3] = 255; }
    require(saveRgba8Png(directory / "Z4Normal.png", pixels.data(), 16, 16, log), log);
    Json materials = Json::array();
    for (uint32_t i = 0; i < 260; ++i) { materials.push_back({{"name", "unused-" + std::to_string(i)}}); }
    Json texture = {{"index", 0}, {"extensions", {{"KHR_texture_transform", {{"offset", {.2,.1}}, {"scale", {.7,1.1}}, {"rotation", .3}}}}}};
    materials[257] = {{"name", "textured-257"}, {"doubleSided", true},
        {"pbrMetallicRoughness", {{"baseColorTexture", texture}, {"metallicFactor", .3}, {"roughnessFactor", .65}}},
        {"normalTexture", {{"index", 1}, {"scale", .65}}},
        {"extensions", {{"KHR_materials_specular", {{"specularFactor", .4}, {"specularColorFactor", {.2,.6,.9}},
            {"specularTexture", {{"index", 0}}}, {"specularColorTexture", texture}}}}}};
    if (glossy) {
        auto& surface = materials[257]["pbrMetallicRoughness"];
        surface["metallicFactor"] = 1.0;
        surface["roughnessFactor"] = .1;
    }
    materials[258] = materials[257]; materials[258]["alphaMode"] = "MASK"; materials[258]["alphaCutoff"] = .5;
    materials[259] = materials[257];
    if (!glossy) {
        materials[259]["extensions"] = {{"KHR_materials_unlit", Json::object()}};
        materials[259]["doubleSided"] = false; // Negative scale must retain front-face coverage.
    }
    Json meshes = Json::array();
    for (int material : {257,258,259}) { meshes.push_back({{"primitives", {{{"attributes", {{"POSITION",0},{"NORMAL",1},{"TEXCOORD_0",2},{"TANGENT",3}}}, {"indices",4}, {"material",material}}}}}); }
    Json gltf = {{"asset", {{"version", "2.0"}}}, {"scene", 0}, {"scenes", {{{"nodes", {0,1,2}}}}},
        {"nodes", {{{"mesh",0},{"translation",{-1.15,0,0}},{"scale",{1.1,.8,1.5}}},
            {{"mesh",1}}, {{"mesh",2},{"translation",{1.15,0,0}},{"scale",{-1,.9,1.2}}}}},
        {"buffers", {{{"uri","Z4.bin"},{"byteLength",sizeof(vertices)+sizeof(indices)}}}},
        {"bufferViews", {{{"buffer",0},{"byteOffset",0},{"byteLength",48}}, {{"buffer",0},{"byteOffset",48},{"byteLength",48}},
            {{"buffer",0},{"byteOffset",96},{"byteLength",32}}, {{"buffer",0},{"byteOffset",128},{"byteLength",64}},
            {{"buffer",0},{"byteOffset",192},{"byteLength",12}}}},
        {"accessors", {{{"bufferView",0},{"componentType",5126},{"count",4},{"type","VEC3"},{"min",{-.45,-.7,0}},{"max",{.45,.7,0}}},
            {{"bufferView",1},{"componentType",5126},{"count",4},{"type","VEC3"}},
            {{"bufferView",2},{"componentType",5126},{"count",4},{"type","VEC2"}},
            {{"bufferView",3},{"componentType",5126},{"count",4},{"type","VEC4"}},
            {{"bufferView",4},{"componentType",5123},{"count",6},{"type","SCALAR"}}}},
        {"meshes",meshes}, {"materials",materials}, {"images", {{{"uri","Z4Color.png"}},{{"uri","Z4Normal.png"}}}},
        {"textures", {{{"source",0}},{{"source",1}}}}, {"extensionsUsed", {"KHR_texture_transform","KHR_materials_specular","KHR_materials_unlit"}}};
    if (glossy) {
        // Aim the mirrored normal map into the sun as well.
        gltf["nodes"][2]["rotation"] = {0.0, 0.0, -.7071067811865476, .7071067811865476};
    }
    const auto path = directory / "Z4.gltf";
    std::ofstream out(path);
    out << gltf.dump(2);
    out.close();
    require(out.good(), "Could not write material fixture glTF");
    return path;
}

RenderGraph materialGraph(const std::filesystem::path& path, const std::filesystem::path& cache,
    bool compact = std::getenv("METALLIC_TEST_STREAM_COMPACT_SHADING") != nullptr)
{
    RenderGraph graph;
    Json camera = {{"eye", {0,0,3}}, {"center",{0,0,0}}, {"up",{0,1,0}}, {"fovDegrees",60}, {"znear",.001}, {"zfar",20}, {"reversedZ",true}};
    graph.addNode("VisibilityBufferPass", "Raster", {{"path",path.generic_string()}, {"streamAssetPath",cache.generic_string()},
        {"autoBuildStreamAsset",false},
        {"compactShadingAttributes", compact},
        {"maxResidentPages",32}, {"maxLockedFallbackPages",32}, {"maxActiveGroups",128}, {"maxGpuPageRequests",128},
        {"maxTraversalWorkers",32}, {"maxTraversalWorkItems",256}, {"autoLod",false}, {"lodLevel",0},
        {"instanceHzbCull",false}, {"meshletHzbCull",false}, {"meshletNormalConeCull",false}, {"hybridRaster",false},
        {"camera",camera}});
    graph.addNode("VisibilityBufferDeferredPass", "Deferred", {{"lightingMode","realtime"}, {"debugView","baseColor"},
        {"materialBinning",false}, {"shadow.enabled",false}, {"accumulate",false}});
    graph.addEdge("Raster.visibility", "Deferred.visibility");
    graph.addEdge("Raster.depth", "Deferred.depth");
    graph.addEdge("Raster.rasterInfo", "Deferred.rasterInfo");
    graph.addNode("FinalBlitPass", "Output");
    graph.addEdge("Deferred.color", "Output.source");
    graph.markOutput("Output.color");
    return graph;
}

void requireSharedMaterialGeometry(const std::filesystem::path& cache,
    std::span<const uint32_t> materialIndices,
    scene::MeshletStreamPayloadCompression compression = scene::MeshletStreamPayloadCompression::Reference)
{
    scene::MeshletStreamAsset asset;
    std::string log;
    require(asset.open(cache, log), log);
    require(asset.primitiveCount() == 1 && asset.geometryCount() == 1,
        "Material variants must share one cooked geometry");
    require(asset.instanceCount() == materialIndices.size(), "Shared geometry lost source instances");
    for (const auto& page : asset.pages()) {
        require(page.compressionMode == uint32_t(compression), "Unexpected material fixture compression");
    }
    for (size_t index = 0; index < materialIndices.size(); ++index) {
        const auto& instance = asset.instances()[index];
        require(instance.primitiveIndex == 0 && instance.renderNodeIndex == index &&
            instance.materialIndex == materialIndices[index],
            "Shared geometry lost an instance material binding");
    }
}

class StreamMaterialShadingTest final : public RHITest {
public:
    StreamMaterialShadingTest() { type = RHITestType::Rendering; name = "stream_material_shading"; }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto directory = std::filesystem::absolute(context.outputDirectory);
            const auto path = materialFixture(directory);
            const auto cache = directory / "Z4.meshstream.bin";
            std::string log;
            require(scene::buildMeshletStreamAssetOffline({.sourcePath=path, .outputPath=cache,
                .compressionMode=scene::MeshletStreamPayloadCompression::Reference}, log), log);
            requireSharedMaterialGeometry(cache, std::array<uint32_t, 3>{257, 258, 259});
            std::map<std::string, std::vector<uint32_t>> reference;
            Json report = Json::array();
            for (bool metadataOnly : {false,true}) {
                scene::SceneDocument scene;
                require(metadataOnly ? scene.loadStreamMetadata(path) : scene.load(path), scene.lastLoadResult().error);
                require(scene.materials()[257].specularTexture.textureIndex == 0 && scene.materials()[259].unlit,
                    "Specular/unlit import lost material data");
                require(scene.materials()[258].alphaMode == "MASK" && scene.renderNodes()[1].materialIndex == 258,
                    "Masked fixture material assignment was lost");
                RenderGraphPreviewRenderer preview;
                preview.bindRuntimeScene(&scene);
                require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false)), preview.lastLog());
                preview.setEnvironment({.enabled=false});
                auto lighting = scene.lighting(); lighting.autoExposure.enabled=false; lighting.exposureEV100=0;
                environment::WorldEnvironment celestial;
                auto& light = celestial.sun;
                light.enabled = true;
                light.illuminance = 3.0;
                light.direction = float3(-.2f, -.3f, -1.0f);
                preview.setWorldEnvironment(celestial);
                preview.setLighting(lighting);
                auto graph = materialGraph(path, cache);
                auto render = [&]() { require(bool(preview.render(graph, 256,128)), preview.lastLog()); };
                for (const char* debug : {"baseColor","uv","shadingNormal","mappedNormal","tangent","bitangent","normalTexture","final"}) {
                    graph.setNodeRuntimeProperty(graph.findNode("Deferred")->id, "debugView",debug);
                    for (uint32_t frame=0; frame<8u; ++frame) { render(); }
                    const std::string label = std::string(metadataOnly ? "stream-" : "decoded-") + debug;
                    require(saveRgba8Png(directory/(label+".png"), reinterpret_cast<const uint8_t*>(preview.pixels().data()),256,128,log),log);
                    if (std::string_view(debug) == "mappedNormal") {
                        uint32_t holes = 0, surfaces = 0;
                        for (uint32_t y = 43; y < 85; ++y) { for (uint32_t x = 114; x < 142; ++x) {
                            if ((preview.pixels()[y * 256 + x] & 0xffffffu) == 0) { ++holes; } else { ++surfaces; }
                        }}
                        require(holes > 300 && surfaces > 300, label + " alpha mask has no holes: " + std::to_string(holes));
                    }
                    if (!metadataOnly) { reference[debug]=preview.pixels(); continue; }
                    const auto& expected=reference.at(debug); double error=0; uint32_t pixels=0,outliers=0;
                    for (uint32_t y=1;y<127;++y) { for (uint32_t x=1;x<255;++x) {
                        const size_t i=y*256+x;
                        if (!(expected[i]&0xffffff) || !(expected[i-1]&0xffffff) || !(expected[i+1]&0xffffff) ||
                            !(expected[i-256]&0xffffff) || !(expected[i+256]&0xffffff)) { continue; }
                        ++pixels; uint32_t maximum=0;
                        for (uint32_t shift : {0u,8u,16u}) { auto delta=uint32_t(std::abs(int((expected[i]>>shift)&255)-int((preview.pixels()[i]>>shift)&255))); error+=delta; maximum=std::max(maximum,delta); }
                        outliers+=maximum>3;
                    }}
                    report.push_back({{"view",debug},{"pixels",pixels},{"meanError",error/std::max(1u,pixels*3)},{"outliers",outliers}});
                    { std::ofstream out(directory/"Z4Comparison.json"); out<<report.dump(2); }
                    require(pixels>300 && error/(pixels*3)<.7 && double(outliers)/pixels<.03, std::string(debug)+" decoded/metadata mismatch: "+report.back().dump());
                    const auto hardware=preview.pixels();
                    graph.setNodeRuntimeProperty(graph.findNode("Raster")->id,"hybridRaster",true);
                    graph.setNodeRuntimeProperty(graph.findNode("Raster")->id,"softwareRasterMaxPixels",1024.f);
                    render();
                    uint32_t coverageMismatch=0;
                    for(size_t i=0;i<hardware.size();++i) { coverageMismatch+=((hardware[i]&0xffffff)==0)!=((preview.pixels()[i]&0xffffff)==0); }
                    require(coverageMismatch<12, "HW/hybrid alpha coverage mismatch");
                    graph.setNodeRuntimeProperty(graph.findNode("Raster")->id,"hybridRaster",false);
                }
                // Exercise dynamic Coverage with a source material ID above 255,
                // after the stream's geometry and material snapshot are resident.
                graph.setNodeRuntimeProperty(graph.findNode("Deferred")->id, "debugView", "mappedNormal");
                for (uint32_t step = 0; step < 3; ++step) {
                    auto material = scene.materials()[258];
                    material.valueProgram = R"({"version":1,"coverage":{"op":"parameter","index":0}})";
                    material.valueParameters[0] = step == 1 ? 0.0f : 1.0f;
                    require(scene.setMaterialProperties(258, material), "Stream Coverage parameter edit failed");
                    for (uint32_t frame = 0; frame < 8; ++frame) { render(); }
                    uint32_t surfaces = 0;
                    for (uint32_t y = 43; y < 85; ++y) { for (uint32_t x = 114; x < 142; ++x) {
                        surfaces += (preview.pixels()[y * 256 + x] & 0xffffffu) != 0;
                    }}
                    require(step == 1 ? surfaces < 12 : surfaces > 1000,
                        "Coverage did not update streamed visibility: " + std::to_string(surfaces));
                    const std::string label = "coverage-" + std::to_string(step);
                    if (!metadataOnly) { reference[label] = preview.pixels(); }
                    else {
                        uint32_t mismatch = 0;
                        const auto& expected = reference.at(label);
                        for (size_t i = 0; i < expected.size(); ++i) {
                            mismatch += ((expected[i] & 0xffffffu) == 0) != ((preview.pixels()[i] & 0xffffffu) == 0);
                        }
                        require(mismatch < 12, "Dynamic Coverage differs between metadata and decoded imports");
                        graph.setNodeRuntimeProperty(graph.findNode("Raster")->id, "hybridRaster", true);
                        graph.setNodeRuntimeProperty(graph.findNode("Raster")->id, "softwareRasterMaxPixels", 1024.f);
                        render();
                        mismatch = 0;
                        for (size_t i = 0; i < expected.size(); ++i) {
                            mismatch += ((expected[i] & 0xffffffu) == 0) != ((preview.pixels()[i] & 0xffffffu) == 0);
                        }
                        require(mismatch < 12, "Dynamic Coverage differs in hybrid raster");
                        graph.setNodeRuntimeProperty(graph.findNode("Raster")->id, "hybridRaster", false);
                    }
                }
            }
            return RHITestResult::pass("Shared geometry preserves instance PBR, unlit, MASK, sidedness, mirrored TBN and material ID 257");
        } catch(const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(StreamMaterialShadingTest);

// Coverage.slang uses the stream frame counter modulo 64. A binning
// change can rebuild the graph, so the preview execution ID is not a seed.
constexpr uint32_t kBlendPhases = 64;

uint32_t blendPhase(const RenderGraphPreviewRenderer& preview)
{
    for (const auto& sample : preview.executionStats().streaming) {
        if (sample.passName == "Raster") { return uint32_t(sample.frameIndex % kBlendPhases); }
    }
    throw std::runtime_error("Missing raster frame for stochastic BLEND comparison");
}

// Half-opacity unlit red in front of unlit blue. No temporal resolve, so
// each sample must see one surface. The grazing curve slightly increases
// coverage for the authored oblique normals in this fixture.
using BlendCycle = std::array<std::vector<uint32_t>, kBlendPhases>;

Json checkBlendCycle(const BlendCycle& cycle)
{
    uint32_t redSamples = 0, samples = 0, darkGlass = 0;
    uint32_t minimum = kBlendPhases, maximum = 0;
    std::array<uint32_t, kBlendPhases> glassHits{};
    for (uint32_t y = 46; y < 82; ++y) {
        for (uint32_t x = 100; x < 115; ++x) {
            uint32_t hits = 0;
            for (uint32_t phase = 0; phase < kBlendPhases; ++phase) {
                const auto& pixels = cycle[phase];
                const auto pixel = pixels[y * 256 + x];
                const uint32_t red = pixel & 255u, blue = (pixel >> 16) & 255u;
                require(red > blue * 2 || blue > red * 2, "BLEND sample is neither foreground nor background");
                hits += red > blue * 2;
                glassHits[phase] += (pixels[y * 256 + (256 - x)] & 0xffffffu) == 0u;
                ++samples;
            }
            minimum = std::min(minimum, hits);
            maximum = std::max(maximum, hits);
            redSamples += hits;
        }
    }
    const double fraction = double(redSamples) / samples;
    // Interpolating the four vertex view cosines across this rectangle
    // gives mean opacity 0.51638 and 31..35 hits for all phase rotations.
    // Allow a hit at either edge and 0.006 on the mean for finite sampling.
    require(minimum >= 30 && maximum <= 36 && std::abs(fraction - .51638) < .006,
        "Expected stochastic fabric coverage, hits per pixel " + std::to_string(minimum) +
        ".." + std::to_string(maximum) + ", mean " + std::to_string(fraction));
    for (const uint32_t hits : glassHits) {
        require(hits > (samples / kBlendPhases) * 9 / 10, "Unlit glass without an environment sees geometry behind it");
        darkGlass += hits;
    }
    return {{"samples", samples}, {"foreground", redSamples}, {"coverage", fraction}, {"minimumHits", minimum},
        {"maximumHits", maximum}, {"darkGlass", darkGlass}};
}

class StreamMaterialTransmissionTest final : public RHITest {
public:
    StreamMaterialTransmissionTest() { type = RHITestType::Rendering; name = "stream_material_transmission"; }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto directory = std::filesystem::absolute(context.outputDirectory / "transmission");
            std::filesystem::create_directories(directory);
            const auto path = materialFixture(directory);
            Json root;
            { std::ifstream input(path); input >> root; }
            root["materials"][257] = {{"doubleSided",true}, {"extensions",{{"KHR_materials_unlit",Json::object()}}},
                {"pbrMetallicRoughness",{{"baseColorFactor",{.05,.1,.8,1}},{"metallicFactor",0}}}};
            root["materials"][258] = {{"doubleSided",true}, {"alphaMode","BLEND"},
                {"extensions",{{"KHR_materials_unlit",Json::object()}}},
                {"pbrMetallicRoughness",{{"baseColorFactor",{.8,.05,.05,.5}},{"metallicFactor",0}}}};
            root["materials"][259] = {{"doubleSided",true},
                {"pbrMetallicRoughness",{{"baseColorFactor",{1,1,1,1}},{"metallicFactor",0},{"roughnessFactor",0}}},
                {"extensions",{{"KHR_materials_transmission",{{"transmissionFactor",1}}},{"KHR_materials_ior",{{"ior",1}}}}}};
            root["nodes"][0] = {{"mesh",0},{"translation",{0,0,-.4}},{"scale",{4,2,1}}};
            root["nodes"][1] = {{"mesh",1},{"translation",{-.55,0,0}}};
            root["nodes"][2] = {{"mesh",2},{"translation",{.55,0,0}}};
            // A cutout behind glass must not be reached by raster surface shading.
            root["materials"].push_back({{"doubleSided",true},{"alphaMode","MASK"},{"alphaCutoff",.5},
                {"extensions",{{"KHR_materials_unlit",Json::object()}}},
                {"pbrMetallicRoughness",{{"baseColorFactor",{1,.05,.05,1}},
                    {"baseColorTexture",{{"index",0}}},{"metallicFactor",0}}}});
            root["meshes"].push_back(root["meshes"][1]);
            root["meshes"][3]["primitives"][0]["material"] = 260;
            root["nodes"].push_back({{"mesh",3},{"translation",{.55,0,-.2}}});
            root["scenes"][0]["nodes"].push_back(3);
            { std::ofstream output(path); output << root.dump(2); }
            const auto cache = directory / "Z4.meshstream.bin";
            std::string log;
            require(scene::buildMeshletStreamAssetOffline({.sourcePath=path,.outputPath=cache,
                .compressionMode=scene::MeshletStreamPayloadCompression::Reference},log),log);
            requireSharedMaterialGeometry(cache, std::array<uint32_t, 4>{257, 258, 259, 260});
            scene::SceneDocument scene;
            // A preceding source shifts every material ID, while the cache keeps
            // source-local bindings. Stream ray hits must use runtime instance IDs.
            const auto prefixPath = directory / "MaterialPrefix.gltf";
            const Json prefix = {{"asset", {{"version", "2.0"}}}, {"scene", 0},
                {"scenes", {{{"nodes", Json::array()}}}}, {"nodes", Json::array()},
                {"materials", {{{"name", "Prefix"}}}}};
            { std::ofstream output(prefixPath); output << prefix.dump(); }
            require(scene.compose({
                {.id="prefix", .path=prefixPath}, {.id="shared", .path=path}}, log, path), log);
            require(scene.materialIndexForSource("shared", 257) == 258,
                "Composed fixture did not rebase material bindings");
            {
                bench::TestDevice device;
                require(bool(bench::createTestDevice(context, {.applicationName="Shared material binding regression",
                    .enableValidation=context.enableValidation, .enableBindlessDescriptorHeap=true,
                    .enableShaderObject=true}).transform([&](auto value) { device=std::move(value); })),
                    "Cannot create material binding test device");
                MeshletStreamRuntime runtime;
                require(bool(runtime.initialize(*device, {.sourcePath=path, .streamAssetPath=cache,
                    .maxResidentBytes=1ull<<20, .maxResidentPages=32, .maxLockedFallbackPages=32,
                    .maxGpuPageRequests=128, .maxGpuPageUnloadRequests=128, .maxActiveGroups=128,
                    .maxRasterCandidates=128, .maxTraversalWorkers=32, .maxTraversalWorkItems=256,
                    .pageLoadConcurrency=0, .queuedFrameCount=1}, log)), log);
                require(bool(runtime.syncRuntimeScene(scene, log)), log);
                Buffer* buffer=runtime.deferredGpuResources().instanceBuffer;
                const auto* instances=static_cast<const MeshletStreamGPUInstance*>(buffer->map());
                require(instances != nullptr, "Cannot read shared material instance bindings");
                bool validBindings=true;
                for (uint32_t index=0; index<4; ++index) {
                    validBindings &= instances[index].primitiveIndex == 0 &&
                        instances[index].materialIndex == 258 + index;
                }
                buffer->unmap();
                require(validBindings, "Shared geometry lost runtime material rebasing in GPU bindings");
            }
            // The pixel regression exercises a complete metadata-only stream.
            require(scene.loadStreamMetadata(path),scene.lastLoadResult().error);
            RenderGraphPreviewRenderer preview;
            preview.bindRuntimeScene(&scene);
            require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation,true,false)),preview.lastLog());
            preview.setEnvironment({.enabled=false});
            auto lighting=scene.lighting(); lighting.lights.clear(); lighting.autoExposure.enabled=false;
            preview.setLighting(lighting);
            auto graph=materialGraph(path,cache);
            const auto raster=graph.findNode("Raster")->id, deferred=graph.findNode("Deferred")->id;
            graph.setNodeRuntimeProperty(raster,"enableClusterRtx",false);
            graph.setNodeRuntimeProperty(deferred,"debugView","final");
            // Stream deferred must render without continuation/TLAS bindings by default.
            BlendCycle reference;
            const auto render = [&] { require(bool(preview.render(graph,256,128)), preview.lastLog()); };
            const auto compare = [&](const char* policy, bool record, bool binned) {
                std::array<bool, kBlendPhases> seen{};
                uint32_t maxChanged = 0;
                for (uint32_t frame = 0; frame < kBlendPhases; ++frame) {
                    render();
                    const uint32_t phase = blendPhase(preview);
                    require(!seen[phase], std::string(policy) + " repeated BLEND phase " + std::to_string(phase));
                    seen[phase] = true;
                    const auto& pixels = preview.pixels();
                    require(pixels.size() == 256 * 128, "Incorrect BLEND image extent");
                    if (record) {
                        reference[phase] = pixels;
                    } else {
                        uint32_t changed = 0;
                        for (size_t i = 0; i < pixels.size(); ++i) { changed += pixels[i] != reference[phase][i]; }
                        maxChanged = std::max(maxChanged, changed);
                        require(binned ? changed < 16 : changed == 0,
                            std::string(policy) + " changed " + std::to_string(changed) +
                            " pixels at BLEND phase " + std::to_string(phase));
                    }
                }
                return maxChanged;
            };
            const auto save = [&](const char* file) {
                require(saveRgba8Png(directory/file, reinterpret_cast<const uint8_t*>(preview.pixels().data()),
                    256,128,log), log);
            };
            for (uint32_t frame = 0; frame < 8; ++frame) { render(); }
            compare("Default", true, false);
            save("BlendAndGlassDefault.png");
            Json evidence = checkBlendCycle(reference);
            evidence["phases"] = kBlendPhases;
            graph.setNodeRuntimeProperty(deferred,"supplementaryPathTracing",false);
            evidence["explicitOffMaxChanged"] = compare("Explicit off", false, false);
            graph.setNodeRuntimeProperty(deferred,"supplementaryPathTracing",true);
            evidence["legacyOnMaxChanged"] = compare("Legacy continuation", false, false);
            save("BlendAndGlass.png");
            graph.setNodeRuntimeProperty(deferred,"materialBinning",true);
            for (uint32_t frame = 0; frame < 8; ++frame) { render(); }
            evidence["binnedMaxChanged"] = compare("Binned resolve", false, true);
            graph.setNodeRuntimeProperty(deferred,"materialBinning",false);
            graph.setNodeRuntimeProperty(deferred,"supplementaryPathTracing",false);
            for (uint32_t frame = 0; frame < 8; ++frame) { render(); }
            evidence["restoredMaxChanged"] = compare("Restored default", false, false);
            std::ofstream output(directory/"BlendAndGlass.json");
            output << evidence.dump(2);
            output.close();
            require(bool(output), "Cannot write BlendAndGlass.json");
            return RHITestResult::pass("All BLEND phases matched across stream policies, with glass remaining occluded");
        } catch(const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(StreamMaterialTransmissionTest);

// Compare equivalent factorizations of a single base color. The oblique
// normal makes the coverage depend on linear luminance. Use the mapped
// normal view to observe only the winner, independent of display color.
class StreamBlendColorTest final : public RHITest {
public:
    StreamBlendColorTest() { type = RHITestType::Rendering; name = "stream_blend_color_coverage"; }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto root = std::filesystem::absolute(context.outputDirectory / "BlendColor");
            std::filesystem::create_directories(root);
            Json evidence;
            evidence["workingSpace"] = sceneWorkingColorSpace() == SceneWorkingColorSpace::ACEScg ? "acescg" : "rec709";
            constexpr std::array<uint8_t, 4> texel{128, 64, 32, 254};
            // Strongly chromatic tint separates modulation before and
            // after conversion to the working space.
            constexpr std::array<float, 4> tint{.97f, .02f, .035f, .38f};
            constexpr uint32_t samples = 12 * 30 * kBlendPhases;
            enum class Source { SRGBFactor, Neutral, LinearFactor, PNG, LinearPNG, AP1PNG, BC7SRGB, BC7UNORM };
            std::map<Source, std::vector<float>> transmittance;
            const auto capture = [&](const std::string& name, Source encoding) {
                const bool linear = encoding == Source::LinearFactor || encoding == Source::BC7UNORM;
                const bool ktx = encoding == Source::BC7SRGB || encoding == Source::BC7UNORM;
                const bool declared = encoding == Source::LinearPNG || encoding == Source::AP1PNG;
                const bool textured = ktx || declared || encoding == Source::PNG;
                std::string log;
                const auto directory = root / name;
                const auto path = materialFixture(directory);
                Json gltf;
                { std::ifstream input(path); input >> gltf; }
                auto factor = tint;
                if (encoding == Source::AP1PNG) {
                    // Choose a Rec.709 tint so that multiplication in AP1
                    // recovers the same color as the sRGB factorization.
                    color::RGB target{};
                    for (size_t i = 0; i < 3; ++i) {
                        target[i] = tint[i] * color::decodeSRGB(texel[i] / 255.f);
                    }
                    auto ap1 = color::rec709ToACEScg(target);
                    for (size_t i = 0; i < 3; ++i) { ap1[i] /= texel[i] / 255.f; }
                    const auto rec709 = color::ACEScgToRec709(ap1);
                    std::copy(rec709.begin(), rec709.end(), factor.begin());
                } else if (!textured) {
                    for (size_t i = 0; i < 3; ++i) {
                        const float v = texel[i] / 255.f;
                        factor[i] *= linear ? v : color::decodeSRGB(v);
                    }
                    factor[3] *= texel[3] / 255.f;
                    if (encoding == Source::Neutral) {
                        // A second Rec.709 transform on the uploaded factor
                        // changes the red sample but leaves this gray unchanged.
                        const float y = color::luminance(color::fromLinearRec709({factor[0], factor[1], factor[2]}));
                        factor[0] = factor[1] = factor[2] = y;
                    }
                }
                Json pbr{{"baseColorFactor", factor}, {"metallicFactor", 0}};
                if (textured) {
                    pbr["baseColorTexture"] = {{"index", 0}};
                    if (ktx) {
                        const auto image = bench::makeKtx(directory, "Color.ktx2", linear ? 145 : 146, "rgba", 8, 8);
                        gltf["images"][0] = {{"uri", image.filename().string()}, {"mimeType", "image/ktx2"}};
                    } else {
                        std::array<uint8_t, 8 * 8 * 4> pixels;
                        for (size_t i = 0; i < pixels.size(); i += 4) {
                            std::copy(texel.begin(), texel.end(), pixels.begin() + i);
                        }
                        require(saveRgba8Png(directory / "Color.png", pixels.data(), 8, 8, log), log);
                        gltf["images"][0] = {{"uri", "Color.png"}};
                    }
                }
                gltf["materials"][258] = {{"doubleSided", true}, {"alphaMode", "BLEND"}, {"pbrMetallicRoughness", pbr}};
                gltf["nodes"] = {{{"mesh", 1}, {"rotation", {0, .3826834324, 0, .9238795325}}}};
                gltf["scenes"][0]["nodes"] = {0};
                std::ofstream sourceFile(path);
                sourceFile << gltf.dump(2);
                sourceFile.close();
                require(bool(sourceFile), name+": cannot write BLEND fixture");
                const auto cache = directory / "Color.meshstream.bin";
                require(scene::buildMeshletStreamAssetOffline({.sourcePath=path,.outputPath=cache,
                    .compressionMode=scene::MeshletStreamPayloadCompression::Reference}, log), log);
                scene::SceneDocument scene;
                require(scene.loadStreamMetadata(path), scene.lastLoadResult().error);
                if (declared) {
                    // Texture bindings and their color tags belong to the material asset.
                    const auto definition = material::defaultOpenPBRDefinition();
                    std::ofstream file(directory / "OpenPBR.materialdef");
                    file << material::serializeMaterialDefinition(definition);
                    file.close();
                    require(bool(file), name+": cannot save the material definition");
                    material::MaterialAssetLibrary library(directory);
                    material::MaterialInstance instance;
                    auto authored = scene.materials()[258];
                    authored.baseColorTexture.colorMetadata = {
                        TextureSemantic::Color, encoding == Source::AP1PNG ? kACEScg : kLinearRec709};
                    require(material::createMaterialInstance(authored, "asset://OpenPBR.materialdef", definition,
                        [](auto slot, auto) { return "imported://" + std::string(slot); }, instance, log), log);
                    require(library.save("asset://Color.material", instance, log), log);
                    require(scene.setMaterialAsset(258, "asset://Color.material", directory, log), log);
                    require(scene.materials()[258].baseColorTexture == authored.baseColorTexture,
                        name+": imported texture binding or color metadata changed");
                }
                RenderGraphPreviewRenderer preview;
                preview.bindRuntimeScene(&scene);
                require(bool(initializeSharedPreview(preview, context.enableValidation, true, false)), preview.lastLog());
                preview.setEnvironment({.enabled=false});
                auto lighting = scene.lighting();
                lighting.autoExposure.enabled = false;
                preview.setLighting(lighting);
                auto graph = materialGraph(path, cache);
                graph.setNodeRuntimeProperty(graph.findNode("Raster")->id,"enableClusterRtx",false);
                graph.setNodeRuntimeProperty(graph.findNode("Deferred")->id,"debugView","mappedNormal");
                std::vector<uint8_t> mask(samples);
                std::array<bool, kBlendPhases> seen{};
                for (uint32_t frame = 0; frame < 8 + kBlendPhases; ++frame) {
                    require(bool(preview.render(graph,256,128)), preview.lastLog());
                    if (frame < 8) { continue; }
                    require(preview.pixels().size() == 256 * 128, "Unexpected BLEND mask extent");
                    const auto phase = blendPhase(preview);
                    require(!seen[phase], name+": repeated BLEND phase");
                    seen[phase] = true;
                    size_t offset = phase * (samples / kBlendPhases);
                    for (uint32_t y = 49; y < 79; ++y) {
                        for (uint32_t x = 122; x < 134; ++x) {
                            mask[offset++] = (preview.pixels()[y * 256 + x] & 0xffffffu) != 0;
                        }
                    }
                }
                const auto foreground = std::count(mask.begin(), mask.end(), uint8_t(1));
                require(foreground > samples/4 && foreground < samples*9/10, name+": missing partial coverage");
                evidence["hits"][name] = foreground;
                std::ofstream output(directory / "Mask.u8", std::ios::binary);
                output.write(reinterpret_cast<const char*>(mask.data()), mask.size());
                output.close();
                require(bool(output), name+": cannot write BLEND mask");

                // Reuse the same single-layer fixture and camera for the analytical path.
                const auto* raster = graph.findNode("Raster");
                const auto* deferred = graph.findNode("Deferred");
                auto rasterProperties = raster->properties;
                rasterProperties["oitAlphaBlend"] = true;
                rasterProperties["oitNodeBudget"] = 65536;
                auto deferredProperties = deferred->properties;
                deferredProperties["shadeOitAlphaBlend"] = true;
                require(graph.setNodeProperties(raster->id, std::move(rasterProperties)) &&
                    graph.setNodeProperties(deferred->id, std::move(deferredProperties)), name+": cannot enable OIT");
                require(graph.addEdge("Raster.oitHead", "Deferred.oitHead") &&
                    graph.addEdge("Raster.oitNodes", "Deferred.oitNodes") &&
                    graph.markOutput("Deferred.transparentLayer"), name+": cannot connect OIT");
                require(bool(preview.render(graph, 256, 128, "Output.color", false)), preview.lastLog());
                std::vector<std::byte> layer;
                Format format{};
                require(bool(preview.readbackOutput("Deferred.transparentLayer", layer, &format)), preview.lastLog());
                require(format == Format::RGBA16Sfloat && layer.size() == 256 * 128 * 8, name+": unexpected OIT layer");
                auto& alpha = transmittance[encoding];
                for (uint32_t y = 49; y < 79; ++y) {
                    for (uint32_t x = 122; x < 134; ++x) {
                        uint16_t half;
                        std::memcpy(&half, layer.data() + ((y * 256 + x) * 4 + 3) * sizeof(half), sizeof(half));
                        const float value = meshopt_dequantizeHalf(half);
                        require(value > 0 && value < 1, name+": missing partial OIT transmittance");
                        alpha.push_back(value);
                    }
                }
                return mask;
            };
            const auto differences = [](const auto& a, const auto& b) {
                uint32_t result = 0;
                for (size_t i = 0; i < a.size(); ++i) { result += a[i] != b[i]; }
                return result;
            };
            const auto srgb = capture("SRGBFactor", Source::SRGBFactor);
            const auto neutral = capture("Neutral", Source::Neutral);
            const auto linear = capture("LinearFactor", Source::LinearFactor);
            const auto png = capture("PNG", Source::PNG);
            const auto linearPng = capture("LinearPNG", Source::LinearPNG);
            const auto ap1Png = capture("AP1PNG", Source::AP1PNG);
            const auto bcSrgb = capture("BC7SRGB", Source::BC7SRGB);
            const auto bcLinear = capture("BC7UNORM", Source::BC7UNORM);
            const auto control = differences(srgb, linear);
            const auto factorError = differences(srgb, neutral);
            const auto pngError = differences(srgb, png);
            const auto linearPngError = differences(linear, linearPng);
            const auto ap1PngError = differences(srgb, ap1Png);
            const auto srgbError = differences(srgb, bcSrgb);
            const auto linearError = differences(linear, bcLinear);
            const auto oitError = [&](Source a, Source b) {
                float error = 0;
                for (size_t i = 0; i < transmittance.at(a).size(); ++i) {
                    error = std::max(error, std::abs(transmittance.at(a)[i] - transmittance.at(b)[i]));
                }
                return error;
            };
            const float oitControl = oitError(Source::SRGBFactor, Source::LinearFactor);
            const float oitEquivalent = std::max({oitError(Source::SRGBFactor, Source::Neutral),
                oitError(Source::SRGBFactor, Source::PNG), oitError(Source::SRGBFactor, Source::AP1PNG),
                oitError(Source::SRGBFactor, Source::BC7SRGB), oitError(Source::LinearFactor, Source::LinearPNG),
                oitError(Source::LinearFactor, Source::BC7UNORM)});
            evidence["oitMaxTransmittanceError"] = {{"transferControl", oitControl}, {"equivalent", oitEquivalent}};
            evidence["samples"] = samples;
            evidence["differences"] = {{"transferControl", control}, {"Neutral", factorError}, {"PNG", pngError},
                {"LinearPNG", linearPngError}, {"AP1PNG", ap1PngError},
                {"BC7SRGB", srgbError}, {"BC7UNORM", linearError}};
            std::ofstream report(root / "Comparison.json");
            report << evidence.dump(2);
            report.close();
            require(bool(report), "Cannot write BLEND coverage comparison");
            require(control > samples/100, "BLEND did not respond to different linear albedos");
            // Opacity and final transmittance are each rounded to binary16.
            require(oitControl > .005f && oitEquivalent <= .001f,
                "OIT coverage does not preserve working-space luminance: " + evidence.dump());
            // Allow a small number of threshold crossings for hardware sRGB
            // conversion and floating-point rounding at the color boundary.
            require(factorError <= samples / 1000 && pngError <= samples / 1000 &&
                linearPngError <= samples / 1000 && ap1PngError <= samples / 1000 &&
                linearError <= samples / 1000 && srgbError <= samples / 500,
                "BLEND coverage depends on base color encoding: " + evidence.dump());
            return RHITestResult::pass("Factor, PNG and BC7 BLEND masks agree across 64 phases");
        } catch (const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(StreamBlendColorTest);

class StreamMaterialShadowTest final : public RHITest {
public:
    StreamMaterialShadowTest() { type=RHITestType::Rendering; name="stream_material_shadow"; }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto directory=std::filesystem::absolute(context.outputDirectory/"shadow");
            std::filesystem::create_directories(directory);
            const auto path=materialFixture(directory);
            Json root;
            { std::ifstream input(path); input>>root; }
            root["materials"][257]={{"doubleSided",true},
                {"pbrMetallicRoughness",{{"baseColorFactor",{.8,.8,.8,1}},{"metallicFactor",0}}}};
            root["nodes"]={{{"mesh",0},{"translation",{0,0,-.6}},{"scale",{5,2,1}}},{{"mesh",1}}};
            root["scenes"][0]["nodes"]={0,1};
            { std::ofstream output(path); output<<root.dump(2); }
            auto cache=directory/"Z4.meshstream.bin";
            std::string log;
            require(scene::buildMeshletStreamAssetOffline({.sourcePath=path,.outputPath=cache,
                .compressionMode=scene::MeshletStreamPayloadCompression::Reference},log),log);
            requireSharedMaterialGeometry(cache, std::array<uint32_t, 2>{257, 258});
            std::vector<uint32_t> reference;
            for(bool metadataOnly : {false,true}) {
                scene::SceneDocument scene;
                require(metadataOnly ? scene.loadStreamMetadata(path) : scene.load(path),scene.lastLoadResult().error);
                RenderGraphPreviewRenderer preview;
                preview.bindRuntimeScene(&scene);
                require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation,true,false)),preview.lastLog());
                preview.setEnvironment({.enabled=false});
                auto lighting=scene.lighting(); lighting.autoExposure.enabled=false;
                environment::WorldEnvironment celestial;
                auto& sun = celestial.sun; sun.enabled=true; sun.illuminance=3; sun.angularRadius=0;
                sun.direction=float3(2,0,-1); preview.setWorldEnvironment(celestial); preview.setLighting(lighting);
                auto graph=materialGraph(path,cache);
                const auto raster=graph.findNode("Raster")->id, deferred=graph.findNode("Deferred")->id;
                graph.setNodeRuntimeProperty(raster,"enableClas",true);
                graph.setNodeRuntimeProperty(raster,"enableClusterRtx",true);
                graph.setNodeRuntimeProperty(raster,"maxClasBytes",16777216);
                graph.setNodeRuntimeProperty(deferred,"debugView","final");
                // This coverage fixture projects a horizontal Sun onto a vertical receiver.
                // Select it explicitly: automatic celestial selection excludes the horizon.
                graph.addNode("RayTracedShadowPass","Shadows",{{"rayTracedShadows",true},{"sigmaDenoise",false},{"shadowLightIndex",0},
                    {"shadowBias",.001},{"shadowDebug",true}});
                graph.addEdge("Raster.depth","Shadows.depth");
                graph.addEdge("Raster.rasterInfo","Shadows.rasterInfo");
                graph.addEdge("Raster.accelerationStructure","Shadows.accelerationStructure");
                graph.addEdge("Shadows.shadow","Deferred.shadow");
                graph.addEdge("Shadows.parameters","Deferred.shadowParameters");
                for(uint32_t frame=0;frame<8;++frame) { require(bool(preview.render(graph,256,128)),preview.lastLog()); }
                const auto& pixels=preview.pixels();
                require(saveRgba8Png(directory/(metadataOnly ? "Stream.png" : "Decoded.png"),
                    reinterpret_cast<const uint8_t*>(pixels.data()),256,128,log),log);
                if(!metadataOnly) { reference=pixels; continue; }
                uint32_t dark=0,lit=0,mismatch=0;
                // Projected cutout shadow lies to the right of the visible leaf.
                for(uint32_t y=43;y<85;++y) { for(uint32_t x=157;x<180;++x) {
                    const size_t i=y*256+x;
                    const uint32_t a=reference[i]&255u,b=pixels[i]&255u;
                    dark+=b<20; lit+=b>150; mismatch+=std::abs(int(a)-int(b))>8;
                }}
                require(dark>100 && lit>100 && mismatch<20,
                    "MASK shadow mismatch: dark="+std::to_string(dark)+", lit="+std::to_string(lit)+", mismatch="+std::to_string(mismatch));
            }
            return RHITestResult::pass("Stream CLAS MASK shadow holes match decoded-import CLAS coverage");
        } catch(const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(StreamMaterialShadowTest);

std::filesystem::path decodedGeometryProbe(const std::filesystem::path& source, const std::filesystem::path& directory)
{
    Json root;
    { std::ifstream input(source); input >> root; }
    std::vector<uint8_t> decoded;
    for (auto& view : root["bufferViews"]) {
        const auto extension = view.value("extensions", Json::object()).value("EXT_meshopt_compression", Json());
        const auto& stored = extension.is_null() ? view : extension;
        const auto path = source.parent_path() / root["buffers"][stored["buffer"].get<size_t>()]["uri"].get<std::string>();
        std::ifstream input(path,std::ios::binary);
        std::vector<uint8_t> bytes(stored["byteLength"].get<size_t>());
        input.seekg(stored.value("byteOffset",uint64_t(0)));
        require(bool(input.read(reinterpret_cast<char*>(bytes.data()),bytes.size())),"Cannot read probe view");
        decoded.resize((decoded.size()+15)&~size_t(15));
        const size_t offset=decoded.size(), size=view["byteLength"].get<size_t>();
        decoded.resize(offset+size);
        auto* destination=decoded.data()+offset;
        if (extension.is_null()) { require(bytes.size()==size,"Raw probe view size"); std::memcpy(destination,bytes.data(),size); }
        else {
            const size_t count=extension["count"],stride=extension["byteStride"];
            require(count*stride==size,"Compressed probe view size");
            const std::string mode=extension["mode"],filter=extension.value("filter","NONE");
            int result=-1;
            if(mode=="ATTRIBUTES") { result=meshopt_decodeVertexBuffer(destination,count,stride,bytes.data(),bytes.size()); }
            if(mode=="TRIANGLES") { result=meshopt_decodeIndexBuffer(destination,count,stride,bytes.data(),bytes.size()); }
            if(mode=="INDICES") { result=meshopt_decodeIndexSequence(destination,count,stride,bytes.data(),bytes.size()); }
            require(result==0,"Probe meshopt decode failed");
            if(filter=="OCTAHEDRAL") { meshopt_decodeFilterOct(destination,count,stride); }
            else if(filter=="QUATERNION") { meshopt_decodeFilterQuat(destination,count,stride); }
            else if(filter=="EXPONENTIAL") { meshopt_decodeFilterExp(destination,count,stride); }
            else { require(filter=="NONE","Unknown meshopt filter"); }
        }
        view["buffer"]=0; view["byteOffset"]=offset; view.erase("extensions");
    }
    root["buffers"]={{{"uri","Reference.bin"},{"byteLength",decoded.size()}}};
    for(const char* field : {"extensionsUsed","extensionsRequired"}) {
        if(root.contains(field)) { auto& list=root[field]; list.erase(std::remove(list.begin(),list.end(),Json("EXT_meshopt_compression")),list.end()); }
    }
    // Preserve authored BLEND and its textures. The stream visibility pass
    // applies stochastic coverage to both imports at the same frame phase.
    { std::ofstream output(directory/"Reference.bin",std::ios::binary); output.write(reinterpret_cast<const char*>(decoded.data()),decoded.size()); }
    const auto path=directory/"Reference.gltf";
    { std::ofstream output(path); output<<root.dump(); }
    return path;
}

class ZorahStreamMaterialProbesTest final : public RHITest {
public:
    ZorahStreamMaterialProbesTest() { type=RHITestType::Rendering; name="zorah_stream_material_probes"; }
    RHITestResult run(RHITestContext& context) override
    {
        const char* manifestPath=std::getenv("METALLIC_ZORAH_Z4_PROBES");
        if(!manifestPath) { return RHITestResult::skip("Set METALLIC_ZORAH_Z4_PROBES to the cooked Z2 probes.json"); }
        try {
            Json manifest,report=Json::array();
            { std::ifstream input(manifestPath); input>>manifest; }
            uint32_t executedProbes=0;
            for(const auto& probe : manifest["probes"]) {
                const std::string name=probe["name"];
                if(name!="StoneUdim" && name!="MaskedLeaves" && name!="TextureTransformBC4" && name!="MirroredInstances" &&
                    name!="InstancingNoTangent" && name!="Unlit" && name!="Glass" && name!="Blend" &&
                    !probe.value("runMaterialProbe",false)) { continue; }
                ++executedProbes;
                const auto directory=std::filesystem::absolute(context.outputDirectory/name);
                std::filesystem::create_directories(directory);
                const std::filesystem::path source=probe["path"].get<std::string>();
                auto cache=source; cache.replace_extension("meshstream.bin");
                if(probe.contains("cache")) { cache=probe.at("cache").get<std::string>(); }
                const bool captureRootCut=probe.value("captureRootCut",false);
                const bool fullBoundsView=probe.value("fullBoundsView",false);
                require(!fullBoundsView || captureRootCut,"fullBoundsView requires captureRootCut");
                scene::MeshletStreamAsset asset;
                std::string assetLog;
                require(asset.open(cache,assetLog),assetLog);
                std::set<uint32_t> terminalPages;
                for(const uint32_t group : asset.terminalGroups()) {
                    terminalPages.insert(asset.groups()[group].pageIndex);
                }
                uint64_t terminalGroups=0,terminalClusters=0,instanceGroups=0;
                for(const auto& instance : asset.instances()) {
                    require(instance.primitiveIndex<asset.primitiveCount(),"Probe instance primitive is invalid");
                    instanceGroups+=asset.primitives()[instance.primitiveIndex].groupCount;
                    for(const uint32_t group : asset.primitiveTerminalGroups(instance.primitiveIndex)) {
                        ++terminalGroups;
                        terminalClusters+=asset.groups()[group].clusterCount;
                    }
                }
                require(terminalGroups!=0 && instanceGroups<=UINT32_MAX/2,"Invalid probe root capacity");
                Json evidence{{"source",source.generic_string()},{"cache",cache.generic_string()},
                    {"terminalPages",terminalPages.size()},{"terminalInstanceGroups",terminalGroups},
                    {"terminalInstanceClusters",terminalClusters},
                    {"materialComparisonScope","LOD0 close-up of the largest authored triangle"}};
                const auto saveEvidence=[&]() {
                    std::ofstream output(directory/"ProbeEvidence.json");
                    output << evidence.dump(2);
                    output.close();
                    require(bool(output), name+": cannot save probe evidence");
                };
                const auto referencePath=decodedGeometryProbe(source,directory);
                std::map<std::string,std::vector<uint32_t>> reference;
                uint32_t referencePhase = 0;
                bool referenceBlend = false;
                float3 probeCenter(0.0f), probeDirection(0,0,1);
                float probeRadius=1;
                scene::Bounds fullBounds;
                for(bool metadataOnly : {false,true}) {
                    scene::SceneDocument scene;
                    require(metadataOnly ? scene.loadStreamMetadata(source) : scene.load(referencePath),scene.lastLoadResult().error);
                    const bool hasBlend = std::ranges::any_of(scene.materials(),
                        [](const auto& m) { return m.alphaMode == "BLEND"; });
                    if (!metadataOnly) { referenceBlend = hasBlend; }
                    require(hasBlend == referenceBlend && (name != "Blend" || hasBlend), name+": BLEND import mismatch");
                    RenderGraphPreviewRenderer preview;
                    preview.bindRuntimeScene(&scene);
                    require(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation,true,false)),preview.lastLog());
                    preview.setEnvironment({.enabled=false});
                    auto lighting=scene.lighting(); lighting.autoExposure.enabled=false;
                    auto graph=materialGraph(metadataOnly ? source : referencePath,cache);
                    const auto raster=graph.findNode("Raster")->id,deferred=graph.findNode("Deferred")->id;
                    const auto rasterProperties=[&]() {
                        const auto* node=graph.findNode("Raster");
                        auto properties=node->properties;
                        properties.merge_patch(node->runtimeProperties);
                        return properties;
                    };
                    if(!metadataOnly) {
                        // City-wide instance bounds and long, thin stalk bounds can
                        // produce empty probes. Frame the largest authored triangle.
                        const auto cross3=[](float3 a,float3 b) { return float3(a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x); };
                        const auto length3=[](float3 v) { return std::sqrt(v.x*v.x+v.y*v.y+v.z*v.z); };
                        float maximumArea=0;
                        std::vector<bool> visited(scene.renderPrimitives().size(),false);
                        for(const auto& instance : scene.renderNodes()) {
                            const auto& primitive=scene.renderPrimitives()[instance.renderPrimitiveIndex];
                            const auto& m=instance.worldMatrix;
                            if(fullBoundsView && primitive.localBounds.valid) {
                                for(uint32_t corner=0;corner<8;++corner) {
                                    const float3 point((corner&1) ? primitive.localBounds.max.x : primitive.localBounds.min.x,
                                        (corner&2) ? primitive.localBounds.max.y : primitive.localBounds.min.y,
                                        (corner&4) ? primitive.localBounds.max.z : primitive.localBounds.min.z);
                                    fullBounds.include((m*float4(point,1)).xyz);
                                }
                            }
                            if(visited[instance.renderPrimitiveIndex]) { continue; }
                            visited[instance.renderPrimitiveIndex]=true;
                            const float determinant=m.a00*(m.a11*m.a22-m.a12*m.a21)-m.a01*(m.a10*m.a22-m.a12*m.a20)+m.a02*(m.a10*m.a21-m.a11*m.a20);
                            for(size_t index=0;index+2<primitive.indices.size();index+=3) {
                                const float3 a=(m*float4(primitive.positions[primitive.indices[index]],1)).xyz;
                                const float3 b=(m*float4(primitive.positions[primitive.indices[index+1]],1)).xyz;
                                const float3 c=(m*float4(primitive.positions[primitive.indices[index+2]],1)).xyz;
                                const auto normal=cross3(b-a,c-a); const float area=length3(normal);
                                if(area<=maximumArea) { continue; }
                                maximumArea=area; probeCenter=(a+b+c)/3;
                                probeDirection=normal*((determinant<0 ? -1.f : 1.f)/area);
                                probeRadius=std::max({length3(a-probeCenter),length3(b-probeCenter),length3(c-probeCenter),.001f});
                            }
                        }
                        require(maximumArea>0,"Probe has no nondegenerate triangles");
                    }
                    // The directional source belongs to the world environment.
                    // Imported probes need not contain any local lights.
                    environment::WorldEnvironment celestial;
                    celestial.sun.enabled=true;
                    celestial.sun.illuminance=3;
                    celestial.sun.direction=-probeDirection;
                    require(preview.setWorldEnvironment(celestial),name+": failed to configure probe sun");
                    preview.setLighting(lighting);
                    const auto setCamera=[&](const float3& center,float radius) {
                        const auto eye=center+probeDirection*(radius*2.6f);
                        graph.setNodeRuntimeProperty(raster,"camera.eye",{eye.x,eye.y,eye.z});
                        graph.setNodeRuntimeProperty(raster,"camera.center",{center.x,center.y,center.z});
                        graph.setNodeRuntimeProperty(raster,"camera.up",std::abs(probeDirection.y)>.95f ? Json({0,0,1}) : Json({0,1,0}));
                        graph.setNodeRuntimeProperty(raster,"camera.znear",radius*.001f);
                        graph.setNodeRuntimeProperty(raster,"camera.zfar",radius*16);
                    };
                    setCamera(probeCenter,probeRadius);
                    // Test fixture capacities follow metadata; production budgets remain unchanged.
                    graph.setNodeRuntimeProperty(raster,"maxResidentPages",std::max<uint64_t>(512,asset.pageCount()));
                    graph.setNodeRuntimeProperty(raster,"maxLockedFallbackPages",std::max<uint64_t>(512,terminalPages.size()));
                    graph.setNodeRuntimeProperty(raster,"maxActiveGroups",std::max<uint64_t>(4096,instanceGroups));
                    graph.setNodeRuntimeProperty(raster,"maxTraversalWorkItems",std::max<uint64_t>(8192,instanceGroups*2));
                    graph.setNodeRuntimeProperty(raster,"enableClusterRtx",true);
                    graph.setNodeRuntimeProperty(raster,"enableClas",true);
                    graph.setNodeRuntimeProperty(raster,"maxClasBytes",134217728);
                    if(metadataOnly && probe.contains("runtimeProperties")) {
                        require(probe.at("runtimeProperties").is_object(),"runtimeProperties must be an object");
                        for(const auto& [key,value] : probe.at("runtimeProperties").items()) {
                            graph.setNodeRuntimeProperty(raster,key,value);
                        }
                    }
                    const bool instanceFrustumCull=rasterProperties().value("instanceFrustumCull",true);
                    const bool meshletFrustumCull=rasterProperties().value("meshletFrustumCull",true);
                    if((metadataOnly && captureRootCut) || (!metadataOnly && fullBoundsView)) {
                        if(fullBoundsView) {
                            require(fullBounds.valid,"Probe has no complete world bounds");
                            setCamera(fullBounds.center(),std::max(fullBounds.radius(),.001f));
                        }
                        if(metadataOnly) {
                            graph.setNodeRuntimeProperty(raster,"initialLoad",true);
                            graph.setNodeRuntimeProperty(raster,"autoLod",false);
                            graph.setNodeRuntimeProperty(raster,"lodLevel",31);
                            graph.setNodeRuntimeProperty(raster,"instanceFrustumCull",false);
                            graph.setNodeRuntimeProperty(raster,"meshletFrustumCull",false);
                            evidence["rootRuntimeProperties"]=rasterProperties();
                        }
                        for(const char* view : {"mappedNormal","baseColor"}) {
                            graph.setNodeRuntimeProperty(deferred,"debugView",view);
                            require(bool(preview.render(graph,256,256)),name+": "+preview.lastLog());
                            if(metadataOnly && std::string_view(view)=="mappedNormal") {
                                auto* streamer=preview.subsystemHost()->get<StreamerSubsystem>();
                                require(streamer && streamer->streamCount()==1,"Probe has no unique stream session");
                                const auto ready=streamer->sceneReadiness();
                                // Runtime readiness counts CLAS only when required by cluster RT.
                                const bool clas=rasterProperties().value("enableClusterRtx",false);
                                const uint64_t expectedResources=terminalPages.size()*(clas ? 2u : 1u);
                                const size_t coveredPixels=std::count_if(preview.pixels().begin(),preview.pixels().end(),
                                    [](uint32_t pixel) { return (pixel&0xffffffu)!=0; });
                                evidence["firstRootFrame"]={{"ready",ready.ready},{"requiredResources",ready.requiredPages},
                                    {"completedResources",ready.completedPages},{"expectedResources",expectedResources},
                                    {"frame",1},{"view",view},{"fullBoundsView",fullBoundsView},{"coveredPixels",coveredPixels},
                                    {"scope","Initial root geometry/CLAS completion before detail feedback; image evidence, not per-triangle coverage proof"}};
                                saveEvidence();
                                require(ready.ready && ready.requiredPages==expectedResources && ready.completedPages==expectedResources,
                                    "First probe frame has incomplete initial root resources");
                                require(coveredPixels>20,"First probe root frame has no useful image coverage");
                            }
                            std::string imageLog;
                            const std::string label=std::string(metadataOnly ? "stream-root-" : "decoded-full-lod0-")+view;
                            require(saveRgba8Png(directory/(label+".png"),reinterpret_cast<const uint8_t*>(preview.pixels().data()),
                                256,256,imageLog),imageLog);
                        }
                        setCamera(probeCenter,probeRadius);
                        graph.setNodeRuntimeProperty(raster,"autoLod",false);
                        graph.setNodeRuntimeProperty(raster,"lodLevel",0);
                        graph.setNodeRuntimeProperty(raster,"instanceFrustumCull",instanceFrustumCull);
                        graph.setNodeRuntimeProperty(raster,"meshletFrustumCull",meshletFrustumCull);
                    }
                    if(metadataOnly) { evidence["materialRuntimeProperties"]=rasterProperties(); saveEvidence(); }
                    for(const char* view : {"mappedNormal","baseColor","normalTexture","final"}) {
                        graph.setNodeRuntimeProperty(deferred,"debugView",view);
                        const auto render = [&] { require(bool(preview.render(graph,256,256)), name+": "+preview.lastLog()); };
                        for (uint32_t frame=0; frame<24; ++frame) { render(); }
                        if (hasBlend) {
                            // The comparisons use the reference mapped-normal footprint
                            // for every view. Match that phase even after a root capture.
                            if (!metadataOnly && std::string_view(view) == "mappedNormal") {
                                referencePhase = blendPhase(preview);
                            }
                            const auto advance = (referencePhase + kBlendPhases - blendPhase(preview)) % kBlendPhases;
                            for (uint32_t frame = 0; frame < advance; ++frame) { render(); }
                            require(blendPhase(preview) == referencePhase, name+": BLEND sample phase mismatch");
                            evidence["blendPhase"][metadataOnly ? "stream" : "decoded"][view] = referencePhase;
                            saveEvidence();
                        }
                        require(preview.pixels().size() == 256 * 256, name+": unexpected probe extent");
                        std::string log;
                        const std::string label=std::string(metadataOnly ? "stream-" : "decoded-")+view;
                        require(saveRgba8Png(directory/(label+".png"),reinterpret_cast<const uint8_t*>(preview.pixels().data()),256,256,log),log);
                        if(!metadataOnly) { reference[view]=preview.pixels(); continue; }
                        const auto& expected=reference.at(view);
                        const auto& coverage=reference.at("mappedNormal");
                        if (hasBlend && std::string_view(view) == "mappedNormal") {
                            // Count both missing and spurious hits, including pixels
                            // outside the eroded mask used by the attribute check.
                            uint32_t hits = 0, differences = 0;
                            for (size_t i = 0; i < coverage.size(); ++i) {
                                const bool hit = (coverage[i] & 0xffffffu) != 0;
                                hits += hit;
                                differences += hit != ((preview.pixels()[i] & 0xffffffu) != 0);
                            }
                            evidence["blendHits"] = hits;
                            evidence["blendCoverageDifferences"] = differences;
                            saveEvidence();
                            require(hits > 20 && double(differences)/hits < .08, name+": BLEND footprint differs");
                        }
                        uint32_t subjects=0,outliers=0; double error=0;
                        for(uint32_t y=1;y<255;++y) { for(uint32_t x=1;x<255;++x) {
                            const uint32_t i=y*256+x;
                            if(!(coverage[i]&0xffffff) || !(coverage[i-1]&0xffffff) || !(coverage[i+1]&0xffffff) ||
                                !(coverage[i-256]&0xffffff) || !(coverage[i+256]&0xffffff)) { continue; }
                            ++subjects; uint32_t maximum=0;
                            for(uint32_t shift : {0u,8u,16u}) { const auto delta=uint32_t(std::abs(int((expected[i]>>shift)&255)-int((preview.pixels()[i]>>shift)&255))); error+=delta; maximum=std::max(maximum,delta); }
                            outliers+=maximum>8;
                        }}
                        const bool comparable=!((name=="Glass" || name=="Blend") && std::string_view(view)=="final") &&
                            !(name=="Unlit" && std::string_view(view)=="mappedNormal");
                        report.push_back({{"probe",name},{"view",view},{"pixels",subjects},{"meanError",error/std::max(subjects*3,1u)},
                            {"outliers",outliers},{"comparable",comparable}});
                        {
                            std::ofstream output(context.outputDirectory/"ZorahZ4Probes.json");
                            output << report.dump(2);
                            output.close();
                            require(bool(output), "Cannot save ZorahZ4Probes.json");
                        }
                        // The Glass/Blend probes certify surface attributes.
                        // Final radiance remains diagnostic for these two probes.
                        // The unlit source has no NORMAL: decoded smooth normals
                        // and the stream geometric fallback need not match. Neither
                        // affects unlit radiance; retain coverage and color checks.
                        require(subjects>20,"Probe has no comparison coverage: "+name);
                        if(comparable) {
                            require(subjects>20 && error/(subjects*3)<2.0 && double(outliers)/subjects<.08,
                                "Probe pixel mismatch: "+report.back().dump());
                        }
                    }
                }
            }
            require(executedProbes!=0,"Manifest selected no material probes; use a known fixture name or runMaterialProbe=true");
            return RHITestResult::pass("Zorah KTX2 attribute/material probes rendered and compared with independently decoded geometry streamed through the same renderer");
        } catch(const std::exception& error) { return RHITestResult::fail(error.what()); }
    }
};
METALLIC_REGISTER_RHI_TEST(ZorahStreamMaterialProbesTest);

// Keep a bright, narrow metal highlight in view on the same fully resident
// cut. A diffuse or unlit patch would hide tangent-frame quantization errors.
class StreamTangentGlossTest final : public RHITest
{
    static constexpr uint32_t kFrames = 24;
    static constexpr uint32_t kWidth = 256, kHeight = 128;
    using Image = std::vector<uint32_t>;

    // Stay inside each instance throughout the pan, avoiding the boundaries.
    struct Highlights
    {
        uint32_t total{}, metal{}, mask{}, mirrored{};
        void     record(const Image& image)
        {
            for(size_t i = 0; i < image.size(); ++i) {
                const uint32_t rgb = image[i];
                if(std::max({rgb & 255u, (rgb >> 8) & 255u, (rgb >> 16) & 255u}) > 64) {
                    ++total;
                    const auto x = i % kWidth;
                    metal += x < 100;
                    mask += x >= 112 && x < 144;
                    mirrored += x >= 156;
                }
            }
        }
        bool lit() const { return metal > 1000 && mask > 1000 && mirrored > 1000; }
        Json counts() const { return {{"metal", metal}, {"mask", mask}, {"mirrored", mirrored}}; }
    };

    // The temporal error is the change in the signed reconstruction error.
    // Include vacated pixels too, so a disappearing highlight cannot escape.
    static bool compare(const std::vector<Image>& baseline, const Image& pixels, const Image& previous, uint32_t frame, Json& frames)
    {
        double   spatial = 0, temporal = 0;
        uint32_t subjects = 0, pairs = 0, outliers = 0, peak = 0;
        for(size_t i = 0; i < pixels.size(); ++i) {
            const bool visible = ((baseline[frame][i] | pixels[i]) & 0xffffffu) != 0;
            const bool prior   = frame && ((baseline[frame - 1][i] | previous[i]) & 0xffffffu);
            if(!visible && !prior) {
                continue;
            }
            subjects += visible;
            ++pairs;
            uint32_t maximum = 0;
            for(uint32_t shift : {0u, 8u, 16u}) {
                const auto diff = [&](uint32_t a, uint32_t b) {
                    return int((a >> shift) & 255u) - int((b >> shift) & 255u);
                };
                const int delta = diff(pixels[i], baseline[frame][i]);
                spatial += std::abs(delta);
                maximum = std::max(maximum, uint32_t(std::abs(delta)));
                if(frame) {
                    temporal += std::abs(delta - diff(previous[i], baseline[frame - 1][i]));
                }
            }
            outliers += maximum > 4;
            peak = std::max(peak, maximum);
        }
        require(subjects > 300, "Insufficient nonblack samples in the highlight test");
        const double mae = spatial / (subjects * 3), residual = temporal / (pairs * 3);
        frames.push_back({{"frame", frame},
                          {"pixels", subjects},
                          {"temporalPixels", pairs},
                          {"mae8", mae},
                          {"temporalResidual8", residual},
                          {"maxError8", peak},
                          {"outliers", outliers}});
        return mae < .5 && residual < .7 && double(outliers) / subjects < .03;
    }

  public:
    StreamTangentGlossTest()
    {
        type = RHITestType::Rendering;
        name = "stream_tangent_frame_gloss_sweep";
    }

    RHITestResult run(RHITestContext& context) override
    {
        try {
            const auto  directory = std::filesystem::absolute(context.outputDirectory / name);
            const auto  path      = materialFixture(directory, true);
            const auto  cache     = directory / "Gloss.meshstream.bin";
            std::string log;
            if(!scene::buildMeshletStreamAssetOffline({.sourcePath = path, .outputPath = cache}, log)) {
                return RHITestResult::fail(log);
            }
            requireSharedMaterialGeometry(cache, std::array<uint32_t, 3>{257, 258, 259},
                                          scene::MeshletStreamPayloadCompression::None);
            std::vector<Image> baseline;
            Json               report = {{"cameraFrames", kFrames},
                                         {"roughness", .1},
                                         {"metallic", 1.0},
                                         {"reference", "FP32"},
                                         {"candidate", "compactShadingAttributes"},
                                         {"frames", Json::array()}};
            Image              previous;
            Highlights         bright[2];
            uint64_t           upload[2]{};
            bool               quality = true;
            for(bool compact : {false, true}) {
                scene::SceneDocument document;
                if(!document.loadStreamMetadata(path)) {
                    return RHITestResult::fail(document.lastLoadResult().error);
                }
                RenderGraphPreviewRenderer preview;
                preview.bindRuntimeScene(&document);
                auto initialized = metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false);
                if(hasError(initialized, Error::Unsupported)) {
                    return RHITestResult::skip(preview.lastLog());
                }
                if(!initialized) {
                    return RHITestResult::fail(preview.lastLog());
                }
                preview.setEnvironment({.enabled = false});
                auto lighting = document.lighting();
                lighting.lights.clear();
                lighting.autoExposure.enabled = false;
                lighting.exposureEV100        = 0;
                environment::WorldEnvironment world;
                world.sun.enabled     = true;
                world.sun.illuminance = 30;
                world.sun.direction   = float3(-.6f, -.6f, -.53f);
                require(preview.setWorldEnvironment(world) && preview.setLighting(lighting), "Could not set highlight lighting");
                auto       graph  = materialGraph(path, cache, compact);
                const auto raster = graph.findNode("Raster")->id;
                require(graph.setNodeRuntimeProperty(graph.findNode("Deferred")->id, "debugView", "final"),
                        "Could not select final lighting");
                for(uint32_t frame = 0; frame < kFrames; ++frame) {
                    const Json camera = {{"eye", {-.5 + double(frame) / (kFrames - 1), 0, 3}},
                                         {"center", {0, 0, 0}},
                                         {"up", {0, 1, 0}},
                                         {"fovDegrees", 60},
                                         {"znear", .001},
                                         {"zfar", 20},
                                         {"reversedZ", true}};
                    require(graph.setNodeRuntimeProperty(raster, "camera", camera), "Could not move the highlight camera");
                    for(uint32_t settle = 0; settle < (frame == 0 ? 8u : 2u); ++settle) {
                        if(!preview.render(graph, kWidth, kHeight)) {
                            return RHITestResult::fail(preview.lastLog());
                        }
                    }
                    const auto& streams = preview.executionStats().streaming;
                    const auto  it      = std::ranges::find(streams, "Raster", &SceneStreamingProfile::passName);
                    require(it != streams.end() && it->totalPages == 1 && it->residentPages == 1 && it->activePages == 1
                                && !it->pendingPages,
                            "Gloss fixture must render one complete page");
                    if(!frame) {
                        upload[compact] = it->totalUploadBytes;
                        report[compact ? "compactStream" : "referenceStream"] = {{"geometryUsedBytes", it->geometryUsedBytes},
                                                                                 {"uploadBytes", it->totalUploadBytes},
                                                                                 {"residentPages", it->residentPages},
                                                                                 {"activePages", it->activePages}};
                    }
                    const auto& pixels = preview.pixels();
                    require(!frame || pixels != (compact ? previous : baseline.back()), "Gloss sweep camera did not advance");
                    bright[compact].record(pixels);
                    const auto capture = directory / ((compact ? "compact-" : "reference-") + std::to_string(frame) + ".png");
                    if(!saveRgba8Png(capture, reinterpret_cast<const uint8_t*>(pixels.data()), kWidth, kHeight, log)) {
                        return RHITestResult::fail(log);
                    }
                    if(!compact) {
                        baseline.push_back(pixels);
                    } else {
                        quality &= compare(baseline, pixels, previous, frame, report["frames"]);
                        previous = pixels;
                    }
                }
            }
            // Four vertices switch from two float4s to two packed words.
            const bool compacted         = upload[1] != 0 && upload[0] == upload[1] + 4 * (32 - 8);
            const bool illuminated       = bright[0].lit() && bright[1].lit();
            report["brightPixelSamples"] = {bright[0].total, bright[1].total};
            report["brightRegions"]      = {bright[0].counts(), bright[1].counts()};
            report["qualityPassed"]      = compacted && quality && illuminated;
            std::ofstream reportFile(directory / "GlossSweep.json");
            reportFile << report.dump(2);
            reportFile.close();
            require(reportFile.good(), "Could not write GlossSweep.json");
            require(compacted, "Gloss sweep must compare FP32 shading with both attributes compacted");
            require(illuminated, "Gloss sweep must illuminate all three material instances on both paths");
            require(quality, "Tangent frame highlight error exceeded the spatial or temporal limit, see GlossSweep.json");
            return RHITestResult::pass("24 matched views of streamed glossy metal, including MASK and mirrored scale");
        } catch(const std::exception& error) {
            return RHITestResult::fail(error.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(StreamTangentGlossTest);
} // namespace
} // namespace metallic::tests
