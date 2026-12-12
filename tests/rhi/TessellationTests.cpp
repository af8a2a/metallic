#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Render/TessellationPatterns.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Scene/MeshletStreamAsset.h"

#include <cmath>
#include <fstream>
#include <map>
#include <numeric>
#include <functional>
#include <set>

namespace metallic::tests {
namespace {

class TessellationPatternTest final : public RHITest {
public:
    TessellationPatternTest() { type = RHITestType::Validation; name = "tessellation_pattern_coverage"; }
    RHITestResult run(RHITestContext&) override
    {
        for (uint32_t a = 1; a <= 8; ++a) {
            for (uint32_t b = 1; b <= 8; ++b) {
                for (uint32_t c = 1; c <= 8; ++c) {
                    const auto p = render::makeTessellationPattern({a, b, c});
                    if (p.vertices.size() > 64 || p.triangles.size() > 128) { return RHITestResult::fail("Patch output exceeded mesh limits"); }
                    std::map<std::pair<uint32_t, uint32_t>, uint32_t> edges;
                    int64_t area = 0;
                    for (const auto& tri : p.triangles) {
                        for (auto v : tri) {
                            if (v >= p.vertices.size() || std::accumulate(p.vertices[v].begin(), p.vertices[v].end(), 0u) != 65535) {
                                return RHITestResult::fail("Invalid pattern index/domain");
                            }
                        }
                        const auto& x = p.vertices[tri[0]]; const auto& y = p.vertices[tri[1]]; const auto& z = p.vertices[tri[2]];
                        int64_t triangleArea = (int64_t(y[1]) - x[1]) * (int64_t(z[2]) - x[2]) -
                            (int64_t(z[1]) - x[1]) * (int64_t(y[2]) - x[2]);
                        if (triangleArea <= 0) { return RHITestResult::fail("Degenerate or reversed pattern triangle"); }
                        area += triangleArea;
                        for (uint32_t e = 0; e < 3; ++e) { ++edges[std::minmax(tri[e], tri[(e + 1) % 3])]; }
                    }
                    if (area != 65535ll * 65535ll) { return RHITestResult::fail("Pattern does not cover the complete source triangle"); }
                    std::array<uint32_t, 3> boundary{};
                    for (const auto& [edge, uses] : edges) {
                        if (uses == 2) { continue; }
                        bool exterior = false;
                        for (uint32_t zero = 0; zero < 3; ++zero) {
                            if (p.vertices[edge.first][zero] == 0 && p.vertices[edge.second][zero] == 0) {
                                exterior = true; ++boundary[(zero + 1) % 3];
                            }
                        }
                        if (uses != 1 || !exterior) { return RHITestResult::fail("Non-manifold interior or open patch edge"); }
                    }
                    if (boundary != std::array<uint32_t, 3>{a, b, c}) { return RHITestResult::fail("Independent edge rate changed"); }
                }
            }
        }
        return RHITestResult::pass("All 512 edge-rate patterns cover the domain exactly, have manifold interiors and bounded output");
    }
};

struct TessTestVertex { float x, y, z, nx, ny, nz, u, v; };
constexpr uint32_t kHeightSize = 65;
std::vector<uint8_t> tessTestImage()
{
    std::vector<uint8_t> pixels(kHeightSize * kHeightSize * 4);
    for (uint32_t y = 0; y < kHeightSize; ++y) {
        for (uint32_t x = 0; x < kHeightSize; ++x) {
            const size_t i = (y * kHeightSize + x) * 4;
            pixels[i] = uint8_t(std::lround(127.5 + 100.0 * std::sin(x * 6.283185307 / kHeightSize) * std::sin(y * 6.283185307 / kHeightSize)));
            pixels[i + 1] = uint8_t(x * 255 / (kHeightSize - 1));
            pixels[i + 2] = uint8_t(y * 255 / (kHeightSize - 1)); pixels[i + 3] = 255;
        }
    }
    return pixels;
}
float tessTestHeight(float u, float v, const std::vector<uint8_t>& pixels)
{
    float x = (u - std::floor(u)) * kHeightSize - .5f, y = (v - std::floor(v)) * kHeightSize - .5f;
    const int ix = int(std::floor(x)), iy = int(std::floor(y));
    const auto fetch = [&](int a, int b) { return pixels[((b + int(kHeightSize)) % kHeightSize * kHeightSize + (a + int(kHeightSize)) % kHeightSize) * 4] / 255.f; };
    return (std::lerp(std::lerp(fetch(ix, iy), fetch(ix + 1, iy), x - ix),
        std::lerp(fetch(ix, iy + 1), fetch(ix + 1, iy + 1), x - ix), y - iy) - .5f) * .4f;
}

using TessReferencePatch = std::array<TessTestVertex, 3>;

// Independent CPU baker in world/UV space; the GPU carries packed integer
// source domains instead. Re-evaluate the metric after every split.
std::vector<TessReferencePatch> tessReferenceSplit(const TessReferencePatch& source,
    uint32_t maxDepth, float edgePixels, bool orthographic)
{
    const float3 eye(0, -1.8f, 3), forward = normalize(-eye);
    const float scale = 157.0f / (orthographic ? 3.2f : 2.0f * std::tan(3.14159265358979323846f / 6.0f));
    const auto midpoint = [](const TessTestVertex& a, const TessTestVertex& b) {
        return TessTestVertex{(a.x+b.x)*.5f, (a.y+b.y)*.5f, (a.z+b.z)*.5f,
            0, 0, 1, (a.u+b.u)*.5f, (a.v+b.v)*.5f};
    };
    std::vector<TessReferencePatch> leaves;
    std::function<void(TessReferencePatch, uint32_t)> visit = [&](TessReferencePatch p, uint32_t level) {
        uint32_t mask = 0;
        if (level < maxDepth) {
            for (uint32_t i = 0; i < 3; ++i) {
                const auto& a = p[i]; const auto& b = p[(i+1)%3];
                const float3 pa(a.x,a.y,a.z), pb(b.x,b.y,b.z);
                const float depth = orthographic ? 1.f : std::max(.02f, std::min(dot(pa-eye,forward),dot(pb-eye,forward)));
                if (length(pb-pa)*scale/(depth*edgePixels) > 8.f) { mask |= 1u << i; }
            }
        }
        if (mask == 0) { leaves.push_back(p); return; }
        if (mask == 7) {
            const auto ab = midpoint(p[0],p[1]), bc = midpoint(p[1],p[2]), ca = midpoint(p[2],p[0]);
            visit({p[0],ab,ca},level+1); visit({ab,p[1],bc},level+1);
            visit({ca,bc,p[2]},level+1); visit({ab,bc,ca},level+1);
        } else {
            while (mask != 1 && mask != 3) { std::rotate(p.begin(),p.begin()+1,p.end()); mask = (mask >> 1) | ((mask & 1) << 2); }
            const auto ab = midpoint(p[0],p[1]);
            visit({p[0],ab,p[2]},level+1);
            if (mask == 1) { visit({ab,p[1],p[2]},level+1); }
            else { const auto bc = midpoint(p[1],p[2]); visit({ab,bc,p[2]},level+1); visit({ab,p[1],bc},level+1); }
        }
    };
    visit(source,0);
    return leaves;
}

bool writeTessFixture(const std::filesystem::path& path, bool baked, const std::vector<uint8_t>& pixels, float edgePixels = 1.0f, bool orthographic = false, uint32_t splitDepth = 0)
{
    using Json = nlohmann::json;
    const TessTestVertex corners[] = {{-1, -1, 0, 0, 0, 1, 0, 0}, {1, -1, 0, 0, 0, 1, 1, 0},
        {1, 1, 0, 0, 0, 1, 1, 1}, {-1, 1, 0, 0, 0, 1, 0, 1}};
    const uint32_t original[] = {0, 1, 2, 0, 2, 3};
    std::vector<TessTestVertex> vertices;
    std::vector<uint32_t> indices;
    if (!baked) { vertices.assign(std::begin(corners), std::end(corners)); indices.assign(std::begin(original), std::end(original)); }
    else {
        const float3 eye(0, -1.8f, 3), forward = normalize(-eye);
        const float pixelScale = 157.0f / (orthographic ? 3.2f : 2.0f * std::tan(3.14159265358979323846f / 6.0f));
        for (uint32_t patch = 0; patch < 2; ++patch) {
            TessReferencePatch root{corners[original[patch*3]], corners[original[patch*3+1]], corners[original[patch*3+2]]};
            for (const auto& leaf : tessReferenceSplit(root, splitDepth, edgePixels, orthographic)) {
                std::array<uint32_t, 3> rates;
                for (uint32_t edge = 0; edge < 3; ++edge) {
                    const auto& a = leaf[edge];
                    const auto& b = leaf[(edge+1)%3];
                    const float3 pa(a.x, a.y, a.z), pb(b.x, b.y, b.z);
                    const float distance = orthographic ? 1.0f : std::max(0.02f, std::min(dot(pa - eye, forward), dot(pb - eye, forward)));
                    rates[edge] = uint32_t(std::clamp(std::ceil(length(pb - pa) * pixelScale / (distance * edgePixels)), 1.0f, 8.0f));
                }
                const auto pattern = render::makeTessellationPattern(rates);
                std::vector<TessTestVertex> domain;
                for (const auto& q : pattern.vertices) {
                    TessTestVertex v{};
                    std::array<float, 3> bary{q[0]/65535.f,q[1]/65535.f,q[2]/65535.f};
                    // LUT boundary coordinates are rational step/rate, not their
                    // 16-bit storage approximation.
                    for (uint32_t z = 0; z < 3; ++z) {
                        if (q[z] != 0) { continue; }
                        const uint32_t a = (z+1)%3, b = (z+2)%3;
                        const float t = std::round(bary[b]*rates[a])/rates[a];
                        bary = {}; bary[a] = 1.f-t; bary[b] = t; break;
                    }
                    for (uint32_t i = 0; i < 3; ++i) {
                        float w = bary[i];
                        const auto& source = leaf[i];
                        v.x += source.x * w; v.y += source.y * w; v.u += source.u * w; v.v += source.v * w;
                    }
                    v.z = tessTestHeight(v.u, v.v, pixels); domain.push_back(v);
                }
                for (const auto& tri : pattern.triangles) {
                    const auto& a = domain[tri[0]]; const auto& b = domain[tri[1]]; const auto& c = domain[tri[2]];
                    float3 normal = normalize(cross(float3(b.x-a.x,b.y-a.y,b.z-a.z), float3(c.x-a.x,c.y-a.y,c.z-a.z)));
                    for (auto i : tri) {
                        auto v = domain[i]; v.nx = normal.x; v.ny = normal.y; v.nz = normal.z;
                        indices.push_back(uint32_t(vertices.size())); vertices.push_back(v);
                    }
                }
            }
        }
    }
    auto bin = path; bin.replace_extension("bin");
    std::ofstream binary(bin, std::ios::binary);
    binary.write(reinterpret_cast<const char*>(vertices.data()), vertices.size() * sizeof(TessTestVertex));
    binary.write(reinterpret_cast<const char*>(indices.data()), indices.size() * sizeof(uint32_t)); binary.close();
    const size_t vertexBytes = vertices.size() * sizeof(TessTestVertex);
    Json material = {{"doubleSided", true}, {"pbrMetallicRoughness", {{"baseColorTexture", {{"index", 0}}}, {"metallicFactor", 0}, {"roughnessFactor", 1}}}};
    if (!baked) { material["extras"]["METALLIC_displacement"] = {{"magnitude", .4}, {"center", .5}, {"texture", {{"index", 0}}}}; }
    Json doc = {{"asset", {{"version", "2.0"}}}, {"scene", 0}, {"scenes", Json::array({{{"nodes", {0}}}})},
        {"nodes", Json::array({{{"mesh", 0}}})}, {"meshes", Json::array({{{"primitives", Json::array({{{"attributes", {{"POSITION", 0}, {"NORMAL", 1}, {"TEXCOORD_0", 2}}}, {"indices", 3}, {"material", 0}}})}}})},
        {"buffers", Json::array({{{"uri", bin.filename().string()}, {"byteLength", vertexBytes + indices.size() * 4}}})},
        {"bufferViews", Json::array({{{"buffer", 0}, {"byteOffset", 0}, {"byteLength", vertexBytes}, {"byteStride", sizeof(TessTestVertex)}},
            {{"buffer", 0}, {"byteOffset", vertexBytes}, {"byteLength", indices.size() * 4}}})},
        {"accessors", Json::array({{{"bufferView", 0}, {"byteOffset", 0}, {"componentType", 5126}, {"count", vertices.size()}, {"type", "VEC3"}, {"min", {-1, -1, -.3}}, {"max", {1, 1, .3}}},
            {{"bufferView", 0}, {"byteOffset", 12}, {"componentType", 5126}, {"count", vertices.size()}, {"type", "VEC3"}},
            {{"bufferView", 0}, {"byteOffset", 24}, {"componentType", 5126}, {"count", vertices.size()}, {"type", "VEC2"}},
            {{"bufferView", 1}, {"componentType", 5125}, {"count", indices.size()}, {"type", "SCALAR"}}})},
        {"images", Json::array({{{"uri", "Height.png"}}})}, {"textures", Json::array({{{"source", 0}}})}, {"materials", Json::array({material})}};
    std::ofstream gltf(path);
    gltf << doc.dump(2);
    gltf.close();
    return binary && gltf;
}

class TessellationRenderTest : public RHITest {
    bool recursive_;
public:
    explicit TessellationRenderTest(bool recursive = false) : recursive_(recursive) { type = RHITestType::Rendering; name = recursive ? "tessellation_recursive_render" : "tessellation_displacement_render"; }
    RHITestResult run(RHITestContext& context) override
    {
        std::error_code ec;
        const auto root = std::filesystem::absolute(context.outputDirectory / name, ec);
        if (ec) { return RHITestResult::fail(ec.message()); }
        std::filesystem::create_directories(root, ec);
        if (ec) { return RHITestResult::fail(ec.message()); }
        std::string log;
        const auto pixels = tessTestImage();
        if (!saveRgba8Png(root / "Height.png", pixels.data(), kHeightSize, kHeightSize, log)) { return RHITestResult::fail(log); }
        const auto source = root / "Displaced.gltf";
        if (!writeTessFixture(source, false, pixels)) { return RHITestResult::fail("Could not write fixture"); }
        if (!scene::buildMeshletStreamAssetOffline({.sourcePath = source}, log)) { return RHITestResult::fail(log); }
        std::ofstream metrics(root / "comparisons.csv");
        if (!metrics) { return RHITestResult::fail("Cannot create tessellation report"); }
        metrics << "case,reference,pixels,covered,outliers,absolute_rgb_sum\n";
        const auto saveFrame = [&](const std::string& file, const auto& frame) {
            return saveRgba8Png(root / file, reinterpret_cast<const uint8_t*>(frame.data()), 193, 157, log);
        };
        scene::SceneDocument document;
        render::RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        const auto initialized = metallic::tests::initializeSharedPreview(preview, context.enableValidation, true);
        if (render::hasError(initialized, render::Error::Unsupported)) { return RHITestResult::skip("Requires mesh shaders and bindless"); }
        if (!initialized) { return RHITestResult::fail(preview.lastLog()); }
        preview.setEnvironment({.enabled = false});
        render::RenderGraph graph;
        graph.addNode("VisibilityBufferPass", "VBuffer", {{"autoLod", false}, {"lodLevel", 0}, {"visualization", "coverage"},
            {"tessellationMaxSplitDepth", 0}, {"tessellationEdgePixels", 1}, {"tessellationMaxFactor", 8}, {"temporalJitter", false}, {"hybridRaster", false},
            {"camera", {{"eye", {0, -1.8, 3.0}}, {"center", {0, 0, 0}}, {"fovDegrees", 60}, {"znear", .02}, {"zfar", 20}, {"orthoHeight", 3.2}}}});
        graph.addNode("VisibilityBufferDeferredPass", "Deferred", {{"lightingMode", "realtime"}, {"debugView", "baseColor"}, {"materialBinning", true}, {"accumulate", false}});
        graph.addEdge("VBuffer.visibility", "Deferred.visibility"); graph.addEdge("VBuffer.depth", "Deferred.depth");
        graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo"); graph.addEdge("VBuffer.domain", "Deferred.domain");
        graph.addNode("FinalBlitPass", "Final", {{"inputEncoding", "srgb"}});
        graph.addEdge("Deferred.color", "Final.source");
        graph.markOutput("Final.color");
        const uint32_t vbuffer = graph.findNode("VBuffer")->id, deferred = graph.findNode("Deferred")->id;
        size_t cases = 0;
        std::string failures;
        for (uint32_t splitDepth : recursive_ ? std::vector<uint32_t>{1,2,3} : std::vector<uint32_t>{0}) {
            if (!graph.setNodeRuntimeProperty(vbuffer, "tessellationMaxSplitDepth", splitDepth)) {
                return RHITestResult::fail("Cannot set tessellation split depth");
            }
            for (float edgePixels : recursive_ ? std::vector<float>{1.0f,4.0f} : std::vector<float>{1.0f,24.0f}) {
                if (!graph.setNodeRuntimeProperty(vbuffer, "tessellationEdgePixels", edgePixels)) {
                    return RHITestResult::fail("Cannot set tessellation edge size");
                }
                for (bool ortho : {false, true}) {
                    // The CPU dicing depends on projection, depth and edge size.
                    // Cook it once, without replacing a mapped file on mirror edits.
                    const auto referencePath = root / (std::string("Baked") + std::to_string(splitDepth) + "_" +
                        (ortho ? "Ortho" : "Perspective") + std::to_string(int(edgePixels)) + ".gltf");
                    if (!writeTessFixture(referencePath, true, pixels, edgePixels, ortho, splitDepth)) {
                        return RHITestResult::fail("Could not write adaptive reference");
                    }
                    if (!scene::buildMeshletStreamAssetOffline({.sourcePath = referencePath}, log)) {
                        return RHITestResult::fail(log);
                    }
                    for (bool mirrored : {false, true}) {
                        for (bool legacyReversedZ : {false, true}) {
                            for (const char* debug : {"baseColor", "shadingNormal"}) {
                                if (!graph.setNodeRuntimeProperty(vbuffer, "camera.projection", ortho ? "orthographic" : "perspective") ||
                                    !graph.setNodeRuntimeProperty(vbuffer, "camera.reversedZ", legacyReversedZ) ||
                                    !graph.setNodeRuntimeProperty(deferred, "debugView", debug)) {
                                    return RHITestResult::fail("Cannot configure tessellation comparison view");
                                }
                                const auto renderScene = [&](const std::filesystem::path& path, bool tess) {
                                    if (!document.load(path)) { log = document.lastLoadResult().error; return false; }
                                    if (mirrored) {
                                        auto transform = float4x4::Identity(); transform.SetupByScale(float3(-1, 1, 1));
                                        if (!document.setNodeLocalMatrix(0, transform)) { log = "Failed to mirror fixture"; return false; }
                                    }
                                    if (!graph.setNodeRuntimeProperty(vbuffer, "path", path.string()) ||
                                        !graph.setNodeRuntimeProperty(deferred, "path", path.string()) ||
                                        !graph.setNodeRuntimeProperty(vbuffer, "tessellation", tess) ||
                                        !graph.setNodeRuntimeProperty(vbuffer, "clusterPrebin", !mirrored) ||
                                        !graph.setNodeRuntimeProperty(vbuffer, "maxActiveGroups", 32)) {
                                        log = "Cannot configure stream for " + path.string();
                                        return false;
                                    }
                                    graph.markDirty();
                                    for (uint32_t i = 0; i < 8u; ++i) {
                                        if (!preview.render(graph, 193, 157)) { log = preview.lastLog(); return false; }
                                    }
                                    return true;
                                };
                                if (!renderScene(referencePath, false)) { return RHITestResult::fail(log); }
                                const auto reference = preview.pixels();
                                {
                                    if (!renderScene(source, true)) { return RHITestResult::fail(log); }
                                    size_t covered = 0, outliers = 0; uint64_t error = 0;
                                    for (size_t i = 0; i < reference.size(); ++i) {
                                        covered += (reference[i] & 0xffffffu) != 0;
                                        int maximum = 0;
                                        for (uint32_t shift : {0u, 8u, 16u}) {
                                            const int d = std::abs(int((reference[i] >> shift) & 255) - int((preview.pixels()[i] >> shift) & 255));
                                            error += d; maximum = std::max(maximum, d);
                                        }
                                        outliers += maximum > 4;
                                    }
                                    const auto caseName = std::to_string(splitDepth) + "_" + std::to_string(int(edgePixels)) +
                                        "Stream" + (mirrored ? "MirroredUnbinned" : "") + (ortho ? "Ortho" : "Perspective") +
                                        (legacyReversedZ ? "LegacyReverseTrue" : "LegacyReverseFalse") + debug;
                                    metrics << caseName << ',' << referencePath.filename().string() << ',' << reference.size()
                                            << ',' << covered << ',' << outliers << ',' << error << '\n';
                                    if (!saveFrame(caseName + ".png", preview.pixels()) ||
                                        !saveFrame(caseName + "Reference.png", reference)) {
                                        return RHITestResult::fail(log);
                                    }
                                    const double mean = double(error) / (reference.size() * 3);
                                    if (covered < 3000 || outliers > reference.size() / 100 || mean > 1.0) {
                                        failures += caseName + " differs from explicitly displaced geometry: covered=" + std::to_string(covered) +
                                            " outliers=" + std::to_string(outliers) + " mean=" + std::to_string(mean) + "\n";
                                    }
                                    ++cases;
                                }
                            }
                        }
                    }
                }
            }
        }
        metrics.close();
        if (!metrics) { return RHITestResult::fail("Cannot write tessellation report"); }
        if (cases != (recursive_ ? 96u : 32u)) { return RHITestResult::fail("Incomplete displacement matrix"); }
        if (!failures.empty()) { return RHITestResult::fail(failures); }
        // Changing a material must republish the immutable GPU table and bounds
        // without a graph reload, then restore exactly the same visible surface.
        const auto beforeEdit = preview.pixels();
        const auto originalMaterial = document.materials()[0];
        auto flatMaterial = originalMaterial; flatMaterial.displacementMagnitude = 0.0f;
        if (!document.setMaterialProperties(0, flatMaterial) || !preview.render(graph, 193, 157)) {
            return RHITestResult::fail("Live displacement edit failed: " + preview.lastLog());
        }
        if (!saveFrame("BeforeMaterialEdit.png", beforeEdit) || !saveFrame("FlatMaterial.png", preview.pixels())) {
            return RHITestResult::fail(log);
        }
        if (preview.pixels() == beforeEdit) { return RHITestResult::fail("Live material edit did not reach rasterization"); }
        if (std::count_if(preview.pixels().begin(), preview.pixels().end(), [](uint32_t pixel) { return (pixel & 0xffffffu) != 0; }) < 3000) {
            return RHITestResult::fail("Live material edit discarded the resident stream cut");
        }
        if (!document.setMaterialProperties(0, originalMaterial) || !preview.render(graph, 193, 157)) {
            return RHITestResult::fail("Live displacement restore failed: " + preview.lastLog());
        }
        if (!saveFrame("RestoredMaterial.png", preview.pixels())) { return RHITestResult::fail(log); }
        if (preview.pixels() != beforeEdit) {
            return RHITestResult::fail("Live displacement restore changed the original image");
        }
        if (recursive_) {
            // Keep the same scene, graph, stream cut and pipelines while editing
            // each quality control. Image changes prove the push reached both
            // task splitting and mesh dicing; generation checks forbid rebuilds.
            {
                for (bool prebin : {false, true}) {
                    graph.setNodeRuntimeProperty(vbuffer, "clusterPrebin", prebin);
                    graph.setNodeRuntimeProperty(vbuffer, "tessellationEdgePixels", 1.0f);
                    graph.setNodeRuntimeProperty(vbuffer, "tessellationMaxFactor", 8);
                    graph.setNodeRuntimeProperty(vbuffer, "tessellationMaxSplitDepth", 3);
                    graph.markDirty();
                    for (uint32_t i = 0; i < 8; ++i) {
                        if (!preview.render(graph, 193, 157)) { return RHITestResult::fail(preview.lastLog()); }
                    }
                    const uint64_t generation = preview.executionStats().graphGeneration;
                    const auto baseline = preview.pixels();
                    auto previous = baseline;
                    struct Edit { const char* key; nlohmann::json value; bool restoresBaseline; };
                    const Edit edits[] = {
                        {"tessellationMaxSplitDepth", 0, false},
                        {"tessellationMaxSplitDepth", 1, false},
                        {"tessellationMaxSplitDepth", 2, false},
                        {"tessellationMaxSplitDepth", 3, true},
                        {"tessellationMaxFactor", 1, false},
                        {"tessellationMaxFactor", 4, false},
                        {"tessellationMaxFactor", 8, true},
                        {"tessellationEdgePixels", 256.0f, false},
                        {"tessellationEdgePixels", 16.0f, false},
                        {"tessellationEdgePixels", 1.0f, true},
                    };
                    for (const auto& edit : edits) {
                        const std::string label = std::string("Stream ") +
                            (prebin ? "binned " : "unbinned ") + edit.key + "=" + edit.value.dump();
                        if (!graph.setNodeRuntimeProperty(vbuffer, edit.key, edit.value) || graph.dirty()) {
                            return RHITestResult::fail(label + " requested a graph rebuild");
                        }
                        if (!preview.render(graph, 193, 157)) { return RHITestResult::fail(label + ": " + preview.lastLog()); }
                        if (preview.executionStats().graphGeneration != generation) {
                            return RHITestResult::fail(label + " recompiled the graph");
                        }
                        if (preview.pixels() == previous) { return RHITestResult::fail(label + " did not affect the next frame"); }
                        if (edit.restoresBaseline && preview.pixels() != baseline) {
                            return RHITestResult::fail(label + " did not restore the original surface");
                        }
                        if (std::count_if(preview.pixels().begin(), preview.pixels().end(), [](uint32_t pixel) { return (pixel & 0xffffffu) != 0; }) < 3000) {
                            return RHITestResult::fail(label + " lost surface coverage");
                        }
                        previous = preview.pixels();
                    }
                    const auto paletteSize = [](const std::vector<uint32_t>& image) {
                        return std::set<uint32_t>(image.begin(), image.end()).size();
                    };
                    graph.setNodeRuntimeProperty(vbuffer, "shadedDebugColors", false);
                    graph.setNodeRuntimeProperty(vbuffer, "visualization", "triangle");
                    if (!preview.render(graph, 193, 157, "VBuffer.color")) { return RHITestResult::fail(preview.lastLog()); }
                    const auto sourceColors = preview.pixels();
                    const auto debugGeneration = preview.executionStats().graphGeneration;
                    graph.setNodeRuntimeProperty(vbuffer, "visualization", "tessellatedTriangle");
                    if (graph.dirty() || !preview.render(graph, 193, 157, "VBuffer.color")) {
                        return RHITestResult::fail("Generated triangle visualization failed or requested a rebuild");
                    }
                    const auto dicedColors = preview.pixels();
                    if (preview.executionStats().graphGeneration != debugGeneration ||
                        paletteSize(sourceColors) > 3 || paletteSize(dicedColors) < 64) {
                        return RHITestResult::fail("Generated triangle IDs were not distinguished from the two source triangles");
                    }
                    const auto capture = std::string("TessellatedTriangles") + "Stream" + (prebin ? "Binned" : "Unbinned") + ".png";
                    if (!saveFrame(capture, dicedColors)) { return RHITestResult::fail(log); }
                    if (!preview.render(graph, 193, 157, "VBuffer.color") || preview.pixels() != dicedColors) {
                        return RHITestResult::fail("Generated triangle colors changed on a stationary frame");
                    }
                    // The debug MRT must not change visibility IDs, barycentrics,
                    // normals or the resulting deferred image.
                    if (!preview.render(graph, 193, 157) || preview.pixels() != baseline) {
                        return RHITestResult::fail("Generated triangle debug altered deferred shading");
                    }
                    graph.setNodeRuntimeProperty(vbuffer, "tessellationMaxSplitDepth", 0);
                    graph.setNodeRuntimeProperty(vbuffer, "tessellationMaxFactor", 1);
                    if (!preview.render(graph, 193, 157, "VBuffer.color") || paletteSize(preview.pixels()) != 3) {
                        return RHITestResult::fail("Generated triangle colors did not follow the runtime split/dicing budget");
                    }
                    graph.setNodeRuntimeProperty(vbuffer, "tessellationMaxFactor", 4);
                    if (!preview.render(graph, 193, 157, "VBuffer.color") || paletteSize(preview.pixels()) <= 3) {
                        return RHITestResult::fail("Leaf dicing did not expose its individual triangle colors");
                    }
                    if (!saveFrame("Coarse" + capture, preview.pixels())) { return RHITestResult::fail(log); }
                    graph.setNodeRuntimeProperty(vbuffer, "tessellationMaxSplitDepth", 3);
                    graph.setNodeRuntimeProperty(vbuffer, "tessellationMaxFactor", 8);
                    graph.setNodeRuntimeProperty(vbuffer, "freezeCullingCamera", true);
                    if (!preview.render(graph, 193, 157, "VBuffer.color") || preview.pixels() != dicedColors) {
                        return RHITestResult::fail("Frozen culling raster contaminated generated triangle visualization");
                    }
                    graph.setNodeRuntimeProperty(vbuffer, "camera.center", nlohmann::json::array({0.15f, 0.0f, 0.0f}));
                    if (!preview.render(graph, 193, 157, "VBuffer.color")) { return RHITestResult::fail(preview.lastLog()); }
                    const auto movedFrozen = preview.pixels();
                    graph.setNodeRuntimeProperty(vbuffer, "freezeCullingCamera", false);
                    if (!preview.render(graph, 193, 157, "VBuffer.color") || preview.pixels() != movedFrozen || movedFrozen == dicedColors) {
                        return RHITestResult::fail("Frozen culling left colors from the old camera in the moved viewport");
                    }
                    graph.setNodeRuntimeProperty(vbuffer, "camera.center", nlohmann::json::array({0.0f, 0.0f, 0.0f}));
                    graph.setNodeRuntimeProperty(vbuffer, "visualization", "coverage");
                }
            }
        }
        return RHITestResult::pass(std::to_string(cases) + " Streamed displaced renders match baked geometry, UV and normals across projections and ignored legacy depth settings");
    }
};

class TessellationRecursiveRenderTest final : public TessellationRenderTest {
public:
    TessellationRecursiveRenderTest() : TessellationRenderTest(true) {}
};
METALLIC_REGISTER_RHI_TEST(TessellationRecursiveRenderTest);
METALLIC_REGISTER_RHI_TEST(TessellationPatternTest);
METALLIC_REGISTER_RHI_TEST(TessellationRenderTest);
} // namespace
} // namespace metallic::tests
