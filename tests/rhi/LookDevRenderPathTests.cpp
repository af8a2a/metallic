#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "MaterialAccumulation.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/RenderSubsystem.h"
#include "Runtime/Scene/SceneDocument.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>

namespace metallic::tests {
namespace {

class RenderGraphDocumentSaveTest final : public RHITest
{
public:
    RenderGraphDocumentSaveTest() { name = "render_graph_document_save"; type = RHITestType::Resource; }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        namespace fs = std::filesystem;
        const auto directory = context.outputDirectory / "render_graph_document_save";
        fs::create_directories(directory);
        const auto file = directory / u8"渲染图_🌕.metallic_graph.json";
        fs::remove(file);
        const auto contents = [&] {
            std::ifstream input(file, std::ios::binary);
            return std::string(std::istreambuf_iterator<char>(input), {});
        };
        RenderSampleLoadResult sample;
        std::string log;
        if (!loadBuiltInRenderSample("lookdev-vbuffer", sample, log)) { return RHITestResult::fail(log); }
        RenderGraph graph = sample.graph;
        auto* scene = graph.findNode("VBuffer");
        if (!scene) { return RHITestResult::fail("Missing VBuffer"); }
        const auto id = scene->id;
        auto properties = scene->properties;
        properties["path"] = "资产/着色球_🌕.gltf";
        graph.setNodeProperties(id, properties);
        std::optional<std::string> version;
        if (!saveRenderGraphToFile(graph, file, log, &version) || !version || *version != contents()) {
            return RHITestResult::fail("Create-only save failed: " + log);
        }
        const auto original = *version;
        RenderGraph copy;
        std::optional<std::string> other;
        if (saveRenderGraphToFile(graph, file, log, &other) || other ||
            !loadRenderGraphFromFile(file, copy, log, &other) || other != version ||
            !copy.findNode("VBuffer") || copy.findNode("VBuffer")->properties["path"] != properties["path"]) {
            return RHITestResult::fail("Create-only or UTF-8 round trip failed: " + log);
        }

        properties["path"] = std::string(1, static_cast<char>(0xCA));
        graph.setNodeProperties(id, properties);
        if (saveRenderGraphToFile(graph, file, log, &version) || log.empty() ||
            version != original || contents() != original) {
            return RHITestResult::fail("Serialization failure replaced the old graph or its baseline");
        }
        properties["path"] = "edited.gltf";
        graph.setNodeProperties(id, properties);
        if (saveRenderGraphToFile(graph, file / "nested.json", log) || log.empty() || contents() != original) {
            return RHITestResult::fail("Saving under a regular file must report a directory error");
        }
#if defined(_WIN32)
        {
            // MSVC file streams allow other readers but deny renaming the open file.
            std::ifstream held(file, std::ios::binary);
            if (!held || saveRenderGraphToFile(graph, file, log, &version) ||
                !log.contains("Cannot publish") || contents() != original || version != original) {
                return RHITestResult::fail("Failed replacement lost the original file or baseline: " + log);
            }
        }
#endif
        if (!saveRenderGraphToFile(graph, file, log, &version) || version == original ||
            saveRenderGraphToFile(copy, file, log, &other) || contents() != version || other != original) {
            return RHITestResult::fail("A stale graph replaced a more recent edit");
        }
        for (const auto& entry : fs::directory_iterator(directory)) {
            if (entry.path().extension() == ".tmp") { return RHITestResult::fail("A temporary file leaked"); }
        }
        return RHITestResult::pass("UTF-8, create-only, serialization and I/O failures, stale graph writes");
    }
};
METALLIC_REGISTER_RHI_TEST(RenderGraphDocumentSaveTest);

class LookDevRenderPathContractTest final : public RHITest
{
public:
    LookDevRenderPathContractTest() { name = "lookdev_render_path_contract"; type = RHITestType::Resource; }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        std::string log;
        uint32_t checked = 0;
        for (const auto& desc : listBuiltInRenderSamples()) {
            if (desc.category != "LookDev" && desc.category != "Painter Validation" && desc.category != "Studio LookDev" &&
                desc.category != "Environment") { continue; }
            RenderSampleLoadResult sample;
            if (!loadBuiltInRenderSample(desc.id, sample, log)) { return RHITestResult::fail(log); }
            if (!supportsLookDevRenderPaths(sample.graph)) { continue; }
            const auto original = serializeRenderGraphToString(sample.graph);
            for (auto path : {LookDevRenderPath::Comparison, LookDevRenderPath::PathTraceOnly, LookDevRenderPath::DeferredOnly}) {
                RenderGraph graph;
                if (!makeLookDevRenderGraph(sample.graph, path, graph, log)) { return RHITestResult::fail(desc.id + ": " + log); }
                const bool pt = path != LookDevRenderPath::DeferredOnly;
                const bool deferred = path != LookDevRenderPath::PathTraceOnly;
                if (bool(graph.findNode("Reference")) != pt || bool(graph.findNode("Deferred")) != deferred ||
                    bool(graph.findNode("VBuffer")) != deferred ||
                    bool(graph.findNode("CloudView")) != (deferred && sample.graph.findNode("CloudView")) ||
                    bool(graph.findNode("Slider")) != (path == LookDevRenderPath::Comparison) ||
                    graph.presentationOutputName() != sample.graph.presentationOutputName() ||
                    graph.viewProperties() != sample.graph.viewProperties()) {
                    return RHITestResult::fail(desc.id + ": wrong topology/view/presentation output");
                }
                for (const auto& node : graph.nodes()) {
                    const auto* source = sample.graph.findNode(node.name);
                    if (!source || source->properties != node.properties || source->runtimeProperties != node.runtimeProperties) {
                        return RHITestResult::fail("Retained pass settings changed");
                    }
                }
                RenderGraph reloaded;
                if (!deserializeRenderGraphFromString(serializeRenderGraphToString(graph), reloaded, log) || !reloaded.validate(log)) {
                    return RHITestResult::fail("Standalone graph roundtrip failed: " + log);
                }
                if (desc.graphPath == "Pipelines/Samples/lookdev_vbuffer.metallic_graph.json") {
                    const char* mode = !pt ? "deferred" : !deferred ? "pathtrace" : "comparison";
                    const auto file = context.outputDirectory / "lookdev-exports" /
                        (desc.id + "-" + mode + ".metallic_graph.json");
                    if (!saveRenderGraphToFile(graph, file, log) || !loadRenderGraphFromFile(file, reloaded, log) ||
                        !reloaded.validate(log) || supportsLookDevRenderPaths(reloaded) != (pt && deferred) ||
                        serializeRenderGraphToString(reloaded) != serializeRenderGraphToString(graph) ||
                        bool(reloaded.findNode("Reference")) != pt || bool(reloaded.findNode("Deferred")) != deferred) {
                        return RHITestResult::fail(desc.id + ": standalone " + mode + " file failed: " + log);
                    }
                }
            }
            if (serializeRenderGraphToString(sample.graph) != original) { return RHITestResult::fail("Source graph was mutated"); }
            ++checked;
        }
        RenderSampleLoadResult sample;
        if (!checked || !loadBuiltInRenderSample("lookdev-vbuffer", sample, log)) { return RHITestResult::fail("No comparison graphs tested"); }
        sample.graph.markOutput("Slider.color");
        if (!makeLookDevRenderGraph(sample.graph, LookDevRenderPath::PathTraceOnly, sample.graph, log) ||
            sample.graph.outputs().size() != 1 || sample.graph.outputs()[0].passName != "Reference") {
            return RHITestResult::fail("Aliased output graph or Slider output remapping failed");
        }
        const auto previous = serializeRenderGraphToString(sample.graph);
        RenderGraph unsupported;
        if (makeLookDevRenderGraph(unsupported, LookDevRenderPath::DeferredOnly, sample.graph, log) ||
            log.empty() || serializeRenderGraphToString(sample.graph) != previous) {
            return RHITestResult::fail("Unsupported graph changed the last valid result");
        }
        return RHITestResult::pass(std::to_string(checked) + " comparison graphs: all modes, roundtrip, unchanged settings and failure atomicity");
    }
};
METALLIC_REGISTER_RHI_TEST(LookDevRenderPathContractTest);

class LookDevRenderPathRenderingTest final : public RHITest
{
public:
    LookDevRenderPathRenderingTest() { name = "lookdev_render_paths"; type = RHITestType::Rendering; }
    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kSize = 256;
        std::string log;
        RenderSampleLoadResult sample;
        const char* requestedSample = std::getenv("METALLIC_LOOKDEV_PATH_SAMPLE");
        if (!loadBuiltInRenderSample(requestedSample ? requestedSample : "lookdev-vbuffer", sample, log)) { return RHITestResult::fail(log); }
        scene::SceneDocument document;
        if (!document.load(std::filesystem::path(PROJECT_SOURCE_DIR) / sample.desc.scenePath)) { return RHITestResult::fail("Scene load failed"); }
        for (auto path : {LookDevRenderPath::PathTraceOnly, LookDevRenderPath::DeferredOnly}) {
            const bool pt = path == LookDevRenderPath::PathTraceOnly;
            const bool hasViewClouds = sample.graph.findNode("CloudView") != nullptr;
            const char* output = pt ? "Reference.color" : (hasViewClouds ? "CloudView.color" : "Deferred.color");
            std::vector<std::byte> reference;
            for (bool isolated : {false, true}) {
                RenderGraph graph = sample.graph;
                if (isolated && !makeLookDevRenderGraph(sample.graph, path, graph, log)) { return RHITestResult::fail(log); }
                AccumulationCountReceipt history("Reference");
                RenderGraphPreviewRenderer preview;
                preview.bindRuntimeScene(&document);
                preview.setEnvironment(document.environment());
                preview.setLighting(document.lighting());
                if (!preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                        {.initialDecodeTimeoutMilliseconds = 10000}, log) ||
                    !metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false)) { return RHITestResult::fail("Preview setup failed: " + log); }
                // A new geometry cut resets PT history on the GPU. Submitting 32
                // frames from cold can therefore compare different sample counts.
                // Prime HDRI scenes as in the LookDev material baseline, then check
                // the actual count in the final history texture on both paths.
                const auto* referencePass = graph.findNode("Reference");
                const bool prime = pt && document.environment().enabled && !document.environment().path.empty() &&
                    referencePass && referencePass->runtimeProperties.value("accumulate",
                        referencePass->properties.value("accumulate", true));
                const uint32_t primeFrames = prime ? 8u : 0u;
                if (prime) { primeMaterialStreaming(preview, graph, *referencePass, kSize, kSize, primeFrames); }
                constexpr uint32_t kFrames = 32;
                for (uint32_t frame = 0; frame < kFrames; ++frame) {
                    const bool last = frame + 1 == kFrames;
                    preview.setRawReadbackEnabled(last);
                    if (last && prime) { preview.setDebugObserver(&history); }
                    const auto rendered = preview.render(graph, kSize, kSize, output, last);
                    if (last && prime) { preview.setDebugObserver(nullptr); }
                    if (!rendered) { return RHITestResult::fail(preview.lastLog()); }
                    const auto& stats = preview.executionStats();
                    if (stats.executionId != primeFrames + frame) { return RHITestResult::fail("Unexpected frame ID"); }
                    bool sawPT = false, sawDeferred = false, sawVBuffer = false, sawCloudView = false, sawSlider = false;
                    for (const auto& node : stats.nodes) {
                        sawPT |= node.name == "Reference";
                        sawDeferred |= node.name == "Deferred";
                        sawVBuffer |= node.name == "VBuffer";
                        sawCloudView |= node.name == "CloudView";
                        sawSlider |= node.name == "Slider";
                    }
                    if (sawPT != (!isolated || pt) || sawDeferred != (!isolated || !pt) ||
                        sawVBuffer != (!isolated || !pt) || sawCloudView != (hasViewClouds && (!isolated || !pt)) ||
                        sawSlider != !isolated) {
                        return RHITestResult::fail("Unexpected executed passes in " + graph.name());
                    }
                }
                if (prime) {
                    const float count = history.read();
                    if (count != float(kFrames)) {
                        return RHITestResult::fail(graph.name() + ": incomplete LookDev PT history: " + std::to_string(count));
                    }
                }
                const auto& bytes = preview.readbackBytes();
                if (bytes.empty()) { return RHITestResult::fail("No HDR readback"); }
                if (preview.readbackFormat() == Format::RGBA32Sfloat) {
                    for (size_t i = 0; i < bytes.size(); i += 4) {
                        float value; std::memcpy(&value, bytes.data() + i, 4);
                        if (!std::isfinite(value)) { return RHITestResult::fail("Nonfinite HDR"); }
                    }
                } else if (preview.readbackFormat() == Format::RGBA16Sfloat) {
                    for (size_t i = 0; i < bytes.size(); i += 2) {
                        uint16_t value; std::memcpy(&value, bytes.data() + i, 2);
                        if ((value & 0x7c00u) == 0x7c00u) { return RHITestResult::fail("Nonfinite HDR"); }
                    }
                } else { return RHITestResult::fail("Expected floating point HDR"); }
                const std::string label = pt ? "PathTraceOnly" : "DeferredOnly";
                {
                    const auto filename = label + (isolated ? ".hdr.bin" : ".comparison.hdr.bin");
                    std::ofstream hdr(context.outputDirectory / filename, std::ios::binary);
                    hdr.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
                    hdr.close();
                    if (!hdr) { return RHITestResult::fail("HDR evidence write failed: " + filename); }
                }
                if (!isolated) { reference = bytes; }
                else {
                    if (reference != bytes) {
                        return RHITestResult::fail(sample.desc.id + ": " + label + " HDR differs from comparison branch");
                    }
                    if (!saveRenderGraphToFile(graph, context.outputDirectory / (label + ".metallic_graph.json"), log)) { return RHITestResult::fail(log); }
                    if (!preview.render(graph, kSize, kSize, "FinalBlit.color") ||
                        !saveRgba8Png(context.outputDirectory / (label + ".png"),
                            reinterpret_cast<const uint8_t*>(preview.pixels().data()), kSize, kSize, log)) {
                        return RHITestResult::fail(preview.lastLog() + log);
                    }
                    auto executed = RenderGraphProperties::array();
                    for (const auto& node : preview.executionStats().nodes) {
                        executed.push_back({{"name", node.name}, {"type", node.type}});
                    }
                    std::ofstream(context.outputDirectory / (label + ".passes.json")) << executed.dump(2);
                }
            }
        }
        return RHITestResult::pass("32 frames per graph: isolated pass execution, finite HDR byte equality to comparison branches and final display captures");
    }
};
METALLIC_REGISTER_RHI_TEST(LookDevRenderPathRenderingTest);

} // namespace
} // namespace metallic::tests
