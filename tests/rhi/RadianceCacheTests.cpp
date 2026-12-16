#include "RHITest.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenRadianceCacheStats.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/MeshCards.h"
#include "Runtime/Scene/MeshDistanceField.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Scene/SceneLighting.h"
#include "SharedPreviewDevice.h"
#include "harness/ValidationRecorder.h"
#include "stb/stb_image_write.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace metallic::tests {
namespace {

// With one surface bounce, the caches must preserve the directly visible
// surface's lighting instead of replacing it with a voxel prediction.
class RadianceCacheLightingTest : public RHITest {
public:
    RadianceCacheLightingTest()
    {
        type = RHITestType::Rendering;
        name = "radiance_cache_lighting";
    }

    RHITestResult run(RHITestContext& context) override
    {
        // Match the editor: switch graphs while retaining one Vulkan device.
        render::RenderGraphPreviewRenderer preview;
        auto result = metallic::tests::initializeSharedPreview(preview, context.enableValidation, true);
        if (!result) {
            return RHITestResult::skip("Ray-query preview is unavailable");
        }
        // Compare cache lighting with identical exposure. Wall-clock adaptation
        // makes the 64-frame result depend on shader/PSO compilation delays.
        scene::LightingSettings lighting;
        lighting.autoExposure.enabled = false;
        lighting.exposureEV100 = 4.0f;
        preview.setLighting(lighting);
        for (uint32_t maxDepth : {1u, 3u}) {
            const auto tested = runDepth(context, preview, maxDepth);
            if (!tested.passed) {
                return tested;
            }
        }
        return RHITestResult::pass();
    }

private:
    RHITestResult runDepth(RHITestContext& context,
        render::RenderGraphPreviewRenderer& preview, uint32_t maxDepth)
    {
        constexpr uint32_t kSize = 256;
        constexpr uint32_t kFrames = 64;
        std::vector<uint32_t> reference;
        std::string failures;
        for (const char* mode : {"off", "sharc"}) {
            preview.setEnvironment(render::EnvironmentSettings{
                .enabled = true,
                .path = PROJECT_SOURCE_DIR "/Asset/ABeautifulGame/environment.hdr",
                .intensity = 1.0f,
                .visible = false,
            });
            render::RenderGraph graph;
            graph.addNode("ScenePathTracePass", "PathTrace", {
                {"path", PROJECT_SOURCE_DIR "/Asset/meet_mat.glb"},
                {"cacheMode", mode},
                {"maxDepth", maxDepth},
                {"samples", 1},
                {"accumulate", true},
                {"outputLinear", true},
                {"camera", {
                    {"eye", {0.0f, 1.2525f, 4.0236f}},
                    {"center", {0.0f, 1.2525f, 0.0f}},
                    {"up", {0.0f, 1.0f, 0.0f}},
                    {"fovDegrees", 45.0f},
                }},
            });
            graph.addNode("AutoExposurePass", "Tonemap");
            graph.addEdge("PathTrace.color", "Tonemap.source");
            graph.markOutput("Tonemap.color");
            for (uint32_t frame = 0; frame < kFrames; ++frame) {
                const auto result = preview.render(graph, kSize, kSize);
                if (!result) {
                    return RHITestResult::fail(std::string(mode) + ": " + preview.lastLog());
                }
            }
            const auto& pixels = preview.pixels();
            std::string message;
            if (!saveRgba8Png(context.outputDirectory /
                    (std::string(name) + "_depth" + std::to_string(maxDepth) + "_" + mode + ".png"),
                    reinterpret_cast<const uint8_t*>(pixels.data()), kSize, kSize, message)) {
                return RHITestResult::fail(message);
            }
            if (reference.empty()) {
                reference = pixels;
                continue;
            }
            double squaredError = 0.0;
            double energy = 0.0;
            double referenceEnergy = 0.0;
            uint32_t channelCount = 0;
            for (size_t i = 0; i < pixels.size(); ++i) {
                // Exclude the dark background so it cannot mask a black object.
                if ((reference[i] & 0x00ffffffu) == 0) {
                    continue;
                }
                for (uint32_t shift : {0u, 8u, 16u}) {
                    const double a = double((pixels[i] >> shift) & 255u) / 255.0;
                    const double b = double((reference[i] >> shift) & 255u) / 255.0;
                    squaredError += (a - b) * (a - b);
                    energy += a;
                    referenceEnergy += b;
                    ++channelCount;
                }
            }
            if (channelCount < 3000 || referenceEnergy < 100.0) {
                return RHITestResult::fail("Reference surface is missing or unlit");
            }
            const double rmse = std::sqrt(squaredError / channelCount);
            const double ratio = energy / referenceEnergy;
            const double tolerance = maxDepth == 1 ? 0.08 : 0.12;
            if (rmse > tolerance || ratio < 0.85 || ratio > 1.15) {
                failures += std::string(mode) + " RMSE=" + std::to_string(rmse) +
                    " energy ratio=" + std::to_string(ratio) + "; ";
            }
        }
        return failures.empty() ? RHITestResult::pass() : RHITestResult::fail(failures);
    }
};

METALLIC_REGISTER_RHI_TEST(RadianceCacheLightingTest);

float decodeHalfFloat(uint16_t bits)
{
    const uint32_t exponent = (bits >> 10u) & 31u;
    const uint32_t mantissa = bits & 1023u;
    if (exponent == 31u) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    const float magnitude = exponent == 0u
        ? std::ldexp(float(mantissa), -24)
        : std::ldexp(1.0f + float(mantissa) / 1024.0f, int(exponent) - 15);
    return (bits & 0x8000u) != 0u ? -magnitude : magnitude;
}

template<class T, class Bytes>
T readPackedValue(const Bytes& bytes, size_t index)
{
    T value{};
    std::memcpy(&value, bytes.data() + index * sizeof(T), sizeof(T));
    return value;
}

class WrcDebugInspector final : public render::IRenderDebugObserver {
public:
    bool detailedSnapshots() const override { return false; }
    void compiled(debug::DebugValue graph) override { runtime.compiled(std::move(graph)); }
    void beginExecution(render::Device& device, debug::DebugEvidenceStamp evidence,
        render::RenderSubsystemHost* subsystems) override
    {
        response = runtime.core().dispatch(request);
        runtime.beginExecution(device, std::move(evidence), subsystems);
    }
    void boundary(render::CommandBuffer& commands, std::string_view checkpoint, uint32_t passId,
        std::string_view pass, std::span<const render::DebugResourceBinding> resources,
        const debug::DebugValue& values) override
    {
        runtime.boundary(commands, checkpoint, passId, pass, resources, values);
    }
    void endExecution(bool success) override { runtime.endExecution(success); }

    render::RenderDebugRuntime runtime{{}, render::RenderDebugDetail::Resources};
    debug::DebugValue request, response;
};

debug::DebugValue wrcBufferCapture(std::string id, uint32_t wordCount)
{
    return {{"id", std::move(id)}, {"layout", "u32"}, {"count", wordCount}};
}

debug::DebugValue wrcTextureCapture(std::string id, uint32_t width, uint32_t height)
{
    return {{"id", std::move(id)}, {"roi", {{"x", 0}, {"y", 0}, {"width", width}, {"height", height}}}};
}

bool loadCornellLumenBase(scene::SceneDocument& document, render::RenderGraph& graph, std::string& log)
{
    const auto root = std::filesystem::path(PROJECT_SOURCE_DIR);
    if (!document.load(root / "Asset/Lumen/CornellBox.metallic_scene.json")) {
        log = "Failed to load CornellBox.metallic_scene.json: " + document.lastLoadResult().error;
        return false;
    }
    const auto& gi = document.realtimeGI();
    if (!gi || gi->distanceFieldPaths.empty() || gi->meshCardPaths.empty()) {
        log = "CornellBox.metallic_scene.json is missing realtimeGI distance field / mesh card bakes";
        return false;
    }
    auto toJsonPaths = [](const std::vector<std::filesystem::path>& paths) {
        render::RenderGraphProperties arr = render::RenderGraphProperties::array();
        for (const auto& p : paths) {
            arr.push_back(p.generic_string());
        }
        return arr;
    };
    const bool ok =
        graph.addNode("VisibilityBufferPass", "VBuffer",
            {{"visualization", "none"}, {"enableClusterRtx", false}}) &&
        graph.addNode("VisibilityBufferDeferredPass", "Deferred",
            {{"materialBinning", false}, {"outputLinear", true}, {"exportLumenReceivers", true}}) &&
        graph.addNode("GlobalDistanceFieldPagesPass", "GlobalDistanceFieldPages", {
            {"distanceFieldPaths", toJsonPaths(gi->distanceFieldPaths)},
            {"center", {0.0, 1.0, 0.0}}, {"extent", 1.8}, {"resolution", 84},
            {"maxPhysicalPages", 4096}, {"quantized", true}, {"clipmapCount", 1},
            {"buildObjectGrid", true}, {"persistentPages", true},
        }) &&
        graph.addNode("LumenSurfaceCachePass", "SurfaceCache", {
            {"meshCardPaths", toJsonPaths(gi->meshCardPaths)},
            {"atlasSize", 256}, {"tileResolution", 32},
            {"shadowedLighting", true}, {"exportDirectIrradiance", true},
        }) &&
        graph.addEdge("VBuffer.visibility", "Deferred.visibility") &&
        graph.addEdge("VBuffer.depth", "Deferred.depth") &&
        graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") &&
        graph.addEdge("GlobalDistanceFieldPages.pageTable", "SurfaceCache.pageTable") &&
        graph.addEdge("GlobalDistanceFieldPages.pageAtlas", "SurfaceCache.pageAtlas") &&
        graph.addEdge("GlobalDistanceFieldPages.coarseMip", "SurfaceCache.coarseMip") &&
        graph.addEdge("GlobalDistanceFieldPages.domain", "SurfaceCache.domain");
    if (!ok) {
        log = "Failed to wire CornellBox Lumen base graph";
    }
    return ok;
}

bool wireCornellRadianceCache(render::RenderGraph& graph, const std::string& passName,
    const render::RenderGraphProperties& props)
{
    using render::makeRenderGraphFieldName;
    const auto dst = [&](std::string_view field) { return makeRenderGraphFieldName(passName, field); };
    return graph.addNode("LumenRadianceCachePass", passName, props) &&
        graph.addEdge("Deferred.lumenPosition", dst("position")) &&
        graph.addEdge("Deferred.lumenNormal", dst("normal")) &&
        graph.addEdge("GlobalDistanceFieldPages.pageTable", dst("pageTable")) &&
        graph.addEdge("GlobalDistanceFieldPages.pageAtlas", dst("pageAtlas")) &&
        graph.addEdge("GlobalDistanceFieldPages.coarseMip", dst("coarseMip")) &&
        graph.addEdge("GlobalDistanceFieldPages.domain", dst("domain")) &&
        graph.addEdge("GlobalDistanceFieldPages.objectGrid", dst("objectGrid")) &&
        graph.addEdge("GlobalDistanceFieldPages.objectGridScene", dst("objectGridScene")) &&
        graph.addEdge("SurfaceCache.cards", dst("cards")) &&
        graph.addEdge("SurfaceCache.scene", dst("cardScene")) &&
        graph.addEdge("SurfaceCache.depth", dst("cardDepth")) &&
        graph.addEdge("SurfaceCache.lighting", dst("cardLighting"));
}

bool wireCornellTranslucencyVolume(render::RenderGraph& graph, const std::string& passName,
    const render::RenderGraphProperties& props, std::string_view wrcPass = {})
{
    using render::makeRenderGraphFieldName;
    const auto dst = [&](std::string_view field) { return makeRenderGraphFieldName(passName, field); };
    bool ok = graph.addNode("LumenTranslucencyVolumePass", passName, props) &&
        graph.addEdge("VBuffer.depth", dst("depth")) &&
        graph.addEdge("VBuffer.rasterInfo", dst("rasterInfo")) &&
        graph.addEdge("GlobalDistanceFieldPages.pageTable", dst("pageTable")) &&
        graph.addEdge("GlobalDistanceFieldPages.pageAtlas", dst("pageAtlas")) &&
        graph.addEdge("GlobalDistanceFieldPages.coarseMip", dst("coarseMip")) &&
        graph.addEdge("GlobalDistanceFieldPages.domain", dst("domain")) &&
        graph.addEdge("GlobalDistanceFieldPages.objectGrid", dst("objectGrid")) &&
        graph.addEdge("GlobalDistanceFieldPages.objectGridScene", dst("objectGridScene")) &&
        graph.addEdge("SurfaceCache.cards", dst("cards")) &&
        graph.addEdge("SurfaceCache.scene", dst("cardScene")) &&
        graph.addEdge("SurfaceCache.depth", dst("cardDepth")) &&
        graph.addEdge("SurfaceCache.lighting", dst("cardLighting"));
    if (ok && !wrcPass.empty()) {
        for (const std::string_view field : {"cacheIndirection", "cacheClipmaps", "cacheRadiance"}) {
            ok = ok && graph.addEdge(makeRenderGraphFieldName(wrcPass, field), dst(field));
        }
    }
    return ok;
}

render::ViewCamera makeCornellCamera()
{
    render::ViewCamera camera;
    camera.eye = {0.0f, 1.03f, 3.55f};
    camera.center = {0.0f, 0.98f, 0.0f};
    camera.up = {0.0f, 1.0f, 0.0f};
    camera.fovDegrees = 43.0f;
    camera.nearPlane = 0.05f;
    camera.farPlane = 8.0f;
    return camera;
}

struct AtlasLuminanceSummary {
    double meanLuminance = 0.0;
    uint64_t texelCount = 0;
    uint64_t nonFiniteCount = 0;
    uint64_t negativeCount = 0;
};

AtlasLuminanceSummary summarizeResidentRadianceAtlas(const std::vector<uint8_t>& indirectionBytes,
    const std::vector<uint8_t>& atlasBytes, uint32_t gridCells, uint32_t atlasProbesX,
    uint32_t atlasProbesY, uint32_t probeRes)
{
    AtlasLuminanceSummary out{};
    const uint32_t maxProbes = atlasProbesX * atlasProbesY;
    const uint32_t borderedRes = probeRes + 2u;
    const uint32_t atlasWidth = borderedRes * atlasProbesX;
    std::vector<uint8_t> seen(maxProbes, 0u);
    for (uint32_t cell = 0u; cell < gridCells; ++cell) {
        const uint32_t slot = readPackedValue<uint32_t>(indirectionBytes, cell);
        if (slot >= maxProbes || seen[slot] != 0u) { continue; }
        seen[slot] = 1u;
        const uint32_t px = slot % atlasProbesX;
        const uint32_t py = slot / atlasProbesX;
        for (uint32_t ty = 0u; ty < probeRes; ++ty) {
            for (uint32_t tx = 0u; tx < probeRes; ++tx) {
                const uint32_t ax = px * borderedRes + 1u + tx;
                const uint32_t ay = py * borderedRes + 1u + ty;
                const size_t base = size_t(ay * atlasWidth + ax) * 4u;
                const float r = decodeHalfFloat(readPackedValue<uint16_t>(atlasBytes, base + 0u));
                const float g = decodeHalfFloat(readPackedValue<uint16_t>(atlasBytes, base + 1u));
                const float b = decodeHalfFloat(readPackedValue<uint16_t>(atlasBytes, base + 2u));
                if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b)) {
                    ++out.nonFiniteCount;
                    continue;
                }
                if (r < 0.0f || g < 0.0f || b < 0.0f) {
                    ++out.negativeCount;
                }
                out.meanLuminance += 0.2126 * double(r) + 0.7152 * double(g) + 0.0722 * double(b);
                ++out.texelCount;
            }
        }
    }
    if (out.texelCount > 0u) {
        out.meanLuminance /= double(out.texelCount);
    }
    return out;
}

// VZ-3 + RC-6 + RC-7: verifies 8-word updateStatistics contract + pressure flags,
// R16_UINT probe depth encoding (frontface hits + 0xFFFF sky misses), and post-filter
// temporal EMA blending vs instant snap & cold-start bFirstTrace snap.
class LumenWRCStatsAndTemporalEmaTest final : public RHITest {
public:
    LumenWRCStatsAndTemporalEmaTest()
    {
        type = RHITestType::Rendering;
        name = "lumen_wrc_stats_and_temporal_ema";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        using namespace render::builtin_pass;
        constexpr uint32_t kWidth = 64u, kHeight = 48u;
        constexpr uint32_t kGridRes = 16u, kClipmaps = 2u, kProbeRes = 8u;
        constexpr uint32_t kGridCells = kGridRes * kGridRes * kGridRes * kClipmaps;
        constexpr uint32_t kAtlasAxis = 16u, kAtlasSlots = kAtlasAxis * kAtlasAxis;
        constexpr uint32_t kBorderedEdge = (kProbeRes + 2u) * kAtlasAxis;
        constexpr uint32_t kDirections = kProbeRes * kProbeRes;

        scene::SceneDocument document;
        RenderGraph graph;
        std::string log;
        if (!loadCornellLumenBase(document, graph, log)) { return RHITestResult::fail(log); }

        const RenderGraphProperties baseCacheProps{
            {"gridResolution", kGridRes}, {"clipmapCount", kClipmaps}, {"probeResolution", kProbeRes},
            {"atlasProbesPerAxis", kAtlasAxis}, {"traceBudget", kAtlasSlots},
            {"tempAtlasDownsampleFactor", 1u},
            {"worldExtent", 5.0f}, {"maxTraceDistance", 8.0f}, {"maxFramesAccumulated", 4.0f},
        };
        auto instantProps = baseCacheProps;
        instantProps["maxFramesAccumulated"] = 1.0f;
        const RenderGraphProperties smallProps{
            {"gridResolution", kGridRes}, {"clipmapCount", kClipmaps}, {"probeResolution", kProbeRes},
            {"requestedAtlasProbes", 4u}, {"traceBudget", 4u},
            {"worldExtent", 5.0f}, {"maxTraceDistance", 8.0f},
        };
        if (!wireCornellRadianceCache(graph, "CacheEma", baseCacheProps) ||
            !wireCornellRadianceCache(graph, "CacheInstant", instantProps) ||
            !wireCornellRadianceCache(graph, "CacheSmall", smallProps) ||
            !graph.markOutput("CacheEma.cacheRadiance") ||
            !graph.markOutput("CacheInstant.cacheRadiance") ||
            !graph.markOutput("CacheSmall.cacheRadiance")) {
            return RHITestResult::fail("Failed to wire WRC EMA/stats test graph");
        }

        RenderView view;
        if (!view.setCamera(makeCornellCamera()) || !view.setRenderResolution(kWidth, kHeight)) {
            return RHITestResult::fail("Invalid camera");
        }
        view.setTemporalJitter(false);

        bench::ValidationRecorder validation;
        WrcDebugInspector inspector;
        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        preview.bindRenderView(&view);
        if (!initializeSharedPreview(preview, context.enableValidation, false, false,
                context.enableValidation, validation.sink())) {
            return RHITestResult::fail("Preview init failed: " + preview.lastLog());
        }
        preview.setEnvironment({.enabled = false, .visible = false});
        preview.setDebugObserver(&inspector);
        preview.setRecordingWorkerLimit(1);

        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "CacheEma"}, {"resources", debug::DebugValue::array({
                wrcBufferCapture("CacheEma.updateStatistics", kLumenRadianceCacheStatsWordCount),
                wrcBufferCapture("CacheEma.cacheIndirection", kGridCells),
                wrcBufferCapture("CacheEma.rawAtlas", 2u * kAtlasSlots * kDirections),
                wrcTextureCapture("CacheEma.cacheRadiance", kBorderedEdge, kBorderedEdge),
            })}},
            {{"pass", "CacheInstant"}, {"resources", debug::DebugValue::array({
                wrcBufferCapture("CacheInstant.updateStatistics", kLumenRadianceCacheStatsWordCount),
                wrcBufferCapture("CacheInstant.cacheIndirection", kGridCells),
                wrcTextureCapture("CacheInstant.cacheRadiance", kBorderedEdge, kBorderedEdge),
            })}},
            {{"pass", "CacheSmall"}, {"resources", debug::DebugValue::array({
                wrcBufferCapture("CacheSmall.updateStatistics", kLumenRadianceCacheStatsWordCount),
            })}},
        })}}}};

        environment::WorldEnvironment world;
        world.source = environment::EnvironmentSource::HDRI;
        world.astronomy.mode = environment::AstronomyMode::Manual;
        world.moon.enabled = false;
        world.sun.enabled = true;
        world.sun.illuminance = 8.0f;
        world.sun.direction = {0.0f, -0.35f, -0.94f};
        if (!preview.setLighting(document.lighting()) || !preview.setWorldEnvironment(world)) {
            return RHITestResult::fail("Failed to initialize lighting");
        }

        struct FrameReadback {
            LumenRadianceCacheUpdateStats emaStats{}, instantStats{}, smallStats{};
            AtlasLuminanceSummary emaLum{}, instantLum{};
            uint64_t depthHits = 0, depthMisses = 0;
        };
        const auto renderAndCapture = [&](std::string_view label, FrameReadback& out) -> std::string {
            if (!preview.render(graph, kWidth, kHeight, "CacheEma.cacheRadiance", false)) {
                return std::string(label) + ": render failed: " + preview.lastLog();
            }
            inspector.runtime.poll();
            if (inspector.response.value("status", "") != "ok") {
                return std::string(label) + ": debug capture failed: " + inspector.response.dump();
            }
            auto& core = inspector.runtime.core();
            const auto& jobs = inspector.response.at("result").at("jobs");
            const auto ema = core.completedCapture(jobs.at(0).at("job").get<std::string>());
            const auto inst = core.completedCapture(jobs.at(1).at("job").get<std::string>());
            const auto small = core.completedCapture(jobs.at(2).at("job").get<std::string>());
            if (!ema || !inst || !small || ema->artifacts.size() != 4u || inst->artifacts.size() != 3u ||
                small->artifacts.size() != 1u) {
                return std::string(label) + ": missing batch artifacts";
            }
            if (ema->artifacts[0].bytes.size() != sizeof(LumenRadianceCacheUpdateStats) ||
                inst->artifacts[0].bytes.size() != sizeof(LumenRadianceCacheUpdateStats) ||
                small->artifacts[0].bytes.size() != sizeof(LumenRadianceCacheUpdateStats)) {
                return std::string(label) + ": unexpected updateStatistics byte size";
            }
            out.emaStats = readPackedValue<LumenRadianceCacheUpdateStats>(ema->artifacts[0].bytes, 0);
            out.instantStats = readPackedValue<LumenRadianceCacheUpdateStats>(inst->artifacts[0].bytes, 0);
            out.smallStats = readPackedValue<LumenRadianceCacheUpdateStats>(small->artifacts[0].bytes, 0);
            out.emaLum = summarizeResidentRadianceAtlas(ema->artifacts[1].bytes, ema->artifacts[3].bytes,
                kGridCells, kAtlasAxis, kAtlasAxis, kProbeRes);
            out.instantLum = summarizeResidentRadianceAtlas(inst->artifacts[1].bytes, inst->artifacts[2].bytes,
                kGridCells, kAtlasAxis, kAtlasAxis, kProbeRes);
            if (out.emaLum.texelCount == 0 || out.emaLum.nonFiniteCount != 0 || out.emaLum.negativeCount != 0 ||
                out.instantLum.texelCount == 0 || out.instantLum.nonFiniteCount != 0 || out.instantLum.negativeCount != 0) {
                return std::string(label) + ": invalid cacheRadiance atlas values";
            }
            // RC-7: validate R16_UINT depth encoding in CacheEma.rawAtlas for resident probes.
            std::vector<uint8_t> seen(kAtlasSlots, 0u);
            for (uint32_t cell = 0u; cell < kGridCells; ++cell) {
                const uint32_t slot = readPackedValue<uint32_t>(ema->artifacts[1].bytes, cell);
                if (slot >= kAtlasSlots || seen[slot] != 0u) { continue; }
                seen[slot] = 1u;
                for (uint32_t d = 0u; d < kDirections; ++d) {
                    const size_t wordBase = size_t(slot * kDirections + d) * 2u;
                    const uint32_t w0 = readPackedValue<uint32_t>(ema->artifacts[2].bytes, wordBase);
                    const uint32_t w1 = readPackedValue<uint32_t>(ema->artifacts[2].bytes, wordBase + 1u);
                    const float r = decodeHalfFloat(uint16_t(w0 & 0xffffu));
                    const float g = decodeHalfFloat(uint16_t(w0 >> 16u));
                    const float b = decodeHalfFloat(uint16_t(w1 & 0xffffu));
                    if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || r < 0.0f || g < 0.0f || b < 0.0f) {
                        return std::string(label) + ": non-finite or negative rawAtlas radiance";
                    }
                    const uint16_t depthCode = uint16_t(w1 >> 16u);
                    if (depthCode == 0xffffu) {
                        ++out.depthMisses;
                    } else {
                        if ((depthCode & 0x8000u) == 0u) {
                            return std::string(label) + ": RC-7 R16_UINT hit missing frontface sign bit";
                        }
                        const float dist = decodeHalfFloat(uint16_t(depthCode & 0x7ffeu));
                        if (!std::isfinite(dist) || dist <= 0.0f) {
                            return std::string(label) + ": RC-7 R16_UINT hit decoded invalid distance";
                        }
                        ++out.depthHits;
                    }
                }
            }
            return {};
        };

        FrameReadback f0{};
        if (auto err = renderAndCapture("Frame 0", f0); !err.empty()) { return RHITestResult::fail(err); }
        if (f0.emaStats.allocatedProbes == 0u || f0.emaStats.allocatedProbes > kAtlasSlots ||
            f0.emaStats.maxNumProbes != kAtlasSlots || f0.emaStats.tracedProbes != f0.emaStats.allocatedProbes ||
            f0.emaStats.traceBudget != kAtlasSlots || f0.emaStats.historyValid() ||
            !f0.emaStats.globalLightingChanged() || f0.emaStats.atlasSaturated()) {
            return RHITestResult::fail("Frame 0 VZ-3 updateStatistics mismatch on CacheEma (alloc=" +
                std::to_string(f0.emaStats.allocatedProbes) + " traced=" + std::to_string(f0.emaStats.tracedProbes) +
                " flags=" + std::to_string(f0.emaStats.flags) + ")");
        }
        if (f0.smallStats.maxNumProbes != 16u || !f0.smallStats.atlasSaturated() || !f0.smallStats.budgetPressured()) {
            return RHITestResult::fail("Frame 0 VZ-3 CacheSmall failed to report atlasSaturated and budgetPressured");
        }
        if (f0.depthHits == 0u || f0.depthMisses == 0u) {
            return RHITestResult::fail("Frame 0 RC-7 expected both R16_UINT frontface hits and 0xFFFF sky misses");
        }
        if (std::abs(f0.emaLum.meanLuminance - f0.instantLum.meanLuminance) > 0.01 * std::max(f0.instantLum.meanLuminance, 1.0)) {
            return RHITestResult::fail("Frame 0 RC-6 cold-start bFirstTrace did not match instant snap");
        }

        // Frame 1: 3.5x sun jump (stays within 4x global-change threshold -> historyValid == true, EMA blends at alpha=0.25).
        world.sun.illuminance = 28.0f;
        if (!preview.setWorldEnvironment(world)) {
            return RHITestResult::fail("Failed to update sun illuminance for Frame 1");
        }
        FrameReadback f1{};
        if (auto err = renderAndCapture("Frame 1", f1); !err.empty()) { return RHITestResult::fail(err); }
        if (!f1.emaStats.historyValid() || f1.emaStats.globalLightingChanged() ||
            f1.emaStats.allocatedProbes < f0.emaStats.allocatedProbes ||
            f1.emaStats.tracedProbes != f1.emaStats.allocatedProbes) {
            return RHITestResult::fail("Frame 1 VZ-3 expected steady-state historyValid with all probes retraced (alloc0=" +
                std::to_string(f0.emaStats.allocatedProbes) + " alloc1=" + std::to_string(f1.emaStats.allocatedProbes) +
                " traced1=" + std::to_string(f1.emaStats.tracedProbes) + " maxToTrace1=" +
                std::to_string(f1.emaStats.maxProbesToTrace) + " flags1=" + std::to_string(f1.emaStats.flags) + ")");
        }
        const double instDelta = f1.instantLum.meanLuminance - f0.instantLum.meanLuminance;
        const double emaDelta = f1.emaLum.meanLuminance - f0.emaLum.meanLuminance;
        if (!(f1.instantLum.meanLuminance > f0.instantLum.meanLuminance * 1.15 &&
            emaDelta > 0.0 && emaDelta < 0.65 * instDelta)) {
            return RHITestResult::fail("Frame 1 RC-6 EMA did not damp sun jump relative to instant snap (f0Inst=" +
                std::to_string(f0.instantLum.meanLuminance) + " f1Inst=" + std::to_string(f1.instantLum.meanLuminance) +
                " f0Ema=" + std::to_string(f0.emaLum.meanLuminance) + " f1Ema=" + std::to_string(f1.emaLum.meanLuminance) + ")");
        }
        if (validation.failed()) {
            return RHITestResult::fail("WRC stats/EMA Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass("Verified VZ-3 updateStatistics, RC-7 R16_UINT probe depth, and RC-6 post-filter EMA");
    }
};

METALLIC_REGISTER_RHI_TEST(LumenWRCStatsAndTemporalEmaTest);

// RC-9 + VZ-3: verifies non-square pow2-X atlas (requestedAtlasProbes=12 -> 16x9=144 probes,
// 160x90 bordered atlas) and smooth global-lighting refresh (retainProbesOnGlobalLightingChange=true).
class LumenWRCNonSquareAndSmoothRefreshTest final : public RHITest {
public:
    LumenWRCNonSquareAndSmoothRefreshTest()
    {
        type = RHITestType::Rendering;
        name = "lumen_wrc_nonsquare_and_smooth_refresh";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        using namespace render::builtin_pass;
        constexpr uint32_t kWidth = 64u, kHeight = 48u;
        constexpr uint32_t kGridRes = 16u, kClipmaps = 2u, kProbeRes = 8u;
        constexpr uint32_t kGridCells = kGridRes * kGridRes * kGridRes * kClipmaps;
        constexpr uint32_t kAtlasX = 16u, kAtlasY = 9u, kMaxProbes = kAtlasX * kAtlasY;
        constexpr uint32_t kBorderedW = (kProbeRes + 2u) * kAtlasX;
        constexpr uint32_t kBorderedH = (kProbeRes + 2u) * kAtlasY;

        scene::SceneDocument document;
        RenderGraph graph;
        std::string log;
        if (!loadCornellLumenBase(document, graph, log)) { return RHITestResult::fail(log); }
        const RenderGraphProperties cacheProps{
            {"gridResolution", kGridRes}, {"clipmapCount", kClipmaps}, {"probeResolution", kProbeRes},
            {"requestedAtlasProbes", 12u}, {"traceBudget", 16u},
            {"worldExtent", 5.0f}, {"maxTraceDistance", 8.0f},
            {"maxFramesAccumulated", 4.0f}, {"retainProbesOnGlobalLightingChange", true},
        };
        if (!wireCornellRadianceCache(graph, "RadianceCache", cacheProps) ||
            !graph.markOutput("RadianceCache.cacheRadiance")) {
            return RHITestResult::fail("Failed to wire non-square WRC graph");
        }

        RenderView view;
        if (!view.setCamera(makeCornellCamera()) || !view.setRenderResolution(kWidth, kHeight)) {
            return RHITestResult::fail("Invalid camera");
        }
        view.setTemporalJitter(false);

        bench::ValidationRecorder validation;
        WrcDebugInspector inspector;
        RenderGraphPreviewRenderer preview;
        preview.bindRuntimeScene(&document);
        preview.bindRenderView(&view);
        if (!initializeSharedPreview(preview, context.enableValidation, false, false,
                context.enableValidation, validation.sink())) {
            return RHITestResult::fail("Preview init failed: " + preview.lastLog());
        }
        preview.setEnvironment({.enabled = false, .visible = false});
        preview.setDebugObserver(&inspector);
        preview.setRecordingWorkerLimit(1);

        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "RadianceCache"}, {"resources", debug::DebugValue::array({
                wrcBufferCapture("RadianceCache.updateStatistics", kLumenRadianceCacheStatsWordCount),
                wrcBufferCapture("RadianceCache.updateState", 34u),
                wrcBufferCapture("RadianceCache.cacheIndirection", kGridCells),
                wrcTextureCapture("RadianceCache.cacheRadiance", kBorderedW, kBorderedH),
            })}},
        })}}}};

        environment::WorldEnvironment world;
        world.source = environment::EnvironmentSource::HDRI;
        world.astronomy.mode = environment::AstronomyMode::Manual;
        world.moon.enabled = false;
        world.sun.enabled = true;
        world.sun.illuminance = 2.0f;
        world.sun.direction = {0.0f, -0.35f, -0.94f};
        if (!preview.setLighting(document.lighting()) || !preview.setWorldEnvironment(world)) {
            return RHITestResult::fail("Failed to initialize lighting");
        }

        const auto captureFrame = [&](LumenRadianceCacheUpdateStats& stats, std::array<uint32_t, 34>& state,
            std::vector<uint32_t>& indirection, AtlasLuminanceSummary& lum) -> std::string {
            if (!preview.render(graph, kWidth, kHeight, "RadianceCache.cacheRadiance", false)) {
                return "Render failed: " + preview.lastLog();
            }
            inspector.runtime.poll();
            if (inspector.response.value("status", "") != "ok") { return inspector.response.dump(); }
            const auto jobId = inspector.response.at("result").at("jobs").at(0).at("job").get<std::string>();
            const auto cap = inspector.runtime.core().completedCapture(jobId);
            if (!cap || cap->artifacts.size() != 4u) { return "Missing capture artifacts"; }
            if (cap->artifacts[3].bytes.size() != size_t(kBorderedW) * kBorderedH * 8u) {
                return "Non-square cacheRadiance capture size mismatch (expected 160x90 RGBA16F)";
            }
            stats = readPackedValue<LumenRadianceCacheUpdateStats>(cap->artifacts[0].bytes, 0);
            state = readPackedValue<std::array<uint32_t, 34>>(cap->artifacts[1].bytes, 0);
            indirection.resize(kGridCells);
            std::memcpy(indirection.data(), cap->artifacts[2].bytes.data(), kGridCells * sizeof(uint32_t));
            lum = summarizeResidentRadianceAtlas(cap->artifacts[2].bytes, cap->artifacts[3].bytes,
                kGridCells, kAtlasX, kAtlasY, kProbeRes);
            if (lum.texelCount == 0u || lum.nonFiniteCount != 0u || lum.negativeCount != 0u) {
                return "Invalid radiance values in non-square 160x90 atlas";
            }
            return {};
        };

        LumenRadianceCacheUpdateStats stats0{}, stats1{};
        std::array<uint32_t, 34> state0{}, state1{};
        std::vector<uint32_t> indir0, indir1;
        AtlasLuminanceSummary lum0{}, lum1{};
        if (auto err = captureFrame(stats0, state0, indir0, lum0); !err.empty()) { return RHITestResult::fail(err); }
        if (stats0.maxNumProbes != kMaxProbes || stats0.allocatedProbes == 0u ||
            stats0.allocatedProbes > kMaxProbes || stats0.tracedProbes != stats0.allocatedProbes ||
            stats0.historyValid()) {
            return RHITestResult::fail("Frame 0 non-square atlas stats mismatch (max=" +
                std::to_string(stats0.maxNumProbes) + " alloc=" + std::to_string(stats0.allocatedProbes) + ")");
        }

        // 16x sun jump triggers globalLightingChanged while retaining physical slots and retracing all in 1 frame.
        // Note: dense placement jitters screen probes per frame, so a few additional neighbor cells may be newly
        // allocated on Frame 1 while every previously resident cell retains its exact physical atlas slot.
        world.sun.illuminance = 32.0f;
        if (!preview.setWorldEnvironment(world)) { return RHITestResult::fail("Failed to update sun"); }
        if (auto err = captureFrame(stats1, state1, indir1, lum1); !err.empty()) { return RHITestResult::fail(err); }
        if (!stats1.historyValid() || !stats1.globalLightingChanged() ||
            stats1.allocatedProbes < stats0.allocatedProbes ||
            stats1.tracedProbes != stats1.allocatedProbes ||
            stats1.tracedProbes <= 16u ||
            state1[25] == 0u) {
            return RHITestResult::fail("Frame 1 smooth global refresh failed to retain slots or retrace all resident probes (alloc0=" +
                std::to_string(stats0.allocatedProbes) + " alloc1=" + std::to_string(stats1.allocatedProbes) +
                " traced1=" + std::to_string(stats1.tracedProbes) + " marked1=" + std::to_string(state1[24]) +
                " reused1=" + std::to_string(state1[25]) + " newAlloc1=" + std::to_string(state1[26]) +
                " flags1=" + std::to_string(stats1.flags) + ")");
        }
        for (uint32_t cell = 0u; cell < kGridCells; ++cell) {
            if (indir0[cell] < kMaxProbes && indir1[cell] != indir0[cell]) {
                return RHITestResult::fail("Frame 1 smooth global refresh reassigned a resident probe physical slot");
            }
        }
        if (!(lum1.meanLuminance > lum0.meanLuminance * 1.5)) {
            return RHITestResult::fail("Frame 1 smooth global refresh did not snap radiance immediately on bFirstTrace");
        }
        if (validation.failed()) {
            return RHITestResult::fail("Non-square WRC Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass("Verified RC-9 non-square 16x9 atlas and retainProbesOnGlobalLightingChange smooth refresh");
    }
};

METALLIC_REGISTER_RHI_TEST(LumenWRCNonSquareAndSmoothRefreshTest);

// TV-2 + TV-3: verifies shared opaque WRC froxel marking + clipmap-biased sampling,
// distance-attenuated skylight leaking, 3D temporal reprojection with separate unfiltered SH
// outputs for VolumetricFog, and clean camera-cut history reset.
class LumenTranslucencyVolumeSharedWrcAndTemporalTest final : public RHITest {
public:
    LumenTranslucencyVolumeSharedWrcAndTemporalTest()
    {
        type = RHITestType::Rendering;
        name = "lumen_tv_shared_wrc_and_temporal";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        using namespace render::builtin_pass;
        constexpr uint32_t kWidth = 64u, kHeight = 64u;
        bench::ValidationRecorder validation;
        auto created = createDevice(RenderGraphPreviewRenderer::defaultDeviceDesc(
            context.enableValidation, false, false, context.enableValidation, validation.sink()));
        if (hasError(created, Error::Unsupported)) {
            return RHITestResult::skip("Realtime bindless device is unavailable");
        }
        if (!created) {
            return RHITestResult::fail("Failed to create realtime device for TV-2/TV-3 test");
        }
        std::unique_ptr<Device> device = std::move(*created);
        Queue* graphicsQueue = device->getQueue(QueueType::Graphics);
        if (!graphicsQueue) {
            return RHITestResult::fail("Missing graphics queue on realtime device");
        }

        scene::SceneDocument document;
        RenderGraph graph;
        std::string log;
        if (!loadCornellLumenBase(document, graph, log)) { return RHITestResult::fail(log); }

        const RenderGraphProperties rcProps{
            {"gridResolution", 16u}, {"clipmapCount", 3u}, {"probeResolution", 8u},
            {"atlasProbesPerAxis", 16u}, {"traceBudget", 256u},
            {"worldExtent", 1.5f}, {"maxTraceDistance", 8.0f},
            {"markTranslucencyVolume", true}, {"translucencyClipmapBias", 2u},
            {"translucencyGridPixelSize", 16u}, {"translucencyEndDistanceMeters", 8.0f},
        };
        const RenderGraphProperties tvWrcProps{
            {"gridPixelSize", 16}, {"endDistanceMeters", 8.0f}, {"jitter", false}, {"spatialFilter", true},
            {"radianceCacheClipmapBias", 2}, {"skylightLeaking", 0.0f},
            {"temporalReprojection", true}, {"historyWeight", 0.8f},
        };
        const RenderGraphProperties tvLeakProps{
            {"gridPixelSize", 16}, {"endDistanceMeters", 8.0f}, {"jitter", false}, {"spatialFilter", true},
            {"skylightLeaking", 0.5f}, {"fullSkylightLeakingDistanceMeters", 4.0f},
            {"temporalReprojection", false},
        };
        const RenderGraphProperties tvNoLeakProps{
            {"gridPixelSize", 16}, {"endDistanceMeters", 8.0f}, {"jitter", false}, {"spatialFilter", true},
            {"skylightLeaking", 0.0f}, {"temporalReprojection", false},
        };
        if (!wireCornellRadianceCache(graph, "RadianceCache", rcProps) ||
            !wireCornellTranslucencyVolume(graph, "VolumeWrc", tvWrcProps, "RadianceCache") ||
            !wireCornellTranslucencyVolume(graph, "VolumeLeak", tvLeakProps) ||
            !wireCornellTranslucencyVolume(graph, "VolumeNoLeak", tvNoLeakProps) ||
            !graph.markOutput("VolumeWrc.giAmbient") ||
            !graph.markOutput("VolumeWrc.giDirectional") ||
            !graph.markOutput("VolumeWrc.giAmbientUnfiltered") ||
            !graph.markOutput("VolumeWrc.giDirectionalUnfiltered") ||
            !graph.markOutput("VolumeLeak.giAmbient") ||
            !graph.markOutput("VolumeNoLeak.giAmbient")) {
            return RHITestResult::fail("Failed to wire TV-2/TV-3 shared WRC + temporal graph");
        }

        const auto skyDir = std::filesystem::absolute(context.outputDirectory / "tv-wrc-temporal");
        std::filesystem::create_directories(skyDir);
        const auto whiteSkyPath = skyDir / "white-sky.hdr";
        const std::vector<float> whiteSky(16u * 8u * 3u, 1.0f);
        if (!stbi_write_hdr(whiteSkyPath.string().c_str(), 16, 8, 3, whiteSky.data())) {
            return RHITestResult::fail("Failed to write white-sky.hdr");
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = true, .path = whiteSkyPath, .intensity = 0.5f, .visible = false});
        environment::WorldEnvironment env{};
        env.source = environment::EnvironmentSource::HDRI;
        env.astronomy.mode = environment::AstronomyMode::Manual;
        env.moon.enabled = false;
        env.sun.enabled = true;
        env.sun.illuminance = 2.0f;
        env.sun.direction = {0.0f, -0.35f, -0.94f};
        world.setWorldEnvironment(env);
        if (!world.setLighting(document.lighting())) { return RHITestResult::fail("Failed to set lighting"); }

        RenderView view;
        if (!view.setCamera(makeCornellCamera()) || !view.setRenderResolution(kWidth, kHeight)) {
            return RHITestResult::fail("Invalid camera");
        }
        view.setTemporalJitter(false);

        WrcDebugInspector inspector;
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "RadianceCache"}, {"resources", debug::DebugValue::array({
                wrcBufferCapture("RadianceCache.updateStatistics", kLumenRadianceCacheStatsWordCount),
            })}},
        })}}}};

        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        if (!executor.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                {.initialDecodeTimeoutMilliseconds = 10000}, log)) {
            return RHITestResult::fail("Environment subsystem config failed: " + log);
        }
        if (!executor.compile(*device, graph, kWidth, kHeight, log)) {
            return RHITestResult::fail("TV-2/TV-3 graph compile failed: " + log);
        }

        const auto readVolumeMean = [&](const char* outputName, double& meanOut, std::string& errOut) -> bool {
            const auto* res = executor.outputResource(outputName);
            if (!res || !res->texture) { errOut = std::string("Missing output ") + outputName; return false; }
            const auto& td = res->desc;
            const uint64_t bytes = uint64_t(td.width) * td.height * td.depth * 8ull;
            auto rb = device->createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::HostReadback});
            auto pool = device->createCommandPool(*graphicsQueue);
            auto fence = device->createFence(false);
            if (!rb || !pool || !fence) { errOut = "Failed to allocate 3D readback helpers"; return false; }
            auto cmd = (*pool)->createCommandBuffer();
            if (!cmd) { errOut = "Failed to create readback command buffer"; return false; }
            auto slice = (*rb)->slice({0, bytes});
            if (!slice || !(*cmd)->begin() ||
                !executor.transitionOutput(**cmd, outputName, ResourceState::TransferSource) ||
                !(*cmd)->copyTextureToBuffer({.texture = res->texture, .buffer = *slice,
                    .width = td.width, .height = td.height, .depth = td.depth})) {
                errOut = std::string("Failed to record 3D readback for ") + outputName;
                return false;
            }
            const BufferBarrierDesc hostBarrier{.buffer = rb->get(),
                .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
                .after = {PipelineStageBits::Host, AccessBits::HostRead}};
            if (!(*cmd)->synchronize({.buffers = {&hostBarrier, 1}}) || !(*cmd)->end()) {
                errOut = "Failed to finalize readback command buffer";
                return false;
            }
            CommandBuffer* raw = cmd->get();
            if (!graphicsQueue->submit({.commandBuffers = {&raw, 1}, .signalFence = fence->get()}) ||
                !(*fence)->wait(UINT64_MAX)) {
                errOut = "Failed to wait for 3D readback";
                return false;
            }
            (*rb)->invalidate();
            const auto* words = static_cast<const uint16_t*>((*rb)->map());
            if (!words) { errOut = "Failed to map 3D readback"; return false; }
            double sum = 0.0;
            uint64_t count = 0;
            const uint64_t texels = uint64_t(td.width) * td.height * td.depth;
            for (uint64_t i = 0; i < texels; ++i) {
                const float r = decodeHalfFloat(words[i * 4u + 0u]);
                const float g = decodeHalfFloat(words[i * 4u + 1u]);
                const float b = decodeHalfFloat(words[i * 4u + 2u]);
                if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || r < 0.0f || g < 0.0f || b < 0.0f) {
                    (*rb)->unmap();
                    errOut = std::string("Non-finite or negative texel in ") + outputName;
                    return false;
                }
                sum += 0.2126 * double(r) + 0.7152 * double(g) + 0.0722 * double(b);
                ++count;
            }
            (*rb)->unmap();
            meanOut = count > 0 ? sum / double(count) : 0.0;
            return true;
        };

        const auto executeFrame = [&](LumenRadianceCacheUpdateStats* statsOut = nullptr) -> std::string {
            if (!executor.execute({.graphicsQueue = graphicsQueue, .recordingWorkerLimit = 1}) ||
                !executor.waitForSubmittedWork()) {
                return "Executor frame failed";
            }
            inspector.runtime.poll();
            if (statsOut) {
                if (inspector.response.value("status", "") != "ok") { return inspector.response.dump(); }
                const auto jobId = inspector.response.at("result").at("jobs").at(0).at("job").get<std::string>();
                const auto cap = inspector.runtime.core().completedCapture(jobId);
                if (!cap || cap->artifacts.size() != 1u ||
                    cap->artifacts[0].bytes.size() != sizeof(LumenRadianceCacheUpdateStats)) {
                    return "Missing RadianceCache updateStatistics capture";
                }
                *statsOut = readPackedValue<LumenRadianceCacheUpdateStats>(cap->artifacts[0].bytes, 0);
            }
            return {};
        };

        // Wait until the white HDRI sky is resident before measuring skylight leaking & temporal blending.
        const auto* skyProvider = executor.subsystemHost()->get<EnvironmentLightingSubsystem>();
        bool skyResident = false;
        for (int attempt = 0; attempt < 32 && !skyResident; ++attempt) {
            if (auto err = executeFrame(); !err.empty()) { return RHITestResult::fail(err); }
            skyResident = skyProvider->snapshot().mapAvailable;
        }
        if (!skyResident) { return RHITestResult::fail("White HDRI sky did not become resident"); }

        // Frame A: camera cut resets temporal history so giAmbient == giAmbientUnfiltered.
        view.cameraCut();
        LumenRadianceCacheUpdateStats rcStats{};
        if (auto err = executeFrame(&rcStats); !err.empty()) { return RHITestResult::fail(err); }
        if (rcStats.allocatedProbes == 0u) {
            return RHITestResult::fail("TV-2 shared WRC marked zero probes");
        }
        double wrcA = 0.0, unfA = 0.0, leakA = 0.0, noLeakA = 0.0;
        if (!readVolumeMean("VolumeWrc.giAmbient", wrcA, log) ||
            !readVolumeMean("VolumeWrc.giAmbientUnfiltered", unfA, log) ||
            !readVolumeMean("VolumeLeak.giAmbient", leakA, log) ||
            !readVolumeMean("VolumeNoLeak.giAmbient", noLeakA, log)) {
            return RHITestResult::fail(log);
        }
        if (!(wrcA > 0.005 && std::abs(wrcA - unfA) <= 0.015 * std::max(unfA, 0.1))) {
            return RHITestResult::fail("Frame A TV-2/TV-3 cold start mismatch (wrcA=" + std::to_string(wrcA) +
                " unfA=" + std::to_string(unfA) + ")");
        }
        if (!(leakA > noLeakA + 0.005)) {
            return RHITestResult::fail("Frame A TV-3 skylightLeaking did not increase occluded froxel lighting (leak=" +
                std::to_string(leakA) + " noLeak=" + std::to_string(noLeakA) + ")");
        }

        // Frame B: boost sun 16x without camera cut; giAmbient blends 80% history while giAmbientUnfiltered jumps.
        env.sun.illuminance = 32.0f;
        world.setWorldEnvironment(env);
        if (auto err = executeFrame(); !err.empty()) { return RHITestResult::fail(err); }
        double wrcB = 0.0, unfB = 0.0;
        if (!readVolumeMean("VolumeWrc.giAmbient", wrcB, log) ||
            !readVolumeMean("VolumeWrc.giAmbientUnfiltered", unfB, log)) {
            return RHITestResult::fail(log);
        }
        const double unfDelta = unfB - unfA;
        const double wrcDelta = wrcB - wrcA;
        if (!(unfB > unfA * 1.3 && wrcDelta > 0.0 && wrcDelta < 0.55 * unfDelta)) {
            return RHITestResult::fail("Frame B TV-3 temporal reprojection failed to damp jump vs unfiltered output (wrcA=" +
                std::to_string(wrcA) + " wrcB=" + std::to_string(wrcB) + " unfA=" + std::to_string(unfA) +
                " unfB=" + std::to_string(unfB) + ")");
        }

        // Frame C: camera cut invalidates 3D temporal history so giAmbient snaps back to giAmbientUnfiltered.
        view.cameraCut();
        if (auto err = executeFrame(); !err.empty()) { return RHITestResult::fail(err); }
        double wrcC = 0.0, unfC = 0.0;
        if (!readVolumeMean("VolumeWrc.giAmbient", wrcC, log) ||
            !readVolumeMean("VolumeWrc.giAmbientUnfiltered", unfC, log)) {
            return RHITestResult::fail(log);
        }
        if (std::abs(wrcC - unfC) > 0.015 * std::max(unfC, 0.1)) {
            return RHITestResult::fail("Frame C TV-3 cameraCut did not reset 3D temporal history (wrcC=" +
                std::to_string(wrcC) + " unfC=" + std::to_string(unfC) + ")");
        }

        if (auto idle = device->waitIdle(); !idle) {
            return RHITestResult::fail("TV-2/TV-3 device waitIdle failed");
        }
        if (validation.failed()) {
            return RHITestResult::fail("TV-2/TV-3 Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass("Verified TV-2 shared WRC froxel marking/sampling and TV-3 skylight leaking + 3D temporal reprojection");
    }
};

METALLIC_REGISTER_RHI_TEST(LumenTranslucencyVolumeSharedWrcAndTemporalTest);

bool readTexture2DRgba16f(render::Device& device, render::Queue* graphicsQueue,
    render::RenderGraphExecutor& executor, const char* outputName,
    std::vector<std::array<float, 4>>& outPixels, uint32_t& outWidth, uint32_t& outHeight,
    std::string& errOut)
{
    using namespace render;
    const auto* res = executor.outputResource(outputName);
    if (!res || !res->texture) {
        errOut = std::string("Missing RGBA16F output ") + outputName;
        return false;
    }
    if (res->desc.format != Format::RGBA16Sfloat) {
        errOut = std::string("Unexpected format on ") + outputName + " (expected RGBA16Sfloat)";
        return false;
    }
    outWidth = res->desc.width;
    outHeight = res->desc.height;
    const uint64_t texels = uint64_t(outWidth) * outHeight;
    const uint64_t bytes = texels * 8ull;
    auto rb = device.createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
        .memoryLocation = MemoryLocation::HostReadback});
    auto pool = device.createCommandPool(*graphicsQueue);
    auto fence = device.createFence(false);
    if (!rb || !pool || !fence) {
        errOut = "Failed to allocate RGBA16F readback helpers";
        return false;
    }
    auto cmd = (*pool)->createCommandBuffer();
    if (!cmd) {
        errOut = "Failed to create RGBA16F readback command buffer";
        return false;
    }
    auto slice = (*rb)->slice({0, bytes});
    if (!slice || !(*cmd)->begin() ||
        !executor.transitionOutput(**cmd, outputName, ResourceState::TransferSource) ||
        !(*cmd)->copyTextureToBuffer({.texture = res->texture, .buffer = *slice,
            .width = outWidth, .height = outHeight, .depth = 1u})) {
        errOut = std::string("Failed to record RGBA16F readback for ") + outputName;
        return false;
    }
    const BufferBarrierDesc hostBarrier{.buffer = rb->get(),
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::Host, AccessBits::HostRead}};
    if (!(*cmd)->synchronize({.buffers = {&hostBarrier, 1}}) || !(*cmd)->end()) {
        errOut = "Failed to finalize RGBA16F readback command buffer";
        return false;
    }
    CommandBuffer* raw = cmd->get();
    if (!graphicsQueue->submit({.commandBuffers = {&raw, 1}, .signalFence = fence->get()}) ||
        !(*fence)->wait(UINT64_MAX)) {
        errOut = "Failed to wait for RGBA16F readback";
        return false;
    }
    (*rb)->invalidate();
    const auto* words = static_cast<const uint16_t*>((*rb)->map());
    if (!words) {
        errOut = "Failed to map RGBA16F readback buffer";
        return false;
    }
    outPixels.resize(static_cast<size_t>(texels));
    for (uint64_t i = 0; i < texels; ++i) {
        outPixels[static_cast<size_t>(i)] = {
            decodeHalfFloat(words[i * 4u + 0u]),
            decodeHalfFloat(words[i * 4u + 1u]),
            decodeHalfFloat(words[i * 4u + 2u]),
            decodeHalfFloat(words[i * 4u + 3u]),
        };
    }
    (*rb)->unmap();
    return true;
}

bool readTexture2DR16f(render::Device& device, render::Queue* graphicsQueue,
    render::RenderGraphExecutor& executor, const char* outputName,
    std::vector<float>& outPixels, uint32_t& outWidth, uint32_t& outHeight,
    std::string& errOut)
{
    using namespace render;
    const auto* res = executor.outputResource(outputName);
    if (!res || !res->texture) {
        errOut = std::string("Missing R16F output ") + outputName;
        return false;
    }
    if (res->desc.format != Format::R16Sfloat) {
        errOut = std::string("Unexpected format on ") + outputName + " (expected R16Sfloat)";
        return false;
    }
    outWidth = res->desc.width;
    outHeight = res->desc.height;
    const uint64_t texels = uint64_t(outWidth) * outHeight;
    const uint64_t bytes = texels * 2ull;
    auto rb = device.createBuffer({.size = bytes, .usage = BufferUsageBits::TransferDestination,
        .memoryLocation = MemoryLocation::HostReadback});
    auto pool = device.createCommandPool(*graphicsQueue);
    auto fence = device.createFence(false);
    if (!rb || !pool || !fence) {
        errOut = "Failed to allocate R16F readback helpers";
        return false;
    }
    auto cmd = (*pool)->createCommandBuffer();
    if (!cmd) {
        errOut = "Failed to create R16F readback command buffer";
        return false;
    }
    auto slice = (*rb)->slice({0, bytes});
    if (!slice || !(*cmd)->begin() ||
        !executor.transitionOutput(**cmd, outputName, ResourceState::TransferSource) ||
        !(*cmd)->copyTextureToBuffer({.texture = res->texture, .buffer = *slice,
            .width = outWidth, .height = outHeight, .depth = 1u})) {
        errOut = std::string("Failed to record R16F readback for ") + outputName;
        return false;
    }
    const BufferBarrierDesc hostBarrier{.buffer = rb->get(),
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::Host, AccessBits::HostRead}};
    if (!(*cmd)->synchronize({.buffers = {&hostBarrier, 1}}) || !(*cmd)->end()) {
        errOut = "Failed to finalize R16F readback command buffer";
        return false;
    }
    CommandBuffer* raw = cmd->get();
    if (!graphicsQueue->submit({.commandBuffers = {&raw, 1}, .signalFence = fence->get()}) ||
        !(*fence)->wait(UINT64_MAX)) {
        errOut = "Failed to wait for R16F readback";
        return false;
    }
    (*rb)->invalidate();
    const auto* words = static_cast<const uint16_t*>((*rb)->map());
    if (!words) {
        errOut = "Failed to map R16F readback buffer";
        return false;
    }
    outPixels.resize(static_cast<size_t>(texels));
    for (uint64_t i = 0; i < texels; ++i) {
        outPixels[static_cast<size_t>(i)] = decodeHalfFloat(words[i]);
    }
    (*rb)->unmap();
    return true;
}

struct ImageRgbStats {
    double meanLuma = 0.0;
    double litFraction = 0.0;
    uint64_t nonFiniteCount = 0;
    uint64_t negativeCount = 0;
};

ImageRgbStats analyzeRgbPixels(const std::vector<std::array<float, 4>>& pixels)
{
    ImageRgbStats stats{};
    double lumaSum = 0.0;
    uint64_t litCount = 0;
    for (const auto& px : pixels) {
        for (int c = 0; c < 3; ++c) {
            if (!std::isfinite(px[c])) { ++stats.nonFiniteCount; }
            else if (px[c] < -1e-5f) { ++stats.negativeCount; }
        }
        const double luma = 0.2126 * std::max(double(px[0]), 0.0) +
            0.7152 * std::max(double(px[1]), 0.0) +
            0.0722 * std::max(double(px[2]), 0.0);
        lumaSum += luma;
        if (luma > 1e-4) { ++litCount; }
    }
    if (!pixels.empty()) {
        stats.meanLuma = lumaSum / double(pixels.size());
        stats.litFraction = double(litCount) / double(pixels.size());
    }
    return stats;
}

std::array<double, 3> regionMeanRgb(const std::vector<std::array<float, 4>>& pixels,
    uint32_t width, uint32_t height, float uMin, float uMax, float vMin, float vMax)
{
    const uint32_t x0 = std::min(width, static_cast<uint32_t>(std::floor(uMin * float(width))));
    const uint32_t x1 = std::min(width, static_cast<uint32_t>(std::ceil(uMax * float(width))));
    const uint32_t y0 = std::min(height, static_cast<uint32_t>(std::floor(vMin * float(height))));
    const uint32_t y1 = std::min(height, static_cast<uint32_t>(std::ceil(vMax * float(height))));
    std::array<double, 3> sum{0.0, 0.0, 0.0};
    uint64_t count = 0;
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            const auto& px = pixels[size_t(y) * width + x];
            sum[0] += std::max(double(px[0]), 0.0);
            sum[1] += std::max(double(px[1]), 0.0);
            sum[2] += std::max(double(px[2]), 0.0);
            ++count;
        }
    }
    if (count > 0) {
        sum[0] /= double(count);
        sum[1] /= double(count);
        sum[2] /= double(count);
    }
    return sum;
}

// HWRT Lumen Phase 1: Pure-HWRT zero-GDF Cornell Box ReSTIR gather test.
// Validates inline RayQuery + SurfaceCache + HWRT Radiosity + ReSTIR (Validation/Initial/Temporal/Spatial/Upsample)
// + enhanced TemporalGather (ShortRangeAO + HistoryFix + neighborhoodClamp + varianceGuidedBilateral),
// color bleeding, fixedJitterIndex determinism, downsampleFactor=1 vs 2, and zero Vulkan VUIDs.
class LumenReSTIRGatherCornellBoxTest final : public RHITest {
public:
    LumenReSTIRGatherCornellBoxTest()
    {
        type = RHITestType::Rendering;
        name = "lumen_restir_gather_cornell_box";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 128u, kHeight = 128u;

        bench::ValidationRecorder validation;
        auto created = createDevice(RenderGraphPreviewRenderer::defaultDeviceDesc(
            context.enableValidation, true, false, context.enableValidation, validation.sink()));
        if (hasError(created, Error::Unsupported)) {
            return RHITestResult::skip("Ray-query Vulkan device is unavailable");
        }
        if (!created) {
            return RHITestResult::fail("Failed to create ray-query device for ReSTIR CornellBox test");
        }
        std::unique_ptr<Device> device = std::move(*created);
        const auto caps = device->capabilities();
        if (!caps.rayQuery || !caps.rayTracingAccelerationStructure || !caps.clusterAccelerationStructure) {
            return RHITestResult::skip("HWRT Lumen ReSTIR requires rayQuery, rayTracingAccelerationStructure, and clusterAccelerationStructure");
        }
        Queue* graphicsQueue = device->getQueue(QueueType::Graphics);
        if (!graphicsQueue) {
            return RHITestResult::fail("Missing graphics queue on ray-query device");
        }

        const auto root = std::filesystem::path(PROJECT_SOURCE_DIR);
        scene::SceneDocument document;
        if (!document.load(root / "Asset/Lumen/CornellBox.metallic_scene.json")) {
            return RHITestResult::fail("Failed to load CornellBox scene: " + document.lastLoadResult().error);
        }

        RenderGraph graph;
        std::string log;
        if (!loadRenderGraphFromFile(root / "Pipelines/Samples/lumen_cornell_box_restir.metallic_graph.json", graph, log)) {
            return RHITestResult::fail("Failed to load lumen_cornell_box_restir graph: " + log);
        }
        if (graph.findNode("GlobalDistanceFieldPages") != nullptr) {
            return RHITestResult::fail("Pure-HWRT lumen_cornell_box_restir graph must not contain GlobalDistanceFieldPages");
        }
        auto* gatherNode = graph.findNode("Gather");
        if (!gatherNode || gatherNode->type != "LumenReSTIRGatherPass") {
            return RHITestResult::fail("Missing LumenReSTIRGatherPass 'Gather' node");
        }
        // Enable deterministic jitter and periodic Stage 0 hardware history validation.
        auto gatherProps = gatherNode->properties;
        gatherProps["fixedJitterIndex"] = 3;
        gatherProps["validateEveryNFrames"] = 1;
        graph.setNodeProperties(gatherNode->id, gatherProps);
        if (!graph.markOutput("Gather.indirectDiffuse") ||
            !graph.markOutput("Gather.resolveVariance") ||
            !graph.markOutput("Temporal.indirectDiffuse")) {
            return RHITestResult::fail("Failed to mark ReSTIR CornellBox diagnostic outputs");
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment(document.environment());
        (void)world.setWorldEnvironment(document.worldEnvironment());
        if (!world.setLighting(document.lighting())) {
            return RHITestResult::fail("Failed to set CornellBox lighting");
        }

        RenderView view;
        if (!view.setCamera(makeCornellCamera()) || !view.setRenderResolution(kWidth, kHeight)) {
            return RHITestResult::fail("Failed to configure CornellBox camera");
        }
        view.setTemporalJitter(false);

        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        if (!executor.compile(*device, graph, kWidth, kHeight, log)) {
            return RHITestResult::fail("Pure-HWRT ReSTIR CornellBox compile failed: " + log);
        }

        const auto runFrame = [&](RenderGraphExecutor& exec) -> bool {
            return exec.execute({.graphicsQueue = graphicsQueue, .recordingWorkerLimit = 1}) &&
                exec.waitForSubmittedWork();
        };

        // Frame 0 capture for determinism check against a second fresh executor.
        if (!runFrame(executor)) {
            return RHITestResult::fail("ReSTIR CornellBox frame 0 failed");
        }
        std::vector<std::array<float, 4>> frame0Gather;
        uint32_t w = 0, h = 0;
        if (!readTexture2DRgba16f(*device, graphicsQueue, executor, "Gather.indirectDiffuse", frame0Gather, w, h, log)) {
            return RHITestResult::fail(log);
        }

        // Run frames 1..5 to exercise Temporal Resampling + Stage 0 Validation + Spatial HWRT Final + TemporalGather.
        for (uint32_t frame = 1; frame < 6; ++frame) {
            if (!runFrame(executor)) {
                return RHITestResult::fail("ReSTIR CornellBox frame " + std::to_string(frame) + " failed");
            }
        }

        std::vector<std::array<float, 4>> temporalIndirect;
        std::vector<float> resolveVariance;
        if (!readTexture2DRgba16f(*device, graphicsQueue, executor, "Temporal.indirectDiffuse", temporalIndirect, w, h, log) ||
            !readTexture2DR16f(*device, graphicsQueue, executor, "Gather.resolveVariance", resolveVariance, w, h, log)) {
            return RHITestResult::fail(log);
        }

        const ImageRgbStats ds2Stats = analyzeRgbPixels(temporalIndirect);
        if (ds2Stats.nonFiniteCount > 0 || ds2Stats.negativeCount > 0) {
            return RHITestResult::fail("ReSTIR CornellBox (ds=2) produced non-finite (" +
                std::to_string(ds2Stats.nonFiniteCount) + ") or negative (" +
                std::to_string(ds2Stats.negativeCount) + ") texels");
        }
        if (!(ds2Stats.meanLuma > 0.005 && ds2Stats.litFraction > 0.40)) {
            return RHITestResult::fail("ReSTIR CornellBox (ds=2) indirect GI too dark (meanLuma=" +
                std::to_string(ds2Stats.meanLuma) + ", litFraction=" + std::to_string(ds2Stats.litFraction) + ")");
        }

        uint64_t varNonFinite = 0, varNegative = 0;
        double varSum = 0.0;
        for (float v : resolveVariance) {
            if (!std::isfinite(v)) { ++varNonFinite; }
            else if (v < -1e-5f) { ++varNegative; }
            else { varSum += double(v); }
        }
        if (varNonFinite > 0 || varNegative > 0) {
            return RHITestResult::fail("Gather.resolveVariance produced non-finite or negative values");
        }

        // Verify physical red-left / green-right color bleeding on neutral interior surfaces.
        const auto leftRgb = regionMeanRgb(temporalIndirect, w, h, 0.20f, 0.42f, 0.35f, 0.75f);
        const auto rightRgb = regionMeanRgb(temporalIndirect, w, h, 0.58f, 0.80f, 0.35f, 0.75f);
        const double leftRG = leftRgb[0] / std::max(leftRgb[1], 1e-5);
        const double rightGR = rightRgb[1] / std::max(rightRgb[0], 1e-5);
        if (!(leftRG > 1.08 && rightGR > 1.08)) {
            return RHITestResult::fail("ReSTIR CornellBox failed red-left / green-right color bleed (left R/G=" +
                std::to_string(leftRG) + ", right G/R=" + std::to_string(rightGR) + ")");
        }

        // Determinism check: a second fresh executor at frame 0 with fixedJitterIndex=3 must match Gather.indirectDiffuse.
        {
            RenderGraphExecutor detExec;
            detExec.bindRenderWorld(&world);
            detExec.bindRenderView(&view);
            if (!detExec.compile(*device, graph, kWidth, kHeight, log)) {
                return RHITestResult::fail("ReSTIR CornellBox determinism executor compile failed: " + log);
            }
            if (!runFrame(detExec)) {
                return RHITestResult::fail("ReSTIR CornellBox determinism frame 0 failed");
            }
            std::vector<std::array<float, 4>> detGather;
            if (!readTexture2DRgba16f(*device, graphicsQueue, detExec, "Gather.indirectDiffuse", detGather, w, h, log)) {
                return RHITestResult::fail(log);
            }
            double maxAbsDiff = 0.0;
            for (size_t i = 0; i < frame0Gather.size(); ++i) {
                for (int c = 0; c < 3; ++c) {
                    maxAbsDiff = std::max(maxAbsDiff, std::abs(double(frame0Gather[i][c]) - double(detGather[i][c])));
                }
            }
            if (!(maxAbsDiff <= 1e-3)) {
                return RHITestResult::fail("ReSTIR CornellBox fixedJitterIndex determinism failed (maxAbsDiff=" +
                    std::to_string(maxAbsDiff) + ")");
            }
        }

        // Full-resolution (downsampleFactor = 1) verification.
        gatherProps["downsampleFactor"] = 1;
        graph.setNodeProperties(gatherNode->id, gatherProps);
        if (!executor.compile(*device, graph, kWidth, kHeight, log)) {
            return RHITestResult::fail("ReSTIR CornellBox (ds=1) compile failed: " + log);
        }
        for (uint32_t frame = 0; frame < 3; ++frame) {
            if (!runFrame(executor)) {
                return RHITestResult::fail("ReSTIR CornellBox (ds=1) frame " + std::to_string(frame) + " failed");
            }
        }
        std::vector<std::array<float, 4>> ds1Indirect;
        if (!readTexture2DRgba16f(*device, graphicsQueue, executor, "Temporal.indirectDiffuse", ds1Indirect, w, h, log)) {
            return RHITestResult::fail(log);
        }
        const ImageRgbStats ds1Stats = analyzeRgbPixels(ds1Indirect);
        if (ds1Stats.nonFiniteCount > 0 || ds1Stats.negativeCount > 0 || !(ds1Stats.meanLuma > 0.005)) {
            return RHITestResult::fail("ReSTIR CornellBox (ds=1) invalid or dark indirect GI (meanLuma=" +
                std::to_string(ds1Stats.meanLuma) + ")");
        }

        if (auto idle = device->waitIdle(); !idle) {
            return RHITestResult::fail("ReSTIR CornellBox waitIdle failed");
        }
        if (validation.failed()) {
            return RHITestResult::fail("ReSTIR CornellBox Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass("Verified zero-GDF HWRT ReSTIR CornellBox (ds2 meanLuma=" +
            std::to_string(ds2Stats.meanLuma) + ", left R/G=" + std::to_string(leftRG) +
            ", right G/R=" + std::to_string(rightGR) + ", meanVar=" +
            std::to_string(resolveVariance.empty() ? 0.0 : varSum / double(resolveVariance.size())) +
            ", ds1 meanLuma=" + std::to_string(ds1Stats.meanLuma) + ")");
    }
};

METALLIC_REGISTER_RHI_TEST(LumenReSTIRGatherCornellBoxTest);

// HWRT Lumen Phase 1: Pure-HWRT zero-GDF Sponza GI multi-frame + camera motion test.
// Validates persistent HWRT SurfaceCache + HWRT Radiosity + ReSTIR (roughSpecular + hwrtFinal)
// + ShortRangeAO + TemporalGather (HistoryFix + neighborhoodClamp + varianceGuidedBilateral) + VSM.
class LumenReSTIRGatherSponzaGITest final : public RHITest {
public:
    LumenReSTIRGatherSponzaGITest()
    {
        type = RHITestType::Rendering;
        name = "lumen_restir_gather_sponza_gi";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        constexpr uint32_t kWidth = 320u, kHeight = 180u;

        const auto root = std::filesystem::path(PROJECT_SOURCE_DIR);
        const auto scenePath = root / "Asset/Sponza/SponzaGI.metallic_scene.json";
        const auto graphPath = root / "Pipelines/Samples/sponza_gi_hwrt_restir.metallic_graph.json";
        if (!std::filesystem::exists(scenePath) || !std::filesystem::exists(graphPath)) {
            return RHITestResult::skip("Missing SponzaGI scene or sponza_gi_hwrt_restir graph");
        }

        bench::ValidationRecorder validation;
        auto created = createDevice(RenderGraphPreviewRenderer::defaultDeviceDesc(
            context.enableValidation, true, false, context.enableValidation, validation.sink()));
        if (hasError(created, Error::Unsupported)) {
            return RHITestResult::skip("Ray-query Vulkan device is unavailable");
        }
        if (!created) {
            return RHITestResult::fail("Failed to create ray-query device for ReSTIR Sponza GI test");
        }
        std::unique_ptr<Device> device = std::move(*created);
        const auto caps = device->capabilities();
        if (!caps.rayQuery || !caps.rayTracingAccelerationStructure || !caps.clusterAccelerationStructure) {
            return RHITestResult::skip("HWRT Lumen ReSTIR requires rayQuery, rayTracingAccelerationStructure, and clusterAccelerationStructure");
        }
        Queue* graphicsQueue = device->getQueue(QueueType::Graphics);
        if (!graphicsQueue) {
            return RHITestResult::fail("Missing graphics queue on ray-query device");
        }

        scene::SceneDocument document;
        if (!document.load(scenePath)) {
            return RHITestResult::fail("Failed to load SponzaGI scene: " + document.lastLoadResult().error);
        }

        RenderGraph graph;
        std::string log;
        if (!loadRenderGraphFromFile(graphPath, graph, log)) {
            return RHITestResult::fail("Failed to load sponza_gi_hwrt_restir graph: " + log);
        }
        if (graph.findNode("GlobalDistanceFieldPages") != nullptr) {
            return RHITestResult::fail("Pure-HWRT sponza_gi_hwrt_restir graph must not contain GlobalDistanceFieldPages");
        }
        if (!graph.markOutput("SurfaceCache.lighting") ||
            !graph.markOutput("Radiosity.lighting") ||
            !graph.markOutput("Gather.indirectDiffuse") ||
            !graph.markOutput("Gather.resolveVariance") ||
            !graph.markOutput("Temporal.indirectDiffuse") ||
            !graph.markOutput("Temporal.roughSpecular")) {
            return RHITestResult::fail("Failed to mark Sponza GI ReSTIR diagnostic outputs");
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment(document.environment());
        (void)world.setWorldEnvironment(document.worldEnvironment());
        if (!world.setLighting(document.lighting())) {
            return RHITestResult::fail("Failed to set SponzaGI lighting");
        }

        const auto makeStartCamera = []() {
            ViewCamera camera;
            camera.eye = {8.7f, 1.65f, 0.15f};
            camera.center = {-8.0f, 1.3f, -0.3f};
            camera.up = {0.0f, 1.0f, 0.0f};
            camera.fovDegrees = 60.0f;
            camera.nearPlane = 0.05f;
            camera.farPlane = 100.0f;
            return camera;
        };

        RenderView view;
        if (!view.setCamera(makeStartCamera()) || !view.setRenderResolution(kWidth, kHeight)) {
            return RHITestResult::fail("Failed to configure SponzaGI camera");
        }
        view.setTemporalJitter(false);

        const auto runSponzaTrajectory = [&](RenderGraphExecutor& exec, const char* tag) -> std::string {
            ViewCamera camera = makeStartCamera();
            if (!view.setCamera(camera)) { return std::string(tag) + ": setCamera failed"; }
            view.cameraCut();
            for (uint32_t frame = 0; frame < 6; ++frame) {
                if (!exec.execute({.graphicsQueue = graphicsQueue, .recordingWorkerLimit = 1}) ||
                    !exec.waitForSubmittedWork()) {
                    return std::string(tag) + " static frame " + std::to_string(frame) + " failed";
                }
            }
            camera.eye = {8.3f, 1.65f, 0.35f};
            camera.center = {-8.0f, 1.3f, -0.05f};
            if (!view.setCamera(camera) ||
                !exec.execute({.graphicsQueue = graphicsQueue, .recordingWorkerLimit = 1}) ||
                !exec.waitForSubmittedWork()) {
                return std::string(tag) + " motion frame 6 failed";
            }
            camera.eye = {7.9f, 1.65f, 0.55f};
            camera.center = {-8.0f, 1.3f, 0.20f};
            if (!view.setCamera(camera) ||
                !exec.execute({.graphicsQueue = graphicsQueue, .recordingWorkerLimit = 1}) ||
                !exec.waitForSubmittedWork()) {
                return std::string(tag) + " motion frame 7 failed";
            }
            return {};
        };

        // 1. Run pure-HWRT zero-GDF ReSTIR graph.
        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        if (!executor.compile(*device, graph, kWidth, kHeight, log)) {
            return RHITestResult::fail("Pure-HWRT ReSTIR SponzaGI compile failed: " + log);
        }
        if (auto err = runSponzaTrajectory(executor, "HWRT ReSTIR SponzaGI"); !err.empty()) {
            return RHITestResult::fail(err);
        }

        std::vector<std::array<float, 4>> hwrtSc, hwrtRad, hwrtGather, indirectDiffuse, roughSpecular;
        std::vector<float> resolveVariance;
        uint32_t w = 0, h = 0;
        if (!readTexture2DRgba16f(*device, graphicsQueue, executor, "SurfaceCache.lighting", hwrtSc, w, h, log) ||
            !readTexture2DRgba16f(*device, graphicsQueue, executor, "Radiosity.lighting", hwrtRad, w, h, log) ||
            !readTexture2DRgba16f(*device, graphicsQueue, executor, "Gather.indirectDiffuse", hwrtGather, w, h, log) ||
            !readTexture2DRgba16f(*device, graphicsQueue, executor, "Temporal.indirectDiffuse", indirectDiffuse, w, h, log) ||
            !readTexture2DRgba16f(*device, graphicsQueue, executor, "Temporal.roughSpecular", roughSpecular, w, h, log) ||
            !readTexture2DR16f(*device, graphicsQueue, executor, "Gather.resolveVariance", resolveVariance, w, h, log)) {
            return RHITestResult::fail(log);
        }

        const ImageRgbStats hwrtScStats = analyzeRgbPixels(hwrtSc);
        const ImageRgbStats hwrtRadStats = analyzeRgbPixels(hwrtRad);
        const ImageRgbStats hwrtGatherStats = analyzeRgbPixels(hwrtGather);
        const ImageRgbStats diffStats = analyzeRgbPixels(indirectDiffuse);
        const ImageRgbStats specStats = analyzeRgbPixels(roughSpecular);
        if (diffStats.nonFiniteCount > 0 || diffStats.negativeCount > 0) {
            return RHITestResult::fail("SponzaGI ReSTIR indirectDiffuse has non-finite or negative texels");
        }
        if (specStats.nonFiniteCount > 0 || specStats.negativeCount > 0) {
            return RHITestResult::fail("SponzaGI ReSTIR roughSpecular has non-finite or negative texels");
        }
        for (float v : resolveVariance) {
            if (!std::isfinite(v) || v < -1e-5f) {
                return RHITestResult::fail("SponzaGI ReSTIR resolveVariance has non-finite or negative texels");
            }
        }

        // 2. Run SWRT baseline (sponza_gi_realtime) along the identical trajectory for physical energy parity check.
        const auto swrtGraphPath = root / "Pipelines/Samples/sponza_gi_realtime.metallic_graph.json";
        RenderGraph swrtGraph;
        if (!loadRenderGraphFromFile(swrtGraphPath, swrtGraph, log)) {
            return RHITestResult::fail("Failed to load sponza_gi_realtime reference graph: " + log);
        }
        if (!swrtGraph.markOutput("SurfaceCache.lighting") ||
            !swrtGraph.markOutput("Radiosity.lighting") ||
            !swrtGraph.markOutput("Gather.indirectDiffuse") ||
            !swrtGraph.markOutput("Temporal.indirectDiffuse")) {
            return RHITestResult::fail("Failed to mark SWRT SponzaGI reference outputs");
        }
        RenderGraphExecutor swrtExecutor;
        swrtExecutor.bindRenderWorld(&world);
        swrtExecutor.bindRenderView(&view);
        if (!swrtExecutor.compile(*device, swrtGraph, kWidth, kHeight, log)) {
            return RHITestResult::fail("SWRT SponzaGI reference compile failed: " + log);
        }
        if (auto err = runSponzaTrajectory(swrtExecutor, "SWRT SponzaGI"); !err.empty()) {
            return RHITestResult::fail(err);
        }

        std::vector<std::array<float, 4>> swrtSc, swrtRad, swrtGather, swrtIndirect;
        if (!readTexture2DRgba16f(*device, graphicsQueue, swrtExecutor, "SurfaceCache.lighting", swrtSc, w, h, log) ||
            !readTexture2DRgba16f(*device, graphicsQueue, swrtExecutor, "Radiosity.lighting", swrtRad, w, h, log) ||
            !readTexture2DRgba16f(*device, graphicsQueue, swrtExecutor, "Gather.indirectDiffuse", swrtGather, w, h, log) ||
            !readTexture2DRgba16f(*device, graphicsQueue, swrtExecutor, "Temporal.indirectDiffuse", swrtIndirect, w, h, log)) {
            return RHITestResult::fail(log);
        }
        const ImageRgbStats swrtScStats = analyzeRgbPixels(swrtSc);
        const ImageRgbStats swrtRadStats = analyzeRgbPixels(swrtRad);
        const ImageRgbStats swrtGatherStats = analyzeRgbPixels(swrtGather);
        const ImageRgbStats swrtDiffStats = analyzeRgbPixels(swrtIndirect);

        const double ratio = diffStats.meanLuma / std::max(swrtDiffStats.meanLuma, 1e-6);
        const std::string telemetry =
            "HWRT[SC=" + std::to_string(hwrtScStats.meanLuma) +
            " Rad=" + std::to_string(hwrtRadStats.meanLuma) +
            " Gather=" + std::to_string(hwrtGatherStats.meanLuma) +
            " Temp=" + std::to_string(diffStats.meanLuma) +
            " lit=" + std::to_string(diffStats.litFraction) +
            " Spec=" + std::to_string(specStats.meanLuma) +
            "] vs SWRT[SC=" + std::to_string(swrtScStats.meanLuma) +
            " Rad=" + std::to_string(swrtRadStats.meanLuma) +
            " Gather=" + std::to_string(swrtGatherStats.meanLuma) +
            " Temp=" + std::to_string(swrtDiffStats.meanLuma) +
            " lit=" + std::to_string(swrtDiffStats.litFraction) +
            "] ratio=" + std::to_string(ratio);

        if (!(diffStats.meanLuma > 0.0005 && diffStats.litFraction > 0.20)) {
            return RHITestResult::fail("SponzaGI ReSTIR indirectDiffuse degenerate: " + telemetry);
        }
        if (!(specStats.meanLuma > 0.0005)) {
            return RHITestResult::fail("SponzaGI ReSTIR roughSpecular too dark: " + telemetry);
        }
        if (!(ratio >= 0.45 && ratio <= 2.5)) {
            return RHITestResult::fail("SponzaGI ReSTIR energy diverges from SWRT baseline: " + telemetry);
        }

        if (auto idle = device->waitIdle(); !idle) {
            return RHITestResult::fail("SponzaGI ReSTIR waitIdle failed");
        }
        if (validation.failed()) {
            return RHITestResult::fail("SponzaGI ReSTIR Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass("Verified zero-GDF HWRT ReSTIR SponzaGI parity vs SWRT across camera motion: " + telemetry);
    }
};

METALLIC_REGISTER_RHI_TEST(LumenReSTIRGatherSponzaGITest);

// HWRT Lumen Phase 2 (RC-11 + real RC-7 backface flags): verifies zero-GDF
// LumenRadianceCachePass (hardwareRayTracing=true) on CornellBox:
//  - Zero GlobalDistanceFieldPages node / inputs
//  - Non-square pow2-X atlas (RC-9) + 8-word updateStatistics (VZ-3)
//  - Real HWRT R16_UINT depth metadata: frontface hits, single-sided backface hits
//    with exact zero raw radiance, and 0xFFFF sky misses
//  - RC-7 spatial filter thin-wall backface rejection on adjacent interior/exterior probes
//  - RC-6 post-filter temporal EMA damping vs instant snap
//  - HWRT sparse continuation (2nd-bounce RayQuery + cardAlbedo)
//  - Zero Vulkan validation errors
class LumenRadianceCacheHWRTTest final : public RHITest {
public:
    LumenRadianceCacheHWRTTest()
    {
        type = RHITestType::Rendering;
        name = "lumen_radiance_cache_hwrt";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        using namespace render::builtin_pass;
        constexpr uint32_t kWidth = 96u, kHeight = 64u;
        constexpr uint32_t kGridRes = 32u, kClipmaps = 2u, kProbeRes = 8u;
        constexpr uint32_t kGridCells = kGridRes * kGridRes * kGridRes * kClipmaps;
        constexpr uint32_t kRequestedAtlas = 28u;
        constexpr uint32_t kAtlasX = 32u;
        constexpr uint32_t kAtlasY = (kRequestedAtlas * kRequestedAtlas + kAtlasX - 1u) / kAtlasX; // 25
        constexpr uint32_t kAtlasSlots = kAtlasX * kAtlasY; // 800
        constexpr uint32_t kBorderedW = (kProbeRes + 2u) * kAtlasX;
        constexpr uint32_t kBorderedH = (kProbeRes + 2u) * kAtlasY;
        constexpr uint32_t kDirections = kProbeRes * kProbeRes;

        bench::ValidationRecorder validation;
        auto created = createDevice(RenderGraphPreviewRenderer::defaultDeviceDesc(
            context.enableValidation, true, false, context.enableValidation, validation.sink()));
        if (hasError(created, Error::Unsupported)) {
            return RHITestResult::skip("Ray-query Vulkan device is unavailable");
        }
        if (!created) {
            return RHITestResult::fail("Failed to create ray-query device for HWRT Radiance Cache test");
        }
        std::unique_ptr<Device> device = std::move(*created);
        const auto caps = device->capabilities();
        if (!caps.rayQuery || !caps.rayTracingAccelerationStructure || !caps.clusterAccelerationStructure) {
            return RHITestResult::skip("HWRT Lumen Radiance Cache requires rayQuery, rayTracingAccelerationStructure, and clusterAccelerationStructure");
        }
        Queue* graphicsQueue = device->getQueue(QueueType::Graphics);
        if (!graphicsQueue) {
            return RHITestResult::fail("Missing graphics queue on ray-query device");
        }

        const auto root = std::filesystem::path(PROJECT_SOURCE_DIR);
        scene::SceneDocument document;
        if (!document.load(root / "Asset/Lumen/CornellBox.metallic_scene.json")) {
            return RHITestResult::fail("Failed to load CornellBox scene: " + document.lastLoadResult().error);
        }
        const auto& gi = document.realtimeGI();
        if (!gi || gi->meshCardPaths.empty()) {
            return RHITestResult::fail("CornellBox scene is missing realtimeGI meshCardPaths");
        }
        RenderGraphProperties cardPaths = RenderGraphProperties::array();
        for (const auto& p : gi->meshCardPaths) {
            cardPaths.push_back(p.generic_string());
        }

        RenderGraph graph;
        const bool baseOk =
            graph.addNode("VisibilityBufferPass", "VBuffer",
                {{"visualization", "none"}, {"enableClusterRtx", true}}) &&
            graph.addNode("VisibilityBufferDeferredPass", "Deferred",
                {{"materialBinning", false}, {"outputLinear", true}, {"exportLumenReceivers", true}}) &&
            graph.addNode("LumenSurfaceCachePass", "SurfaceCache", {
                {"meshCardPaths", cardPaths},
                {"atlasSize", 256}, {"tileResolution", 32},
                {"shadowedLighting", true},
                {"hardwareSunShadows", true},
                {"hardwarePunctualShadows", true},
                {"hardwareRectShadows", true},
                {"exportDirectIrradiance", true},
                {"objectCardRanges", true},
            }) &&
            graph.addEdge("VBuffer.visibility", "Deferred.visibility") &&
            graph.addEdge("VBuffer.depth", "Deferred.depth") &&
            graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") &&
            graph.addEdge("VBuffer.domain", "Deferred.domain") &&
            graph.addEdge("VBuffer.accelerationStructure", "SurfaceCache.accelerationStructure");
        if (!baseOk) {
            return RHITestResult::fail("Failed to wire zero-GDF CornellBox base graph");
        }

        const auto wireHwrtCache = [&](const std::string& passName, const RenderGraphProperties& props, bool sparse) {
            const auto dst = [&](std::string_view field) { return makeRenderGraphFieldName(passName, field); };
            bool ok = graph.addNode("LumenRadianceCachePass", passName, props) &&
                graph.addEdge("Deferred.lumenPosition", dst("position")) &&
                graph.addEdge("Deferred.lumenNormal", dst("normal")) &&
                graph.addEdge("VBuffer.accelerationStructure", dst("accelerationStructure")) &&
                graph.addEdge("SurfaceCache.cards", dst("cards")) &&
                graph.addEdge("SurfaceCache.scene", dst("cardScene")) &&
                graph.addEdge("SurfaceCache.depth", dst("cardDepth")) &&
                graph.addEdge("SurfaceCache.lighting", dst("cardLighting"));
            if (ok && sparse) {
                ok = graph.addEdge("SurfaceCache.lighting", dst("cardDirectRadiance")) &&
                    graph.addEdge("SurfaceCache.albedo", dst("cardAlbedo"));
            }
            return ok && graph.markOutput(dst("cacheRadiance"));
        };

        const RenderGraphProperties baseCacheProps{
            {"hardwareRayTracing", true},
            {"gridResolution", kGridRes}, {"clipmapCount", kClipmaps}, {"probeResolution", kProbeRes},
            {"requestedAtlasProbes", kRequestedAtlas}, {"traceBudget", kAtlasSlots},
            {"tempAtlasDownsampleFactor", 1u},
            {"worldExtent", 2.0f}, {"maxTraceDistance", 8.0f}, {"maxFramesAccumulated", 4.0f},
        };
        auto instantProps = baseCacheProps;
        instantProps["maxFramesAccumulated"] = 1.0f;
        auto sparseProps = instantProps;
        sparseProps["sparseContinuation"] = true;
        sparseProps["continuationProbability"] = 0.5f;

        if (!wireHwrtCache("CacheHWRT", baseCacheProps, false) ||
            !wireHwrtCache("CacheHWRTInstant", instantProps, false) ||
            !wireHwrtCache("CacheHWRTSparse", sparseProps, true)) {
            return RHITestResult::fail("Failed to wire HWRT LumenRadianceCachePass nodes");
        }
        if (graph.findNode("GlobalDistanceFieldPages") != nullptr) {
            return RHITestResult::fail("Zero-GDF HWRT WRC graph must not contain GlobalDistanceFieldPages");
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment env{};
        env.source = environment::EnvironmentSource::HDRI;
        env.astronomy.mode = environment::AstronomyMode::Manual;
        env.moon.enabled = false;
        env.sun.enabled = true;
        env.sun.illuminance = 8.0f;
        env.sun.direction = {0.0f, -0.35f, -0.94f};
        if (!world.setWorldEnvironment(env) || !world.setLighting(document.lighting())) {
            return RHITestResult::fail("Failed to configure CornellBox sun/lighting");
        }

        // Place camera at the front opening so clipmap 0 (cellSize=0.125m, probeTMin=0.2165m) covers
        // both the Tall Block and Short Block, placing resident probes strictly inside single-sided blocks
        // adjacent to exterior lit probes.
        ViewCamera camera;
        camera.eye = {0.0f, 1.0f, 1.45f};
        camera.center = {0.0f, 0.90f, -0.30f};
        camera.up = {0.0f, 1.0f, 0.0f};
        camera.fovDegrees = 65.0f;
        camera.nearPlane = 0.05f;
        camera.farPlane = 12.0f;

        RenderView view;
        if (!view.setCamera(camera) || !view.setRenderResolution(kWidth, kHeight)) {
            return RHITestResult::fail("Failed to configure HWRT WRC test camera");
        }
        view.setTemporalJitter(false);

        WrcDebugInspector inspector;
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "CacheHWRT"}, {"resources", debug::DebugValue::array({
                wrcBufferCapture("CacheHWRT.updateStatistics", kLumenRadianceCacheStatsWordCount),
                wrcBufferCapture("CacheHWRT.cacheIndirection", kGridCells),
                wrcBufferCapture("CacheHWRT.rawAtlas", 2u * kAtlasSlots * kDirections),
                wrcTextureCapture("CacheHWRT.cacheRadiance", kBorderedW, kBorderedH),
            })}},
            {{"pass", "CacheHWRTInstant"}, {"resources", debug::DebugValue::array({
                wrcBufferCapture("CacheHWRTInstant.updateStatistics", kLumenRadianceCacheStatsWordCount),
                wrcBufferCapture("CacheHWRTInstant.cacheIndirection", kGridCells),
                wrcTextureCapture("CacheHWRTInstant.cacheRadiance", kBorderedW, kBorderedH),
            })}},
            {{"pass", "CacheHWRTSparse"}, {"resources", debug::DebugValue::array({
                wrcBufferCapture("CacheHWRTSparse.updateState", 34u),
                wrcBufferCapture("CacheHWRTSparse.cacheIndirection", kGridCells),
                wrcTextureCapture("CacheHWRTSparse.cacheRadiance", kBorderedW, kBorderedH),
            })}},
        })}}}};

        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        std::string log;
        if (!executor.compile(*device, graph, kWidth, kHeight, log)) {
            return RHITestResult::fail("Zero-GDF HWRT WRC compile failed: " + log);
        }

        struct FrameReadback {
            LumenRadianceCacheUpdateStats emaStats{}, instantStats{};
            AtlasLuminanceSummary emaLum{}, instantLum{}, sparseLum{};
            std::vector<uint32_t> emaIndirection, instantIndirection;
            std::vector<double> emaSlotLuma, instantSlotLuma;
            uint32_t sparseTraceCount = 0, sparseCoveredCount = 0;
            uint64_t frontfaceHits = 0, backfaceHits = 0, skyMisses = 0;
            uint64_t backfaceZeroFiltered = 0, boundaryPairs = 0;
            double frontfaceFilteredMean = 0.0, backfaceFilteredMean = 0.0;
        };

        const auto extractIndirectionAndSlotLuma = [&](const std::vector<uint8_t>& indirectionBytes,
            const std::vector<uint8_t>& atlasBytes, std::vector<uint32_t>& indirectionOut,
            std::vector<double>& slotLumaOut) {
            indirectionOut.resize(kGridCells);
            std::memcpy(indirectionOut.data(), indirectionBytes.data(), kGridCells * sizeof(uint32_t));
            slotLumaOut.assign(kAtlasSlots, 0.0);
            std::vector<uint8_t> seenSlot(kAtlasSlots, 0u);
            for (uint32_t cell = 0u; cell < kGridCells; ++cell) {
                const uint32_t slot = indirectionOut[cell];
                if (slot >= kAtlasSlots || seenSlot[slot] != 0u) { continue; }
                seenSlot[slot] = 1u;
                const uint32_t px = slot % kAtlasX;
                const uint32_t py = slot / kAtlasX;
                double sum = 0.0;
                for (uint32_t ty = 0u; ty < kProbeRes; ++ty) {
                    for (uint32_t tx = 0u; tx < kProbeRes; ++tx) {
                        const uint32_t ax = px * (kProbeRes + 2u) + 1u + tx;
                        const uint32_t ay = py * (kProbeRes + 2u) + 1u + ty;
                        const size_t base = size_t(ay * kBorderedW + ax) * 4u;
                        const float r = decodeHalfFloat(readPackedValue<uint16_t>(atlasBytes, base + 0u));
                        const float g = decodeHalfFloat(readPackedValue<uint16_t>(atlasBytes, base + 1u));
                        const float b = decodeHalfFloat(readPackedValue<uint16_t>(atlasBytes, base + 2u));
                        sum += 0.2126 * double(r) + 0.7152 * double(g) + 0.0722 * double(b);
                    }
                }
                slotLumaOut[slot] = sum / double(kDirections);
            }
        };

        const auto runAndCapture = [&](std::string_view label, FrameReadback& out) -> std::string {
            if (!executor.execute({.graphicsQueue = graphicsQueue, .recordingWorkerLimit = 1}) ||
                !executor.waitForSubmittedWork()) {
                return std::string(label) + ": execute failed";
            }
            inspector.runtime.poll();
            if (inspector.response.value("status", "") != "ok") {
                return std::string(label) + ": debug capture failed: " + inspector.response.dump();
            }
            auto& core = inspector.runtime.core();
            const auto& jobs = inspector.response.at("result").at("jobs");
            const auto ema = core.completedCapture(jobs.at(0).at("job").get<std::string>());
            const auto inst = core.completedCapture(jobs.at(1).at("job").get<std::string>());
            const auto sparse = core.completedCapture(jobs.at(2).at("job").get<std::string>());
            if (!ema || !inst || !sparse || ema->artifacts.size() != 4u || inst->artifacts.size() != 3u ||
                sparse->artifacts.size() != 3u) {
                return std::string(label) + ": missing batch capture artifacts";
            }
            if (ema->artifacts[0].bytes.size() != sizeof(LumenRadianceCacheUpdateStats) ||
                inst->artifacts[0].bytes.size() != sizeof(LumenRadianceCacheUpdateStats)) {
                return std::string(label) + ": unexpected updateStatistics byte size";
            }
            out.emaStats = readPackedValue<LumenRadianceCacheUpdateStats>(ema->artifacts[0].bytes, 0);
            out.instantStats = readPackedValue<LumenRadianceCacheUpdateStats>(inst->artifacts[0].bytes, 0);
            out.emaLum = summarizeResidentRadianceAtlas(ema->artifacts[1].bytes, ema->artifacts[3].bytes,
                kGridCells, kAtlasX, kAtlasY, kProbeRes);
            out.instantLum = summarizeResidentRadianceAtlas(inst->artifacts[1].bytes, inst->artifacts[2].bytes,
                kGridCells, kAtlasX, kAtlasY, kProbeRes);
            out.sparseLum = summarizeResidentRadianceAtlas(sparse->artifacts[1].bytes, sparse->artifacts[2].bytes,
                kGridCells, kAtlasX, kAtlasY, kProbeRes);
            if (out.emaLum.texelCount == 0 || out.emaLum.nonFiniteCount != 0 || out.emaLum.negativeCount != 0 ||
                out.instantLum.texelCount == 0 || out.instantLum.nonFiniteCount != 0 || out.instantLum.negativeCount != 0 ||
                out.sparseLum.texelCount == 0 || out.sparseLum.nonFiniteCount != 0 || out.sparseLum.negativeCount != 0) {
                return std::string(label) + ": invalid cacheRadiance atlas values";
            }
            const auto sparseState = readPackedValue<std::array<uint32_t, 34>>(sparse->artifacts[0].bytes, 0);
            out.sparseTraceCount = sparseState[32];
            out.sparseCoveredCount = sparseState[33];
            extractIndirectionAndSlotLuma(ema->artifacts[1].bytes, ema->artifacts[3].bytes,
                out.emaIndirection, out.emaSlotLuma);
            extractIndirectionAndSlotLuma(inst->artifacts[1].bytes, inst->artifacts[2].bytes,
                out.instantIndirection, out.instantSlotLuma);

            std::vector<uint8_t> seen(kAtlasSlots, 0u);
            std::vector<uint32_t> probeBackfaceCount(kAtlasSlots, 0u);
            std::vector<uint32_t> probeFrontfaceCount(kAtlasSlots, 0u);
            std::vector<double> probeFrontfaceLuma(kAtlasSlots, 0.0);
            double frontfaceFilteredSum = 0.0, backfaceFilteredSum = 0.0;
            for (uint32_t cell = 0u; cell < kGridCells; ++cell) {
                const uint32_t slot = readPackedValue<uint32_t>(ema->artifacts[1].bytes, cell);
                if (slot >= kAtlasSlots || seen[slot] != 0u) { continue; }
                seen[slot] = 1u;
                const uint32_t px = slot % kAtlasX;
                const uint32_t py = slot / kAtlasX;
                for (uint32_t d = 0u; d < kDirections; ++d) {
                    const uint32_t tx = d % kProbeRes;
                    const uint32_t ty = d / kProbeRes;
                    const size_t wordBase = size_t(slot * kDirections + d) * 2u;
                    const uint32_t w0 = readPackedValue<uint32_t>(ema->artifacts[2].bytes, wordBase);
                    const uint32_t w1 = readPackedValue<uint32_t>(ema->artifacts[2].bytes, wordBase + 1u);
                    const float r = decodeHalfFloat(uint16_t(w0 & 0xffffu));
                    const float g = decodeHalfFloat(uint16_t(w0 >> 16u));
                    const float b = decodeHalfFloat(uint16_t(w1 & 0xffffu));
                    if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || r < 0.0f || g < 0.0f || b < 0.0f) {
                        return std::string(label) + ": non-finite or negative rawAtlas radiance";
                    }
                    const uint32_t ax = px * (kProbeRes + 2u) + 1u + tx;
                    const uint32_t ay = py * (kProbeRes + 2u) + 1u + ty;
                    const size_t texBase = size_t(ay * kBorderedW + ax) * 4u;
                    const float fr = decodeHalfFloat(readPackedValue<uint16_t>(ema->artifacts[3].bytes, texBase + 0u));
                    const float fg = decodeHalfFloat(readPackedValue<uint16_t>(ema->artifacts[3].bytes, texBase + 1u));
                    const float fb = decodeHalfFloat(readPackedValue<uint16_t>(ema->artifacts[3].bytes, texBase + 2u));
                    const double fluma = 0.2126 * double(fr) + 0.7152 * double(fg) + 0.0722 * double(fb);

                    const uint16_t depthCode = uint16_t(w1 >> 16u);
                    if (depthCode == 0xffffu) {
                        ++out.skyMisses;
                    } else {
                        const float dist = decodeHalfFloat(uint16_t(depthCode & 0x7ffeu));
                        if (!std::isfinite(dist) || dist <= 0.0f) {
                            return std::string(label) + ": RC-7 R16_UINT hit decoded invalid distance";
                        }
                        const bool frontface = (depthCode & 0x8000u) != 0u;
                        const bool twoSided = (depthCode & 0x1u) != 0u;
                        if (!frontface && !twoSided) {
                            if (r != 0.0f || g != 0.0f || b != 0.0f) {
                                return std::string(label) + ": HWRT single-sided backface hit emitted non-zero raw radiance";
                            }
                            ++out.backfaceHits;
                            ++probeBackfaceCount[slot];
                            backfaceFilteredSum += fluma;
                            if (fluma <= 1e-4) {
                                ++out.backfaceZeroFiltered;
                            }
                        } else {
                            ++out.frontfaceHits;
                            ++probeFrontfaceCount[slot];
                            frontfaceFilteredSum += fluma;
                            probeFrontfaceLuma[slot] += fluma;
                        }
                    }
                }
            }
            if (out.frontfaceHits > 0u) {
                out.frontfaceFilteredMean = frontfaceFilteredSum / double(out.frontfaceHits);
            }
            if (out.backfaceHits > 0u) {
                out.backfaceFilteredMean = backfaceFilteredSum / double(out.backfaceHits);
            }

            // Count adjacent resident 6-neighbor pairs straddling a single-sided wall boundary
            // (one interior probe recording backface hits next to a lit exterior probe).
            const auto indirectionAddr = [](uint32_t x, uint32_t y, uint32_t z, uint32_t clip) -> uint32_t {
                return x + clip * kGridRes + (y + z * kGridRes) * kGridRes * kClipmaps;
            };
            constexpr std::array<std::array<int, 3>, 6> kOffsets{{
                {-1, 0, 0}, {1, 0, 0}, {0, -1, 0}, {0, 1, 0}, {0, 0, -1}, {0, 0, 1},
            }};
            for (uint32_t clip = 0u; clip < kClipmaps; ++clip) {
                for (uint32_t cz = 0u; cz < kGridRes; ++cz) {
                    for (uint32_t cy = 0u; cy < kGridRes; ++cy) {
                        for (uint32_t cx = 0u; cx < kGridRes; ++cx) {
                            const uint32_t slot = readPackedValue<uint32_t>(
                                ema->artifacts[1].bytes, indirectionAddr(cx, cy, cz, clip));
                            if (slot >= kAtlasSlots || probeBackfaceCount[slot] == 0u) { continue; }
                            for (const auto& off : kOffsets) {
                                const int nx = int(cx) + off[0];
                                const int ny = int(cy) + off[1];
                                const int nz = int(cz) + off[2];
                                if (nx < 0 || nx >= int(kGridRes) || ny < 0 || ny >= int(kGridRes) ||
                                    nz < 0 || nz >= int(kGridRes)) {
                                    continue;
                                }
                                const uint32_t nSlot = readPackedValue<uint32_t>(
                                    ema->artifacts[1].bytes, indirectionAddr(uint32_t(nx), uint32_t(ny), uint32_t(nz), clip));
                                if (nSlot < kAtlasSlots && probeFrontfaceCount[nSlot] > 0u &&
                                    (probeFrontfaceLuma[nSlot] / double(probeFrontfaceCount[nSlot])) > 0.02) {
                                    ++out.boundaryPairs;
                                }
                            }
                        }
                    }
                }
            }
            return {};
        };

        FrameReadback f0{};
        if (auto err = runAndCapture("Frame 0", f0); !err.empty()) {
            return RHITestResult::fail(err);
        }
        if (f0.emaStats.allocatedProbes == 0u || f0.emaStats.allocatedProbes > kAtlasSlots ||
            f0.emaStats.maxNumProbes != kAtlasSlots || f0.emaStats.tracedProbes != f0.emaStats.allocatedProbes ||
            f0.emaStats.traceBudget != kAtlasSlots || f0.emaStats.historyValid() ||
            !f0.emaStats.globalLightingChanged() || f0.emaStats.atlasSaturated()) {
            return RHITestResult::fail("Frame 0 VZ-3 HWRT updateStatistics mismatch (alloc=" +
                std::to_string(f0.emaStats.allocatedProbes) + " traced=" + std::to_string(f0.emaStats.tracedProbes) +
                " max=" + std::to_string(f0.emaStats.maxNumProbes) + " flags=" + std::to_string(f0.emaStats.flags) + ")");
        }
        if (f0.frontfaceHits == 0u || f0.backfaceHits == 0u || f0.skyMisses == 0u) {
            return RHITestResult::fail("Frame 0 RC-7/RC-11 expected frontface hits, real backface hits, and 0xFFFF sky misses (front=" +
                std::to_string(f0.frontfaceHits) + " back=" + std::to_string(f0.backfaceHits) +
                " sky=" + std::to_string(f0.skyMisses) + ")");
        }
        if (f0.boundaryPairs == 0u || !(f0.frontfaceFilteredMean > 0.01) ||
            f0.backfaceZeroFiltered == 0u || !(f0.backfaceFilteredMean < f0.frontfaceFilteredMean * 0.25)) {
            return RHITestResult::fail("Frame 0 RC-7 HWRT thin-wall backface filter rejection failed (boundaryPairs=" +
                std::to_string(f0.boundaryPairs) + " backZero=" + std::to_string(f0.backfaceZeroFiltered) +
                "/" + std::to_string(f0.backfaceHits) + " backMean=" + std::to_string(f0.backfaceFilteredMean) +
                " frontMean=" + std::to_string(f0.frontfaceFilteredMean) + ")");
        }
        if (std::abs(f0.emaLum.meanLuminance - f0.instantLum.meanLuminance) >
            0.01 * std::max(f0.instantLum.meanLuminance, 1.0)) {
            return RHITestResult::fail("Frame 0 RC-6 HWRT cold-start bFirstTrace did not match instant snap");
        }
        if (f0.sparseTraceCount == 0u || f0.sparseCoveredCount == 0u || !(f0.sparseLum.meanLuminance > 0.01)) {
            return RHITestResult::fail("Frame 0 HWRT sparseContinuation failed (traced=" +
                std::to_string(f0.sparseTraceCount) + " covered=" + std::to_string(f0.sparseCoveredCount) +
                " luma=" + std::to_string(f0.sparseLum.meanLuminance) + ")");
        }

        // Frame 1: 3.5x sun jump (within 4x threshold -> historyValid == true, RC-6 EMA blends at alpha=0.25).
        env.sun.illuminance = 28.0f;
        if (!world.setWorldEnvironment(env)) {
            return RHITestResult::fail("Failed to update sun illuminance for Frame 1");
        }
        FrameReadback f1{};
        if (auto err = runAndCapture("Frame 1", f1); !err.empty()) {
            return RHITestResult::fail(err);
        }
        if (!f1.emaStats.historyValid() || f1.emaStats.globalLightingChanged() ||
            f1.emaStats.allocatedProbes < f0.emaStats.allocatedProbes ||
            f1.emaStats.tracedProbes != f1.emaStats.allocatedProbes) {
            return RHITestResult::fail("Frame 1 VZ-3 HWRT expected steady-state historyValid with full retrace (alloc0=" +
                std::to_string(f0.emaStats.allocatedProbes) + " alloc1=" + std::to_string(f1.emaStats.allocatedProbes) +
                " traced1=" + std::to_string(f1.emaStats.tracedProbes) + " flags1=" + std::to_string(f1.emaStats.flags) + ")");
        }
        // Measure RC-6 EMA damping on persistent cells (resident in both Frame 0 and Frame 1,
        // where bFirstTrace == false and newDataAlpha = 1/4 = 0.25 applies without dilution from
        // newly allocated jittered Frame-1 probes), plus confirm atlas-wide damping.
        uint64_t persistentCells = 0u;
        double persEma0 = 0.0, persEma1 = 0.0, persInst0 = 0.0, persInst1 = 0.0;
        for (uint32_t cell = 0u; cell < kGridCells; ++cell) {
            const uint32_t emaSlot0 = f0.emaIndirection[cell];
            const uint32_t emaSlot1 = f1.emaIndirection[cell];
            const uint32_t instSlot0 = f0.instantIndirection[cell];
            const uint32_t instSlot1 = f1.instantIndirection[cell];
            if (emaSlot0 < kAtlasSlots && emaSlot1 < kAtlasSlots) {
                if (emaSlot1 != emaSlot0) {
                    return RHITestResult::fail("Frame 1 HWRT steady-state historyValid reassigned a persistent probe slot");
                }
                if (instSlot0 < kAtlasSlots && instSlot1 < kAtlasSlots) {
                    persEma0 += f0.emaSlotLuma[emaSlot0];
                    persEma1 += f1.emaSlotLuma[emaSlot1];
                    persInst0 += f0.instantSlotLuma[instSlot0];
                    persInst1 += f1.instantSlotLuma[instSlot1];
                    ++persistentCells;
                }
            }
        }
        if (persistentCells == 0u) {
            return RHITestResult::fail("Frame 1 HWRT found zero persistent probes across Frame 0 -> Frame 1");
        }
        persEma0 /= double(persistentCells);
        persEma1 /= double(persistentCells);
        persInst0 /= double(persistentCells);
        persInst1 /= double(persistentCells);
        const double instDelta = persInst1 - persInst0;
        const double emaDelta = persEma1 - persEma0;
        if (!(persInst1 > persInst0 * 1.15 &&
            emaDelta > 0.10 * instDelta && emaDelta < 0.45 * instDelta &&
            f1.emaLum.meanLuminance < f1.instantLum.meanLuminance)) {
            return RHITestResult::fail("Frame 1 RC-6 HWRT EMA did not damp sun jump on persistent probes (persistent=" +
                std::to_string(persistentCells) + " persInst0=" + std::to_string(persInst0) +
                " persInst1=" + std::to_string(persInst1) + " persEma0=" + std::to_string(persEma0) +
                " persEma1=" + std::to_string(persEma1) + " ratio=" + std::to_string(emaDelta / std::max(instDelta, 1e-6)) +
                " atlasEma1=" + std::to_string(f1.emaLum.meanLuminance) +
                " atlasInst1=" + std::to_string(f1.instantLum.meanLuminance) + ")");
        }

        if (auto idle = device->waitIdle(); !idle) {
            return RHITestResult::fail("HWRT WRC waitIdle failed");
        }
        if (validation.failed()) {
            return RHITestResult::fail("HWRT WRC Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass("Verified zero-GDF HWRT WRC (alloc=" +
            std::to_string(f0.emaStats.allocatedProbes) + ", persistent=" + std::to_string(persistentCells) +
            ", front=" + std::to_string(f0.frontfaceHits) +
            ", back=" + std::to_string(f0.backfaceHits) + " [zeroFiltered=" + std::to_string(f0.backfaceZeroFiltered) +
            ", pairs=" + std::to_string(f0.boundaryPairs) + ", backMean=" + std::to_string(f0.backfaceFilteredMean) +
            " vs frontMean=" + std::to_string(f0.frontfaceFilteredMean) + "], sky=" + std::to_string(f0.skyMisses) +
            ", sparseCovered=" + std::to_string(f0.sparseCoveredCount) + "/" + std::to_string(f0.sparseTraceCount) +
            ", persEmaRatio=" + std::to_string(emaDelta / std::max(instDelta, 1e-6)) + ")");
    }
};

METALLIC_REGISTER_RHI_TEST(LumenRadianceCacheHWRTTest);

std::array<float, 3> wrcEquiAreaSphericalMapping(float u, float v)
{
    constexpr float kPi = 3.14159265358979323846f;
    const float sx = 2.0f * u - 1.0f;
    const float sy = 2.0f * v - 1.0f;
    const float d = 1.0f - (std::abs(sx) + std::abs(sy));
    const float r = 1.0f - std::abs(d);
    const float phi = r == 0.0f ? 0.0f : (kPi / 4.0f) * ((std::abs(sy) - std::abs(sx)) / r + 1.0f);
    const float f = r * std::sqrt(std::max(0.0f, 2.0f - r * r));
    const auto sgn = [](float x) { return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f); };
    return {f * sgn(sx) * std::abs(std::cos(phi)), f * sgn(sy) * std::abs(std::sin(phi)), sgn(d) * (1.0f - r * r)};
}

bool writeWrcAnalyticBoxCards(const std::filesystem::path& path, const scene::Scene& document, int32_t meshIndex,
    std::string& log)
{
    scene::MeshDistanceFieldGeometry geometry;
    if (!scene::getMeshDistanceFieldGeometry(document, meshIndex, geometry, log)) { return false; }
    std::array<float, 3> minimum = geometry.positions.front();
    std::array<float, 3> maximum = minimum;
    for (const auto& p : geometry.positions) {
        for (size_t a = 0; a < 3; ++a) {
            minimum[a] = std::min(minimum[a], p[a]);
            maximum[a] = std::max(maximum[a], p[a]);
        }
    }
    std::array<float, 3> center{}, halfExtent{};
    for (size_t a = 0; a < 3; ++a) {
        center[a] = 0.5f * (minimum[a] + maximum[a]);
        halfExtent[a] = 0.5f * (maximum[a] - minimum[a]);
    }
    scene::MeshCards field;
    field.sourceFingerprint = geometry.fingerprint;
    field.sourceMeshIndex = meshIndex;
    for (uint32_t dir = 0u; dir < 6u; ++dir) {
        const uint32_t axis = dir / 2u;
        const uint32_t x = axis == 0u ? 1u : 0u;
        const uint32_t y = axis == 2u ? 1u : 2u;
        const float sign = (dir % 2u) == 0u ? -1.0f : 1.0f;
        scene::MeshCardBuildRecord card{};
        card.origin = center;
        card.origin[axis] += sign * 0.9f * halfExtent[axis];
        card.axisX[x] = 1.0f;
        card.axisY[y] = 1.0f;
        card.axisZ[axis] = sign;
        card.extent = {halfExtent[x], halfExtent[y], 0.2f * halfExtent[axis]};
        card.axisAlignedDirectionIndex = dir;
        field.cards.push_back(card);
    }
    return scene::saveMeshCards(path, field, log);
}

bool writeWrcAlphaMaskFixture(const std::filesystem::path& dir, std::filesystem::path& gltfOut, std::string& log)
{
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    if (ec) { log = "Failed to create alpha-mask fixture dir: " + ec.message(); return false; }

    // 32x4 split-cutout PNG: left half (u < 0.5) alpha=0 transparent hole, right half (u >= 0.5) alpha=255 opaque black.
    // Width=32 keeps bilinear transition strictly narrow (~0.03 in UV) around u=0.5 and repeat seam u=0/1.
    constexpr uint32_t kTexW = 32u, kTexH = 4u;
    std::vector<uint8_t> rgba(size_t(kTexW) * kTexH * 4u, 0u);
    for (uint32_t y = 0u; y < kTexH; ++y) {
        for (uint32_t x = kTexW / 2u; x < kTexW; ++x) {
            const size_t idx = (size_t(y) * kTexW + x) * 4u;
            rgba[idx + 3u] = 255u;
        }
    }
    if (!saveRgba8Png(dir / "split_cutout.png", rgba.data(), kTexW, kTexH, log)) { return false; }

    std::vector<uint8_t> bin;
    const auto appendBytes = [&](const void* data, size_t bytes) -> uint32_t {
        const uint32_t offset = uint32_t(bin.size());
        const auto* src = static_cast<const uint8_t*>(data);
        bin.insert(bin.end(), src, src + bytes);
        while (bin.size() % 4u != 0u) { bin.push_back(0u); }
        return offset;
    };

    struct MeshChunk {
        uint32_t posOff, posBytes, normOff, normBytes, uvOff, uvBytes, idxOff, idxBytes;
        uint32_t vertexCount, indexCount;
        std::array<float, 3> posMin, posMax;
    };

    const auto appendBox = [&](std::array<float, 3> lo, std::array<float, 3> hi) -> MeshChunk {
        const float x0 = lo[0], y0 = lo[1], z0 = lo[2];
        const float x1 = hi[0], y1 = hi[1], z1 = hi[2];
        const std::array<std::array<float, 3>, 24> pos{{
            // +Z
            {x0, y0, z1}, {x1, y0, z1}, {x1, y1, z1}, {x0, y1, z1},
            // -Z
            {x1, y0, z0}, {x0, y0, z0}, {x0, y1, z0}, {x1, y1, z0},
            // +Y
            {x0, y1, z1}, {x1, y1, z1}, {x1, y1, z0}, {x0, y1, z0},
            // -Y
            {x0, y0, z0}, {x1, y0, z0}, {x1, y0, z1}, {x0, y0, z1},
            // +X
            {x1, y0, z1}, {x1, y0, z0}, {x1, y1, z0}, {x1, y1, z1},
            // -X
            {x0, y0, z0}, {x0, y0, z1}, {x0, y1, z1}, {x0, y1, z0},
        }};
        const std::array<std::array<float, 3>, 24> norm{{
            {0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1},
            {0, 0, -1}, {0, 0, -1}, {0, 0, -1}, {0, 0, -1},
            {0, 1, 0}, {0, 1, 0}, {0, 1, 0}, {0, 1, 0},
            {0, -1, 0}, {0, -1, 0}, {0, -1, 0}, {0, -1, 0},
            {1, 0, 0}, {1, 0, 0}, {1, 0, 0}, {1, 0, 0},
            {-1, 0, 0}, {-1, 0, 0}, {-1, 0, 0}, {-1, 0, 0},
        }};
        std::array<std::array<float, 2>, 24> uv{};
        std::array<uint16_t, 36> idx{};
        for (uint16_t f = 0u; f < 6u; ++f) {
            uv[f * 4u + 0u] = {0.0f, 0.0f};
            uv[f * 4u + 1u] = {1.0f, 0.0f};
            uv[f * 4u + 2u] = {1.0f, 1.0f};
            uv[f * 4u + 3u] = {0.0f, 1.0f};
            const uint16_t v = uint16_t(f * 4u);
            idx[f * 6u + 0u] = v + 0u; idx[f * 6u + 1u] = v + 1u; idx[f * 6u + 2u] = v + 2u;
            idx[f * 6u + 3u] = v + 0u; idx[f * 6u + 4u] = v + 2u; idx[f * 6u + 5u] = v + 3u;
        }
        MeshChunk c{};
        c.posBytes = uint32_t(sizeof(pos)); c.posOff = appendBytes(pos.data(), c.posBytes);
        c.normBytes = uint32_t(sizeof(norm)); c.normOff = appendBytes(norm.data(), c.normBytes);
        c.uvBytes = uint32_t(sizeof(uv)); c.uvOff = appendBytes(uv.data(), c.uvBytes);
        c.idxBytes = uint32_t(sizeof(idx)); c.idxOff = appendBytes(idx.data(), c.idxBytes);
        c.vertexCount = 24u; c.indexCount = 36u;
        c.posMin = lo; c.posMax = hi;
        return c;
    };

    const auto appendQuadZ = [&](float x0, float x1, float y0, float y1, float z) -> MeshChunk {
        const std::array<std::array<float, 3>, 4> pos{{
            {x0, y0, z}, {x1, y0, z}, {x1, y1, z}, {x0, y1, z},
        }};
        const std::array<std::array<float, 3>, 4> norm{{
            {0, 0, 1}, {0, 0, 1}, {0, 0, 1}, {0, 0, 1},
        }};
        const std::array<std::array<float, 2>, 4> uv{{
            {0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f},
        }};
        const std::array<uint16_t, 6> idx{0u, 1u, 2u, 0u, 2u, 3u};
        MeshChunk c{};
        c.posBytes = uint32_t(sizeof(pos)); c.posOff = appendBytes(pos.data(), c.posBytes);
        c.normBytes = uint32_t(sizeof(norm)); c.normOff = appendBytes(norm.data(), c.normBytes);
        c.uvBytes = uint32_t(sizeof(uv)); c.uvOff = appendBytes(uv.data(), c.uvBytes);
        c.idxBytes = uint32_t(sizeof(idx)); c.idxOff = appendBytes(idx.data(), c.idxBytes);
        c.vertexCount = 4u; c.indexCount = 6u;
        c.posMin = {x0, y0, z}; c.posMax = {x1, y1, z};
        return c;
    };

    // Mesh 0: Receiver floor (fills 100% of camera view so all probes lie at z >= 0.0m, > 0.80m in front of blocker).
    // Mesh 1: Bright emissive back wall at z = -2.00m (sole light source in scene).
    // Mesh 2: Alpha-masked split-cutout blocker quad at z = -0.80m (u < 0.5 -> x < 0 transparent, u >= 0.5 -> x >= 0 opaque).
    const std::array<MeshChunk, 3> chunks{
        appendBox({-2.2f, -0.15f, 0.15f}, {2.2f, 0.05f, 2.0f}),
        appendBox({-3.4f, -0.2f, -2.20f}, {3.4f, 3.2f, -2.00f}),
        appendQuadZ(-5.0f, 5.0f, -1.0f, 4.2f, -0.80f),
    };

    {
        std::ofstream binFile(dir / "scene.bin", std::ios::binary);
        binFile.write(reinterpret_cast<const char*>(bin.data()), std::streamsize(bin.size()));
        if (!binFile) { log = "Failed to write alpha-mask fixture scene.bin"; return false; }
    }

    render::RenderGraphProperties bufferViews = render::RenderGraphProperties::array();
    render::RenderGraphProperties accessors = render::RenderGraphProperties::array();
    render::RenderGraphProperties meshes = render::RenderGraphProperties::array();
    const std::array<const char*, 3> meshNames{"ReceiverFloor", "EmissiveBackWall", "AlphaMaskBlocker"};
    for (size_t i = 0; i < chunks.size(); ++i) {
        const auto& c = chunks[i];
        const uint32_t baseBv = uint32_t(bufferViews.size());
        const uint32_t baseAcc = uint32_t(accessors.size());
        bufferViews.push_back({{"buffer", 0}, {"byteOffset", c.posOff}, {"byteLength", c.posBytes}, {"target", 34962}});
        bufferViews.push_back({{"buffer", 0}, {"byteOffset", c.normOff}, {"byteLength", c.normBytes}, {"target", 34962}});
        bufferViews.push_back({{"buffer", 0}, {"byteOffset", c.uvOff}, {"byteLength", c.uvBytes}, {"target", 34962}});
        bufferViews.push_back({{"buffer", 0}, {"byteOffset", c.idxOff}, {"byteLength", c.idxBytes}, {"target", 34963}});
        accessors.push_back({{"bufferView", baseBv + 0u}, {"componentType", 5126}, {"count", c.vertexCount}, {"type", "VEC3"},
            {"min", {c.posMin[0], c.posMin[1], c.posMin[2]}}, {"max", {c.posMax[0], c.posMax[1], c.posMax[2]}}});
        accessors.push_back({{"bufferView", baseBv + 1u}, {"componentType", 5126}, {"count", c.vertexCount}, {"type", "VEC3"}});
        accessors.push_back({{"bufferView", baseBv + 2u}, {"componentType", 5126}, {"count", c.vertexCount}, {"type", "VEC2"}});
        accessors.push_back({{"bufferView", baseBv + 3u}, {"componentType", 5123}, {"count", c.indexCount}, {"type", "SCALAR"}});
        meshes.push_back({
            {"name", meshNames[i]},
            {"primitives", render::RenderGraphProperties::array({{
                {"attributes", {{"POSITION", baseAcc + 0u}, {"NORMAL", baseAcc + 1u}, {"TEXCOORD_0", baseAcc + 2u}}},
                {"indices", baseAcc + 3u},
                {"material", uint32_t(i)},
            }})},
        });
    }

    const render::RenderGraphProperties gltf{
        {"asset", {{"version", "2.0"}}},
        {"scene", 0},
        {"extensionsUsed", {"KHR_materials_specular", "KHR_materials_emissive_strength"}},
        {"scenes", render::RenderGraphProperties::array({{{"name", "WrcAlphaMask"}, {"nodes", {0, 1, 2}}}})},
        {"nodes", render::RenderGraphProperties::array({
            {{"name", "ReceiverFloor"}, {"mesh", 0}},
            {{"name", "EmissiveBackWall"}, {"mesh", 1}},
            {{"name", "AlphaMaskBlocker"}, {"mesh", 2}},
        })},
        {"images", render::RenderGraphProperties::array({{{"uri", "split_cutout.png"}}})},
        {"textures", render::RenderGraphProperties::array({{{"source", 0}}})},
        {"materials", render::RenderGraphProperties::array({
            {
                {"name", "ReceiverMat"},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.4, 0.4, 0.4, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
                {"extensions", {{"KHR_materials_specular", {{"specularFactor", 0.0}}}}},
            },
            {
                {"name", "EmissiveWallMat"},
                {"pbrMetallicRoughness", {{"baseColorFactor", {0.0, 0.0, 0.0, 1.0}}, {"metallicFactor", 0.0}, {"roughnessFactor", 1.0}}},
                {"emissiveFactor", {1.0, 1.0, 1.0}},
                {"extensions", {
                    {"KHR_materials_specular", {{"specularFactor", 0.0}}},
                    {"KHR_materials_emissive_strength", {{"emissiveStrength", 12.0}}},
                }},
            },
            {
                {"name", "AlphaMaskBlockerMat"},
                {"alphaMode", "MASK"},
                {"alphaCutoff", 0.5},
                {"doubleSided", true},
                {"pbrMetallicRoughness", {
                    {"baseColorFactor", {0.0, 0.0, 0.0, 1.0}},
                    {"baseColorTexture", {{"index", 0}}},
                    {"metallicFactor", 0.0},
                    {"roughnessFactor", 1.0},
                }},
                {"extensions", {{"KHR_materials_specular", {{"specularFactor", 0.0}}}}},
            },
        })},
        {"meshes", meshes},
        {"accessors", accessors},
        {"bufferViews", bufferViews},
        {"buffers", render::RenderGraphProperties::array({{{"uri", "scene.bin"}, {"byteLength", uint32_t(bin.size())}}})},
    };
    gltfOut = dir / "wrc_alpha_mask.gltf";
    std::ofstream gltfFile(gltfOut, std::ios::binary);
    gltfFile << gltf.dump(2);
    gltfFile.flush();
    if (!gltfFile) { log = "Failed to write wrc_alpha_mask.gltf"; return false; }
    return true;
}

// HWRT Lumen Phase 3 (Tier B Alpha-Mask): verifies zero-GDF LumenRadianceCachePass
// (hardwareRayTracing=true, hardwareAlphaTest=true) sees through transparent cutout holes
// (alpha < alphaCutoff) to a bright emissive back wall while still blocking opaque texels
// (alpha >= alphaCutoff), verifies hardwareAlphaTest=false remains blocked, verifies
// hardwareAlphaTest=true with hardwareRayTracing=false is rejected at compile time, and 0 VUIDs.
class LumenRadianceCacheHWRTAlphaMaskTest final : public RHITest {
public:
    LumenRadianceCacheHWRTAlphaMaskTest()
    {
        type = RHITestType::Rendering;
        name = "lumen_radiance_cache_hwrt_alpha_mask";
    }

    RHITestResult run(RHITestContext& context) override
    {
        using namespace render;
        using namespace render::builtin_pass;
        constexpr uint32_t kWidth = 64u, kHeight = 48u;
        constexpr uint32_t kGridRes = 16u, kClipmaps = 1u, kProbeRes = 8u;
        constexpr uint32_t kGridCells = kGridRes * kGridRes * kGridRes * kClipmaps;
        constexpr uint32_t kAtlasAxis = 16u, kAtlasSlots = kAtlasAxis * kAtlasAxis;
        constexpr uint32_t kBorderedEdge = (kProbeRes + 2u) * kAtlasAxis;
        constexpr uint32_t kDirections = kProbeRes * kProbeRes;

        bench::ValidationRecorder validation;
        auto created = createDevice(RenderGraphPreviewRenderer::defaultDeviceDesc(
            context.enableValidation, true, false, context.enableValidation, validation.sink()));
        if (hasError(created, Error::Unsupported)) {
            return RHITestResult::skip("Ray-query Vulkan device is unavailable");
        }
        if (!created) {
            return RHITestResult::fail("Failed to create ray-query device for HWRT WRC alpha-mask test");
        }
        std::unique_ptr<Device> device = std::move(*created);
        const auto caps = device->capabilities();
        if (!caps.rayQuery || !caps.rayTracingAccelerationStructure || !caps.clusterAccelerationStructure) {
            return RHITestResult::skip("HWRT WRC alpha-mask requires rayQuery, rayTracingAccelerationStructure, and clusterAccelerationStructure");
        }
        Queue* graphicsQueue = device->getQueue(QueueType::Graphics);
        if (!graphicsQueue) {
            return RHITestResult::fail("Missing graphics queue on ray-query device");
        }

        // 1. Contract check: hardwareAlphaTest=true without hardwareRayTracing=true must fail compile().
        {
            scene::SceneDocument cornell;
            RenderGraph badGraph;
            std::string badLog;
            if (!loadCornellLumenBase(cornell, badGraph, badLog)) {
                return RHITestResult::fail(badLog);
            }
            const RenderGraphProperties badProps{
                {"hardwareRayTracing", false}, {"hardwareAlphaTest", true},
                {"gridResolution", kGridRes}, {"clipmapCount", kClipmaps}, {"probeResolution", kProbeRes},
                {"atlasProbesPerAxis", kAtlasAxis}, {"traceBudget", kAtlasSlots},
                {"worldExtent", 3.0f}, {"maxTraceDistance", 8.0f},
            };
            if (!wireCornellRadianceCache(badGraph, "BadCache", badProps) ||
                !badGraph.markOutput("BadCache.cacheRadiance")) {
                return RHITestResult::fail("Failed to wire invalid SWRT+hardwareAlphaTest contract graph");
            }
            RenderWorld badWorld;
            badWorld.setScene(&cornell);
            RenderView badView;
            if (!badView.setCamera(makeCornellCamera()) || !badView.setRenderResolution(kWidth, kHeight)) {
                return RHITestResult::fail("Failed to set contract test view");
            }
            RenderGraphExecutor badExec;
            badExec.bindRenderWorld(&badWorld);
            badExec.bindRenderView(&badView);
            if (badExec.compile(*device, badGraph, kWidth, kHeight, badLog)) {
                return RHITestResult::fail("LumenRadianceCachePass accepted hardwareAlphaTest=true with hardwareRayTracing=false");
            }
            if (badLog.find("hardwareAlphaTest") == std::string::npos) {
                return RHITestResult::fail("Expected hardwareAlphaTest contract error, got: " + badLog);
            }
        }

        // 2. Build self-contained 3-mesh alpha-masked split-cutout fixture + analytic Surface Cache cards.
        const auto fixtureDir = std::filesystem::absolute(context.outputDirectory / "wrc-hwrt-alpha-mask");
        std::filesystem::path gltfPath;
        std::string log;
        if (!writeWrcAlphaMaskFixture(fixtureDir, gltfPath, log)) {
            return RHITestResult::fail(log);
        }
        scene::SceneDocument document;
        if (!document.load(gltfPath)) {
            return RHITestResult::fail("Failed to load wrc_alpha_mask.gltf: " + document.lastLoadResult().error);
        }
        const auto floorCards = fixtureDir / "floor.meshcards";
        const auto wallCards = fixtureDir / "wall.meshcards";
        if (!writeWrcAnalyticBoxCards(floorCards, document, 0, log) ||
            !writeWrcAnalyticBoxCards(wallCards, document, 1, log)) {
            return RHITestResult::fail("Failed to bake analytic cards for alpha-mask fixture: " + log);
        }

        RenderGraph graph;
        const bool baseOk =
            graph.addNode("VisibilityBufferPass", "VBuffer",
                {{"visualization", "none"}, {"enableClusterRtx", true}}) &&
            graph.addNode("VisibilityBufferDeferredPass", "Deferred",
                {{"materialBinning", false}, {"outputLinear", true}, {"exportLumenReceivers", true}}) &&
            graph.addNode("LumenSurfaceCachePass", "SurfaceCache", {
                {"meshCardPaths", {floorCards.generic_string(), wallCards.generic_string()}},
                {"atlasSize", 128}, {"tileResolution", 32},
                {"shadowedLighting", true},
                {"hardwareSunShadows", true},
                {"hardwarePunctualShadows", true},
                {"hardwareRectShadows", true},
                {"exportDirectIrradiance", true},
                {"objectCardRanges", true},
            }) &&
            graph.addEdge("VBuffer.visibility", "Deferred.visibility") &&
            graph.addEdge("VBuffer.depth", "Deferred.depth") &&
            graph.addEdge("VBuffer.rasterInfo", "Deferred.rasterInfo") &&
            graph.addEdge("VBuffer.domain", "Deferred.domain") &&
            graph.addEdge("VBuffer.accelerationStructure", "SurfaceCache.accelerationStructure");
        if (!baseOk) {
            return RHITestResult::fail("Failed to wire zero-GDF alpha-mask base graph");
        }

        const auto wireHwrtCache = [&](const std::string& passName, bool alphaTest) {
            const auto dst = [&](std::string_view field) { return makeRenderGraphFieldName(passName, field); };
            const RenderGraphProperties props{
                {"hardwareRayTracing", true}, {"hardwareAlphaTest", alphaTest},
                {"gridResolution", kGridRes}, {"clipmapCount", kClipmaps}, {"probeResolution", kProbeRes},
                {"atlasProbesPerAxis", kAtlasAxis}, {"traceBudget", kAtlasSlots},
                {"tempAtlasDownsampleFactor", 1u},
                {"worldExtent", 3.0f}, {"maxTraceDistance", 8.0f}, {"maxFramesAccumulated", 1.0f},
            };
            return graph.addNode("LumenRadianceCachePass", passName, props) &&
                graph.addEdge("Deferred.lumenPosition", dst("position")) &&
                graph.addEdge("Deferred.lumenNormal", dst("normal")) &&
                graph.addEdge("VBuffer.accelerationStructure", dst("accelerationStructure")) &&
                graph.addEdge("SurfaceCache.cards", dst("cards")) &&
                graph.addEdge("SurfaceCache.scene", dst("cardScene")) &&
                graph.addEdge("SurfaceCache.depth", dst("cardDepth")) &&
                graph.addEdge("SurfaceCache.lighting", dst("cardLighting")) &&
                graph.markOutput(dst("cacheRadiance"));
        };
        if (!wireHwrtCache("CacheNoAlpha", false) || !wireHwrtCache("CacheAlpha", true)) {
            return RHITestResult::fail("Failed to wire CacheNoAlpha / CacheAlpha nodes");
        }
        if (graph.findNode("GlobalDistanceFieldPages") != nullptr) {
            return RHITestResult::fail("Zero-GDF HWRT WRC alpha-mask graph must not contain GlobalDistanceFieldPages");
        }

        RenderWorld world;
        world.setScene(&document);
        world.setEnvironment({.enabled = false, .visible = false});
        environment::WorldEnvironment env{};
        env.source = environment::EnvironmentSource::HDRI;
        env.astronomy.mode = environment::AstronomyMode::Manual;
        env.sun.enabled = false;
        env.moon.enabled = false;
        if (!world.setWorldEnvironment(env) || !world.setLighting(scene::LightingSettings{})) {
            return RHITestResult::fail("Failed to configure dark sun/sky environment for alpha-mask test");
        }

        // Camera pitched downward onto ReceiverFloor so 100% of screen probes lie at z >= 0.0m,
        // strictly >= 0.80m (> probeTMin=0.65m) in front of the alpha-masked blocker at z=-0.80m.
        ViewCamera camera;
        camera.eye = {0.0f, 1.15f, 1.45f};
        camera.center = {0.0f, 0.05f, 0.80f};
        camera.up = {0.0f, 1.0f, 0.0f};
        camera.fovDegrees = 35.0f;
        camera.nearPlane = 0.05f;
        camera.farPlane = 12.0f;

        RenderView view;
        if (!view.setCamera(camera) || !view.setRenderResolution(kWidth, kHeight)) {
            return RHITestResult::fail("Failed to configure HWRT WRC alpha-mask camera");
        }
        view.setTemporalJitter(false);

        WrcDebugInspector inspector;
        inspector.request = {{"method", "capture.batch"}, {"params", {{"batches", debug::DebugValue::array({
            {{"pass", "CacheAlpha"}, {"resources", debug::DebugValue::array({
                wrcBufferCapture("CacheAlpha.cacheClipmaps", 12u),
                wrcBufferCapture("CacheAlpha.cacheIndirection", kGridCells),
                wrcBufferCapture("CacheAlpha.rawAtlas", 2u * kAtlasSlots * kDirections),
                wrcTextureCapture("CacheAlpha.cacheRadiance", kBorderedEdge, kBorderedEdge),
            })}},
            {{"pass", "CacheNoAlpha"}, {"resources", debug::DebugValue::array({
                wrcBufferCapture("CacheNoAlpha.cacheIndirection", kGridCells),
                wrcBufferCapture("CacheNoAlpha.rawAtlas", 2u * kAtlasSlots * kDirections),
                wrcTextureCapture("CacheNoAlpha.cacheRadiance", kBorderedEdge, kBorderedEdge),
            })}},
        })}}}};

        RenderGraphExecutor executor;
        executor.bindRenderWorld(&world);
        executor.bindRenderView(&view);
        executor.setDebugObserver(&inspector);
        if (!executor.compile(*device, graph, kWidth, kHeight, log)) {
            return RHITestResult::fail("Zero-GDF HWRT WRC alpha-mask compile failed: " + log);
        }

        // Run 2 frames so material textures and CLAS residency are settled, then inspect Frame 1 capture.
        for (uint32_t frame = 0u; frame < 2u; ++frame) {
            if (!executor.execute({.graphicsQueue = graphicsQueue, .recordingWorkerLimit = 1}) ||
                !executor.waitForSubmittedWork()) {
                return RHITestResult::fail("HWRT WRC alpha-mask frame " + std::to_string(frame) + " failed");
            }
            inspector.runtime.poll();
            if (inspector.response.value("status", "") != "ok") {
                return RHITestResult::fail("HWRT WRC alpha-mask capture failed: " + inspector.response.dump());
            }
        }

        auto& core = inspector.runtime.core();
        const auto& jobs = inspector.response.at("result").at("jobs");
        const auto alphaCap = core.completedCapture(jobs.at(0).at("job").get<std::string>());
        const auto noAlphaCap = core.completedCapture(jobs.at(1).at("job").get<std::string>());
        if (!alphaCap || !noAlphaCap || alphaCap->artifacts.size() != 4u || noAlphaCap->artifacts.size() != 3u) {
            return RHITestResult::fail("Missing HWRT WRC alpha-mask capture artifacts");
        }

        const AtlasLuminanceSummary alphaLum = summarizeResidentRadianceAtlas(
            alphaCap->artifacts[1].bytes, alphaCap->artifacts[3].bytes, kGridCells, kAtlasAxis, kAtlasAxis, kProbeRes);
        const AtlasLuminanceSummary noAlphaLum = summarizeResidentRadianceAtlas(
            noAlphaCap->artifacts[0].bytes, noAlphaCap->artifacts[2].bytes, kGridCells, kAtlasAxis, kAtlasAxis, kProbeRes);
        if (alphaLum.texelCount == 0u || alphaLum.nonFiniteCount != 0u || alphaLum.negativeCount != 0u ||
            noAlphaLum.texelCount == 0u || noAlphaLum.nonFiniteCount != 0u || noAlphaLum.negativeCount != 0u) {
            return RHITestResult::fail("Invalid or non-finite cacheRadiance values in alpha-mask test");
        }

        // Read clipmap 0 geometry from CacheAlpha.cacheClipmaps (cornerAndCellSize + traceSettings).
        const float cornerX = readPackedValue<float>(alphaCap->artifacts[0].bytes, 0);
        const float cornerY = readPackedValue<float>(alphaCap->artifacts[0].bytes, 1);
        const float cornerZ = readPackedValue<float>(alphaCap->artifacts[0].bytes, 2);
        const float cellSize = readPackedValue<float>(alphaCap->artifacts[0].bytes, 3);
        const float probeTMin = readPackedValue<float>(alphaCap->artifacts[0].bytes, 4);

        const auto decodeRawTexel = [](const std::vector<uint8_t>& rawBytes, uint32_t slot, uint32_t dirIdx,
            double& lumaOut, float& distOut, bool& hitOut) -> bool {
            const size_t base = size_t(slot * kDirections + dirIdx) * 2u;
            const uint32_t w0 = readPackedValue<uint32_t>(rawBytes, base);
            const uint32_t w1 = readPackedValue<uint32_t>(rawBytes, base + 1u);
            const float r = decodeHalfFloat(uint16_t(w0 & 0xffffu));
            const float g = decodeHalfFloat(uint16_t(w0 >> 16u));
            const float b = decodeHalfFloat(uint16_t(w1 & 0xffffu));
            if (!std::isfinite(r) || !std::isfinite(g) || !std::isfinite(b) || r < 0.0f || g < 0.0f || b < 0.0f) {
                return false;
            }
            lumaOut = 0.2126 * double(r) + 0.7152 * double(g) + 0.0722 * double(b);
            const uint16_t depthCode = uint16_t(w1 >> 16u);
            hitOut = depthCode != 0xffffu;
            distOut = hitOut ? decodeHalfFloat(uint16_t(depthCode & 0x7ffeu)) : 65503.0f;
            return std::isfinite(distOut);
        };

        uint64_t holeRays = 0u, opaqueRays = 0u;
        double holeAlphaLumaSum = 0.0, holeNoAlphaLumaSum = 0.0, opaqueAlphaLumaSum = 0.0;
        for (uint32_t cz = 0u; cz < kGridRes; ++cz) {
            for (uint32_t cy = 0u; cy < kGridRes; ++cy) {
                for (uint32_t cx = 0u; cx < kGridRes; ++cx) {
                    const uint32_t addr = cx + (cy + cz * kGridRes) * kGridRes;
                    const uint32_t slotAlpha = readPackedValue<uint32_t>(alphaCap->artifacts[1].bytes, addr);
                    const uint32_t slotNoAlpha = readPackedValue<uint32_t>(noAlphaCap->artifacts[0].bytes, addr);
                    if (slotAlpha >= kAtlasSlots || slotNoAlpha >= kAtlasSlots) { continue; }
                    const float px = cornerX + (float(cx) + 0.5f) * cellSize;
                    const float py = cornerY + (float(cy) + 0.5f) * cellSize;
                    const float pz = cornerZ + (float(cz) + 0.5f) * cellSize;
                    if (py < 0.15f || pz < 0.0f) { continue; }

                    for (uint32_t ty = 0u; ty < kProbeRes; ++ty) {
                        for (uint32_t tx = 0u; tx < kProbeRes; ++tx) {
                            const auto dir = wrcEquiAreaSphericalMapping(
                                (float(tx) + 0.5f) / float(kProbeRes), (float(ty) + 0.5f) / float(kProbeRes));
                            if (dir[2] >= -0.35f) { continue; }
                            const float tBlocker = (-0.80f - pz) / dir[2];
                            const float tWall = (-2.00f - pz) / dir[2];
                            if (tBlocker <= probeTMin + 0.05f || tWall >= 7.8f) { continue; }
                            const float xBlocker = px + tBlocker * dir[0];
                            const float xWall = px + tWall * dir[0];
                            const float yWall = py + tWall * dir[1];
                            if (yWall < 0.25f || yWall > 2.85f || std::abs(xWall) > 3.0f) { continue; }

                            const uint32_t dirIdx = ty * kProbeRes + tx;
                            double lumaA = 0.0, lumaN = 0.0;
                            float distA = 0.0f, distN = 0.0f;
                            bool hitA = false, hitN = false;
                            if (!decodeRawTexel(alphaCap->artifacts[2].bytes, slotAlpha, dirIdx, lumaA, distA, hitA) ||
                                !decodeRawTexel(noAlphaCap->artifacts[1].bytes, slotNoAlpha, dirIdx, lumaN, distN, hitN)) {
                                return RHITestResult::fail("Non-finite or negative rawAtlas texel in alpha-mask test");
                            }

                            if (xBlocker > -4.2f && xBlocker < -0.60f) {
                                // Left half (u in [0.08, 0.44]): transparent cutout hole (alpha=0 < 0.5).
                                ++holeRays;
                                holeAlphaLumaSum += lumaA;
                                holeNoAlphaLumaSum += lumaN;
                                if (!hitA || !(distA > tBlocker + 0.5f) || !(lumaA > 1.0)) {
                                    return RHITestResult::fail("CacheAlpha failed to pass through transparent cutout hole (tBlocker=" +
                                        std::to_string(tBlocker) + " tWall=" + std::to_string(tWall) +
                                        " distA=" + std::to_string(distA) + " lumaA=" + std::to_string(lumaA) + ")");
                                }
                                if (!hitN || std::abs(distN - tBlocker) > 0.25f || !(lumaN < 0.05)) {
                                    return RHITestResult::fail("CacheNoAlpha unexpectedly saw through alpha-masked blocker (tBlocker=" +
                                        std::to_string(tBlocker) + " distN=" + std::to_string(distN) +
                                        " lumaN=" + std::to_string(lumaN) + ")");
                                }
                            } else if (xBlocker > 0.60f && xBlocker < 4.2f) {
                                // Right half (u in [0.56, 0.92]): solid opaque cutout (alpha=1 >= 0.5).
                                ++opaqueRays;
                                opaqueAlphaLumaSum += lumaA;
                                if (!hitA || std::abs(distA - tBlocker) > 0.25f || !(lumaA < 0.05)) {
                                    return RHITestResult::fail("CacheAlpha leaked through opaque half of alpha-masked blocker (tBlocker=" +
                                        std::to_string(tBlocker) + " distA=" + std::to_string(distA) +
                                        " lumaA=" + std::to_string(lumaA) + ")");
                                }
                                if (!hitN || std::abs(distN - tBlocker) > 0.25f || !(lumaN < 0.05)) {
                                    return RHITestResult::fail("CacheNoAlpha failed to block opaque half (tBlocker=" +
                                        std::to_string(tBlocker) + " distN=" + std::to_string(distN) +
                                        " lumaN=" + std::to_string(lumaN) + ")");
                                }
                            }
                        }
                    }
                }
            }
        }

        if (holeRays == 0u || opaqueRays == 0u) {
            return RHITestResult::fail("HWRT WRC alpha-mask test sampled insufficient rays (holeRays=" +
                std::to_string(holeRays) + " opaqueRays=" + std::to_string(opaqueRays) + ")");
        }
        if (!(alphaLum.meanLuminance > 0.1 && noAlphaLum.meanLuminance < 0.02)) {
            return RHITestResult::fail("HWRT WRC alpha-mask filtered atlas contrast mismatch (alphaMean=" +
                std::to_string(alphaLum.meanLuminance) + " noAlphaMean=" + std::to_string(noAlphaLum.meanLuminance) + ")");
        }

        if (auto idle = device->waitIdle(); !idle) {
            return RHITestResult::fail("HWRT WRC alpha-mask waitIdle failed");
        }
        if (validation.failed()) {
            return RHITestResult::fail("HWRT WRC alpha-mask Vulkan validation: " + validation.snapshot().dump());
        }
        return RHITestResult::pass("Verified zero-GDF HWRT WRC Tier B alpha-mask (holeRays=" +
            std::to_string(holeRays) + " alphaHoleLuma=" + std::to_string(holeAlphaLumaSum / double(holeRays)) +
            " noAlphaHoleLuma=" + std::to_string(holeNoAlphaLumaSum / double(holeRays)) +
            ", opaqueRays=" + std::to_string(opaqueRays) +
            " alphaOpaqueLuma=" + std::to_string(opaqueAlphaLumaSum / double(opaqueRays)) +
            ", atlasMean alpha=" + std::to_string(alphaLum.meanLuminance) +
            " vs noAlpha=" + std::to_string(noAlphaLum.meanLuminance) + ")");
    }
};

METALLIC_REGISTER_RHI_TEST(LumenRadianceCacheHWRTAlphaMaskTest);

} // namespace
} // namespace metallic::tests
