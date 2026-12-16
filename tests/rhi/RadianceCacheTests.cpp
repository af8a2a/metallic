#include "RHITest.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Core/RenderView.h"
#include "Runtime/Render/Debug/RenderDebug.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderPass/BuiltinPass/LumenRadianceCacheStats.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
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

} // namespace
} // namespace metallic::tests
