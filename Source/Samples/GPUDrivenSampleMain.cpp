#include "Runtime/Render/Profiling/RHIProfiling.h"
#include "Runtime/Render/Core/ShaderWarmup.h"
#include "Editor/EditorApplication.h"
#include "Editor/NsightLaunchOptions.h"
#include "Runtime/Render/RenderSample.h"

#include <spdlog/spdlog.h>

#include <string>
#include <string_view>

namespace {

void printUsage()
{
    std::puts(metallic::render::ShaderWarmupLaunchOptions::kUsage);
    std::puts(metallic::NsightLaunchOptions::kUsage);
    spdlog::info(
        "MetallicGPUDrivenSample options:\n"
        "  Default: streamed MiniZorah with realtime deferred lighting, auto exposure and DLSS-SR\n"
        "  --smoke-test                 Render one frame and exit\n"
        "  --smoke-snapshot <file.png>  Capture a clean 1920x1080 PNG during --smoke-test\n"
        "  --debug-control              Enable local Agent debug control\n"
        "  --wait-for-graphics-debugger Wait before Vulkan initialization\n"
        "  --minizorah                  Load MiniZorah (default)\n"
        "  --zorah-full                 Load the full textured Zorah scene\n"
        "  --forest                     Load the lightweight NVIDIA Forest clearing scene\n"
        "  --list-scenes                List supported scenes and exit\n"
        "  --streamasset-path <file>    Use a matching cook for the selected startup scene\n"
        "  --sample <id>                Compatibility: gpu-driven-sample, gpu-driven-zorah-full, or gpu-driven-forest");
}

} // namespace

int main(int argc, char** argv)
{
    metallic::render::profiling::initializeRHIProfiling();
    metallic::NsightLaunchOptions nsightOptions;
    metallic::render::ShaderWarmupLaunchOptions warmupOptions;
    bool smokeTest = false;
    bool waitForGraphicsDebugger = false;
    bool debugControl = false;
    const char* sampleId = metallic::render::kDefaultGPUDrivenSampleId;
    std::string streamAssetPath;
    std::string smokeSnapshotPath;
    for (int index = 1; index < argc; ++index) {
        if (warmupOptions.consume(argv[index])) { continue; }
        const int nsightArgument = nsightOptions.consume(argc, argv, index);
        if (nsightArgument < 0) { return 1; }
        if (nsightArgument > 0) { continue; }
        const std::string_view argument(argv[index]);
        if (argument == "--help" || argument == "-h") {
            printUsage();
            return 0;
        }
        if (argument == "--smoke-test") {
            smokeTest = true;
            continue;
        }
        if (argument == "--smoke-snapshot") {
            if (index + 1 >= argc) {
                spdlog::error("{} requires an output PNG path", argument);
                return 1;
            }
            smokeSnapshotPath = argv[++index];
            continue;
        }
        if (argument == "--wait-for-graphics-debugger") {
            waitForGraphicsDebugger = true;
            continue;
        }
        if (argument == "--sample") {
            if (index + 1 >= argc) { spdlog::error("--sample requires an id"); return 1; }
            sampleId = argv[++index];
            continue;
        }
        if (argument == "--list-scenes") {
            for (const auto& scene : metallic::render::listGPUDrivenSceneSamples()) {
                spdlog::info("{} ({}) - {}", scene.name, scene.id, scene.scenePath);
            }
            return 0;
        }
        if (argument == "--minizorah") {
            sampleId = metallic::render::kDefaultGPUDrivenSampleId;
            continue;
        }
        if (argument == "--zorah-full") {
            sampleId = metallic::render::kGPUDrivenZorahFullSampleId;
            continue;
        }
        if (argument == "--forest") {
            sampleId = metallic::render::kGPUDrivenForestSampleId;
            continue;
        }
        if (argument == "--debug-control") {
            debugControl = true;
            continue;
        }
        if (argument == "--streamasset-path") {
            if (index + 1 >= argc) {
                spdlog::error("{} requires a path", argument);
                return 1;
            }
            streamAssetPath = argv[++index];
            continue;
        }

        spdlog::error("Unknown argument: {}", argument);
        printUsage();
        return 1;
    }

    if (!metallic::render::isGPUDrivenSceneSample(sampleId)) {
        spdlog::error("GPUDrivenSample supports only MiniZorah, ZorahFull and Forest; use --list-scenes");
        return 1;
    }

    metallic::EditorApplication app;
    if (!smokeSnapshotPath.empty()) {
        app.setSmokeCleanSnapshotPath(smokeSnapshotPath);
    }
    return app.run(
        smokeTest,
        waitForGraphicsDebugger,
        sampleId,
        nullptr,
        streamAssetPath.empty() ? nullptr : streamAssetPath.c_str(),
        nsightOptions.mode, false, debugControl, true, warmupOptions.skip);
}
