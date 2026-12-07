#include "Runtime/Render/Profiling/RHIProfiling.h"
#include "Runtime/Render/Core/ShaderWarmup.h"
#include "Editor/EditorApplication.h"
#include "Editor/NsightLaunchOptions.h"

#include <spdlog/spdlog.h>

#include <cstdio>
#include <string>
#include <string_view>

namespace {

constexpr const char* kDefaultGroomSampleId = "groom-realtime-strands";
constexpr const char* kGalleryGroomSampleId = "groom-hair-library";

void printUsage()
{
    std::puts(metallic::render::ShaderWarmupLaunchOptions::kUsage);
    std::puts(metallic::NsightLaunchOptions::kUsage);
    spdlog::info(
        "MetallicGroomSample options:\n"
        "  Default: BisquePortrait sculpted head + 15K-strand ChestnutLob real-time Groom hair\n"
        "  --gallery                    Launch the 3x2 6-archetype Chiang Hair Library showcase\n"
        "  --hdri <path>                Override the studio HDRI environment (.exr or .hdr)\n"
        "  --smoke-test                 Render one frame and exit\n"
        "  --debug-control              Enable local Agent debug control\n"
        "  --wait-for-graphics-debugger Wait before Vulkan initialization");
}

} // namespace

int main(int argc, char** argv)
{
    metallic::render::profiling::initializeRHIProfiling();
    metallic::NsightLaunchOptions nsightOptions;
    metallic::render::ShaderWarmupLaunchOptions warmupOptions;
    const char* sampleId = kDefaultGroomSampleId;
    std::string hdriPath;
    bool smokeTest = false;
    bool waitForGraphicsDebugger = false;
    bool debugControl = false;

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
        if (argument == "--gallery") {
            sampleId = kGalleryGroomSampleId;
            continue;
        }
        if (argument == "--hdri") {
            if (index + 1 >= argc) {
                spdlog::error("Missing path after --hdri");
                printUsage();
                return 1;
            }
            hdriPath = argv[++index];
            continue;
        }
        if (argument == "--smoke-test") {
            smokeTest = true;
            continue;
        }
        if (argument == "--debug-control") {
            debugControl = true;
            continue;
        }
        if (argument == "--wait-for-graphics-debugger") {
            waitForGraphicsDebugger = true;
            continue;
        }

        spdlog::error("Unknown argument: {}", argument);
        printUsage();
        return 1;
    }

    metallic::EditorApplication app;
    return app.run(
        smokeTest,
        waitForGraphicsDebugger,
        sampleId,
        nullptr,
        nullptr,
        nsightOptions.mode,
        false,
        debugControl,
        false,
        warmupOptions.skip,
        metallic::render::LookDevRenderPath::Comparison,
        nullptr,
        false,
        warmupOptions.skipSample,
        hdriPath.empty() ? nullptr : hdriPath.c_str());
}
