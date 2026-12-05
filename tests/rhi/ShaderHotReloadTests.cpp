#include "RHITest.h"

#include "Runtime/Render/Core/ComputeKernel.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <thread>
#include <vector>

namespace metallic::tests {
namespace {

using Clock = std::chrono::steady_clock;
using namespace std::chrono_literals;

struct ShaderHotReloadFixture {
    explicit ShaderHotReloadFixture(const std::filesystem::path& directory)
        : sourceDirectory(directory), dependencyPath(directory / "HotReloadValue.slang")
    {
        render::resetSlangShaderHotReloadTracking();
    }

    ~ShaderHotReloadFixture()
    {
        render::resetSlangShaderHotReloadTracking();
    }

    bool writeValue(uint32_t value) const
    {
        std::ofstream stream(dependencyPath, std::ios::binary | std::ios::trunc);
        stream << "static const uint kValue = " << value << "u;\n";
        stream.close();
        return static_cast<bool>(stream);
    }

    render::Result<> compile()
    {
        const std::string searchPath = sourceDirectory.string();
        return render::compileSlangShaderToSpirv(render::SlangShaderDesc{
                .moduleName = "HotReloadTest",
                .entryPointName = "main",
                .searchPath = searchPath.c_str(),
            }, render::SlangShaderCacheOptions{.enableDiskCache = false}, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); });
    }

    bool initialize()
    {
        std::error_code error;
        std::filesystem::create_directories(sourceDirectory, error);
        if (error || !writeValue(100u)) {
            return false;
        }
        std::ofstream stream(sourceDirectory / "HotReloadTest.slang", std::ios::binary | std::ios::trunc);
        stream << "#include \"HotReloadValue.slang\"\n"
               << "RWStructuredBuffer<uint> outputBuffer;\n"
               << "[shader(\"compute\")] [numthreads(1, 1, 1)]\n"
               << "void main(uint3 id : SV_DispatchThreadID) { outputBuffer[id.x] = kValue; }\n";
        stream.close();
        return stream && compile().has_value();
    }

    std::vector<std::string> expectedChanges() const
    {
        return {std::filesystem::absolute(dependencyPath).lexically_normal().generic_string()};
    }

    bool waitForChange() const
    {
        const auto deadline = Clock::now() + 5s;
        while (Clock::now() < deadline) {
            const auto changes = render::pollSlangShaderChanges();
            if (!changes.empty()) {
                return changes == expectedChanges();
            }
            std::this_thread::sleep_for(10ms);
        }
        return false;
    }

    bool remainsQuiet(std::chrono::milliseconds duration) const
    {
        const auto deadline = Clock::now() + duration;
        do {
            if (!render::pollSlangShaderChanges().empty()) {
                return false;
            }
            std::this_thread::sleep_for(10ms);
        } while (Clock::now() < deadline);
        return true;
    }

    std::filesystem::path sourceDirectory;
    std::filesystem::path dependencyPath;
    render::ShaderCompileResult compiled;
};

class SlangShaderBackgroundHotReloadTest : public RHITest {
public:
    SlangShaderBackgroundHotReloadTest()
    {
        type = RHITestType::Resource;
        name = "slang_shader_background_hot_reload";
    }

    RHITestResult run(RHITestContext& context) override
    {
        ShaderHotReloadFixture fixture(context.outputDirectory / name);
        if (!fixture.initialize()) {
            return RHITestResult::fail("shader fixture initialization failed: " + fixture.compiled.diagnostics);
        }
        if (!fixture.remainsQuiet(100ms)) {
            return RHITestResult::fail("unchanged registered sources produced a background change");
        }
        if (!fixture.writeValue(101u) || !fixture.remainsQuiet(75ms) || !fixture.waitForChange()) {
            return RHITestResult::fail("background include detection did not preserve save debounce");
        }
        if (!fixture.remainsQuiet(100ms) || !fixture.waitForChange()) {
            return RHITestResult::fail("unacknowledged background change did not preserve delayed retry");
        }

        // The caller is still compiling the delivered 101 snapshot while the
        // worker discovers 102. Acknowledging 101 must not swallow 102.
        if (!fixture.writeValue(102u)) {
            return RHITestResult::fail("could not write source during a simulated reload");
        }
        std::this_thread::sleep_for(350ms);
        render::acknowledgeSlangShaderChanges();
        if (!fixture.waitForChange()) {
            return RHITestResult::fail("acknowledgement swallowed an edit observed during reload");
        }
        render::acknowledgeSlangShaderChanges();
        if (!fixture.remainsQuiet(200ms)) {
            return RHITestResult::fail("acknowledged source continued to produce changes");
        }

        std::error_code error;
        const auto writeTime = std::filesystem::last_write_time(fixture.dependencyPath, error);
        if (error || !fixture.writeValue(103u)) {
            return RHITestResult::fail("could not prepare same-size content-only edit");
        }
        std::filesystem::last_write_time(fixture.dependencyPath, writeTime, error);
        if (error || !fixture.waitForChange()) {
            return RHITestResult::fail("background hash missed a same-size edit with a restored timestamp");
        }
        render::acknowledgeSlangShaderChanges();

        if (!std::filesystem::remove(fixture.dependencyPath, error) || error || !fixture.waitForChange()) {
            return RHITestResult::fail("deleted shader dependency was not reported");
        }
        // A missing include causes reload failure; recreating it must recover
        // without acknowledging the failed reload or editing the main module.
        if (!fixture.writeValue(104u) || !fixture.waitForChange()) {
            return RHITestResult::fail("recreated include did not recover from an unacknowledged deletion");
        }
        render::acknowledgeSlangShaderChanges();
        return RHITestResult::pass("validated background debounce, retry, acknowledgement, hashing and recreation");
    }
};

class SlangShaderBackgroundResetTest : public RHITest {
public:
    SlangShaderBackgroundResetTest()
    {
        type = RHITestType::Resource;
        name = "slang_shader_background_reset_and_reregistration";
    }

    RHITestResult run(RHITestContext& context) override
    {
        ShaderHotReloadFixture fixture(context.outputDirectory / name);
        if (!fixture.initialize() || !fixture.writeValue(101u)) {
            return RHITestResult::fail("shader reset fixture initialization failed");
        }
        // Let the worker run while the frame consumer is absent, then discard
        // both queued changes and any scan still in flight.
        std::this_thread::sleep_for(350ms);
        render::resetSlangShaderHotReloadTracking();
        if (!fixture.remainsQuiet(200ms) || !fixture.compile()) {
            return RHITestResult::fail("reset retained old changes or prevented dependency registration");
        }
        if (!fixture.remainsQuiet(200ms) || !fixture.writeValue(102u) || !fixture.waitForChange()) {
            return RHITestResult::fail("re-registered dependency used a stale snapshot or stopped scanning");
        }
        render::acknowledgeSlangShaderChanges();

        // Returning to the accepted source before acknowledgement still needs
        // a reload after the delivered version has been committed.
        if (!fixture.writeValue(103u) || !fixture.waitForChange() || !fixture.writeValue(102u)) {
            return RHITestResult::fail("could not prepare an edit reverted during reload");
        }
        std::this_thread::sleep_for(350ms);
        render::acknowledgeSlangShaderChanges();
        if (!fixture.waitForChange()) {
            return RHITestResult::fail("revert during reload was lost after acknowledging the delivered version");
        }
        render::acknowledgeSlangShaderChanges();
        return RHITestResult::pass("validated reset, re-registration and edits reverted during reload");
    }
};

METALLIC_REGISTER_RHI_TEST(SlangShaderBackgroundHotReloadTest);
METALLIC_REGISTER_RHI_TEST(SlangShaderBackgroundResetTest);

class SlangShaderInitialFailureTest final : public RHITest {
public:
    SlangShaderInitialFailureTest() { type = RHITestType::Resource; name = "slang_shader_initial_failure_recovery"; }
    RHITestResult run(RHITestContext& context) override
    {
        ShaderHotReloadFixture fixture(context.outputDirectory / name);
        if (!fixture.initialize()) { return RHITestResult::fail("Could not create source fixture"); }
        render::resetSlangShaderHotReloadTracking();
        {
            std::ofstream stream(fixture.dependencyPath, std::ios::binary | std::ios::trunc);
            stream << "this is an intentional first-load syntax error;\n";
        }
        if (fixture.compile() || fixture.compiled.diagnostics.empty()) {
            return RHITestResult::fail("Invalid initial include compiled successfully");
        }
        if (!fixture.writeValue(42) || !fixture.waitForChange() || !fixture.compile()) {
            return RHITestResult::fail("Fixing only a first-failed include did not recover: " + fixture.compiled.diagnostics);
        }
        return RHITestResult::pass("First loadModule failure watches diagnostic source; include-only repair retries successfully");
    }
};
METALLIC_REGISTER_RHI_TEST(SlangShaderInitialFailureTest);

struct TargetedHotReloadTestState {
    std::string searchPath;
    std::atomic<uint32_t> compileCountA{0};
    std::atomic<uint32_t> compileCountB{0};
    std::atomic<uint32_t> liveInstanceA{0};
    std::atomic<uint32_t> liveInstanceB{0};
    std::atomic<uint32_t> nextInstanceId{1};
};

TargetedHotReloadTestState& targetedHotReloadTestState()
{
    static TargetedHotReloadTestState state;
    return state;
}

class TargetedHotReloadProbePass final : public render::ComputePass {
public:
    explicit TargetedHotReloadProbePass(bool isPassA)
        : isPassA_(isPassA), instanceId_(targetedHotReloadTestState().nextInstanceId.fetch_add(1))
    {
    }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addOutput("color", "Targeted hot reload probe output");
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        auto& state = targetedHotReloadTestState();
        const render::SlangShaderDesc source{
            .moduleName = isPassA_ ? "HotReloadGraphA" : "HotReloadGraphB",
            .entryPointName = "main",
            .searchPath = state.searchPath.c_str(),
        };
        auto compiled = render::ShaderRegistry::instance().getShader(source, log);
        if (!compiled) { return render::makeError(compiled.error()); }
        auto initialized = kernel_.initialize(
            *context.device,
            render::ComputeKernelDesc{
                .spirv = compiled->spirv,
                .debugName = isPassA_ ? "TargetedHotReloadProbePassA" : "TargetedHotReloadProbePassB",
            },
            log);
        if (!initialized) { return initialized; }
        if (isPassA_) {
            state.compileCountA.fetch_add(1);
            state.liveInstanceA.store(instanceId_);
        } else {
            state.compileCountB.fetch_add(1);
            state.liveInstanceB.store(instanceId_);
        }
        return {};
    }

    render::Result<> execute(render::RenderGraphExecutionContext&) override { return {}; }

private:
    bool isPassA_ = false;
    uint32_t instanceId_ = 0;
    render::ComputeKernel kernel_;
};

void registerTargetedHotReloadProbePasses()
{
    static bool registered = false;
    if (registered) { return; }
    registered = true;
    render::registerRenderGraphPassType("TestTargetedHotReloadPassA", "Targeted hot reload test pass A", [] {
        return std::make_unique<TargetedHotReloadProbePass>(true);
    });
    render::registerRenderGraphPassType("TestTargetedHotReloadPassB", "Targeted hot reload test pass B", [] {
        return std::make_unique<TargetedHotReloadProbePass>(false);
    });
}

class RenderGraphTargetedAsyncHotReloadTest final : public RHITest {
public:
    RenderGraphTargetedAsyncHotReloadTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_targeted_async_shader_hot_reload";
    }

    RHITestResult run(RHITestContext& context) override
    {
        registerTargetedHotReloadProbePasses();
        const auto dir = std::filesystem::absolute(context.outputDirectory / name);
        std::error_code ec;
        std::filesystem::remove_all(dir, ec);
        std::filesystem::create_directories(dir, ec);
        if (ec) { return RHITestResult::fail("Could not create test shader directory"); }

        auto writeShader = [&](const char* filename, uint32_t value) {
            std::ofstream stream(dir / filename, std::ios::binary | std::ios::trunc);
            stream << "RWStructuredBuffer<uint> outBuf;\n"
                   << "[shader(\"compute\")] [numthreads(1, 1, 1)]\n"
                   << "void main(uint3 id : SV_DispatchThreadID) { outBuf[id.x] = " << value << "u; }\n";
            stream.close();
            return static_cast<bool>(stream);
        };
        if (!writeShader("HotReloadGraphA.slang", 11u) || !writeShader("HotReloadGraphB.slang", 22u)) {
            return RHITestResult::fail("Could not write test shaders");
        }

        auto& state = targetedHotReloadTestState();
        state.searchPath = dir.string();
        state.compileCountA.store(0);
        state.compileCountB.store(0);
        state.liveInstanceA.store(0);
        state.liveInstanceB.store(0);

        render::RenderGraph graph;
        graph.setName("TargetedAsyncHotReload");
        graph.addNode("TestTargetedHotReloadPassA", "PassA");
        graph.addNode("TestTargetedHotReloadPassB", "PassB");
        if (!graph.markOutput("PassA.color") || !graph.markOutput("PassB.color")) {
            return RHITestResult::fail("Failed to mark test graph outputs");
        }

        render::RenderGraphExecutor executor;
        std::string log;
        if (auto res = executor.compile(context.device, graph, 16, 16, log); !res) {
            return RHITestResult::fail("Initial compile failed: " + log);
        }
        if (state.compileCountA.load() != 1u || state.compileCountB.load() != 1u) {
            return RHITestResult::fail("Expected both passes to compile once initially");
        }
        const uint32_t initialA = state.liveInstanceA.load();
        const uint32_t initialB = state.liveInstanceB.load();

        // 1. Unrelated file change must affect 0 passes and skip recompilation.
        const std::vector<std::string> unrelated{(dir / "Unrelated.slang").lexically_normal().generic_string()};
        const auto emptyPlan = executor.planShaderHotReload(unrelated);
        if (emptyPlan.affectedPassCount != 0u || !emptyPlan.affectedRequests.empty()) {
            return RHITestResult::fail("Unrelated file change unexpectedly matched active passes");
        }
        if (auto res = executor.reloadShaders(unrelated, log); !res) {
            return RHITestResult::fail("No-op targeted reload failed: " + log);
        }
        if (state.compileCountA.load() != 1u || state.compileCountB.load() != 1u) {
            return RHITestResult::fail("Unrelated file change recompiled a pass");
        }

        // 2. Editing only Shader A must plan & reload ONLY Pass A via background precompile.
        if (!writeShader("HotReloadGraphA.slang", 99u)) {
            return RHITestResult::fail("Could not update HotReloadGraphA.slang");
        }
        const std::vector<std::string> changedA{(dir / "HotReloadGraphA.slang").lexically_normal().generic_string()};
        const auto planA = executor.planShaderHotReload(changedA);
        if (planA.affectedPassCount != 1u || planA.affectedRequests.size() != 1u || planA.affectedPipelines.size() != 1u) {
            return RHITestResult::fail("Expected planA to target exactly 1 pass, 1 shader and 1 pipeline");
        }

        auto bgFuture = std::async(std::launch::async, [&]() {
            std::string bgLog;
            auto artifacts = render::RenderGraphExecutor::precompileShaderHotReload(context.device, planA, bgLog);
            return std::make_pair(std::move(artifacts), std::move(bgLog));
        });
        auto [prepared, bgLog] = bgFuture.get();
        if (!prepared) {
            return RHITestResult::fail("Background precompile failed: " + bgLog);
        }
        if (prepared->recompiledShaderCount != 1u || prepared->precompiledPipelineCount != 1u) {
            return RHITestResult::fail("Expected 1 recompiled shader and 1 precompiled compute PSO");
        }
        if (auto res = executor.applyShaderHotReload(std::move(*prepared), log); !res) {
            return RHITestResult::fail("applyShaderHotReload failed: " + log);
        }
        if (state.compileCountA.load() != 2u || state.liveInstanceA.load() == initialA) {
            return RHITestResult::fail("PassA was not replaced by targeted hot reload");
        }
        if (state.compileCountB.load() != 1u || state.liveInstanceB.load() != initialB) {
            return RHITestResult::fail("Unaffected PassB was needlessly recreated/recompiled");
        }
        return RHITestResult::pass("validated dependency-filtered planning, background Slang+PSO precompile and single-pass atomic swap");
    }
};
METALLIC_REGISTER_RHI_TEST(RenderGraphTargetedAsyncHotReloadTest);

} // namespace
} // namespace metallic::tests
