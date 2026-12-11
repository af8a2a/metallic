#include "RHITest.h"
#include "Runtime/Render/Core/SlangCompiler.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

namespace metallic::tests {
namespace {

RHITestResult runSlangShaderModulesAndVendorInterop()
{
        std::string invalidDiagnostics = "stale diagnostics";
        const auto invalid = render::compileSlangShaderToSpirv({}, invalidDiagnostics);
        if (!render::hasError(invalid, render::Error::InvalidArgument) || !invalidDiagnostics.empty()) {
            return RHITestResult::fail("invalid shader request did not return an error and clear stale diagnostics");
        }
        struct TrackingGuard {
            TrackingGuard()
            {
                render::resetSlangShaderHotReloadTracking();
            }
            ~TrackingGuard()
            {
                render::resetSlangShaderHotReloadTracking();
            }
        } tracking;
        const auto root = std::filesystem::absolute(
            std::filesystem::path(TEST_BINARY_DIR) / "rhi-cpu-shader-modules" /
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
        struct TempRootCleanup {
            std::filesystem::path path;
            ~TempRootCleanup()
            {
                std::error_code cleanupError;
                std::filesystem::remove_all(path, cleanupError);
            }
        } tempRootCleanup{root};
        const auto sourceDir = root / "src";
        const auto cacheDir = root / "cache";
        const auto write = [&](const char* path, const std::string& text) {
            std::error_code error;
            std::filesystem::create_directories((sourceDir / path).parent_path(), error);
            std::ofstream stream(sourceDir / path, std::ios::binary | std::ios::trunc);
            stream << text;
            return !error && static_cast<bool>(stream);
        };
        // Both branches import the same owner. Include guards alone cannot
        // deduplicate vendor declarations across independent Slang modules.
        if (!write("Modules/ModuleMath.slang",
                "#language slang 2026\nmodule ModuleMath;\n"
                "__include \"Math/Value.slang\";\n") ||
            !write("Modules/Math/Value.slang",
                "#language slang 2026\nimplementing ModuleMath;\n"
                "internal uint hiddenValue() { return 3u; }\n"
                "public uint moduleValue() { return hiddenValue(); }\n") ||
            !write("Interop/Vendor/Value.hlsli",
                "#ifndef VENDOR_VALUE_HEADER\n#define VENDOR_VALUE_HEADER\n"
                "uint vendorValue() { return VENDOR_SCALE * 5u; }\n#endif\n") ||
            !write("Interop/VendorAdapter.slang",
                "#language slang 2026\nmodule VendorAdapter;\n"
                "#ifndef VENDOR_SCALE\n#define VENDOR_SCALE 2u\n#endif\n"
                "#include \"Vendor/Value.hlsli\"\n"
                "public uint adapterValue() { return vendorValue(); }\n") ||
            !write("Modules/ModuleLeft.slang",
                "module ModuleLeft;\nimport ModuleMath;\nimport VendorAdapter;\n"
                "public uint leftValue() { return moduleValue() + adapterValue(); }\n") ||
            !write("Modules/ModuleRight.slang",
                "module ModuleRight;\nimport ModuleMath;\nimport VendorAdapter;\n"
                "public uint rightValue() { return moduleValue() * adapterValue(); }\n") ||
            !write("Program.slang",
                "#define VENDOR_SCALE 99u\n"
                "import ModuleLeft;\nimport ModuleRight;\n"
                "#ifdef VENDOR_VALUE_HEADER\n#error Vendor macros leaked through import\n#endif\n"
                "RWStructuredBuffer<uint> outputBuffer;\n"
                "[shader(\"compute\")] [numthreads(1, 1, 1)]\n"
                "void main() { outputBuffer[0] = leftValue() + rightValue(); }\n")) {
            return RHITestResult::fail("could not create shader module fixtures");
        }

        const std::string sourceRoot = sourceDir.string();
        const std::string cacheRoot = cacheDir.string();
        const render::SlangShaderDesc desc{
            .moduleName = "Program",
            .entryPointName = "main",
            .searchPath = sourceRoot.c_str(),
        };
        bool cacheHit = false;
        const render::SlangShaderCacheOptions cache{
            .cacheDirectory = cacheRoot.c_str(),
            .outCacheHit = &cacheHit,
        };
        render::ShaderCompileResult first;
        if (!render::compileSlangShaderToSpirv(desc, cache, first.diagnostics).transform([&](auto value) { first = std::move(value); })) {
            return RHITestResult::fail(first.diagnostics);
        }
        for (const char* dependency : {"Modules/ModuleMath.slang", "Modules/Math/Value.slang",
                 "Modules/ModuleLeft.slang", "Modules/ModuleRight.slang",
                 "Interop/VendorAdapter.slang", "Interop/Vendor/Value.hlsli", "Program.slang"}) {
            const std::string path = (sourceDir / dependency).lexically_normal().generic_string();
            if (std::count(first.dependencies.begin(), first.dependencies.end(), path) != 1) {
                return RHITestResult::fail("missing or duplicate transitive dependency: " + path);
            }
        }
        render::ShaderCompileResult cached;
        if (!render::compileSlangShaderToSpirv(desc, cache, cached.diagnostics).transform([&](auto value) { cached = std::move(value); }) || !cacheHit ||
            first.spirv != cached.spirv || first.dependencies != cached.dependencies) {
            return RHITestResult::fail("module dependency cache did not round trip");
        }
        for (const auto& [file, source] : {
                 std::pair{"Modules/Math/Value.slang",
                     "implementing ModuleMath;\npublic uint moduleValue() { return 7u; }\n"},
                 std::pair{"Interop/Vendor/Value.hlsli",
                     "uint vendorValue() { return VENDOR_SCALE * 11u; }\n"}}) {
            if (!write(file, source)) {
                return RHITestResult::fail("could not edit module dependency");
            }
            const auto changes = render::pollSlangShaderChanges(0, 0);
            if (changes != std::vector<std::string>{(sourceDir / file).lexically_normal().generic_string()}) {
                return RHITestResult::fail("module or vendor edit was not tracked precisely");
            }
            render::ShaderCompileResult changed;
            if (!render::compileSlangShaderToSpirv(desc, cache, changed.diagnostics).transform([&](auto value) { changed = std::move(value); }) || cacheHit ||
                changed.spirv == cached.spirv) {
                return RHITestResult::fail("module or vendor edit reused stale IR/SPIR-V: " + changed.diagnostics);
            }
            cached = std::move(changed);
            render::acknowledgeSlangShaderChanges();
        }

        // An importing program's local define must not configure the adapter.
        // A session define must configure it, and must get a different cache key.
        const render::SlangMacroDefine macro{"VENDOR_SCALE", "3u"};
        auto variantDesc = desc;
        variantDesc.macroDefines = {&macro, 1};
        render::ShaderCompileResult variant;
        if (!render::compileSlangShaderToSpirv(variantDesc, cache, variant.diagnostics).transform([&](auto value) { variant = std::move(value); }) ||
            variant.spirv == cached.spirv) {
            return RHITestResult::fail("SDK macro variant reused the wrong module: " + variant.diagnostics);
        }
        render::ShaderCompileResult variantCached;
        if (!render::compileSlangShaderToSpirv(variantDesc, cache, variantCached.diagnostics).transform([&](auto value) { variantCached = std::move(value); }) || !cacheHit ||
            variantCached.spirv != variant.spirv) {
            return RHITestResult::fail("SDK macro variant did not retain its own cache entry");
        }
        if (!write("Program.slang",
                "import Core;\nusing Metallic;\nRWStructuredBuffer<float3> outputBuffer;\n"
                "[shader(\"compute\")] [numthreads(1, 1, 1)]\n"
                "void main() { outputBuffer[0] = decodeSceneOctahedron(float2(0)); }\n")) {
            return RHITestResult::fail("could not write access control probe");
        }
        std::string diagnostics;
        const auto inaccessible = render::compileSlangShaderToSpirv(desc, cache, diagnostics);
        if (!render::hasError(inaccessible, render::Error::Failure) ||
            diagnostics.find("not accessible") == std::string::npos) {
            return RHITestResult::fail("Core implementation detail escaped its module boundary");
        }
        return RHITestResult::pass("validated module ownership, visibility, SDK macro isolation, cache and hot reload");
}

TEST(RHICPU, slang_shader_modules_and_vendor_interop)
{
    const RHITestResult result = runSlangShaderModulesAndVendorInterop();
    EXPECT_TRUE(result.passed) << result.message;
}

RHITestResult runSharcModuleOwnershipAndModeIsolation()
{
        // Maintenance imports SHARC both directly and through its parameter ABI.
        // Pass-mode defines must not change the library's types or resolve code.
        const std::filesystem::path isolatedCacheDir = std::filesystem::absolute(
            std::filesystem::path(TEST_BINARY_DIR) / "rhi-cpu-offline-shader-cache");
        std::error_code ec;
        std::filesystem::create_directories(isolatedCacheDir, ec);
        const std::string isolatedCacheDirString = isolatedCacheDir.string();
        const render::SlangShaderCacheOptions cacheOptions{
            .cacheDirectory = isolatedCacheDirString.c_str(),
            .enableDiskCache = true,
        };
        const render::SlangShaderDesc desc{
            .moduleName = "Features/PathTracing/SceneSharcMaintenance",
            .entryPointName = "sharcResolveMain",
            .searchPath = PROJECT_SOURCE_DIR "/Shaders",
        };
        std::string diagnostics;
        auto baseline = render::compileSlangShaderToSpirv(desc, cacheOptions, diagnostics);
        if (!baseline) { return RHITestResult::fail(diagnostics); }
        for (const char* file : {"SHARC.slang", "SHARC/Config.slang", "SHARC/Types.slang",
                 "SHARC/HashGrid.slang", "SHARC/Cache.slang"}) {
            const auto path = (std::filesystem::path(PROJECT_SOURCE_DIR) / "Shaders/Modules" / file)
                                  .lexically_normal().generic_string();
            if (std::count(baseline->dependencies.begin(), baseline->dependencies.end(), path) != 1) {
                return RHITestResult::fail("missing or duplicate SHARC module dependency: " + path);
            }
        }
        for (const auto& dependency : baseline->dependencies) {
            if (dependency.find("ThirdParty/RadianceCache") != std::string::npos) {
                return RHITestResult::fail("production SHARC still includes the legacy snapshot");
            }
        }
        for (const char* mode : {"SHARC_UPDATE", "SHARC_QUERY"}) {
            const render::SlangMacroDefine define{mode, "1"};
            auto variantDesc = desc;
            variantDesc.macroDefines = {&define, 1};
            auto variant = render::compileSlangShaderToSpirv(variantDesc, cacheOptions, diagnostics);
            if (!variant) { return RHITestResult::fail(diagnostics); }
            if (variant->spirv != baseline->spirv || variant->dependencies != baseline->dependencies) {
                return RHITestResult::fail("pass-mode define changed SHARC module resolve code");
            }
        }
        return RHITestResult::pass("SHARC module ownership, transitive dependencies and mode isolation");
}

TEST(RHICPU, sharc_module_ownership_and_mode_isolation)
{
    const RHITestResult result = runSharcModuleOwnershipAndModeIsolation();
    EXPECT_TRUE(result.passed) << result.message;
}

} // namespace
} // namespace metallic::tests
