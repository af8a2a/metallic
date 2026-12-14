#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Material/MaterialAsset.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Material/MaterialValueProgram.h"
#include "Runtime/Render/Material/RayMaterialQueue.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/Streamer/StreamerSubsystem.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Scene/SceneDocument.h"
#include "harness/Fixtures.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <json.hpp>
#include <optional>
#include <stdexcept>

namespace metallic::tests {
namespace {
namespace ray_material_tests {
using namespace render;
struct ProbeParameters
{
    GPUBufferSpan hits, programs, bins, indices, output, visits;
    uint32_t hitCount, programCount, queued, generationLo, generationHi, bounce;
};
constexpr uint64_t kProbeABI = 0x52415950524f0001ull;
static_assert(sizeof(ProbeParameters) == 96);
class RayMaterialExecutionTest final : public RHITest
{
public:
    RayMaterialExecutionTest()
    {
        name = "ray_material_execution_queue";
        type = RHITestType::Rendering;
    }
    RHITestResult run(RHITestContext& context) override
    {
        try {
            auto check = [](bool ok, const std::string& reason) {
                if (!ok) {
                    throw std::runtime_error(reason);
                }
            };
            std::string log;
            std::array<MaterialProgramKey, 7> keys{};
            for (auto& key : keys) {
                key.definitionHash = 1;
                key.irHash = 7;
            }
            keys[2].irHash = 8; // same closure family, different program
            keys[3].domain = MaterialDomain::Fiber;
            keys[4].qualityProfile = 1;
            keys[5].targetCapabilities = 1;
            auto table = buildRayMaterialProgramTable(keys);
            check(table.programs.size() == 5 && table.materialPrograms == std::vector<uint32_t>{0, 0, 1, 2, 3, 4, 0},
                  "Full executable key classification failed");
            table.materialPrograms[6] = 99; // Deliberately corrupt mapping must be diagnosed on GPU.
            std::atomic_uint validationErrors{0};
            auto created = bench::createTestDevice(
                context,
                {.applicationName = "Unified Ray Materials",
                 .enableValidation = context.enableValidation,
                 .enableBindlessDescriptorHeap = true,
                 .validationSink = {[](void* pointer, const ValidationMessage& message) noexcept {
                                        if (message.severity == render::ValidationSeverity::Error) {
                                            ++*static_cast<std::atomic_uint*>(pointer);
                                        }
                                    },
                                    &validationErrors}});
            check(bool(created), "Create ray material device");
            auto device = std::move(*created);
            ResourceRegistry registry;
            check(bool(registry.initialize(*device)), "Initialize registry");
            RayMaterialQueue queue;
            check(bool(queue.initialize(*device, log)), log);
            ComputeKernel reset, execute;
            check(bool(ShaderRegistry::instance().getComputeKernel(
                      *device,
                      {.moduleName = "RayMaterialProbe",
                       .entryPointName = "resetProbeMain",
                       .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"},
                      {.parameters = parameterAbi<ProbeParameters>(kProbeABI)}, reset, log)),
                  log);
            check(bool(ShaderRegistry::instance().getComputeKernel(
                      *device,
                      {.moduleName = "RayMaterialProbe",
                       .entryPointName = "executeProbeMain",
                       .searchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders"},
                      {.parameters = parameterAbi<ProbeParameters>(kProbeABI)}, execute, log)),
                  log);
            auto buffer = [&](uint64_t size, MemoryLocation location) {
                auto result = device->createBuffer(
                    {.size = std::max(size, 16ull), .usage = BufferUsageBits::Storage, .memoryLocation = location});
                check(bool(result), "Create queue buffer");
                return std::move(*result);
            };
            auto upload = [&](Buffer& target, const void* data, size_t size) {
                void* mapped = target.map();
                check(mapped != nullptr, "Map queue input");
                if (size) {
                    std::memcpy(mapped, data, size);
                }
                target.flush();
                target.unmap();
            };
            auto read = [&](Buffer& target) {
                target.invalidate();
                void* mapped = target.map();
                check(mapped != nullptr, "Map queue output");
                std::vector<uint32_t> words(target.desc().size / 4);
                std::memcpy(words.data(), mapped, words.size() * 4);
                target.unmap();
                return words;
            };
            constexpr uint64_t generation = 0x0123456789abcdefull;
            const uint32_t programs = uint32_t(table.programs.size());
            uint32_t cases = 0, compared = 0;
            for (uint32_t count : {0u, 1u, 63u, 65u, 257u}) {
                std::vector<RayMaterialHitKey> hits(count);
                std::vector<uint32_t> expected(programs, 0);
                std::array<uint32_t, 4> expectedStatus{};
                for (uint32_t i = 0; i < count; ++i) {
                    auto& hit = hits[i];
                    hit = {i % 7, 0x80000000u + i * 7919u, uint32_t(generation), uint32_t(generation >> 32)};
                    if (i % 19 == 0) {
                        hit.materialIndex = UINT32_MAX;
                    }
                    else if (i % 23 == 0) {
                        ++hit.generationHi;
                    }
                    else if (i % 29 == 0) {
                        hit.materialIndex = 1000;
                    }
                    if (hit.materialIndex == UINT32_MAX) {
                        ++expectedStatus[0];
                    }
                    else if (hit.generationHi != uint32_t(generation >> 32)) {
                        ++expectedStatus[2];
                    }
                    else if (hit.materialIndex >= 7 || table.materialPrograms[hit.materialIndex] >= programs) {
                        ++expectedStatus[1];
                    }
                    else {
                        ++expected[table.materialPrograms[hit.materialIndex]];
                    }
                }
                auto hitBuffer = buffer(count * 16ull, MemoryLocation::HostUpload);
                auto mappings = buffer(table.materialPrograms.size() * 4, MemoryLocation::HostUpload);
                auto bins = buffer(programs * 16ull, MemoryLocation::HostReadback);
                auto indices = buffer(count * 4ull, MemoryLocation::HostReadback);
                auto cursors = buffer(programs * 4ull, MemoryLocation::Device);
                auto status = buffer(16, MemoryLocation::HostReadback);
                auto output = buffer(count * 48ull, MemoryLocation::HostReadback);
                auto visits = buffer(count * 4ull, MemoryLocation::HostReadback);
                upload(*hitBuffer, hits.data(), hits.size() * 16);
                upload(*mappings, table.materialPrograms.data(), table.materialPrograms.size() * 4);
                auto run = [&](bool queued, uint32_t capacity, uint32_t bounce) {
                    bench::GPUCommands gpu(*device->getQueue(QueueType::Graphics));
                    check(bool(gpu.initialize(*device)), "Commands");
                    ParameterWriter writer(*device, registry);
                    if (queued) {
                        check(bool(queue.classify(*gpu.commands, writer, *hitBuffer, *mappings, *bins, *indices,
                                                  *cursors, *status, count, 7, programs, capacity, generation)),
                              "Classify ray queue");
                    }
                    ProbeParameters params{writer.bufferSpan<RayMaterialHitKey>(hitBuffer.get()),
                                           writer.bufferSpan<uint32_t>(mappings.get()),
                                           writer.bufferSpan<RayMaterialBin>(bins.get()),
                                           writer.bufferSpan<uint32_t>(indices.get()),
                                           writer.bufferSpan<std::array<float, 4>>(output.get()),
                                           writer.bufferSpan<uint32_t>(visits.get()),
                                           count,
                                           programs,
                                           uint32_t(queued),
                                           uint32_t(generation),
                                           uint32_t(generation >> 32),
                                           bounce};
                    auto encoded = writer.encode(params, kProbeABI);
                    check(bool(encoded), "Encode probe");
                    const auto groups = std::max(1u, (count + 63) / 64);
                    check(bool(reset.dispatch(*gpu.commands, *encoded, groups)), "Reset outputs");
                    const std::array barriers{
                        BufferBarrierDesc{.buffer = output.get(),
                                          .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                                          .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}},
                        BufferBarrierDesc{.buffer = visits.get(),
                                          .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                                          .after = {PipelineStageBits::ComputeShader,
                                                    AccessBits::ShaderRead | AccessBits::ShaderWrite}}};
                    check(bool(gpu.commands->synchronize({.buffers = barriers})), "Probe barrier");
                    check(bool(execute.dispatch(*gpu.commands, *encoded, groups)), "Consume ray queue");
                    check(bool(gpu.submitAndWait()), "Submit queue");
                    return read(*output);
                };
                std::vector<uint32_t> firstBounce;
                for (uint32_t bounce : {1u, 4u}) {
                    auto reference = run(false, count, bounce);
                    auto actual = run(true, count, bounce);
                    check(actual == reference, "Queue ordering changed material eval/sample, path RNG or preparation");
                    auto actualBins = read(*bins), actualStatus = read(*status), actualVisits = read(*visits);
                    uint32_t offset = 0;
                    for (uint32_t p = 0; p < programs; ++p) {
                        check(actualBins[p * 4] == offset && actualBins[p * 4 + 1] == expected[p] &&
                                  actualBins[p * 4 + 2] == expected[p] && actualBins[p * 4 + 3] == 0,
                              "Queue bin prefix/count mismatch");
                        offset += expected[p];
                    }
                    check(std::equal(expectedStatus.begin(), expectedStatus.end(), actualStatus.begin()),
                          "Miss/invalid/stale diagnostics mismatch");
                    auto order = read(*indices);
                    std::vector<uint32_t> seen(count, 0);
                    for (uint32_t p = 0; p < programs; ++p) {
                        for (uint32_t j = 0; j < expected[p]; ++j) {
                            uint32_t index = order[actualBins[p * 4] + j];
                            check(index < count, "Queue index OOB");
                            check(table.materialPrograms[hits[index].materialIndex] == p && ++seen[index] == 1,
                                  "Wrong program or duplicate work");
                        }
                    }
                    for (uint32_t i = 0; i < count; ++i) {
                        check(actualVisits[i] == seen[i], "Ray evaluated more/less than once");
                        for (uint32_t c = 0; c < 12; ++c) {
                            if (c != 7) {
                                check(std::isfinite(std::bit_cast<float>(actual[i * 12 + c])),
                                      "Nonfinite ray material result");
                            }
                        }
                    }
                    if (bounce == 1) {
                        firstBounce = actual;
                    }
                    else if (count > 1) {
                        bool surfaceChanged = false, fiberChanged = false;
                        for (uint32_t i = 0; i < count; ++i) {
                            if (!seen[i]) { continue; }
                            // Compare scattering RGB only, excluding bounce/seed metadata.
                            const bool changed = actual[i*12] != firstBounce[i*12] ||
                                actual[i*12+1] != firstBounce[i*12+1] || actual[i*12+2] != firstBounce[i*12+2];
                            if (table.materialPrograms[hits[i].materialIndex] == 2) { fiberChanged |= changed; }
                            else { surfaceChanged |= changed; }
                        }
                        check(surfaceChanged && fiberChanged,
                            "Secondary footprint/wo did not change both Surface and Fiber scattering");
                    }
                    compared += offset;
                    ++cases;
                }
                // Capacity zero and a small queue must report every discarded hit.
                for (uint32_t capacity : {0u, std::min(count, 3u)}) {
                    run(true, capacity, 1);
                    auto actualBins = read(*bins), actualStatus = read(*status);
                    uint32_t total = 0, kept = 0, dropped = 0;
                    for (uint32_t p = 0; p < programs; ++p) {
                        total += expected[p];
                        kept += actualBins[p * 4 + 1];
                        dropped += actualBins[p * 4 + 3];
                        check(actualBins[p * 4] + actualBins[p * 4 + 1] <= capacity,
                              "Queue overflow wrote outside budget");
                    }
                    check(kept == std::min(total, capacity) && dropped == total - kept && actualStatus[3] == dropped,
                          "Silent ray queue truncation");
                    ++cases;
                }
            }
            // In-frame stale-generation retry: hits stamped with an older material
            // generation must be rejected without shading, then a full-frame retry
            // stamped with the refreshed generation must match fused output bit-exact.
            {
                constexpr uint32_t retryCount = 65u;
                std::vector<RayMaterialHitKey> retryHits(retryCount);
                for (uint32_t i = 0; i < retryCount; ++i) {
                    // Use materials 0..5 so all hits map to valid full-key programs 0..4.
                    retryHits[i] = {i % 6u, 0x90000000u + i * 7919u, uint32_t(generation), uint32_t(generation >> 32)};
                }
                auto hitBuffer = buffer(retryCount * 16ull, MemoryLocation::HostUpload);
                auto mappings = buffer(table.materialPrograms.size() * 4, MemoryLocation::HostUpload);
                auto bins = buffer(programs * 16ull, MemoryLocation::HostReadback);
                auto indices = buffer(retryCount * 4ull, MemoryLocation::HostReadback);
                auto cursors = buffer(programs * 4ull, MemoryLocation::Device);
                auto status = buffer(16, MemoryLocation::HostReadback);
                auto output = buffer(retryCount * 48ull, MemoryLocation::HostReadback);
                auto visits = buffer(retryCount * 4ull, MemoryLocation::HostReadback);
                upload(*mappings, table.materialPrograms.data(), table.materialPrograms.size() * 4);
                auto runForGeneration = [&](bool queued, uint64_t activeGeneration) {
                    bench::GPUCommands gpu(*device->getQueue(QueueType::Graphics));
                    check(bool(gpu.initialize(*device)), "Retry commands");
                    ParameterWriter writer(*device, registry);
                    if (queued) {
                        check(bool(queue.classify(*gpu.commands, writer, *hitBuffer, *mappings, *bins, *indices,
                                                  *cursors, *status, retryCount, 7, programs, retryCount,
                                                  activeGeneration)),
                              "Classify stale/retry queue");
                    }
                    ProbeParameters params{writer.bufferSpan<RayMaterialHitKey>(hitBuffer.get()),
                                           writer.bufferSpan<uint32_t>(mappings.get()),
                                           writer.bufferSpan<RayMaterialBin>(bins.get()),
                                           writer.bufferSpan<uint32_t>(indices.get()),
                                           writer.bufferSpan<std::array<float, 4>>(output.get()),
                                           writer.bufferSpan<uint32_t>(visits.get()),
                                           retryCount,
                                           programs,
                                           uint32_t(queued),
                                           uint32_t(activeGeneration),
                                           uint32_t(activeGeneration >> 32),
                                           2u};
                    auto encoded = writer.encode(params, kProbeABI);
                    check(bool(encoded), "Encode retry probe");
                    const auto groups = std::max(1u, (retryCount + 63u) / 64u);
                    check(bool(reset.dispatch(*gpu.commands, *encoded, groups)), "Reset retry outputs");
                    const std::array barriers{
                        BufferBarrierDesc{.buffer = output.get(),
                                          .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                                          .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite}},
                        BufferBarrierDesc{.buffer = visits.get(),
                                          .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                                          .after = {PipelineStageBits::ComputeShader,
                                                    AccessBits::ShaderRead | AccessBits::ShaderWrite}}};
                    check(bool(gpu.commands->synchronize({.buffers = barriers})), "Retry probe barrier");
                    check(bool(execute.dispatch(*gpu.commands, *encoded, groups)), "Execute retry probe");
                    check(bool(gpu.submitAndWait()), "Submit retry probe");
                    return read(*output);
                };
                for (uint64_t refreshedGeneration : {generation + 1ull, generation + (1ull << 32u)}) {
                    // Attempt 1: hits still carry the old generation -> every hit rejected as stale.
                    for (uint32_t i = 0; i < retryCount; ++i) {
                        retryHits[i].generationLo = uint32_t(generation);
                        retryHits[i].generationHi = uint32_t(generation >> 32);
                    }
                    upload(*hitBuffer, retryHits.data(), retryHits.size() * 16);
                    (void)runForGeneration(true, refreshedGeneration);
                    const auto staleBins = read(*bins);
                    const auto staleStatus = read(*status);
                    const auto staleVisits = read(*visits);
                    check(staleStatus[0] == 0u && staleStatus[1] == 0u &&
                              staleStatus[2] == retryCount && staleStatus[3] == 0u,
                          "In-frame stale generation did not diagnose all stale hits");
                    for (uint32_t p = 0; p < programs; ++p) {
                        check(staleBins[p * 4 + 1] == 0u && staleBins[p * 4 + 2] == 0u && staleBins[p * 4 + 3] == 0u,
                              "Stale hits must not enter any program bin");
                    }
                    for (uint32_t i = 0; i < retryCount; ++i) {
                        check(staleVisits[i] == 0u, "Stale hits must not be shaded before retry");
                    }
                    RayMaterialQueueFrameStatus staleFrame{};
                    staleFrame.misses = staleStatus[0];
                    staleFrame.invalid = staleStatus[1];
                    staleFrame.stale = staleStatus[2];
                    staleFrame.overflow = staleStatus[3];
                    staleFrame.capacity = retryCount;
                    staleFrame.firstErrorBounce = 1u;
                    staleFrame.executed = 1u;
                    std::string staleDiag;
                    const auto staleValidation = validateRayMaterialQueueStatus(staleFrame, refreshedGeneration, staleDiag);
                    check(!staleValidation && staleValidation.error() == Error::Failure &&
                              staleDiag.find("stale") != std::string::npos &&
                              staleDiag.find("retry") != std::string::npos,
                          "Frame status validator did not reject stale generation with retry diagnostic");

                    // Attempt 2: full-frame retry re-stamped with the refreshed generation succeeds bit-exact.
                    for (uint32_t i = 0; i < retryCount; ++i) {
                        retryHits[i].generationLo = uint32_t(refreshedGeneration);
                        retryHits[i].generationHi = uint32_t(refreshedGeneration >> 32);
                    }
                    upload(*hitBuffer, retryHits.data(), retryHits.size() * 16);
                    const auto retryReference = runForGeneration(false, refreshedGeneration);
                    const auto retryActual = runForGeneration(true, refreshedGeneration);
                    const auto retryStatus = read(*status);
                    const auto retryVisits = read(*visits);
                    check(retryStatus[0] == 0u && retryStatus[1] == 0u &&
                              retryStatus[2] == 0u && retryStatus[3] == 0u,
                          "Refreshed generation retry reported unexpected queue errors");
                    check(retryActual == retryReference,
                          "Refreshed generation retry output did not match fused reference bit-exact");
                    for (uint32_t i = 0; i < retryCount; ++i) {
                        check(retryVisits[i] == 1u, "Refreshed generation retry missed or duplicated a hit");
                    }
                    RayMaterialQueueFrameStatus okFrame{};
                    okFrame.capacity = retryCount;
                    okFrame.totalAccepted = retryCount;
                    okFrame.maxAttempted = retryCount;
                    okFrame.executed = 1u;
                    std::string okDiag;
                    check(bool(validateRayMaterialQueueStatus(okFrame, refreshedGeneration, okDiag)),
                          "Refreshed generation retry failed frame status validation");
                    ++cases;
                }
            }
            std::ofstream(context.outputDirectory / "RayMaterialMetrics.json") << nlohmann::json{
                {"queueCases", cases},
                {"evaluatedCompared", compared},
                {"programs", programs},
                {"bitwiseEqual", true},
                {"staleGenerationRetryPassed", true}}.dump(2);
            check(validationErrors == 0, "Ray material queue caused Vulkan validation errors");
            return RHITestResult::pass("Full-key Surface/Fiber bins, fresh ray contexts, path-owned RNG, queue/fused "
                                       "equality, miss/stale/invalid/overflow, in-frame stale retry and empty-tail cases");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(RayMaterialExecutionTest);

class RayMaterialQueueSceneRegressionTest final : public RHITest
{
public:
    RayMaterialQueueSceneRegressionTest()
    {
        name = "ray_material_queue_scene_parity_and_overflow";
        type = RHITestType::Rendering;
    }

    RHITestResult run(RHITestContext& context) override
    {
        using Json = nlohmann::json;
        try {
            std::string log;
            const auto check = [&](bool ok, const std::string& reason) {
                if (!ok) {
                    throw std::runtime_error(reason + (log.empty() ? "" : (": " + log)));
                }
            };

            // Verify default toggle state on ScenePathTracePass runtimeSettings().
            {
                auto pass = builtin_pass::createScenePathTracePass();
                check(pass != nullptr, "Create ScenePathTracePass");
                const auto settings = pass->runtimeSettings();
                const auto found = std::ranges::find_if(settings, [](const RenderGraphRuntimeSetting& setting) {
                    return setting.key == "rayMaterialQueue";
                });
                check(found != settings.end(), "ScenePathTracePass missing rayMaterialQueue runtime setting");
                check(found->type == RenderGraphRuntimeSettingType::Bool &&
                          found->defaultValue.is_boolean() && !found->defaultValue.get<bool>() &&
                          found->rebuildGraph,
                      "rayMaterialQueue must default to false and rebuild the graph");
            }

            // Build a multi-program scene combining built-in OpenPBR, custom SingleSlab,
            // and a behind-camera DualSlab secondary-only emitter so secondary hits exercise
            // multiple full MaterialProgramKey bins.
            const auto root = std::filesystem::absolute(context.outputDirectory / "ray_material_queue_scene");
            std::filesystem::create_directories(root);
            const auto writeFile = [&](const std::string& fileName, const auto& data,
                                       std::ios::openmode mode = std::ios::out) {
                std::ofstream output(root / fileName, mode);
                output.write(reinterpret_cast<const char*>(data.data()),
                             static_cast<std::streamsize>(data.size() * sizeof(data[0])));
                output.close();
                check(bool(output), "Write " + fileName);
            };

            const auto sourceDir = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/LookDev/OpenPbrDefault";
            std::ifstream gltfInput(sourceDir / "OpenPbrDefault.gltf");
            check(bool(gltfInput), "Open OpenPbrDefault.gltf");
            auto gltf = Json::parse(gltfInput);
            for (auto& buf : gltf["buffers"]) {
                const auto uri = buf["uri"].get<std::string>();
                std::filesystem::copy_file(sourceDir / uri, root / uri,
                                           std::filesystem::copy_options::overwrite_existing);
            }
            gltf["materials"].push_back(gltf["materials"][0]);
            gltf["materials"].push_back(gltf["materials"][0]);
            gltf["meshes"][1]["primitives"][0]["material"] = 1;
            // Behind-camera secondary-only emitter bounded in height so high-angle
            // direct sun rays reach the foreground geometry while secondary bounces
            // reflected toward +Z hit the bright DualSlab emitter.
            const std::array<float, 18> emitterVertices{
                -8.0f, -2.5f, 5.0f, -8.0f, 4.5f, 5.0f, 8.0f, 4.5f, 5.0f,
                -8.0f, -2.5f, 5.0f,  8.0f, 4.5f, 5.0f, 8.0f, -2.5f, 5.0f};
            writeFile("rmq_emitter.bin", emitterVertices, std::ios::binary);
            const auto bufIndex = gltf["buffers"].size();
            const auto viewIndex = gltf["bufferViews"].size();
            const auto accIndex = gltf["accessors"].size();
            gltf["buffers"].push_back({{"uri", "rmq_emitter.bin"}, {"byteLength", sizeof(emitterVertices)}});
            gltf["bufferViews"].push_back({{"buffer", bufIndex}, {"byteLength", sizeof(emitterVertices)}});
            gltf["accessors"].push_back({{"bufferView", viewIndex},
                                         {"componentType", 5126},
                                         {"count", 6},
                                         {"type", "VEC3"},
                                         {"min", {-8, -2.5, 5}},
                                         {"max", {8, 4.5, 5}}});
            gltf["meshes"].push_back({{"primitives", {{{"attributes", {{"POSITION", accIndex}}}, {"material", 2}}}}});
            gltf["nodes"].push_back({{"mesh", 2}, {"name", "Secondary-only Slab emitter"}});
            gltf["scenes"][0]["nodes"].push_back(gltf["nodes"].size() - 1);
            const auto scenePath = root / "RayMaterialQueueScene.gltf";
            writeFile(scenePath.filename().string(), gltf.dump(2));
            std::filesystem::remove(root / "RayMaterialQueueScene.metallic_scene.json");

            const Json parameter{{"op", "parameter"}, {"index", 0}};
            const Json singleSlab{{"op", "slab"}, {"reflectance", parameter}};
            const Json darkSlab{{"op", "slab"}, {"reflectance", 0}, {"opticalDepth", {{"op", "parameter"}, {"index", 1}}}};
            const Json layerSlab{{"op", "layer"}, {"a", darkSlab}, {"b", singleSlab}};
            material::MaterialAssetLibrary library(root);
            {
                auto def = material::defaultOpenPBRDefinition();
                def.implementation = "Slab.Surface";
                def.surfaceProgram = Json{{"version", 3},
                                          {"nodes", Json::object()},
                                          {"outputs", {{"emissive", {{"op", "parameter"}, {"index", 2}}}}},
                                          {"closure", singleSlab}}
                                         .dump();
                def.valueParameters = {{"0", {0.45, 0.35, 0.25, 0.0}}};
                writeFile("RMQSingle.materialdef", material::serializeMaterialDefinition(def));
                material::MaterialInstance inst;
                inst.definition = "asset://RMQSingle.materialdef";
                check(library.save("asset://RMQSingle.material", inst, log), "Save SingleSlab asset");
            }
            {
                auto def = material::defaultOpenPBRDefinition();
                def.implementation = "Slab.Surface";
                def.surfaceProgram = Json{{"version", 3},
                                          {"nodes", Json::object()},
                                          {"outputs", {{"emissive", {{"op", "parameter"}, {"index", 2}}}}},
                                          {"closure", layerSlab}}
                                         .dump();
                def.valueParameters = {{"0", {0.2, 0.2, 0.2, 0.0}}, {"2", {6.0, 4.0, 2.0, 0.0}}};
                writeFile("RMQEmitter.materialdef", material::serializeMaterialDefinition(def));
                material::MaterialInstance inst;
                inst.definition = "asset://RMQEmitter.materialdef";
                check(library.save("asset://RMQEmitter.material", inst, log), "Save DualSlab emitter asset");
            }

            scene::SceneDocument document;
            check(document.load(scenePath), "Load scene " + document.lastLoadResult().error);
            check(document.setMaterialAsset(1, "asset://RMQSingle.material", root, log), "Bind SingleSlab");
            check(document.setMaterialAsset(2, "asset://RMQEmitter.material", root, log), "Bind DualSlab emitter");
            check(document.save(log), "Save scene document");
            scene::SceneDocument reloaded;
            check(reloaded.load(document.documentPath()) && reloaded.documentWarning().empty(),
                  "Reload scene document");
            const auto valuePrograms = MaterialValueProgramSet::create(reloaded.materials(), log);
            check(bool(valuePrograms) && valuePrograms->programCount() == 2u,
                  "Expected OpenPBR + 2 custom Slab programs (3 distinct full-key programs)");

            std::atomic_uint validationErrors{0};
            const ValidationSink validationSink{
                [](void* pointer, const ValidationMessage& message) noexcept {
                    if (message.severity == ValidationSeverity::Error) {
                        ++*static_cast<std::atomic_uint*>(pointer);
                    }
                },
                &validationErrors};

            RenderGraphPreviewRenderer preview;
            preview.bindRuntimeScene(&reloaded);
            scene::EnvironmentSettings environment;
            environment.enabled = false;
            scene::LightingSettings lighting;
            lighting.autoExposure.enabled = false;
            environment::WorldEnvironment celestial;
            celestial.sun.enabled = true;
            celestial.sun.illuminance = 2.0f;
            // Unit direction from high overhead/front-right so shadow rays (-direction)
            // pass well above the behind-camera emitter quad (z=+5, y<=4.5).
            celestial.sun.direction = float3(-0.250188f, -0.960721f, -0.120090f);
            preview.setWorldEnvironment(celestial);
            preview.setEnvironment(environment);
            preview.setLighting(lighting);
            preview.setRawReadbackEnabled(true);
            check(bool(preview.subsystemHost()->configure<EnvironmentLightingSubsystem>(
                      {.initialDecodeTimeoutMilliseconds = 10000}, log)),
                  "Configure environment subsystem");
            check(bool(metallic::tests::initializeSharedPreview(preview, context.enableValidation, true, false, false,
                                                                validationSink)),
                  "Initialize RayMaterialQueue preview device");

            constexpr uint32_t width = 128u;
            constexpr uint32_t height = 128u;
            const Json camera{
                {"eye", {0.0, 1.0478609688580036, 3.6447348222404337}},
                {"center", {-0.05485051870346069, 1.0478609688580036, -0.06448951363563538}},
                {"up", {0.0, 1.0, 0.0}},
                {"fovDegrees", 60.0},
                {"projection", "perspective"},
                {"znear", 0.05},
                {"zfar", 100.0},
            };
            auto makeGraph = [&](bool enableQueue, uint32_t samples, uint32_t maxDepth,
                                 std::optional<uint32_t> capacityOverride = std::nullopt,
                                 const char* bsdf = "openpbr", const char* cacheMode = "off",
                                 const char* debugView = "final") {
                RenderGraph graph;
                auto* node = graph.addNode("ScenePathTracePass", "PathTrace");
                check(node != nullptr, "Add ScenePathTracePass node");
                node->properties = {
                    {"path", scenePath.string()},
                    {"camera", camera},
                    {"bsdf", bsdf},
                    {"cacheMode", cacheMode},
                    {"debugView", debugView},
                    {"samples", samples},
                    {"maxDepth", maxDepth},
                    {"accumulate", false},
                    {"outputLinear", true},
                    {"exportDenoiserGuides", false},
                    {"diagnosticSampleFrame", 0u},
                    {"rayMaterialQueue", enableQueue},
                };
                if (capacityOverride.has_value()) {
                    node->properties["rayMaterialQueueCapacity"] = *capacityOverride;
                }
                check(graph.markOutput("PathTrace.color"), "Mark PathTrace.color output");
                return graph;
            };

            // Settle streamed geometry cut so fused and queued renders traverse identical CLAS geometry.
            {
                auto warmupGraph = makeGraph(false, 1u, 1u, std::nullopt, "openpbr", "off", "geometryNormal");
                std::vector<uint32_t> previousPixels;
                uint32_t stableFrames = 0u;
                for (uint32_t frame = 0u; frame < 128u; ++frame) {
                    check(bool(preview.render(warmupGraph, width, height, "PathTrace.color")),
                          "Geometry warmup failed: " + preview.lastLog());
                    const auto* streamer = preview.subsystemHost()->get<StreamerSubsystem>();
                    const auto readiness = streamer ? streamer->sceneReadiness() : StreamSceneReadiness{};
                    stableFrames = (readiness.ready && previousPixels == preview.pixels()) ? (stableFrames + 1u) : 0u;
                    previousPixels = preview.pixels();
                    if (frame >= 15u && stableFrames >= 6u) {
                        break;
                    }
                }
            }

            const auto hdrStats = [&](const std::vector<std::byte>& bytes) {
                check(preview.readbackFormat() == Format::RGBA32Sfloat && bytes.size() == width * height * 16u,
                      "Expected full RGBA32Sfloat HDR readback");
                double rgbEnergy = 0.0;
                for (size_t offset = 0; offset < bytes.size(); offset += 4) {
                    float value = 0.0f;
                    std::memcpy(&value, bytes.data() + offset, 4);
                    check(std::isfinite(value), "Non-finite HDR output");
                    if ((offset / 4) % 4 != 3) {
                        rgbEnergy += std::abs(double(value));
                    }
                }
                return rgbEnergy;
            };

            // AC1: Bit-exact HDR parity across multi-sample multi-bounce, 1-spp multi-bounce, and depth-1.
            std::vector<std::byte> fusedDepth1Bytes;
            std::vector<std::byte> fused1sppDepth3Bytes;
            std::vector<std::byte> fused4sppDepth3Bytes;
            for (const auto& [samples, maxDepth] : std::array<std::pair<uint32_t, uint32_t>, 3>{{{1u, 1u}, {1u, 3u}, {4u, 3u}}}) {
                auto fusedGraph = makeGraph(false, samples, maxDepth);
                check(bool(preview.render(fusedGraph, width, height, "PathTrace.color")),
                      "Fused render failed: " + preview.lastLog());
                const std::vector<std::byte> fusedBytes = preview.readbackBytes();
                const double fusedEnergy = hdrStats(fusedBytes);
                check(fusedEnergy > 1.0, "Fused render produced unexpectedly dark image");

                auto queueGraph = makeGraph(true, samples, maxDepth);
                check(bool(preview.render(queueGraph, width, height, "PathTrace.color")),
                      "RayMaterialQueue render failed: " + preview.lastLog());
                const std::vector<std::byte> queueBytes = preview.readbackBytes();
                (void)hdrStats(queueBytes);
                check(queueBytes == fusedBytes,
                      "RayMaterialQueue HDR output diverged from fused reference (samples=" +
                          std::to_string(samples) + ", maxDepth=" + std::to_string(maxDepth) + ")");

                if (samples == 1u && maxDepth == 1u) {
                    fusedDepth1Bytes = fusedBytes;
                } else if (samples == 1u && maxDepth == 3u) {
                    fused1sppDepth3Bytes = fusedBytes;
                } else if (samples == 4u && maxDepth == 3u) {
                    fused4sppDepth3Bytes = fusedBytes;
                }
            }
            check(fused1sppDepth3Bytes != fusedDepth1Bytes && fused4sppDepth3Bytes != fusedDepth1Bytes,
                  "Secondary bounces did not contribute radiance; RayMaterialQueue secondary shading was not exercised");

            // AC2: Forced small capacity must fail immediately with an explicit overflow diagnostic
            // and refuse to emit a silent partial frame.
            for (uint32_t tinyCapacity : {8u, 0u}) {
                auto overflowGraph = makeGraph(true, 1u, 3u, tinyCapacity);
                const Result<> overflowResult = preview.render(overflowGraph, width, height, "PathTrace.color");
                check(!overflowResult && overflowResult.error() == Error::OutOfMemory,
                      "Forced RayMaterialQueue capacity=" + std::to_string(tinyCapacity) +
                          " did not fail with Error::OutOfMemory");
                check(preview.lastLog().find("overflow") != std::string::npos &&
                          preview.lastLog().find("capacity=" + std::to_string(tinyCapacity)) != std::string::npos,
                      "Missing explicit overflow diagnostic in lastLog: " + preview.lastLog());
                check(preview.readbackBytes().empty() && preview.pixels().empty(),
                      "Overflowed RayMaterialQueue frame emitted partial pixels/readback");
            }

            // Recovery after restoring full capacity must succeed bit-exact on the next frame.
            {
                auto recoveryGraph = makeGraph(true, 1u, 3u);
                check(bool(preview.render(recoveryGraph, width, height, "PathTrace.color")),
                      "RayMaterialQueue recovery render failed after overflow: " + preview.lastLog());
                check(preview.readbackBytes() == fused1sppDepth3Bytes,
                      "RayMaterialQueue recovery render did not match fused reference bit-exact");
            }

            // Unsupported configuration combinations must be rejected cleanly.
            {
                auto badBsdfGraph = makeGraph(true, 1u, 3u, std::nullopt, "standard", "off");
                const Result<> badBsdf = preview.render(badBsdfGraph, width, height, "PathTrace.color");
                check(!badBsdf && badBsdf.error() == Error::Unsupported,
                      "rayMaterialQueue accepted unsupported bsdf=standard");

                auto badCacheGraph = makeGraph(true, 1u, 3u, std::nullopt, "openpbr", "sharc");
                const Result<> badCache = preview.render(badCacheGraph, width, height, "PathTrace.color");
                check(!badCache && badCache.error() == Error::Unsupported,
                      "rayMaterialQueue accepted unsupported cacheMode=sharc");
            }

            check(validationErrors == 0u,
                  "RayMaterialQueue production consumer produced Vulkan validation errors");
            return RHITestResult::pass(
                "Production RayMaterialQueue consumer: default off, bit-exact OpenPBR+Slab HDR parity "
                "(1spp d1/d3, 4spp d3), forced capacity overflow fails with explicit diagnostic, clean recovery, 0 VUIDs");
        }
        catch (const std::exception& e) {
            return RHITestResult::fail(e.what());
        }
    }
};
METALLIC_REGISTER_RHI_TEST(RayMaterialQueueSceneRegressionTest);
} // namespace ray_material_tests
} // namespace
} // namespace metallic::tests
