#include "Runtime/Render/Streamer/UploadStreamer.h"
#include "Runtime/Environment/WorldEnvironment.h"
#include "Runtime/Render/Core/ResourceSynchronization.h"
#include "Runtime/Render/RenderGraph/NRDRuntime.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Denoising/NRDPlan.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/ScreenSpaceShadows.h"
#include "Runtime/Render/Streamer/SceneResourceManager.h"
#include "Runtime/Render/Streamer/TextureStreamingResources.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/SceneDocument.h"
#include "Runtime/Render/Core/ColorSpace.h"
#include "Runtime/Render/Core/OpenEXRColor.h"
#include "Runtime/Render/RenderSample.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/Subsystem/EnvironmentLightingSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Task/TaskSystem.h"
#include <fstream>
#include <iostream>
#include <limits>
#include <span>

#include <gtest/gtest.h>
#include <SDL3/SDL.h>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <atomic>

namespace metallic::tests {
namespace {
namespace rd = render::denoising;

rd::CommonSettings commonSettings(uint16_t width = 63, uint16_t height = 37)
{
    rd::CommonSettings settings;
    const float identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
    const float projection[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1.001f, 1, 0, 0, -0.1001f, 0};
    std::memcpy(settings.worldToViewMatrix, identity, sizeof(identity));
    std::memcpy(settings.worldToViewMatrixPrev, identity, sizeof(identity));
    std::memcpy(settings.viewToClipMatrix, projection, sizeof(projection));
    std::memcpy(settings.viewToClipMatrixPrev, projection, sizeof(projection));
    for (auto* size : {settings.resourceSize, settings.resourceSizePrev, settings.rectSize, settings.rectSizePrev}) {
        size[0] = width;
        size[1] = height;
    }
    settings.timeDeltaBetweenFrames = 1000.0f / 60.0f;
    return settings;
}

TEST(NRDPlan, ShadowLightUsesStableSourceSlots)
{
    scene::LightingSettings lighting;
    lighting.lights.resize(2);
    lighting.lights[0].enabled = false;
    lighting.lights[1].properties.type = "point";
    environment::WorldEnvironment world;
    world.sun.enabled = true;
    world.sun.illuminance = 1000.0f;
    world.moon.enabled = true;
    world.moon.illuminance = 1.0f;
    auto lights = render::buildScreenSpaceShadowLightRecords(nullptr, lighting, world.snapshot());
    ASSERT_EQ(lights.size(), 4u);
    EXPECT_FALSE(lights[2].enabled);
    EXPECT_TRUE(lights[0].isCelestial);
    EXPECT_TRUE(lights[1].isCelestial);
    EXPECT_EQ(lights[0].sourceIndex, 0u);
    EXPECT_EQ(lights[1].sourceIndex, 1u);
    EXPECT_EQ(render::selectScreenSpaceShadowLight(lights, -1), 0u);
    EXPECT_EQ(render::selectScreenSpaceShadowLight(lights, 2), 0u);
    EXPECT_EQ(render::selectScreenSpaceShadowLight(lights, 1), 1u);
    EXPECT_EQ(render::selectScreenSpaceShadowLight(lights, 3), 3u);
    EXPECT_EQ(render::selectScreenSpaceShadowLight(lights, 0), 0u);
    EXPECT_EQ(render::selectScreenSpaceShadowLight(lights, 1412), 0u);
    lighting.lights[0].enabled = true;
    lights = render::buildScreenSpaceShadowLightRecords(nullptr, lighting, world.snapshot());
    EXPECT_EQ(render::selectScreenSpaceShadowLight(lights, -1), 0u) << "Enabling locals changed the sun slot";
    world.sun.enabled = false;
    lights = render::buildScreenSpaceShadowLightRecords(nullptr, lighting, world.snapshot());
    EXPECT_EQ(render::selectScreenSpaceShadowLight(lights, -1), 1u) << "Disabling Sun changed the Moon slot";
    world.moon.enabled = false;
    lights = render::buildScreenSpaceShadowLightRecords(nullptr, lighting, world.snapshot());
    EXPECT_EQ(render::selectScreenSpaceShadowLight(lights, -1), 2u);
    for (auto& light : lighting.lights) { light.enabled = false; }
    lights = render::buildScreenSpaceShadowLightRecords(nullptr, lighting, world.snapshot());
    EXPECT_EQ(render::selectScreenSpaceShadowLight(lights, -1), UINT32_MAX);
}

TEST(NRDPlan, CelestialGPURecordsPreserveIlluminanceAndFixedSlots)
{
    environment::WorldEnvironment world;
    world.sun = {.direction = float3(0.0f, -2.0f, 0.0f), .color = float3(0.9f, 0.5f, 0.2f),
        .illuminance = 120000.0f, .angularRadius = 0.01f, .enabled = true};
    const auto snapshot = world.snapshot();
    const auto records = render::buildCelestialLightRecords(snapshot);
    EXPECT_EQ(records.size(), 2u);
    EXPECT_EQ(records[0].flags, render::kGPUCelestialLightEnabled | render::kGPUCelestialLightCastsShadow);
    EXPECT_EQ(records[1].flags, 0u);
    EXPECT_FLOAT_EQ(records[0].direction[1], -1.0f);
    const auto color = render::color::fromLinearRec709({0.9f, 0.5f, 0.2f});
    const double projectedSolidAngle = std::acos(-1.0) * std::pow(std::sin(0.01), 2);
    for (size_t channel = 0; channel < 3; ++channel) {
        EXPECT_FLOAT_EQ(records[0].irradiance[channel], color[channel] * 120000.0f);
        EXPECT_NEAR(records[0].diskRadiance[channel] * projectedSolidAngle,
            records[0].irradiance[channel], 0.02);
    }
    world.sun.enabled = false;
    world.moon = snapshot.celestial[0];
    const auto moon = render::buildCelestialLightRecords(world.snapshot());
    EXPECT_EQ(moon[0].flags, 0u);
    EXPECT_EQ(moon[1].flags, records[0].flags);
    EXPECT_EQ(render::buildCelestialLightRecords(snapshot)[0].flags, records[0].flags);
}

TEST(NRDPlan, LegacyDirectionalSourcesNeverEnterLocalResources)
{
    scene::RenderLight imported;
    imported.type = "directional";
    scene::PunctualLight legacy;
    legacy.properties.type = "directional";
    scene::PunctualLight local;
    const std::array importedLights{imported};
    const std::array virtualLights{legacy, local};
    const auto records = render::buildSceneLightRecords(importedLights, virtualLights);
    ASSERT_EQ(records.size(), 1u);
    EXPECT_EQ(records[0].sourceVirtualLightIndex, 1);
    EXPECT_EQ(records[0].gpu.directionType[3], 1.0f);
    legacy.enabled = false;
    EXPECT_TRUE(render::buildSceneLightRecords(importedLights, std::span(&legacy, 1)).empty());
}

TEST(NRDPlan, CelestialResolverPreservesSceneOwnershipAndExplicitOverrides)
{
    scene::SceneDocument first;
    scene::SceneDocument second;
    environment::WorldEnvironment firstEnvironment;
    firstEnvironment.sun = {.illuminance = 1000.0f, .enabled = true};
    environment::WorldEnvironment secondEnvironment;
    secondEnvironment.moon = {.illuminance = 2.0f, .enabled = true};
    ASSERT_TRUE(first.setWorldEnvironment(firstEnvironment));
    ASSERT_TRUE(second.setWorldEnvironment(secondEnvironment));
    const auto detached = first.environmentSnapshot();

    render::RenderWorld world;
    world.setScene(&first);
    EXPECT_FALSE(world.hasWorldEnvironmentOverride());
    EXPECT_EQ(render::resolveWorldEnvironment(&first, &world).celestial, detached.celestial);
    auto edited = firstEnvironment;
    edited.sun.illuminance = 2000.0f;
    ASSERT_TRUE(world.setWorldEnvironment(edited));
    EXPECT_EQ(render::resolveWorldEnvironment(&first, &world).celestial, edited.snapshot().celestial);
    EXPECT_EQ(render::resolveWorldEnvironment(&second, &world).celestial, second.environmentSnapshot().celestial);
    EXPECT_EQ(first.environmentSnapshot().celestial, detached.celestial);
    EXPECT_EQ(detached.celestial[0].illuminance, 1000.0f);

    render::RenderWorld unbound;
    EXPECT_FALSE(unbound.hasWorldEnvironmentOverride());
    EXPECT_EQ(render::resolveWorldEnvironment(&first, &unbound).celestial, first.environmentSnapshot().celestial);
    const auto revision = unbound.lightingRevision();
    const auto contentRevision = unbound.sceneContentRevision();
    // Even equal all-disabled data changes the resolver from inheritance to an
    // explicit override, so the next frame must discard the inherited history.
    ASSERT_TRUE(unbound.setWorldEnvironment({}));
    EXPECT_TRUE(unbound.hasWorldEnvironmentOverride());
    EXPECT_GT(unbound.lightingRevision(), revision);
    EXPECT_EQ(unbound.sceneContentRevision(), contentRevision);
    const auto changes = unbound.consumeChanges();
    EXPECT_TRUE(render::hasRenderChange(changes, render::RenderChangeBits::Lighting));
    EXPECT_TRUE(render::hasRenderChange(changes, render::RenderChangeBits::InvalidateTemporalHistory));
    const auto suppressed = render::resolveWorldEnvironment(&first, &unbound);
    EXPECT_FALSE(suppressed.celestial[0].enabled);
    EXPECT_FALSE(suppressed.celestial[1].enabled);
    EXPECT_EQ(render::buildCelestialLightRecords(suppressed)[0].flags, 0u);
    EXPECT_FALSE(unbound.setWorldEnvironment({}));
    EXPECT_EQ(unbound.consumeChanges(), render::RenderChangeBits::None);

    unbound.setScene(&second);
    EXPECT_FALSE(unbound.hasWorldEnvironmentOverride());
    EXPECT_EQ(render::resolveWorldEnvironment(&first, &unbound).celestial, first.environmentSnapshot().celestial);
    EXPECT_EQ(render::resolveWorldEnvironment(&second, &unbound).celestial, second.environmentSnapshot().celestial);
    EXPECT_EQ(render::resolveWorldEnvironment(&second, nullptr).celestial, second.environmentSnapshot().celestial);
    EXPECT_EQ(render::resolveWorldEnvironment(nullptr, &unbound).celestial, unbound.environmentSnapshot().celestial);
}

TEST(NRDPlan, HistoryCountersAndPassSchedule)
{
    rd::NRDPlan plan;
    auto settings = commonSettings();
    ASSERT_TRUE(plan.beginFrame(settings));
    auto reference = plan.schedule(2);
    ASSERT_EQ(reference.size(), 2u);
    EXPECT_FLOAT_EQ(*reinterpret_cast<const float*>(reference[0].constantBufferData), 1.0f);
    reference = plan.schedule(3);
    EXPECT_FLOAT_EQ(*reinterpret_cast<const float*>(reference[0].constantBufferData), 1.0f);
    ++settings.frameIndex;
    ASSERT_TRUE(plan.beginFrame(settings));
    reference = plan.schedule(2);
    EXPECT_FLOAT_EQ(*reinterpret_cast<const float*>(reference[0].constantBufferData), 0.5f);
    reference = plan.schedule(3);
    EXPECT_FLOAT_EQ(*reinterpret_cast<const float*>(reference[0].constantBufferData), 0.5f);
    auto reblur = plan.schedule(0);
    ASSERT_GE(reblur.size(), 6u);
    EXPECT_NE(std::string_view(reblur.front().name).find("Classify"), std::string_view::npos);
    rd::RelaxSettings relax;
    relax.atrousIterationNum = 8;
    plan.setRelaxSettings(relax);
    settings.enableValidation = true;
    settings.isHistoryConfidenceAvailable = true;
    ASSERT_TRUE(plan.beginFrame(settings));
    auto stages = plan.schedule(1);
    uint32_t atrous = 0;
    for (const auto& stage : stages) {
        EXPECT_GT(stage.gridWidth, 0);
        EXPECT_GT(stage.gridHeight, 0);
        EXPECT_EQ(reinterpret_cast<uintptr_t>(stage.constantBufferData) % 16, 0u);
        if (plan.pipelines()[stage.pipelineIndex].shaderName.starts_with("RELAX_Atrous"))
            ++atrous;
        for (uint32_t i = 0; i < stage.resourcesNum; ++i) {
            const auto& resource = stage.resources[i];
            if (resource.type == rd::ResourceType::PERMANENT_POOL)
                EXPECT_LT(resource.indexInPool, plan.permanentPool().size());
            if (resource.type == rd::ResourceType::TRANSIENT_POOL)
                EXPECT_LT(resource.indexInPool, plan.transientPool().size());
        }
    }
    EXPECT_EQ(atrous, 8u);
    EXPECT_NE(std::string_view(stages.back().name).find("Validation"), std::string_view::npos);
    settings.accumulationMode = rd::AccumulationMode::CLEAR_AND_RESTART;
    ASSERT_TRUE(plan.beginFrame(settings));
    reference = plan.schedule(2);
    EXPECT_FLOAT_EQ(*reinterpret_cast<const float*>(reference[0].constantBufferData), 1.0f);
}

TEST(NRDShaders, EverySupportedPermutationUsesNativeHandles)
{
    rd::NRDPlan plan;
    for (const auto& pipeline : plan.pipelines()) {
        SCOPED_TRACE(pipeline.shaderName);
        std::vector<render::SlangMacroDefine> defines;
        for (const auto& define : pipeline.defines)
            defines.push_back({define.name, define.value});
        const char* includes[] = {PROJECT_SOURCE_DIR "/External/MathLib"};
        render::ShaderCompileResult compiled;
        ASSERT_TRUE(
            render::compileSlangShaderToSpirv({
                .moduleName = pipeline.shaderName.c_str(),
                .entryPointName = "main",
                .searchPath = PROJECT_SOURCE_DIR "/Shaders/Interop/Denoising/NRD",
                .additionalSearchPaths = {includes, 1},
                .macroDefines = defines,
            }, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); }))
            << compiled.diagnostics;
        // Slang lowers DescriptorHandle to runtime heap arrays at set 0,
        // bindings 0 (samplers) and 2 (resources), which the RHI maps once.
        // A per-resource binding or a non-array descriptor is a regression.
        std::unordered_map<uint32_t, uint32_t> pointees, variables;
        std::unordered_set<uint32_t> arrays;
        std::vector<uint32_t> boundVariables;
        for (size_t i = 5; i < compiled.spirv.size();) {
            const uint32_t length = compiled.spirv[i] >> 16;
            ASSERT_GT(length, 0u);
            ASSERT_LE(i + length, compiled.spirv.size());
            const uint32_t opcode = compiled.spirv[i] & 0xffffu;
            if (opcode == 32)
                pointees[compiled.spirv[i + 1]] = compiled.spirv[i + 3];
            if (opcode == 59)
                variables[compiled.spirv[i + 2]] = compiled.spirv[i + 1];
            if (opcode == 29)
                arrays.insert(compiled.spirv[i + 1]);
            if (opcode == 71 && length >= 4) {
                if (compiled.spirv[i + 2] == 33u) {
                    EXPECT_TRUE(compiled.spirv[i + 3] == 0u || compiled.spirv[i + 3] == 2u);
                    boundVariables.push_back(compiled.spirv[i + 1]);
                }
                if (compiled.spirv[i + 2] == 34u)
                    EXPECT_EQ(compiled.spirv[i + 3], 0u);
            }
            i += length;
        }
        for (uint32_t variable : boundVariables)
            EXPECT_TRUE(arrays.contains(pointees[variables[variable]]));
    }
}

TEST(NRDPlan, RejectsInvalidImageAndProjectionData)
{
    rd::NRDPlan plan;
    auto settings = commonSettings();
    settings.rectSize[0] = settings.resourceSize[0] + 1;
    EXPECT_FALSE(plan.beginFrame(settings));
    settings = commonSettings();
    settings.resourceSize[0] = 0;
    EXPECT_FALSE(plan.beginFrame(settings));
    settings = commonSettings();
    settings.viewToClipMatrix[0] = 0;
    EXPECT_FALSE(plan.beginFrame(settings));
    settings = commonSettings();
    EXPECT_TRUE(plan.beginFrame(settings));
}

void require(render::Result<> result)
{
    if (!result)
        throw std::runtime_error(render::resultToString(result));
}

class NRDGPU : public ::testing::Test {
protected:
    virtual bool requiresRayQueries() const { return false; }

    void SetUp() override
    {
        ASSERT_TRUE(video.ready) << SDL_GetError();
        const auto result = render::createDevice({.applicationName = "Metallic native NRD tests",
             .enableValidation = true,
             .enableBindlessDescriptorHeap = true,
             .enableRayTracingAccelerationStructure = requiresRayQueries(),
             .enableRayQuery = requiresRayQueries(),
             .enableClusterAccelerationStructure = requiresRayQueries(),
             .validationSink = {.callback =
                                    [](void* context, const render::ValidationMessage& message) noexcept {
                                        // GENERAL loader registration errors are logged separately from API validation.
                                        if ((message.severity == render::ValidationSeverity::Warning || message.severity == render::ValidationSeverity::Error) && render::hasFlag(message.type, render::ValidationCategory::Validation))
                                            static_cast<std::atomic<uint32_t>*>(context)->fetch_add(1);
                                    },
                                .context = &validationErrors}}).transform([&](auto rhiValue) { device = std::move(rhiValue); });
        if (render::hasError(result, render::Error::Unsupported))
            GTEST_SKIP() << "Bindless descriptor heaps unavailable";
        require(result);
        queue = device->getQueue(render::QueueType::Graphics);
        require(device->createCommandPool(*queue).transform([&](auto rhiValue) { commands = std::move(rhiValue); }));
        require(commands->createCommandBuffer().transform([&](auto rhiValue) { command = std::move(rhiValue); }));
        require(createStreamer(*device, {.constantBufferSize = 1024 * 1024}).transform([&](auto rhiValue) { streamer = std::move(rhiValue); }));
        require(device->createBuffer({.size = 63 * 37 * 16,
                                      .usage = render::BufferUsageBits::TransferDestination,
                                      .memoryLocation = render::MemoryLocation::HostReadback}).transform([&](auto rhiValue) { readback = std::move(rhiValue); }));
        createTextures(63, 37);
    }

    void createTextures(uint16_t width, uint16_t height)
    {
        w = width;
        h = height;
        runtime.clear();
        textures.clear();
        views.clear();
        pool = {};
        for (uint32_t i = 0; i < static_cast<uint32_t>(rd::ResourceType::TRANSIENT_POOL); ++i) {
            const auto resource = static_cast<rd::ResourceType>(i);
            render::Format format = render::Format::RGBA32Sfloat;
            if (resource == rd::ResourceType::IN_NORMAL_ROUGHNESS)
                format = render::nrdNormalRoughnessFormat();
            if (resource == rd::ResourceType::IN_VIEWZ || resource == rd::ResourceType::IN_DIFF_CONFIDENCE ||
                resource == rd::ResourceType::IN_SPEC_CONFIDENCE ||
                resource == rd::ResourceType::IN_DISOCCLUSION_THRESHOLD_MIX ||
                resource == rd::ResourceType::IN_PENUMBRA || resource == rd::ResourceType::OUT_SHADOW_TRANSLUCENCY)
                format = render::Format::R32Sfloat;
            std::unique_ptr<render::Texture> texture;
            require(device->createTexture({.usage = render::TextureUsageBits::Sampled | render::TextureUsageBits::Storage |
                          render::TextureUsageBits::TransferDestination | render::TextureUsageBits::TransferSource,
                 .format = format,
                 .width = width,
                 .height = height}).transform([&](auto rhiValue) { texture = std::move(rhiValue); }));
            std::unique_ptr<render::TextureView> view;
            require(device->createTextureView(*texture, {.format = format}).transform([&](auto rhiValue) { view = std::move(rhiValue); }));
            pool[i] = {texture.get(), view.get()};
            textures.push_back(std::move(texture));
            views.push_back(std::move(view));
        }
        std::string log;
        require(runtime.initialize(*device, width, height, pool, log));
        initialized = false;
        frameIndex = 0;
    }

    void TearDown() override
    {
        EXPECT_EQ(validationErrors.load(), 0u) << "Vulkan validation reported warnings or errors";
    }

    // Constant, positive radiance over a flat surface is invariant under the
    // spatial filter. Distinct diffuse/specular values catch descriptor aliasing.
    std::array<float, 2> frame(render::NRDDenoiserMode mode, float diffuse, float specular, bool reset = false,
                               bool confidence = true, bool discard = false, bool retireRuntime = false)
    {
        require(recording.begin(frameIndex));
        require(command->begin(recording.submissionContext()));
        for (size_t i = 0; i < textures.size(); ++i) {
            render::TextureBarrierDesc barrier{
                .texture = textures[i].get(),
                .oldLayout = metallic::render::textureLayoutForResourceState(initialized ? render::ResourceState::General
                                                                     : render::ResourceState::Undefined),
                .newLayout = render::TextureLayout::TransferDestination,
                .before = metallic::render::resourceSyncScope(initialized ? render::ResourceState::General
                                                                     : render::ResourceState::Undefined, metallic::render::PipelineStageBits::AllCommands),
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
            };
            if (auto commandResult = command->synchronize({.textures = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
            render::ColorValue value{0, 0, 0, 0};
            const auto resource = static_cast<rd::ResourceType>(i);
            if (resource == rd::ResourceType::IN_DIFF_RADIANCE_HITDIST)
                value = {diffuse, diffuse, diffuse, 0.5f};
            if (resource == rd::ResourceType::IN_SPEC_RADIANCE_HITDIST)
                value = {specular, specular, specular, 0.5f};
            if (resource == rd::ResourceType::IN_NORMAL_ROUGHNESS)
                value = {0.5f, 0.5f, 0.25f, 0.0f};
            if (resource == rd::ResourceType::IN_VIEWZ)
                value = {2, 0, 0, 0};
            if (resource == rd::ResourceType::IN_DIFF_CONFIDENCE || resource == rd::ResourceType::IN_SPEC_CONFIDENCE)
                value = {1, 0, 0, 0};
            if (resource == rd::ResourceType::IN_PENUMBRA)
                value = {diffuse, 0, 0, 0};
            if (auto commandResult = command->clearColorTexture(*textures[i], render::TextureLayout::TransferDestination, value); !commandResult) { throw std::runtime_error(std::string("clearColorTexture failed: ") + metallic::render::resultToString(commandResult)); }
            barrier.oldLayout = render::TextureLayout::TransferDestination; barrier.before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite};
            barrier.newLayout = render::TextureLayout::General; barrier.after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite};
            if (auto commandResult = command->synchronize({.textures = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
        }
        auto settings = commonSettings(w, h);
        settings.frameIndex = frameIndex++;
        settings.isHistoryConfidenceAvailable = confidence;
        settings.isBaseColorMetalnessAvailable = true;
        settings.enableValidation = true;
        if (reset)
            settings.accumulationMode = rd::AccumulationMode::CLEAR_AND_RESTART;
        require(runtime.setCommonSettings(settings));
        if (mode == render::NRDDenoiserMode::Reference) {
            for (uint32_t i = 0; i < 2; ++i) {
                auto input = pool[static_cast<size_t>(i ? rd::ResourceType::IN_SPEC_RADIANCE_HITDIST
                                                        : rd::ResourceType::IN_DIFF_RADIANCE_HITDIST)];
                auto output = pool[static_cast<size_t>(i ? rd::ResourceType::OUT_SPEC_RADIANCE_HITDIST
                                                         : rd::ResourceType::OUT_DIFF_RADIANCE_HITDIST)];
                runtime.setUserPoolTexture(rd::ResourceType::IN_SIGNAL, *input.texture, *input.view);
                runtime.setUserPoolTexture(rd::ResourceType::OUT_SIGNAL, *output.texture, *output.view);
                require(runtime.denoiseReference(i != 0, *command));
            }
        } else {
            require(runtime.denoise(mode, *command));
        }
        std::array<float, 2> values{};
        for (uint32_t i = 0; i < 2; ++i) {
            auto output = pool[static_cast<size_t>(mode == render::NRDDenoiserMode::Sigma
                ? rd::ResourceType::OUT_SHADOW_TRANSLUCENCY : (i ? rd::ResourceType::OUT_SPEC_RADIANCE_HITDIST
                : rd::ResourceType::OUT_DIFF_RADIANCE_HITDIST))];
            render::TextureBarrierDesc barrier{
                .texture = output.texture,
                .oldLayout = render::TextureLayout::General,
                .newLayout = render::TextureLayout::TransferSource,
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
            };
            if (auto commandResult = command->synchronize({.textures = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
            if (auto commandResult = (readback.get())->slice({i * 16}).and_then([&](const auto& bufferSlice) { return command->copyTextureToBuffer({.texture = output.texture,
                                          .buffer = bufferSlice,
                                          .textureOffsetX = w / 2,
                                          .textureOffsetY = h / 2,
                                          .width = 1,
                                          .height = 1,
                                          .depth = 1}); }); !commandResult) { throw std::runtime_error(std::string("copyTextureToBuffer failed: ") + metallic::render::resultToString(commandResult)); }
            barrier.oldLayout = render::TextureLayout::TransferSource; barrier.before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead};
            barrier.newLayout = render::TextureLayout::General; barrier.after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite};
            if (auto commandResult = command->synchronize({.textures = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
        }
        require(command->end());
        if (retireRuntime) { runtime.clear(); }
        if (discard) {
            recording.cancel();
            command.reset();
            require(commands->createCommandBuffer().transform([&](auto rhiValue) { command = std::move(rhiValue); }));
        } else {
            render::CommandBuffer* list[] = {command.get()};
            render::QueueSubmissionTracker tracker;
            require(tracker.initialize(*device, *queue));
            require(tracker.submit({.commandBuffers = {list, 1}}, recording));
            require(queue->waitIdle());
            initialized = true;
            readback->invalidate();
            const auto* pixels = static_cast<const float*>(readback->map());
            values = {pixels[0], pixels[4]};
            readback->unmap();
        }
        streamer->endFrame();
        return values;
    }

    std::array<std::array<float, 3>, 2> frameRGB(
        render::NRDDenoiserMode mode,
        std::array<float, 3> diffuseRGB,
        std::array<float, 3> specularRGB,
        bool reset = false,
        bool confidence = true)
    {
        auto toYCoCg = [](const std::array<float, 3>& rgb) -> std::array<float, 3> {
            return {
                0.25f * rgb[0] + 0.5f * rgb[1] + 0.25f * rgb[2],
                0.5f * rgb[0] - 0.5f * rgb[2],
                -0.25f * rgb[0] + 0.5f * rgb[1] - 0.25f * rgb[2],
            };
        };
        auto fromYCoCg = [](const std::array<float, 3>& ycocg) -> std::array<float, 3> {
            const float t = ycocg[0] - ycocg[2];
            return {
                std::max(t + ycocg[1], 0.0f),
                std::max(ycocg[0] + ycocg[2], 0.0f),
                std::max(t - ycocg[1], 0.0f),
            };
        };
        const auto inDiffuse = mode == render::NRDDenoiserMode::Reblur ? toYCoCg(diffuseRGB) : diffuseRGB;
        const auto inSpecular = mode == render::NRDDenoiserMode::Reblur ? toYCoCg(specularRGB) : specularRGB;

        require(recording.begin(frameIndex));
        require(command->begin(recording.submissionContext()));
        for (size_t i = 0; i < textures.size(); ++i) {
            render::TextureBarrierDesc barrier{
                .texture = textures[i].get(),
                .oldLayout = metallic::render::textureLayoutForResourceState(initialized ? render::ResourceState::General
                                                                     : render::ResourceState::Undefined),
                .newLayout = render::TextureLayout::TransferDestination,
                .before = metallic::render::resourceSyncScope(initialized ? render::ResourceState::General
                                                                     : render::ResourceState::Undefined, metallic::render::PipelineStageBits::AllCommands),
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
            };
            if (auto commandResult = command->synchronize({.textures = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
            render::ColorValue value{0, 0, 0, 0};
            const auto resource = static_cast<rd::ResourceType>(i);
            if (resource == rd::ResourceType::IN_DIFF_RADIANCE_HITDIST)
                value = {inDiffuse[0], inDiffuse[1], inDiffuse[2], 0.5f};
            if (resource == rd::ResourceType::IN_SPEC_RADIANCE_HITDIST)
                value = {inSpecular[0], inSpecular[1], inSpecular[2], 0.5f};
            if (resource == rd::ResourceType::IN_NORMAL_ROUGHNESS)
                value = {0.5f, 0.5f, 0.25f, 0.0f};
            if (resource == rd::ResourceType::IN_VIEWZ)
                value = {2, 0, 0, 0};
            if (resource == rd::ResourceType::IN_DIFF_CONFIDENCE || resource == rd::ResourceType::IN_SPEC_CONFIDENCE)
                value = {1, 0, 0, 0};
            if (auto commandResult = command->clearColorTexture(*textures[i], render::TextureLayout::TransferDestination, value); !commandResult) { throw std::runtime_error(std::string("clearColorTexture failed: ") + metallic::render::resultToString(commandResult)); }
            barrier.oldLayout = render::TextureLayout::TransferDestination; barrier.before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite};
            barrier.newLayout = render::TextureLayout::General; barrier.after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite};
            if (auto commandResult = command->synchronize({.textures = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
        }
        auto settings = commonSettings(w, h);
        settings.frameIndex = frameIndex++;
        settings.isHistoryConfidenceAvailable = confidence;
        settings.isBaseColorMetalnessAvailable = true;
        settings.enableValidation = true;
        if (reset)
            settings.accumulationMode = rd::AccumulationMode::CLEAR_AND_RESTART;
        require(runtime.setCommonSettings(settings));
        require(runtime.denoise(mode, *command));
        for (uint32_t i = 0; i < 2; ++i) {
            auto output = pool[static_cast<size_t>(i ? rd::ResourceType::OUT_SPEC_RADIANCE_HITDIST
                                                     : rd::ResourceType::OUT_DIFF_RADIANCE_HITDIST)];
            render::TextureBarrierDesc barrier{
                .texture = output.texture,
                .oldLayout = render::TextureLayout::General,
                .newLayout = render::TextureLayout::TransferSource,
                .before = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite},
                .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead},
            };
            if (auto commandResult = command->synchronize({.textures = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
            if (auto commandResult = (readback.get())->slice({i * 16}).and_then([&](const auto& bufferSlice) { return command->copyTextureToBuffer({.texture = output.texture,
                                          .buffer = bufferSlice,
                                          .textureOffsetX = w / 2,
                                          .textureOffsetY = h / 2,
                                          .width = 1,
                                          .height = 1,
                                          .depth = 1}); }); !commandResult) { throw std::runtime_error(std::string("copyTextureToBuffer failed: ") + metallic::render::resultToString(commandResult)); }
            barrier.oldLayout = render::TextureLayout::TransferSource; barrier.before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead};
            barrier.newLayout = render::TextureLayout::General; barrier.after = {render::PipelineStageBits::AllCommands, render::AccessBits::MemoryRead | render::AccessBits::MemoryWrite};
            if (auto commandResult = command->synchronize({.textures = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
        }
        require(command->end());
        render::CommandBuffer* list[] = {command.get()};
        render::QueueSubmissionTracker tracker;
        require(tracker.initialize(*device, *queue));
        require(tracker.submit({.commandBuffers = {list, 1}}, recording));
        require(queue->waitIdle());
        initialized = true;
        readback->invalidate();
        const auto* pixels = static_cast<const float*>(readback->map());
        std::array<float, 3> outDiffuse{pixels[0], pixels[1], pixels[2]};
        std::array<float, 3> outSpecular{pixels[4], pixels[5], pixels[6]};
        readback->unmap();
        streamer->endFrame();
        if (mode == render::NRDDenoiserMode::Reblur) {
            outDiffuse = fromYCoCg(outDiffuse);
            outSpecular = fromYCoCg(outSpecular);
        }
        return {outDiffuse, outSpecular};
    }

    struct Video {
        bool ready = SDL_Init(SDL_INIT_VIDEO);
        ~Video()
        {
            if (ready)
                SDL_Quit();
        }
    } video;
    std::atomic<uint32_t> validationErrors{0};
    std::unique_ptr<render::Device> device;
    render::Queue* queue = nullptr;
    std::unique_ptr<render::CommandPool> commands;
    std::unique_ptr<render::CommandBuffer> command;
    std::unique_ptr<render::Streamer> streamer;
    std::unique_ptr<render::Buffer> readback;
    std::vector<std::unique_ptr<render::Texture>> textures;
    std::vector<std::unique_ptr<render::TextureView>> views;
    render::NRDUserTexturePool pool;
    render::NRDRuntime runtime;
    uint16_t w = 0, h = 0;
    uint32_t frameIndex = 0;
    bool initialized = false;
    render::RenderFrameContext recording;
};

TEST_F(NRDGPU, ReferenceIndependentSignalsResetResizeAndDiscard)
{
    auto values = frame(render::NRDDenoiserMode::Reference, 2, 10);
    EXPECT_FLOAT_EQ(values[0], 2);
    EXPECT_FLOAT_EQ(values[1], 10);
    values = frame(render::NRDDenoiserMode::Reference, 4, 20);
    EXPECT_FLOAT_EQ(values[0], 3);
    EXPECT_FLOAT_EQ(values[1], 15);
    values = frame(render::NRDDenoiserMode::Reference, 8, 30, true);
    EXPECT_FLOAT_EQ(values[0], 8);
    EXPECT_FLOAT_EQ(values[1], 30);
    frame(render::NRDDenoiserMode::Reference, 100, 100, false, true, true);
    values = frame(render::NRDDenoiserMode::Reference, 6, 12);
    EXPECT_FLOAT_EQ(values[0], 6);
    EXPECT_FLOAT_EQ(values[1], 12);
    createTextures(31, 19);
    values = frame(render::NRDDenoiserMode::Reference, 7, 14);
    EXPECT_FLOAT_EQ(values[0], 7);
    EXPECT_FLOAT_EQ(values[1], 14);
}

TEST_F(NRDGPU, ReferencePreflightFailureRestartsHistory)
{
    const auto first = frame(render::NRDDenoiserMode::Reference, 2, 10);
    ASSERT_FLOAT_EQ(first[0], 2);
    ASSERT_FLOAT_EQ(first[1], 10);

    require(recording.begin(frameIndex));
    require(command->begin(recording.submissionContext()));
    auto settings = commonSettings(w, h);
    settings.frameIndex = frameIndex++;
    require(runtime.setCommonSettings(settings));
    const auto input = pool[static_cast<size_t>(rd::ResourceType::IN_DIFF_RADIANCE_HITDIST)];
    const auto otherInput = pool[static_cast<size_t>(rd::ResourceType::IN_SPEC_RADIANCE_HITDIST)];
    const auto output = pool[static_cast<size_t>(rd::ResourceType::OUT_DIFF_RADIANCE_HITDIST)];
    // Both handles are valid, but the view belongs to another allocation.
    // Validation fails after scheduling advances Reference's history, before
    // any commands or submission cancellation callbacks have been registered.
    runtime.setUserPoolTexture(rd::ResourceType::IN_SIGNAL, *input.texture, *otherInput.view);
    runtime.setUserPoolTexture(rd::ResourceType::OUT_SIGNAL, *output.texture, *output.view);
    const auto failed = runtime.denoiseReference(false, *command);
    EXPECT_TRUE(render::hasError(failed, render::Error::InvalidArgument));
    require(command->end());
    recording.cancel();
    command.reset();
    require(commands->createCommandBuffer().transform([&](auto rhiValue) { command = std::move(rhiValue); }));
    streamer->endFrame();

    // Changing both signals makes stale accumulation observable in the GPU
    // output. Recovery must match a separately requested clean reset without
    // the caller explicitly resetting the failed frame's history.
    const auto recovered = frame(render::NRDDenoiserMode::Reference, 8, 30);
    const auto accumulated = frame(render::NRDDenoiserMode::Reference, 16, 50);
    EXPECT_FLOAT_EQ(accumulated[0], 12);
    EXPECT_FLOAT_EQ(accumulated[1], 40);
    const auto restarted = frame(render::NRDDenoiserMode::Reference, 8, 30, true);
    EXPECT_FLOAT_EQ(restarted[0], 8);
    EXPECT_FLOAT_EQ(restarted[1], 30);
    EXPECT_FLOAT_EQ(recovered[0], restarted[0]);
    EXPECT_FLOAT_EQ(recovered[1], restarted[1]);
}

TEST_F(NRDGPU, SharedRegistryAndRetiredRuntimeSubmission)
{
    const auto first = frame(render::NRDDenoiserMode::Reference, 2, 10);
    EXPECT_FLOAT_EQ(first[0], 2);
    EXPECT_FLOAT_EQ(first[1], 10);
    std::shared_ptr<render::ResourceRegistry> registry;
    require(metallic::render::ResourceRegistry::forDevice(*device).transform([&](auto rhiValue) { registry = std::move(rhiValue); }));
    const auto before = registry->stats().descriptorWrites;
    render::ResourceLease output;
    require(registry->storageImage(*pool[static_cast<size_t>(rd::ResourceType::OUT_DIFF_RADIANCE_HITDIST)].view).transform([&](auto value) { output = std::move(value); }));
    EXPECT_EQ(registry->stats().descriptorWrites, before);
    // The frame, rather than the SDK wrapper, owns the old pipelines, internal
    // images and parameter data until this queued recording completes.
    const auto second = frame(render::NRDDenoiserMode::Reference, 4, 20, false, true, false, true);
    EXPECT_FALSE(runtime.valid());
    EXPECT_FLOAT_EQ(second[0], 3);
    EXPECT_FLOAT_EQ(second[1], 15);
}

TEST_F(NRDGPU, ReblurAndRelaxPreserveFlatRadiance)
{
    if (!device->capabilities().shaderImageGatherExtended)
        GTEST_SKIP() << "REBLUR needs extended image gather";
    for (const auto mode : {render::NRDDenoiserMode::Reblur, render::NRDDenoiserMode::Relax}) {
        for (uint32_t i = 0; i < 4; ++i) {
            SCOPED_TRACE(static_cast<uint32_t>(mode));
            SCOPED_TRACE(i);
            if (mode == render::NRDDenoiserMode::Relax) {
                rd::RelaxSettings settings;
                settings.atrousIterationNum = i % 2 == 0 ? 2 : 8;
                settings.enableAntiFirefly = i % 2 == 0;
                settings.hitDistanceReconstructionMode = rd::HitDistanceReconstructionMode::AREA_5X5;
                require(runtime.setRelaxSettings(settings));
            } else {
                rd::ReblurSettings settings;
                settings.hitDistanceReconstructionMode = rd::HitDistanceReconstructionMode::AREA_5X5;
                if (i >= 2)
                    settings.maxStabilizedFrameNum = 0;
                require(runtime.setReblurSettings(settings));
            }
            // Restart when switching the stabilization topology, as a graph
            // mode change does; consecutive frames still exercise each history.
            const auto values = frame(mode, 2, 5, i == 0 || i == 2, i % 2 == 0);
            EXPECT_NEAR(values[0], 2, 0.12f);
            EXPECT_NEAR(values[1], 5, 0.25f);
        }
    }
}

TEST_F(NRDGPU, WideGamutAP1RadiancePreserved)
{
    if (!device->capabilities().shaderImageGatherExtended)
        GTEST_SKIP() << "REBLUR needs extended image gather";
    // Each AP1 primary lies outside the Rec.709 gamut (negative Rec.709 channels).
    // Passing non-negative AP1 directly through RGBA16F RELAX and YCoCg REBLUR
    // must preserve all three channels without gamut clipping.
    const std::array<std::array<float, 3>, 3> primaries{{
        {0.0f, 2.0f, 0.0f},
        {2.0f, 0.0f, 0.0f},
        {0.0f, 0.0f, 2.0f},
    }};
    for (const auto mode : {render::NRDDenoiserMode::Relax, render::NRDDenoiserMode::Reblur}) {
        SCOPED_TRACE(static_cast<uint32_t>(mode));
        if (mode == render::NRDDenoiserMode::Relax) {
            rd::RelaxSettings settings;
            settings.atrousIterationNum = 5;
            settings.enableAntiFirefly = true;
            require(runtime.setRelaxSettings(settings));
        } else {
            rd::ReblurSettings settings;
            require(runtime.setReblurSettings(settings));
        }
        for (size_t p = 0; p < primaries.size(); ++p) {
            const auto& diffIn = primaries[p];
            const auto& specIn = primaries[(p + 1) % primaries.size()];
            (void)frameRGB(mode, diffIn, specIn, true, true);
            const auto out = frameRGB(mode, diffIn, specIn, false, true);
            for (size_t c = 0; c < 3; ++c) {
                EXPECT_TRUE(std::isfinite(out[0][c]));
                EXPECT_TRUE(std::isfinite(out[1][c]));
                EXPECT_GE(out[0][c], 0.0f);
                EXPECT_GE(out[1][c], 0.0f);
                EXPECT_NEAR(out[0][c], diffIn[c], 0.08f) << "diffuse AP1 primary " << p << " channel " << c;
                EXPECT_NEAR(out[1][c], specIn[c], 0.08f) << "specular AP1 primary " << p << " channel " << c;
            }
            const auto diffRec709 = render::color::ACEScgToRec709(out[0]);
            const float minRec709 = std::min({diffRec709[0], diffRec709[1], diffRec709[2]});
            EXPECT_LT(minRec709, -0.05f) << "AP1 primary " << p << " collapsed into Rec.709 gamut";
        }
    }
}

TEST(NRDPlan, SigmaScheduleAndIsolatedAllocation)
{
    rd::NRDPlan plan(true);
    auto common = commonSettings();
    ASSERT_TRUE(plan.beginFrame(common));
    auto stages = plan.schedule(4);
    ASSERT_EQ(stages.size(), 6u);
    EXPECT_EQ(plan.permanentPool().size(), 1u);
    EXPECT_EQ(plan.transientPool().size(), 8u);
    EXPECT_TRUE(plan.schedule(0).empty());
    rd::SigmaSettings sigma;
    sigma.maxStabilizedFrameNum = 0;
    plan.setSigmaSettings(sigma);
    ASSERT_TRUE(plan.beginFrame(common));
    stages = plan.schedule(4);
    EXPECT_EQ(stages.size(), 4u);
    common.splitScreen = 1.0f;
    ASSERT_TRUE(plan.beginFrame(common));
    stages = plan.schedule(4);
    ASSERT_EQ(stages.size(), 1u);
    EXPECT_EQ(plan.pipelines()[stages[0].pipelineIndex].shaderName, "SIGMA_SplitScreen");
}

TEST_F(NRDGPU, SigmaLitOccludedResetResizeAndDiscard)
{
    for (uint32_t history : {0u, 5u}) {
        rd::SigmaSettings sigma;
        sigma.maxStabilizedFrameNum = history;
        require(runtime.setSigmaSettings(sigma));
        for (float penumbra : {65504.0f, 0.0f, 0.05f}) {
            auto value = frame(render::NRDDenoiserMode::Sigma, penumbra, 0, true, false);
            EXPECT_NEAR(value[0], penumbra == 65504.0f ? 1.0f : 0.0f, 0.005f);
        }
    }
    frame(render::NRDDenoiserMode::Sigma, 65504, 0, true, false, true);
    EXPECT_NEAR(frame(render::NRDDenoiserMode::Sigma, 0, 0, true, false)[0], 0, 0.005f);
    createTextures(31, 19);
    EXPECT_NEAR(frame(render::NRDDenoiserMode::Sigma, 65504, 0, false, false)[0], 1, 0.005f);
}

class NRDRayTracingGPU : public NRDGPU {
protected:
    bool requiresRayQueries() const override { return true; }
};

struct TaskSystemLifetime {
    ~TaskSystemLifetime() { task::shutdownTaskSystem(); }
};

TEST(NRDWorkingColor, RTXDIRelaxSceneChromaticity)
{
    ASSERT_TRUE(SDL_Init(SDL_INIT_VIDEO)) << SDL_GetError();
    struct VideoLifetime { ~VideoLifetime() { SDL_Quit(); } } video;
    const auto taskInit = task::initializeTaskSystem();
    ASSERT_TRUE(taskInit.has_value()) << taskInit.error().message;
    TaskSystemLifetime taskScope;
    render::RenderSampleLoadResult sample;
    std::string log;
    ASSERT_TRUE(render::loadBuiltInRenderSample("rtxdi-sample", sample, log)) << log;
    sample.graph.findNode("RTXDI")->properties["lightSource"] = "scene";
    sample.graph.findNode("RTXDI")->properties["environmentSamples"] = 0;
    render::RenderGraphPreviewRenderer preview;
    const auto initialized = preview.initialize(true, true);
    if (render::hasError(initialized, render::Error::Unsupported)) { GTEST_SKIP() << "Ray query unavailable"; }
    ASSERT_TRUE(initialized);
    preview.setRawReadbackEnabled(true);
    preview.setEnvironment({.enabled = false, .visible = false});
    environment::WorldEnvironment world;
    world.sun = {.direction = float3(0, -0.2f, -1), .color = float3(0.9f, 0.5f, 0.2f),
        .illuminance = 1000.0f, .enabled = true};
    ASSERT_TRUE(preview.setWorldEnvironment(world));
    std::array<render::color::RGB, 2> chromaticities{};
    for (size_t mode = 0; mode < 2; ++mode) {
        const char* output = mode == 0 ? "RTXDI.color" : "Composite.color";
        for (uint32_t frame = 0; frame < 16; ++frame) {
            ASSERT_TRUE(preview.render(sample.graph, 64, 64, output, frame == 15)) << preview.lastLog();
        }
        ASSERT_EQ(preview.readbackFormat(), render::Format::RGBA32Sfloat);
        ASSERT_EQ(preview.readbackBytes().size(), 64 * 64 * 16);
        const auto* values = reinterpret_cast<const float*>(preview.readbackBytes().data());
        render::color::RGB energy{};
        for (size_t pixel = 0; pixel < 64 * 64; ++pixel) {
            for (size_t channel = 0; channel < 3; ++channel) {
                ASSERT_TRUE(std::isfinite(values[pixel * 4 + channel]));
                energy[channel] += values[pixel * 4 + channel];
            }
        }
        energy = render::color::toLinearRec709(energy);
        const float total = energy[0] + energy[1] + energy[2];
        ASSERT_GT(total, 1.0f);
        for (size_t channel = 0; channel < 3; ++channel) { chromaticities[mode][channel] = energy[channel] / total; }
    }
    for (size_t channel = 0; channel < 3; ++channel) {
        EXPECT_NEAR(chromaticities[0][channel], chromaticities[1][channel], 0.015f)
            << "NRD changed scene chromaticity in channel " << channel;
    }
}

bool writeFloatRGBAExr(
    const std::filesystem::path& path,
    uint32_t width,
    uint32_t height,
    const std::array<float, 4>& rgba,
    const render::color::EXRChromaticities& chroma)
{
    std::vector<uint8_t> out;
    const auto appendBytes = [&](const void* ptr, size_t len) {
        const auto* b = static_cast<const uint8_t*>(ptr);
        out.insert(out.end(), b, b + len);
    };
    const auto appendI32 = [&](int32_t v) { appendBytes(&v, sizeof(v)); };
    const auto appendU32 = [&](uint32_t v) { appendBytes(&v, sizeof(v)); };
    const auto appendU64 = [&](uint64_t v) { appendBytes(&v, sizeof(v)); };
    const auto appendF32 = [&](float v) { appendBytes(&v, sizeof(v)); };
    const auto appendAttr = [&](const char* name, const char* type, const void* payload, size_t len) {
        appendBytes(name, std::strlen(name) + 1);
        appendBytes(type, std::strlen(type) + 1);
        appendI32(static_cast<int32_t>(len));
        appendBytes(payload, len);
    };
    const uint8_t magic[4] = {0x76u, 0x2fu, 0x31u, 0x01u};
    appendBytes(magic, sizeof(magic));
    appendU32(2u);
    {
        std::vector<uint8_t> chlist;
        for (const char* chName : {"A", "B", "G", "R"}) {
            chlist.push_back(static_cast<uint8_t>(chName[0]));
            chlist.push_back(0);
            const int32_t pixelType = 2;
            const uint8_t pad[4] = {0, 0, 0, 0};
            const int32_t sampling[2] = {1, 1};
            const auto push = [&](const void* p, size_t n) {
                const auto* b = static_cast<const uint8_t*>(p);
                chlist.insert(chlist.end(), b, b + n);
            };
            push(&pixelType, 4);
            push(pad, 4);
            push(sampling, 8);
        }
        chlist.push_back(0);
        appendAttr("channels", "chlist", chlist.data(), chlist.size());
    }
    const auto chromaVals = render::color::toChromaticitiesArray(chroma);
    appendAttr("chromaticities", "chromaticities", chromaVals.data(), sizeof(chromaVals));
    const uint8_t zeroByte = 0u;
    appendAttr("compression", "compression", &zeroByte, 1);
    const int32_t box[4] = {0, 0, static_cast<int32_t>(width) - 1, static_cast<int32_t>(height) - 1};
    appendAttr("dataWindow", "box2i", box, sizeof(box));
    appendAttr("displayWindow", "box2i", box, sizeof(box));
    appendAttr("lineOrder", "lineOrder", &zeroByte, 1);
    const float one = 1.0f;
    const float center[2] = {0.0f, 0.0f};
    appendAttr("pixelAspectRatio", "float", &one, sizeof(one));
    appendAttr("screenWindowCenter", "v2f", center, sizeof(center));
    appendAttr("screenWindowWidth", "float", &one, sizeof(one));
    out.push_back(0u);

    const size_t offsetTablePos = out.size();
    for (uint32_t y = 0; y < height; ++y) { appendU64(0u); }
    const int32_t linePayloadBytes = static_cast<int32_t>(width * 16u);
    const float channelOrder[4] = {rgba[3], rgba[2], rgba[1], rgba[0]}; // A, B, G, R
    for (uint32_t y = 0; y < height; ++y) {
        const uint64_t chunkOffset = static_cast<uint64_t>(out.size());
        std::memcpy(out.data() + offsetTablePos + static_cast<size_t>(y) * 8u, &chunkOffset, 8u);
        appendI32(static_cast<int32_t>(y));
        appendI32(linePayloadBytes);
        for (int c = 0; c < 4; ++c) {
            for (uint32_t x = 0; x < width; ++x) { appendF32(channelOrder[c]); }
        }
    }
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(out.data()), static_cast<std::streamsize>(out.size()));
    return file.good();
}

TEST(NRDWorkingColor, WideGamutMaterialAndLightingNoClipping)
{
#if !defined(METALLIC_HAS_OPENEXR_CORE) || !METALLIC_HAS_OPENEXR_CORE
    GTEST_SKIP() << "OpenEXRCore unavailable for wide-gamut ACEScg EXR fixture";
#else
    ASSERT_TRUE(SDL_Init(SDL_INIT_VIDEO)) << SDL_GetError();
    struct VideoLifetime { ~VideoLifetime() { SDL_Quit(); } } video;
    const auto taskInit = task::initializeTaskSystem();
    ASSERT_TRUE(taskInit.has_value()) << taskInit.error().message;
    TaskSystemLifetime taskScope;

    const auto fixtureDir = std::filesystem::path(PROJECT_SOURCE_DIR) / ".tmp/NRDWideGamutFixture";
    std::filesystem::create_directories(fixtureDir);
    const auto envPath = fixtureDir / "WideGamutEnvAP1.exr";
    const auto matPath = fixtureDir / "WideGamutMaterialAP1.exr";
    const auto geomPath = fixtureDir / "WideGamutGeom.bin";
    const auto scenePath = fixtureDir / "WideGamutScene.gltf";

    // Out-of-Rec.709 AP1 green environment (Rec.709 ~ (-1.03, 4.55, -0.13)) and
    // out-of-Rec.709 AP1 green baseColor texture paired with a neutral surface.
    ASSERT_TRUE(writeFloatRGBAExr(envPath, 8, 4, {0.04f, 4.0f, 0.04f, 1.0f}, render::color::kACEScgChromaticities));
    ASSERT_TRUE(writeFloatRGBAExr(matPath, 4, 4, {0.18f, 0.90f, 0.18f, 1.0f}, render::color::kACEScgChromaticities));
    {
        const float positions[] = {
            // Left quad (neutral diffuse surface)
            -2.0f, -2.0f, 0.0f,  0.0f, -2.0f, 0.0f,  0.0f,  2.0f, 0.0f, -2.0f,  2.0f, 0.0f,
            // Right quad (wide-gamut AP1 EXR baseColor surface)
             0.0f, -2.0f, 0.0f,  2.0f, -2.0f, 0.0f,  2.0f,  2.0f, 0.0f,  0.0f,  2.0f, 0.0f,
        };
        const float normals[] = {
            0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,
            0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,
        };
        const float texcoords[] = {
            0, 0,  1, 0,  1, 1,  0, 1,
            0, 0,  1, 0,  1, 1,  0, 1,
        };
        const uint32_t indices[] = {
            0, 1, 2,  0, 2, 3,
            4, 5, 6,  4, 6, 7,
        };
        std::ofstream geom(geomPath, std::ios::binary);
        geom.write(reinterpret_cast<const char*>(positions), sizeof(positions));
        geom.write(reinterpret_cast<const char*>(normals), sizeof(normals));
        geom.write(reinterpret_cast<const char*>(texcoords), sizeof(texcoords));
        geom.write(reinterpret_cast<const char*>(indices), sizeof(indices));
        ASSERT_TRUE(geom.good());
    }
    {
        const auto gltf = render::RenderGraphProperties::parse(R"json({
            "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0,1]}],
            "nodes":[{"mesh":0},{"mesh":1}],
            "buffers":[{"uri":"WideGamutGeom.bin","byteLength":304}],
            "bufferViews":[
                {"buffer":0,"byteOffset":0,"byteLength":96},
                {"buffer":0,"byteOffset":96,"byteLength":96},
                {"buffer":0,"byteOffset":192,"byteLength":64},
                {"buffer":0,"byteOffset":256,"byteLength":48}
            ],
            "accessors":[
                {"bufferView":0,"byteOffset":0,"componentType":5126,"count":8,"type":"VEC3","min":[-2,-2,0],"max":[2,2,0]},
                {"bufferView":1,"byteOffset":0,"componentType":5126,"count":8,"type":"VEC3"},
                {"bufferView":2,"byteOffset":0,"componentType":5126,"count":8,"type":"VEC2"},
                {"bufferView":3,"byteOffset":0,"componentType":5125,"count":6,"type":"SCALAR"},
                {"bufferView":3,"byteOffset":24,"componentType":5125,"count":6,"type":"SCALAR"}
            ],
            "images":[{"uri":"WideGamutMaterialAP1.exr"}],
            "textures":[{"source":0}],
            "materials":[
                {"doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[0.8,0.8,0.8,1.0],"metallicFactor":0.0,"roughnessFactor":0.95}},
                {"doubleSided":true,"pbrMetallicRoughness":{"baseColorFactor":[1.0,1.0,1.0,1.0],"baseColorTexture":{"index":0},"metallicFactor":0.0,"roughnessFactor":0.95}}
            ],
            "meshes":[
                {"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":3,"material":0}]},
                {"primitives":[{"attributes":{"POSITION":0,"NORMAL":1,"TEXCOORD_0":2},"indices":4,"material":1}]}
            ]
        })json");
        std::ofstream sceneFile(scenePath);
        sceneFile << gltf.dump();
        ASSERT_TRUE(sceneFile.good());
    }

    scene::SceneDocument document;
    ASSERT_TRUE(document.load(scenePath)) << document.documentWarning() << document.lastLoadResult().error;

    render::RenderSampleLoadResult sample;
    std::string log;
    ASSERT_TRUE(render::loadBuiltInRenderSample("rtxdi-sample", sample, log)) << log;
    auto* rtxdiNode = sample.graph.findNode("RTXDI");
    auto* relaxNode = sample.graph.findNode("Relax");
    auto* compositeNode = sample.graph.findNode("Composite");
    ASSERT_NE(rtxdiNode, nullptr);
    ASSERT_NE(relaxNode, nullptr);
    ASSERT_NE(compositeNode, nullptr);
    const render::RenderGraphProperties camera{
        {"eye", {0.0, 0.0, 2.5}},
        {"center", {0.0, 0.0, 0.0}},
        {"up", {0.0, 1.0, 0.0}},
        {"fovDegrees", 50.0},
        {"znear", 0.05},
        {"zfar", 100.0},
        {"projection", "perspective"},
    };
    rtxdiNode->properties["path"] = scenePath.generic_string();
    rtxdiNode->properties["lightSource"] = "scene";
    rtxdiNode->properties["environmentSamples"] = 8;
    rtxdiNode->properties["outputLinear"] = true;
    rtxdiNode->properties["camera"] = camera;
    relaxNode->properties["camera"] = camera;
    compositeNode->properties["outputLinear"] = true;

    render::RenderGraphPreviewRenderer preview;
    preview.bindRuntimeScene(&document);
    scene::LightingSettings lighting;
    lighting.autoExposure.enabled = false;
    lighting.exposureEV100 = 0.0f;
    preview.setLighting(lighting);
    preview.setEnvironment({
        .enabled = true,
        .path = envPath,
        .intensity = 1.0f,
        .rotationDegrees = 0.0f,
        .visible = false,
    });
    environment::WorldEnvironment world;
    world.sun.enabled = false;
    world.moon.enabled = false;
    ASSERT_TRUE(preview.setWorldEnvironment(world));

    const auto initialized = preview.initialize(true, true, false);
    if (render::hasError(initialized, render::Error::Unsupported)) { GTEST_SKIP() << "Ray query unavailable"; }
    ASSERT_TRUE(initialized) << preview.lastLog();
    ASSERT_TRUE(preview.subsystemHost()->configure<render::EnvironmentLightingSubsystem>(
        {.initialDecodeTimeoutMilliseconds = 10000}, log)) << log;

    constexpr uint32_t width = 64, height = 64;
    struct RegionMetrics {
        render::color::RGB energy{};
        render::color::RGB rec709{};
        render::color::RGB chroma{};
        float total = 0.0f;
    };
    auto measure = [&](const std::vector<std::byte>& bytes, uint32_t xBegin, uint32_t xEnd) {
        RegionMetrics m;
        const auto* values = reinterpret_cast<const float*>(bytes.data());
        for (uint32_t y = 8; y < height - 8; ++y) {
            for (uint32_t x = xBegin; x < xEnd; ++x) {
                const size_t idx = (size_t(y) * width + x) * 4u;
                for (size_t c = 0; c < 3; ++c) {
                    EXPECT_TRUE(std::isfinite(values[idx + c]));
                    m.energy[c] += values[idx + c];
                }
            }
        }
        m.total = m.energy[0] + m.energy[1] + m.energy[2];
        m.rec709 = render::color::toLinearRec709(m.energy);
        if (m.total > 0.0f) {
            for (size_t c = 0; c < 3; ++c) { m.chroma[c] = m.energy[c] / m.total; }
        }
        return m;
    };

    std::array<RegionMetrics, 2> full{};
    std::array<RegionMetrics, 2> neutralHalf{};
    std::array<RegionMetrics, 2> wideMaterialHalf{};
    for (size_t mode = 0; mode < 2; ++mode) {
        const char* output = mode == 0 ? "RTXDI.color" : "Composite.color";
        for (uint32_t frame = 0; frame < 16; ++frame) {
            preview.setRawReadbackEnabled(frame == 15);
            ASSERT_TRUE(preview.render(sample.graph, width, height, output, frame == 15)) << preview.lastLog();
        }
        ASSERT_EQ(preview.readbackFormat(), render::Format::RGBA32Sfloat);
        ASSERT_EQ(preview.readbackBytes().size(), size_t(width) * height * 16u);
        full[mode] = measure(preview.readbackBytes(), 4, width - 4);
        neutralHalf[mode] = measure(preview.readbackBytes(), 4, width / 2 - 4);
        wideMaterialHalf[mode] = measure(preview.readbackBytes(), width / 2 + 4, width - 4);
        ASSERT_GT(full[mode].total, 1.0f);
        ASSERT_GT(neutralHalf[mode].total, 0.5f);
        ASSERT_GT(wideMaterialHalf[mode].total, 0.5f);
    }

    auto maxChromaDiff = [](const RegionMetrics& a, const RegionMetrics& b) {
        float diff = 0.0f;
        for (size_t c = 0; c < 3; ++c) { diff = std::max(diff, std::abs(a.chroma[c] - b.chroma[c])); }
        return diff;
    };
    const float fullChromaDelta = maxChromaDiff(full[0], full[1]);
    const float neutralChromaDelta = maxChromaDiff(neutralHalf[0], neutralHalf[1]);
    const float materialChromaDelta = maxChromaDiff(wideMaterialHalf[0], wideMaterialHalf[1]);
    const float fullEnergyRelDelta = std::abs(full[1].total - full[0].total) / full[0].total;
    const float neutralEnergyRelDelta = std::abs(neutralHalf[1].total - neutralHalf[0].total) / neutralHalf[0].total;
    const bool rtxdiHasNegativeRec709 = full[0].rec709[0] < -0.05f * full[0].total;
    const bool compositeHasNegativeRec709 = full[1].rec709[0] < -0.05f * full[1].total;
    const bool neutralCompositeClipped = neutralHalf[1].rec709[0] > -0.02f * neutralHalf[1].total;

    const auto workingSpace = render::sceneWorkingColorSpace();
    const auto nrdMode = render::nrdColorSpaceMode();
    const char* workingName = workingSpace == render::SceneWorkingColorSpace::ACEScg ? "acescg" : "rec709";
    const char* nrdName = nrdMode == render::NRDColorSpaceMode::WorkingSpace ? "working" : "rec709";
    std::cout << "[NRDWorkingColor] space=" << workingName
              << " nrdMode=" << nrdName
              << " rtxdiRec709R/Total=" << (full[0].rec709[0] / full[0].total)
              << " compRec709R/Total=" << (full[1].rec709[0] / full[1].total)
              << " neutralCompRec709R/Total=" << (neutralHalf[1].rec709[0] / neutralHalf[1].total)
              << " fullChromaDelta=" << fullChromaDelta
              << " neutralChromaDelta=" << neutralChromaDelta
              << " materialChromaDelta=" << materialChromaDelta
              << " fullEnergyRelDelta=" << fullEnergyRelDelta
              << " neutralEnergyRelDelta=" << neutralEnergyRelDelta
              << " clipped=" << (rtxdiHasNegativeRec709 && neutralCompositeClipped ? "true" : "false")
              << std::endl;

    if (workingSpace == render::SceneWorkingColorSpace::ACEScg &&
        nrdMode == render::NRDColorSpaceMode::WorkingSpace) {
        EXPECT_TRUE(rtxdiHasNegativeRec709) << "Fixture did not exercise out-of-Rec.709 AP1 radiance";
        EXPECT_TRUE(compositeHasNegativeRec709) << "NRD AP1 passthrough clipped negative Rec.709 components";
        EXPECT_FALSE(neutralCompositeClipped) << "Neutral-surface AP1 lighting clipped in NRD";
        EXPECT_LT(fullChromaDelta, 0.015f);
        EXPECT_LT(neutralChromaDelta, 0.015f);
        EXPECT_LT(materialChromaDelta, 0.015f);
        EXPECT_LT(fullEnergyRelDelta, 0.05f);
        EXPECT_LT(neutralEnergyRelDelta, 0.05f);
    } else if (workingSpace == render::SceneWorkingColorSpace::ACEScg &&
               nrdMode == render::NRDColorSpaceMode::LinearRec709Adapter) {
        EXPECT_TRUE(rtxdiHasNegativeRec709) << "NRD-off path should retain out-of-Rec.709 AP1 radiance";
        EXPECT_TRUE(neutralCompositeClipped) << "Rec.709 adapter unexpectedly preserved negative Rec.709 components";
        EXPECT_GT(neutralChromaDelta, 0.05f) << "Rec.709 adapter clipping should measurably shift neutral-surface chromaticity";
        EXPECT_GT(neutralEnergyRelDelta, 0.10f) << "Rec.709 adapter clipping should measurably distort neutral-surface energy";
    } else {
        // Rec.709 working-space control mode: both paths operate in linear Rec.709.
        EXPECT_FALSE(rtxdiHasNegativeRec709);
        EXPECT_FALSE(compositeHasNegativeRec709);
        EXPECT_LT(fullChromaDelta, 0.015f);
        EXPECT_LT(neutralChromaDelta, 0.015f);
        EXPECT_LT(materialChromaDelta, 0.015f);
        EXPECT_LT(fullEnergyRelDelta, 0.05f);
    }
#endif
}

std::vector<float> physicalNRDReadback(const render::RenderGraphPreviewRenderer& preview)
{
    const auto& bytes = preview.readbackBytes();
    std::vector<float> result;
    if (preview.readbackFormat() == render::Format::RGBA32Sfloat) {
        result.resize(bytes.size() / sizeof(float));
        std::memcpy(result.data(), bytes.data(), bytes.size());
    } else if (preview.readbackFormat() == render::Format::RGBA16Sfloat ||
        preview.readbackFormat() == render::Format::R16Sfloat) {
        result.reserve(bytes.size() / sizeof(uint16_t));
        for (size_t offset = 0; offset < bytes.size(); offset += sizeof(uint16_t)) {
            uint16_t half;
            std::memcpy(&half, bytes.data() + offset, sizeof(half));
            const uint32_t exponent = (half >> 10) & 31u;
            const uint32_t mantissa = half & 1023u;
            const float magnitude = exponent == 0 ? std::ldexp(float(mantissa), -24) :
                exponent == 31 ? (mantissa == 0 ? std::numeric_limits<float>::infinity() :
                    std::numeric_limits<float>::quiet_NaN()) :
                std::ldexp(float(1024u + mantissa), int(exponent) - 25);
            result.push_back((half & 0x8000u) != 0 ? -magnitude : magnitude);
        }
    } else {
        throw std::runtime_error("Unexpected physical NRD readback format");
    }
    for (const float value : result) {
        if (!std::isfinite(value)) { throw std::runtime_error("Nonfinite physical NRD color/guide"); }
    }
    return result;
}

TEST(NRDWorkingColor, PhysicalAtmosphereHDRAndAerial)
{
    ASSERT_TRUE(SDL_Init(SDL_INIT_VIDEO)) << SDL_GetError();
    struct VideoLifetime { ~VideoLifetime() { SDL_Quit(); } } video;
    const auto taskInit = task::initializeTaskSystem();
    ASSERT_TRUE(taskInit.has_value()) << taskInit.error().message;
    TaskSystemLifetime taskScope;
    render::RenderSampleLoadResult sample;
    render::RenderSampleLoadResult physicalSample;
    std::string log;
    ASSERT_TRUE(render::loadBuiltInRenderSample("rtxdi-sample", sample, log)) << log;
    ASSERT_TRUE(render::loadBuiltInRenderSample("physical-atmosphere-lookdev", physicalSample, log)) << log;
    scene::SceneDocument document;
    ASSERT_TRUE(document.load(std::filesystem::path(PROJECT_SOURCE_DIR) / physicalSample.desc.scenePath))
        << document.documentWarning() << document.lastLoadResult().error;
    // Non-emissive surfaces make emissive-guide energy an observation of aerial
    // in-scattering, rather than authored material emission.
    for (size_t index = 0; index < document.materials().size(); ++index) {
        auto material = document.materials()[index];
        material.emissiveFactor = float3(0.0f);
        (void)document.setMaterialProperties(static_cast<int32_t>(index), material);
    }
    sample.graph.findNode("RTXDI")->properties["path"] = physicalSample.desc.scenePath;
    sample.graph.findNode("RTXDI")->properties["lightSource"] = "scene";
    sample.graph.findNode("RTXDI")->properties["environmentSamples"] = 4;
    sample.graph.findNode("RTXDI")->properties["outputLinear"] = true;
    sample.graph.findNode("Composite")->properties["outputLinear"] = true;
    auto camera = physicalSample.graph.findNode("Reference")->properties.at("camera");
    camera["zfar"] = 100.0;
    auto lighting = document.lighting();
    lighting.autoExposure.enabled = false;
    lighting.exposureEV100 = 14.0f;
    render::RenderGraphPreviewRenderer preview;
    preview.bindRuntimeScene(&document);
    preview.setLighting(lighting);
    preview.setEnvironment(document.environment());
    const auto initialized = preview.initialize(true, true, false);
    if (render::hasError(initialized, render::Error::Unsupported)) { GTEST_SKIP() << "Ray query unavailable"; }
    ASSERT_TRUE(initialized) << preview.lastLog();
    preview.setRawReadbackEnabled(true);
    constexpr uint32_t width = 96, height = 96;
    const size_t pixels = size_t(width) * height;
    const auto evidenceDirectory = std::filesystem::path(PROJECT_SOURCE_DIR) / "build/physical-environment-nrd";
    std::filesystem::create_directories(evidenceDirectory);
    auto measurements = render::RenderGraphProperties::array();
    std::array<double, 2> aerialSurfaceEnergy{};
    try {
        const auto renderOutput = [&](const char* output, uint32_t frames) {
            for (uint32_t frame = 0; frame < frames; ++frame) {
                preview.setRawReadbackEnabled(frame + 1 == frames);
                require(preview.render(sample.graph, width, height, output, frame + 1 == frames));
                bool sawRTXDI = false, sawRelax = false, sawComposite = false;
                for (const auto& node : preview.executionStats().nodes) {
                    sawRTXDI |= node.name == "RTXDI";
                    sawRelax |= node.name == "Relax";
                    sawComposite |= node.name == "Composite";
                }
                if (!sawRTXDI || !sawRelax || !sawComposite) {
                    throw std::runtime_error("Physical NRD case did not execute RTXDI -> RELAX -> Composite");
                }
            }
            return physicalNRDReadback(preview);
        };
        const auto writeHDR = [&](const std::string& label, const std::vector<float>& values) {
            std::ofstream raw(evidenceDirectory / (label + ".float32"), std::ios::binary);
            raw.write(reinterpret_cast<const char*>(values.data()), values.size() * sizeof(float));
            if (!raw) { throw std::runtime_error("Physical NRD evidence write failed"); }
        };
        const auto setCamera = [&](const render::RenderGraphProperties& selectedCamera) {
            for (const char* name : {"RTXDI", "Relax"}) {
                auto* node = sample.graph.findNode(name);
                auto properties = node->properties;
                properties["camera"] = selectedCamera;
                if (node->properties == properties) { continue; }
                if (!sample.graph.setNodeProperties(node->id, std::move(properties))) {
                    throw std::runtime_error("Physical NRD camera update failed");
                }
            }
        };
        auto world = document.worldEnvironment();
        for (uint32_t mode = 0; mode < 4; ++mode) {
            const std::string label = mode == 0 ? "Physical" : mode == 1 ? "AerialMieHeavy" :
                mode == 2 ? "HDRIReturn" : "SolarDisk";
            auto state = world;
            auto selectedCamera = camera;
            if (mode == 1) {
                state.atmosphere.mieScattering *= 10.0f;
                state.atmosphere.mieExtinction *= 10.0f;
            } else if (mode == 2) {
                state.source = environment::EnvironmentSource::HDRI;
                state.sun.illuminance = 1000.0f;
                preview.setEnvironment({.enabled = true,
                    .path = std::filesystem::path(PROJECT_SOURCE_DIR) / "Asset/LookDev/OpenPbrDefault/san_giuseppe_bridge_split.hdr",
                    .intensity = 1.0f, .visible = true});
            } else if (mode == 3) {
                const auto& eye = selectedCamera["eye"];
                const float3 sourceDirection = -normalize(state.sun.direction);
                selectedCamera["center"] = {eye[0].get<float>() + sourceDirection.x,
                    eye[1].get<float>() + sourceDirection.y, eye[2].get<float>() + sourceDirection.z};
                selectedCamera["fovDegrees"] = 8.0;
                preview.setEnvironment(document.environment());
            }
            setCamera(selectedCamera);
            if (!preview.setWorldEnvironment(state) && mode != 0) {
                throw std::runtime_error("Physical NRD world update was rejected");
            }
            const auto color = renderOutput("Composite.color", 32);
            if (preview.readbackFormat() != render::Format::RGBA32Sfloat || color.size() != pixels * 4) {
                throw std::runtime_error("Physical NRD composite must retain RGBA32F");
            }
            const auto emissive = renderOutput("RTXDI.emissive", 1);
            if (preview.readbackFormat() != render::Format::RGBA32Sfloat || emissive.size() != pixels * 4) {
                throw std::runtime_error("Physical NRD emissive/sky guide must retain RGBA32F");
            }
            const auto diffuse = renderOutput("RTXDI.noisyDiffuse", 1);
            if (preview.readbackFormat() != render::Format::RGBA16Sfloat || diffuse.size() != pixels * 4) {
                throw std::runtime_error("Physical NRD diffuse adapter must produce finite RGBA16F");
            }
            const auto specular = renderOutput("RTXDI.noisySpecular", 1);
            if (preview.readbackFormat() != render::Format::RGBA16Sfloat || specular.size() != pixels * 4) {
                throw std::runtime_error("Physical NRD specular adapter must produce finite RGBA16F");
            }
            const auto depth = renderOutput("RTXDI.viewZ", 1);
            if (depth.size() != pixels) { throw std::runtime_error("Physical NRD depth readback missing"); }
            double energy = 0.0, maxColor = 0.0, surfaceAerial = 0.0;
            const float inverseScale = emissive[3];
            size_t surfacePixels = 0;
            for (size_t pixel = 0; pixel < pixels; ++pixel) {
                for (size_t channel = 0; channel < 3; ++channel) {
                    const float value = color[pixel * 4 + channel];
                    if (value < -0.0001f) { throw std::runtime_error("Negative physical NRD HDR"); }
                    energy += value;
                    maxColor = std::max(maxColor, double(value));
                    if (mode < 2 && depth[pixel] < 90.0f) { surfaceAerial += emissive[pixel * 4 + channel]; }
                }
                if (mode < 2 && depth[pixel] < 90.0f) { ++surfacePixels; }
                if (emissive[pixel * 4 + 3] != inverseScale) {
                    throw std::runtime_error("Physical NRD inverse exposure scale varies across one scene");
                }
            }
            if (mode == 2 ? inverseScale != 1.0f : inverseScale <= 1.0f) {
                throw std::runtime_error("Physical NRD pre-exposure failed to switch physical/HDRI domains");
            }
            if (mode < 2) {
                if (surfacePixels < 100 || surfaceAerial <= 0.00001) {
                    throw std::runtime_error("Non-emissive physical surfaces lack aerial in-scattering");
                }
                aerialSurfaceEnergy[mode] = surfaceAerial;
            }
            if (mode == 3 && maxColor <= 65504.0) {
                throw std::runtime_error("NRD composite clamped the visible physical Sun to FP16 range");
            }
            writeHDR(label + "Composite", color);
            writeHDR(label + "Emissive", emissive);
            writeHDR(label + "NoisyDiffuse", diffuse);
            writeHDR(label + "NoisySpecular", specular);
            measurements.push_back({{"case", label}, {"meanRGBEnergy", energy / pixels},
                {"maximumRGB", maxColor}, {"inversePreExposure", inverseScale},
                {"surfacePixels", surfacePixels}, {"surfaceAerialEnergy", surfaceAerial}});
        }
        std::ofstream summary(evidenceDirectory / "PhysicalNRDIntegration.json");
        summary << render::RenderGraphProperties{{"width", width}, {"height", height},
            {"framesPerCase", 32}, {"cases", measurements}}.dump(2) << '\n';
        summary.close();
        if (!summary) { throw std::runtime_error("Physical NRD summary write failed"); }
        EXPECT_GT(std::abs(aerialSurfaceEnergy[1] - aerialSurfaceEnergy[0]), aerialSurfaceEnergy[0] * 0.001)
            << "Atmospheric edits did not update the aerial guide";
    } catch (const std::exception& error) {
        FAIL() << error.what() << ": " << preview.lastLog();
    }
}

TEST_F(NRDRayTracingGPU, RayTracedShadowOcclusionAndHistory)
{
    render::ScreenSpaceShadows shadows;
    render::ScreenSpaceShadowSettings settings;
    settings.maxDistance = 100000;
    if (!device->capabilities().rayQuery || !device->capabilities().rayTracingAccelerationStructure || !device->capabilities().clusterAccelerationStructure) {
        GTEST_SKIP() << "Ray queries unavailable";
    }
    // The blocker is behind the camera (z=-1), so it never appears in the depth
    // buffer. It casts onto the visible z=3 plane along the celestial-light ray.
    const auto fixtureDirectory = std::filesystem::path(PROJECT_SOURCE_DIR) / ".tmp/NRDRayTracedShadowTextureMetadata";
    std::filesystem::create_directories(fixtureDirectory);
    const float vertices[] = {
        -10, -10, 3, 10, -10, 3, 10, 10, 3, -10, 10, 3,
        4, -10, -1, 7, -10, -1, 7, 10, -1, 4, 10, -1,
    };
    const uint32_t indices[] = {0, 1, 2, 0, 2, 3, 0, 1, 2, 0, 2, 3};
    const float texcoords[] = {0, 0, 1, 0, 1, 1, 0, 1};
    {
        std::ofstream mesh(fixtureDirectory / "Geometry.bin", std::ios::binary);
        mesh.write(reinterpret_cast<const char*>(vertices), sizeof(vertices));
        mesh.write(reinterpret_cast<const char*>(indices), sizeof(indices));
        mesh.write(reinterpret_cast<const char*>(texcoords), sizeof(texcoords));
        ASSERT_TRUE(mesh.good());
    }
    // One-pixel RGBA PNGs, white with alpha 0 and 255. Keep the native NRD
    // target independent of the RHI test harness's image-writing helpers.
    const uint8_t transparentPng[] = {
        0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a,0,0,0,0x0d,0x49,0x48,0x44,0x52,
        0,0,0,1,0,0,0,1,8,6,0,0,0,0x1f,0x15,0xc4,0x89,
        0,0,0,0x0d,0x49,0x44,0x41,0x54,0x78,0x9c,0x63,0xf8,0xff,0xff,0x3f,0x03,
        0,0x08,0xfc,0x02,0xfe,0xa7,0x9a,0xa0,0xa0,0,0,0,0,0x49,0x45,0x4e,0x44,0xae,0x42,0x60,0x82};
    const uint8_t opaquePng[] = {
        0x89,0x50,0x4e,0x47,0x0d,0x0a,0x1a,0x0a,0,0,0,0x0d,0x49,0x48,0x44,0x52,
        0,0,0,1,0,0,0,1,8,6,0,0,0,0x1f,0x15,0xc4,0x89,
        0,0,0,0x0b,0x49,0x44,0x41,0x54,0x78,0x9c,0x63,0xf8,0x0f,0x04,
        0,0x09,0xfb,0x03,0xfd,0xfb,0x5e,0x6b,0x2b,0,0,0,0,0x49,0x45,0x4e,0x44,0xae,0x42,0x60,0x82};
    const std::span<const uint8_t> alphaImages[]{transparentPng, opaquePng};
    for (uint32_t i = 0; i < 2; ++i) {
        std::ofstream file(fixtureDirectory / (i == 0 ? "Alpha0.png" : "Alpha255.png"), std::ios::binary);
        file.write(reinterpret_cast<const char*>(alphaImages[i].data()), alphaImages[i].size());
        ASSERT_TRUE(file.good());
    }
    std::array<scene::SceneDocument, 4> scenes;
    std::array<render::ScenePathTraceResources, 4> geometry;
    std::array<render::MeshletStreamRuntime, 4> streams;
    render::SceneResourceManager sceneResources;
    for (size_t i = 0; i < geometry.size(); ++i) {
        auto document = render::RenderGraphProperties::parse(R"json({
            "asset":{"version":"2.0"}, "scene":0, "scenes":[{"nodes":[0,1]}],
            "nodes":[{"mesh":0},{"mesh":1}],
            "buffers":[{"uri":"Geometry.bin","byteLength":176}],
            "bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":96},
                           {"buffer":0,"byteOffset":96,"byteLength":48},
                           {"buffer":0,"byteOffset":144,"byteLength":32}],
            "accessors":[
                {"bufferView":0,"byteOffset":0,"componentType":5126,"count":4,"type":"VEC3","min":[-10,-10,3],"max":[10,10,3]},
                {"bufferView":0,"byteOffset":48,"componentType":5126,"count":4,"type":"VEC3","min":[4,-10,-1],"max":[7,10,-1]},
                {"bufferView":1,"byteOffset":0,"componentType":5125,"count":6,"type":"SCALAR"},
                {"bufferView":1,"byteOffset":24,"componentType":5125,"count":6,"type":"SCALAR"},
                {"bufferView":2,"componentType":5126,"count":4,"type":"VEC2"}],
            "materials":[{"doubleSided":true},{"doubleSided":true}],
            "meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":2,"material":0}]},
                      {"primitives":[{"attributes":{"POSITION":1},"indices":3,"material":1}]}]
        })json");
        if (i == 0) { document["scenes"][0]["nodes"] = {0}; }
        if (i >= 2) {
            document["materials"][1]["alphaMode"] = "MASK";
            document["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"] = {1, 1, 1, 1};
            document["materials"][1]["pbrMetallicRoughness"]["baseColorTexture"] = {{"index", 0}};
            document["meshes"][1]["primitives"][0]["attributes"]["TEXCOORD_0"] = 4;
            document["images"] = {{{"uri", i == 2 ? "Alpha0.png" : "Alpha255.png"}}};
            document["textures"] = {{{"source", 0}}};
        }
        const auto path = fixtureDirectory / ("Scene" + std::to_string(i) + ".gltf");
        { std::ofstream file(path); file << document.dump(); ASSERT_TRUE(file.good()); }
        ASSERT_TRUE(scenes[i].load(path)) << scenes[i].lastLoadResult().error;
        std::string log;
        std::shared_ptr<render::SceneResourceSnapshot> snapshot;
        ASSERT_TRUE(sceneResources.acquire(*device, *queue, {{"path", path.generic_string()}}, &scenes[i], render::SceneResourceFeatureBits::Materials |
            render::SceneResourceFeatureBits::MaterialTextures | render::SceneResourceFeatureBits::AccelerationStructure, log).transform([&](auto value) { snapshot = std::move(value); })) << log;
        ASSERT_NE(snapshot, nullptr);
        ASSERT_NE(snapshot->pathTraceResources, nullptr);
        geometry[i] = *snapshot->pathTraceResources;
        ASSERT_TRUE(geometry[i].valid());
        if (i >= 2) {
            ASSERT_GT(geometry[i].materialTextureCount(), 1u) << "Alpha fixture did not load its authored texture";
        }
        const auto assetPath = fixtureDirectory / ("Scene" + std::to_string(i) + ".meshstream.bin");
        ASSERT_TRUE(scene::buildMeshletStreamAssetOffline({.sourcePath = path, .outputPath = assetPath}, log)) << log;
        ASSERT_TRUE(streams[i].initialize(*device, {.sourcePath = path, .streamAssetPath = assetPath,
            .maxResidentBytes = 4ull << 20, .maxResidentPages = 64, .maxLockedFallbackPages = 64,
            .maxGpuPageRequests = 128, .maxGpuPageUnloadRequests = 128, .maxActiveGroups = 128,
            .maxRasterCandidates = 128, .maxTraversalWorkers = 32, .maxTraversalWorkItems = 256,
            .pageLoadConcurrency = 0, .queuedFrameCount = 1, .enableClusterRtx = true,
            .enableClas = true, .maxClasBytes = 16ull << 20, .maxBlasBytes = 16ull << 20,
            .maxFallbackBlasBytes = 16ull << 20}, log)) << log;
        ASSERT_TRUE(streams[i].syncRuntimeScene(scenes[i], log)) << log;
        for (uint32_t attempt = 0; attempt < 32 && !streams[i].sceneReady(); ++attempt) {
            require(recording.begin(++frameIndex));
            require(commands->reset());
            require(command->begin(recording.submissionContext()));
            require(streamer->beginFrame(recording));
            require(streams[i].cmdLoadInitialResources(*command, *streamer));
            require(command->end());
            render::CommandBuffer* list[] = {command.get()};
            render::QueueSubmissionTracker tracker;
            require(tracker.initialize(*device, *queue));
            require(tracker.submit({.commandBuffers = {list, 1}}, recording));
            require(queue->waitIdle());
            streamer->endFrame();
            streams[i].prepareMaintenance();
        }
        ASSERT_TRUE(streams[i].sceneReady()) << "Shadow fixture never reached complete CLAS fallback coverage";

    }
    bool alphaCutout = false;
    bool opaqueAlphaTexture = false;
    render::RenderView camera;
    render::ViewCamera pose;
    pose.eye = {0, 0, 0};
    pose.center = {0, 0, 1};
    pose.orthographic = true;
    pose.orthoHeight = 4;
    pose.nearPlane = 0.1f;
    pose.farPlane = 10;
    ASSERT_TRUE(camera.setCamera(pose));
    environment::WorldEnvironment world;
    // Keep the Sun above the horizon so automatic shadow-source selection is active.
    // The blocker spans the full vertical test domain; its X/Z projection is unchanged.
    world.sun = {.direction = float3(-0.70710678f, -0.1f, 0.70710678f), .illuminance = 10.0f,
        .angularRadius = 0.5f * 0.01745329252f, .enabled = true};
    auto lights = render::buildScreenSpaceShadowLightRecords(nullptr, {}, world.snapshot());
    std::unique_ptr<render::Texture> depth;
    std::unique_ptr<render::TextureView> depthView;
    std::unique_ptr<render::Buffer> upload;
    require(device->createTexture({.usage = render::TextureUsageBits::Sampled | render::TextureUsageBits::TransferDestination,
        .format = render::Format::R32Sfloat, .width = w, .height = h}).transform([&](auto rhiValue) { depth = std::move(rhiValue); }));
    require(device->createTextureView(*depth, {.format = render::Format::R32Sfloat}).transform([&](auto rhiValue) { depthView = std::move(rhiValue); }));
    require(device->createBuffer({.size = uint64_t(w) * h * 4, .usage = render::BufferUsageBits::TransferSource,
        .memoryLocation = render::MemoryLocation::HostUpload}).transform([&](auto rhiValue) { upload = std::move(rhiValue); }));
    bool depthReady = false;
    bool checkedStreamIdentity = false;
    uint32_t shadowFrame = 0;
    render::ViewConstants previous{};
    auto renderShadow = [&](bool blocker, bool discard = false, bool falseDepthBlocker = false) {
        auto view = camera.constants(shadowFrame++, w, h, w, h, depthReady ? &previous : nullptr);
        auto* data = static_cast<float*>(upload->map());
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                const float z = falseDepthBlocker && x < 20 ? 2.0f : 3.0f;
                float d = pose.orthographic ? (z - pose.nearPlane) / (pose.farPlane - pose.nearPlane)
                    : pose.farPlane / (pose.farPlane - pose.nearPlane) * (1.0f - pose.nearPlane / z);
                data[y * w + x] = 1.0f - d;
            }
        }
        upload->flush({0, uint64_t(w) * h * 4});
        upload->unmap();
        require(recording.begin(++frameIndex));
        require(commands->reset());
        require(command->begin(recording.submissionContext()));
        require(streamer->beginFrame(recording));
        const uint32_t sceneIndex = blocker ? (alphaCutout ? (opaqueAlphaTexture ? 3 : 2) : 1) : 0;
        auto& runtime = streams[sceneIndex];
        auto& materials = geometry[sceneIndex];
        render::TextureFeedbackResources textureFeedback;
        require(materials.beginTextureStreaming(*command, frameIndex, textureFeedback));
        require(materials.uploadMaterialTextures(*command));
        // Repeated consumers of a frame must use the same immutable metadata,
        // including a pinned alpha texture whose demand collection is disabled.
        render::TextureFeedbackResources repeatedFeedback;
        require(materials.beginTextureStreaming(*command, frameIndex, repeatedFeedback));
        if (textureFeedback.samplingMetadata == nullptr ||
            textureFeedback.textureCount != materials.materialTextureCount() ||
            repeatedFeedback.samplingMetadata != textureFeedback.samplingMetadata) {
            throw std::runtime_error("Shadow consumers did not share the frame's texture metadata");
        }
        render::MeshletStreamFrameDesc frame{.width = w, .height = h, .enableGpuLodSelection = false,
            .camera = {.eye = {pose.eye[0], pose.eye[1], pose.eye[2]},
                .center = {pose.center[0], pose.center[1], pose.center[2]},
                .znear = pose.nearPlane, .zfar = pose.farPlane,
                .orthographic = pose.orthographic, .orthoHeight = pose.orthoHeight}};
        require(runtime.cmdBeginFrame(*command, *streamer, frame));
        require(runtime.cmdPreTraversal(*command, frame));
        require(runtime.cmdPrepareDeferred(*command));
        const auto streamGeometry = runtime.deferredGpuResources();
        if (!runtime.sceneReady() || streamGeometry.accelerationStructure == nullptr) {
            throw std::runtime_error("Shadow fixture has no ready CLAS TLAS");
        }

        command->hostWriteBarrier();
        render::TextureBarrierDesc barrier{
            .texture = depth.get(),
            .oldLayout = metallic::render::textureLayoutForResourceState(depthReady ? render::ResourceState::ShaderRead : render::ResourceState::Undefined),
            .newLayout = render::TextureLayout::TransferDestination,
            .before = metallic::render::resourceSyncScope(depthReady ? render::ResourceState::ShaderRead : render::ResourceState::Undefined, metallic::render::PipelineStageBits::AllCommands),
            .after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
        };
        if (auto commandResult = command->synchronize({.textures = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
        if (auto commandResult = (upload.get())->slice().and_then([&](const auto& bufferSlice) { return command->copyBufferToTexture({.texture = depth.get(), .buffer = bufferSlice, .width = w, .height = h}); }); !commandResult) { throw std::runtime_error(std::string("copyBufferToTexture failed: ") + metallic::render::resultToString(commandResult)); }
        barrier.oldLayout = render::TextureLayout::TransferDestination; barrier.before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite};
        barrier.newLayout = render::TextureLayout::ShaderRead; barrier.after = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead};
        if (auto commandResult = command->synchronize({.textures = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
        render::ScreenSpaceShadowResult output;
        std::string log;
        if (!checkedStreamIdentity && blocker) {
            auto missing = streamGeometry;
            missing.accelerationStructure = nullptr;
            auto rejected = shadows.record(*device, *command, *streamer, *depthView, view, lights,
                0, 0, settings, log, *textureFeedback.samplingMetadata, &materials, &missing,
                nullptr, streamGeometry.accelerationStructure);
            if (rejected || rejected.error() != render::Error::InvalidArgument || log.find("ready CLAS") == std::string::npos) {
                throw std::runtime_error("Missing stream CLAS publication was not rejected");
            }
            const auto other = streams[blocker ? 0 : 1].deferredGpuResources();
            if (other.accelerationStructure == nullptr || other.accelerationStructure == streamGeometry.accelerationStructure) {
                throw std::runtime_error("Shadow identity fixture needs independent CLAS sessions");
            }
            rejected = shadows.record(*device, *command, *streamer, *depthView, view, lights,
                0, 0, settings, log, *textureFeedback.samplingMetadata, &materials, &streamGeometry,
                nullptr, other.accelerationStructure);
            if (rejected || rejected.error() != render::Error::InvalidArgument || log.find("same streaming session") == std::string::npos) {
                throw std::runtime_error("Unrelated CLAS TLAS was not rejected before shadow recording");
            }
            checkedStreamIdentity = true;
        }
        auto result = shadows.record(*device, *command, *streamer, *depthView, view, lights, sceneIndex + 1, 0, settings, log,
            *textureFeedback.samplingMetadata, &materials, &streamGeometry).transform([&](auto value) { output = std::move(value); });
        if (!result) { throw std::runtime_error(log + render::resultToString(result)); }
        barrier.texture = output.texture;
        barrier.oldLayout = render::TextureLayout::ShaderRead; barrier.before = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead};
        barrier.newLayout = render::TextureLayout::TransferSource; barrier.after = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead};
        if (auto commandResult = command->synchronize({.textures = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
        if (auto commandResult = (readback.get())->slice().and_then([&](const auto& bufferSlice) { return command->copyTextureToBuffer({.texture = output.texture, .buffer = bufferSlice, .width = w, .height = h}); }); !commandResult) { throw std::runtime_error(std::string("copyTextureToBuffer failed: ") + metallic::render::resultToString(commandResult)); }
        barrier.oldLayout = render::TextureLayout::TransferSource; barrier.before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferRead};
        barrier.newLayout = render::TextureLayout::ShaderRead; barrier.after = {render::PipelineStageBits::AllCommands, render::AccessBits::ShaderRead};
        if (auto commandResult = command->synchronize({.textures = {&barrier, 1}}); !commandResult) { throw std::runtime_error(std::string("synchronize failed: ") + metallic::render::resultToString(commandResult)); }
        require(runtime.cmdPostTraversal(*command));
        require(runtime.cmdEndFrame(*command));
        require(materials.endTextureStreaming(*command, frameIndex));
        require(command->end());
        if (discard) {
            recording.cancel();
            command.reset();
            require(commands->createCommandBuffer().transform([&](auto rhiValue) { command = std::move(rhiValue); }));
            streamer->endFrame();
            return std::vector<uint8_t>{};
        }
        render::CommandBuffer* list[] = {command.get()};
        render::QueueSubmissionTracker tracker;
        require(tracker.initialize(*device, *queue));
        require(tracker.submit({.commandBuffers = {list, 1}}, recording));
        require(queue->waitIdle());
        depthReady = true;
        previous = view;
        readback->invalidate();
        auto* pixels = static_cast<const uint8_t*>(readback->map());
        std::vector<uint8_t> image(pixels, pixels + w * h);
        readback->unmap();
        streamer->endFrame();
        return image;
    };
    for (bool perspective : {false, true}) {
        pose.orthographic = !perspective;
        ASSERT_TRUE(camera.setCamera(pose));
        camera.cameraCut();
        for (bool denoise : {false, true}) {
            settings.denoise = denoise;
            auto flat = renderShadow(false);
            EXPECT_EQ(*std::min_element(flat.begin(), flat.end()), 255) << "Flat surface self-shadowed";
            auto falseOcclusion = renderShadow(false, false, true);
            EXPECT_EQ(*std::min_element(falseOcclusion.begin(), falseOcclusion.end()), 255)
                << "A depth-only occluder affected full ray-traced shadows";
            auto blocked = renderShadow(true);
            size_t dark = 0;
            for (uint32_t y = 5; y < h - 5; ++y) {
                for (uint32_t x = 21; x < w - 5; ++x) { dark += blocked[y * w + x] < 128; }
            }
            EXPECT_GT(dark, 30u) << "Offscreen geometry did not cast a shadow";
            for (uint32_t i = 0; i < 3; ++i) { blocked = renderShadow(true); }
            flat = renderShadow(false);
            EXPECT_EQ(*std::min_element(flat.begin(), flat.end()), 255) << "Removed blocker retained history";
        }
    }
    EXPECT_TRUE(checkedStreamIdentity);
    // Moon keeps slot 1 and traces its own visibility when Sun is disabled.
    world.moon = world.sun;
    world.sun.enabled = false;
    world.moon.angularRadius = 0.0f;
    lights = render::buildScreenSpaceShadowLightRecords(nullptr, {}, world.snapshot());
    ASSERT_EQ(render::selectScreenSpaceShadowLight(lights, -1), 1u);
    for (bool denoise : {false, true}) {
        settings.denoise = denoise;
        const auto flat = renderShadow(false);
        EXPECT_EQ(*std::min_element(flat.begin(), flat.end()), 255) << "Moon-only flat surface self-shadowed";
        const auto blocked = renderShadow(true);
        size_t dark = 0;
        for (uint32_t y = 5; y < h - 5; ++y) {
            for (uint32_t x = 21; x < w - 5; ++x) { dark += blocked[y * w + x] < 128; }
        }
        EXPECT_GT(dark, 30u) << "Moon-only offscreen geometry did not cast a shadow";
    }
    world.sun.enabled = true;
    world.moon.enabled = false;
    world.sun.angularRadius = 3.0f * 0.01745329252f;
    lights = render::buildScreenSpaceShadowLightRecords(nullptr, {}, world.snapshot());
    auto temporalVariation = [&](bool denoise) {
        settings.denoise = denoise;
        std::vector<uint8_t> last;
        double variation = 0.0;
        for (uint32_t i = 0; i < 16; ++i) {
            auto image = renderShadow(true);
            if (i >= 8) {
                for (size_t pixel = 0; pixel < image.size(); ++pixel) {
                    variation += std::abs(int(image[pixel]) - int(last[pixel]));
                }
            }
            last = std::move(image);
        }
        return variation;
    };
    const double rawVariation = temporalVariation(false);
    const double filteredVariation = temporalVariation(true);
    EXPECT_GT(rawVariation, 0.0);
    EXPECT_LT(filteredVariation, rawVariation) << "SIGMA did not reduce temporal shadow noise";
    // Local-light penumbra packing and source switching use the same history owner.
    scene::LightingSettings localLighting;
    auto& localLight = localLighting.lights.emplace_back();
    localLight.properties.intensity = 10.0;
    localLight.properties.intensityUnit = scene::LightUnit::Candela;
    localLight.position = float3(6.0f, 0.0f, -4.0f);
    world.sun.enabled = false;
    lights = render::buildScreenSpaceShadowLightRecords(nullptr, localLighting, world.snapshot());
    settings.lightIndex = 2;
    for (bool denoise : {false, true}) {
        settings.denoise = denoise;
        auto local = renderShadow(true);
        EXPECT_LT(*std::min_element(local.begin(), local.end()), 128);
        auto flat = renderShadow(false);
        EXPECT_EQ(*std::min_element(flat.begin(), flat.end()), 255);
    }
    alphaCutout = true;
    settings.denoise = false;
    for (uint32_t frame = 0; frame < 16; ++frame) {
        const auto cutout = renderShadow(true);
        EXPECT_EQ(*std::min_element(cutout.begin(), cutout.end()), 255)
            << "Textured alpha cutout cast an opaque shadow at frame " << frame;
    }
    renderShadow(true, true);
    const auto afterAlphaDiscard = renderShadow(true);
    EXPECT_EQ(*std::min_element(afterAlphaDiscard.begin(), afterAlphaDiscard.end()), 255)
        << "Cancelled textured shadow recording invalidated metadata on retry";
    // An opaque alpha texel must still occlude: all-transparent fallback output
    // would otherwise conceal a broken sampled-image or metadata binding.
    opaqueAlphaTexture = true;
    for (uint32_t frame = 0; frame < 16; ++frame) {
        const auto opaqueTexture = renderShadow(true);
        EXPECT_LT(*std::min_element(opaqueTexture.begin(), opaqueTexture.end()), 128)
            << "Opaque alpha texture stopped casting a shadow at frame " << frame;
    }
    alphaCutout = false;
    settings.maxDistance = 1.0f;
    auto truncated = renderShadow(true);
    EXPECT_EQ(*std::min_element(truncated.begin(), truncated.end()), 255) << "Shadow ray ignored its maximum length";
    settings.maxDistance = 100000.0f;
    camera.setTemporalJitter(true);
    renderShadow(true, true);
    auto afterDiscard = renderShadow(false);
    EXPECT_EQ(*std::min_element(afterDiscard.begin(), afterDiscard.end()), 255);
    settings.enabled = false;
    auto disabled = renderShadow(true);
    EXPECT_EQ(*std::min_element(disabled.begin(), disabled.end()), 255);
    settings.enabled = true;
    settings.lightIndex = -1;
    world.sun.enabled = false;
    lights = render::buildScreenSpaceShadowLightRecords(nullptr, {}, world.snapshot());
    auto noLight = renderShadow(true);
    EXPECT_EQ(*std::min_element(noLight.begin(), noLight.end()), 255);
    w = 31;
    h = 19;
    depthView.reset();
    depth.reset();
    require(device->createTexture({.usage = render::TextureUsageBits::Sampled | render::TextureUsageBits::TransferDestination,
        .format = render::Format::R32Sfloat, .width = w, .height = h}).transform([&](auto rhiValue) { depth = std::move(rhiValue); }));
    require(device->createTextureView(*depth, {.format = render::Format::R32Sfloat}).transform([&](auto rhiValue) { depthView = std::move(rhiValue); }));
    depthReady = false;
    world.sun.enabled = true;
    lights = render::buildScreenSpaceShadowLightRecords(nullptr, {}, world.snapshot());
    auto resized = renderShadow(false);
    EXPECT_EQ(resized.size(), size_t(w) * h);
    EXPECT_EQ(*std::min_element(resized.begin(), resized.end()), 255);
}

uint16_t encodeFp16ForNrdTest(float value)
{
    if (!std::isfinite(value)) { return 0x7bffu; }
    if (value == 0.0f) { return 0u; }
    const uint32_t sign = value < 0.0f ? 0x8000u : 0u;
    const float absVal = std::abs(value);
    if (absVal >= 65504.0f) { return static_cast<uint16_t>(sign | 0x7bffu); }
    uint32_t bits = 0u;
    std::memcpy(&bits, &absVal, sizeof(bits));
    const int32_t exp = static_cast<int32_t>((bits >> 23u) & 0xffu) - 127 + 15;
    const uint32_t mant = bits & 0x7fffffu;
    if (exp <= 0) { return static_cast<uint16_t>(sign); }
    if (exp >= 31) { return static_cast<uint16_t>(sign | 0x7bffu); }
    const uint32_t halfMant = (mant + 0x1000u) >> 13u;
    if (halfMant >= 0x400u) {
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10u));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | halfMant);
}

float decodeFp16ForNrdTest(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16u;
    const uint32_t exp = (h >> 10u) & 0x1fu;
    const uint32_t mant = h & 0x3ffu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            const float sub = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -sub : sub;
        }
    } else if (exp == 31u) {
        bits = sign | 0x7f800000u | (mant << 13u);
    } else {
        bits = sign | ((exp + 112u) << 23u) | (mant << 13u);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

uint32_t packA2B10G10R10UnormForNrdTest(float r, float g, float b, float a)
{
    const uint32_t R = static_cast<uint32_t>(std::lround(std::clamp(r, 0.0f, 1.0f) * 1023.0f));
    const uint32_t G = static_cast<uint32_t>(std::lround(std::clamp(g, 0.0f, 1.0f) * 1023.0f));
    const uint32_t B = static_cast<uint32_t>(std::lround(std::clamp(b, 0.0f, 1.0f) * 1023.0f));
    const uint32_t A = static_cast<uint32_t>(std::lround(std::clamp(a, 0.0f, 1.0f) * 3.0f));
    return R | (G << 10u) | (B << 20u) | (A << 30u);
}

struct NRDPassTestInputState {
    std::array<float, 3> diffuseRadiance{2.0f, 1.0f, 0.5f};
    std::array<float, 3> specularRadiance{0.6f, 0.4f, 0.2f};
    std::array<float, 3> diffuseAlbedo{0.5f, 0.25f, 0.8f};
    std::array<float, 4> geomDirectColor{0.3f, 0.2f, 0.1f, 1.0f};
    std::array<float, 4> skyDirectColor{0.25f, 0.55f, 0.95f, 0.75f};
    float mvU = 0.0f;
    float mvV = 0.0f;
    uint32_t observedJitterEnabled = 0u;
    uint32_t observedCutSerial = 0u;
    uint32_t observedPrevValid = 0u;
};

NRDPassTestInputState gNrdPassTestState;

class NRDSyntheticInputsPass final : public render::ComputePass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureOutput("noisyDiffuse").transferWrite().format = render::Format::RGBA16Sfloat;
        reflection.addTextureOutput("noisySpecular").transferWrite().format = render::Format::RGBA16Sfloat;
        reflection.addTextureOutput("normalRoughness").transferWrite().format = render::nrdNormalRoughnessFormat();
        reflection.addTextureOutput("motionVectors").transferWrite().format = render::Format::RGBA16Sfloat;
        reflection.addTextureOutput("viewZ").transferWrite().format = render::Format::R16Sfloat;
        reflection.addTextureOutput("position").transferWrite().format = render::Format::RGBA32Sfloat;
        reflection.addTextureOutput("diffuse").transferWrite().format = render::Format::RGBA16Sfloat;
        reflection.addTextureOutput("directColor").transferWrite().format = render::Format::RGBA32Sfloat;
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string&) override
    {
        device_ = context.device;
        return device_ != nullptr ? render::Result<>{} : render::makeError(render::Error::InvalidArgument);
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        if (device_ == nullptr) { return render::makeError(render::Error::InvalidArgument); }
        if (const auto* view = context.viewConstants()) {
            gNrdPassTestState.observedPrevValid = view->frame[1];
            gNrdPassTestState.observedJitterEnabled = view->frame[2];
            gNrdPassTestState.observedCutSerial = view->frame[3];
        }
        const uint32_t w = context.width();
        const uint32_t h = context.height();
        const uint32_t halfW = w / 2u;
        const size_t pixels = static_cast<size_t>(w) * h;

        std::vector<uint16_t> diffBuf(pixels * 4u, 0u);
        std::vector<uint16_t> specBuf(pixels * 4u, 0u);
        std::vector<uint32_t> nrmBuf(pixels, 0u);
        std::vector<uint16_t> mvBuf(pixels * 4u, 0u);
        std::vector<uint16_t> vzBuf(pixels, 0u);
        std::vector<float> posBuf(pixels * 4u, 0.0f);
        std::vector<uint16_t> albBuf(pixels * 4u, 0u);
        std::vector<float> directBuf(pixels * 4u, 0.0f);

        const uint32_t geomNormal = packA2B10G10R10UnormForNrdTest(0.5f, 0.5f, 0.25f, 0.0f);
        const uint32_t skyNormal = packA2B10G10R10UnormForNrdTest(0.5f, 0.5f, 1.0f, 0.0f);
        const uint16_t geomZ = encodeFp16ForNrdTest(2.0f);
        const uint16_t skyZ = encodeFp16ForNrdTest(65504.0f);
        const uint16_t mvHalfU = encodeFp16ForNrdTest(gNrdPassTestState.mvU);
        const uint16_t mvHalfV = encodeFp16ForNrdTest(gNrdPassTestState.mvV);
        const uint16_t diffHit = encodeFp16ForNrdTest(1.5f);
        const uint16_t specHit = encodeFp16ForNrdTest(1.0f);

        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                const size_t idx = static_cast<size_t>(y) * w + x;
                const bool isGeom = x < halfW;
                if (isGeom) {
                    diffBuf[idx * 4u + 0u] = encodeFp16ForNrdTest(gNrdPassTestState.diffuseRadiance[0]);
                    diffBuf[idx * 4u + 1u] = encodeFp16ForNrdTest(gNrdPassTestState.diffuseRadiance[1]);
                    diffBuf[idx * 4u + 2u] = encodeFp16ForNrdTest(gNrdPassTestState.diffuseRadiance[2]);
                    diffBuf[idx * 4u + 3u] = diffHit;
                    specBuf[idx * 4u + 0u] = encodeFp16ForNrdTest(gNrdPassTestState.specularRadiance[0]);
                    specBuf[idx * 4u + 1u] = encodeFp16ForNrdTest(gNrdPassTestState.specularRadiance[1]);
                    specBuf[idx * 4u + 2u] = encodeFp16ForNrdTest(gNrdPassTestState.specularRadiance[2]);
                    specBuf[idx * 4u + 3u] = specHit;
                    nrmBuf[idx] = geomNormal;
                    mvBuf[idx * 4u + 0u] = mvHalfU;
                    mvBuf[idx * 4u + 1u] = mvHalfV;
                    vzBuf[idx] = geomZ;
                    posBuf[idx * 4u + 0u] = (static_cast<float>(x) + 0.5f) / static_cast<float>(w) - 0.5f;
                    posBuf[idx * 4u + 1u] = (static_cast<float>(y) + 0.5f) / static_cast<float>(h) - 0.5f;
                    posBuf[idx * 4u + 2u] = 0.0f;
                    posBuf[idx * 4u + 3u] = 2.0f;
                    albBuf[idx * 4u + 0u] = encodeFp16ForNrdTest(gNrdPassTestState.diffuseAlbedo[0]);
                    albBuf[idx * 4u + 1u] = encodeFp16ForNrdTest(gNrdPassTestState.diffuseAlbedo[1]);
                    albBuf[idx * 4u + 2u] = encodeFp16ForNrdTest(gNrdPassTestState.diffuseAlbedo[2]);
                    albBuf[idx * 4u + 3u] = encodeFp16ForNrdTest(1.0f);
                    for (uint32_t c = 0; c < 4u; ++c) {
                        directBuf[idx * 4u + c] = gNrdPassTestState.geomDirectColor[c];
                    }
                } else {
                    nrmBuf[idx] = skyNormal;
                    vzBuf[idx] = skyZ;
                    // Intentionally non-zero albedo on sky to verify sky ignores diffuse & denoised radiance.
                    albBuf[idx * 4u + 0u] = encodeFp16ForNrdTest(0.9f);
                    albBuf[idx * 4u + 1u] = encodeFp16ForNrdTest(0.9f);
                    albBuf[idx * 4u + 2u] = encodeFp16ForNrdTest(0.9f);
                    albBuf[idx * 4u + 3u] = encodeFp16ForNrdTest(1.0f);
                    for (uint32_t c = 0; c < 4u; ++c) {
                        directBuf[idx * 4u + c] = gNrdPassTestState.skyDirectColor[c];
                    }
                }
            }
        }

        auto& commands = context.commandBuffer();
        auto uploadTexture = [&](const char* name, const void* data, uint64_t bytes) -> render::Result<> {
            auto dst = context.outputTexture(name);
            if (!dst.valid() || dst.texture() == nullptr) {
                return render::makeError(render::Error::InvalidArgument);
            }
            auto bufRes = device_->createBuffer({
                .size = bytes,
                .usage = render::BufferUsageBits::TransferSource,
                .memoryLocation = render::MemoryLocation::HostUpload,
            });
            if (!bufRes) { return render::makeError(bufRes.error()); }
            auto staging = std::shared_ptr<render::Buffer>(std::move(*bufRes));
            void* mapped = staging->map();
            if (mapped == nullptr) { return render::makeError(render::Error::Failure); }
            std::memcpy(mapped, data, bytes);
            staging->flush({0u, bytes});
            staging->unmap();
            if (auto r = commands.retainResource(staging); !r) { return r; }
            auto slice = staging->slice();
            if (!slice) { return render::makeError(slice.error()); }
            commands.hostWriteBarrier();
            return commands.copyBufferToTexture({
                .texture = dst.texture(),
                .buffer = *slice,
                .width = w,
                .height = h,
                .depth = 1u,
            });
        };

        if (auto r = uploadTexture("noisyDiffuse", diffBuf.data(), diffBuf.size() * sizeof(uint16_t)); !r) { return r; }
        if (auto r = uploadTexture("noisySpecular", specBuf.data(), specBuf.size() * sizeof(uint16_t)); !r) { return r; }
        if (auto r = uploadTexture("normalRoughness", nrmBuf.data(), nrmBuf.size() * sizeof(uint32_t)); !r) { return r; }
        if (auto r = uploadTexture("motionVectors", mvBuf.data(), mvBuf.size() * sizeof(uint16_t)); !r) { return r; }
        if (auto r = uploadTexture("viewZ", vzBuf.data(), vzBuf.size() * sizeof(uint16_t)); !r) { return r; }
        if (auto r = uploadTexture("position", posBuf.data(), posBuf.size() * sizeof(float)); !r) { return r; }
        if (auto r = uploadTexture("diffuse", albBuf.data(), albBuf.size() * sizeof(uint16_t)); !r) { return r; }
        if (auto r = uploadTexture("directColor", directBuf.data(), directBuf.size() * sizeof(float)); !r) { return r; }
        return {};
    }

private:
    render::Device* device_ = nullptr;
};

class NRDCompositeReadbackPass final : public render::ComputePass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext& context) const override
    {
        const uint64_t pixels = static_cast<uint64_t>(std::max(context.width, 1u)) * std::max(context.height, 1u);
        render::RenderPassReflection reflection;
        reflection.addTextureInput("indirectDiffuse").transferRead().format = render::Format::RGBA16Sfloat;
        reflection.addTextureInput("roughSpecular").transferRead().setOptional().format = render::Format::RGBA16Sfloat;
        reflection.addTextureInput("color").transferRead().format = render::Format::RGBA32Sfloat;
        reflection.addBufferOutput("indirectDiffuseBuf").buffer(pixels * 8u, 8u).transferWrite().hostReadback();
        reflection.addBufferOutput("roughSpecularBuf").buffer(pixels * 8u, 8u).transferWrite().hostReadback();
        reflection.addBufferOutput("colorBuf").buffer(pixels * 16u, 16u).transferWrite().hostReadback();
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        auto& commands = context.commandBuffer();
        const uint32_t w = context.width();
        const uint32_t h = context.height();
        auto copyOut = [&](const char* inName, const char* outName) -> render::Result<> {
            auto src = context.inputTexture(inName);
            auto dst = context.outputBuffer(outName);
            if (!src.valid() || !dst.valid() || src.texture() == nullptr || dst.buffer() == nullptr) {
                return render::makeError(render::Error::InvalidArgument);
            }
            auto slice = dst.buffer()->slice();
            if (!slice) { return render::makeError(slice.error()); }
            return commands.copyTextureToBuffer({
                .texture = src.texture(),
                .buffer = *slice,
                .width = w,
                .height = h,
                .depth = 1u,
            });
        };
        if (auto r = copyOut("indirectDiffuse", "indirectDiffuseBuf"); !r) { return r; }
        if (context.inputTexture("roughSpecular").valid()) {
            if (auto r = copyOut("roughSpecular", "roughSpecularBuf"); !r) { return r; }
        }
        if (auto r = copyOut("color", "colorBuf"); !r) { return r; }
        const render::MemoryBarrierDesc toHost{
            .before = {render::PipelineStageBits::Transfer, render::AccessBits::TransferWrite},
            .after = {render::PipelineStageBits::Host, render::AccessBits::HostRead},
        };
        return commands.synchronize({.memory = {&toHost, 1}});
    }
};

TEST(NRDPasses, DenoiseViewConstantsOptionalInputsAndLumenComposite)
{
    ASSERT_TRUE(SDL_Init(SDL_INIT_VIDEO)) << SDL_GetError();
    struct VideoLifetime { ~VideoLifetime() { SDL_Quit(); } } video;
    const auto taskInit = task::initializeTaskSystem();
    ASSERT_TRUE(taskInit.has_value()) << taskInit.error().message;
    TaskSystemLifetime taskScope;

    std::atomic<uint32_t> validationErrors{0u};
    std::unique_ptr<render::Device> device;
    const auto created = render::createDevice({
        .applicationName = "Metallic NRDDenoisePass + LumenNRDCompositePass Test",
        .enableValidation = true,
        .enableBindlessDescriptorHeap = true,
        .validationSink = {
            .callback = [](void* ctx, const render::ValidationMessage& message) noexcept {
                if ((message.severity == render::ValidationSeverity::Warning ||
                     message.severity == render::ValidationSeverity::Error) &&
                    render::hasFlag(message.type, render::ValidationCategory::Validation)) {
                    static_cast<std::atomic<uint32_t>*>(ctx)->fetch_add(1u);
                }
            },
            .context = &validationErrors,
        },
    }).transform([&](auto value) { device = std::move(value); });
    if (render::hasError(created, render::Error::Unsupported)) {
        GTEST_SKIP() << "Bindless descriptor heaps unavailable";
    }
    ASSERT_TRUE(created) << render::resultToString(created);

    static const bool registeredSynthetic = render::registerRenderGraphPassType(
        "NRDSyntheticInputsTestPass",
        "Synthetic NRD + Lumen geometry/sky fixture",
        []() { return std::make_unique<NRDSyntheticInputsPass>(); });
    static const bool registeredReadback = render::registerRenderGraphPassType(
        "NRDCompositeReadbackTestPass",
        "Readback copy for LumenNRDCompositePass outputs",
        []() { return std::make_unique<NRDCompositeReadbackPass>(); });
    (void)registeredSynthetic;
    (void)registeredReadback;
    render::registerBuiltInRenderGraphPasses();

    constexpr uint32_t kWidth = 32u;
    constexpr uint32_t kHeight = 32u;

    auto buildGraph = [](bool roughSpecular, const render::RenderGraphProperties& compositeProps) {
        render::RenderGraph graph;
        graph.addNode("NRDSyntheticInputsTestPass", "Inputs");
        // Deliberately omit camera property + baseColorMetalness/diffuseConfidence/specularConfidence.
        graph.addNode("NRDDenoisePass", "Relax", {
            {"denoiser", "RELAX"},
            {"enableValidation", false},
            {"relaxConfidenceInputs", true},
            {"denoisingRange", 95.0f},
            {"relaxHistoryLength", 30},
            {"relaxFastHistoryLength", 6},
            {"relaxAtrousIterations", 5},
            {"relaxAntiFirefly", true},
        });
        graph.addNode("LumenNRDCompositePass", "Composite", compositeProps);
        graph.addNode("NRDCompositeReadbackTestPass", "Readback");

        EXPECT_TRUE(graph.addEdge("Inputs.noisyDiffuse", "Relax.noisyDiffuse"));
        EXPECT_TRUE(graph.addEdge("Inputs.noisySpecular", "Relax.noisySpecular"));
        EXPECT_TRUE(graph.addEdge("Inputs.normalRoughness", "Relax.normalRoughness"));
        EXPECT_TRUE(graph.addEdge("Inputs.motionVectors", "Relax.motionVectors"));
        EXPECT_TRUE(graph.addEdge("Inputs.viewZ", "Relax.viewZ"));

        EXPECT_TRUE(graph.addEdge("Relax.denoisedDiffuse", "Composite.denoisedDiffuse"));
        if (roughSpecular) {
            EXPECT_TRUE(graph.addEdge("Relax.denoisedSpecular", "Composite.denoisedSpecular"));
        }
        EXPECT_TRUE(graph.addEdge("Inputs.position", "Composite.position"));
        EXPECT_TRUE(graph.addEdge("Inputs.diffuse", "Composite.diffuse"));
        EXPECT_TRUE(graph.addEdge("Inputs.directColor", "Composite.directColor"));

        EXPECT_TRUE(graph.addEdge("Composite.indirectDiffuse", "Readback.indirectDiffuse"));
        if (roughSpecular) {
            EXPECT_TRUE(graph.addEdge("Composite.roughSpecular", "Readback.roughSpecular"));
        }
        EXPECT_TRUE(graph.addEdge("Composite.color", "Readback.color"));

        EXPECT_TRUE(graph.markOutput("Readback.indirectDiffuseBuf"));
        EXPECT_TRUE(graph.markOutput("Readback.roughSpecularBuf"));
        EXPECT_TRUE(graph.markOutput("Readback.colorBuf"));
        return graph;
    };

    // Contract check: non-boolean roughSpecular property must be rejected during compile.
    {
        render::RenderGraph badGraph = buildGraph(false, {{"roughSpecular", "yes"}});
        render::RenderGraphExecutor badExecutor;
        std::string badLog;
        const auto badCompile = badExecutor.compile(*device, badGraph, kWidth, kHeight, badLog);
        EXPECT_TRUE(render::hasError(badCompile, render::Error::InvalidArgument)) << badLog;
    }

    // Part A: roughSpecular == true with live RenderView (jitter + moving camera + cameraCut + jitter toggle).
    {
        render::RenderView view;
        ASSERT_TRUE(view.setRenderResolution(kWidth, kHeight));
        render::ViewCamera pose{};
        pose.eye = {0.0f, 0.0f, 2.0f};
        pose.center = {0.0f, 0.0f, 0.0f};
        pose.up = {0.0f, 1.0f, 0.0f};
        pose.fovDegrees = 50.0f;
        pose.nearPlane = 0.05f;
        pose.farPlane = 200.0f;
        ASSERT_TRUE(view.setCamera(pose));
        view.setTemporalJitter(true);

        render::RenderGraph graph = buildGraph(true, {{"roughSpecular", true}});
        render::RenderGraphExecutor executor;
        executor.bindRenderView(&view);
        std::string log;
        ASSERT_TRUE(executor.compile(*device, graph, kWidth, kHeight, log)) << log;

        struct PixelSamples {
            std::array<float, 4> geomIndirect{};
            std::array<float, 4> skyIndirect{};
            std::array<float, 4> geomRoughSpec{};
            std::array<float, 4> skyRoughSpec{};
            std::array<float, 4> geomColor{};
            std::array<float, 4> skyColor{};
        };

        auto runFrame = [&]() -> PixelSamples {
            auto execRes = executor.execute({
                .graphicsQueue = device->getQueue(render::QueueType::Graphics),
                .computeQueue = device->getQueue(render::QueueType::Compute),
            });
            EXPECT_TRUE(execRes) << render::resultToString(execRes);
            auto waitRes = executor.waitForSubmittedWork(10'000'000'000ull);
            EXPECT_TRUE(waitRes) << render::resultToString(waitRes);

            auto readHalf4 = [&](const char* name, uint32_t x, uint32_t y) -> std::array<float, 4> {
                auto* res = executor.outputResource(name);
                EXPECT_NE(res, nullptr);
                EXPECT_NE(res->buffer, nullptr);
                res->buffer->invalidate();
                const auto* raw = static_cast<const uint16_t*>(res->buffer->map());
                EXPECT_NE(raw, nullptr);
                const size_t base = (static_cast<size_t>(y) * kWidth + x) * 4u;
                std::array<float, 4> out{};
                for (size_t c = 0; c < 4u; ++c) { out[c] = decodeFp16ForNrdTest(raw[base + c]); }
                res->buffer->unmap();
                return out;
            };
            auto readFloat4 = [&](const char* name, uint32_t x, uint32_t y) -> std::array<float, 4> {
                auto* res = executor.outputResource(name);
                EXPECT_NE(res, nullptr);
                EXPECT_NE(res->buffer, nullptr);
                res->buffer->invalidate();
                const auto* raw = static_cast<const float*>(res->buffer->map());
                EXPECT_NE(raw, nullptr);
                const size_t base = (static_cast<size_t>(y) * kWidth + x) * 4u;
                std::array<float, 4> out{raw[base + 0u], raw[base + 1u], raw[base + 2u], raw[base + 3u]};
                res->buffer->unmap();
                return out;
            };

            constexpr uint32_t gx = 8u, gy = 16u;
            constexpr uint32_t sx = 24u, sy = 16u;
            return {
                .geomIndirect = readHalf4("Readback.indirectDiffuseBuf", gx, gy),
                .skyIndirect = readHalf4("Readback.indirectDiffuseBuf", sx, sy),
                .geomRoughSpec = readHalf4("Readback.roughSpecularBuf", gx, gy),
                .skyRoughSpec = readHalf4("Readback.roughSpecularBuf", sx, sy),
                .geomColor = readFloat4("Readback.colorBuf", gx, gy),
                .skyColor = readFloat4("Readback.colorBuf", sx, sy),
            };
        };

        gNrdPassTestState = {};
        // Frame 0: initial frame with jitter enabled.
        const auto f0 = runFrame();
        EXPECT_EQ(gNrdPassTestState.observedJitterEnabled, 1u);
        EXPECT_NEAR(f0.geomIndirect[0], 1.00f, 0.12f);
        EXPECT_NEAR(f0.geomIndirect[1], 0.25f, 0.06f);
        EXPECT_NEAR(f0.geomIndirect[2], 0.40f, 0.08f);
        EXPECT_FLOAT_EQ(f0.geomIndirect[3], 1.0f);
        EXPECT_NEAR(f0.geomRoughSpec[0], 0.60f, 0.10f);
        EXPECT_NEAR(f0.geomRoughSpec[1], 0.40f, 0.08f);
        EXPECT_NEAR(f0.geomRoughSpec[2], 0.20f, 0.06f);
        EXPECT_FLOAT_EQ(f0.geomRoughSpec[3], 0.0f);
        EXPECT_NEAR(f0.geomColor[0], 0.30f + f0.geomIndirect[0], 1e-3f);
        EXPECT_NEAR(f0.geomColor[1], 0.20f + f0.geomIndirect[1], 1e-3f);
        EXPECT_NEAR(f0.geomColor[2], 0.10f + f0.geomIndirect[2], 1e-3f);
        EXPECT_FLOAT_EQ(f0.geomColor[3], 1.0f);
        for (size_t c = 0; c < 4u; ++c) {
            EXPECT_FLOAT_EQ(f0.skyIndirect[c], 0.0f);
            EXPECT_FLOAT_EQ(f0.skyRoughSpec[c], 0.0f);
            EXPECT_FLOAT_EQ(f0.skyColor[c], gNrdPassTestState.skyDirectColor[c]);
        }

        // Frame 1: stationary accumulation with temporal jitter advancing.
        const auto f1 = runFrame();
        EXPECT_EQ(gNrdPassTestState.observedPrevValid, 1u);
        EXPECT_NEAR(f1.geomIndirect[0], 1.00f, 0.12f);
        EXPECT_NEAR(f1.geomIndirect[1], 0.25f, 0.06f);
        EXPECT_NEAR(f1.geomIndirect[2], 0.40f, 0.08f);

        // Frame 2: smooth camera translation without cameraCut (exercise view->previous + motion vectors).
        const float dx = 0.05f;
        const float halfW = 2.0f * std::tan(50.0f * 0.5f * 3.14159265359f / 180.0f);
        pose.eye[0] += dx;
        pose.center[0] += dx;
        ASSERT_TRUE(view.setCamera(pose));
        gNrdPassTestState.mvU = 0.5f * dx / halfW;
        gNrdPassTestState.mvV = 0.0f;
        const auto f2 = runFrame();
        EXPECT_EQ(gNrdPassTestState.observedPrevValid, 1u);
        EXPECT_TRUE(std::isfinite(f2.geomIndirect[0]) && std::isfinite(f2.geomRoughSpec[0]));
        EXPECT_NEAR(f2.geomIndirect[0], 1.00f, 0.15f);
        EXPECT_NEAR(f2.geomIndirect[2], 0.40f, 0.10f);

        // Frame 3: cameraCut() + step change in radiance -> NRD must reset history immediately.
        gNrdPassTestState.mvU = 0.0f;
        gNrdPassTestState.diffuseRadiance = {0.4f, 0.8f, 1.6f};
        gNrdPassTestState.specularRadiance = {1.2f, 0.2f, 0.4f};
        view.cameraCut();
        const auto f3 = runFrame();
        EXPECT_EQ(gNrdPassTestState.observedPrevValid, 0u);
        EXPECT_NEAR(f3.geomIndirect[0], 0.20f, 0.10f) << "cameraCut did not reset NRD diffuse history";
        EXPECT_NEAR(f3.geomIndirect[1], 0.20f, 0.08f);
        EXPECT_NEAR(f3.geomIndirect[2], 1.28f, 0.15f) << "cameraCut did not reset NRD diffuse history";
        EXPECT_NEAR(f3.geomRoughSpec[0], 1.20f, 0.15f) << "cameraCut did not reset NRD specular history";
        EXPECT_NEAR(f3.geomRoughSpec[2], 0.40f, 0.10f);

        // Frame 4: toggle temporal jitter off + step change -> NRD must reset history immediately.
        view.setTemporalJitter(false);
        gNrdPassTestState.diffuseRadiance = {1.6f, 0.4f, 0.2f};
        gNrdPassTestState.specularRadiance = {0.3f, 0.9f, 0.1f};
        const auto f4 = runFrame();
        EXPECT_EQ(gNrdPassTestState.observedJitterEnabled, 0u);
        EXPECT_NEAR(f4.geomIndirect[0], 0.80f, 0.12f) << "jitter toggle did not reset NRD history";
        EXPECT_NEAR(f4.geomIndirect[2], 0.16f, 0.08f) << "jitter toggle did not reset NRD history";
    }

    // Part B: roughSpecular == false default mode on LumenNRDCompositePass (no denoisedSpecular wired).
    {
        gNrdPassTestState = {};
        render::RenderGraph graph = buildGraph(false, render::RenderGraphProperties::object());
        render::RenderGraphExecutor executor;
        std::string log;
        ASSERT_TRUE(executor.compile(*device, graph, kWidth, kHeight, log)) << log;
        ASSERT_TRUE(executor.execute({
            .graphicsQueue = device->getQueue(render::QueueType::Graphics),
            .computeQueue = device->getQueue(render::QueueType::Compute),
        }));
        ASSERT_TRUE(executor.waitForSubmittedWork(10'000'000'000ull));
        auto* colorRes = executor.outputResource("Readback.colorBuf");
        ASSERT_NE(colorRes, nullptr);
        ASSERT_NE(colorRes->buffer, nullptr);
        colorRes->buffer->invalidate();
        const auto* raw = static_cast<const float*>(colorRes->buffer->map());
        ASSERT_NE(raw, nullptr);
        const size_t geomBase = (16u * kWidth + 8u) * 4u;
        const size_t skyBase = (16u * kWidth + 24u) * 4u;
        EXPECT_NEAR(raw[geomBase + 0u], 1.30f, 0.12f);
        EXPECT_NEAR(raw[geomBase + 1u], 0.45f, 0.08f);
        EXPECT_NEAR(raw[geomBase + 2u], 0.50f, 0.10f);
        EXPECT_FLOAT_EQ(raw[geomBase + 3u], 1.0f);
        for (size_t c = 0; c < 4u; ++c) {
            EXPECT_FLOAT_EQ(raw[skyBase + c], gNrdPassTestState.skyDirectColor[c]);
        }
        colorRes->buffer->unmap();
    }

    EXPECT_EQ(validationErrors.load(), 0u) << "Vulkan validation reported errors in NRDDenoisePass/LumenNRDCompositePass";
}
} // namespace
} // namespace metallic::tests
