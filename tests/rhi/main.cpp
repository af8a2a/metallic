#include "Runtime/Render/Profiling/RHIProfiling.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "harness/GTestHtmlReport.h"
#include "harness/VulkanDiagnostics.h"
#include "RHITest.h"
#include "SharedPreviewDevice.h"
#include "harness/Runner.h"
#include "Runtime/Render/Profiling/NsightGraphicsCapture.h"
#include "Runtime/Task/TaskSystem.h"

#include <SDL3/SDL.h>
#include <gtest/gtest.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <exception>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace metallic::tests {

const char* toString(render::Result<> result)
{
    return render::resultToString(result);
}

const char* toString(RHITestType type)
{
    switch (type) {
    case RHITestType::Validation:
        return "validation";
    case RHITestType::Resource:
        return "resource";
    case RHITestType::Command:
        return "command";
    case RHITestType::Rendering:
        return "rendering";
    }

    return "unknown";
}

} // namespace metallic::tests

namespace {

namespace render = metallic::render;

struct Options {
    bool enableValidation = true;
    bool enableStreamline = false;
    bool enableBindless = false;
    bool enableRealtime = false;
    bool enableNsightCapture = false;
    bool exportNsightCapture = false;
    bool enableAsyncCompute = false;
    bool enableAftermath = false;
    bool preferUnifiedImageLayouts = true;
    bool requireAll = false;
    bool enableHtmlReport = true;
    std::filesystem::path outputDirectory = "rhi-test-output";
};

void printRhiUsage()
{
    spdlog::info(
        "Metallic RHI options:\n"
        "  --output-dir <path>      Write images and HTML reports to <path>\n"
        "  --rhi-no-validation      Disable Vulkan validation for RHI tests\n"
        "  --rhi-validation         Enable Vulkan validation for RHI tests\n"
        "  --rhi-streamline         Enable Streamline, bindless heap and ray queries\n"
        "  --rhi-bindless           Enable bindless heap without Streamline\n"
        "  --rhi-optimal-layouts    Force optimal layouts on the shared test device\n"
        "  --rhi-realtime           Enable the realtime raster + DLSS test device\n"
        "  --rhi-nsight-capture     Inject Nsight Graphics for local diagnostics\n"
        "  --rhi-nsight-export      Inject and export a portable Sponza realtime frame\n"
        "  --rhi-async-compute      Enable an independent compute queue like the editor\n"
        "  --rhi-aftermath          Enable Aftermath GPU crash diagnostics like the editor\n"
        "  --rhi-require-all        Fail with non-zero exit if any selected test is skipped\n"
        "  --rhi-no-html-report     Skip HTML report generation and output-dir artifact scanning\n"
        "  --rhi-html-report        Enable HTML report generation (default)\n"
        "\n"
        "GoogleTest options replace the old custom runner flags:\n"
        "  --gtest_list_tests       List registered tests\n"
        "  --gtest_filter=<filter>  Run a subset of tests");
}

bool parseArguments(int argc, char** argv, Options& options, std::vector<std::string>& gtestArguments)
{
    gtestArguments.clear();
    gtestArguments.emplace_back(argv[0]);
    bool hasLegacyFilter = false;

    for (int index = 1; index < argc; ++index) {
        const std::string_view argument(argv[index]);
        if (argument == "--rhi-no-validation") {
            options.enableValidation = false;
            continue;
        }
        if (argument == "--rhi-validation") {
            options.enableValidation = true;
            continue;
        }
        if (argument == "--rhi-optimal-layouts") {
            options.preferUnifiedImageLayouts = false;
            continue;
        }
        if (argument == "--rhi-bindless") {
            options.enableBindless = true;
            continue;
        }
        if (argument == "--rhi-streamline") {
            options.enableStreamline = true;
            continue;
        }
        if (argument == "--rhi-realtime") {
            options.enableRealtime = true;
            options.enableStreamline = true;
            continue;
        }
        if (argument == "--rhi-nsight-capture" || argument == "--rhi-nsight-export") {
            options.enableNsightCapture = true;
            options.exportNsightCapture |= argument == "--rhi-nsight-export";
            continue;
        }
        if (argument == "--rhi-async-compute") {
            options.enableAsyncCompute = true;
            continue;
        }
        if (argument == "--rhi-aftermath") {
            options.enableAftermath = true;
            continue;
        }
        if (argument == "--rhi-require-all") {
            options.requireAll = true;
            continue;
        }
        if (argument == "--rhi-no-html-report") {
            options.enableHtmlReport = false;
            continue;
        }
        if (argument == "--rhi-html-report") {
            options.enableHtmlReport = true;
            continue;
        }
        if (argument == "--output-dir") {
            if (index + 1 >= argc) {
                spdlog::error("--output-dir requires a value");
                return false;
            }
            options.outputDirectory = argv[++index];
            continue;
        }
        if (argument.starts_with("--output-dir=")) {
            options.outputDirectory = std::string(argument.substr(13));
            continue;
        }

        if (argument == "--list") {
            gtestArguments.emplace_back("--gtest_list_tests");
            continue;
        }
        if (argument == "--filter") {
            if (index + 1 >= argc) {
                spdlog::error("--filter requires a value");
                return false;
            }
            gtestArguments.emplace_back(std::string("--gtest_filter=*") + argv[++index] + "*");
            hasLegacyFilter = true;
            continue;
        }
        if (argument.starts_with("--filter=")) {
            gtestArguments.emplace_back(
                std::string("--gtest_filter=*") + std::string(argument.substr(9)) + "*");
            hasLegacyFilter = true;
            continue;
        }
        if (argument == "--help" || argument == "-h") {
            printRhiUsage();
        }

        gtestArguments.emplace_back(argument);
    }

    if (hasLegacyFilter || options.requireAll) {
        // A legacy regression filter or --rhi-require-all must select tests by
        // default. Prepend the policy so explicit GoogleTest CLI options can
        // still override it.
        gtestArguments.insert(gtestArguments.begin() + 1, "--gtest_fail_if_no_test_selected");
    }
    return true;
}

std::vector<char*> makeMutableArgv(std::vector<std::string>& arguments)
{
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) {
        argv.push_back(argument.data());
    }
    return argv;
}

const char* suiteNameFor(metallic::tests::RHITestType type)
{
    switch (type) {
    case metallic::tests::RHITestType::Validation:
        return "RHIValidation";
    case metallic::tests::RHITestType::Resource:
        return "RHIResource";
    case metallic::tests::RHITestType::Command:
        return "RHICommand";
    case metallic::tests::RHITestType::Rendering:
        return "RHIRendering";
    }

    return "RHIUnknown";
}

class RHITestEnvironment : public ::testing::Environment {
public:
    explicit RHITestEnvironment(Options options, render::profiling::NsightGraphicsCapture* capture)
        : options_(std::move(options)), nsightCapture_(capture)
    {
    }

    void SetUp() override
    {
        if (!SDL_Init(SDL_INIT_VIDEO)) {
            skipReason_ = std::string("SDL_Init failed: ") + SDL_GetError();
            return;
        }
        sdlInitialized_ = true;

        render::Result<> result = render::createDevice(render::DeviceDesc{
                .applicationName = "Metallic RHI Tests",
                .enableValidation = options_.enableValidation,
                .enableBindlessDescriptorHeap = options_.enableStreamline || options_.enableBindless,
                .enableMeshShader = options_.enableRealtime,
                .enableTaskShader = options_.enableRealtime,
                .enableTaskShaderSubgroupBallot = options_.enableRealtime,
                .enableGeometryShader = options_.enableRealtime,
                .enableSubgroupSizeControl = options_.enableRealtime,
                .enableComputeFullSubgroups = options_.enableRealtime,
                .enableRayTracingAccelerationStructure = options_.enableStreamline,
                .enableRayQuery = options_.enableStreamline,
                .enableClusterAccelerationStructure = options_.enableRealtime,
                .validationSink = {.callback = [](void* data, const render::ValidationMessage& message) noexcept {
                    if (message.messageIdName != nullptr && std::strstr(message.messageIdName, "VUID-") != nullptr) {
                        ++*static_cast<std::atomic_uint*>(data);
                    }
                }, .context = &validationMessageCount_},
                .enableAsyncCompute = options_.enableAsyncCompute,
                .enableStreamline = options_.enableStreamline,
                .enableAftermath = options_.enableAftermath,
                .backendExtensions = render::vulkan::VulkanDeviceExtensions{
                    .preferUnifiedImageLayouts = options_.preferUnifiedImageLayouts,
                },
            }).transform([&](auto rhiValue) { device_ = std::move(rhiValue); });
        if (!result) {
            const std::string message = std::string("createDevice returned ") + metallic::tests::toString(result);
            if (render::hasError(result, render::Error::Unsupported)) {
                skipReason_ = message;
            } else {
                setupFailure_ = message;
            }
            return;
        }

        if (options_.enableAftermath && !render::vulkan::deviceCapabilities(*device_).aftermath) {
            skipReason_ = "Requested Nsight Aftermath diagnostics are unavailable";
            return;
        }
        graphicsQueue_ = device_->getQueue(render::QueueType::Graphics);
        if (graphicsQueue_ == nullptr) {
            setupFailure_ = "no graphics queue is available";
            return;
        }

        std::error_code outputDirError;
        if (!options_.outputDirectory.empty()) {
            std::filesystem::create_directories(options_.outputDirectory, outputDirError);
            if (outputDirError) {
                setupFailure_ = std::string("failed to create output directory '") +
                    options_.outputDirectory.string() + "': " + outputDirError.message();
                return;
            }
        }

        context_ = std::make_unique<metallic::tests::RHITestContext>(
            metallic::tests::RHITestContext{
                .device = *device_,
                .graphicsQueue = *graphicsQueue_,
                .outputDirectory = options_.outputDirectory,
                .enableValidation = options_.enableValidation,
                .validationMessageCount = &validationMessageCount_,
                .nsightCapture = nsightCapture_,
            });
    }

    void TearDown() override
    {
        context_.reset();
        graphicsQueue_ = nullptr;
        {
            std::lock_guard lock(sharedPreviewMutex_);
            for (auto& entry : sharedPreviewDevices_) {
                if (entry.device != nullptr) {
                    (void)entry.device->waitIdle();
                    entry.device.reset();
                }
            }
            sharedPreviewDevices_.clear();
            for (auto& entry : sharedTestDevices_) {
                if (entry.device != nullptr) {
                    (void)entry.device->waitIdle();
                    entry.device.reset();
                }
            }
            sharedTestDevices_.clear();
        }
        if (device_ != nullptr) {
            (void)device_->waitIdle();
            device_.reset();
        }
        if (sdlInitialized_) {
            SDL_Quit();
            sdlInitialized_ = false;
        }
    }

    render::Result<render::Device*> acquireSharedPreviewDevice(
        bool enableValidation,
        bool enableRayQuery,
        bool enableAftermath,
        bool enableSynchronizationValidation,
        render::ValidationSink validationSink,
        bool enableStreamline)
    {
        if (!sdlInitialized_ || enableStreamline) {
            return nullptr;
        }
        if (enableValidation && validationSink.callback != nullptr) {
            return nullptr;
        }
        const SharedPreviewDeviceKey key{
            .enableValidation = enableValidation,
            .enableRayQuery = enableRayQuery,
            .enableAftermath = enableAftermath,
            .enableSynchronizationValidation = enableValidation && enableSynchronizationValidation,
        };
        std::lock_guard lock(sharedPreviewMutex_);
        for (const auto& entry : sharedPreviewDevices_) {
            if (entry.key == key) {
                if (entry.unsupportedError.has_value()) {
                    return std::unexpected(*entry.unsupportedError);
                }
                recordTouchedLocked(key);
                return entry.device.get();
            }
        }
        auto created = render::createDevice(render::RenderGraphPreviewRenderer::defaultDeviceDesc(
            key.enableValidation,
            key.enableRayQuery,
            key.enableAftermath,
            key.enableSynchronizationValidation,
            {},
            false));
        if (!created) {
            if (render::hasError(created, render::Error::Unsupported)) {
                sharedPreviewDevices_.push_back(SharedPreviewDeviceEntry{
                    .key = key,
                    .device = nullptr,
                    .unsupportedError = created.error(),
                });
            }
            return std::unexpected(created.error());
        }
        render::Device* pointer = created->get();
        sharedPreviewDevices_.push_back(SharedPreviewDeviceEntry{
            .key = key,
            .device = std::move(*created),
            .unsupportedError = std::nullopt,
        });
        recordTouchedLocked(key);
        return pointer;
    }

    render::Result<render::Device*> acquireSharedTestDevice(const render::DeviceDesc& desc)
    {
        if (!sdlInitialized_ || desc.enableStreamline || !desc.enableShaderObject) {
            return nullptr;
        }
        if (desc.enableValidation && desc.validationSink.callback != nullptr) {
            return nullptr;
        }
        bool preferUnifiedImageLayouts = true;
        if (desc.backendExtensions.has_value()) {
            const auto* vkExt = std::any_cast<render::vulkan::VulkanDeviceExtensions>(&desc.backendExtensions);
            if (vkExt == nullptr || vkExt->shaderPrintf != nullptr) {
                return nullptr;
            }
            preferUnifiedImageLayouts = vkExt->preferUnifiedImageLayouts;
        }
        if (!isDefaultMemoryBudget(desc.memoryBudget)) {
            return nullptr;
        }
        const SharedTestDeviceKey key{
            .enableValidation = desc.enableValidation,
            .enableSynchronizationValidation = desc.enableValidation && desc.enableSynchronizationValidation,
            .enableBindlessDescriptorHeap = desc.enableBindlessDescriptorHeap,
            .enableShaderObject = desc.enableShaderObject,
            .enableMeshShader = desc.enableMeshShader,
            .enableTaskShader = desc.enableTaskShader,
            .enableTaskShaderSubgroupBallot = desc.enableTaskShaderSubgroupBallot,
            .enableGeometryShader = desc.enableGeometryShader,
            .enableSubgroupSizeControl = desc.enableSubgroupSizeControl,
            .enableComputeFullSubgroups = desc.enableComputeFullSubgroups,
            .preferredTaskSubgroupSize = desc.preferredTaskSubgroupSize,
            .enableRayTracingAccelerationStructure = desc.enableRayTracingAccelerationStructure,
            .enableRayQuery = desc.enableRayQuery,
            .enableRayTracingPipeline = desc.enableRayTracingPipeline,
            .enableRayTracingInvocationReorder = desc.enableRayTracingInvocationReorder,
            .enableClusterAccelerationStructure = desc.enableClusterAccelerationStructure,
            .enablePartitionedAccelerationStructure = desc.enablePartitionedAccelerationStructure,
            .enableAsyncCompute = desc.enableAsyncCompute,
            .enableDeviceGeneratedCommands = desc.enableDeviceGeneratedCommands,
            .enableAftermath = desc.enableAftermath,
            .enablePipelineBinary = desc.enablePipelineBinary,
            .preferUnifiedImageLayouts = preferUnifiedImageLayouts,
        };
        std::lock_guard lock(sharedPreviewMutex_);
        for (const auto& entry : sharedTestDevices_) {
            if (entry.key == key) {
                if (entry.unsupportedError.has_value()) {
                    return std::unexpected(*entry.unsupportedError);
                }
                recordTouchedTestLocked(key);
                return entry.device.get();
            }
        }
        render::DeviceDesc normalizedDesc = desc;
        normalizedDesc.applicationName = "Metallic Shared Test Device";
        normalizedDesc.enableSynchronizationValidation = key.enableSynchronizationValidation;
        normalizedDesc.validationSink = {};
        auto created = render::createDevice(normalizedDesc);
        if (!created) {
            if (render::hasError(created, render::Error::Unsupported)) {
                sharedTestDevices_.push_back(SharedTestDeviceEntry{
                    .key = key,
                    .device = nullptr,
                    .unsupportedError = created.error(),
                });
            }
            return std::unexpected(created.error());
        }
        render::Device* pointer = created->get();
        sharedTestDevices_.push_back(SharedTestDeviceEntry{
            .key = key,
            .device = std::move(*created),
            .unsupportedError = std::nullopt,
        });
        recordTouchedTestLocked(key);
        return pointer;
    }

    void onTestStart()
    {
        std::lock_guard lock(sharedPreviewMutex_);
        touchedSharedPreviewKeys_.clear();
        touchedSharedTestKeys_.clear();
        rhiAdapterEntered_ = false;
        rhiAdapterCompleted_ = false;
    }

    void markRhiAdapterEntered()
    {
        std::lock_guard lock(sharedPreviewMutex_);
        rhiAdapterEntered_ = true;
    }

    void markRhiAdapterCompleted()
    {
        std::lock_guard lock(sharedPreviewMutex_);
        rhiAdapterCompleted_ = true;
    }

    void onTestEnd(const ::testing::TestInfo& testInfo)
    {
        const ::testing::TestResult* testResult = testInfo.result();
        bool sehOrDeviceResourceFailure = false;
        const char* resetReason = nullptr;
        if (testResult != nullptr && testResult->Failed()) {
            const int partCount = testResult->total_part_count();
            for (int index = 0; index < partCount; ++index) {
                const ::testing::TestPartResult& part = testResult->GetTestPartResult(index);
                if (!part.failed()) {
                    continue;
                }
                const std::string_view message = part.message() != nullptr ? part.message() : "";
                if (message.find("SEH exception") != std::string_view::npos) {
                    sehOrDeviceResourceFailure = true;
                    resetReason = "SEH exception";
                    break;
                }
                if (message.find("OutOfMemory") != std::string_view::npos ||
                    message.find("DeviceLost") != std::string_view::npos) {
                    sehOrDeviceResourceFailure = true;
                    resetReason = "OutOfMemory/DeviceLost";
                    break;
                }
            }
        }

        std::lock_guard lock(sharedPreviewMutex_);
        const bool abortedBeforeCleanup = rhiAdapterEntered_ && !rhiAdapterCompleted_;
        if (abortedBeforeCleanup && resetReason == nullptr) {
            resetReason = "aborted test body";
        }
        if ((abortedBeforeCleanup || sehOrDeviceResourceFailure) &&
            (!touchedSharedPreviewKeys_.empty() || !touchedSharedTestKeys_.empty())) {
            size_t resetCount = 0;
            for (const SharedPreviewDeviceKey& key : touchedSharedPreviewKeys_) {
                for (auto it = sharedPreviewDevices_.begin(); it != sharedPreviewDevices_.end(); ++it) {
                    if (it->key == key && it->device != nullptr) {
                        (void)it->device->waitIdle();
                        it->device.reset();
                        sharedPreviewDevices_.erase(it);
                        ++resetCount;
                        break;
                    }
                }
            }
            for (const SharedTestDeviceKey& key : touchedSharedTestKeys_) {
                for (auto it = sharedTestDevices_.begin(); it != sharedTestDevices_.end(); ++it) {
                    if (it->key == key && it->device != nullptr) {
                        (void)it->device->waitIdle();
                        it->device.reset();
                        sharedTestDevices_.erase(it);
                        ++resetCount;
                        break;
                    }
                }
            }
            if (resetCount > 0) {
                spdlog::info(
                    "[SharedPreviewDevice] Reset {} shared device(s) after {} in {}.{}",
                    resetCount,
                    resetReason != nullptr ? resetReason : "abnormal failure",
                    testInfo.test_suite_name(),
                    testInfo.name());
            }
        }
        touchedSharedPreviewKeys_.clear();
        touchedSharedTestKeys_.clear();
        rhiAdapterEntered_ = false;
        rhiAdapterCompleted_ = false;
    }

    metallic::tests::RHITestContext* context() const
    {
        return context_.get();
    }

    const std::string& skipReason() const
    {
        return skipReason_;
    }

    const std::string& setupFailure() const
    {
        return setupFailure_;
    }

private:
    struct SharedPreviewDeviceKey {
        bool enableValidation = false;
        bool enableRayQuery = false;
        bool enableAftermath = false;
        bool enableSynchronizationValidation = false;
        bool operator==(const SharedPreviewDeviceKey&) const = default;
    };
    struct SharedPreviewDeviceEntry {
        SharedPreviewDeviceKey key;
        std::unique_ptr<render::Device> device;
        std::optional<render::Error> unsupportedError;
    };
    struct SharedTestDeviceKey {
        bool enableValidation = false;
        bool enableSynchronizationValidation = false;
        bool enableBindlessDescriptorHeap = false;
        bool enableShaderObject = true;
        bool enableMeshShader = false;
        bool enableTaskShader = false;
        bool enableTaskShaderSubgroupBallot = false;
        bool enableGeometryShader = false;
        bool enableSubgroupSizeControl = false;
        bool enableComputeFullSubgroups = false;
        uint32_t preferredTaskSubgroupSize = 0;
        bool enableRayTracingAccelerationStructure = false;
        bool enableRayQuery = false;
        bool enableRayTracingPipeline = false;
        bool enableRayTracingInvocationReorder = false;
        bool enableClusterAccelerationStructure = false;
        bool enablePartitionedAccelerationStructure = false;
        bool enableAsyncCompute = false;
        bool enableDeviceGeneratedCommands = true;
        bool enableAftermath = false;
        bool enablePipelineBinary = false;
        bool preferUnifiedImageLayouts = true;
        bool operator==(const SharedTestDeviceKey&) const = default;
    };
    struct SharedTestDeviceEntry {
        SharedTestDeviceKey key;
        std::unique_ptr<render::Device> device;
        std::optional<render::Error> unsupportedError;
    };

    static bool isDefaultMemoryBudget(const render::MemoryBudgetPolicy& policy) noexcept
    {
        const render::MemoryBudgetPolicy defaults{};
        return policy.enabled == defaults.enabled &&
            policy.safetyBytes == defaults.safetyBytes &&
            policy.graphReserveBytes == defaults.graphReserveBytes &&
            policy.externalFeatureReserveBytes == defaults.externalFeatureReserveBytes &&
            policy.materialImageOverheadBytes == defaults.materialImageOverheadBytes &&
            policy.deviceLocalHeapLimitBytes == defaults.deviceLocalHeapLimitBytes;
    }

    void recordTouchedLocked(const SharedPreviewDeviceKey& key)
    {
        if (std::find(touchedSharedPreviewKeys_.begin(), touchedSharedPreviewKeys_.end(), key) ==
            touchedSharedPreviewKeys_.end()) {
            touchedSharedPreviewKeys_.push_back(key);
        }
    }

    void recordTouchedTestLocked(const SharedTestDeviceKey& key)
    {
        if (std::find(touchedSharedTestKeys_.begin(), touchedSharedTestKeys_.end(), key) ==
            touchedSharedTestKeys_.end()) {
            touchedSharedTestKeys_.push_back(key);
        }
    }

    Options options_;
    render::profiling::NsightGraphicsCapture* nsightCapture_ = nullptr;
    bool sdlInitialized_ = false;
    std::atomic_uint validationMessageCount_ = 0;
    std::unique_ptr<render::Device> device_;
    render::Queue* graphicsQueue_ = nullptr;
    std::unique_ptr<metallic::tests::RHITestContext> context_;
    std::mutex sharedPreviewMutex_;
    std::vector<SharedPreviewDeviceEntry> sharedPreviewDevices_;
    std::vector<SharedPreviewDeviceKey> touchedSharedPreviewKeys_;
    std::vector<SharedTestDeviceEntry> sharedTestDevices_;
    std::vector<SharedTestDeviceKey> touchedSharedTestKeys_;
    bool rhiAdapterEntered_ = false;
    bool rhiAdapterCompleted_ = false;
    std::string skipReason_;
    std::string setupFailure_;
};

class SharedPreviewDeviceRecoveryListener : public ::testing::EmptyTestEventListener {
public:
    explicit SharedPreviewDeviceRecoveryListener(RHITestEnvironment* environment)
        : environment_(environment)
    {
    }

    void OnTestStart(const ::testing::TestInfo&) override
    {
        if (environment_ != nullptr) {
            environment_->onTestStart();
        }
    }

    void OnTestEnd(const ::testing::TestInfo& testInfo) override
    {
        if (environment_ != nullptr) {
            environment_->onTestEnd(testInfo);
        }
    }

private:
    RHITestEnvironment* environment_ = nullptr;
};

RHITestEnvironment* gEnvironment = nullptr;

class RHIGTestAdapter : public ::testing::Test {
public:
    explicit RHIGTestAdapter(std::unique_ptr<metallic::tests::RHITest> test)
        : test_(std::move(test))
    {
    }

protected:
    void TestBody() override
    {
        if (gEnvironment == nullptr) {
            FAIL() << "RHI test environment is missing";
            return;
        }
        if (!gEnvironment->setupFailure().empty()) {
            FAIL() << gEnvironment->setupFailure();
            return;
        }
        if (!gEnvironment->skipReason().empty()) {
            GTEST_SKIP() << gEnvironment->skipReason();
        }

        metallic::tests::RHITestContext* context = gEnvironment->context();
        if (context == nullptr) {
            FAIL() << "RHI test context is unavailable";
            return;
        }

        metallic::tests::RHITestResult result;
        gEnvironment->markRhiAdapterEntered();
        try {
            test_->init(*context);
            result = test_->run(*context);
        } catch (const std::exception& exception) {
            result = metallic::tests::RHITestResult::fail(exception.what());
        } catch (...) {
            result = metallic::tests::RHITestResult::fail("unknown exception");
        }

        try {
            test_->cleanup(*context);
        } catch (const std::exception& exception) {
            if (result.passed || result.skipped) {
                result = metallic::tests::RHITestResult::fail(
                    std::string("cleanup failed: ") + exception.what());
            }
        } catch (...) {
            if (result.passed || result.skipped) {
                result = metallic::tests::RHITestResult::fail("cleanup failed with unknown exception");
            }
        }
        gEnvironment->markRhiAdapterCompleted();

        if (result.skipped) {
            GTEST_SKIP() << result.message;
        }
        EXPECT_TRUE(result.passed) << result.message;
        if (!result.message.empty()) {
            RecordProperty("message", result.message);
        }
    }

private:
    std::unique_ptr<metallic::tests::RHITest> test_;
};

void registerRhiTests()
{
    using metallic::tests::RHITestRegistry;

    for (const RHITestRegistry::Factory& factory : RHITestRegistry::factories()) {
        std::unique_ptr<metallic::tests::RHITest> prototype = factory();
        if (prototype == nullptr || prototype->name == nullptr) {
            continue;
        }

        const char* suiteName = suiteNameFor(prototype->type);
        const std::string testName = prototype->name;
        ::testing::RegisterTest(
            suiteName,
            testName.c_str(),
            nullptr,
            nullptr,
            __FILE__,
            __LINE__,
            [factory]() -> RHIGTestAdapter* {
                return new RHIGTestAdapter(factory());
            });
    }
}

} // namespace

namespace metallic::tests {

render::Result<render::Device*> acquireSharedPreviewDevice(
    bool enableValidation,
    bool enableRayQuery,
    bool enableAftermath,
    bool enableSynchronizationValidation,
    render::ValidationSink validationSink,
    bool enableStreamline)
{
    if (gEnvironment == nullptr) {
        return nullptr;
    }
    return gEnvironment->acquireSharedPreviewDevice(
        enableValidation,
        enableRayQuery,
        enableAftermath,
        enableSynchronizationValidation,
        validationSink,
        enableStreamline);
}

render::Result<render::Device*> acquireSharedTestDevice(const render::DeviceDesc& desc)
{
    if (gEnvironment == nullptr) {
        return nullptr;
    }
    return gEnvironment->acquireSharedTestDevice(desc);
}

} // namespace metallic::tests

int main(int argc, char** argv)
{
    metallic::render::profiling::initializeRHIProfiling();
    if (const auto result = metallic::tests::bench::runIfRequested(argc, argv)) { return *result; }
    Options options;
    std::vector<std::string> gtestArguments;
    if (!parseArguments(argc, argv, options, gtestArguments)) {
        return 1;
    }

    std::vector<char*> gtestArgv = makeMutableArgv(gtestArguments);
    int gtestArgc = static_cast<int>(gtestArgv.size());
    ::testing::InitGoogleTest(&gtestArgc, gtestArgv.data());

    render::profiling::NsightGraphicsCapture nsightCapture;
    if (options.enableNsightCapture && !GTEST_FLAG_GET(list_tests)) {
        std::string error;
        // Nsight write-watch adds a host import to dedicated allocations,
        // which violates VUID-VkMemoryAllocateInfo-pNext-02806 under validation.
        // Nsight 2026.4.0/1 retains VkEvents for portable CLAS tracking until
        // device destruction. Only exported captures need cross-machine replay.
        if (!nsightCapture.initializeBeforeGraphics(
                {.outputDirectory = options.outputDirectory / "nsight", .showHud = false,
                    .disableVulkanWriteWatch = options.enableValidation,
                    .nonPortable = !options.exportNsightCapture}, error)) {
            spdlog::error("RHI Nsight Graphics capture initialization failed: {}", error);
            return 1;
        }
        spdlog::info("RHI Nsight Graphics capture injection enabled before test device creation (portable={})",
            options.exportNsightCapture);
    }

    registerRhiTests();

    auto* environment = new RHITestEnvironment(options, options.exportNsightCapture ? &nsightCapture : nullptr);
    gEnvironment = environment;
    ::testing::AddGlobalTestEnvironment(environment);
    if (!GTEST_FLAG_GET(list_tests)) {
        ::testing::UnitTest::GetInstance()->listeners().Append(new SharedPreviewDeviceRecoveryListener(environment));
    }

    const auto taskInitialization = metallic::task::initializeTaskSystem();
    if (!taskInitialization) {
        spdlog::error("TaskSystem initialization failed: {}", taskInitialization.error().message);
        return 1;
    }
    std::shared_ptr<metallic::tests::bench::GTestHtmlState> report;
    if (options.enableHtmlReport && !GTEST_FLAG_GET(list_tests)) {
        report = metallic::tests::bench::installGTestHtmlReport(options.outputDirectory, "legacy", [environment] {
            if (!environment->context()) { return metallic::tests::bench::Json::object(); }
            auto device = metallic::tests::bench::describeDevice(environment->context()->device, {"legacy", {}});
            device.erase("capabilities"); // No legacy requested-feature provenance is inferred.
            return device;
        });
    }
    const int result = RUN_ALL_TESTS();
    const int skippedCount = ::testing::UnitTest::GetInstance()->skipped_test_count();
    const bool skippedFailure = options.requireAll && !GTEST_FLAG_GET(list_tests) && skippedCount > 0;
    if (skippedFailure) {
        spdlog::error("--rhi-require-all rejected {} skipped test(s)", skippedCount);
    }
    metallic::task::shutdownTaskSystem();
    return (result || (report && report->failed) || skippedFailure) ? 1 : 0;
}
