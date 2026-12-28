#include "RHITest.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanDLSSNR.h"
#include "Runtime/Render/RenderGraph/RenderGraphExecutor.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "json.hpp"
#include <fstream>

namespace metallic::tests {
namespace {
using namespace render;
constexpr uint64_t kMiB = 1024 * 1024;

class MemoryBudgetTest final : public RHITest {
public:
    MemoryBudgetTest() { type = RHITestType::Resource; name = "unified_memory_budget"; }
    RHITestResult run(RHITestContext& context) override
    {
        auto& device = context.device;
        const auto initial = device.memoryBudget();
        if (initial.primaryDeviceLocalHeap == UINT32_MAX || initial.availableBytes < 64 * kMiB) {
            return RHITestResult::skip("Needs a device-local heap with 64 MiB headroom");
        }
        struct Restore {
            Device& device;
            MemoryBudgetPolicy policy;
            ~Restore() { device.setMemoryBudgetPolicy(policy); }
        } restore{device, initial.policy};
        auto policy = initial.policy;
        policy.enabled = true;
        policy.safetyBytes = kMiB;
        policy.deviceLocalHeapLimitBytes = initial.heaps[initial.primaryDeviceLocalHeap].usageBytes + 32 * kMiB;
        device.setMemoryBudgetPolicy(policy);
        MemoryBudgetReservation future;
        if (!device.reserveMemoryBudget(24 * kMiB).transform([&](auto rhiValue) { future = std::move(rhiValue); })) { return RHITestResult::fail("Cannot reserve test headroom"); }
        MemoryBudgetReservation moved = std::move(future);
        if (future || !moved || device.memoryBudget().reservedBytes != initial.reservedBytes + 24 * kMiB) {
            return RHITestResult::fail("Reservation move lost or duplicated credits");
        }
        std::unique_ptr<Buffer> rejected;
        auto result = device.createBuffer({.size = 16 * kMiB, .usage = BufferUsageBits::Storage,
            .memoryDomain = MemoryBudgetDomain::Geometry}).transform([&](auto rhiValue) { rejected = std::move(rhiValue); });
        if (!hasError(result, Error::OutOfMemory) || rejected) {
            return RHITestResult::fail("Geometry consumed reserved feature headroom");
        }
        std::unique_ptr<Texture> rejectedTexture;
        result = device.createTexture({.usage = TextureUsageBits::Sampled, .format = Format::RGBA8Unorm,
            .width = 2048, .height = 2048, .memoryDomain = MemoryBudgetDomain::MaterialTextures}).transform([&](auto rhiValue) { rejectedTexture = std::move(rhiValue); });
        if (!hasError(result, Error::OutOfMemory) || rejectedTexture) {
            return RHITestResult::fail("Textures bypassed the shared budget");
        }
        moved.reset();
        std::unique_ptr<Buffer> geometry;
        if (!device.createBuffer({.size = 4 * kMiB, .usage = BufferUsageBits::Storage,
                .memoryDomain = MemoryBudgetDomain::Geometry}).transform([&](auto rhiValue) { geometry = std::move(rhiValue); })) {
            return RHITestResult::fail("Released reservation did not restore allocation headroom");
        }
        const auto beforeMove = device.memoryBudget();
        uint64_t domainBytes = 0, localBytes = 0;
        for (const auto& allocation : beforeMove.domains) {
            domainBytes += allocation.allocationBytes;
            localBytes += allocation.deviceLocalBytes;
        }
        if (beforeMove.trackedAllocationBytes != domainBytes || beforeMove.trackedDeviceLocalBytes != localBytes ||
            beforeMove.peakTrackedAllocationBytes < domainBytes || beforeMove.peakTrackedDeviceLocalBytes < localBytes ||
            beforeMove.trackedDeviceLocalBytes <= initial.trackedDeviceLocalBytes) {
            return RHITestResult::fail("Simultaneous allocation ledger or lifetime high-water omitted live geometry");
        }
        const size_t domain = size_t(MemoryBudgetDomain::Geometry);
        std::shared_ptr<Buffer> retained = std::move(geometry);
        if (device.memoryBudget().domains[domain].allocationBytes != beforeMove.domains[domain].allocationBytes) {
            return RHITestResult::fail("Retained old resource was prematurely removed from accounting");
        }
        retained.reset();
        if (device.memoryBudget().domains[domain].allocationBytes != initial.domains[domain].allocationBytes) {
            return RHITestResult::fail("Resource destruction did not release domain accounting");
        }
        // Move assignment must release the overwritten Vulkan allocation too.
        std::unique_ptr<Buffer> a, b;
        const BufferDesc buffer{.size = kMiB, .usage = BufferUsageBits::Storage, .memoryDomain = MemoryBudgetDomain::Geometry};
        if (!device.createBuffer(buffer).transform([&](auto rhiValue) { a = std::move(rhiValue); }) || !device.createBuffer(buffer).transform([&](auto rhiValue) { b = std::move(rhiValue); })) {
            return RHITestResult::fail("Move-assignment fixture allocation failed");
        }
        *a = std::move(*b);
        a.reset(); b.reset();
        std::unique_ptr<Texture> x, y;
        const TextureDesc texture{.usage = TextureUsageBits::Sampled, .format = Format::RGBA8Unorm,
            .width = 64, .height = 64, .memoryDomain = MemoryBudgetDomain::MaterialTextures};
        if (!device.createTexture(texture).transform([&](auto rhiValue) { x = std::move(rhiValue); }) || !device.createTexture(texture).transform([&](auto rhiValue) { y = std::move(rhiValue); })) {
            return RHITestResult::fail("Texture move fixture allocation failed");
        }
        *x = std::move(*y);
        x.reset(); y.reset();
        MemoryBudgetReservation impossible;
        if (!hasError(device.reserveMemoryBudget(UINT64_MAX).transform([&](auto rhiValue) { impossible = std::move(rhiValue); }), Error::OutOfMemory) || impossible) {
            return RHITestResult::fail("Oversized reservation was accepted");
        }
        const auto final = device.memoryBudget();
        if (final.trackedAllocationBytes != initial.trackedAllocationBytes ||
            final.trackedDeviceLocalBytes != initial.trackedDeviceLocalBytes ||
            final.peakTrackedAllocationBytes < beforeMove.peakTrackedAllocationBytes ||
            final.peakTrackedDeviceLocalBytes < beforeMove.peakTrackedDeviceLocalBytes) {
            return RHITestResult::fail("Allocation destruction lost simultaneous totals or lifetime high-water");
        }
        for (size_t i = 0; i < final.domains.size(); ++i) {
            if (final.domains[i].allocationBytes != initial.domains[i].allocationBytes ||
                final.domains[i].allocationCount != initial.domains[i].allocationCount) {
                return RHITestResult::fail("Failed or moved allocation leaked in domain ledger");
            }
        }
        if (final.reservedBytes != initial.reservedBytes || final.deniedAllocations < initial.deniedAllocations + 3) {
            return RHITestResult::fail("Failed admission leaked reservation or omitted denial counter");
        }
        std::filesystem::create_directories(context.outputDirectory);
        std::ofstream(context.outputDirectory / "memory-budget.json") << nlohmann::json{
            {"driverBudget", final.driverBudget}, {"heapCount", final.heaps.size()},
            {"deniedAllocations", final.deniedAllocations - initial.deniedAllocations},
            {"peakTrackedAllocationBytes", final.peakTrackedAllocationBytes},
            {"peakTrackedDeviceLocalBytes", final.peakTrackedDeviceLocalBytes},
            {"reservationReleased", true}, {"resourceLedgerRestored", true}}.dump(2);
        return RHITestResult::pass("Shared geometry/texture admission, reservations, retained resources and move/destruction accounting");
    }
};
METALLIC_REGISTER_RHI_TEST(MemoryBudgetTest);

class BudgetHoldPass final : public ComputePass {
public:
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection r;
        auto& out = r.addTextureOutput("out", "dummy").storageWrite().transient(RenderGraphInitialization::FullOverwrite);
        out.format = Format::RGBA16Sfloat;
        auto& mv = r.addTextureOutput("motionVectors", "dummy").storageWrite().transient(RenderGraphInitialization::FullOverwrite);
        mv.format = Format::RG16Sfloat;
        auto& depth = r.addTextureOutput("depth", "dummy").storageWrite().transient(RenderGraphInitialization::FullOverwrite);
        depth.format = Format::R32Sfloat;
        return r;
    }

    Result<> compile(const RenderGraphCompileContext& context, std::string& log) override
    {
        const uint64_t bytes = properties().value("allocBytes", uint64_t(0));
        if (bytes == 0) {
            held_.reset();
            return {};
        }
        auto res = context.device->createBuffer({
            .size = bytes,
            .usage = BufferUsageBits::Storage,
            .memoryLocation = MemoryLocation::Device,
            .memoryDomain = MemoryBudgetDomain::Geometry,
        }).transform([&](auto value) { held_ = std::move(value); });
        if (!res) { log = "BudgetHoldPass allocation failed"; }
        return res;
    }

    Result<> execute(RenderGraphExecutionContext&) override { return {}; }

private:
    std::unique_ptr<Buffer> held_;
};

class BudgetFailPass final : public ComputePass {
public:
    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection r;
        r.addTextureInput("in", "dummy").sampledRead().format = Format::RGBA16Sfloat;
        auto& out = r.addTextureOutput("out", "dummy").storageWrite().transient(RenderGraphInitialization::FullOverwrite);
        out.format = Format::RGBA16Sfloat;
        return r;
    }

    Result<> compile(const RenderGraphCompileContext&, std::string& log) override
    {
        if (properties().value("failOom", false)) {
            log = "Intentional OOM failure";
            return makeError(Error::OutOfMemory);
        }
        return {};
    }

    Result<> execute(RenderGraphExecutionContext&) override { return {}; }
};

class RenderGraphBudgetRecoveryTest final : public RHITest {
public:
    RenderGraphBudgetRecoveryTest()
    {
        type = RHITestType::Resource;
        name = "render_graph_budget_reserve_and_oom_recovery";
    }

    RHITestResult run(RHITestContext& context) override
    {
        auto& device = context.device;
        const auto initial = device.memoryBudget();
        if (initial.primaryDeviceLocalHeap == UINT32_MAX || initial.availableBytes < 160 * kMiB) {
            return RHITestResult::skip("Needs a device-local heap with 160 MiB headroom");
        }

        static const bool registeredHold = registerRenderGraphPassType(
            "BudgetHoldPass", "Allocates configurable Geometry VRAM in compile",
            [] { return std::make_unique<BudgetHoldPass>(); });
        static const bool registeredFail = registerRenderGraphPassType(
            "BudgetFailPass", "Fails compile with OutOfMemory when failOom=true",
            [] { return std::make_unique<BudgetFailPass>(); });
        if (!registeredHold || !registeredFail) {
            return RHITestResult::fail("Failed to register budget recovery test passes");
        }

        // 1. Direct contract check: disabled / unavailable external feature passes must not reserve 512 MiB headroom.
        {
            const auto caps = vulkan::deviceCapabilities(device);
            auto dlssSr = builtin_pass::createStreamlineDlssSrPass();
            auto dlssNr = builtin_pass::createDlssNrPass();
            if (!dlssSr || !dlssNr) {
                return RHITestResult::fail("Failed to create DLSS-SR / DLSS-NR passes");
            }
            dlssSr->setProperties({{"mode", "Off"}, {"fallbackToInput", true}});
            if (dlssSr->requiresExternalFeatureMemoryReserve(device)) {
                return RHITestResult::fail("DLSS-SR mode=Off must not reserve external feature memory");
            }
            dlssSr->setProperties({{"mode", "Quality"}, {"fallbackToInput", true}});
            if (dlssSr->requiresExternalFeatureMemoryReserve(device) != caps.streamlineDlssSr) {
                return RHITestResult::fail("DLSS-SR Quality reserve must match device streamlineDlssSr capability");
            }
            dlssNr->setProperties({{"enabled", false}, {"fallbackToInput", true}});
            if (dlssNr->requiresExternalFeatureMemoryReserve(device)) {
                return RHITestResult::fail("DLSS-NR enabled=false must not reserve external feature memory");
            }
            dlssNr->setProperties({{"enabled", true}, {"displayReferredInput", false}, {"fallbackToInput", true}});
            if (dlssNr->requiresExternalFeatureMemoryReserve(device)) {
                return RHITestResult::fail("DLSS-NR HDR pass-through must not reserve external feature memory");
            }
        }

        struct Restore {
            Device& device;
            MemoryBudgetPolicy policy;
            ~Restore() { device.setMemoryBudgetPolicy(policy); }
        } restore{device, initial.policy};

        auto policy = initial.policy;
        policy.enabled = true;
        policy.safetyBytes = 2 * kMiB;
        policy.graphReserveBytes = 4 * kMiB;
        policy.externalFeatureReserveBytes = 128 * kMiB;
        policy.deviceLocalHeapLimitBytes = initial.heaps[initial.primaryDeviceLocalHeap].usageBytes + 64 * kMiB;
        device.setMemoryBudgetPolicy(policy);

        // 2. Compile with disabled/unavailable external feature passes under a budget smaller than externalFeatureReserveBytes.
        {
            const bool dlssSrSupported = vulkan::deviceCapabilities(device).streamlineDlssSr;
            RenderGraph graph;
            graph.setName("BudgetUnavailableFeatureGraph");
            graph.addNode("BudgetHoldPass", "Hold", {{"allocBytes", uint64_t(0)}});
            graph.addNode("StreamlineDLSSSRPass", "DLSSSR", {
                {"mode", dlssSrSupported ? "Off" : "Quality"},
                {"fallbackToInput", true},
                {"preExposedHdr", true},
                {"exportOutputGuides", true},
            });
            graph.addNode("DLSSNRPass", "NR", {{"enabled", false}, {"fallbackToInput", true}});
            graph.addEdge("Hold.out", "DLSSSR.inputColor");
            graph.addEdge("Hold.motionVectors", "DLSSSR.motionVectors");
            graph.addEdge("Hold.depth", "DLSSSR.depth");
            graph.addEdge("DLSSSR.color", "NR.inputColor");
            graph.addEdge("DLSSSR.motionVectors", "NR.motionVectors");
            graph.addEdge("DLSSSR.depth", "NR.depth");
            graph.markOutput("NR.color");
            RenderGraphExecutor executor;
            std::string log;
            if (auto r = executor.compile(device, graph, 64, 64, log); !r) {
                return RHITestResult::fail("Unavailable/disabled DLSS-SR + DLSS-NR passes unexpectedly blocked budget reservation: " + log);
            }
        }

        // 3. Failed compile must release partial pass allocations so an immediate retry succeeds under tight budget.
        {
            const uint64_t geomBefore = device.memoryBudget().domains[size_t(MemoryBudgetDomain::Geometry)].allocationBytes;
            RenderGraph failingGraph;
            failingGraph.setName("BudgetOomFailureGraph");
            failingGraph.addNode("BudgetHoldPass", "Hold", {{"allocBytes", uint64_t(12 * kMiB)}});
            failingGraph.addNode("BudgetFailPass", "Fail", {{"failOom", true}});
            failingGraph.addEdge("Hold.out", "Fail.in");
            failingGraph.markOutput("Fail.out");

            RenderGraphExecutor executor;
            std::string log;
            auto failed = executor.compile(device, failingGraph, 64, 64, log);
            if (!hasError(failed, Error::OutOfMemory)) {
                return RHITestResult::fail("Expected OutOfMemory from BudgetFailPass, got: " + log);
            }
            const uint64_t geomAfterFail = device.memoryBudget().domains[size_t(MemoryBudgetDomain::Geometry)].allocationBytes;
            if (geomAfterFail != geomBefore) {
                return RHITestResult::fail("Failed compile leaked Geometry allocations: before=" +
                    std::to_string(geomBefore) + ", after=" + std::to_string(geomAfterFail));
            }

            RenderGraph recoveryGraph;
            recoveryGraph.setName("BudgetOomRecoveryGraph");
            recoveryGraph.addNode("BudgetHoldPass", "Hold", {{"allocBytes", uint64_t(8 * kMiB)}});
            recoveryGraph.addNode("BudgetFailPass", "Fail", {{"failOom", false}});
            recoveryGraph.addEdge("Hold.out", "Fail.in");
            recoveryGraph.markOutput("Fail.out");
            if (auto r = executor.compile(device, recoveryGraph, 64, 64, log); !r) {
                return RHITestResult::fail("Retry compile after OOM failed: " + log);
            }
        }

        return RHITestResult::pass("Unavailable external feature reserve skipped and failed compile released partial allocations for clean retry");
    }
};
METALLIC_REGISTER_RHI_TEST(RenderGraphBudgetRecoveryTest);
} // namespace
} // namespace metallic::tests
