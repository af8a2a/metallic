#include "Runtime/Render/Core/ResourceState.h"
#include "Runtime/Render/Core/RenderFrameContext.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/GAPI/Vulkan/VulkanDeviceExtensions.h"
#include "RHITest.h"
#include "harness/Fixtures.h"
#include "Runtime/Render/RenderGraph/RenderGraph.h"
#include "Runtime/Render/RenderGraph/RenderGraphAccessPlan.h"
#include "Runtime/Render/RenderGraph/RenderGraphResourceAliasPlan.h"
#include "Runtime/Render/RenderGraph/RenderGraphResourceLifecycle.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <queue>
#include <string>
#include <tuple>
#include <unordered_map>

namespace metallic::tests {
namespace {

using render::AccessBits;
using render::BufferRange;
using render::PipelineStageBits;
using render::QueueType;
using render::ResourceState;
using render::SyncScope;
using render::TextureAspectBits;
using render::detail::GraphAccessBarrier;
using render::detail::GraphAccessDependency;
using render::detail::GraphAccessPass;
using render::detail::GraphAccessPlan;
using render::detail::GraphAccessPlanMode;
using render::detail::GraphAccessPlanOptions;
using render::detail::GraphAccessQueueOwnershipOp;
using render::detail::GraphAccessResource;
using render::detail::GraphAccessTextureSubresourceRange;
using render::detail::GraphAccessUse;
using render::detail::buildGraphAccessPlan;

#define ACCESS_CHECK(condition) do { \
    if (!(condition)) { return RHITestResult::fail(#condition); } \
} while (false)
#define ACCESS_REQUIRE(expression) do { \
    const auto checked = (expression); \
    if (!checked) { return RHITestResult::fail(std::string(#expression) + ": " + render::resultToString(checked)); } \
} while (false)

constexpr SyncScope kComputeRead{PipelineStageBits::ComputeShader, AccessBits::ShaderRead};
constexpr SyncScope kComputeWrite{PipelineStageBits::ComputeShader, AccessBits::ShaderWrite};
constexpr SyncScope kFragmentRead{PipelineStageBits::FragmentShader, AccessBits::ShaderRead};
constexpr SyncScope kTransferRead{PipelineStageBits::Transfer, AccessBits::TransferRead};

template<typename T>
bool containsBits(T value, T bits)
{
    return (static_cast<uint64_t>(value) & static_cast<uint64_t>(bits)) == static_cast<uint64_t>(bits);
}

GraphAccessUse bufferUse(SyncScope scope, bool writes = false, size_t resource = 0)
{
    return {.resource = resource, .state = ResourceState::General, .scope = scope, .writes = writes};
}

bool hasPredecessor(const GraphAccessPlan& plan, size_t destination, size_t source)
{
    const auto& predecessors = plan.passes[destination].predecessors;
    return std::find(predecessors.begin(), predecessors.end(), source) != predecessors.end();
}

bool hasVisibilityBarrier(const GraphAccessPlan& plan, size_t first, size_t last,
    PipelineStageBits source, AccessBits written, PipelineStageBits destination)
{
    for (size_t pass = first; pass <= last; ++pass) {
        for (const GraphAccessBarrier& barrier : plan.passes[pass].barriers) {
            if (containsBits(barrier.beforeScope.stages, source) &&
                containsBits(barrier.beforeScope.access, written) &&
                containsBits(barrier.afterScope.stages, destination)) {
                return true;
            }
        }
    }
    return false;
}

class AccessPlanAccelerationStructureTest final : public RHITest {
public:
    AccessPlanAccelerationStructureTest() { name = "render_graph_access_plan_acceleration_structure"; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {"graph.plan.contract.acceleration_structure"}};
    }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        using Access = render::RenderGraphResourceAccess;
        using Kind = render::RenderGraphPassKind;
        using Type = render::RenderGraphResourceType;
        using render::detail::declaredGraphAccess;
        const std::array resources{
            GraphAccessResource{.type = Type::Buffer},
            GraphAccessResource{.type = Type::AccelerationStructure},
        };
        const std::array passes{
            GraphAccessPass{.queue = 1, .uses = {declaredGraphAccess(0, Access::BufferStorageWrite, Kind::Compute)}},
            GraphAccessPass{.queue = 1, .uses = {
                declaredGraphAccess(0, Access::BufferAccelerationStructureBuildRead, Kind::Compute),
                declaredGraphAccess(1, Access::AccelerationStructureBuildWrite, Kind::Compute)}},
            GraphAccessPass{.queue = 1, .uses = {declaredGraphAccess(1, Access::AccelerationStructureShaderRead, Kind::Compute)}},
            GraphAccessPass{.queue = 0, .uses = {declaredGraphAccess(1, Access::AccelerationStructureShaderRead, Kind::Raster)}},
            GraphAccessPass{.queue = 1, .uses = {
                declaredGraphAccess(1, Access::AccelerationStructureBuildRead, Kind::Compute),
                declaredGraphAccess(1, Access::AccelerationStructureBuildWrite, Kind::Compute)}},
        };
        auto plan = buildGraphAccessPlan(resources, passes);
        ACCESS_CHECK(plan && plan->passes.size() == passes.size());
        ACCESS_CHECK(hasPredecessor(*plan, 1, 0));
        ACCESS_CHECK(plan->passes[1].barriers.size() == 1);
        const auto& inputBarrier = plan->passes[1].barriers.front();
        ACCESS_CHECK(inputBarrier.resource == 0 && !inputBarrier.executionOnly);
        ACCESS_CHECK(inputBarrier.beforeScope.stages == PipelineStageBits::ComputeShader);
        ACCESS_CHECK(inputBarrier.afterScope.stages == PipelineStageBits::AccelerationStructureBuild);
        ACCESS_CHECK(inputBarrier.afterScope.access == AccessBits::ShaderRead);
        ACCESS_CHECK(hasVisibilityBarrier(*plan, 2, 2, PipelineStageBits::AccelerationStructureBuild,
            AccessBits::AccelerationStructureWrite, PipelineStageBits::ComputeShader));
        // AS has no image layout. Cross-queue visibility comes from the graph
        // semaphore dependency, with no source-stage barrier on graphics.
        ACCESS_CHECK(hasPredecessor(*plan, 3, 1) && !hasPredecessor(*plan, 3, 2));
        ACCESS_CHECK(plan->passes[3].barriers.empty());
        ACCESS_CHECK(hasPredecessor(*plan, 4, 2) && hasPredecessor(*plan, 4, 3));
        ACCESS_CHECK(plan->passes[4].uses.size() == 1 && plan->passes[4].uses.front().writes);
        ACCESS_CHECK(containsBits(plan->passes[4].uses.front().scope.access,
            AccessBits::AccelerationStructureRead | AccessBits::AccelerationStructureWrite));
        for (const auto& barrier : plan->passes[4].barriers) {
            ACCESS_CHECK(!containsBits(barrier.beforeScope.stages, PipelineStageBits::FragmentShader));
        }
        render::RenderPassReflection reflection;
        auto& input = reflection.addAccelerationStructureInput("source");
        ACCESS_CHECK(input.resourceType == Type::AccelerationStructure && input.access == Access::AccelerationStructureShaderRead);
        auto& output = reflection.addAccelerationStructureOutput("result");
        ACCESS_CHECK(output.resourceType == Type::AccelerationStructure && output.access == Access::AccelerationStructureBuildWrite);
        return RHITestResult::pass();
    }
};

class AccessPlanWriterVisibilityTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {std::string("graph.plan.contract.") + name}};
    }

    AccessPlanWriterVisibilityTest() { name = "render_graph_access_plan_writer_stage_visibility"; }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const std::array resources{GraphAccessResource{.type = render::RenderGraphResourceType::Buffer}};
        const std::array passes{
            GraphAccessPass{.queue = 0, .uses = {bufferUse(kComputeWrite, true)}},
            GraphAccessPass{.queue = 0, .uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.queue = 0, .uses = {bufferUse(kFragmentRead)}},
        };
        auto plan = buildGraphAccessPlan(resources, passes);
        ACCESS_CHECK(plan && plan->passes.size() == passes.size());
        ACCESS_CHECK(hasPredecessor(*plan, 1, 0) && hasPredecessor(*plan, 2, 0));
        // A compute read must not erase the write that a later fragment read needs.
        // Permit a future optimizer to expose both readers in the first barrier.
        ACCESS_CHECK(hasVisibilityBarrier(*plan, 1, 2, PipelineStageBits::ComputeShader,
            AccessBits::ShaderWrite, PipelineStageBits::FragmentShader));
        ACCESS_CHECK(hasVisibilityBarrier(*plan, 1, 1, PipelineStageBits::ComputeShader,
            AccessBits::ShaderWrite, PipelineStageBits::ComputeShader));
        return RHITestResult::pass();
    }
};

class AccessPlanQueueFanoutTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {std::string("graph.plan.contract.") + name}};
    }

    AccessPlanQueueFanoutTest() { name = "render_graph_access_plan_queue_fanout_and_join"; }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const std::array resources{GraphAccessResource{.type = render::RenderGraphResourceType::Buffer}};
        const std::array passes{
            GraphAccessPass{.queue = 0, .uses = {bufferUse(kComputeWrite, true)}},
            GraphAccessPass{.queue = 1, .uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.queue = 2, .uses = {bufferUse(kFragmentRead)}},
            GraphAccessPass{.queue = 0, .uses = {bufferUse(kComputeWrite, true)}},
        };
        auto plan = buildGraphAccessPlan(resources, passes);
        ACCESS_CHECK(plan);
        ACCESS_CHECK(hasPredecessor(*plan, 1, 0) && hasPredecessor(*plan, 2, 0));
        ACCESS_CHECK(!hasPredecessor(*plan, 2, 1));
        ACCESS_CHECK(hasPredecessor(*plan, 3, 1) && hasPredecessor(*plan, 3, 2));
        // Semaphore waits provide the remote memory dependency. Unsupported source
        // stages from another queue must never leak into this queue's barrier.
        for (const GraphAccessBarrier& barrier : plan->passes[3].barriers) {
            ACCESS_CHECK(!containsBits(barrier.beforeScope.stages, PipelineStageBits::FragmentShader));
        }
        ACCESS_CHECK(plan->passes[1].barriers.empty() && plan->passes[2].barriers.empty());
        return RHITestResult::pass();
    }
};

class AccessPlanWarTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {std::string("graph.plan.contract.") + name}};
    }

    AccessPlanWarTest() { name = "render_graph_access_plan_read_frontier_execution_dependency"; }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const std::array resources{GraphAccessResource{.type = render::RenderGraphResourceType::Buffer}};
        const std::array passes{
            GraphAccessPass{.uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.uses = {bufferUse(kFragmentRead)}},
            GraphAccessPass{.uses = {bufferUse(kComputeWrite, true)}},
        };
        auto plan = buildGraphAccessPlan(resources, passes);
        ACCESS_CHECK(plan);
        ACCESS_CHECK(plan->passes[0].barriers.empty() && plan->passes[1].barriers.empty());
        ACCESS_CHECK(!hasPredecessor(*plan, 1, 0));
        ACCESS_CHECK(hasPredecessor(*plan, 2, 0) && hasPredecessor(*plan, 2, 1));
        bool coveredCompute = false, coveredFragment = false;
        for (const GraphAccessBarrier& barrier : plan->passes[2].barriers) {
            ACCESS_CHECK(barrier.executionOnly);
            ACCESS_CHECK(barrier.beforeScope.access == AccessBits::None && barrier.afterScope.access == AccessBits::None);
            coveredCompute |= containsBits(barrier.beforeScope.stages, PipelineStageBits::ComputeShader);
            coveredFragment |= containsBits(barrier.beforeScope.stages, PipelineStageBits::FragmentShader);
        }
        ACCESS_CHECK(coveredCompute && coveredFragment);
        return RHITestResult::pass();
    }
};

class AccessPlanImageLayoutTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {std::string("graph.plan.contract.") + name}};
    }

    AccessPlanImageLayoutTest() { name = "render_graph_access_plan_image_layout_frontier"; }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const std::array undefinedImage{GraphAccessResource{.type = render::RenderGraphResourceType::Texture2D}};
        const std::array firstReads{
            GraphAccessPass{.queue = 0, .uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kComputeRead}}},
            GraphAccessPass{.queue = 1, .uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kFragmentRead}}},
            GraphAccessPass{.queue = 0, .uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kFragmentRead}}},
        };
        auto initial = buildGraphAccessPlan(undefinedImage, firstReads);
        ACCESS_CHECK(initial && initial->passes[0].barriers.size() == 1);
        ACCESS_CHECK(initial->passes[0].barriers[0].before == ResourceState::Undefined);
        ACCESS_CHECK(initial->passes[0].barriers[0].after == ResourceState::ShaderRead);
        ACCESS_CHECK(initial->passes[0].barriers[0].beforeScope.stages == PipelineStageBits::None);
        ACCESS_CHECK(hasPredecessor(*initial, 1, 0) && hasPredecessor(*initial, 2, 0));
        // The first image transition is itself a write; another local reader
        // stage needs a GPU memory dependency, not only a CPU submission edge.
        ACCESS_CHECK(hasVisibilityBarrier(*initial, 1, 2, PipelineStageBits::ComputeShader,
            AccessBits::MemoryWrite, PipelineStageBits::FragmentShader));

        using Access = render::RenderGraphResourceAccess;
        using Kind = render::RenderGraphPassKind;
        const std::array remotePasses{
            GraphAccessPass{.queue = 0, .uses = {render::detail::declaredGraphAccess(0, Access::TextureColorWrite, Kind::Raster)}},
            GraphAccessPass{.queue = 1, .uses = {render::detail::declaredGraphAccess(0, Access::TextureSampleRead, Kind::Compute)}},
        };
        auto remote = buildGraphAccessPlan(undefinedImage, remotePasses);
        ACCESS_CHECK(remote && hasPredecessor(*remote, 1, 0));
        ACCESS_CHECK(remote->passes[1].barriers.size() == 1);
        const auto& acquire = remote->passes[1].barriers.front();
        ACCESS_CHECK(acquire.beforeScope.stages == PipelineStageBits::None && acquire.beforeScope.access == AccessBits::None);
        ACCESS_CHECK(acquire.afterScope.stages == PipelineStageBits::ComputeShader && acquire.afterScope.access == AccessBits::ShaderRead);

        const std::array image{GraphAccessResource{
            .type = render::RenderGraphResourceType::Texture2D, .state = ResourceState::ShaderRead, .scope = kComputeRead}};
        const std::array layoutChange{
            GraphAccessPass{.queue = 0, .uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kComputeRead}}},
            GraphAccessPass{.queue = 1, .uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kFragmentRead}}},
            GraphAccessPass{.queue = 2, .uses = {{.resource = 0, .state = ResourceState::TransferSource, .scope = kTransferRead}}},
            GraphAccessPass{.queue = 0, .uses = {{.resource = 0, .state = ResourceState::TransferSource, .scope = kTransferRead}}},
        };
        auto changed = buildGraphAccessPlan(image, layoutChange);
        ACCESS_CHECK(changed);
        ACCESS_CHECK(!hasPredecessor(*changed, 1, 0));
        ACCESS_CHECK(hasPredecessor(*changed, 2, 0) && hasPredecessor(*changed, 2, 1));
        ACCESS_CHECK(hasPredecessor(*changed, 3, 2));
        ACCESS_CHECK(std::any_of(changed->passes[2].barriers.begin(), changed->passes[2].barriers.end(),
            [](const GraphAccessBarrier& barrier) {
                return barrier.before == ResourceState::ShaderRead && barrier.after == ResourceState::TransferSource &&
                    !barrier.executionOnly;
            }));
        return RHITestResult::pass();
    }
};

class AccessPlanAliasesTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {std::string("graph.plan.contract.") + name}};
    }

    AccessPlanAliasesTest() { name = "render_graph_access_plan_alias_merge_and_rejection"; }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const std::array buffers{GraphAccessResource{.type = render::RenderGraphResourceType::Buffer}};
        const std::array aliases{GraphAccessPass{.uses = {
            {.resource = 0, .state = ResourceState::ShaderRead, .scope = kComputeRead},
            bufferUse(kComputeWrite, true),
        }}};
        auto merged = buildGraphAccessPlan(buffers, aliases);
        ACCESS_CHECK(merged && merged->passes[0].uses.size() == 1);
        const auto& use = merged->passes[0].uses[0];
        ACCESS_CHECK(use.writes && use.state == ResourceState::General);
        ACCESS_CHECK(containsBits(use.scope.access, AccessBits::ShaderRead | AccessBits::ShaderWrite));
        const std::array images{GraphAccessResource{.type = render::RenderGraphResourceType::Texture2D}};
        auto incompatible = buildGraphAccessPlan(images, aliases);
        ACCESS_CHECK(render::hasError(incompatible, render::Error::InvalidArgument));
        const std::array incompatibleBuffer{GraphAccessPass{.uses = {
            {.resource = 0, .state = ResourceState::TransferSource, .scope = kTransferRead},
            bufferUse(kComputeWrite, true),
        }}};
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(buffers, incompatibleBuffer), render::Error::InvalidArgument));
        ACCESS_CHECK(aliases[0].uses.size() == 2 && aliases[0].uses[0].state == ResourceState::ShaderRead);
        return RHITestResult::pass();
    }
};

class AccessPlanInvalidInputTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {std::string("graph.plan.contract.") + name}};
    }

    AccessPlanInvalidInputTest() { name = "render_graph_access_plan_invalid_resource_is_transactional"; }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const std::array resources{GraphAccessResource{.type = render::RenderGraphResourceType::Buffer}};
        const std::array passes{
            GraphAccessPass{.uses = {bufferUse(kComputeWrite, true)}},
            GraphAccessPass{.uses = {bufferUse(kComputeRead, false, 1)}},
        };
        auto invalid = buildGraphAccessPlan(resources, passes);
        ACCESS_CHECK(render::hasError(invalid, render::Error::InvalidArgument));
        ACCESS_CHECK(resources[0].state == ResourceState::Undefined && resources[0].scope.stages == PipelineStageBits::None);
        ACCESS_CHECK(passes[0].uses[0].writes && passes[1].uses[0].resource == 1);
        const std::array missingScope{GraphAccessPass{.uses = {bufferUse({})}}};
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(resources, missingScope), render::Error::InvalidArgument));
        auto empty = buildGraphAccessPlan({}, {});
        ACCESS_CHECK(empty && empty->passes.empty());
        return RHITestResult::pass();
    }
};

class AccessPlanFrameBoundaryTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {std::string("graph.plan.contract.") + name}};
    }

    AccessPlanFrameBoundaryTest() { name = "render_graph_access_plan_initial_scope_and_access_types"; }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const std::array resources{GraphAccessResource{
            .type = render::RenderGraphResourceType::Buffer, .state = ResourceState::General, .scope = kComputeWrite}};
        const std::array passes{
            GraphAccessPass{.uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.uses = {bufferUse(kFragmentRead)}},
        };
        auto plan = buildGraphAccessPlan(resources, passes);
        ACCESS_CHECK(plan && plan->passes[0].predecessors.empty());
        ACCESS_CHECK(hasVisibilityBarrier(*plan, 0, 0, PipelineStageBits::ComputeShader,
            AccessBits::ShaderWrite, PipelineStageBits::ComputeShader));
        ACCESS_CHECK(hasVisibilityBarrier(*plan, 0, 1, PipelineStageBits::ComputeShader,
            AccessBits::ShaderWrite, PipelineStageBits::FragmentShader));
        using render::RenderGraphResourceAccess;
        using render::RenderGraphPassKind;
        const auto read = render::detail::scopeForGraphAccess(RenderGraphResourceAccess::BufferStorageRead, RenderGraphPassKind::Compute);
        const auto write = render::detail::scopeForGraphAccess(RenderGraphResourceAccess::TextureStorageWrite, RenderGraphPassKind::Compute);
        const auto constant = render::detail::scopeForGraphAccess(RenderGraphResourceAccess::BufferConstantRead, RenderGraphPassKind::Raster);
        ACCESS_CHECK(read.stages == PipelineStageBits::ComputeShader && read.access == AccessBits::ShaderRead);
        ACCESS_CHECK(write.access == AccessBits::ShaderWrite);
        ACCESS_CHECK(constant.access == AccessBits::UniformRead && containsBits(constant.stages, PipelineStageBits::FragmentShader));
        const auto traceRead = render::detail::scopeForGraphAccess(
            RenderGraphResourceAccess::AccelerationStructureShaderRead, RenderGraphPassKind::RayTracing);
        const auto traceWrite = render::detail::scopeForGraphAccess(
            RenderGraphResourceAccess::TextureStorageWrite, RenderGraphPassKind::RayTracing);
        ACCESS_CHECK(traceRead.stages == PipelineStageBits::RayTracingShader && traceRead.access == AccessBits::AccelerationStructureRead);
        ACCESS_CHECK(traceWrite.stages == PipelineStageBits::RayTracingShader && traceWrite.access == AccessBits::ShaderWrite);
        const auto opaque = render::detail::scopeForGraphAccess(
            RenderGraphResourceAccess::BufferStorageReadWrite, RenderGraphPassKind::Unsafe);
        ACCESS_CHECK(opaque.stages == PipelineStageBits::AllCommands);
        ACCESS_CHECK(containsBits(opaque.access, AccessBits::MemoryRead | AccessBits::MemoryWrite |
            AccessBits::ShaderRead | AccessBits::ShaderWrite));
        return RHITestResult::pass();
    }
};

class AccessPlanInternalBoundaryTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {std::string("graph.plan.contract.") + name}};
    }

    AccessPlanInternalBoundaryTest() { name = "render_graph_access_plan_internal_boundary_and_stage_hazard"; }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const std::array resources{
            GraphAccessResource{.type = render::RenderGraphResourceType::Buffer,
                .state = ResourceState::General, .scope = kComputeWrite, .boundarySynchronized = true},
            GraphAccessResource{.type = render::RenderGraphResourceType::Texture2D,
                .state = ResourceState::ShaderRead, .scope = kComputeWrite, .boundarySynchronized = true},
            // Private history remains an ordinary import. Its preceding frame
            // access must still be synchronized on the first internal use.
            GraphAccessResource{.type = render::RenderGraphResourceType::Buffer,
                .state = ResourceState::General, .scope = kComputeWrite},
        };
        const std::array passes{
            GraphAccessPass{.uses = {bufferUse(kComputeWrite, true),
                {.resource = 1, .state = ResourceState::ShaderRead, .scope = kComputeRead}}},
            GraphAccessPass{.uses = {bufferUse(kComputeRead), bufferUse(kComputeWrite, true, 2)}},
            GraphAccessPass{.uses = {
                {.resource = 1, .state = ResourceState::General, .scope = kComputeWrite, .writes = true}}},
        };
        auto plan = buildGraphAccessPlan(resources, passes);
        ACCESS_CHECK(plan && plan->passes[0].barriers.empty());
        ACCESS_CHECK(hasPredecessor(*plan, 1, 0));
        ACCESS_CHECK(plan->passes[1].barriers.size() == 2);
        ACCESS_CHECK(hasVisibilityBarrier(*plan, 1, 1, PipelineStageBits::ComputeShader,
            AccessBits::ShaderWrite, PipelineStageBits::ComputeShader));
        ACCESS_CHECK(std::any_of(plan->passes[1].barriers.begin(), plan->passes[1].barriers.end(),
            [](const GraphAccessBarrier& barrier) { return barrier.resource == 2; }));

        const auto internal = buildGraphAccessPlan(resources, passes, render::detail::GraphAccessPlanMode::InternalStages);
        ACCESS_CHECK(internal && internal->passes.size() == plan->passes.size());
        const auto useFields = [](const GraphAccessUse& use) {
            return std::tuple{use.resource, use.state, use.scope.stages, use.scope.access, use.writes};
        };
        const auto barrierFields = [](const GraphAccessBarrier& barrier) {
            return std::tuple{barrier.resource, barrier.before, barrier.after,
                barrier.beforeScope.stages, barrier.beforeScope.access, barrier.afterScope.stages, barrier.afterScope.access,
                barrier.executionOnly, barrier.memoryAliasing};
        };
        for (size_t index = 0; index < plan->passes.size(); ++index) {
            const auto& expected = plan->passes[index];
            const auto& stage = internal->passes[index];
            ACCESS_CHECK(stage.predecessors.empty());
            ACCESS_CHECK(std::ranges::equal(stage.uses, expected.uses, {}, useFields, useFields));
            ACCESS_CHECK(std::ranges::equal(stage.barriers, expected.barriers, {}, barrierFields, barrierFields));
        }

        const std::array changeLayout{GraphAccessPass{.uses = {
            {.resource = 1, .state = ResourceState::General, .scope = kComputeWrite, .writes = true}}}};
        auto changed = buildGraphAccessPlan(resources, changeLayout);
        ACCESS_CHECK(changed && changed->passes[0].barriers.size() == 1);
        const auto& barrier = changed->passes[0].barriers.front();
        ACCESS_CHECK(barrier.before == ResourceState::ShaderRead && barrier.after == ResourceState::General);
        ACCESS_CHECK(!barrier.executionOnly && barrier.beforeScope.access == AccessBits::None);
        return RHITestResult::pass();
    }
};

class AccessPlanRawVisibilityReuseTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {std::string("graph.plan.contract.") + name}};
    }

    AccessPlanRawVisibilityReuseTest() { name = "render_graph_access_plan_raw_visibility_reuse"; }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const std::array resources{GraphAccessResource{.type = render::RenderGraphResourceType::Buffer}};
        std::array<GraphAccessPass, 7> passes{};
        passes[0].uses = {bufferUse(kComputeWrite, true)};
        for (size_t reader = 1; reader < passes.size(); ++reader) {
            passes[reader].uses = {bufferUse(kComputeRead)};
        }
        // Coverage belongs to this plan: rebuilding for another frame must
        // establish visibility again, even with identical declarations.
        for (uint32_t rebuild = 0; rebuild < 2; ++rebuild) {
            auto plan = buildGraphAccessPlan(resources, passes);
            ACCESS_CHECK(plan && plan->passes[0].barriers.empty());
            size_t barrierCount = 0;
            for (size_t reader = 1; reader < passes.size(); ++reader) {
                const auto& planned = plan->passes[reader];
                barrierCount += planned.barriers.size();
                ACCESS_CHECK(planned.barriers.size() == (reader == 1 ? 1u : 0u));
                // Retention uses and producer edges survive barrier removal;
                // independent readers must not gain read-to-read dependencies.
                ACCESS_CHECK(planned.uses.size() == 1 && planned.uses[0].resource == 0);
                ACCESS_CHECK(planned.predecessors.size() == 1 && planned.predecessors[0] == 0);
            }
            ACCESS_CHECK(barrierCount == 1);
        }
        return RHITestResult::pass("six same-scope readers require one RAW barrier per plan");
    }
};

class AccessPlanRawVisibilityScopePairsTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {std::string("graph.plan.contract.") + name}};
    }

    AccessPlanRawVisibilityScopePairsTest() { name = "render_graph_access_plan_raw_visibility_scope_pairs"; }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const std::array resources{GraphAccessResource{.type = render::RenderGraphResourceType::Buffer}};
        constexpr SyncScope fragmentUniform{PipelineStageBits::FragmentShader, AccessBits::UniformRead};
        constexpr SyncScope computeUniform{PipelineStageBits::ComputeShader, AccessBits::UniformRead};
        const std::array passes{
            GraphAccessPass{.uses = {bufferUse(kComputeWrite, true)}},
            GraphAccessPass{.uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.uses = {bufferUse(fragmentUniform)}},
            GraphAccessPass{.uses = {bufferUse(kFragmentRead)}},
            GraphAccessPass{.uses = {bufferUse(computeUniform)}},
            GraphAccessPass{.uses = {bufferUse(kFragmentRead)}},
            GraphAccessPass{.uses = {bufferUse(computeUniform)}},
        };
        auto plan = buildGraphAccessPlan(resources, passes);
        ACCESS_CHECK(plan);
        // Compute/ShaderRead plus Fragment/UniformRead does not establish
        // Fragment/ShaderRead or Compute/UniformRead visibility.
        for (size_t firstScope = 1; firstScope <= 4; ++firstScope) {
            ACCESS_CHECK(plan->passes[firstScope].barriers.size() == 1);
            const auto& barrier = plan->passes[firstScope].barriers.front();
            ACCESS_CHECK(!barrier.executionOnly);
            ACCESS_CHECK(containsBits(barrier.beforeScope.access, AccessBits::ShaderWrite));
            ACCESS_CHECK(containsBits(barrier.afterScope.stages, passes[firstScope].uses[0].scope.stages));
            ACCESS_CHECK(containsBits(barrier.afterScope.access, passes[firstScope].uses[0].scope.access));
        }
        ACCESS_CHECK(plan->passes[5].barriers.empty() && plan->passes[6].barriers.empty());

        constexpr SyncScope bothScopes{PipelineStageBits::ComputeShader | PipelineStageBits::FragmentShader,
            AccessBits::ShaderRead | AccessBits::UniformRead};
        const std::array broadThenSubsets{
            GraphAccessPass{.uses = {bufferUse(kComputeWrite, true)}},
            GraphAccessPass{.uses = {bufferUse(bothScopes)}},
            GraphAccessPass{.uses = {bufferUse(kFragmentRead)}},
            GraphAccessPass{.uses = {bufferUse(computeUniform)}},
        };
        auto subsets = buildGraphAccessPlan(resources, broadThenSubsets);
        ACCESS_CHECK(subsets && subsets->passes[1].barriers.size() == 1);
        ACCESS_CHECK(subsets->passes[2].barriers.empty() && subsets->passes[3].barriers.empty());
        return RHITestResult::pass();
    }
};

class AccessPlanRawVisibilityWriterGenerationTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {std::string("graph.plan.contract.") + name}};
    }

    AccessPlanRawVisibilityWriterGenerationTest() { name = "render_graph_access_plan_raw_visibility_writer_generation"; }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const std::array resources{GraphAccessResource{.type = render::RenderGraphResourceType::Buffer}};
        const std::array passes{
            GraphAccessPass{.uses = {bufferUse(kComputeWrite, true)}},
            GraphAccessPass{.uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.uses = {bufferUse(kComputeWrite, true)}},
            GraphAccessPass{.uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.uses = {bufferUse(kComputeWrite, true)}},
            GraphAccessPass{.uses = {bufferUse(kComputeWrite, true)}},
        };
        auto plan = buildGraphAccessPlan(resources, passes);
        ACCESS_CHECK(plan && plan->passes[2].barriers.empty() && plan->passes[5].barriers.empty());
        ACCESS_CHECK(plan->passes[1].barriers.size() == 1 && plan->passes[4].barriers.size() == 1);
        ACCESS_CHECK(plan->passes[4].predecessors.size() == 1 && hasPredecessor(*plan, 4, 3));
        for (size_t writer : {3u, 6u}) {
            // Both readers must remain in the WAR frontier, including the
            // reader whose redundant RAW barrier was removed.
            ACCESS_CHECK(hasPredecessor(*plan, writer, writer - 3));
            ACCESS_CHECK(hasPredecessor(*plan, writer, writer - 2));
            ACCESS_CHECK(hasPredecessor(*plan, writer, writer - 1));
            ACCESS_CHECK(plan->passes[writer].barriers.size() == 1);
            ACCESS_CHECK(!plan->passes[writer].barriers.front().executionOnly);
            ACCESS_CHECK(containsBits(plan->passes[writer].barriers.front().beforeScope.access,
                AccessBits::ShaderRead | AccessBits::ShaderWrite));
        }
        // Consecutive writes still need WAW ordering even without readers.
        ACCESS_CHECK(plan->passes[7].barriers.size() == 1 && hasPredecessor(*plan, 7, 6));
        ACCESS_CHECK(!plan->passes[7].barriers.front().executionOnly);
        ACCESS_CHECK(containsBits(plan->passes[7].barriers.front().beforeScope.access, AccessBits::ShaderWrite));
        return RHITestResult::pass();
    }
};

class AccessPlanRawVisibilityLayoutGenerationTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {std::string("graph.plan.contract.") + name}};
    }

    AccessPlanRawVisibilityLayoutGenerationTest() { name = "render_graph_access_plan_raw_visibility_layout_generation"; }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const std::array resources{GraphAccessResource{.type = render::RenderGraphResourceType::Texture2D}};
        const auto imageUse = [](ResourceState state, SyncScope scope, bool writes = false) {
            return GraphAccessUse{.resource = 0, .state = state, .scope = scope, .writes = writes};
        };
        const std::array passes{
            GraphAccessPass{.uses = {imageUse(ResourceState::ShaderRead, kComputeRead)}},
            GraphAccessPass{.uses = {imageUse(ResourceState::ShaderRead, kComputeRead)}},
            GraphAccessPass{.uses = {imageUse(ResourceState::ShaderRead, kFragmentRead)}},
            GraphAccessPass{.uses = {imageUse(ResourceState::ShaderRead, kFragmentRead)}},
            GraphAccessPass{.uses = {imageUse(ResourceState::TransferSource, kTransferRead)}},
            GraphAccessPass{.uses = {imageUse(ResourceState::TransferSource, kTransferRead)}},
            GraphAccessPass{.uses = {imageUse(ResourceState::ShaderRead, kComputeRead)}},
            GraphAccessPass{.uses = {imageUse(ResourceState::ShaderRead, kComputeRead)}},
        };
        auto plan = buildGraphAccessPlan(resources, passes);
        ACCESS_CHECK(plan);
        for (size_t pass = 0; pass < passes.size(); ++pass) {
            ACCESS_CHECK(plan->passes[pass].barriers.size() == (pass % 2 == 0 ? 1u : 0u));
        }
        ACCESS_CHECK(plan->passes[0].barriers.front().before == ResourceState::Undefined);
        ACCESS_CHECK(plan->passes[4].barriers.front().before == ResourceState::ShaderRead);
        ACCESS_CHECK(plan->passes[4].barriers.front().after == ResourceState::TransferSource);
        ACCESS_CHECK(plan->passes[6].barriers.front().before == ResourceState::TransferSource);
        ACCESS_CHECK(plan->passes[6].barriers.front().after == ResourceState::ShaderRead);
        for (size_t reader = 0; reader < 4; ++reader) {
            ACCESS_CHECK(hasPredecessor(*plan, 4, reader));
        }
        ACCESS_CHECK(hasPredecessor(*plan, 6, 4) && hasPredecessor(*plan, 6, 5));
        ACCESS_CHECK(hasPredecessor(*plan, 7, 6));

        const std::array writerThenLayout{
            GraphAccessPass{.uses = {imageUse(ResourceState::General, kComputeWrite, true)}},
            GraphAccessPass{.uses = {imageUse(ResourceState::ShaderRead, kComputeRead)}},
            GraphAccessPass{.uses = {imageUse(ResourceState::ShaderRead, kComputeRead)}},
            GraphAccessPass{.uses = {imageUse(ResourceState::ShaderRead, kFragmentRead)}},
        };
        auto written = buildGraphAccessPlan(resources, writerThenLayout);
        ACCESS_CHECK(written && written->passes[1].barriers.size() == 1 && written->passes[2].barriers.empty());
        ACCESS_CHECK(written->passes[3].barriers.size() == 1);
        ACCESS_CHECK(hasPredecessor(*written, 3, 0) && hasPredecessor(*written, 3, 1));
        ACCESS_CHECK(containsBits(written->passes[3].barriers.front().beforeScope.access,
            AccessBits::ShaderWrite | AccessBits::MemoryWrite));
        return RHITestResult::pass();
    }
};

class AccessPlanRawVisibilityInitialQueueTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {std::string("graph.plan.contract.") + name}};
    }

    AccessPlanRawVisibilityInitialQueueTest() { name = "render_graph_access_plan_raw_visibility_initial_queue"; }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const std::array resources{GraphAccessResource{.type = render::RenderGraphResourceType::Buffer,
            .state = ResourceState::General, .scope = kComputeWrite}};
        const std::array passes{
            GraphAccessPass{.queue = 0, .uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.queue = 0, .uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.queue = 1, .uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.queue = 1, .uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.queue = 0, .uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.queue = 2, .uses = {bufferUse(kFragmentRead)}},
            GraphAccessPass{.queue = 2, .uses = {bufferUse(kFragmentRead)}},
        };
        auto plan = buildGraphAccessPlan(resources, passes);
        ACCESS_CHECK(plan);
        for (size_t pass = 0; pass < passes.size(); ++pass) {
            const bool firstOnQueue = pass == 0 || pass == 2 || pass == 5;
            ACCESS_CHECK(plan->passes[pass].barriers.size() == (firstOnQueue ? 1u : 0u));
            // Initial imports have no in-plan producer. Their independent
            // consumers must not inherit another queue's coverage or edges.
            ACCESS_CHECK(plan->passes[pass].predecessors.empty());
        }
        const std::array undefined{GraphAccessResource{.type = render::RenderGraphResourceType::Buffer}};
        const std::array remoteThenLocal{
            GraphAccessPass{.queue = 0, .uses = {bufferUse(kComputeWrite, true)}},
            GraphAccessPass{.queue = 1, .uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.queue = 0, .uses = {bufferUse(kComputeRead)}},
            GraphAccessPass{.queue = 0, .uses = {bufferUse(kComputeRead)}},
        };
        auto fanout = buildGraphAccessPlan(undefined, remoteThenLocal);
        ACCESS_CHECK(fanout && fanout->passes[1].barriers.empty());
        ACCESS_CHECK(fanout->passes[2].barriers.size() == 1 && fanout->passes[3].barriers.empty());
        for (size_t reader = 1; reader < remoteThenLocal.size(); ++reader) {
            ACCESS_CHECK(fanout->passes[reader].predecessors.size() == 1);
            ACCESS_CHECK(hasPredecessor(*fanout, reader, 0));
        }
        return RHITestResult::pass();
    }
};

// Execute the existing copy shader on graphics so the same reflected resource
// fans out onto genuinely different queues without duplicating shader plumbing.
class AccessPlanGraphicsCopyPass final : public render::ComputePass {
public:
    render::QueueType queueType() const override { return render::QueueType::Graphics; }
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }
    render::CPURecordingPolicy cpuRecordingPolicy() const override { return render::CPURecordingPolicy::ParallelJoined; }
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext& context) const override
    {
        return pass_->reflect(context);
    }
    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        return pass_->compile(context, log);
    }
    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        return pass_->execute(context);
    }
private:
    std::unique_ptr<render::RenderGraphPass> pass_ = render::builtin_pass::createRenderGraphBufferCopyPass();
};

class AccessPlanGPUFanoutTest final : public RHITest {
public:
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::gpuMetadata({"graph.fanout.readback", "graph.joined.pipelined.reuse.readback"},
            bench::Layer::RenderGraph, "async", "sync", {"fanout.bin"});
    }

    AccessPlanGPUFanoutTest() { type = RHITestType::Rendering; name = "render_graph_access_plan_gpu_fanout"; }
    RHITestResult run(RHITestContext& context) override
    {
        constexpr std::array expected{0x11223344u, 0xAABBCCDDu, 0xDEADBEEFu, 0xCAFEBABEu};
        static const bool registered = render::registerRenderGraphPassType("AccessPlanGraphicsCopyPass",
            "Access-plan queue fanout regression", [] { return std::make_unique<AccessPlanGraphicsCopyPass>(); });
        (void)registered;
        auto created = bench::createTestDevice(context, {.applicationName = "Access plan fanout",
            .enableValidation = context.enableValidation, .enableBindlessDescriptorHeap = true, .enableAsyncCompute = true});
        ACCESS_CHECK(created);
        auto device = std::move(*created);
        auto* graphics = device->getQueue(render::QueueType::Graphics);
        auto* compute = device->getQueue(render::QueueType::Compute);
        ACCESS_CHECK(graphics && compute);
        render::RenderGraph graph;
        graph.addNode("RenderGraphBufferWritePass", "Writer");
        for (uint32_t branch = 0; branch < 6; ++branch) {
            const auto name = "Reader" + std::to_string(branch);
            graph.addNode(branch % 2 ? "AccessPlanGraphicsCopyPass" : "RenderGraphBufferCopyPass", name);
            graph.addEdge("Writer.data", name + ".source");
            graph.markOutput(name + ".data");
        }
        render::RenderGraphExecutor executor;
        std::string log;
        auto compiled = executor.compile(*device, graph, 1, 1, log);
        if (!compiled) { return RHITestResult::fail("compile: " + log); }
        for (bool aliasQueues : {false, true}) {
            for (uint32_t workers : {1u, 4u}) {
                for (auto mode : {render::FrameSubmissionMode::Joined, render::FrameSubmissionMode::Pipelined}) {
                    // Consecutive submissions reuse graph resources across both frame slots.
                    for (uint32_t frame = 0; frame < 4; ++frame) {
                        ACCESS_REQUIRE(executor.execute({.graphicsQueue = graphics,
                            .computeQueue = aliasQueues ? graphics : compute, .recordingWorkerLimit = workers,
                            .recordingBatchWorkload = 1, .submissionMode = mode}));
                    }
                    ACCESS_REQUIRE(executor.waitForSubmittedWork(5'000'000'000ull));
                    for (uint32_t branch = 0; branch < 6; ++branch) {
                        auto* output = executor.outputResource("Reader" + std::to_string(branch) + ".data");
                        ACCESS_CHECK(output && output->buffer && output->bufferDesc.size == sizeof(expected));
                        output->buffer->invalidate();
                        auto* mapped = output->buffer->map();
                        ACCESS_CHECK(mapped);
                        std::array<uint32_t, 4> actual{};
                        std::memcpy(actual.data(), mapped, sizeof(actual));
                        output->buffer->unmap();
                        bench::readbackEvidence(context, "fanout.bin", std::span<const uint32_t>(actual));
                        ACCESS_CHECK(actual == expected);
                    }
                }
            }
        }
        ACCESS_REQUIRE(device->waitIdle());

        return RHITestResult::pass(graphics->sameQueue(*compute)
            ? "32 frames, six consumers; device exposes aliased compute and graphics queues"
            : "32 frames, six consumers; distinct compute/graphics queues and explicit queue aliases");
    }
};

class TemporalValidationTestPass final : public render::ComputePass {
public:
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureInput("prevHistory").sampledRead().temporalRead("accum", -1);
        reflection.addTextureOutput("currHistory").storageWrite().temporalWrite("accum");
        reflection.addTextureOutput("color").colorWrite();
        return reflection;
    }
    render::Result<> execute(render::RenderGraphExecutionContext&) override { return {}; }
};

class ResourceLifecycleContractTest final : public RHITest {
public:
    ResourceLifecycleContractTest() { name = "render_graph_resource_lifecycle_contracts"; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {"graph.lifecycle.contract.ids_versions_snapshot_temporal"}};
    }
    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }
    RHITestResult check()
    {
        const auto idA = render::makeLogicalResourceId("render.environment", "radiance", 1, 0x1234);
        const auto idA2 = render::makeLogicalResourceId("render.environment", "radiance", 1, 0x1234);
        const auto idViewB = render::makeLogicalResourceId("render.environment", "radiance", 2, 0x1234);
        const auto idSharedMedium = render::makeLogicalResourceId("render.environment", "transmittance", 0, 0xABCD);
        ACCESS_CHECK(idA.valid() && idA == idA2);
        ACCESS_CHECK(idA.value != idViewB.value);
        ACCESS_CHECK(idSharedMedium.viewId == 0 && idSharedMedium.value != idA.value);

        const render::ResourceVersionId v1{.logicalId = idA, .version = 1, .contentRevision = 42, .allocationGeneration = 1};
        const render::ResourceVersionId v2Rebuilt{.logicalId = idA, .version = 2, .contentRevision = 42, .allocationGeneration = 2};
        ACCESS_CHECK(v1.valid() && v2Rebuilt.valid());
        ACCESS_CHECK(v1.contentRevision == v2Rebuilt.contentRevision);
        ACCESS_CHECK(v1.allocationGeneration != v2Rebuilt.allocationGeneration);
        ACCESS_CHECK(!(v1 == v2Rebuilt));

        struct DummySet {
            int value = 0;
        };
        auto alive = std::make_shared<bool>(true);
        std::weak_ptr<bool> weakAlive = alive;
        render::FrameExecutionResourceSnapshot snapshotN;
        snapshotN.beginBuild(10, 1);
        auto setN = std::make_shared<DummySet>(DummySet{.value = 77});
        ACCESS_REQUIRE(snapshotN.bindResourceSet<DummySet>(setN, alive, idA, v1));
        ACCESS_REQUIRE(snapshotN.bindLogicalResource("env.radiance", render::ResolvedLogicalBinding{
            .logicalId = idA, .version = v1, .ownership = render::RenderGraphResourceOwnership::ProviderOwned,
            .type = render::RenderGraphResourceType::Texture2D, .backingAllocationId = 9001, .owner = alive,
            .producerName = "render.environment"}));
        snapshotN.freeze();
        ACCESS_CHECK(snapshotN.frozen());
        // Post-freeze mutation must fail without altering frozen bindings.
        ACCESS_CHECK(render::hasError(snapshotN.bindResourceSet<DummySet>(
            std::make_shared<DummySet>(DummySet{.value = 99}), nullptr, idViewB, v2Rebuilt), render::Error::InvalidArgument));
        ACCESS_CHECK(render::hasError(snapshotN.retainOwner(std::make_shared<int>(1)), render::Error::InvalidArgument));
        alive.reset();
        setN.reset();
        ACCESS_CHECK(!weakAlive.expired());
        ACCESS_CHECK(snapshotN.resourceSet<DummySet>() != nullptr && snapshotN.resourceSet<DummySet>()->value == 77);
        const auto* bound = snapshotN.findLogicalResource("env.radiance");
        ACCESS_CHECK(bound != nullptr && bound->backingAllocationId == 9001 && bound->version == v1);

        // Building Frame N+1 snapshot must not disturb Frame N snapshot.
        render::FrameExecutionResourceSnapshot snapshotN1;
        snapshotN1.beginBuild(11, 1);
        ACCESS_REQUIRE(snapshotN1.bindResourceSet<DummySet>(
            std::make_shared<DummySet>(DummySet{.value = 88}), nullptr, idViewB, v2Rebuilt));
        snapshotN1.freeze();
        ACCESS_CHECK(snapshotN.resourceSet<DummySet>()->value == 77);
        ACCESS_CHECK(snapshotN1.resourceSet<DummySet>()->value == 88);

        // Temporal reflection validation contract.
        static const bool registered = render::registerRenderGraphPassType("TemporalValidationTestPass",
            "Temporal field validation contract", [] { return std::make_unique<TemporalValidationTestPass>(); });
        (void)registered;
        render::RenderGraph validTemporalGraph;
        validTemporalGraph.addNode("TemporalValidationTestPass", "Accum");
        validTemporalGraph.markOutput("Accum.color");
        std::string log;
        ACCESS_CHECK(validTemporalGraph.validate(log));

        render::RenderGraph invalidTemporalEdgeGraph;
        invalidTemporalEdgeGraph.addNode("ClearColorPass", "Clear");
        invalidTemporalEdgeGraph.addNode("TemporalValidationTestPass", "Accum");
        invalidTemporalEdgeGraph.addEdge("Clear.color", "Accum.prevHistory");
        invalidTemporalEdgeGraph.markOutput("Accum.color");
        ACCESS_CHECK(!invalidTemporalEdgeGraph.validate(log));

        return RHITestResult::pass();
    }
};

class CrossFrameTrackerAndVersionPoolTest final : public RHITest {
public:
    CrossFrameTrackerAndVersionPoolTest() { type = RHITestType::Rendering; name = "render_graph_cross_frame_tracker_and_pool"; }
    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = true, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {"graph.lifecycle.cross_frame_tracker", "graph.lifecycle.version_pool"}};
    }
    RHITestResult run(RHITestContext& context) override
    {
        auto created = bench::createTestDevice(context, {.applicationName = "Cross-frame tracker and version pool",
            .enableValidation = context.enableValidation, .enableAsyncCompute = true});
        ACCESS_CHECK(created);
        auto device = std::move(*created);
        auto* graphics = device->getQueue(render::QueueType::Graphics);
        auto* compute = device->getQueue(render::QueueType::Compute);
        ACCESS_CHECK(graphics && compute);

        std::unique_ptr<render::Semaphore> gateA, gateB;
        ACCESS_REQUIRE(device->createSemaphore({.initialValue = 0})
            .transform([&](auto s) { gateA = std::move(s); }));
        ACCESS_REQUIRE(device->createSemaphore({.initialValue = 0})
            .transform([&](auto s) { gateB = std::move(s); }));

        render::QueueSubmissionTracker gfxTracker, cmpTracker;
        ACCESS_REQUIRE(gfxTracker.initialize(*device, *graphics));
        ACCESS_REQUIRE(cmpTracker.initialize(*device, *compute));

        std::unique_ptr<render::CommandPool> gfxPool, cmpPool;
        ACCESS_REQUIRE(device->createCommandPool(*graphics)
            .transform([&](auto p) { gfxPool = std::move(p); }));
        ACCESS_REQUIRE(device->createCommandPool(*compute)
            .transform([&](auto p) { cmpPool = std::move(p); }));

        auto submitGated = [&](render::QueueSubmissionTracker& tracker, render::CommandPool& pool,
            render::Semaphore& gate, render::RenderFrameContext& frame) -> render::Result<render::GPUCompletionPoint> {
            std::unique_ptr<render::CommandBuffer> cmd;
            auto r = pool.createCommandBuffer().transform([&](auto c) { cmd = std::move(c); });
            if (!r) { return render::makeError(r.error()); }
            r = cmd->begin(frame.submissionContext());
            if (!r) { return render::makeError(r.error()); }
            r = cmd->end();
            if (!r) { return render::makeError(r.error()); }
            render::RecordedBatch batch;
            render::CommandBuffer* raw = cmd.get();
            r = batch.seal(frame, {&raw, 1});
            if (!r) { return render::makeError(r.error()); }
            frame.retain(std::shared_ptr<render::CommandBuffer>(std::move(cmd)));
            const render::SemaphoreSubmitDesc wait{.semaphore = &gate, .value = 1,
                .stages = PipelineStageBits::AllCommands};
            render::SubmissionReceipt receipt;
            r = tracker.submitBatch(batch, {.waitSemaphores = {&wait, 1}}, frame)
                .transform([&](auto v) { receipt = std::move(v); });
            if (!r) { return render::makeError(r.error()); }
            return receipt.completion();
        };

        // Declare frames BEFORE gateGuard so gateGuard unwinds first and unblocks
        // any in-flight GPU work before ~RenderFrameContext() waits on completion.
        render::RenderFrameContext frameA(0), frameB(1);
        struct GateReleaseGuard {
            render::Semaphore* a = nullptr;
            render::Semaphore* b = nullptr;
            ~GateReleaseGuard()
            {
                if (a) { (void)a->signal(1); }
                if (b) { (void)b->signal(1); }
            }
        } gateGuard{gateA.get(), gateB.get()};

        ACCESS_REQUIRE(frameA.begin(0));
        ACCESS_REQUIRE(frameB.begin(1));
        render::GPUCompletionPoint compA, compB;
        ACCESS_REQUIRE(submitGated(cmpTracker, *cmpPool, *gateA, frameA).transform([&](auto c) { compA = std::move(c); }));
        ACCESS_REQUIRE(frameA.sealRecording());
        ACCESS_REQUIRE(frameA.finishSubmission());
        ACCESS_REQUIRE(submitGated(cmpTracker, *cmpPool, *gateB, frameB).transform([&](auto c) { compB = std::move(c); }));
        ACCESS_REQUIRE(frameB.sealRecording());
        ACCESS_REQUIRE(frameB.finishSubmission());

        const uint64_t backingId = 777;
        const auto logicalId = render::makeLogicalResourceId("test", "sharedTarget");
        render::CrossFrameResourceTracker tracker;

        // Multi-reader WAR: two concurrent readers on distinct completions.
        tracker.commitAcceptedAccess({.backingAllocationId = backingId, .logicalId = logicalId,
            .version = {.logicalId = logicalId, .version = 1, .contentRevision = 1, .allocationGeneration = 1},
            .type = render::RenderGraphResourceType::Texture2D, .frameIndex = 0, .queue = compute,
            .state = ResourceState::ShaderRead, .scope = kComputeRead, .writes = false,
            .completion = compA, .passName = "ReaderA"});
        tracker.commitAcceptedAccess({.backingAllocationId = backingId, .logicalId = logicalId,
            .version = {.logicalId = logicalId, .version = 1, .contentRevision = 1, .allocationGeneration = 1},
            .type = render::RenderGraphResourceType::Texture2D, .frameIndex = 1, .queue = compute,
            .state = ResourceState::ShaderRead, .scope = kComputeRead, .writes = false,
            .completion = compB, .passName = "ReaderB"});
        ACCESS_CHECK(!tracker.isBackingIdle(backingId));
        ACCESS_CHECK(tracker.activeCompletions(backingId).size() == 2);

        // Write on a distinct queue must wait on BOTH readers, not just the last reader.
        const auto warPlan = tracker.planAccess(backingId, "sharedTarget",
            render::RenderGraphResourceType::Texture2D, graphics, ResourceState::ColorAttachment, true);
        ACCESS_CHECK(!warPlan.requiresConservativeFallback);
        if (!graphics->sameQueue(*compute)) {
            ACCESS_CHECK(warPlan.waits.size() == 2);
        }

        // Read-only sharing with matching layout needs no wait on other readers.
        const auto readPlan = tracker.planAccess(backingId, "sharedTarget",
            render::RenderGraphResourceType::Texture2D, graphics, ResourceState::ShaderRead, false);
        ACCESS_CHECK(!readPlan.requiresConservativeFallback);
        ACCESS_CHECK(readPlan.waits.empty());

        // #60 exclusive queue ownership cross-family access forces conservative fallback.
        if (!graphics->sameQueue(*compute)) {
            const auto exclPlan = tracker.planAccess(backingId, "sharedTarget",
                render::RenderGraphResourceType::Texture2D, graphics, ResourceState::ShaderRead, false, true);
            ACCESS_CHECK(exclPlan.requiresConservativeFallback && !exclPlan.conservativeReason.empty());
        }

        // Test RenderGraphResourceVersionPool under MinimizeMemory vs MaximizeOverlap.
        render::DeferredReleaseQueue deferredReleases;
        const render::TextureDesc texDesc{.type = render::TextureType::Texture2D,
            .usage = render::TextureUsageBits::Storage | render::TextureUsageBits::Sampled,
            .format = render::Format::RGBA8Unorm, .width = 64, .height = 64};
        const render::TextureViewDesc viewDesc{.format = render::Format::RGBA8Unorm};
        const uint64_t poolLogicalId = render::makeLogicalResourceId("test", "pooledTex").value;

        render::RenderGraphResourceVersionPool pool;
        pool.setPolicy({.mode = render::RenderGraphMemoryPolicy::MinimizeMemory, .extraVersionBudgetBytes = 0, .maxPhysicalVersionsPerResource = 2});
        render::RenderGraphResourceVersionPool::AcquiredTexture first;
        ACCESS_REQUIRE(pool.acquireTexture(*device, poolLogicalId, texDesc, viewDesc, 0, tracker, deferredReleases)
            .transform([&](auto v) { first = std::move(v); }));
        ACCESS_CHECK(first.texture != nullptr && first.physicalVersionCount == 1 && !first.extraVersion);

        // Mark first backing busy on compA.
        tracker.commitAcceptedAccess({.backingAllocationId = first.backingAllocationId,
            .type = render::RenderGraphResourceType::Texture2D, .frameIndex = 0, .queue = graphics,
            .state = ResourceState::General, .scope = kComputeWrite, .writes = true,
            .completion = compA, .passName = "PoolWriter0"});

        // MinimizeMemory must reuse the single backing (0 extra versions).
        render::RenderGraphResourceVersionPool::AcquiredTexture secondMinMem;
        ACCESS_REQUIRE(pool.acquireTexture(*device, poolLogicalId, texDesc, viewDesc, 1, tracker, deferredReleases)
            .transform([&](auto v) { secondMinMem = std::move(v); }));
        ACCESS_CHECK(secondMinMem.backingAllocationId == first.backingAllocationId);
        ACCESS_CHECK(pool.stats().extraVersionCount == 0);

        // MaximizeOverlap with zero budget still refuses extra allocation.
        pool.setPolicy({.mode = render::RenderGraphMemoryPolicy::MaximizeOverlap, .extraVersionBudgetBytes = 1, .maxPhysicalVersionsPerResource = 2});
        render::RenderGraphResourceVersionPool::AcquiredTexture secondOverBudget;
        ACCESS_REQUIRE(pool.acquireTexture(*device, poolLogicalId, texDesc, viewDesc, 2, tracker, deferredReleases)
            .transform([&](auto v) { secondOverBudget = std::move(v); }));
        ACCESS_CHECK(secondOverBudget.backingAllocationId == first.backingAllocationId);
        ACCESS_CHECK(pool.stats().extraVersionCount == 0);

        // MaximizeOverlap with adequate budget allocates a second physical version while backing 0 is busy.
        pool.setPolicy({.mode = render::RenderGraphMemoryPolicy::MaximizeOverlap,
            .extraVersionBudgetBytes = 4ull * 1024 * 1024, .maxPhysicalVersionsPerResource = 2});
        render::RenderGraphResourceVersionPool::AcquiredTexture secondOverlap;
        ACCESS_REQUIRE(pool.acquireTexture(*device, poolLogicalId, texDesc, viewDesc, 3, tracker, deferredReleases)
            .transform([&](auto v) { secondOverlap = std::move(v); }));
        ACCESS_CHECK(secondOverlap.backingAllocationId != first.backingAllocationId);
        ACCESS_CHECK(secondOverlap.extraVersion && secondOverlap.physicalVersionCount == 2);
        ACCESS_CHECK(pool.stats().extraVersionCount == 1 && pool.stats().extraVersionBytes > 0);

        // Signal Gate A only: backingId still busy via Gate B; first pooled backing becomes idle!
        ACCESS_REQUIRE(gateA->signal(1));
        gateGuard.a = nullptr;
        ACCESS_REQUIRE(compA.wait(5'000'000'000ull));
        ACCESS_CHECK(!tracker.isBackingIdle(backingId));
        ACCESS_CHECK(tracker.isBackingIdle(first.backingAllocationId));

        // Mark second backing busy on compB; acquiring again must reuse idle first backing (no 3rd alloc).
        tracker.commitAcceptedAccess({.backingAllocationId = secondOverlap.backingAllocationId,
            .type = render::RenderGraphResourceType::Texture2D, .frameIndex = 3, .queue = compute,
            .state = ResourceState::General, .scope = kComputeWrite, .writes = true,
            .completion = compB, .passName = "PoolWriter3"});
        render::RenderGraphResourceVersionPool::AcquiredTexture thirdReused;
        ACCESS_REQUIRE(pool.acquireTexture(*device, poolLogicalId, texDesc, viewDesc, 4, tracker, deferredReleases)
            .transform([&](auto v) { thirdReused = std::move(v); }));
        ACCESS_CHECK(thirdReused.backingAllocationId == first.backingAllocationId);
        ACCESS_CHECK(pool.stats().totalPhysicalVersions == 2);

        // Signal Gate B: now both readers are done and backingId is completely idle!
        ACCESS_REQUIRE(gateB->signal(1));
        gateGuard.b = nullptr;
        ACCESS_REQUIRE(compB.wait(5'000'000'000ull));
        ACCESS_CHECK(tracker.isBackingIdle(backingId));
        const auto idleWarPlan = tracker.planAccess(backingId, "sharedTarget",
            render::RenderGraphResourceType::Texture2D, graphics, ResourceState::ColorAttachment, true);
        ACCESS_CHECK(idleWarPlan.waits.empty());

        pool.retireAll(tracker, deferredReleases);
        deferredReleases.collect();
        ACCESS_REQUIRE(frameA.wait(5'000'000'000ull));
        ACCESS_REQUIRE(frameB.wait(5'000'000'000ull));
        ACCESS_REQUIRE(device->waitIdle());
        return RHITestResult::pass();
    }
};

METALLIC_REGISTER_RHI_TEST(AccessPlanWriterVisibilityTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanAccelerationStructureTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanQueueFanoutTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanWarTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanImageLayoutTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanAliasesTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanInvalidInputTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanFrameBoundaryTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanInternalBoundaryTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanRawVisibilityReuseTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanRawVisibilityScopePairsTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanRawVisibilityWriterGenerationTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanRawVisibilityLayoutGenerationTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanRawVisibilityInitialQueueTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanGPUFanoutTest);
struct AccessPlanVisibilityPush {
    uint32_t inputResource = 0;
    uint32_t outputResource = 0;
    uint32_t width = 0;
    uint32_t height = 0;
};

constexpr const char* kAccessPlanVisibilityProbeModule = "AccessPlanVisibilityProbe";
constexpr const char* kAccessPlanVisibilityProbeSearchPath = PROJECT_SOURCE_DIR "/tests/rhi/shaders";

render::Result<> compileProbeShaderModule(
    render::Device& device,
    const char* entryPoint,
    std::unique_ptr<render::ShaderModule>& outModule,
    std::string& log)
{
    render::ShaderCompileResult compiled;
    auto result = render::ShaderRegistry::instance().getShader(render::SlangShaderDesc{
        .moduleName = kAccessPlanVisibilityProbeModule,
        .entryPointName = entryPoint,
        .searchPath = kAccessPlanVisibilityProbeSearchPath,
    }, compiled.diagnostics).transform([&](auto value) { compiled = std::move(value); });
    if (!result) {
        log += std::string("getShader(") + entryPoint + "): " + compiled.diagnostics;
        return result;
    }
    const std::string debugName = std::string(kAccessPlanVisibilityProbeModule) + "." + entryPoint;
    return render::ShaderRegistry::instance().getShaderModule(device, render::ShaderModuleDesc{
        .spirv = compiled.spirv,
        .debugName = debugName.c_str(),
    }).transform([&](auto value) { outModule = std::move(value); });
}

class AccessPlanComputeWriteTexturePass final : public render::ComputePass {
public:
    render::QueueType queueType() const override { return render::QueueType::Graphics; }
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureOutput("image", "Compute-written RGBA8 texture")
            .storageWrite()
            .transient(render::RenderGraphInitialization::FullOverwrite)
            .format = render::Format::RGBA8Unorm;
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        if (!context.device || !context.device->capabilities().bindlessDescriptorHeap) {
            return render::makeError(render::Error::Unsupported);
        }
        if (pipeline_) { return {}; }
        if (auto r = render::ResourceRegistry::forDevice(*context.device)
                .transform([&](auto value) { registry_ = std::move(value); }); !r) {
            return r;
        }
        auto result = compileProbeShaderModule(*context.device, "accessPlanWriteTextureMain", shader_, log);
        if (!result) { return result; }
        return render::ShaderRegistry::instance().getComputePipeline(*context.device, render::ComputePipelineDesc{
            .computeShader = {shader_.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(AccessPlanVisibilityPush),
        }).transform([&](auto value) { pipeline_ = std::move(value); });
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::TextureHandle image = context.outputTexture("image");
        if (!image.valid() || !image.view() || !registry_ || !pipeline_) {
            return render::makeError(render::Error::InvalidArgument);
        }
        render::ResourceLease imageLease;
        if (auto r = registry_->storageImage(*image.view())
                .transform([&](auto value) { imageLease = std::move(value); }); !r) {
            return r;
        }
        if (auto r = registry_->bind(context.commandBuffer(), std::array{imageLease}); !r) { return r; }
        const AccessPlanVisibilityPush push{
            .inputResource = 0,
            .outputResource = imageLease.shaderIndex(),
            .width = context.width(),
            .height = context.height(),
        };
        if (auto r = context.commandBuffer().pushBindlessData(&push, sizeof(push)); !r) { return r; }
        if (auto r = context.commandBuffer().bindExecution(pipeline_->execution()); !r) { return r; }
        return context.commandBuffer().dispatch((context.width() + 7u) / 8u, (context.height() + 7u) / 8u, 1u);
    }

private:
    std::shared_ptr<render::ResourceRegistry> registry_;
    std::unique_ptr<render::ShaderModule> shader_;
    std::unique_ptr<render::ComputePipeline> pipeline_;
};

class AccessPlanComputeReadTexturePass final : public render::ComputePass {
public:
    render::QueueType queueType() const override { return render::QueueType::Graphics; }
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureInput("source", "Texture read by compute")
            .sampledRead()
            .format = render::Format::RGBA8Unorm;
        reflection.addBufferOutput("pixel", "Captured RGBA8 word")
            .buffer(16)
            .storageWrite()
            .transient(render::RenderGraphInitialization::FullOverwrite);
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        if (!context.device || !context.device->capabilities().bindlessDescriptorHeap) {
            return render::makeError(render::Error::Unsupported);
        }
        if (pipeline_) { return {}; }
        if (auto r = render::ResourceRegistry::forDevice(*context.device)
                .transform([&](auto value) { registry_ = std::move(value); }); !r) {
            return r;
        }
        auto result = compileProbeShaderModule(*context.device, "accessPlanComputeReadTextureMain", shader_, log);
        if (!result) { return result; }
        return render::ShaderRegistry::instance().getComputePipeline(*context.device, render::ComputePipelineDesc{
            .computeShader = {shader_.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(AccessPlanVisibilityPush),
        }).transform([&](auto value) { pipeline_ = std::move(value); });
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::TextureHandle source = context.inputTexture("source");
        const render::BufferHandle pixel = context.outputBuffer("pixel");
        if (!source.valid() || !source.view() || !pixel.valid() || !pixel.buffer() || !registry_ || !pipeline_) {
            return render::makeError(render::Error::InvalidArgument);
        }
        render::ResourceLease sourceLease;
        render::ResourceLease pixelLease;
        if (auto r = registry_->sampledImage(*source.view(), render::TextureLayout::ShaderRead)
                .transform([&](auto value) { sourceLease = std::move(value); }); !r) {
            return r;
        }
        if (auto r = registry_->storageBuffer(*pixel.buffer())
                .transform([&](auto value) { pixelLease = std::move(value); }); !r) {
            return r;
        }
        if (auto r = registry_->bind(context.commandBuffer(), std::array{sourceLease, pixelLease}); !r) { return r; }
        const AccessPlanVisibilityPush push{
            .inputResource = sourceLease.shaderIndex(),
            .outputResource = pixelLease.shaderIndex(),
            .width = context.width(),
            .height = context.height(),
        };
        if (auto r = context.commandBuffer().pushBindlessData(&push, sizeof(push)); !r) { return r; }
        if (auto r = context.commandBuffer().bindExecution(pipeline_->execution()); !r) { return r; }
        return context.commandBuffer().dispatch(1u, 1u, 1u);
    }

private:
    std::shared_ptr<render::ResourceRegistry> registry_;
    std::unique_ptr<render::ShaderModule> shader_;
    std::unique_ptr<render::ComputePipeline> pipeline_;
};

class AccessPlanFragmentReadTexturePass final : public render::RasterPass {
public:
    bool supportsFrameOverlap() const override { return true; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureInput("source", "Same-state ShaderRead texture read in fragment stage")
            .sampledRead()
            .format = render::Format::RGBA8Unorm;
        reflection.addTextureOutput("color", "Fragment output")
            .colorWrite()
            .transient(render::RenderGraphInitialization::Clear)
            .format = render::Format::RGBA8Unorm;
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        if (!context.device || !context.device->capabilities().bindlessDescriptorHeap) {
            return render::makeError(render::Error::Unsupported);
        }
        if (pipeline_) { return {}; }
        if (auto r = render::ResourceRegistry::forDevice(*context.device)
                .transform([&](auto value) { registry_ = std::move(value); }); !r) {
            return r;
        }
        if (auto r = compileProbeShaderModule(*context.device, "accessPlanFullscreenVertexMain", vertexShader_, log); !r) { return r; }
        if (auto r = compileProbeShaderModule(*context.device, "accessPlanFragmentReadTextureMain", fragmentShader_, log); !r) { return r; }
        return render::ShaderRegistry::instance().getGraphicsPipeline(*context.device, render::GraphicsPipelineDesc{
            .vertexShader = {vertexShader_.get()},
            .fragmentShader = {fragmentShader_.get()},
            .colorFormats = {render::Format::RGBA8Unorm},
            .colorAttachmentCount = 1,
            .topology = render::PrimitiveTopology::TriangleList,
            .usesBindlessHeap = true,
        }).transform([&](auto value) { pipeline_ = std::move(value); });
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::TextureHandle source = context.inputTexture("source");
        const render::TextureHandle color = context.outputTexture("color");
        if (!source.valid() || !source.view() || !color.valid() || !registry_ || !pipeline_) {
            return render::makeError(render::Error::InvalidArgument);
        }
        render::ResourceLease sourceLease;
        if (auto r = registry_->sampledImage(*source.view(), render::TextureLayout::ShaderRead)
                .transform([&](auto value) { sourceLease = std::move(value); }); !r) {
            return r;
        }
        const render::Rect area{.x = 0, .y = 0, .width = context.width(), .height = context.height()};
        render::RenderingAttachmentDesc attachment{
            .view = color.view(),
            .layout = render::TextureLayout::ColorAttachment,
            .loadOp = render::LoadOp::Clear,
            .storeOp = render::StoreOp::Store,
            .clearColor = render::ColorValue{0.0f, 0.0f, 0.0f, 1.0f},
        };
        if (auto r = context.commandBuffer().beginRendering({.renderArea = area, .colorAttachments = {&attachment, 1}}); !r) { return r; }
        if (auto r = context.commandBuffer().setViewport({.width = float(context.width()), .height = float(context.height()), .maxDepth = 1.0f}); !r) { return r; }
        context.commandBuffer().setScissor(area);
        if (auto r = registry_->bind(context.commandBuffer(), std::array{sourceLease}); !r) { return r; }
        const AccessPlanVisibilityPush push{
            .inputResource = sourceLease.shaderIndex(),
            .outputResource = 0,
            .width = context.width(),
            .height = context.height(),
        };
        if (auto r = context.commandBuffer().bindExecution(pipeline_->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = context.commandBuffer().draw(3); !r) { return r; }
        context.commandBuffer().endRendering();
        return {};
    }

private:
    std::shared_ptr<render::ResourceRegistry> registry_;
    std::unique_ptr<render::ShaderModule> vertexShader_;
    std::unique_ptr<render::ShaderModule> fragmentShader_;
    std::unique_ptr<render::GraphicsPipeline> pipeline_;
};

class AccessPlanFragmentReadBufferPass final : public render::RasterPass {
public:
    bool supportsFrameOverlap() const override { return true; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBufferInput("source", "Same-state General buffer read in fragment stage")
            .buffer(16)
            .storageRead()
            .bindlessBuffer();
        reflection.addTextureOutput("color", "Fragment output")
            .colorWrite()
            .transient(render::RenderGraphInitialization::Clear)
            .format = render::Format::RGBA8Unorm;
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        if (!context.device || !context.device->capabilities().bindlessDescriptorHeap) {
            return render::makeError(render::Error::Unsupported);
        }
        if (pipeline_) { return {}; }
        if (auto r = compileProbeShaderModule(*context.device, "accessPlanFullscreenVertexMain", vertexShader_, log); !r) { return r; }
        if (auto r = compileProbeShaderModule(*context.device, "accessPlanFragmentReadBufferMain", fragmentShader_, log); !r) { return r; }
        return render::ShaderRegistry::instance().getGraphicsPipeline(*context.device, render::GraphicsPipelineDesc{
            .vertexShader = {vertexShader_.get()},
            .fragmentShader = {fragmentShader_.get()},
            .colorFormats = {render::Format::RGBA8Unorm},
            .colorAttachmentCount = 1,
            .topology = render::PrimitiveTopology::TriangleList,
            .usesBindlessHeap = true,
        }).transform([&](auto value) { pipeline_ = std::move(value); });
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::BufferHandle source = context.inputBuffer("source");
        const render::TextureHandle color = context.outputTexture("color");
        if (!source.valid() || !source.bindlessHandle().valid() || !color.valid() || !pipeline_) {
            return render::makeError(render::Error::InvalidArgument);
        }
        const render::Rect area{.x = 0, .y = 0, .width = context.width(), .height = context.height()};
        render::RenderingAttachmentDesc attachment{
            .view = color.view(),
            .layout = render::TextureLayout::ColorAttachment,
            .loadOp = render::LoadOp::Clear,
            .storeOp = render::StoreOp::Store,
            .clearColor = render::ColorValue{0.0f, 0.0f, 0.0f, 1.0f},
        };
        if (auto r = context.commandBuffer().beginRendering({.renderArea = area, .colorAttachments = {&attachment, 1}}); !r) { return r; }
        if (auto r = context.commandBuffer().setViewport({.width = float(context.width()), .height = float(context.height()), .maxDepth = 1.0f}); !r) { return r; }
        context.commandBuffer().setScissor(area);
        const AccessPlanVisibilityPush push{
            .inputResource = source.bindlessHandle().shaderIndex,
            .outputResource = 0,
            .width = context.width(),
            .height = context.height(),
        };
        if (auto r = context.commandBuffer().bindExecution(pipeline_->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = context.commandBuffer().draw(3); !r) { return r; }
        context.commandBuffer().endRendering();
        return {};
    }

private:
    std::unique_ptr<render::ShaderModule> vertexShader_;
    std::unique_ptr<render::ShaderModule> fragmentShader_;
    std::unique_ptr<render::GraphicsPipeline> pipeline_;
};

class AccessPlanGraphicsBufferWritePass final : public render::ComputePass {
public:
    render::QueueType queueType() const override { return render::QueueType::Graphics; }
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    render::RenderPassReflection reflect(const render::RenderGraphCompileContext& context) const override { return pass_->reflect(context); }
    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override { return pass_->compile(context, log); }
    render::Result<> execute(render::RenderGraphExecutionContext& context) override { return pass_->execute(context); }
private:
    std::unique_ptr<render::RenderGraphPass> pass_ = render::builtin_pass::createRenderGraphBufferWritePass();
};

class AccessPlanGPUReadVisibilityFrontierTest final : public RHITest {
public:
    AccessPlanGPUReadVisibilityFrontierTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_access_plan_gpu_read_visibility_frontier";
    }

    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "sync", .profile = "sync", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = true, .validation = bench::Validation::Synchronization, .queues = {}},
            .coverage = {"graph.plan.gpu.compute_write_compute_read_fragment_read.buffer",
                "graph.plan.gpu.compute_write_compute_read_fragment_read.texture"}};
    }

    RHITestResult run(RHITestContext& context) override
    {
        static const bool reg1 = render::registerRenderGraphPassType("AccessPlanGraphicsBufferWritePass",
            "Graphics-queue compute buffer write", [] { return std::make_unique<AccessPlanGraphicsBufferWritePass>(); });
        static const bool reg2 = render::registerRenderGraphPassType("AccessPlanGraphicsCopyPass",
            "Access-plan queue fanout regression", [] { return std::make_unique<AccessPlanGraphicsCopyPass>(); });
        static const bool reg3 = render::registerRenderGraphPassType("AccessPlanComputeWriteTexturePass",
            "Compute texture write", [] { return std::make_unique<AccessPlanComputeWriteTexturePass>(); });
        static const bool reg4 = render::registerRenderGraphPassType("AccessPlanComputeReadTexturePass",
            "Compute texture read", [] { return std::make_unique<AccessPlanComputeReadTexturePass>(); });
        static const bool reg5 = render::registerRenderGraphPassType("AccessPlanFragmentReadTexturePass",
            "Fragment texture read", [] { return std::make_unique<AccessPlanFragmentReadTexturePass>(); });
        static const bool reg6 = render::registerRenderGraphPassType("AccessPlanFragmentReadBufferPass",
            "Fragment buffer read", [] { return std::make_unique<AccessPlanFragmentReadBufferPass>(); });
        (void)reg1; (void)reg2; (void)reg3; (void)reg4; (void)reg5; (void)reg6;

        constexpr uint32_t kDim = 16;
        constexpr uint64_t kImageBytes = uint64_t(kDim) * kDim * 4ull;
        constexpr uint32_t kExpectedTexturePixel = 0xFFC08040u;
        constexpr uint32_t kExpectedBufferPixel = 0xBEEFDD44u;
        constexpr std::array<uint32_t, 4> kExpectedWords{0x11223344u, 0xAABBCCDDu, 0xDEADBEEFu, 0xCAFEBABEu};

        auto created = bench::createTestDevice(context, {
            .applicationName = "AccessPlan GPU Read Visibility Frontier",
            .enableValidation = context.enableValidation,
            .enableSynchronizationValidation = context.enableValidation,
            .enableBindlessDescriptorHeap = true,
            .enableAsyncCompute = true,
        });
        if (!created) {
            if (render::hasError(created, render::Error::Unsupported)) {
                return RHITestResult::skip("bindless/sync device unsupported");
            }
            return RHITestResult::fail("createTestDevice failed");
        }
        auto device = std::move(*created);
        auto* graphics = device->getQueue(render::QueueType::Graphics);
        auto* compute = device->getQueue(render::QueueType::Compute);
        ACCESS_CHECK(graphics != nullptr);

        std::unique_ptr<render::Buffer> readback;
        ACCESS_REQUIRE(device->createBuffer(render::BufferDesc{
            .size = kImageBytes,
            .usage = render::BufferUsageBits::TransferDestination,
            .memoryLocation = render::MemoryLocation::HostReadback,
        }).transform([&](auto value) { readback = std::move(value); }));

        std::unique_ptr<render::CommandPool> pool;
        ACCESS_REQUIRE(device->createCommandPool(*graphics).transform([&](auto value) { pool = std::move(value); }));
        std::unique_ptr<render::CommandBuffer> cmd;
        ACCESS_REQUIRE(pool->createCommandBuffer().transform([&](auto value) { cmd = std::move(value); }));
        render::QueueSubmissionTracker tracker;
        ACCESS_REQUIRE(tracker.initialize(*device, *graphics));

        const auto readbackPixels = [&](render::RenderGraphExecutor& executor, std::string_view outputName,
            std::vector<uint32_t>& outPixels) -> render::Result<> {
            auto* res = executor.outputResource(outputName);
            if (!res || !res->texture) { return render::makeError(render::Error::InvalidArgument); }
            render::RenderFrameContext frame(0);
            if (auto r = frame.begin(0); !r) { return r; }
            if (auto r = pool->reset(); !r) { return r; }
            if (auto r = cmd->begin(frame.submissionContext()); !r) { return r; }
            if (auto r = executor.transitionOutput(*cmd, outputName, ResourceState::TransferSource); !r) { return r; }
            auto slice = readback->slice({0, kImageBytes});
            if (!slice) { return render::makeError(slice.error()); }
            if (auto r = cmd->copyTextureToBuffer({
                .texture = res->texture, .buffer = *slice,
                .width = kDim, .height = kDim, .depth = 1, .mipLevel = 0, .baseLayer = 0}); !r) { return r; }
            if (auto r = cmd->end(); !r) { return r; }
            render::CommandBuffer* raw = cmd.get();
            if (auto r = tracker.submit({.commandBuffers = {&raw, 1}}, frame); !r) { return r; }
            if (auto r = frame.wait(5'000'000'000ull); !r) { return r; }
            readback->invalidate();
            const void* mapped = readback->map();
            if (!mapped) { return render::makeError(render::Error::Failure); }
            outPixels.resize(size_t(kDim) * kDim);
            std::memcpy(outPixels.data(), mapped, kImageBytes);
            readback->unmap();
            return {};
        };

        const auto verifyFragmentVisibilityBarrier = [](const render::RenderGraphExecutionSnapshot& snapshot,
            std::string_view fragmentPassName, AccessBits requiredSourceAccess) -> bool {
            for (const auto& pass : snapshot.passes) {
                if (pass.name != fragmentPassName) { continue; }
                for (const auto& barrier : pass.barriers) {
                    if (!barrier.executionOnly &&
                        containsBits(barrier.beforeScope.access, requiredSourceAccess) &&
                        containsBits(barrier.afterScope.stages, PipelineStageBits::FragmentShader) &&
                        containsBits(barrier.afterScope.access, AccessBits::ShaderRead)) {
                        return true;
                    }
                }
            }
            return false;
        };

        // Case A: Buffer ComputeWrite(General) -> ComputeRead(General) -> FragmentRead(General) on same queue.
        {
            render::RenderGraph graph;
            graph.setName("ReadVisibilityBufferSameQueue");
            graph.addNode("AccessPlanGraphicsBufferWritePass", "Writer");
            graph.addNode("AccessPlanGraphicsCopyPass", "ComputeReader");
            graph.addNode("AccessPlanFragmentReadBufferPass", "FragmentReader");
            graph.addEdge("Writer.data", "ComputeReader.source");
            graph.addEdge("Writer.data", "FragmentReader.source");
            graph.markOutput("ComputeReader.data");
            graph.markOutput("FragmentReader.color");

            render::RenderGraphExecutor executor;
            executor.setExecutionCaptureEnabled(true);
            std::string log;
            render::RenderGraphCompileOptions options{.extraOutputs = {"FragmentReader.color"}, .enablePreviewOutputAccess = true};
            ACCESS_REQUIRE(executor.compile(*device, graph, kDim, kDim, options, log));
            ACCESS_REQUIRE(executor.execute({.graphicsQueue = graphics, .computeQueue = graphics}));
            ACCESS_REQUIRE(executor.waitForSubmittedWork(5'000'000'000ull));

            auto snapshot = executor.executionSnapshot();
            ACCESS_CHECK(snapshot != nullptr);
            ACCESS_CHECK(verifyFragmentVisibilityBarrier(*snapshot, "FragmentReader", AccessBits::ShaderWrite));

            auto* compOut = executor.outputResource("ComputeReader.data");
            ACCESS_CHECK(compOut && compOut->buffer);
            compOut->buffer->invalidate();
            const void* mapped = compOut->buffer->map();
            ACCESS_CHECK(mapped != nullptr);
            std::array<uint32_t, 4> actualWords{};
            std::memcpy(actualWords.data(), mapped, sizeof(actualWords));
            compOut->buffer->unmap();
            ACCESS_CHECK(actualWords == kExpectedWords);

            std::vector<uint32_t> pixels;
            ACCESS_REQUIRE(readbackPixels(executor, "FragmentReader.color", pixels));
            for (uint32_t pixel : pixels) {
                ACCESS_CHECK(pixel == kExpectedBufferPixel);
            }
        }

        // Case B: Texture ComputeWrite(General) -> ComputeRead(ShaderRead, layout transition) -> FragmentRead(ShaderRead).
        {
            render::RenderGraph graph;
            graph.setName("ReadVisibilityTextureSameQueue");
            graph.addNode("AccessPlanComputeWriteTexturePass", "WriteTex");
            graph.addNode("AccessPlanComputeReadTexturePass", "ComputeReadTex");
            graph.addNode("AccessPlanFragmentReadTexturePass", "FragmentReadTex");
            graph.addEdge("WriteTex.image", "ComputeReadTex.source");
            graph.addEdge("WriteTex.image", "FragmentReadTex.source");
            graph.markOutput("ComputeReadTex.pixel");
            graph.markOutput("FragmentReadTex.color");

            render::RenderGraphExecutor executor;
            executor.setExecutionCaptureEnabled(true);
            std::string log;
            render::RenderGraphCompileOptions options{.extraOutputs = {"FragmentReadTex.color"}, .enablePreviewOutputAccess = true};
            ACCESS_REQUIRE(executor.compile(*device, graph, kDim, kDim, options, log));
            ACCESS_REQUIRE(executor.execute({.graphicsQueue = graphics, .computeQueue = graphics}));
            ACCESS_REQUIRE(executor.waitForSubmittedWork(5'000'000'000ull));

            auto snapshot = executor.executionSnapshot();
            ACCESS_CHECK(snapshot != nullptr);
            ACCESS_CHECK(verifyFragmentVisibilityBarrier(*snapshot, "FragmentReadTex",
                AccessBits::ShaderWrite | AccessBits::MemoryWrite));

            auto* compOut = executor.outputResource("ComputeReadTex.pixel");
            ACCESS_CHECK(compOut && compOut->buffer);
            compOut->buffer->invalidate();
            const void* mapped = compOut->buffer->map();
            ACCESS_CHECK(mapped != nullptr);
            uint32_t computePixel = 0;
            std::memcpy(&computePixel, mapped, sizeof(computePixel));
            compOut->buffer->unmap();
            ACCESS_CHECK(computePixel == kExpectedTexturePixel);

            std::vector<uint32_t> pixels;
            ACCESS_REQUIRE(readbackPixels(executor, "FragmentReadTex.color", pixels));
            for (uint32_t pixel : pixels) {
                ACCESS_CHECK(pixel == kExpectedTexturePixel);
            }
        }

        ACCESS_REQUIRE(device->waitIdle());
        return RHITestResult::pass("Buffer and Texture compute-write -> compute-read -> fragment-read chains preserve writer/layout visibility");
    }
};

class AccessPlanProductionGraphAuditTest final : public RHITest {
public:
    AccessPlanProductionGraphAuditTest()
    {
        name = "render_graph_access_plan_production_graph_audit";
    }

    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {"graph.plan.contract.production_three_stage_read_audit"}};
    }

    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }

    RHITestResult check()
    {
        render::registerBuiltInRenderGraphPasses();
        const std::array<const char*, 4> graphPaths{
            "Pipelines/Samples/gpu_driven_minizorah_vbuffer.metallic_graph.json",
            "Pipelines/Samples/gpu_driven_realtime.metallic_graph.json",
            "Pipelines/Samples/sponza_gi_realtime.metallic_graph.json",
            "Pipelines/Samples/gpu_driven_sponza.metallic_graph.json",
        };
        size_t graphsAudited = 0;
        size_t totalThreeStageChains = 0;
        size_t totalCoveredChains = 0;

        for (const char* relativePath : graphPaths) {
            const auto fullPath = std::filesystem::path(PROJECT_SOURCE_DIR) / relativePath;
            render::RenderGraph graph;
            std::string loadMessage;
            ACCESS_CHECK(render::loadRenderGraphFromFile(fullPath, graph, loadMessage));

            // Topological sort of nodes from declared edges.
            const auto& nodes = graph.nodes();
            std::unordered_map<std::string, size_t> nodeIndexByName;
            for (size_t i = 0; i < nodes.size(); ++i) {
                nodeIndexByName[nodes[i].name] = i;
            }
            std::vector<std::vector<size_t>> adj(nodes.size());
            std::vector<size_t> indegree(nodes.size(), 0);
            std::unordered_map<std::string, std::string> inputSourceMap;
            for (const auto& edge : graph.edges()) {
                const std::string srcFull = render::makeRenderGraphFieldName(edge.srcPass, edge.srcField);
                const std::string dstFull = render::makeRenderGraphFieldName(edge.dstPass, edge.dstField);
                inputSourceMap[dstFull] = srcFull;
                const auto srcIt = nodeIndexByName.find(edge.srcPass);
                const auto dstIt = nodeIndexByName.find(edge.dstPass);
                if (srcIt != nodeIndexByName.end() && dstIt != nodeIndexByName.end() && srcIt->second != dstIt->second) {
                    adj[srcIt->second].push_back(dstIt->second);
                    ++indegree[dstIt->second];
                }
            }
            std::queue<size_t> ready;
            for (size_t i = 0; i < nodes.size(); ++i) {
                if (indegree[i] == 0) { ready.push(i); }
            }
            std::vector<size_t> order;
            while (!ready.empty()) {
                const size_t u = ready.front();
                ready.pop();
                order.push_back(u);
                for (size_t v : adj[u]) {
                    if (--indegree[v] == 0) { ready.push(v); }
                }
            }
            ACCESS_CHECK(order.size() == nodes.size());

            // Build GraphAccessResource and GraphAccessPass on a unified single-queue schedule
            // (worst-case for equal-state read/read visibility loss).
            std::vector<GraphAccessResource> resources;
            std::unordered_map<std::string, size_t> resourceIdByField;
            std::vector<GraphAccessPass> accessPasses(order.size());

            for (size_t passIdx = 0; passIdx < order.size(); ++passIdx) {
                const auto& node = nodes[order[passIdx]];
                auto pass = render::createRenderGraphPass(node.type);
                ACCESS_CHECK(pass != nullptr);
                pass->setProperties(node.properties);
                render::RenderGraphCompileContext compileCtx{};
                compileCtx.width = 1280;
                compileCtx.height = 720;
                const auto reflection = pass->reflect(compileCtx);
                const auto kind = pass->kind();
                for (const auto& field : reflection.fields()) {
                    if (field.isTemporal()) { continue; }
                    const std::string fullName = render::makeRenderGraphFieldName(node.name, field.name);
                    size_t resIdx = SIZE_MAX;
                    if (field.visibility == render::RenderGraphFieldVisibility::Output) {
                        resIdx = resources.size();
                        resources.push_back(GraphAccessResource{.type = field.resourceType});
                        resourceIdByField[fullName] = resIdx;
                    } else {
                        const auto srcIt = inputSourceMap.find(fullName);
                        if (srcIt == inputSourceMap.end()) { continue; }
                        const auto resIt = resourceIdByField.find(srcIt->second);
                        if (resIt == resourceIdByField.end()) { continue; }
                        resIdx = resIt->second;
                    }
                    accessPasses[passIdx].uses.push_back(
                        render::detail::declaredGraphAccess(resIdx, field.access, kind));
                }
            }

            auto plan = buildGraphAccessPlan(resources, accessPasses);
            ACCESS_CHECK(plan.has_value());

            // Audit every writer -> reader1 -> reader2(distinct stage) chain on each resource.
            for (size_t resIdx = 0; resIdx < resources.size(); ++resIdx) {
                size_t lastWriterPass = SIZE_MAX;
                SyncScope lastWriterScope{};
                bool hadFirstReader = false;
                SyncScope firstReaderScope{};
                for (size_t passIdx = 0; passIdx < plan->passes.size(); ++passIdx) {
                    const auto& planned = plan->passes[passIdx];
                    for (const auto& use : planned.uses) {
                        if (use.resource != resIdx) { continue; }
                        if (use.writes) {
                            lastWriterPass = passIdx;
                            lastWriterScope = use.scope;
                            hadFirstReader = false;
                        } else if (lastWriterPass != SIZE_MAX) {
                            if (!hadFirstReader) {
                                hadFirstReader = true;
                                firstReaderScope = use.scope;
                            } else if (!containsBits(firstReaderScope.stages, use.scope.stages) ||
                                       !containsBits(firstReaderScope.access, use.scope.access)) {
                                ++totalThreeStageChains;
                                const bool covered = hasVisibilityBarrier(*plan, lastWriterPass + 1, passIdx,
                                    lastWriterScope.stages, lastWriterScope.access, use.scope.stages);
                                ACCESS_CHECK(covered);
                                ++totalCoveredChains;
                            }
                        }
                    }
                }
            }
            ++graphsAudited;
        }

        return RHITestResult::pass(
            "Audited " + std::to_string(graphsAudited) + " production graphs: " +
            std::to_string(totalCoveredChains) + "/" + std::to_string(totalThreeStageChains) +
            " multi-stage write->read->distinct-stage-read chains have explicit visibility barriers");
    }
};

class AccessPlanBufferSlicesTest final : public RHITest {
public:
    AccessPlanBufferSlicesTest() { name = "render_graph_access_plan_buffer_slices"; }

    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {"graph.plan.contract.buffer_slices"}};
    }

    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }

    RHITestResult check()
    {
        // Disjoint byte slices stay completely independent.
        const std::array sizedBuffer{GraphAccessResource{
            .type = render::RenderGraphResourceType::Buffer,
            .bufferSize = 1024,
        }};
        const std::array disjointPasses{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .bufferRange = {0, 256}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .bufferRange = {256, 256}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRead, .writes = false, .bufferRange = {0, 256}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRead, .writes = false, .bufferRange = {256, 256}}}},
        };
        auto disjointPlan = buildGraphAccessPlan(sizedBuffer, disjointPasses);
        ACCESS_CHECK(disjointPlan.has_value());
        ACCESS_CHECK(disjointPlan->passes[1].predecessors.empty() && disjointPlan->passes[1].barriers.empty());
        ACCESS_CHECK(disjointPlan->passes[2].predecessors == std::vector<size_t>{0});
        ACCESS_CHECK(disjointPlan->passes[2].barriers.size() == 1 &&
            disjointPlan->passes[2].barriers[0].bufferRange == (BufferRange{0, 256}));
        ACCESS_CHECK(disjointPlan->passes[3].predecessors == std::vector<size_t>{1});
        ACCESS_CHECK(disjointPlan->passes[3].barriers.size() == 1 &&
            disjointPlan->passes[3].barriers[0].bufferRange == (BufferRange{256, 256}));

        // Partially overlapping slices synchronize only the exact overlap and keep
        // untouched prefix bytes on an independent visibility frontier.
        const std::array partialPasses{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .bufferRange = {0, 256}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRead, .writes = false, .bufferRange = {128, 256}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRead, .writes = false, .bufferRange = {0, 128}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRead, .writes = false, .bufferRange = {128, 128}}}},
        };
        auto partialPlan = buildGraphAccessPlan(sizedBuffer, partialPasses);
        ACCESS_CHECK(partialPlan.has_value());
        ACCESS_CHECK(partialPlan->passes[1].predecessors == std::vector<size_t>{0});
        ACCESS_CHECK(partialPlan->passes[1].barriers.size() == 1 &&
            partialPlan->passes[1].barriers[0].bufferRange == (BufferRange{128, 128}));
        ACCESS_CHECK(partialPlan->passes[2].predecessors == std::vector<size_t>{0});
        ACCESS_CHECK(partialPlan->passes[2].barriers.size() == 1 &&
            partialPlan->passes[2].barriers[0].bufferRange == (BufferRange{0, 128}));
        // Pass 3 re-reads [128, 256) on the same stage after Pass 1 made it visible.
        ACCESS_CHECK(partialPlan->passes[3].predecessors == std::vector<size_t>{0});
        ACCESS_CHECK(partialPlan->passes[3].barriers.empty());

        // Invalid slices (out of bounds, empty, or subrange on unsized buffer) are rejected.
        const std::array oobPasses{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .bufferRange = {900, 256}}}},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(sizedBuffer, oobPasses), render::Error::InvalidArgument));
        const std::array emptyPasses{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .bufferRange = {0, 0}}}},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(sizedBuffer, emptyPasses), render::Error::InvalidArgument));
        const std::array unsizedBuffer{GraphAccessResource{.type = render::RenderGraphResourceType::Buffer}};
        const std::array unsizedSubrange{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .bufferRange = {0, 64}}}},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(unsizedBuffer, unsizedSubrange), render::Error::InvalidArgument));
        return RHITestResult::pass();
    }
};

class AccessPlanTextureSubresourcesTest final : public RHITest {
public:
    AccessPlanTextureSubresourcesTest() { name = "render_graph_access_plan_texture_subresources"; }

    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {"graph.plan.contract.texture_subresources"}};
    }

    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }

    RHITestResult check()
    {
        // Multi-mip / multi-layer color texture with disjoint mips, same-pass HZB
        // (read mip 0 + write mip 1), and disjoint layer writes coalesced on read.
        const std::array colorTex{GraphAccessResource{
            .type = render::RenderGraphResourceType::Texture2D,
            .mipCount = 4,
            .layerCount = 3,
            .aspects = TextureAspectBits::Color,
        }};
        const std::array passes{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true,
                .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true,
                .textureRange = {.baseMip = 1, .mipCount = 1, .baseLayer = 0, .layerCount = 1}}}},
            // Same-pass disjoint read mip 0 (ShaderRead) + write mip 1 (General).
            GraphAccessPass{.uses = {
                {.resource = 0, .state = ResourceState::ShaderRead, .scope = kComputeRead, .writes = false,
                    .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1}},
                {.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true,
                    .textureRange = {.baseMip = 1, .mipCount = 1, .baseLayer = 0, .layerCount = 1}},
            }},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true,
                .textureRange = {.baseMip = 2, .mipCount = 1, .baseLayer = 0, .layerCount = 1}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true,
                .textureRange = {.baseMip = 2, .mipCount = 1, .baseLayer = 1, .layerCount = 1}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kFragmentRead, .writes = false,
                .textureRange = {.baseMip = 2, .mipCount = 1, .baseLayer = 0, .layerCount = 2}}}},
        };
        auto plan = buildGraphAccessPlan(colorTex, passes);
        ACCESS_CHECK(plan.has_value());
        ACCESS_CHECK(plan->passes[1].predecessors.empty());
        ACCESS_CHECK(plan->passes[2].predecessors == (std::vector<size_t>{0, 1}));
        ACCESS_CHECK(plan->passes[2].barriers.size() == 2);
        ACCESS_CHECK(plan->passes[4].predecessors.empty());
        ACCESS_CHECK(plan->passes[5].predecessors == (std::vector<size_t>{3, 4}));
        // Adjacent layers 0 and 1 transition identically and coalesce into one barrier.
        ACCESS_CHECK(plan->passes[5].barriers.size() == 1);
        ACCESS_CHECK(plan->passes[5].barriers[0].textureRange == (GraphAccessTextureSubresourceRange{
            .baseMip = 2, .mipCount = 1, .baseLayer = 0, .layerCount = 2, .aspects = TextureAspectBits::Color}));

        // Independent Depth and Stencil aspects on one DepthStencil texture.
        const SyncScope kDepthWrite{PipelineStageBits::DepthStencil, AccessBits::DepthStencilWrite};
        const std::array depthStencilTex{GraphAccessResource{
            .type = render::RenderGraphResourceType::Texture2D,
            .mipCount = 1,
            .layerCount = 1,
            .aspects = TextureAspectBits::DepthStencil,
        }};
        const std::array dsPasses{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::DepthStencilAttachment, .scope = kDepthWrite, .writes = true,
                .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1, .aspects = TextureAspectBits::Depth}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::DepthStencilAttachment, .scope = kDepthWrite, .writes = true,
                .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1, .aspects = TextureAspectBits::Stencil}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kFragmentRead, .writes = false,
                .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1, .aspects = TextureAspectBits::Depth}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kFragmentRead, .writes = false,
                .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1, .aspects = TextureAspectBits::DepthStencil}}}},
        };
        auto dsPlan = buildGraphAccessPlan(depthStencilTex, dsPasses);
        ACCESS_CHECK(dsPlan.has_value());
        ACCESS_CHECK(dsPlan->passes[1].predecessors.empty());
        ACCESS_CHECK(dsPlan->passes[2].predecessors == std::vector<size_t>{0});
        ACCESS_CHECK(dsPlan->passes[2].barriers.size() == 1 &&
            dsPlan->passes[2].barriers[0].textureRange.aspects == TextureAspectBits::Depth);
        // Pass 3 reads DepthStencil in ShaderRead: it must follow Pass 0/1 writes
        // and Pass 2's Depth layout transition (DepthStencilAttachment -> ShaderRead).
        ACCESS_CHECK(dsPlan->passes[3].predecessors == (std::vector<size_t>{0, 1, 2}));
        // Depth is already visible in ShaderRead; only Stencil transitions.
        ACCESS_CHECK(dsPlan->passes[3].barriers.size() == 1 &&
            dsPlan->passes[3].barriers[0].textureRange.aspects == TextureAspectBits::Stencil);

        // Out-of-bounds mips/layers and unsupported aspect rejected.
        const std::array badMip{GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true,
            .textureRange = {.baseMip = 4, .mipCount = 1, .baseLayer = 0, .layerCount = 1}}}}};
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(colorTex, badMip), render::Error::InvalidArgument));
        const std::array badAspect{GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true,
            .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1, .aspects = TextureAspectBits::Stencil}}}}};
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(colorTex, badAspect), render::Error::InvalidArgument));
        return RHITestResult::pass();
    }
};

class AccessPlanAliasedViewsTest final : public RHITest {
public:
    AccessPlanAliasedViewsTest() { name = "render_graph_access_plan_aliased_views"; }

    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {"graph.plan.contract.aliased_views"}};
    }

    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }

    RHITestResult check()
    {
        // Three distinct buffer views pointing to one backing allocation (id = 1001).
        const std::array bufViews{
            GraphAccessResource{.type = render::RenderGraphResourceType::Buffer, .allocationId = 1001, .bufferSize = 1024, .bufferRange = {0, 512}},
            GraphAccessResource{.type = render::RenderGraphResourceType::Buffer, .allocationId = 1001, .bufferSize = 1024, .bufferRange = {256, 512}},
            GraphAccessResource{.type = render::RenderGraphResourceType::Buffer, .allocationId = 1001, .bufferSize = 1024, .bufferRange = {768, 256}},
        };
        const std::array bufPasses{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true}}},
            GraphAccessPass{.uses = {{.resource = 1, .state = ResourceState::General, .scope = kFragmentRead, .writes = false}}},
            GraphAccessPass{.uses = {{.resource = 2, .state = ResourceState::General, .scope = kFragmentRead, .writes = false}}},
        };
        auto bufPlan = buildGraphAccessPlan(bufViews, bufPasses);
        ACCESS_CHECK(bufPlan.has_value());
        ACCESS_CHECK(bufPlan->passes[1].predecessors == std::vector<size_t>{0});
        ACCESS_CHECK(bufPlan->passes[1].barriers.size() == 1 &&
            bufPlan->passes[1].barriers[0].resource == 1 &&
            bufPlan->passes[1].barriers[0].bufferRange == (BufferRange{256, 256}));
        ACCESS_CHECK(bufPlan->passes[2].predecessors.empty() && bufPlan->passes[2].barriers.empty());

        // Two overlapping texture views pointing to one backing allocation (id = 2002).
        const std::array texViews{
            GraphAccessResource{.type = render::RenderGraphResourceType::Texture2D, .allocationId = 2002,
                .mipCount = 4, .layerCount = 1, .aspects = TextureAspectBits::Color,
                .textureRange = {.baseMip = 0, .mipCount = 2, .baseLayer = 0, .layerCount = 1}},
            GraphAccessResource{.type = render::RenderGraphResourceType::Texture2D, .allocationId = 2002,
                .mipCount = 4, .layerCount = 1, .aspects = TextureAspectBits::Color,
                .textureRange = {.baseMip = 1, .mipCount = 2, .baseLayer = 0, .layerCount = 1}},
        };
        const std::array texPasses{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true}}},
            GraphAccessPass{.uses = {{.resource = 1, .state = ResourceState::ShaderRead, .scope = kFragmentRead, .writes = false}}},
        };
        auto texPlan = buildGraphAccessPlan(texViews, texPasses);
        ACCESS_CHECK(texPlan.has_value());
        ACCESS_CHECK(texPlan->passes[1].predecessors == std::vector<size_t>{0});
        ACCESS_CHECK(texPlan->passes[1].barriers.size() == 2);
        bool sawOverlapMip1 = false;
        bool sawUndefinedMip2 = false;
        for (const auto& b : texPlan->passes[1].barriers) {
            if (b.textureRange.baseMip == 1 && b.textureRange.mipCount == 1 &&
                b.before == ResourceState::General && b.after == ResourceState::ShaderRead) {
                sawOverlapMip1 = true;
            }
            if (b.textureRange.baseMip == 2 && b.textureRange.mipCount == 1 &&
                b.before == ResourceState::Undefined && b.after == ResourceState::ShaderRead) {
                sawUndefinedMip2 = true;
            }
        }
        ACCESS_CHECK(sawOverlapMip1 && sawUndefinedMip2);

        // Conflicting initial states on overlapping views rejected; disjoint initial states allowed.
        const std::array conflictingViews{
            GraphAccessResource{.type = render::RenderGraphResourceType::Texture2D, .state = ResourceState::General,
                .allocationId = 3003, .mipCount = 2, .layerCount = 1, .aspects = TextureAspectBits::Color,
                .textureRange = {.baseMip = 0, .mipCount = 2, .baseLayer = 0, .layerCount = 1}},
            GraphAccessResource{.type = render::RenderGraphResourceType::Texture2D, .state = ResourceState::ShaderRead,
                .allocationId = 3003, .mipCount = 2, .layerCount = 1, .aspects = TextureAspectBits::Color,
                .textureRange = {.baseMip = 1, .mipCount = 1, .baseLayer = 0, .layerCount = 1}},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(conflictingViews, {}), render::Error::InvalidArgument));

        const std::array disjointInitViews{
            GraphAccessResource{.type = render::RenderGraphResourceType::Texture2D, .state = ResourceState::ShaderRead,
                .allocationId = 3004, .mipCount = 2, .layerCount = 1, .aspects = TextureAspectBits::Color,
                .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1}},
            GraphAccessResource{.type = render::RenderGraphResourceType::Texture2D, .state = ResourceState::Undefined,
                .allocationId = 3004, .mipCount = 2, .layerCount = 1, .aspects = TextureAspectBits::Color,
                .textureRange = {.baseMip = 1, .mipCount = 1, .baseLayer = 0, .layerCount = 1}},
        };
        ACCESS_CHECK(buildGraphAccessPlan(disjointInitViews, {}).has_value());
        return RHITestResult::pass();
    }
};

class AccessPlanUninitializedReadTest final : public RHITest {
public:
    AccessPlanUninitializedReadTest() { name = "render_graph_access_plan_uninitialized_read"; }

    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {"graph.plan.contract.uninitialized_read"}};
    }

    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }

    RHITestResult check()
    {
        const std::array bufRes{GraphAccessResource{
            .type = render::RenderGraphResourceType::Buffer,
            .bufferSize = 512,
            .requireInitialization = true,
        }};
        // Direct read of uninitialized range -> rejected.
        const std::array directRead{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRead, .writes = false, .bufferRange = {0, 256}}}},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(bufRes, directRead), render::Error::InvalidArgument));

        // Partial write [0, 256) followed by whole read [0, 512) -> uninitialized tail rejected.
        const std::array partialInitRead{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .bufferRange = {0, 256}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRead, .writes = false, .bufferRange = {0, 512}}}},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(bufRes, partialInitRead), render::Error::InvalidArgument));

        // Read-modify-write without overwrites on uninitialized slice -> rejected.
        const SyncScope kComputeRW{PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite};
        const std::array rmwUninit{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRW, .writes = true, .bufferRange = {0, 256}, .overwrites = false}}},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(bufRes, rmwUninit), render::Error::InvalidArgument));

        // Complete initialization across two disjoint writers (plus overwrites=true RMW) -> accepted.
        const std::array fullInitPasses{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRW, .writes = true, .bufferRange = {0, 256}, .overwrites = true}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .bufferRange = {256, 256}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRead, .writes = false, .bufferRange = {0, 512}}}},
        };
        auto fullPlan = buildGraphAccessPlan(bufRes, fullInitPasses);
        ACCESS_CHECK(fullPlan.has_value());
        ACCESS_CHECK(fullPlan->passes[2].predecessors == (std::vector<size_t>{0, 1}));

        // Texture subresource & aspect uninitialized read via options.rejectUninitializedReads.
        const std::array texRes{GraphAccessResource{
            .type = render::RenderGraphResourceType::Texture2D,
            .mipCount = 2,
            .layerCount = 2,
            .aspects = TextureAspectBits::DepthStencil,
        }};
        const SyncScope kDepthWrite{PipelineStageBits::DepthStencil, AccessBits::DepthStencilWrite};
        const GraphAccessPlanOptions strictInit{.rejectUninitializedReads = true};
        const std::array missingStencil{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::DepthStencilAttachment, .scope = kDepthWrite, .writes = true,
                .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1, .aspects = TextureAspectBits::Depth}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kFragmentRead, .writes = false,
                .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1, .aspects = TextureAspectBits::Stencil}}}},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(texRes, missingStencil, GraphAccessPlanMode::Graph, strictInit),
            render::Error::InvalidArgument));

        const std::array validDepthOnly{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::DepthStencilAttachment, .scope = kDepthWrite, .writes = true,
                .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1, .aspects = TextureAspectBits::Depth}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kFragmentRead, .writes = false,
                .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1, .aspects = TextureAspectBits::Depth}}}},
        };
        ACCESS_CHECK(buildGraphAccessPlan(texRes, validDepthOnly, GraphAccessPlanMode::Graph, strictInit).has_value());
        return RHITestResult::pass();
    }
};

class AccessPlanUnorderedMultiWriterTest final : public RHITest {
public:
    AccessPlanUnorderedMultiWriterTest() { name = "render_graph_access_plan_unordered_multi_writer"; }

    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {"graph.plan.contract.unordered_multi_writer"}};
    }

    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }

    RHITestResult check()
    {
        const GraphAccessPlanOptions dagOpts{.validatePassOrdering = true};

        // 1. Overlapping buffer writes in unordered passes -> rejected.
        const std::array bufRes{GraphAccessResource{.type = render::RenderGraphResourceType::Buffer, .bufferSize = 512}};
        const std::array overlappingWriters{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .bufferRange = {0, 256}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .bufferRange = {128, 256}}}},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(bufRes, overlappingWriters, GraphAccessPlanMode::Graph, dagOpts),
            render::Error::InvalidArgument));

        // 2. Same overlapping writers become valid once explicitly ordered (even reverse pass order 1 -> 0).
        const std::array reverseEdge{GraphAccessDependency{.fromPass = 1, .toPass = 0}};
        auto orderedPlan = buildGraphAccessPlan(bufRes, overlappingWriters, GraphAccessPlanMode::Graph,
            {.explicitDependencies = reverseEdge, .validatePassOrdering = true});
        ACCESS_CHECK(orderedPlan.has_value());
        ACCESS_CHECK(orderedPlan->passes[0].predecessors == std::vector<size_t>{1});
        ACCESS_CHECK(orderedPlan->passes[0].barriers.size() == 1 &&
            orderedPlan->passes[0].barriers[0].bufferRange == (BufferRange{128, 128}));

        // 3. Disjoint unordered writers + ordered reader -> accepted!
        const std::array disjointWritersWithReader{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .bufferRange = {0, 256}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .bufferRange = {256, 256}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRead, .writes = false, .bufferRange = {0, 512}}}},
        };
        const std::array fanInEdges{
            GraphAccessDependency{.fromPass = 0, .toPass = 2},
            GraphAccessDependency{.fromPass = 1, .toPass = 2},
        };
        auto fanInPlan = buildGraphAccessPlan(bufRes, disjointWritersWithReader, GraphAccessPlanMode::Graph,
            {.explicitDependencies = fanInEdges, .validatePassOrdering = true});
        ACCESS_CHECK(fanInPlan.has_value());
        ACCESS_CHECK(fanInPlan->passes[0].predecessors.empty() && fanInPlan->passes[1].predecessors.empty());
        ACCESS_CHECK(fanInPlan->passes[2].predecessors == (std::vector<size_t>{0, 1}));

        // 4. Unordered aliased views writing overlapping bytes -> rejected.
        const std::array aliasedViews{
            GraphAccessResource{.type = render::RenderGraphResourceType::Buffer, .allocationId = 77, .bufferSize = 512, .bufferRange = {0, 384}},
            GraphAccessResource{.type = render::RenderGraphResourceType::Buffer, .allocationId = 77, .bufferSize = 512, .bufferRange = {256, 256}},
        };
        const std::array aliasedWriters{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true}}},
            GraphAccessPass{.uses = {{.resource = 1, .state = ResourceState::General, .scope = kComputeWrite, .writes = true}}},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(aliasedViews, aliasedWriters, GraphAccessPlanMode::Graph, dagOpts),
            render::Error::InvalidArgument));

        // 5. Same-pass overlapping writers on aliased views or partial subranges -> rejected.
        const std::array samePassAliasedWriters{
            GraphAccessPass{.uses = {
                {.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true},
                {.resource = 1, .state = ResourceState::General, .scope = kComputeWrite, .writes = true},
            }},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(aliasedViews, samePassAliasedWriters),
            render::Error::InvalidArgument));

        // 6. Unordered overlapping texture writers & conflicting texture read layouts -> rejected.
        const std::array texRes{GraphAccessResource{
            .type = render::RenderGraphResourceType::Texture2D, .state = ResourceState::ShaderRead,
            .mipCount = 2, .layerCount = 2, .aspects = TextureAspectBits::Color}};
        const std::array conflictingTexReads{
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kFragmentRead, .writes = false,
                .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 2}}}},
            GraphAccessPass{.uses = {{.resource = 0, .state = ResourceState::TransferSource, .scope = kTransferRead, .writes = false,
                .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 1, .layerCount = 1}}}},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(texRes, conflictingTexReads, GraphAccessPlanMode::Graph, dagOpts),
            render::Error::InvalidArgument));

        // 7. Unordered cross-family reads on exclusive resource -> rejected.
        const std::array exclRes{GraphAccessResource{
            .type = render::RenderGraphResourceType::Buffer, .state = ResourceState::General,
            .bufferSize = 256, .exclusiveQueueOwnership = true, .initialQueueFamily = 0}};
        const std::array unorderedCrossFamily{
            GraphAccessPass{.queue = 0, .uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRead}}, .queueFamily = 0},
            GraphAccessPass{.queue = 1, .uses = {{.resource = 0, .state = ResourceState::General, .scope = kFragmentRead}}, .queueFamily = 1},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(exclRes, unorderedCrossFamily, GraphAccessPlanMode::Graph, dagOpts),
            render::Error::InvalidArgument));

        // 8. Cycle in explicit dependencies -> rejected.
        const std::array cycleEdges{
            GraphAccessDependency{.fromPass = 0, .toPass = 1},
            GraphAccessDependency{.fromPass = 1, .toPass = 0},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(bufRes, overlappingWriters, GraphAccessPlanMode::Graph,
            {.explicitDependencies = cycleEdges, .validatePassOrdering = true}), render::Error::InvalidArgument));
        return RHITestResult::pass();
    }
};

class AccessPlanExclusiveQueueOwnershipCPUTest final : public RHITest {
public:
    AccessPlanExclusiveQueueOwnershipCPUTest() { name = "render_graph_access_plan_exclusive_queue_ownership"; }

    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {"graph.plan.contract.exclusive_queue_ownership"}};
    }

    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }

    RHITestResult check()
    {
        // 1. Sub-slice exclusive buffer QFOT: Compute(F1) writes [0,512) -> Graphics(F0) reads [256,512),
        //    while [0,256) remains owned by Compute(F1) with no transfer.
        const std::array exclBuf{GraphAccessResource{
            .type = render::RenderGraphResourceType::Buffer,
            .bufferSize = 1024,
            .exclusiveQueueOwnership = true,
        }};
        const std::array bufPasses{
            GraphAccessPass{.queue = 1, .uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .bufferRange = {0, 512}}},
                .queueFamily = 1, .queueType = QueueType::Compute},
            GraphAccessPass{.queue = 0, .uses = {{.resource = 0, .state = ResourceState::General, .scope = kFragmentRead, .writes = false, .bufferRange = {256, 256}}},
                .queueFamily = 0, .queueType = QueueType::Graphics},
            GraphAccessPass{.queue = 1, .uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRead, .writes = false, .bufferRange = {0, 256}}},
                .queueFamily = 1, .queueType = QueueType::Compute},
        };
        auto bufPlan = buildGraphAccessPlan(exclBuf, bufPasses);
        ACCESS_CHECK(bufPlan.has_value());
        ACCESS_CHECK(bufPlan->passes[0].postBarriers.size() == 1);
        const auto& bufRel = bufPlan->passes[0].postBarriers[0];
        ACCESS_CHECK(bufRel.queueOwnership == GraphAccessQueueOwnershipOp::Release &&
            bufRel.sourceQueueFamily == 1 && bufRel.destinationQueueFamily == 0 &&
            bufRel.bufferRange == (BufferRange{256, 256}) &&
            bufRel.beforeScope.stages == PipelineStageBits::ComputeShader &&
            bufRel.afterScope.stages == PipelineStageBits::None && bufRel.afterScope.access == AccessBits::None);
        ACCESS_CHECK(bufPlan->passes[1].predecessors == std::vector<size_t>{0});
        ACCESS_CHECK(bufPlan->passes[1].barriers.size() == 1);
        const auto& bufAcq = bufPlan->passes[1].barriers[0];
        ACCESS_CHECK(bufAcq.queueOwnership == GraphAccessQueueOwnershipOp::Acquire &&
            bufAcq.sourceQueueFamily == 1 && bufAcq.destinationQueueFamily == 0 &&
            bufAcq.bufferRange == (BufferRange{256, 256}) &&
            bufAcq.beforeScope.stages == PipelineStageBits::None && bufAcq.beforeScope.access == AccessBits::None &&
            bufAcq.afterScope.stages == PipelineStageBits::FragmentShader);
        // Pass 2 reads [0, 256) on Compute(F1) -> local RAW only, no QFOT.
        ACCESS_CHECK(bufPlan->passes[2].barriers.size() == 1 &&
            bufPlan->passes[2].barriers[0].queueOwnership == GraphAccessQueueOwnershipOp::None &&
            bufPlan->passes[2].barriers[0].bufferRange == (BufferRange{0, 256}));

        // 2. Exclusive texture Graphics ColorAttachment -> Compute ShaderRead:
        //    ColorAttachment is invalid on Compute, so Graphics performs pre-release
        //    ColorAttachment -> ShaderRead before releasing ShaderRead -> ShaderRead.
        const std::array exclTex{GraphAccessResource{
            .type = render::RenderGraphResourceType::Texture2D,
            .mipCount = 1, .layerCount = 1, .aspects = TextureAspectBits::Color,
            .exclusiveQueueOwnership = true,
        }};
        const SyncScope kColorWrite{PipelineStageBits::ColorAttachment, AccessBits::ColorRead | AccessBits::ColorWrite};
        const std::array colorToCompute{
            GraphAccessPass{.queue = 0, .uses = {{.resource = 0, .state = ResourceState::ColorAttachment, .scope = kColorWrite, .writes = true, .overwrites = true}},
                .queueFamily = 0, .queueType = QueueType::Graphics},
            GraphAccessPass{.queue = 1, .uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kComputeRead, .writes = false}},
                .queueFamily = 1, .queueType = QueueType::Compute},
        };
        auto c2cPlan = buildGraphAccessPlan(exclTex, colorToCompute);
        ACCESS_CHECK(c2cPlan.has_value());
        ACCESS_CHECK(c2cPlan->passes[0].postBarriers.size() == 2);
        ACCESS_CHECK(c2cPlan->passes[0].postBarriers[0].queueOwnership == GraphAccessQueueOwnershipOp::None &&
            c2cPlan->passes[0].postBarriers[0].before == ResourceState::ColorAttachment &&
            c2cPlan->passes[0].postBarriers[0].after == ResourceState::ShaderRead);
        ACCESS_CHECK(c2cPlan->passes[0].postBarriers[1].queueOwnership == GraphAccessQueueOwnershipOp::Release &&
            c2cPlan->passes[0].postBarriers[1].before == ResourceState::ShaderRead &&
            c2cPlan->passes[0].postBarriers[1].after == ResourceState::ShaderRead);
        ACCESS_CHECK(c2cPlan->passes[1].barriers.size() == 1 &&
            c2cPlan->passes[1].barriers[0].queueOwnership == GraphAccessQueueOwnershipOp::Acquire &&
            c2cPlan->passes[1].barriers[0].before == ResourceState::ShaderRead &&
            c2cPlan->passes[1].barriers[0].after == ResourceState::ShaderRead);

        // 3. Exclusive texture Copy TransferDestination -> Graphics ShaderRead:
        //    ShaderRead is invalid on Copy, so Copy releases TransferDestination -> TransferDestination,
        //    Graphics acquires TransferDestination -> TransferDestination, then transitions to ShaderRead.
        const SyncScope kTransferWrite{PipelineStageBits::Transfer, AccessBits::TransferWrite};
        const std::array copyToGraphics{
            GraphAccessPass{.queue = 2, .uses = {{.resource = 0, .state = ResourceState::TransferDestination, .scope = kTransferWrite, .writes = true}},
                .queueFamily = 2, .queueType = QueueType::Copy},
            GraphAccessPass{.queue = 0, .uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kFragmentRead, .writes = false}},
                .queueFamily = 0, .queueType = QueueType::Graphics},
        };
        auto copyPlan = buildGraphAccessPlan(exclTex, copyToGraphics);
        ACCESS_CHECK(copyPlan.has_value());
        ACCESS_CHECK(copyPlan->passes[0].postBarriers.size() == 1 &&
            copyPlan->passes[0].postBarriers[0].queueOwnership == GraphAccessQueueOwnershipOp::Release &&
            copyPlan->passes[0].postBarriers[0].before == ResourceState::TransferDestination &&
            copyPlan->passes[0].postBarriers[0].after == ResourceState::TransferDestination);
        ACCESS_CHECK(copyPlan->passes[1].barriers.size() == 2 &&
            copyPlan->passes[1].barriers[0].queueOwnership == GraphAccessQueueOwnershipOp::Acquire &&
            copyPlan->passes[1].barriers[0].before == ResourceState::TransferDestination &&
            copyPlan->passes[1].barriers[0].after == ResourceState::TransferDestination &&
            copyPlan->passes[1].barriers[1].queueOwnership == GraphAccessQueueOwnershipOp::None &&
            copyPlan->passes[1].barriers[1].before == ResourceState::TransferDestination &&
            copyPlan->passes[1].barriers[1].after == ResourceState::ShaderRead);

        // 4. Same queue family elides QFOT even when logical queue indices differ.
        const std::array sameFamily{
            GraphAccessPass{.queue = 0, .uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true}},
                .queueFamily = 0, .queueType = QueueType::Graphics},
            GraphAccessPass{.queue = 1, .uses = {{.resource = 0, .state = ResourceState::ShaderRead, .scope = kComputeRead, .writes = false}},
                .queueFamily = 0, .queueType = QueueType::Compute},
        };
        auto sameFamilyPlan = buildGraphAccessPlan(exclTex, sameFamily);
        ACCESS_CHECK(sameFamilyPlan.has_value() && sameFamilyPlan->passes[0].postBarriers.empty());
        ACCESS_CHECK(sameFamilyPlan->passes[1].barriers.size() == 1 &&
            sameFamilyPlan->passes[1].barriers[0].queueOwnership == GraphAccessQueueOwnershipOp::None);

        // 5. Cross-family pure overwrite reclaims ownership by discarding from Undefined without QFOT.
        const std::array overwriteReclaim{
            GraphAccessPass{.queue = 0, .uses = {{.resource = 0, .state = ResourceState::ColorAttachment, .scope = kColorWrite, .writes = true, .overwrites = true}},
                .queueFamily = 0, .queueType = QueueType::Graphics},
            GraphAccessPass{.queue = 1, .uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeWrite, .writes = true, .overwrites = true}},
                .queueFamily = 1, .queueType = QueueType::Compute},
        };
        auto reclaimPlan = buildGraphAccessPlan(exclTex, overwriteReclaim);
        ACCESS_CHECK(reclaimPlan.has_value() && reclaimPlan->passes[0].postBarriers.empty());
        ACCESS_CHECK(reclaimPlan->passes[1].predecessors == std::vector<size_t>{0});
        ACCESS_CHECK(reclaimPlan->passes[1].barriers.size() == 1 &&
            reclaimPlan->passes[1].barriers[0].queueOwnership == GraphAccessQueueOwnershipOp::None &&
            reclaimPlan->passes[1].barriers[0].before == ResourceState::Undefined &&
            reclaimPlan->passes[1].barriers[0].after == ResourceState::General);

        // 6. External exclusive resource owned by Family 0 read by Family 1 with no releasing pass -> rejected.
        const std::array unpairedExternal{GraphAccessResource{
            .type = render::RenderGraphResourceType::Buffer, .state = ResourceState::General,
            .bufferSize = 256, .exclusiveQueueOwnership = true, .initialQueueFamily = 0}};
        const std::array unpairedConsumer{
            GraphAccessPass{.queue = 1, .uses = {{.resource = 0, .state = ResourceState::General, .scope = kComputeRead}},
                .queueFamily = 1, .queueType = QueueType::Compute},
        };
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(unpairedExternal, unpairedConsumer), render::Error::InvalidArgument));

        // 7. Acceleration structures use concurrent Graphics|Compute backing and do not
        //    support exclusive QFOT: reject exclusiveQueueOwnership=true, and plan cross-family
        //    Compute -> Graphics publication with dependency ordering and zero QFOT barriers.
        GraphAccessUse asBuildUse = render::detail::declaredGraphAccess(
            0, render::RenderGraphResourceAccess::AccelerationStructureBuildWrite, render::RenderGraphPassKind::Compute);
        asBuildUse.overwrites = true;
        const GraphAccessUse asReadUse = render::detail::declaredGraphAccess(
            0, render::RenderGraphResourceAccess::AccelerationStructureShaderRead, render::RenderGraphPassKind::Raster);
        const std::array asPasses{
            GraphAccessPass{
                .queue = 1,
                .uses = {asBuildUse},
                .queueFamily = 1,
                .queueType = QueueType::Compute,
            },
            GraphAccessPass{
                .queue = 0,
                .uses = {asReadUse},
                .queueFamily = 0,
                .queueType = QueueType::Graphics,
            },
        };
        const std::array invalidExclAs{GraphAccessResource{
            .type = render::RenderGraphResourceType::AccelerationStructure,
            .exclusiveQueueOwnership = true,
        }};
        ACCESS_CHECK(render::hasError(buildGraphAccessPlan(invalidExclAs, asPasses), render::Error::InvalidArgument));

        const std::array sharedAs{GraphAccessResource{
            .type = render::RenderGraphResourceType::AccelerationStructure,
            .exclusiveQueueOwnership = false,
        }};
        auto asPlan = buildGraphAccessPlan(sharedAs, asPasses);
        ACCESS_CHECK(asPlan.has_value());
        ACCESS_CHECK(asPlan->passes.size() == 2);
        ACCESS_CHECK(asPlan->passes[0].postBarriers.empty());
        ACCESS_CHECK(asPlan->passes[1].predecessors == std::vector<size_t>{0});
        for (const auto& passPlan : asPlan->passes) {
            for (const auto& barrier : passPlan.barriers) {
                ACCESS_CHECK(barrier.queueOwnership == GraphAccessQueueOwnershipOp::None);
            }
            for (const auto& barrier : passPlan.postBarriers) {
                ACCESS_CHECK(barrier.queueOwnership == GraphAccessQueueOwnershipOp::None);
            }
        }
        return RHITestResult::pass();
    }
};

class AccessPlanSubresourceAliasPlanTest final : public RHITest {
public:
    AccessPlanSubresourceAliasPlanTest() { name = "render_graph_access_plan_subresource_alias_plan"; }

    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "contract", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = false, .validation = bench::Validation::Off, .queues = {}},
            .coverage = {"graph.plan.contract.subresource_alias_plan"}};
    }

    RHITestResult run(RHITestContext&) override { return check(); }
    RHITestResult runCpu(bench::Evidence&) override { return check(); }

    RHITestResult check()
    {
        using render::detail::GraphResourceAliasCandidate;
        using render::detail::GraphResourceAliasDependency;
        using render::detail::buildGraphResourceAliasPlan;
        using render::detail::kNoGraphResourceAliasSlot;

        // Parallel subresource initialization for A (passes 0,1 -> 2) and B (passes 3,4 -> 5),
        // with 2 -> 3 and 2 -> 4 ordering A strictly before B.
        const std::array candidates{
            GraphResourceAliasCandidate{
                .resource = 0, .name = "TexA", .uses = {0, 1, 2},
                .sizeBytes = 65536, .alignment = 4096, .memoryTypeBits = 1, .eligible = true,
                .resourceType = render::RenderGraphResourceType::Texture2D,
                .mipCount = 1, .layerCount = 2, .aspects = TextureAspectBits::Color,
                .subresourceUses = {
                    {.pass = 0, .writes = true, .reads = false, .initializes = true,
                        .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1}},
                    {.pass = 1, .writes = true, .reads = false, .initializes = true,
                        .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 1, .layerCount = 1}},
                    {.pass = 2, .writes = false, .reads = true, .initializes = false,
                        .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 2}},
                },
            },
            GraphResourceAliasCandidate{
                .resource = 1, .name = "TexB", .uses = {3, 4, 5},
                .sizeBytes = 65536, .alignment = 4096, .memoryTypeBits = 1, .eligible = true,
                .resourceType = render::RenderGraphResourceType::Texture2D,
                .mipCount = 1, .layerCount = 2, .aspects = TextureAspectBits::Color,
                .subresourceUses = {
                    {.pass = 3, .writes = true, .reads = false, .initializes = true,
                        .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1}},
                    {.pass = 4, .writes = true, .reads = false, .initializes = true,
                        .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 1, .layerCount = 1}},
                    {.pass = 5, .writes = false, .reads = true, .initializes = false,
                        .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 2}},
                },
            },
            // Incomplete subresource initialization (layer 1 never initialized before read) -> excluded!
            GraphResourceAliasCandidate{
                .resource = 2, .name = "TexIncomplete", .uses = {0, 2},
                .sizeBytes = 65536, .alignment = 4096, .memoryTypeBits = 1, .eligible = true,
                .resourceType = render::RenderGraphResourceType::Texture2D,
                .mipCount = 1, .layerCount = 2, .aspects = TextureAspectBits::Color,
                .subresourceUses = {
                    {.pass = 0, .writes = true, .reads = false, .initializes = true,
                        .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 1}},
                    {.pass = 2, .writes = false, .reads = true, .initializes = false,
                        .textureRange = {.baseMip = 0, .mipCount = 1, .baseLayer = 0, .layerCount = 2}},
                },
            },
        };
        const std::array deps{
            GraphResourceAliasDependency{0, 2}, GraphResourceAliasDependency{1, 2},
            GraphResourceAliasDependency{2, 3}, GraphResourceAliasDependency{2, 4},
            GraphResourceAliasDependency{3, 5}, GraphResourceAliasDependency{4, 5},
        };
        auto plan = buildGraphResourceAliasPlan(6, candidates, deps);
        ACCESS_CHECK(plan.has_value());
        ACCESS_CHECK(plan->slots.size() == 1);
        ACCESS_CHECK(plan->resourceSlots[0] == 0 && plan->resourceSlots[1] == 0);
        ACCESS_CHECK(plan->resourceSlots[2] == kNoGraphResourceAliasSlot);
        ACCESS_CHECK(plan->handoffs.size() == 1);
        ACCESS_CHECK(plan->handoffs[0].beforeResource == 0 && plan->handoffs[0].afterResource == 1);
        ACCESS_CHECK(plan->handoffs[0].predecessors == std::vector<size_t>{2});
        ACCESS_CHECK(plan->handoffs[0].activationPasses == (std::vector<size_t>{3, 4}));

        // Unordered overlapping subresource writers on one candidate -> rejected.
        const std::array racyCandidate{
            GraphResourceAliasCandidate{
                .resource = 0, .name = "RacyBuf", .uses = {0, 1},
                .sizeBytes = 4096, .alignment = 256, .memoryTypeBits = 1, .eligible = true,
                .resourceType = render::RenderGraphResourceType::Buffer,
                .logicalBufferSize = 512,
                .subresourceUses = {
                    {.pass = 0, .writes = true, .reads = false, .initializes = true, .bufferRange = {0, 384}},
                    {.pass = 1, .writes = true, .reads = false, .initializes = true, .bufferRange = {256, 256}},
                },
            },
        };
        ACCESS_CHECK(render::hasError(buildGraphResourceAliasPlan(2, racyCandidate, {}), render::Error::InvalidArgument));
        return RHITestResult::pass();
    }
};

class AccessPlanExclusiveComputeWriteTexturePass final : public render::ComputePass {
public:
    render::QueueType queueType() const override { return render::QueueType::Compute; }
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureOutput("image", "Exclusive compute-written texture")
            .storageWrite()
            .transient(render::RenderGraphInitialization::FullOverwrite)
            .exclusiveQueue(true)
            .format = render::Format::RGBA8Unorm;
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        if (!context.device || !context.device->capabilities().bindlessDescriptorHeap) {
            return render::makeError(render::Error::Unsupported);
        }
        if (pipeline_) { return {}; }
        if (auto r = render::ResourceRegistry::forDevice(*context.device)
                .transform([&](auto value) { registry_ = std::move(value); }); !r) {
            return r;
        }
        auto result = compileProbeShaderModule(*context.device, "accessPlanWriteTextureMain", shader_, log);
        if (!result) { return result; }
        return render::ShaderRegistry::instance().getComputePipeline(*context.device, render::ComputePipelineDesc{
            .computeShader = {shader_.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(AccessPlanVisibilityPush),
        }).transform([&](auto value) { pipeline_ = std::move(value); });
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::TextureHandle image = context.outputTexture("image");
        if (!image.valid() || !image.view() || !registry_ || !pipeline_) {
            return render::makeError(render::Error::InvalidArgument);
        }
        render::ResourceLease imageLease;
        if (auto r = registry_->storageImage(*image.view())
                .transform([&](auto value) { imageLease = std::move(value); }); !r) {
            return r;
        }
        if (auto r = registry_->bind(context.commandBuffer(), std::array{imageLease}); !r) { return r; }
        const AccessPlanVisibilityPush push{
            .inputResource = 0,
            .outputResource = imageLease.shaderIndex(),
            .width = context.width(),
            .height = context.height(),
        };
        if (auto r = context.commandBuffer().pushBindlessData(&push, sizeof(push)); !r) { return r; }
        if (auto r = context.commandBuffer().bindExecution(pipeline_->execution()); !r) { return r; }
        return context.commandBuffer().dispatch((context.width() + 7u) / 8u, (context.height() + 7u) / 8u, 1u);
    }

private:
    std::shared_ptr<render::ResourceRegistry> registry_;
    std::unique_ptr<render::ShaderModule> shader_;
    std::unique_ptr<render::ComputePipeline> pipeline_;
};

class AccessPlanExclusiveGraphicsColorPass final : public render::RasterPass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureInput("source", "Compute-produced exclusive texture")
            .sampledRead()
            .format = render::Format::RGBA8Unorm;
        reflection.addTextureOutput("color", "Exclusive graphics color attachment")
            .colorWrite()
            .transient(render::RenderGraphInitialization::Clear)
            .exclusiveQueue(true)
            .format = render::Format::RGBA8Unorm;
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        if (!context.device || !context.device->capabilities().bindlessDescriptorHeap) {
            return render::makeError(render::Error::Unsupported);
        }
        if (pipeline_) { return {}; }
        if (auto r = render::ResourceRegistry::forDevice(*context.device)
                .transform([&](auto value) { registry_ = std::move(value); }); !r) {
            return r;
        }
        if (auto r = compileProbeShaderModule(*context.device, "accessPlanFullscreenVertexMain", vertexShader_, log); !r) { return r; }
        if (auto r = compileProbeShaderModule(*context.device, "accessPlanFragmentReadTextureMain", fragmentShader_, log); !r) { return r; }
        return render::ShaderRegistry::instance().getGraphicsPipeline(*context.device, render::GraphicsPipelineDesc{
            .vertexShader = {vertexShader_.get()},
            .fragmentShader = {fragmentShader_.get()},
            .colorFormats = {render::Format::RGBA8Unorm},
            .colorAttachmentCount = 1,
            .topology = render::PrimitiveTopology::TriangleList,
            .usesBindlessHeap = true,
        }).transform([&](auto value) { pipeline_ = std::move(value); });
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::TextureHandle source = context.inputTexture("source");
        const render::TextureHandle color = context.outputTexture("color");
        if (!source.valid() || !source.view() || !color.valid() || !registry_ || !pipeline_) {
            return render::makeError(render::Error::InvalidArgument);
        }
        render::ResourceLease sourceLease;
        if (auto r = registry_->sampledImage(*source.view(), render::TextureLayout::ShaderRead)
                .transform([&](auto value) { sourceLease = std::move(value); }); !r) {
            return r;
        }
        const render::Rect area{.x = 0, .y = 0, .width = context.width(), .height = context.height()};
        render::RenderingAttachmentDesc attachment{
            .view = color.view(),
            .layout = render::TextureLayout::ColorAttachment,
            .loadOp = render::LoadOp::Clear,
            .storeOp = render::StoreOp::Store,
            .clearColor = render::ColorValue{0.0f, 0.0f, 0.0f, 1.0f},
        };
        if (auto r = context.commandBuffer().beginRendering({.renderArea = area, .colorAttachments = {&attachment, 1}}); !r) { return r; }
        if (auto r = context.commandBuffer().setViewport({.width = float(context.width()), .height = float(context.height()), .maxDepth = 1.0f}); !r) { return r; }
        context.commandBuffer().setScissor(area);
        if (auto r = registry_->bind(context.commandBuffer(), std::array{sourceLease}); !r) { return r; }
        const AccessPlanVisibilityPush push{
            .inputResource = sourceLease.shaderIndex(),
            .outputResource = 0,
            .width = context.width(),
            .height = context.height(),
        };
        if (auto r = context.commandBuffer().bindExecution(pipeline_->execution(), &push, sizeof(push)); !r) { return r; }
        if (auto r = context.commandBuffer().draw(3); !r) { return r; }
        context.commandBuffer().endRendering();
        return {};
    }

private:
    std::shared_ptr<render::ResourceRegistry> registry_;
    std::unique_ptr<render::ShaderModule> vertexShader_;
    std::unique_ptr<render::ShaderModule> fragmentShader_;
    std::unique_ptr<render::GraphicsPipeline> pipeline_;
};

class AccessPlanExclusiveComputeReadTexturePass final : public render::ComputePass {
public:
    render::QueueType queueType() const override { return render::QueueType::Compute; }
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addTextureInput("source", "Graphics-produced exclusive texture")
            .sampledRead()
            .format = render::Format::RGBA8Unorm;
        reflection.addBufferOutput("pixel", "Exclusive compute-written pixel word")
            .buffer(16)
            .storageWrite()
            .transient(render::RenderGraphInitialization::FullOverwrite)
            .exclusiveQueue(true);
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string& log) override
    {
        if (!context.device || !context.device->capabilities().bindlessDescriptorHeap) {
            return render::makeError(render::Error::Unsupported);
        }
        if (pipeline_) { return {}; }
        if (auto r = render::ResourceRegistry::forDevice(*context.device)
                .transform([&](auto value) { registry_ = std::move(value); }); !r) {
            return r;
        }
        auto result = compileProbeShaderModule(*context.device, "accessPlanComputeReadTextureMain", shader_, log);
        if (!result) { return result; }
        return render::ShaderRegistry::instance().getComputePipeline(*context.device, render::ComputePipelineDesc{
            .computeShader = {shader_.get(), "main"},
            .usesBindlessHeap = true,
            .bindlessUserPushDataSize = sizeof(AccessPlanVisibilityPush),
        }).transform([&](auto value) { pipeline_ = std::move(value); });
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::TextureHandle source = context.inputTexture("source");
        const render::BufferHandle pixel = context.outputBuffer("pixel");
        if (!source.valid() || !source.view() || !pixel.valid() || !pixel.buffer() || !registry_ || !pipeline_) {
            return render::makeError(render::Error::InvalidArgument);
        }
        render::ResourceLease sourceLease;
        render::ResourceLease pixelLease;
        if (auto r = registry_->sampledImage(*source.view(), render::TextureLayout::ShaderRead)
                .transform([&](auto value) { sourceLease = std::move(value); }); !r) {
            return r;
        }
        if (auto r = registry_->storageBuffer(*pixel.buffer())
                .transform([&](auto value) { pixelLease = std::move(value); }); !r) {
            return r;
        }
        if (auto r = registry_->bind(context.commandBuffer(), std::array{sourceLease, pixelLease}); !r) { return r; }
        const AccessPlanVisibilityPush push{
            .inputResource = sourceLease.shaderIndex(),
            .outputResource = pixelLease.shaderIndex(),
            .width = context.width(),
            .height = context.height(),
        };
        if (auto r = context.commandBuffer().pushBindlessData(&push, sizeof(push)); !r) { return r; }
        if (auto r = context.commandBuffer().bindExecution(pipeline_->execution()); !r) { return r; }
        return context.commandBuffer().dispatch(1u, 1u, 1u);
    }

private:
    std::shared_ptr<render::ResourceRegistry> registry_;
    std::unique_ptr<render::ShaderModule> shader_;
    std::unique_ptr<render::ComputePipeline> pipeline_;
};

class AccessPlanExclusiveCopyUploadBufferPass final : public render::UnsafePass {
public:
    render::QueueType queueType() const override { return render::QueueType::Copy; }
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBufferOutput("data", "Copy-uploaded exclusive buffer")
            .buffer(16)
            .transferWrite()
            .transient(render::RenderGraphInitialization::FullOverwrite)
            .exclusiveQueue(true);
        return reflection;
    }

    render::Result<> compile(const render::RenderGraphCompileContext& context, std::string&) override
    {
        if (!context.device) { return render::makeError(render::Error::InvalidArgument); }
        if (staging_) { return {}; }
        auto result = context.device->createBuffer({
            .size = 16,
            .usage = render::BufferUsageBits::TransferSource,
            .memoryLocation = render::MemoryLocation::HostUpload,
            .queueAccess = render::QueueAccessBits::Graphics | render::QueueAccessBits::Compute | render::QueueAccessBits::Copy,
        }).transform([&](auto value) { staging_ = std::move(value); });
        if (!result) { return result; }
        constexpr std::array<uint32_t, 4> kWords{0x11223344u, 0xAABBCCDDu, 0xDEADBEEFu, 0xCAFEBABEu};
        void* mapped = staging_->map();
        if (!mapped) { return render::makeError(render::Error::Failure); }
        std::memcpy(mapped, kWords.data(), sizeof(kWords));
        staging_->unmap();
        staging_->flush();
        return {};
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::BufferHandle dst = context.outputBuffer("data");
        if (!dst.valid() || !dst.buffer() || !staging_) { return render::makeError(render::Error::InvalidArgument); }
        auto srcSlice = staging_->slice({0, 16});
        auto dstSlice = dst.buffer()->slice({0, 16});
        if (!srcSlice) { return render::makeError(srcSlice.error()); }
        if (!dstSlice) { return render::makeError(dstSlice.error()); }
        return context.commandBuffer().copyBuffer(*srcSlice, *dstSlice);
    }

private:
    std::unique_ptr<render::Buffer> staging_;
};

class AccessPlanExclusiveCopyReadbackBufferPass final : public render::UnsafePass {
public:
    render::QueueType queueType() const override { return render::QueueType::Copy; }
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    bool supportsPipelinedSubmission() const override { return true; }

    render::RenderPassReflection reflect(const render::RenderGraphCompileContext&) const override
    {
        render::RenderPassReflection reflection;
        reflection.addBufferInput("source", "Compute-produced exclusive buffer").buffer(16).transferRead();
        reflection.addBufferOutput("data", "Host readback copy").buffer(16).transferWrite().hostReadback();
        return reflection;
    }

    render::Result<> execute(render::RenderGraphExecutionContext& context) override
    {
        const render::BufferHandle src = context.inputBuffer("source");
        const render::BufferHandle dst = context.outputBuffer("data");
        if (!src.valid() || !src.buffer() || !dst.valid() || !dst.buffer()) {
            return render::makeError(render::Error::InvalidArgument);
        }
        auto srcSlice = src.buffer()->slice({0, 16});
        auto dstSlice = dst.buffer()->slice({0, 16});
        if (!srcSlice) { return render::makeError(srcSlice.error()); }
        if (!dstSlice) { return render::makeError(dstSlice.error()); }
        return context.commandBuffer().copyBuffer(*srcSlice, *dstSlice);
    }
};

class AccessPlanExclusiveQueueOwnershipGPUTest final : public RHITest {
public:
    AccessPlanExclusiveQueueOwnershipGPUTest()
    {
        type = RHITestType::Rendering;
        name = "render_graph_access_plan_exclusive_queue_ownership_gpu";
    }

    std::optional<bench::Metadata> metadata() const override
    {
        return bench::Metadata{.suite = "sync", .profile = "sync", .layer = bench::Layer::RenderGraph,
            .requirements = {.requiresDevice = true, .validation = bench::Validation::Synchronization, .queues = {}},
            .coverage = {"graph.plan.gpu.exclusive_queue_ownership_transfer"}};
    }

    RHITestResult run(RHITestContext& context) override
    {
        static const bool reg1 = render::registerRenderGraphPassType("AccessPlanExclusiveComputeWriteTexturePass",
            "Compute exclusive texture write", [] { return std::make_unique<AccessPlanExclusiveComputeWriteTexturePass>(); });
        static const bool reg2 = render::registerRenderGraphPassType("AccessPlanExclusiveGraphicsColorPass",
            "Graphics exclusive color read/write", [] { return std::make_unique<AccessPlanExclusiveGraphicsColorPass>(); });
        static const bool reg3 = render::registerRenderGraphPassType("AccessPlanExclusiveComputeReadTexturePass",
            "Compute read exclusive graphics color", [] { return std::make_unique<AccessPlanExclusiveComputeReadTexturePass>(); });
        static const bool reg4 = render::registerRenderGraphPassType("AccessPlanExclusiveCopyUploadBufferPass",
            "Copy upload exclusive buffer", [] { return std::make_unique<AccessPlanExclusiveCopyUploadBufferPass>(); });
        static const bool reg5 = render::registerRenderGraphPassType("AccessPlanExclusiveCopyReadbackBufferPass",
            "Copy readback exclusive buffer", [] { return std::make_unique<AccessPlanExclusiveCopyReadbackBufferPass>(); });
        static const bool reg6 = render::registerRenderGraphPassType("AccessPlanFragmentReadBufferPass",
            "Fragment buffer read", [] { return std::make_unique<AccessPlanFragmentReadBufferPass>(); });
        (void)reg1; (void)reg2; (void)reg3; (void)reg4; (void)reg5; (void)reg6;

        constexpr uint32_t kDim = 16;
        constexpr uint64_t kImageBytes = uint64_t(kDim) * kDim * 4ull;
        constexpr uint32_t kExpectedTexturePixel = 0xFFC08040u;
        constexpr uint32_t kExpectedBufferPixel = 0xBEEFDD44u;

        for (bool preferUnified : {false, true}) {
            struct ValidationTracker {
                std::atomic_uint localCount{0};
                std::atomic_uint* harness = nullptr;
            } validation{.harness = context.validationMessageCount};

            render::DeviceDesc desc{
                .applicationName = "AccessPlan Exclusive QFOT GPU",
                .enableValidation = context.enableValidation,
                .enableSynchronizationValidation = context.enableValidation,
                .enableBindlessDescriptorHeap = true,
                .validationSink = {
                    .callback = [](void* data, const render::ValidationMessage& message) noexcept {
                        auto* tracker = static_cast<ValidationTracker*>(data);
                        if (!tracker || !message.messageIdName) { return; }
                        if (std::strstr(message.messageIdName, "VUID-") != nullptr ||
                            std::strstr(message.messageIdName, "SYNC-") != nullptr) {
                            ++tracker->localCount;
                            if (tracker->harness) { ++*tracker->harness; }
                        }
                    },
                    .context = &validation,
                },
                .enableAsyncCompute = true,
            };
            render::vulkan::deviceExtensions(desc).preferUnifiedImageLayouts = preferUnified;
            std::unique_ptr<render::Device> device;
            auto created = render::createDevice(desc).transform([&](auto value) { device = std::move(value); });
            if (!created) {
                if (render::hasError(created, render::Error::Unsupported)) {
                    return RHITestResult::skip("bindless/sync device unsupported");
                }
                return RHITestResult::fail("createDevice failed");
            }
            auto* graphics = device->getQueue(QueueType::Graphics);
            auto* compute = device->getQueue(QueueType::Compute);
            auto* copy = device->getQueue(QueueType::Copy);
            ACCESS_CHECK(graphics != nullptr);

            const bool distinctCompute = compute != nullptr && !graphics->sameQueueFamily(*compute);
            const bool distinctCopy = copy != nullptr && !graphics->sameQueueFamily(*copy);
            if (!distinctCompute && !distinctCopy) {
                return RHITestResult::skip("exclusive queue-family ownership test requires distinct queue families (--rhi-async-compute)");
            }
            if (!compute) { compute = graphics; }
            if (!copy) { copy = graphics; }

            std::unique_ptr<render::Buffer> imageReadback;
            ACCESS_REQUIRE(device->createBuffer(render::BufferDesc{
                .size = kImageBytes,
                .usage = render::BufferUsageBits::TransferDestination,
                .memoryLocation = render::MemoryLocation::HostReadback,
            }).transform([&](auto value) { imageReadback = std::move(value); }));

            std::unique_ptr<render::CommandPool> pool;
            ACCESS_REQUIRE(device->createCommandPool(*graphics).transform([&](auto value) { pool = std::move(value); }));
            std::unique_ptr<render::CommandBuffer> cmd;
            ACCESS_REQUIRE(pool->createCommandBuffer().transform([&](auto value) { cmd = std::move(value); }));
            render::QueueSubmissionTracker tracker;
            ACCESS_REQUIRE(tracker.initialize(*device, *graphics));

            const auto readbackPixels = [&](render::RenderGraphExecutor& executor, std::string_view outputName,
                std::vector<uint32_t>& outPixels) -> render::Result<> {
                auto* res = executor.outputResource(outputName);
                if (!res || !res->texture) { return render::makeError(render::Error::InvalidArgument); }
                render::RenderFrameContext frame(0);
                if (auto r = frame.begin(0); !r) { return r; }
                if (auto r = pool->reset(); !r) { return r; }
                if (auto r = cmd->begin(frame.submissionContext()); !r) { return r; }
                if (auto r = executor.transitionOutput(*cmd, outputName, ResourceState::TransferSource); !r) { return r; }
                auto slice = imageReadback->slice({0, kImageBytes});
                if (!slice) { return render::makeError(slice.error()); }
                if (auto r = cmd->copyTextureToBuffer({
                    .texture = res->texture, .buffer = *slice,
                    .width = kDim, .height = kDim, .depth = 1, .mipLevel = 0, .baseLayer = 0}); !r) { return r; }
                if (auto r = cmd->end(); !r) { return r; }
                render::CommandBuffer* raw = cmd.get();
                if (auto r = tracker.submit({.commandBuffers = {&raw, 1}}, frame); !r) { return r; }
                if (auto r = frame.wait(5'000'000'000ull); !r) { return r; }
                imageReadback->invalidate();
                const void* mapped = imageReadback->map();
                if (!mapped) { return render::makeError(render::Error::Failure); }
                outPixels.resize(size_t(kDim) * kDim);
                std::memcpy(outPixels.data(), mapped, kImageBytes);
                imageReadback->unmap();
                return {};
            };

            const auto buildGraph = [] {
                render::RenderGraph graph;
                graph.setName("ExclusiveQFOTChain");
                graph.addNode("AccessPlanExclusiveComputeWriteTexturePass", "WriteTex");
                graph.addNode("AccessPlanExclusiveGraphicsColorPass", "RenderTex");
                graph.addNode("AccessPlanExclusiveComputeReadTexturePass", "ReadColorToBuf");
                graph.addNode("AccessPlanExclusiveCopyReadbackBufferPass", "CopyReadback");
                graph.addNode("AccessPlanExclusiveCopyUploadBufferPass", "UploadBuf");
                graph.addNode("AccessPlanFragmentReadBufferPass", "ReadBufFrag");
                graph.addEdge("WriteTex.image", "RenderTex.source");
                graph.addEdge("RenderTex.color", "ReadColorToBuf.source");
                graph.addEdge("ReadColorToBuf.pixel", "CopyReadback.source");
                graph.addEdge("UploadBuf.data", "ReadBufFrag.source");
                graph.markOutput("CopyReadback.data");
                graph.markOutput("ReadBufFrag.color");
                return graph;
            };

            struct RunOutputs {
                std::vector<uint32_t> bufFragPixels;
                uint32_t computePixelWord = 0;
            };
            const auto runGraph = [&](render::Queue* qGfx, render::Queue* qComp, render::Queue* qCopy,
                render::FrameSubmissionMode mode, bool expectTransfers, RunOutputs& out) -> RHITestResult {
                render::RenderGraph graph = buildGraph();
                render::RenderGraphExecutor executor;
                executor.setExecutionCaptureEnabled(true);
                std::string log;
                render::RenderGraphCompileOptions options{
                    .extraOutputs = {"ReadBufFrag.color"},
                    .enablePreviewOutputAccess = true,
                };
                ACCESS_REQUIRE(executor.compile(*device, graph, kDim, kDim, options, log));

                // Run 4 consecutive frames to verify multi-frame ownership reclamation too.
                for (uint32_t frame = 0; frame < 4; ++frame) {
                    ACCESS_REQUIRE(executor.execute({
                        .graphicsQueue = qGfx,
                        .computeQueue = qComp,
                        .copyQueue = qCopy,
                        .submissionMode = mode,
                    }));
                    ACCESS_REQUIRE(executor.waitForSubmittedWork(5'000'000'000ull));
                }

                auto snapshot = executor.executionSnapshot();
                ACCESS_CHECK(snapshot != nullptr && snapshot->success);
                if (expectTransfers) {
                    size_t releaseCount = 0;
                    size_t acquireCount = 0;
                    for (const auto& pass : snapshot->passes) {
                        for (const auto& barrier : pass.barriers) {
                            const bool hasBefore = barrier.beforeScope.stages != PipelineStageBits::None;
                            const bool hasAfter = barrier.afterScope.stages != PipelineStageBits::None;
                            if (hasBefore && !hasAfter) { ++releaseCount; }
                            if (!hasBefore && hasAfter && barrier.before != ResourceState::Undefined) { ++acquireCount; }
                        }
                    }
                    ACCESS_CHECK(releaseCount >= 2 && acquireCount >= 2);
                }

                auto* copyOut = executor.outputResource("CopyReadback.data");
                ACCESS_CHECK(copyOut && copyOut->buffer);
                copyOut->buffer->invalidate();
                const void* mapped = copyOut->buffer->map();
                ACCESS_CHECK(mapped != nullptr);
                std::memcpy(&out.computePixelWord, mapped, sizeof(out.computePixelWord));
                copyOut->buffer->unmap();
                ACCESS_CHECK(out.computePixelWord == kExpectedTexturePixel);

                ACCESS_REQUIRE(readbackPixels(executor, "ReadBufFrag.color", out.bufFragPixels));
                for (uint32_t pixel : out.bufFragPixels) {
                    ACCESS_CHECK(pixel == kExpectedBufferPixel);
                }
                return RHITestResult::pass();
            };

            RunOutputs reference;
            if (auto r = runGraph(graphics, graphics, graphics, render::FrameSubmissionMode::Joined, false, reference);
                !r.passed) {
                return r;
            }
            for (auto mode : {render::FrameSubmissionMode::Joined, render::FrameSubmissionMode::Pipelined}) {
                RunOutputs multiQueue;
                if (auto r = runGraph(graphics, compute, copy, mode, true, multiQueue); !r.passed) {
                    return r;
                }
                ACCESS_CHECK(multiQueue.computePixelWord == reference.computePixelWord);
                ACCESS_CHECK(multiQueue.bufFragPixels == reference.bufFragPixels);
            }

            // Direct BufferSlice exclusive QFOT test across two distinct queue families
            // using makeGraphAccessBufferResource + declaredGraphBufferSliceAccess.
            if (distinctCompute || distinctCopy) {
                render::Queue* otherQueue = distinctCopy ? copy : compute;
                std::unique_ptr<render::Buffer> uploadBuf;
                std::unique_ptr<render::Buffer> exclusiveBuf;
                std::unique_ptr<render::Buffer> readbackBuf;
                ACCESS_REQUIRE(device->createBuffer({
                    .size = 512,
                    .usage = render::BufferUsageBits::TransferSource,
                    .memoryLocation = render::MemoryLocation::HostUpload,
                    .queueAccess = render::QueueAccessBits::Graphics | render::QueueAccessBits::Compute | render::QueueAccessBits::Copy,
                }).transform([&](auto v) { uploadBuf = std::move(v); }));
                ACCESS_REQUIRE(device->createBuffer({
                    .size = 512,
                    .usage = render::BufferUsageBits::TransferSource | render::BufferUsageBits::TransferDestination | render::BufferUsageBits::Storage,
                    .memoryLocation = render::MemoryLocation::Device,
                    .queueAccess = otherQueue == copy ? render::QueueAccessBits::Copy : render::QueueAccessBits::Compute,
                }).transform([&](auto v) { exclusiveBuf = std::move(v); }));
                ACCESS_REQUIRE(device->createBuffer({
                    .size = 512,
                    .usage = render::BufferUsageBits::TransferDestination,
                    .memoryLocation = render::MemoryLocation::HostReadback,
                    .queueAccess = render::QueueAccessBits::Graphics | render::QueueAccessBits::Compute | render::QueueAccessBits::Copy,
                }).transform([&](auto v) { readbackBuf = std::move(v); }));

                std::array<uint32_t, 128> pattern{};
                for (uint32_t i = 0; i < 128; ++i) { pattern[i] = 0x5A000000u | i; }
                void* mapped = uploadBuf->map();
                ACCESS_CHECK(mapped != nullptr);
                std::memcpy(mapped, pattern.data(), sizeof(pattern));
                uploadBuf->unmap();
                uploadBuf->flush();

                auto wholeSlice = exclusiveBuf->slice();
                auto sliceLo = exclusiveBuf->slice({0, 256});
                auto sliceHi = exclusiveBuf->slice({256, 256});
                auto upLo = uploadBuf->slice({0, 256});
                auto upHi = uploadBuf->slice({256, 256});
                auto rbLo = readbackBuf->slice({0, 256});
                auto rbHi = readbackBuf->slice({256, 256});
                ACCESS_CHECK(wholeSlice && sliceLo && sliceHi && upLo && upHi && rbLo && rbHi);

                auto resDesc = render::detail::makeGraphAccessBufferResource(
                    *wholeSlice, ResourceState::Undefined, {}, true, UINT32_MAX, true);
                ACCESS_CHECK(resDesc.has_value());
                auto writeLoUse = render::detail::declaredGraphBufferSliceAccess(
                    0, *wholeSlice, *sliceLo, render::RenderGraphResourceAccess::BufferTransferWrite,
                    render::RenderGraphPassKind::Unsafe, true);
                auto writeHiUse = render::detail::declaredGraphBufferSliceAccess(
                    0, *wholeSlice, *sliceHi, render::RenderGraphResourceAccess::BufferTransferWrite,
                    render::RenderGraphPassKind::Unsafe, true);
                auto readLoUse = render::detail::declaredGraphBufferSliceAccess(
                    0, *wholeSlice, *sliceLo, render::RenderGraphResourceAccess::BufferTransferRead,
                    render::RenderGraphPassKind::Unsafe);
                auto readHiUse = render::detail::declaredGraphBufferSliceAccess(
                    0, *wholeSlice, *sliceHi, render::RenderGraphResourceAccess::BufferTransferRead,
                    render::RenderGraphPassKind::Unsafe);
                ACCESS_CHECK(writeLoUse && writeHiUse && readLoUse && readHiUse);

                const std::array resArr{*resDesc};
                const std::array slicePasses{
                    GraphAccessPass{.queue = 0, .uses = {*writeLoUse, *writeHiUse},
                        .queueFamily = otherQueue->queueFamilyIdentity(), .queueType = otherQueue->type()},
                    GraphAccessPass{.queue = 1, .uses = {*readLoUse, *readHiUse},
                        .queueFamily = graphics->queueFamilyIdentity(), .queueType = graphics->type()},
                };
                auto slicePlan = buildGraphAccessPlan(resArr, slicePasses);
                ACCESS_CHECK(slicePlan.has_value());
                ACCESS_CHECK(!slicePlan->passes[0].postBarriers.empty());
                ACCESS_CHECK(!slicePlan->passes[1].barriers.empty());

                std::unique_ptr<render::CommandPool> otherPool;
                ACCESS_REQUIRE(device->createCommandPool(*otherQueue).transform([&](auto v) { otherPool = std::move(v); }));
                std::unique_ptr<render::CommandBuffer> otherCmd;
                ACCESS_REQUIRE(otherPool->createCommandBuffer().transform([&](auto v) { otherCmd = std::move(v); }));
                render::QueueSubmissionTracker otherTracker;
                ACCESS_REQUIRE(otherTracker.initialize(*device, *otherQueue));

                const std::array bindings{render::detail::GraphAccessBinding{.buffer = *wholeSlice}};
                const std::array<render::Queue*, 2> queues{otherQueue, graphics};

                render::RenderFrameContext frame0(0);
                ACCESS_REQUIRE(frame0.begin(0));
                ACCESS_REQUIRE(otherCmd->begin(frame0.submissionContext()));
                ACCESS_REQUIRE(render::detail::recordGraphAccessBarriers(*otherCmd, slicePlan->passes[0], bindings, queues));
                ACCESS_REQUIRE(otherCmd->copyBuffer(*upLo, *sliceLo));
                ACCESS_REQUIRE(otherCmd->copyBuffer(*upHi, *sliceHi));
                ACCESS_REQUIRE(render::detail::recordGraphAccessPostBarriers(*otherCmd, slicePlan->passes[0], bindings, queues));
                ACCESS_REQUIRE(otherCmd->end());
                render::CommandBuffer* rawOther = otherCmd.get();
                ACCESS_REQUIRE(otherTracker.submit({.commandBuffers = {&rawOther, 1}}, frame0));

                std::vector<render::SemaphoreSubmitDesc> waitSemaphores;
                ACCESS_REQUIRE(frame0.completion().appendWaits(waitSemaphores));
                render::RenderFrameContext frame1(1);
                ACCESS_REQUIRE(frame1.begin(1));
                ACCESS_REQUIRE(pool->reset());
                ACCESS_REQUIRE(cmd->begin(frame1.submissionContext()));
                ACCESS_REQUIRE(render::detail::recordGraphAccessBarriers(*cmd, slicePlan->passes[1], bindings, queues));
                ACCESS_REQUIRE(cmd->copyBuffer(*sliceLo, *rbLo));
                ACCESS_REQUIRE(cmd->copyBuffer(*sliceHi, *rbHi));
                ACCESS_REQUIRE(render::detail::recordGraphAccessPostBarriers(*cmd, slicePlan->passes[1], bindings, queues));
                ACCESS_REQUIRE(cmd->end());
                render::CommandBuffer* rawGfx = cmd.get();
                ACCESS_REQUIRE(tracker.submit({.waitSemaphores = waitSemaphores, .commandBuffers = {&rawGfx, 1}}, frame1));
                ACCESS_REQUIRE(frame0.wait(5'000'000'000ull));
                ACCESS_REQUIRE(frame1.wait(5'000'000'000ull));

                readbackBuf->invalidate();
                const void* rbMapped = readbackBuf->map();
                ACCESS_CHECK(rbMapped != nullptr);
                std::array<uint32_t, 128> actual{};
                std::memcpy(actual.data(), rbMapped, sizeof(actual));
                readbackBuf->unmap();
                ACCESS_CHECK(actual == pattern);
            }

            ACCESS_REQUIRE(device->waitIdle());
            ACCESS_CHECK(validation.localCount.load() == 0);
        }
        return RHITestResult::pass("Cross-queue exclusive texture/buffer and BufferSlice QFOT chains match unified reference with 0 VUIDs");
    }
};

METALLIC_REGISTER_RHI_TEST(AccessPlanBufferSlicesTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanTextureSubresourcesTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanAliasedViewsTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanUninitializedReadTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanUnorderedMultiWriterTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanExclusiveQueueOwnershipCPUTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanSubresourceAliasPlanTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanExclusiveQueueOwnershipGPUTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanGPUReadVisibilityFrontierTest);
METALLIC_REGISTER_RHI_TEST(AccessPlanProductionGraphAuditTest);
METALLIC_REGISTER_RHI_TEST(ResourceLifecycleContractTest);
METALLIC_REGISTER_RHI_TEST(CrossFrameTrackerAndVersionPoolTest);

#undef ACCESS_REQUIRE
#undef ACCESS_CHECK

} // namespace
} // namespace metallic::tests
