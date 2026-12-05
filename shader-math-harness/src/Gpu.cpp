#include "Precision.hpp"
#include "Assets.hpp"

#include <slang-com-ptr.h>
#include <slang-gfx.h>
#include <cstring>
#include <format>
#include <limits>

namespace precision
{
using Slang::ComPtr;

static std::string diagnostics(slang::IBlob* blob)
{
    return blob ? std::string(static_cast<const char*>(blob->getBufferPointer()), blob->getBufferSize()) : "";
}

// Keep the failing API call and its result at the CLI boundary.
#define CHECK_GFX(call) \
    if (const SlangResult code = (call); SLANG_FAILED(code)) \
        return std::unexpected(std::format("{} failed (0x{:08x}) {}", #call, uint32_t(code), diagnostics(log)))

Result<Measurement> measure(const TestCase& test)
{
    ComPtr<slang::IBlob> log;
    auto parent = pathText(test.shaderPath.parent_path());
    const char* searchPath = parent.c_str();
    gfx::IDevice::Desc desc{};
    desc.deviceType = gfx::DeviceType::Vulkan;
    desc.slang.floatingPointMode = SLANG_FLOATING_POINT_MODE_PRECISE;
    if (!parent.empty())
    {
        desc.slang.searchPaths = &searchPath;
        desc.slang.searchPathCount = 1;
    }
    ComPtr<gfx::IDevice> device;
    CHECK_GFX(gfx::gfxCreateDevice(&desc, device.writeRef()));
    ComPtr<slang::ISession> session;
    CHECK_GFX(device->getSlangSession(session.writeRef()));
    auto source = test.shader + "\n" + measureShader;
    auto module = session->loadModuleFromSourceString("precision_case", pathText(test.shaderPath).c_str(),
                                                       source.c_str(), log.writeRef());
    if (!module)
        return std::unexpected("Compiling the Slang functions failed. " + diagnostics(log));
    ComPtr<slang::IEntryPoint> entry;
    CHECK_GFX(module->findEntryPointByName("measurePrecision", entry.writeRef()));
    slang::IComponentType* components[] = {module, entry};
    ComPtr<slang::IComponentType> composite;
    CHECK_GFX(session->createCompositeComponentType(components, 2, composite.writeRef(), log.writeRef()));
    ComPtr<slang::IComponentType> linked;
    CHECK_GFX(composite->link(linked.writeRef(), log.writeRef()));
    gfx::IShaderProgram::Desc programDesc{};
    programDesc.slangGlobalScope = linked;
    ComPtr<gfx::IShaderProgram> program;
    CHECK_GFX(device->createProgram(programDesc, program.writeRef(), log.writeRef()));
    ComPtr<gfx::IPipelineState> pipeline;
    CHECK_GFX(device->createComputePipelineState({program}, pipeline.writeRef()));

    const auto& info = device->getDeviceInfo();
    const auto groups = 1 + (test.samples.size() - 1) / 64;
    if (groups > info.limits.maxComputeDispatchThreadGroups[0])
        return std::unexpected(std::format("Dataset exceeds this device's single-dispatch limit ({} groups).",
                                           info.limits.maxComputeDispatchThreadGroups[0]));
    Measurement result{info.adapterName, session->getGlobalSession()->getBuildTagString(), {}};
    static_assert(sizeof(GpuRow) == 12);
    result.rows.reserve(test.samples.size());
    constexpr float unset = std::numeric_limits<float>::quiet_NaN();
    for (const auto& sample : test.samples)
        result.rows.push_back({sample.input, unset, unset});

    gfx::IBufferResource::Desc bufferDesc{};
    bufferDesc.type = gfx::IResource::Type::Buffer;
    bufferDesc.elementSize = sizeof(GpuRow);
    bufferDesc.sizeInBytes = result.rows.size() * sizeof(GpuRow);
    bufferDesc.defaultState = gfx::ResourceState::UnorderedAccess;
    bufferDesc.allowedStates = {gfx::ResourceState::UnorderedAccess, gfx::ResourceState::CopySource,
                                gfx::ResourceState::CopyDestination};
    ComPtr<gfx::IBufferResource> buffer;
    CHECK_GFX(device->createBufferResource(bufferDesc, result.rows.data(), buffer.writeRef()));
    gfx::IResourceView::Desc viewDesc{};
    viewDesc.type = gfx::IResourceView::Type::UnorderedAccess;
    viewDesc.bufferRange.size = bufferDesc.sizeInBytes;
    ComPtr<gfx::IResourceView> view;
    CHECK_GFX(device->createBufferView(buffer, nullptr, viewDesc, view.writeRef()));

    ComPtr<gfx::ICommandQueue> queue;
    CHECK_GFX(device->createCommandQueue({}, queue.writeRef()));
    ComPtr<gfx::ITransientResourceHeap> heap;
    gfx::ITransientResourceHeap::Desc heapDesc{};
    heapDesc.flags = gfx::ITransientResourceHeap::Flags::AllowResizing;
    CHECK_GFX(device->createTransientResourceHeap(heapDesc, heap.writeRef()));
    CHECK_GFX(heap->synchronizeAndReset());
    ComPtr<gfx::ICommandBuffer> commands;
    CHECK_GFX(heap->createCommandBuffer(commands.writeRef()));
    auto encoder = commands->encodeComputeCommands();
    gfx::IShaderObject* root = nullptr; // owned by the encoder
    CHECK_GFX(encoder->bindPipeline(pipeline, &root));
    ComPtr<gfx::IShaderObject> parameters;
    CHECK_GFX(root->getEntryPoint(0, parameters.writeRef()));
    CHECK_GFX(parameters->setResource({}, view));
    CHECK_GFX(encoder->dispatchCompute(static_cast<int>(groups), 1, 1));
    encoder->bufferBarrier(buffer, gfx::ResourceState::UnorderedAccess, gfx::ResourceState::CopySource);
    encoder->endEncoding();
    commands->close();
    queue->executeCommandBuffer(commands);
    queue->waitOnHost();
    CHECK_GFX(heap->finish());
    ComPtr<slang::IBlob> data;
    CHECK_GFX(device->readBufferResource(buffer, 0, bufferDesc.sizeInBytes, data.writeRef()));
    if (data->getBufferSize() != bufferDesc.sizeInBytes)
        return std::unexpected("Incomplete GPU readback.");
    std::memcpy(result.rows.data(), data->getBufferPointer(), bufferDesc.sizeInBytes);
    return result;
}
}
