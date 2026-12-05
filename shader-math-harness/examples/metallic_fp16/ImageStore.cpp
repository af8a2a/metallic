// Physical store/readback control for formats that are implicit in shader source.
#include "Precision.hpp"
#include <slang-com-ptr.h>
#include <slang-gfx.h>
#include <format>
#include <fstream>
#include <iostream>

using Slang::ComPtr;
using precision::Result;
namespace fs = std::filesystem;

struct FormatCase
{
    const char* name;
    int channels;
    int bytes;
    gfx::Format format;
    const char* expression = "x";
    const char* suffix = "";
};

#define GPU_CHECK(call) \
    if (const SlangResult result = (call); SLANG_FAILED(result)) \
        return std::unexpected(std::format("{} failed (0x{:08x})", #call, uint32_t(result)))

Result<void> probe(gfx::IDevice* device, const fs::path& out, FormatCase f)
{
    constexpr int side = 128;
    const std::string type = f.channels == 1 ? "float" : std::format("float{}", f.channels);
    auto source = std::format(R"(
[shader("compute")][numthreads(8,8,1)]
void store(uint3 id : SV_DispatchThreadID, uniform [format("{}")] RWTexture2D<{}> dst)
{{
    float x = (int(id.x + 128u * id.y) - 8192) / 8192.0f;
    dst[id.xy] = {}({});
}}
)", f.name, type, type, f.expression);
    const auto stem = std::string(f.name) + f.suffix;
    std::ofstream shaderFile(out / (stem + ".slang"));
    shaderFile << source;
    shaderFile.close();
    if (!shaderFile) return std::unexpected("Could not write the probe shader");
    gfx::IShaderProgram::CreateDesc2 desc{};
    desc.sourceType = gfx::ShaderModuleSourceType::SlangSource;
    desc.sourceData = source.data();
    desc.sourceDataSize = source.size();
    ComPtr<gfx::IShaderProgram> program;
    ComPtr<slang::IBlob> log;
    auto status = device->createProgram2(desc, program.writeRef(), log.writeRef());
    if (SLANG_FAILED(status))
        return std::unexpected(std::format("Compiling {} failed (0x{:08x}): {}", f.name, uint32_t(status),
            log ? static_cast<const char*>(log->getBufferPointer()) : ""));
    ComPtr<gfx::IPipelineState> pipeline;
    GPU_CHECK(device->createComputePipelineState({program}, pipeline.writeRef()));
    gfx::ITextureResource::Desc image{};
    image.type = gfx::IResource::Type::Texture2D;
    image.size = {side, side, 1};
    image.numMipLevels = 1;
    image.format = f.format;
    image.defaultState = gfx::ResourceState::UnorderedAccess;
    image.allowedStates = {gfx::ResourceState::UnorderedAccess, gfx::ResourceState::CopySource};
    ComPtr<gfx::ITextureResource> texture;
    GPU_CHECK(device->createTextureResource(image, nullptr, texture.writeRef()));
    gfx::IResourceView::Desc viewDesc{};
    viewDesc.type = gfx::IResourceView::Type::UnorderedAccess;
    viewDesc.format = f.format;
    viewDesc.subresourceRange.mipLevelCount = viewDesc.subresourceRange.layerCount = 1;
    ComPtr<gfx::IResourceView> view;
    GPU_CHECK(device->createTextureView(texture, viewDesc, view.writeRef()));
    ComPtr<gfx::ICommandQueue> queue;
    GPU_CHECK(device->createCommandQueue({}, queue.writeRef()));
    ComPtr<gfx::ITransientResourceHeap> heap;
    gfx::ITransientResourceHeap::Desc heapDesc{};
    heapDesc.flags = gfx::ITransientResourceHeap::Flags::AllowResizing;
    GPU_CHECK(device->createTransientResourceHeap(heapDesc, heap.writeRef()));
    GPU_CHECK(heap->synchronizeAndReset());
    ComPtr<gfx::ICommandBuffer> cmd;
    GPU_CHECK(heap->createCommandBuffer(cmd.writeRef()));
    auto encoder = cmd->encodeComputeCommands();
    gfx::IShaderObject* root = nullptr;
    GPU_CHECK(encoder->bindPipeline(pipeline, &root));
    ComPtr<gfx::IShaderObject> args;
    GPU_CHECK(root->getEntryPoint(0, args.writeRef()));
    GPU_CHECK(args->setResource({}, view));
    GPU_CHECK(encoder->dispatchCompute(side/8, side/8, 1));
    encoder->textureBarrier(texture, gfx::ResourceState::UnorderedAccess, gfx::ResourceState::CopySource);
    encoder->endEncoding();
    cmd->close();
    queue->executeCommandBuffer(cmd);
    queue->waitOnHost();
    GPU_CHECK(heap->finish());
    ComPtr<slang::IBlob> blob;
    gfx::Size pitch, pixel;
    GPU_CHECK(device->readTextureResource(texture, gfx::ResourceState::CopySource, blob.writeRef(), &pitch, &pixel));
    if (pixel != f.channels * f.bytes || pitch < side * pixel || blob->getBufferSize() < (side-1)*pitch + side*pixel)
        return std::unexpected(std::format("Unexpected {} readback layout", f.name));
    std::ofstream file(out / (stem + ".bin"), std::ios::binary);
    const auto* data = static_cast<const char*>(blob->getBufferPointer());
    for (int y=0; y<side; ++y)
        file.write(data + y*pitch, side*pixel);
    file.close();
    if (!file) return std::unexpected(std::format("Could not save {} readback", f.name));
    return {};
}

Result<void> run(const fs::path& out)
{
    gfx::IDevice::Desc desc{};
    desc.deviceType = gfx::DeviceType::Vulkan;
    desc.slang.floatingPointMode = SLANG_FLOATING_POINT_MODE_PRECISE;
    ComPtr<gfx::IDevice> device;
    GPU_CHECK(gfx::gfxCreateDevice(&desc, device.writeRef()));
    std::cout << device->getDeviceInfo().adapterName << '\n';
    const FormatCase formats[] = {
        {"r32f",1,4,gfx::Format::R32_FLOAT}, {"r16f",1,2,gfx::Format::R16_FLOAT},
        {"rg32f",2,4,gfx::Format::R32G32_FLOAT}, {"rg16f",2,2,gfx::Format::R16G16_FLOAT},
        {"rgba32f",4,4,gfx::Format::R32G32B32A32_FLOAT}, {"rgba16f",4,2,gfx::Format::R16G16B16A16_FLOAT},
        {"r32f",1,4,gfx::Format::R32_FLOAT,"f16tof32(f32tof16(x))","-half"},
        {"r32f",1,4,gfx::Format::R32_FLOAT,"unpackHalf2x16ToFloat(packHalf2x16(float2(x,0))).x","-pack"}};
    for (auto f : formats)
        if (auto result = probe(device, out, f); !result) return result;
    return {};
}

#ifdef _WIN32
int wmain(int argc, wchar_t** argv)
#else
int main(int argc, char** argv)
#endif
{
    if (argc != 2) { std::cerr << "Expected an existing output directory\n"; return 1; }
    auto result = run(argv[1]);
    if (!result) { std::cerr << result.error() << '\n'; return 1; }
    return 0;
}
