#pragma once

#include "Fixtures.h"
#include "../../PositionEncodingFixture.h"
#include "Runtime/Render/Core/SlangCompiler.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace metallic::tests::positions {

struct ProbeRecord
{
    Position                original;
    scene::PositionGrid     grid;
    scene::PackedPosition64 packed;
};
static_assert(sizeof(ProbeRecord) == 36 && offsetof(ProbeRecord, grid) == 12 && offsetof(ProbeRecord, packed) == 28);

// The same probe reads both independent fixed-grid records and complete
// admitted clusters. Bound the device allocation independently of the input.
class PositionProbe
{
    struct Push
    {
        uint32_t source, destination, count, adaptive;
    };
    static_assert(sizeof(Push) == 16);
    static constexpr uint32_t kGroupSize = 64;
    static constexpr uint32_t kGuard     = 0x7fc00001u;

    RHITestContext&                          context_;
    std::unique_ptr<render::ShaderModule>    shader_;
    std::unique_ptr<render::ComputePipeline> pipeline_;
    std::unique_ptr<render::Buffer>          input_, output_;
    std::unique_ptr<render::BindlessHeap>    heap_;
    Push                                     push_{};
    bool exactPages_;
    std::ofstream                            captures_;

    template <class T>
    static T checked(render::Result<T> result, const char* operation)
    {
        if(!result) {
            throw std::runtime_error(std::string(operation) + ": " + resultToString(result));
        }
        if constexpr(!std::is_void_v<T>) {
            return std::move(*result);
        }
    }

    uint32_t bind(render::Buffer& buffer)
    {
        const auto handle = checked(heap_->allocate(render::BindlessHandleKind::Buffer), "allocate buffer descriptor");
        checked(heap_->writeStorageBuffer(handle, checked(buffer.slice(), "slice position buffer")), "write descriptor");
        return handle.shaderIndex;
    }

  public:
    static constexpr uint32_t kBatch   = 65536;
    uint64_t                  verified = 0, batches = 0;
    uint64_t                  hash = 14695981039346656037ull;

    explicit PositionProbe(RHITestContext& context, bool exactPages = false)
        : context_(context), exactPages_(exactPages)
    {
        using namespace render;
        auto& device = context.device;
        const auto directory = exactPages_ ? context.outputDirectory / "ExactPages" : context.outputDirectory;
        std::filesystem::create_directories(directory);
        std::string log;
        auto        compiled = compileSlangShaderToSpirv({.moduleName     = "PositionEncodingProbe",
                                                          .entryPointName = "decodePositions",
                                                          .searchPath     = PROJECT_SOURCE_DIR "/tests/rhi/shaders"},
                                                         log);
        if(!compiled) {
            throw std::runtime_error(std::string(resultToString(compiled)) + ": " + log);
        }
        std::ofstream spirv(directory / "PositionEncoding.spv", std::ios::binary);
        spirv.write(reinterpret_cast<const char*>(compiled->spirv.data()), compiled->spirv.size() * sizeof(uint32_t));
        spirv.close();
        if(!spirv) {
            throw std::runtime_error("Cannot write position decoder SPIR-V");
        }
        captures_.open(directory / "PositionEncoding.xyz32f", std::ios::binary);
        if(!captures_) {
            throw std::runtime_error("Cannot create position decoder captures");
        }

        shader_ = checked(device.createShaderModule({.spirv = compiled->spirv}), "create position shader");
        pipeline_ =
            checked(device.createComputePipeline(
                        {.computeShader = {shader_.get()}, .usesBindlessHeap = true, .bindlessUserPushDataSize = sizeof(Push)}),
                    "create position pipeline");
        input_            = checked(device.createBuffer({.size            = kBatch * sizeof(ProbeRecord),
                                                         .structureStride = 4,
                                                         .usage           = BufferUsageBits::Storage,
                                                         .memoryLocation  = MemoryLocation::HostUpload}),
                                    "create probe input");
        output_           = checked(device.createBuffer({.size            = (kBatch + kGroupSize) * sizeof(Position),
                                                         .structureStride = 4,
                                                         .usage           = BufferUsageBits::Storage,
                                                         .memoryLocation  = MemoryLocation::HostReadback}),
                                    "create probe readback");
        heap_             = checked(device.createBindlessHeap({.maxBuffers = 2}), "create probe heap");
        push_.source      = bind(*input_);
        push_.destination = bind(*output_);
    }

    void dispatch(std::span<const std::byte> payload, std::span<const Position> expected, uint32_t clusters = 0)
    {
        using namespace render;
        const size_t dataWords    = expected.size() * 3;
        const size_t checkedWords = dataWords + 3 * kGroupSize;
        if(payload.size() > input_->desc().size || expected.empty() || expected.size() > kBatch) {
            throw std::runtime_error("Invalid position probe batch");
        }
        void* upload = input_->map();
        if(!upload) {
            throw std::runtime_error("Cannot map position probe input");
        }
        std::memcpy(upload, payload.data(), payload.size());
        input_->flush();
        input_->unmap();
        auto* data = static_cast<uint32_t*>(output_->map());
        if(!data) {
            throw std::runtime_error("Cannot initialize position probe readback");
        }
        std::fill_n(data, checkedWords, kGuard);
        output_->flush();
        output_->unmap();
        push_.count    = clusters ? clusters : static_cast<uint32_t>(expected.size());
        push_.adaptive = exactPages_ ? 2u : (clusters ? 1u : 0u);

        bench::GPUCommands gpu(context_.graphicsQueue);
        checked(gpu.initialize(context_.device), "begin position decoder");
        auto& commands = *gpu.commands;
        checked(commands.bindBindlessHeap(*heap_), "bind position heap");
        checked(commands.bindExecution(pipeline_->execution()), "bind position decoder");
        checked(commands.pushBindlessData(&push_, sizeof(push_)), "push position constants");
        checked(commands.dispatch(clusters ? clusters : (push_.count + kGroupSize - 1) / kGroupSize, 1, 1), "dispatch position decoder");
        const BufferBarrierDesc ready{.buffer = output_.get(),
                                      .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
                                      .after  = {PipelineStageBits::Host, AccessBits::HostRead}};
        checked(commands.synchronize({.buffers = {&ready, 1}}), "position readback barrier");
        checked(gpu.submitAndWait(), "position decoder submission");

        data = static_cast<uint32_t*>(output_->map());
        if(!data) {
            throw std::runtime_error("Cannot read position decoder results");
        }
        output_->invalidate();
        const auto*  bytes     = reinterpret_cast<const uint8_t*>(data);
        const auto*  reference = reinterpret_cast<const uint8_t*>(expected.data());
        const size_t firstByte = std::mismatch(reference, reference + expected.size_bytes(), bytes).first - reference;
        const bool overrun = std::any_of(data + dataWords, data + checkedWords, [](uint32_t v) { return v != kGuard; });
        for(size_t i = 0; i < expected.size_bytes(); ++i) {
            hash = (hash ^ bytes[i]) * 1099511628211ull;
        }
        captures_.write(reinterpret_cast<const char*>(data), expected.size_bytes());
        output_->unmap();
        if(firstByte != expected.size_bytes()) {
            throw std::runtime_error("Position decoder mismatch at vertex " + std::to_string(verified + firstByte / sizeof(Position))
                                     + ", axis " + std::to_string(firstByte / 4 % 3));
        }
        if(overrun) {
            throw std::runtime_error("Position decoder wrote past the dispatch tail");
        }
        if(!captures_) {
            throw std::runtime_error("Cannot write position decoder captures");
        }
        ++batches;
        verified += expected.size();
    }

    void finish()
    {
        captures_.close();
        if(!captures_) {
            throw std::runtime_error("Cannot close position decoder captures");
        }
    }
};

}  // namespace metallic::tests::positions
