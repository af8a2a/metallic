#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPasses.h"
#include "Runtime/Render/RenderPass/BuiltinPass/BuiltinPassCommon.h"

namespace metallic::render::builtin_pass {
namespace {

class CopyColorPass final : public UnsafePass {
public:
    bool supportsFrameOverlap() const override { return true; }
    bool supportsAsyncQueue() const override { return true; }
    CPURecordingPolicy cpuRecordingPolicy() const override { return CPURecordingPolicy::ParallelJoined; }
    bool supportsPipelinedSubmission() const override { return true; }
    bool supportsCrossFrameResourceScheduling() const override { return true; }
    QueueType queueType() const override { return QueueType::Copy; }

    RenderPassReflection reflect(const RenderGraphCompileContext&) const override
    {
        RenderPassReflection reflection;
        reflection.addTextureInput("source", "Source color texture")
            .transferRead();
        reflection.addTextureOutput("color", "Copied color texture")
            .transferWrite()
            .transient(RenderGraphInitialization::FullOverwrite)
            .format = Format::RGBA8Unorm;
        return reflection;
    }

    void prepareResourceMetadata(RenderGraphExecutionContext& context) const override
    {
        const auto* source = context.input("source");
        auto* color = context.output("color");
        if (source && color) {
            color->colorEncoding = source->colorEncoding;
            color->hdrPreExposure = source->hdrPreExposure;
        }
    }

    Result<> execute(RenderGraphExecutionContext& context) override
    {
        TextureHandle source = context.inputTexture("source");
        TextureHandle color = context.outputTexture("color");
        if (!source.valid() || !color.valid()) {
            return makeError(Error::InvalidArgument);
        }

        if (auto commandResult = context.commandBuffer().copyTexture(TextureCopyDesc{
            .source = source.texture(),
            .destination = color.texture(),
            .width = context.width(),
            .height = context.height(),
            .depth = 1,
            .sourceMipLevel = 0,
            .sourceBaseLayer = 0,
            .destinationMipLevel = 0,
            .destinationBaseLayer = 0,
        }); !commandResult) { return commandResult; }
        return {};
    }
};

} // namespace

std::unique_ptr<RenderGraphPass> createCopyColorPass()
{
    return std::make_unique<CopyColorPass>();
}

} // namespace metallic::render::builtin_pass
