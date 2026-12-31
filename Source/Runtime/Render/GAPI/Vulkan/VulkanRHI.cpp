#define VMA_IMPLEMENTATION
#include "VulkanRHIInternal.h"
#include "VulkanDiagnosticCheckpoints.h"
#include "Runtime/Render/Core/SlangCompiler.h"
#include "Runtime/Render/Core/NativeShaderWarmup.h"

namespace metallic::render {

using namespace detail;
using vulkan::VulkanSyncScope;
using vulkan::resultFromVk;
using vulkan::imageLayout;
using vulkan::toVkPipelineStages;
using vulkan::scopeInfo;

namespace detail {

ResourceMemoryInfo allocationMemoryInfo(const VmaAllocationInfo& allocation,
    const VkPhysicalDeviceMemoryProperties& properties, uint64_t allocationId)
{
    uint64_t blockId = 0;
    static_assert(sizeof(allocation.deviceMemory) <= sizeof(blockId));
    std::memcpy(&blockId, &allocation.deviceMemory, sizeof(allocation.deviceMemory));
    return {.allocationId = allocationId, .backingAllocationId = allocationId,
        .backingSizeBytes = allocation.size, .memoryBlockId = blockId,
        .offsetBytes = allocation.offset, .sizeBytes = allocation.size,
        .memoryTypeIndex = allocation.memoryType,
        .heapIndex = properties.memoryTypes[allocation.memoryType].heapIndex, .known = true};
}

bool spirvHasDescriptorBindings(const uint32_t* words, uint64_t byteSize)
{
    if (words == nullptr || byteSize < 5 * sizeof(uint32_t)) { return false; }
    const uint64_t size = byteSize / sizeof(uint32_t);
    for (uint64_t offset = 5; offset < size;) {
        const uint32_t count = words[offset] >> 16;
        if (count == 0 || count > size - offset) { return false; }
        if ((words[offset] & 0xffffu) == 71 && count >= 4 &&
            (words[offset + 2] == 33 || words[offset + 2] == 34)) { return true; }
        offset += count;
    }
    return false;
}

VkFormat toVkFormat(Format format)
{
    switch (format) {
    case Format::R8Unorm:
        return VK_FORMAT_R8_UNORM;
    case Format::R8Snorm:
        return VK_FORMAT_R8_SNORM;
    case Format::R8Uint:
        return VK_FORMAT_R8_UINT;
    case Format::R8Sint:
        return VK_FORMAT_R8_SINT;
    case Format::RG8Unorm:
        return VK_FORMAT_R8G8_UNORM;
    case Format::RG8Snorm:
        return VK_FORMAT_R8G8_SNORM;
    case Format::RG8Uint:
        return VK_FORMAT_R8G8_UINT;
    case Format::RG8Sint:
        return VK_FORMAT_R8G8_SINT;
    // LibNTC stores latent features as packed 4-bit BGRA channels.
    case Format::BGRA4Unorm:
        return VK_FORMAT_A4R4G4B4_UNORM_PACK16;
    case Format::BGRA8Unorm:
        return VK_FORMAT_B8G8R8A8_UNORM;
    case Format::BGRA8sRGB:
        return VK_FORMAT_B8G8R8A8_SRGB;
    case Format::RGBA8Unorm:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case Format::BC4Unorm: return VK_FORMAT_BC4_UNORM_BLOCK;
    case Format::BC5Unorm: return VK_FORMAT_BC5_UNORM_BLOCK;
    case Format::BC7Unorm: return VK_FORMAT_BC7_UNORM_BLOCK;
    case Format::BC7sRGB: return VK_FORMAT_BC7_SRGB_BLOCK;
    case Format::BC1Unorm: return VK_FORMAT_BC1_RGB_UNORM_BLOCK;
    case Format::BC1sRGB: return VK_FORMAT_BC1_RGB_SRGB_BLOCK;
    case Format::BC3Unorm: return VK_FORMAT_BC3_UNORM_BLOCK;
    case Format::RGBA8Snorm:
        return VK_FORMAT_R8G8B8A8_SNORM;
    case Format::RGBA8sRGB:
        return VK_FORMAT_R8G8B8A8_SRGB;
    case Format::RGBA8Uint:
        return VK_FORMAT_R8G8B8A8_UINT;
    case Format::RGBA8Sint:
        return VK_FORMAT_R8G8B8A8_SINT;
    case Format::R16Unorm:
        return VK_FORMAT_R16_UNORM;
    case Format::R16Snorm:
        return VK_FORMAT_R16_SNORM;
    case Format::R16Uint:
        return VK_FORMAT_R16_UINT;
    case Format::R16Sint:
        return VK_FORMAT_R16_SINT;
    case Format::R16Sfloat:
        return VK_FORMAT_R16_SFLOAT;
    case Format::RG16Unorm:
        return VK_FORMAT_R16G16_UNORM;
    case Format::RG16Snorm:
        return VK_FORMAT_R16G16_SNORM;
    case Format::RG16Uint:
        return VK_FORMAT_R16G16_UINT;
    case Format::RG16Sint:
        return VK_FORMAT_R16G16_SINT;
    case Format::RG16Sfloat:
        return VK_FORMAT_R16G16_SFLOAT;
    case Format::RGBA16Unorm:
        return VK_FORMAT_R16G16B16A16_UNORM;
    case Format::RGBA16Snorm:
        return VK_FORMAT_R16G16B16A16_SNORM;
    case Format::RGBA16Uint:
        return VK_FORMAT_R16G16B16A16_UINT;
    case Format::RGBA16Sint:
        return VK_FORMAT_R16G16B16A16_SINT;
    case Format::RGBA16Sfloat:
        return VK_FORMAT_R16G16B16A16_SFLOAT;
    case Format::R32Uint:
        return VK_FORMAT_R32_UINT;
    case Format::R32Sint:
        return VK_FORMAT_R32_SINT;
    case Format::R32Sfloat:
        return VK_FORMAT_R32_SFLOAT;
    case Format::RG32Uint:
        return VK_FORMAT_R32G32_UINT;
    case Format::RG32Sint:
        return VK_FORMAT_R32G32_SINT;
    case Format::RG32Sfloat:
        return VK_FORMAT_R32G32_SFLOAT;
    case Format::RGB32Uint:
        return VK_FORMAT_R32G32B32_UINT;
    case Format::RGB32Sint:
        return VK_FORMAT_R32G32B32_SINT;
    case Format::RGB32Sfloat:
        return VK_FORMAT_R32G32B32_SFLOAT;
    case Format::RGBA32Uint:
        return VK_FORMAT_R32G32B32A32_UINT;
    case Format::RGBA32Sint:
        return VK_FORMAT_R32G32B32A32_SINT;
    case Format::RGBA32Sfloat:
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    case Format::A2B10G10R10UnormPack32:
        return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case Format::A2R10G10B10UintPack32:
        return VK_FORMAT_A2R10G10B10_UINT_PACK32;
    case Format::B10G11R11UfloatPack32:
        return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case Format::E5B9G9R9UfloatPack32:
        return VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    case Format::D32Sfloat:
        return VK_FORMAT_D32_SFLOAT;
    case Format::Unknown:
        return VK_FORMAT_UNDEFINED;
    }

    return VK_FORMAT_UNDEFINED;
}

Format fromVkFormat(VkFormat format)
{
    switch (format) {
    case VK_FORMAT_R8_UNORM:
        return Format::R8Unorm;
    case VK_FORMAT_R8_SNORM:
        return Format::R8Snorm;
    case VK_FORMAT_R8_UINT:
        return Format::R8Uint;
    case VK_FORMAT_R8_SINT:
        return Format::R8Sint;
    case VK_FORMAT_R8G8_UNORM:
        return Format::RG8Unorm;
    case VK_FORMAT_R8G8_SNORM:
        return Format::RG8Snorm;
    case VK_FORMAT_R8G8_UINT:
        return Format::RG8Uint;
    case VK_FORMAT_R8G8_SINT:
        return Format::RG8Sint;
    case VK_FORMAT_A4R4G4B4_UNORM_PACK16:
        return Format::BGRA4Unorm;
    case VK_FORMAT_B8G8R8A8_UNORM:
        return Format::BGRA8Unorm;
    case VK_FORMAT_B8G8R8A8_SRGB:
        return Format::BGRA8sRGB;
    case VK_FORMAT_R8G8B8A8_UNORM:
        return Format::RGBA8Unorm;
    case VK_FORMAT_BC4_UNORM_BLOCK: return Format::BC4Unorm;
    case VK_FORMAT_BC5_UNORM_BLOCK: return Format::BC5Unorm;
    case VK_FORMAT_BC7_UNORM_BLOCK: return Format::BC7Unorm;
    case VK_FORMAT_BC7_SRGB_BLOCK: return Format::BC7sRGB;
    case VK_FORMAT_BC1_RGB_UNORM_BLOCK: return Format::BC1Unorm;
    case VK_FORMAT_BC1_RGB_SRGB_BLOCK: return Format::BC1sRGB;
    case VK_FORMAT_BC3_UNORM_BLOCK: return Format::BC3Unorm;
    case VK_FORMAT_R8G8B8A8_SNORM:
        return Format::RGBA8Snorm;
    case VK_FORMAT_R8G8B8A8_SRGB:
        return Format::RGBA8sRGB;
    case VK_FORMAT_R8G8B8A8_UINT:
        return Format::RGBA8Uint;
    case VK_FORMAT_R8G8B8A8_SINT:
        return Format::RGBA8Sint;
    case VK_FORMAT_R16_UNORM:
        return Format::R16Unorm;
    case VK_FORMAT_R16_SNORM:
        return Format::R16Snorm;
    case VK_FORMAT_R16_UINT:
        return Format::R16Uint;
    case VK_FORMAT_R16_SINT:
        return Format::R16Sint;
    case VK_FORMAT_R16_SFLOAT:
        return Format::R16Sfloat;
    case VK_FORMAT_R16G16_UNORM:
        return Format::RG16Unorm;
    case VK_FORMAT_R16G16_SNORM:
        return Format::RG16Snorm;
    case VK_FORMAT_R16G16_UINT:
        return Format::RG16Uint;
    case VK_FORMAT_R16G16_SINT:
        return Format::RG16Sint;
    case VK_FORMAT_R16G16_SFLOAT:
        return Format::RG16Sfloat;
    case VK_FORMAT_R16G16B16A16_UNORM:
        return Format::RGBA16Unorm;
    case VK_FORMAT_R16G16B16A16_SNORM:
        return Format::RGBA16Snorm;
    case VK_FORMAT_R16G16B16A16_UINT:
        return Format::RGBA16Uint;
    case VK_FORMAT_R16G16B16A16_SINT:
        return Format::RGBA16Sint;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
        return Format::RGBA16Sfloat;
    case VK_FORMAT_R32_UINT:
        return Format::R32Uint;
    case VK_FORMAT_R32_SINT:
        return Format::R32Sint;
    case VK_FORMAT_R32_SFLOAT:
        return Format::R32Sfloat;
    case VK_FORMAT_R32G32_UINT:
        return Format::RG32Uint;
    case VK_FORMAT_R32G32_SINT:
        return Format::RG32Sint;
    case VK_FORMAT_R32G32_SFLOAT:
        return Format::RG32Sfloat;
    case VK_FORMAT_R32G32B32_UINT:
        return Format::RGB32Uint;
    case VK_FORMAT_R32G32B32_SINT:
        return Format::RGB32Sint;
    case VK_FORMAT_R32G32B32_SFLOAT:
        return Format::RGB32Sfloat;
    case VK_FORMAT_R32G32B32A32_UINT:
        return Format::RGBA32Uint;
    case VK_FORMAT_R32G32B32A32_SINT:
        return Format::RGBA32Sint;
    case VK_FORMAT_R32G32B32A32_SFLOAT:
        return Format::RGBA32Sfloat;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        return Format::A2B10G10R10UnormPack32;
    case VK_FORMAT_A2R10G10B10_UINT_PACK32:
        return Format::A2R10G10B10UintPack32;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
        return Format::B10G11R11UfloatPack32;
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
        return Format::E5B9G9R9UfloatPack32;
    case VK_FORMAT_D32_SFLOAT:
        return Format::D32Sfloat;
    default:
        return Format::Unknown;
    }
}

VkImageAspectFlags aspectForFormat(Format format)
{
    if (format == Format::D32Sfloat) {
        return VK_IMAGE_ASPECT_DEPTH_BIT;
    }
    return VK_IMAGE_ASPECT_COLOR_BIT;
}

VkBufferUsageFlags2 toVkBufferUsage(BufferUsageBits usage)
{
    VkBufferUsageFlags2 flags = 0;
    if (hasFlag(usage, BufferUsageBits::Vertex)) {
        flags |= VK_BUFFER_USAGE_VERTEX_BUFFER_BIT;
    }
    if (hasFlag(usage, BufferUsageBits::Index)) {
        flags |= VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
    }
    if (hasFlag(usage, BufferUsageBits::Constant)) {
        flags |= VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    }
    if (hasFlag(usage, BufferUsageBits::Storage)) {
        flags |= VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    }
    if (hasFlag(usage, BufferUsageBits::TransferSource)) {
        flags |= VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    }
    if (hasFlag(usage, BufferUsageBits::TransferDestination)) {
        flags |= VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    }
    if (hasFlag(usage, BufferUsageBits::ShaderDeviceAddress)) {
        flags |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }
    if (hasFlag(usage, BufferUsageBits::ShaderBindingTable)) {
        flags |= VK_BUFFER_USAGE_SHADER_BINDING_TABLE_BIT_KHR;
    }
    if (hasFlag(usage, BufferUsageBits::AccelerationStructureBuildInput)) {
        flags |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR;
    }
    if (hasFlag(usage, BufferUsageBits::AccelerationStructureStorage)) {
        flags |= VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR;
    }
    if (hasFlag(usage, BufferUsageBits::Indirect)) {
        flags |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
    }
    if (hasFlag(usage, BufferUsageBits::MemoryDecompression)) {
        flags |= VK_BUFFER_USAGE_2_MEMORY_DECOMPRESSION_BIT_EXT | VK_BUFFER_USAGE_2_SHADER_DEVICE_ADDRESS_BIT;
    }
    return flags != 0 ? flags : VK_BUFFER_USAGE_TRANSFER_DST_BIT;
}

VkAddressCommandFlagsKHR addressCommandFlags(BufferUsageBits usage, bool aliased)
{
    // Address flags describe every VkBuffer overlapping the physical range,
    // not just the member targeted by this command. Shared allocations permit
    // mixed Storage usage; UNKNOWN covers every occupant and retained member.
    // Ordinary VMA buffers remain fully bound with their known storage usage.
    return VK_ADDRESS_COMMAND_FULLY_BOUND_BIT_KHR |
        (aliased ? VK_ADDRESS_COMMAND_UNKNOWN_STORAGE_BUFFER_USAGE_BIT_KHR :
            hasFlag(usage, BufferUsageBits::Storage) ? VK_ADDRESS_COMMAND_STORAGE_BUFFER_USAGE_BIT_KHR : 0);
}

VkImageUsageFlags toVkImageUsage(TextureUsageBits usage)
{
    VkImageUsageFlags flags = 0;
    if (hasFlag(usage, TextureUsageBits::Sampled)) {
        flags |= VK_IMAGE_USAGE_SAMPLED_BIT;
    }
    if (hasFlag(usage, TextureUsageBits::Storage)) {
        flags |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
    if (hasFlag(usage, TextureUsageBits::ColorAttachment)) {
        flags |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    }
    if (hasFlag(usage, TextureUsageBits::DepthStencilAttachment)) {
        flags |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    }
    if (hasFlag(usage, TextureUsageBits::TransferSource)) {
        flags |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    }
    if (hasFlag(usage, TextureUsageBits::TransferDestination)) {
        flags |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    }
    return flags != 0 ? flags : VK_IMAGE_USAGE_SAMPLED_BIT;
}

VkFilter toVkSamplerFilter(SamplerFilter filter)
{
    return filter == SamplerFilter::Nearest ? VK_FILTER_NEAREST : VK_FILTER_LINEAR;
}

VkSamplerMipmapMode toVkSamplerMipmapMode(SamplerFilter filter)
{
    return filter == SamplerFilter::Nearest
        ? VK_SAMPLER_MIPMAP_MODE_NEAREST
        : VK_SAMPLER_MIPMAP_MODE_LINEAR;
}

VkSamplerAddressMode toVkSamplerAddressMode(SamplerAddressMode mode)
{
    switch (mode) {
    case SamplerAddressMode::Repeat:
        return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case SamplerAddressMode::MirroredRepeat:
        return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case SamplerAddressMode::ClampToEdge:
        return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case SamplerAddressMode::ClampToBorder:
        return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    }
    return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
}


bool fillBufferImageLayout(
    const BufferTextureRegion& desc,
    uint32_t& outBufferRowLength,
    uint32_t& outBufferImageHeight)
{
    outBufferRowLength = 0;
    outBufferImageHeight = 0;
    const Format format = desc.texture->desc().format;
    const auto info = formatInfo(format);
    const auto footprint = textureCopyFootprint(format, desc.width, desc.height,
        uint64_t(desc.depth) * desc.layerCount, desc.bufferRowPitch, desc.bufferSlicePitch);
    if (!footprint || footprint->requiredBytes > desc.buffer.size() ||
        footprint->rowPitch % info.bytesPerBlock || footprint->slicePitch % footprint->rowPitch) { return false; }
    const uint64_t rowLength = footprint->rowPitch / info.bytesPerBlock * info.blockExtent;
    const uint64_t imageHeight = footprint->slicePitch / footprint->rowPitch * info.blockExtent;
    if ((desc.bufferRowPitch && rowLength > UINT32_MAX) ||
        (desc.bufferSlicePitch && imageHeight > UINT32_MAX)) { return false; }
    outBufferRowLength = desc.bufferRowPitch ? uint32_t(rowLength) : 0;
    outBufferImageHeight = desc.bufferSlicePitch ? uint32_t(imageHeight) : 0;
    return true;
}

VkImageType toVkImageType(TextureType type)
{
    switch (type) {
    case TextureType::Texture1D:
        return VK_IMAGE_TYPE_1D;
    case TextureType::Texture2D:
        return VK_IMAGE_TYPE_2D;
    case TextureType::Texture3D:
        return VK_IMAGE_TYPE_3D;
    }

    return VK_IMAGE_TYPE_2D;
}

VkImageViewType toVkImageViewType(TextureType type)
{
    switch (type) {
    case TextureType::Texture1D:
        return VK_IMAGE_VIEW_TYPE_1D;
    case TextureType::Texture2D:
        return VK_IMAGE_VIEW_TYPE_2D;
    case TextureType::Texture3D:
        return VK_IMAGE_VIEW_TYPE_3D;
    }

    return VK_IMAGE_VIEW_TYPE_2D;
}

VkAttachmentLoadOp toVkLoadOp(LoadOp loadOp)
{
    switch (loadOp) {
    case LoadOp::Load:
        return VK_ATTACHMENT_LOAD_OP_LOAD;
    case LoadOp::Clear:
        return VK_ATTACHMENT_LOAD_OP_CLEAR;
    case LoadOp::DontCare:
        return VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    }

    return VK_ATTACHMENT_LOAD_OP_LOAD;
}

VkAttachmentStoreOp toVkStoreOp(StoreOp storeOp)
{
    switch (storeOp) {
    case StoreOp::Store:
        return VK_ATTACHMENT_STORE_OP_STORE;
    case StoreOp::DontCare:
        return VK_ATTACHMENT_STORE_OP_DONT_CARE;
    }

    return VK_ATTACHMENT_STORE_OP_STORE;
}

VkPrimitiveTopology toVkPrimitiveTopology(PrimitiveTopology topology)
{
    switch (topology) {
    case PrimitiveTopology::TriangleList:
        return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    }

    return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

VkCullModeFlags toVkCullMode(CullMode cullMode)
{
    switch (cullMode) {
    case CullMode::None:
        return VK_CULL_MODE_NONE;
    case CullMode::Front:
        return VK_CULL_MODE_FRONT_BIT;
    case CullMode::Back:
        return VK_CULL_MODE_BACK_BIT;
    }

    return VK_CULL_MODE_NONE;
}

VkFrontFace toVkFrontFace(FrontFace frontFace)
{
    switch (frontFace) {
    case FrontFace::CounterClockwise:
        return VK_FRONT_FACE_COUNTER_CLOCKWISE;
    case FrontFace::Clockwise:
        return VK_FRONT_FACE_CLOCKWISE;
    }

    return VK_FRONT_FACE_COUNTER_CLOCKWISE;
}

VkCompareOp toVkCompareOp(CompareOp compareOp)
{
    switch (compareOp) {
    case CompareOp::Never:
        return VK_COMPARE_OP_NEVER;
    case CompareOp::Less:
        return VK_COMPARE_OP_LESS;
    case CompareOp::Equal:
        return VK_COMPARE_OP_EQUAL;
    case CompareOp::LessEqual:
        return VK_COMPARE_OP_LESS_OR_EQUAL;
    case CompareOp::Greater:
        return VK_COMPARE_OP_GREATER;
    case CompareOp::NotEqual:
        return VK_COMPARE_OP_NOT_EQUAL;
    case CompareOp::GreaterEqual:
        return VK_COMPARE_OP_GREATER_OR_EQUAL;
    case CompareOp::Always:
        return VK_COMPARE_OP_ALWAYS;
    }

    return VK_COMPARE_OP_LESS_OR_EQUAL;
}

bool isValidBlendFactor(BlendFactor factor)
{
    return static_cast<uint8_t>(factor) <= static_cast<uint8_t>(BlendFactor::SrcAlphaSaturate);
}

bool isValidBlendOp(BlendOp op)
{
    return static_cast<uint8_t>(op) <= static_cast<uint8_t>(BlendOp::Max);
}

bool isIntegerColorFormat(Format format)
{
    switch (format) {
    case Format::R8Uint:
    case Format::R8Sint:
    case Format::RG8Uint:
    case Format::RG8Sint:
    case Format::RGBA8Uint:
    case Format::RGBA8Sint:
    case Format::R16Uint:
    case Format::R16Sint:
    case Format::RG16Uint:
    case Format::RG16Sint:
    case Format::RGBA16Uint:
    case Format::RGBA16Sint:
    case Format::R32Uint:
    case Format::R32Sint:
    case Format::RG32Uint:
    case Format::RG32Sint:
    case Format::RGB32Uint:
    case Format::RGB32Sint:
    case Format::RGBA32Uint:
    case Format::RGBA32Sint:
    case Format::A2R10G10B10UintPack32:
        return true;
    default:
        return false;
    }
}

VkBlendFactor toVkBlendFactor(BlendFactor factor)
{
    switch (factor) {
    case BlendFactor::Zero:
        return VK_BLEND_FACTOR_ZERO;
    case BlendFactor::One:
        return VK_BLEND_FACTOR_ONE;
    case BlendFactor::SrcColor:
        return VK_BLEND_FACTOR_SRC_COLOR;
    case BlendFactor::OneMinusSrcColor:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case BlendFactor::DstColor:
        return VK_BLEND_FACTOR_DST_COLOR;
    case BlendFactor::OneMinusDstColor:
        return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case BlendFactor::SrcAlpha:
        return VK_BLEND_FACTOR_SRC_ALPHA;
    case BlendFactor::OneMinusSrcAlpha:
        return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case BlendFactor::DstAlpha:
        return VK_BLEND_FACTOR_DST_ALPHA;
    case BlendFactor::OneMinusDstAlpha:
        return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case BlendFactor::ConstantColor:
        return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case BlendFactor::OneMinusConstantColor:
        return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case BlendFactor::ConstantAlpha:
        return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case BlendFactor::OneMinusConstantAlpha:
        return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    case BlendFactor::SrcAlphaSaturate:
        return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    }
    return VK_BLEND_FACTOR_ONE;
}

VkBlendOp toVkBlendOp(BlendOp op)
{
    switch (op) {
    case BlendOp::Add:
        return VK_BLEND_OP_ADD;
    case BlendOp::Subtract:
        return VK_BLEND_OP_SUBTRACT;
    case BlendOp::ReverseSubtract:
        return VK_BLEND_OP_REVERSE_SUBTRACT;
    case BlendOp::Min:
        return VK_BLEND_OP_MIN;
    case BlendOp::Max:
        return VK_BLEND_OP_MAX;
    }
    return VK_BLEND_OP_ADD;
}

VkColorComponentFlags toVkColorWriteMask(ColorWriteMaskBits mask)
{
    VkColorComponentFlags flags = 0;
    if (hasFlag(mask, ColorWriteMaskBits::R)) { flags |= VK_COLOR_COMPONENT_R_BIT; }
    if (hasFlag(mask, ColorWriteMaskBits::G)) { flags |= VK_COLOR_COMPONENT_G_BIT; }
    if (hasFlag(mask, ColorWriteMaskBits::B)) { flags |= VK_COLOR_COMPONENT_B_BIT; }
    if (hasFlag(mask, ColorWriteMaskBits::A)) { flags |= VK_COLOR_COMPONENT_A_BIT; }
    return flags;
}

VkPipelineColorBlendAttachmentState toVkColorBlendAttachment(const ColorBlendAttachmentState& state)
{
    return VkPipelineColorBlendAttachmentState{
        .blendEnable = state.blendEnable ? VK_TRUE : VK_FALSE,
        .srcColorBlendFactor = toVkBlendFactor(state.srcColorBlendFactor),
        .dstColorBlendFactor = toVkBlendFactor(state.dstColorBlendFactor),
        .colorBlendOp = toVkBlendOp(state.colorBlendOp),
        .srcAlphaBlendFactor = toVkBlendFactor(state.srcAlphaBlendFactor),
        .dstAlphaBlendFactor = toVkBlendFactor(state.dstAlphaBlendFactor),
        .alphaBlendOp = toVkBlendOp(state.alphaBlendOp),
        .colorWriteMask = toVkColorWriteMask(state.colorWriteMask),
    };
}

VmaAllocationCreateInfo allocationInfoForMemory(MemoryLocation location)
{
    VmaAllocationCreateInfo info{};
    info.usage = VMA_MEMORY_USAGE_AUTO;

    switch (location) {
    case MemoryLocation::Device:
        info.flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT;
        info.preferredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        break;
    case MemoryLocation::HostUpload:
        info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT;
        break;
    case MemoryLocation::HostReadback:
        info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
        break;
    case MemoryLocation::HostCached:
        info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
        info.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT;
        break;
    }

    return info;
}

VkDeviceSize alignUp(VkDeviceSize value, VkDeviceSize alignment)
{
    if (alignment == 0) {
        return value;
    }
    return (value + alignment - 1) / alignment * alignment;
}

uint32_t capacityFromBytes(VkDeviceSize byteSize, VkDeviceSize descriptorSize)
{
    if (descriptorSize == 0) {
        return 0;
    }

    constexpr VkDeviceSize kMaxUint32 = std::numeric_limits<uint32_t>::max();
    return static_cast<uint32_t>(std::min(byteSize / descriptorSize, kMaxUint32));
}

} // namespace detail

namespace {

bool hasName(const std::vector<VkExtensionProperties>& properties, const char* name)
{
    return std::any_of(properties.begin(), properties.end(), [name](const VkExtensionProperties& property) {
        return std::strcmp(property.extensionName, name) == 0;
    });
}

bool hasName(const std::vector<VkLayerProperties>& properties, const char* name)
{
    return std::any_of(properties.begin(), properties.end(), [name](const VkLayerProperties& property) {
        return std::strcmp(property.layerName, name) == 0;
    });
}

std::mutex& sdlVulkanLibraryMutex()
{
    static std::mutex mutex;
    return mutex;
}

uint32_t& sdlVulkanLibraryRefCount()
{
    static uint32_t refCount = 0;
    return refCount;
}

bool acquireSdlVulkanLibrary(const char* libraryPath = nullptr)
{
    std::lock_guard lock(sdlVulkanLibraryMutex());
    uint32_t& refCount = sdlVulkanLibraryRefCount();
    if (refCount == 0 && !SDL_Vulkan_LoadLibrary(libraryPath)) {
        return false;
    }

    ++refCount;
    return true;
}

void releaseSdlVulkanLibrary()
{
    std::lock_guard lock(sdlVulkanLibraryMutex());
    uint32_t& refCount = sdlVulkanLibraryRefCount();
    if (refCount == 0) {
        return;
    }

    --refCount;
    if (refCount == 0) {
        SDL_Vulkan_UnloadLibrary();
    }
}

PFN_vkGetInstanceProcAddr loadVulkanLoaderProcAddr(
    const char* libraryName,
    SDL_SharedObject*& outLibraryHandle)
{
    outLibraryHandle = nullptr;

    SDL_SharedObject* const libraryHandle = SDL_LoadObject(libraryName);
    if (libraryHandle == nullptr) {
        return nullptr;
    }

    SDL_FunctionPointer const procAddr = SDL_LoadFunction(libraryHandle, "vkGetInstanceProcAddr");
    if (procAddr == nullptr) {
        SDL_UnloadObject(libraryHandle);
        return nullptr;
    }

    outLibraryHandle = libraryHandle;
    return reinterpret_cast<PFN_vkGetInstanceProcAddr>(procAddr);
}

// Volk loader/instance initialization still writes global loader state. Serialize
// creation only; normal device operations use immutable per-device dispatch.
std::mutex& volkInitializationMutex()
{
    static std::mutex mutex;
    return mutex;
}

std::vector<VkExtensionProperties> enumerateInstanceExtensions()
{
    uint32_t count = 0;
    vkEnumerateInstanceExtensionProperties(nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    if (count > 0) {
        vkEnumerateInstanceExtensionProperties(nullptr, &count, extensions.data());
    }
    return extensions;
}

std::vector<VkLayerProperties> enumerateInstanceLayers()
{
    uint32_t count = 0;
    vkEnumerateInstanceLayerProperties(&count, nullptr);
    std::vector<VkLayerProperties> layers(count);
    if (count > 0) {
        vkEnumerateInstanceLayerProperties(&count, layers.data());
    }
    return layers;
}

std::vector<VkExtensionProperties> enumerateDeviceExtensions(VkPhysicalDevice physicalDevice)
{
    uint32_t count = 0;
    vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, nullptr);
    std::vector<VkExtensionProperties> extensions(count);
    if (count > 0) {
        vkEnumerateDeviceExtensionProperties(physicalDevice, nullptr, &count, extensions.data());
    }
    return extensions;
}

VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT severity,
    VkDebugUtilsMessageTypeFlagsEXT type,
    const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
    void* userData)
{
    const auto* context = static_cast<const DebugCallbackContext*>(userData);
    if (context && context->printf) {
        context->printf->capture(severity, *callbackData);
        // Printf sessions use the bounded raw queue; decoding/logging happens after completion.
        return VK_FALSE;
    }
    if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0 ||
        (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
        spdlog::warn("Vulkan validation: {}", callbackData->pMessage);
    }
    const auto* sink = context ? &context->validation : nullptr;
    if (sink && sink->callback) {
        try {
            std::vector<ValidationObject> objects(callbackData->objectCount);
            for (uint32_t i = 0; i < callbackData->objectCount; ++i) {
                objects[i] = {callbackData->pObjects[i].objectHandle, vulkan::validationObjectType(callbackData->pObjects[i].objectType), callbackData->pObjects[i].pObjectName};
            }
            sink->callback(sink->context, {vulkan::validationSeverity(severity), vulkan::validationCategory(type), callbackData->messageIdNumber,
                callbackData->pMessageIdName, callbackData->pMessage, objects});
        } catch (...) {
            sink->callback(sink->context, {ValidationSeverity::Error, vulkan::validationCategory(type), 0,
                "Metallic.ValidationCaptureFailure", "Could not retain validation objects", {}});
        }
    }
    return VK_FALSE;
}

VkDebugUtilsMessengerEXT createDebugMessenger(VkInstance instance, DebugCallbackContext* sink)
{
    auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
        vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
    if (create == nullptr) {
        return VK_NULL_HANDLE;
    }

    VkDebugUtilsMessengerCreateInfoEXT info{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
        .pfnUserCallback = debugCallback,
        .pUserData = sink,
    };

    if (sink->printf && sink->printf->options().subscribeInfo) {
        info.messageSeverity |= VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT;
    }
    VkDebugUtilsMessengerEXT messenger = VK_NULL_HANDLE;
    if (create(instance, &info, nullptr, &messenger) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }

    return messenger;
}


using vulkan::negotiation::VulkanExtensionSet;
using vulkan::negotiation::VulkanDeviceFeatureRequest;
using vulkan::negotiation::VulkanDeviceFeatureProbe;
using vulkan::negotiation::VulkanDeviceFeatureSelection;
using vulkan::negotiation::VulkanEnabledFeatureChain;
using vulkan::negotiation::enabledDeviceExtensions;

VulkanExtensionSet queryDeviceExtensions(VkPhysicalDevice physicalDevice)
{
    return VulkanExtensionSet::from(enumerateDeviceExtensions(physicalDevice));
}

void configureAftermathDiagnostics(VulkanEnabledFeatureChain& chain, vulkan::AftermathCheckpoints checkpoints)
{
#if defined(VK_NV_device_diagnostics_config)
    if (const char* shaderDebugInfo = std::getenv("METALLIC_AFTERMATH_SHADER_DEBUG_INFO");
        shaderDebugInfo != nullptr && std::strcmp(shaderDebugInfo, "1") == 0) {
        chain.diagnosticsConfigCreateInfo.flags |= VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_DEBUG_INFO_BIT_NV;
    }
    if (checkpoints != vulkan::AftermathCheckpoints::Automatic) {
        chain.diagnosticsConfigCreateInfo.flags &= ~VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_AUTOMATIC_CHECKPOINTS_BIT_NV;
    }
#endif
}

struct VulkanPhysicalDeviceCandidate {
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    uint32_t graphicsFamily = 0;
    uint32_t computeFamily = 0;
    uint32_t copyFamily = UINT32_MAX;
    VulkanDeviceFeatureSelection features;
    int32_t featureScore = -1;
};

} // namespace

namespace detail {

DeviceMemoryBudget DeviceImpl::memoryBudgetLocked() const
{
    DeviceMemoryBudget result;
    const auto& state = *memoryBudgetState;
    result.policy = state.policy;
    result.reservedBytes = state.reservedBytes;
    result.deniedAllocations = state.deniedAllocations;
    result.domains = state.domains;
    result.trackedAllocationBytes = state.trackedAllocationBytes;
    result.trackedDeviceLocalBytes = state.trackedDeviceLocalBytes;
    result.peakTrackedAllocationBytes = state.peakTrackedAllocationBytes;
    result.peakTrackedDeviceLocalBytes = state.peakTrackedDeviceLocalBytes;
    result.driverBudget = memoryBudgetExtension;
    VmaBudget budgets[VK_MAX_MEMORY_HEAPS]{};
    // VMA otherwise refreshes only after enough allocation operations; external
    // processes and DLSS can change pressure while our allocation count is idle.
    const auto now = std::chrono::steady_clock::now();
    if (memoryBudgetExtension && now - lastBudgetRefresh >= std::chrono::milliseconds(100)) {
        vmaSetCurrentFrameIndex(allocator, ++budgetRefreshIndex);
        lastBudgetRefresh = now;
    }
    vmaGetHeapBudgets(allocator, budgets);
    for (uint32_t i = 0; i < memoryProperties.memoryHeapCount; ++i) {
        const auto& heap = memoryProperties.memoryHeaps[i];
        const bool local = (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) != 0;
        uint64_t limit = std::min<uint64_t>(heap.size, budgets[i].budget);
        if (local && state.policy.deviceLocalHeapLimitBytes) {
            limit = std::min(limit, state.policy.deviceLocalHeapLimitBytes);
        }
        result.heaps.push_back({heap.size, limit, std::max<uint64_t>(budgets[i].usage, budgets[i].statistics.blockBytes),
            budgets[i].statistics.blockBytes, budgets[i].statistics.allocationBytes,
            budgets[i].statistics.blockCount, budgets[i].statistics.allocationCount, local});
        if (local && (result.primaryDeviceLocalHeap == UINT32_MAX ||
                heap.size > memoryProperties.memoryHeaps[result.primaryDeviceLocalHeap].size)) {
            result.primaryDeviceLocalHeap = i;
        }
    }
    if (result.primaryDeviceLocalHeap != UINT32_MAX) {
        const auto& heap = result.heaps[result.primaryDeviceLocalHeap];
        uint64_t available = heap.budgetBytes - std::min(heap.budgetBytes, heap.usageBytes);
        if (state.policy.enabled) {
            available -= std::min(available, state.policy.safetyBytes);
            available -= std::min(available, state.reservedBytes);
        }
        result.availableBytes = available;
    }
    return result;
}

FenceImpl::~FenceImpl()
{
    if (fence != VK_NULL_HANDLE) {

        device->functions.vkDestroyFence(device->device, fence, nullptr);
        fence = VK_NULL_HANDLE;
    }
}

TimestampQueryPoolImpl::~TimestampQueryPoolImpl()
{
    if (queryPool != VK_NULL_HANDLE) {

        device->functions.vkDestroyQueryPool(device->device, queryPool, nullptr);
        queryPool = VK_NULL_HANDLE;
    }
}


SemaphoreImpl::~SemaphoreImpl()
{
    if (semaphore != VK_NULL_HANDLE) {

        vulkan::forgetTraceObject(device->device, VK_OBJECT_TYPE_SEMAPHORE, uint64_t(semaphore));
        device->functions.vkDestroySemaphore(device->device, semaphore, nullptr);
        semaphore = VK_NULL_HANDLE;
    }
}

SwapchainSemaphoreImpl::~SwapchainSemaphoreImpl()
{
    if (semaphore != VK_NULL_HANDLE) {

        vulkan::forgetTraceObject(device->device, VK_OBJECT_TYPE_SEMAPHORE, uint64_t(semaphore));
        device->functions.vkDestroySemaphore(device->device, semaphore, nullptr);
        semaphore = VK_NULL_HANDLE;
    }
}


DeviceImpl::~DeviceImpl()
{
    queues.clear();

    if (device != VK_NULL_HANDLE) {

        const VkResult waitResult = functions.vkDeviceWaitIdle(device);
        if (waitResult == VK_ERROR_DEVICE_LOST) {
            vulkan::toolingHooks().deviceLost();
        }
    }

    if (streamlineInitialized) {
        vulkan::shutdownStreamline();
        streamlineInitialized = false;
    }

    pendingSparseBinds.clear();

    sharedStates.clear();

    if (allocator != VK_NULL_HANDLE) {
        for (auto pool : materialImagePools) {
            if (pool) { vmaDestroyPool(allocator, pool); }
        }
        vmaDestroyAllocator(allocator);
        allocator = VK_NULL_HANDLE;
    }

    if (device != VK_NULL_HANDLE) {

        for (const auto& pool : captureCommandPools) {
            functions.vkDestroyCommandPool(device, pool.pool, nullptr);
        }
        captureCommandPools.clear();
        functions.vkDestroyDevice(device, nullptr);

        device = VK_NULL_HANDLE;
    }

    if (debugMessenger != VK_NULL_HANDLE) {
        instanceFunctions.vkDestroyDebugUtilsMessengerEXT(instance, debugMessenger, nullptr);
        debugMessenger = VK_NULL_HANDLE;
    }

    if (instance != VK_NULL_HANDLE) {
        instanceFunctions.vkDestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }

    if (sdlVulkanLoaded) {
        releaseSdlVulkanLibrary();
        sdlVulkanLoaded = false;
    }

    if (vulkanLoaderHandle != nullptr) {
        SDL_UnloadObject(vulkanLoaderHandle);
        vulkanLoaderHandle = nullptr;
    }
}

void DeviceImpl::addQueue(
    VkQueue queue,
    uint32_t familyIndex,
    VkQueueFlags queueFlags,
    uint32_t timestampValidBits,
    QueueType type)
{
    auto impl = std::make_unique<QueueImpl>();
    impl->device = this;
    impl->queue = queue;
    for (const auto& existing : queues) {
        if (existing->impl_->queue == queue) { impl->nativeMutex = existing->impl_->nativeMutex; break; }
    }
    if (!impl->nativeMutex) { impl->nativeMutex = std::make_shared<std::mutex>(); }
    impl->familyIndex = familyIndex;
    impl->queueFlags = queueFlags;
    impl->timestampValidBits = timestampValidBits;
    impl->type = type;
    queues.emplace_back(new Queue(std::move(impl)));
}

std::vector<uint32_t> queueFamiliesForAccess(const DeviceImpl& device, QueueAccessBits access)
{
    std::vector<uint32_t> families;
    const auto appendUnique = [&families](uint32_t family) {
        if (std::find(families.begin(), families.end(), family) == families.end()) {
            families.push_back(family);
        }
    };
    if (hasFlag(access, QueueAccessBits::Graphics) || access == QueueAccessBits::None) {
        appendUnique(device.graphicsFamily);
    }
    if (hasFlag(access, QueueAccessBits::Compute)) {
        appendUnique(device.computeFamily);
    }
    if (hasFlag(access, QueueAccessBits::Copy)) {
        appendUnique(device.capabilities.independentCopyQueue
            ? device.copyFamily
            : device.graphicsFamily);
    }
    return families;
}


SwapchainImpl::~SwapchainImpl()
{
    textures.clear();

    if (swapchain != VK_NULL_HANDLE) {
        device->functions.vkDestroySwapchainKHR(device->device, swapchain, nullptr);
        swapchain = VK_NULL_HANDLE;
    }

    if (surface != VK_NULL_HANDLE) {
        SDL_Vulkan_DestroySurface(device->instance, surface, nullptr);
        surface = VK_NULL_HANDLE;
    }
}

void SwapchainImpl::wrapImages(const std::vector<VkImage>& images, TextureUsageBits usage)
{
    textures.clear();
    textures.reserve(images.size());

    for (VkImage image : images) {
        TextureDesc textureDesc;
        textureDesc.type = TextureType::Texture2D;
        textureDesc.usage = usage;
        textureDesc.format = format;
        textureDesc.width = width;
        textureDesc.height = height;
        textureDesc.depth = 1;
        textureDesc.mipCount = 1;
        textureDesc.layerCount = 1;

        auto textureImpl = std::make_unique<TextureImpl>();
        textureImpl->device = device;
        textureImpl->desc = textureDesc;
        textureImpl->image = image;
        textureImpl->usage = toVkImageUsage(textureDesc.usage);
        textureImpl->ownsImage = false;
        textures.emplace_back(new Texture(std::move(textureImpl)));
    }
}

Result<> SwapchainImpl::initialize(const SwapchainDesc& desc)
{
    if (desc.window.system != WindowSystem::SDL3 || desc.window.nativeWindow == nullptr) {
        return makeError(Error::InvalidArgument);
    }

    auto* window = static_cast<SDL_Window*>(desc.window.nativeWindow);
    if (!SDL_Vulkan_CreateSurface(window, device->instance, nullptr, &surface)) {
        spdlog::error("SDL_Vulkan_CreateSurface failed: {}", SDL_GetError());
        return makeError(Error::Failure);
    }

    VkBool32 presentSupported = VK_FALSE;
    VkResult vkResult = device->instanceFunctions.vkGetPhysicalDeviceSurfaceSupportKHR(
        device->physicalDevice,
        device->graphicsFamily,
        surface,
        &presentSupported);
    if (vkResult != VK_SUCCESS || presentSupported == VK_FALSE) {
        if (vkResult == VK_SUCCESS) {
            return makeError(Error::Unsupported);
        }
        return resultFromVk(vkResult);
    }

    VkSurfaceCapabilitiesKHR capabilities{};
    vkResult = device->instanceFunctions.vkGetPhysicalDeviceSurfaceCapabilitiesKHR(device->physicalDevice, surface, &capabilities);
    if (vkResult != VK_SUCCESS) {
        return resultFromVk(vkResult);
    }

    uint32_t surfaceFormatCount = 0;
    vkResult = device->instanceFunctions.vkGetPhysicalDeviceSurfaceFormatsKHR(device->physicalDevice, surface, &surfaceFormatCount, nullptr);
    if (vkResult != VK_SUCCESS) { return resultFromVk(vkResult); }
    if (surfaceFormatCount == 0) {
        return makeError(Error::Unsupported);
    }
    std::vector<VkSurfaceFormatKHR> surfaceFormats(surfaceFormatCount);
    vkResult = device->instanceFunctions.vkGetPhysicalDeviceSurfaceFormatsKHR(
        device->physicalDevice,
        surface,
        &surfaceFormatCount,
        surfaceFormats.data());
    if (vkResult != VK_SUCCESS) { return resultFromVk(vkResult); }
    surfaceFormats.resize(surfaceFormatCount);
    VkSurfaceFormatKHR selectedFormat{};
    if (!vulkan::selectSurfaceFormat(surfaceFormats, toVkFormat(desc.format), desc.outputMode,
            desc.allowSdrFallback, selectedFormat, outputMode)) {
        spdlog::error("No supported surface format for requested display output mode");
        return makeError(Error::Unsupported);
    }
    if (outputMode != desc.outputMode) {
        spdlog::warn("{} surface pair unavailable; falling back to SDR_sRGB", displayOutputName(desc.outputMode));
    }
    spdlog::info("Swapchain output: {}, VkFormat {}, VkColorSpace {}",
        displayOutputName(outputMode),
        static_cast<int>(selectedFormat.format), static_cast<int>(selectedFormat.colorSpace));

    uint32_t presentModeCount = 0;
    device->instanceFunctions.vkGetPhysicalDeviceSurfacePresentModesKHR(device->physicalDevice, surface, &presentModeCount, nullptr);
    std::vector<VkPresentModeKHR> presentModes(presentModeCount);
    if (presentModeCount > 0) {
        device->instanceFunctions.vkGetPhysicalDeviceSurfacePresentModesKHR(
            device->physicalDevice,
            surface,
            &presentModeCount,
            presentModes.data());
    }

    VkPresentModeKHR presentMode = VK_PRESENT_MODE_FIFO_KHR;
    if (!desc.vsync) {
        if (std::find(presentModes.begin(), presentModes.end(), VK_PRESENT_MODE_MAILBOX_KHR) != presentModes.end()) {
            presentMode = VK_PRESENT_MODE_MAILBOX_KHR;
        } else if (std::find(presentModes.begin(), presentModes.end(), VK_PRESENT_MODE_IMMEDIATE_KHR) != presentModes.end()) {
            presentMode = VK_PRESENT_MODE_IMMEDIATE_KHR;
        }
    }

    VkExtent2D extent{};
    if (capabilities.currentExtent.width != std::numeric_limits<uint32_t>::max()) {
        extent = capabilities.currentExtent;
    } else {
        extent.width = std::clamp(
            desc.width,
            capabilities.minImageExtent.width,
            capabilities.maxImageExtent.width);
        extent.height = std::clamp(
            desc.height,
            capabilities.minImageExtent.height,
            capabilities.maxImageExtent.height);
    }

    uint32_t imageCount = std::max(desc.imageCount, capabilities.minImageCount);
    if (capabilities.maxImageCount != 0) {
        imageCount = std::min(imageCount, capabilities.maxImageCount);
    }

    VkImageUsageFlags imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    TextureUsageBits textureUsage = TextureUsageBits::Present | TextureUsageBits::ColorAttachment;
    if ((capabilities.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0) {
        imageUsage |= VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        textureUsage = textureUsage | TextureUsageBits::TransferDestination;
    }

    VkSwapchainCreateInfoKHR createInfo{
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = surface,
        .minImageCount = imageCount,
        .imageFormat = selectedFormat.format,
        .imageColorSpace = selectedFormat.colorSpace,
        .imageExtent = extent,
        .imageArrayLayers = 1,
        .imageUsage = imageUsage,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = capabilities.currentTransform,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = presentMode,
        .clipped = VK_TRUE,
    };

    vkResult = device->functions.vkCreateSwapchainKHR(device->device, &createInfo, nullptr, &swapchain);
    if (vkResult != VK_SUCCESS) {
        return resultFromVk(vkResult);
    }

    if (outputMode == DisplayOutputMode::HDR10_PQ && device->hdrMetadataExtension && device->functions.vkSetHdrMetadataEXT) {
        const float peak = std::isfinite(desc.peakNits) ? std::clamp(desc.peakNits, 80.0f, 10000.0f) : 1000.0f;
        VkHdrMetadataEXT metadata{.sType = VK_STRUCTURE_TYPE_HDR_METADATA_EXT,
            .displayPrimaryRed = {0.708f, 0.292f}, .displayPrimaryGreen = {0.170f, 0.797f},
            .displayPrimaryBlue = {0.131f, 0.046f}, .whitePoint = {0.3127f, 0.3290f},
            .maxLuminance = peak, .minLuminance = 0.0f,
            .maxContentLightLevel = 0.0f, .maxFrameAverageLightLevel = 0.0f};
        // Content light levels are unknown until measured, not guessed from mastering peak.
        device->functions.vkSetHdrMetadataEXT(device->device, 1, &swapchain, &metadata);
    }

    uint32_t actualImageCount = 0;
    device->functions.vkGetSwapchainImagesKHR(device->device, swapchain, &actualImageCount, nullptr);
    std::vector<VkImage> images(actualImageCount);
    device->functions.vkGetSwapchainImagesKHR(device->device, swapchain, &actualImageCount, images.data());

    vkFormat = selectedFormat.format;
    vkColorSpace = selectedFormat.colorSpace;
    format = fromVkFormat(selectedFormat.format);
    width = extent.width;
    height = extent.height;
    wrapImages(images, textureUsage);
    spdlog::info("[Swapchain] presentMode={} vsync={} images={} extent={}x{}",
        static_cast<uint32_t>(presentMode), desc.vsync, actualImageCount, width, height);
    return {};
}


} // namespace detail

METALLIC_RHI_HANDLE_DEFINITIONS(Queue)

namespace detail {
vulkan::SyncSupport syncSupport(const detail::DeviceImpl& device, VkQueueFlags queues)
{
    return {queues, device.capabilities.rayTracingAccelerationStructure,
        device.capabilities.memoryDecompression, device.rayTracingPipelineEnabled,
        device.capabilities.bindlessDescriptorHeap, device.capabilities.cooperativeVector};
}
} // namespace detail

Result<> Queue::submit(const QueueSubmitDesc& desc)
{
    return submitImpl(desc, false);
}

Result<> Queue::submitTracked(const QueueSubmitDesc& desc)
{
    return submitImpl(desc, true);
}

Result<> Queue::submitImpl(const QueueSubmitDesc& desc, bool tracked)
{
    const detail::QueueSubmissionAccess submissionAccess;
    if (impl_ == nullptr || impl_->queue == VK_NULL_HANDLE) {
        return makeError(Error::InvalidArgument);
    }
    impl_->device->collectSparseBinds();
    if ((desc.waitSemaphores.size() > UINT32_MAX) ||
        (desc.waitSwapchainSemaphores.size() > UINT32_MAX) ||
        (desc.commandBuffers.size() > UINT32_MAX) ||
        (desc.signalSemaphores.size() > UINT32_MAX) ||
        (desc.signalSwapchainSemaphores.size() > UINT32_MAX)) {
        return makeError(Error::InvalidArgument);
    }

    const RHIOperationScope submitMarker(RHIOperation::Submit, desc.commandBuffers.size());

    const auto support = syncSupport(*impl_->device, impl_->queueFlags);
    std::vector<VkSemaphoreSubmitInfo> waitSemaphores;
    waitSemaphores.reserve(desc.waitSemaphores.size() + desc.waitSwapchainSemaphores.size());
    for (uint32_t index = 0; index < desc.waitSemaphores.size(); ++index) {
        const SemaphoreSubmitDesc& wait = desc.waitSemaphores[index];
        if (wait.semaphore == nullptr || wait.semaphore->impl_ == nullptr ||
            !vulkan::validDeviceStages(wait.stages, support)) {
            return makeError(Error::InvalidArgument);
        }
        waitSemaphores.push_back({
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = wait.semaphore->impl_->semaphore,
            .value = wait.value,
            .stageMask = toVkPipelineStages(wait.stages),
        });
    }
    for (uint32_t index = 0; index < desc.waitSwapchainSemaphores.size(); ++index) {
        const SwapchainSemaphoreSubmitDesc& wait = desc.waitSwapchainSemaphores[index];
        if (wait.semaphore == nullptr || wait.semaphore->impl_ == nullptr ||
            !vulkan::validDeviceStages(wait.stages, support)) {
            return makeError(Error::InvalidArgument);
        }
        waitSemaphores.push_back({
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = wait.semaphore->impl_->semaphore,
            .stageMask = toVkPipelineStages(wait.stages),
        });
    }

    std::vector<VkCommandBufferSubmitInfo> commandBuffers;
    std::unordered_map<CommandSubmissionContext*, size_t> retentionCounts;
    commandBuffers.reserve(desc.commandBuffers.size());
    for (uint32_t index = 0; index < desc.commandBuffers.size(); ++index) {
        CommandBuffer* commandBuffer = desc.commandBuffers[index];
        if (commandBuffer == nullptr || commandBuffer->impl_ == nullptr ||
            commandBuffer->submission_ == nullptr || !commandBuffer->submission_->finished.load(std::memory_order_acquire) ||
            !commandBuffer->submission_->canSubmit() || commandBuffer->recording_ ||
            (commandBuffer->submission_->sealed && !tracked)) {
            return makeError(Error::InvalidArgument);
        }
        if (auto* context = commandBuffer->submissionContext_.get()) {
            if (!context->canSubmit(tracked, commandBuffer->submission_->sealed)) { return makeError(Error::InvalidArgument); }
            retentionCounts[context] += commandBuffer->submission_->resources.size();
        }
        for (const auto& wait : commandBuffer->dependencyWaits_) {
            if (!wait.semaphore || !wait.semaphore->impl_) { return makeError(Error::InvalidArgument); }
            const VkSemaphore semaphore = wait.semaphore->impl_->semaphore;
            const auto existing = std::find_if(waitSemaphores.begin(), waitSemaphores.end(),
                [&](const auto& entry) { return entry.semaphore == semaphore; });
            if (existing == waitSemaphores.end()) {
                waitSemaphores.push_back({.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                    .semaphore = semaphore, .value = wait.value, .stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT});
            } else {
                existing->value = std::max(existing->value, wait.value);
                existing->stageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            }
        }
        commandBuffers.push_back({
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            .commandBuffer = commandBuffer->impl_->commandBuffer,
        });
    }

    std::vector<VkSemaphoreSubmitInfo> signalSemaphores;
    signalSemaphores.reserve(desc.signalSemaphores.size() + desc.signalSwapchainSemaphores.size());
    for (uint32_t index = 0; index < desc.signalSemaphores.size(); ++index) {
        const SemaphoreSubmitDesc& signal = desc.signalSemaphores[index];
        if (signal.semaphore == nullptr || signal.semaphore->impl_ == nullptr ||
            !vulkan::validDeviceStages(signal.stages, support)) {
            return makeError(Error::InvalidArgument);
        }
        signalSemaphores.push_back({
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = signal.semaphore->impl_->semaphore,
            .value = signal.value,
            .stageMask = toVkPipelineStages(signal.stages),
        });
    }
    for (uint32_t index = 0; index < desc.signalSwapchainSemaphores.size(); ++index) {
        const SwapchainSemaphoreSubmitDesc& signal = desc.signalSwapchainSemaphores[index];
        if (signal.semaphore == nullptr || signal.semaphore->impl_ == nullptr ||
            !vulkan::validDeviceStages(signal.stages, support)) {
            return makeError(Error::InvalidArgument);
        }
        signalSemaphores.push_back({
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            .semaphore = signal.semaphore->impl_->semaphore,
            .stageMask = toVkPipelineStages(signal.stages),
        });
    }

    VkSubmitInfo2 submitInfo{
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        .waitSemaphoreInfoCount = static_cast<uint32_t>(waitSemaphores.size()),
        .pWaitSemaphoreInfos = waitSemaphores.data(),
        .commandBufferInfoCount = static_cast<uint32_t>(commandBuffers.size()),
        .pCommandBufferInfos = commandBuffers.data(),
        .signalSemaphoreInfoCount = static_cast<uint32_t>(signalSemaphores.size()),
        .pSignalSemaphoreInfos = signalSemaphores.data(),
    };

    VkFence fence = VK_NULL_HANDLE;
    if (desc.signalFence != nullptr) {
        if (desc.signalFence->impl_ == nullptr) {
            return makeError(Error::InvalidArgument);
        }
        fence = desc.signalFence->impl_->fence;
    }

    // Allocate before queue acceptance. The successful ownership handoff below
    // cannot allocate or release GPU resources, including after partial failure.
    for (const auto& [context, count] : retentionCounts) {
        context->reserveResources(count);
    }
    const Result<> result = resultFromVk(vulkan::submitInterop(*this, {&submitInfo, 1}, fence));
    if (result) {
        // Mark the whole accepted batch before invoking any CPU publication hooks.
        for (uint32_t index = 0; index < desc.commandBuffers.size(); ++index) {
            auto& commands = *desc.commandBuffers[index];
            commands.submission_->submitted = true;
            if (auto* context = commands.submissionContext_.get()) {
                context->acceptResources(commands.submission_->resources);
            }
        }
        for (uint32_t index = 0; index < desc.commandBuffers.size(); ++index) {
            desc.commandBuffers[index]->submission_->submit();
        }
    }
    return result;
}

bool Queue::sameQueue(const Queue& other) const
{
    return impl_ && other.impl_ && impl_->device == other.impl_->device && impl_->queue == other.impl_->queue;
}

Result<> Queue::waitIdle()
{
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    return resultFromVk(vulkan::waitInterop(*this));
}

QueueType Queue::type() const
{
    return impl_ != nullptr ? impl_->type : QueueType::Graphics;
}

uint32_t Queue::timestampValidBits() const
{
    return impl_ != nullptr ? impl_->timestampValidBits : 0;
}

Result<GPUClockCalibration> Queue::calibrateTimestamps() const
{
    GPUClockCalibration calibration{};
    if (impl_ == nullptr) { return makeError(Error::InvalidArgument); }
    const auto& device = *impl_->device;
    if (impl_->timestampValidBits == 0 || device.getCalibratedTimestamps == nullptr ||
        device.calibrationHostDomain == VK_TIME_DOMAIN_DEVICE_EXT) {
        return makeError(Error::Unsupported);
    }
    const VkCalibratedTimestampInfoEXT info[] = {
        {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT, nullptr, VK_TIME_DOMAIN_DEVICE_EXT},
        {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT, nullptr, device.calibrationHostDomain},
    };
    uint64_t timestamps[2]{};
    uint64_t deviation = 0;
    const VkResult result = device.getCalibratedTimestamps(device.device, 2, info, timestamps, &deviation);
    if (result != VK_SUCCESS) { return std::unexpected(resultFromVk(result).error()); }
    uint64_t cpuNanoseconds = timestamps[1];
#if defined(_WIN32)
    // Divide before multiplying so long-running QPC counters cannot overflow.
    LARGE_INTEGER frequency;
    QueryPerformanceFrequency(&frequency);
    const uint64_t ticksPerSecond = static_cast<uint64_t>(frequency.QuadPart);
    cpuNanoseconds = (timestamps[1] / ticksPerSecond) * 1'000'000'000ull +
        static_cast<uint64_t>(static_cast<double>(timestamps[1] % ticksPerSecond) *
            1'000'000'000.0 / static_cast<double>(ticksPerSecond));
#endif
    calibration = {timestamps[0], cpuNanoseconds, deviation};
    return calibration;
}

METALLIC_RHI_HANDLE_DEFINITIONS(Fence)

Result<> Fence::wait(uint64_t timeoutNanoseconds)
{
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }

    const RHIOperationScope waitMarker(RHIOperation::FenceWait, timeoutNanoseconds);

    const VkResult result = impl_->device->functions.vkWaitForFences(
        impl_->device->device,
        1,
        &impl_->fence,
        VK_TRUE,
        timeoutNanoseconds);
    if (result == VK_TIMEOUT) {
        return makeError(Error::Failure);
    }
    return resultFromVk(result);
}

Result<> Fence::reset()
{
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    return resultFromVk(impl_->device->functions.vkResetFences(impl_->device->device, 1, &impl_->fence));
}

bool Fence::isSignaled() const
{
    return impl_ != nullptr &&
        impl_->device->functions.vkGetFenceStatus(impl_->device->device, impl_->fence) == VK_SUCCESS;
}

METALLIC_RHI_HANDLE_DEFINITIONS(TimestampQueryPool)

const TimestampQueryPoolDesc& TimestampQueryPool::desc() const
{
    static const TimestampQueryPoolDesc kEmptyDesc;
    return impl_ != nullptr ? impl_->desc : kEmptyDesc;
}

Result<> TimestampQueryPool::reset(uint32_t firstQuery, uint32_t queryCount)
{
    if (impl_ == nullptr || queryCount == 0 ||
        firstQuery >= impl_->desc.queryCount ||
        queryCount > impl_->desc.queryCount - firstQuery) {
        return makeError(Error::InvalidArgument);
    }

    impl_->device->functions.vkResetQueryPool(impl_->device->device, impl_->queryPool, firstQuery, queryCount);
    return {};
}

Result<> TimestampQueryPool::readResults(
    uint32_t firstQuery,
    std::span<TimestampQueryResult> outResults) const
{
    if (impl_ == nullptr ||
        outResults.size() > UINT32_MAX ||
        outResults.size() == 0 ||
        firstQuery >= impl_->desc.queryCount ||
        outResults.size() > impl_->desc.queryCount - firstQuery) {
        return makeError(Error::InvalidArgument);
    }

    struct RawTimestampQueryResult {
        uint64_t value = 0;
        uint64_t available = 0;
    };
    std::vector<RawTimestampQueryResult> rawResults(outResults.size());

    const VkResult result = impl_->device->functions.vkGetQueryPoolResults(
        impl_->device->device,
        impl_->queryPool,
        firstQuery,
        static_cast<uint32_t>(outResults.size()),
        rawResults.size() * sizeof(RawTimestampQueryResult),
        rawResults.data(),
        sizeof(RawTimestampQueryResult),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    if (result != VK_SUCCESS && result != VK_NOT_READY) {
        return resultFromVk(result);
    }

    for (uint32_t index = 0; index < outResults.size(); ++index) {
        outResults[index] = TimestampQueryResult{
            .value = rawResults[index].value,
            .available = rawResults[index].available != 0,
        };
    }
    return {};
}

double TimestampQueryPool::durationMilliseconds(
    uint64_t beginTimestamp,
    uint64_t endTimestamp) const
{
    if (impl_ == nullptr ||
        impl_->timestampValidBits == 0 ||
        impl_->timestampPeriodNanoseconds <= 0.0) {
        return 0.0;
    }

    const uint64_t mask = impl_->timestampValidBits >= 64
        ? std::numeric_limits<uint64_t>::max()
        : (uint64_t{1} << impl_->timestampValidBits) - 1u;
    const uint64_t delta = (endTimestamp - beginTimestamp) & mask;
    return static_cast<double>(delta) * impl_->timestampPeriodNanoseconds / 1'000'000.0;
}


METALLIC_RHI_HANDLE_DEFINITIONS(Semaphore)

Result<> Semaphore::wait(uint64_t value, uint64_t timeoutNanoseconds)
{
    if (impl_ == nullptr || impl_->semaphore == VK_NULL_HANDLE) {
        return makeError(Error::InvalidArgument);
    }

    const RHIOperationScope waitMarker(RHIOperation::TimelineWait, value);

    VkSemaphoreWaitInfo waitInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
        .semaphoreCount = 1,
        .pSemaphores = &impl_->semaphore,
        .pValues = &value,
    };
    const VkResult result = impl_->device->functions.vkWaitSemaphores(impl_->device->device, &waitInfo, timeoutNanoseconds);
    if (result == VK_TIMEOUT) {
        return makeError(Error::Failure);
    }
    return resultFromVk(result);
}

Result<> Semaphore::signal(uint64_t value)
{
    if (impl_ == nullptr || impl_->semaphore == VK_NULL_HANDLE) {
        return makeError(Error::InvalidArgument);
    }

    VkSemaphoreSignalInfo signalInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
        .semaphore = impl_->semaphore,
        .value = value,
    };
    return resultFromVk(impl_->device->functions.vkSignalSemaphore(impl_->device->device, &signalInfo));
}

uint64_t Semaphore::currentValue() const
{
    if (impl_ == nullptr || impl_->semaphore == VK_NULL_HANDLE) {
        return 0;
    }

    uint64_t value = 0;
    const VkResult result = impl_->device->functions.vkGetSemaphoreCounterValue(impl_->device->device, impl_->semaphore, &value);
    if (result != VK_SUCCESS) {
        return 0;
    }
    return value;
}

METALLIC_RHI_HANDLE_DEFINITIONS(SwapchainSemaphore)


METALLIC_RHI_HANDLE_DEFINITIONS(Swapchain)

uint32_t Swapchain::imageCount() const
{
    return impl_ != nullptr ? static_cast<uint32_t>(impl_->textures.size()) : 0;
}

uint32_t Swapchain::width() const
{
    return impl_ != nullptr ? impl_->width : 0;
}

uint32_t Swapchain::height() const
{
    return impl_ != nullptr ? impl_->height : 0;
}

Format Swapchain::format() const
{
    return impl_ != nullptr ? impl_->format : Format::Unknown;
}

DisplayOutputMode Swapchain::outputMode() const
{
    return impl_ != nullptr ? impl_->outputMode : DisplayOutputMode::SDR;
}

Texture* Swapchain::texture(uint32_t imageIndex)
{
    if (impl_ == nullptr || imageIndex >= impl_->textures.size()) {
        return nullptr;
    }
    return impl_->textures[imageIndex].get();
}

Result<uint32_t> Swapchain::acquireNextImage(SwapchainSemaphore& semaphore)
{
    uint32_t imageIndex{};
    if (impl_ == nullptr || semaphore.impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }

    const VkResult result = impl_->device->functions.vkAcquireNextImageKHR(
        impl_->device->device,
        impl_->swapchain,
        kAcquireTimeoutNanoseconds,
        semaphore.impl_->semaphore,
        VK_NULL_HANDLE,
        &imageIndex);
    // SUBOPTIMAL still acquires an image and schedules a semaphore signal. The
    // caller must submit/present it, rather than reusing an unconsumed semaphore.
    if (result == VK_SUBOPTIMAL_KHR) {
        return imageIndex;
    }
    if (result == VK_ERROR_OUT_OF_DATE_KHR) {
        return makeError(Error::OutOfDate);
    }
    if (result != VK_SUCCESS) { return std::unexpected(resultFromVk(result).error()); }
    return imageIndex;
}

Result<> Swapchain::present(Queue& queue, uint32_t imageIndex, SwapchainSemaphore& waitSemaphore)
{
    if (impl_ == nullptr || queue.impl_ == nullptr || waitSemaphore.impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }

    const VkSemaphore wait = waitSemaphore.impl_->semaphore;
    VkPresentInfoKHR presentInfo{
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &wait,
        .swapchainCount = 1,
        .pSwapchains = &impl_->swapchain,
        .pImageIndices = &imageIndex,
    };

    if (vulkan::toolingHooks().requiresPresentDrain()) {
        const auto idle = vulkan::waitInterop(queue);
        if (idle != VK_SUCCESS) { return resultFromVk(idle); }
    }
    const VkResult result = vulkan::presentInterop(queue, presentInfo);
    if (result == VK_SUBOPTIMAL_KHR || result == VK_ERROR_OUT_OF_DATE_KHR) {
        return makeError(Error::OutOfDate);
    }
    return resultFromVk(result);
}

METALLIC_RHI_HANDLE_DEFINITIONS(Device)

const void* Device::identity() const
{
    return impl_.get();
}

Result<std::shared_ptr<void>> Device::sharedState(
    const void* key, const std::function<Result<std::shared_ptr<void>>()>& factory)
{
    if (!impl_ || !key || !factory) { return makeError(Error::InvalidArgument); }
    std::lock_guard lock(impl_->sharedStateMutex);
    const auto existing = impl_->sharedStates.find(key);
    if (existing != impl_->sharedStates.end()) { return existing->second; }
    auto state = factory();
    if (!state) { return makeError(state.error()); }
    if (!*state) { return makeError(Error::InvalidArgument); }
    impl_->sharedStates.emplace(key, *state);
    return *state;
}

MemoryBudgetReservation::~MemoryBudgetReservation() { reset(); }
MemoryBudgetReservation::MemoryBudgetReservation(MemoryBudgetReservation&& other) noexcept
    : state_(std::move(other.state_)), bytes_(std::exchange(other.bytes_, 0)) {}
MemoryBudgetReservation& MemoryBudgetReservation::operator=(MemoryBudgetReservation&& other) noexcept
{
    if (this != &other) { reset(); state_ = std::move(other.state_); bytes_ = std::exchange(other.bytes_, 0); }
    return *this;
}
void MemoryBudgetReservation::reset()
{
    if (state_ && bytes_) {
        std::lock_guard lock(state_->mutex);
        state_->reservedBytes -= bytes_;
    }
    bytes_ = 0;
    state_.reset();
}
DeviceMemoryBudget Device::memoryBudget() const
{
    if (!impl_ || !impl_->allocator) { return {}; }
    std::lock_guard lock(impl_->memoryBudgetState->mutex);
    return impl_->memoryBudgetLocked();
}
void Device::setMemoryBudgetPolicy(const MemoryBudgetPolicy& policy)
{
    if (!impl_) { return; }
    std::lock_guard lock(impl_->memoryBudgetState->mutex);
    impl_->memoryBudgetState->policy = policy;
}
Result<MemoryBudgetReservation> Device::reserveMemoryBudget(uint64_t bytes)
{
    MemoryBudgetReservation reservation{};
    if (!impl_ || !impl_->allocator) { return makeError(Error::InvalidArgument); }
    std::lock_guard lock(impl_->memoryBudgetState->mutex);
    auto& state = *impl_->memoryBudgetState;
    if (!state.policy.enabled || !bytes) { return reservation; }
    const auto budget = impl_->memoryBudgetLocked();
    if (bytes > budget.availableBytes) {
        ++state.deniedAllocations;
        spdlog::error("[GPUBudget] Reservation denied requested={} available={} existingReservations={}", bytes, budget.availableBytes, state.reservedBytes);
        return makeError(Error::OutOfMemory);
    }
    state.reservedBytes += bytes;
    reservation.state_ = impl_->memoryBudgetState;
    reservation.bytes_ = bytes;
    return reservation;
}
void Device::logMemoryBudget(const char* phase) const
{
    if (!impl_ || !impl_->allocator) { return; }
    DeviceMemoryBudget budget;
    {
        std::lock_guard lock(impl_->memoryBudgetState->mutex);
        if (!impl_->memoryBudgetState->policy.enabled) { return; }
        // Phase markers around external SDK calls must observe their new usage,
        // even when less than the normal refresh interval has elapsed.
        impl_->lastBudgetRefresh = {};
        budget = impl_->memoryBudgetLocked();
    }
    for (uint32_t i = 0; i < budget.heaps.size(); ++i) {
        const auto& h = budget.heaps[i];
        spdlog::info("[GPUBudget] {} heap={} local={} driverBudget={} usage={} budget={} blocks={}/{} allocations={}/{} reserved={} safety={} primaryAvailable={} denied={}",
            phase, i, h.deviceLocal, budget.driverBudget, h.usageBytes, h.budgetBytes, h.blockCount, h.blockBytes,
            h.allocationCount, h.allocationBytes, budget.reservedBytes, budget.policy.safetyBytes, budget.availableBytes, budget.deniedAllocations);
    }
    static constexpr const char* names[] = {"other", "geometry", "clas", "clasScratch", "rtas", "textures", "frame", "upload"};
    for (size_t i = 0; i < budget.domains.size(); ++i) {
        const auto& d = budget.domains[i];
        spdlog::info("[GPUBudget] {} domain={} liveAndRetained={} deviceLocal={} peak={} allocations={}",
            phase, names[i], d.allocationBytes, d.deviceLocalBytes, d.peakAllocationBytes, d.allocationCount);
    }
}

DescriptorHeapShaderStrides Device::descriptorHeapShaderStrides() const
{
    if (!impl_ || !impl_->bindlessDescriptorHeapEnabled) { return {}; }
    return {static_cast<uint32_t>(impl_->descriptorHeapWriter.resourceDescriptorStride()),
        static_cast<uint32_t>(impl_->descriptorHeapWriter.samplerDescriptorSize())};
}

const DeviceCapabilities& Device::capabilities() const
{
    static const DeviceCapabilities emptyCapabilities;
    return impl_ != nullptr ? impl_->capabilities : emptyCapabilities;
}


Queue* Device::getQueue(QueueType type, uint32_t index)
{
    if (impl_ == nullptr) {
        return nullptr;
    }

    uint32_t seen = 0;
    for (const std::unique_ptr<Queue>& queue : impl_->queues) {
        if (queue->type() == type) {
            if (seen == index) {
                return queue.get();
            }
            ++seen;
        }
    }
    return nullptr;
}

Result<> Device::waitIdle()
{
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }

    auto result = resultFromVk(vulkan::waitInterop(*this));
    if (result) { impl_->collectSparseBinds(); }
    return result;
}

Result<std::unique_ptr<Swapchain>> Device::createSwapchain(const SwapchainDesc& desc)
{
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }


    auto swapchainImpl = std::make_unique<detail::SwapchainImpl>();
    swapchainImpl->device = impl_.get();
    const Result<> result = swapchainImpl->initialize(desc);
    if (!result) {
        return std::unexpected(result.error());
    }

    return std::unique_ptr<Swapchain>(new Swapchain(std::move(swapchainImpl)));
}

Result<std::unique_ptr<CommandPool>> Device::createCommandPool(Queue& queue)
{
    if (impl_ == nullptr ||
        queue.impl_ == nullptr ||
        queue.impl_->device != impl_.get()) {
        return makeError(Error::InvalidArgument);
    }


    auto poolImpl = std::make_unique<detail::CommandPoolImpl>();
    poolImpl->device = impl_.get();
    poolImpl->queueFamilyIndex = queue.impl_->familyIndex;
    poolImpl->queueFlags = queue.impl_->queueFlags;
    poolImpl->recycleForCapture = vulkan::toolingHooks().captureInjected();
    if (poolImpl->recycleForCapture) {
        std::lock_guard lock(impl_->captureCommandPoolMutex);
        auto& pools = impl_->captureCommandPools;
        const auto found = std::find_if(pools.begin(), pools.end(), [&](const auto& pool) {
            return pool.queueFamilyIndex == queue.impl_->familyIndex;
        });
        if (found != pools.end()) {
            poolImpl->pool = found->pool;
            poolImpl->availableBuffers = std::move(found->availableBuffers);
            pools.erase(found);
        }
    }
    if (poolImpl->pool != VK_NULL_HANDLE) {
        return std::unique_ptr<CommandPool>(new CommandPool(std::move(poolImpl)));
    }

    VkCommandPoolCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = queue.impl_->familyIndex,
    };

    VkCommandPool pool = VK_NULL_HANDLE;
    const VkResult result = impl_->functions.vkCreateCommandPool(impl_->device, &createInfo, nullptr, &pool);
    if (result != VK_SUCCESS) {
        return std::unexpected(resultFromVk(result).error());
    }

    poolImpl->pool = pool;
    return std::unique_ptr<CommandPool>(new CommandPool(std::move(poolImpl)));
}

Result<std::unique_ptr<Fence>> Device::createFence(bool signaled)
{
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }


    VkFenceCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = signaled ? VK_FENCE_CREATE_SIGNALED_BIT : 0u,
    };

    VkFence fence = VK_NULL_HANDLE;
    const VkResult result = impl_->functions.vkCreateFence(impl_->device, &createInfo, nullptr, &fence);
    if (result != VK_SUCCESS) {
        return std::unexpected(resultFromVk(result).error());
    }

    auto fenceImpl = std::make_unique<detail::FenceImpl>();
    fenceImpl->device = impl_.get();
    fenceImpl->fence = fence;
    return std::unique_ptr<Fence>(new Fence(std::move(fenceImpl)));
}

Result<std::unique_ptr<TimestampQueryPool>> Device::createTimestampQueryPool(Queue& queue,
    const TimestampQueryPoolDesc& desc)
{
    if (impl_ == nullptr ||
        queue.impl_ == nullptr ||
        queue.impl_->device != impl_.get() ||
        desc.queryCount == 0) {
        return makeError(Error::InvalidArgument);
    }
    if (queue.impl_->timestampValidBits == 0 ||
        impl_->capabilities.timestampPeriodNanoseconds <= 0.0) {
        return makeError(Error::Unsupported);
    }

    VkQueryPoolCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = desc.queryCount,
    };
    VkQueryPool queryPool = VK_NULL_HANDLE;
    const VkResult result = impl_->functions.vkCreateQueryPool(impl_->device, &createInfo, nullptr, &queryPool);
    if (result != VK_SUCCESS) {
        return std::unexpected(resultFromVk(result).error());
    }

    auto queryPoolImpl = std::make_unique<detail::TimestampQueryPoolImpl>();
    queryPoolImpl->device = impl_.get();
    queryPoolImpl->desc = desc;
    queryPoolImpl->queryPool = queryPool;
    queryPoolImpl->queueFamilyIndex = queue.impl_->familyIndex;
    queryPoolImpl->timestampValidBits = queue.impl_->timestampValidBits;
    queryPoolImpl->timestampPeriodNanoseconds = impl_->capabilities.timestampPeriodNanoseconds;
    return std::unique_ptr<TimestampQueryPool>(new TimestampQueryPool(std::move(queryPoolImpl)));
}


Result<std::unique_ptr<Semaphore>> Device::createSemaphore()
{
    return createSemaphore(SemaphoreDesc{});
}

Result<std::unique_ptr<Semaphore>> Device::createSemaphore(const SemaphoreDesc& desc)
{
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }


    VkSemaphoreTypeCreateInfo typeCreateInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
        .semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE,
        .initialValue = desc.initialValue,
    };
    VkSemaphoreCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &typeCreateInfo,
    };

    VkSemaphore semaphore = VK_NULL_HANDLE;
    const VkResult result = impl_->functions.vkCreateSemaphore(impl_->device, &createInfo, nullptr, &semaphore);
    if (result != VK_SUCCESS) {
        return std::unexpected(resultFromVk(result).error());
    }

    auto semaphoreImpl = std::make_unique<detail::SemaphoreImpl>();
    semaphoreImpl->device = impl_.get();
    semaphoreImpl->semaphore = semaphore;
    return std::unique_ptr<Semaphore>(new Semaphore(std::move(semaphoreImpl)));
}

Result<std::unique_ptr<SwapchainSemaphore>> Device::createSwapchainSemaphore()
{
    if (impl_ == nullptr) {
        return makeError(Error::InvalidArgument);
    }


    VkSemaphoreCreateInfo createInfo{
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
    };

    VkSemaphore semaphore = VK_NULL_HANDLE;
    const VkResult result = impl_->functions.vkCreateSemaphore(impl_->device, &createInfo, nullptr, &semaphore);
    if (result != VK_SUCCESS) {
        return std::unexpected(resultFromVk(result).error());
    }

    auto semaphoreImpl = std::make_unique<detail::SwapchainSemaphoreImpl>();
    semaphoreImpl->device = impl_.get();
    semaphoreImpl->semaphore = semaphore;
    return std::unique_ptr<SwapchainSemaphore>(new SwapchainSemaphore(std::move(semaphoreImpl)));
}


Result<std::unique_ptr<Device>> createDevice(const DeviceDesc& desc)
{
    const auto* suppliedExtensions = std::any_cast<vulkan::VulkanDeviceExtensions>(&desc.backendExtensions);
    if (desc.backendExtensions.has_value() && !suppliedExtensions) {
        spdlog::error("Vulkan createDevice requires VulkanDeviceExtensions or an empty backendExtensions value.");
        return makeError(Error::InvalidArgument);
    }
    // Snapshot options before invoking loaders, callbacks or optional integrations.
    const auto vulkanOptions = suppliedExtensions ? *suppliedExtensions : vulkan::VulkanDeviceExtensions{};

    if (!desc.enableShaderObject) {
        spdlog::error("Shader Object is required: DeviceDesc::enableShaderObject must be true.");
        return makeError(Error::InvalidArgument);
    }

    const char* internalPipelineCacheMode = std::getenv("METALLIC_VK_INTERNAL_PIPELINE_CACHE");
    const bool diagnoseInternalPipelineCache = internalPipelineCacheMode != nullptr;
    const bool disableInternalPipelineCache = diagnoseInternalPipelineCache &&
        std::strcmp(internalPipelineCacheMode, "disabled") == 0;
    if (diagnoseInternalPipelineCache && !disableInternalPipelineCache &&
        std::strcmp(internalPipelineCacheMode, "enabled") != 0) {
        spdlog::error("METALLIC_VK_INTERNAL_PIPELINE_CACHE must be enabled or disabled.");
        return makeError(Error::InvalidArgument);
    }
    const char* logPipelineKeysValue = std::getenv("METALLIC_VK_LOG_PIPELINE_KEYS");
    const bool logPipelineKeys = logPipelineKeysValue != nullptr && std::strcmp(logPipelineKeysValue, "1") == 0;
    if (logPipelineKeys && !diagnoseInternalPipelineCache) {
        spdlog::error("METALLIC_VK_LOG_PIPELINE_KEYS requires METALLIC_VK_INTERNAL_PIPELINE_CACHE=enabled or disabled.");
        return makeError(Error::InvalidArgument);
    }

    std::unique_lock initializationLock(volkInitializationMutex());
    auto deviceImpl = std::make_unique<detail::DeviceImpl>();
    deviceImpl->logPipelineKeys = logPipelineKeys;
    if (desc.enableAftermath) {
        vulkan::toolingHooks().initializeDiagnostics(desc.applicationName);
    }

    using CreateClock = std::chrono::steady_clock;
    const auto elapsedMs = [](CreateClock::time_point t0) {
        return std::chrono::duration<double, std::milli>(CreateClock::now() - t0).count();
    };
    const auto tCreateStart = CreateClock::now();
    double tStreamlinePreMs = 0.0, tInstanceMs = 0.0, tVkDeviceMs = 0.0, tPostVkDeviceMs = 0.0, tStreamlinePostMs = 0.0, tWarmupMs = 0.0;

    PFN_vkGetInstanceProcAddr streamlineVkGetInstanceProcAddr = nullptr;
    if (desc.enableStreamline && vulkan::streamlineSdkAvailable()) {
        const auto tSlPre = CreateClock::now();
        const char* const vulkanLibraryName = vulkan::streamlineVulkanLibraryName();
        streamlineVkGetInstanceProcAddr =
            loadVulkanLoaderProcAddr(vulkanLibraryName, deviceImpl->vulkanLoaderHandle);
        if (streamlineVkGetInstanceProcAddr != nullptr) {
            std::string streamlineLog;
            Result<> streamlineResult = vulkan::initializeStreamlinePreDevice(streamlineLog);
            if (streamlineResult) {
                deviceImpl->streamlineInitialized = true;
            } else {
                spdlog::warn(
                    "NVIDIA Streamline initialization skipped: {}",
                    streamlineLog.empty() ? resultToString(streamlineResult) : streamlineLog);
                vulkan::shutdownStreamline();
                SDL_UnloadObject(deviceImpl->vulkanLoaderHandle);
                deviceImpl->vulkanLoaderHandle = nullptr;
                streamlineVkGetInstanceProcAddr = nullptr;
            }
        } else {
            spdlog::warn(
                "SDL_LoadObject({}) failed: {}; retrying without Streamline.",
                vulkanLibraryName,
                SDL_GetError());
        }
        tStreamlinePreMs = elapsedMs(tSlPre);
    }
    const auto tInstanceStart = CreateClock::now();

    if (streamlineVkGetInstanceProcAddr == nullptr) {
        if (!acquireSdlVulkanLibrary()) {
            spdlog::error("SDL_Vulkan_LoadLibrary failed: {}", SDL_GetError());
            return makeError(Error::Unsupported);
        }
        deviceImpl->sdlVulkanLoaded = true;
    }

    VkResult vkResult = VK_SUCCESS;
    if (streamlineVkGetInstanceProcAddr != nullptr) {
        volkInitializeCustom(streamlineVkGetInstanceProcAddr);
    } else {
        vkResult = volkInitialize();
        if (vkResult != VK_SUCCESS) {
            spdlog::error("volkInitialize failed with VkResult {}", static_cast<int>(vkResult));
            return std::unexpected(resultFromVk(vkResult).error());
        }
    }

    deviceImpl->getInstanceProcAddr = vkGetInstanceProcAddr;
    Uint32 sdlExtensionCount = 0;
    const char* const* sdlExtensions = SDL_Vulkan_GetInstanceExtensions(&sdlExtensionCount);
    if (sdlExtensions == nullptr || sdlExtensionCount == 0) {
        spdlog::error("SDL_Vulkan_GetInstanceExtensions failed: {}", SDL_GetError());
        return makeError(Error::Unsupported);
    }

    std::vector<const char*> instanceExtensions;
    instanceExtensions.reserve(sdlExtensionCount + 1);
    for (Uint32 index = 0; index < sdlExtensionCount; ++index) {
        instanceExtensions.push_back(sdlExtensions[index]);
    }

    const std::vector<VkExtensionProperties> availableExtensions = enumerateInstanceExtensions();
    if (hasName(availableExtensions, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME) &&
        std::none_of(instanceExtensions.begin(), instanceExtensions.end(), [](const char* name) {
            return std::strcmp(name, VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME) == 0;
        })) {
        instanceExtensions.push_back(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
    }
    const bool debugUtilsAvailable = hasName(availableExtensions, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (debugUtilsAvailable) {
        instanceExtensions.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
        deviceImpl->debugUtilsEnabled = true;
    }

    std::string toolingError;
    if (!vulkan::toolingHooks().instanceExtensions(instanceExtensions, kVulkanAPIVersion,
            desc.enableValidation || desc.enableSynchronizationValidation || vulkanOptions.shaderPrintf != nullptr, toolingError)) {
        spdlog::error("[Vulkan tooling] {}", toolingError);
        return makeError(Error::Unsupported);
    }
    std::vector<const char*> instanceLayers;
    const std::vector<VkLayerProperties> availableLayers = enumerateInstanceLayers();
    const bool validationRequested = desc.enableValidation || desc.enableSynchronizationValidation || vulkanOptions.shaderPrintf != nullptr;
    if (vulkanOptions.shaderPrintf) {
        auto& printf = *vulkanOptions.shaderPrintf;
        for (const auto& layer : availableLayers) {
            if (std::strcmp(layer.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
                printf.layerDiscovered = true;
                printf.layerSpecVersion = layer.specVersion;
                printf.layerImplementationVersion = layer.implementationVersion;
            }
        }
        if (!printf.valid() || !printf.layerDiscovered || !debugUtilsAvailable) {
            spdlog::error("Shader Printf requires a valid buffer budget, Khronos validation and debug utils.");
            return makeError(Error::Unsupported);
        }
        if (!printf.options().settingsViaFile) {
            uint32_t count = 0;
            vkEnumerateInstanceExtensionProperties("VK_LAYER_KHRONOS_validation", &count, nullptr);
            std::vector<VkExtensionProperties> layerExtensions(count);
            if (vkEnumerateInstanceExtensionProperties("VK_LAYER_KHRONOS_validation", &count, layerExtensions.data()) != VK_SUCCESS ||
                (!hasName(layerExtensions, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME) &&
                 !hasName(availableExtensions, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME))) {
                spdlog::error("Shader Printf requires VK_EXT_layer_settings.");
                return makeError(Error::Unsupported);
            }
            instanceExtensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
        }
    }
    if (validationRequested && hasName(availableLayers, "VK_LAYER_KHRONOS_validation")) {
        instanceLayers.push_back("VK_LAYER_KHRONOS_validation");
        deviceImpl->validationEnabled = true;
    } else if (validationRequested) {
        spdlog::warn("Vulkan validation requested but VK_LAYER_KHRONOS_validation is not available.");
    }

    // Keep this mode explicit and fail closed; ShaderPrintf owns a different
    // validation configuration and cannot be combined with conformance checks.
    if (desc.enableSynchronizationValidation) {
        if (!deviceImpl->validationEnabled || !debugUtilsAvailable || vulkanOptions.shaderPrintf) {
            return makeError(Error::Unsupported);
        }
        uint32_t count = 0;
        if (vkEnumerateInstanceExtensionProperties("VK_LAYER_KHRONOS_validation", &count, nullptr) != VK_SUCCESS) {
            return makeError(Error::Unsupported);
        }
        std::vector<VkExtensionProperties> layerExtensions(count);
        if (vkEnumerateInstanceExtensionProperties("VK_LAYER_KHRONOS_validation", &count, layerExtensions.data()) != VK_SUCCESS ||
            (!hasName(layerExtensions, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME) &&
             !hasName(availableExtensions, VK_EXT_LAYER_SETTINGS_EXTENSION_NAME))) {
            return makeError(Error::Unsupported);
        }
        instanceExtensions.push_back(VK_EXT_LAYER_SETTINGS_EXTENSION_NAME);
    }
    const VkBool32 syncValidation = VK_TRUE;
    const VkLayerSettingEXT syncSetting{"VK_LAYER_KHRONOS_validation", "validate_sync",
        VK_LAYER_SETTING_TYPE_BOOL32_EXT, 1, &syncValidation};
    const VkLayerSettingsCreateInfoEXT syncSettings{VK_STRUCTURE_TYPE_LAYER_SETTINGS_CREATE_INFO_EXT,
        nullptr, 1, &syncSetting};

    VkApplicationInfo applicationInfo{
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = desc.applicationName,
        .applicationVersion = VK_MAKE_VERSION(0, 1, 0),
        .pEngineName = "Metallic",
        .engineVersion = VK_MAKE_VERSION(0, 1, 0),
        .apiVersion = kVulkanAPIVersion,
    };

    deviceImpl->debugContext = {desc.validationSink, vulkanOptions.shaderPrintf};
    VkDebugUtilsMessengerCreateInfoEXT earlyMessages{
        .sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT,
        .pNext = desc.enableSynchronizationValidation ? &syncSettings : vulkanOptions.shaderPrintf ? vulkanOptions.shaderPrintf->settings() : nullptr,
        .messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT,
        .messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT | VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT,
        .pfnUserCallback = debugCallback,
        .pUserData = &deviceImpl->debugContext,
    };
    if (vulkanOptions.shaderPrintf && vulkanOptions.shaderPrintf->options().subscribeInfo) {
        earlyMessages.messageSeverity |= VK_DEBUG_UTILS_MESSAGE_SEVERITY_INFO_BIT_EXT;
    }
    VkInstanceCreateInfo instanceInfo{
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pNext = desc.enableSynchronizationValidation || vulkanOptions.shaderPrintf || (validationRequested && debugUtilsAvailable && desc.validationSink.callback)
            ? &earlyMessages : nullptr,
        .pApplicationInfo = &applicationInfo,
        .enabledLayerCount = static_cast<uint32_t>(instanceLayers.size()),
        .ppEnabledLayerNames = instanceLayers.data(),
        .enabledExtensionCount = static_cast<uint32_t>(instanceExtensions.size()),
        .ppEnabledExtensionNames = instanceExtensions.data(),
    };

    vkResult = vkCreateInstance(&instanceInfo, nullptr, &deviceImpl->instance);
    if (vkResult != VK_SUCCESS) {
        return std::unexpected(resultFromVk(vkResult).error());
    }
    volkLoadInstanceOnly(deviceImpl->instance);
    volkLoadInstanceTable(&deviceImpl->instanceFunctions, deviceImpl->instance);

    if (deviceImpl->validationEnabled && debugUtilsAvailable) {
        deviceImpl->debugMessenger = createDebugMessenger(deviceImpl->instance, &deviceImpl->debugContext);
    }
    if (desc.enableSynchronizationValidation) {
        if (!deviceImpl->debugMessenger) { return makeError(Error::Unsupported); }
        deviceImpl->synchronizationValidationEnabled = true;
    }
    if (vulkanOptions.shaderPrintf) {
        vulkanOptions.shaderPrintf->instanceConfigured = true;
        vulkanOptions.shaderPrintf->messengerConfigured = deviceImpl->debugMessenger != VK_NULL_HANDLE;
        if (!vulkanOptions.shaderPrintf->messengerConfigured) { return makeError(Error::Unsupported); }
    }

    uint32_t physicalDeviceCount = 0;
    vkResult = vkEnumeratePhysicalDevices(deviceImpl->instance, &physicalDeviceCount, nullptr);
    if (vkResult != VK_SUCCESS || physicalDeviceCount == 0) {
        if (vkResult == VK_SUCCESS) {
            return makeError(Error::Unsupported);
        }
        return std::unexpected(resultFromVk(vkResult).error());
    }

    std::vector<VkPhysicalDevice> physicalDevices(physicalDeviceCount);
    vkEnumeratePhysicalDevices(deviceImpl->instance, &physicalDeviceCount, physicalDevices.data());

    const VulkanDeviceFeatureRequest requestedFeatures = VulkanDeviceFeatureRequest::from(desc, vulkanOptions, vulkan::toolingHooks().diagnosticsInitialized());
    VulkanPhysicalDeviceCandidate bestCandidate;
    VulkanDeviceFeatureSelection selectedFeatures;

    for (VkPhysicalDevice physicalDevice : physicalDevices) {
        VkPhysicalDeviceProperties properties{};
        vkGetPhysicalDeviceProperties(physicalDevice, &properties);
        if (properties.apiVersion < kVulkanAPIVersion) {
            continue;
        }

        VulkanExtensionSet extensions = queryDeviceExtensions(physicalDevice);
        if (!extensions.deviceAddressCommands) {
            spdlog::warn("Skipping Vulkan device '{}': VK_KHR_device_address_commands is unavailable.",
                properties.deviceName);
            continue;
        }
        if (!extensions.swapchain || !extensions.shaderObject) {
            continue;
        }

        VulkanDeviceFeatureProbe probe;
        probe.buildChain(extensions);
        vkGetPhysicalDeviceFeatures2(physicalDevice, &probe.features);
        vkGetPhysicalDeviceProperties2(physicalDevice, &probe.properties);
        if (vulkanOptions.shaderPrintf && (!probe.features.features.fragmentStoresAndAtomics ||
            !probe.features.features.vertexPipelineStoresAndAtomics ||
            !probe.vulkan12Features.vulkanMemoryModel || !probe.vulkan12Features.vulkanMemoryModelDeviceScope ||
            !probe.vulkan12Features.storageBuffer8BitAccess || !probe.vulkan12Features.shaderInt8 ||
            !probe.vulkan11Features.storageBuffer16BitAccess)) { continue; }
        if (probe.vulkan12Features.bufferDeviceAddress != VK_TRUE ||
            probe.deviceAddressCommandsFeatures.deviceAddressCommands != VK_TRUE) {
            spdlog::warn("Skipping Vulkan device '{}': deviceAddressCommands and bufferDeviceAddress must be supported.",
                properties.deviceName);
            continue;
        }
        if (!probe.supportsRequiredCoreFeatures() ||
            probe.shaderObjectFeatures.shaderObject != VK_TRUE) {
            continue;
        }

        uint32_t queueFamilyCount = 0;
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, nullptr);
        std::vector<VkQueueFamilyProperties> queueFamilies(queueFamilyCount);
        vkGetPhysicalDeviceQueueFamilyProperties(physicalDevice, &queueFamilyCount, queueFamilies.data());

        uint32_t graphicsFamily = UINT32_MAX;
        uint32_t computeFamily = UINT32_MAX;
        for (uint32_t queueIndex = 0; queueIndex < queueFamilyCount; ++queueIndex) {
            const VkQueueFlags queueFlags = queueFamilies[queueIndex].queueFlags;
            if ((queueFlags & VK_QUEUE_GRAPHICS_BIT) != 0) {
                if (graphicsFamily == UINT32_MAX) {
                    graphicsFamily = queueIndex;
                }
                if ((queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                    graphicsFamily = queueIndex;
                    computeFamily = queueIndex;
                    break;
                }
            }
        }

        if (desc.enableAsyncCompute) {
            for (uint32_t queueIndex = 0; queueIndex < queueFamilyCount; ++queueIndex) {
                const VkQueueFlags flags = queueFamilies[queueIndex].queueFlags;
                if (queueFamilies[queueIndex].queueCount != 0 &&
                    (flags & VK_QUEUE_COMPUTE_BIT) != 0 && (flags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                    computeFamily = queueIndex;
                    break;
                }
            }
        }
        if (computeFamily == UINT32_MAX) {
            for (uint32_t queueIndex = 0; queueIndex < queueFamilyCount; ++queueIndex) {
                if ((queueFamilies[queueIndex].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0) {
                    computeFamily = queueIndex;
                    break;
                }
            }
        }
        if (graphicsFamily == UINT32_MAX || computeFamily == UINT32_MAX) {
            continue;
        }

        uint32_t copyFamily = UINT32_MAX;
        for (uint32_t queueIndex = 0; queueIndex < queueFamilyCount; ++queueIndex) {
            const VkQueueFlags flags = queueFamilies[queueIndex].queueFlags;
            if ((flags & VK_QUEUE_TRANSFER_BIT) != 0 &&
                (flags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) == 0) {
                copyFamily = queueIndex;
                break;
            }
        }
        if (copyFamily == UINT32_MAX) {
            for (uint32_t queueIndex = 0; queueIndex < queueFamilyCount; ++queueIndex) {
                const VkQueueFlags flags = queueFamilies[queueIndex].queueFlags;
                if ((flags & VK_QUEUE_TRANSFER_BIT) != 0 && (flags & VK_QUEUE_GRAPHICS_BIT) == 0) {
                    copyFamily = queueIndex;
                    break;
                }
            }
        }
        if (copyFamily == UINT32_MAX) {
            for (uint32_t queueIndex = 0; queueIndex < queueFamilyCount; ++queueIndex) {
                if ((queueFamilies[queueIndex].queueFlags & VK_QUEUE_TRANSFER_BIT) != 0) {
                    copyFamily = queueIndex;
                    break;
                }
            }
        }

        const VulkanDeviceFeatureSelection featureSelection = VulkanDeviceFeatureSelection::select(
            requestedFeatures, extensions, probe,
            requestedFeatures.bindlessDescriptorHeap && extensions.descriptorHeap &&
                probe.descriptorHeapFeatures.descriptorHeap == VK_TRUE &&
                DescriptorHeapWriter::hasUsableProperties(physicalDevice));
        const int32_t featureScore =
            featureSelection.score(requestedFeatures);
        if (featureScore > bestCandidate.featureScore) {
            bestCandidate = VulkanPhysicalDeviceCandidate{
                .physicalDevice = physicalDevice,
                .graphicsFamily = graphicsFamily,
                .computeFamily = computeFamily,
                .copyFamily = copyFamily,
                .features = featureSelection,
                .featureScore = featureScore,
            };
        }
        if (featureSelection.matches(requestedFeatures) &&
            (!requestedFeatures.streamline || featureSelection.streamline)) {
            deviceImpl->physicalDevice = physicalDevice;
            deviceImpl->graphicsFamily = graphicsFamily;
            deviceImpl->computeFamily = computeFamily;
            deviceImpl->copyFamily = copyFamily;
            selectedFeatures = featureSelection;
            break;
        }
    }

    if (deviceImpl->physicalDevice == VK_NULL_HANDLE && bestCandidate.physicalDevice != VK_NULL_HANDLE) {
        deviceImpl->physicalDevice = bestCandidate.physicalDevice;
        deviceImpl->graphicsFamily = bestCandidate.graphicsFamily;
        deviceImpl->computeFamily = bestCandidate.computeFamily;
        deviceImpl->copyFamily = bestCandidate.copyFamily;
        selectedFeatures = bestCandidate.features;
    }

    if (deviceImpl->physicalDevice == VK_NULL_HANDLE) {
        spdlog::error(
            "No suitable Vulkan device: required core features, graphics/compute queues, "
            "VK_KHR_swapchain, VK_EXT_shader_object with shaderObject=true, and "
            "VK_KHR_device_address_commands with deviceAddressCommands=true and bufferDeviceAddress=true are required.");
        return makeError(Error::Unsupported);
    }

    deviceImpl->physicalProperties = vulkan::queryDeviceProperties(
        deviceImpl->physicalDevice, selectedFeatures, deviceImpl->instanceFunctions.vkGetPhysicalDeviceProperties2);

    uint32_t selectedQueueFamilyCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(
        deviceImpl->physicalDevice,
        &selectedQueueFamilyCount,
        nullptr);
    std::vector<VkQueueFamilyProperties> selectedQueueFamilies(selectedQueueFamilyCount);
    vkGetPhysicalDeviceQueueFamilyProperties(
        deviceImpl->physicalDevice,
        &selectedQueueFamilyCount,
        selectedQueueFamilies.data());

    deviceImpl->computeQueueIndex = desc.enableAsyncCompute &&
        deviceImpl->computeFamily == deviceImpl->graphicsFamily &&
        selectedQueueFamilies[deviceImpl->computeFamily].queueCount > 1 ? 1u : 0u;
    deviceImpl->copyQueueIndex = UINT32_MAX;
    if (deviceImpl->copyFamily < selectedQueueFamilies.size()) {
        const bool copyUsesExistingQueue =
            deviceImpl->copyFamily == deviceImpl->graphicsFamily ||
            deviceImpl->copyFamily == deviceImpl->computeFamily;
        if (!copyUsesExistingQueue) {
            deviceImpl->copyQueueIndex = 0;
        } else {
            const uint32_t used = deviceImpl->copyFamily == deviceImpl->computeFamily
                ? deviceImpl->computeQueueIndex + 1u : 1u;
            if (selectedQueueFamilies[deviceImpl->copyFamily].queueCount > used) { deviceImpl->copyQueueIndex = used; }
        }
    }

    struct QueueFamilyRequest {
        uint32_t family = UINT32_MAX;
        uint32_t count = 0;
    };
    std::vector<QueueFamilyRequest> queueRequests;
    const auto requestQueues = [&queueRequests](uint32_t family, uint32_t count) {
        const auto found = std::find_if(
            queueRequests.begin(),
            queueRequests.end(),
            [family](const QueueFamilyRequest& request) { return request.family == family; });
        if (found == queueRequests.end()) {
            queueRequests.push_back(QueueFamilyRequest{.family = family, .count = count});
        } else {
            found->count = std::max(found->count, count);
        }
    };
    requestQueues(deviceImpl->graphicsFamily, 1);
    requestQueues(deviceImpl->computeFamily, deviceImpl->computeQueueIndex + 1u);
    if (deviceImpl->copyQueueIndex != UINT32_MAX) {
        requestQueues(deviceImpl->copyFamily, deviceImpl->copyQueueIndex + 1);
    }

    const std::array<float, 3> queuePriorities{1.0f, 1.0f, 1.0f};
    std::vector<VkDeviceQueueCreateInfo> queueInfos;
    queueInfos.reserve(queueRequests.size());
    for (const QueueFamilyRequest& request : queueRequests) {
        queueInfos.push_back({
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = request.family,
            .queueCount = request.count,
            .pQueuePriorities = queuePriorities.data(),
        });
    }

    VulkanEnabledFeatureChain enabledFeatureChain(selectedFeatures);
    const bool captureInjected = selectedFeatures.aftermath && vulkan::toolingHooks().captureInjected();
    const auto checkpoints = vulkan::selectAftermathCheckpoints(selectedFeatures.aftermath, captureInjected,
        std::getenv("METALLIC_AFTERMATH_AUTOMATIC_CHECKPOINTS"));
    configureAftermathDiagnostics(enabledFeatureChain, checkpoints);
    if (vulkanOptions.shaderPrintf) {
        enabledFeatureChain.features.features.fragmentStoresAndAtomics = VK_TRUE;
        enabledFeatureChain.features.features.vertexPipelineStoresAndAtomics = VK_TRUE;
        enabledFeatureChain.vulkan12Features.vulkanMemoryModel = VK_TRUE;
        enabledFeatureChain.vulkan12Features.vulkanMemoryModelDeviceScope = VK_TRUE;
        enabledFeatureChain.vulkan12Features.storageBuffer8BitAccess = VK_TRUE;
        enabledFeatureChain.vulkan12Features.shaderInt8 = VK_TRUE;
        enabledFeatureChain.vulkan11Features.storageBuffer16BitAccess = VK_TRUE;
    }
    std::vector<const char*> deviceExtensions = enabledDeviceExtensions(selectedFeatures);
    const VulkanExtensionSet selectedDeviceExtensions = queryDeviceExtensions(deviceImpl->physicalDevice);
    deviceImpl->hdrMetadataExtension = selectedDeviceExtensions.has(VK_EXT_HDR_METADATA_EXTENSION_NAME);
    if (deviceImpl->hdrMetadataExtension) { deviceExtensions.push_back(VK_EXT_HDR_METADATA_EXTENSION_NAME); }
    deviceImpl->memoryBudgetExtension = selectedDeviceExtensions.has(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    if (deviceImpl->memoryBudgetExtension && std::none_of(deviceExtensions.begin(), deviceExtensions.end(), [](const char* name) {
            return std::strcmp(name, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0;
        })) {
        deviceExtensions.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    }
    vkGetPhysicalDeviceMemoryProperties(deviceImpl->physicalDevice, &deviceImpl->memoryProperties);
    deviceImpl->memoryBudgetState->policy = desc.memoryBudget;
#if defined(VK_NV_low_latency2) && defined(VK_KHR_present_id)
    // Streamline's Reflex plugin can inject low_latency2 into vkCreateDevice.
    // Supply its present-id dependency when the adapter exposes that extension.
    if (deviceImpl->streamlineInitialized && selectedDeviceExtensions.has(VK_NV_LOW_LATENCY_2_EXTENSION_NAME)) {
        if (selectedDeviceExtensions.has(VK_KHR_PRESENT_ID_EXTENSION_NAME)) {
            deviceExtensions.push_back(VK_KHR_PRESENT_ID_EXTENSION_NAME);
        }
#ifdef VK_KHR_present_id2
        else if (selectedDeviceExtensions.has(VK_KHR_PRESENT_ID_2_EXTENSION_NAME)) {
            deviceExtensions.push_back(VK_KHR_PRESENT_ID_2_EXTENSION_NAME);
        }
#endif
    }
#endif
    // Calibration is optional; never reject a GPU just because it lacks it.
    const bool calibratedTimestamps = selectedDeviceExtensions.has(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
    if (calibratedTimestamps) {
        deviceExtensions.push_back(VK_EXT_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
    }
    const void* deviceCreateNext = &enabledFeatureChain.features;
#if defined(VK_KHR_pipeline_binary)
    VkPhysicalDevicePipelineBinaryFeaturesKHR pipelineBinaryFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_FEATURES_KHR,
    };
    VkDevicePipelineBinaryInternalCacheControlKHR internalCacheControl{
        .sType = VK_STRUCTURE_TYPE_DEVICE_PIPELINE_BINARY_INTERNAL_CACHE_CONTROL_KHR,
    };
    const char* pipelineBinaryValue = std::getenv("METALLIC_VK_PIPELINE_BINARY");
    const bool enablePipelineBinary = desc.enablePipelineBinary || diagnoseInternalPipelineCache ||
        (pipelineBinaryValue != nullptr && std::strcmp(pipelineBinaryValue, "1") == 0);
    if (enablePipelineBinary) {
        const VulkanExtensionSet extensions = queryDeviceExtensions(deviceImpl->physicalDevice);
        if (!extensions.has(VK_KHR_PIPELINE_BINARY_EXTENSION_NAME)) {
            spdlog::error("Internal pipeline cache diagnostic requires VK_KHR_pipeline_binary.");
            return makeError(Error::Unsupported);
        }

        VkPhysicalDeviceFeatures2 binaryFeatureProbe{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            .pNext = &pipelineBinaryFeatures,
        };
        vkGetPhysicalDeviceFeatures2(deviceImpl->physicalDevice, &binaryFeatureProbe);
        VkPhysicalDevicePipelineBinaryPropertiesKHR pipelineBinaryProperties{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_BINARY_PROPERTIES_KHR,
        };
        VkPhysicalDeviceProperties2 binaryPropertyProbe{
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            .pNext = &pipelineBinaryProperties,
        };
        vkGetPhysicalDeviceProperties2(deviceImpl->physicalDevice, &binaryPropertyProbe);
        if (pipelineBinaryFeatures.pipelineBinaries != VK_TRUE ||
            (diagnoseInternalPipelineCache && pipelineBinaryProperties.pipelineBinaryInternalCacheControl != VK_TRUE)) {
            spdlog::error(
                "Internal pipeline cache diagnostic unsupported: pipelineBinaries={}, cacheControl={}.",
                pipelineBinaryFeatures.pipelineBinaries,
                pipelineBinaryProperties.pipelineBinaryInternalCacheControl);
            return makeError(Error::Unsupported);
        }

        // Keep the extension and feature chain identical in both diagnostic modes.
        // Only the cache-control value changes; an unset environment keeps the default path.
        deviceExtensions.push_back(VK_KHR_PIPELINE_BINARY_EXTENSION_NAME);
        pipelineBinaryFeatures.pNext = &enabledFeatureChain.features;
        deviceCreateNext = &pipelineBinaryFeatures;
        if (diagnoseInternalPipelineCache) {
            internalCacheControl.pNext = &pipelineBinaryFeatures;
            internalCacheControl.disableInternalCache = disableInternalPipelineCache ? VK_TRUE : VK_FALSE;
            deviceCreateNext = &internalCacheControl;
        }
        deviceImpl->pipelineBinaryEnabled = true;
        spdlog::info(
            "Internal pipeline cache diagnostic: mode={}, internalCache={}, cacheControl={}.",
            diagnoseInternalPipelineCache ? internalPipelineCacheMode : "default",
            pipelineBinaryProperties.pipelineBinaryInternalCache,
            pipelineBinaryProperties.pipelineBinaryInternalCacheControl);
    }
#else
    if (diagnoseInternalPipelineCache) {
        spdlog::error("Internal pipeline cache diagnostic requires headers with VK_KHR_pipeline_binary.");
        return makeError(Error::Unsupported);
    }
#endif
    // Opt-in compiler resource diagnostics; normal devices/pipelines are unchanged.
    VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR executableFeatures{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR,
    };
    const char* executableStats = std::getenv("METALLIC_VK_PIPELINE_STATISTICS");
    if (const char* directory = std::getenv("METALLIC_VK_PIPELINE_EXECUTABLE_DIRECTORY"); directory != nullptr && directory[0] != '\0') {
        deviceImpl->pipelineExecutableDirectory = directory;
    }
    if (!deviceImpl->pipelineExecutableDirectory.empty() || (executableStats != nullptr && std::strcmp(executableStats, "1") == 0)) {
        if (selectedDeviceExtensions.has(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME)) {
            VkPhysicalDeviceFeatures2 probe{.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &executableFeatures};
            vkGetPhysicalDeviceFeatures2(deviceImpl->physicalDevice, &probe);
            if (executableFeatures.pipelineExecutableInfo) {
                deviceExtensions.push_back(VK_KHR_PIPELINE_EXECUTABLE_PROPERTIES_EXTENSION_NAME);
                executableFeatures.pNext = const_cast<void*>(deviceCreateNext);
                deviceCreateNext = &executableFeatures;
                deviceImpl->pipelineExecutableStatistics = true;
            }
        }
        spdlog::info("[PipelineStatistics] enabled={}", deviceImpl->pipelineExecutableStatistics);
    }
    if (!vulkan::toolingHooks().deviceExtensions(deviceImpl->instance, deviceImpl->physicalDevice, deviceExtensions, toolingError)) {
        spdlog::error("[Vulkan tooling] {}", toolingError);
        return makeError(Error::Unsupported);
    }
    VkDeviceCreateInfo deviceInfo{
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .pNext = deviceCreateNext,
        .queueCreateInfoCount = static_cast<uint32_t>(queueInfos.size()),
        .pQueueCreateInfos = queueInfos.data(),
        .enabledExtensionCount = static_cast<uint32_t>(deviceExtensions.size()),
        .ppEnabledExtensionNames = deviceExtensions.data(),
    };

    tInstanceMs = elapsedMs(tInstanceStart);
    const auto tVkDeviceStart = CreateClock::now();
    vkResult = vkCreateDevice(deviceImpl->physicalDevice, &deviceInfo, nullptr, &deviceImpl->device);
    if (vkResult != VK_SUCCESS) {
        return std::unexpected(resultFromVk(vkResult).error());
    }

    volkLoadDeviceTable(&deviceImpl->functions, deviceImpl->device);
    if (checkpoints == vulkan::AftermathCheckpoints::Explicit) {
        deviceImpl->cmdSetCheckpoint = deviceImpl->functions.vkCmdSetCheckpointNV;
        if (!deviceImpl->cmdSetCheckpoint) {
            spdlog::error("[Vulkan] Aftermath requires vkCmdSetCheckpointNV during Nsight Graphics injection");
            return makeError(Error::Unsupported);
        }
    }
    tVkDeviceMs = elapsedMs(tVkDeviceStart);
    const auto tPostVkDeviceStart = CreateClock::now();
    if (vulkanOptions.shaderPrintf) { vulkanOptions.shaderPrintf->deviceConfigured = true; }

    const auto& selectedProperties = deviceImpl->physicalProperties.core;
    if (calibratedTimestamps) {
        const auto getDomains = reinterpret_cast<PFN_vkGetPhysicalDeviceCalibrateableTimeDomainsEXT>(
            vkGetInstanceProcAddr(deviceImpl->instance, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT"));
        deviceImpl->getCalibratedTimestamps = reinterpret_cast<PFN_vkGetCalibratedTimestampsEXT>(
            vkGetDeviceProcAddr(deviceImpl->device, "vkGetCalibratedTimestampsEXT"));
        uint32_t count = 0;
        if (getDomains != nullptr && getDomains(deviceImpl->physicalDevice, &count, nullptr) == VK_SUCCESS) {
            std::vector<VkTimeDomainEXT> domains(count);
            if (getDomains(deviceImpl->physicalDevice, &count, domains.data()) == VK_SUCCESS) {
#if defined(_WIN32)
                constexpr auto hostDomain = VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_EXT;
#elif defined(__linux__)
                constexpr auto hostDomain = VK_TIME_DOMAIN_CLOCK_MONOTONIC_RAW_EXT;
#else
                constexpr auto hostDomain = VK_TIME_DOMAIN_DEVICE_EXT;
#endif
                if (std::find(domains.begin(), domains.end(), hostDomain) != domains.end()) {
                    deviceImpl->calibrationHostDomain = hostDomain;
                }
            }
        }
    }
    deviceImpl->pipelineCacheFileIdentity.backendTag = kVulkanPipelineCacheBackendTag;
    std::memcpy(
        deviceImpl->pipelineCacheFileIdentity.compatibilityKey.data() + 0,
        &selectedProperties.vendorID,
        sizeof(selectedProperties.vendorID));
    std::memcpy(
        deviceImpl->pipelineCacheFileIdentity.compatibilityKey.data() + 4,
        &selectedProperties.deviceID,
        sizeof(selectedProperties.deviceID));
    std::memcpy(
        deviceImpl->pipelineCacheFileIdentity.compatibilityKey.data() + 8,
        &selectedProperties.driverVersion,
        sizeof(selectedProperties.driverVersion));
    std::memcpy(
        deviceImpl->pipelineCacheFileIdentity.compatibilityKey.data() + 12,
        &selectedProperties.apiVersion,
        sizeof(selectedProperties.apiVersion));
    std::memcpy(
        deviceImpl->pipelineCacheFileIdentity.compatibilityKey.data() + 16,
        selectedProperties.pipelineCacheUUID,
        VK_UUID_SIZE);
    deviceImpl->capabilities.timestampPeriodNanoseconds =
        static_cast<double>(selectedProperties.limits.timestampPeriod);
    deviceImpl->capabilities.timestampQueries =
        deviceImpl->graphicsFamily < selectedQueueFamilies.size() &&
        selectedQueueFamilies[deviceImpl->graphicsFamily].timestampValidBits != 0 &&
        deviceImpl->capabilities.timestampPeriodNanoseconds > 0.0;
    deviceImpl->capabilities.bufferCopyOffsetAlignment =
        std::max<uint64_t>(selectedProperties.limits.optimalBufferCopyOffsetAlignment, 1);
    deviceImpl->capabilities.textureUploadBufferOffsetAlignment =
        std::max<uint64_t>(selectedProperties.limits.optimalBufferCopyOffsetAlignment, 1);
    deviceImpl->capabilities.textureUploadRowPitchAlignment =
        std::max<uint64_t>(selectedProperties.limits.optimalBufferCopyRowPitchAlignment, 1);
    deviceImpl->capabilities.textureUploadSlicePitchAlignment =
        std::max<uint64_t>(selectedProperties.limits.optimalBufferCopyRowPitchAlignment, 1);
    deviceImpl->capabilities.constantBufferOffsetAlignment =
        std::max<uint64_t>(selectedProperties.limits.minUniformBufferOffsetAlignment, 1);

    if (selectedFeatures.bindlessDescriptorHeap) {
        vkResult = deviceImpl->descriptorHeapWriter.initialize(deviceImpl->physicalProperties.descriptorHeap, deviceImpl->device, deviceImpl->functions);
        if (vkResult != VK_SUCCESS) {
            return std::unexpected(resultFromVk(vkResult).error());
        }

        const VkDeviceSize resourceShaderStride = deviceImpl->descriptorHeapWriter.resourceDescriptorStride();
        const VkDeviceSize samplerShaderStride = deviceImpl->descriptorHeapWriter.samplerDescriptorSize();
        if (resourceShaderStride > std::numeric_limits<int32_t>::max() ||
            samplerShaderStride > std::numeric_limits<int32_t>::max()) {
            spdlog::error("Vulkan descriptor heap strides exceed Slang's compiler option range.");
            return makeError(Error::Unsupported);
        }
        // TO-REMOVE(VVL payload-size): emit literal strides in Slang while VVL
        // miscalculates task/mesh payloads with unresolved opaque-size queries.
        setSlangDescriptorHeapShaderStrides({static_cast<uint32_t>(resourceShaderStride),
            static_cast<uint32_t>(samplerShaderStride)});

        const VkDeviceSize samplerCapacityBytes =
            deviceImpl->descriptorHeapWriter.maxSamplerHeapSize() >
                deviceImpl->descriptorHeapWriter.minSamplerHeapReservedRange()
            ? deviceImpl->descriptorHeapWriter.maxSamplerHeapSize() -
                deviceImpl->descriptorHeapWriter.minSamplerHeapReservedRange()
            : 0;
        const VkDeviceSize resourceCapacityBytes =
            deviceImpl->descriptorHeapWriter.maxResourceHeapSize() >
                deviceImpl->descriptorHeapWriter.minResourceHeapReservedRange()
            ? deviceImpl->descriptorHeapWriter.maxResourceHeapSize() -
                deviceImpl->descriptorHeapWriter.minResourceHeapReservedRange()
            : 0;

        deviceImpl->capabilities.bindlessDescriptorHeap = true;
        deviceImpl->capabilities.maxBindlessSamplers = capacityFromBytes(
            samplerCapacityBytes,
            deviceImpl->descriptorHeapWriter.samplerDescriptorSize());
        deviceImpl->capabilities.maxBindlessSampledImages = capacityFromBytes(
            resourceCapacityBytes,
            deviceImpl->descriptorHeapWriter.resourceDescriptorStride());
        deviceImpl->capabilities.maxBindlessBuffers = capacityFromBytes(
            resourceCapacityBytes,
            deviceImpl->descriptorHeapWriter.resourceDescriptorStride());
        deviceImpl->bindlessDescriptorHeapEnabled = true;
    }
    selectedFeatures.publish(deviceImpl->capabilities, deviceImpl->vulkanCapabilities);
    deviceImpl->capabilities.maxDrawIndirectCount = selectedFeatures.multiDrawIndirect
        ? selectedProperties.limits.maxDrawIndirectCount : 1u;
#ifdef VK_EXT_ray_tracing_invocation_reorder
    deviceImpl->capabilities.rayTracingInvocationReorderReorderingHint = selectedFeatures.rayTracingInvocationReorder &&
        deviceImpl->physicalProperties.rayTracingInvocationReorder.rayTracingInvocationReorderReorderingHint ==
            VK_RAY_TRACING_INVOCATION_REORDER_MODE_REORDER_EXT;
#endif
    deviceImpl->capabilities.memoryDecompression = selectedFeatures.memoryDecompression && deviceImpl->functions.vkCmdDecompressMemoryEXT != nullptr;
    deviceImpl->shaderUntypedPointersEnabled = selectedFeatures.shaderUntypedPointers;
    deviceImpl->shaderFloat16Enabled = selectedFeatures.shaderFloat16;
    deviceImpl->shaderInt16Enabled = selectedFeatures.shaderInt16;
    deviceImpl->shaderInt64Enabled = selectedFeatures.shaderInt64;
    deviceImpl->vulkanMemoryModelEnabled = enabledFeatureChain.vulkan12Features.vulkanMemoryModel == VK_TRUE;
    deviceImpl->vulkanMemoryModelDeviceScopeEnabled =
        enabledFeatureChain.vulkan12Features.vulkanMemoryModelDeviceScope == VK_TRUE;
    deviceImpl->rayTracingPipelineEnabled = selectedFeatures.rayTracingPipeline;
    deviceImpl->capabilities.subPixelPrecisionBits = selectedProperties.limits.subPixelPrecisionBits;
    deviceImpl->bufferDeviceAddressEnabled = selectedFeatures.usesBufferDeviceAddress();

    if (deviceImpl->debugUtilsEnabled) {
        deviceImpl->setDebugUtilsObjectName = reinterpret_cast<PFN_vkSetDebugUtilsObjectNameEXT>(
            vkGetDeviceProcAddr(deviceImpl->device, "vkSetDebugUtilsObjectNameEXT"));
        deviceImpl->cmdBeginDebugUtilsLabel = reinterpret_cast<PFN_vkCmdBeginDebugUtilsLabelEXT>(
            vkGetDeviceProcAddr(deviceImpl->device, "vkCmdBeginDebugUtilsLabelEXT"));
        deviceImpl->cmdEndDebugUtilsLabel = reinterpret_cast<PFN_vkCmdEndDebugUtilsLabelEXT>(
            vkGetDeviceProcAddr(deviceImpl->device, "vkCmdEndDebugUtilsLabelEXT"));
    }

    VmaAllocatorCreateInfo allocatorInfo{};
    allocatorInfo.physicalDevice = deviceImpl->physicalDevice;
    allocatorInfo.device = deviceImpl->device;
    allocatorInfo.instance = deviceImpl->instance;
    allocatorInfo.vulkanApiVersion = kVulkanAPIVersion;
    // Vulkan 1.4 exposes usage2; tell VMA to inspect it instead of legacy usage.
    allocatorInfo.flags |= VMA_ALLOCATOR_CREATE_KHR_MAINTENANCE5_BIT;
    if (deviceImpl->memoryBudgetExtension) { allocatorInfo.flags |= VMA_ALLOCATOR_CREATE_EXT_MEMORY_BUDGET_BIT; }
    if (deviceImpl->bufferDeviceAddressEnabled) {
        allocatorInfo.flags |= VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    }
    VmaVulkanFunctions vulkanFunctions{};
    vkResult = vmaImportVulkanFunctionsFromVolk(&allocatorInfo, &vulkanFunctions);
    if (vkResult != VK_SUCCESS) {
        return std::unexpected(resultFromVk(vkResult).error());
    }
    allocatorInfo.pVulkanFunctions = &vulkanFunctions;
    vkResult = vmaCreateAllocator(&allocatorInfo, &deviceImpl->allocator);
    if (vkResult != VK_SUCCESS) {
        return std::unexpected(resultFromVk(vkResult).error());
    }

    VkQueue graphicsQueue = VK_NULL_HANDLE;
    deviceImpl->functions.vkGetDeviceQueue(deviceImpl->device, deviceImpl->graphicsFamily, 0, &graphicsQueue);
    deviceImpl->capabilities.sparseBuffers &=
        (selectedQueueFamilies[deviceImpl->graphicsFamily].queueFlags & VK_QUEUE_SPARSE_BINDING_BIT) != 0;
    deviceImpl->addQueue(
        graphicsQueue,
        deviceImpl->graphicsFamily,
        selectedQueueFamilies[deviceImpl->graphicsFamily].queueFlags,
        selectedQueueFamilies[deviceImpl->graphicsFamily].timestampValidBits,
        QueueType::Graphics);

    VkQueue computeQueue = VK_NULL_HANDLE;
    deviceImpl->functions.vkGetDeviceQueue(deviceImpl->device, deviceImpl->computeFamily, deviceImpl->computeQueueIndex, &computeQueue);
    deviceImpl->capabilities.independentComputeQueue = computeQueue != graphicsQueue;
    if (deviceImpl->capabilities.independentComputeQueue) {
        spdlog::info("[Vulkan] Independent compute queue enabled: graphics family {}, compute family {} index {}",
            deviceImpl->graphicsFamily, deviceImpl->computeFamily, deviceImpl->computeQueueIndex);
    }
    deviceImpl->addQueue(
        computeQueue,
        deviceImpl->computeFamily,
        selectedQueueFamilies[deviceImpl->computeFamily].queueFlags,
        selectedQueueFamilies[deviceImpl->computeFamily].timestampValidBits,
        QueueType::Compute);

    if (deviceImpl->copyQueueIndex != UINT32_MAX) {
        VkQueue copyQueue = VK_NULL_HANDLE;
        deviceImpl->functions.vkGetDeviceQueue(
            deviceImpl->device,
            deviceImpl->copyFamily,
            deviceImpl->copyQueueIndex,
            &copyQueue);
        if (copyQueue != VK_NULL_HANDLE && copyQueue != graphicsQueue && copyQueue != computeQueue) {
            deviceImpl->addQueue(
                copyQueue,
                deviceImpl->copyFamily,
                selectedQueueFamilies[deviceImpl->copyFamily].queueFlags,
                selectedQueueFamilies[deviceImpl->copyFamily].timestampValidBits,
                QueueType::Copy);
            deviceImpl->capabilities.independentCopyQueue = true;
        } else {
            deviceImpl->copyQueueIndex = UINT32_MAX;
        }
    }

    tPostVkDeviceMs = elapsedMs(tPostVkDeviceStart);
    if (deviceImpl->streamlineInitialized && selectedFeatures.streamline) {
        const auto tSlPost = CreateClock::now();
        std::string streamlineLog;
        Result<> streamlineResult = setStreamlineVulkanDevice(
            vulkan::NativeDevice{
                .functions = &deviceImpl->functions,
                .instanceFunctions = &deviceImpl->instanceFunctions,
                .properties = &deviceImpl->physicalProperties,
                .getInstanceProcAddr = deviceImpl->getInstanceProcAddr,
                .instance = deviceImpl->instance,
                .physicalDevice = deviceImpl->physicalDevice,
                .device = deviceImpl->device,
                .apiVersion = kVulkanAPIVersion,
                .descriptorHeapEnabled = deviceImpl->bindlessDescriptorHeapEnabled,
            },
            vulkan::NativeQueue{
                .queue = graphicsQueue,
                .familyIndex = deviceImpl->graphicsFamily,
            },
            vulkan::NativeQueue{
                .queue = computeQueue,
                .familyIndex = deviceImpl->computeFamily,
            },
            streamlineLog);
        if (streamlineResult) {
            deviceImpl->vulkanCapabilities.streamline = true;
            deviceImpl->vulkanCapabilities.streamlineDlssSr = vulkan::streamlineDlssSrSupported();
            deviceImpl->vulkanCapabilities.streamlineDlssRr = vulkan::streamlineDlssRrSupported();
            if (!deviceImpl->vulkanCapabilities.streamlineDlssSr && !streamlineLog.empty()) {
                spdlog::warn("NVIDIA Streamline DLSS-SR unsupported: {}", streamlineLog);
            }
            if (!deviceImpl->vulkanCapabilities.streamlineDlssRr && !streamlineLog.empty()) {
                spdlog::warn("NVIDIA Streamline DLSS-RR unsupported: {}", streamlineLog);
            }
        } else {
            spdlog::error(
                "NVIDIA Streamline Vulkan setup failed: {}",
                streamlineLog.empty() ? resultToString(streamlineResult) : streamlineLog);
        }
        tStreamlinePostMs = elapsedMs(tSlPost);
    } else if (deviceImpl->streamlineInitialized && desc.enableStreamline) {
        spdlog::warn("NVIDIA Streamline initialized, but the selected Vulkan device is missing required extensions.");
    }
#if defined(VK_NV_device_diagnostics_config)
    if (selectedFeatures.aftermath) {
        const auto flags = enabledFeatureChain.diagnosticsConfigCreateInfo.flags;
        spdlog::info("[Vulkan] Nsight Aftermath enabled: captureInjected={} automaticCheckpoints={} resourceTracking={} shaderDebugInfo={} explicitCheckpoints={}",
            captureInjected,
            (flags & VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_AUTOMATIC_CHECKPOINTS_BIT_NV) != 0,
            (flags & VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_RESOURCE_TRACKING_BIT_NV) != 0,
            (flags & VK_DEVICE_DIAGNOSTICS_CONFIG_ENABLE_SHADER_DEBUG_INFO_BIT_NV) != 0,
            deviceImpl->cmdSetCheckpoint != nullptr);
    }
#endif
    if (desc.enableAftermath &&
        vulkan::toolingHooks().diagnosticsInitialized() &&
        !selectedFeatures.aftermath) {
        spdlog::warn(
            "NVIDIA Nsight Aftermath initialized, but the selected Vulkan device is missing required diagnostics support.");
    }
    if (selectedFeatures.cooperativeVector) {
        spdlog::info("[Vulkan] VK_NV_cooperative_vector enabled (training={})",
            selectedFeatures.cooperativeVectorTraining);
    }

    auto device = std::unique_ptr<Device>(new Device(std::move(deviceImpl)));
    // Native warmup must use the actual rendering device, after its descriptor
    // ABI/features are known. Do not hold loader initialization across shader
    // compilation or driver pipeline creation.
    initializationLock.unlock();
    const auto tWarmupStart = CreateClock::now();
    auto warmed = warmupNativeShadersForStartup(*device);
    tWarmupMs = elapsedMs(tWarmupStart);
    spdlog::info(
        "[Startup][RHI] createDevice breakdown totalMs={:.2f} streamlinePreMs={:.2f} instanceAndPhysMs={:.2f} vkCreateDeviceMs={:.2f} vmaAndHeapMs={:.2f} streamlinePostMs={:.2f} nativeWarmupMs={:.2f}",
        elapsedMs(tCreateStart), tStreamlinePreMs, tInstanceMs, tVkDeviceMs, tPostVkDeviceMs, tStreamlinePostMs, tWarmupMs);
    if (!warmed) { return makeError(warmed.error()); }
    return device;
}

namespace detail {

struct VulkanNativeAccess {
    static QueueImpl* queue(Queue& queue) { return queue.impl_.get(); }
    static DeviceImpl* device(Device& device) { return device.impl_.get(); }
    static Result<std::unique_ptr<TextureView>> retainView(TextureView& view)
    {
        if (!view.impl_) { return makeError(Error::InvalidArgument); }
        auto result = view.impl_->materialize();
        if (!result) { return std::unexpected(result.error()); }
        auto retained = std::make_unique<TextureView>();
        retained->impl_ = view.impl_;
        return retained;
    }
    static vulkan::VulkanDeviceCapabilities deviceCapabilities(const Device& device)
    {
        return device.impl_ ? device.impl_->vulkanCapabilities : vulkan::VulkanDeviceCapabilities{};
    }

    static vulkan::NativeDevice nativeDevice(Device& device)
    {
        if (device.impl_ == nullptr) {
            return {};
        }
        return vulkan::NativeDevice{
            .functions = &device.impl_->functions,
            .instanceFunctions = &device.impl_->instanceFunctions,
            .properties = &device.impl_->physicalProperties,
            .getInstanceProcAddr = device.impl_->getInstanceProcAddr,
            .instance = device.impl_->instance,
            .physicalDevice = device.impl_->physicalDevice,
            .device = device.impl_->device,
            .apiVersion = kVulkanAPIVersion,
            .descriptorHeapEnabled = device.impl_->bindlessDescriptorHeapEnabled,
            .shaderUntypedPointersEnabled = device.impl_->shaderUntypedPointersEnabled,
            .shaderFloat16Enabled = device.impl_->shaderFloat16Enabled,
            // shaderFloat64 is not enabled by the current feature catalog.
            .shaderFloat64Enabled = false,
            .shaderInt16Enabled = device.impl_->shaderInt16Enabled,
            .shaderInt64Enabled = device.impl_->shaderInt64Enabled,
            .vulkanMemoryModelEnabled = device.impl_->vulkanMemoryModelEnabled,
            .vulkanMemoryModelDeviceScopeEnabled = device.impl_->vulkanMemoryModelDeviceScopeEnabled,
            .validationEnabled = device.impl_->validationEnabled,
            .synchronizationValidationEnabled = device.impl_->synchronizationValidationEnabled,
            .validationMessengerActive = device.impl_->debugMessenger != VK_NULL_HANDLE,
        };
    }

    static vulkan::NativeQueue nativeQueue(Queue& queue)
    {
        if (queue.impl_ == nullptr) {
            return {};
        }
        return vulkan::NativeQueue{
            .queue = queue.impl_->queue,
            .familyIndex = queue.impl_->familyIndex,
        };
    }

    static vulkan::NativeBuffer nativeBuffer(Buffer& buffer)
    {
        if (buffer.impl_ == nullptr) {
            return {};
        }

        return vulkan::NativeBuffer{
            .buffer = buffer.impl_->buffer,
            .address = buffer.impl_->address,
            .size = buffer.impl_->desc.size,
            .device = buffer.impl_->device->device,
        };
    }

    static vulkan::NativeTexture nativeTexture(Texture& texture)
    {
        if (texture.impl_ == nullptr) {
            return {};
        }

        const TextureDesc& desc = texture.impl_->desc;
        return vulkan::NativeTexture{
            .image = texture.impl_->image,
            .format = toVkFormat(desc.format),
            .width = desc.width,
            .height = desc.height,
            .depth = desc.depth,
            .mipCount = desc.mipCount,
            .layerCount = desc.layerCount,
            .flags = texture.impl_->flags,
            .usage = texture.impl_->usage,
        };
    }

    static VkShaderModule nativeShaderModule(ShaderModule& shader)
    {
        return shader.impl_ ? shader.impl_->module : VK_NULL_HANDLE;
    }
    static std::span<const uint32_t> nativeShaderSpirv(ShaderModule& shader)
    {
        return shader.impl_ ? std::span<const uint32_t>(shader.impl_->deviceSpirv) : std::span<const uint32_t>{};
    }

    static Result<> createCachedGraphicsPipeline(PipelineCache& cache, const VkGraphicsPipelineCreateInfo& info,
        uint64_t stateHash, VkPipeline& pipeline)
    {
        auto* impl = cache.impl_.get();
        if (!impl || !impl->device || !impl->pipelineCache || pipeline != VK_NULL_HANDLE) {
            return makeError(Error::InvalidArgument);
        }
        return createCachedGraphicsPipelineImpl(*impl, info, stateHash, pipeline);
    }

    static vulkan::NativePipeline nativePipeline(ComputePipeline& pipeline)
    {
        return pipeline.impl_ ? vulkan::NativePipeline{pipeline.impl_->device->device,
            pipeline.impl_->pipeline, pipeline.impl_->layout} : vulkan::NativePipeline{};
    }

    static std::vector<uint8_t> nativeComputeSpirv(ComputePipeline& pipeline, bool deviceCode)
    {
        if (!pipeline.impl_) { return {}; }
        return deviceCode ? pipeline.impl_->replayDeviceSpirv : pipeline.impl_->replayInputSpirv;
    }

    static vulkan::NativePipeline nativePipeline(GraphicsPipeline& pipeline)
    {
        return pipeline.impl_ ? vulkan::NativePipeline{pipeline.impl_->device->device,
            pipeline.impl_->pipeline, pipeline.impl_->layout} : vulkan::NativePipeline{};
    }

    static vulkan::NativeGraphicsShaders nativeShaders(GraphicsShaderObjectProgram& program)
    {
        return program.impl_ ? vulkan::NativeGraphicsShaders{program.impl_->device->device,
            program.impl_->vertexShader, program.impl_->fragmentShader} : vulkan::NativeGraphicsShaders{};
    }

    static const VolkDeviceTable& nativeCommandBufferFunctions(CommandBuffer& commands)
    {
        assert(commands.impl_ != nullptr);
        return commands.impl_->device->functions;
    }

    static VkDevice nativeCommandBufferDevice(CommandBuffer& commands)
    {
        return commands.impl_ ? commands.impl_->device->device : VK_NULL_HANDLE;
    }

    static void invalidateExternalState(CommandBuffer& commands)
    {
        if (!commands.impl_) { return; }
        auto& state = *commands.impl_;
        state.currentComputePipeline = VK_NULL_HANDLE;
        state.currentRayTracingPipeline = nullptr;
        state.currentComputeShaderObject = VK_NULL_HANDLE;
        state.currentComputePipelineLayout = VK_NULL_HANDLE;
        state.currentGraphicsPipelineLayout = VK_NULL_HANDLE;
        state.currentComputePipelineUsesBindlessHeap = false;
        state.currentGraphicsPipelineUsesBindlessHeap = false;
        state.currentGraphicsShaderObjectUsesBindlessHeap = false;
        state.currentGraphicsShaderObjectBound = false;
        state.currentBindlessHeap = nullptr;
        state.currentBindlessUserData.clear();
        state.hasCurrentViewport = false;
        state.hasCurrentScissor = false;
    }

    static VkCommandBuffer nativeCommandBuffer(CommandBuffer& commandBuffer)
    {
        return commandBuffer.impl_ != nullptr ? commandBuffer.impl_->commandBuffer : VK_NULL_HANDLE;
    }


    static VkFormat nativeSwapchainFormat(const Swapchain& swapchain)
    {
        return swapchain.impl_ != nullptr ? swapchain.impl_->vkFormat : VK_FORMAT_UNDEFINED;
    }

    static VkColorSpaceKHR nativeSwapchainColorSpace(const Swapchain& swapchain)
    {
        return swapchain.impl_ != nullptr ? swapchain.impl_->vkColorSpace : VK_COLOR_SPACE_MAX_ENUM_KHR;
    }

    static VkImageLayout nativeImageLayout(TextureView& view, TextureLayout layout)
    {
        return view.impl_ ? imageLayout(layout, view.impl_->device->vulkanCapabilities.unifiedImageLayouts) : VK_IMAGE_LAYOUT_UNDEFINED;
    }

    static bool hasNativeImageView(const TextureView& view)
    {
        if (!view.impl_) { return false; }
        std::lock_guard lock(view.impl_->mutex);
        return view.impl_->view != VK_NULL_HANDLE;
    }

    static VkImageView nativeImageView(TextureView& view)
    {
        return view.impl_ && view.impl_->materialize() ? view.impl_->view : VK_NULL_HANDLE;
    }

};

} // namespace detail

namespace vulkan {

VkFormat nativeFormat(Format format)
{
    return toVkFormat(format);
}

Format resourceFormat(VkFormat format)
{
    return fromVkFormat(format);
}

Result<std::unique_ptr<TextureView>> retainInteropView(TextureView& view)
{
    return detail::VulkanNativeAccess::retainView(view);
}

VkResult submitInterop(Queue& queue, std::span<const VkSubmitInfo2> submits, VkFence fence)
{
    const detail::QueueSubmissionAccess access;
    auto* impl = detail::VulkanNativeAccess::queue(queue);
    if (!impl || submits.size() > UINT32_MAX) { return VK_ERROR_UNKNOWN; }
    std::lock_guard lock(*impl->nativeMutex);
    const RHIOperationScope submitScope(RHIOperation::NativeSubmit, impl->familyIndex);
    VkResult result;
    {
        observeRHICommand(RHICommandEvent::SubmitBegin);
        result = impl->device->functions.vkQueueSubmit2(impl->queue, uint32_t(submits.size()), submits.data(), fence);
        for (const auto& submit : submits) {
            emitTrace({.kind = TraceKind::Submit, .device = impl->device->device,
                .queue = impl->queue, .queueFamily = impl->familyIndex, .submit = &submit, .result = result});
        }
    }
    observeRHICommand(RHICommandEvent::SubmitEnd);
    return result;
}

VkResult presentInterop(Queue& queue, const VkPresentInfoKHR& present)
{
    const detail::QueueSubmissionAccess access;
    auto* impl = detail::VulkanNativeAccess::queue(queue);
    if (!impl) { return VK_ERROR_UNKNOWN; }
    std::lock_guard lock(*impl->nativeMutex);
    return impl->device->functions.vkQueuePresentKHR(impl->queue, &present);
}

VkResult waitInterop(Queue& queue)
{
    const detail::QueueSubmissionAccess access;
    auto* impl = detail::VulkanNativeAccess::queue(queue);
    if (!impl) { return VK_ERROR_UNKNOWN; }
    std::lock_guard lock(*impl->nativeMutex);
    return impl->device->functions.vkQueueWaitIdle(impl->queue);
}

VkResult waitInterop(Device& device)
{
    const QueueSubmissionIsolation isolation;
    auto* impl = detail::VulkanNativeAccess::device(device);
    return impl ? impl->functions.vkDeviceWaitIdle(impl->device) : VK_ERROR_UNKNOWN;
}

ExternalCommandScope::ExternalCommandScope(CommandBuffer& commands)
    : commands_(commands.recording() ? &commands : nullptr)
{
}

ExternalCommandScope::~ExternalCommandScope()
{
    if (commands_) { detail::VulkanNativeAccess::invalidateExternalState(*commands_); }
}

VkCommandBuffer ExternalCommandScope::commandBuffer() const
{
    return commands_ ? detail::VulkanNativeAccess::nativeCommandBuffer(*commands_) : VK_NULL_HANDLE;
}

const VolkDeviceTable& ExternalCommandScope::functions() const
{
    assert(commands_ != nullptr);
    return detail::VulkanNativeAccess::nativeCommandBufferFunctions(*commands_);
}

Result<VkImageView> ExternalCommandScope::imageView(TextureView& view) const
{
    if (!commands_) { return makeError(Error::InvalidArgument); }
    auto retained = commands_->useNativeTextureView(view);
    if (!retained) { return makeError(retained.error()); }
    return detail::VulkanNativeAccess::nativeImageView(view);
}

VulkanDeviceCapabilities deviceCapabilities(const Device& device)
{
    return detail::VulkanNativeAccess::deviceCapabilities(device);
}

NativeDevice nativeDevice(Device& device)
{
    return detail::VulkanNativeAccess::nativeDevice(device);
}

NativeQueue nativeQueue(Queue& queue)
{
    return detail::VulkanNativeAccess::nativeQueue(queue);
}

NativeBuffer nativeBuffer(Buffer& buffer)
{
    return detail::VulkanNativeAccess::nativeBuffer(buffer);
}

NativeTexture nativeTexture(Texture& texture)
{
    return detail::VulkanNativeAccess::nativeTexture(texture);
}

VkShaderModule nativeShaderModule(ShaderModule& shader)
{
    return detail::VulkanNativeAccess::nativeShaderModule(shader);
}

std::span<const uint32_t> nativeShaderSpirv(ShaderModule& shader)
{
    return detail::VulkanNativeAccess::nativeShaderSpirv(shader);
}

Result<> createCachedGraphicsPipeline(PipelineCache& cache, const VkGraphicsPipelineCreateInfo& info,
    uint64_t stateHash, VkPipeline& pipeline)
{
    return detail::VulkanNativeAccess::createCachedGraphicsPipeline(cache, info, stateHash, pipeline);
}

NativePipeline nativePipeline(ComputePipeline& pipeline)
{
    return detail::VulkanNativeAccess::nativePipeline(pipeline);
}

std::vector<uint8_t> nativeComputeSpirv(ComputePipeline& pipeline, bool deviceCode)
{
    return detail::VulkanNativeAccess::nativeComputeSpirv(pipeline, deviceCode);
}

NativePipeline nativePipeline(GraphicsPipeline& pipeline)
{
    return detail::VulkanNativeAccess::nativePipeline(pipeline);
}

NativeGraphicsShaders nativeShaders(GraphicsShaderObjectProgram& program)
{
    return detail::VulkanNativeAccess::nativeShaders(program);
}

VkDevice nativeCommandBufferDevice(CommandBuffer& commands)
{
    return detail::VulkanNativeAccess::nativeCommandBufferDevice(commands);
}

VkFormat nativeSwapchainFormat(const Swapchain& swapchain)
{
    return detail::VulkanNativeAccess::nativeSwapchainFormat(swapchain);
}

VkColorSpaceKHR nativeSwapchainColorSpace(const Swapchain& swapchain)
{
    return detail::VulkanNativeAccess::nativeSwapchainColorSpace(swapchain);
}

VkImageLayout nativeImageLayout(TextureView& view, TextureLayout layout)
{
    return detail::VulkanNativeAccess::nativeImageLayout(view, layout);
}

bool hasNativeImageView(const TextureView& view)
{
    return detail::VulkanNativeAccess::hasNativeImageView(view);
}

VkImageView nativeImageView(TextureView& view)
{
    return detail::VulkanNativeAccess::nativeImageView(view);
}

} // namespace vulkan


} // namespace metallic::render
