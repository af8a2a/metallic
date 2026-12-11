#pragma once

#include <cstdint>

namespace metallic::render {

enum class RenderChangeBits : uint32_t {
    None = 0,
    Lighting = 1u << 0,
    Geometry = 1u << 1,
    Material = 1u << 2,
    Residency = 1u << 3,
    InvalidateTemporalHistory = 1u << 4,
};

constexpr RenderChangeBits operator|(RenderChangeBits lhs, RenderChangeBits rhs)
{
    return static_cast<RenderChangeBits>(
        static_cast<uint32_t>(lhs) | static_cast<uint32_t>(rhs));
}

constexpr RenderChangeBits operator&(RenderChangeBits lhs, RenderChangeBits rhs)
{
    return static_cast<RenderChangeBits>(
        static_cast<uint32_t>(lhs) & static_cast<uint32_t>(rhs));
}

constexpr RenderChangeBits& operator|=(RenderChangeBits& lhs, RenderChangeBits rhs)
{
    lhs = lhs | rhs;
    return lhs;
}

constexpr bool hasRenderChange(RenderChangeBits value, RenderChangeBits bit)
{
    return (value & bit) != RenderChangeBits::None;
}

} // namespace metallic::render
