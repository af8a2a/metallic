#pragma once

#include <cstdint>
#include <filesystem>
#include <string>

namespace metallic::tests::bench {

// Synthetic Zstd-compressed mip chain. BC7 uses the same constant
// RGBA endpoint (128, 64, 32, 254) for both sRGB and UNORM views.
std::filesystem::path makeKtx(const std::filesystem::path& directory, const std::string& name,
                              uint32_t format, const std::string& swizzle, uint32_t width = 7,
                              uint32_t height = 5, bool distinctMips = false);

} // namespace metallic::tests::bench
