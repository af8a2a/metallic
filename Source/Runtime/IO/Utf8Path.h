#pragma once

#include <filesystem>
#include <string>
#include <string_view>

namespace metallic::io {

// SDL, ImGui and JSON exchange UTF-8. On Windows a narrow path constructor
// instead decodes using the machine's active code page.
inline std::filesystem::path pathFromUtf8(std::string_view text)
{
    return std::filesystem::path(std::u8string(text.begin(), text.end()));
}

inline std::string pathUtf8(const std::filesystem::path& path)
{
    const auto text = path.generic_u8string();
    return {text.begin(), text.end()};
}

// Keep native separators in diagnostics that users copy to filesystem tools.
inline std::string nativePathUtf8(const std::filesystem::path& path)
{
    const auto text = path.u8string();
    return {text.begin(), text.end()};
}

} // namespace metallic::io
