#pragma once

// Result/Error vocabulary shared by the RHI and by components that must not
// depend on the full RHI interface, such as the shader codegen archive whose
// bytes seal the SPIR-V cache identity.
#include <cstdint>
#include <expected>

namespace metallic::render {

enum class Error : int8_t {
    Failure = 1,
    InvalidArgument,
    OutOfMemory,
    Unsupported,
    OutOfDate,
    DeviceLost,
    PipelineCompileRequired,
};

// Operations return their value on success and Error on failure. Use Result<>
// for commands with no result value; resource factories return owning pointers.
template<typename T = void>
using Result = std::expected<T, Error>;

[[nodiscard]] inline std::unexpected<Error> makeError(Error error)
{
    return std::unexpected(error);
}

template<typename T>
[[nodiscard]] inline bool hasError(const Result<T>& result, Error error)
{
    return !result.has_value() && result.error() == error;
}

[[nodiscard]] constexpr const char* errorToString(Error error)
{
    switch (error) {
    case Error::Failure:
        return "Failure";
    case Error::InvalidArgument:
        return "InvalidArgument";
    case Error::OutOfMemory:
        return "OutOfMemory";
    case Error::Unsupported:
        return "Unsupported";
    case Error::OutOfDate:
        return "OutOfDate";
    case Error::DeviceLost:
        return "DeviceLost";
    case Error::PipelineCompileRequired:
        return "PipelineCompileRequired";
    }

    return "Unknown";
}

template<typename T>
[[nodiscard]] inline const char* resultToString(const Result<T>& result)
{
    return result.has_value() ? "Success" : errorToString(result.error());
}

} // namespace metallic::render
