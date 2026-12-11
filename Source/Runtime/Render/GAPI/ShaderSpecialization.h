#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace metallic::render {

enum class ShaderSpecializationType : uint32_t { Int32, Bool32 };

// A scalar payload is exactly four bytes, independently of this CPU record's
// layout. Bool32 uses 0/1 VkBool32 bits, never sizeof(C++ bool).
struct ShaderSpecializationConstant {
    uint32_t id = 0;
    ShaderSpecializationType type = ShaderSpecializationType::Int32;
    uint32_t bits = 0;
    bool operator==(const ShaderSpecializationConstant&) const = default;
};

namespace detail {

std::vector<ShaderSpecializationConstant> canonicalShaderSpecializationConstants(
    std::span<const ShaderSpecializationConstant> values);

// Explicit little-endian encoding: no host struct padding, pointers or bool ABI.
std::vector<uint8_t> shaderSpecializationBytes(std::span<const ShaderSpecializationConstant> values);

std::vector<uint8_t> specializationCompatibilityKey(std::span<const uint8_t> driverKey,
    std::span<const ShaderSpecializationConstant> values);

// Validate overrides against actual module declarations, not OpName/source
// attributes. No layout/resource parameters are derived from specialization.
bool validateShaderSpecializationModule(std::span<const uint32_t> words,
    std::span<const ShaderSpecializationConstant> values, std::string& error);

} // namespace detail
} // namespace metallic::render
