#pragma once

#include "Runtime/Debug/DebugTypes.h"
#include "Runtime/Render/Core/RenderView.h"

#include <algorithm>
#include <cmath>

namespace metallic::render::control {

using Json = debug::DebugValue;

inline void requireCase(bool condition, const std::string& reason)
{
    if (!condition) { throw debug::DebugError{"InvalidArgument", reason}; }
}

inline void checkFields(const Json& object, std::initializer_list<std::string_view> fields, std::string_view context)
{
    requireCase(object.is_object(), std::string(context) + " must be an object");
    for (const auto& [key, value] : object.items()) {
        if (std::find(fields.begin(), fields.end(), key) == fields.end()) {
            throw debug::DebugError{"InvalidArgument", "Unknown " + std::string(context) + " field: " + key};
        }
    }
}

inline uint32_t caseCount(const Json& value, uint32_t low, uint32_t high, std::string_view name)
{
    requireCase(value.is_number_integer() && value >= low && value <= high,
        std::string(name) + " must be an integer in [" + std::to_string(low) + ", " + std::to_string(high) + "]");
    return value.get<uint32_t>();
}

inline double caseNumber(const Json& value, std::string_view name)
{
    requireCase(value.is_number() && std::isfinite(value.get<double>()), std::string(name) + " must be a finite number");
    return value.get<double>();
}

inline std::string caseString(const Json& value, std::string_view name)
{
    requireCase(value.is_string() && !value.get_ref<const std::string&>().empty() &&
        value.get_ref<const std::string&>().find('\0') == std::string::npos,
        std::string(name) + " must be a non-empty string");
    return value.get<std::string>();
}

inline render::ViewCamera caseCamera(const Json& properties, const render::ViewCamera& base)
{
    checkFields(properties, {"eye", "center", "up", "fovDegrees", "znear", "zfar", "projection", "orthoHeight"}, "camera");
    for (const auto& [key, value] : properties.items()) {
        if (key == "eye" || key == "center" || key == "up") {
            requireCase(value.is_array() && value.size() == 3, key + " must be a triple");
            for (const auto& component : value) { caseNumber(component, key); }
        } else if (key != "projection") {
            caseNumber(value, key);
        }
    }
    render::RenderView test;
    requireCase(test.setCamera(base) && test.setCameraProperties(properties), "Invalid camera projection, pose or clip planes");
    return test.camera();
}

} // namespace metallic::render::control
