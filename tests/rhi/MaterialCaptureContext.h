#pragma once

#include <cstdint>
#include <gtest/gtest.h>
#include <json.hpp>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace metallic::tests {

// A Debug EXR decode and mip generation can take more than ten seconds.
// This only bounds the initial wait. Every measured frame still requires Ready.
inline constexpr uint32_t kMaterialInitialDecodeTimeoutMilliseconds = 30000;

inline nlohmann::json materialCaptureContext(const char* name)
{
#ifdef _WIN32
    const auto processId = _getpid();
#else
    const auto processId = getpid();
#endif
    return {{"processId", processId}, {"test", name}, {"filter", GTEST_FLAG_GET(filter)},
        {"selectedTests", testing::UnitTest::GetInstance()->test_to_run_count()},
        {"initialDecodeTimeoutMilliseconds", kMaterialInitialDecodeTimeoutMilliseconds}};
}

} // namespace metallic::tests
