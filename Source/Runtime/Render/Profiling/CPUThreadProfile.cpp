#include "Runtime/Render/Profiling/CPUThreadProfile.h"

#include <json.hpp>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#undef DeviceCapabilities
#endif

namespace metallic::render {

CPUThreadSample sampleCPUThread()
{
    CPUThreadSample result;
#if defined(_WIN32)
    result.supported = true;
    result.threadId = GetCurrentThreadId();
    PROCESSOR_NUMBER processor{};
    GetCurrentProcessorNumberEx(&processor);
    result.processor = (uint32_t(processor.Group) << 16u) | processor.Number;
    ULONG64 cycles = 0;
    result.cyclesAvailable = QueryThreadCycleTime(GetCurrentThread(), &cycles) != 0;
    if (result.cyclesAvailable) { result.cycles = cycles; }
    else { result.cyclesError = GetLastError(); }
    FILETIME creation{}, exit{}, kernel{}, user{};
    result.timesAvailable = GetThreadTimes(GetCurrentThread(), &creation, &exit, &kernel, &user) != 0;
    if (result.timesAvailable) {
        result.user100ns = (uint64_t(user.dwHighDateTime) << 32u) | user.dwLowDateTime;
        result.kernel100ns = (uint64_t(kernel.dwHighDateTime) << 32u) | kernel.dwLowDateTime;
    } else { result.timesError = GetLastError(); }
    static const uint64_t frequency = [] {
        LARGE_INTEGER value{};
        return QueryPerformanceFrequency(&value) ? uint64_t(value.QuadPart) : 0u;
    }();
    LARGE_INTEGER qpc{};
    if (QueryPerformanceCounter(&qpc)) { result.qpc = uint64_t(qpc.QuadPart); }
    result.qpcFrequency = frequency;
#endif
    return result;
}

CPUThreadProfile cpuThreadProfile(const CPUThreadSample& begin, const CPUThreadSample& end)
{
    CPUThreadProfile result;
    result.supported = begin.supported && end.supported;
    result.sameThread = result.supported && begin.threadId == end.threadId;
    result.beginThreadId = begin.threadId; result.endThreadId = end.threadId;
    result.beginProcessor = begin.processor; result.endProcessor = end.processor;
    result.beginCyclesError = begin.cyclesError; result.endCyclesError = end.cyclesError;
    result.beginTimesError = begin.timesError; result.endTimesError = end.timesError;
    result.beginQpc = begin.qpc; result.endQpc = end.qpc;
    result.qpcFrequency = begin.qpcFrequency == end.qpcFrequency ? begin.qpcFrequency : 0u;
    result.qpcAvailable = result.supported && result.qpcFrequency != 0u && begin.qpc != 0u && end.qpc >= begin.qpc;
    result.cyclesAvailable = result.sameThread && begin.cyclesAvailable && end.cyclesAvailable && end.cycles >= begin.cycles;
    result.timesAvailable = result.sameThread && begin.timesAvailable && end.timesAvailable &&
        end.user100ns >= begin.user100ns && end.kernel100ns >= begin.kernel100ns;
    if (result.cyclesAvailable) { result.cycles = end.cycles - begin.cycles; }
    if (result.timesAvailable) {
        result.user100ns = end.user100ns - begin.user100ns;
        result.kernel100ns = end.kernel100ns - begin.kernel100ns;
    }
    return result;
}

void to_json(nlohmann::json& value, const CPUThreadProfile& profile)
{
    using Json = nlohmann::json;
    value = {{"supported", profile.supported}, {"sameThread", profile.sameThread},
        {"cyclesAvailable", profile.cyclesAvailable}, {"timesAvailable", profile.timesAvailable},
        {"qpcAvailable", profile.qpcAvailable},
        {"beginThreadId", profile.supported ? Json(profile.beginThreadId) : Json(nullptr)},
        {"endThreadId", profile.supported ? Json(profile.endThreadId) : Json(nullptr)},
        {"beginProcessor", profile.supported ? Json(profile.beginProcessor) : Json(nullptr)},
        {"endProcessor", profile.supported ? Json(profile.endProcessor) : Json(nullptr)},
        {"beginCyclesError", profile.beginCyclesError}, {"endCyclesError", profile.endCyclesError},
        {"beginTimesError", profile.beginTimesError}, {"endTimesError", profile.endTimesError},
        {"cycles", profile.cyclesAvailable ? Json(profile.cycles) : Json(nullptr)},
        {"user100ns", profile.timesAvailable ? Json(profile.user100ns) : Json(nullptr)},
        {"kernel100ns", profile.timesAvailable ? Json(profile.kernel100ns) : Json(nullptr)},
        {"beginQpc", profile.qpcAvailable ? Json(profile.beginQpc) : Json(nullptr)},
        {"endQpc", profile.qpcAvailable ? Json(profile.endQpc) : Json(nullptr)},
        {"qpcFrequency", profile.qpcAvailable ? Json(profile.qpcFrequency) : Json(nullptr)}};
}

} // namespace metallic::render
