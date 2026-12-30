#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>

namespace metallic::render::vulkan {

enum class AftermathCheckpoints { Disabled, Automatic, Explicit };

inline AftermathCheckpoints selectAftermathCheckpoints(bool aftermath, bool injected, const char* automatic)
{
    if (!aftermath) { return AftermathCheckpoints::Disabled; }
    if (automatic && std::strcmp(automatic, "1") == 0) { return AftermathCheckpoints::Automatic; }
    // Nsight Graphics 2026.4 / driver 621.01 still faults on automatic RTAS
    // checkpoints (#35). Keep the extension enabled and emit engine markers.
    if (injected) { return AftermathCheckpoints::Explicit; }
    if (automatic && std::strcmp(automatic, "0") == 0) { return AftermathCheckpoints::Disabled; }
    return AftermathCheckpoints::Automatic;
}

// The crash callback runs on a driver thread, potentially after the command
// pool and its labels were destroyed. Never dereference a driver-supplied token.
// Generation checks keep a reused slot from naming the wrong GPU operation.
template<size_t Capacity>
class DiagnosticCheckpointHistory {
public:
    const void* record(uint32_t family, const char* name)
    {
        std::lock_guard lock(mutex_);
        const uintptr_t id = ++sequence_;
        auto& entry = entries_[id % Capacity];
        entry.token = id + tokenBase;
        const int length = std::snprintf(entry.text.data(), entry.text.size(), "Metallic #%llu [family %u] %s",
            static_cast<unsigned long long>(id), family, name);
        if (length >= static_cast<int>(entry.text.size())) {
            // Keep long UTF-8 labels valid in the crash dump.
            size_t end = entry.text.size() - 4;
            while ((entry.text[end] & 0xc0) == 0x80) { --end; }
            std::memcpy(entry.text.data() + end, "...", 4);
        }
        return reinterpret_cast<const void*>(entry.token);
    }

    template<class Resolve>
    void resolve(const void* data, uint32_t size, Resolve resolveMarker)
    {
        const auto token = reinterpret_cast<uintptr_t>(data);
        if (size != 0 || token <= tokenBase) { return; }
        Text text;
        {
            std::lock_guard lock(mutex_);
            const auto& entry = entries_[(token - tokenBase) % Capacity];
            if (entry.token != token) { return; }
            text = entry.text;
        }
        // Aftermath copies the NUL-terminated payload during this call.
        resolveMarker(text.data(), static_cast<uint32_t>(std::strlen(text.data()) + 1));
    }

private:
    // Keep tokens distinct from small IDs used by other layers and exactly
    // representable by JSON readers inspecting the captured call parameters.
    static constexpr uintptr_t tokenBase = uintptr_t{0x4d54} << (sizeof(uintptr_t) == 8 ? 32 : 16);
    using Text = std::array<char, 192>;
    struct Entry {
        uintptr_t token = 0;
        Text text{};
    };
    std::mutex mutex_;
    uintptr_t sequence_ = 0;
    std::array<Entry, Capacity> entries_{};
};

// The SDK's resolver is process-wide and shared by all Vulkan devices.
inline DiagnosticCheckpointHistory<32768> diagnosticCheckpoints;

} // namespace metallic::render::vulkan
