#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>

namespace metallic::editor {

// Watch the resolved inputs of one scene, never the generated caches beside
// them. A file can be briefly absent during a rename or a multi-file export.
class CharacterAssetWatch {
public:
    using Clock = std::chrono::steady_clock;
    struct Changes {
        bool assets = false;
        bool preset = false;
        explicit operator bool() const { return assets || preset; }
    };

    void setPreset(std::filesystem::path path)
    {
        preset_ = std::move(path);
        presetStamp_ = stamp(preset_);
        presetText_ = readPreset();
        presetTouched_ = false;
        retry_ = {};
    }

    void setClip(std::filesystem::path path)
    {
        clip_ = std::move(path);
        clipStamp_ = stamp(clip_);
    }

    // Keep the last valid set until CPU load and GPU preparation both succeed.
    // On failure, retry on a new edit or explicit request, never every frame.
    void beginRefresh(Changes changes) { retry_ = changes; }

    // Do not lose an export that finished while a replacement was loading.
    void retainInputStamps(const CharacterAssetWatch& previous)
    {
        for (auto& [path, before] : inputs_) {
            auto found = previous.inputs_.find(path);
            if (found != previous.inputs_.end()) { before = found->second; }
        }
        if (preset_ == previous.preset_) {
            pending_.preset = presetStamp_ != previous.presetStamp_;
            clip_ = previous.clip_;
            clipStamp_ = previous.clipStamp_;
        }
    }

    const std::filesystem::path& preset() const { return preset_; }
    bool awaitingRetry() const { return static_cast<bool>(retry_); }

    // Remember the files which actually produced this revision. An absent
    // sidecar during an atomic save must not switch a character to a bare GLB.
    std::filesystem::path sceneFile;
    std::filesystem::path rigFile;

    void add(const std::filesystem::path& path)
    {
        auto [it, inserted] = inputs_.try_emplace(path.lexically_normal());
        if (inserted) { it->second = stamp(it->first); }
    }

    size_t size() const { return inputs_.size() + !preset_.empty() + !clip_.empty(); }

    // A session request is an explicit export boundary. Interactive edits
    // coalesce until a whole polling interval has passed without another write.
    Changes poll(bool immediate, Clock::time_point now = Clock::now())
    {
        if (!immediate && now < nextCheck_) { return {}; }
        nextCheck_ = now + std::chrono::milliseconds(250);
        bool changed = false;
        for (auto& [path, before] : inputs_) {
            const auto after = stamp(path);
            if (after != before) {
                before = after;
                pending_.assets = changed = true;
            }
        }
        const auto preset = stamp(preset_);
        const auto clip = stamp(clip_);
        if (preset != presetStamp_) {
            presetStamp_ = preset;
            presetTouched_ = changed = true;
        }
        if (clip != clipStamp_) {
            clipStamp_ = clip;
            pending_.preset = changed = true;
        }
        if (!immediate && (changed || (!pending_ && !presetTouched_))) { return {}; }
        auto changes = std::exchange(pending_, Changes{});
        if (std::exchange(presetTouched_, false)) {
            // Exporters rewrite the preset along with meshes. Reapplying an
            // identical preset would discard the artist's free camera.
            changes.preset |= !presetText_ || readPreset() != presetText_;
        }
        changes.assets |= retry_.assets;
        changes.preset |= retry_.preset;
        return changes;
    }

private:
    std::optional<std::string> readPreset() const
    {
        if (preset_.empty()) { return std::nullopt; }
        std::ifstream stream(preset_, std::ios::binary);
        if (!stream) { return std::nullopt; }
        return std::string(std::istreambuf_iterator<char>(stream), {});
    }

    struct Stamp {
        std::filesystem::file_time_type time{};
        uintmax_t bytes = 0;
        std::error_code error;
        bool operator==(const Stamp&) const = default;
    };

    static Stamp stamp(const std::filesystem::path& path)
    {
        Stamp result;
        if (!path.empty()) {
            result.time = std::filesystem::last_write_time(path, result.error);
            if (!result.error) { result.bytes = std::filesystem::file_size(path, result.error); }
        }
        return result;
    }

    std::unordered_map<std::filesystem::path, Stamp> inputs_;
    std::filesystem::path preset_;
    Stamp presetStamp_;
    std::optional<std::string> presetText_;
    bool presetTouched_ = false;
    std::filesystem::path clip_;
    Stamp clipStamp_;
    Clock::time_point nextCheck_{};
    Changes pending_;
    Changes retry_;
};

} // namespace metallic::editor
