#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

namespace metallic::editor {

// Watch the resolved inputs of one scene, never the generated caches beside
// them. A file can be briefly absent during a rename or a multi-file export.
class CharacterAssetWatch {
public:
    using Clock = std::chrono::steady_clock;
    struct Changes {
        bool assets = false;
        bool preset = false;
        bool dependencies = false; // Mesh, texture or other input besides the scene document.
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

    void acknowledgePreset(const std::filesystem::path& path, const std::string& contents)
    {
        if (path == preset_) {
            // Verify against the disk again on the next poll, including a
            // second writer that landed immediately after the local save.
            presetText_ = contents;
            presetTouched_ = true;
        }
    }

    void setClip(std::filesystem::path path)
    {
        clip_ = std::move(path);
        clipStamp_ = stamp(clip_);
    }

    // Keep the last valid set until CPU load and GPU preparation both succeed.
    // On failure, retry on a new edit or explicit request, never every frame.
    void beginRefresh(Changes changes) { retry_ = changes; }

    // A local save can supersede the document that is currently being
    // loaded. Requeue independent inputs already consumed by that load.
    void supersedeRefresh()
    {
        pending_.assets |= retry_.dependencies;
        pending_.preset |= retry_.preset;
        retry_ = {};
    }

    // Do not lose an export that finished while a replacement was loading.
    void retainInputStamps(const CharacterAssetWatch& previous)
    {
        retainStamps(inputs_, previous.inputs_);
        retainStamps(documentAssets_, previous.documentAssets_);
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

    // Only acknowledge the exact revision loaded or published by the editor.
    // An exporter may have replaced it again before this call. Never reset
    // pending changes to meshes, textures, the preset or the animation clip.
    void trackDocument(const std::filesystem::path& path, const std::optional<std::string>& contents)
    {
        document_ = path.lexically_normal();
        inputs_.erase(document_); // A composition is also its own source.
        documentStamp_ = stamp(document_);
        if (!contents) {
            documentPending_ = documentStamp_.error != std::errc::no_such_file_or_directory;
            return;
        }
        sceneFile = document_;
        documentPending_ = documentStamp_.error || documentStamp_.bytes != contents->size() ||
            !matchesDocument(*contents) || stamp(document_) != documentStamp_;
    }

    void setDocumentAssets(const std::vector<std::filesystem::path>& files)
    {
        Inputs next;
        for (const auto& file : files) {
            const auto path = file.lexically_normal();
            if (inputs_.contains(path) || path == document_) { continue; }
            const auto old = documentAssets_.find(path);
            next.try_emplace(path, old == documentAssets_.end() ? stamp(path) : old->second);
        }
        documentAssets_ = std::move(next);
    }

    size_t size() const
    {
        return inputs_.size() + documentAssets_.size() + !document_.empty() + !preset_.empty() + !clip_.empty();
    }

    // A session request is an explicit export boundary. Interactive edits
    // coalesce until a whole polling interval has passed without another write.
    Changes poll(bool immediate, Clock::time_point now = Clock::now())
    {
        if (!immediate && now < nextCheck_) { return {}; }
        nextCheck_ = now + std::chrono::milliseconds(250);
        bool changed = false;
        for (auto* inputs : {&inputs_, &documentAssets_}) {
            for (auto& [path, before] : *inputs) {
                const auto after = stamp(path);
                if (after != before) {
                    before = after;
                    pending_.assets = changed = true;
                }
            }
        }
        const auto document = stamp(document_);
        if (document != documentStamp_) {
            documentStamp_ = document;
            documentPending_ = changed = true;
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
        if (!immediate && (changed || (!pending_ && !documentPending_ && !presetTouched_))) { return {}; }
        auto changes = std::exchange(pending_, Changes{});
        changes.dependencies = changes.assets || retry_.dependencies;
        changes.assets |= std::exchange(documentPending_, false);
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
    bool matchesDocument(std::string_view contents) const
    {
        std::ifstream file(document_, std::ios::binary);
        if (!file) { return false; }
        std::array<char, 16384> buffer;
        while (!contents.empty()) {
            const size_t count = std::min(contents.size(), buffer.size());
            if (!file.read(buffer.data(), static_cast<std::streamsize>(count)) ||
                !contents.starts_with(std::string_view(buffer.data(), count))) { return false; }
            contents.remove_prefix(count);
        }
        return file.peek() == std::char_traits<char>::eof() && !file.bad();
    }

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

    using Inputs = std::unordered_map<std::filesystem::path, Stamp>;
    static void retainStamps(Inputs& current, const Inputs& previous)
    {
        for (auto& [path, before] : current) {
            const auto found = previous.find(path);
            if (found != previous.end()) { before = found->second; }
        }
    }

    Inputs inputs_;
    Inputs documentAssets_;
    std::filesystem::path document_;
    Stamp documentStamp_;
    bool documentPending_ = false;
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
