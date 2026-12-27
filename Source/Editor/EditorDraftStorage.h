#pragma once

#include "Editor/EditorDocuments.h"
#include "Runtime/IO/DocumentFile.h"
#include <algorithm>
#include <atomic>
#include <expected>
#include <format>
#include <system_error>
#include <vector>

namespace metallic::editor {

// Keep session identifiers out of the user's next filename. Repeated
// recovery and editing must not grow a chain of timestamps.
constexpr std::string_view kDraftMarker = ".autosave-";

inline std::string draftSourceName(Document document, const std::filesystem::path& path)
{
    auto name = io::pathUtf8(path.filename());
    if (const auto marker = name.rfind(kDraftMarker); marker != std::string::npos) {
        name.resize(marker);
        name += documentExtension(document);
    }
    return name;
}

// Each slot owns a unique, native-format file. The first publish is create-only,
// subsequent writes compare the last published bytes. A crash between writes
// leaves the previous version usable by both recovery and ordinary file tools.
inline std::filesystem::path newDraftPath(const std::filesystem::path& directory,
    Document document, const std::filesystem::path& source)
{
    static std::atomic<uint64_t> sequence{0};
    const std::string_view extension = documentExtension(document);
    auto label = io::pathUtf8(source.filename());
    if (label.ends_with(extension)) { label.resize(label.size() - extension.size()); }
    if (label.empty()) { label = documentName(document); }
    if (label.size() > 64) {
        size_t cut = 64;
        while ((static_cast<unsigned char>(label[cut]) & 0xc0u) == 0x80u) { --cut; }
        label.resize(cut);
    }
    const auto now = std::chrono::system_clock::now();
    const auto id = std::format("{:%Y%m%d-%H%M%S}-{}-{}", std::chrono::floor<std::chrono::seconds>(now),
        now.time_since_epoch().count(), sequence.fetch_add(1));
    return directory / io::pathFromUtf8(label + std::string(kDraftMarker) + id + ".draft" + std::string(extension));
}

inline DraftWrite publishDraft(const std::filesystem::path& path, std::string bytes, io::DocumentText previous)
{
    DraftWrite result;
    try {
        if (io::writeDocument(path, bytes, result.error, &previous) == io::DocumentWrite::Saved) {
            result.version = std::move(bytes);
            return result;
        }
    } catch (const std::exception& error) {
        result.error = error.what();
    }
    result.version = std::move(previous);
    return result;
}

inline std::expected<void, std::string> removePublishedDraft(const std::filesystem::path& path,
    const std::string& version)
{
    std::string error;
    io::DocumentText disk;
    if (!io::readDocument(path, disk, error)) { return std::unexpected(error); }
    if (!disk) { return {}; }
    if (*disk != version) { return std::unexpected("Changed draft kept: " + io::pathUtf8(path)); }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    if (ec) { return std::unexpected("Cannot remove draft: " + io::pathUtf8(path)); }
    return {};
}

inline std::expected<std::vector<RecoveryEntry>, std::string> findDrafts(const std::filesystem::path& directory,
    const std::array<DraftSlot, kDocuments.size()>& active)
{
    std::vector<RecoveryEntry> entries;
    std::error_code ec;
    auto it = std::filesystem::directory_iterator(directory, ec);
    if (ec == std::errc::no_such_file_or_directory) { return entries; }
    for (; !ec && it != std::filesystem::directory_iterator(); it.increment(ec)) {
        const auto& path = it->path();
        if (std::ranges::any_of(active, [&](const auto& slot) { return path == slot.path; })) { continue; }
        if (it->symlink_status(ec).type() != std::filesystem::file_type::regular) {
            if (ec) { break; }
            continue;
        }
        const auto filename = io::pathUtf8(path.filename());
        for (auto document : kDocuments) {
            if (filename.ends_with(std::string(".draft") + documentExtension(document))) {
                const auto time = it->last_write_time(ec);
                if (!ec) { entries.push_back({document, path, time}); }
                break;
            }
        }
        if (ec) { break; }
    }
    if (ec) { return std::unexpected("Cannot list drafts: " + io::pathUtf8(directory)); }
    std::ranges::sort(entries, std::greater{}, &RecoveryEntry::modified);
    return entries;
}

} // namespace metallic::editor
