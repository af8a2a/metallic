#pragma once

#include "Runtime/IO/Utf8Path.h"

#include <atomic>
#include <cerrno>
#include <cstdint>
#include <fstream>
#include <optional>
#include <system_error>
#include <utility>

#if defined(_WIN32)
// Do not expose the legacy Win16 pointer qualifiers as macros in callers.
#pragma push_macro("near")
#pragma push_macro("far")
#include <Windows.h>
#pragma pop_macro("far")
#pragma pop_macro("near")
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace metallic::io {

// An absent file is distinct from a zero-byte file. Keep the exact input
// bytes, so coarse timestamps and equal-sized edits cannot hide a conflict.
using DocumentText = std::optional<std::string>;

namespace detail {

inline std::string documentError(std::string_view action, const std::filesystem::path& path,
    std::error_code ec = {})
{
    std::string message(action);
    if (ec) {
        // The platform's narrow error description may not be UTF-8.
        message += " (" + std::string(ec.category().name()) + " error " + std::to_string(ec.value()) + ")";
    }
    return message + ": " + pathUtf8(path);
}

} // namespace detail

inline bool readDocument(const std::filesystem::path& path, DocumentText& text, std::string& error)
{
    std::error_code ec;
    const auto size = std::filesystem::file_size(path, ec);
    if (ec == std::errc::no_such_file_or_directory) {
        text.reset();
        return true;
    }
    if (ec || !std::in_range<std::streamsize>(size) || size > std::string{}.max_size()) {
        error = detail::documentError("Cannot determine document size", path, ec);
        return false;
    }
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        error = detail::documentError("Cannot open document", path, {errno, std::generic_category()});
        return false;
    }
    std::string bytes(static_cast<size_t>(size), '\0');
    if (!file.read(bytes.data(), static_cast<std::streamsize>(size)) ||
        file.peek() != std::char_traits<char>::eof() || file.bad()) {
        error = "Cannot read complete document: " + pathUtf8(path);
        return false;
    }
    text = std::move(bytes);
    return true;
}

enum class DocumentWrite { Saved, Conflict, Failed };

namespace detail {

// Serialize the compare-and-replace step across editor processes, including
// when there is no destination yet. Never open an existing lock for truncation.
struct DocumentWriteLock {
    DocumentWriteLock() = default;
    DocumentWriteLock(const DocumentWriteLock&) = delete;
    DocumentWriteLock& operator=(const DocumentWriteLock&) = delete;
#if defined(_WIN32)
    HANDLE handle = INVALID_HANDLE_VALUE;
    std::error_code acquire(std::filesystem::path target)
    {
        target += L".saving.tmp";
        handle = CreateFileW(target.c_str(), GENERIC_WRITE | DELETE, 0, nullptr, CREATE_NEW,
            FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
        if (handle == INVALID_HANDLE_VALUE) { return {static_cast<int>(GetLastError()), std::system_category()}; }
        return {};
    }
    ~DocumentWriteLock() { if (handle != INVALID_HANDLE_VALUE) { CloseHandle(handle); } }
#else
    int fd = -1;
    std::error_code acquire(const std::filesystem::path& target)
    {
        fd = ::open(target.has_parent_path() ? target.parent_path().c_str() : ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (fd < 0 || ::flock(fd, LOCK_EX) != 0) { return {errno, std::generic_category()}; }
        return {};
    }
    ~DocumentWriteLock() { if (fd >= 0) { ::close(fd); } }
#endif
};

struct TemporaryDocument {
    TemporaryDocument() = default;
    TemporaryDocument(const TemporaryDocument&) = delete;
    TemporaryDocument& operator=(const TemporaryDocument&) = delete;
    std::filesystem::path path;
    ~TemporaryDocument()
    {
        if (!path.empty()) {
            std::error_code ignored;
            std::filesystem::remove(path, ignored);
        }
    }
};

} // namespace detail

// nullptr permits replacement, an empty expected value requires a new file.
// Finish serialization before calling this function, including JSON validation.
inline DocumentWrite writeDocument(const std::filesystem::path& path, std::string_view bytes,
    std::string& error, const DocumentText* expected = nullptr, DocumentText* conflict = nullptr)
{
    const auto fail = [&](std::string_view action, std::error_code ec) {
        error = detail::documentError(action, path, ec);
        return DocumentWrite::Failed;
    };
    const auto checkVersion = [&]() {
        DocumentText disk;
        if (!readDocument(path, disk, error)) { return DocumentWrite::Failed; }
        if (disk == *expected) { return DocumentWrite::Saved; }
        if (conflict) { *conflict = std::move(disk); }
        error = "Document changed on disk: " + pathUtf8(path);
        return DocumentWrite::Conflict;
    };
    if (expected && *expected && **expected == bytes) { return checkVersion(); }
    std::error_code ec;
    if (path.has_parent_path()) {
        std::filesystem::create_directories(path.parent_path(), ec);
        if (ec) { return fail("Cannot create document directory", ec); }
    }
    static std::atomic<uint64_t> sequence{0};
#if defined(_WIN32)
    const auto pid = GetCurrentProcessId();
#else
    const auto pid = ::getpid();
#endif
    auto temp = path;
    temp += "." + std::to_string(pid) + "." + std::to_string(sequence.fetch_add(1)) + ".tmp";
    detail::TemporaryDocument cleanup;
    std::ofstream file(temp, std::ios::binary | std::ios::noreplace);
    if (!file) { return fail("Cannot create temporary document", {errno, std::generic_category()}); }
    cleanup.path = std::move(temp);
    file.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    file.flush();
    file.close();
    if (!file) { return fail("Cannot write or close temporary document", {errno, std::generic_category()}); }

    detail::DocumentWriteLock lock;
    if (auto lockError = lock.acquire(path)) { return fail("Cannot lock document for saving", lockError); }
    if (expected) {
        const auto result = checkVersion();
        if (result != DocumentWrite::Saved) { return result; }
    }
    const bool createOnly = expected && !*expected;
#if defined(_WIN32)
    const DWORD flags = MOVEFILE_WRITE_THROUGH | (createOnly ? 0 : MOVEFILE_REPLACE_EXISTING);
    if (!MoveFileExW(cleanup.path.c_str(), path.c_str(), flags)) {
        return fail("Cannot publish document", {static_cast<int>(GetLastError()), std::system_category()});
    }
#else
    if (createOnly) {
        std::filesystem::create_hard_link(cleanup.path, path, ec);
        if (ec) { return fail("Cannot create document", ec); }
        return DocumentWrite::Saved;
    }
    std::filesystem::rename(cleanup.path, path, ec);
    if (ec) { return fail("Cannot replace document", ec); }
#endif
    cleanup.path.clear();
    return DocumentWrite::Saved;
}

} // namespace metallic::io
