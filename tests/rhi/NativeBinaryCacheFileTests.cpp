#include "Runtime/Render/GAPI/NativeBinaryCacheFile.h"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <fstream>
#include <iterator>

namespace metallic::render::detail {
namespace {

class NativeBinaryCacheFile : public testing::Test {
protected:
    std::filesystem::path directory;
    std::filesystem::path path;
    NativeBinaryCacheData data;

    void SetUp() override
    {
        static std::atomic<uint64_t> sequence{0};
        directory = std::filesystem::temp_directory_path() / ("MetallicNativeBinaryTests-" +
            std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + "-" + std::to_string(sequence.fetch_add(1)));
        path = directory / "nested" / "program.pipelinebin";
        data = {.compatibilityKey = {1, 2, 3}, .programHash = 42, .kind = 2,
            .entries = {{{7, 8}, {9, 10, 11}}, {{12}, {13, 14}}}};
    }

    void TearDown() override
    {
        std::error_code error;
        std::filesystem::remove_all(directory, error);
    }
};

TEST_F(NativeBinaryCacheFile, PreservesOrderedKeysAndReplacesAtomically)
{
    std::string reason;
    ASSERT_TRUE(saveNativeBinaryCacheFile(path, data, reason)) << reason;
    data.entries[1].data = {33, 44, 55, 66};
    ASSERT_TRUE(saveNativeBinaryCacheFile(path, data, reason)) << reason;
    NativeBinaryCacheData loaded;
    ASSERT_EQ(loadNativeBinaryCacheFile(path, data, loaded, reason), NativeBinaryCacheLoadStatus::Loaded) << reason;
    ASSERT_EQ(loaded.entries.size(), 2);
    EXPECT_EQ(loaded.entries[0].key, data.entries[0].key);
    EXPECT_EQ(loaded.entries[1].data, data.entries[1].data);
    EXPECT_EQ(std::distance(std::filesystem::directory_iterator(path.parent_path()), std::filesystem::directory_iterator{}), 1);
}

TEST_F(NativeBinaryCacheFile, RejectsChangedCompatibilityAndProgramAndKind)
{
    std::string reason;
    ASSERT_TRUE(saveNativeBinaryCacheFile(path, data, reason));
    for (uint32_t variant = 0; variant < 3; ++variant) {
        auto expected = data;
        if (variant == 0) { expected.compatibilityKey[0] ^= 1; }
        if (variant == 1) { ++expected.programHash; }
        if (variant == 2) { ++expected.kind; }
        NativeBinaryCacheData loaded;
        EXPECT_EQ(loadNativeBinaryCacheFile(path, expected, loaded, reason), NativeBinaryCacheLoadStatus::Incompatible);
        EXPECT_TRUE(loaded.entries.empty());
    }
}

TEST_F(NativeBinaryCacheFile, RejectsCorruptionAndTruncationBeforeImport)
{
    std::string reason;
    ASSERT_TRUE(saveNativeBinaryCacheFile(path, data, reason));
    std::ifstream input(path, std::ios::binary);
    const std::vector<uint8_t> original{std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
    input.close();
    for (uint32_t variant = 0; variant < 3; ++variant) {
        auto bytes = original;
        if (variant == 0) { bytes[bytes.size() / 2] ^= 1; }
        if (variant == 1) { bytes.resize(24); }
        if (variant == 2) { bytes.push_back(0); }
        std::ofstream output(path, std::ios::binary | std::ios::trunc);
        output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size()); output.close();
        NativeBinaryCacheData loaded;
        EXPECT_EQ(loadNativeBinaryCacheFile(path, data, loaded, reason), NativeBinaryCacheLoadStatus::Invalid);
        EXPECT_TRUE(loaded.entries.empty());
    }
}

TEST_F(NativeBinaryCacheFile, RejectsEmptyAndExcessEntriesAndKeepsGoodFile)
{
    std::string reason;
    ASSERT_TRUE(saveNativeBinaryCacheFile(path, data, reason));
    for (uint32_t variant = 0; variant < 3; ++variant) {
        auto invalid = data;
        if (variant == 0) { invalid.entries[0].data.clear(); }
        if (variant == 1) { invalid.entries.resize(65, invalid.entries[0]); }
        if (variant == 2) { invalid.compatibilityKey.resize(257); }
        EXPECT_FALSE(saveNativeBinaryCacheFile(path, invalid, reason));
    }
    NativeBinaryCacheData loaded;
    EXPECT_EQ(loadNativeBinaryCacheFile(path, data, loaded, reason), NativeBinaryCacheLoadStatus::Loaded);
}

TEST_F(NativeBinaryCacheFile, PrunesOldestBinaryFilesWhilePreservingActiveEntry)
{
    std::string reason;
    const auto oldest = directory / "compat-a" / "0001.pipelinebin";
    const auto middle = directory / "compat-b" / "0002.computeshaderbin";
    const auto newest = directory / "compat-b" / "0003.pipelinebin";
    const auto unrelated = directory / "compat-b" / "keep.txt";

    ASSERT_TRUE(saveNativeBinaryCacheFile(oldest, data, reason)) << reason;
    ASSERT_TRUE(saveNativeBinaryCacheFile(middle, data, reason)) << reason;
    ASSERT_TRUE(saveNativeBinaryCacheFile(newest, data, reason)) << reason;
    {
        std::ofstream extra(unrelated, std::ios::binary);
        extra << "unrelated file must never be pruned";
    }

    const auto now = std::filesystem::file_time_type::clock::now();
    std::filesystem::last_write_time(oldest, now - std::chrono::seconds(30));
    std::filesystem::last_write_time(middle, now - std::chrono::seconds(20));
    std::filesystem::last_write_time(newest, now - std::chrono::seconds(10));

    const uint64_t oneFileBytes = std::filesystem::file_size(newest);
    const size_t removed = pruneNativeBinaryCacheDirectory(directory, oneFileBytes + 1, newest);
    EXPECT_EQ(removed, 2u);
    EXPECT_FALSE(std::filesystem::exists(oldest));
    EXPECT_FALSE(std::filesystem::exists(middle));
    EXPECT_TRUE(std::filesystem::exists(newest));
    EXPECT_TRUE(std::filesystem::exists(unrelated));
    // Empty parent directory compat-a should also be cleaned up.
    EXPECT_FALSE(std::filesystem::exists(oldest.parent_path()));
}

} // namespace
} // namespace metallic::render::detail
