#include "Runtime/Render/Core/DisplayOutput.h"

#include <gtest/gtest.h>
#include <limits>

namespace metallic::tests {
namespace {

TEST(DisplayLuminance, WindowsMonitorChangeReplacesWhiteAndAbsolutePeak)
{
    const auto primary = render::displayLuminanceFromWindows(true, 3000, 1160.0f);
    const auto secondary = render::displayLuminanceFromWindows(true, 4800, 380.0f);
    EXPECT_EQ(primary.sdrWhiteNits, 240.0f);
    EXPECT_EQ(primary.reportedPeakNits, 1160.0f);
    EXPECT_TRUE(secondary.hdrEnabled);
    EXPECT_EQ(secondary.sdrWhiteNits, 384.0f);
    EXPECT_EQ(secondary.reportedPeakNits, 380.0f);
    const auto followed = render::withSystemPaperWhite({.mode = render::DisplayOutputMode::HDR_scRGB}, secondary);
    EXPECT_FLOAT_EQ(followed.paperWhiteNits, 384.0f);
    EXPECT_FLOAT_EQ(followed.peakNits, 1000.0f);
    EXPECT_TRUE(secondary.exceedsReportedPeak(followed.paperWhiteNits));
    EXPECT_TRUE(secondary.exceedsReportedPeak(followed.peakNits));
    EXPECT_FALSE(render::usableReportedDisplayPeak(followed, secondary));
    EXPECT_FLOAT_EQ(render::withSystemPaperWhite(followed, primary).paperWhiteNits, 240.0f);
}

TEST(DisplayLuminance, WindowsMissingWhiteAndPeakAreIndependent)
{
    const auto missingWhite = render::displayLuminanceFromWindows(true, 0, 800.0f);
    EXPECT_FALSE(missingWhite.sdrWhiteNits);
    EXPECT_EQ(missingWhite.reportedPeakNits, 800.0f);
    for (float peak : {0.0f, -1.0f, std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
        const auto missingPeak = render::displayLuminanceFromWindows(true, 3000, peak);
        EXPECT_TRUE(missingPeak.hdrEnabled);
        EXPECT_EQ(missingPeak.sdrWhiteNits, 240.0f);
        EXPECT_FALSE(missingPeak.reportedPeakNits);
    }
    EXPECT_FALSE(render::displayLuminanceFromWindows(false, 1000, 800.0f).reportedPeakNits);
}

TEST(DisplayLuminance, ConvertsSDLWhiteAndHeadroom)
{
    const auto display = render::displayLuminanceFromScRGB(true, 2.5f, 4.0f);
    EXPECT_TRUE(display.hdrEnabled);
    ASSERT_TRUE(display.sdrWhiteNits);
    ASSERT_TRUE(display.reportedPeakNits);
    EXPECT_FLOAT_EQ(*display.sdrWhiteNits, 200.0f);
    EXPECT_FLOAT_EQ(*display.reportedPeakNits, 800.0f);
    EXPECT_FALSE(display.exceedsReportedPeak(800.0f));
    EXPECT_TRUE(display.exceedsReportedPeak(801.0f));
}

TEST(DisplayLuminance, DoesNotInventAnUnavailablePeak)
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float inf = std::numeric_limits<float>::infinity();
    for (const float white : {0.0f, -1.0f, nan, inf, std::numeric_limits<float>::max()}) {
        const auto display = render::displayLuminanceFromScRGB(true, white, 4.0f);
        EXPECT_FALSE(display.sdrWhiteNits);
        EXPECT_FALSE(display.reportedPeakNits);
    }
    for (const float headroom : {-1.0f, 0.0f, 1.0f, nan, inf, std::numeric_limits<float>::max()}) {
        const auto display = render::displayLuminanceFromScRGB(true, 1.0f, headroom);
        EXPECT_EQ(display.sdrWhiteNits, 80.0f);
        EXPECT_FALSE(display.reportedPeakNits);
        EXPECT_FALSE(display.exceedsReportedPeak(1000.0f));
    }
    const auto disabled = render::displayLuminanceFromScRGB(false, 2.5f, 4.0f);
    EXPECT_FALSE(disabled.hdrEnabled);
    EXPECT_EQ(disabled.sdrWhiteNits, 200.0f);
    EXPECT_FALSE(disabled.reportedPeakNits);
}

TEST(DisplayLuminance, FollowsOnlyUsableSystemWhite)
{
    const render::DisplayOutputParameters output{
        .mode = render::DisplayOutputMode::HDR_scRGB, .paperWhiteNits = 203.0f, .peakNits = 400.0f};
    for (const float unavailableWhite : {0.0f, 0.5f, 126.0f}) {
        const auto display = render::displayLuminanceFromScRGB(true, unavailableWhite, 2.0f);
        EXPECT_EQ(render::withSystemPaperWhite(output, display), output);
    }
    const auto display = render::displayLuminanceFromScRGB(true, 6.25f, 2.0f);
    const auto effective = render::withSystemPaperWhite(output, display);
    EXPECT_FLOAT_EQ(effective.paperWhiteNits, 500.0f);
    EXPECT_FLOAT_EQ(effective.peakNits, 500.0f);
    EXPECT_TRUE(effective.valid());
}

TEST(DisplayLuminance, SuggestsOnlyAValidOptInTarget)
{
    const render::DisplayOutputParameters output{.mode = render::DisplayOutputMode::HDR10_PQ};
    const auto display = render::displayLuminanceFromScRGB(true, 2.5f, 4.0f);
    EXPECT_EQ(render::usableReportedDisplayPeak(output, display), 800.0f);
    EXPECT_FLOAT_EQ(output.peakNits, 1000.0f);
    EXPECT_TRUE(display.exceedsReportedPeak(output.peakNits));
    EXPECT_FALSE(display.exceedsReportedPeak(output.paperWhiteNits));
    EXPECT_FALSE(render::usableReportedDisplayPeak(output, render::displayLuminanceFromScRGB(true, 1.0f, 2.0f)));
    EXPECT_FALSE(render::usableReportedDisplayPeak(output, render::displayLuminanceFromScRGB(true, 1.0f, 126.0f)));
    EXPECT_FALSE(render::usableReportedDisplayPeak(output, render::displayLuminanceFromScRGB(true, 1.0f, 1.0f)));
}

} // namespace
} // namespace metallic::tests
