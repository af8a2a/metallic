#include "Runtime/Render/Streamer/MeshletStreamPrefetch.h"

#include <gtest/gtest.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <unordered_map>
#include <vector>

namespace {
using namespace metallic::render;

MeshletStreamPrefetchCamera translated(float x, float y = 0, float z = 0)
{
    MeshletStreamPrefetchCamera camera;
    camera.eye = {x, y, z};
    camera.center = {x, y, z - 1};
    return camera;
}

MeshletStreamPrefetchCamera yawed(float degrees)
{
    MeshletStreamPrefetchCamera camera;
    const double angle = double(degrees) * 0.017453292519943295;
    camera.center = {float(-std::sin(angle)), 0, float(-std::cos(angle))};
    return camera;
}

TEST(MeshletStreamPrefetch, DemandReserveCoversQueuedBatchesUpToReclaimPressure)
{
    constexpr uint64_t mib = 1024 * 1024;
    constexpr uint64_t pressure = 32 * mib;
    EXPECT_EQ(meshletStreamPrefetchReserveBytes(pressure, 8 * mib, mib, 3), 24 * mib);
    EXPECT_EQ(meshletStreamPrefetchReserveBytes(pressure, 8 * mib, mib, 4), pressure);
    EXPECT_EQ(meshletStreamPrefetchReserveBytes(pressure, 8 * mib, mib, 5), pressure);
    EXPECT_EQ(meshletStreamPrefetchReserveBytes(pressure, 0, mib, 3), pressure);
    EXPECT_EQ(meshletStreamPrefetchReserveBytes(pressure, 1, mib, 3), 3 * mib);
    EXPECT_EQ(meshletStreamPrefetchReserveBytes(pressure, UINT64_MAX, mib, 3), pressure);
}

TEST(MeshletStreamPrefetch, TranslationUsesMeasuredDemandLatencyInMilliseconds)
{
    MeshletStreamPrefetchPredictor predictor;
    const auto first = predictor.update(translated(0), 0.02, {.count = 20, .p95 = 80});
    EXPECT_TRUE(first.historyReset);
    EXPECT_FALSE(first.active);
    const auto result = predictor.update(translated(0.04f), 0.02, {.count = 20, .p95 = 80});
    EXPECT_TRUE(result.active);
    EXPECT_TRUE(result.measuredLatency);
    EXPECT_FALSE(result.historyReset);
    EXPECT_NEAR(result.horizonSeconds, 0.1, 1e-9);
    EXPECT_NEAR(result.linearSpeed, 2, 1e-6);
    EXPECT_NEAR(result.translationDistance, 0.2, 1e-6);
    EXPECT_NEAR(result.camera.eye[0], 0.24f, 1e-6f);
    EXPECT_NEAR(result.camera.center[0], 0.24f, 1e-6f);
    EXPECT_FLOAT_EQ(result.camera.center[2], -1);
}

TEST(MeshletStreamPrefetch, ForecastScalesWithLatencyAndIsBounded)
{
    MeshletStreamPrefetchPredictor predictor;
    predictor.update(translated(0), 0.01, {});
    const auto early = predictor.update(translated(0.01f), 0.01, {.count = 10, .p95 = 20});
    const auto late = predictor.update(translated(0.02f), 0.01, {.count = 20, .p95 = 200});
    EXPECT_GT(late.translationDistance, early.translationDistance * 6);
    EXPECT_NEAR(late.horizonSeconds, 0.21, 1e-9);
    const auto stalled = predictor.update(translated(1.02f), 0.01, {.count = 30, .p95 = 100000});
    EXPECT_DOUBLE_EQ(stalled.horizonSeconds, 0.25);
    EXPECT_DOUBLE_EQ(stalled.translationDistance, 2);
    EXPECT_NEAR(stalled.camera.eye[0], 3.02f, 1e-6f);
}

TEST(MeshletStreamPrefetch, MissingOrInvalidLatencyUsesExplicitFallback)
{
    MeshletStreamPrefetchPredictor predictor;
    predictor.update(translated(0), 0.02, {});
    auto result = predictor.update(translated(0.01f), 0.02, {.p95 = 900});
    EXPECT_FALSE(result.measuredLatency);
    EXPECT_NEAR(result.horizonSeconds, 0.12, 1e-9);
    result = predictor.update(translated(0.02f), 0.02,
        {.count = 1, .p95 = std::numeric_limits<double>::quiet_NaN()});
    EXPECT_FALSE(result.measuredLatency);
    EXPECT_NEAR(result.horizonSeconds, 0.12, 1e-9);
    result = predictor.update(translated(0.03f), 0.02, {.count = 1, .p95 = 0});
    EXPECT_TRUE(result.measuredLatency);
    EXPECT_DOUBLE_EQ(result.horizonSeconds, 0.025);
}

TEST(MeshletStreamPrefetch, StopsImmediatelyWithoutResidualVelocity)
{
    MeshletStreamPrefetchPredictor predictor;
    predictor.update(translated(0), 0.02, {});
    EXPECT_TRUE(predictor.update(translated(0.2f), 0.02, {}).active);
    const auto stopped = predictor.update(translated(0.2f), 0.02, {});
    EXPECT_FALSE(stopped.active);
    EXPECT_DOUBLE_EQ(stopped.translationDistance, 0);
    EXPECT_EQ(stopped.camera.eye, translated(0.2f).eye);
}

TEST(MeshletStreamPrefetch, PredictsYawAndCapsAngularLead)
{
    MeshletStreamPrefetchPredictor predictor;
    predictor.update(yawed(0), 0.02, {});
    const auto result = predictor.update(yawed(2), 0.02, {.count = 20, .p95 = 80});
    EXPECT_TRUE(result.active);
    EXPECT_NEAR(result.angularSpeedDegrees, 100, 1e-4);
    EXPECT_NEAR(result.rotationDegrees, 10, 1e-5);
    EXPECT_NEAR(result.camera.center[0], yawed(12).center[0], 1e-6f);
    EXPECT_NEAR(result.camera.center[2], yawed(12).center[2], 1e-6f);
    const auto fast = predictor.update(yawed(7), 0.02, {.count = 20, .p95 = 1000});
    EXPECT_DOUBLE_EQ(fast.rotationDegrees, 20);
    EXPECT_NEAR(fast.camera.center[0], yawed(27).center[0], 1e-6f);
}

TEST(MeshletStreamPrefetch, PredictsRollAndKeepsOrthonormalBasis)
{
    MeshletStreamPrefetchPredictor predictor;
    MeshletStreamPrefetchCamera camera;
    predictor.update(camera, 0.02, {});
    const double angle = 2 * 0.017453292519943295;
    camera.up = {float(-std::sin(angle)), float(std::cos(angle)), 0};
    const auto result = predictor.update(camera, 0.02, {.count = 20, .p95 = 80});
    EXPECT_TRUE(result.active);
    EXPECT_NEAR(result.rotationDegrees, 10, 1e-5);
    EXPECT_NEAR(result.camera.up[0], -std::sin(angle * 6), 1e-6f);
    EXPECT_NEAR(result.camera.up[1], std::cos(angle * 6), 1e-6f);
    EXPECT_NEAR(result.camera.up[0] * result.camera.up[0] + result.camera.up[1] * result.camera.up[1], 1, 1e-6f);
    EXPECT_NEAR(result.camera.center[0], 0, 1e-6f);
    EXPECT_NEAR(result.camera.center[2], -1, 1e-6f);
}

TEST(MeshletStreamPrefetch, OrthographicPredictionPreservesProjectionAndFocus)
{
    MeshletStreamPrefetchPredictor predictor;
    auto camera = translated(0);
    camera.orthographic = true;
    camera.orthoHeight = 17;
    camera.center[2] = -5;
    predictor.update(camera, 0.02, {});
    camera.eye[0] = camera.center[0] = 0.04f;
    const auto result = predictor.update(camera, 0.02, {.count = 20, .p95 = 80});
    EXPECT_TRUE(result.active);
    EXPECT_TRUE(result.camera.orthographic);
    EXPECT_FLOAT_EQ(result.camera.orthoHeight, 17);
    EXPECT_FLOAT_EQ(result.camera.center[2], -5);
    EXPECT_NEAR(result.camera.eye[0], 0.24f, 1e-6f);
}

TEST(MeshletStreamPrefetch, TeleportAndCameraCutRebaseWithoutExtrapolation)
{
    MeshletStreamPrefetchPredictor predictor;
    predictor.update(translated(0), 0.02, {});
    auto result = predictor.update(translated(100), 0.02, {});
    EXPECT_TRUE(result.historyReset);
    EXPECT_FALSE(result.active);
    EXPECT_EQ(result.camera.eye, translated(100).eye);
    result = predictor.update(translated(100.1f), 0.02, {});
    EXPECT_FALSE(result.historyReset);
    EXPECT_TRUE(result.active);
    result = predictor.update(translated(100.2f), 0.02, {}, true);
    EXPECT_TRUE(result.historyReset);
    EXPECT_FALSE(result.active);
    predictor.reset();
    result = predictor.update(translated(100.3f), 0.02, {});
    EXPECT_TRUE(result.historyReset);
    EXPECT_FALSE(result.active);
}

TEST(MeshletStreamPrefetch, LargeTurnsAndProjectionChangesResetHistory)
{
    MeshletStreamPrefetchPredictor predictor;
    predictor.update(yawed(0), 0.02, {});
    const auto turn = predictor.update(yawed(90), 0.02, {});
    EXPECT_TRUE(turn.historyReset);
    EXPECT_FALSE(turn.active);
    auto camera = yawed(91);
    EXPECT_TRUE(predictor.update(camera, 0.02, {}).active);
    camera.orthographic = true;
    EXPECT_TRUE(predictor.update(camera, 0.02, {}).historyReset);
    camera.orthoHeight = 12;
    EXPECT_TRUE(predictor.update(camera, 0.02, {}).historyReset);
    camera.fovDegrees = 75;
    EXPECT_TRUE(predictor.update(camera, 0.02, {}).historyReset);
}

TEST(MeshletStreamPrefetch, InvalidTimeAndCameraCannotPoisonLaterForecast)
{
    for (const double delta : {0.0, -1.0, 1.0, std::numeric_limits<double>::quiet_NaN()}) {
        MeshletStreamPrefetchPredictor predictor;
        predictor.update(translated(0), 0.02, {});
        const auto invalid = predictor.update(translated(0.1f), delta, {});
        EXPECT_FALSE(invalid.active);
        EXPECT_TRUE(invalid.historyReset);
        const auto next = predictor.update(translated(0.2f), 0.02, {});
        EXPECT_TRUE(next.active);
        EXPECT_NEAR(next.linearSpeed, 5, 1e-5);
    }
    MeshletStreamPrefetchPredictor predictor;
    predictor.update(translated(0), 0.02, {});
    auto camera = translated(0.1f);
    camera.eye[0] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_FALSE(predictor.update(camera, 0.02, {}).active);
    EXPECT_TRUE(predictor.update(translated(0.2f), 0.02, {}).historyReset);
    EXPECT_TRUE(predictor.update(translated(0.3f), 0.02, {}).active);
    camera = translated(0.4f);
    camera.up = {0, 0, 1};
    EXPECT_FALSE(predictor.update(camera, 0.02, {}).active);
    camera.center = camera.eye;
    EXPECT_FALSE(predictor.update(camera, 0.02, {}).active);
}

TEST(MeshletStreamPrefetch, RotationCanCrossTheAngleWrapWithoutBecomingACut)
{
    MeshletStreamPrefetchPredictor predictor;
    predictor.update(yawed(179), 0.02, {});
    const auto result = predictor.update(yawed(-179), 0.02, {.count = 20, .p95 = 80});
    EXPECT_FALSE(result.historyReset);
    EXPECT_TRUE(result.active);
    EXPECT_NEAR(result.rotationDegrees, 10, 1e-5);
    EXPECT_NEAR(result.camera.center[0], yawed(-169).center[0], 1e-6f);
    EXPECT_NEAR(result.camera.center[2], yawed(-169).center[2], 1e-6f);
}

TEST(MeshletStreamPrefetch, RecentLatencyExpiresAndRejectsClockReversal)
{
    MeshletStreamLatencyTracker tracker;
    tracker.request(0, 1, 1, false, 1'000'000);
    tracker.complete(0, 2, 1'080'500);
    auto recent = tracker.recentDemandLatency(1'080'500);
    ASSERT_EQ(recent.count, 1u);
    EXPECT_DOUBLE_EQ(recent.p95, 80.5);
    EXPECT_DOUBLE_EQ(recent.mean, 80.5);
    EXPECT_EQ(tracker.recentDemandLatency(1'080'499).count, 0u);
    EXPECT_EQ(tracker.recentDemandLatency(6'080'500).count, 1u);
    EXPECT_EQ(tracker.recentDemandLatency(6'080'501).count, 0u);
    // Historical profiling remains cumulative after the prediction sample expires.
    EXPECT_EQ(tracker.snapshot(6'080'501).milliseconds[size_t(MeshletStreamLatencyStage::DemandToDrawable)].count, 1u);
}

TEST(MeshletStreamPrefetch, RecentLatencyRingRetainsOnlyTheLatest64Completions)
{
    MeshletStreamLatencyTracker tracker;
    for (uint32_t page = 0; page < 80; ++page) {
        tracker.request(page, 1, 1, false, 1'000'000);
        tracker.complete(page, 2, 1'000'000 + (page + 1) * 1000);
    }
    const auto recent = tracker.recentDemandLatency(1'080'000);
    ASSERT_EQ(recent.count, 64u);
    // The remaining durations are 17..80 ms, with nearest-rank percentiles.
    EXPECT_DOUBLE_EQ(recent.p50, 48);
    EXPECT_DOUBLE_EQ(recent.p95, 77);
    EXPECT_DOUBLE_EQ(recent.p99, 80);
    EXPECT_DOUBLE_EQ(recent.maximum, 80);
    EXPECT_DOUBLE_EQ(recent.mean, 48.5);
}

TEST(MeshletStreamPrefetch, PurePrefetchDoesNotTrainDemandAndPromotionStartsAtDemand)
{
    MeshletStreamLatencyTracker tracker;
    tracker.request(0, 1, 1, true, 1'000'000);
    tracker.complete(0, 2, 2'000'000);
    EXPECT_EQ(tracker.recentDemandLatency(2'000'000).count, 0u);
    tracker.request(1, 1, 1, true, 2'000'000);
    tracker.request(1, 2, 2, false, 2'800'000);
    tracker.complete(1, 3, 2'850'000);
    const auto recent = tracker.recentDemandLatency(2'850'000);
    ASSERT_EQ(recent.count, 1u);
    EXPECT_DOUBLE_EQ(recent.p95, 50);
    // Retirement also makes duplicate completion harmless.
    tracker.complete(1, 4, 2'900'000);
    EXPECT_EQ(tracker.recentDemandLatency(2'900'000).count, 1u);
}

TEST(MeshletStreamPrefetch, RequestBatchMatchesReferenceAcrossPromotionCancelExpiryAndPageReuse)
{
    for (const uint64_t grace : {2u, 8u, 300u}) {
        MeshletStreamLatencyTracker batchTracker(grace);
        MeshletStreamLatencyTracker legacyTracker(grace);
        std::unordered_map<uint32_t, MeshletStreamLatencyTracker::Request> oracle;
        std::array<MeshletStreamLatencyHistogram, size_t(MeshletStreamLatencyStage::Count)> histograms{};
        MeshletStreamLatencyHistogram demandFrames;
        uint64_t abandonedDemand = 0, abandonedPrefetch = 0;
        uint64_t frame = 0;

        for (uint32_t iteration = 1; iteration <= 300; ++iteration) {
            frame += (iteration % 97 == 0) ? 513u : 1u;
            const uint64_t now = (frame + 1000u) * 1000u;
            batchTracker.frameTimes[frame % 256] = {frame, now};
            legacyTracker.frameTimes[frame % 256] = {frame, now};
            const auto inFlight = [frame](uint32_t id) { return ((frame / 5u + id) % 11u) < 3u; };

            batchTracker.expire(frame, inFlight);
            legacyTracker.expire(frame, inFlight);
            for (auto it = oracle.begin(); it != oracle.end();) {
                if (!inFlight(it->first) && frame - it->second.lastSeenFrame > grace) {
                    if (it->second.demandTime != 0) { ++abandonedDemand; }
                    else { ++abandonedPrefetch; }
                    it = oracle.erase(it);
                } else {
                    ++it;
                }
            }

            const uint64_t source = frame > (iteration % 4u) ? frame - (iteration % 4u) : 0u;
            const auto batch = batchTracker.beginRequestBatch(source, frame, now);
            const auto& stamp = batchTracker.frameTimes[source % 256];
            const uint64_t start = stamp[0] == source && stamp[1] != 0 ? stamp[1] : now;

            for (uint32_t n = 0; n < 64; ++n) {
                const uint32_t page = ((iteration * 19u + n * 7u) % 173u) * 1027u;
                const bool prefetch = ((iteration + n) % 3u) == 0u;
                auto& expected = oracle[page];
                if (expected.firstTime == 0) {
                    expected.firstTime = start;
                    expected.feedbackTime = now;
                    histograms[size_t(MeshletStreamLatencyStage::Feedback)].observe(now - start);
                }
                expected.lastSeenFrame = frame;
                if (!prefetch && expected.demandTime == 0) {
                    expected.demandTime = start;
                    expected.demandFrame = std::min(source, frame);
                }
                batchTracker.requestInBatch(batch, page, prefetch);
                legacyTracker.request(page, source, frame, prefetch, now);
                if ((n % 7u) == 0u) {
                    // Duplicate and immediate prefetch->demand promotion in the same batch.
                    const bool promote = (n % 14u) == 0u;
                    if (promote && expected.demandTime == 0) {
                        expected.demandTime = start;
                        expected.demandFrame = std::min(source, frame);
                    }
                    batchTracker.requestInBatch(batch, page, promote ? false : prefetch);
                    legacyTracker.request(page, source, frame, promote ? false : prefetch, now);
                }
            }

            for (uint32_t n = 0; n < 14; ++n) {
                const uint32_t page = ((iteration * 11u + n * 13u) % 173u) * 1027u;
                const auto it = oracle.find(page);
                if ((n & 1u) != 0u) {
                    batchTracker.complete(page, frame, now);
                    legacyTracker.complete(page, frame, now);
                    if (it != oracle.end()) {
                        if (it->second.demandTime != 0) {
                            histograms[size_t(MeshletStreamLatencyStage::DemandToDrawable)].observe(now - it->second.demandTime);
                            demandFrames.observe((frame - it->second.demandFrame) * 1000u);
                        } else {
                            histograms[size_t(MeshletStreamLatencyStage::PrefetchToDrawable)].observe(now - it->second.firstTime);
                        }
                    }
                } else {
                    batchTracker.abandon(page);
                    legacyTracker.abandon(page);
                    if (it != oracle.end()) {
                        if (it->second.demandTime != 0) { ++abandonedDemand; }
                        else { ++abandonedPrefetch; }
                    }
                }
                if (it != oracle.end()) { oracle.erase(it); }
            }

            uint32_t expectedPendingDemand = 0;
            double expectedOldest = 0.0;
            for (uint32_t id = 0; id < 173; ++id) {
                const uint32_t page = id * 1027u;
                const auto found = oracle.find(page);
                const auto* batchReq = batchTracker.find(page);
                const auto* legacyReq = legacyTracker.find(page);
                ASSERT_EQ(batchReq != nullptr, found != oracle.end());
                ASSERT_EQ(legacyReq != nullptr, found != oracle.end());
                if (batchReq == nullptr) { continue; }
                const auto& expected = found->second;
                EXPECT_EQ(batchReq->firstTime, expected.firstTime);
                EXPECT_EQ(batchReq->feedbackTime, expected.feedbackTime);
                EXPECT_EQ(batchReq->lastSeenFrame, expected.lastSeenFrame);
                EXPECT_EQ(batchReq->demandTime, expected.demandTime);
                EXPECT_EQ(batchReq->demandFrame, expected.demandFrame);
                EXPECT_EQ(legacyReq->lastSeenFrame, expected.lastSeenFrame);
                EXPECT_EQ(legacyReq->demandTime, expected.demandTime);
                if (expected.demandTime != 0) {
                    ++expectedPendingDemand;
                    expectedOldest = std::max(expectedOldest, double(now - expected.demandTime) / 1000.0);
                }
            }

            const auto snap = batchTracker.snapshot(now);
            const auto legacySnap = legacyTracker.snapshot(now);
            const auto summary = batchTracker.demandLatencySummary();
            const auto& demandStage = snap.milliseconds[size_t(MeshletStreamLatencyStage::DemandToDrawable)];
            ASSERT_TRUE(summary.enabled);
            EXPECT_EQ(snap.pendingDemand, expectedPendingDemand);
            EXPECT_EQ(snap.pendingPrefetch, static_cast<uint32_t>(oracle.size()) - expectedPendingDemand);
            EXPECT_EQ(snap.abandonedDemand, abandonedDemand);
            EXPECT_EQ(snap.abandonedPrefetch, abandonedPrefetch);
            EXPECT_DOUBLE_EQ(snap.oldestPendingDemandMilliseconds, expectedOldest);
            EXPECT_EQ(legacySnap.pendingDemand, snap.pendingDemand);
            EXPECT_EQ(legacySnap.pendingPrefetch, snap.pendingPrefetch);
            EXPECT_EQ(legacySnap.abandonedDemand, snap.abandonedDemand);
            EXPECT_EQ(legacySnap.abandonedPrefetch, snap.abandonedPrefetch);
            EXPECT_EQ(summary.pendingDemand, snap.pendingDemand);
            EXPECT_EQ(summary.pendingPrefetch, snap.pendingPrefetch);
            EXPECT_EQ(summary.abandonedDemand, snap.abandonedDemand);
            EXPECT_EQ(summary.abandonedPrefetch, snap.abandonedPrefetch);
            EXPECT_EQ(summary.demandToDrawable.count, demandStage.count);
            EXPECT_DOUBLE_EQ(summary.demandToDrawable.p50, demandStage.p50);
            EXPECT_DOUBLE_EQ(summary.demandToDrawable.p95, demandStage.p95);
            EXPECT_DOUBLE_EQ(summary.demandToDrawable.p99, demandStage.p99);
            EXPECT_DOUBLE_EQ(summary.demandToDrawable.maximum, demandStage.maximum);
            EXPECT_DOUBLE_EQ(summary.demandToDrawable.mean, demandStage.mean);
            EXPECT_EQ(batchTracker.demandFrames.bins, demandFrames.bins);
            for (size_t s = 0; s < histograms.size(); ++s) {
                EXPECT_EQ(batchTracker.stages[s].bins, histograms[s].bins);
                EXPECT_EQ(batchTracker.stages[s].count, histograms[s].count);
                EXPECT_EQ(batchTracker.stages[s].totalMicroseconds, histograms[s].totalMicroseconds);
                EXPECT_EQ(batchTracker.stages[s].maximumMicroseconds, histograms[s].maximumMicroseconds);
                EXPECT_EQ(legacyTracker.stages[s].bins, histograms[s].bins);
            }
        }
    }

    // Zero timestamp followed by non-zero timestamp must remain identical to legacy request().
    MeshletStreamLatencyTracker zeroBatch(4), zeroLegacy(4);
    const auto b0 = zeroBatch.beginRequestBatch(1, 1, 0);
    zeroBatch.requestInBatch(b0, 42, false);
    zeroLegacy.request(42, 1, 1, false, 0);
    EXPECT_EQ(zeroBatch.demandLatencySummary().pendingDemand, zeroLegacy.snapshot(0).pendingDemand);
    EXPECT_EQ(zeroBatch.demandLatencySummary().pendingPrefetch, zeroLegacy.snapshot(0).pendingPrefetch);
    const auto b1 = zeroBatch.beginRequestBatch(2, 2, 5000);
    zeroBatch.requestInBatch(b1, 42, false);
    zeroLegacy.request(42, 2, 2, false, 5000);
    EXPECT_EQ(zeroBatch.demandLatencySummary().pendingDemand, 1u);
    EXPECT_EQ(zeroBatch.demandLatencySummary().pendingPrefetch, 0u);
    EXPECT_EQ(zeroLegacy.snapshot(5000).pendingDemand, 1u);
    EXPECT_EQ(zeroLegacy.snapshot(5000).pendingPrefetch, 0u);
}

TEST(MeshletStreamPrefetch, RequestBatchZorahScaleSteadyStateEquivalenceAndTiming)
{
    constexpr uint32_t kUniqueRequestsPerFrame = 13550u;
    constexpr uint32_t kWarmupFrames = 10u;
    constexpr uint32_t kMeasuredFrames = 60u;
    constexpr uint32_t kCompletionsPerFrame = 25u;

    std::vector<uint32_t> pages(kUniqueRequestsPerFrame);
    std::vector<uint8_t> prefetchFlags(kUniqueRequestsPerFrame);
    for (uint32_t i = 0; i < kUniqueRequestsPerFrame; ++i) {
        pages[i] = i * 147u + (i % 7u);
        prefetchFlags[i] = (i % 10u) == 0u ? 1u : 0u;
    }

    MeshletStreamLatencyTracker batchTracker(8);
    MeshletStreamLatencyTracker legacyTracker(8);
    uint32_t batchExpiryQueries = 0;
    std::vector<double> batchFrameMs;
    batchFrameMs.reserve(kMeasuredFrames);

    for (uint32_t f = 1; f <= kWarmupFrames + kMeasuredFrames; ++f) {
        const uint64_t now = uint64_t(f + 100u) * 16'667u;
        batchTracker.frameTimes[f % 256] = {f, now};
        legacyTracker.frameTimes[f % 256] = {f, now};
        const bool promoteAll = (f == kWarmupFrames + 20u);

        const auto t0 = std::chrono::steady_clock::now();
        batchTracker.expire(f, [&](uint32_t) { ++batchExpiryQueries; return false; });
        const auto batch = batchTracker.beginRequestBatch(f, f, now);
        for (uint32_t i = 0; i < kUniqueRequestsPerFrame; ++i) {
            batchTracker.requestInBatch(batch, pages[i], promoteAll ? false : (prefetchFlags[i] != 0u));
        }
        const auto t1 = std::chrono::steady_clock::now();
        if (f > kWarmupFrames) {
            batchFrameMs.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }

        legacyTracker.expire(f, [](uint32_t) { return false; });
        for (uint32_t i = 0; i < kUniqueRequestsPerFrame; ++i) {
            legacyTracker.request(pages[i], f, f, promoteAll ? false : (prefetchFlags[i] != 0u), now);
        }

        // Mirror ~25 completed uploads/frame (pages are re-requested on subsequent frames).
        const uint32_t base = ((f - 1u) * kCompletionsPerFrame) % kUniqueRequestsPerFrame;
        for (uint32_t c = 0; c < kCompletionsPerFrame; ++c) {
            const uint32_t page = pages[(base + c) % kUniqueRequestsPerFrame];
            batchTracker.complete(page, f, now + 12'000u);
            legacyTracker.complete(page, f, now + 12'000u);
        }
    }

    EXPECT_EQ(batchExpiryQueries, 0u);
    const auto batchSummary = batchTracker.demandLatencySummary();
    const auto legacySummary = legacyTracker.demandLatencySummary();
    EXPECT_EQ(batchSummary.demandToDrawable.count, legacySummary.demandToDrawable.count);
    EXPECT_GT(batchSummary.demandToDrawable.count, 0u);
    EXPECT_DOUBLE_EQ(batchSummary.demandToDrawable.p50, legacySummary.demandToDrawable.p50);
    EXPECT_DOUBLE_EQ(batchSummary.demandToDrawable.p95, legacySummary.demandToDrawable.p95);
    EXPECT_DOUBLE_EQ(batchSummary.demandToDrawable.p99, legacySummary.demandToDrawable.p99);
    EXPECT_DOUBLE_EQ(batchSummary.demandToDrawable.mean, legacySummary.demandToDrawable.mean);
    EXPECT_EQ(batchSummary.pendingDemand, legacySummary.pendingDemand);
    EXPECT_EQ(batchSummary.pendingPrefetch, legacySummary.pendingPrefetch);
    EXPECT_EQ(batchSummary.abandonedDemand, legacySummary.abandonedDemand);
    EXPECT_EQ(batchSummary.abandonedPrefetch, legacySummary.abandonedPrefetch);
    EXPECT_EQ(batchTracker.stages[size_t(MeshletStreamLatencyStage::DemandToDrawable)].bins,
        legacyTracker.stages[size_t(MeshletStreamLatencyStage::DemandToDrawable)].bins);

    // Expire all remaining active requests once overdue and verify exact retirement count.
    const uint64_t expireFrame = kWarmupFrames + kMeasuredFrames + 9u;
    const uint32_t expectedRemaining = batchSummary.pendingDemand + batchSummary.pendingPrefetch;
    batchTracker.expire(expireFrame, [&](uint32_t) { ++batchExpiryQueries; return false; });
    legacyTracker.expire(expireFrame, [](uint32_t) { return false; });
    EXPECT_EQ(batchExpiryQueries, expectedRemaining);
    EXPECT_EQ(batchTracker.demandLatencySummary().pendingDemand, 0u);
    EXPECT_EQ(batchTracker.demandLatencySummary().pendingPrefetch, 0u);
    EXPECT_EQ(batchTracker.demandLatencySummary().abandonedDemand, legacyTracker.demandLatencySummary().abandonedDemand);
    EXPECT_EQ(batchTracker.demandLatencySummary().abandonedPrefetch, legacyTracker.demandLatencySummary().abandonedPrefetch);

    std::sort(batchFrameMs.begin(), batchFrameMs.end());
    double sumMs = 0.0;
    for (double ms : batchFrameMs) { sumMs += ms; }
    const double meanMs = sumMs / double(batchFrameMs.size());
    const double p50Ms = batchFrameMs[(batchFrameMs.size() * 50u + 99u) / 100u - 1u];
    const double p95Ms = batchFrameMs[(batchFrameMs.size() * 95u + 99u) / 100u - 1u];
    std::cout << "[S1 CPU microbench] latency expire+batch (" << kUniqueRequestsPerFrame
              << " sparse reqs/frame, " << kMeasuredFrames << " frames): mean=" << meanMs
              << " ms, p50=" << p50Ms << " ms, p95=" << p95Ms
              << " ms, completedSamples=" << batchSummary.demandToDrawable.count << "\n";
}

} // namespace
