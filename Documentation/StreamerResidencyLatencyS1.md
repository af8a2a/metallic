# Streamer Residency & Latency Tracking Optimization (S1 — Issue #21)

## Context

In the `ZorahFull` live roam baseline recorded in `Documentation/ZorahFullStreamerResidencyLookupResult.json` (2026-09-25, ~13,550 unique GPU requests/frame and ~62,095 resident pages):

- Prior introduction of `latencyExcludedPages_` reduced combined latency tracking (`Reset / latency tracking` + `Track merged demand`) from `0.814–0.843 ms` mean (`1.350–1.402 ms` P95) to `0.339–0.363 ms` mean (`0.645–0.648 ms` P95), while leaving four concrete gaps:
  1. **`Track merged demand` (`0.276–0.295 ms` mean, `0.514–0.517 ms` P95)** still called `MeshletStreamLatencyTracker::request(...)` per unique request (~13,000+ active budget-blocked pages/frame), recomputing `frameTimes`, `demandFrame`, and `dueFrame` per item and touching two cache lines per 96-byte `Entry` (`request.firstTime`/`lastSeenFrame`/`demandTime` at offset 0–24 and `scheduled` at offset 85).
  2. **`Reset / latency tracking` (`0.064–0.068 ms` mean, `0.170–0.178 ms` P95)** probed the 62,000-node `pages_` hash map (`pages_.find(id)`) inside `latency_->expire()`'s `isInFlight` callback for every overdue entry.
  3. **`Refresh request liveness` (`0.808–0.833 ms` mean, `1.289–1.315 ms` P95)** probed `pages_.find(request.pageIndex)` for all ~13,550 requests/frame even though ~99% of requests are unadmitted/missing pages absent from `pages_`.
  4. **`Frames.jsonl` omitted cumulative `demand->drawable` latency summaries** (noted in `ZorahFullStreamerResidencyLookupResult.json`: *"Full demand-to-drawable histograms not exported"*), preventing automated before/after sample-count, abandoned, pending, and P50/P95/P99 parity checks on the same capture.

## Changes

### 1. Hot/Cold Split & Batch Tracking in `MeshletStreamLatencyTracker`

- **Batch context hoisting** (`Source/Runtime/Render/Streamer/MeshletStreamLatency.h`):
  - Added `RequestBatchContext` and `beginRequestBatch(sourceFrame, cpuFrame, now)` to compute `sourceTime`, `demandFrame = min(sourceFrame, cpuFrame)`, and `dueFrame = cpuFrame + maxAgeFrames_ + 1` once per feedback batch.
  - Added inline `requestInBatch(batch, page, prefetch)` with a compact fast path for already-active, scheduled pages and a separated slow path `requestInBatchSlow(...)` for first insertion, prefetch-to-demand promotion, and zero-timestamp recovery. Existing `request(...)` delegates to `requestInBatch(beginRequestBatch(...), ...)` with identical semantics.
- **Cache-line layout split**:
  - Separated per-slot state into 16-byte `HotSlot` (`lastSeenFrame`, `page`, `flags`), 16-byte `ExpiryNode` (`dueFrame`, `previous`, `next`), and cold 64-byte `Request`.
  - Steady-state `requestInBatch` hits touch only one 16-byte `HotSlot` (4 slots per 64-byte cache line, 6× smaller working set than 96-byte `Entry`) with no vector reallocations or cold `Request`/`ExpiryNode` reads.
  - `expire()` touches only `ExpiryNode` + `HotSlot` and retires directly via `abandonSlot(slot)` without re-probing `indexBlocks_`.
  - `find(page)` synchronizes `requests_[slot].lastSeenFrame = hotSlots_[slot].lastSeenFrame` before returning `Request*`, preserving exact API visibility for all existing callers and tests.
- **O(1) cumulative summary & single-pass histogram quantiles**:
  - Maintained `pendingDemandCount_` and `pendingPrefetchCount_` incrementally on insertion, `demandTime` `0 -> non-zero` promotion, and `retire(slot)`.
  - Replaced three-pass bin scans in `MeshletStreamLatencyHistogram::summary()` with an equivalent single-pass scan exiting at `rank99`.
  - Added fixed-cost `demandLatencySummary()` (zero tracked-slot scan) returning cumulative `demand->drawable` count/P50/P95/P99/max/mean alongside `pendingDemand`, `pendingPrefetch`, `abandonedDemand`, and `abandonedPrefetch`.

### 2. Dense 1-Bit/Page Residency Status Bitsets & Invalidation Contract

`MeshletStreamResidencyManager` (`Source/Runtime/Render/Streamer/MeshletStreamResidency.{h,cpp}`) maintains four separate dense 1-bit-per-page `std::vector<uint64_t>` bitsets (512 logical pages per 64-byte cache line; ~250 KiB each at 2M pages) instead of caching `PageEntry*` pointers or batch-lifetime snapshots:

| Bitset | Exact Invariant (`pageIndex < pageCount_`) | Hot-Loop Consumer |
|---|---|---|
| `trackedPages_` | `pages_.contains(pageIndex)` | `Refresh request liveness` skips `pages_.find()` for all unadmitted/missing requests; negative fast paths for `pageState`/`pageAllocated`/`requestPage` |
| `residentStatePages_` | `pages_.contains(p) && residentState(pages_.at(p).state)` | `Update resident demand` skips non-resident unload IDs; O(1) `pageResident()` |
| `inFlightPages_` | `pages_.contains(p) && (pages_.at(p).queued \|\| pages_.at(p).state == PendingUpload)` | `Reset / latency tracking` (`latency_->expire()` `isInFlight` callback) with zero `pages_.find()` |
| `latencyExcludedPages_` | (when `latency_` enabled) `pages_.contains(p) && (residentState(state) \|\| lockedFallback)` | `Track merged demand` skips resident and locked-fallback pages |

**Invalidation Contract** (centrally enforced via `updatePageStatusBits(pageIndex, page)` and `clearPageStatusBits(pageIndex)` and audited by `verifyPageStatusBitsInvariant()`):

| Lifecycle Event | `pages_` / `PageEntry` Mutation | Bitset Update |
|---|---|---|
| `initialize()` | Empty map, `pageCount_` set | All active bitsets sized to `(pageCount_ + 63) / 64` words and zeroed (`latencyExcludedPages_` only when `measurePageLatency` is enabled) |
| `reset()` | `pages_.clear()` | All four bitsets cleared |
| `lockFallbackPages()` | `try_emplace`, `lockedFallback = true` | `updatePageStatusBits` (`tracked=1`, `latencyExcluded=1`) |
| `requestPage()` | `try_emplace`; on failed `allocatePageStorage` & newly inserted: `pages_.erase` | `updatePageStatusBits` on insert; `clearPageStatusBits` on failed-insert erase |
| `tryPinFallbackPage()` | `try_emplace`, optional `pages_.erase` on allocation failure, `lockedFallback = true` | `updatePageStatusBits` on insert & pin; `clearPageStatusBits` on rollback erase |
| `unpinFallbackPage()` | `lockedFallback = false`, optional `setPageState(Resident)` | `updatePageStatusBits` |
| `queueUpload()` | `queued = true` | `updatePageStatusBits` (`inFlight=1`) |
| `processUploads()` dequeue / invalid / decode failure | `queued = false` (+ `releasePageStorage` on failure) | `updatePageStatusBits` before `continue` or `releasePageStorage` |
| `processUploads()` upload staged | `queued = false`, `setPageState(PendingUpload)` | `setPageState` -> `updatePageStatusBits` (`inFlight=1`, `resident=0`) |
| `beginFrame()` cancelled upload retry | `setPageState(Unloaded)`, `queueUpload()` | `inFlight: 1 -> 0 -> 1`, `tracked=1` preserved |
| `completeUploadPages()` | `setPageState(Resident \| LockedFallback)` | `resident=1`, `latencyExcluded=1`, `inFlight=0` |
| `scheduleUnload()` | `queued = false`, `setPageState(PendingUnload)` | `resident=0`, `inFlight=0`, `latencyExcluded = lockedFallback` |
| `releasePageStorage()` | `queued = false`, `setPageState(Unloaded)`, erase if `!lockedFallback` | `clearPageStatusBits` on erase; `updatePageStatusBits` if retained as `lockedFallback` (covers `Unloaded -> Unloaded` dequeue) |

### 3. Per-Frame `demand->drawable` Export in `Frames.jsonl` (AC2)

- Added `StreamDemandLatencyProfile demandLatency` to `SceneStreamingProfile` (`Source/Runtime/Render/Profiling/RenderGraphProfile.h`).
- Populated `result.demandLatency` in `MeshletStreamRuntime::profilingStats()` (`Source/Runtime/Render/Streamer/MeshletStreamRuntimeSync.cpp`) via fixed-cost `residency_.demandLatencySummary()`.
- Exported `streaming[*].demandLatency` in `EditorFullRoamBenchmark.cpp` (`Frames.jsonl`).
- Extended `Tools/AnalyzeZorahFullRoam.py` additively with `latencyTrackingCombinedCpuMs` (`Reset / latency tracking` + `Track merged demand`), `demandLatency` (`enabled`, `first`, `last`, `deltaCount`, `deltaAbandonedDemand`, `deltaAbandonedPrefetch`, `pendingDemand`, `pendingPrefetch`), and `streamingHealth` (`totalUploads`, `durationSeconds`, `uploadsPerSecond`, `maxLoadFailures`, `maxRequestOverflows`) in `Summary.json` and `Comparison.json`.

## CPU Scope Reduction vs Whole-Frame Performance (AC5)

- These optimizations strictly target **CPU residency lookup and latency tracking scopes** (`Reset / latency tracking`, `Track merged demand`, `Refresh request liveness`, and `Update resident demand`).
- Saved CPU scope milliseconds **must not** be converted into equivalent whole-frame FPS claims. Under live roaming, whole-frame time is governed by GPU work, vsync/Reflex pacing, presentation waits, and asynchronous streaming dynamics; only the measured per-scope CPU distributions and latency-tracking parity counters are causal claims of this change.

## Verification Scope & Unvalidated Host Requirements

### Validated Locally
- `MetallicSceneTests`:
  - `MeshletStreamPrefetch.RequestBatchMatchesReferenceAcrossPromotionCancelExpiryAndPageReuse` — 300-frame differential oracle test across grace windows `{2, 8, 300}` covering wheel wrap, prefetch-to-demand promotion, cancel/abandon, completion, page-ID reuse, zero-timestamp edge case, and exact `demandLatencySummary() == snapshot()` parity.
  - `MeshletStreamPrefetch.RequestBatchZorahScaleSteadyStateEquivalenceAndTiming` — 13,550 sparse requests/frame × 60 frames comparing `beginRequestBatch`/`requestInBatch` vs legacy `request` for bit-exact histograms and logging local CPU ms/frame.
- `MetallicRHICPUTests`:
  - `RHICPU.streamer_residency_s1_flag_invariants_and_latency_equivalence` — real Stanford Bunny `.meshstream.bin` exercising immediate & deferred admission, fallback pin/unpin, mixed demand/prefetch/promotion/duplicates/invalid IDs, budget deferral, unload/erase/page-ID reuse, stale queued-load cancellation, reset, and disabled-latency mode with `verifyPageStatusBitsInvariant()` and `demandLatencySummary() == latencySnapshot()` checked after every transition.
- `MetallicRHITestsStreamingRT` (AC4):
  - `--rhi-validation --gtest_filter='*streamer*:*stream_initial_loading:*streaming_task_queue*'` in mapped and native modes.
- `Tools/AnalyzeZorahFullRoam.py` verified against synthetic `Frames.jsonl` captures (both with and without `demandLatency` for backward compatibility).

### Unvalidated Locally (Requires `ZorahFull` Host — Honest `Refs #21.`)
The 205 GiB `Asset/ZorahFull/zorah_textured_public.v1.gltf.meshstream.bin` asset is not present in this environment. Consequently, **AC1, AC2 (live `ZorahFull` before/after comparison), and AC3 remain unvalidated** until executed on a `ZorahFull`-equipped GPU host with:

```powershell
pwsh -NoProfile -File Tools/RunZorahFullRoam.ps1 `
    -OutputRoot build/<new-s1-after-dir> `
    -Runs 3 -DurationSeconds 30 -WarmupSeconds 10 `
    -Width 1797 -Height 660 `
    -RouteConfig Tools/Perf/ZorahFullBaseline.Live.json
```

Compare `Comparison.json` / `run*/Summary.json` across idle-GPU before/after 3-run sets for:
- **AC1**: `latencyTrackingCombinedCpuMs` (`Reset / latency tracking` + `Track merged demand`) 3-run mean `<= 0.5 ms`, P95 `<= 1.0 ms`.
- **AC2**: `demandLatency` (`last.count`, `deltaCount`, `deltaAbandonedDemand`, `deltaAbandonedPrefetch`, `pendingDemand`, `pendingPrefetch`, `p50`/`p95`/`p99`) matching before/after parity without sample loss.
- **AC3**: `streamingHealth.uploadsPerSecond >= 970`, `maxLoadFailures == 0`, `maxRequestOverflows == 0`.
