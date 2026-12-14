# Stream Initial Loading & Interactive Budget Contract

This document defines the architecture, main-thread responsiveness target, cancellation semantics, 3-stage timing protocol, and validation coverage for meshlet stream initial loading (`issue #24`).

## 1. Architecture & Observable Progress

Initial loading populates a newly acquired `MeshletStreamRuntime`'s mandatory GPU resources (device immutable metadata tables, terminal root pages, initial CLAS builds, and fallback BLAS) before the stream is consumed by a render graph frame.

### Core Interfaces

- **Per-batch ceilings** ([`MeshletStreamRuntime.h`](../Source/Runtime/Render/Streamer/MeshletStreamRuntime.h)): `MeshletStreamInitialLoadBatchLimits` explicitly bounds every recorded batch (`maxPagesPerBatch`, `maxUploadBytesPerBatch`, `maxMetadataBytesPerBatch`) and validates all fields at the boundary (`limits.valid()`).
  - Interactive preset (`MeshletStreamInitialLoadBatchLimits::interactive()`): `32` pages, `8 MiB` geometry upload, `8 MiB` metadata chunk per batch.
  - Full-throughput preset (default-constructed, used by non-interactive headless callers): `1024` pages, `64 MiB` geometry upload, `64 MiB` metadata chunk per batch.
- **Incremental non-blocking driver** ([`MeshletStreamInitialLoader.h`](../Source/Runtime/Render/Streamer/MeshletStreamInitialLoader.h), [`MeshletStreamInitialLoader.cpp`](../Source/Runtime/Render/Streamer/MeshletStreamInitialLoader.cpp)):
  - `step(runtime, budgetMilliseconds, complete, log, metadataOnly, limits, waitForGpuWithinBudget)` submits at most one bounded GPU batch at a time and polls `GPUCompletionPoint::isComplete()` (or waits at most the remaining per-call `budgetMilliseconds`), never blocking the main thread for the entire initial load or for a 30-second synchronous wait.
  - `progress(runtime, metadataOnly)` reports live `MeshletStreamInitialLoadProgress`: `InitialLoadState` (`Idle`, `LoadingMetadata`, `LoadingRoots`, `Cancelling`, `Cancelled`, `Ready`, `Failed`), monotonic completion `fraction` in `[0, 1]`, resource/byte counters, `gpuBatchInFlight`, `cancelRequested`, `totalMainThreadMilliseconds`, `maxMainThreadStallMilliseconds`, and `gpuWaitMilliseconds`.
  - `setGpuWaitTimeoutNanoseconds(timeoutNs)` enforces a wall-clock timeout across in-flight GPU completion polling, failing cleanly (`Error::Failure`, `InitialLoadState::Failed`) rather than hanging indefinitely.
  - `pump(...)` remains as a blocking-batch convenience wrapper for non-interactive tests and headless callers.
- **Subsystem ownership & lifecycle** ([`StreamerSubsystem.h`](../Source/Runtime/Render/Streamer/StreamerSubsystem.h), [`StreamerSubsystem.cpp`](../Source/Runtime/Render/Streamer/StreamerSubsystem.cpp)):
  - `pumpInitialLoads(budgetMilliseconds, log, limits, waitForGpuWithinBudget)` advances pending stream initial loads incrementally from interactive UI/frame loops. When `pumpInitialLoads()` completes before `beginFrame()`, `completeInitialLoads()` is a zero-cost no-op.
  - `cancelInitialLoads(log)` refuses further submissions, drains already-accepted GPU work, resets the loader, and clears pending initial load entries.
  - `inFlightInitialLoadPin_` retains a reference to the active `MeshletStreamRuntime` strictly while a GPU batch is in flight; if all external borrowers drop a stream mid-flight, `collectReleasedStreams()` cancels and drains accepted GPU work before releasing the runtime's Vulkan resources.
  - `prepareScene()` preserves validated offline `.meshstream.bin` caches when same-graph scene refresh switches between distinct on-disk scenes, only redirecting to a runtime cook for composed scenes, same-scene structural edits, or incompatible existing caches.

## 2. Cancellation & Resource Drain Semantics

1. **Unsubmitted commands**: Cancelled recordings roll back via `RenderFrameContext::cancel()` without advancing `immutableMetadataUploadedBytes()`, residency state, or `sceneReady()`.
2. **Accepted GPU batches**: Calling `requestCancel()` stops all further batch submissions and transitions an active loader to `InitialLoadState::Cancelling`. Subsequent `step()` calls (or `cancelAndDrain()`) wait only for already-accepted GPU work to finish, retire `RenderFrameContext`, and transition to `InitialLoadState::Cancelled` without publishing `sceneReady()`.
3. **Clean rebuild**: After `reset()`, fallback BLAS build workspaces, staging allocations, and residency state return to zero, allowing immediate session reconstruction with zero leaked pages, CLAS, or BLAS allocations and zero Vulkan validation errors.

## 3. Main-Thread Stall Target & Graph Compile Accounting

- **Interactive main-thread target**: **`<= 8.0 ms`** maximum contiguous main-thread stall per incremental `step()` / `pumpInitialLoads()` tick (using `MeshletStreamInitialLoadBatchLimits::interactive()` and `waitForGpuWithinBudget = false`), leaving >= 8.6 ms of 60 Hz frame headroom for UI rendering, input dispatch, and cancellation handling.
- **No unbounded single-batch excuse**: Every batch is explicitly capped by `MeshletStreamInitialLoadBatchLimits` for both metadata chunks (`uploadImmutableMetadata`) and root page/CLAS uploads (`beginUploadBatch`). Documentation and callers must not rely on "a single batch may exceed the budget" to justify multi-hundred-millisecond main-thread blocks.
- **Graph compilation separation**: Graph compilation (`RenderGraphExecutor::compile`, historically 4.06–4.28 s on ZorahFull) is measured and reported separately from incremental stream loading so interactive callers can track total end-to-end stall and parallelize/interleave compilation and initial loading without conflating the two phases.
- **Automated assertion**: `RHIRendering.streamer_initial_load_progress_cancel_and_timeout` records both internal `maxMainThreadStallMilliseconds` and caller wall-clock step time into `AsyncInitialLoad.json` and asserts both remain within the automated CI/VVL safety envelope (`< 100 ms` under Vulkan validation).

## 4. Three-Stage Timing Protocol

`StreamerSubsystem::loadStageTimings()` (`StreamLoadStageTimings`) reports three aligned timestamps/durations per load request:

| Stage | Field | Meaning |
| --- | --- | --- |
| Request → First Ready | `requestToFirstReadyMilliseconds` (`loadingSeconds()`) | Wall-clock time from `acquireStream()` request to full mandatory metadata + root/CLAS readiness before first valid scene frame. Directly comparable to the historical `7.72 s` (`7.722 s`, RTX 5070 Ti warm-cache ZorahFull) reference under identical warm-cache conditions. |
| First Ready → 1.5 px Convergence | `firstReadyToConvergedMilliseconds` | Wall-clock time from first ready frame until `observeStreamConvergence(true)` observes target `1.5 px` LOD convergence. |
| Request → 1.5 px Convergence | `requestToConvergedMilliseconds` | End-to-end wall-clock time from request to `1.5 px` detail convergence. |

## 5. Verification Coverage & Remaining Host Requirements

### Locally Validated (Standard GPU Workstation, Mapped & Native Descriptor Modes)

Run with Vulkan validation enabled:

```powershell
MetallicRHITestsStreamingRT.exe --rhi-bindless --rhi-validation `
  --gtest_filter="RHIRendering.stream_initial_loading:*streamer*"
```

Covered regressions in [`tests/rhi/StreamerTests.cpp`](../tests/rhi/StreamerTests.cpp):

- `RHIRendering.stream_initial_loading`: Unsubmitted cancel retry, GPU-gate readiness isolation, Device vs Host metadata traversal cut parity, steady-state budget restoration, and reset/reload across cycles.
- `RHIRendering.streamer_initial_load_progress_cancel_and_timeout`: Boundary validation of batch limits/budgets, monotonic incremental progress across `LoadingMetadata -> LoadingRoots -> Ready`, bounded main-thread stall assertion, real timeline-semaphore-gated mid-flight cancellation + clean rebuild, real timeline-semaphore-gated forced GPU timeout + recovery, and `StreamerSubsystem` incremental `pumpInitialLoads` / `cancelInitialLoads` / mid-flight abandonment / 3-stage `loadStageTimings`.
- `RHIRendering.streamer_same_graph_refresh_replaces_live_stream`: Same compiled `RenderGraph` (`VisibilityBufferPass` + `VisibilityBufferDeferredPass`, unchanged `graphGeneration`) automatically refreshing via `refreshFrameSceneBindings` across Scene A (`StandfordBunny`) -> Scene B (`MeetMat`) -> Scene A while replacing live streams cleanly (`streamCount == 1`, offline `.meshstream.bin` reuse, updated geometry & deferred materials, 0 VUIDs).

### Unvalidated Without Full Zorah Asset (Host-Gated Closeout Checklist)

The 51 GiB `ZorahFull` asset and its warm-cache cook are not present on standard development workstations. The following criteria remain **unvalidated** until executed on a ZorahFull-equipped host:

1. **AC3 ZorahFull warm-cache comparison**: Measure `loadingSeconds` (`requestToFirstReadyMilliseconds / 1000`) plus 3-stage convergence timing (`request -> first ready -> 1.5 px convergence`) on warm-cache ZorahFull against the `7.72 s` reference.
2. **AC5 ZorahFull dual-entry regression**:
   ```powershell
   $env:METALLIC_TEST_ZORAH_FULL = "1"
   $env:METALLIC_ZORAH_FULL_CYCLES = "2"
   MetallicRHITests.exe --rhi-bindless --rhi-validation --gtest_filter="RHIRendering.zorah_full_first_frame"
   ```
   Verify both `asset` (cycle 0) and `world` (cycle 1) entry points pass material coverage, single stream owner (`streamCount == 1`), and clean resource release checks with 0 VUIDs.
