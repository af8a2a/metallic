# Streaming Safe-Frontier Long-Tail Instrumentation and Persistent Queue Evaluation (Issue #26)

## Status

- **Production default**: **Unchanged (`no_go_keep_per_instance_default` on measured local & synthetic RTX 5060 workloads)** — `Scene` / `VisibilityBufferPass` retains the single-workgroup-per-instance safe frontier (`streamCooperativeLod32Main` on fixed-Wave32 devices, `streamCooperativeLodMain` fallback) with **zero overhead when diagnostics and candidate flags are disabled**.
- **Opt-in AC1 diagnostics**: `benchmarkFrontierTailStats` (`MeshletStreamFrameDesc::frontierTailDiagnostics`, default `false`).
- **Opt-in AC3/AC4/AC5 candidate**: `benchmarkPersistentFrontierQueue` (`MeshletStreamFrameDesc::persistentFrontierQueue`, default `false`).
- **Host-gated production gap**: Live `MiniZorah` (10 GiB) and `ZorahFull` (51 GiB) cooked scenes are not present in this environment; full `MiniZorah`/`ZorahFull` live roam acceptance remains explicitly unvalidated until run on a Zorah-equipped host (`Refs #26.`).

## Architecture

### 1. Opt-in Frontier Tail Instrumentation (AC1)

Three unused tail padding slots inside the existing 512-byte `MeshletStreamGPUParams` ABI (`offset 500..511`, `sizeof(MeshletStreamGPUParams) == 512` unchanged) bind optional diagnostic buffers without altering any production ABI offset:

- `frontierTailBuffer` (`offset 500`, `UINT32_MAX` when disabled)
- `frontierQueueBuffer` (`offset 504`, `UINT32_MAX` when disabled)
- `frontierQueueCapacity` (`offset 508`, `0` when disabled)

When `benchmarkFrontierTailStats = true`, `MeshletStreamRuntime` lazily allocates `frontierTailBuffer_` (`64 + 8 * sceneInstanceCount` `uint32_t` words) and resets it in `kActiveBuildPhaseReset`:

- **Header (`[0..63]`)**:
  - `[0..3]`: `visibleInstances`, `readyInstances`, `nonEmptyTestedInstances`, `nonEmptyActiveInstances`
  - `[4..10]`: sums of `visitedNodes`, `effectiveNodes` (`visit == true`), `testedTiles` (non-empty visited leaves), `testedGroups`, `activeGroups`, `waveBatches` (`sum(ceil(tileCount / cooperativeWidth))`), `crossLodBarriers`
  - `[11..16]`: per-instance maxima for `visitedNodes`, `effectiveNodes`, `testedTiles`, `testedGroups`, `activeGroups`, `waveBatches`
  - `[17..19]`: `emittedGroups`, `emittedInstances`, `maxEmittedGroups` (written by Emit)
  - `[20..31]`: 12-bin log2 histogram of per-instance `testedGroups` (`0, 1..4, 5..8, 9..16, 17..32, 33..64, 65..128, 129..256, 257..512, 513..1024, 1025..2048, 2049+`)
  - `[32..43]`: 12-bin log2 histogram of per-instance `testedTiles` (`0, 1, 2, 3..4, 5..8, ..., 513+`)
  - `[44..55]`: 12-bin log2 histogram of per-instance `effectiveNodes` (`0, 1, 2, 3..4, 5..8, ..., 513+`)
  - `[56..63]`: 8-bin log2 histogram of per-instance `waveBatches` (`0, 1..2, 3..4, 5..8, 9..16, 17..32, 33..64, 65+`)
- **Per-instance records (`[64 + i * 8 .. +7]`)**: `visitedNodes`, `effectiveNodes`, `testedTiles`, `testedGroups`, `activeGroups`, `waveBatches`, `crossLodBarriers`, `emittedGroups`.
- **Active state memory accounting**: `allocatedLodStateBytes = (4 * N + sum(4 + 3 * G_i)) * 4` vs `actualActiveStateBytes = activeInstances * 32 + sum(activeGroups) * 12`.

### 2. Opt-in Cross-Instance Persistent Safe-Frontier Queue (AC3/AC4/AC5)

When `benchmarkPersistentFrontierQueue = true` (requiring `distributedPageDemand` active and `lodTransitionTelemetry == false`), all phases stay inside the existing `streamCooperativeLodMain` / `streamCooperativeLod32Main` shaders (zero extra PSOs):

1. **LPT Compacted Visible Queue in `Clear/Seed` (`phase 10`)**:
   - Each visible, non-culled instance claims a bounded total slot (`fqueue[15] < frontierQueueCapacity`).
   - Heavy instances (`groupCount > 256`) append to the front (`fqueue[16 + slot]`); light instances append from the back (`fqueue[16 + cap - 1 - slot]`), guaranteeing disjointness without a sorting pass.
   - If capacity overflows (`fqueue[10] = 1`), all downstream persistent phases fall back completely to scanning `0 .. sceneInstanceCount - 1` inline without losing any instance.
2. **Pass 1 — Persistent Frontier (`phase 14`, `min(256, N)` WGs)**:
   - Persistent workgroups dynamically steal heavy instances first, then light visible instances, skipping all frustum-culled instances.
   - Light instances (`<= 256` groups) complete their full frontier in Pass 1 using the existing 4096-bit LDS active mirror (`g_CooperativeActiveBits`).
   - Heavy instances (`> 256` groups) evaluate all coarse levels (`level > 0`) in Pass 1, publishing every parent active flag to global `state[base + g * 2]`, and enqueue demanded `level == 0` leaf tiles (`<= 64` groups, guaranteed strictly after all `level > 0` leaves by `buildMeshletLodTiles`) into the now-free `traversalWorkBuffer`.
   - If `traversalWorkCapacity` overflows mid-instance, remaining L0 tiles fall back cleanly to inline evaluation (writing `state[base + g * 2]` and root counts so Pass 3 still produces exact descending order).
3. **Pass 2 — Cross-Instance L0 Tile Workers (`phase 15`, skipped when `maxPrimitiveGroupCount <= 256`)**:
   - Persistent workgroups across all SMs steal `(instanceIndex, tileNode)` L0 tiles in parallel across all heavy instances, checking already-published `level >= 1` parent active flags and updating `state[base + g * 2]` and atomic terminal counts.
4. **Pass 3 — Deterministic Heavy Sparse Compaction (`phase 16`, skipped when `maxPrimitiveGroupCount <= 256`)**:
   - Scans each split heavy instance starting at `firstL0Tile` in preorder, compacting active L0 groups in exact descending `localGroup` order into `state[sparse + 4 + coarseCount ..]`, preserving 100% bit-exact `lodState`, `activeGroups` order, and depth/visibility parity.
5. **Persistent `Mask` (`phase 11`) and `Emit` (`phase 7`)**:
   - Reuse the exact same compacted visible LPT deque (`fqueue[8]`, `fqueue[9]`); `Prefix` (`phase 6`) remains untouched in strict instance order, guaranteeing identical `activeGroups` slot placement.

## AC2 Quantitative Go/No-Go Thresholds

Implemented in `Tools/Perf/AnalyzeStreamFrontierTail.py`:

| Metric | Threshold | Rationale |
| --- | --- | --- |
| Minority work concentration | `top1_pct_work_share >= 35%` **OR** `max / nonzero_p50 >= 32x` | Confirms long tail is genuinely dominated by a small subset of instances |
| Single-wave serial depth | `max_wave_batches >= 32` (`>= 1024` tested groups on Wave32) | Confirms individual instances stall SM drain beyond hardware overlap |
| Baseline frontier materiality | `baseline_frontier_ms >= 0.25 ms` **AND** `frontier / total_traversal >= 20%` | Avoids optimizing launch-bound micro-scenes |
| Net total-traversal win (AC5) | `total_traversal_delta <= -5.0%` (reporting Seed/Frontier/Emit individually) | Prevents local scope wins that regress Seed/Mask/Emit/Total |

## Verified RTX 5060 Results (2026-12-14)

Environment: NVIDIA GeForce RTX 5060 (driver `621.01`, fixed `wave32 = 1`), `build-ci` (`RelWithDebInfo`, VS2026 x64 MSVC/Ninja), `--rhi-bindless`.

### 1. AC3 & AC4 Correctness Verification (`--rhi-validation`, 0 VUIDs, 0 Skips)

All 6 GPU tests passed in **both** `METALLIC_SLANG_DESCRIPTOR_MODE=mapped` (`29.4 s`) and `METALLIC_SLANG_DESCRIPTOR_MODE=native` (`29.4 s`) with `0` Vulkan validation errors:
- `RHIRendering.meshlet_lod_stream_frontier32`
- `RHIRendering.meshlet_lod_stream_frontier_lds` (288 frames × `31/32/33/4095/4096/4097` groups)
- `RHIRendering.meshlet_lod_stream_terminal_mask` (48 frames)
- `RHIRendering.meshlet_lod_stream_persistent_frontier_oracle` (96-instance WG64/WG32 oracle covering normal, L0 tile overflow, instance queue overflow, and Frame 1 -> Frame 2 coarse transition, plus `ZorahSkew-2048` and `Uniform-2048` bit-exact `lodState`/`activeHeader`/`activeGroups`/`drawIndirect`/`frontierTailBuffer` parity)
- `RHIRendering.meshlet_lod_stream_scene_runtime_cut`
- `RHIRendering.meshlet_lod_stream_frontier_tail_scene_parity`

### 2. AC1 & AC4 Real Local Multi-Instance Scene Runtime Measurements (`[StreamFrontierTailScene]`)

All three scenes verified strict 0-byte parity (`VBuffer.visibility`, `VBuffer.depth`, `VBuffer.color`, ordered `activeGroups`, and `lodState`) between Baseline (`benchmarkPersistentFrontierQueue = false`) and Persistent Queue (`true`), identically across `mapped` and `native`:

| Local Scene | Instances | Total Inst-Groups | Active / Emitted | Tested / Visited | `testedMax` / `testedNzP50` | `top 1%` Tested Share | `lodState` Alloc | Active State Util | Byte-Exact Parity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Sponza` | `103` | `503` | `198 / 83` | `222 / 279` | `23 / 3` | `10.36%` | `9,332 B` | `43.29%` | `true` |
| `ABeautifulGame` | `49` | `1,339` | `119 / 51` | `121 / 401` | `6 / 2` | `4.96%` | `17,636 B` | `16.99%` | `true` |
| `StandfordBunny` | `1` | `51` | `16 / 6` | `17 / 14` | `17 / 17` | `100.00%` | `644 B` | `34.78%` | `true` |

### 3. AC2 & AC5 Clean RTX 5060 ABBA Timing (`--rhi-no-validation`, GPU idle 6% / 4,298 MiB / 51.84°C, `wave32 = 1`, 1 warmup + 3 ABBA rounds = 6 samples/arm)

#### Workload Profiles & Memory Utilization

| Synthetic Case | Instances (Visible) | Heavy / Light | `l0Tiles` | Active Groups | `top 1%` Share | `max / nz_p50` | `max_wave_batches` | `lodState` Alloc (Util) | `demand` / `lodTopo` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `ZorahSkew-2048` | `2,048` (`1,030`) | `12 / 1,018` | `264` | `20,452` | `80.25%` | `341.33x` | `129` | `948,544 B` (`81.11%`) | `10,224 B` / `209,340 B` |
| `Uniform-2048` | `2,048` (`2,048`) | `0 / 2,048` | `0` | `16,384` | `0.98%` | `1.00x` | `3` | `655,360 B` (`100.00%`) | `7,040 B` / `66,864 B` |

#### Phase-by-Phase Median GPU Timing (Baseline A vs. Persistent Queue B, AC5 Full Breakdown)

| Case | Phase | Baseline A (ms) | Persistent B (ms) | Delta (%) | Notes |
| --- | --- | --- | --- | --- | --- |
| **`ZorahSkew-2048`** | `Clear / Seed` | `0.0225` | `0.0225` | `0.00%` | LPT deque append free on skewed mix |
| **`ZorahSkew-2048`** | `Detail demand` | `0.3563` | `0.3584` | `+0.58%` | Within run noise |
| **`ZorahSkew-2048`** | `LOD frontier` (total) | `0.1938` | `0.1854` | **`-4.34%`** | `p1=0.1476`, `tiles=0.0092`, `cmp=0.0286` |
| **`ZorahSkew-2048`** | `LOD mask` | `0.0560` | `0.0430` | **`-23.28%`** | Skips ~50% culled dead workgroups |
| **`ZorahSkew-2048`** | `LOD prefix` | `0.0123` | `0.0123` | `0.00%` | Unchanged |
| **`ZorahSkew-2048`** | `LOD emit` | `0.1044` | `0.1208` | **`+15.71%`** | Atomic deque stealing overhead on 256 persistent WGs |
| **`ZorahSkew-2048`** | **`Total traversal`** | **`0.7485`** | **`0.7506`** | **`+0.28%`** | **Verdict: `no_go_keep_per_instance_default`** |
| **`Uniform-2048`** | `Clear / Seed` | `0.0245` | `0.0266` | **`+8.34%`** | Atomic append across 2,048 visible instances |
| **`Uniform-2048`** | `Detail demand` | `0.0327` | `0.0327` | `0.00%` | Unchanged |
| **`Uniform-2048`** | `LOD frontier` (total) | `0.0330` | `0.0494` | **`+49.61%`** | `p1=0.0492`, `tiles=0.0001`, `cmp=0.0001` |
| **`Uniform-2048`** | `LOD mask` | `0.0202` | `0.0202` | `0.00%` | Parity |
| **`Uniform-2048`** | `LOD prefix` | `0.0123` | `0.0123` | `0.00%` | Unchanged |
| **`Uniform-2048`** | `LOD emit` | `0.0184` | `0.0245` | **`+33.39%`** | Persistent work-stealing overhead |
| **`Uniform-2048`** | **`Total traversal`** | **`0.1516`** | **`0.1761`** | **`+16.20%`** | **Verdict: `no_go_keep_per_instance_default`** |

#### Key Findings & Decision

1. **AC2 Gate (`AnalyzeStreamFrontierTail.py report`)**:
   - `ZorahSkew-2048`: `minority_dominated_long_tail = true` (`top1 = 80.25% >= 35%`, `max/nz_p50 = 341.33x >= 32x`, `max_wave_batches = 129 >= 32`), `frontier_share = 25.89% >= 20%`, **but** `cost_material = false` (`0.1938 ms < 0.25 ms`) and `net_traversal_gain_meets_bar = false` (`+0.28%` vs `-5.0%` gate) -> **`no_go_keep_per_instance_default`**.
   - `Uniform-2048`: `minority_dominated_long_tail = false` -> **`no_go_keep_per_instance_default`** (`+16.20%` total traversal regression).
2. **Root Cause of `+0.28%` Net Result on `ZorahSkew-2048`**:
   - Parallel cross-instance L0 tile execution works cleanly (`tiles = 0.0092 ms` for `264` L0 tiles) and cut `Frontier` (`-4.34%`) and `Mask` (`-23.28%`, eliminating ~1,018 culled workgroups).
   - However, preserving 100% bit-exact descending `state[sparse]` order requires Pass 3 compaction (`cmp = 0.0286 ms`), and routing `Emit` through the persistent deque regressed `Emit` by `+15.71%` (`+0.0164 ms`), cancelling out the `-0.0214 ms` combined `Frontier + Mask` reduction.
   - **Follow-up optimization insight for Zorah-scale hosts**: If live `MiniZorah` (`19,144` instances, baseline `LOD frontier = 0.322 ms` p50 / `0.345–0.465 ms` mean) or `ZorahFull` (`43,068` instances, `SM_ThroneRoom_Stairs_A1_1` 32M tris) shows a larger frontier tail (`>= 0.35 ms`), keeping `Emit` on 1-WG-per-instance (or compacting only non-empty instances) while restricting persistent stealing to `Frontier` + `Mask` would avoid the `+15.71%` `Emit` regression observed here.
3. **Production Decision**: Keep single-workgroup-per-instance safe frontier as the unchanged production default (`benchmarkPersistentFrontierQueue = false`); keep both flags opt-in for Zorah-equipped host evaluation.

## Archived Production & Local Offline Asset Baseline

### Archived MiniZorah / ZorahFull Context (`Documentation/`)

- `Documentation/StreamWorkDistributionResults.json` (`MiniZorah`, RTX 5060 `adaptive4096` `return_hold`, `19,144` instances / `3,163` primitives):
  - `Stream traversal` p50 = `1.612 ms` (`frontierEnvelope` p50 = `0.940 ms`): `LOD clear / demand seed = 0.211 ms`, `Detail demand = 0.253 ms` (`80,813` tested groups, `67,178` visited nodes), **`LOD frontier = 0.322 ms` (`mean = 0.345 / 0.465 ms`, `39,784` tested groups, `128,095` visited nodes — 2.6x slower per group than distributed demand despite doing only bit lookups)**, `LOD mask = 0.124 ms`, `LOD prefix = 0.080 ms`, `LOD emit = 0.106 ms`.
- `Documentation/ZorahFullAssetAudit.json` (`43,068` primitive instances / `7,277` primitives): largest single primitive `SM_ThroneRoom_Stairs_A1_1` has `32,054,623` triangles while median instances are tiny props (`max/p50 > 300x`).
- `Documentation/ZorahFullPerformanceBaseline20260930.json`: `Stream traversal` median = `3.292 ms` (`37.3%` of `VBuffer` `8.827 ms`).

### Local Cooked `.meshstream.bin` Static Skew Audit (`AnalyzeStreamFrontierTail.py asset`)

| Local Asset | Instances | Total Instance-Groups | Allocated `lodState` | `p50` / `p95` / `max` Groups | `max / p50` | `top 1%` Share | Heavy (`> 256`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Sponza.gltf.meshstream.bin` | `103` | `503` | `9.1 KiB` | `4 / 8 / 35` | `8.8x` | `7.0%` | `0` |
| `ABeautifulGame.gltf.meshstream.bin` | `49` | `1,339` | `17.2 KiB` | `31 / 55 / 113` | `3.6x` | `8.4%` | `0` |
| `StandfordBunny/scene.gltf.meshstream.bin` | `1` | `51` | `0.6 KiB` | `51 / 51 / 51` | `1.0x` | `100.0%` | `0` |

## Verification Commands

```powershell
# Build affected target
cmake --build E:\metallic\build-ci --target MetallicRHITestsStreamingRT --parallel

# AC3 existing frontier regressions + new persistent frontier oracle & synthetic ABBA timing (mapped & native, --rhi-validation)
E:\metallic\build-ci\tests\MetallicRHITestsStreamingRT.exe --rhi-bindless --rhi-validation --gtest_color=no `
  --gtest_filter="RHIRendering.meshlet_lod_stream_frontier32:RHIRendering.meshlet_lod_stream_frontier_lds:RHIRendering.meshlet_lod_stream_terminal_mask:RHIRendering.meshlet_lod_stream_persistent_frontier_oracle"

# AC1 + AC4 real local multi-instance scene byte-exact parity (Sponza, ABeautifulGame, StandfordBunny)
E:\metallic\build-ci\tests\MetallicRHITestsStreamingRT.exe --rhi-bindless --rhi-validation --gtest_color=no `
  --gtest_filter="RHIRendering.meshlet_lod_stream_scene_runtime_cut:RHIRendering.meshlet_lod_stream_frontier_tail_scene_parity"

# Validation-off RTX 5060 ABBA timing capture for AC5 (synthetic ZorahSkew-2048 & Uniform-2048)
E:\metallic\build-ci\tests\MetallicRHITestsStreamingRT.exe --rhi-bindless --rhi-no-validation --gtest_color=no `
  --gtest_filter="RHIRendering.meshlet_lod_stream_persistent_frontier_oracle" --output-dir <out-dir>

# Python analyzer unit tests & Go/No-Go report evaluation
E:\metallic\.venv\Scripts\python.exe -B tests/perf/TestStreamFrontierTail.py -v
E:\metallic\.venv\Scripts\python.exe -B Tools/Perf/AnalyzeStreamFrontierTail.py report <out-dir>\StreamFrontierTailSyntheticAB.json
```

## Remaining Unvalidated Gate (`Refs #26.`)

- Live `MiniZorah` / `ZorahFull` roam capture with `benchmarkFrontierTailStats = true` and paired A/B (`benchmarkPersistentFrontierQueue = false` vs `true`) verifying net `Stream traversal` speedup and `MiniZorahSpatialDemandCloseout.md` 14-buffer / 6-image byte-exact restoration on a Zorah-equipped host.
