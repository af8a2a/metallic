# VSM Compact / Indirect Build Attribution & Retirement Decision

> **Decision (2026-12-14, NVIDIA GeForce RTX 5060 / driver `621.01`)**: **Retire / Archive standalone `compact-build` without adoption.**
>
> - `VirtualShadowMapSettings::compactBuild` remains **`false`** by default (reproduction-only control; `instanceBuild` continues to use the shared indirect-build infrastructure).
> - `compact-build` is moved from **Live** to **Retired** in [`Tools/Perf/VirtualShadowMapRetiredExperiments.md`](../Tools/Perf/VirtualShadowMapRetiredExperiments.md) and [`Tools/Perf/VirtualShadowMapBitset.py`](../Tools/Perf/VirtualShadowMapBitset.py).
> - All performance figures below are strictly **pass-interval (`buildMs`, `shadowsMs`) and RenderGraph (`graphMs`) GPU spans** — never extrapolated to whole-frame presentation FPS.

## 1. Split Finalize Attribution (`virtual-shadow-map-build-attribution-v2`)

Prior attribution (`virtual-shadow-map-build-attribution-v1`) merged `vsmFinalizeMain` and the trailing raster publication barriers into a single `VSM build finalize` span (`79–124 μs`), making it impossible to separate kernel work from post-publish synchronization.

`VirtualShadowMapsRecord.cpp` (`buildGpu.next("VSM build finalize publish")`) and `VirtualShadowMapsBatched.cpp` now split the finalize phase into two sibling substages under `VSM build`:

| Substage | Scope |
| --- | --- |
| `VSM build direct` | Direct 64-triangle cluster build (`compactBuild = false`), including multi-batch barriers |
| `VSM build compact` | Candidate compaction (`vsmCompactMain`, 32-thread candidate for `!VSM_INSTANCE_BUILD`) |
| `VSM build compact sync` | Merged publication barrier (`ComputeShader \| DrawIndirect`, `ShaderRead \| ShaderWrite \| IndirectRead`) |
| `VSM build indirect` | Indirect build dispatches (`vsmBuildMain` with `VSM_COMPACT_BUILD=1`) |
| `VSM build finalize sync` | Build-output dependency before finalize |
| `VSM build finalize` | `vsmFinalizeMain`, internal page-table barrier, and nested `VSM propagate mappings` (`!singlePage`) |
| `VSM build finalize publish` | Trailing publication barriers before `VSM raster` (empty when batched `overlapRasterPrepare` defers publication into `VSM raster prepare`) |

`Tools/Perf/VirtualShadowMapBuildAttribution.py` (`virtual-shadow-map-build-attribution-v2`) requires both `finalizeMs` and `finalizePublishMs` in the same two-block ABBA batch (while keeping `v1` historical packages readable offline with `finalizePublishMs` marked `unavailable`), and additionally reports nested `propagateMappingsMs` (child of `finalizeMs`, never double-counted into `buildMs`).

### Measured Split-Finalize Results (RTX 5060, Sponza 1920×1080 `--core-only`)

Workload: `Pipelines/Samples/virtual_shadow_map_sponza.metallic_graph.json` (`1920×1080`, `Asset/Sponza/SponzaVSM.metallic_scene.json`, 6 clipmaps, `128×128` virtual pages, 2048 physical pages, SMRT `2×16`, `cacheEnabled=true`, `cacheLayering=true`, `cameraMotion` along X `amplitude=1.5, period=128`, `comparisonStartFrame=16`, `freezeStreamingFrame=16`, `cameraCut=true` at frame 16, 96 frames/process, first 32 excluded).

Values are the **median of 4 independent process medians** per arm in a single 2-block ABBA batch (8 processes; substage medians do not sum identically to parent medians; validation, work counters, and image readback off):

| Stage (ms) | A direct | B 32-thread compact | Notes |
| --- | ---: | ---: | --- |
| `buildMs` | `0.296488` | `0.247656` | Inclusive parent `VSM build` |
| `directMs` | `0.065184` | `unavailable` | Arm A direct build |
| `compactMs` | `unavailable` | `0.025512` | Arm B 32-thread compact |
| `compactSyncMs` | `unavailable` | `0.000288` | Compact -> indirect barrier |
| `indirectMs` | `unavailable` | `0.062048` | Arm B indirect build |
| `finalizeSyncMs` | `0.000288` | `0.000288` | Build -> finalize barrier |
| **`finalizeMs`** | **`0.220304`** | **`0.144560`** | **`58.37%` of Arm B Build** |
| **`finalizePublishMs`** | **`0.002992`** | **`0.002880`** | **`1.16%` of Arm B Build** |
| `propagateMappingsMs` *(child of `finalizeMs`)* | `0.050960` | `0.030600` | Nested child, not added twice |
| `finalizeMs - propagateMappingsMs` *(derived upper bound)* | `0.169344` | `0.113960` | `46.02%` of Arm B Build (`vsmFinalizeMain` + internal sync) |
| `buildUnattributedMs` | `0.001136` | `0.001848` | Parent minus direct children |
| `shadowsMs` | `8.393480` | `7.855264` | Pass-level Shadows GPU span |
| `graphMs` | `21.066688` | `18.122344` | Full RenderGraph GPU span |

**Key attribution findings**:

1. **Post-publish barriers are NOT the bottleneck**: `finalizePublishMs` is only `2.88 μs` (`1.16%` of Arm B Build) in Arm B and `2.99 μs` in Arm A. Virtually all time previously merged into `finalize + publish` sits inside `finalizeMs` (`144.56 μs` in Arm B, `220.30 μs` in Arm A).
2. **Compact + indirect remains slower than direct build**: Even with the 32-thread compact kernel, `compactMs + compactSyncMs + indirectMs` = `87.85 μs` vs `directMs` = `65.18 μs` (`+22.66 μs` slower inside the non-finalize build phase). The shorter `finalizeMs` in Arm B reflects BottomOfPipe pipeline tail redistribution across stage boundaries rather than a real reduction in finalize shader work (Arm A and Arm B execute the exact same `vsmFinalizeMain` and `vsmPropagateMappingMain` kernels over identical page tables).

## 2. Ready-Page Counting Atomics & Measurement Boundary

From the paired verified diagnostic capture (`Diagnostic` A & B, identical post-warmup medians per frame across both arms):

| Diagnostic metric (post-warmup median / frame) | A direct | B 32-thread compact | Source |
| --- | ---: | ---: | --- |
| `validMappedFinePages` (`statistics[24]`) | `2047.0` (`min 2047, max 2047`) | `2047.0` (`min 2047, max 2047`) | `PageFinalize.slang:175-182` |
| Wave-32 `statistics[24]` atomic lower bound (`ceil(2047/32)`) | `64` | `64` | Wave-reduced since commit `6ca12fff` |
| Residual `vsmCacheAdd` atomics (total) | `1626.0` | `1626.0` | `PageFinalize.slang:102, 120, 174` |
| — `staticReusedFinePages` (`vsmCacheAdd`) | `1597.0` | `1597.0` | `PageFinalize.slang:174` (`cacheLayering=true`) |
| — `compositeDirtyFinePages` / `staticDirtyFinePages` | `14.5` / `14.5` | `14.5` / `14.5` | `PageFinalize.slang:102, 120` |

**Findings and explicit measurement boundary**:

- **Ready-page `statistics[24]` atomics were already wave-reduced**: Commit `6ca12fff` replaced per-page `InterlockedAdd(statistics[24], 1u)` with `WaveActiveSum(validFinePage)` + `WaveIsFirstLane()` (`PageFinalize.slang:179-182`), cutting ready-page counting atomics up to `32×` (from `2047` to a wave-32 lower bound of `64` atomics/frame on Sponza).
- **Remaining unreduced atomic hotspot in `vsmFinalizeMain` is orthogonal to `compactBuild`**: With `cacheLayering=true`, `PageFinalize.slang:174` still executes unreduced per-page `vsmCacheAdd(push, kVSMCacheStaticReusedFinePages, 1u)` (`1597` atomics/frame — `25×` the wave-reduced `statistics[24]` traffic). Both direct and compact paths execute the exact same finalize kernel, so any future wave-reduction of `vsmCacheAdd` benefits production direct build directly without requiring `compactBuild`.
- **Measurement boundary**: RenderGraph BottomOfPipe GPU timestamps delimit command intervals, not single-instruction LSU atomic stall cycles (which require hardware source-level counter profiling such as Nsight `l1tex__t_requests_pipe_lsu_mem_global_op_atom`). Therefore `finalizeMs` (`58.37%` of Arm B Build) and `finalizeMs - propagateMappingsMs` (`0.113960 ms`, `46.02%` of Arm B Build) constitute a **strict upper bound** on all `vsmFinalizeMain` work (page-table scan, cache diagnostics, draw-argument emission, wave-reduced `statistics[24]`, and internal barrier) within Arm B Build.

## 3. Structural Candidate (`32-thread compact`), Pre-Declared `Budget.json`, and A/B Results

### Structural Candidate (`Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ClusterCulling.slang`)

- Switched `!VSM_INSTANCE_BUILD` `vsmCompactMain` from `[numthreads(64, 1, 1)]` to **`[numthreads(32, 1, 1)]`** (preserving `[numthreads(64, 1, 1)]` when `VSM_INSTANCE_BUILD` is enabled for `vsmEmitInstanceRange`).
- Added a `singleWaveGroup` fast path in `vsmCullCluster` that returns `waveMask` directly on `>=32`-lane waves (`!VSM_WORKLOAD_DIAGNOSTICS`), eliminating the idle second warp, `g_vsmClusterLevelMask` LDS write, and `GroupMemoryBarrierWithGroupSync()`.
- Preserved the exact candidate buffer and indirect-argument ABI (`10/10` probes in `virtual_shadow_map_compact_build_arguments`, `72/72` states in `virtual_shadow_map_compact_build_equivalence`).

### Pre-Declared Budget (`Budget.json`)

Written **before** the first GPU process by `Tools/Perf/VirtualShadowMapBuildAttribution.py prepare-cases`:

- `protocol`: `virtual-shadow-map-compact-build-budget-v1`
- `candidate`: `32-thread-compact`
- `created`: `2026-12-14T09:22:19.573776+00:00`
- `SHA256`: `ecbe78db9093de5f64138dca5c788d140ebaf752c32e97a7052f7837de1e431e`
- Budget: Attribution `2` ABBA blocks (`8` procs, `96` frames, warmup `32`), Diagnostic `2` procs (`64` frames, warmup `32`, checkpoints `16/32/63`), Discovery `2` ABBA blocks (`8` procs, `96` frames, warmup `32`), conditional Confirmation `3` ABBA blocks (`12` procs, `96` frames, warmup `32`).
- `stoppingRule`: `stop_after_discovery_if_not_promising_no_extra_samples`; adoption requires independent Confirmation `buildMs` `lower95 >= +3%` and `graphMs` `lower95 >= -2%`.

### Diagnostic Equivalence (2 processes, 64 frames, VVL + synchronization validation ON)

- Outcome: **`diagnostic_passed`** (`nextAction = run_discovery`).
- Verified bit-exact across Arm A and Arm B on all canonical frames (`>=16`): PNG, linear HDR (`Deferred.color`), depth, shadow, visibility, legacy 32-word statistics, all 60 v7 `exactBuildDiagnostics` counters, and all 27 deterministic v7 `gpuWork` counters (excluding wave-schedule-dependent `markPageRequests` and `markReceiverMaskAtomicOrs`).

### Ordinary A/B Timing (VVL, substages, work counters, and image readback OFF)

- **Discovery (2 ABBA blocks = 8 independent processes, 96 frames, warmup 32)**:
  - `decision = "inconclusive"`, `effectAssessment = "promising_gain"`, `nextAction = "run_confirmation"` (triggered conditional Confirmation per `Budget.json`).
  - `buildMs`: `+42.01%` (`95% CI [-365.87%, +92.78%]`, block gains `[+50.78%, +31.67%]`; high Arm A spread `relativeRange = 0.936`).
  - `graphMs`: `+8.53%` (`95% CI [-73.97%, +51.91%]`); `shadowsMs`: `-1.08%`; `rasterMs`: `-113.97%`; `projectionMs`: `+2.81%`.
- **Independent Confirmation (3 ABBA blocks = 12 independent processes, NOT pooled with Discovery; STOPPED strictly afterward per `Budget.json`)**:

| Pass / Graph Interval | Estimate (B vs A) | 95% Student-t CI | Block gains (B0, B1, B2) | Gate status |
| --- | ---: | ---: | --- | --- |
| **`buildMs`** *(primary)* | **`-19.00%`** | **`[-461.21%, +74.77%]`** | `[+16.91%, +17.13%, -144.69%]` | **Failed** (`lower95 < +3%`) |
| **`graphMs`** *(guard)* | **`-1.66%`** | **`[-9.53%, +5.65%]`** | `[-4.89%, +1.21%, -1.38%]` | **Failed** (`lower95 < -2%`) |
| `shadowsMs` | `-6.86%` | `[-18.05%, +3.26%]` | `[-3.88%, -5.01%, -11.88%]` | Regressed in all 3 blocks |
| `rasterMs` | `-13.39%` | `[-45.62%, +11.70%]` | `[-2.35%, -13.80%, -25.17%]` | Regressed in all 3 blocks |
| `markMs` / `allocatorMs` / `resetMs` / `projectionMs` | `+0.75%` / `+1.21%` / `-0.47%` / `+0.51%` | — | — | Neutral |

- Confirmation verdict: **`inconclusive / uncertain` (`nextAction = retain_candidate`)**. Per-process Confirmation `buildMs` (ms): B0 A=`0.294688`/`0.299552`, B=`0.277024`/`0.220016`; B1 A=`0.299808`/`0.297600`, B=`0.276176`/`0.221888`; B2 A=`0.241536`/`0.297680`, B=`0.280288`/`1.535872` (Arm B tail outlier, `relativeRange = 4.757` vs Arm A `0.196`).
- **No samples were added** after Confirmation. Across three rounds of experimentation (2026-10-30 initial compact, 2026-10-30 merged sync barrier, and 2026-12-14 32-thread compact), standalone `compact-build` has never confirmed a `>= 3%` Build improvement and showed negative Confirmation estimates on `buildMs`, `shadowsMs`, `rasterMs`, and `graphMs`.

## 4. Verification Summary

- **RTX 5060 GPU Regressions (`MetallicRHITestsVSM.exe --rhi-bindless --rhi-validation`, driver `621.01`, VVL `1.4.363.0`)**:
  - `virtual_shadow_map_compact_build_arguments` (10 probes): **PASS** (0 VUIDs, 0 skips)
  - `virtual_shadow_map_compact_build_equivalence` (72 states): **PASS** (0 VUIDs, 0 skips)
  - `virtual_shadow_map_profiling` (split `VSM build finalize` + `VSM build finalize publish`): **PASS** (0 VUIDs, 0 skips)
- **Python Unit Suites & Audits**: `TestVirtualShadowMapBuildAttribution.py`, `TestVirtualShadowMapBitset.py`, `TestVirtualShadowMapGPUProfile.py`, `TestVirtualShadowMapOptimization.py`, `CheckShaderModules.py`, `CheckRepositoryConventions.py` — all PASS.
