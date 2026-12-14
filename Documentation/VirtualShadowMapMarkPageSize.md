# VSM Directional Mark Page-Size Specialization & Projection Attribution

> **Decision & Correction (2026-12-14, NVIDIA GeForce RTX 5060 / driver `621.01`, [Issue #15](https://github.com/af8a2a/metallic/issues/15))**:
> **Keep `VSM_MARK_PAGE_SHIFT` unconditionally active in production, and retract the historical 2026-10-31 "Projection −35.30%实测回退" claim.**
>
> - Independent two-binary `mode=timing` confirmation (`n = 3` ABBA blocks / `12` timing + `2` VVL diagnostic processes per workload, zero retired properties, `0` VUIDs, 100% bit-exact parity) shows **`VSM projection` is neutral within noise** across all three sub-spans (`prepare`, `dispatch`, `publish`) on both `Sponza` `1920×1080` SMRT `2×16` (`−0.04%`, 95% CI `[−0.26%, +0.19%]`, `+0.19 µs`) and low-Mark `SponzaLowMark` `768×512` SMRT `1×4` (`+0.01%`, 95% CI `[−0.31%, +0.33%]`, `−0.01 µs`).
> - `VSM mark` improves by **`+4.45%`** (`[+4.26%, +4.64%]`) on `Sponza` and **`+5.19%`** (`[+3.93%, +6.43%]`) on `SponzaLowMark`; `Shadows` improves cleanly on both (`+1.09% [+0.83%, +1.35%]` and `+0.92% [+0.42%, +1.42%]`), and `RenderGraph` stays positive (`+0.39% [−0.50%, +1.27%]` and `+0.41% [−0.63%, +1.45%]`).
> - All timings below are strictly **pass-interval (`VSM mark`, `VSM projection` and sub-spans, `Shadows`) and `RenderGraph` GPU timestamps** with GPU clocks unaltered and no system-level GPU exclusivity claim; they are never extrapolated to presented FPS.

## 1. Implementation Scope & Retired Switches

For directional virtual shadow maps (`validProjectionSettings` guarantees `pageSize` is a power of two in `[1, 128]`), [`VirtualShadowMapsRecord.cpp`](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L102) unconditionally computes `markPageShift = std::countr_zero(settings.pageSize)` (`7` for `pageSize = 128`; `-1` for non-directional per-face lights) and injects `VSM_MARK_PAGE_SHIFT` exclusively into the Mark entry (`vsmMarkMain`, [`VirtualShadowMapsRecord.cpp`](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L1235-L1239)). Unified view Mark ([`VirtualShadowMapsBatched.cpp`](../Source/Runtime/Render/Shadow/VirtualShadowMapsBatched.cpp#L58-L74)) also passes the common shift across batched jobs. Projection receives its own separate macro `VSM_PROJECTION_PAGE_SHIFT` on `vsmProjectMain` ([`VirtualShadowMapsRecord.cpp`](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L1240-L1249)).

Under `VSM_MARK_PAGE_SHIFT >= 0`, exact unsigned power-of-two shifts replace integer division/multiplication in Mark page addressing:

- [`ProjectionGeometry.slang`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ProjectionGeometry.slang#L309-L319): `vsmVirtualPage` replaces `texel / pageSize` with `texel >> VSM_MARK_PAGE_SHIFT`.
- [`ParametersAndDiagnostics.slang`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ParametersAndDiagnostics.slang#L192-L194): `vsmReceiverTexelMask` replaces `(local * 8u) / pageSize` with `(local * 8u) >> VSM_MARK_PAGE_SHIFT`.
- [`ReceiverMarking.slang`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ReceiverMarking.slang#L35-L36): directional footprint, ray-page, and subtile address helpers use `VSM_MARK_PAGE_SHIFT` shifts.

The historical runtime properties `markPageSizeSpecialization` and `benchmarkMarkPageSizeSpecialization` remain permanently retired (see [VirtualShadowMapProductionOptimizations.md](VirtualShadowMapProductionOptimizations.md) and [VirtualShadowMapRetiredExperiments.md](../Tools/Perf/VirtualShadowMapRetiredExperiments.md)). Re-evaluating the specialization therefore uses a **two-binary no-override** comparison rather than runtime switches.

## 2. Active Production Default Switches & SPIR-V Audit (2026-12-14)

### Environment & Two-Binary Identity

- **Host**: Windows x64, VS2026 MSVC + Ninja, `E:\metallic\build-ci` (`RelWithDebInfo`), NVIDIA GeForce RTX 5060 (`GB206`), driver `621.01`, `METALLIC_SLANG_DESCRIPTOR_MODE=mapped`, pre-run GPU telemetry `22%` SM / `4,305 MiB` / `49.18 °C`.
- **Arm A (`ref`, companion-only, never merged)**: `swarm/issue-15-vsm-mark-page-size-ref` @ `2c2a05d1` — overrides `VSM_MARK_PAGE_SHIFT = "-1"` on `index == 1` (`vsmMarkMain`) only while preserving `VSM_PROJECTION_PAGE_SHIFT = "7"` on `index == 5` (`vsmProjectMain`). Binary `MetallicRHITestsVSM.exe` SHA-256: `fbdf14afbb6002d2e75ac3f70e633d78971a4a2d2d81ddc9139d097a739b0075`.
- **Arm B (`prod`, production branch)**: `swarm/issue-15-vsm-mark-page-size` @ `4cb67a78` — zero `Source/` or `Shaders/` edits relative to `origin/modernization`, compiling `VSM_MARK_PAGE_SHIFT = "7"` on `vsmMarkMain`. Binary `MetallicRHITestsVSM.exe` SHA-256: `62b9277b15cabb678573b223d463833477755204529093115594e42c10dabac4`.
- **Runner & Protocol**: [`Tools/Perf/VirtualShadowMapMarkPageSizeStudy.py`](../Tools/Perf/VirtualShadowMapMarkPageSizeStudy.py) (`virtual-shadow-map-mark-page-size-study-v1`), invoking [`Tools/Perf/VirtualShadowMapAcceptance.py`](../Tools/Perf/VirtualShadowMapAcceptance.py) (`mode=timing` with `benchmarkGPUProfile=true`, validation/work-counters/image-readback off, `96` frames/process, `32` warmup frames, `3` independent ABBA blocks = `12` timing processes per workload; plus `mode=diagnostic` with VVL + synchronization validation on, `64` frames, warmup `32`, image captures at frames `16, 32, 63`, streaming frozen at frame `16` with `cameraCut=true` and `forceShadowRedraw=true` on frame `16` / `false` on frame `17`).

### Active Default Switch Set

Identical across Arm A, Arm B, `Sponza`, and `SponzaLowMark` (only viewport resolution and SMRT sample count differ between workloads):

| Default switch / capability | State | Effective configuration in this study |
| --- | --- | --- |
| `demandBudget` | **on** | `demandDrivenBudget` enabled; `physicalPageBudget = 2048` |
| `gridProjection` | **on** | Pass default enabled; single directional light in Sponza takes per-face `vsmProjectMain` rather than multi-face `vsmProjectOnePassMain` |
| `adaptiveRayCount` (ARC) | **on** | `computeSubgroupBallotArithmetic` active (`adaptiveRayCount=true` on `vsmProjectMain`) |
| `hashCoverage` | **mixed (Mark LDS + bitsets on; layered receiver mask off)** | Mark page-dedup LDS hash (`optimizeMark=true`, `gVsmMarkedPages`), `clusterPageBitset=true`, and `trianglePageBitset=true` **on**; `cacheLayering=false`, `receiverMask=false`, `aggregateReceiverMask=false` **off** |
| `propagatedMapping` | **on** | Unconditional post-[Issue #9](https://github.com/af8a2a/metallic/issues/9) default (`[VSMMappingShader] propagatedMapping=true`) |
| Other VSM defaults | fixed | `directionalMark=true`, `markCacheLevels=6`, `markRayPages=true`, `directionalProjection=true`, `projectionPageShift=7`, `directionalBuild=true`, `compactBuild=false`, `dirtyPageHierarchy=false`, `directBuildGroupLOD=false`, `pageSize=128`, `clipmapCount=6`, `smrtTemporalEnabled=true`, `cacheEnabled=true` |

### Actual `[VSMShader]` & `[VSMMappingShader]` SPIR-V SHA-256 Verification

Verified across all timing and diagnostic processes on both `Sponza` and `SponzaLowMark`: **only `vsmMarkMain` changed between Arm A (`markPageShift=-1`) and Arm B (`markPageShift=7`)**; `vsmProjectMain` (`projectionPageShift=7`) and every other VSM stage executed **100% byte-identical SPIR-V**:

| Entry / log tag | Mode | Arm A (`markPageShift=-1`) SPIR-V SHA-256 | Arm B (`markPageShift=7`) SPIR-V SHA-256 | Parity |
| --- | --- | --- | --- | --- |
| `vsmMarkMain` (`[VSMShader]`) | `timing` | `f850e2f3159a9d1177ba750e23a02e0711e1283972f258ddcd5b2e8f31fb33d8` | `358a1c42f2a0da605fc3979eac8f6ce00b53dea5c4006b3b5dac67626c84ed48` | Changed (isolated target) |
| `vsmProjectMain` (`[VSMShader]`) | `timing` | `bc8b63847ecf6d9da89498f4a2240840f11d4e324bf20c02e52480e162d42667` | `bc8b63847ecf6d9da89498f4a2240840f11d4e324bf20c02e52480e162d42667` | **Identical** (`projectionPageShift=7`) |
| `vsmBuildMain` (`[VSMShader]`) | `timing` | `a77c9726f2f541db...` | `a77c9726f2f541db...` | **Identical** |
| `vsmRasterMeshMain` (`[VSMShader]`) | `timing` | `717b986235c3fb02...` | `717b986235c3fb02...` | **Identical** |
| `vsmDepthFragmentMain` (`[VSMShader]`) | `timing` | `03493943f1a522ee...` | `03493943f1a522ee...` | **Identical** |
| `vsmPropagateMappingMain` (`[VSMMappingShader]`) | `timing` | `6290a7f65c964a13935bf5d77e17ce475eb812377d4cad5f395c1591365135cb` | `6290a7f65c964a13935bf5d77e17ce475eb812377d4cad5f395c1591365135cb` | **Identical** |
| `vsmMarkMain` (`[VSMShader]`) | `diagnostic` | `4c39b5b96dc83d41...` | `0fa62c183ac63a6d...` | Changed (isolated target) |
| `vsmProjectMain` (`[VSMShader]`) | `diagnostic` | `1e0100cc848f39f1...` | `1e0100cc848f39f1...` | **Identical** (`projectionPageShift=7`) |
| `vsmBuildMain` / `vsmRasterMeshMain` / `vsmDepthFragmentMain` / `vsmPropagateMappingMain` | `diagnostic` | `e79b01b472ab9e5c...` / `5d9900a62cbc6ff5...` / `03493943f1a522ee...` / `6290a7f65c964a13...` | identical | **All identical** |

## 3. Primary Fixed-Camera Sponza Results (`1920×1080`, SMRT `2×16`)

Workload: core-only graph derived from `Pipelines/Samples/realtime_lighting_vsm.metallic_graph.json` (`1920×1080`, fixed Sponza camera, `6` clipmaps, `128` page size, `2048` physical pages, SMRT `2×16`, temporal enabled; timing manifest `fc7f2f28...`, diagnostic manifest `dc3208d3...`).

### Projection Sub-Span & Pass Timing (3 Independent ABBA Blocks = 12 Processes)

Absolute times are the median of 6 per-process medians per arm; gains (`1 − B/A`, positive = Arm B faster) and 95% Student-t CIs are computed from the 3 independent ABBA block log ratios (`VirtualShadowMapsProjection.cpp` emits [`VSM projection`, `VSM projection prepare`, `VSM projection dispatch`, `VSM projection publish`](../Source/Runtime/Render/Shadow/VirtualShadowMapsProjection.cpp#L139-L175) under `benchmarkGPUProfile=true`; see [VirtualShadowMapProfiling.md](VirtualShadowMapProfiling.md)):

| GPU scope | Arm A ref (ms) | Arm B prod (ms) | Mean block delta (ms) | ABBA gain | 95% CI | Block gains (B0, B1, B2) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **`VSM mark`** (`markMs`) | `0.288168` | `0.275544` | `−0.012813` `[−0.013365, −0.012262]` | **`+4.45%`** | `[+4.26%, +4.64%]` | `[+4.51%, +4.36%, +4.47%]` |
| — `VSM mark dispatch` | `0.287056` | `0.274440` | — | `+4.46%` | — | — |
| — `VSM mark publish` | `0.000256` | `0.000288` | — | — | — | — |
| **`VSM projection`** (`projectionMs`) | `0.538944` | `0.539000` | `+0.000189` `[−0.001028, +0.001407]` | **`−0.04%`** | `[−0.26%, +0.19%]` | `[−0.09%, −0.08%, +0.07%]` |
| — **`VSM projection prepare`** | `0.000032` | `0.000032` | `0.000000` | **`0.00%`** | — | flat (`32 ns`) |
| — **`VSM projection dispatch`** | `0.531568` | `0.531496` | `+0.000005` `[−0.000266, +0.000277]` | **`0.00%`** | `[−0.05%, +0.05%]` | `[−0.02%, −0.01%, +0.02%]` |
| — **`VSM projection publish`** | `0.006608` | `0.006808` | `+0.000085` `[−0.000218, +0.000389]` | **`−1.30%`** | `[−6.24%, +3.42%]` | `[−3.02%, −1.71%, +0.80%]` |
| — `projectionUnattributedMs` | `0.000448` | `0.000448` | `+0.000005` | — | — | `parent − (prepare+dispatch+publish)` |
| **`Shadows`** (`shadowsMs`) | `1.074896` | `1.063112` | `−0.011736` `[−0.014518, −0.008954]` | **`+1.09%`** | `[+0.83%, +1.35%]` | `[+1.20%, +0.99%, +1.09%]` |
| **`RenderGraph`** (`graphMs`) | `4.216496` | `4.201584` | `−0.016552` `[−0.054096, +0.020992]` | **`+0.39%`** | `[−0.50%, +1.27%]` | `[+0.21%, +0.80%, +0.17%]` |
| `VSM allocator` (`allocatorMs`) | `0.008600` | `0.008760` | `+0.000160` | `−1.86%` | `[−3.72%, −0.03%]` | `+0.16 µs` sub-µs floor |
| `VSM build` (`buildMs`) | `0.024264` | `0.024256` | — | `−0.03%` | `[−0.33%, +0.26%]` | stable (`24.3 µs`) |
| `VSM raster` (`rasterMs`) | `0.005568` | `0.006520` | `+0.000670` | — | — | `+0.67 µs` warm empty-raster floor |
| `VSM reset` (`resetMs`) | `0.008912` | `0.008920` | — | `−0.24%` | — | stable (`8.9 µs`) |

- **Attribution verdict**: **`no_projection_regression_within_noise`** (`projectionRegressed = false`, `projectionStatisticallySlowerAtZero = false`, `netGraphMeetsMinus2PctFloor = true`).
- **Diagnostic equivalence (`Diag-Sponza`, `48` compared frames `[16..63]`, `VVL = 0`)**: **100% bit-exact** on `Deferred.color`, `Shadows.shadows`, `VBuffer.depth`, and `VBuffer.visibility` at frames `16, 32, 63`; `stats32Exact = true`, `buildDiagnosticsExact = true`, `stableWorkCountersExact = true` (only the expected atomic-schedule counter `markPageRequests` differs by at most `12` out of `3,244,199` vs `3,244,240`; `projectionRays = 128,046,853`, `projectionAdaptiveSavedRays = 728,891`, `projectionMappingLoads = 229,602,473`, `projectionMappedAncestors = 0` are exact).

## 4. Low-Mark-Gain Companion (`SponzaLowMark`, `768×512`, SMRT `1×4`)

To test whether shrinking Mark work by `~4.7×` (smaller viewport and `8×` fewer SMRT samples; timing manifest `fa36ee40...`, diagnostic manifest `202c1430...`) could expose any hidden Projection penalty or turn `Shadows`/`RenderGraph` negative when Mark savings are only a few microseconds:

| GPU scope | Arm A ref (ms) | Arm B prod (ms) | Mean block delta (ms) | ABBA gain | 95% CI | Block gains (B0, B1, B2) |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **`VSM mark`** (`markMs`) | `0.060976` | `0.057896` | `−0.003165` `[−0.003951, −0.002379]` | **`+5.19%`** | `[+3.93%, +6.43%]` | `[+5.49%, +4.61%, +5.46%]` |
| — `VSM mark dispatch` | — | — | — | `+5.30%` | — | `markPublishMs 0.000288 → 0.000288` |
| **`VSM projection`** (`projectionMs`) | `0.097128` | `0.097168` | `−0.000008` `[−0.000318, +0.000302]` | **`+0.01%`** | `[−0.31%, +0.33%]` | `[−0.07%, +0.16%, −0.07%]` |
| — **`VSM projection prepare`** | `0.000032` | `0.000032` | `0.000000` | **`0.00%`** | — | flat (`32 ns`) |
| — **`VSM projection dispatch`** | `0.090944` | `0.090968` | `+0.000011` | **`−0.01%`** | `[−0.08%, +0.06%]` | flat (`+11 ns`) |
| — **`VSM projection publish`** | `0.005584` | `0.005648` | `−0.000011` | **`+0.21%`** | `[−5.49%, +5.60%]` | flat (`−11 ns`) |
| — `projectionUnattributedMs` | `0.000448` | `0.000448` | `0.000000` | `0.00%` | — | — |
| **`Shadows`** (`shadowsMs`) | `0.296288` | `0.293352` | `−0.002731` `[−0.004229, −0.001232]` | **`+0.92%`** | `[+0.42%, +1.42%]` | `[+0.70%, +0.97%, +1.10%]` |
| **`RenderGraph`** (`graphMs`) | `1.250264` | `1.244872` | `−0.005179` `[−0.018190, +0.007832]` | **`+0.41%`** | `[−0.63%, +1.45%]` | `[−0.05%, +0.51%, +0.77%]` |
| `VSM allocator` / `build` / `raster` / `reset` | `0.014864` / `0.024256` / `0.005488` / `0.008896` | `0.015272` / `0.024256` / `0.005504` / `0.008880` | — | `build +0.04%` | `build [−0.15%, +0.23%]` | all stable |

- **Attribution verdict**: **`no_projection_regression_within_noise`**. Even when Mark shrinks to `0.061 ms` (`−3.17 µs` savings), `VSM projection` remains strictly flat (`+0.01%`), `Shadows` improves cleanly (`+0.92%`, 95% CI strictly positive `[+0.42%, +1.42%]`), and `RenderGraph` stays positive (`+0.41%`, well above the `−2%` floor).
- **Diagnostic equivalence (`Diag-SponzaLowMark`, `48` compared frames, `VVL = 0`)**: **100% bit-exact** across all four output buffers at frames `16, 32, 63`, `stats32Exact = true`, `buildDiagnosticsExact = true`, `stableWorkCountersExact = true` (`markPageRequests` max scheduling delta `10`, `880,143` vs `880,146`).

## 5. Historical Archive & Correction / Retraction (Superseding Former `:63`)

### Summary of Prior Archived Runs

1. **2026-10-31 initial confirmation (`521250d3`, retired into production in `1f206a80`, RTX 5070 Ti / driver `621.01`, `1920×1080` Sponza, SMRT `2×16`, 3 ABBA blocks = 12 processes)**:
   - Correctness passed `98` GPU equivalence states (including page sizes `1..128`), `8`-frame `1→128→16→1` mutation, and byte-exact Sponza diagnostics (`VVL = 0`). Mark SPIR-V reduced `OpUDiv 4→0`, `OpShiftRightLogical 40→44`, native binary `72,448 → 64,640 B` (`−10.78%`), with identical `Build`/`Projection`/`Raster` SPIR-V.
   - Confirmation table: `Mark` `1.3186 → 1.0712 ms` (`+18.93%`, `[+18.30%, +19.56%]`), `Shadows` `3.4293 → 3.1969 ms` (`+7.08%`, `[+3.19%, +10.82%]`), `RenderGraph` `6.9019 → 6.6379 ms` (`+5.10%`, `[+1.03%, +9.00%]`), `Allocator` `0.0853 → 0.0690 ms` (`+18.90%`), `Build` `0.1588 → 0.1484 ms` (`+21.83%`, `[−27.74%, +52.16%]`), `Raster` `0.0477 → 0.0457 ms` (`+4.46%`), and **`Projection` `1.0213 → 1.4169 ms` (`−35.30%`, `[−49.81%, −22.19%]`)**.
   - Former line 63 characterized that `−35.30%` parent delta as *"Projection scope 增长是实测回退，不能因为 shader 未改就忽略"* and left an unnumbered follow-up asking to locate the Projection scope increase before evaluating orthogonal Projection candidates.
2. **2026-11-05 receiver-mask shift extension (`300e9eba`)**:
   - Reused `VSM_MARK_PAGE_SHIFT` in `vsmReceiverTexelMask`, eliminating `2` vector `OpUDiv` instructions (`58,420 → 58,380 B` Mark SPIR-V) with exhaustive `11,050`-interval integer equivalence across page sizes `1..128`, byte-exact Sponza diagnostics, and neutral 1-block ABBA timing (`Mark +0.28%`, `Shadows +2.03%`, `RenderGraph +0.57%`).

### Correction & Retraction (2026-12-14)

**The 2026-10-31 statement claiming a "Projection 实测回退 (−35.30%)" caused by `VSM_MARK_PAGE_SHIFT` is formally retracted.**

Why the 2026-12-14 verification differs from the 2026-10-31 confirmation:

1. **Zero shader or workload difference in Projection**: In both rounds, `vsmProjectMain` SPIR-V is **100% byte-identical** across Arm A and Arm B (`bc8b63847ecf...` in timing, `1e0100cc848f...` in diagnostic), and all projection work counters (`projectionRays`, `projectionAdaptiveSavedRays`, `projectionMappingLoads`), page statistics, and output images match identically.
2. **Sub-span decomposition rules out both kernel and barrier slowdown**: Splitting `VSM projection` into `prepare`, `dispatch`, and `publish` shows `0.00%` (`0 ns`) on `prepare`, `0.00%` (`+5 ns`, CI `[−0.05%, +0.05%]`) on `dispatch`, and `−1.30%` (`+85 ns`, CI `[−6.24%, +3.42%]`, well within noise) on `publish` for `Sponza`, and `+0.01%` overall (`prepare 0.00%`, `dispatch −0.01%`, `publish +0.21%`) for `SponzaLowMark`.
3. **Synchronization-boundary / GPU-tail redistribution in the legacy un-split measurement**: In the 2026-10-31 build (`521250d3`), `VSM projection` was recorded only as an un-split BottomOfPipe parent span downstream of `Mark → Allocator → Build → Raster`. Notice that in the exact same 2026-10-31 table, unchanged `Allocator` jumped `+18.90%`, unchanged `Raster` moved `+4.46%`, and unchanged `Build` had an unusable `79.9%`-wide CI (`[−27.74%, +52.16%]`). Completing `Mark` `~247 µs` earlier shifted BottomOfPipe GPU timestamp tail attribution across the pre-refactor `Build`/`Raster` → `Projection` synchronization boundary. Subsequent production optimizations (`VSM_PROJECTION_PAGE_SHIFT`, `directionalProjection`, `propagatedMapping`, `ARC`, and stabilized `Build` barriers) reduced `Sponza` `VSM projection` to `0.539 ms` and `Build` to `0.024 ms` (`CI width < 0.6%`), completely eliminating that cross-stage measurement artifact.

No unnumbered follow-up remains open. `VSM_MARK_PAGE_SHIFT` remains unconditionally enabled in production with zero Projection regression across both full-resolution and low-Mark workloads.

## 6. Reproducing This Study

Generated captures and reports stay outside source control. To re-run the two-binary study against an identified reference binary (`VSM_MARK_PAGE_SHIFT=-1` on `vsmMarkMain` only) and the production binary:

```powershell
python -B Tools/Perf/VirtualShadowMapMarkPageSizeStudy.py prepare-cases --output <tmp>\vsm15\Cases --workloads Sponza SponzaLowMark --blocks 3
python -B Tools/Perf/VirtualShadowMapMarkPageSizeStudy.py run --phase diagnostic --workload Sponza --cases-dir <tmp>\vsm15\Cases --exe-a <ref>\MetallicRHITestsVSM.exe --exe-b <prod>\MetallicRHITestsVSM.exe --output <tmp>\vsm15\Diag-Sponza
python -B Tools/Perf/VirtualShadowMapMarkPageSizeStudy.py run --phase timing --workload Sponza --cases-dir <tmp>\vsm15\Cases --exe-a <ref>\MetallicRHITestsVSM.exe --exe-b <prod>\MetallicRHITestsVSM.exe --blocks 3 --output <tmp>\vsm15\Timing-Sponza
python -B Tools/Perf/VirtualShadowMapMarkPageSizeStudy.py report <tmp>\vsm15\Timing-Sponza <tmp>\vsm15\Report-Sponza --diagnostic <tmp>\vsm15\Diag-Sponza
```

Repeat the last three commands with `--workload SponzaLowMark` for the low-Mark-gain companion. Offline unit tests: `python -B -m unittest -v tests/perf/TestVirtualShadowMapMarkPageSizeStudy.py`.
