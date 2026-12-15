# Propagated VSM Projection Mappings

> **Status & Decision (2026-12-14, NVIDIA GeForce RTX 5060 `GB206` / driver `621.01`, `RelWithDebInfo`)**: **Propagated mappings remain unconditionally active on `modernization`.**
>
> - The `propagatedMapping` and `benchmarkPropagatedMapping` graph properties remain permanently retired on **both** `VirtualShadowMapPass` and `VirtualShadowMapLightsPass` (`RETIRED_PROPERTIES` in [`VirtualShadowMapBitset.py`](../Tools/Perf/VirtualShadowMapBitset.py#L77-L84), enforced by [`reject_retired_properties`](../Tools/Perf/VirtualShadowMapBitset.py#L205-L228) and `TestVirtualShadowMapBitset.py`).
> - All equivalence, single-face pass parity, simultaneous mode-2/mode-3 one-pass witness, split counters-off parity, and no-override 12-frame diagnostic gates pass (`40/40` witness frames in both `mapped` and `native` memory modes + `12`-frame Sponza and Mixed diagnostics, `0` VUIDs).
> - **Honest full-budget performance disclosure**: On current post-`8f380fe0` shaders with a full `2048`-page warm pool (`projectionMappedAncestors = 0`), `Mixed` (`9` faces, one-pass) cuts projection loads by `39.5%` and gains **`+1.67%`** on `projectionMs` (`-10.64 µs`, 95% CI `[+1.44%, +1.89%]`), whereas unconditional per-frame `vsmPropagateMappingMain` Build work (`+9.71 µs` Sponza / `+40.44 µs` Mixed) plus directional SMRT fast-path overhead on `Sponza` (`projectionMs +10.30 µs` / `-9.43%`) yield net full-budget warm RenderGraph deltas of **`-1.76%`** (`+22.85 µs`, 95% CI `[-2.43%, -1.08%]`) on `Sponza` and **`-0.87%`** (`+29.78 µs`, 95% CI `[-1.38%, -0.36%]`) on `Mixed`. The path is retained without rollback because it preserves Mixed's Projection gain and O(1) mode-2/mode-3 ancestor fallback under constrained physical-page budgets, while its warm full-budget cost traces to specific, addressable follow-up targets documented in [Section 4](#4-root-cause-analysis--follow-up-optimization-path).
> - **Evidence scope**: All timings below are strictly **pass-interval (`buildMs`, `projectionMs`, `shadowsMs`) and RenderGraph (`graphMs`) GPU spans** on fixed `Sponza` and `Mixed` scenes — never extrapolated to presented whole-frame FPS.

## 1. Storage, Publication, and Numerical Contract

The original `uint4` page-table prefix retains its ownership contract: physical page in `x`, requested/admitted flags in `y`, own projection level in `z`, and composite/static valid/dirty flags in `w`. Allocator ownership reconstruction, eviction, cache remapping, static depth reuse, and rasterization continue to consume only the prefix.

The page buffer appends a second `uint4` per virtual page (`totalPages * 16` bytes per face; for Sponza's six `128×128` clipmaps plus coarse page, `98,305 × 16 = 1,572,880` bytes, `~1.50 MiB` logical table storage — not an allocator or driver VRAM residency measurement). After [`vsmFinalizeMain`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageFinalize.slang#L219-L330) publishes ownership validity, [`vsmPropagateMappingMain`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageFinalize.slang#L304-L330) rebuilds the derived tail under the nested GPU scope `VSM propagate mappings` (recorded inside `VSM build finalize` in [`VirtualShadowMapsRecord.cpp`](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L1769-L1781) and [`VirtualShadowMapsBatched.cpp`](../Source/Runtime/Render/Shadow/VirtualShadowMapsBatched.cpp#L1143-L1154); never double-counted into inclusive Build time):

1. Distant single-page lights (`singlePage`) and zero-clipmap batched jobs skip propagation.
2. Dead local mip slots are skipped via `vsmLocalBlockDead` / `vsmLocalPageSlotActive` ([`PageFinalize.slang`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageFinalize.slang#L294-L300)), leaving unused local tail slots untouched.
3. When `VSM_STATIC_PAGE_HZB` is active, thread `id.x == 0u` also writes the 2D static-HZB indirect dispatch arguments ([`PageFinalize.slang`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageFinalize.slang#L317-L328)).
4. In batched Build with `overlapRasterPrepare`, raster draw-argument preparation overlaps with `vsmPropagateMappingMain` before a single publish barrier ([`VirtualShadowMapsBatched.cpp`](../Source/Runtime/Render/Shadow/VirtualShadowMapsBatched.cpp#L1139-L1155)).

### Record Format (`uint4(physicalPage, targetAddressOrLevel, packedParentPage, mode)`)

| Mode | Meaning | Lookup Behavior |
| --- | --- | --- |
| `0` | Unsupported geometry or directional outer-page border inset | Falls back to the original level-search loop (`projectionMappingSlowPaths++`). |
| `1` | Own page is admitted, resident, and valid | Returns this page's physical address directly without traversing ancestors. |
| `2` | Directional integer-parent ancestor or coarse jump (`targetLevel == clipmapCount`) | Maps relative NDC XY (`scale = 2^-(targetLevel - sourceLevel)`, `target.xy = source.xy * scale + (targetTranslation - sourceTranslation * scale)`, shared `target.z = source.z`) and clamps texels to the integer parent page; `targetLevel == clipmapCount` jumps directly to coarse fallback without incrementing `projectionMappedAncestors`. |
| `3` | Local-light dyadic mip ancestor or coarse jump (`targetLevel == clipmapCount`) | Valid when source axis is power-of-two, ancestor axes halve/clamp dyadically, and all four projection rows match; `targetLevel == clipmapCount` short-circuits the fine loop directly to coarse fallback ([`PageLookup.slang`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageLookup.slang#L88-L126), [`L219-L234`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageLookup.slang#L219-L234)). |

For directional mode 2, the integer parent page is `((sourcePage + sourceOrigin - axis/2) >> delta) - parentOrigin + axis/2` with signed arithmetic shift; parent pages on the outer row or column (`0` or `axis - 1`) emit mode `0` to preserve the half-texel containment inset. This is an explicit integer-hierarchy numerical contract rather than a bit-exact rewrite of per-level world-dot projection.

### Single-Face and Multi-Face Pass Alignment

Both `VirtualShadowMapPass` (single-face) and `VirtualShadowMapLightsPass` (multi-face) run propagated mappings unconditionally and reject `propagatedMapping` / `benchmarkPropagatedMapping` in [`VirtualShadowMapBitset.py`](../Tools/Perf/VirtualShadowMapBitset.py#L205-L228) (tested for both passes in [`TestVirtualShadowMapBitset.py`](../tests/perf/TestVirtualShadowMapBitset.py)). Direct pass-level equivalence between single-face `VirtualShadowMapPass` and `VirtualShadowMapLightsPass` is covered in [Section 2](#2-automated-equivalence--per-mode-witness-matrix).

## 2. Automated Equivalence & Per-Mode Witness Matrix

Verified on NVIDIA GeForce RTX 5060 (`GB206`, driver `621.01`, `RelWithDebInfo`, VVL + synchronization validation ON) in **both `mapped` and `native` memory modes**, **`0` VUIDs, `0` skips**:

| Test / Suite | Source | Frames / Cases | Verified Contract |
| --- | --- | ---: | --- |
| `virtual_shadow_map_propagated_mapping` | [`VirtualShadowMapPropagatedMappingTests.cpp`](../tests/rhi/VirtualShadowMapPropagatedMappingTests.cpp#L130-L460) | 19 probes | Oracle check of `vsmBuildPropagatedMapping` + `vsmFilterLookup` across directional mode-2 integer parents, negative origins, non-power-of-two/odd axes, outer-border inset fallback, overflow coarse, high-delta clamp, mismatched-Z fallback, own-page hit, physical remap, stale/unadmitted invalidation, invalid coarse, local spot dyadic/coarse/non-dyadic cases, plus dead local mip-slot preservation (`deadLocalSlotsPreserved > 0`). |
| `virtual_shadow_map_propagated_mapping_mixed_equivalence` — **Part 1 (`SingleVsLights`)** | [`VirtualShadowMapQualityTests.cpp`](../tests/rhi/VirtualShadowMapQualityTests.cpp#L4296-L4521) | 4 frames (`Budget16`/`256` × Cold/Warm) | Direct comparison of single-face `VirtualShadowMapPass` vs `VirtualShadowMapLightsPass`: 100% byte-exact shadow, debug, depth, Deferred linear HDR, 60 Build diagnostics, stats32 (slot 12 standalone capacity vs shared-pool `admittedFine + 1`), deterministic workload counters, active `VSM propagate mappings` scope on both passes, and constrained directional mode-2 witness (`dirMode2 = 1,037` at budget 16). |
| `virtual_shadow_map_propagated_mapping_mixed_equivalence` — **Part 2 (`MixedWitness`)** | [`VirtualShadowMapQualityTests.cpp`](../tests/rhi/VirtualShadowMapQualityTests.cpp#L4524-L4900) | 28 frames (`hard`/`pcf`/`smrt` × `LegacyLayout`/`Compact` × `44/44/96/512` Floor + `smrt` Compact Room) | 9-face mixed scene (`Sun + Moon + Spot + 6 Point faces`): `Standard` vs `NoDebug` 100% strict `==` across all 28 frames; `Standard` vs `StatisticsFallback` (per-face reference vs one-pass) 100% strict `==` on all 24 Floor frames across shadow, debug, depth, Deferred linear HDR, light-grid header/entries, 60 Build diagnostics, stats32, and workload counters. Simultaneously witnesses directional mode-2 + spot mode-3 + point mode-3 fine-ancestor hits in the **same** one-pass frame. |
| `virtual_shadow_map_propagated_mapping_mixed_equivalence` — **Part 3 (`SplitCountersOff`)** | [`VirtualShadowMapQualityTests.cpp`](../tests/rhi/VirtualShadowMapQualityTests.cpp#L4524-L4900) | 8 frames (`smrt` dir + `hard` local × `LegacyLayout`/`Compact` × `44/44/96/512`) | `benchmarkGPUWork=false`, `splitCelestialLocal=true` ([`VirtualShadowMapsProjection.cpp`](../Source/Runtime/Render/Shadow/VirtualShadowMapsProjection.cpp#L280-L375)): directional `vsmProjectMain` + local-only Hard `vsmProjectOnePassMain` (`VSM_ONE_PASS_DIR_FILTER_MODE=-3`), 100% byte-exact shadow, debug, depth, Deferred linear HDR, and stats32. |

### Simultaneous Per-Mode Fine-Ancestor Witness Examples (`MixedWitness`, One-Pass Frame)

| Configuration | Budget | Directional Mode 2 | Spot Mode 3 | Point Mode 3 |
| --- | ---: | ---: | ---: | ---: |
| `hard` (`Floor`) | `44` | `51` | `8,577` | `15,538` |
| `pcf` (`Floor`) | `44` | `519` | `85,746` | `155,375` |
| `smrt-Compact-Floor-MidBudget` | `96` | `669` | `78,729` | `143,015` |
| `smrt-Compact-Floor-FullBudget` | `512` | `210,201` | `16,392` | `17,613` |
| `smrt-Compact-Room-ConstrainedCold` (`face 22`) | constrained | — | — | `95,394` |

**Transparent cross-face Room SMRT boundary note**: On the 4 `Room` `smrt` frames (`Standard` one-pass vs `StatisticsFallback` per-face), images, debug, depth, Deferred linear HDR, light-grid headers/entries, Build diagnostics, and `stats32[0..29]` match `100%` byte-for-byte. Two tightly coupled 1-ULP PTXAS FMA contraction boundary deltas occur exclusively on point-light SMRT rays (disassembled SPIR-V of the 2,314-line local SMRT loop and receiver preamble is instruction-for-instruction identical across per-face and one-pass kernels with `NoContraction=0`) and are explicitly verified and logged under `crossFaceSmrtStepDeltas` ([`VirtualShadowMapQualityTests.cpp`](../tests/rhi/VirtualShadowMapQualityTests.cpp#L4703-L4887)):

- `Room-ConstrainedCold` (`face 22`): `stats32[30]` `-1` out of `85,862` (`85,861` vs `85,862`), coupled 1:1 with `projectionAtlasLoads`, `projectionMappingLoads`, and `projectionMappedAncestors` (1 ray hits the early-break shadow threshold one step earlier).
- `Room-FullBudget` (`face 20`): `projectionMappingLoads` `+2` out of `19,803` (`19,805` vs `19,803`) from `state.lastPage` boundary miss, with `0` diff on `stats32`, images, `projectionAtlasLoads`, and `projectionMappedAncestors`.

## 3. Current Two-Binary No-Override Measurements (RTX 5060, `2026-12-14`)

Executed via [`Tools/Perf/VirtualShadowMapPropagatedMapping.py`](../Tools/Perf/VirtualShadowMapPropagatedMapping.py) (`virtual-shadow-map-propagated-mapping-v1`, `44/44` processes + both `Report` runs exited `0`, GPU idle baseline `20%` SM / `4,333 MiB`, zero retired graph properties verified by `reject_retired_properties`, streaming frozen at frame `16` with `cameraCut=true` and `forceShadowRedraw` VSM pool flush well before `warmupFrames=32`):

- **Arm A (Reference-only companion binary, NEVER merged, `propagatedMapping=false`)**: exe SHA-256 `0cdd7b79f41ecccb668afb3eed6e96179c9df774bd2b0b0ebde0f66b1a24f0a0`; SPIR-V prefixes `vsmProjectMain` `b448f574...` (dir) / `a7ee8a5f...` (local), `vsmProjectOnePassMain` `7f82586c...`.
- **Arm B (Production binary, unmodified `origin/modernization` shaders, `propagatedMapping=true`)**: exe SHA-256 `e73cd0235ad33b5d9e3936e42121aef3f5a39f1d0f07b9fbc90b4332f600c8b0`; SPIR-V prefixes `vsmProjectMain` `bc8b6384...` (dir) / `a2292480...` (local), `vsmProjectOnePassMain` `d8de91a8...`, `vsmPropagateMappingMain` `6290a7f6...`.

### 3.1 No-Override 12-Frame Diagnostic Equivalence (VVL + Sync ON, `0` VUIDs)

Capture frames `[16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 63]` on both workloads (`2048`-page physical pool; zero overflow):

| Workload | Admitted Faces | Exact Match (`PNG`/`HDR`/`Depth`/`Shadow`/`stats32`/`60` BuildDiag/non-mapping Work) | Arm A `projectionPageTableLoads` | Arm B `projectionMappingLoads` (`PageTable` / `SlowPaths` / `MappedAncestors`) | Arm B Diag `propagateMappingsMs` |
| --- | --- | --- | ---: | --- | ---: |
| **Sponza** | `1` (`per-face`) | **100% exact** (`nonfiniteComponents=0`, `0` VUIDs) | `27,575,218` | `46,981,964`\* (`0` / `0` / `0`) | `11.44 µs` |
| **Mixed** | `9` (`one-pass`) | **100% exact** (`nonfiniteComponents=0`, `0` VUIDs) | `111,795,683` | `67,608,394` (`dir 53,947,148`, `spot 6,398,689`, `point 7,262,557`; `0` / `0` / `0`) | `44.00 µs` |

\* See [Section 4](#4-root-cause-analysis--follow-up-optimization-path) regarding the diagnostic-only counter placement at `DirectionalRayLookup.slang:302` (`kVSMWorkProjectionMappingLoads` sits outside `if (page != cache.lastPage)`, counting every directional ray step rather than cache misses).

### 3.2 Sponza (`1` Directional Face, `per-face`) — 3-Block ABBA Timing (`12` Procs) & 2-Block Build Attribution (`8` Procs)

Ordinary timing (`VVL`, substages, work counters, and image readback OFF; medians across 3 independent ABBA blocks = 12 processes):

| Pass / Graph Interval | Arm A Ref (µs) | Arm B Prod (µs) | Delta (µs) | Gain (B vs A) | 95% Student-t CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| `markMs` | `58.32` | `58.29` | `-0.03` | `-0.09%` | `[-1.76%, +1.55%]` |
| `allocatorMs` | `15.42` | `15.34` | `-0.08` | `+0.42%` | `[+0.19%, +0.64%]` |
| `buildMs` | `14.11` | `24.26` | **`+10.14`** | **`-71.80%`** | `[-72.89%, -70.72%]` |
| `rasterMs` | `7.22` | `5.42` | `-1.80` | `+16.97%` | `[-4.85%, +34.25%]` |
| **`projectionMs`** | **`109.12`** | **`119.42`** | **`+10.30`** | **`-9.43%`** | **`[-9.51%, -9.35%]`** |
| `otherShadowsMs` | `84.41` | `84.58` | `+0.17` | `-0.16%` | `[-1.22%, +0.90%]` |
| **`shadowsMs`** | **`297.06`** | **`316.58`** | **`+19.51`** | **`-6.60%`** | **`[-7.06%, -6.15%]`** |
| **`graphMs`** | **`1,248.74`** | **`1,271.59`** | **`+22.85`** | **`-1.76%`** | **`[-2.43%, -1.08%]`** |

Build substage attribution (`benchmarkBuildSubstages=true`, 2 independent ABBA blocks = 8 processes; `propagateMappingsMs` is nested inside `finalizeMs` and not added twice):

| Build Substage | Arm A Ref (µs) | Arm B Prod (µs) | Delta (µs) |
| --- | ---: | ---: | ---: |
| `directMs` | `9.98` | `9.99` | `+0.02` |
| `finalizeSyncMs` | `0.29` | `0.29` | `0.00` |
| `finalizeMs` *(includes `propagateMappingsMs`)* | `4.42` | `13.69` | `+9.27` |
| `finalizePublishMs` | `0.26` | `0.29` | `+0.03` |
| **`propagateMappingsMs`** *(nested child of `finalizeMs`)* | **`0.00`** | **`9.71`** | **`+9.71`** |
| `buildMs` *(inclusive parent)* | `15.96` | `25.23` | `+9.27` |

### 3.3 Mixed (`9` Faces, `one-pass`) — 3-Block ABBA Timing (`12` Procs) & 2-Block Build Attribution (`8` Procs)

Ordinary timing (`3` independent ABBA blocks = `12` processes):

| Pass / Graph Interval | Arm A Ref (µs) | Arm B Prod (µs) | Delta (µs) | Gain (B vs A) | 95% Student-t CI |
| --- | ---: | ---: | ---: | ---: | ---: |
| `markMs` | `1,061.78` | `1,062.56` | `+0.78` | `-0.07%` | `[-0.25%, +0.11%]` |
| `allocatorMs` | `369.06` | `368.67` | `-0.38` | `+0.01%` | `[-0.19%, +0.21%]` |
| `buildMs` | `140.17` | `181.95` | **`+41.78`** | **`-29.93%`** | `[-31.08%, -28.79%]` |
| `rasterMs` | `19.23` | `19.65` | `+0.42` | `-1.09%` | `[-6.16%, +3.74%]` |
| **`projectionMs`** | **`642.46`** | **`631.82`** | **`-10.64`** | **`+1.67%`** | **`[+1.44%, +1.89%]`** |
| `otherShadowsMs` | `196.46` | `196.58` | `+0.11` | `-0.05%` | `[-1.06%, +0.94%]` |
| **`shadowsMs`** | **`2,504.52`** | **`2,536.02`** | **`+31.50`** | **`-1.23%`** | **`[-1.51%, -0.95%]`** |
| **`graphMs`** | **`3,189.83`** | **`3,219.61`** | **`+29.78`** | **`-0.87%`** | **`[-1.38%, -0.36%]`** |

Build substage attribution (`benchmarkBuildSubstages=true`, 2 independent ABBA blocks = 8 processes):

| Build Substage | Arm A Ref (µs) | Arm B Prod (µs) | Delta (µs) |
| --- | ---: | ---: | ---: |
| `directMs` | `97.32` | `97.31` | `-0.01` |
| `finalizeSyncMs` | `0.26` | `0.26` | `0.00` |
| `finalizeMs` *(includes `propagateMappingsMs`)* | `41.98` | `82.47` | `+40.49` |
| `finalizePublishMs` | `0.26` | `0.32` | `+0.06` |
| **`propagateMappingsMs`** *(nested child of `finalizeMs`)* | **`0.00`** | **`40.44`** | **`+40.44`** |
| `buildMs` *(inclusive parent)* | `140.40` | `180.94` | `+40.54` |

### Historical Context vs. Post-`8f380fe0` Pipeline

The earlier single-block archive (`bc24b91d`, November 2026) measured Sponza Projection dropping from `~1,000 µs` to `~862 µs` (`-13.82%`). Subsequent VSM pipeline optimizations (`6ca12fff` and `8f380fe0`: 10×10 LDS receiver depth cache, wave-uniform directional SMRT footprint, compact ray VGPR state, overlapped split stages) reduced Sponza Projection roughly `9×` down to `~109–119 µs`. The current 2026-12-14 measurements supersede the single-block historical figure and reflect the actual post-`8f380fe0` cost balance.

## 4. Root-Cause Analysis & Follow-Up Optimization Path

Shader inspection explains every measured delta in [Section 3](#3-current-two-binary-no-override-measurements-rtx-5060-2026-12-14):

1. **Why `Mixed` speeds up `projectionMs` (`+1.67%`, `-10.64 µs`) even with `projectionMappedAncestors = 0`**:
   On full-budget (`2048`-page) frames, no resident fine page is evicted, so fine-ancestor hits (`projectionMappedAncestors`) are zero. However, rays hitting unmapped fine pages with no resident fine ancestor resolve to `targetLevel == clipmapCount` (`mode 2` / `mode 3` coarse jump) and exit the fine level loop after **one** derived-table read ([`PageLookup.slang`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageLookup.slang#L219-L223), [`DirectionalRayLookup.slang`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/DirectionalRayLookup.slang#L192-L194)), whereas Arm A walks every remaining fine level before falling back to coarse. This cuts Mixed projection table loads from `111,795,683` to `67,608,394` (`-39.5%`).
2. **Why Build regresses by `+9.71 µs` (Sponza) and `+40.44 µs` (Mixed)**:
   `finalizeMs` attribution proves that `~100%` of the Build increase comes from `vsmPropagateMappingMain` (`+9.71 µs` vs `buildMs +9.27–10.14 µs` on Sponza; `+40.44 µs` vs `buildMs +40.54–41.78 µs` on Mixed), which currently runs unconditionally every frame — even on warm static frames where zero pages changed admission, eviction, or validity.
3. **Why `Sponza` `projectionMs` regresses by `+10.30 µs` (`-9.43%`)**:
   On full-budget directional Sponza, virtually every ray hits its own resident page (`mode 1`). In [`DirectionalRayLookup.slang`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/DirectionalRayLookup.slang#L9-L15) and [`vsmDirectionalRayLookup`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/DirectionalRayLookup.slang#L301-L313), Arm B carries `receiverMappingOffset` in `VSMDirectionalRayBase`, reads the `+1.5 MiB` mapping tail instead of the already-hot page-table prefix, and passes `uint4 mapping` across the `[noinline] vsmDirectionalRayLookupSlow` ABI boundary — adding live register/ABI and L2 footprint pressure inside a tight `~109 µs` kernel.
4. **Diagnostic-only counter placement skew**:
   At [`DirectionalRayLookup.slang:302`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/DirectionalRayLookup.slang#L302-L304), `vsmWorkAdd(push, kVSMWorkProjectionMappingLoads, 1u)` executes *before* `if (page != cache.lastPage)`, counting every directional ray step (including `cache.lastPage` hits) rather than only memory loads on cache misses. This explains why Sponza diagnostic mode reports `46.98M` mapping loads vs `27.58M` raw cache-miss page-table loads; `VSM_WORK_COUNTERS` is `0` in ordinary timing, so this skew has zero effect on ABBA timings.

### Concrete Follow-Up Optimization Path

Before evaluating any directional rollback, three narrow, directly measurable follow-ups target the measured overheads:

1. **Skip `vsmBuildPropagatedMapping` on clean warm frames**: Track a per-face dirty flag in `vsmFinalizeMain` whenever any page changes admission, eviction, physical address, or validity; skip `vsmBuildPropagatedMapping` when clean (preserving the 1-thread `VSM_STATIC_PAGE_HZB` indirect-arg write at [`PageFinalize.slang:317-328`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageFinalize.slang#L317-L328) when static HZB is active). Potential warm-frame Build recovery: up to `~9.7 µs` on Sponza and `~40.4 µs` on Mixed (sufficient by itself to move Mixed `graphMs` net positive).
2. **Trim directional fast-path ABI pressure**: Drop `receiverMappingOffset` from `VSMDirectionalRayBase` and compute `tableSize + page` only inside the cold `page != cache.lastPage` branch; re-read `mapping` inside `[noinline] vsmDirectionalRayLookupSlow` instead of keeping `uint4 mapping` live across the hot ray loop.
3. **Fix diagnostic counter symmetry**: Move `vsmWorkAdd(push, kVSMWorkProjectionMappingLoads, 1u)` at [`DirectionalRayLookup.slang:302`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/DirectionalRayLookup.slang#L302) inside `if (page != cache.lastPage)` so directional mapping-load counters reflect actual memory reads.
4. **Rollback re-evaluation trigger**: Re-evaluate directional propagated mapping only if items (1)–(2) fail to recover warm full-budget Sponza `graphMs` within `>= -2%`, and evaluate any candidate across **both** full-budget warm scenes and constrained-budget eviction scenes where mode-2/mode-3 ancestor fallback prevents multi-level search storms.

## 5. Verification Audits & Reproduction Commands

- **Shader module ownership audit**: `python -B Tools/CheckShaderModules.py --root .` passes (`576 files, 399 modules, 151 implementation units`).
- **Python unit tests**:
  - `python -B -m unittest discover -s tests/perf -p TestVirtualShadowMapPropagatedMapping.py` (`9/9` PASS, including `-O`)
  - `python -B -m unittest discover -s tests/perf -p TestVirtualShadowMapBitset.py` (`66/66` PASS)
  - `python -B -m unittest discover -s tests/perf -p TestVirtualShadowMapBuildAttribution.py` (`15/15` PASS)
- **GPU witness tests (`RelWithDebInfo`, VVL + sync ON)**:
  ```powershell
  MetallicRHITestsVSM.exe --rhi-bindless --rhi-validation --gtest_filter="*virtual_shadow_map_propagated_mapping*"
  ```
- **Two-binary no-override verification** (requires a temporary companion reference binary built with `VSM_PROPAGATED_MAPPING=0` and `vsmPropagateMappingMain` bypassed — never committed to production — keeping all generated captures outside Git):
  ```powershell
  python -B Tools/Perf/VirtualShadowMapPropagatedMapping.py prepare-cases --output <out>\Cases --scenes Sponza Mixed --blocks 3 --attribution-blocks 2
  python -B Tools/Perf/VirtualShadowMapPropagatedMapping.py run --phase diagnostic  --scene Sponza --cases-dir <out>\Cases --reference-exe <ref>\MetallicRHITestsVSM.exe --production-exe <prod>\MetallicRHITestsVSM.exe --output <out>\Diag-Sponza
  python -B Tools/Perf/VirtualShadowMapPropagatedMapping.py run --phase timing      --scene Sponza --cases-dir <out>\Cases --reference-exe <ref>\MetallicRHITestsVSM.exe --production-exe <prod>\MetallicRHITestsVSM.exe --blocks 3 --output <out>\Timing-Sponza
  python -B Tools/Perf/VirtualShadowMapPropagatedMapping.py run --phase attribution --scene Sponza --cases-dir <out>\Cases --reference-exe <ref>\MetallicRHITestsVSM.exe --production-exe <prod>\MetallicRHITestsVSM.exe --blocks 2 --output <out>\Attr-Sponza
  python -B Tools/Perf/VirtualShadowMapPropagatedMapping.py report <out>\Timing-Sponza <out>\Report-Sponza --diagnostic <out>\Diag-Sponza --attribution <out>\Attr-Sponza
  ```
  Repeat `run` and `report` with `--scene Mixed` for the 9-face one-pass workload.
