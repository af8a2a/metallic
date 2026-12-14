# VSM SMRT Adaptive Ray Count (ARC)

> **Status & Decision (2026-12-14, NVIDIA GeForce RTX 5060 `GB206` / driver `621.01`, `RelWithDebInfo`)**: **Keep ARC as the capability-gated production default (`computeSubgroupBallotArithmetic`); do not add a runtime opt-out switch.**
>
> - At the [`VirtualShadowMaps.h:129-130`](../Source/Runtime/Render/Shadow/VirtualShadowMaps.h#L129-L130) product default (`smrtRayCount = 8`, `smrtSamplesPerRay = 8`), ARC passes the `>= +1%` Projection gain gate by `29–36×`: **`+36.84%`** Projection (`+24.62%` Shadows, **`+9.81%`** RenderGraph) on `Sponza8x8` and **`+29.38%`** Projection (`+7.90%` Shadows, **`+6.75%`** RenderGraph) on 9-face one-pass `Mixed8x8`.
> - Image differences vs ARC-off remain localized to penumbra boundaries (`0.0234%` shadow pixels on raw frame 16; linear HDR max `0.3260` vs `0.2898` on the previously accepted `2×16` configuration, settling to `0.0768` HDR / `maxU8 = 13` PNG under 32-frame temporal accumulation); `VBuffer.depth` and `VBuffer.visibility` are `100%` bit-exact (`0` diff pixels).
> - **Honest 2-ray caveat**: On the authored low-ray Sponza sample (`2×16`, see [`VSMSponzaSample.md`](VSMSponzaSample.md)), `projectionAdaptiveUmbraReceivers` is identically `0` and only `4.58%` of receiver evaluations exit after ray 0 (`3.14%` saved rays), so subgroup ballot overhead (`~14.6 µs`) results in a `-1.97%` Projection delta (`-0.98%` Graph, CI `[-3.09%, +1.08%]`).
> - **Evidence scope**: All timings below are strictly **pass-interval (`projectionMs`, `shadowsMs`) and RenderGraph (`graphMs`) GPU spans** on fixed `Sponza` and `Mixed` workloads — never extrapolated to presented whole-frame FPS.

## 1. Mechanism & Scope Boundaries

[`VirtualShadowMapsRecord.cpp:99`](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L99) enables `VSM_ADAPTIVE_RAY_COUNT=1` whenever `device.capabilities().computeSubgroupBallotArithmetic` is supported (covering both per-face `vsmProjectMain` at [`VirtualShadowMapsRecord.cpp:1246`](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L1246) and one-pass/split kernels at [`VirtualShadowMapsProjection.cpp:303, 331`](../Source/Runtime/Render/Shadow/VirtualShadowMapsProjection.cpp#L303-L331)). Devices without subgroup ballot/arithmetic retain fixed-ray SMRT.

Inside both the directional SMRT loop ([`ShadowFiltering.slang:380-400`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowFiltering.slang#L380-L400)) and the local/generic SMRT loop ([`ShadowFiltering.slang:543-563`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowFiltering.slang#L543-L563)), participating lanes vote via `WaveActiveAnyTrue(keepTracing)` whenever at least one ray remains (`ray + 1u < push.rayCount`):

- **Lit exit (`ray == 0`)**: every participating lane missed the first ray (`!blocked`) -> exit after `1` ray, saving `rayCount - 1` rays.
- **Umbra exit (`ray >= 1`)**: every participating lane accumulated `visibility == 0.0` across at least two blocked rays -> exit after `ray + 1` rays, saving `rayCount - (ray + 1)` rays.
- **Boundary with Hard and PCF**: ARC runs **only** inside SMRT (`filter == "smrt"`). Hard and PCF projection never execute `WaveActiveAnyTrue` ray voting and have `0` ARC-induced image differences.
- **Non-interference**: ARC never changes Mark, Allocator, Build, Raster, physical page admission, `VBuffer.depth`, `VBuffer.visibility`, or `stats32[0..29]`.

## 2. Counter Units, Algebraic Conservation, and Why ARC & Mapping Counters Cannot Be Added

[Workload v2](VirtualShadowMapsGPUProfile.md) added the three `projectionAdaptive*` counters and Workload v3 appended the four `projectionPageTable*`/`projectionMapping*` counters in order. Because they measure **different operational units** and couple multiplicatively, they must **never be summed together** and must be captured jointly whenever evaluating Projection optimizations:

| Counter | Schema | Unit | Exact Increment Site & Meaning |
| --- | --- | --- | --- |
| `projectionReceivers` | v1 | **receiver / light evaluations** | `1` per valid receiver pixel × admitted light face entering Projection. |
| `projectionAdaptiveLitReceivers` | v2 | **receiver / light evaluations** *(NOT waves)* | `1` per participating lane exiting after ray 0 all-miss ([`ShadowFiltering.slang:388, 551`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowFiltering.slang#L388-L390)). |
| `projectionAdaptiveUmbraReceivers` | v2 | **receiver / light evaluations** *(NOT waves)* | `1` per participating lane exiting after `>= 2` blocked rays with zero miss ([`ShadowFiltering.slang:389, 552`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowFiltering.slang#L388-L390)). Identically `0` when `smrtRayCount == 2`. |
| `projectionRays` | v1 | **traced rays** | `1` per executed SMRT ray iteration ([`ShadowFiltering.slang:245, 473`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowFiltering.slang#L245)). Up to `rayCount` per receiver evaluation. |
| `projectionAdaptiveSavedRays` | v2 | **saved rays** | `push.rayCount - tracedRays` per early-exiting receiver evaluation ([`ShadowFiltering.slang:390, 553`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowFiltering.slang#L390)). |
| `projectionPageTableLoads` | v3 | **per-step / per-tap page-table lookups** | `1` per raw page-table read during fine search or coarse fallback ([`DirectionalRayLookup.slang:187, 241, 251`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/DirectionalRayLookup.slang#L187-L251), [`PageLookup.slang:235, 264`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageLookup.slang#L235-L264)). |
| `projectionMappingLoads` | v3 | **per-step / per-tap derived-table lookups** | `1` per derived mapping lookup. On local/fallback paths ([`PageLookup.slang:98`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageLookup.slang#L98), [`DirectionalRayLookup.slang:107`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/DirectionalRayLookup.slang#L107)) this counts actual table reads; on the directional SMRT fast path ([`ShadowFiltering.slang:296`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowFiltering.slang#L296), [`DirectionalRayLookup.slang:302`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/DirectionalRayLookup.slang#L302)), it increments once per in-bounds directional step *before* the `rayCache.lastPage` check. |
| `projectionMappedAncestors` | v3 | **per-step / per-tap fine ancestor hits** | `1` per direct mode-2/mode-3 resolution to a coarser *fine* level, excluding mode-1 self hits and coarse fallback ([`PageLookup.slang:77, 124`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageLookup.slang#L77-L124)). |
| `projectionMappingSlowPaths` | v3 | **per-step / per-tap slow-path fallbacks** | `1` per mode-0 or rejected mode-3 mapping that resumes ordinary level search ([`PageLookup.slang:102, 119`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/PageLookup.slang#L102-L121)). |
| `projectionAtlasLoads` | v1 | **per-step / per-tap atlas depth reads** | `1` per shadow-atlas depth sample loaded (`9` per PCF tap batch). |

### Exact Conservation Law & Non-Additivity Rules

1. **Exact ray conservation** (verified per frame on all 3 workloads):
   ```text
   projectionRays(ARC-on) + projectionAdaptiveSavedRays(ARC-on) == projectionRays(ARC-off)
   ```
   When `smrtRayCount == 2`, `projectionAdaptiveUmbraReceivers == 0` and `projectionAdaptiveSavedRays == projectionAdaptiveLitReceivers` identically.
2. **Why `projectionAdaptive*` and `projectionPageTable*`/`projectionMapping*` cannot be added**:
   - **Dimensional mismatch**: `projectionAdaptiveLitReceivers` / `projectionAdaptiveUmbraReceivers` are in *receiver evaluations* (`<= 1` per pixel-light), `projectionAdaptiveSavedRays` is in *rays* (`<= rayCount` per pixel-light), and `projectionPageTable*`/`projectionMapping*` are in *per-step lookups* (up to `rayCount × (samplesPerRay + 1)` × fallback levels per pixel-light).
   - **Multiplicative coupling**: ARC early-exits cut traced rays (`-70.44%` on `Sponza8x8`, `-66.19%` on `Mixed8x8`), which multiplicatively reduces every per-step lookup counter (`projectionMappingLoads`, `projectionAtlasLoads`, `stats32[30]`) even when the mapping algorithm is untouched. Conversely, a lookup-table change affects lookups per step without changing early-exit rates. Always record **both** counter families together (and isolate against an ARC-off reference when attributing a projection change).
   - **Projection counts exclude Build construction**: reads and writes inside `vsmPropagateMappingMain` belong to Build, never to `projectionMappingLoads`. In older captures predating v2/v3, leave absent counters unavailable rather than zero.

## 3. Two-Binary RTX 5060 Measurements (`2026-12-14`, `42/42` Processes)

Executed via [`Tools/Perf/VirtualShadowMapAdaptiveRayCount.py`](../Tools/Perf/VirtualShadowMapAdaptiveRayCount.py) (`virtual-shadow-map-adaptive-ray-count-v1`, `E:\metallic\build-ci` `RelWithDebInfo`, NVIDIA GeForce RTX 5060 `GB206`, driver `621.01`, pre-run GPU `19%` SM / `4,306 MiB`, zero retired graph properties, frame-16 streaming freeze + `cameraCut=true` + `forceShadowRedraw` VSM pool flush before `warmupFrames=32`):

- **Arm A (Reference-only companion binary, NEVER merged, `adaptiveRayCount=false`, `propagatedMapping=true`)**: `MetallicRHITestsVSM.exe` SHA-256 `a4d5ec966157a15026b1dc9f3d481f9334a8c7b3a47e2eb6cbc8a88003c961fa`.
- **Arm B (Production binary, unmodified `origin/modernization`, `adaptiveRayCount=true`, `propagatedMapping=true`)**: `MetallicRHITestsVSM.exe` SHA-256 `6cceaa2a91ab397194a15333b6a222872b5e34bec822d145173942e92ff26084`.
- **SPIR-V isolation audit (all 3 workloads)**: `vsmMarkMain`, `vsmBuildMain`, `vsmRasterMeshMain`, `vsmDepthFragmentMain`, and `vsmPropagateMappingMain` (`9e6eadb85fbc77f1...` on Sponza, `6290a7f65c964a13...` on Mixed) compiled **100% byte-identical SPIR-V** across Arm A and Arm B (`propagatedMappingActiveInBothArms=true`). **Only** projection SPIR-V differed (`vsmProjectMain` `1658c6309ab166a4...` -> `bc8b63847ecf6d9d...` directional; `Mixed8x8` also `vsmProjectOnePassMain` `812cd4d805d3b80e...` -> `d8de91a8077c5ff0...`).

### 3.1 Ordinary 3-Block ABBA Timing (`12` Independent Processes per Workload)

VVL, work counters, and image readback OFF; `96` frames/process, first `32` warmup frames excluded; gains via `ExperimentRunner.block_gain` (positive `%` = Arm B faster):

| Workload | Metric | Arm A ARC-off (ms) | Arm B ARC-on (ms) | Delta (ms) | Gain (B vs A) | 95% Student-t CI | Block Gains |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`Sponza8x8`** (`1920×1080`, `8×8` default, `1` face `per-face`) | **`projectionMs`** | **`1.429728`** | **`0.903368`** | **`-0.526360`** | **`+36.84%`** | **`[+36.69%, +37.00%]`** | `36.79, 36.83, 36.91%` |
| **`Sponza8x8`** | **`shadowsMs`** | **`2.143936`** | **`1.615832`** | **`-0.528104`** | **`+24.62%`** | **`[+24.52%, +24.73%]`** | `24.58, 24.63, 24.66%` |
| **`Sponza8x8`** | **`graphMs`** | **`5.417016`** | **`4.884328`** | **`-0.532688`** | **`+9.81%`** | **`[+8.66%, +10.95%]`** | `9.94, 10.19, 9.30%` |
| **`Mixed8x8`** (`768×512`, `8×8` default, `9` faces `one-pass`) | **`projectionMs`** | **`1.106080`** | **`0.781216`** | **`-0.324864`** | **`+29.38%`** | **`[+29.25%, +29.51%]`** | `29.32, 29.39, 29.43%` |
| **`Mixed8x8`** | **`shadowsMs`** | **`4.092008`** | **`3.763032`** | **`-0.328976`** | **`+7.90%`** | **`[+7.34%, +8.45%]`** | `8.03, 8.02, 7.64%` |
| **`Mixed8x8`** | **`graphMs`** | **`4.802216`** | **`4.482656`** | **`-0.319560`** | **`+6.75%`** | **`[+5.83%, +7.66%]`** | `7.10, 6.37, 6.79%` |
| **`Sponza2x16`** (`1920×1080`, `2×16` sample, `1` face `per-face`) | `projectionMs` | `0.789672` | `0.804312` | `+0.014640` | `-1.97%` | `[-2.23%, -1.71%]` | `-2.05, -1.86, -2.01%` |
| **`Sponza2x16`** | `shadowsMs` | `1.504408` | `1.518184` | `+0.013776` | `-1.07%` | `[-1.49%, -0.65%]` | — |
| **`Sponza2x16`** | `graphMs` | `4.762640` | `4.778832` | `+0.016192` | `-0.98%` | `[-3.09%, +1.08%]` | — |

Non-projection spans stayed neutral across arms on all three workloads (e.g., `Sponza8x8`: `markMs` `0.435176 -> 0.435232 ms` [`+0.06%`], `allocatorMs` `0.013360 -> 0.013296 ms`, `buildMs` `0.026328 -> 0.026312 ms`, `rasterMs` `0.025176 -> 0.026160 ms`, `otherShadowsMs` `0.201056 -> 0.200408 ms`; `Mixed8x8`: `markMs +0.05%`, `allocatorMs -0.10%`, `buildMs -0.04%`, `otherShadowsMs 0.00%`).

### 3.2 Joint ARC + Propagated Mapping Diagnostic Baseline (`VVL + Sync ON`, `0` VUIDs)

Captured simultaneously with **both ARC=on and Propagated Mapping=on** (Arm B) against **ARC-off + Propagated Mapping=on** (Arm A) across 48 canonical frames (`16..63`). On all three workloads: `stats32[0..29]`, 60 `gpuBuildDiagnostics`, non-ray `gpuWork` counters, `projectionReceivers`, and exact ray conservation (`B.rays + B.saved == A.rays`) matched `100%` (`projectionPageTableLoads = projectionMappedAncestors = projectionMappingSlowPaths = 0` on the full `2048`-page warm pool):

#### 48-Frame Canonical Totals (`frames 16..63`)

| Workload | `projectionReceivers` | `projectionRays` (A -> B) | `SavedRays` (B) | `LitExits` (Rate) | `UmbraExits` (Rate) | `projectionMappingLoads` (A -> B) | `projectionAtlasLoads` (A -> B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`Sponza8x8`** | `99,383,856` | `580,328,832 -> 171,572,444` (**`-70.44%`**) | `408,756,388` | `4,561,546` (`4.59%`) | `62,804,261` (`63.19%`) | `1,449,601,969 -> 619,665,618` (**`-57.25%`**) | `1,377,060,865 -> 547,124,514` (**`-60.27%`**) |
| **`Sponza2x16`** | `99,383,856` | `145,082,208 -> 140,533,368` (`-3.14%`) | `4,548,840` | `4,548,840` (`4.58%`) | `0` (`0.00%`) | `615,971,112 -> 538,665,360` (`-12.55%`) | `543,430,008 -> 466,124,256` (`-14.23%`) |
| **`Mixed8x8`** | `11,285,472` | `82,674,816 -> 27,952,721` (**`-66.19%`**) | `54,722,095` | `5,393,071` (`47.79%`) | `2,828,433` (`25.06%`) | `211,017,440 -> 72,530,142` (**`-65.63%`**) | `451,236,916 -> 157,960,276` (**`-64.99%`**) |

#### Same-Frame Joint Snapshots (Arm B: `ARC=on` + `PropagatedMapping=on`)

| Workload / Frame | `projectionRays` | `SavedRays` | `LitExits` | `UmbraExits` | `projectionMappingLoads` | `projectionAtlasLoads` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Sponza8x8` — **frame 16** (Arm A -> B) | `12,090,184 -> 3,580,008` | `8,510,176` | `94,168` | `1,308,500` | `30,199,978 -> 12,960,702` | `28,688,705 -> 11,449,429` |
| `Sponza8x8` — **frame 63** (Arm A -> B) | `12,090,184 -> 3,569,496` | `8,520,688` | `95,518` | `1,308,677` | `30,198,231 -> 12,873,406` | `28,686,958 -> 11,362,133` |
| `Sponza8x8` — **post-warmup median** (A -> B) | `12,090,184.0 -> 3,574,411.5` | `8,515,772.5` | `95,151.5` | `1,308,409.5` | `30,200,547.5 -> 12,903,964.5` | `28,689,274.5 -> 11,392,691.5` |
| `Sponza2x16` — **frame 16** (Arm B) | `2,928,602` | `93,944` | `93,944` | `0` | `11,236,533` | — |
| `Sponza2x16` — **frame 63** (Arm B) | `2,927,351` | `95,195` | `95,195` | `0` | `11,214,007` | — |
| `Mixed8x8` — **frame 16** (Arm B) | `581,591` | `1,140,801` | `112,245` | `59,181` | `1,511,952` | — |
| `Mixed8x8` — **frame 63** (Arm B) | `578,622` | `1,143,770` | `112,952` | `58,851` | `1,501,156` | — |

#### `Mixed8x8` Per-Light-Type Breakdown (48-Frame Canonical Totals, Arm A -> Arm B)

| Light Type | `projectionReceivers` | `projectionRays` (A -> B) | `SavedRays` | `LitExits` | `UmbraExits` | `projectionMappingLoads` (A -> B) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Directional** (`Sun + Moon`) | `5,849,568` | `39,187,584 -> 10,855,575` | `28,332,009` | `3,664,077` | `447,245` | `185,743,974 -> 54,150,270` |
| **Spot** (`Cool Spot`) | `2,511,120` | `20,088,960 -> 7,210,919` | `12,878,041` | `587,743` | `1,460,640` | `11,810,264 -> 8,150,050` |
| **Point** (`Warm Point`, 6 faces) | `2,924,784` | `23,398,272 -> 9,886,227` | `13,512,045` | `1,141,251` | `920,548` | `13,463,202 -> 10,229,822` |

### 3.3 Image Difference Inventory vs. ARC-Off (12 Captured Frames `[16, 20, ..., 63]`)

Across all 3 workloads and all 12 captured frames, **`VBuffer.depth` (`D32Sfloat`) and `VBuffer.visibility` (`R32Uint`) are 100% bit-exact (`0` differing pixels)**. Frame `16` is the raw single-frame SMRT output immediately after `cameraCut=true` (zero temporal history); frame `63` is the temporally settled output (`smrtTemporalMaxFrames = 32`):

| Workload | Frame Slice | `Shadows.shadows` (`R8Unorm`) Diff / Max / BBox / Top Pixel | `Deferred.color` (Linear HDR) Diff / Max / Max Luma / Top Pixel | `FinalBlit.color` (PNG) Diff / Max U8 / Top Pixel |
| --- | --- | --- | --- | --- |
| **`Sponza8x8`** | **Frame 16** *(worst / raw)* | `972 / 4,147,200` (`0.0234%`), max `223 / 255` (`0.8745`), bbox `[489, 0, 1408, 816]`, top `(l0, 1182, 205) 32->255`, `(l0, 1185, 327)`, `(l0, 1240, 566)` | `877` (`0.0423%`), max `0.3260`, max luma `0.2841`, top `(1199, 740)`, `(1177, 707)`, `(1198, 740)` | `851` (`0.0410%`), max `68 / 255`, top `(1125, 71)`, `(1047, 796)` |
| **`Sponza8x8`** | **Frame 63** *(settled)* | `6,253` (`0.1508%`), max `82 / 255`, bbox `[415, 0, 1845, 817]` | `5,629`, max `0.0768`, max luma `0.0696` | `3,387`, max `13 / 255` |
| **`Sponza2x16`** *(accepted 2-ray baseline)* | **Frame 16** *(worst / raw)* | `229` (`0.0055%`), max `128 / 255` (`0.5020`), bbox `[912, 5, 1388, 811]`, top `(l0, 1078, 563) 127->255` | `209` (`0.0101%`), max `0.2898`, max luma `0.2576`, top `(1256, 811)` | `206`, max `29 / 255`, top `(1039, 675)` |
| **`Sponza2x16`** | **Frame 63** *(settled)* | `3,077` (`0.0742%`), max `61 / 255`, bbox `[879, 0, 1399, 811]` | `2,847`, max `0.0586`, max luma `0.0517` | `1,927`, max `8 / 255` |
| **`Mixed8x8`** | **Frame 16** *(worst / raw)* | `618` (`0.0196%`), max `223 / 255`, bbox `[251, 123, 518, 412]`, top `(l1, 342, 395) 32->255` | `400` (`0.1017%`), max `2.8484`, max luma `2.1307`, top `(328, 186)` | `344`, max `68 / 255`, top `(327, 192)` |
| **`Mixed8x8`** | **Frame 63** *(settled)* | `3,394` (`0.1079%`), max `86 / 255`, bbox `[251, 123, 518, 412]` | `1,947`, max `0.8026`, max luma `0.6003` | `1,146`, max `30 / 255` |

*Why the raw shadow quantization step is `223 / 255` (`7/8`) at 8 rays vs `128 / 255` (`1/2`) at 2 rays*: when a subgroup exits early on ray 0 (1 miss, normalized visibility `1.0`) for a boundary pixel that would have been blocked on remaining rays, fixed-ray visibility is `1/8` (`32/255`) at 8 rays vs `1/2` (`127/255`) at 2 rays. Because this only occurs on thin penumbra-edge lanes sharing a wave with unblocked neighbors (`0.0234%` of pixels on Sponza, `0.0196%` on Mixed), temporal accumulation averages the sparse single-frame discrepancies down to `maxU8 = 13` PNG / `0.0768` linear HDR by frame 63 (vs `maxU8 = 8` PNG / `0.0586` linear HDR on the accepted `2×16` baseline).

## 4. Sample (`2×16`) vs. Default (`8×8`) Reconciliation

See [`VSMSponzaSample.md`](VSMSponzaSample.md#smrt-2x16-sample-vs-8x8-settings-default) for the full reconciliation:
- **`VirtualShadowMaps.h:129-130` default (`8×8`)**: general-purpose default delivering `4×` more rays per frame for faster penumbra convergence and camera-cut stability; ARC reduces its Projection cost by `36.84%` (`1.430 -> 0.903 ms`), bringing `8×8` within `+0.099 ms` Projection / `+0.105 ms` RenderGraph (`+2.2%`) of `2×16`.
- **`virtual_shadow_map_sponza.metallic_graph.json` (`2×16` + 32-frame temporal)**: intentionally configured to exercise the low-ray temporally stabilized path with finer per-ray depth stepping (`16` samples along `10 m` courtyard search distance).

## 5. Reproduction & Offline Audits

- **Python unit tests**: `python -B -m unittest discover -s tests/perf -p TestVirtualShadowMapAdaptiveRayCount.py` (`6/6` PASS, including `-O`), `TestVirtualShadowMapBitset.py` (`66/66` PASS).
- **Shader module ownership audit**: `python -B Tools/CheckShaderModules.py --root .` (`576 files, 399 modules, 151 implementation units`).
- **Two-binary ARC-off vs ARC-on verification** (requires a temporary companion reference binary with `adaptiveRayCount = false` at [`VirtualShadowMapsRecord.cpp:99`](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp#L99) — never committed to production — keeping generated captures outside Git):
  ```powershell
  python -B Tools/Perf/VirtualShadowMapAdaptiveRayCount.py prepare-cases --output <out>\Cases --workloads Sponza8x8 Sponza2x16 Mixed8x8 --blocks 3
  python -B Tools/Perf/VirtualShadowMapAdaptiveRayCount.py run --phase diagnostic --workload Sponza8x8 --cases-dir <out>\Cases --reference-exe <ref>\MetallicRHITestsVSM.exe --production-exe <prod>\MetallicRHITestsVSM.exe --output <out>\Diag-Sponza8x8
  python -B Tools/Perf/VirtualShadowMapAdaptiveRayCount.py run --phase timing --workload Sponza8x8 --cases-dir <out>\Cases --reference-exe <ref>\MetallicRHITestsVSM.exe --production-exe <prod>\MetallicRHITestsVSM.exe --blocks 3 --output <out>\Timing-Sponza8x8
  python -B Tools/Perf/VirtualShadowMapAdaptiveRayCount.py report <out>\Timing-Sponza8x8 <out>\Report-Sponza8x8 --diagnostic <out>\Diag-Sponza8x8
  ```
  Repeat `run` and `report` with `--workload Sponza2x16` and `--workload Mixed8x8`.
