# Virtual Shadow Map Shadow LOD Decision & Verification

## Status & Final Decision

| Control / Feature | Default | Final Decision | Scope & Hard Constraints |
| --- | --- | --- | --- |
| `shadowLOD` (per-shadow-view GPU hierarchical DAG + always-on depth guard) | `false` | **Retained — Opt-in Production** | Cuts Redraw Bunny `Shadows` by **-46.49%** (`-67.61%` Raster, `-37.74%` Graph) with `~0%` Projection cost (`+0.35%`); stays default-off because stationary warm-cache frames incur `+23.84%` (`+0.039 ms`) GPU LOD selection cost and relaxing `shadowLOD*WorldErrorTexels` trades triangle reduction against self-shadowing risk. |
| `shadowLODErrorTexels` | `1.0` | **Retained — Opt-in Production** | Projected shadow-texel error budget (`0` selects the finest available complete cut). |
| `shadowLODWorldErrorTexels` / `shadowLODFineWorldErrorTexels` | `0.0` / `0.0` | **Retained — Opt-in Production** | Directional coarse/fine depth-error allowance in shadow texels (floored at `0.5 * shadowBias`); ignored by local (spot/point) lights, which always enforce `0.5 * shadowBias`. |
| `shadowLODSmartBias` / `shadowLODScreenRayLength` (Refined Receiver) | `false` / `0.015` | **Retired — Reproduction-Only Historical Experiment** | **Failed warm-cache `<= +30%` `Shadows` overhead gate by >12x**: **`+374.76%`** warm `Shadows` (95% CI `[+371.17%, +378.38%]`; Projection **`+1,041.63%`**, `+0.5835 ms`). **Hard constraint: unavailable for warm-cache production**, PCF/SMRT, local lights, and tessellated/missing primary visibility. |
| `shadowLODHierarchy` / `shadowLODDepthGuard` / `shadowLODSmartBiasRefine` | *(removed)* | **Previously Removed** | Hierarchical GPU traversal (`ShadowViewLOD.slang`), depth guard (`max(0.5 * shadowBias, worldErrorTexels * texelSize)`), and refined receiver code path were consolidated in prior commits; live graphs must not declare retired properties. |

**Why `shadowLODSmartBias` is retired instead of optimized**: On the 768x512 resident Stanford Bunny + plane fixture (RTX 5060), only **1,426 / 372,000 primary receivers (`0.38%`)** invoke refined receiver correction, yet they add **`+0.5835 ms`** to Projection (`0.0560 -> 0.6395 ms`). Sub-stage GPU attribution shows **`+0.49992 ms` (`74.9%`)** is spent in the far 2D screen-space DDA (`357,941` steps, `70,754` cluster decodes, **`0` hits**), while even removing the far DDA leaves register pressure (`+0.0160 ms`) + 4-neighbor decode (`+0.0255 ms`) + near-cluster triangle tests (`+0.1262 ms`, `340,447` tests) = **`+0.1677 ms`** (`> +100%` of the `0.1664 ms` warm-cache `Shadows` budget), all for a feature restricted strictly to Hard directional shadows. Meanwhile, keeping `shadowLOD` within its built-in depth guard yields `0` major flips (`MAE = 0.0000`) across Hard, PCF, SMRT, Directional, Spot, and Point lights without any receiver-correction shader overhead.

Source-level registration:
- Runtime struct comments & diagnostic helper: [VirtualShadowMaps.h](../Source/Runtime/Render/Shadow/VirtualShadowMaps.h)
- Pass Inspector labels & deduplicated warnings: [VirtualShadowMapPass.cpp](../Source/Runtime/Render/RenderPass/BuiltinPass/VirtualShadowMapPass.cpp), [VirtualShadowMapLightsPass.cpp](../Source/Runtime/Render/RenderPass/BuiltinPass/VirtualShadowMapLightsPass.cpp)
- Retired experiment registry: [VirtualShadowMapRetiredExperiments.md](../Tools/Perf/VirtualShadowMapRetiredExperiments.md)

---

## 1. Pass-Side Diagnostics & Inspector Constraints

Both `VirtualShadowMapPass` and `VirtualShadowMapLightsPass` evaluate `diagnoseVirtualShadowMapLODSettings()` on every frame and emit a single deduplicated `spdlog::warn("[VSMShadowLOD] ...")` whenever the diagnostic bitmask changes (zero per-frame log spam on steady configurations). Inspector labels explicitly mark `shadowLODSmartBias` as `"Shadow LOD Screen Depth Bias (Retired Repro Only; No Warm Cache)"` and `shadowLODScreenRayLength` as `"Shadow LOD Screen Ray Length (Retired Repro Only)"`.

| Bit | Condition | Diagnostic Message Summary |
| --- | --- | --- |
| `kShadowLODDiagnosticSmartBiasWithoutLOD` | `shadowLODSmartBias=true && !shadowLOD` | Has no effect while `shadowLOD=false`. |
| `kShadowLODDiagnosticSmartBiasNonHardFilter` | `shadowLOD && shadowLODSmartBias && filter != Hard` | Applies only to Hard directional shadows; inactive for PCF/SMRT. |
| `kShadowLODDiagnosticSmartBiasLocalLights` | `shadowLOD && shadowLODSmartBias && hasLocalLights` | Inactive on admitted local (spot/point) lights. |
| `kShadowLODDiagnosticSmartBiasMissingReceiver` | `shadowLOD && shadowLODSmartBias && !hasValidReceiver` | Requires non-tessellated primary visibility and stream receiver geometry; falls back to unadjusted comparison. |
| `kShadowLODDiagnosticSmartBiasWarmCache` | `shadowLOD && shadowLODSmartBias && cacheEnabled` | Retired reproduction-only experiment unavailable for warm-cache production (`cacheEnabled=true` incurs per-frame refined projection cost). |
| `kShadowLODDiagnosticWorldErrorLocalLights` | `shadowLOD && (worldErrorTexels > 0 || fineWorldErrorTexels > 0) && hasLocalLights` | Directional texel error allowances are ignored by local lights (always `0.5 * shadowBias`). |
| `kShadowLODDiagnosticSmartBiasZeroLength` | `shadowLOD && shadowLODSmartBias && screenRayLength <= 0` | Zero/non-positive screen ray length disables screen-ray correction. |

Verified by `RHIRendering.virtual_shadow_map_shadow_lod_diagnostics` (**PASS** in both `METALLIC_SLANG_DESCRIPTOR_MODE=mapped` and `native`, 0 VUIDs, 0 skips).

---

## 2. Resident 3-Block ABCDDCBA Study & Warm-Cache Gate Verdict

- **Host & Build**: NVIDIA GeForce RTX 5060 (`GB206`, driver `621.01`, GPU idle `13%` SM / `4,304 MiB`), `E:\metallic\build-ci` (`RelWithDebInfo`, VS2026 x64 MSVC/Ninja).
- **Workload & Scope**: Resident multi-level Stanford Bunny (`69,451` authored triangles) + receiver plane (`2` triangles, `NORMAL=(0,0,1)`, `material=0`) = **`69,453` triangles**, 768x512 orthographic Hard directional light, `firstClipmapExtent=4.0`, `shadowBias=0.002`, `VBuffer` streaming primary visibility (`Bunny.meshstream.bin`) with `Shadows` consuming resident world geometry (`metadataOnly=false`) so `Off` rasterizes all `69,453` triangles and `Legacy`/`Refined` simplify to `277` clusters (`32,518` vs `347,265` total view triangle slots, **-90.6%**). Serialized headless preview GPU spans exclude presentation; no general application FPS claim.
- **Design**: 3 independent `ABCDDCBA` blocks per workload (`48` timing processes + `8` diagnostic processes with `VVL=0`), paired log-ratios with two-sided 95% Student-$t$ CIs ($\text{df}=2$, $t_{0.975,2}=4.303$) via [VirtualShadowMapShadowLODStudy.py](../Tools/Perf/VirtualShadowMapShadowLODStudy.py).
- **Arms**:
  - `Off`: `shadowLOD=false, shadowLODSmartBias=false`
  - `Legacy`: `shadowLOD=true, shadowLODSmartBias=false, shadowLODWorldErrorTexels=16, shadowLODFineWorldErrorTexels=16`
  - `RefinedZeroLen`: `shadowLOD=true, shadowLODSmartBias=true, shadowLODScreenRayLength=0.0` (isolates `VSM_REFINED_RECEIVER=1` compile/register cost)
  - `Refined`: `shadowLOD=true, shadowLODSmartBias=true, shadowLODScreenRayLength=0.015`

### Warm Cache (`cacheEnabled = true`) — AC2 Gate: **FAIL (`+374.76%` vs `<= +30%`)**

| Comparison | Metric | Baseline (ms) | Candidate (ms) | Delta (ms) | Change | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Legacy / Off` | `graphMs` | 0.7614 | 0.8052 | +0.0438 | +5.88% | — |
| `Legacy / Off` | `shadowsMs` | 0.1664 | 0.2054 | +0.0390 | +23.84% | `[+22.44%, +25.26%]` |
| `Legacy / Off` | `projectionMs` | 0.0560 | 0.0562 | +0.0002 | +0.35% | — |
| `RefinedZeroLen / Legacy` | `projectionMs` | 0.0562 | 0.0733 | +0.0171 | **+30.41%** | — |
| `RefinedZeroLen / Legacy` | `shadowsMs` | 0.2054 | 0.2215 | +0.0161 | +7.85% | — |
| `RefinedZeroLen / Legacy` | `graphMs` | 0.8052 | 0.8248 | +0.0196 | +2.44% | — |
| `Refined / RefinedZeroLen` | `projectionMs` | 0.0733 | 0.6395 | **+0.5662** | **+772.38%** | — |
| `Refined / RefinedZeroLen` | `shadowsMs` | 0.2215 | 0.7887 | +0.5672 | +255.45% | — |
| `Refined / RefinedZeroLen` | `graphMs` | 0.8248 | 1.3978 | +0.5730 | +69.25% | — |
| **`Refined / Off`** | **`projectionMs`** | **0.0560** | **0.6395** | **+0.5835** | **+1,041.63%** | **`[+1,035.00%, +1,048.30%]`** |
| **`Refined / Off`** | **`shadowsMs`** | **0.1664** | **0.7887** | **+0.6223** | **+374.76%** | **`[+371.17%, +378.38%]`** |
| **`Refined / Off`** | **`graphMs`** | **0.7614** | **1.3978** | **+0.6364** | **+83.57%** | **`[+82.39%, +84.76%]`** |

### Full Redraw (`cacheEnabled = false`)

| Comparison | Metric | Baseline (ms) | Candidate (ms) | Delta (ms) | Change | 95% CI |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `Legacy / Off` | `rasterMs` | 2.5902 | 0.8397 | -1.7505 | **-67.61%** | `[-67.82%, -67.39%]` |
| `Legacy / Off` | `resetMs` | 0.0046 | 0.4228 | +0.4182 | — | — |
| `Legacy / Off` | `projectionMs` | 0.0562 | 0.0561 | -0.0001 | -0.19% | — |
| `Legacy / Off` | `shadowsMs` | 2.8061 | 1.5037 | -1.3024 | **-46.49%** | `[-47.44%, -45.51%]` |
| `Legacy / Off` | `graphMs` | 3.4578 | 2.1488 | -1.3090 | **-37.74%** | `[-38.30%, -37.17%]` |
| `RefinedZeroLen / Legacy` | `projectionMs` | 0.0561 | 0.0745 | +0.0184 | +32.83% | — |
| `RefinedZeroLen / Legacy` | `shadowsMs` | 1.5037 | 1.5595 | +0.0558 | +3.71% | — |
| `RefinedZeroLen / Legacy` | `graphMs` | 2.1488 | 2.2102 | +0.0614 | +2.86% | — |
| `Refined / RefinedZeroLen` | `projectionMs` | 0.0745 | 0.6433 | +0.5687 | +763.48% | — |
| `Refined / RefinedZeroLen` | `shadowsMs` | 1.5595 | 2.1381 | +0.5786 | +37.34% | — |
| `Refined / RefinedZeroLen` | `graphMs` | 2.2102 | 2.8024 | +0.5922 | +26.12% | — |
| `Refined / Off` | `rasterMs` | 2.5902 | 0.8404 | -1.7498 | -67.58% | — |
| `Refined / Off` | `projectionMs` | 0.0562 | 0.6433 | +0.5871 | +1,044.76% | — |
| `Refined / Off` | `shadowsMs` | 2.8061 | 2.1381 | -0.6680 | -23.78% | — |
| `Refined / Off` | `graphMs` | 3.4578 | 2.8024 | -0.6554 | -19.23% | — |

---

## 3. Projection Sub-Stage Attribution & Hardware Counters

Captured on RTX 5060 via `RHIRendering.virtual_shadow_map_shadow_lod_projection_attribution` (`--rhi-no-validation` for clean timestamps; `--rhi-validation` `VVL=0` in both `mapped` & `native`; **`refinedFullVsProductionDiffBytes = 0`** byte-exact parity against production `VirtualShadowMapPass`). Attribution macros (`VSM_REFINED_ATTRIBUTION_STAGE`, `VSM_REFINED_ATTRIBUTION_COUNTERS`) default to `0`, leaving production SPIR-V untouched.

### Sub-Stage Breakdown (768x512 Resident Bunny, 32 Timed Round-Robin Iterations)

| Stage | SPIR-V Words | Median (ms) | P95 (ms) | Incremental Delta vs Prev Stage (ms) | Share of Refined Overhead (`+0.6676 ms` vs `SmartDepthRay`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `BaseHard` *(note 1)* | 15,579 | 0.38774 | 0.43242 | *(round-robin tail overlap)* | — |
| `SmartDepthRay` (unrefined baseline) | 15,579 | **0.05211** | 0.06115 | baseline (`~0.0560 ms` in ABCDDCBA) | 0.0% |
| `RefinedCompiledNoExec` (`rayLen=0`) | 41,415 | **0.06810** | 0.06848 | **+0.01599** | **2.4%** (register pressure / occupancy) |
| `RefinedNeighborOnly` (4-neighbor check) | 22,801 | **0.09363** | 0.26205 | **+0.02553** | **3.8%** |
| `RefinedNearClusters` (near segment clusters) | 41,461 | **0.21981** | 0.50342 | **+0.12618** | **18.9%** |
| `RefinedFull` (+ far 2D pixel DDA) | 41,415 | **0.71973** | 0.96630 | **+0.49992** | **74.9%** |

> *Note 1*: In the interleaved 6-stage round-robin command buffer, `BaseHard` (slot 0) immediately follows `RefinedFull` (slot 5), so its top-of-pipe `ComputeShader` start timestamp captures trailing `RefinedFull` wave drain (`0.38774 ms`). Both `SmartDepthRay` (`0.05211 ms`) and independent 3-block ABCDDCBA `Off` (`0.0560 ms`) / `Legacy` (`0.0562 ms`) establish the true `~0.052–0.056 ms` unrefined projection baseline.

### Hardware Work Counters (`RefinedCounters`, Wave-Aggregated Atomics)

| Counter | Value | Interpretation |
| --- | ---: | --- |
| `totalReceivers` | `372,000` | Primary depth-valid pixels (Bunny + plane) |
| `shadowedPixels` | `43,805` | `11.78%` of receivers initially shadowed |
| `withinMaxRayLength` | `2,142` | Shadowed receivers within `0.015` vertical view-extent ray length |
| `refinedInvocations` | `1,426` | Only **`0.38%`** of pixels enter `vsmAllowLODReceiverCorrection` |
| `neighborPassed` | `1,357` | `95.2%` pass 4-neighbor primary visibility test |
| `nearClusterDecodes` | `2,750` | `~2.03` full meshlet cluster decodes per passing pixel |
| `nearTriangleTests` | `340,447` | `~251` unculled ray-triangle tests per passing pixel (`0` AABB cull) |
| `nearClusterHits` | `20` | Near-cluster blocker hits rejecting correction |
| **`farDdaSteps`** | **`357,941`** | **`~268` 2D DDA steps per pixel marching to viewport edge** |
| **`farClusterDecodes`** | **`70,754`** | **`~53` full stream-cluster decodes per pixel during far DDA** |
| **`farTriangleTests`** | **`70,754`** | **Far DDA ray-triangle intersections** |
| **`farTriangleHits`** | **`0`** | **Zero blockers found across all `70,754` far decodes (`+0.500 ms` wasted)** |
| `refinedAccepted` | `1,337` | Pixels flipped lit — exact match to the `1,337` acne repairs measured by the CPU BVH oracle |

---

## 4. Continuous Camera Motion & Viewport Resize Diagnostics

Verified by `RHIRendering.virtual_shadow_map_shadow_lod_motion_resize` (**PASS** in `mapped` & `native`, `VVL=0`, `8` warmup + `64` continuous orbital/zoom camera + moving local spot-light motion frames + `4` stationary settle frames, with `2` mid-sequence viewport resizes `256x192 -> 320x240 -> 256x192`, `cacheEnabled=true`, `cacheLayering=true`, `shadowLOD=true`, `shadowBias=0.008`, `worldErrorTexels=4.0`):

| Mode | Motion Frames | Frames with Cut Change (`cacheDiagnostics[29] > 0`) | Total `lodChangedCasters` | Settle `lodChangedCasters` | Resizes | Single-Frame Flashes (`> 0.15`) | Max Neighbor-Delta Spike | Post-Motion `forceRedraw` Diff Bytes | VVL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Hard` | 64 | 28 | 28 | **0** | 2 | **0** | 0.006895 | **0** | 0 |
| `SMRTTemporal` | 64 | 28 | 28 | **0** | 2 | **0** | 0.009707 | *(stochastic N/A)* | 0 |

Result: Continuous camera/light motion triggers clean per-view LOD cut transitions (`cacheDiagnostics[29]`), stabilizes immediately to `0` cut changes when motion stops, survives mid-sequence resizes with zero history tearing or single-frame flashes (including SMRT temporal), and matches `forceRedraw` byte-for-byte after 64 motion frames + 2 resizes.

---

## 5. Large-Scene Streaming Residency (`>= 500,000` Triangles)

Verified by `RHIRendering.virtual_shadow_map_shadow_lod_large_scene_residency` (**PASS** in `mapped` & `native`, `VVL=0`, `128` frames = `64` generous + `64` tight on tracked `Asset/ABeautifulGame/glTF/ABeautifulGame.gltf`: **`574,528` authored triangles**, `320` stream pages / `9` terminal pages, `320` groups, `69` LOD levels, `384x256` continuous orbital camera, `cacheEnabled=true`, `shadowLOD=true`):

| Budget Phase | `maxResidentPages` / `maxLocked` | Post-Warmup Frames | Coarse-Cut Fallback Frames | Cut-Changed Frames | Mean `lodChangedCasters`/f | Mean Selected LOD Level | Mean Selected Tri Slots | Budget Deferrals | Evictions | Peak Tracked Device-Local (MiB) | Peak Driver Heap Usage / Budget (MiB) | Load Failures / Request Overflows |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `GenerousBudget` | `336` / `64` | 48 | **0 / 48 (`0.00%`)** | 23 / 48 (`47.92%`) | 2.83 | 3.593 | 469,200 | 0 | 0 | 1,069.14 | 1,165.68 / 7,127.00 | `0 / 0` |
| `TightBudget` | `60` / `13` | 48 | **38 / 48 (`79.17%`)** | 27 / 48 (`56.25%`) | 3.15 | 3.661 | 454,475 | 44 | 18 | 1,069.14 | 1,165.68 / 7,127.00 | `0 / 0` |

Result: Under a generous page budget, `shadowLOD` runs zero coarse-cut fallbacks (`0.00%`), zero deferrals, and zero evictions across 64 orbital frames on a 574,528-triangle streamed scene. Under a tight page budget (`60` pages for a `320`-page scene), `shadowLOD` degrades cleanly to coarser resident cuts on `79.17%` of post-warmup frames (`44` deferrals, `18` evictions) with zero load failures, zero request overflows, zero fine work overflows, and bounded VRAM.

---

## 6. Independent Float64 Oracle & Filter/Light Matrix

### Independent Authored-Triangle CPU BVH Oracle (`OracleReport.json`)

Evaluated on the resident `69,453`-triangle Bunny + plane fixture (`2e-5` depth tolerance, **`0` erosion**, ray origin offsets `epsilons = (0, 1e-6, 1e-5, 1e-4)` m, brute-force BVH cross-checked) across `Redraw` and `Warm` frames `32` & `47` (`23,917` qualified / `30` unresolved Bunny pixels; **all 4 gates PASSED**):

| Arm | Qualified Bunny Pixels | Extra Dark (`false shadow`) | Lost Occlusion (`true leak`) | Total Changed vs Oracle | Visibility MAE | vs `Legacy` Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `Off` (full 69,453-tri resident) | 23,917 | 885 (`3.70%`) | 569 (`2.38%`) | 1,454 | 0.0608 | reference |
| `Legacy` (simplified LOD) | 23,917 | 1,685 (`7.05%`) | 616 (`2.58%`) | 2,301 | 0.0962 | baseline |
| `RefinedZeroLen` (`rayLen=0`) | 23,917 | 1,685 (`7.05%`) | 616 (`2.58%`) | 2,301 | 0.0962 | **100% bit-exact to `Legacy`** |
| `Refined` (`rayLen=0.015`) | 23,917 | 348 (`1.46%`) | 616 (`2.58%`) | 964 | 0.0403 | **repaired `1,337` acne (`1,338` on Redraw f32), `0` added leaks, `0` added false shadows** |

### Filter x Light Matrix (`34/34` Rows PASS, `VVL=0`, Resident 69,453-Tri `Off`)

Verified by `RHIRendering.virtual_shadow_map_shadow_lod_filter_light_matrix` (`384x256` Bunny ROI, comparing `LODDefaultGuard` and `LODRelaxed` against matched-bias full-detail `Off` across `Hard`, `PCF`, and `SMRT` for `Directional`, `Spot`, and `Point`):

| Light | Filter | Arm | Selected / Base Tri Slots | Extra Dark vs Matched `Off` | Lost Occ vs Matched `Off` | Major Flips (`>=128`) | Visibility MAE |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| Directional | `hard` / `pcf` / `smrt` | `LODDefaultGuard` (`worldErr=0`) | `278,896 / 347,265` (`-19.7%`) | `0 / 0 / 0` | `0 / 0 / 0` | **`0 / 0 / 0`** | **`0.0000 / 0.0000 / 0.0000`** |
| Directional | `hard` | `LODRelaxed` (`worldErr=16`) | `32,518 / 347,265` (`-90.6%`) | `299` | `181` | `480` | `0.0801` |
| Directional | `pcf` | `LODRelaxed` (`worldErr=16`) | `32,518 / 347,265` (`-90.6%`) | `281` | `119` | `136` (`-71.7%` vs Hard) | `0.0735` |
| Directional | `smrt` | `LODRelaxed` (`worldErr=16`) | `32,518 / 347,265` (`-90.6%`) | `348` | `239` | `474` | `0.0853` |
| Directional | `hard` | `LODRelaxedSmartBias` (`retired`) | `32,518 / 347,265` (`-90.6%`) | `17` | `367` | `384` | `0.0641` |
| Spot | `hard` / `pcf` / `smrt` | `LODDefaultGuard` (`bias=0.002`) | `347,265 / 347,265` (`0.0%`) | `0 / 0 / 0` | `0 / 0 / 0` | **`0 / 0 / 0`** | **`0.0000 / 0.0000 / 0.0000`** |
| Spot | `hard` / `pcf` / `smrt` | `LODRelaxed` (`bias=0.05` vs `OffRelaxedBias`) | `67,804 / 347,265` (`-80.5%`) | **`1 / 1 / 1`** | `12 / 9 / 12` | **`13 / 0 / 10`** | **`0.0022 / 0.0019 / 0.0028`** |
| Point | `hard` / `pcf` / `smrt` | `LODDefaultGuard` (`bias=0.002`) | `1,115,385 / 2,083,590` (`-46.5%`) | `0 / 0 / 0` | `0 / 0 / 0` | **`0 / 0 / 0`** | **`0.0000 / 0.0000 / 0.0000`** |
| Point | `hard` / `pcf` / `smrt` | `LODRelaxed` (`bias=0.05` vs `OffRelaxedBias`) | `868,376 / 2,083,590` (`-58.3%`) | **`1 / 1 / 1`** | **`0 / 0 / 0`** | **`1 / 0 / 1`** | **`0.0002 / 0.0005 / 0.0003`** |

**Conclusion on PCF / SMRT / Local-Light Receiver Correction**:
- **Local lights (Spot & Point)**: **No receiver correction needed.** Local lights permanently enforce the `0.5 * shadowBias` depth guard (`worldErrorTexels` ignored); at default `shadowBias=0.002` they produce `0` flips (`MAE=0.0000`, even while Point cuts `46.5%` of far-face triangle slots), and even at aggressive `shadowBias=0.05` (`-80.5%` Spot / `-58.3%` Point slots) they incur `<= 1` `extraDark` pixel (`MAE <= 0.0028`, `0` PCF major flips).
- **Directional PCF & SMRT**: **No receiver correction needed under the depth guard.** At `worldErrorTexels=0`, PCF and SMRT produce `0` flips (`MAE=0.0000`). Under aggressively relaxed `worldErrorTexels=16` (`-90.6%` triangles), PCF/SMRT still exhibit coarse-cut self-shadowing (`extraDark = 281/348`, though PCF cuts major flips by `71.7%` vs Hard); controlling directional simplification through the depth guard (`shadowLOD*WorldErrorTexels`) is far cheaper and cleaner than extending the retired `+1,042%` Projection screen-ray/DDA pass to multi-sample soft filters.

---

## 7. Reproduction & Scope Notes

- **GPU RHI Tests** (`E:\metallic\build-ci`, run with `--rhi-bindless --rhi-validation`, both `METALLIC_SLANG_DESCRIPTOR_MODE=mapped` and `native`):
  ```powershell
  E:\metallic\build-ci\tests\MetallicRHITestsVSM.exe --rhi-bindless --rhi-validation --gtest_filter="RHIRendering.virtual_shadow_map_shadow_lod_diagnostics:RHIRendering.virtual_shadow_map_shadow_lod_motion_resize:RHIRendering.virtual_shadow_map_shadow_lod_large_scene_residency:RHIRendering.virtual_shadow_map_shadow_lod_projection_attribution:RHIRendering.virtual_shadow_map_shadow_lod_filter_light_matrix"
  ```
  *(For clean attribution GPU timestamps, run `RHIRendering.virtual_shadow_map_shadow_lod_projection_attribution` with `--rhi-bindless --rhi-no-validation`.)*
- **Resident 3-Block ABCDDCBA + Float64 CPU BVH Oracle Study**:
  ```powershell
  python -B Tools/Perf/VirtualShadowMapShadowLODStudy.py prepare --output <tmp>\StudyPrep --exe E:\metallic\build-ci\tests\MetallicRHITestsVSM.exe
  python -B Tools/Perf/VirtualShadowMapShadowLODStudy.py run --cases-dir <tmp>\StudyPrep --output <tmp>\StudyDiag --phase diagnostic --exe E:\metallic\build-ci\tests\MetallicRHITestsVSM.exe
  python -B Tools/Perf/VirtualShadowMapShadowLODStudy.py oracle <tmp>\StudyDiag <tmp>\StudyOracle
  python -B Tools/Perf/VirtualShadowMapShadowLODStudy.py run --cases-dir <tmp>\StudyPrep --output <tmp>\StudyTiming --phase timing --blocks 3 --exe E:\metallic\build-ci\tests\MetallicRHITestsVSM.exe
  python -B Tools/Perf/VirtualShadowMapShadowLODStudy.py report <tmp>\StudyTiming <tmp>\StudyReport
  ```
- **CPU Unit Tests & Static Audits**:
  - `python -B -m unittest tests/perf/TestVirtualShadowMapShadowLODStudy.py` (and `-B -O`)
  - `python -B Tools/CheckShaderModules.py`, `Tools/CheckRepositoryConventions.py`, `Tools/CheckSceneStreamingBoundary.py`
- **Known Unrelated Regression Observed**: Standalone `RHIRendering.virtual_shadow_map_gpu_shadow_lod` fails with `Per-view GPU feedback lost a required stream page` independently of this change (none of its executed code paths — `ShadowViewLOD.slang`, `VirtualShadowMapCasters.cpp`, `VirtualShadowMapsRecord.cpp`, or `VirtualShadowMapLODTests.cpp:1-1754` — were modified).
- **Hardware Scope**: Measurements were captured on a single NVIDIA GeForce RTX 5060 (`GB206`, unaltered clocks) in headless serialized preview; absolute millisecond values vary across GPUs and clock states, though the 12x warm-cache overhead margin and 75% zero-hit far-DDA structural breakdown are architectural.
