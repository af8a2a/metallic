# VSM Directional Projection Confirmation and Production Decision

**Status (2026-12-15): Confirmed — keep unconditionally active as production default (`confirm_keep_production_default`).** Closes [Issue #12](https://github.com/af8a2a/metallic/issues/12).

Directional projection specialization is unconditionally enabled in production across single-face per-face projection (`vsmProjectMain`), combined multi-light one-pass celestial jobs (`vsmProjectOnePassCelestialJob`), and split celestial/local one-pass projection (`vsmProjectDirectionalSplitMain`). The retired graph switches `directionalProjection` and `benchmarkDirectionalProjection` remain removed (rejected by [VirtualShadowMapBitset.py](../Tools/Perf/VirtualShadowMapBitset.py)).

## Background

Historical measurements left `directionalProjection` in `retain_candidate` / `uncertain`:

- **2026-10-31** (three-block Sponza confirmation on the earlier orthographic-only path): `Projection` `+13.80%` `[+12.56%, +15.03%]` and `Shadows` `+4.33%` `[+3.35%, +5.31%]`, but `RenderGraph` `+1.76%` `[−2.19%, +5.56%]` missed the `≥ −2.0%` guard and `Build` `−18.81%` `[−393.79%, +71.41%]` was uninterpretable noise.
- **2026-11-04** (uniform-descriptor follow-up): ran two discovery ABBA blocks on Sponza only (no confidence interval, no independent confirmation, and no Mixed workload).
- Subsequent production updates (`6ca12fff`, `8f380fe0`) unified directional ray stepping (`vsmFilterVisibilityDirectional` + `VSMDirectionalRay`), per-job celestial specialization in combined one-pass (`vsmProjectOnePassCelestialJob`), and overlapped celestial/local splitting (`splitCelestialLocal`), while PR #106 (`3498d452`) made directional projection unconditional and retired its graph switches.

## Two-Binary Confirmation Protocol

Because production graph switches are retired, re-confirmation compares two executables built from the same toolchain and configuration against **identical zero-retired-key graphs** using [VirtualShadowMapDirectionalProjection.py](../Tools/Perf/VirtualShadowMapDirectionalProjection.py) (`tests/perf/TestVirtualShadowMapDirectionalProjection.py`):

- **Arm A (Reference)**: measurement-only companion binary (`swarm/issue-12-vsm-directional-projection-ref`, `b04876db`, never merged; `MetallicRHITestsVSM.exe` SHA-256 `3073574a48b22946588600eb4d79631ab91cff3c9ac60d74588b5cfd50493457`) disabling `VSM_DIRECTIONAL_PROJECTION` on per-face/split directional kernels and setting `VSM_ONE_PASS_DIRECTIONAL_SPECIALIZATION=0` for combined one-pass celestial jobs.
- **Arm B (Production)**: unmodified production binary (`swarm/issue-12-vsm-directional-projection`, `b9311d33`, zero `Source/` or `Shaders/` edits relative to `origin/modernization`; `MetallicRHITestsVSM.exe` SHA-256 `896dd92ec798b4f942d985050c8289de78dd937bfcf956e3fb1b31d461c1c9d8`, with `VSM_ONE_PASS_DIRECTIONAL_SPECIALIZATION` defaulting to `1` so SPIR-V is byte-identical to `origin/modernization`).
- **Environment & Scope**: Windows x64, VS2026 MSVC + Ninja, `build-ci` (`RelWithDebInfo`), NVIDIA GeForce RTX 5060 (`GB206`, driver `621.01`, pre-run GPU `25%` SM / `4,306 MiB` / `49.7 °C`), `METALLIC_SLANG_DESCRIPTOR_MODE=mapped`, shared source fingerprint `b866a409eccff89dcb38f6f078819466361b17c93665c760adc5a73b6b59e118` (`1,090` files), identical sibling DLLs.
- **Fixed Budget (no pooled discovery, no dropped blocks, no sample extension)**:
  - Three independent workloads evaluated separately: `Sponza` (single-face), `MixedCombined` (combined one-pass), and `MixedSplit` (split one-pass).
  - Resolution `1920 × 1080`, `temporalJitter=false`, `comparisonStartFrame=16`, `freezeStreamingFrame=16`, `warmupFrames=48`.
  - **Diagnostic**: 2 processes per workload (A, B), `80` frames, captures at frames `16, 47, 79`, Vulkan core + synchronization validation enabled (`metallic-validation-v1` strictly checked for `captureFailed=false`, `count=0`). `MixedSplit` diagnostic keeps `benchmarkGPUWork=false` so `!programs.collectGPUWork` holds and `splitCelestialLocal` executes under validation.
  - **Confirmation**: `n = 3` independent complete `ABBA` blocks (`12` fresh processes per workload, `36` confirmation processes total), `96` frames (`48` post-warmup frames per process), validation and diagnostic readbacks disabled, `benchmarkGPUProfile=true`.
- **Measurement Scope Disclaimer**: All timings below are GPU pass-interval spans (`projectionMs`, `shadowsMs`, `markMs`, `allocatorMs`, `buildMs`, `rasterMs`, `resetMs`) and `RenderGraph` (`graphMs`) GPU durations — **never** whole-frame presentation FPS. GPU clocks were not locked, user applications were not stopped, and no system-level GPU exclusivity is claimed.

## Independent Confirmation Results (RTX 5060, `n = 3` ABBA Blocks per Workload)

Absolute times are medians of the 6 per-process post-warmup medians per arm. Gains and 95% Student-t confidence intervals (`t_{0.975,2} = 4.303`) are computed from complete paired `ABBA` block log ratios via `ExperimentRunner.block_gain`, so estimates need not equal direct ratios of arm medians. All three workloads recorded zero `spreadWarnings` (`[]`) and zero Vulkan validation messages (`0` VUIDs).

### Cross-Workload Summary

| Workload | Execution Path | `projectionMs` Gain (95% CI) | `shadowsMs` Gain (95% CI) | `graphMs` Gain (95% CI) | `buildMs` Gain (95% CI) / Status | Decision |
| --- | --- | --- | --- | --- | --- | --- |
| `Sponza` | Single-face `vsmProjectMain` | **+39.12%** [+38.96%, +39.28%] | **+25.48%** [+25.21%, +25.76%] | **+9.51%** [+7.53%, +11.46%] | +0.09% [−0.26%, +0.44%] (`interpretable`, width 0.69%) | `accept` (`graph ≥ −2%` PASS) |
| `MixedCombined` | Combined `vsmProjectOnePassMain` | **+10.58%** [+10.43%, +10.74%] | **+4.08%** [+1.73%, +6.37%] | **+3.15%** [+2.62%, +3.68%] | −0.01% [−0.13%, +0.12%] (`interpretable`, width 0.25%) | `accept` (`graph ≥ −2%` PASS) |
| `MixedSplit` | Split `vsmProjectDirectionalSplitMain` + local-only `vsmProjectOnePassMain` | **+42.07%** [+42.03%, +42.10%] | **+19.83%** [+19.73%, +19.92%] | **+12.96%** [+12.41%, +13.50%] | +0.01% [−0.01%, +0.04%] (`interpretable`, width 0.05%) | `accept` (`graph ≥ −2%` PASS) |

### 1. Sponza (`single-face`, `Asset/Sponza/SponzaVSM.metallic_scene.json`, 1 directional Sun, SMRT 2×16 + temporal 32, layered cache)

| GPU Span | Arm A (Ref) ms | Arm B (Prod) ms | ABBA Gain | 95% Student-t CI | Per-Block Gains |
| --- | ---: | ---: | ---: | ---: | --- |
| `projectionMs` | 1.320040 | 0.804032 | **+39.12%** | [+38.96%, +39.28%] | +39.19%, +39.09%, +39.07% |
| `shadowsMs` | 2.032888 | 1.515832 | **+25.48%** | [+25.21%, +25.76%] | +25.60%, +25.48%, +25.38% |
| `graphMs` | 5.285456 | 4.764672 | **+9.51%** | [+7.53%, +11.46%] | +8.73%, +9.48%, +10.31% |
| `markMs` | 0.434976 | 0.434728 | +0.16% | [−0.34%, +0.65%] | — |
| `allocatorMs` | 0.013296 | 0.013264 | +0.18% | — | — |
| `buildMs` | 0.026376 | 0.026352 | +0.09% | [−0.26%, +0.44%] | `interpretable` (CI width 0.69%) |
| `rasterMs` | 0.024368 | 0.024208 | −0.16% | — | — |
| `resetMs` | 0.012616 | 0.012656 | −0.02% | — | — |

- **SPIR-V isolation (timing)**: `vsmProjectMain` (`lightType=0`) changed `8398f95ed634413c` (`directionalProjection=false`) → `bc8b63847ecf6d9d` (`directionalProjection=true`); `vsmMarkMain` (`b54bed7ddb1b83f1`), `vsmBuildMain` (`2ace762d6bab3c91`), `vsmRasterMeshMain`, and `vsmDepthFragmentMain` remained byte-identical between arms.

### 2. MixedCombined (`combined` one-pass, `Asset/LookDev/OpenPbrDefault/OpenPbrVSMQuality.metallic_scene.json`, Sun + Moon + filtered Point/Spot, 9 faces)

| GPU Span | Arm A (Ref) ms | Arm B (Prod) ms | ABBA Gain | 95% Student-t CI | Per-Block Gains |
| --- | ---: | ---: | ---: | ---: | --- |
| `projectionMs` | 2.873864 | 2.569560 | **+10.58%** | [+10.43%, +10.74%] | +10.55%, +10.65%, +10.54% |
| `shadowsMs` | 8.793440 | 8.365592 | **+4.08%** | [+1.73%, +6.37%] | +3.00%, +4.73%, +4.50% |
| `graphMs` | 10.314968 | 9.973832 | **+3.15%** | [+2.62%, +3.68%] | +3.08%, +2.98%, +3.39% |
| `markMs` | 5.418240 | 5.415648 | +0.03% | [−0.05%, +0.11%] | — |
| `allocatorMs` | 0.016728 | 0.016656 | +0.41% | — | — |
| `buildMs` | 0.046824 | 0.046816 | −0.01% | [−0.13%, +0.12%] | `interpretable` (CI width 0.25%) |
| `rasterMs` | 0.005368 | 0.005408 | −10.15% | [−33.89%, +9.39%] | ~5.4 µs warm empty-raster floor |
| `resetMs` | 0.164904 | 0.165048 | +0.00% | — | — |

- **SPIR-V isolation**: combined `vsmProjectOnePassMain` changed across arms (timing B `d8de91a8077c5ff00b294520f81bc407983001804fa3268e93469a2d595cb433`, diagnostic `e63ec5369fcf...` → `50397a0f71cc...`) and directional `vsmProjectMain` (`lightType=0`) changed `8398f95ed634413c` → `bc8b63847ecf6d9d`; all `Mark`, `Build`, `Raster`, `DepthFragment`, and local `vsmProjectMain` (`lightType=1/2`, `a22924800486b052`) stayed byte-identical.

### 3. MixedSplit (`split` one-pass, `Asset/LookDev/OpenPbrDefault/OpenPbrVSMLights.metallic_scene.json`, Sun + Moon SMRT + Hard Point/Spot, 9 faces)

| GPU Span | Arm A (Ref) ms | Arm B (Prod) ms | ABBA Gain | 95% Student-t CI | Per-Block Gains |
| --- | ---: | ---: | ---: | ---: | --- |
| `projectionMs` | 1.292896 | 0.748864 | **+42.07%** | [+42.03%, +42.10%] | +42.05%, +42.08%, +42.07% |
| `shadowsMs` | 2.745352 | 2.201168 | **+19.83%** | [+19.73%, +19.92%] | +19.81%, +19.80%, +19.87% |
| `graphMs` | 4.215152 | 3.669064 | **+12.96%** | [+12.41%, +13.50%] | +12.86%, +13.21%, +12.81% |
| `markMs` | 1.226520 | 1.225696 | +0.01% | [−0.11%, +0.14%] | — |
| `allocatorMs` | 0.017032 | 0.017064 | −0.27% | — | — |
| `buildMs` | 0.046816 | 0.046808 | +0.01% | [−0.01%, +0.04%] | `interpretable` (CI width 0.05%) |
| `rasterMs` | 0.006320 | 0.005440 | +4.88% | — | ~5–6 µs warm empty-raster floor |
| `resetMs` | 0.051064 | 0.051848 | −1.56% | — | — |

- **SPIR-V isolation & combined-vs-split separation**: local-only `vsmProjectOnePassMain` remained **byte-identical** across Arm A and Arm B (`e0cc21506c110e444a648370d243d1dc0c31f37463a9d83e2a7d7b648ccca530`) and **distinct** from `MixedCombined`'s `vsmProjectOnePassMain` (`d8de91a8077c...`), proving that combined and split one-pass execution were genuinely separated. Directional `vsmProjectMain` (`lightType=0`) changed `8398f95ed634413c` → `bc8b63847ecf6d9d` and `vsmProjectDirectionalSplitMain` toggled `VSM_DIRECTIONAL_PROJECTION` `0 → 1`; all `Mark`/`Build`/`Raster`/`DepthFragment` and local `vsmProjectMain` (`lightType=1/2`, `186a27c0710b254c`) stayed byte-identical.

## Build Interval Resolution

Unlike the 2026-10-31 capture (`Build −18.81% [−393.79%, +71.41%]`), all three current confirmation workloads converged to narrow, `interpretable` `buildMs` intervals (threshold `CI width ≤ 25%`):

- `Sponza`: `+0.09% [−0.26%, +0.44%]` (CI width `0.69%`)
- `MixedCombined`: `−0.01% [−0.13%, +0.12%]` (CI width `0.25%`)
- `MixedSplit`: `+0.01% [−0.01%, +0.04%]` (CI width `0.05%`)

Together with byte-identical `vsmBuildMain` SPIR-V and identical diagnostic build counters across arms, this confirms zero Build-stage perturbation from directional projection.

## One-Pass Multi-Light Conclusion

Production multi-light one-pass projection does **not** use a global `VSM_DIRECTIONAL_PROJECTION` macro (which would invalidate perspective spot/point face math). Instead, it already applies directional specialization cleanly across both multi-light modes:

1. **Combined one-pass (`MixedCombined`)**: [`vsmProjectOnePassCelestialJob`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowProjection.slang#L560-L569) compiles `vsmProjectAndStoreCore<true, false>` and [`vsmFilterVisibilityDirectional`](../Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/ShadowFiltering.slang#L26-L403) specifically for celestial directional slots (`lightType == 0`) while keeping local slots on the perspective path (`+10.58%` `projectionMs`, `+3.15%` `graphMs`).
2. **Split one-pass (`MixedSplit`)**: [`splitCelestialLocal`](../Source/Runtime/Render/Shadow/VirtualShadowMapsProjection.cpp#L282-L320) overlaps dedicated directional `vsmProjectDirectionalSplitMain` (`VSM_DIRECTIONAL_PROJECTION=1`) with a local-only hard `vsmProjectOnePassMain` (`VSM_ONE_PASS_DIR_FILTER_MODE=-3`) with zero intermediate barrier (`+42.07%` `projectionMs`, `+12.96%` `graphMs`).

**Conclusion**: No separate global one-pass directional permutation is needed. Both existing per-job (`vsmProjectOnePassCelestialJob`) and split (`splitCelestialLocal`) directional specializations are independently confirmed and retained unconditionally as production default.

## Equivalence, Validation, and Regression Coverage

- **Live GPU default/equivalence regressions (`b9311d33`, `--rhi-bindless --rhi-validation`, `mapped`)**: `RHIRendering.virtual_shadow_map_production_room` and `RHIRendering.virtual_shadow_map_projection_equivalence` both **PASS (2/2, 0 VUIDs)**.
- **Two-binary VVL + synchronization validation diagnostics (6 processes across all 3 workloads, frames `16, 47, 79`, 0 VUIDs)**:
  - `VBuffer.depth` and `VBuffer.visibility`: **100% byte-exact** across all 3 workloads and checkpoints.
  - Non-projection legacy 32-word statistics (`Mark`/`Allocator`/`Build`/`Raster`): **100% exact** across all canonical frames (`64` per workload); `gpuBuildDiagnostics` **100% exact** on `Sponza` and `MixedCombined` (`MixedSplit` intentionally sets `benchmarkGPUWork=false` so `splitCelestialLocal` executes).
  - Linear HDR (`Deferred.color`): **0 nonfinite components** everywhere; HDR MAE `1.36e-7–1.40e-7` (`Sponza`) and `1.666e-8` (`MixedCombined` & `MixedSplit`).
  - Shadow mask (`Shadows.shadows`): exact pixel ratio `99.9916%–99.9993%` on `Sponza` (`28 / 204 / 349` of `4,147,200` pixels, worst mismatch `8.415e-5`, shadow MAE `3.64e-6–4.22e-6`) and **`99.999976%`** on both `MixedCombined` and `MixedSplit` (`4` of `16,588,800` pixels on all 3 checkpoints, mismatch `2.411e-7`, shadow MAE `1.208e-7`). These sub-0.01% boundary pixel differences reflect the known FMA/pre-projected ray-stepping arithmetic in `vsmFilterVisibilityDirectional` (`fma(time, dirRay.step, dirRay.lookupOrigin)`) versus world-space `lerp(position, endpoint, time)` in generic `vsmFilterVisibility`.
- **Offline harness & static audits**: `tests/perf/TestVirtualShadowMapDirectionalProjection.py` (**8/8 PASS** under `-B` and `-B -O`), `Tools/CheckShaderModules.py`, `Tools/CheckRepositoryConventions.py`, and `Tools/CheckSceneStreamingBoundary.py` all pass.

## Replay

See [Tools/Perf/VirtualShadowMapDirectionalProjection.py](../Tools/Perf/VirtualShadowMapDirectionalProjection.py) for `prepare-cases`, `run --phase diagnostic|confirmation`, `verify`, `report`, and `summarize`, and [VirtualShadowMapProductionOptimizations.md](VirtualShadowMapProductionOptimizations.md) for the consolidated production optimization ledger.
