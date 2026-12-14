# CLAS Displacement Tessellation (`rtTessellation`)

> **Status (2026-12-14, Issue #27 Closeout): Production defaults retained unchanged (`rtTessellation = false`, `rtTessellationBuildMode = "triangles"`). Template instantiation (`templates`, including C5 `rightCorner`) is rejected for default promotion and retained opt-in for explicit build-vs-trace tradeoffs.**

## 1. Production Decision & Scope

Streaming CLAS displacement tessellation builds ray-traceable displaced micro-geometry from the published streamed RT LOD cut via `VK_NV_cluster_acceleration_structure`. Two build strategies exist:

- **`triangles` (production default)**: builds per-frame triangle CLAS directly from displaced patch vertices.
- **`templates` (opt-in)**: instantiates prebuilt cluster templates with per-frame displaced vertex positions (`right`, `equilateral`, `rightDyadic`, `rightCorner`).

On 2026-12-14 (NVIDIA GeForce RTX 5060 `GB206`, driver `621.01`, `build-ci` `RelWithDebInfo`, Nsight Graphics `2026.4.0`), Issue #27 completed both:
1. **Staged Medium-integrity Nsight Graphics `2026.4.0` RT hardware counter attribution** across all 6 strategies (`triangles`, `templates` [C0], `c3_geometryBounds`, `c4_rightDyadic`, `c5_rightCorner`, `c5_rightCorner_none`) on `Ray-traced shadows` (`shadowDispatch`), and
2. **Pre-declared v5 ABCCBA discovery (`n = 3` complete 6-process blocks, `21` independent processes)** comparing `triangles` (A), `templates/right` (B), and `templates/rightCorner` (C5).

**Outcome:**
- **Root cause established:** The template Shadow pass regression (`+8.67%` on C0 `right`, `+21.41%` on C4 `rightDyadic`) is caused by **internal CLAS template BVH topology inflating RT Core traversal and memory-hierarchy pressure** (`+181.21%` L1TEX `op_other` hits, `+83.58%` L1TEX `op_other` misses, `+185.28%` RT MIO throttle stalls, `+22.47%` RT Core active cycles, `+38.97%` L2 TEX traffic, `+64.52%` DRAM reads on C0) — **not** shader ALU/occupancy (`sm_active` stays constant at `~52.6%–53.1%`), **not** per-instance bounds (`c3_geometryBounds` is virtually identical to C0), and **not** raw live CLAS byte footprint alone (`c5_rightCorner` has the exact same `5,242,880 B` [`5.00 MiB`] live CLAS size as C0 yet cuts L1TEX `op_other` hits by `-40.1%` and cuts Shadow dispatch overhead from `+8.67%` to `+1.48%`).
- **Default promotion rejected:** Although C5 `rightCorner` improves `shadowsMs` over C0 `right` by **`+5.71%`** (`[+4.87%, +6.54%]`) and retains **`+84.33%`** CLAS build savings (`+5.11%` RenderGraph total), it still carries **`+68.56%`** L1TEX `op_other` hits, **`+48.20%`** L1TEX `op_other` misses, **`+22.29%`** L2 TEX sectors, and **`+43.68%`** DRAM reads relative to `triangles`. Under the pre-declared v5 ABCCBA policy, `C/A shadowsMs` is **`-2.48%` (`[-3.56%, -1.41%]`)** (`shadowTraceMs -2.95% [-3.03%, -2.86%]`), straddling the `-2.00%` Shadow non-inferiority guard (`decision: "inconclusive"`, `effectAssessment: "uncertain"`, `nextAction: "retain_candidate"`). Per policy, confirmation is not run and `triangles` remains the production default.
- **Evidence boundary:** Pass-interval GPU timestamps (`MaterialBaseline`) and Nsight GPU Trace hardware counters were measured on the fixed `DisplacedPlane` (`2,048` patches / `1` generated BLAS / `0` rejected, `1444x694`, residency frozen at frame 16, `0` VUIDs, byte-exact HDR/depth/shadow). Presentation FPS and multi-instance Zorah-scale displaced scenes are outside this evidence scope.

---

## 2. Production Defaults & Runtime Identity

### 2.1 RenderGraph & Runtime Defaults

All defaults below are verified against [StreamCLASTessellation.h](../Source/Runtime/Render/Streamer/StreamCLASTessellation.h), [StreamLODSettings.h](../Source/Runtime/Render/RenderPass/BuiltinPass/StreamLODSettings.h), and [StreamerSubsystem.cpp](../Source/Runtime/Render/Streamer/StreamerSubsystem.cpp):

| Property Key | C++ Field (`StreamCLASTessellationSettings`) | Default Value | Allowed Values / Range | Status |
| --- | --- | --- | --- | --- |
| `rtTessellation` | `enabled` | `false` | `bool` | Opt-in feature |
| `rtTessellationBuildMode` | `buildMode` | `"triangles"` | `"triangles"`, `"templates"` | **`triangles` retained as default** |
| `rtTessellationTemplateShape` | `templateShape` | `"right"` | `"right"`, `"equilateral"`, `"rightDyadic"`, `"rightCorner"` | Advanced opt-in (template mode only) |
| `rtTessellationInstantiationFlags` | `instantiationFlags` | `"fastTrace"` | `"fastTrace"`, `"none"` | Advanced opt-in (template mode only) |
| `rtTessellationTemplateBounds` | `templateBoundsMode` | `"none"` | `"none"`, `"geometry"` | Opt-in diagnostic/bounds mode |
| `rtTessellationEdgePixels` | `edgePixels` | `8.0` | `[1.0, 256.0]` | Active when `rtTessellation = true` |
| `rtTessellationMaxFactor` | `maxFactor` | `4` | `[1, 8]` | Active when `rtTessellation = true` |
| `rtTessellationMaxSplitDepth` | `maxSplitDepth` | `2` | `[0, 3]` | Active when `rtTessellation = true` |
| `rtTessellationMaxPatches` | `maxPatches` | `16384` | `[1, 1048576]` | Active when `rtTessellation = true` |
| `benchmarkCLASBuildSizes` | `diagnosticBuildSizes` | `false` | `bool` | Diagnostic only; must stay `false` in timing runs |

### 2.2 Runtime Diagnostic Identity Schema

`StreamCLASTessellation::diagnosticIdentity()` ([StreamCLASTessellation.cpp](../Source/Runtime/Render/Streamer/StreamCLASTessellation.cpp#L581-L607)) publishes a JSON object on every streaming profile frame (`VBuffer` `tessellationIdentity`) audited by both `MeasureCLASTemplateShadow.py` and `MeasureCLASShadowCounters.py`:

- **Strategy & flags:** `mode` (`"triangles"` / `"templates"`), `templateShape`, `instantiationFlags`, `templateBoundsMode`, `templateBounds` (`float[6]` or `null`), `boundedTemplatesReady` (`bool`).
- **Template pool & capacity:** `nativeTemplateCount` (`0` for `triangles`, `512` for single-bank `right`/`equilateral`/`rightDyadic`, `1024` for `geometry` bounds, `1536` for 3-bank `rightCorner`), `templateVariantCount` (`0`, `1`, or `3`), `patternCount` (`0` or `512`), `templatePoolGeneration` (monotonic process-local generation for sticky fallback continuity), `templatesReady`, `maxPatches`.
- **Shader & allocation provenance:** `enabled`, `diagnosticBuildSizes`, `module` (`"Features/GPUDriven/StreamCLASTessellation"`), `entry` (`"tessellationMain"`), `spirvSha256`, `templateBytes`, `templateAuxiliaryBytes`, `clasBytes`, `scratchBytes`, `buildInfoStride`.

---

## 3. Nsight Graphics `2026.4.0` GB206 RT Hardware Counter Attribution (AC2)

Captured on 2026-12-14 via [MeasureCLASShadowCounters.py](../Tools/Perf/MeasureCLASShadowCounters.py) using Medium-integrity byte-copy staging ([NsightCaptureStaging.py](../Tools/Perf/NsightCaptureStaging.py), documented in [NsightCaptureRuntimeIntegrity.md](NsightCaptureRuntimeIntegrity.md)):

- **Hardware & toolchain:** NVIDIA GeForce RTX 5060 (`GB206`, `gpc ~2.69 GHz`), driver `621.01`, Nsight Graphics `2026.4.0` (`GPU Trace Profiler`, `Top-Level Triage`, `650` metric columns, `0` counterWarnings), `build-ci` (`RelWithDebInfo`, `O1` shaders, `METALLIC_SLANG_DESCRIPTOR_MODE=mapped`).
- **Strict invariance across all 6 arms:** `verified: true`, `exactOutputsMatch: true` (byte-identical `HDR`, `VBuffer.depth`, `Shadows.shadow`), identical `tessellationCounts = [2048, 1, 0, 0]`, identical `rtcore__rays.sum = 155,451`, identical shadow compute SPIR-V (`rayTracedShadowsMain`), and identical `sdkTrace` single-frame capture (`frame = 24`, `frames = 1`).

### 3.1 `Ray-traced shadows` (`shadowDispatch`) & `CLAS build` Hardware Counters

| Arm (`rtTessellationBuildMode` / shape / flags / bounds) | `shadowDispatch` ms (Δ vs A) | `gpc_cyc` Δ | `rtcore_cyc` % (Δ) | `rt_mio_stall` (Δ) | `rt_long_sb` (Δ) | `l1tex_op_other_hit` (Δ) | `l1tex_op_other_miss` (Δ) | `l2_tex` (Δ) | `dram_rd` (Δ) | `sm_tp` % (Δ) | `clasBuild` ms Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `triangles` (A, baseline) | `0.125117` (`0.00%`) | `337,143` (`0.00%`) | `46.14%` (`0.00%`) | `0.949` (`0.00%`) | `2.429` (`0.00%`) | `38.50M` (`0.00%`) | `8.74M` (`0.00%`) | `18.97M` (`0.00%`) | `2.35M` (`0.00%`) | `68.45%` (`0.00%`) | `0.348192` (`0.00%`) |
| `templates` (C0: `right` / `fastTrace` / `none`) | `0.135965` (`+8.67%`) | `+8.43%` | `56.51%` (`+22.47%`) | `2.708` (`+185.28%`) | `3.180` (`+30.94%`) | `108.28M` (`+181.21%`) | `16.05M` (`+83.58%`) | `26.36M` (`+38.97%`) | `3.87M` (`+64.52%`) | `63.51%` (`-7.21%`) | `-84.17%` |
| `c3_geometryBounds` (`right` / `fastTrace` / `geometry`) | `0.135549` (`+8.34%`) | `+8.22%` | `56.63%` (`+22.72%`) | `2.806` (`+195.71%`) | — | `109.52M` (`+184.44%`) | `15.95M` (`+82.49%`) | `26.25M` (`+38.35%`) | `4.00M` (`+69.87%`) | — | `-84.11%` |
| `c4_rightDyadic` (`rightDyadic` / `fastTrace` / `none`) | `0.151901` (`+21.41%`) | `+23.37%` | `59.59%` (`+29.13%`) | `4.765` (`+402.04%`) | `3.702` (`+52.44%`) | `158.32M` (`+311.16%`) | `17.38M` (`+98.82%`) | `27.50M` (`+44.98%`) | `4.28M` (`+81.80%`) | `55.37%` (`-19.11%`) | — |
| **`c5_rightCorner`** (`rightCorner` / `fastTrace` / `none`) | **`0.126973` (`+1.48%`)** | **`341,341` (`+1.25%`)** | **`49.60%` (`+7.50%`)** | **`1.630` (`+71.73%`)** | **`2.665` (`+9.74%`)** | **`64.90M` (`+68.56%`)** | **`12.96M` (`+48.20%`)** | **`23.20M` (`+22.29%`)** | **`3.38M` (`+43.68%`)** | **`67.65%` (`-1.17%`)** | **`-84.11%`** |
| `c5_rightCorner_none` (`rightCorner` / `none` / `none`) | `0.128093` (`+2.38%`) | `+2.30%` | `49.07%` (`+6.34%`) | `1.292` (`+36.12%`) | `2.676` (`+10.19%`) | `65.45M` (`+69.98%`) | `12.99M` (`+48.63%`) | `23.30M` (`+22.85%`) | `3.47M` (`+47.28%`) | — | `-86.66%` |

### 3.2 Mechanism Conclusions

1. **Confirmed primary mechanism — internal CLAS template BVH traversal & RT/L1TEX/MIO stall:** Across all 6 arms, `shadowDispatch` time tracks `l1tex_op_other_hit`, `rt_mio_stall`, and `rtcore_cyc` monotonically (`triangles < c5_rightCorner < c5_rightCorner_none < c3_geometryBounds ~ templates (C0) << c4_rightDyadic`). Ray count (`155,451`), shader SPIR-V, and `sm_active` (`~52.6%–53.1%`) stay invariant.
2. **Ruled out — per-instance geometry bounds (C3):** Supplying finite `geometry` template bounds changes `shadowDispatch` from `+8.67%` to `+8.34%` and leaves `l1tex_op_other_hit` at `109.52M` (`+184.44%`) and `rt_mio_stall` at `2.806` (`+195.71%`), proving that scene-wide `instantiationBoundingBoxLimit` does not cure internal template BVH overlap.
3. **Ruled out — live CLAS byte footprint alone:** `c5_rightCorner` has the **exact same** live CLAS footprint as C0 (`5,242,880 B`, `2,560 B` per cluster), yet matching the longest-edge corner guide topology cuts `l1tex_op_other_hit` by **`-40.1%`** (`108.28M -> 64.90M`), cuts `rt_mio_stall` by **`-39.8%`** (`2.708 -> 1.630`), and reduces Shadow dispatch overhead from `+8.67%` to `+1.48%`. Conversely, `c4_rightDyadic` shrinks native size (`~3.82 MB`) yet explodes `l1tex_op_other_hit` to `158.32M` (`+311.16%`) and regresses Shadow by `+21.41%`.
4. **Why C5 still incurs residual overhead vs `triangles`:** Even with optimal 3-bank corner-aligned guide selection (`c5_rightCorner`), fixed template hierarchy topology plus `44.8%` larger live CLAS memory (`5.00 MiB` vs `3.45 MiB`) still produces `+68.56%` L1TEX `op_other` hits, `+48.20%` L1TEX `op_other` misses, `+22.29%` L2 TEX sectors, and `+43.68%` DRAM reads relative to direct per-frame triangle CLAS builds.

---

## 4. C5 (`rightCorner`) v5 ABCCBA Evaluation (AC1 & AC4)

Executed on 2026-12-14 via [MeasureCLASTemplateShadow.py](../Tools/Perf/MeasureCLASTemplateShadow.py) (`protocol: clas-template-shadow-ab-v5`, `n = 3` complete 6-process `ABCCBA` discovery blocks = `18` timing + `3` diagnostic independent processes, `0` dropped/merged, RTX 5060 idle `21%` / `4,293 MiB`, `verified: true`, `noiseWarning: false`, within-arm spread `0.00%–1.21%`, byte-exact HDR/depth/shadow on all `21` processes):

### 4.1 Discovery Stage Timing & Pre-Declared Gates

*(Positive `%` gain means faster; negative `%` means regression. CIs are 95% block-level log-ratio intervals across `n = 3` independent `ABCCBA` blocks.)*

| Metric | A: `triangles` (ms) | B: `templates/right` (ms) | C: `templates/rightCorner` (ms) | `B/A` Gain [95% CI] | `C/A` Gain [95% CI] | `C/B` Gain [95% CI] |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `clasMs` | `0.346016` | `0.054176` | `0.054176` | `+84.33%` `[+84.26%, +84.39%]` | **`+84.33%` `[+84.26%, +84.39%]`** | `-0.00%` |
| `tessellationMs` | `3.795632` | `3.503536` | `3.504608` | `+7.72%` `[+7.58%, +7.85%]` | `+7.71%` `[+7.51%, +7.91%]` | `-0.00%` `[-0.08%, +0.07%]` |
| `graphMs` | `5.484520` | `5.207224` | `5.200336` | `+5.00%` `[+4.81%, +5.20%]` | **`+5.11%` `[+4.56%, +5.66%]`** | `+0.11%` `[-0.53%, +0.75%]` |
| **`shadowsMs`** | `0.144688` | `0.157272` | `0.148240` | `-8.68%` `[-8.89%, -8.47%]` | **`-2.48%` `[-3.56%, -1.41%]`** | **`+5.71%` `[+4.87%, +6.54%]`** |
| `shadowTraceMs` | `0.123928` | `0.136296` | `0.127616` | `-10.00%` `[-10.09%, -9.92%]` | `-2.95%` `[-3.03%, -2.86%]` | `+6.41%` `[+6.31%, +6.51%]` |
| `shadowCopyMs` | `0.013872` | `0.013928` | `0.013632` | `-0.37%` | `+1.19%` | `+1.55%` |

- **Gate evaluation (`5` pre-declared gates):**
  - `C/A clasMs >= +50%`: **PASS** (`+84.33%`, lower CI `+84.26%`)
  - `C/B clasMs >= -5%`: **PASS** (`-0.00%`)
  - `C/B shadowsMs > 0%`: **PASS** (`+5.71%`, lower CI `+4.87%`)
  - `C/A graphMs >= -2%`: **PASS** (`+5.11%`, lower CI `+4.56%`)
  - `C/A shadowsMs >= -2%`: **UNCERTAIN / DID NOT PASS** (`-2.48%`, 95% CI `[-3.56%, -1.41%]` straddles `-2.00%` without `pointPass`)
- **Registered v5 verdict:** `decision = "inconclusive"`, `effectAssessment = "uncertain"`, `nextAction = "retain_candidate"` -> default stays **`triangles`**.

### 4.2 Native Live CLAS Size & Persistent Pool Memory (Diagnostic Only)

Measured in the separate diagnostic processes (`benchmarkCLASBuildSizes = true`, `2,048` live CLAS clusters, `0` rejected, `0` template bound fallbacks):

| Arm | Live CLAS Total | Per-Cluster Size (min / med / max) | Native Templates (variants) | Template Storage | Template Auxiliary | Runtime CLAS Arena | Build Scratch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A: `triangles` | `3,620,480 B` (`3.45 MiB`) | `1,536 / 1,792 / 2,176 B` | `0` (`0`) | `0 B` | `0 B` | `71,303,168 B` (`68.00 MiB`) | `1,704,448 B` (`1.63 MiB`) |
| B: `templates/right` | `5,242,880 B` (`5.00 MiB`) | `2,560 / 2,560 / 2,560 B` | `512` (`1`) | `917,535 B` (`896.03 KiB`) | `1,077,696 B` (`1.03 MiB`) | `71,303,168 B` (`68.00 MiB`) | `384 B` |
| C: `templates/rightCorner` | `5,242,880 B` (`5.00 MiB`) | `2,560 / 2,560 / 2,560 B` | `1,536` (`3`) | `2,752,543 B` (`2.63 MiB`) | `2,052,672 B` (`1.96 MiB`) | `71,303,168 B` (`68.00 MiB`) | `384 B` |

---

## 5. Verification Matrix (AC3 & AC5)

Verified on 2026-12-14 against `origin/modernization` (`01005373` + Issue #27 branch `e01bdddb`, `build-ci` `RelWithDebInfo`, RTX 5060 `GB206` driver `621.01`):

- **AC3 CPU unit tests:** `MetallicSceneTests --gtest_filter="StreamCLASTemplateBounds.*"` -> **5/5 PASS** (`174 ms`).
- **AC3 GPU strict synchronization validation (`--tb-validation sync --tb-require-all`):**
  `MetallicRHITestsStreamingRT --tb-run --tb-suite core --tb-filter "*scene_clas_tessellation*:*clas_indirect_triangle_build:*clas_template_patterns" --tb-validation sync --tb-require-all` -> **9/9 PASS in `mapped` AND 9/9 PASS in `native`** (`0` VUIDs, `0` skips), covering `scene_clas_tessellation`, `scene_clas_tessellation_templates`, `scene_clas_tessellation_c1_right_none`, `scene_clas_tessellation_c2_equilateral_fast_trace`, `scene_clas_tessellation_c3_geometry_bounds`, `clas_indirect_triangle_build`, and `clas_template_patterns`.
- **Offline Python tool unit suites (`-B` and `-B -O`):**
  `TestCLASShadowCounters.py` + `TestCLASTemplateShadow.py` + `TestCLASTessellationAB.py` + `TestNsightCaptureStaging.py` -> **80/80 PASS** (`0` skipped).
- **Static & shader module audits:**
  - `python -B Tools/CheckShaderModules.py`: **PASS** (`576 files, 399 modules, 151 implementation units`).
  - `python -B Tools/CheckRepositoryConventions.py --root .`: **PASS**.
  - `python -B Tools/CheckSceneStreamingBoundary.py`: **PASS**.

---

## 6. Known Structural Limits & Revisit Criteria

1. **Per-instance serial count/emit traversal:** `StreamCLASTessellation.slang` traverses patches serially within an instance workgroup (no persistent cross-instance patch queue or hybrid mini-cluster packing), so very large displaced instances remain expensive regardless of CLAS build mode.
2. **Fixed template cluster size & topology:** Instantiated template clusters remain padded to `2,560 B` (`+44.8%` vs per-frame `triangles`) and inherit a static guide-mesh internal BVH structure that cannot adapt to arbitrary per-frame displacement extrema.
3. **Criteria to reconsider `templates` as default:** Only revisit if a future driver/SDK capability (e.g., native template-BVH refit or tighter template cluster packing) or per-patch dynamic bounds eliminates the residual `+68.6%` L1TEX `op_other` hit / `+43.7%` DRAM read gap and passes all 5 pre-declared v5 ABCCBA gates (`C/A shadowsMs >= -2.0%` through 5 confirmation blocks with byte-exact HDR/depth/shadow).

## 7. Reproduction Commands

Keep all generated fixtures, staged runtimes, and captures outside Git (e.g. under `%TEMP%`).

```powershell
# 1. Stage-verified Nsight Graphics 2026.4.0 GB206 RT hardware counter capture (AC2)
E:\metallic\.venv\Scripts\python.exe -B Tools\Perf\MeasureCLASShadowCounters.py prepare `
  --output "$env:TEMP\clas-counters-fixture" `
  --arms triangles,templates,c3_geometryBounds,c4_rightDyadic,c5_rightCorner,c5_rightCorner_none

E:\metallic\.venv\Scripts\python.exe -B Tools\Perf\MeasureCLASShadowCounters.py run `
  --exe E:\metallic\build-ci\tests\MetallicRHITestsMaterial.exe `
  --fixtures "$env:TEMP\clas-counters-fixture" `
  --output "$env:TEMP\clas-counters-evidence" `
  --report-output "$env:TEMP\clas-counters-report"

# 2. C5 (rightCorner) v5 ABCCBA discovery & verification (AC1/AC4)
E:\metallic\.venv\Scripts\python.exe -B Tools\Perf\MeasureCLASTemplateShadow.py prepare `
  --output "$env:TEMP\clas-v5-fixture"

E:\metallic\.venv\Scripts\python.exe -B Tools\Perf\MeasureCLASTemplateShadow.py run `
  --exe E:\metallic\build-ci\tests\MetallicRHITestsMaterial.exe `
  --fixtures "$env:TEMP\clas-v5-fixture" `
  --output "$env:TEMP\clas-v5-evidence"
```
