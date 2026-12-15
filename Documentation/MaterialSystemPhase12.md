# Material System Phase 12 — Production Scheduling Observation & Wavefront A/B Decision

- **Issue**: [#45](https://github.com/af8a2a/metallic/issues/45)
- **Status**: **Phase 12 收口 — 否决全屏 Packed Closure Buffer 默认转正；生产 Deferred 保留 `mode=fused` + 只读调度观测；Path Tracing `wavefrontPathTrace` 保留为显式实验（默认 `false`）**
- **Roadmap**: [MaterialSystemRoadmap.md](MaterialSystemRoadmap.md#m5-存储与调度决策表)
- **Related**: [MaterialSystemM4SceneClosure.md](MaterialSystemM4SceneClosure.md) | [MaterialSystemM5MaterialGraph.md](MaterialSystemM5MaterialGraph.md) | [MaterialSystemM8RayExecution.md](MaterialSystemM8RayExecution.md) | [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md)

## 1. Executive Decision & Phase 11 Payload Budget Context

Phase 11 established logical `MaterialProgram -> ClosureFamily` grouping (`Source/Runtime/Material/MaterialClosureClassification.h`) while keeping production VisibilityBuffer Deferred on `mode=fused`. An isolated split-buffer prototype showed that storing a **96-byte packed closure payload** per screen pixel requires **48.0 MiB** of closure payload plus **2.125 MiB** of metadata (**50.125 MiB** extra memory at `1024x512`, scaling to `~199 MiB` at `1920x1080` and `~795 MiB` at `3840x2160`), which did not justify replacing fused Deferred shading by default.

Phase 12 closes the scheduling decision gap with reproducible RTX 5060 evidence (`Tools/Perf/MaterialSchedulingObservation.py`, zero changes to production rendering defaults):

1. **Deferred production keeps `mode=fused` + read-only scheduling observation**: Across 4 shipped production scenes (`1/1` to `12/2` program/family ratios), unique Material SPIR-V stays within `1.78–7.21 MiB` (`1,862,720–7,561,608 B`, below the `16 MiB` split-review bar) and CPU recording stays within `0.056–0.109 ms`. Cold empty-cache PSO replay totals reach `8.48–16.15 s`, which is addressed by Vulkan pipeline caches and persistent Slang module IR caching ([PathTracingShaderEncapsulation.md](PathTracingShaderEncapsulation.md)), not by introducing a `96 B/px` full-screen packed closure buffer.
2. **Path Tracing keeps `wavefrontPathTrace = false` as default**: Equal-workload A/B testing (`wavefrontPathTrace: false` vs `true`) confirms that GPU deltas far exceed inter-process noise — delivering `-15.53%` to `-57.20%` GPU pass reductions on heavy secondary-bounce workloads (`Opaque1`, `Mixed1`, `SubstanceShowcasePT`), **but** failing strict HDR equivalence on `ABeautifulGame` (`maxHdrErr = 6.63e-5 > 2e-5`), regressing `ABeautifulGame` GPU pass time by **`+17.05%`**, and increasing per-frame CPU recording/submission time by **`12x–24x`** (`0.02–0.03 ms -> 0.25–0.51 ms`). `wavefrontPathTrace` therefore stays opt-in experimental alongside M8 `rayMaterialQueue` ([MaterialSystemM8RayExecution.md](MaterialSystemM8RayExecution.md)).

## 2. Test Environment & Methodology

- **GPU / Build**: NVIDIA GeForce RTX 5060 (idle `5%` SM utilization during A/B), `E:\metallic\build-ci` (`RelWithDebInfo`, Windows x64 MSVC 14.52), `METALLIC_SLANG_DESCRIPTOR_MODE=mapped`, `--rhi-bindless`.
- **Harness**: `Tools/Perf/MaterialSchedulingObservation.py` (`protocol = metallic-material-scheduling-observation-v1`, offline tests in `tests/perf/TestMaterialSchedulingObservation.py` 4/4 PASS under `-B` and `-B -O`).
- **Deferred observation (`observe --runs 2`)**: 2 consecutive independent `MetallicRHITestsMaterial.exe` processes (`--rhi-no-validation`, `512x512`, `16` warmup + `32` timed frames) per scene across 4 shipped production LookDev scenes with complete `.metallic_scene.json` sidecars (`OpenPBRDefault`, `ClothShowcase`, `ClearcoatShowcase`, `SubstanceShowcase`), exporting per-case `VisibilityBufferDeferred` compute recipes and replaying every unique material PSO through `MetallicShaderPipelineBench.exe --iterations 1 --pipeline-cache empty --debug-mode disabled` (`METALLIC_VK_INTERNAL_PIPELINE_CACHE=disabled`).
- **Wavefront A/B (`wavefront-ab --blocks 3`)**: Fixed `samples=1`, `maxDepth=12`, `exportDenoiserGuides=true`, `cacheMode="off"`. Correctness runs first with `--rhi-validation` (`4` warmup + `4` timed frames, `0` VUIDs; checks bit-exactness, `2e-5 + 2e-5 * |ref|` HDR, and 7 raw-byte-exact denoiser guides); timing runs `3` balanced `AB/BA/AB` blocks (`--rhi-no-validation`, `512x512`, `16` warmup + `32` timed frames), capturing GPU pass/graph medians and summed CPU recording/submission times (`Path trace shading` vs all 5 `Wavefront *` scopes).

## 3. AC1 — Production Scene `[MaterialClosureClassification]` Logs

Exact runtime classification lines captured from `ScenePathTracePass::updateMaterialProgramBins()` (`Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp:1023`) across all 4 production scenes (100% identical across consecutive processes `run 0` and `run 1`):

```text
OpenPBRDefault    : [MaterialClosureClassification] generation=1 programs=1 families=1 backgroundPrograms=1 mode=fused
ClothShowcase     : [MaterialClosureClassification] generation=1 programs=9 families=3 backgroundPrograms=1 mode=fused
ClearcoatShowcase : [MaterialClosureClassification] generation=1 programs=9 families=2 backgroundPrograms=1 mode=fused
SubstanceShowcase : [MaterialClosureClassification] generation=1 programs=12 families=2 backgroundPrograms=1 mode=fused
```

## 4. AC2 — Read-Only Deferred Scheduling Observation Report (2 Consecutive Processes)

All 4 scenes passed `verify` with **`exactMetadataAndHdrMatch = true`** across consecutive independent processes (`programs`, `families`, `backgroundPrograms`, `mode`, `materialPsoCount`, `uniqueSpirvCount`, `uniqueSpirvBytes`, `totalPsoSpirvBytes`, and `hdrSha256` matched identically between `run 0` and `run 1`).

### Summary Table (2-Process Repeatability)

| Scene | Programs / Families (Ratio) | Material PSOs (Unique SPV) | Unique / Total SPV (Bytes) | Max Program SPV (Bytes) | Cold Empty-Cache PSO Create Med (ms, spread) | Material Pass GPU Med (ms, spread) | Graph Share | Material Pass CPU Med (ms) | HDR SHA-256 Prefix | M5 Triggers Fired |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `OpenPBRDefault` | `1 / 1` (`1.0x`) | `8` (`5`) | `1,862,720` / `3,296,300` | `477,860` | `8,476.13` (`1.11%`) | `0.0996` (`0.35%`) | `27.0%` | `0.0560` | `aa614c4b` | `psoCreateTotalMs` |
| `ClothShowcase` | `9 / 3` (`3.0x`) | `16` (`13`) | `5,640,668` / `7,074,248` | `492,428` | `13,786.43` (`1.35%`) | `1.3755` (`1.27%`) | `69.9%` | `0.0940` | `bd227e60` | `psoCreateTotalMs` |
| `ClearcoatShowcase` | `9 / 2` (`4.5x`) | `16` (`13`) | `5,788,376` / `7,221,956` | `493,612` | `14,234.96` (`0.96%`) | `1.7952` (`20.35%`*) | `73.9%` | `0.0904` | `a5876adc` | `ratio`, `psoCreateTotalMs` |
| `SubstanceShowcase` | `12 / 2` (`6.0x`) | `20` (`17`) | `7,561,608` / `8,995,188` | `493,876` | `16,151.53` (`0.22%`) | `4.8939` (`0.19%`) | `84.9%` | `0.1093` | `4de59703` | `ratio`, `psoCreateTotalMs`, `matPassGpuAndShare` |

\* *Per-process transparency*: `ClearcoatShowcase` showed `20.35%` inter-process GPU spread (`1.9778 ms` on `run 0` vs `1.6125 ms` on `run 1`; `Deferred shading` `1.9365` vs `1.5709 ms`, `graph` `2.6165` vs `2.2317 ms`) while classification GPU (`0.0372` vs `0.0375 ms`), PSO creation (`0.96%` spread), SPIR-V bytes, and HDR SHA-256 (`a5876adc...`) were tight/exact. No sample was dropped.

### Per-Run Breakdown (`run 0` / `run 1`)

| Scene | Run | Cold PSO Create (ms) | Material Classification GPU (ms) | Deferred Shading GPU (ms) | Deferred Node GPU (ms) | Graph GPU (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `OpenPBRDefault` | `0` / `1` | `8,523.14` / `8,429.11` | `0.0161` / `0.0143` | `0.0798` / `0.0800` | `0.0997` / `0.0994` | `0.3695` / `0.3672` |
| `ClothShowcase` | `0` / `1` | `13,879.33` / `13,693.53` | `0.0355` / `0.0355` | `1.3429` / `1.3254` | `1.3842` / `1.3668` | `1.9672` / `1.9682` |
| `ClearcoatShowcase` | `0` / `1` | `14,303.08` / `14,166.84` | `0.0372` / `0.0375` | `1.9365` / `1.5709` | `1.9778` / `1.6125` | `2.6165` / `2.2317` |
| `SubstanceShowcase` | `0` / `1` | `16,168.94` / `16,134.12` | `0.0416` / `0.0416` | `4.8523` / `4.8420` | `4.8985` / `4.8893` | `5.7717` / `5.7622` |

### Machine-Checkable M5 Split-Review Thresholds (`M5_TRIGGER_THRESHOLDS`)

| Metric | Threshold | Phase 12 Observed Max (Scene) | Interpretation |
| --- | ---: | ---: | --- |
| Packed closure payload budget | `<= 96 B/px` (`48.0 MiB` payload / `50.125 MiB` total @ `1024x512`) | Phase 11 measured (`48.0 / 50.125 MiB`) | Hard VRAM/bandwidth ceiling preventing default split promotion |
| `minProgramsForSplitReview` | `>= 16` programs | `12` (`SubstanceShowcase`) | Not exceeded in current shipped scenes |
| `minProgramToFamilyRatio` | `>= 4.0` | `6.0` (`SubstanceShowcase`), `4.5` (`ClearcoatShowcase`) | Fired — confirms multi-program-to-few-family fan-in exists |
| `minMaterialSpirvBytes` | `>= 16 MiB` (`16,777,216 B`) | `7.21 MiB` (`7,561,608 B`, `SubstanceShowcase`) | Not exceeded (less than half of ceiling) |
| `minPsoCreateTotalMs` | `>= 5,000 ms` (cold empty cache) | `16,151.53 ms` (`SubstanceShowcase`) | Fired — cold PSO build is significant; mitigated by pipeline cache + Slang IR cache (PR #131), not packed closure buffer |
| `minMaterialPassGpuMs` & `Share` | `>= 2.0 ms` AND `>= 50%` | `4.8939 ms` & `84.9%` (`SubstanceShowcase`) | Fired — future optimization focus is per-program shader/lobe efficiency and cache warmup, not full-screen `96 B/px` closure buffering |

## 5. AC3 — Equal-Workload `wavefrontPathTrace` vs Fused Path Tracing A/B

Measured on RTX 5060 (idle `5%`, `samples=1`, `maxDepth=12`, `exportDenoiserGuides=true`, `cacheMode="off"`, `3` balanced `AB/BA/AB` blocks, `0` VUIDs under `--rhi-validation`):

| Workload | Bit-Exact / Strict HDR | 7 Guides Byte-Exact | Max HDR Abs Err | Fused -> Wavefront GPU Pass (ms) | Paired GPU Δ (min..max) | Spread A / B | Graph GPU Δ | Fused -> Wavefront CPU Submit (ms, Δ) | Verdict |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `Opaque1` | `True` / `True` | `7 / 7` | `0.0` | `3.836 -> 2.806` | **`-26.86%`** (`-27.24..-26.85%`) | `0.69% / 0.19%` | `-26.64%` | `0.0214 -> 0.4700` (`+2,096%`) | `adopt_candidate` (workload-local) |
| `Mixed1` | `False` / `True` | `7 / 7` | `6.34e-7` | `14.738 -> 6.308` | **`-57.20%`** (`-57.74..-56.97%`) | `1.56% / 0.26%` | `-57.18%` | `0.0313 -> 0.5113` (`+1,522%`) | `qualified_within_tolerance_speedup` |
| `ABeautifulGame` | `False` / **`False`** | `7 / 7` | **`6.63e-5`** | `1.650 -> 1.928` | **`+17.05%`** (`+16.67..+17.09%`) | `0.22% / 0.30%` | `+16.79%` | `0.0206 -> 0.4984` (`+2,301%`) | **`unqualified_correctness_failure`** |
| `SubstanceShowcasePT` | `True` / `True` | `7 / 7` | `0.0` | `2.283 -> 1.931` | **`-15.53%`** (`-15.83..-15.11%`) | `0.60% / 0.38%` | `-14.93%` | `0.0206 -> 0.2523` (`+1,082%`) | `adopt_candidate` (workload-local) |

### Noise & Promotion Verdict

- **Do GPU changes exceed measurement noise?** **Yes, decisively on all 4 workloads.** Inter-process spreads were `0.19%–1.56%` while all 3 paired blocks agreed on sign with magnitudes from `15.53%` to `57.20%`.
- **Why `wavefrontPathTrace` is NOT promoted to default**:
  1. **Unqualified HDR divergence on `ABeautifulGame`**: Final HDR reached `maxHdrErr = 6.63e-5`, violating the predeclared `2e-5 + 2e-5 * |ref|` Tier A/B HDR gate ([PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md)). Under repository policy, any workload failing correctness disqualifies default promotion regardless of speedups on other scenes.
  2. **Regression on lighter/diverse scenes**: On `ABeautifulGame`, multi-bounce wavefront queue overhead caused a **`+17.05%` GPU pass regression** (`1.650 -> 1.928 ms`) alongside **`+2,301%` (`+0.478 ms`) CPU command-recording overhead** (`0.0206 -> 0.4984 ms`) from recording per-bounce `Wavefront reset / intersect / shade` dispatches.
- **Reopen Criteria for `wavefrontPathTrace` Default Promotion**:
  1. Isolate and fix the `ABeautifulGame` `6.63e-5` HDR divergence so all 4 workloads pass `<= 2e-5 + 2e-5 * |ref|` (ideally bit-exact) with 7/7 raw-byte-exact guides and `0` VUIDs.
  2. Reduce per-bounce dispatch/CPU recording overhead (e.g., adaptive bounce cap or indirect multi-bounce work graph / DGC) so `ABeautifulGame`-class scenes do not regress GPU pass time (`<= 0%`) or add `> 0.15 ms` CPU submission overhead.

## 6. Reproduction & Verification

```powershell
# Offline CI-safe unit tests (no GPU required)
python -B tests/perf/TestMaterialSchedulingObservation.py -v
python -B -O tests/perf/TestMaterialSchedulingObservation.py -v

# Live GPU reproduction (into a temporary directory outside source control)
python -B Tools/Perf/MaterialSchedulingObservation.py prepare --output <tmp>\m5-prep
python -B Tools/Perf/MaterialSchedulingObservation.py observe `
  --prepared <tmp>\m5-prep `
  --rhi-exe E:\metallic\build-ci\bin\MetallicRHITestsMaterial.exe `
  --bench-exe E:\metallic\build-ci\bin\MetallicShaderPipelineBench.exe `
  --output <tmp>\m5-observe --runs 2
python -B Tools/Perf/MaterialSchedulingObservation.py wavefront-ab `
  --prepared <tmp>\m5-prep `
  --rhi-exe E:\metallic\build-ci\bin\MetallicRHITestsMaterial.exe `
  --output <tmp>\m5-wavefront --blocks 3
python -B Tools/Perf/MaterialSchedulingObservation.py verify <tmp>\m5-observe
python -B Tools/Perf/MaterialSchedulingObservation.py verify <tmp>\m5-wavefront
```
