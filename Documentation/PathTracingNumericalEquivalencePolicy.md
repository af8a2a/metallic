# Path Tracing Numerical Equivalence & 1-ULP Adjudication Policy

- **Status**: Active repository policy (Refs [#53](https://github.com/af8a2a/metallic/issues/53))
- **Applies to**: All path tracing backend, traversal, material-evaluation, shader-compilation, and execution-model changes evaluated via `RHIRendering.material_phase0_baseline` and `Tools/Perf/*.py`
- **Related**: [Experimental Path Tracing Backends](PathTracingExperimentalBackends.md), [Material System M1–M4 Acceptance](MaterialSystemM1M4Acceptance.md), [Material System M8 Ray Execution](MaterialSystemM8RayExecution.md)

## Core Principle

Timing measurements without a passing, predeclared numerical equivalence gate **never** qualify an optimization or backend promotion:

1. **Predeclared thresholds only**: Equivalence bounds are fixed before capturing GPU data and recorded in the sealed experiment metadata (`Prepared.json` / `Identity.json` / `summary.json`). Relaxing thresholds after observing failures is forbidden (`Tools/Perf/PathTraceQueries.py:60-62`, `Tools/Perf/PathTraceTraversal.py:157, 576`).
2. **Diagnostic-only failure mode**: Verification flags such as `--allow-numeric-failure` (`Tools/Perf/PathTraceTraversal.py:588-616`, `Tools/Perf/VkGltfSER.py:412-440`, `Tools/Perf/SimpleBSDFGeneric.py:271-306`, `Tools/Perf/SimpleBSDFGPU.py`) validate archive integrity for post-mortem diagnosis while retaining `correctness_qualified: false` and `status: "numeric_failure"`. They never promote a failing candidate.
3. **Separate timing from qualification**: Correctness runs execute with Vulkan core and synchronization validation enabled (`--rhi-validation`). Performance runs execute in independent, balanced-order processes (`AB/BA`, `OGS/GSO/SOG`, or Williams squares) with validation disabled (`--rhi-no-validation`), and their timings are only eligible for speedup claims if the corresponding correctness gate passes.
4. **SDR previews are non-authoritative**: Tone-mapped PNG captures and diff videos produced by [CompareRenderFrames.py](../Tools/CompareRenderFrames.py) support visual inspection and human review; they never substitute for raw linear HDR (`RGBA32F` / `RGBA16F`) and raw guide byte verification.

## Comparison Tiers and Guide Byte-Equality Rules

| Tier | Scope | Denoiser Guides (7 channels) | Linear HDR Color (final & temporal) | Same-Arm Repeatability (A/A) | Speedup Claim Allowed? |
| --- | --- | --- | --- | --- | --- |
| **Tier A**: Same execution model & same material/integrator model | Compute inline `RayQuery` optimizations, hit/program binning, `RayMaterialQueue`, `splitPrimaryGuides`, `wavefrontPathTrace`, dead-branch cleanup, link-time / module-IR caching | **Mandatory raw byte equality** (`bound = 0`) | `\|A - B\| <= 2e-5 + 2e-5 * \|A\|` (bit-exact expected when arithmetic/reduction order is unchanged) | Mandatory (`raw-byte-exact` guides + strict HDR) | Yes, once correctness passes |
| **Tier B**: Cross execution model, same material/integrator model | Compute `RayQuery` vs Vulkan `rayPipeline`, `TraceRay` vs EXT `SER` (`HitObject`), `mapped` vs `native` descriptor ABI | **Mandatory raw byte equality by default**; non-byte-exact exception requires the formal 1-ULP adjudication procedure below | `\|A - B\| <= 2e-5 + 2e-5 * \|A\|` | Mandatory (`raw-byte-exact` guides + strict HDR) | Only if guides & HDR pass (or an explicit pre-registered Tier B waiver is ratified) |
| **Tier C**: Different material or integrator model | `OpenPBR` vs `vkGltf`, `Standard` vs `OpenPBR` | Descriptive only (not expected to match) | Descriptive only (`different_material_models_equivalent: false`) | Mandatory within each arm | **Never** as an equivalent speedup claim |

### Why Denoiser Guides Default to Mandatory Raw Byte Equality

The seven exported guide outputs (`guideAlbedo`, `guideSpecularAlbedo`, `guideNormalRoughness`, `guideMotion`, `guideLinearDepth`, `guideDepth`, `guideSpecularHitDistance`) feed downstream temporal reprojection, DLSS Ray Reconstruction, and NRD denoising:

- A 1-ULP shift in normalized hardware depth (`guideDepth`, `~1.1920929e-7` near `1.0`) or primary ray direction can cross triangle edges, flip front/back coverage, alter hit/miss classification, or trigger false temporal disocclusion.
- Raw byte comparison (`(lp.parent / filename).read_bytes() == (rp.parent / filename).read_bytes()`) catches `+0.0` vs `-0.0` sign mismatches, NaN payload changes, and storage format mismatches that floating-point equality (`==`) can hide (cf. [MaterialSystemM1M4Acceptance.md](MaterialSystemM1M4Acceptance.md)).
- Consequently, all maintained path-tracing perf verifiers (`Tools/Perf/PathTraceQueries.py:73-75`, `Tools/Perf/PathTraceTraversal.py:408-410, 601`, `Tools/Perf/VkGltfSER.py:249-252, 422`, `Tools/Perf/SimpleBSDFGeneric.py:163-166, 280`, `Tools/Perf/SimpleBSDFGPU.py:302-305`) enforce `raw-byte-exact` guides by default.

## Formal 1-ULP Cross-Execution-Model Adjudication Procedure

When a **Tier B** comparison (for example, compute `RayQuery` vs `rayPipeline`, or `TraceRay` vs EXT `SER`) fails raw guide byte equality or tight HDR checks with small FP32 residuals, follow this exact six-step adjudication flow before making any engineering decision:

1. **Rule out non-determinism and state drift first (A/A control)**:
   - Run at least two independent same-arm A/A processes for both arms with fixed `streamingPrimeFrames`, verified frame-0 environment residency (`environmentTransitions`), and identical execution IDs.
   - If A/A itself differs, stop — the failure is async streaming, unprimed environment loading, uninitialized memory, or race/sync nondeterminism (see [MaterialSystemM1M4Acceptance.md](MaterialSystemM1M4Acceptance.md)), NOT cross-execution-model rounding.
2. **Isolate the first diverging expression**:
   - Freeze accumulation (`samples=1`, fixed `diagnosticSampleFrame`, single bounce / primary stage).
   - Run an execution-stage isolation probe (for example, running inline `RayQuery` inside a `raygeneration` stage, or comparing `guideLinearDepth` vs `guideDepth` before shadow traversal) to separate ray-traversal/payload differences from compiler/driver FP contraction (`Fma` fusion vs split `FMul` + `FAdd`, reciprocal vs division).
   - Verify whether an explicit CPU/shader rounding model reproduces both bit patterns across affected pixels (precedents: `2πu - π` explicit `fma` in `Shaders/Modules/SceneSurface/EnvironmentSampling.slang` and `Shaders/Modules/Lighting/EnvironmentPrefilter.slang`; `guideHardwareDepth` and `guidesCameraDirectionFromPixel` `NoContraction` isolation in `Shaders/Modules/VkGltfPathTracing.slang:271-309, 423-472`).
3. **Classify rounding drift vs semantic bug**:
   - **Genuine bug (never waive)**: Any NaN/Inf, sign flip on normals/motion, alpha/coverage acceptance flip, shadow transmittance error, MIS/PDF mismatch, payload decoding bug, SBT/hit-group mismatch, missing barrier, or error magnitude scaling beyond single-rounding amplification (`> 1-2 ULP` at source site without an identified geometric grazing amplification).
   - **Cross-execution-model FP contraction drift**: Bit-level difference strictly attributable to hardware/compiler FMA contraction or instruction scheduling between execution stages (`compute` vs `raygeneration`, `TraceRay` vs `HitObject`), with identical mathematical formulation.
4. **Fix at the mathematical source whenever feasible**:
   - Prefer portable public Slang / IEEE-754 formulations (e.g., explicit `fma`, unified basis precomputation in `ViewConstants`) that keep production shaders clean and maintainable.
   - Localized `spirv_asm` `NoContraction` guards (as in `Shaders/Modules/VkGltfPathTracing.slang:278-306, 425-467`) are permitted **only** on explicitly experimental shaders while tracking upstream Slang SDK support for public `precise`/`NoContraction` semantics; they must not be copied indiscriminately into production OpenPBR shaders without cost/maintainability sign-off.
5. **Strict conditions for any Tier B non-byte-exact guide waiver**:
   - If a compiler/driver difference cannot be eliminated without unacceptable shader complexity, a Tier B guide waiver may **only** be granted when ALL of the following hold:
     - Exact root-cause instruction/expression is documented and reproduced in an isolated probe.
     - Residual guide error is strictly bounded (e.g., `<= 1 ULP` on `guideDepth` / `guideLinearDepth` with `0` hit/miss topology flips, `0` non-finite values, `0` signed bias, and bounded affected-pixel fraction).
     - Final and temporal HDR still pass `|A - B| <= 2e-5 + 2e-5 * |A|` across static and moving-camera workloads (including frame-96 temporal captures).
     - The waiver scope, exact ULP threshold, and affected channels are ratified in a tracked issue/PR **and encoded into the verifier contract BEFORE the qualifying capture is run**.
6. **Fail-closed default**:
   - Whenever the divergence source is not isolated (for example, the 14 OpenPBR `rayPipeline` equivalence failures where inline `RayQuery` inside raygen still differed without an established driver-codegen root cause), no waiver is permitted. The backend remains `correctness_qualified: false` and cannot be promoted to default.

## Applicability Bounds of `2e-5 + 2e-5 * |ref|` HDR Tolerance

The combined absolute-plus-relative linear HDR gate enforced in `Tools/Perf/PathTraceQueries.py:29, 61, 77`, `Tools/Perf/PathTraceTraversal.py:34`, `Tools/Perf/VkGltfSER.py`, `Tools/Perf/SimpleBSDFGeneric.py`, and `Tools/Perf/SimpleBSDFGPU.py:160, 303` is:

```text
|candidate - reference| <= 2e-5 + 2e-5 * |reference|
```

evaluated component-wise in `float64` over decoded linear RGBA buffers after rejecting any non-finite (`NaN`/`Inf`), truncated, or shape-mismatched readback.

### Valid Domain (Where It Applies)

- **Linear scene-referred HDR color readbacks** (`RGBA32F` or `RGBA16F`, both final frame and temporal `.color` captures) in **Tier A** and **Tier B** comparisons where both arms execute the identical scene, camera sequence, jitter, RNG seed schedule, `samples`, `maxDepth`, `cacheMode`, environment residency, and streaming prime frames.
- **Physical rationale**:
  - The `2e-5` absolute term bounds near-black rounding noise across FP32/FP16 intermediates without accepting visible black-level shifts (well below 1/4 of an 8-bit sRGB step outside the linear toe).
  - The `2e-5 * |reference|` relative term scales proportionally across high-dynamic-range radiance peaks (e.g., sun disks or bright emissives at `10^2–10^5` where FP32 ULP grows with magnitude) while remaining tight enough to expose missing bounces, wrong attenuation, broken MIS weights, or material-parameter mismatches.
- **Stricter subsystem gates take precedence**: When a dedicated regression suite enforces a stricter gate — such as `MaterialSystemM1M4Acceptance.md` bit-exact A/A checks, `MaterialRuntimeTests.cpp` `FeatureComparison.json` relative RMSE `<= 1e-5`, or `RayMaterialTests.cpp` bit-exact fused-vs-queued HDR — that stricter gate governs. Observing zero error under `2e-5 + 2e-5 * |ref|` is reported as an observed result, not silently substituted as a retroactively changed threshold.

### Invalid Domain (Where It Must NOT Be Used)

- **Denoiser guide buffers**: Never apply `2e-5 + 2e-5 * |ref|` to `guideDepth`, `guideLinearDepth`, `guideMotion`, `guideNormalRoughness`, `guideAlbedo`, `guideSpecularAlbedo`, or `guideSpecularHitDistance`. On `[0, 1]` hardware depth or sub-pixel motion vectors, `2e-5` is orders of magnitude wider than 1 ULP and hides real geometric/reprojection bugs.
- **Non-finite or malformed outputs**: `NaN`, `±Inf`, truncated byte counts, wrong pixel formats, or mismatched dimensions fail unconditionally before tolerance evaluation.
- **Tone-mapped SDR images**: Never substitute 8-bit sRGB/PNG tolerances or `CompareRenderFrames.py` preview diffs for linear HDR verification.
- **Different material/integrator models (Tier C)** or **mismatched sampling/residency states**: Different BSDF models (`OpenPBR` vs `vkGltf`), different SPP/seed schedules, or unprimed async streaming/environment loads cannot be "verified" by this tolerance or by loosening it.
- **Performance metrics**: GPU pass timestamps, native PSO creation times, and Slang compile times use separate independent-process statistical contracts (paired block medians, ranges, and confidence intervals where applicable), never pixel tolerances.
