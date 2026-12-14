# Experimental Path Tracing Backends — Status Registry & Decisions

- **Issue**: [#53](https://github.com/af8a2a/metallic/issues/53) (Slice 1: governance, status banners, RT pipeline decision, pre-`HitObject` invalidation, and formal numerical equivalence policy)
- **Numerical Equivalence Policy**: [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md)
- **Production Default**: `traversalBackend = "rayQuery"`, `bsdf = "standard"` (production PBR path tracing uses `"openpbr"`), `shaderExecutionReorder = false`, `splitPrimaryGuides = false`, `rayMaterialQueue = false` (`Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp:314-320`, `ScenePathTracePassInternal.h:785, 818-834`, `ScenePathTracePass.cpp:49, 53`).

## Executive Status Table

> [!IMPORTANT]
> Commit `cd88676e` pruned historical unverified prose docs while leaving all live experimental shader/C++ entry points and `Tools/Perf/*.py` harnesses in the repository. This registry and the five indexed status docs establish the authoritative status, live code provenance, stale-data invalidation, and promote/reopen gates for every experimental path tracing backend.

| Experiment | Live Entry / Toggle (`fa670e88`) | Default | Status | Current Qualification | Historical Numbers Status | Dedicated Doc |
| --- | --- | --- | --- | --- | --- | --- |
| **1. RT pipeline (`rayPipeline`)** | `traversalBackend: "rayPipeline"` (`ScenePathTracePassSetup.cpp:317, 770-790`, `ShaderRequests.h:476-516`, `OpenPBRRayPipeline*.slang`) | `false` (`"rayQuery"`) | **关闭默认晋升 / 仅临时保留为诊断与 SER 载体（计划在 SER 收敛后评估整体退役）** | **Failed** — 14/14 OpenPBR equivalence failures; `~2.0x–2.3x` slower GPU shading than compute `RayQuery` | 2026-10-17 historical baseline (RTX 5070 Ti / 617.42) | [PathTraceTraversal.md](PathTraceTraversal.md) |
| **2. EXT SER (`shaderExecutionReorder`)** | `shaderExecutionReorder: true` (`ScenePathTracePassSetup.cpp:319, 772-775`, `ShaderRequests.h:454-456`, `ExperimentalRayTraversal.slang:46-52`) | `false` | **保留为可选诊断（待 Slice 2 同周期阴影 SER 配对 A/B 裁决保留或删除）** | **Unqualified for perf** — public `HitObject` API passed 24 correctness processes (2026-10-17), but has **zero** post-migration compile/PSO/GPU timing runs and **zero** same-cycle shadow-SER ABBA | **已失效 (Invalidated)** — all pre-`5e68787c` (fused-SER) compile/PSO/GPU tables are invalid for current public-API `HitObject` code | [PathTraceTraversal.md](PathTraceTraversal.md), [SimpleBSDF.md](SimpleBSDF.md) |
| **3. vkGltf BSDF (`bsdf: "vkGltf"`)** | `bsdf: "vkGltf"` (`ScenePathTracePassInternal.h:825`, `ScenePathTracePassSetup.cpp:315, 773-780`, `VkGltfPathTracing.slang`, `VkGltfRayPipeline*.slang`) | `false` (`"standard"`) | **保留为可选诊断 / 关闭 OpenPBR 替代路线** | **Tier C (distinct model)** — `debugView=final` only, no Fiber/custom Value IR/custom closures; never an equivalent OpenPBR speedup | 2026-10-17 descriptive only; SER column **已失效** | [PathTraceTraversal.md](PathTraceTraversal.md) |
| **4. SimpleBSDF generics (`bsdf: "simple"`)** | `bsdf: "simple"` (`ScenePathTracePassInternal.h:829`, `ShaderRequests.h:462-470` `METALLIC_SIMPLE_BSDF=1`, `SimpleBSDF.slang`) | `false` (`"standard"`) | **关闭默认晋升 / 仅保留为诊断对照** | **Inconclusive wrapper** — SER-off wrapper contrast byte-identical on correctness but noisy/mixed on GPU; SER-on timings used retired fused SER | Pre-`5e68787c` SER-on GPU & compile/PSO tables **已失效 (Invalidated)** | [SimpleBSDF.md](SimpleBSDF.md) |
| **5. `splitPrimaryGuides`** | `splitPrimaryGuides: true` (`ScenePathTracePass.cpp:53, 541, 971`, `ScenePathTracePassSetup.cpp:699-708`, `OpenPBRPrimaryGuides.slang`, `OpenPBRPathContinuation.slang`, `OpenPBRPrimaryHit.slang`) | `false` | **保留为可选诊断 / 尚未满足默认转正条件** | **Upgraded in `9a98dacb` (unmeasured post-upgrade)** — shrunk from `100 B/px` to `32 B/active-hit` + wave-ballot sky-miss compaction + buffer pooling + SHaRC (`cacheMode=off\|sharc`), but no post-`9a98dacb` GPU/PSO A/B exists yet | 2026-10-16 numbers (`-14.0%` native max, `+35.9%` Sky) **已过时 (Superseded by `9a98dacb`)** | [OpenPBRPrimaryGuidesSplit.md](OpenPBRPrimaryGuidesSplit.md) |
| **6. Material backend Type overlay** *(off-tree harness)* | `Tools/Perf/PathTraceBackendOverlay.py` (never merged into production shaders) | Off-tree | **关闭并拒绝进入生产源码** | **Rejected for runtime** — `-16.31%` native create vs `+13.70%` Mixed dispatch regression; linking saved only 19 instructions / 160 B | 2026-10-13 historical evidence; superseded by `f87081ff` (PR #131) | [PathTracingMaterialBackendExperiment.md](PathTracingMaterialBackendExperiment.md) |
| **7. Link-time specialization (O1 constants/types)** *(historical probe)* | `Tools/Perf/ValidateSlangLinkTimeSpecialization.py` | Off-tree | **关闭（仅保留历史结论；基础架构已独立落地）** | **No O1 DCE win** — static and link-time outputs match after `--compact-ids` | 2026-10-12/13 historical evidence; superseded by `ShaderDeadBranchCleanup.md` & PR #131 | [PathTracingLinkTimeSpecialization.md](PathTracingLinkTimeSpecialization.md) |

## Explicit RT Pipeline Decision (AC2)

**Decision**: Close `traversalBackend: "rayPipeline"` for default promotion and as an OpenPBR production replacement. Retain it strictly as a non-default diagnostic carrier ONLY until Issue #53 Slice 2 completes the same-cycle shadow-SER vs full-SER paired A/B (`vkGltf` / `SimpleBSDF`). If Slice 2 does not demonstrate a qualified net GPU win for SER, retire and delete `traversalBackend: "rayPipeline"` together with `vkGltf` / `SimpleBSDF` / EXT SER in a follow-up cleanup PR.

### Basis for Closing OpenPBR RT Pipeline

1. **Unresolved 14/14 equivalence failure**: On RTX 5070 Ti / driver 617.42, all 14 OpenPBR configurations failed the strict HDR/guide equivalence gate. An isolation probe running inline `RayQuery` inside `raygeneration` still diverged from compute `RayQuery`, showing that `TraceRay`/payload is not required and the divergence originates in driver raygen-vs-compute FP contraction/codegen. Under [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md), unisolated divergences fail closed.
2. **Consistent 2x GPU regression**: At `512x512`, OpenPBR RT shading was slower than compute `RayQuery` in every paired sample (`Opaque1`: `14.96` vs `7.48 ms`, `Mixed1`: `68.78` vs `33.45 ms`, `ABeautifulGame`: `4.58` vs `1.99 ms`), and general-guides native PSO creation was slower (`56.37 s` vs `46.37 s`, excluding SBT upload and 4-stage frontend compilation).
3. **Incompatible with production architecture**: `ScenePathTracePassSetup.cpp:782-788` explicitly excludes `rayPipeline` from SHaRC radiance caching, `splitPrimaryGuides`, `wavefrontPathTrace`, and M8 `rayMaterialQueue`.

### Retained Production Alternative

Production path tracing standardizes on **Compute + Inline `RayQuery` + CLAS** (`traversalBackend: "rayQuery"`):

- **Root transport & feedback**: `InlinePush` + trusted `SceneResourceParameters` packet (`Source/Runtime/Render/Core/PathTraceShaderPolicy.h:14-27`).
- **Radiance caching**: SHaRC (`cacheMode: "sharc"`).
- **Secondary-hit material sorting**: M8 `RayMaterialQueue` (`rayMaterialQueue`, [MaterialSystemM8RayExecution.md](MaterialSystemM8RayExecution.md)) with bit-exact HDR parity against fused OpenPBR/Slab and explicit overflow/stale-generation diagnostics, alongside opt-in R4-B `wavefrontPathTrace` (`23aa8866`).
- **Cold-start compile/PSO mitigation**: Persistent Slang module IR cache (`MTLIR001`) + explicit link-time providers (`f87081ff` / PR #131, [PathTracingShaderEncapsulation.md](PathTracingShaderEncapsulation.md)) and Vulkan pipeline caches, rather than splitting OpenPBR across a 4-stage RT pipeline.

## Slice 2 Pending Execution Plan (AC3 & Public-API `HitObject` Timings)

> [!NOTE]
> Slice 1 (`Refs #53.`) intentionally does **not** claim GPU timing results or edit `ScenePathTracePass*` (avoiding collision with in-flight `#29` / PR #136). Slice 2 will close Issue #53 once GPU paired A/B evidence is collected on current `origin/modernization`.

1. **Same-cycle shadow-SER vs full-SER paired A/B (AC3)**:
   - Expose an explicit diagnostic toggle splitting main-path SER (`Shaders/Modules/VkGltfPathTracing.slang:354`) from ordered transparent shadow-ray SER (`Shaders/Modules/VkGltfPathTracing.slang:194`), routed through `Shaders/Modules/ExperimentalRayTraversal.slang:33-55` and `ShaderRequests.h:437-470`.
   - Execute `>=3` independent processes per arm in **ABBA** (or balanced 4-block `AB/BA/AB/BA`) order within a **single uninterrupted measurement cycle** comparing:
     - `A`: `vkGltf` RT SER off
     - `B`: `vkGltf` RT full SER (main + shadow)
     - `C`: `vkGltf` RT main-only SER (no shadow SER)
   - Enforce Tier B correctness (`2e-5 + 2e-5 * |ref|` HDR + raw-byte-exact 7 guides + same-arm A/A repeatability) with `--rhi-validation` before timing with `--rhi-no-validation`.
   - **Decision rule**: If main-only SER beats full SER cleanly without breaking equivalence, remove shadow SER; if neither full SER nor main-only SER beats SER-off across the workload suite (`Opaque1`, `Mixed4`, `ABeautifulGame`), retire EXT SER (and trigger full `rayPipeline`/`vkGltf`/`SimpleBSDF` retirement evaluation).
2. **Public-API `HitObject` compile + native PSO + GPU rerun (AC4)**:
   - Using current public Slang API (`HitObject::TraceRay` / `ReorderThread` / `HitObject::Invoke`, `Shaders/Modules/ExperimentalRayTraversal.slang:47-49`), capture fresh 4-stage `slangc` compile times, `vkCreateRayTracingPipelinesKHR` native PSO times (empty app cache, controllable driver cache disabled), and ordinary GPU pass timings, replacing the invalidated pre-`5e68787c` numbers.

## Static Drift Guard

Run the automated convention & status audit to verify default-off code invariants, public `HitObject` SER usage, verifier tolerance constants, and documentation link/banner integrity:

```powershell
python -B Tools/Perf/CheckPathTraceExperimentalBackends.py
python -B tests/perf/TestPathTraceExperimentalBackends.py
```
