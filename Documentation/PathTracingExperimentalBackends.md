# Experimental Path Tracing Backends — Status Registry & Decisions

- **Issue**: [#53](https://github.com/af8a2a/metallic/issues/53) (Slices 1 & 2 complete — AC1–AC5 closed with RTX 5060 same-cycle shadow-SER ABBA and public `HitObject` compile/PSO/GPU evidence)
- **Numerical Equivalence Policy**: [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md)
- **Production Default**: `traversalBackend = "rayQuery"`, `bsdf = "standard"` (production PBR path tracing uses `"openpbr"`), `shaderExecutionReorder = false`, `shaderExecutionReorderShadow = true` (active only when `shaderExecutionReorder = true`), `splitPrimaryGuides = false`, `wavefrontPathTrace = false`, `rayMaterialQueue = false` ([`PathTracePlan::parse`](../Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp)).

## Executive Status Table

> [!IMPORTANT]
> Commit `cd88676e` pruned historical unverified prose docs while leaving all live experimental shader/C++ entry points and `Tools/Perf/*.py` harnesses in the repository. This registry and the five indexed status docs establish the authoritative status, live code provenance, stale-data invalidation, fresh 2026-12-14 public-`HitObject` measurements, and promote/reopen gates for every experimental path tracing backend.

| Experiment | Live Entry / Toggle (`origin/modernization`) | Default | Status | Current Qualification | Measurements Status | Dedicated Doc |
| --- | --- | --- | --- | --- | --- | --- |
| **1. RT pipeline (`rayPipeline`)** | `traversalBackend: "rayPipeline"` (`PathTracePlan::parse`, `ShaderRequests.h:479-519`, `OpenPBRRayPipeline*.slang`) | `false` (`"rayQuery"`) | **关闭默认晋升（OpenPBR 不采纳）；仅保留为 `vkGltf`/`SimpleBSDF` + EXT SER 的可选实验载体** | **Failed for OpenPBR** — 14/14 OpenPBR equivalence failures; `~2.0x–2.3x` slower GPU shading than compute `RayQuery` | 2026-10-17 OpenPBR RT baseline (RTX 5070 Ti / 617.42) | [PathTraceTraversal.md](PathTraceTraversal.md) |
| **2. EXT SER (`shaderExecutionReorder`, `shaderExecutionReorderShadow`)** | `shaderExecutionReorder: true`, `shaderExecutionReorderShadow: true\|false` (`PathTracePlan::Options::rayPipelineRequest`, `ShaderRequests.h:437-473`, `ExperimentalRayTraversal.slang:46-79`) | `false` (`shadow = true`) | **保留为可选诊断（不取消 shadow SER 默认；`shaderExecutionReorderShadow=false` 保留为显式对照开关）** | **Qualified on `vkGltf`/`SimpleBSDF` (Tier B/C)** — 36/36 validation runs 100% raw-byte-exact (0 VUIDs); `Full` SER beats `Off` by **`-39.1%` to `-67.2%`** across all 3 scenes (`MainOnly` regresses `Mixed4` by `+30.85%` vs `Full`) | Pre-`5e68787c` fused-SER tables **已失效 (Invalidated)**; **replaced by 2026-12-14 RTX 5060 public-`HitObject` tables below** | [PathTraceTraversal.md](PathTraceTraversal.md), [SimpleBSDF.md](SimpleBSDF.md) |
| **3. vkGltf BSDF (`bsdf: "vkGltf"`)** | `bsdf: "vkGltf"` (`PathTracePlan::readBsdf`, `PathTracePlan::parse`, `VkGltfPathTracing.slang`, `VkGltfRayPipeline*.slang`) | `false` (`"standard"`) | **保留为可选诊断 / 关闭 OpenPBR 替代路线** | **Tier C (distinct model)** — `debugView=final` only, no Fiber/custom Value IR/custom closures; never an equivalent OpenPBR speedup | 2026-12-14 RTX 5060 public-`HitObject` compile/PSO/GPU tables active; pre-`5e68787c` SER column **已失效** | [PathTraceTraversal.md](PathTraceTraversal.md) |
| **4. SimpleBSDF generics (`bsdf: "simple"`)** | `bsdf: "simple"` (`PathTracePlan::readBsdf`, `ShaderRequests.h:465-473` `METALLIC_SIMPLE_BSDF=1`, `SimpleBSDF.slang`) | `false` (`"standard"`) | **关闭默认晋升 / 保留为可选诊断对照** | **Byte-exact wrapper on public `HitObject`** — 18/18 validation runs 100% raw-byte-exact (0 VUIDs), `+1.6–2.8%` compile overhead, near-identical native PSO (`-0.4% to -1.9%` vs `vkGltf`) | Pre-`5e68787c` fused-SER tables **已失效 (Invalidated)**; **replaced by 2026-12-14 RTX 5060 compile/PSO tables below** | [SimpleBSDF.md](SimpleBSDF.md) |
| **5. `splitPrimaryGuides`** | `splitPrimaryGuides: true` (`PathTracePlan::parse`, `ScenePathTracePass::appendSplitPrimaryStages`, `OpenPBRPrimaryGuides.slang`, `OpenPBRPathContinuation.slang`, `OpenPBRPrimaryHit.slang`) | `false` | **保留为可选诊断 / 尚未满足默认转正条件** | **Upgraded in `9a98dacb` (unmeasured post-upgrade)** — shrunk from `100 B/px` to `32 B/active-hit` + wave-ballot sky-miss compaction + buffer pooling + SHaRC (`cacheMode=off\|sharc`), but no post-`9a98dacb` GPU/PSO A/B exists yet | 2026-10-16 numbers (`-14.0%` native max, `+35.9%` Sky) **已过时 (Superseded by `9a98dacb`)** | [OpenPBRPrimaryGuidesSplit.md](OpenPBRPrimaryGuidesSplit.md) |
| **6. Material backend Type overlay** *(off-tree harness)* | `Tools/Perf/PathTraceBackendOverlay.py` (never merged into production shaders) | Off-tree | **关闭并拒绝进入生产源码** | **Rejected for runtime** — `-16.31%` native create vs `+13.70%` Mixed dispatch regression; linking saved only 19 instructions / 160 B | 2026-10-13 historical evidence; superseded by `f87081ff` (PR #131) | [PathTracingMaterialBackendExperiment.md](PathTracingMaterialBackendExperiment.md) |
| **7. Link-time specialization (O1 constants/types)** *(historical probe)* | `Tools/Perf/ValidateSlangLinkTimeSpecialization.py` | Off-tree | **关闭（仅保留历史结论；基础架构已独立落地）** | **No O1 DCE win** — static and link-time outputs match after `--compact-ids` | 2026-10-12/13 historical evidence; superseded by `ShaderDeadBranchCleanup.md` & PR #131 | [PathTracingLinkTimeSpecialization.md](PathTracingLinkTimeSpecialization.md) |

## C++ path selection

`PathTracePlan::parse` validates graph properties and runtime overrides. `PathTracePlan::resolve` adds device capabilities, atmosphere, material features and procedural Groom support. The pass compares this plan during preparation and compilation, including both SER switches. Execution checks the normalized options against the compiled plan without reopening strand assets. `PathTracePlan::resourceLayout` distinguishes the three 424-byte extensions (primary hits, Groom, path diagnostics) and supplies the same Groom members for compile-time offsets and execution bindings.

The plan selects the single-sample guide program when applicable. Ordinary sample counts, depth, camera parameters and queue capacity remain runtime inputs. Material program identities and deferred shading settings still have separate reuse checks. See the plan and Vulkan switch tests in `tests/rhi/OpenPBRSharcTests.cpp`.

## Explicit RT Pipeline Decision (AC2)

**Decision**: Close `traversalBackend: "rayPipeline"` for default promotion and as an OpenPBR production replacement. Retain `rayPipeline` solely as a non-default experimental carrier for `vkGltf` / `SimpleBSDF` + public `HitObject` EXT SER diagnostics (`default = "rayQuery"`).

### Basis for Closing OpenPBR RT Pipeline

1. **Unresolved 14/14 equivalence failure**: On RTX 5070 Ti / driver 617.42, all 14 OpenPBR configurations failed the strict HDR/guide equivalence gate. An isolation probe running inline `RayQuery` inside `raygeneration` still diverged from compute `RayQuery`, showing that `TraceRay`/payload is not required and the divergence originates in driver raygen-vs-compute FP contraction/codegen. Under [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md), unisolated divergences fail closed.
2. **Consistent 2x GPU regression**: At `512x512`, OpenPBR RT shading was slower than compute `RayQuery` in every paired sample (`Opaque1`: `14.96` vs `7.48 ms`, `Mixed1`: `68.78` vs `33.45 ms`, `ABeautifulGame`: `4.58` vs `1.99 ms`), and general-guides native PSO creation was slower (`56.37 s` vs `46.37 s`, excluding SBT upload and 4-stage frontend compilation).
3. **Incompatible with production architecture**: `PathTracePlan::parse` explicitly excludes `rayPipeline` from SHaRC radiance caching, `splitPrimaryGuides`, `wavefrontPathTrace`, and M8 `rayMaterialQueue`.

### Retained Production Alternative

Production path tracing standardizes on **Compute + Inline `RayQuery` + CLAS** (`traversalBackend: "rayQuery"`):

- **Root transport & feedback**: `InlinePush` + trusted `SceneResourceParameters` packet (`Source/Runtime/Render/Core/PathTraceShaderPolicy.h:14-27`).
- **Radiance caching**: SHaRC (`cacheMode: "sharc"`).
- **Secondary-hit material sorting**: M8 `RayMaterialQueue` (`rayMaterialQueue`, [MaterialSystemM8RayExecution.md](MaterialSystemM8RayExecution.md)) with bit-exact HDR parity against fused OpenPBR/Slab and explicit overflow/stale-generation diagnostics, alongside opt-in R4-B `wavefrontPathTrace` ([MaterialSystemPhase12.md](MaterialSystemPhase12.md)).
- **Cold-start compile/PSO mitigation**: Persistent Slang module IR cache (`MTLIR001`) + explicit link-time providers (`f87081ff` / PR #131, [PathTracingShaderEncapsulation.md](PathTracingShaderEncapsulation.md)) and Vulkan pipeline caches, rather than splitting OpenPBR across a 4-stage RT pipeline.

## Slice 2 Measured Results — Same-Cycle Shadow-SER ABBA (AC3) & Public `HitObject` Refresh (AC4)

Measured on **2026-12-14** on **NVIDIA GeForce RTX 5060** (`E:\metallic\build-ci` RelWithDebInfo, `METALLIC_SLANG_DESCRIPTOR_MODE=mapped`, `--rhi-bindless`, Slang `2026.18.2`, driver `621.01`, Vulkan SDK/VVL `1.4.363.0`) using `Tools/Perf/SERShadowPolicyAB.py` (offline tests in `tests/perf/TestSERShadowPolicyAB.py`, 6/6 PASS under `-B` and `-B -O`).

### 1. Tier B Correctness & Public `HitObject` Binary-IR Identity (36/36 Validation Runs, 0 VUIDs)

- **`vkGltf` (`18/18` runs)** and **`SimpleBSDF` (`18/18` runs)** across `Opaque1`, `Mixed4`, and `ABeautifulGame` (`Off` / `Full` / `MainOnly` × 2 mirrored validation blocks, `--rhi-validation`, `synchronizationValidation = true`): **`status: "passed"`, `0` VUIDs, 100% raw-byte-exact final + temporal HDR (`max_hdr = 0.0`) AND 7/7 raw-byte-exact denoiser guides** across every cross-arm contrast and same-arm repeat.
  - *1-ULP source isolation note*: On the first capture prior to adding `guideLinearDepth()` (`Shaders/Modules/VkGltfPathTracing.slang:271-297`), `Opaque1` showed a localized 1-ULP `PathTrace.linearDepth` contraction drift (`4,248` pixels, `max_ulp = 1`, `max_abs = 4.77e-7`) between `TraceRay` and `HitObject` while all HDR outputs and the other 6 guides were byte-exact. Guarding `dot(hit.position - eye, forward)` with `NoContraction` in experimental `VkGltfPathTracing.slang` (following Step 4 of [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md)) eliminated the drift completely without relaxing any threshold.
- **Verified SPIR-V opcode split (`ray_generation`, identical across `Opaque1`/`Mixed4`/`ABeautifulGame`; shared `miss`/`closest_hit`/`any_hit` byte-identical across all 3 arms)**:
  - `Off` (`shaderExecutionReorder=false`): `OpTraceRayKHR = 2`, `OpHitObject* = 0`, no `SPV_EXT_shader_invocation_reorder`.
  - `Full` (`shaderExecutionReorder=true, shaderExecutionReorderShadow=true`): `OpTraceRayKHR = 0`, `OpHitObjectTraceRayEXT = 2`, `OpReorderThreadWithHitObjectEXT = 2`, `OpHitObjectExecuteShaderEXT = 2`, `OpHitObjectTraceReorderExecuteEXT = 0`.
  - `MainOnly` (`shaderExecutionReorder=true, shaderExecutionReorderShadow=false`): `OpTraceRayKHR = 1`, `OpHitObjectTraceRayEXT = 1`, `OpReorderThreadWithHitObjectEXT = 1`, `OpHitObjectExecuteShaderEXT = 1`, `OpHitObjectTraceReorderExecuteEXT = 0`.

### 2. AC3 Same-Cycle Paired ABBA GPU Timing (`vkGltf`, 4 Mirrored Blocks = 4 Independent Procs/Arm, 36 Runs)

Executed in a single uninterrupted cycle (`Block 0: Off/Full/MainOnly`, `Block 1: MainOnly/Full/Off`, `Block 2: Off/MainOnly/Full`, `Block 3: Full/MainOnly/Off` — exact **ABBA** order for `Full` vs `MainOnly`; `512x512`, `32` warmup + `64` timed frames, `--rhi-no-validation`, `status: "passed"` with 7/7 byte-exact post-window guides):

| Workload | `Full` vs `Off` (`pass_ms` paired median) | `MainOnly` vs `Off` (`pass_ms` paired median) | `MainOnly` vs `Full` (`pass_ms` paired median, ABBA) | Shadow-SER Takeaway |
| --- | ---: | ---: | ---: | --- |
| `Opaque1` | **`-48.85%`** | **`-51.20%`** | **`-4.83%`** (`MainOnly` faster) | Minor shadow-SER overhead on simple opaque rays |
| `Mixed4` | **`-67.16%`** | **`-57.12%`** | **`+30.85%`** (`Full` faster by `~23.6%`) | Heterogeneous 16-layer `MASK`/`BLEND`/glass shadows benefit strongly from shadow SER |
| `ABeautifulGame` | **`-39.09%`** | **`-39.52%`** | **`-0.37%`** (neutral / tied) | Shadow SER overhead negligible on real multi-material scene |

**AC3 Shadow-SER Decision (`是否取消 shadow SER`)**: **不取消默认 shadow SER（`shaderExecutionReorderShadow` 保持默认 `true`，仅保留 `shaderExecutionReorderShadow: false` 作为显式诊断开关）。**

- On the current public `HitObject` API (`5e68787c+`), the retired pre-`5e68787c` fused-SER regression (`+60.76%` to `+222.91%`) is **completely inverted**: **both** `Full` SER (`-39.09%` to `-67.16%`) and `MainOnly` SER (`-39.52%` to `-57.12%`) strongly beat SER-off across all three workloads.
- Directly pairing `MainOnly` against `Full` in the same cycle proves that cancelling shadow SER **regresses `Mixed4` by `+30.85%`** (multi-layer transparent/transmissive shadow rays benefit heavily from reordering) while only saving `-4.83%` on `Opaque1` and `-0.37%` on `ABeautifulGame` (and `-4.2% to -5.7%` cold native PSO creation).
- Therefore, EXT SER stays **retained as a verified opt-in diagnostic backend** (`shaderExecutionReorder = false` default, `shaderExecutionReorderShadow = true` default when enabled), while production OpenPBR remains on compute inline `RayQuery`.

### 3. AC4 Fresh Public-`HitObject` 4-Stage `slangc` Compile & Native RT PSO Creation (3 Rotated Blocks)

Replaces the invalidated (`已失效`) pre-`5e68787c` compile and native PSO tables. All 4-stage `slangc` compiles passed **`matches_runtime_spirv = true`** (exact SHA-256 match against runtime captured SPIR-V); all native replays ran `MetallicShaderPipelineBench.exe --iterations 1 --pipeline-cache empty --debug-mode disabled` with `METALLIC_VK_INTERNAL_PIPELINE_CACHE=disabled` and verified `pso_hash` with zero cache hits.

| BSDF / Role | Metric | `Off` Median (ms) | `Full` Median (ms, vs `Off`) | `MainOnly` Median (ms, vs `Off` / vs `Full`) |
| --- | --- | ---: | --- | --- |
| `vkGltf` / `general` (`Mixed4`) | 4-stage `slangc` compile | `5,159.39` (`5150.00..5165.15`) | `5,174.46` (`+0.27%`, `-0.08..+0.29%`) | `5,217.33` (`+1.17%` / `+0.88%`) |
| `vkGltf` / `single` (`Opaque1`) | 4-stage `slangc` compile | `5,130.98` (`5105.41..5165.07`) | `5,137.68` (`+0.01%`, `-0.53..+1.35%`) | `5,136.68` (`-0.06%` / `-0.07%`) |
| `vkGltf` / `general` (`Mixed4`) | Native RT PSO (`empty`) | `10,287.26` (`10114.54..10343.03`) | `11,050.21` (**`+9.25%`**, `+7.37..+9.60%`) | `10,583.22` (`+2.88%` / **`-4.18%`**) |
| `vkGltf` / `single` (`Opaque1`) | Native RT PSO (`empty`) | `9,301.18` (`9229.79..9315.41`) | `10,212.51` (**`+9.80%`**, `+7.41..+11.08%`) | `9,684.49` (`+4.93%` / **`-4.30%`**) |
| `SimpleBSDF` / `general` (`Mixed4`) | 4-stage `slangc` compile | `5,243.62` | `5,319.49` (`+0.30%`) | `5,360.02` (`+0.69%` / `+0.75%`) |
| `SimpleBSDF` / `single` (`Opaque1`) | 4-stage `slangc` compile | `5,239.55` | `5,231.78` (`-0.15%`) | `5,226.42` (`-0.25%` / `-0.10%`) |
| `SimpleBSDF` / `general` (`Mixed4`) | Native RT PSO (`empty`) | `10,105.55` | `11,009.49` (**`+8.94%`**, `+7.87..+9.64%`) | `10,378.86` (`+2.05%` / **`-5.68%`**) |
| `SimpleBSDF` / `single` (`Opaque1`) | Native RT PSO (`empty`) | `9,221.64` | `10,138.46` (**`+9.70%`**, `+9.62..+10.96%`) | `9,624.83` (`+4.37%` / **`-5.22%`**) |

## Static Drift Guard & Reproduction

```powershell
python -B Tools/Perf/CheckPathTraceExperimentalBackends.py
python -B tests/perf/TestPathTraceExperimentalBackends.py
python -B tests/perf/TestSERShadowPolicyAB.py -v
```
