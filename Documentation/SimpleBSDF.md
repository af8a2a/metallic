# SimpleBSDF Material Generic Wrapper & EXT SER Precision Notes

- **Status (`bsdf: "simple"`)**: **关闭默认晋升 / 保留为可选诊断对照**（Tier C 独立模型，已在公开 `HitObject` API 上通过 100% 逐字节等价与编译/PSO 复测）
- **Status (`EXT SER` on `SimpleBSDF` / `vkGltf`)**: **保留为可选诊断（不取消 shadow SER 默认；`shaderExecutionReorderShadow=false` 保留为显式对照开关）**
- **Default**: `bsdf = "standard"`, `traversalBackend = "rayQuery"`, `shaderExecutionReorder = false`, `shaderExecutionReorderShadow = true` (`Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp:314-320`, `ScenePathTracePassInternal.h:827-835`)
- **Promote / Reopen Criteria**:
  - *`SimpleBSDF` wrapper*: Do not promote as a default (`vkGltf`/`SimpleBSDF` remain Tier C distinct models, not OpenPBR replacements). Reopen wrapper-overhead investigation only if direct vs generic GPU pass timing is required for a future non-OpenPBR RT workload.
  - *Shadow SER decision (AC3 — CLOSED)*: Completed via 2026-12-14 single-cycle 4-block ABBA (`Tools/Perf/SERShadowPolicyAB.py`) on current public Slang `HitObject` API — keep `shaderExecutionReorderShadow = true` default when SER is enabled (`MainOnly` regresses `Mixed4` by `+30.85%` vs `Full`), retaining `shaderExecutionReorderShadow = false` as an explicit diagnostic switch.
- **Historical Measurements**: All pre-`5e68787c` (2026-10-17 retired fused-SER) compile, native PSO, full-policy GPU (`+60.76%` to `+222.91%`), and separate-period main-only-SER control (`-28.15%` on `Mixed4`) numbers are **已失效 (Invalidated)** and replaced by the **2026-12-14 RTX 5060 public-`HitObject` measurements** below.
- **Registry & Equivalence Policy**: [PathTracingExperimentalBackends.md](PathTracingExperimentalBackends.md) | [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md)

## Live Code Boundary (`origin/modernization`)

- **Wrapper architecture**: `Shaders/Modules/SimpleBSDF.slang:1-140` wraps the ported `vk_gltf_renderer` stochastic BSDF in Metallic's three-stage `Material<SimpleBSDFMaterialProgram<TSource>>` -> `SimpleBSDFClosure` -> `SimpleBSDFPreparedClosure` pattern without weakening `IPreparedSurfaceClosure`.
- **Selection**: `Source/Runtime/Render/Core/ShaderRequests.h:465-473` (`METALLIC_SIMPLE_BSDF=1` and optional `METALLIC_VKGLTF_SER_NO_SHADOW=1` on raygen only, sharing hit stages byte-identically with `vkGltf`), `Shaders/Modules/VkGltfPathTracing.slang:16, 35, 100, 215, 252, 412, 420`.
- **Public Slang SER API (`5e68787c+`)**: `Shaders/Modules/ExperimentalRayTraversal.slang:46-79` executes `HitObject::TraceRay`, `ReorderThread`, and `HitObject::Invoke` in `traceClosest()` (main path, `VkGltfPathTracing.slang:382`) and `traceShadowClosest()` (16-layer ordered transparent shadow queries, `VkGltfPathTracing.slang:194`, falling back to `TraceRay` when `METALLIC_VKGLTF_SER_NO_SHADOW=1`).
- **Precision `NoContraction` guards**: Localized `spirv_asm` `NoContraction` blocks in `Shaders/Modules/VkGltfPathTracing.slang:271-337` (`guideLinearDepth`, `guideHardwareDepth`) and `451-500` (`guidesCameraMultiply` / `guidesCameraAffineComponent` / `guidesCameraNormalize`) keep linear depth, hardware depth, and camera rays contraction-invariant across `TraceRay` and `HitObject` SER under Slang `2026.18.2`.

## 2026-12-14 Public-`HitObject` Validation, 4-Stage Compile & Native PSO Refresh (RTX 5060)

Measured on NVIDIA GeForce RTX 5060 (`E:\metallic\build-ci` RelWithDebInfo, driver `621.01`, Slang `2026.18.2`, `mapped`, `--rhi-bindless`, `0` VUIDs) via `Tools/Perf/SERShadowPolicyAB.py --bsdf simple`:

- **Correctness (`18/18` `--rhi-validation` runs, `0` VUIDs)**: **100% raw-byte-exact** final + temporal HDR and 7/7 denoiser guides across `Opaque1`, `Mixed4`, and `ABeautifulGame` (`Off` / `Full` / `MainOnly`), with byte-identical shared hit stages and verified public `HitObject` SPIR-V opcodes (`OpHitObjectTraceReorderExecuteEXT = 0`).
- **4-stage `slangc` compile (3 rotated blocks, 100% `matches_runtime_spirv = true`)**:
  - `general` (`Mixed4`): `Off` `5,243.62 ms`, `Full` `5,319.49 ms` (`+0.30%`), `MainOnly` `5,360.02 ms` (`+0.69%` vs `Off`, `+0.75%` vs `Full`) — adds only `+84 to +145 ms` (`+1.6–2.8%`) over direct `vkGltf`.
  - `single` (`Opaque1`): `Off` `5,239.55 ms`, `Full` `5,231.78 ms` (`-0.15%`), `MainOnly` `5,226.42 ms` (`-0.25%` vs `Off`, `-0.10%` vs `Full`).
- **Native `vkCreateRayTracingPipelinesKHR` PSO (empty app cache, driver cache disabled, 3 rotated blocks)**:
  - `general` (`Mixed4`): `Off` `10,105.55 ms`, `Full` `11,009.49 ms` (`+8.94%`, `+7.87..+9.64%`), `MainOnly` `10,378.86 ms` (`+2.05%` vs `Off`, `-5.68%` vs `Full` [`-6.92..-4.85%`]).
  - `single` (`Opaque1`): `Off` `9,221.64 ms`, `Full` `10,138.46 ms` (`+9.70%`, `+9.62..+10.96%`), `MainOnly` `9,624.83 ms` (`+4.37%` vs `Off`, `-5.22%` vs `Full` [`-5.50..-4.86%`]).
- **Same-cycle GPU pass verdict**: See [PathTracingExperimentalBackends.md](PathTracingExperimentalBackends.md#2-ac3-same-cycle-paired-abba-gpu-timing-vkgltf-4-mirrored-blocks--4-independent-procsarm-36-runs) for the paired 4-block `vkGltf` ABBA GPU pass timings (`Full` vs `Off`: `-39.09%` to `-67.16%`; `MainOnly` vs `Full`: `+30.85%` regression on `Mixed4`), overturning the invalidated pre-`5e68787c` fused-SER regressions.

Maintained harnesses: `Tools/Perf/SERShadowPolicyAB.py` (`tests/perf/TestSERShadowPolicyAB.py`), `Tools/Perf/SimpleBSDFGeneric.py`, `Tools/Perf/SimpleBSDFGenericCompile.py`, `Tools/Perf/SimpleBSDFGPU.py` (covered by `tests/perf/TestSimpleBSDFGeneric.py` and `tests/perf/TestSimpleBSDFGPU.py`).
