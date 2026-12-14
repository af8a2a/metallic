# SimpleBSDF Material Generic Wrapper & EXT SER Precision Notes

- **Status (`bsdf: "simple"`)**: **关闭默认晋升 / 仅保留为可选诊断对照（待 Slice 2 阴影 SER 配对 A/B 收敛后与 `vkGltf`/`rayPipeline` 一并评估退役删除）**
- **Status (`EXT SER` on `SimpleBSDF` / `vkGltf`)**: **保留为可选诊断（待 Slice 2 同周期无阴影 SER vs 全策略 SER 配对 A/B 裁决）**
- **Default**: `bsdf = "standard"`, `traversalBackend = "rayQuery"`, `shaderExecutionReorder = false` (`Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp:314-319`, `ScenePathTracePassInternal.h:827-834`)
- **Promote / Reopen Criteria**:
  - *`SimpleBSDF` wrapper*: Do not promote as a default. Reopen only if fresh post-`5e68787c` paired compile, native PSO, and GPU pass timings pass [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md) (HDR `2e-5 + 2e-5 * |ref|` + raw-byte-exact 7 guides) and show a repeatable net benefit over direct calls without widening shader/register footprint.
  - *Shadow SER decision (AC3)*: Complete a single-cycle ABBA (`>=3` independent processes) paired A/B comparing full SER vs main-only SER (no shadow SER) vs SER-off using the current public Slang `HitObject` API (`Shaders/Modules/ExperimentalRayTraversal.slang:46-52`).
- **Historical Measurements**: **已失效 (Invalidated)** — all 2026-10-17 compile, native PSO, full-policy GPU (`+60.76%` to `+222.91%`), and separate-period main-only-SER control (`-28.15%` on `Mixed4`) numbers measured the retired pre-`5e68787c` fused-SER assembly and must not be cited as current public-API `HitObject` timings.
- **Registry & Equivalence Policy**: [PathTracingExperimentalBackends.md](PathTracingExperimentalBackends.md) | [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md)

## Live Code Boundary (`origin/modernization`)

- **Wrapper architecture**: `Shaders/Modules/SimpleBSDF.slang:1-140` wraps the ported `vk_gltf_renderer` stochastic BSDF in Metallic's three-stage `Material<SimpleBSDFMaterialProgram<TSource>>` -> `SimpleBSDFClosure` -> `SimpleBSDFPreparedClosure` pattern without weakening `IPreparedSurfaceClosure`.
- **Selection**: `Source/Runtime/Render/Core/ShaderRequests.h:462-470` (`METALLIC_SIMPLE_BSDF=1` on raygen only, sharing hit stages with `vkGltf`), `Shaders/Modules/VkGltfPathTracing.slang:16, 35, 100, 215, 252, 384, 392`.
- **Public Slang SER API (`5e68787c`)**: `Shaders/Modules/ExperimentalRayTraversal.slang:46-52` executes `HitObject::TraceRay`, `ReorderThread`, and `HitObject::Invoke` at both main-path (`VkGltfPathTracing.slang:354`) and 16-layer ordered transparent shadow queries (`VkGltfPathTracing.slang:194`).
- **Precision `NoContraction` guards**: Seven localized `spirv_asm` blocks remain in `Shaders/Modules/VkGltfPathTracing.slang:271-309` (`guideHardwareDepth`) and `423-472` (`guidesCameraMultiply` / `guidesCameraAffineComponent` / `guidesCameraNormalize`) because Slang 2026.18.2 drops source-level `precise` on SPIR-V. These guards eliminated the 1-ULP hardware-depth and camera-direction SER divergence across all 24 correctness processes on 2026-10-17 without altering the `2e-5 + 2e-5 * |ref|` HDR bound or raw-byte-exact guide gate.

## Why Pre-`5e68787c` Performance Tables Are Invalidated

1. **API & codegen changed**: Commit `5e68787c` replaced the handwritten fused `OpHitObjectTraceReorderExecuteEXT` wrapper with three-step public `HitObject::TraceRay` / `ReorderThread` / `HitObject::Invoke`, and later commits (`c97be8d9`, `d067dc9b`, `cd3cab4c`) refactored `ViewConstants` and shared math. No compile-time, native PSO, or GPU pass timing A/B has been re-run on the current public API.
2. **Cross-period shadow-SER control cannot be paired**: The 2026-10-17 main-only-SER control ran in a separate period and two-arm schedule where even the byte-identical SER-off baseline shifted (`~158.9 ms` vs `~117.6 ms` on `Mixed4`). Only a single-cycle ABBA paired A/B (Slice 2 AC3) can validly decide whether to drop shadow SER or retire SER altogether.
3. **Wrapper contrast was inconclusive**: Even with SER off, `SimpleBSDF` vs direct `vkGltf` had mixed-sign paired timings (`n=4`, wide `Mixed4` dispersion) and `+6,996` bytes / `+502` SPIR-V instructions on raygen.

Maintained harnesses for Slice 2 re-measurement: `Tools/Perf/SimpleBSDFGeneric.py`, `Tools/Perf/SimpleBSDFGenericCompile.py`, `Tools/Perf/SimpleBSDFGPU.py` (covered by `tests/perf/TestSimpleBSDFGeneric.py` and `tests/perf/TestSimpleBSDFGPU.py`).
