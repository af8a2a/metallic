# Experimental Path Tracing Traversal Backends (`rayPipeline`, `vkGltf`, `EXT SER`)

- **Status (`traversalBackend: "rayPipeline"` / OpenPBR RT)**: **关闭默认晋升（不采纳）；仅临时保留为可选诊断与 SER 载体，待 Slice 2 阴影 SER 配对 A/B 收敛后评估整体退役删除**
- **Status (`bsdf: "vkGltf"`)**: **保留为可选诊断 / 关闭 OpenPBR 替代路线**（不同材质与积分器模型，绝不构成等价加速）
- **Status (`shaderExecutionReorder: true` / EXT SER)**: **保留为可选诊断（待 Slice 2 同周期无阴影 SER vs 全策略 SER 配对 A/B 裁决保留或删除）**
- **Default**: `traversalBackend = "rayQuery"`, `bsdf = "standard"` (production PBR uses `"openpbr"`), `shaderExecutionReorder = false` (`Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp:314-319, 770-790`, `ScenePathTracePassInternal.h:785, 825`)
- **Promote / Reopen Criteria**:
  - *OpenPBR `rayPipeline`*: Reopen only if (1) all 14 equivalence failures are root-caused and resolved without weakening [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md) (HDR `2e-5 + 2e-5 * |ref|`, raw-byte-exact 7 guides unless a pre-registered 1-ULP Tier B waiver is ratified), (2) public Slang local precision control removes raw `spirv_asm` dependency, and (3) paired multi-process GPU timings beat compute inline `RayQuery` with SHaRC / `wavefrontPathTrace` / `rayMaterialQueue` parity.
  - *EXT SER*: Slice 2 same-cycle paired A/B (`>=3` independent processes, ABBA order) on current public Slang `HitObject` API must pass Tier B correctness and prove net GPU speedup over SER-off; otherwise retire EXT SER (and trigger full `rayPipeline`/`vkGltf`/`SimpleBSDF` retirement).
  - *`vkGltf` BSDF*: Never promotable as an OpenPBR replacement (Tier C distinct model).
- **Historical Measurements**: **已失效 (Invalidated) for EXT SER** — all pre-`5e68787c` (pre-`HitObject`) 4-stage compile, native PSO, and GPU shading numbers are invalid for current public-API SER code and must not be cited as current performance.
- **Registry & Equivalence Policy**: [PathTracingExperimentalBackends.md](PathTracingExperimentalBackends.md) | [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md)

## Live Code Boundary (`origin/modernization`)

- **OpenPBR RT pipeline**: `Source/Runtime/Render/Core/ShaderRequests.h:476-516` (`METALLIC_PT_RAY_PIPELINE=1`), `Shaders/Features/PathTracing/OpenPBRRayPipeline{PathTrace,PathTraceGuides,Hit}.slang`, `Shaders/Modules/ScenePathTracing/StreamSceneRayQuery.slang:264-284`. Rejects SHaRC, `splitPrimaryGuides`, `wavefrontPathTrace`, and `rayMaterialQueue` (`ScenePathTracePassSetup.cpp:782-788`).
- **vkGltf BSDF & EXT SER**: `Source/Runtime/Render/Core/ShaderRequests.h:437-458` (`METALLIC_VKGLTF_SER`), `Shaders/Features/PathTracing/VkGltfRayPipeline{PathTrace,Hit}.slang`, `Shaders/Modules/VkGltfPathTracing.slang`, `Shaders/Modules/VkGltfBSDF/README.md`, `Shaders/Modules/ExperimentalRayTraversal.slang:33-55`. Requires `traversalBackend = "rayPipeline"`, `cacheMode = "off"`, `debugView = "final"`, and enabled `VK_EXT_ray_tracing_invocation_reorder` (no NV fallback). Rejects Fiber, custom Value IR programs, and custom closures.
- **Public Slang SER API (`5e68787c`)**: `Shaders/Modules/ExperimentalRayTraversal.slang:46-52` uses `HitObject::TraceRay` -> `ReorderThread` -> `HitObject::Invoke` for both primary/continuation rays (`VkGltfPathTracing.slang:354`) and ordered transparent shadow rays (`VkGltfPathTracing.slang:194`). Handwritten fused `OpHitObjectTraceReorderExecuteEXT` and `__vulkanRayPayload` are removed.

## RT Pipeline Decision & Retained Production Alternative

OpenPBR `traversalBackend: "rayPipeline"` is **closed for default promotion**:

1. **Equivalence**: All 14 configurations failed strict HDR/guide equivalence on RTX 5070 Ti / driver 617.42 (2026-10-17). An isolation probe running inline `RayQuery` inside `raygeneration` still diverged from compute `RayQuery`, showing driver stage-codegen differences outside `TraceRay`/payload. Under the fail-closed policy in [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md), unisolated failures disqualify promotion.
2. **GPU cost**: In every measured 512x512 pair, OpenPBR RT shading regressed `2.0x–2.3x` against compute `RayQuery` (`Opaque1` `14.96` vs `7.48 ms`, `Mixed1` `68.78` vs `33.45 ms`, `ABeautifulGame` `4.58` vs `1.99 ms`), and general-guides native PSO creation was slower (`56.37` vs `46.37 s`, excluding SBT setup and 4-stage compile).
3. **Retained production alternative**: **Compute + inline `RayQuery` + CLAS** (`traversalBackend: "rayQuery"`), paired with `InlinePush` + trusted scene parameters (`Source/Runtime/Render/Core/PathTraceShaderPolicy.h:14-27`), SHaRC, M8 `RayMaterialQueue` (`rayMaterialQueue`, [MaterialSystemM8RayExecution.md](MaterialSystemM8RayExecution.md)), opt-in `wavefrontPathTrace`, and persistent module IR caching ([PathTracingShaderEncapsulation.md](PathTracingShaderEncapsulation.md)).

## Invalidated Historical SER Tables & Slice 2 Rerun Scope

Pre-`5e68787c` (2026-10-17) three-arm compile / native PSO / GPU shading tables for `OpenPBR RT` vs `vkGltf RT` vs `vkGltf EXT SER` are **已失效（Invalidated）** and intentionally omitted as active tables because:

- `vkGltf EXT SER` originally failed strict equivalence (`22` hardware-depth guide mismatches up to `1.1920929e-7` and `6` failing HDR components on `ABeautifulGame` up to `8.56e-4`).
- Subsequent code migrated SER from handwritten fused assembly to public Slang `HitObject` (`5e68787c`) and refactored shared math/ViewConstants (`c97be8d9`, `d067dc9b`, `cd3cab4c`).
- OpenPBR vs `vkGltf` compares different material/integrator models (Tier C) and never establishes an equivalent OpenPBR speedup.

Maintained harnesses for Slice 2 re-measurement: `Tools/Perf/PathTraceTraversal.py`, `Tools/Perf/PathTraceTraversalPSO.py`, `Tools/Perf/VkGltfSER.py`, `Tools/Perf/VkGltfSERCompile.py` (covered by `tests/perf/TestPathTraceTraversal.py` and `tests/perf/TestVkGltfSER.py`).
