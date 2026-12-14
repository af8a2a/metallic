# Experimental Path Tracing Traversal Backends (`rayPipeline`, `vkGltf`, `EXT SER`)

- **Status (`traversalBackend: "rayPipeline"` / OpenPBR RT)**: **关闭默认晋升（OpenPBR 不采纳）；仅保留为 `vkGltf`/`SimpleBSDF` + EXT SER 的可选实验载体**
- **Status (`bsdf: "vkGltf"`)**: **保留为可选诊断 / 关闭 OpenPBR 替代路线**（不同材质与积分器模型，绝不构成等价加速）
- **Status (`shaderExecutionReorder: true` / EXT SER)**: **保留为可选诊断（不取消 shadow SER 默认；`shaderExecutionReorderShadow=false` 保留为显式对照开关）**
- **Default**: `traversalBackend = "rayQuery"`, `bsdf = "standard"` (production PBR uses `"openpbr"`), `shaderExecutionReorder = false`, `shaderExecutionReorderShadow = true` (`Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp:314-320, 784-810`, `ScenePathTracePassInternal.h:785, 825`)
- **Promote / Reopen Criteria**:
  - *OpenPBR `rayPipeline`*: Reopen only if (1) all 14 equivalence failures are root-caused and resolved without weakening [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md) (HDR `2e-5 + 2e-5 * |ref|`, raw-byte-exact 7 guides unless a pre-registered 1-ULP Tier B waiver is ratified), (2) public Slang local precision control removes raw `spirv_asm` dependency, and (3) paired multi-process GPU timings beat compute inline `RayQuery` with SHaRC / `wavefrontPathTrace` / `rayMaterialQueue` parity.
  - *EXT SER*: Already verified on `vkGltf`/`SimpleBSDF` (`100%` raw-byte-exact, `-39.1%` to `-67.2%` vs SER-off); promotion beyond experimental `vkGltf`/`SimpleBSDF` is blocked until OpenPBR `rayPipeline` passes its reopen criteria above.
  - *`vkGltf` BSDF*: Never promotable as an OpenPBR replacement (Tier C distinct model).
- **Historical Measurements**: Pre-`5e68787c` (pre-`HitObject`, fused-SER) compile, native PSO, and GPU timing tables are **已失效 (Invalidated)** and superseded by the **2026-12-14 RTX 5060 public-`HitObject` measurements** below.
- **Registry & Equivalence Policy**: [PathTracingExperimentalBackends.md](PathTracingExperimentalBackends.md) | [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md)

## Live Code Boundary (`origin/modernization`)

- **OpenPBR RT pipeline**: `Source/Runtime/Render/Core/ShaderRequests.h:479-519` (`METALLIC_PT_RAY_PIPELINE=1`), `Shaders/Features/PathTracing/OpenPBRRayPipeline{PathTrace,PathTraceGuides,Hit}.slang`, `Shaders/Modules/ScenePathTracing/StreamSceneRayQuery.slang:264-284`. Rejects SHaRC, `splitPrimaryGuides`, `wavefrontPathTrace`, and `rayMaterialQueue` (`ScenePathTracePassSetup.cpp:799-807`).
- **vkGltf BSDF & EXT SER**: `Source/Runtime/Render/Core/ShaderRequests.h:437-461` (`METALLIC_VKGLTF_SER`, optional raygen-only `METALLIC_VKGLTF_SER_NO_SHADOW=1`), `Shaders/Features/PathTracing/VkGltfRayPipeline{PathTrace,Hit}.slang`, `Shaders/Modules/VkGltfPathTracing.slang`, `Shaders/Modules/VkGltfBSDF/README.md`, `Shaders/Modules/ExperimentalRayTraversal.slang:33-79`. Requires `traversalBackend = "rayPipeline"`, `cacheMode = "off"`, `debugView = "final"`, and enabled `VK_EXT_ray_tracing_invocation_reorder` (no NV fallback); `shaderExecutionReorderShadow=false` fails closed if `shaderExecutionReorder=false` (`ScenePathTracePassSetup.cpp:790-793`).
- **Public Slang SER API (`5e68787c+`)**: `Shaders/Modules/ExperimentalRayTraversal.slang:46-79` executes `HitObject::TraceRay` -> `ReorderThread` -> `HitObject::Invoke` in `traceClosest()` (main path, `VkGltfPathTracing.slang:382`) and `traceShadowClosest()` (16-layer ordered transparent shadows, `VkGltfPathTracing.slang:194`, switched to plain `TraceRay` when `METALLIC_VKGLTF_SER_NO_SHADOW=1`). Handwritten fused `OpHitObjectTraceReorderExecuteEXT` and `__vulkanRayPayload` are removed.

## RT Pipeline Decision & Retained Production Alternative

OpenPBR `traversalBackend: "rayPipeline"` is **closed for default promotion**:

1. **Equivalence**: All 14 configurations failed strict HDR/guide equivalence on RTX 5070 Ti / driver 617.42 (2026-10-17). An isolation probe running inline `RayQuery` inside `raygeneration` still diverged from compute `RayQuery`, showing driver stage-codegen differences outside `TraceRay`/payload. Under the fail-closed policy in [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md), unisolated failures disqualify promotion.
2. **GPU cost**: In every measured 512x512 pair, OpenPBR RT shading regressed `2.0x–2.3x` against compute `RayQuery` (`Opaque1` `14.96` vs `7.48 ms`, `Mixed1` `68.78` vs `33.45 ms`, `ABeautifulGame` `4.58` vs `1.99 ms`), and general-guides native PSO creation was slower (`56.37` vs `46.37 s`, excluding SBT setup and 4-stage compile).
3. **Retained production alternative**: **Compute + inline `RayQuery` + CLAS** (`traversalBackend: "rayQuery"`), paired with `InlinePush` + trusted scene parameters (`Source/Runtime/Render/Core/PathTraceShaderPolicy.h:14-27`), SHaRC, M8 `RayMaterialQueue` (`rayMaterialQueue`, [MaterialSystemM8RayExecution.md](MaterialSystemM8RayExecution.md)), opt-in `wavefrontPathTrace` ([MaterialSystemPhase12.md](MaterialSystemPhase12.md)), and persistent module IR caching ([PathTracingShaderEncapsulation.md](PathTracingShaderEncapsulation.md)).

## 2026-12-14 Public-`HitObject` Same-Cycle Shadow-SER ABBA & Compile/PSO Refresh (RTX 5060)

Pre-`5e68787c` fused-SER tables are **已失效 (Invalidated)** and replaced by fresh RTX 5060 (`RelWithDebInfo`, driver `621.01`, Slang `2026.18.2`, `mapped`, `--rhi-bindless`) evidence captured via `Tools/Perf/SERShadowPolicyAB.py`:

- **Correctness (`18/18` `--rhi-validation` runs, `0` VUIDs)**: **100% raw-byte-exact** HDR and 7/7 denoiser guides across `Opaque1`, `Mixed4`, and `ABeautifulGame` (`Off` / `Full` / `MainOnly`, verified SPIR-V opcodes `OpTraceRayKHR` `2 / 0 / 1`, `OpHitObjectTraceRayEXT` `0 / 2 / 1`, `OpHitObjectTraceReorderExecuteEXT = 0`).
- **Same-cycle GPU timing (`36` runs = 4 mirrored ABBA blocks, `512x512`, `32` warmup + `64` timed frames)**:
  - `Full` vs `Off` (`pass_ms`): `Opaque1` **`-48.85%`**, `Mixed4` **`-67.16%`**, `ABeautifulGame` **`-39.09%`**.
  - `MainOnly` vs `Off` (`pass_ms`): `Opaque1` **`-51.20%`**, `Mixed4` **`-57.12%`**, `ABeautifulGame` **`-39.52%`**.
  - `MainOnly` vs `Full` (`pass_ms`, ABBA): `Opaque1` `-4.83%`, `ABeautifulGame` `-0.37%`, **`Mixed4` `+30.85%`** -> **Keep shadow SER enabled by default (`shaderExecutionReorderShadow = true`)** when SER is active; cancelling shadow SER substantially hurts heterogeneous transparent shadows (`Mixed4`).
- **4-stage `slangc` compile (3 rotated blocks, 100% `matches_runtime_spirv = true`)**:
  - `general`: `Off` `5,159.39 ms`, `Full` `5,174.46 ms` (`+0.27%`), `MainOnly` `5,217.33 ms` (`+1.17%` vs `Off`, `+0.88%` vs `Full`).
  - `single`: `Off` `5,130.98 ms`, `Full` `5,137.68 ms` (`+0.01%`), `MainOnly` `5,136.68 ms` (`-0.06%` vs `Off`, `-0.07%` vs `Full`).
- **Native `vkCreateRayTracingPipelinesKHR` PSO (empty app cache, driver cache disabled, 3 rotated blocks)**:
  - `general`: `Off` `10,287.26 ms`, `Full` `11,050.21 ms` (`+9.25%`), `MainOnly` `10,583.22 ms` (`+2.88%` vs `Off`, `-4.18%` vs `Full`).
  - `single`: `Off` `9,301.18 ms`, `Full` `10,212.51 ms` (`+9.80%`), `MainOnly` `9,684.49 ms` (`+4.93%` vs `Off`, `-4.30%` vs `Full`).

Maintained harnesses: `Tools/Perf/SERShadowPolicyAB.py` (`tests/perf/TestSERShadowPolicyAB.py`), `Tools/Perf/PathTraceTraversal.py`, `Tools/Perf/PathTraceTraversalPSO.py`, `Tools/Perf/VkGltfSER.py`, `Tools/Perf/VkGltfSERCompile.py`.
