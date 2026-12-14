# OpenPBR Primary-Guides Split Experiment (`splitPrimaryGuides`)

- **Status**: **保留为可选诊断（尚未满足默认转正条件）**
- **Default**: `splitPrimaryGuides = false` (`Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePass.cpp:53, 541, 971`, `ScenePathTracePassSetup.cpp:699-708`)
- **Promote / Reopen Criteria**:
  1. Update `Tools/Perf/PrimaryGuidesSplit.py` to cover both `cacheMode = "off"` and `cacheMode = "sharc"` on the post-`9a98dacb` compacted implementation.
  2. Pass Tier A correctness under [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md) (HDR `2e-5 + 2e-5 * |ref|`, raw-byte-exact 7 guides, temporal/camera-motion captures, 0 Vulkan validation errors across `mapped` and `native`).
  3. Demonstrate in `>=3` independent paired AB/BA processes on current hardware that the post-`9a98dacb` compacted split achieves net end-to-end GPU parity or improvement (eliminating the historical Sky/ABeautifulGame regressions) alongside native PSO / cold-start wins, and verify peak VRAM overhead at 1080p/4K with ring-buffered pooling.
- **Historical Measurements**: **已过时 (Superseded by `9a98dacb` on 2026-12-05)** — the 2026-10-16 numbers (`100 B/px`, `197.8 MiB` at 1080p, `791.0 MiB` at 4K, `-14.0%` native max creation, `+35.9%` Sky GPU regression) measured the pre-compaction, unpooled, `cacheMode="off"`-only prototype and do **not** reflect current shader/buffer behavior.
- **Registry & Equivalence Policy**: [PathTracingExperimentalBackends.md](PathTracingExperimentalBackends.md) | [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md)

## Live Code Boundary (`origin/modernization`, post-`9a98dacb`)

- **Supported configuration (`ScenePathTracePassSetup.cpp:697-709`)**: Opt-in standalone OpenPBR compute ray-query path tracing with `exportDenoiserGuides = true`, `samples = 1`, and `cacheMode = "off" | "sharc"`. Incompatible combinations (e.g., `rayPipeline`, `wavefrontPathTrace`, `rayMaterialQueue`, `samples > 1`) fail explicitly.
- **Compacted two-stage execution (`9a98dacb` R4-A)**:
  - `Shaders/Features/PathTracing/OpenPBRPrimaryGuides.slang:22-41` (`[numthreads(8, 8, 1)]`): evaluates primary hit + guides, shades and writes sky misses directly, and appends active surface hits via subgroup wave-ballot compaction (`appendOpenPbrActivePrimaryHit` in `Shaders/Modules/OpenPBRPrimaryHit.slang:25-49`).
  - `Shaders/Features/PathTracing/OpenPBRPathContinuation.slang:14-19` & `Shaders/Modules/OpenPBRPathTracing/OpenPBRPathContinuation.slang:33-56` (`[numthreads(64, 1, 1)]`): indirect 1D continuation dispatch over active surface hits only.
  - **Wire layout (`Shaders/Modules/OpenPBRPrimaryHit.slang:19-24`)**: 16-byte indirect dispatch/counter header + **32 bytes per active hit** (`68%` smaller than the retired 100 B/px prototype), backed by a persistent ring-buffered `primaryHitPool_` instead of per-recording GPU allocation, with `InlinePush`, trusted scene parameters, and SHaRC support (`Source/Runtime/Render/Core/ShaderRequests.h:521-544`, `PathTraceShaderPolicy.h:39-43`).

## Why Default Remains Fused

Although `9a98dacb` resolved the original prototype's largest structural flaws (100 B/px payload, per-frame allocation, sky-miss continuation waste, and SHaRC exclusion), no post-`9a98dacb` paired GPU & native PSO benchmark has been recorded yet, and production cold-start mitigation already benefits from persistent Slang module IR caching (`f87081ff` / PR #131, [PathTracingShaderEncapsulation.md](PathTracingShaderEncapsulation.md)) and Vulkan pipeline caches. Until post-`9a98dacb` paired measurements clear the promote criteria above, the default remains fused (`splitPrimaryGuides = false`).

Maintained harness: `Tools/Perf/PrimaryGuidesSplit.py` (`tests/perf/TestPrimaryGuidesSplit.py`).
