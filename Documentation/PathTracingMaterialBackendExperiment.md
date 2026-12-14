# Path-Tracing Material Backend `Type` Overlay Experiment

- **Status**: **关闭并拒绝进入生产源码（仅保留离线验证脚本作为负结果记录）**
- **Default**: Never merged into production shaders (`Tools/Perf/PathTraceBackendOverlay.py` only generates temporary overlays on frozen shader copies)
- **Promote / Reopen Criteria**: Do **not** land `No-Fiber` backend `Type` selection as a default. Reopen only if (1) a scene-wide material/streamed-asset/shadow-ray eligibility proof exists, (2) the `+13.70%` Mixed-scene GPU dispatch regression is root-caused and eliminated in `>=3` paired AB/BA independent processes against the unchanged original source, and (3) all Tier A checks in [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md) (HDR `2e-5 + 2e-5 * |ref|`, raw-byte-exact 7 guides) pass.
- **Historical Measurements**: 2026-10-13 historical negative-result evidence (RTX 5060 / NVIDIA 616.92 / Slang 2026.18.2 / O1); superseded as a cold-start mechanism by production link-time providers and persistent module IR cache (`f87081ff` / PR #131, [PathTracingShaderEncapsulation.md](PathTracingShaderEncapsulation.md)).
- **Registry & Equivalence Policy**: [PathTracingExperimentalBackends.md](PathTracingExperimentalBackends.md) | [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md)

## Summary of Historical Findings (2026-10-13)

- **Scope (`Tools/Perf/PathTraceBackendOverlay.py:19-41, 338-397`)**: Compared `original-general`, `backend-concrete-general`, `backend-link-general`, `backend-concrete-no-fiber`, and `backend-link-no-fiber` on frozen `OpenPBRRayQueryPathTraceGuides` copies without editing production shaders.
- **Code & PSO effect**: The `No-Fiber` scene restriction supplied almost the entire code reduction (`-504,528` raw SPIR-V bytes / `-33,653` instructions; `-16.31%` paired-median native creation vs uniformly cleaned original source), whereas Slang link-time `Type` selection vs concrete `typealias` differed by only `19` instructions / `160` bytes after cleanup and showed no frontend compilation win.
- **Why rejected for production**: In the 512x512 direct original-source GPU batch, all outputs remained byte-identical (passing Tier A correctness), but GPU dispatch timings were mixed with a **`+13.70%` Mixed-scene regression** (`Opaque -2.60%`, `Mixed +13.70%`, `Sky -20.17%`), and shadow traversal still referenced Fiber code. Correctness qualification alone is insufficient to accept a runtime regression.
- **Follow-up infrastructure landed separately**: Explicit `ShaderLinkProvider` composition and persistent `.mtlir` (`MTLIR001`) module IR caching landed cleanly in `f87081ff` (PR #131, default off, bit-exact SPIR-V parity; see [PathTracingShaderEncapsulation.md](PathTracingShaderEncapsulation.md)), decoupling reusable module IR caching from this rejected `No-Fiber` backend overlay.

Maintained offline tests: `tests/perf/TestPathTraceBackend.py`, `TestPathTraceBackendNative.py`, `TestPathTraceBackendDispatch.py`, `TestPathTraceBackendRendering.py`.
