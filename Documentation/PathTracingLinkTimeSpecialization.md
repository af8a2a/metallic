# Path-Tracing Link-Time Specialization Experiment (O1 Constants & Types)

- **Status**: **关闭（仅保留历史结论；无生产着色器开关，关联基础设施已独立落地为 PR #131）**
- **Default**: Off-tree historical probe only (`Tools/Perf/ValidateSlangLinkTimeSpecialization.py`); production shaders unchanged
- **Promote / Reopen Criteria**: Do not adopt link-time constant/type feature gates as an O1 dead-code elimination mechanism. Reopen only if a future Slang SDK release performs link-time branch elimination at O1 prior to SPIR-V emission and beats matched static controls on both total compile+link wall time and GPU shading under [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md).
- **Historical Measurements**: 2026-10-12 / 2026-10-13 historical structural evidence (Slang 2026.18.2, O1, `OpenPBRRayQueryPathTraceGuides`); superseded by [ShaderDeadBranchCleanup.md](ShaderDeadBranchCleanup.md) and [PathTracingShaderEncapsulation.md](PathTracingShaderEncapsulation.md).
- **Registry & Equivalence Policy**: [PathTracingExperimentalBackends.md](PathTracingExperimentalBackends.md) | [PathTracingNumericalEquivalencePolicy.md](PathTracingNumericalEquivalencePolicy.md)

## Summary of Historical Findings (2026-10-12 / 2026-10-13)

- **Core result**: At O1, pinned Slang link-time constants (`extern static const`) and link-time policy types (`extern struct`) emitted the exact same final SPIR-V (up to ID renumbering normalized by `spirv-opt --compact-ids`) as matched static configurations. Resolved `OpConstantFalse` branch conditions retained their dead bodies at O1 (`449,824` instructions across `general`, `no-fiber`, and `opaque-dielectric` masks, differing only in boolean condition operands).
- **Conclusion**: Link-time specialization does not supply stronger dead-code elimination than static compilation at O1. Dead-branch elimination belongs to explicit cleanup passes (tracked in [ShaderDeadBranchCleanup.md](ShaderDeadBranchCleanup.md)) and O2 target codegen, while module-IR reuse is addressed cleanly by the opt-in persistent `.mtlir` cache and `ShaderLinkProvider` API landed in `f87081ff` (PR #131, [PathTracingShaderEncapsulation.md](PathTracingShaderEncapsulation.md)).

Maintained offline test: `tests/perf/TestSlangLinkTimeSpecialization.py`.
