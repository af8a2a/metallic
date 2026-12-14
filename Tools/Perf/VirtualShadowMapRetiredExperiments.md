# VSM experiment registry

[VirtualShadowMapBitset.py](VirtualShadowMapBitset.py) checks the experiment
before opening a case or launching an executable. Its live and retired sets
govern new captures. A historical protocol identifier can still be used by
`report` to verify a sealed package.

| Capture status | Experiment identifiers |
| --- | --- |
| Live | *(none)* |
| Retired | `cluster-bitset`, `directional-build`, `compact-build`, `directional-mark`, `mark-clipmaps`, `mark-page-size`, `mark-ray-pages`, `directional-projection`, `one-pass-projection` |

The old [four-arm Mark/culling experiment](VirtualShadowMapOptimization.py)
also rejects new runs. Remove retired properties from new graphs. The
`RETIRED_PROPERTIES` set includes both production and benchmark spellings.

## Compact / indirect build

The standalone `compact-build` experiment (including the 32-thread `vsmCompactMain`
candidate evaluated on 2026-12-14) failed confirmation and is **retired / archived
without adoption**. `VirtualShadowMapSettings::compactBuild` remains `false` by
default as a reproduction-only control; `instanceBuild` retains the shared
indirect-build infrastructure.

For correctness regression coverage of the retained path, run `MetallicRHITestsVSM`
with `--rhi-bindless --rhi-validation` and `--gtest_filter`:

- `virtual_shadow_map_compact_build_arguments` (10 production-kernel probes)
- `virtual_shadow_map_compact_build_equivalence` (72-state equivalence matrix)
- `virtual_shadow_map_profiling` (split `VSM build finalize` / `VSM build finalize publish` checks)

See the [split-finalize attribution and retirement decision](../../Documentation/VirtualShadowMapCompactBuild.md).

## Projection statistics

The grouped candidate regressed. Keep `benchmarkProjectionStatistics` off
in performance runs, including `compact-build`. It is a renderer replay
control with no live Bitset experiment identifier. The original local
evidence, if present, lives in `.cache/VSMProjectionStatistics/`. Builds,
samples and regression tests run without that directory.

For a current correctness check, run `MetallicRHITests` with
`--rhi-bindless --rhi-validation` and a GoogleTest filter such as
`--gtest_filter=*virtual_shadow_map_projection_statistics_mutation:*virtual_shadow_map_projection_equivalence`.
The mutation test compares reused and fresh programs when filter and control
settings change. The equivalence test checks the per-face reference against
the one-pass path, with and without debug output.

See the [retirement criteria](../../Documentation/VirtualShadowMapProductionOptimizations.md)
and [historical result](../../Documentation/VirtualShadowMapProjectionStatistics.md).
