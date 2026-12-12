# VSM Projection statistics

**Rejected for production. Retained off by default for replay and the per-face correctness reference.**

## Discovery result

The [original experiment](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/VirtualShadowMapProjectionStatistics.md)
grouped PCF and SMRT statistics to reduce global atomics. Both Projection
benefit intervals were negative, so neither workload entered confirmation.

| Scene | Baseline ms | Candidate ms | Projection benefit | 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Sponza | 2.377184 | 2.500112 | −5.42% | −8.27% to −2.64% |
| Mixed | 3.959504 | 4.302712 | −8.37% | −13.06% to −3.87% |

Times are medians of process medians. Benefits and intervals use log ratios
from independent ABBA blocks, so dividing the two table entries will give a
different estimate.

The Shadows and RenderGraph intervals crossed zero. The experiment collected
no SASS, register occupancy or hardware counters to distinguish shared-atomic
contention, initialization, reduction or register pressure. These stage
timings describe the historical binaries only.

## Current control and retirement

Both `VirtualShadowMapPass` and `VirtualShadowMapLightsPass` expose
`benchmarkProjectionStatistics` as **Projection Stats (Regressed; Repro Only)**.
It selects per-face dispatch where one-pass projection would normally run.
PCF and SMRT keep regular counters. Hard retains its alternate compile
identity and exits before grouped accumulation.

The per-face arm of `virtual_shadow_map_projection_equivalence` remains a
reference for the light grid. Each background receiver needs a fully lit
shadow. A projected background writes opaque black debug data. Grid cells
that skip a local light retain the magenta clear value. The per-face arm
counts each background receiver, including those sharing a wave with
foreground geometry. A preclear alone cannot establish that ownership.

Retire the control and its dedicated variant when the per-face comparison
has an independent selector and no active replay needs the old property.
Reconsider a grouped implementation only with filtered-path correctness,
ordinary GPU timings and hardware evidence that explains the previous cost.
See the [production decisions](VirtualShadowMapProductionOptimizations.md)
and the [test and replay instructions](../Tools/Perf/VirtualShadowMapRetiredExperiments.md).
The original local runner and captures under `.cache/VSMProjectionStatistics/`
are optional and remain outside builds, samples and version control.
