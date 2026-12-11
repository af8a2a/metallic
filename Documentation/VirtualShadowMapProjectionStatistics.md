# VSM Projection statistics

**Status: rejected as a production optimization; retained, off by default, for evidence replay only.** See [issue 11](https://github.com/af8a2a/metallic/issues/11) and the [historical experiment record](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/VirtualShadowMapProjectionStatistics.md).

The original PCF/SMRT grouped-statistics candidate regressed Projection in Sponza (−5.42% measured benefit) and Mixed (−8.37%) in discovery. Neither ran confirmation, and the Shadows and RenderGraph confidence intervals crossed zero. Shared-atomic contention, extra initialization or reduction, and register pressure remain hypotheses: the experiment did not capture SASS, register occupancy, or hardware counters to isolate a cause. Those timings are not measurements of the current compatibility path.

Both `VirtualShadowMapPass` and `VirtualShadowMapLightsPass` expose the existing `benchmarkProjectionStatistics` property as **Projection Stats (Regressed; Repro Only)**. The request still forces the per-face control instead of one-pass projection where applicable. PCF/SMRT use the original statistics layout; the Hard path retains the alternate compile identity but exits before grouped accumulation. Do not treat enabling the control as activating the historical grouped PCF/SMRT implementation on current binaries.

The original runner and captures, when preserved locally, are under `.cache/VSMProjectionStatistics/`. They are not a dependency of default builds or bundled samples. The current `virtual_shadow_map_projection_equivalence` fixture retains the explicit control arm for correctness comparisons, not performance promotion.

**Retirement condition:** At the next Projection maintenance pass, remove the setting and its dedicated variant if no active evidence replay needs them. Do not carry the candidate forward as an optimization without new filtered-path correctness results, ordinary timing evidence, and SASS or hardware counters that explain the observed cost.
