# Production VSM paths

Use the [experiment registry](../Tools/Perf/VirtualShadowMapRetiredExperiments.md)
to check which switches a current build can exercise. The old comparison arms
remain useful for reading sealed reports.

| Stage | Current path | Runtime evidence |
| --- | --- | --- |
| Mark | Optimized receiver marking with directional level and page-size specialization | [Shader requests](../Source/Runtime/Render/Core/ShaderRequests.h) and `[VSMShader]` |
| Build | Cluster culling and page bitsets. Compact Build remains opt-in. | [Recording](../Source/Runtime/Render/Shadow/VirtualShadowMapsRecord.cpp) and `[VSMShader]` |
| Projection | One-pass projection for multiple faces with subgroup support, subject to the statistics control below. Single faces use a per-face dispatch. | [Shared projection](../Source/Runtime/Render/Shadow/VirtualShadowMapsProjection.cpp) and `[VSMOnePassShader]` |

## Rejected and retired candidates

**Grouped Projection statistics regressed in discovery.** Both passes default
`benchmarkProjectionStatistics` to false. The explicit control still provides
a per-face reference for checking receiver ownership, debug pixels and counters
against the one-pass light grid. PCF and SMRT use the regular counter path.
The alternate Hard identity does no grouped accumulation.

Keep that control only while an active replay or correctness test needs it.
Once the per-face reference has independent coverage and no replay depends on
the switch, retire its parser, inspector setting, permutation and log field
together. The [decision and measurements](VirtualShadowMapProjectionStatistics.md)
describe the historical limits and the evidence needed for a new candidate.

The old bitset, directional, Mark and one-pass switches listed as retired in
the registry cannot select the old implementations in a new capture. A
historical before/after report describes its recorded binaries.
