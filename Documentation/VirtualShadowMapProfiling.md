# VSM profiling and verification

Choose a single case per process. Set the manifest's `mode` to
`diagnostic` and the case's `shadowWorkDiagnostics` to true for the
[versioned counters](VirtualShadowMapsGPUProfile.md). Set
`shadowProperties.benchmarkGPUProfile` for detailed GPU timestamps and
`shadowProperties.benchmarkBuildSubstages` for their Build children.
Collect CPU attribution in a separate run. Ordinary `timing` captures must
disable validation and work diagnostics.

From the repository root, use a configured build's RHI executable, a
single-case manifest and new, separate capture and report directories.

```powershell
python -B Tools/Perf/VirtualShadowMapAcceptance.py run --exe $exe --cases $manifest --output $capture --runs 1
python -B Tools/Perf/VirtualShadowMapGPUProfile.py $capture $report
```

The acceptance runner validates every frame and seals the capture. The
report verifies the package before reducing its counters. Keep the capture
unchanged and put generated reports outside it. For performance decisions,
use independent process samples and report ordinary timing separately from
diagnostic observations.

The focused regressions use `python -B tests/perf/TestVirtualShadowMapGPUProfile.py`
and `MetallicRHITests --filter virtual_shadow_map_profiling --rhi-bindless --rhi-validation`.
The GPU fixture compares four instrumentation modes across cold, warm,
dirty and overflow frames. It fixes both the budget and the resolution
feedback controls so a change of clipmap cannot masquerade as a cache miss.
`virtual_shadow_map_resolution_pressure` exercises the feedback controller
separately.
