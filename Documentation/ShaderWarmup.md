# Shader warmup evidence

## Complete cold-cache measurements

For the [4/8/12-worker comparison](https://github.com/af8a2a/metallic/issues/64), collect all three groups **serially on the same physical host**, from the same checkout and configured binary, with the same Slang and driver installation, device and CPU/power settings, environment, repeat count and threshold. Keep background load comparable and record the machine configuration and collection order alongside the evidence. Matching `host.platform` and `host.python` in the summaries does not identify the machine or prove those conditions held.

For future collection, point the existing collector at the already-built compiler and give each invocation a new output directory. `--jobs` controls this measurement, not the application startup default. For example, in PowerShell:

```powershell
foreach ($jobs in 4, 8, 12) {
    python -B Tools/Perf/MeasureShaderWarmup.py --executable build-release/Source/MetallicShaderCompiler.exe --output-dir ".tmp/warmup-$jobs" --jobs $jobs --repeats 3 --threshold-seconds 10
}
```

Retain the full output directories and logs. The excluded catalog-listing process prepares generated material sources. Each timed process starts with a new, empty SPIR-V cache; the tool does not flush OS file caches. The collector exits nonzero both on failure and on a goal miss: `status: "passed"` means a valid completed measurement, while `goal_reached: false` means at least one timed repeat was not **strictly below** the threshold.

Compare the three completed summaries offline (paths can be supplied in any order):

```powershell
python -B Tools/Perf/CompareShaderWarmup.py .tmp/warmup-4/summary.json .tmp/warmup-8/summary.json .tmp/warmup-12/summary.json
```

The comparison reads only the summaries. It requires matching recorded executable, source, binary and Slang paths and SHA-256 hashes, catalog and compiler environment (except the overridden jobs variable). If Slang binaries were not inventoried, it cannot qualify the comparison. It also checks completed repeat counts, workers, successful zero-hit/zero-failure runs, and distinct recorded cache paths. A valid comparison exits zero even if no group met the threshold.

JSON output includes every complete-process wall time and each group's min/median/max. Peak working set and commit are optional, in bytes, with maxima over recorded values only and a count of contributing runs. Missing values are `null`, not zero. Setup/module/codegen sums overlap across workers and cannot be used as exclusive wall-clock phases. This comparison does not attribute time to phases, measure application native PSO creation, establish a default worker count, or provide new evidence that the ten-second target was met.
