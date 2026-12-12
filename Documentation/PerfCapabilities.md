# Discover performance capabilities

Use `metallicctl --pid <PID> --json perf capabilities` against an engine started with `--debug-control`. `hello.result.methods` advertises `perf.capabilities`; an older engine that does not advertise it may return `Unsupported` for the method. This is a read-only version 1 debug request with no parameters (`{}`). It does not register cases, queue captures, run tools, or read evidence files.

`result.schemaVersion` is `1`, `result.scope` is `target-debug-service`, and `result.capabilities` is an object keyed by capability ID. Each row has `status`, `provider`, `reason`, `tool`, `repositoryScript`, `toolVersion`, and `verificationArtifact`. Unavailable metadata is `null`. A tool name or repository path identifies the responsible provider; it is not a claim about what is installed on the target host.

| Status | Meaning |
| --- | --- |
| `verified` | Evidence verifies the named capability in its declared scope. This query does not collect or import evidence, so it returns no `verified` rows today. |
| `supported-unverified` | The debug method or repository script exists; the query did not exercise it. |
| `blocked` | Availability depends on an external tool, installation, device, or other prerequisite this service has not checked. It does not establish that the operation is impossible. |
| `unsupported` | The named functionality is unavailable in this engine. |

RenderGraph `capture.batch` and Nsight graphics capture have separate rows. Nsight graphics capture, GPU Trace metrics export, Shader Summary export, live Source/IL hotspots, instruction dependencies, and full disassembly are also independent: succeeding at any one does not verify the others. In particular, the offline Source/IL parser is not proof of live export, and its output is not proof of instruction dependency or disassembly availability. The service does not probe Nsight or NvPerf or promote historical evidence into host verification.

## Register a live diagnostic case

Use a running engine with debug control and a stream-backed visibility buffer. Select hybrid rasterization with cluster prebinning and software rasterization enabled. Let the view settle, then freeze the raster snapshot through `benchmarkFreezeStreaming`. The service must observe a successfully completed frozen frame. The method table in `hello` lists the commands supported by the target binary.

```powershell
$target = @('--pid', $EnginePid, '--json')
$hello = metallicctl @target hello | ConvertFrom-Json
$target += @('--session', $hello.result.session)
$created = metallicctl @target perf case create --workload GPUDriven.Raster.Early.Software --state frozen --out Early.json | ConvertFrom-Json
$caseId = $created.result.id
metallicctl @target perf case list
$job = metallicctl @target perf collect --case $caseId --backend debug --level bins --count 1 --wait | ConvertFrom-Json
metallicctl @target perf analyze --case $caseId --job $job.result.job
metallicctl @target capture export $job.result.job --out EarlyCapture
```

Choose a new manifest path and a new export directory. The client verifies the case digest before creating the file. It uses `perf-case-<id>.json` by default and preserves existing files. A failed local write leaves the registered case available through `perf case list`. Repeat creation with a fresh output name to export it again.

The early and late workloads are `GPUDriven.Raster.Early.Software` and `GPUDriven.Raster.Late.Software`. Each selects its corresponding `AfterStreamEarlyBins` or `AfterStreamLateBins` checkpoint. Use `--pass NAME` to disambiguate active passes. A case binds the session, graph, generation, pass, workload, checkpoint, freeze epoch and observed raster settings, including the input SPIR-V fingerprint. Re-freezing advances the epoch. The manifest uses the debug protocol's lossless integer encoding. The SHA-256 ID covers the compact, decoded JSON object without the `id` field.

- A graph generation can hold up to 16 distinct cases. Repeating the same creation returns the same ID. Changing graph or generation clears this registry. Sessions, generation and job retention follow the debug protocol.
- The server queues one capture of a 16-word cluster header and three indirect-dispatch words starting at element 12 of the arguments buffer, 76 bytes total. It checks the identity again when recording and honors the existing capture and queue budgets. `--wait` polls the job with the normal timeout and cancellation behavior.
- `perf analyze` reports the four hardware bin counts summed, software bin count, capacity, dimensions, candidates, overflow, active groups and indirect dispatch from that job. On overflow, hardware can scan group masks. Bin counts alone cannot establish work actually executed. A zero-sized late dispatch is valid.
- An unregistered workload or backend returns `Unsupported`. Insufficient budgets or a count other than one return `BudgetExceeded`. A stale generation, changed raster state or job from another case returns `StaleHandle`. Missing evidence uses `NotReady` or `NotCaptured`. Use the error code in the JSON response together with the process exit status.

This capture is diagnostic. It measures neither elapsed GPU time nor optimization benefit. The service accepts no build commands, arbitrary resource expressions, file paths or profiler invocations through the perf methods.

## Reduce timing evidence offline

```powershell
python Tools/Perf/WorkloadCase.py verify <evidence> --perf-ctl <path-to-metallicctl>
python Tools/Perf/ExperimentRunner.py verify <experiment> --perf-ctl <path-to-metallicctl>
```

Both commands use `metallicctl --json perf analyze --spec <temporary-file>` when the option is present. The client reads a `metallic-workload-timings-v1` object with exactly six fields. In addition to `protocol`, it has `rounds` (1–3), `sampleFrames` (8–512 per round), and equally sized `graphGpuMs`, `softwareEarlyMs` and `softwareLateMs` arrays of finite, nonnegative samples. Each graph time and the median software total must be positive. The reducer adds early and late per frame before taking the median. It returns sample counts and medians in the existing four timing fields. Python validates the response and retains the existing report format. Identity checks, run order, A/A noise, correctness gates and decisions stay in the runner.

The offline reducer can run without a GPU or debug service. Set `METALLIC_TEST_PERF_CTL` to the built client path to exercise it in the WorkloadCase and ExperimentRunner tests. For live validation, [PerfCaseE2E.ps1](../tests/debug/PerfCaseE2E.ps1) compares both phases with exported GPU bytes on an already running frozen pass. The `hybrid_raster_perf_case` RHI test checks the GPU path in-process.

## Remaining work

Profiler import, live Nsight collection, source analysis and experiment orchestration remain external. [NsightSource.py](../Tools/Perf/NsightSource.py) and [NvPerf.py](../Tools/Perf/NvPerf.py) each have their own prerequisites. See the [implementation status](AgenticShaderOptimizationRoadmap.md).
