# Discover performance capabilities

Use `metallicctl --pid <PID> --json perf capabilities` against an engine started with `--debug-control`. `hello.result.methods` advertises `perf.capabilities`; an older engine that does not advertise it may return `Unsupported` for the method. This is a read-only version 1 debug request with no parameters (`{}`). It does not register cases, queue captures, run tools, or read evidence files.

`result.schemaVersion` is `1`, `result.scope` is `target-debug-service`, and `result.capabilities` is an object keyed by capability ID. Each row has `status`, `provider`, `reason`, `tool`, `repositoryScript`, `toolVersion`, and `verificationArtifact`. Unavailable metadata is `null`. A tool name or repository path identifies the responsible provider; it is not a claim about what is installed on the target host.

| Status | Meaning |
| --- | --- |
| `verified` | Evidence verifies the named capability in its declared scope. This query does not collect or import evidence, so it returns no `verified` rows today. |
| `supported-unverified` | The debug method or repository script exists; the query did not exercise it. |
| `blocked` | Availability depends on an external tool, installation, device, or other prerequisite this service has not checked. It does not establish that the operation is impossible. |
| `unsupported` | The named functionality is not implemented in the engine (for example, the perf case registry). |

RenderGraph `capture.batch` and Nsight graphics capture have separate rows. Nsight graphics capture, GPU Trace metrics export, Shader Summary export, live Source/IL hotspots, instruction dependencies, and full disassembly are also independent: succeeding at any one does not verify the others. In particular, the offline Source/IL parser is not proof of live export, and its output is not proof of instruction dependency or disassembly availability. The service does not probe Nsight or NvPerf or promote historical evidence into host verification.

## Implementation status

`perf capabilities` is the only implemented `metallicctl perf` command. `perf import`, `perf case create/list`, `perf collect`, `perf analyze`, and `perf experiment` are not implemented. Existing workload manifests and experiments remain external via [WorkloadCase.py](../Tools/Perf/WorkloadCase.py) and [ExperimentRunner.py](../Tools/Perf/ExperimentRunner.py); [NsightSource.py](../Tools/Perf/NsightSource.py) and [NvPerf.py](../Tools/Perf/NvPerf.py) remain external tools. No script output schema, build orchestration, or capture policy changes with this query.
