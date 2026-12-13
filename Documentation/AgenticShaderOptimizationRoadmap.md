# Agentic shader optimization roadmap

## 7. Performance controls

This update covers the command surface proposed in [section 7 of the archived roadmap](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/AgenticShaderOptimizationRoadmap.md). The [command guide](PerfCapabilities.md) gives the live and offline protocols.

| Original proposal | Available now | Remaining work |
| --- | --- | --- |
| `perf capabilities` | Four-state discovery per target service | Attach verified tool versions and evidence from the host |
| `perf case create/list` | Register frozen early and late software raster inputs. Export manifests locally. | Persistent replay across sessions and other workloads |
| `perf collect` | Bounded debug job for bin counters and indirect arguments | External profiler scheduling and imports |
| `perf analyze` | Analyze a case-bound job or reduce validated timing arrays offline | Source hotspots, dependencies and native instruction attribution |
| `perf import` | Existing offline scripts | Typed evidence import |
| `perf experiment` | Python controls execution and can call the CLI during verification | Client experiment command |

A diagnostic bin collection alone cannot determine whether a candidate improves performance. Use ordinary timing runs and keep the runner's workload identity, instrumentation, correctness and noise checks.
