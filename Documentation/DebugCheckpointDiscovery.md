# Discover debug checkpoints

Run `metallicctl --pid <PID> --json rg graph` or read `hello.result.graph` before selecting a pass. Both describe the active compiled graph. Each pass and subsystem has a name, an `active` flag and `checkpointAvailability`. The `checkpoints` array lists names accepted by the registration gate. A missing name cannot be requested.

| `checkpointAvailability.status` | Meaning | Initial `capture` and `probe` |
| --- | --- | --- |
| `declared` | Active with named checkpoints | `unknown` |
| `inactive` | Outside the active graph | `unsupported` |
| `notDeclared` | Active with no registered names | `unsupported` |

## What actually ran

`checkpointEvidence` identifies the newest retained successful sample for this graph ID and generation. The sample must have reached GPU completion (`Ready`). Recording, cancellation, failure, untracked execution and out-of-order completion cannot substitute for that sample.

Look up `node.checkpointResources[checkpoint]`. The array describes the **first** visit in that execution, when pending requests would have been consumed. An empty array means the point ran without bindings. A missing key means the point was not observed. Resources from earlier frames or later visits are never merged into the array.

- Use the exact `id`, `kind`, `layout`, numeric `state` and `allocation` reported by the owner. Graph-level `resources` alone cannot establish availability at a boundary.
- Textures report `width`, `height`, `depth` and `format`. Buffers report the owner view’s byte `offset` and `size` and the allocation’s `structureStride`. Use the selected schema stride when counting elements.
- `capture` and `probe` are independent booleans per resource. A `reason` may explain a restriction. A raw buffer with `requiresLayout` needs an explicit registered layout. A typed probe needs a compatible u32, i32 or f32 field.
- Each operation on the node is `available` if at least one observed binding supports it. With no match it stays `unknown` while a declared point is unobserved, and becomes `unsupported` when all points were observed.
- A request still validates the current execution, allocation, field and range, queue, texture ROI or slice and byte budgets. A subsequent frame can take a different path. Use the returned generation and allocation for stale-handle checks where appropriate.

An older service may omit these fields. Without a compiled graph or a retained completed sample, do not infer per-resource support. The [control plane guide](DebugControlPlane.md) lists built-in publishers and CLI examples.
