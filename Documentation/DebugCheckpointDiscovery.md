# Discover debug checkpoints

Use `metallicctl --pid <PID> --json rg graph` before choosing a `--pass` and `--checkpoint`. `hello` includes the same graph in `result.graph`. The active compiled graph is the source of truth: an active pass normally declares `AfterPass` by default, and individual passes can override that list. Inactive nodes are still listed so they can be distinguished from a misspelled pass name.

The existing `active` and `checkpoints` fields are unchanged. For passes and subsystems, the additive `checkpointAvailability` object describes the registration gate:

| `status` | Meaning | `capture` / `probe` |
| --- | --- | --- |
| `declared` | Active, with named checkpoints in `checkpoints` | `unknown` |
| `inactive` | Not in the active graph | `unsupported` |
| `notDeclared` | Active but no named checkpoints are declared | `unsupported` |

An unlisted name is not registered, even on a pass marked `declared`. A listed name can pass the checkpoint registration check; it does **not** guarantee that the boundary runs on a given frame, that a given resource is bound and initialized there, or that the resource, requested range, and command queue support capture or probe. These checks happen at runtime. The graph-wide `resources` list is not a list of resources available at each checkpoint.

Older engines may omit `checkpointAvailability`; do not interpret a missing field as `unsupported`. If no graph is compiled, there are no node capabilities to discover.
