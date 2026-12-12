# SPIR-V dead-branch cleanup

**Keep `METALLIC_SPIRV_POSTPROCESS=none` as the production default for both descriptor modes.**
Use the two cleanup modes only for controlled, mapped-descriptor experiments.

The [earlier study](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/ShaderDeadBranchCleanup.md)
recorded a 7.72% paired-median reduction for one Guides workload. That result
does not establish a benefit for today's trusted inline root, other
specialization tuples or native descriptors. The
[current timing ledger](PathTracingShaderEncapsulation.md) measures the
unchanged output path. A cache hit can bypass compilation entirely, and driver
cache state can move pipeline creation time by orders of magnitude.

## Effective policy

[Mode selection](../Source/Runtime/Render/Core/SlangCompiler.cpp) first uses
the explicit request. Only `Default` reads the environment. Configure it
before starting compiler workers.

| Requested mode | Mapped descriptors | Native descriptor heap |
| --- | --- | --- |
| Unset, empty, `default` or `none` | Keep Slang's output after the usual target finalization | Same |
| `dead-branches` | Run the separate cleanup with SPIRV-Tools-opt | Reject before cache lookup |
| `slang-dead-branches` | Append downstream passes and validate with SPIRV-Tools | Reject before cache lookup |

[Request preparation](../Source/Runtime/Render/Core/SlangRequestPolicy.inc)
rejects unknown modes, a missing backend or a native cleanup request with an
explicit diagnostic. A caller cannot receive an unprocessed artifact under
a cleanup key. The effective mode and tool version belong to shader identity.
On a disk hit the ledger leaves the unexecuted phases blank. On a miss
`postprocess_ms` measures the external pass or final validation. Slang's
integrated optimization time already contributes to code generation.

## Evidence needed to change the default

Compare the same ordered defines, descriptor ABI, specialization constants,
device and application cache states. Include compilation and native creation
in separate rows, run independent processes and keep unsuccessful runs.
Compare same-workload linear HDR and every guide output at the same camera,
sampling state and residency. A smaller SPIR-V module or a faster isolated
compilation is insufficient for adoption.

The tested Debug build lacked the optional SPIRV-Tools libraries. This
decision adds no new cleanup performance or numerical equivalence claim.
[Policy tests](../tests/editor/ShaderPostprocessTests.cpp) cover default
identity, invalid modes, unavailable tools and native rejection. The
optimizer-dependent tests require a build with those libraries.
