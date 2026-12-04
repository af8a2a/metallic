# Metallic Guidelines

- **Build & Test**: Reuse compatible configured build trees in `build*`; build only affected `--target`s without reconfiguring, cleaning, or changing compiler/SDK flags. Run commands from the workspace root (Windows x64 MSVC developer environment for `cl`/Ninja). Treat skipped GPU/SDK tests as unvalidated, not passed; stop and report unavailable runtime prerequisites.
- **Contracts & Boundaries**: Validate untrusted inputs and fallible OS/Vulkan/asset operations at actual boundaries and propagate `Result<>` errors. Trust established internal contracts downstream—do not add speculative guards, silent early returns, clamped fallbacks, or substitute resources. Preserve genuine GPU, residency, dispatch-tail, and numerical domain bounds.
- **Workspace Hygiene**: Preserve unrelated working-tree edits and third-party licenses. Keep generated captures/evidence out of source control.
