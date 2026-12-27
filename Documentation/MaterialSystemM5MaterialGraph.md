# M5 MaterialGraph, Constrained SDK Frontend, and Custom Surface Closures

This document defines the M5 authoring, multi-material workflow, custom closure extension, and budget diagnostic contracts tracked by Issue #50.

## Authoring and Extensibility Scope

| Capability | Status | Contract / Alternative Path |
| --- | --- | --- |
| Arbitrary native Slang module loading (`import <user_module>;` / raw user Slang injection) | **Explicitly out of scope / Will not implement (明确不做)** | Untrusted scene and material assets never inject arbitrary Slang code into generated shader includes. This boundary is permanent to preserve security isolation, static resource/footprint reflection, zero side effects, bounded SPIR-V compilation cost, and dual-path PT/VBuffer BSDF contracts. Use the constrained extension paths below instead. |
| Constrained Custom Surface Closure Registration (`registerCustomSurfaceClosure`) | **Implemented** | Native C++ code registers named custom closures (`Source/Runtime/Material/MaterialValueIR.h`) with typed input schemas and lowering into canonical v3 Closure IR and audited GPU closure kernels in [SlabClosure.slang](../Shaders/Modules/SlabClosure.slang). Referencable from `MaterialGraph` (`CustomClosure` node), the Slang SDK (`customClosure("Name", ...)`), and `.material`/`.materialdef` assets; executes identically in PT and VBuffer with layout- and name-invariant compile keys. |
| Visual `MaterialGraph` (`Metallic.MaterialGraph` v1) | **Implemented** | Supports `OpenPBR`, `Slab`, `DielectricCoat`, `CustomClosure`, `Mix`, `Layer`, pure math/vector/procedural `Noise2D`, explicit-footprint textures (`RayCone`, `ExplicitLOD`), and 16 `float4` instance parameter slots (`0..15`). Multi-material batch apply and atomic single-step undo/redo are supported in both `Runtime/Material` and `EditorMaterialGraph`. |
| Read-only Slang SDK expression profile (`MaterialAuthoringSDK`) | **Implemented** | Closed textual grammar (`let`, `float4`, `Material`, `openPBR`, `slab`, `physicalSlab`, `dielectricCoat`, `customClosure`, `orenNayar`, `mix`, `layer`, `surface`, and pure math/texture intrinsics) lowering to the exact same canonical Value/Closure IR and compile key as `MaterialGraph`. Unsupported syntax or foreign `import` statements fail closed. |
| Multi-material scene batch compilation (`MetallicMaterialCompile`) | **Implemented** | Accepts single `.materialgraph`/`.material.slang` inputs as well as multi-material scenes (`.metallic_scene.json`, `.gltf`, `.glb`) and multi-material batch manifests (`.json` with `"materials": [...]`). Exports per-material `.materialdef`, `.material`, `.reflection.json`, and `SceneMaterials.manifest.json` transactionally; errors pinpoint `Material[index] '<name>'` and write zero partial files. |

## Recommended Extension Path (Instead of Arbitrary Native Slang Modules)

1. **Author procedural parameters & layering with `MaterialGraph` or `MaterialAuthoringSDK`**:
   - Compose `OpenPBR`, `Slab`, `DielectricCoat`, `CustomClosure`, `Mix`, and `Layer` using the pure value operations, `Noise2D`, and explicit-footprint textures (`RayCone` / `ExplicitLOD`).
   - Authoring choices that do not affect semantics (graph node IDs, node canvas positions, `Parameter` labels/defaults, `nodes` array ordering, SDK local names/whitespace) never alter `CompiledMaterialFrontend::signature`, `MaterialValueIR::hash()`, `MaterialValueProgramSet::key()`, or per-program `programKey`.
2. **Add new physical BSDF lobes via `registerCustomSurfaceClosure`**:
   - Register a `CustomSurfaceClosureDesc` (`name`, audited `kernelId`, `inputs`, `lowerToClosureIR`) in `metallic::render`.
   - For closures expressible as constrained Slab/Mix/Layer compositions, set `kernelId = kSlabCustomKernelNone` (`0`) and emit canonical v3 Closure IR from `lowerToClosureIR`.
   - For new analytical BSDF kernels, add an audited, reciprocal, energy-conserving kernel ID to [SlabClosure.slang](../Shaders/Modules/SlabClosure.slang) and [MaterialClosureIR.h](../Source/Runtime/Material/MaterialClosureIR.h) so both `ScenePathTracePass` (PT) and `VisibilityBufferDeferredPass` (VBuffer, binned and unbinned) share one implementation.

### Shipped Custom Closure Example: `OrenNayar`

The built-in registered `"OrenNayar"` closure implements the Fujii (2012) improved qualitative Oren-Nayar rough diffuse model (`kSlabCustomKernelOrenNayar = 1u` in [SlabClosure.slang](../Shaders/Modules/SlabClosure.slang)):

- Strictly reciprocal in $(\omega_i, \omega_o)$, energy-conserving ($\le \rho$ directional albedo across all grazing cosines), and reduces identically to Lambertian diffuse at `roughness == 0`.
- Shipped example assets:
  - [CustomOrenNayar.materialdef](../Asset/Materials/CustomOrenNayar.materialdef)
  - [OrenNayarClay.material](../Asset/Materials/Examples/OrenNayarClay.material)
  - [OrenNayarClay.materialgraph](../Asset/Materials/Graphs/OrenNayarClay.materialgraph)
  - [OrenNayarClay.material.slang](../Asset/Materials/Graphs/OrenNayarClay.material.slang)

## Multi-Material Workflows

### Multi-Material Apply and Atomic Undo

- Runtime helper (`Source/Runtime/Material/MaterialGraph.h`): `applyCompiledMaterialToScene(document, materialIndices, compiled, transaction, error)` validates every target index, lit-Surface compatibility, and the scene-wide 64-program budget before mutating `SceneDocument`. On failure, zero materials change and `error` pinpoints `Material[index] '<name>'`. On success, `undoMaterialBatchApply` / `redoMaterialBatchApply` restore or re-apply all N materials atomically.
- Applying a graph to several selected materials records one `MaterialBatchEditValue` in the scene history. Use `Edit → Undo Scene Edit` or focus the viewport and press `Ctrl+Z` to revert the batch. Inside Material Graph, `Ctrl+Z` and `Ctrl+S` target the graph or its SDK text according to the active mode. Each buffer has an independent history and save point.

### `MetallicMaterialCompile` Multi-Material Scene Batch Export

```powershell
# Single-material mode (unchanged)
& build/Source/MetallicMaterialCompile.exe Asset/Materials/Graphs/OrenNayarClay.materialgraph .tmp/OrenNayarClay.materialdef

# Multi-material scene or batch manifest mode
& build/Source/MetallicMaterialCompile.exe --scene <scene.metallic_scene.json|scene.gltf|batch.json> <output-dir>
```

All materials are compiled and checked against the 64-program scene budget in memory before `<output-dir>` receives any files. On error, `stderr` pinpoints `Material[index] '<name>'`, the process exits with code `1`, and no partial `.materialdef` or `.reflection.json` files are written.

## Budgets and Pinpoint Diagnostics

Every budget boundary fails closed with zero partial publication and pinpoints the offending node or material:

| Limit | Boundary | Pinpoint Diagnostic | Publication Guarantee |
| --- | --- | --- | --- |
| `<= 128` graph nodes (or `<= 128` SDK statements) | `compileMaterialGraph`, `EditorMaterialGraph::loadFromJson`, `compileSlangMaterial` | Reports total count (`N > 128`) and first overflowing node index, `node #<id>`, and `kind` (or offending SDK statement `#129`). | Output `CompiledMaterialFrontend` / editor `graph_` untouched. |
| Closure topology budget (`maxClosures = 2` strict 2-Slab profile; default `RealtimeBackendProfile`: `maxClosures = 4`, `maxOperators = 3`, `maxNormalBases = 2`, `maxLayerDepth = 2`, `maxPayloadBytes = 224`) | `lowerMaterialClosure`, `MaterialValueIR::lower`, `compileMaterialGraph` | Reports `RealtimeBackendProfile: <limit> exceeded (actual > max; offending closureNode #<idx> (<op>, graph node #<id>))`. | No lowered closure or compiled definition published. |
| `<= 16 KiB` (`16384` bytes) source / Value IR | `compileSlangMaterial`, `MaterialValueIR::parse`, `compileMaterialGraph` | Reports exact byte count (`X > 16384 bytes`) plus overflow line (`byte 16384, line L`) or first overflowing graph `node #<id>` (and `Material[i] '<name>'` in scene/batch mode). | Output untouched; zero files emitted. |
| `<= 64` unique Surface Value programs & `<= 64` unique Coverage programs per scene | `MaterialValueProgramSet::create`, `applyCompiledMaterialToScene`, `compileSceneMaterialsBatch` | Reports `Material[index] '<name>': Scene exceeds 64 custom Value programs (65 > 64)` (or Coverage programs). | `MaterialValueProgramSet::create` returns `nullptr`; live GPU `materialBinding()` and scene materials remain untouched; batch compile writes zero files. |

## Reproduction

```powershell
# CPU MaterialGraph, multi-material apply/undo, batch compile, custom closure & budget diagnostics
& build/tests/MetallicSceneTests.exe '--gtest_filter=MaterialGraph.*:MaterialAssets.*'

# CLI single-material and multi-material scene batch export
& build/Source/MetallicMaterialCompile.exe Asset/Materials/Graphs/OrenNayarClay.materialgraph .tmp/OrenNayarClay.materialdef
& build/Source/MetallicMaterialCompile.exe --scene Asset/LookDev/OpenPBRDefault/OpenPbrDefault.gltf .tmp/scene-materials

# GPU PT + VBuffer evaluation of MaterialGraph, custom OrenNayar closure asset, and 64-program budget
foreach ($mode in 'mapped', 'native') {
    $env:METALLIC_SLANG_DESCRIPTOR_MODE = $mode
    & build/tests/MetallicRHITestsMaterial.exe --rhi-bindless --rhi-validation --output-dir ".tmp/m5-graph-$mode" '--gtest_filter=*material_graph*:*material_value_compiler*:*material_closure_ir*:*material_value_closure_ir*'
}
```
