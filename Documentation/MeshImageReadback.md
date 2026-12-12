# Mesh image reads and displaced normals

[Issue #38](https://github.com/af8a2a/metallic/issues/38) describes a historical
resident mesh shader. The production renderer has used a unified stream path
since [b91fecf6](https://github.com/af8a2a/metallic/commit/b91fecf61ee722b3e7d2435b124a56dc7ff4c90b).
The following checks separate current rendering, descriptor reads and archived
shader execution. All local runs used Windows x64 Debug, an RTX 5070 Ti with
driver 621.01, Slang 2026.18.2 and Vulkan validation layers (VVL) 1.4.363
when enabled.

## Current streamed path

On `daf97e09` both descriptor modes failed 16 of 32 ordinary and 48 of 96
recursive comparisons. All failures were in `shadingNormal`. Each foreground
pixel had the same RGB (127, 127, 255), the normal of the original plane.
The masks agreed with explicit displacement. Across the 64 failed pairs
440,176 pixels exceeded four levels of per-channel error in each mode.

The [surface decoder](../Shaders/Modules/VisibilityBufferSurfaceDecode.slang)
copied the original triangle normal before loading the tessellated domain.
Loading its packed normal updated only `hit.geometryNormal`. The shader now
sets `hit.normal` there too, before constructing the tangent frame. Ordinary
triangles still interpolate vertex normals.

With just this shader change and the same test executable, all 64 normal
comparisons passed in each mode and the 64 base-color PNGs retained their
original bytes. The [expanded tests](../tests/rhi/TessellationTests.cpp)
keep fixtures in separate directories, give each baked reference its own
stream path, and save both images even on success. `comparisons.csv` records
the sum of absolute 8-bit RGB errors. Divide by three times the pixel count
to get the mean absolute error.

| 193 × 157 comparison | Cases per mode | Minimum covered | Worst mean | Pixels over 4 |
| --- | ---: | ---: | ---: | ---: |
| Ordinary displacement | 32 | 5,438 | 0.0065454 | 0 |
| Recursive displacement | 96 | 5,433 | 0.0055554 | 0 |

The test requires at least 3,000 covered pixels, a mean at most 1 and at
most 1% of pixels over four levels in any channel. The rows include both
views, perspective and orthographic projections, mirrored unbinned and
ordinary binned draws, two edge sizes and both values of the ignored legacy
depth property. Recursion covers split depths 1 through 3. These are
comparison counts. The test renders eight frames per image. Flattening the last
surface changed 8,415 pixels in each test and undo restored the original
image exactly.

All 128 image pairs and both CSV files match byte for byte across the
four runs. Only the descriptor mode and validation setting varied. There
were no validation messages. The VVL-enabled native recursive run
completed in 85.702 seconds, the corresponding mapped run in 84.864
seconds. These timings identify the validation runs and include shader
compilation, file output and setup.

## Independent descriptor reads

[MeshImageReadback.slang](../tests/rhi/shaders/MeshImageReadback.slang)
runs one probe body in compute and mesh stages. The mesh emits zero
primitives and writes directly to a readback buffer. Each stage gets
dimensions, loads every RGBA8 texel and evaluates the production
`tessMaterial` / `tessHeight` path. The first tap checks the bilinear
repeat seam at UV zero. Other taps use texel centers.

- A 65 × 65 image and a 17 × 9 image swap slots 0 and 1. Each slot runs
  uniformly and with alternating indices within a subgroup.
- Heap capacities 2 and 13 put the table and result buffers at 2/3 and
  13/14. Both modes run inside one process with explicit compiler settings
  and the Slang disk cache disabled for the probe.
- All 140,096 records agreed with the CPU for dimensions and packed RGBA8.
  Maximum absolute height error was 1.33 × 10⁻⁸ against a double-precision
  reference. The test bound is 10⁻⁵. The recorded bytes for each image
  agreed across stages, slot order, access patterns, layouts and modes.
- Separate one-bit and width faults were both detected at mesh slot 1,
  alternating access, texel 12. The width check precedes the image load.

The test writes the exact pipeline inputs, a CSV and eight binary files.
Each binary contains four spans of 4,378 records in compute-uniform,
compute-alternating, mesh-uniform, mesh-alternating order. Each span
contains slot 0 followed by slot 1 in row-major order. Each record is
three little-endian uint32 values (width, height and RGBA with red in the
low byte) and a float32 displacement.

| Pipeline input | Bytes | SHA-256 |
| --- | ---: | --- |
| Mapped compute | 8,440 | `902c40ddab3165560b6d64c309d746110b92a1e622e612d5957ba74265ab5fd9` |
| Mapped mesh | 8,524 | `2efa446feabdb49f08b5455025894639b4af416e7966dab803513a2b5a6f2d8d` |
| Native compute | 9,180 | `c692e616848e1c3ba76da0596630dc0cb6274b9796651168b0c1c04164ce2e8f` |
| Native mesh | 9,264 | `f4b2e39269e04673c1d15ae4d1711e99e07383e58b3662139e1a3d2640add78e` |

All four inputs contain two `OpImageQuerySizeLod` and five `OpImageFetch`
instructions each. The mapped modules use descriptor arrays with
`NonUniform` decorations. The native modules use `DescriptorHeapEXT` and
`ResourceHeapEXT` with untyped pointers, without those decorations. See
[Vulkan descriptor heap access](https://docs.vulkan.org/spec/latest/chapters/descriptorheaps.html)
for the two binding paths. All six modules including both fragment inputs
passed `spirv-val --target-env vulkan1.4 --scalar-block-layout`. Hashes
identify this run and can change with the compiler or device layout.

## Archived resident code

The [original record](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/NativeResidentImageInvestigation.md)
reports native failures in **both** debug views with driver 617.42. It
counts 32 ordinary and 96 recursive resident cases **in addition** to
the streamed cases. Those four runs had VVL off. Its native recursive
VVL attempt timed out at 300 seconds and remains unvalidated.

A separate local harness replayed task, mesh and fragment stages from
[470982fe](https://github.com/af8a2a/metallic/blob/470982feae846325d065296a4b737f4363e30f52/Shaders/Features/VisibilityBuffer/VisibilityTessellationResident.slang).
Each module was compiled from `VisibilityBuffer.slang` with the archived
shader tree, Slang 2026.18.2, SPIR-V 1.6 and row-major layout. The mesh
and task stages used `spvMeshShadingEXT` and `spvGroupNonUniformBallot`.
Native added `spvDescriptorHeapEXT`. The current C++ normalizer reproduced
the archived native mesh input exactly, 60,836 bytes with SHA-256
`7b10c4138cf7c3ababecf107c33569269a112a7f8d8139a38738b366495b4826`.
It has one size query, four image fetches and no 64-bit integer type.
The 52,792-byte mapped mesh has SHA-256
`c5fb6fc3019d67497d8c39efb9e55f9ee62d2e6c9b734a997eba8f09fd52c1d5`.
The fragment modules match each other byte for byte.

The current module boundary rejects opaque size expressions. For this
experiment a local harness verified that every `OpConstantSizeOfEXT`
named the matching runtime array element and checked the device sizes.
It evaluated strides on a **separate copy** for validation. Vulkan received
the original normalized bytes. Three configurations covered the change
in buffer addressing since the report.

| Configuration | Buffer offset at slot i after C reserved images | Buffer index |
| --- | --- | --- |
| Archived arrays, packed buffers | 32 C + 16 i | 2 C + i |
| Archived arrays, buffers spaced by 32 bytes | 32 (C + i) | Native 2 (C + i), mapped C + i |
| Current literal strides, buffers spaced by 32 bytes | 32 (C + i) | C + i |

The last row used the current unmodified RHI and Slang's
`-spirv-resource-heap-stride 32 -spirv-sampler-heap-stride 32`. Its
native mesh input is 60,804 bytes with SHA-256
`0c9b9ed8a99c21b2620e1b8b85ff13d8df18cc0aa9ce5e9e339fecc23903540c`.
Both sets of modules passed SPIR-V validation. The archived fragment
stage declares `Geometry`. An initial diagnostic device omitted that
feature and produced a VVL warning. All three configurations were rerun
with the feature enabled. Only the reruns are counted below.

Each configuration ran in both descriptor modes, with VVL off and on.
Each run used the same height texture and two source triangles as the
current fixture. It recorded visibility IDs, domain data, debug color and
depth for 64 camera, split, edge and depth settings with the height
texture at index 0 or 1. Three controls used capacity 13 instead of 2,
including one with displacement disabled. The resulting 131 files per
run matched across all 12 runs. No validation messages were recorded.
Zero displacement changed 5,487 pixels in the control.

For each displaced capture an independent CPU rasterization of the baked
triangles agreed on coverage. The largest absolute UV error was below
0.00009 and the largest absolute depth error was below 0.000008.
Reprojecting the GPU's domain coordinates at mip zero and decoding its
packed normals gave these worst-case differences from the current baked
reference PNGs.

| Offline projection | Worst mean | Pixels over 4 | Failed comparisons per slot and mode |
| --- | ---: | ---: | ---: |
| Base color | 0.053585 | 86 | 0 / 64 |
| Shading normal | 0.015203 | 0 | 0 / 64 |

This local replay covers the retired raster stages. The projections omit
the old renderer's full material and LOD processing. On 621.01 the
original mesh input produced the same attachments as the mapped input.
This leaves the 617.42 driver and compiler attribution unresolved.
The replay code and legacy heap adaptations were removed after the
experiment. The production descriptor ABI, normalizer and stage
selection are unchanged.

## Reproduce the current tests

From the repository root, point `$tests` at the configured test executable.
Use a new output directory for every run. A missing mesh or descriptor
heap capability counts as unvalidated.

```powershell
$tests = 'build/tests/MetallicRHITests.exe'
$filter = '*tessellation_displacement_render:*tessellation_recursive_render'
$prior = $env:METALLIC_SLANG_DESCRIPTOR_MODE
try {
    $env:METALLIC_SLANG_DESCRIPTOR_MODE = 'native'
    & $tests --rhi-bindless --rhi-validation --gtest_filter='*mesh_image_descriptor_readback' --output-dir .cache/mesh-read
    if ($LASTEXITCODE) { throw "Mesh readback failed" }
    foreach ($mode in 'native', 'mapped') {
        $env:METALLIC_SLANG_DESCRIPTOR_MODE = $mode
        foreach ($vvl in '--rhi-no-validation', '--rhi-validation') {
            & $tests $vvl "--gtest_filter=$filter" --output-dir ".cache/tess-$mode-$vvl"
            if ($LASTEXITCODE) { throw "Displacement failed for $mode $vvl" }
        }
    }
} finally {
    $env:METALLIC_SLANG_DESCRIPTOR_MODE = $prior
}
```
