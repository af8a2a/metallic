# Streamed tangent frames

**Decision for [#69](https://github.com/af8a2a/metallic/issues/69)** — Keep the two independent packed attributes when `compactShadingAttributes` is requested. Do not ship the joint 32-bit candidate from `349ab5641`. It failed the spatial error limit in all 24 views of the lit fixture. The default, the stream file format and the normal and tangent decoders stay unchanged.

## Repeat the acceptance test

From the repository root in an existing Windows x64 build, set `$build` to the configured tree. Each run writes a new fixture, both image sequences and `GlossSweep.json` under `stream_tangent_frame_gloss_sweep`.

```powershell
cmake --build $build --target MetallicRHITests
if ($LASTEXITCODE) { throw 'Build failed' }
foreach ($mode in 'mapped','native') {
    $env:METALLIC_SLANG_DESCRIPTOR_MODE = $mode
    & "$build/tests/MetallicRHITests.exe" --rhi-bindless --rhi-validation `
        '--gtest_filter=*stream_tangent_frame_gloss_sweep' --output-dir ".cache/gloss-$mode"
    if ($LASTEXITCODE) { throw "Gloss sweep failed for $mode" }
}
```

Require the test to run, with zero failures and no skips. The shader and GPU need to support the chosen descriptor mode. The test explicitly compares both attribute settings even when `METALLIC_TEST_STREAM_COMPACT_SHADING` is set.

### What is held constant

The [fixture](../tests/rhi/StreamMaterialTests.cpp) uses one shared four-vertex quad with metal, alpha-tested and mirrored instances, an oblique tangent frame and a normal map. Roughness is 0.1 and metallic is 1. A quarter turn about Z brings the mirrored highlight into the sweep. There is no unlit patch. The test uses the same uncompressed disk page for both runs, one resident and active page at LOD 0, fixed exposure, one sun and no accumulation. It pans the camera from x = −0.5 to +0.5 at z = 3 in 24 steps and captures 256 × 128 final RGB.

Each view must change. Each of three disjoint image bands must contribute over 1,000 samples above code value 64 on each path across the sweep. The uploaded byte count must fall by 96 bytes for the four vertices. These checks catch an unmoved camera, a missed highlight and a comparison of the same format with itself.

### Error limits

Use RGB code values from 0 to 255. For each frame let D be the signed difference between corresponding compact and reference samples. The spatial mask contains any pixel with at least one nonzero RGB channel on either path. It must have over 300 pixels.

- Mean absolute channel error over the spatial mask must be below 0.5.
- Fewer than 3% of those pixels may have any channel error above 4.
- Mean absolute change in D must be below 0.7. Use the union of the current and previous masks to include disappearing highlights. The first frame has no predecessor.

## Results on `daf97e09`

Windows Debug, RTX 5070 Ti, driver 621.01, Slang 2026.18.2, Vulkan validation 1.4.363. Both descriptor modes produced identical pixels and JSON for each pair. There were 94,036 nonblack pixel samples. All rows use the same camera trajectory. The table reports the worst frame in each column.

| Pair | Mean absolute error | Peak channel error | Temporal residual | Spatial failures |
| --- | ---: | ---: | ---: | ---: |
| Current compact vs FP32 | 0.024723 | 1 | 0.046006 | 0/24 |
| Joint vs FP32 | 0.635462 | 4 | 0.351009 | 24/24 |
| Joint vs current compact | 0.652358 | 4 | 0.350925 | 24/24 |
| Joint normal only vs FP32 | 0.058293 | 1 | 0.105393 | 0/24 |
| Joint tangent only vs FP32 | 0.665822 | 4 | 0.352926 | 24/24 |

The joint candidate passed the peak-outlier and temporal tests. Its mean spatial error against the current compact representation ranged from 0.600104 to 0.652358. Small errors affected 68,345 pixels. Testing just the largest errors would have missed the regression.

### Reconstructing the rejected experiment

The regular test exercises only supported paths. The joint rows came from a temporary encode/decode substitution in a separate diagnostic build.

1. Use `packSceneTangentFrame` and its helpers from `349ab5641:Source/Runtime/Scene/GeometryEncoding.h`. Before `compactDeviceShading` moves either FP32 section, pack each normal/tangent pair. The word holds two octahedral signed 11-bit components, a 9-bit angle (0–510 with 511 reserved for a missing tangent) and the handedness bit. The basis is built from the decoded normal.
2. For this fixture only, put the same word in both existing four-byte slots and call the matching `streamFrameNormal` and `streamFrameTangent` from `349ab5641:Shaders/Features/VisibilityBuffer/StreamAttributeDecode.slang` at the two packed decode sites in [VisibilityStreamDecode](../Shaders/Modules/GPUDriven/VisibilityStreamDecode.slang). This isolates quantization and keeps the offsets, byte counts and shader bindings fixed. Leave FP32 untouched. Compare the two compact sequences directly as well as against the shared FP32 sequence.
3. To isolate each output, substitute the authored value for the other decoded attribute. Restoring both authored values gave zero pixel differences. Reversing just the handedness bit affected all 94,036 samples. The tangent-only control still constructs the tangent basis from the quantized normal, so it measures the entire tangent reconstruction path.

The current representation uses octahedral snorm16×2 plus snorm15×2 with validity and handedness. Uploads fell from 432 to 336 bytes while both allocations occupied 512 bytes. The duplicated diagnostic word measures image quality only. No four-byte residency, GPU timing, full-scene HDR or cross-LOD claims follow from this test. Reconsider the candidate after improving tangent reconstruction or introducing a tested fallback for sensitive surfaces.
