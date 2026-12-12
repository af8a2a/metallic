# GPU-driven MASK and BLEND coverage

`render_graph_gpu_driven_alpha_mask_render` checks the published GPUScene
bucket, the visibility ID's valid bit range, reversed-Z depth and coverage
color for the same frame. The visibility ID addresses a stream record. Depth
distinguishes the two planes without treating that record as a material ID.
The test writes front and back winner maps under each fixture's output
directory. Red marks MASK, blue marks the authored BLEND and black marks clear.

## Reproducing the 11,668 covered pixels

At 128 × 128 with a 60° vertical field of view, the projected half-width
of each unit-radius quad is `64 * sqrt(3) / distance` pixels. Counting pixel
centers gives a 110 × 110 front footprint at distance 2 and a 106 × 106 rear
footprint at 2.1. The MASK texture keeps exactly half of its footprint. The
rear can win only the exposed 53 × 106 pixels inside its smaller footprint.

| View | MASK sides | Rear alpha | Published rear bucket | MASK | Rear | Clear |
| --- | --- | --- | --- | ---: | ---: | ---: |
| Front | Both | 0 | Blend | 6,050 | 0 | 10,334 |
| Front | Both | 1 | OpaqueSingleSided | 6,050 | 5,618 | 4,716 |
| Back | Both | 0 or 1 | As above | 6,050 | 0 | 10,334 |
| Front | Front only | 0 | Blend | 6,050 | 0 | 10,334 |
| Back | Front only | 0 | Blend | 0 | 0 | 16,384 |

The rear has no texture or value program. With alpha one it satisfies the
constant-alpha optimization in [GPUScene](../Source/Runtime/Render/Subsystem/GPUScene.cpp).
Its 5,618 winners explain the original excess over the MASK-only threshold.
The older 12,100 count equals the whole front footprint. It exceeds the
measured union by 432 pixels and has no surviving per-pixel capture here.
The aggregate alone cannot assign those historical pixels to either plane.

## Regression run

On 2026-12-12 the mapped and native runs used a GeForce RTX 5070 Ti,
driver 621.01, and loaded the Khronos validation layer (API 1.4.363).
Both used `--rhi-bindless --rhi-validation`. Set
`METALLIC_SLANG_DESCRIPTOR_MODE` to `mapped` or `native` and
`METALLIC_COVERAGE_BENCHMARK_ARM=native` for the optional code-generation
test. Use a separate output directory per mode with
`--gtest_filter=*render_graph_gpu_driven_alpha_mask_render*:*material_coverage*`.

The material tests compare raster color, ray distance and shadow distance
over 62 × 62 interior pixels per step. OpenPBR covers 11 steps (42,284
pixels) and Slab covers 13 (49,972 pixels), including a closure-only edit
and removal with unchanged coverage. Both also probe BLEND at opacity
0, 0.25, 0.75 and 1.
