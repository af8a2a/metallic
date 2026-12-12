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

## Stochastic BLEND in the stream rasterizer

A covered BLEND fragment wins visibility for that sample. It does not
mix foreground and background in the visibility buffer. The threshold in
[Coverage.slang](../Shaders/Modules/Material/Coverage.slang) depends on
pixel, layer, facing and the low six bits of the stream frame counter.
A material-binning change can restart that counter. Compare matching phases
from the Raster pass streaming stats, even when the preview ID advances.

`stream_material_transmission` records 64 distinct phases of an unlit red
quad over blue. It checks every phase against explicit continuation off,
the legacy on setting, binned shading and a return to default. Non-binned
comparisons require equal pixels. The existing binning tolerance is fewer
than 16 changed pixels on each 256 × 128 frame. Each phase also checks the
dark glass over a cutout, with no sky or lights.

The red interior covers x in [100,115) and y in [46,82). With a 60° vertical
field of view, a camera at (0,0,3) and the front quad spanning x from
−1 to −0.1 and y from −0.7 to 0.7, interpolation of the four vertex view
cosines gives 0.8035 to 0.9411. Linear albedo (0.8,0.05,0.05) has ACEScg
luminance 0.21149 after conversion. At alpha 0.5 the default grazing term
therefore gives opacity 0.51268 to 0.52322, with a mean of 0.51638.
Sliding an interval of that length over the 64 fractional multiples of
0.61803398875 gives 31 to 35 hits. The test allows one additional hit at
either end and 0.006 on the mean. A flat half-opacity result fails.

### Texture transfer and primaries

The uploaded base factor is in the working space. For textured BLEND the
grazing term uses the same source-space modulation as deferred shading.
The visibility remap has one descriptor index per canonical material slot,
followed by one bit per slot in groups of 32, least significant bit first.
The bit tells the shader to keep an already linear sample, matching the
compressed-view flag in scene shading. BC7 sRGB views decode in hardware.
BC7 UNORM carries linear data here. PNG defaults to sRGB for base color.
Authored transfer and primary flags remain in the material record.
MASK still uses alpha, which needs no RGB conversion.

`stream_blend_color_coverage` compares the winner masks of a tilted quad
over 64 phases and 360 interior pixels per phase. The two folded factors
distinguish the sRGB and linear interpretations of (128,64,32,254).
A neutral factor with the same luminance catches a second Rec.709 conversion.
The AP1 texture uses a tint chosen to recover the same product in AP1.
The linear and AP1 PNG cases save and bind material assets with explicit
color tags. Each `BlendColor/<case>/Mask.u8` is phase-major, then 30 rows
of 12 bytes. Its bytes are 0 or 1. `BlendColor/Comparison.json` records
counts and pairwise differences.

| Expected match | ACEScg differences | Linear Rec.709 differences |
| --- | ---: | ---: |
| sRGB factor vs equal-luminance gray | 0 | 0 |
| sRGB factor vs PNG, BC7 sRGB or AP1-tagged PNG | 0 each | 0 each |
| Linear factor vs linear-tagged PNG or BC7 UNORM | 0 each | 0 each |
| Different factors, sensitivity control | 642 | 641 |

Both descriptor modes gave these results on the GPU above. The gate allows
up to 0.1% differing winners for rounding, 0.2% for hardware sRGB decode,
and requires more than 1% for the control. The earlier shader gave 481
and 641 differences on the default PNG in ACEScg and Rec.709 respectively.
In ACEScg, bypassing PNG transfer decoding alone changed 642 winners.
Dropping the view bit changed 656 BC7 sRGB and 642 BC7 UNORM winners.
Ignoring source primaries changed 44 AP1 PNG winners. Converting the
finished working color from Rec.709 again changed 91 neutral comparisons.

### Decoded and stream probes

`zorah_stream_material_probes` preserves authored BLEND during geometry
decompression. Set `METALLIC_ZORAH_Z4_PROBES` to the cooked probe manifest.
Every view uses the phase of the decoded mapped-normal reference, including
after an optional root capture. `Blend/ProbeEvidence.json` reports both sets
of phases, reference hits and the symmetric difference over the full frame.
The per-channel checks still use the interior and the existing tolerances.
Final BLEND radiance remains diagnostic.

For the synthetic Blend fixture the previous reference forced MASK and
covered 1,539 pixels. With matching BLEND at phase 27 both imports covered
746 pixels, with zero coverage differences and zero outliers on 307 interior
pixels. Offsetting the stream by one phase produced 508 different winners.
With a full-bounds root capture the later comparison ran at phase 29 and
matched on all 745 covered pixels. These counts describe this fixture only.
