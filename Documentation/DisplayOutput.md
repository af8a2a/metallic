# Display output and HDR calibration

The editor requests `HDR_scRGB` by default on Windows. The **Display Output** menu and `[DisplayOutput]` log entries distinguish the requested profile from the active profile and report the actual Vulkan format/color-space pair. Windows HDR must be on for this window and Vulkan must advertise the exact HDR pair. Otherwise the editor falls back to SDR, not to the other HDR profile.

| Profile | Swapchain pair | Output and verification |
| --- | --- | --- |
| `SDR_sRGB` | 8-bit BGRA/RGBA, sRGB preferred; `VK_COLOR_SPACE_SRGB_NONLINEAR_KHR` (0) | SDR reference is nominally 100 nits; the desktop/display controls actual brightness. WSI negotiation and SDR transfer have regression cases. |
| `HDR_scRGB` | `VK_FORMAT_R16G16B16A16_SFLOAT` (97); `VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT` (1000104002) | Absolute linear output, where 1.0 is 80 nits. A GPU readback case checks the calibration patch signal before presentation. |
| `HDR10_PQ` | `VK_FORMAT_A2B10G10R10_UNORM_PACK32` (64); `VK_COLOR_SPACE_HDR10_ST2084_EXT` (1000104008) | Compose in FP16 scRGB, then convert to BT.2020 and encode ST 2084 once. When `VK_EXT_hdr_metadata` is available, submit BT.2020/D65 mastering primaries and the configured peak; content light levels remain unspecified. Negotiation and PQ encoding have regression cases. |

## White and peak controls

- **Paper white** controls reference-white luminance for HDR content and UI. **Follow system SDR white** is opt-in and only changes the value when SDL reports a usable reading for the current window.
- **Mastering peak** is the renderer’s configured target, not a monitor measurement. The **OS-reported HDR peak** estimates display capability from SDL’s window SDR-white level and HDR headroom. It can change when the window moves displays or Windows HDR settings change. Unavailable values are not replaced with a guessed peak. **Use OS-reported peak** applies an estimate that fits the supported range and is at least as high as paper white; otherwise use a manual target. Settings above the reported peak are flagged, not automatically reduced.
- Detached ImGui windows are **SDR only**. Their scRGB previews map the selected paper white to SDR white and clip brighter content. Use the main editor window for HDR comparisons.

## Hardware acceptance

1. Enable Windows HDR on the intended display. For each of `SDR_sRGB`, `HDR_scRGB`, and `HDR10_PQ`, set `METALLIC_OUTPUT_PROFILE` to that exact string before launching the editor. Select **Built-in Sample → HDR / scRGB Calibration** (`hdr-calibration`) and record the `[DisplayOutput]` line. A fallback does not count as a verified HDR profile.
2. With a luminance meter, measure the 80/203/400/1000-nit patches in the unobstructed main viewport and record the display, OS settings, paper white, mastering target, and results. In either HDR mode the patch signal is absolute and does not change with the paper-white/mastering sliders; the physical display may tone-map or clip above its limits. In SDR, the calibration pattern normalizes by the selected paper white and clips above it; do not expect those four absolute readings from the SDR panel.
3. Move the editor between displays or change Windows HDR state, then confirm the readings and active pair refresh. Check detached previews separately as SDR. For a short switch/present smoke, launch `Metallic.exe --smoke-test` with `METALLIC_SMOKE_TEST_SAMPLE=hdr-calibration`, `METALLIC_SMOKE_TEST_FRAMES=16`, and `METALLIC_SMOKE_TEST_OUTPUT_PROFILES=1`; that last flag cycles profiles instead of holding the initial environment setting.

**Evidence status:** The [historical Windows 16-frame smoke](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/DisplayOutput.md) recorded all three Vulkan pairs and presentation. It did not measure panel luminance; the [historical ACEScg validation](https://github.com/af8a2a/metallic/blob/bc24b91d6530ddd11804585903c19acba188c308/Documentation/ACEScgMigrationValidation.md) also excluded physical HDR calibration. Fresh hardware measurement and cross-display verification for the new diagnostics are pending ([issue 55](https://github.com/af8a2a/metallic/issues/55)).
