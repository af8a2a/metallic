# Display output and HDR calibration

The editor requests `HDR_scRGB` by default on Windows. The **Display Output** menu and `[DisplayOutput]` log entries distinguish the requested profile from the active profile and report the actual Vulkan format/color-space pair. Windows HDR must be on for this window and Vulkan must advertise the exact HDR pair. Otherwise the editor falls back to SDR, not to the other HDR profile.

| Profile | Swapchain pair | Output and verification |
| --- | --- | --- |
| `SDR_sRGB` | 8-bit BGRA/RGBA, sRGB preferred; `VK_COLOR_SPACE_SRGB_NONLINEAR_KHR` (0) | SDR reference is nominally 100 nits; the desktop/display controls actual brightness. WSI negotiation and SDR transfer have regression cases. |
| `HDR_scRGB` | `VK_FORMAT_R16G16B16A16_SFLOAT` (97); `VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT` (1000104002) | Absolute linear output, where 1.0 is 80 nits. A GPU readback case checks the calibration patch signal before presentation. |
| `HDR10_PQ` | `VK_FORMAT_A2B10G10R10_UNORM_PACK32` (64); `VK_COLOR_SPACE_HDR10_ST2084_EXT` (1000104008) | Compose in FP16 scRGB, then convert to BT.2020 and encode ST 2084 once. When `VK_EXT_hdr_metadata` is available, submit BT.2020/D65 mastering primaries and the configured peak; content light levels remain unspecified. Negotiation and PQ encoding have regression cases. |

## White and peak controls

On Windows, the editor [queries the monitor containing the main window](../Source/Editor/WindowsDisplayLuminance.cpp) when it creates or refreshes the swapchain. DXGI reports the active color space and absolute peak (`MaxLuminance`). Windows DisplayConfig reports SDR white for the matching display target. These readings are independent: an unavailable white does not erase a valid peak, and a peak below system white does not mean HDR is off. Other platforms use SDL window properties for white and HDR headroom.

- **Paper white** controls reference-white luminance for HDR content and UI. **Follow system SDR white** is opt-in and only changes the value when the current display reports a usable reading.
- **Mastering peak** is the renderer’s configured target, not a monitor measurement. **Use OS-reported peak** applies an available estimate only if it fits the supported range and is at least as high as the selected paper white. Settings above the reported peak are flagged, not automatically reduced.
- Detached ImGui windows are **SDR only**. Their scRGB previews map the selected paper white to SDR white and clip brighter content. Use the main editor window for HDR comparisons.

## Hardware acceptance

1. Enable Windows HDR on the intended display. For each of `SDR_sRGB`, `HDR_scRGB`, and `HDR10_PQ`, set `METALLIC_OUTPUT_PROFILE` to that exact string before launching the editor. Select **Built-in Sample → HDR / scRGB Calibration** (`hdr-calibration`) and record the `[DisplayOutput]` line. A fallback does not count as a verified HDR profile.
2. With a luminance meter, measure the 80/203/400/1000-nit patches in the unobstructed main viewport and record the display, OS settings, paper white, mastering target, and results. In either HDR mode the patch signal is absolute and does not change with the paper-white/mastering sliders; the physical display may tone-map or clip above its limits. In SDR, the calibration pattern normalizes by the selected paper white and clips above it; do not expect those four absolute readings from the SDR panel.
3. Move the editor between displays or change Windows HDR state, then confirm the readings and active pair refresh. Check detached previews separately as SDR. For a short switch/present smoke, launch `Metallic.exe --smoke-test` with `METALLIC_SMOKE_TEST_SAMPLE=hdr-calibration`, `METALLIC_SMOKE_TEST_FRAMES=16`, and `METALLIC_SMOKE_TEST_OUTPUT_PROFILES=1`; that last flag cycles profiles instead of holding the initial environment setting.

**Evidence status:** The [Windows smoke](ACEScgMigrationValidation.md#hdr-output) logged 28 successful presents, including in-process profile switching. The [patched two-display test](ACEScgMigrationValidation.md#moving-the-main-window-between-two-hdr-displays) confirmed that white and peak refreshed in both directions for all three profiles (576/576 presents without explicit resizing). [GPU readbacks](ACEScgMigrationValidation.md#gpu-signal-checks) verified the four neutral signals in FP16 and packed HDR10. They do not measure physical luminance, which remains unverified ([issue 55](https://github.com/af8a2a/metallic/issues/55)).

### Record physical luminance

Use an interactive session, not the short smoke run. In the main window, open the calibration sample and close menus covering the viewport. The [upper half of the pattern](../Shaders/Modules/Core/DisplayOutput.slang#L55) has four neutral patches, left to right. Place the meter at 25% of the **pattern** height and at 12.5%, 37.5%, 62.5% and 87.5% of its width. Exclude letterboxing and editor chrome. Use the same viewport size, display preset and stabilization interval for all profiles.

| Signal at the patch center | 80 nit | 203 nit | 400 nit | 1000 nit |
| --- | ---: | ---: | ---: | ---: |
| Expected [linear HDR composition](../Shaders/Features/PostProcess/FinalBlit.slang#L98), before any PQ conversion | 1 | 2.5375 | 5 | 12.5 |
| Expected SDR sRGB code (8-bit, paper white 203 nits) | 168 | 255 | 255 | 255 |

Copy the following table into the run record. Attach the active `[DisplayOutput]` line for each row and note the meter model, panel, OS HDR and SDR-white settings, viewport size and any display tone mapping. Enter **meter readings in cd/m²** only. Leave missing measurements blank. If the active profile changes during the sequence, record the transition and repeat that row.

| Active profile | Left | Center-left | Center-right | Right | Observed clipping or roll-off |
| --- | --- | --- | --- | --- | --- |
| `SDR_sRGB` | | | | | |
| `HDR_scRGB` | | | | | |
| `HDR10_PQ` | | | | | |

For HDR, report the measured minus nominal luminance for each patch. For SDR, compare the last three patches to the displayed white at this setting, not to the HDR nit labels. Neither the OS estimate nor a PPM preview is a meter reading.
