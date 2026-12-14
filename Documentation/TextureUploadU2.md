# Texture Upload U2: Batch Organization, Multi-Mip Copy Merge & Object Reuse

This document specifies the U2 texture upload architecture, configurable A/B controls, telemetry schema, and verification coverage for [`issue #28`](https://github.com/af8a2a/metallic/issues/28).

## 1. U2 Design Changes

### 1.1 Per-Image Multi-Mip Copy Merge

- Added [`CommandBuffer::copyBufferToTextureRegions(std::span<const BufferTextureRegion>)`](../Source/Runtime/Render/GAPI/RHI.h) implemented in [`VulkanRHICommandBuffer.cpp`](../Source/Runtime/Render/GAPI/Vulkan/VulkanRHICommandBuffer.cpp).
- Validates the entire region span at the boundary (non-empty, active recording, identical target `Texture` on the same device, non-zero extents, valid transfer-source buffer slices and layouts), deduplicates staging buffer retention across consecutive mip regions, and issues a single `vkCmdCopyMemoryToImageKHR` with `regionCount = regions.size()`.
- [`ScenePathTraceResources`](../Source/Runtime/Render/Streamer/ScenePathTraceResources.cpp) merges all mip uploads of each texture into one multi-region copy command when `materialTextureMergeMipCopies` is `true` (default), reducing copy commands from `totalMipRegions` (~44,140 on ZorahFull) to `residentImageCount` (~4,418 on ZorahFull). Both initial scene upload and dynamic texture mip migration (`pumpTextureMigration`) use this merged path.

### 1.2 Per-Batch Barrier Merge

- `submitTextureUploads()` collects all `Undefined -> TransferDestination` barriers across `pendingTextures` into a single `CommandBuffer::synchronize()` call before recording copies.
- `transitionUploadsForRendering()` collects all `TransferDestination -> ShaderRead` texture barriers and buffer upload barriers for the batch into a single `CommandBuffer::synchronize()` call, reducing per-batch pipeline barriers from `2 * texturesInBatch` to at most `2` (`<= 1` pre-copy + `<= 1` post-copy).

### 1.3 Command Pool, Command Buffer & Timeline Reuse

- `ScenePathTraceResources::Impl` maintains a `freeUploadBatches` slot pool alongside the bounded `uploadBatches` in-flight window (`kMaxUploadBatchesInFlight = 3`).
- Each `UploadBatch` holds its upload `CommandPool`/`CommandBuffer`, optional graphics-acquire `CommandPool`/`CommandBuffer`, and a monotonic timeline `Semaphore` (`timelineCounter`).
- A batch slot returns to `freeUploadBatches` **only** inside `retireCompletedTextureUploads()` after `timeline->currentValue() >= completionValue` is observed. Recycled slots call `CommandPool::reset()` before recording and strictly advance `copySignalValue` / `acquireSignalValue` monotonically.
- On completion (`WaitForGPU`) and on cancellation or any preparation failure (`abortAsyncPrepare()` / `clear()`), all submitted GPU batches drain via `waitForTextureUploads()`, unsubmitted pending textures/buffers/staging are revoked immediately, and recycled pools/staging pages are released so no idle upload objects remain attached to prepared scenes.

### 1.4 Configurable Batch & Staging Page Controls (No Staging Expansion)

| Property | Default | Valid Range | Effect |
| --- | --- | --- | --- |
| `materialTextureUploadBatchRegions` | `128` | `[1, 4096]` | Maximum mip/buffer regions accumulated before flushing an upload batch (supports `128 / 512 / 1024` A/B matrix while preserving safe default). |
| `materialTextureUploadBatchMiB` | `64` | `[1, 64]` | Maximum bytes per upload batch **and** `SceneUploadStagingArena` page size (`16 / 32 / 64 MiB`). Capped at `64 MiB` at the boundary so peak staging never expands beyond the original `3 * 64 MiB` ceiling. |
| `materialTextureMergeMipCopies` | `true` | `bool` | Enables per-image multi-region `copyBufferToTextureRegions(span)` (set `false` for unmerged A/B equivalence baselines). |

Invalid types or out-of-range values fail fast with `Error::InvalidArgument`. `pendingUploadByteSize()` tracks `max(sum(payloadBytes), stagingArena.usedBytes())` so inter-texture alignment padding cannot spill an extra staging page.

## 2. Attributable Telemetry (`SceneUploadStats`)

[`SceneUploadStats`](../Source/Runtime/Render/Streamer/ScenePathTraceResources.h) reports:

- Batch & command counts: `submittedBatches`, `completedBatches`, `submittedBytes`, `submittedRegions`, `textureCopyCommands`, `textureCopyRegions`, `barrierCommands`, `createdBatchSlots`, `reusedBatches`, `peakInFlightBatches`.
- Host-observed completion latencies (explicitly not GPU timestamps): `copyCompletionP50Ms`, `copyCompletionP95Ms`, `maxCopyCompletionObservedMs`, `acquireCompletionP50Ms`, `acquireCompletionP95Ms`, `maxAcquireCompletionObservedMs`.
- End-to-end & interactive stall timing: `textureWallMs`, `firstBatchSubmitToReadyMs` (first batch submission to GPU upload readiness), and `maxPumpStepMs` (longest single `pumpPrepareAsync()` call on the main thread).

## 3. Verification Coverage & Remaining Host Requirements

### Locally Validated (Standard GPU Workstation, Mapped & Native Descriptor Modes)

```powershell
MetallicRHITestsStreamingRT.exe --rhi-bindless --rhi-validation `
  --gtest_filter="*ktx2*:*scene_upload*:*bc_texture*"
```

Covered regressions in [`tests/rhi/Ktx2TextureTests.cpp`](../tests/rhi/Ktx2TextureTests.cpp) and [`tests/rhi/SceneUploadTests.cpp`](../tests/rhi/SceneUploadTests.cpp):

- `RHIRendering.ktx2_u2_batch_merge_reuse_and_ab`:
  - Direct `CommandBuffer::copyBufferToTextureRegions(span)` boundary validation and bit-exact per-mip FNV-1a byte hash parity vs single-mip copies across BC4 (`131x73`), BC5 (`67x35`), BC7 sRGB (`128x128`), BC7 linear (`7x5` NPOT), and RGBA8 (`65x33`) all the way to `1x1` mips.
  - `ScenePathTraceResources` config boundary validation, bit-exact GPU sampling parity (merged vs unmerged) across BC4/BC5/BC7, swizzles, NPOT, `1x1`, MASK, and BLEND/glass materials, slot reuse (`createdBatchSlots <= 3`), merged barriers (`<= 2 / batch`), and header-time + mid-flight corrupt/truncated KTX2 cleanup & recovery.
  - Local 128-texture (1,280-mip, ~38 MiB) KTX2 `3x3` A/B matrix (`{128, 512, 1024}` regions × `{16, 32, 64}` MiB + unmerged `128x64` control), verifying `selectedMaxDimension == 512`, `peakStagingBytes <= 3 * batchMiB`, P50/P95/max latencies, `firstBatchSubmitToReadyMs`, and `maxPumpStepMs` (`Ktx2U2BatchMatrix.json`).
- `RHIRendering.ktx2_texture_resources`, `RHIRendering.ktx2_texture_streaming*`, `RHIResource.scene_upload_pipeline`, `RHICommand.bc_texture_padded_upload`.

### Unvalidated Without Full Zorah Asset (Host-Gated Closeout Checklist)

The 51 GiB `ZorahFull` asset (4,418 KTX2 textures / 44,140 mips) is not present on standard dev/CI workstations. Final cold/warm 4,418-texture A/B decision data on ZorahFull remains **unvalidated** until executed on a ZorahFull-equipped host:

```powershell
$env:METALLIC_ZORAH_Z3_FULL = "1"
foreach ($regions in 128, 512, 1024) {
  foreach ($mib in 16, 32, 64) {
    $env:METALLIC_KTX_UPLOAD_BATCH_REGIONS = "$regions"
    $env:METALLIC_KTX_UPLOAD_BATCH_MIB = "$mib"
    $env:METALLIC_KTX_MERGE_MIP_COPIES = "1"
    MetallicRHITestsStreamingRT.exe --rhi-bindless --rhi-validation `
      --gtest_filter="RHIRendering.zorah_texture_resources"
  }
}
```
