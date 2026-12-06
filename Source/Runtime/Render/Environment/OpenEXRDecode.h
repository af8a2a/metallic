#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Decodes an OpenEXR image from memory into tightly packed linear RGBA32F pixels.
// Supports scanline and tiled EXR images across all standard OpenEXRCore compressions
// (NONE, RLE, ZIPS, ZIP, PIZ, PXR24, B44, B44A, DWAA, DWAB) and HALF/FLOAT channels.
// On success returns true; caller must release *outRgbaPixels with metallicFreeOpenEXRPixels.
bool metallicDecodeOpenEXRMemory(
    const uint8_t* data,
    size_t size,
    float** outRgbaPixels,
    uint32_t* outWidth,
    uint32_t* outHeight,
    char* outError,
    size_t outErrorCapacity);

void metallicFreeOpenEXRPixels(float* pixels);

#ifdef __cplusplus
}
#endif
