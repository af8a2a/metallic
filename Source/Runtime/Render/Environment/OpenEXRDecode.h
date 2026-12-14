#pragma once

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct MetallicEXRChromaticities {
    float redX;
    float redY;
    float greenX;
    float greenY;
    float blueX;
    float blueY;
    float whiteX;
    float whiteY;
} MetallicEXRChromaticities;

typedef struct MetallicEXRMetadata {
    bool hasChromaticities;
    MetallicEXRChromaticities chromaticities;
    bool hasWhiteLuminance;
    float whiteLuminance;
    bool hasAcesImageContainerFlag;
    int32_t acesImageContainerFlag;
    bool hasColorSpaceName;
    char colorSpaceName[128];
    bool sawRgb;
    bool sawAlpha;
    bool sawLuma;
} MetallicEXRMetadata;

static inline bool metallicIsOpenEXRMagic(const uint8_t* data, size_t size)
{
    return data != NULL && size >= 4 &&
        data[0] == 0x76u && data[1] == 0x2fu && data[2] == 0x31u && data[3] == 0x01u;
}

// Decodes an OpenEXR image from memory into tightly packed linear RGBA32F pixels.
// Supports scanline and tiled EXR images across all standard OpenEXRCore compressions
// (NONE, RLE, ZIPS, ZIP, PIZ, PXR24, B44, B44A, DWAA, DWAB) and HALF/FLOAT channels.
// Validates optional header chromaticities and whiteLuminance at the decode boundary.
// On success returns true; caller must release *outRgbaPixels with metallicFreeOpenEXRPixels.
bool metallicDecodeOpenEXRMemoryWithMetadata(
    const uint8_t* data,
    size_t size,
    float** outRgbaPixels,
    uint32_t* outWidth,
    uint32_t* outHeight,
    MetallicEXRMetadata* outMetadata,
    char* outError,
    size_t outErrorCapacity);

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
