#include "Runtime/Render/Environment/OpenEXRDecode.h"

#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void metallicSetError(char* buffer, size_t capacity, const char* message)
{
    if (buffer == NULL || capacity == 0) { return; }
    snprintf(buffer, capacity, "%s", message != NULL ? message : "Unknown OpenEXR error");
}

#if defined(METALLIC_HAS_OPENEXR_CORE) && METALLIC_HAS_OPENEXR_CORE

#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable : 4100 4127 4189 4201 4244 4245 4267 4310 4324 4389 4456 4457 4459 4505 4701 4702 4706 4996)
#endif

#include "OpenEXRCoreUnity.h"

#if defined(_MSC_VER)
#pragma warning(pop)
#endif

typedef struct MetallicEXRMemoryReader {
    const uint8_t* data;
    size_t size;
    char* errorBuffer;
    size_t errorCapacity;
} MetallicEXRMemoryReader;

static bool metallicValidateChromaticitiesC(
    const MetallicEXRChromaticities* c,
    char* outError,
    size_t outErrorCapacity)
{
    const double vals[8] = {
        (double)c->redX, (double)c->redY,
        (double)c->greenX, (double)c->greenY,
        (double)c->blueX, (double)c->blueY,
        (double)c->whiteX, (double)c->whiteY
    };
    for (int i = 0; i < 8; ++i) {
        if (!isfinite(vals[i]) || fabs(vals[i]) > 2.0) {
            metallicSetError(outError, outErrorCapacity, "OpenEXR chromaticities contain non-finite or out-of-range coordinates");
            return false;
        }
    }
    const double wx = vals[6];
    const double wy = vals[7];
    const double wz = 1.0 - wx - wy;
    if (wx <= 1e-6 || wy <= 1e-6 || wz <= 1e-6) {
        metallicSetError(outError, outErrorCapacity, "OpenEXR chromaticities white point must lie inside the positive CIE XYZ octant");
        return false;
    }

    const double rx = vals[0], ry = vals[1], rz = 1.0 - rx - ry;
    const double gx = vals[2], gy = vals[3], gz = 1.0 - gx - gy;
    const double bx = vals[4], by = vals[5], bz = 1.0 - bx - by;

    // SMPTE RP 177-1993: solve C * [Sr, Sg, Sb]^T = [Xw, 1, Zw]^T without dividing by primary y.
    const double det =
        rx * (gy * bz - gz * by) -
        gx * (ry * bz - rz * by) +
        bx * (ry * gz - rz * gy);
    if (!isfinite(det) || fabs(det) <= 1e-7) {
        metallicSetError(outError, outErrorCapacity, "OpenEXR chromaticities primaries are collinear or degenerate");
        return false;
    }

    const double Xw = wx / wy;
    const double Yw = 1.0;
    const double Zw = wz / wy;

    const double invDet = 1.0 / det;
    const double sr = (Xw * (gy * bz - gz * by) - gx * (Yw * bz - Zw * by) + bx * (Yw * gz - Zw * gy)) * invDet;
    const double sg = (rx * (Yw * bz - Zw * by) - Xw * (ry * bz - rz * by) + bx * (ry * Zw - rz * Yw)) * invDet;
    const double sb = (rx * (gy * Zw - gz * Yw) - gx * (ry * Zw - rz * Yw) + Xw * (ry * gz - rz * gy)) * invDet;
    if (!isfinite(sr) || !isfinite(sg) || !isfinite(sb) || sr <= 1e-6 || sg <= 1e-6 || sb <= 1e-6) {
        metallicSetError(outError, outErrorCapacity, "OpenEXR chromaticities white point yields non-positive primary luminance weights");
        return false;
    }
    return true;
}

static bool metallicReadEXRMetadata(
    exr_const_context_t exr,
    int partIndex,
    MetallicEXRMetadata* metadata,
    char* outError,
    size_t outErrorCapacity)
{
    memset(metadata, 0, sizeof(*metadata));

    exr_attr_chromaticities_t chroma;
    memset(&chroma, 0, sizeof(chroma));
    exr_result_t rv = exr_attr_get_chromaticities(exr, partIndex, "chromaticities", &chroma);
    if (rv == EXR_ERR_SUCCESS) {
        metadata->hasChromaticities = true;
        metadata->chromaticities.redX = chroma.red_x;
        metadata->chromaticities.redY = chroma.red_y;
        metadata->chromaticities.greenX = chroma.green_x;
        metadata->chromaticities.greenY = chroma.green_y;
        metadata->chromaticities.blueX = chroma.blue_x;
        metadata->chromaticities.blueY = chroma.blue_y;
        metadata->chromaticities.whiteX = chroma.white_x;
        metadata->chromaticities.whiteY = chroma.white_y;
        if (!metallicValidateChromaticitiesC(&metadata->chromaticities, outError, outErrorCapacity)) {
            return false;
        }
    } else if (rv != EXR_ERR_NO_ATTR_BY_NAME) {
        metallicSetError(outError, outErrorCapacity, "Malformed OpenEXR 'chromaticities' header attribute");
        return false;
    }

    float whiteLuminance = 0.0f;
    rv = exr_attr_get_float(exr, partIndex, "whiteLuminance", &whiteLuminance);
    if (rv == EXR_ERR_SUCCESS) {
        if (!isfinite(whiteLuminance) || whiteLuminance <= 0.0f) {
            metallicSetError(outError, outErrorCapacity, "OpenEXR 'whiteLuminance' header attribute must be finite and positive");
            return false;
        }
        metadata->hasWhiteLuminance = true;
        metadata->whiteLuminance = whiteLuminance;
    } else if (rv != EXR_ERR_NO_ATTR_BY_NAME) {
        metallicSetError(outError, outErrorCapacity, "Malformed OpenEXR 'whiteLuminance' header attribute");
        return false;
    }

    int32_t acesFlag = 0;
    rv = exr_attr_get_int(exr, partIndex, "acesImageContainerFlag", &acesFlag);
    if (rv == EXR_ERR_SUCCESS) {
        metadata->hasAcesImageContainerFlag = true;
        metadata->acesImageContainerFlag = acesFlag;
    } else if (rv != EXR_ERR_NO_ATTR_BY_NAME) {
        metallicSetError(outError, outErrorCapacity, "Malformed OpenEXR 'acesImageContainerFlag' header attribute");
        return false;
    }

    const char* colorSpaceAttrNames[3] = { "ocio:colorSpace", "colorSpace", "colorspace" };
    for (int i = 0; i < 3; ++i) {
        int32_t length = 0;
        const char* value = NULL;
        rv = exr_attr_get_string(exr, partIndex, colorSpaceAttrNames[i], &length, &value);
        if (rv == EXR_ERR_SUCCESS && value != NULL && length > 0) {
            size_t copyLen = (size_t)length;
            if (copyLen >= sizeof(metadata->colorSpaceName)) {
                copyLen = sizeof(metadata->colorSpaceName) - 1u;
            }
            memcpy(metadata->colorSpaceName, value, copyLen);
            metadata->colorSpaceName[copyLen] = '\0';
            metadata->hasColorSpaceName = true;
            break;
        }
    }

    return true;
}

static void metallicEXRErrorCallback(exr_const_context_t ctxt, exr_result_t code, const char* msg)
{
    void* userData = NULL;
    if (ctxt != NULL && exr_get_user_data(ctxt, &userData) == EXR_ERR_SUCCESS && userData != NULL) {
        MetallicEXRMemoryReader* reader = (MetallicEXRMemoryReader*)userData;
        if (reader->errorBuffer != NULL && reader->errorCapacity > 0 && reader->errorBuffer[0] == '\0') {
            snprintf(reader->errorBuffer, reader->errorCapacity, "%s",
                msg != NULL ? msg : exr_get_default_error_message(code));
        }
    }
}

static int64_t metallicEXRMemoryRead(
    exr_const_context_t ctxt,
    void* userData,
    void* buffer,
    uint64_t sz,
    uint64_t offset,
    exr_stream_error_func_ptr_t errorCb)
{
    (void)ctxt;
    (void)errorCb;
    const MetallicEXRMemoryReader* reader = (const MetallicEXRMemoryReader*)userData;
    if (reader == NULL || reader->data == NULL || offset > (uint64_t)reader->size) {
        return -1;
    }
    uint64_t available = (uint64_t)reader->size - offset;
    uint64_t toCopy = sz < available ? sz : available;
    if (toCopy > 0 && buffer != NULL) {
        memcpy(buffer, reader->data + offset, (size_t)toCopy);
    }
    return (int64_t)toCopy;
}

static int64_t metallicEXRMemorySize(exr_const_context_t ctxt, void* userData)
{
    (void)ctxt;
    const MetallicEXRMemoryReader* reader = (const MetallicEXRMemoryReader*)userData;
    if (reader == NULL) { return -1; }
    return (int64_t)reader->size;
}

static int metallicMatchChannelSlot(const char* name)
{
    if (name == NULL) { return -1; }
    if (strcmp(name, "R") == 0 || strcmp(name, "r") == 0) { return 0; }
    if (strcmp(name, "G") == 0 || strcmp(name, "g") == 0) { return 1; }
    if (strcmp(name, "B") == 0 || strcmp(name, "b") == 0) { return 2; }
    if (strcmp(name, "A") == 0 || strcmp(name, "a") == 0) { return 3; }
    if (strcmp(name, "Y") == 0 || strcmp(name, "y") == 0) { return 4; }
    return -1;
}

static exr_result_t metallicDecodeChunkToRgba(
    exr_context_t exr,
    int partIndex,
    const exr_chunk_info_t* chunk,
    const exr_attr_box2i_t* dataWindow,
    uint32_t width,
    uint32_t height,
    float* rgbaPixels,
    int* outSawRgb,
    int* outSawAlpha,
    int* outSawLuma)
{
    exr_decode_pipeline_t decoder = EXR_DECODE_PIPELINE_INITIALIZER;
    exr_result_t rv = exr_decoding_initialize(exr, partIndex, chunk, &decoder);
    if (rv != EXR_ERR_SUCCESS) { return rv; }

    int assigned[4] = {0, 0, 0, 0};
    int hasRgb = 0;
    for (int i = 0; i < decoder.channel_count; ++i) {
        const int slot = metallicMatchChannelSlot(decoder.channels[i].channel_name);
        if (slot >= 0 && slot < 3) { hasRgb = 1; }
    }

    const int32_t chunkOriginX = chunk->start_x - dataWindow->min.x;
    const int32_t chunkOriginY = chunk->start_y - dataWindow->min.y;
    if (chunkOriginX < 0 || chunkOriginY < 0 ||
        (uint64_t)chunkOriginX + (uint64_t)chunk->width > width ||
        (uint64_t)chunkOriginY + (uint64_t)chunk->height > height) {
        exr_decoding_destroy(exr, &decoder);
        return EXR_ERR_CORRUPT_CHUNK;
    }

    float* chunkBase = rgbaPixels + ((size_t)chunkOriginY * (size_t)width + (size_t)chunkOriginX) * 4u;
    for (int i = 0; i < decoder.channel_count; ++i) {
        exr_coding_channel_info_t* ch = &decoder.channels[i];
        int slot = metallicMatchChannelSlot(ch->channel_name);
        int isLuma = 0;
        if (slot == 4) {
            if (!hasRgb) {
                slot = 0;
                isLuma = 1;
            } else {
                slot = -1;
            }
        }
        if (slot >= 0 && slot < 4 && !assigned[slot] &&
            (ch->data_type == EXR_PIXEL_HALF || ch->data_type == EXR_PIXEL_FLOAT) &&
            ch->x_samples == 1 && ch->y_samples == 1) {
            assigned[slot] = 1;
            if (isLuma) { *outSawLuma = 1; }
            else if (slot < 3) { *outSawRgb = 1; }
            if (slot == 3) { *outSawAlpha = 1; }
            ch->user_data_type = EXR_PIXEL_FLOAT;
            ch->user_bytes_per_element = (int16_t)sizeof(float);
            ch->user_pixel_stride = (int32_t)(4u * sizeof(float));
            ch->user_line_stride = (int32_t)((size_t)width * 4u * sizeof(float));
            ch->decode_to_ptr = (uint8_t*)(chunkBase + slot);
        } else {
            ch->decode_to_ptr = NULL;
            ch->user_pixel_stride = 0;
            ch->user_line_stride = 0;
        }
    }

    rv = exr_decoding_choose_default_routines(exr, partIndex, &decoder);
    if (rv == EXR_ERR_SUCCESS) {
        rv = exr_decoding_run(exr, partIndex, &decoder);
    }
    exr_decoding_destroy(exr, &decoder);
    return rv;
}

bool metallicDecodeOpenEXRMemoryWithMetadata(
    const uint8_t* data,
    size_t size,
    float** outRgbaPixels,
    uint32_t* outWidth,
    uint32_t* outHeight,
    MetallicEXRMetadata* outMetadata,
    char* outError,
    size_t outErrorCapacity)
{
    if (outError != NULL && outErrorCapacity > 0) { outError[0] = '\0'; }
    if (outRgbaPixels != NULL) { *outRgbaPixels = NULL; }
    if (outWidth != NULL) { *outWidth = 0; }
    if (outHeight != NULL) { *outHeight = 0; }
    if (outMetadata != NULL) { memset(outMetadata, 0, sizeof(*outMetadata)); }
    if (data == NULL || size < 8 || outRgbaPixels == NULL || outWidth == NULL || outHeight == NULL) {
        metallicSetError(outError, outErrorCapacity, "Invalid OpenEXR decode arguments");
        return false;
    }

    MetallicEXRMemoryReader reader;
    reader.data = data;
    reader.size = size;
    reader.errorBuffer = outError;
    reader.errorCapacity = outErrorCapacity;

    exr_context_initializer_t init = EXR_DEFAULT_CONTEXT_INITIALIZER;
    init.error_handler_fn = metallicEXRErrorCallback;
    init.read_fn = metallicEXRMemoryRead;
    init.size_fn = metallicEXRMemorySize;
    init.user_data = &reader;

    exr_context_t exr = NULL;
    exr_result_t rv = exr_start_read(&exr, "<memory.exr>", &init);
    if (rv != EXR_ERR_SUCCESS) {
        if (outError != NULL && outError[0] == '\0') {
            metallicSetError(outError, outErrorCapacity, exr_get_default_error_message(rv));
        }
        if (exr != NULL) { exr_finish(&exr); }
        return false;
    }

    const int partIndex = 0;
    MetallicEXRMetadata metadata;
    if (!metallicReadEXRMetadata(exr, partIndex, &metadata, outError, outErrorCapacity)) {
        exr_finish(&exr);
        return false;
    }

    exr_storage_t storage = EXR_STORAGE_LAST_TYPE;
    exr_attr_box2i_t dataWindow;
    memset(&dataWindow, 0, sizeof(dataWindow));
    rv = exr_get_storage(exr, partIndex, &storage);
    if (rv == EXR_ERR_SUCCESS) {
        rv = exr_get_data_window(exr, partIndex, &dataWindow);
    }
    if (rv != EXR_ERR_SUCCESS) {
        metallicSetError(outError, outErrorCapacity, exr_get_default_error_message(rv));
        exr_finish(&exr);
        return false;
    }
    if (storage != EXR_STORAGE_SCANLINE && storage != EXR_STORAGE_TILED) {
        metallicSetError(outError, outErrorCapacity, "Deep OpenEXR images are not supported");
        exr_finish(&exr);
        return false;
    }

    const int64_t width64 = (int64_t)dataWindow.max.x - (int64_t)dataWindow.min.x + 1;
    const int64_t height64 = (int64_t)dataWindow.max.y - (int64_t)dataWindow.min.y + 1;
    if (width64 <= 0 || height64 <= 0 || width64 > 16384 || height64 > 16384) {
        metallicSetError(outError, outErrorCapacity, "OpenEXR dimensions out of supported range (1..16384)");
        exr_finish(&exr);
        return false;
    }

    const uint32_t width = (uint32_t)width64;
    const uint32_t height = (uint32_t)height64;
    const uint64_t pixelCount = (uint64_t)width * (uint64_t)height;
    const uint64_t floatCount = pixelCount * 4u;
    if (floatCount > (uint64_t)(SIZE_MAX / sizeof(float))) {
        metallicSetError(outError, outErrorCapacity, "OpenEXR image allocation overflow");
        exr_finish(&exr);
        return false;
    }

    float* pixels = (float*)calloc((size_t)floatCount, sizeof(float));
    if (pixels == NULL) {
        metallicSetError(outError, outErrorCapacity, "Out of memory allocating OpenEXR RGBA buffer");
        exr_finish(&exr);
        return false;
    }

    int sawRgb = 0;
    int sawAlpha = 0;
    int sawLuma = 0;
    if (storage == EXR_STORAGE_SCANLINE) {
        int32_t linesPerChunk = 0;
        rv = exr_get_scanlines_per_chunk(exr, partIndex, &linesPerChunk);
        if (rv == EXR_ERR_SUCCESS && linesPerChunk <= 0) { rv = EXR_ERR_CORRUPT_CHUNK; }
        for (int32_t y = dataWindow.min.y; rv == EXR_ERR_SUCCESS && y <= dataWindow.max.y; y += linesPerChunk) {
            exr_chunk_info_t chunk;
            rv = exr_read_scanline_chunk_info(exr, partIndex, y, &chunk);
            if (rv != EXR_ERR_SUCCESS) { break; }
            rv = metallicDecodeChunkToRgba(
                exr, partIndex, &chunk, &dataWindow, width, height, pixels, &sawRgb, &sawAlpha, &sawLuma);
        }
    } else {
        int32_t tileW = 0;
        int32_t tileH = 0;
        rv = exr_get_tile_sizes(exr, partIndex, 0, 0, &tileW, &tileH);
        if (rv == EXR_ERR_SUCCESS && (tileW <= 0 || tileH <= 0)) { rv = EXR_ERR_CORRUPT_CHUNK; }
        const int32_t tilesX = rv == EXR_ERR_SUCCESS ? (int32_t)(((uint64_t)width + (uint64_t)tileW - 1u) / (uint64_t)tileW) : 0;
        const int32_t tilesY = rv == EXR_ERR_SUCCESS ? (int32_t)(((uint64_t)height + (uint64_t)tileH - 1u) / (uint64_t)tileH) : 0;
        for (int32_t ty = 0; rv == EXR_ERR_SUCCESS && ty < tilesY; ++ty) {
            for (int32_t tx = 0; rv == EXR_ERR_SUCCESS && tx < tilesX; ++tx) {
                exr_chunk_info_t chunk;
                rv = exr_read_tile_chunk_info(exr, partIndex, tx, ty, 0, 0, &chunk);
                if (rv != EXR_ERR_SUCCESS) { break; }
                rv = metallicDecodeChunkToRgba(
                    exr, partIndex, &chunk, &dataWindow, width, height, pixels, &sawRgb, &sawAlpha, &sawLuma);
            }
        }
    }

    exr_finish(&exr);
    if (rv != EXR_ERR_SUCCESS) {
        free(pixels);
        if (outError != NULL && outError[0] == '\0') {
            metallicSetError(outError, outErrorCapacity, exr_get_default_error_message(rv));
        }
        return false;
    }
    if (!sawRgb && !sawLuma) {
        free(pixels);
        metallicSetError(outError, outErrorCapacity, "OpenEXR image has no supported RGB or Y half/float channels");
        return false;
    }

    if (sawLuma && !sawRgb) {
        for (uint64_t i = 0; i < pixelCount; ++i) {
            const float luma = pixels[i * 4u];
            pixels[i * 4u + 1u] = luma;
            pixels[i * 4u + 2u] = luma;
        }
    }
    if (!sawAlpha) {
        for (uint64_t i = 0; i < pixelCount; ++i) {
            pixels[i * 4u + 3u] = 1.0f;
        }
    }

    metadata.sawRgb = sawRgb != 0;
    metadata.sawAlpha = sawAlpha != 0;
    metadata.sawLuma = sawLuma != 0;
    if (outMetadata != NULL) { *outMetadata = metadata; }
    *outRgbaPixels = pixels;
    *outWidth = width;
    *outHeight = height;
    return true;
}

#else

bool metallicDecodeOpenEXRMemoryWithMetadata(
    const uint8_t* data,
    size_t size,
    float** outRgbaPixels,
    uint32_t* outWidth,
    uint32_t* outHeight,
    MetallicEXRMetadata* outMetadata,
    char* outError,
    size_t outErrorCapacity)
{
    (void)data;
    (void)size;
    if (outRgbaPixels != NULL) { *outRgbaPixels = NULL; }
    if (outWidth != NULL) { *outWidth = 0; }
    if (outHeight != NULL) { *outHeight = 0; }
    if (outMetadata != NULL) { memset(outMetadata, 0, sizeof(*outMetadata)); }
    metallicSetError(
        outError,
        outErrorCapacity,
        "OpenEXRCore is unavailable in this build (External/OpenUSD OpenEXRCoreUnity.h not present)");
    return false;
}

#endif

bool metallicDecodeOpenEXRMemory(
    const uint8_t* data,
    size_t size,
    float** outRgbaPixels,
    uint32_t* outWidth,
    uint32_t* outHeight,
    char* outError,
    size_t outErrorCapacity)
{
    return metallicDecodeOpenEXRMemoryWithMetadata(
        data,
        size,
        outRgbaPixels,
        outWidth,
        outHeight,
        NULL,
        outError,
        outErrorCapacity);
}

void metallicFreeOpenEXRPixels(float* pixels)
{
    free(pixels);
}
