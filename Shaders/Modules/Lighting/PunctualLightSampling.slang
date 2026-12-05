#language slang 2026
implementing LightingCore;

import ShaderCore;
using Metallic;

namespace Metallic.Lighting
{
public struct PunctualSamplingResources
{
    public StructuredBuffer<GPUPunctualLight> lights;
    public StructuredBuffer<uint4> regir;
    public Texture2D<float> pdf;
};

public static const uint kPunctualReGIRMagic = 0x52454749u;
public static const uint kPunctualReGIRHeaderRecordCount = 3u;

public uint punctualSamplingHash(uint value)
{
    value ^= value >> 16u;
    value *= 0x7feb352du;
    value ^= value >> 15u;
    value *= 0x846ca68bu;
    value ^= value >> 16u;
    return value;
}

public float punctualSamplingRandom(inout uint state)
{
    state = punctualSamplingHash(state + 0x9e3779b9u);
    return float(state & 0x00ffffffu) / 16777216.0;
}

internal float punctualIntensityLuminance(GPUPunctualLight light)
{
    float value = Metallic.WorkingColor::luminance(max(light.colorIntensity.rgb, 0.0)) *
        max(light.colorIntensity.w, 0.0);
    return isfinite(value) ? max(value, 0.0) : 0.0;
}

public float punctualLightPower(GPUPunctualLight light)
{
    const float pi = 3.14159265358979323846;
    float intensity = punctualIntensityLuminance(light);
    // The generic sampling domain contains only finite point/spot sources.
    if (light.directionType.w < 0.5) { return 0.0; }
    float solidAngle = 4.0 * pi;
    if (light.directionType.w > 1.5) {
        float innerCosine = clamp(light.spot.x, -1.0, 1.0);
        float outerCosine = clamp(light.spot.y, -1.0, innerCosine);
        // Integral of the same squared cosine ramp used by samplePunctualLight.
        solidAngle = 2.0 * pi * ((1.0 - innerCosine) + (innerCosine - outerCosine) / 3.0);
    }
    float power = intensity * solidAngle;
    return isfinite(power) && power > 0.0 ? power : intensity;
}

public float lightAverageDistanceToVolume(float distance, float radius)
{
    float denominator = max(distance + radius * 1.1547, 1e-6);
    return distance + radius * (radius / denominator) * (radius / denominator);
}

public float punctualLightTargetForVolume(GPUPunctualLight light, float3 center, float radius)
{
    float intensity = punctualIntensityLuminance(light);
    if (light.directionType.w < 0.5) { return 0.0; }
    float distance = length(light.positionRange.xyz - center);
    float averageDistance = lightAverageDistanceToVolume(distance, radius);
    // Keep support over the entire volume, including spot/range boundaries.
    // Evaluating the cone or finite range only at its center can discard lights
    // that illuminate a receiver elsewhere in the cell and bias the estimator.
    return intensity / max(averageDistance * averageDistance, 1e-6);
}

public uint punctualZCurveToLinearIndex(uint2 position)
{
    uint index = 0u;
    for (uint bit = 0u; bit < 16u; ++bit) {
        index |= ((position.x >> bit) & 1u) << (bit * 2u);
        index |= ((position.y >> bit) & 1u) << (bit * 2u + 1u);
    }
    return index;
}



internal float punctualPdfWeight(Texture2D<float> pdfTex, uint2 position, uint mipLevel, uint2 dimensions)
{
    if (position.x >= dimensions.x || position.y >= dimensions.y) { return 0.0; }
    float value = pdfTex.Load(int3(position, mipLevel));
    return isfinite(value) ? max(value, 0.0) : 0.0;
}

public bool selectLocalLightPower(Texture2D<float> pdfTex, uint count,
    inout uint seed, out uint index, out float inverseSourcePdf)
{
    index = 0u;
    inverseSourcePdf = 0.0;
    if (count == 0u) { return false; }
    uint width, height, mipCount;
    pdfTex.GetDimensions(0u, width, height, mipCount);
    if (width > 0u && height > 0u && mipCount > 0u &&
        punctualPdfWeight(pdfTex, uint2(0u), mipCount - 1u,
            max(uint2(width, height) >> (mipCount - 1u), uint2(1u))) > 0.0) {
        uint2 position = uint2(0u);
        float pdf = 1.0;
        for (int mip = int(mipCount) - 2; mip >= 0; --mip) {
            position *= 2u;
            // Texture mip extents halve independently; absent children stay zero
            // on rectangular/one-texel axes, just as in the per-load query path.
            uint2 dimensions = max(uint2(width, height) >> uint(mip), uint2(1u));
            float4 weights = float4(
                punctualPdfWeight(pdfTex, position + uint2(0u, 0u), uint(mip), dimensions),
                punctualPdfWeight(pdfTex, position + uint2(0u, 1u), uint(mip), dimensions),
                punctualPdfWeight(pdfTex, position + uint2(1u, 0u), uint(mip), dimensions),
                punctualPdfWeight(pdfTex, position + uint2(1u, 1u), uint(mip), dimensions));
            float largest = max(max(weights.x, weights.y), max(weights.z, weights.w));
            if (!(largest > 0.0)) { return false; }
            weights /= largest;
            float total = dot(weights, float4(1.0));
            if (!(total > 0.0) || !isfinite(total)) { return false; }
            weights /= total;
            float random = punctualSamplingRandom(seed);
            if (random < weights.x) { pdf *= weights.x; }
            else if (random < weights.x + weights.y) {
                position += uint2(0u, 1u); pdf *= weights.y;
            } else if (random < weights.x + weights.y + weights.z) {
                position += uint2(1u, 0u); pdf *= weights.z;
            } else {
                position += uint2(1u, 1u); pdf *= weights.w;
            }
        }
        index = punctualZCurveToLinearIndex(position);
        if (index < count && pdf > 0.0 && isfinite(1.0 / pdf)) {
            inverseSourcePdf = 1.0 / pdf;
            return true;
        }
        // A branch has already been drawn. Resampling a failed branch from the
        // uniform proposal would add an unaccounted, selection-dependent term.
        index = 0u;
        return false;
    }
    index = min(uint(punctualSamplingRandom(seed) * float(count)), count - 1u);
    inverseSourcePdf = float(count);
    return true;
}

public bool selectPunctualLightGlobal(PunctualSamplingResources resources, inout uint seed,
    out uint index, out float inverseSourcePdf)
{
    return selectLocalLightPower(resources.pdf, punctualLightCount(resources.lights), seed, index, inverseSourcePdf);
}

public bool findReGIRLightCell(StructuredBuffer<uint4> regir, float3 position, inout uint seed,
    out uint slotBase, out uint slotCount)
{
    slotBase = 0u;
    slotCount = 0u;
    uint recordCount, stride;
    regir.GetDimensions(recordCount, stride);
    if (recordCount < kPunctualReGIRHeaderRecordCount) { return false; }
    uint4 grid = regir[0];
    float4 centerSize = asfloat(regir[1]);
    uint4 metadata = regir[2];
    float jitter = asfloat(metadata.z);
    if (metadata.x != kPunctualReGIRMagic || any(grid.xyz == uint3(0u)) || grid.w == 0u ||
        metadata.y == 0u || metadata.y > recordCount - kPunctualReGIRHeaderRecordCount ||
        !all(isfinite(centerSize)) || !(centerSize.w > 0.0) || !isfinite(jitter) || jitter < 0.0) {
        return false;
    }
    float3 random = float3(punctualSamplingRandom(seed), punctualSamplingRandom(seed),
        punctualSamplingRandom(seed));
    float3 samplePosition = position + (random - 0.5) * (jitter * centerSize.w * 2.0);
    float3 origin = centerSize.xyz - float3(grid.xyz) * (centerSize.w * 0.5);
    float3 cellCoordinates = floor((samplePosition - origin) / centerSize.w);
    if (!all(isfinite(cellCoordinates)) || any(cellCoordinates < 0.0) ||
        any(cellCoordinates >= float3(grid.xyz))) {
        return false;
    }
    uint3 cell = uint3(cellCoordinates);
    uint cellIndex = cell.x + (cell.y + cell.z * grid.y) * grid.x;
    uint firstSlot = cellIndex * grid.w;
    if (firstSlot >= metadata.y || grid.w > metadata.y - firstSlot) { return false; }
    slotBase = firstSlot;
    slotCount = grid.w;
    return true;
}

public bool selectReGIRLightSlot(StructuredBuffer<uint4> regir, uint slotBase, uint slotCount, uint lightCount,
    inout uint seed, out uint index, out float inverseSourcePdf)
{
    index = 0u;
    inverseSourcePdf = 0.0;
    uint slot = slotBase + min(uint(punctualSamplingRandom(seed) * float(slotCount)), slotCount - 1u);
    uint4 data = regir[kPunctualReGIRHeaderRecordCount + slot];
    float inversePdf = asfloat(data.y);
    // An empty RIS slot consumes this draw with a zero contribution.
    if (data.x >= lightCount || !(inversePdf > 0.0) || !isfinite(inversePdf)) { return false; }
    index = data.x;
    inverseSourcePdf = inversePdf;
    return true;
}

public bool selectPunctualLight(PunctualSamplingResources resources, float3 position, inout uint seed,
    out uint index, out float inverseSourcePdf)
{
    uint count = punctualLightCount(resources.lights);
    uint slotBase, slotCount;
    if (count != 0u && findReGIRLightCell(resources.regir, position, seed, slotBase, slotCount)) {
        return selectReGIRLightSlot(resources.regir, slotBase, slotCount, count, seed, index, inverseSourcePdf);
    }
    return selectPunctualLightGlobal(resources, seed, index, inverseSourcePdf);
}
} // namespace Metallic.Lighting
