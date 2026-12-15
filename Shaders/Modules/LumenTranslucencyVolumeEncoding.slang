#language slang 2026
module LumenTranslucencyVolumeEncoding;

import WorkingColor;

namespace Metallic.Lumen
{
public struct LumenTranslucencyVolumeSH
{
    public float4 red;
    public float4 green;
    public float4 blue;
};

// UE6 TranslucencyVolumeEncoding.ush, EncodeTranslucencyVolumeSH / DecodeTranslucencyVolumeSH.
// Stores band-0 RGB in ambient and working-space luminance-weighted band-1 in directional.
public void encodeLumenTranslucencyVolumeSH(
    float4 red, float4 green, float4 blue,
    out float3 ambient, out float3 directional)
{
    ambient = float3(red.x, green.x, blue.x);
    directional = float3(
        Metallic.WorkingColor::luminance(float3(red.y, green.y, blue.y)),
        Metallic.WorkingColor::luminance(float3(red.z, green.z, blue.z)),
        Metallic.WorkingColor::luminance(float3(red.w, green.w, blue.w)));
}

public LumenTranslucencyVolumeSH decodeLumenTranslucencyVolumeSH(float3 ambient, float3 directional)
{
    LumenTranslucencyVolumeSH sh;
    float3 normalizedAmbientColor = ambient / (max(Metallic.WorkingColor::luminance(ambient), 0.0f) + 0.00001f);
    sh.red = float4(ambient.r, directional * normalizedAmbientColor.r);
    sh.green = float4(ambient.g, directional * normalizedAmbientColor.g);
    sh.blue = float4(ambient.b, directional * normalizedAmbientColor.b);
    return sh;
}
} // namespace Metallic.Lumen
