implementing OpenPBRSurface;

import Core;
import Material;
import SceneSurface;
import SceneSurfaceMaterial;
import Lighting;
import GF2Toon;
import SlabClosure;
import WorkingColor;

namespace Metallic.SceneOpenPBR
{
using Metallic;
using Metallic.Material;
using Metallic.SceneSurface;
using Metallic.Lighting;

// Native reads are reflected by MaterialValueIR. Follow the same bindless,
// color-decode and resident mip rules as the generated material program.
internal struct GF2Maps
{
    MaterialValueInstance instance;
    MaterialValueTextureContext context;

    bool has(uint index)
    {
        return instance.customTextureIndices[index] < context.textureCount;
    }

    float4 read(uint index, float2 uv, uint footprint = 2u)
    {
        return sampleMaterialValueTexture(instance, (MaterialValueParameters)0, 6u + index,
            uv, footprint, float4(0), float4(0), context, true);
    }

    float3 color(uint index, float2 uv, uint footprint = 2u)
    {
        return Metallic.WorkingColor::fromLinearRec709(read(index, uv, footprint).rgb);
    }

    float2 secondaryUV(float2 uv)
    {
        // Meshlet hits have a single UV. The importer rasterizes UV1 in UV0
        // space as high/low byte pairs. The linear decode commutes with filtering.
        float4 p = read(2u, uv, 0u);
        return (p.xy * 256.0 + p.zw) / 257.0;
    }

    float3 ramp(float lit, float row, float3 shadowTint, float softness)
    {
        if (row > 0.0) {
            float2 uv = float2(clamp(lit, 0.005, 0.995), 1.0 - row);
            return color(1u, uv, 0u) * lerp(shadowTint, float3(1), lit);
        }
        float halfWidth = max(softness, 0.004) * 0.5;
        return lerp(shadowTint, float3(1.0), smoothstep(-halfWidth, halfWidth, lit - 0.5));
    }
};

// Evaluate the view- and sun-dependent texture reads once per surface. The
// Slab keeps the lit/shaded key responses without any resource handles. The
// renderer retains responsibility for illuminance, cast shadows and GI.
internal void resolveGF2Toon(inout SlabMaterialInputs inputs, inout SceneSurfaceSummary summary,
    inout float3 emission, EvaluatedSurfaceFrame frame, MaterialValueParameters material,
    uint materialIndex, uint surfaceClass, float2 uv,
    MaterialValueTextureContext textureContext, float3 V, float3 forward, float3 right, float3 vertexNormal)
{
    GF2Maps maps;
    maps.instance = sceneMaterialValues().Load<MaterialValueInstance>(materialIndex * sizeof(MaterialValueInstance));
    maps.context = textureContext;
    let accent = maps.instance.parameters[7];
    float4 settings = maps.instance.parameters[8];
    let skin = maps.instance.parameters[9];
    let ramp = inputs.second.diffuseRoughness;
    let slab = inputs.first;
    float3 albedo = slab.diffuseRoughness.rgb;
    float metallic = slab.f90FuzzWeight.w;
    float roughness = clamp(slab.diffuseRoughness.w, 0.06, 0.98);
    float3 N = frame.normal;
    float3 up = Metallic.GF2::unit(cross(forward, right));
    let celestial = resolveBuffer<StructuredBuffer<GPUCelestialLight>>(
        getSceneResourceParameterField<ResourceHandle<ByteAddressBuffer>>(kSceneEnvironmentOffset));
    float3 L = sampleCelestialLight(celestial, 0u).direction;
    float3 H = Metallic.GF2::unit(L + V);
    // The imported face's horizontal UV convention is already accounted
    // for by _FaceSDFFlipX in the period-2 function. Use the scene basis.
    float3 lightHS = float3(dot(L, right), dot(L, up), dot(L, forward));
    float3 viewHS = float3(dot(V, right), dot(V, up), dot(V, forward));
    float nl = dot(N, L);
    float nv = saturate(dot(N, V));
    float offset = ramp.z - 0.5;
    float signal = 0.5 * nl + 0.5;
    float wrapped = saturate((nl + ramp.y) / (1.0 + ramp.y) + offset * 0.5);
    float3 special = float3(0);
    let preset = maps.instance.parameters[15];
    if (surfaceClass == 1u && maps.has(0u)) {
        float2 faceUV = maps.secondaryUV(uv);
        float4 sdf = maps.read(0u, faceUV);
        float mirrored = maps.read(0u, float2(1.0 - faceUV.x, faceUV.y)).r;
        float4 omni = maps.read(3u, faceUV);
        signal = Metallic.GF2::faceLit(lightHS, sdf, mirrored, omni, skin.x, skin.y);
        wrapped = saturate(signal + offset * 0.5);
        float spec = Metallic.GF2::faceSpecular(lightHS, viewHS, sdf.gb, maps.instance.parameters[10]);
        special += float3(1.0, 0.97, 0.95) * (spec * lerp(0.35, 1.0, signal));
        if (maps.has(4u)) {
            float2 mask = maps.read(4u, uv).rg;
            albedo *= lerp(float3(1), float3(1.0, 0.72, 0.76), mask.x * skin.w);
            special += float3(1.0, 0.92, 0.9) * (mask.y * 0.06 * pow(saturate(dot(N, H)), 42.0)
                * smoothstep(0.0, 0.35, nl));
        }
    } else if (surfaceClass == 6u || surfaceClass == 7u) {
        float3 highlight = float3(0);
        if (maps.has(3u)) {
            float4 slide = maps.instance.parameters[13];
            float2 delta = float2(dot(H, right) * slide.x, -dot(H, up) * slide.y - slide.z);
            float2 specUV = clamp(maps.secondaryUV(uv) + delta, 0.0005, 0.9995);
            highlight = maps.color(3u, specUV) * slide.w;
        }
        special += Metallic.GF2::hairSpecular(albedo, N, -frame.bitangent, V, L,
            float2(uv.x, 1.0 - uv.y), highlight, maps.instance.parameters[11],
            maps.instance.parameters[12], maps.instance.parameters[14]);
    } else if (surfaceClass >= 3u && surfaceClass <= 5u) {
        signal = saturate(0.65 + 0.35 * lightHS.z);
        wrapped = saturate(signal + offset * 0.5);
        if (surfaceClass == 3u && maps.has(4u)) {
            // Iris and sclera share mask class 3. Only the iris has EyesPlus.
            let shape = maps.instance.parameters[9];
            let optics = maps.instance.parameters[10];
            let pupil = maps.instance.parameters[11];
            let caustic = maps.instance.parameters[12];
            let transform = preset;
            let eye = Metallic.GF2::eyeParallax(uv, textureContext.viewDirectionTS, shape, optics);
            float3 base = sampleMaterialValueTexture(maps.instance, material, 0u, eye.irisUV,
                2u, float4(0), float4(0), textureContext, true).rgb;
            base = saturate(base * maps.instance.parameters[0].rgb);
            albedo = Metallic.WorkingColor::fromLinearRec709(lerp(base, pupil.rgb, 0.65 * 0.82 * eye.pupil));
            float3 T = frame.tangent.xyz;
            float3 B = frame.bitangent;
            float3 dome = Metallic.GF2::unit(T * eye.corneaTS.x + B * eye.corneaTS.y + N * eye.corneaTS.z);
            float focus = Metallic.GF2::eyeCaustic(eye.irisUV, shape.x, float2(dot(T, L), dot(B, L)));
            float fresnel = pow(1.0 - saturate(dot(dome, V)), 3.2) * saturate(1.05 - eye.radius);
            float glint = pow(saturate(dot(dome, H)), 96.0);
            special += albedo * Metallic.WorkingColor::fromLinearRec709(caustic.rgb) * (focus * pupil.w)
                + (0.45 * fresnel + 1.4 * glint) * optics.w;

            // EyesPlus UVs are affine in the iris UVs, verified on import.
            float2 slide = textureContext.viewDirectionTS.xy * transform.w;
            float4 overlay = maps.read(4u, uv * transform.x + transform.yz + 0.5 * slide);
            float3 highlight = Metallic.WorkingColor::fromLinearRec709(saturate(overlay.rgb * 1.06));
            float visible = 0.2 + 0.8 * saturate(lightHS.z * 1.15 + 0.15);
            special += highlight * (saturate(overlay.a * accent.w) * visible / 1.15);
            float primary = Metallic.GF2::catchlight(uv + slide, maps.instance.parameters[13]);
            float secondary = Metallic.GF2::catchlight(uv + slide, maps.instance.parameters[14]);
            emission += albedo * accent.z + saturate(primary + 0.75 * secondary) * (visible * caustic.w);
        }
    } else if (surfaceClass == 0u) {
        // ToonLit presets: 0 cloth, 1 metal, 2 silk, 3 sheer stocking.
        if (preset.x == 2.0) {
            special += Metallic.GF2::silkSpecular(-frame.bitangent, N, H, albedo,
                maps.instance.parameters[9], maps.instance.parameters[11]);
        } else if (preset.x == 3.0) {
            float3 T = Metallic.GF2::unit(frame.tangent.xyz - N * dot(N, frame.tangent.xyz));
            float3 B = -cross(N, T) * frame.tangent.w;
            let fabric = Metallic.GF2::stocking(albedo, vertexNormal, N, T, B, V, L,
                float2(uv.x, 1.0 - uv.y), textureContext.normalizedRayLod, maps.instance.parameters[9].rgb,
                maps.instance.parameters[10].rgb, maps.instance.parameters[11], maps.instance.parameters[12],
                maps.instance.parameters[13]);
            albedo = fabric.albedo;
            special += fabric.specular;
            roughness = fabric.roughness;
            summary.layerTransmittance = fabric.transmission;
            settings.y *= fabric.envScale;
        }
        if (preset.y > 0.0) {
            // The base map already carries the authored fringe opacity curve.
            float opacity = sampleMaterialValueTexture(maps.instance, material, 0u, uv,
                2u, float4(0), float4(0), textureContext, true).a;
            float fuzz = Metallic.GF2::fringeScatter(opacity, nv, N.y, dot(V, L));
            special += slab.fuzzColor.rgb * lerp(float3(0.45), max(albedo, 0.14), 0.55) * (fuzz * preset.y);
        }
    }
    if (maps.has(5u)) {
        float3 screenX = Metallic.GF2::unit(cross(up, V));
        float2 matcapUV = float2(dot(N, screenX), -dot(N, cross(V, screenX))) * 0.49 + 0.5;
        float3 tint = preset.x == 1.0 ? lerp(float3(0.25), albedo, metallic) : lerp(float3(1), albedo, accent.w);
        float fresnel = preset.z > 0.001 ? pow(1.0 - nv, preset.z) : 1.0;
        special += maps.color(5u, matcapUV) * (accent.z * fresnel) * tint;
    }

    float lit = saturate(signal + offset);
    float3 floorColor = maps.ramp(0.0, ramp.w, slab.f0Anisotropy.rgb, settings.w);
    float3 cel = maps.ramp(lit, ramp.w, slab.f0Anisotropy.rgb, settings.w);
    float3 response = lerp(lerp(floorColor, float3(1), wrapped), cel, ramp.x);
    if (surfaceClass == 1u || surfaceClass == 2u) {
        float edge = saturate(1.0 - 5.0 * abs(signal - 0.5));
        special += albedo * float3(1.0, 0.62, 0.54) * (edge * skin.z * 0.65);
    }
    float rimGate = lerp(1.0, smoothstep(-0.2, 0.55, accent.x < 0.0 ? -nl : nl), abs(accent.x));
    float rim = smoothstep(0.42, 0.62, pow(1.0 - nv, 5.0)) * rimGate;
    float3 edgeLight = slab.f90FuzzWeight.rgb * (rim * slab.opticalDepthFuzzRoughness.z * 1.35 * Metallic.GF2::invPi);
    float3 kD = Metallic.GF2::diffuseEnergy(summary.specularReflectance, roughness, nv, metallic);
    float3 diffuse = albedo * kD * ((1.0 - metallic) * lerp(1.0, 1.24, ramp.x) * Metallic.GF2::invPi);
    // VividToonLighting applies distinct scales to directSpecular and rim.
    // Cast shadows attenuate each term independently before combination.
    special *= 1.15 * Metallic.GF2::invPi;
    float cast = saturate(settings.x);
    inputs.first.diffuseRoughness = float4(albedo, roughness);
    inputs.first.f0Anisotropy.xyz = diffuse * response + special + edgeLight;
    inputs.first.f90FuzzWeight.xyz = diffuse * lerp(response, floorColor, cast)
        + special * (1.0 - cast * accent.y) + edgeLight;
    inputs.first.opticalDepthFuzzRoughness.z = ramp.y;
    inputs.second.diffuseRoughness.w = 1.0 - 0.75 * cast;
    summary.diffuseColor = albedo * ((1.0 - metallic) * settings.z);
    summary.baseColor = albedo;
    summary.albedo = saturate(summary.diffuseColor);
    summary.dielectricReflectance *= settings.y;
    summary.specularReflectance *= settings.y;
    summary.roughness = roughness;
}
} // namespace Metallic.SceneOpenPBR
