#language slang 2026
module GF2Toon;

import WorkingColor;

// VividRP Toon lighting, adapted to Metallic's projected Slab response.
// All colors here are in the renderer's working space. Texture and light
// resources stay with the scene material source.
namespace Metallic.GF2
{
public static const float invPi = 0.31830988618;

public float3 unit(float3 v)
{
    return v * rsqrt(max(dot(v, v), 1e-12));
}

// VividToonBangShadow: two hemispheres, each with a period of two.
// The alpha of the official SDF selects the chin/ear phase, not opacity.
internal float period2(float phase, float a, float b, float softness)
{
    float2 t = 2.0 * frac((phase + float2(-0.5, 0.5) * softness) * 0.5);
    float lower = 1.0 - saturate((2.0 - t.x - a) / softness);
    float lo = t.x < 1.0 ? saturate((b - t.x) / softness) : lower;
    float hi = 1.0 - saturate((t.y - b) / softness);
    return t.y < 1.0 ? min(hi, lo) : max(lower, lo);
}

public float3 bentNormal(float2 oct)
{
    float2 p = oct * 2.0 - 1.0;
    float3 n = float3(p, 1.0 - abs(p.x) - abs(p.y));
    if (n.z < 0.0) {
        n.xy = (1.0 - abs(p.yx)) * float2(p.x < 0 ? -1 : 1, p.y < 0 ? -1 : 1);
    }
    return unit(n);
}

// L and V use Vivid's (+headRight, +headUp, +headForward) basis.
public float faceLit(float3 L, float4 sdf, float mirrored, float4 omni, float softness, float pitch)
{
    float horizontal = dot(L.xz, L.xz);
    float forward = horizontal > 1e-6 ? clamp(L.z * rsqrt(horizontal), -1.0, 1.0) : 0.0;
    float2 phases = forward * 0.5 + float2(1.5, 0.5);
    if (L.x > 0.0) { phases = 2.0 - phases; } // Vivid _FaceSDFFlipX = 1
    float width = max(softness, 0.004);
    float front = period2(phases.x, mirrored, sdf.r, width);
    float back = period2(phases.y, sdf.r, mirrored, width);
    float lit = lerp(back, front, sdf.a);
    float up = L.y * saturate(pitch);
    float sin2 = saturate(L.y * L.y);
    float pole = (up >= 0.0 ? omni.r : omni.g) - 0.78 * abs(up);
    float polarLit = smoothstep(-width, width, 2.0 * pole);
    float lift = sqrt(saturate(1.0 - up * up)) - sqrt(saturate(horizontal));
    float3 effectiveLight = float3(L.x, up, L.z + lift * sin2);
    float frontal = horizontal > 1e-5 ? smoothstep(0.55, 0.98, forward) : 1.0;
    float mid = lerp(0.55 * dot(bentNormal(omni.ba), effectiveLight), pole * 1.6, frontal);
    float omniLit = lerp(lerp(lit, polarLit, sin2), smoothstep(-width, width, mid), 1.6 * sin2 * (1.0 - sin2));
    return lerp(lit, omniLit, saturate(pitch) * saturate(sin2 * 1.8));
}

public float faceSpecular(float3 L, float3 V, float2 masks, float4 spec)
{
    float3 h = unit(lerp(L, V, 0.55));
    float2 direction = h.xz * rsqrt(max(dot(h.xz, h.xz), 1e-6));
    float center = 0.5 + direction.x * spec.w;
    float s = max(spec.z, 0.004);
    float2 threshold = max(float2(1.0 - center, center) - 0.5 * clamp(spec.y, 0.02, 0.48), max(0.06, s + 0.02));
    float2 d = masks - threshold;
    return spec.x * smoothstep(-s, s, min(d.x, d.y)) * smoothstep(-0.15, 0.30, direction.y)
        * (1.0 - smoothstep(0.8, 0.985, abs(h.y)));
}

// ToonEye: light passes through a convex cornea and hits the recessed iris.
// UVs and viewTS share glTF's flipped V axis, including the dome normal.
public struct EyeHit
{
    public float2 irisUV;
    public float3 corneaTS;
    public float pupil;
    public float radius;
};

public EyeHit eyeParallax(float2 uv, float3 viewTS, float4 shape, float4 optics)
{
    EyeHit eye;
    float radius = max(shape.x, 0.05);
    float2 local = (uv - 0.5) / radius;
    float r2 = dot(local, local);
    eye.radius = sqrt(r2);
    float2 dome = local * shape.w * saturate(1.15 - 0.30 * r2);
    eye.corneaTS = unit(float3(dome, sqrt(max(1.0 - dot(dome, dome), 0.15))));
    float3 ray = refract(-viewTS, eye.corneaTS, rcp(max(optics.z, 1.0)));
    float2 slope = ray.xy * (radius / max(-ray.z, 0.28));
    float2 point = uv;
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float2 p = (point - 0.5) / radius;
        float bowl = pow(saturate(1.0 - dot(p, p)), 1.35);
        point = lerp(point, uv + slope * (shape.y * bowl), 0.65);
    }
    float2 offset = point - 0.5;
    eye.irisUV = 0.5 + offset * ((0.995 * radius) / max(length(offset), 0.995 * radius));
    float2 pupilUV = eye.irisUV + slope * (shape.z * pow(saturate(1.0 - r2), 0.85));
    float s = max(optics.y, 0.005);
    float pupil = 1.0 - smoothstep(optics.x - s, optics.x + s, length(pupilUV - 0.5) / radius);
    eye.pupil = shape.z > 0.0 ? pupil * (1.0 - smoothstep(0.74, 0.92, eye.radius)) : 0.0;
    return eye;
}

public float eyeCaustic(float2 irisUV, float radius, float2 lightTS)
{
    float2 p = (irisUV - 0.5) / max(radius, 0.05);
    float r = length(p);
    float ring = smoothstep(0.28, 0.58, r) * (1.0 - smoothstep(0.72, 0.96, r));
    float2 l = lightTS * rsqrt(max(dot(lightTS, lightTS), 1e-6));
    return ring * saturate(0.3 - 0.7 * dot(p, l) / max(r, 1e-3));
}

public float catchlight(float2 uv, float4 spot)
{
    float s = max(spot.w, 1e-4);
    return 1.0 - smoothstep(spot.z - s, spot.z + s, length(uv - spot.xy));
}

internal float kajiyaKay(float3 strand, float3 n, float3 h, float shift, float exponent)
{
    float t = dot(unit(strand + n * shift), h);
    return pow(saturate(1.0 - t * t), 0.5 * max(exponent, 4.0));
}

public float3 hairSpecular(float3 albedo, float3 n, float3 strand, float3 V, float3 L,
    float2 uv, float3 authored, float4 primary, float4 secondary, float4 comb)
{
    float3 h = unit(V + L);
    float angle = uv.x * 6.283185307;
    float4 harmonics = max(round(comb.x * float4(0.45, 0.78, 2.15, 3.65)), float4(4, 7, 16, 28));
    float locks = sin(angle * harmonics.x + 0.65 * cos(angle * 11.0)) * 0.56 + cos(angle * harmonics.y - 1.15) * 0.44;
    float fine = sin(angle * harmonics.z + locks * 1.35 + uv.y * 2.1) * 0.58
        + sin(angle * harmonics.w + 2.05 - uv.y * 1.32) * 0.42;
    float shift = (locks * 0.48 + fine * 0.32) * primary.w;
    float carve = smoothstep(0.20, 0.78, 0.5 + 0.36 * fine + 0.14 * locks);
    float breakup = lerp(1.0, carve, saturate(secondary.w));
    float a = kajiyaKay(strand, n, h, primary.x + shift, primary.y);
    float b = kajiyaKay(strand, n, h, secondary.x + shift * 1.35, secondary.y);
    float width = max(comb.z, 0.004);
    float sharpA = smoothstep(comb.y - width, comb.y + width, a);
    float sharpB = smoothstep(-1.45 * width, 1.45 * width, b - comb.y * 0.72);
    float shapeA = lerp(sharpA, a * 0.38 + sharpA * 0.75, comb.w) * breakup;
    float shapeB = lerp(sharpB, b * 0.65 + sharpB * 0.35, comb.w) * lerp(0.5, 1.0, breakup);
    float3 silk = lerp(float3(1.0), saturate(albedo * 1.35 + 0.22), comb.w * 0.55);
    float3 scatter = lerp(float3(1.0), saturate(albedo * (albedo * 1.45 + 0.38)), 0.72);
    float gate = saturate(dot(n, V) * 1.35) * smoothstep(-0.14, 0.42, dot(n, L));
    float3 primaryTint = float3(1.0, 0.97, 0.98);
    float3 secondaryTint = float3(0.95, 0.78, 0.88);
    float luminance = Metallic.WorkingColor::luminance(authored);
    return (primaryTint * (silk * (primary.z * shapeA) + lerp(float3(luminance), authored, 0.9))
        + secondaryTint * scatter * (secondary.z * shapeB)) * gate;
}

// VividToonLitForward defines the silk shift along Unity's positive V axis.
public float3 silkSpecular(float3 B, float3 N, float3 H, float3 albedo, float4 tint, float4 lobe)
{
    float a = kajiyaKay(B, N, H, lobe.x, lobe.y);
    float s = max(lobe.w, 0.004);
    float band = smoothstep(lobe.z - s, lobe.z + s, a);
    return Metallic.WorkingColor::fromLinearRec709(tint.rgb) * lerp(float3(1), albedo, 0.45) * (band * tint.a);
}

public float fringeScatter(float opacity, float nv, float ny, float vl)
{
    float tips = saturate(1.05 - opacity * 0.72);
    float fuzz = pow(1.0 - nv, 2.6) * smoothstep(0.04, 0.28, nv);
    float back = pow(saturate(0.5 - 0.5 * vl), 1.8);
    return tips * (0.55 * fuzz + 0.30 * back + 0.15 * saturate(0.5 + 0.5 * ny));
}

internal float stockingLobe(float3 V, float3 L, float3 N, float3 T, float3 B, float2 rough)
{
    float3 h = unit(L + V);
    float2 a = max(rough * rough, 0.022);
    float3 q = float3(float2(dot(T, h), dot(B, h)) / a, saturate(dot(N, h)));
    float d = dot(q, q);
    float D = invPi / (a.x * a.y * max(d * d, 1e-5));
    float nl = saturate(dot(N, L)), nv = saturate(dot(N, V));
    float k = sqrt(a.x * a.y) + 1.0;
    k = k * k * 0.125;
    return D * nl * 0.25 / (lerp(nl, 1.0, k) * lerp(nv, 1.0, k));
}

public struct Fabric
{
    public float3 albedo;
    public float3 specular;
    public float transmission;
    public float roughness;
    public float envScale;
};

// VividToonStocking's translucent preset. The underlying skin is a separate
// mesh. Only the fiber response goes into the Slab, with coverage resolved by OIT.
public Fabric stocking(float3 albedo, float3 geomN, float3 N, float3 T, float3 B, float3 V, float3 L,
    float2 uv, float normalizedLod, float3 fiber, float3 skin, float4 sheen, float4 shape, float4 knit)
{
    float d = saturate(shape.x);
    float high = saturate(2.0 * d - 1.0);
    float nv = saturate(dot(unit(lerp(geomN, N, 0.55)), V));
    // The visibility path has a normalized ray cone rather than quad derivatives.
    float2 frequency = max(32.0, knit.w * 1024.0) * float2(clamp(knit.y, 0.15, 2.0), 1.0);
    float2 width = frequency * exp2(normalizedLod);
    float2 sigma = width * float2(0.52, 0.45);
    float2 filter = exp(-19.739209 * sigma * sigma)
        * (1.0 - smoothstep(float2(0.36, 0.45), float2(0.70, 0.80), width));
    float2 phase = uv * frequency * 6.2831853;
    phase.x += 0.25 * sin(phase.y);
    float wave = dot(sin(phase) * filter, float2(0.07, 0.93)) * saturate(knit.z);
    float2 amplitude = float2(0.025, lerp(0.095, 0.165, high)) * saturate(knit.z);
    float2 slope = cos(phase) * filter * amplitude;
    float3 knitN = unit(N - T * slope.x - B * slope.y);
    float variance = dot(1.0 - filter * filter, amplitude * amplitude);

    float extinction = 0.84 * (0.10 + 1.35 * d * (0.65 * d + 0.35) + 2.45 * high * high);
    float power = clamp(shape.y, 0.5, 4.0);
    float path = rcp(max(pow(nv, power), 0.055));
    float depth = extinction * (1.02 + lerp(1.18, 0.76, high) * (path - 1.0));
    float detail = lerp(0.56, 1.04, smoothstep(0.015, 0.115, Metallic.WorkingColor::luminance(albedo)));
    float through = saturate(exp(-depth) * detail * (1.0 - wave * lerp(0.082, 0.042, high)));
    float front = pow(saturate(dot(geomN, V)), power);
    float3 skinTint = Metallic.WorkingColor::fromLinearRec709(skin);
    float3 fiberTint = Metallic.WorkingColor::fromLinearRec709(fiber);
    Fabric f;
    f.albedo = albedo * lerp(fiberTint, skinTint, front * saturate(shape.z) * 0.45);
    f.transmission = through * (1.0 - saturate(4.0 * d - 3.0));
    f.roughness = lerp(lerp(0.58, 0.42, through), 0.72, high);
    f.envScale = lerp(0.15, 1.0, smoothstep(0.08, 0.45, nv)) * lerp(1.0, nv * nv, high);

    float rough = clamp(shape.w, 0.20, 0.88);
    float aa = sqrt(saturate(rough * rough + variance));
    float core = clamp(aa * 0.86, 0.32, 0.76);
    float wide = clamp(aa * 1.44, 0.48, 0.92);
    float2 r0 = float2(core, lerp(core, 0.88, saturate(knit.x)));
    float2 r1 = float2(wide, lerp(wide, 0.96, saturate(knit.x) * 0.85));
    float3 studio = unit(lerp(V, L, 0.34) + float3(0, 0.16, 0));
    float a = stockingLobe(V, L, knitN, T, B, r0) * lerp(0.105, 0.045, high)
        + stockingLobe(V, L, knitN, T, B, r1) * lerp(0.26, 0.25, high);
    float b = stockingLobe(V, studio, knitN, T, B, r0 * float2(1.15, 1.0)) * lerp(0.045, 0.018, high)
        + stockingLobe(V, studio, knitN, T, B, r1 * float2(1.05, 1.0)) * lerp(0.16, 0.14, high);
    float edge = smoothstep(0.06, 0.40, nv);
    float intensity = (a + b * smoothstep(-0.30, 0.58, dot(N, L))) * edge * lerp(1.0, pow(nv, 0.60), high)
        * (1.0 + wave * 0.28 * high) * max(sheen.a, 0.0);
    float3 tint = Metallic.WorkingColor::fromLinearRec709(sheen.rgb) * lerp(float3(1),
        skinTint * 1.12 + 0.26, lerp(0.24, 0.18, high));
    f.specular = tint * (intensity / (1.0 + intensity * 0.52));
    float band = saturate(1.0 - abs(dot(N, L) * 0.5 - 0.05) * 3.5);
    f.specular += skinTint * float3(1.0, 0.80, 0.78) * (band * through * edge * shape.z * 0.18);
    return f;
}

// VividToonLighting: anisotropic GGX and Charlie sheen. Inputs are in the
// orthonormal shading frame. Each term already includes its projected cosine.
public float3 specular(float3 V, float3 L, float3 f0, float perceptual, float aniso,
    float stylize, float intensity, float3 sheen)
{
    float3 h = unit(L + V);
    float nv = max(V.z, 1e-4);
    float nl = saturate(L.z);
    float nh = saturate(h.z);
    float alpha = max(perceptual * perceptual, 0.004);
    float D, peak;
    if (abs(aniso) > 1e-3) {
        float2 a = max(alpha * (1.0 + float2(-1, 1) * clamp(aniso, -0.9, 0.9)), 0.015);
        float prod = a.x * a.y;
        float3 scaled = float3(h.x * a.y, h.y * a.x, nh * prod);
        float ratio = prod / max(dot(scaled, scaled), 1e-6);
        D = min(ratio * ratio * prod * invPi, 2048.0);
        peak = min(invPi / prod, 2048.0);
    } else {
        float a2 = max(alpha * alpha, 1e-4);
        float denom = nh * nh * (a2 - 1.0) + 1.0;
        D = a2 * invPi / max(denom * denom, 1e-6);
        peak = invPi / a2;
    }
    D = lerp(D, smoothstep(0.18, 0.62, D / peak) * peak * 0.72, stylize);
    float k = (alpha + 1.0) * (alpha + 1.0) * 0.125;
    float visibility = 0.25 / (lerp(nl, 1.0, k) * lerp(nv, 1.0, k));
    float3 F = lerp(f0, float3(1), pow(1.0 - saturate(dot(L, h)), 5.0));
    float3 ggx = F * (D * visibility * nl * intensity);
    float invR = rcp(clamp(perceptual, 0.25, 0.95));
    float charlie = (2.0 + invR) * pow(max(1.0 - nh * nh, 0.0078125), invR * 0.5) * (0.5 * invPi);
    float grazing = pow(saturate(1.0 - nv), 2.2) * 0.65 + 0.35;
    return ggx + sheen * (charlie * grazing * saturate(L.z * 0.65 + 0.35) * 0.28);
}

public float3 diffuseEnergy(float3 f0, float perceptual, float nv, float metalness)
{
    float4 r = perceptual * float4(-1, -0.0275, -0.572, 0.022) + float4(1, 0.0425, 1.04, -0.04);
    float a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y;
    float2 ab = float2(-1.04, 1.04) * a + r.zw;
    return saturate(1.0 - (f0 * ab.x + saturate(50.0 * f0.g) * ab.y) * lerp(0.3, 1.0, metalness));
}
} // namespace Metallic.GF2
