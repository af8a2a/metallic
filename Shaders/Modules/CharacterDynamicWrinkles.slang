#language slang 2026
module CharacterDynamicWrinkles;

import Core;

namespace Metallic.CharacterWrinkles
{
using Metallic;

// Matches C++ metallic::render::CharacterDynamicWrinkleParams (64B) in CharacterSkinningParameters.h
public struct CharacterDynamicWrinkleParams
{
    public uint enabled;
    public uint targetMaterialIndex;
    public uint flags;
    public uint reserved0;
    public float4 weights0; // x: forehead, y: glabella, z: crowsfeetL, w: crowsfeetR
    public float4 weights1; // x: nasolabialL, y: nasolabialR, z: normalStrength, w: cavityStrength
    public float4 params2;  // x: roughnessStrength, y: uvCenterU, z: reserved, w: reserved
};

public static const uint kWrinkleFlagNormal    = 1u << 0u;
public static const uint kWrinkleFlagRoughness = 1u << 1u;
public static const uint kWrinkleFlagCavity    = 1u << 2u;
public static const uint kWrinkleFlagDebugMask = 1u << 3u;

public struct DynamicWrinkleEval
{
    public bool active;
    public float2 normalDeltaTS;  // (-dh/du, -dh/dv) tangent-space normal slope perturbation
    public float cavity;          // [0..1] crease valley indentation depth (for Cavity AO + warm dermal shadow)
    public float roughnessDelta;  // Signed roughness offset (+ roughens crease valley, - tightens ridge crest)
    public float coatRoughDelta;  // Signed clearcoat roughness offset
    public float3 debugTint;      // Diagnostic zone visualization color when kWrinkleFlagDebugMask is set
    public float debugAlpha;
};

internal float wrinkleHash21(float2 p)
{
    p = frac(p * float2(123.34, 456.21));
    p += dot(p, p + 45.32);
    return frac(p.x * p.y);
}

internal float wrinkleValueNoise(float2 p)
{
    float2 i = floor(p);
    float2 f = frac(p);
    float2 u = f * f * (3.0 - 2.0 * f);
    float a = wrinkleHash21(i + float2(0.0, 0.0));
    float b = wrinkleHash21(i + float2(1.0, 0.0));
    float c = wrinkleHash21(i + float2(0.0, 1.0));
    float d = wrinkleHash21(i + float2(1.0, 1.0));
    return lerp(lerp(a, b, u.x), lerp(c, d, u.x), u.y);
}

internal float wrinkleFbm2(float2 p)
{
    float n = 0.65 * wrinkleValueNoise(p);
    n += 0.35 * wrinkleValueNoise(p * 2.13 + float2(13.7, 7.1));
    return n;
}

// Anatomical pinched-trough skin crease profile:
// narrow indented valley at dist == 0 flanked by broad gently puffed skin pillows.
internal float creaseProfile(float dist, float halfWidth, out float outValley, out float outRidge)
{
    float q = dist / max(halfWidth, 1e-5);
    float q2 = q * q;
    float valley = exp(-q2 * 2.15);
    float shoulder = abs(q) - 1.48;
    float ridge = 0.30 * exp(-shoulder * shoulder * 1.55);
    outValley = valley;
    outRidge = ridge * 2.2;
    return ridge - valley;
}

// Evaluate scalar height (UV units), valley cavity, ridge crest, and optional zone debug color
// calibrated to the frontal HeadSkin UV atlas (symmetry centerline uCenter ~ 0.4836, +v downward).
internal float evalFacialWrinkleHeight(
    float2 uv,
    CharacterDynamicWrinkleParams p,
    out float outCavity,
    out float outRidge,
    out float3 outDebugRgb,
    out float outDebugAlpha)
{
    const float uCenter = p.params2.y > 0.05 ? p.params2.y : 0.4836;
    const float du = uv.x - uCenter;
    const float adu = abs(du);
    const float v = uv.y;

    const float wForehead = p.weights0.x;
    const float wGlabella = p.weights0.y;
    const float wCrowsL   = p.weights0.z;
    const float wCrowsR   = p.weights0.w;
    const float wNasoL    = p.weights1.x;
    const float wNasoR    = p.weights1.y;

    float h = 0.0;
    float cavity = 0.0;
    float ridge = 0.0;
    float3 dbgRgb = float3(0.0);
    float dbgA = 0.0;

    // ------------------------------------------------------------------------
    // 1. Forehead (Frontalis): 3 softly double-arched horizontal expression folds
    // ------------------------------------------------------------------------
    if (wForehead > 1e-4 && adu < 0.170 && v > 0.160 && v < 0.298) {
        float maskU = 1.0 - smoothstep(0.088, 0.160, adu);
        float maskV = smoothstep(0.168, 0.195, v) * (1.0 - smoothstep(0.268, 0.294, v));
        float env = maskU * maskV;
        if (env > 1e-4) {
            // Subtle eyebrow-following M-arch + low-frequency organic undulation
            float arch = -0.0085 * exp(-pow((adu - 0.062) / 0.048, 2.0));
            float warp = (wrinkleFbm2(float2(du * 18.0, v * 34.0)) - 0.5) * 0.0042;
            float vw = v - arch + warp;
            float breakup = 0.72 + 0.28 * wrinkleFbm2(float2(du * 28.0 + 4.1, v * 22.0));

            static const float kLineV[3]    = {0.204, 0.232, 0.258};
            static const float kLineSpan[3] = {0.132, 0.150, 0.124};
            static const float kLineAmp[3]  = {0.82,  1.00,  0.88};

            float fh = 0.0;
            float fc = 0.0;
            float fr = 0.0;
            [unroll]
            for (int i = 0; i < 3; ++i) {
                float spanFade = 1.0 - smoothstep(kLineSpan[i] * 0.55, kLineSpan[i], adu);
                float lv, lr;
                float lh = creaseProfile(vw - kLineV[i], 0.0062, lv, lr);
                float lw = kLineAmp[i] * spanFade * breakup;
                fh += lh * lw;
                fc = max(fc, lv * lw);
                fr = max(fr, lr * lw);
            }
            float w = wForehead * env;
            h += fh * w * 0.00205;
            cavity = max(cavity, fc * w * 0.90);
            ridge  = max(ridge,  fr * w * 0.85);
            dbgRgb += float3(0.08, 0.90, 1.00) * (w * (0.35 + 0.65 * fc));
            dbgA = max(dbgA, w * 0.80);
        }
    }

    // ------------------------------------------------------------------------
    // 2. Glabella (Corrugator Supercilii "11" + Procerus nasal bridge furrow)
    // ------------------------------------------------------------------------
    if (wGlabella > 1e-4 && adu < 0.052 && v > 0.278 && v < 0.354) {
        float envU = 1.0 - smoothstep(0.028, 0.048, adu);
        float envV = smoothstep(0.282, 0.304, v) * (1.0 - smoothstep(0.326, 0.348, v));
        float env = envU * envV;
        if (env > 1e-4) {
            float wobble = (wrinkleFbm2(float2(du * 40.0, v * 48.0)) - 0.5) * 0.0020;
            // Compact twin "11" creases nestled between the inner brow heads, fanning gently upward
            float vNorm = saturate((v - 0.286) / 0.046);
            float targetU = 0.0155 + (1.0 - vNorm) * (1.0 - vNorm) * 0.0055;
            float vMask11 = smoothstep(0.284, 0.304, v) * (1.0 - smoothstep(0.320, 0.336, v));
            float v11, r11;
            float h11 = creaseProfile(adu - targetU + wobble, 0.0046, v11, r11) * vMask11;

            // Delicate, shorter center fold only at strong frown intensity
            float centerGain = 0.28 * smoothstep(0.35, 0.90, wGlabella);
            float vMaskCenter = smoothstep(0.294, 0.310, v) * (1.0 - smoothstep(0.320, 0.334, v));
            float vc, rc;
            float hc = creaseProfile(adu + wobble * 0.6, 0.0038, vc, rc) * vMaskCenter * centerGain;

            // Soft horizontal procerus bridge crease across the nasal root
            float bridgeCurveV = 0.333 + 0.0030 * saturate((adu / 0.026) * (adu / 0.026));
            float bridgeMaskU = 1.0 - smoothstep(0.014, 0.030, adu);
            float vb, rb;
            float hb = creaseProfile(v - bridgeCurveV + wobble * 0.6, 0.0040, vb, rb) * bridgeMaskU * 0.48;

            float w = wGlabella * envU;
            h += (h11 + hc + hb) * w * 0.00148;
            float gc = max(max(v11 * vMask11, vc * vMaskCenter * centerGain), vb * bridgeMaskU * 0.52);
            float gr = max(max(r11 * vMask11, rc * vMaskCenter * centerGain), rb * bridgeMaskU * 0.48);
            cavity = max(cavity, gc * w * 0.80);
            ridge  = max(ridge,  gr * w * 0.78);
            dbgRgb += float3(1.00, 0.16, 0.78) * (w * (0.35 + 0.65 * gc));
            dbgA = max(dbgA, w * 0.85);
        }
    }

    // ------------------------------------------------------------------------
    // 3 & 4. Periorbital Crow's Feet (Independent Left / Right lateral fans)
    // ------------------------------------------------------------------------
    {
        const float wCrows = (du >= 0.0) ? wCrowsL : wCrowsR;
        const float anchorOffsetU = 0.174; // Measured exact outer canthus offset from uCenter
        const float anchorV = 0.342;
        const float dx = adu - anchorOffsetU;
        const float dy = v - anchorV;
        if (wCrows > 1e-4 && dx > -0.004 && dx < 0.088 && abs(dy) < 0.056) {
            float r = length(float2(max(dx, 0.0), dy));
            float radEnv = smoothstep(0.006, 0.018, r) * (1.0 - smoothstep(0.042, 0.078, r));
            float sideEnv = smoothstep(-0.002, 0.010, dx);
            float env = radEnv * sideEnv;
            if (env > 1e-4) {
                float ang = atan2(dy, max(dx, 1e-4));
                // Gentle natural droop + organic variation
                float angWarp = (wrinkleFbm2(float2(dx * 38.0, dy * 38.0)) - 0.5) * 0.09;
                float angCurved = ang - r * 1.35 + angWarp;

                static const float kRayAngles[4] = {-0.38, -0.05, 0.28, 0.62};
                static const float kRayAmps[4]   = {0.68,   1.00, 0.92, 0.74};
                static const float kRayReach[4]  = {0.056,  0.072, 0.068, 0.054};

                float ch = 0.0;
                float cc = 0.0;
                float cr = 0.0;
                [unroll]
                for (int i = 0; i < 4; ++i) {
                    float rayDist = (angCurved - kRayAngles[i]) * r;
                    float rayFade = 1.0 - smoothstep(kRayReach[i] * 0.58, kRayReach[i], r);
                    float lv, lr;
                    float lh = creaseProfile(rayDist, 0.0033, lv, lr);
                    float lw = kRayAmps[i] * rayFade;
                    ch += lh * lw;
                    cc = max(cc, lv * lw);
                    cr = max(cr, lr * lw);
                }
                float w = wCrows * env;
                h += ch * w * 0.00155;
                cavity = max(cavity, cc * w * 0.88);
                ridge  = max(ridge,  cr * w * 0.80);
                float3 sideCol = (du >= 0.0) ? float3(1.00, 0.74, 0.12) : float3(1.00, 0.42, 0.10);
                dbgRgb += sideCol * (w * (0.35 + 0.65 * cc));
                dbgA = max(dbgA, w * 0.82);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 5 & 6. Nasolabial Smile Folds (Independent Left / Right curved cheek-roll folds)
    // ------------------------------------------------------------------------
    {
        const float wNaso = (du >= 0.0) ? wNasoL : wNasoR;
        if (wNaso > 1e-4 && adu > 0.042 && adu < 0.148 && v > 0.464 && v < 0.616) {
            float t = saturate((v - 0.472) / 0.132);
            // Sweeping anatomical parenthesis curve: alar wing (0.058,0.472) -> mid (0.083,0.538) -> outside mouth corner (0.101,0.604)
            float curveU = 0.058 + 0.058 * t - 0.015 * t * t;
            float organic = (wrinkleFbm2(float2(adu * 26.0, v * 28.0)) - 0.5) * 0.0022;
            float signedD = (adu - (curveU + organic)) * 0.92; // >0 = lateral cheek side, <0 = medial lip side
            float longEnv = smoothstep(0.0, 0.15, t) * (1.0 - smoothstep(0.70, 1.0, t));
            // Keep medial side strictly clear of lips / philtrum
            float latEnv = smoothstep(-0.018, -0.004, signedD) * (1.0 - smoothstep(0.032, 0.052, signedD));
            float env = longEnv * latEnv;
            if (env > 1e-4) {
                // Primary soft fleshy nasolabial groove (broad natural cheek-pad overhang, not a razor scratch)
                float q = signedD / 0.0095;
                float primaryValley = exp(-q * q * 1.75);
                // Plush rounded zygomatic cheek pillow ONLY on the lateral (outer) side of the fold
                float cheekRoll = 0.78 * exp(-pow((signedD - 0.0170) / 0.0155, 2.0)) * smoothstep(-0.003, 0.010, signedD);
                float nh = cheekRoll - primaryValley;
                float nc = primaryValley;
                float nr = cheekRoll * 1.30;

                // Subtle secondary outer smile parenthesis crease emerging during strong smiles
                float secGain = 0.22 * smoothstep(0.38, 0.90, wNaso) * smoothstep(0.24, 0.56, t);
                if (secGain > 1e-4) {
                    float sv, sr;
                    float sh = creaseProfile(signedD - 0.022, 0.0065, sv, sr);
                    nh += sh * secGain;
                    nc = max(nc, sv * secGain);
                    nr = max(nr, sr * secGain);
                }

                float w = wNaso * env;
                h += nh * w * 0.00285;
                cavity = max(cavity, nc * w * 0.80);
                ridge  = max(ridge,  nr * w * 0.75);
                float3 sideCol = (du >= 0.0) ? float3(0.16, 0.95, 0.42) : float3(0.22, 0.72, 1.00);
                dbgRgb += sideCol * (w * (0.35 + 0.65 * nc));
                dbgA = max(dbgA, w * 0.80);
            }
        }
    }

    outCavity = saturate(cavity);
    outRidge = saturate(ridge);
    outDebugRgb = dbgRgb;
    outDebugAlpha = saturate(dbgA);
    return h;
}

public DynamicWrinkleEval evaluateDynamicFacialWrinkles(
    uint materialIndex,
    float2 uv,
    float mipLod)
{
    DynamicWrinkleEval res = {};
    res.active = false;
    res.normalDeltaTS = float2(0.0);
    res.cavity = 0.0;
    res.roughnessDelta = 0.0;
    res.coatRoughDelta = 0.0;
    res.debugTint = float3(0.0);
    res.debugAlpha = 0.0;

    let handle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneCharacterWrinklesOffset);
    if (handle.index == 0xffffffffu) {
        return res;
    }

    let rawBuf = resolveBuffer<ByteAddressBuffer>(handle);
    uint4 w0 = rawBuf.Load4(0u);
    CharacterDynamicWrinkleParams p;
    p.enabled = w0.x;
    p.targetMaterialIndex = w0.y;
    p.flags = w0.z;
    p.reserved0 = w0.w;
    if (p.enabled == 0u || materialIndex != p.targetMaterialIndex) {
        return res;
    }
    p.weights0 = asfloat(rawBuf.Load4(16u));
    p.weights1 = asfloat(rawBuf.Load4(32u));
    p.params2  = asfloat(rawBuf.Load4(48u));

    // Distance/footprint anti-aliasing so creases stay crisp up close and shimmer-free from afar
    float aaFade = saturate(1.0 - max(mipLod - 2.2, 0.0) * 0.22);
    if (aaFade <= 1e-4 && (p.flags & kWrinkleFlagDebugMask) == 0u) {
        return res;
    }

    float cavity = 0.0;
    float ridge = 0.0;
    float3 dbgRgb = float3(0.0);
    float dbgA = 0.0;
    float h0 = evalFacialWrinkleHeight(uv, p, cavity, ridge, dbgRgb, dbgA);

    float2 normalDelta = float2(0.0);
    if ((p.flags & kWrinkleFlagNormal) != 0u && aaFade > 1e-4) {
        const float eps = 0.00055;
        float dc, dr, da;
        float3 drgb;
        float hU = evalFacialWrinkleHeight(uv + float2(eps, 0.0), p, dc, dr, drgb, da);
        float hV = evalFacialWrinkleHeight(uv + float2(0.0, eps), p, dc, dr, drgb, da);
        float2 grad = float2(hU - h0, hV - h0) / eps;
        // Tangent-space normal for heightfield h(u,v) along +N with T=+u, B=+v is normalize(-dh/du, -dh/dv, 1).
        normalDelta = clamp(-grad * (p.weights1.z * aaFade), float2(-0.85), float2(0.85));
    }

    res.active = true;
    res.normalDeltaTS = normalDelta;
    res.cavity = ((p.flags & kWrinkleFlagCavity) != 0u) ? saturate(cavity * p.weights1.w * aaFade) : 0.0;
    if ((p.flags & kWrinkleFlagRoughness) != 0u) {
        const float rGain = p.params2.x * aaFade;
        res.roughnessDelta = clamp((cavity * 0.14 - ridge * 0.045) * rGain, -0.18, 0.32);
        res.coatRoughDelta = clamp((cavity * 0.10 - ridge * 0.032) * rGain, -0.12, 0.24);
    }
    if ((p.flags & kWrinkleFlagDebugMask) != 0u) {
        res.debugTint = dbgRgb;
        res.debugAlpha = dbgA;
    }
    return res;
}

} // namespace Metallic.CharacterWrinkles
