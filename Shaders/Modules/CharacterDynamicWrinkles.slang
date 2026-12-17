#language slang 2026
module CharacterDynamicWrinkles;

import Core;

namespace Metallic.CharacterWrinkles
{
using Metallic;

// Matches C++ metallic::render::CharacterDynamicWrinkleParams (96B) in CharacterSkinningParameters.h
public struct CharacterDynamicWrinkleParams
{
    public uint enabled;
    public uint targetMaterialIndex;
    public uint flags;
    public uint eyeMaterialIndex;
    public float4 weights0;      // x: forehead, y: glabella, z: crowsfeetL, w: crowsfeetR
    public float4 weights1;      // x: nasolabialL, y: nasolabialR, z: normalStrength, w: cavityStrength
    public float4 params2;       // x: roughnessStrength, y: uvCenterU, z: packed(eyeOpticsStr, eyeLidShadow), w: packed(tearLineStr, cheekBlush)
    public float4 headForwardWS; // xyz: live world-space head forward unit vector, w: 1.0 when valid
    public float4 headRightWS;   // xyz: live world-space head right (+X / viewer-right) unit vector, w: 0.0
};

public static const uint kWrinkleFlagNormal    = 1u << 0u;
public static const uint kWrinkleFlagRoughness = 1u << 1u;
public static const uint kWrinkleFlagCavity    = 1u << 2u;
public static const uint kWrinkleFlagDebugMask = 1u << 3u;
public static const uint kWrinkleFlagEyeOptics = 1u << 4u;
public static const uint kWrinkleFlagTearLine  = 1u << 5u;
public static const uint kWrinkleFlagBlush     = 1u << 6u;
public static const uint kWrinkleFlagHeadBasis = 1u << 7u;

public struct DynamicWrinkleEval
{
    public bool active;
    public float2 normalDeltaTS;    // (-dh/du, -dh/dv) tangent-space normal slope perturbation
    public float cavity;            // [0..1] crease valley indentation depth (for Cavity AO + warm dermal shadow)
    public float roughnessDelta;    // Signed roughness offset (+ roughens crease valley, - tightens ridge crest)
    public float coatRoughDelta;    // Signed clearcoat roughness offset
    public float tearLineWetness;   // [0..1] lower-eyelid waterline meniscus + inner caruncle wet clearcoat mask
    public float cheekBlush;        // [0..1] dynamic emotional zygomatic cheek flush + warm radiance mask
    public float3 skinColorMul;     // Multiplicative warm dermal flush / inner caruncle moisture tint
    public float3 debugTint;        // Diagnostic zone visualization color when kWrinkleFlagDebugMask is set
    public float debugAlpha;
};

public struct DynamicEyeOpticsEval
{
    public bool active;
    public float3 baseColorMul;             // Limbus dark ring + dynamic Blink/LookDown upper-eyelid shadow
    public float3 irisCausticAdd;           // Physically-motivated internal refracted iris caustic glow
    public float2 corneaCoatNormalDeltaTS;  // Convex corneal dome normal bulge over iris (r < 0.162)
    public float2 irisStromaNormalDeltaTS;  // Concave iris bowl normal catching opposite-side oblique light
    public float coatWeightTarget;          // Wet corneal/caruncle clearcoat weight
    public float coatRoughnessTarget;       // Glassy cornea (0.006) / wet caruncle (0.024) clearcoat roughness
    public float3 debugTint;
    public float debugAlpha;
};

internal float2 unpackUnorm2x16Max4(float packedFloat)
{
    uint bits = asuint(packedFloat);
    float lo = float(bits & 0xffffu) * (4.0 / 65535.0);
    float hi = float((bits >> 16u) & 0xffffu) * (4.0 / 65535.0);
    return float2(lo, hi);
}

internal bool loadDynamicCharacterParams(out CharacterDynamicWrinkleParams p)
{
    p = {};
    let handle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<ByteAddressBuffer>>(kSceneCharacterWrinklesOffset);
    if (handle.index == 0xffffffffu) {
        return false;
    }
    let rawBuf = resolveBuffer<ByteAddressBuffer>(handle);
    uint4 w0 = rawBuf.Load4(0u);
    p.enabled = w0.x;
    if (p.enabled == 0u) {
        return false;
    }
    p.targetMaterialIndex = w0.y;
    p.flags = w0.z;
    p.eyeMaterialIndex = w0.w;
    p.weights0      = asfloat(rawBuf.Load4(16u));
    p.weights1      = asfloat(rawBuf.Load4(32u));
    p.params2       = asfloat(rawBuf.Load4(48u));
    p.headForwardWS = asfloat(rawBuf.Load4(64u));
    p.headRightWS   = asfloat(rawBuf.Load4(80u));
    return true;
}

// Loads live animated character head world-space basis vectors (forward + right) for StylizedToon Face SDF.
// Returns false with canonical rest-pose basis (+Z forward, +X right) when no rigged character head is active.
public bool loadCharacterHeadBasisWS(out float3 headForwardWS, out float3 headRightWS)
{
    headForwardWS = float3(0.0, 0.0, 1.0);
    headRightWS = float3(1.0, 0.0, 0.0);
    CharacterDynamicWrinkleParams p;
    if (!loadDynamicCharacterParams(p)) {
        return false;
    }
    if ((p.flags & kWrinkleFlagHeadBasis) == 0u || p.headForwardWS.w < 0.5) {
        return false;
    }
    float3 fwd = Metallic::safeNormalize(p.headForwardWS.xyz, float3(0.0, 0.0, 1.0));
    float3 r = p.headRightWS.xyz - fwd * dot(p.headRightWS.xyz, fwd);
    float3 refUp = abs(fwd.y) < 0.995 ? float3(0.0, 1.0, 0.0) : float3(0.0, 0.0, -1.0);
    float3 fallbackR = Metallic::safeNormalize(cross(refUp, fwd), float3(1.0, 0.0, 0.0));
    headForwardWS = fwd;
    headRightWS = Metallic::safeNormalize(r, fallbackR);
    return true;
}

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

// M4.5A Snell's Law Corneal Parallax UV Refraction (runs BEFORE evaluateMaterialValue on Eyes)
// Refracts incoming camera ray through the convex corneal dome (IOR 1.376) onto the deeper iris plane
// while keeping the front corneal specular dome anchored to un-refracted surface coordinates.
public float2 computeDynamicEyeRefractedUv(
    uint materialIndex,
    float2 uv,
    float3 viewDirTS)
{
    CharacterDynamicWrinkleParams p;
    if (!loadDynamicCharacterParams(p)) {
        return uv;
    }
    if (materialIndex != p.eyeMaterialIndex || (p.flags & kWrinkleFlagEyeOptics) == 0u) {
        return uv;
    }
    float2 eyeP = unpackUnorm2x16Max4(p.params2.z);
    float eyeStr = clamp(eyeP.x, 0.0, 2.0);
    if (eyeStr <= 1e-4) {
        return uv;
    }

    // Exact measured iris circle in AnnieFullBody_Eye_Albedo.png half-sheet atlas
    const float2 irisCenter = float2(0.5004, 0.7507);
    const float rIris = 0.162;
    float2 d = uv - irisCenter;
    float r = length(d);
    if (r >= rIris) {
        return uv;
    }

    float rn = r / rIris;
    float domeH = sqrt(max(1.0 - rn * rn, 0.0));
    float edgeSoft = smoothstep(1.0, 0.84, rn);

    // Exact Snell refraction into aqueous humor (n_air / n_cornea = 1.0 / 1.376 = 0.72674)
    float3 V = Metallic::safeNormalize(viewDirTS, float3(0.0, 0.0, 1.0));
    float sin2T = (0.72674 * 0.72674) * max(1.0 - V.z * V.z, 0.0);
    float cosT = sqrt(max(1.0 - sin2T, 0.22));
    float2 refrShift = -V.xy * (0.72674 / max(cosT, 0.30)) * (0.046 * domeH * edgeSoft * eyeStr);

    float2 refrUv = uv + refrShift;
    // Keep refracted sample strictly inside the iris circle so sclera never leaks into iris at grazing angles
    float2 rd = refrUv - irisCenter;
    float rr = length(rd);
    if (rr > rIris * 0.965) {
        refrUv = irisCenter + rd * ((rIris * 0.965) / max(rr, 1e-5));
    }
    return refrUv;
}

// M4.5A Corneal Dome Optics, Iris Caustics, Limbus Ring, Caruncle Wetness & Dynamic Blink/LookDown Shadow
public DynamicEyeOpticsEval evaluateDynamicEyeOptics(
    uint materialIndex,
    float2 uv,
    float3 viewDirTS,
    float3 geometryNormalWS,
    float3 sampledBaseColor,
    float mipLod)
{
    DynamicEyeOpticsEval res = {};
    res.active = false;
    res.baseColorMul = float3(1.0);
    res.irisCausticAdd = float3(0.0);
    res.corneaCoatNormalDeltaTS = float2(0.0);
    res.irisStromaNormalDeltaTS = float2(0.0);
    res.coatWeightTarget = 1.0;
    res.coatRoughnessTarget = 0.008;
    res.debugTint = float3(0.0);
    res.debugAlpha = 0.0;

    CharacterDynamicWrinkleParams p;
    if (!loadDynamicCharacterParams(p)) {
        return res;
    }
    if (materialIndex != p.eyeMaterialIndex) {
        return res;
    }
    bool opticsOn = (p.flags & kWrinkleFlagEyeOptics) != 0u;
    bool debugOn  = (p.flags & kWrinkleFlagDebugMask) != 0u;
    if (!opticsOn && !debugOn) {
        return res;
    }

    float2 eyeP = unpackUnorm2x16Max4(p.params2.z);
    float eyeStr = opticsOn ? clamp(eyeP.x, 0.0, 2.0) : 0.0;
    float lidShadowW = opticsOn ? clamp(eyeP.y, 0.0, 1.5) : 0.0;
    float aaFade = saturate(1.0 - max(mipLod - 2.6, 0.0) * 0.25);

    const float2 irisCenter = float2(0.5004, 0.7507);
    const float rIris = 0.162;
    float2 d = uv - irisCenter;
    float r = length(d);
    float rn = r / rIris;
    float2 radialDir = (r > 1e-5) ? (d / r) : float2(0.0, 0.0);

    float irisMask = 1.0 - smoothstep(0.92, 1.03, rn);
    float pupilMask = 1.0 - smoothstep(0.24, 0.31, rn);
    float stromaMask = irisMask * (1.0 - pupilMask);
    float limbusRing = exp(-pow((rn - 0.965) / 0.080, 2.0));
    bool isCaruncle = (uv.x > 0.82 && uv.y > 0.44 && uv.y < 0.66);

    float3 colorMul = float3(1.0);
    float3 causticAdd = float3(0.0);
    float2 corneaDelta = float2(0.0);
    float2 stromaDelta = float2(0.0);
    float coatWeight = 1.0;
    float coatRough = 0.008;

    if (opticsOn && eyeStr > 1e-4) {
        // 1. Deep translucent anatomical Limbus Dark Ring framing the iris-sclera boundary
        colorMul *= lerp(float3(1.0), float3(0.42, 0.44, 0.49), saturate(limbusRing * 0.72 * eyeStr));

        // 2. Convex corneal dome normal bulge on clearcoat vs concave iris stroma bowl normal underneath
        float domeSlope = 0.26 * rn * sqrt(max(1.0 - rn * rn, 0.0)) * smoothstep(1.05, 0.84, rn);
        corneaDelta = radialDir * (domeSlope * min(eyeStr, 1.5) * aaFade);
        stromaDelta = -radialDir * (0.28 * rn * stromaMask * min(eyeStr, 1.5) * aaFade);

        // 3. Refracted internal Iris Caustics (focuses light onto lower & view-opposite iris stroma)
        float3 V = Metallic::safeNormalize(viewDirTS, float3(0.0, 0.0, 1.0));
        float lowerFocus = saturate(0.42 + 0.58 * (d.y / rIris));
        float viewFocus = saturate(0.50 - 0.50 * dot(radialDir, V.xy));
        float pigmentLum = dot(sampledBaseColor, float3(0.299, 0.587, 0.114));
        float collaretteBand = 0.72 + 0.45 * exp(-pow((rn - 0.46) / 0.18, 2.0));
        float causticStrength = stromaMask * (0.26 + 0.46 * lowerFocus + 0.28 * viewFocus) *
            collaretteBand * smoothstep(0.012, 0.10, pigmentLum) * eyeStr;
        causticAdd = sampledBaseColor * float3(1.18, 1.09, 0.98) * (causticStrength * 0.68);

        // 4. Dynamic Blink / LookDown Upper-Eyelid Shadow across visible upper palpebral zone (world +Y)
        float gnY = geometryNormalWS.y;
        float lidS = saturate(lidShadowW);
        float lidEdgeLo = 0.16 - 0.28 * lidS;
        float lidEdgeHi = 0.44 - 0.22 * lidS;
        float lidBand = smoothstep(lidEdgeLo, lidEdgeHi, gnY);
        float lidAmt = saturate(0.24 + 0.64 * lidS) * lidBand;
        colorMul *= lerp(float3(1.0), float3(0.22, 0.17, 0.17), lidAmt);
        causticAdd *= (1.0 - lidAmt * 0.90);

        // 5. Glassy cornea (0.005) vs moist sclera (0.026) vs wet inner caruncle (0.022)
        coatRough = isCaruncle ? 0.022 : lerp(0.026, 0.005, irisMask);
        coatWeight = (isCaruncle ? 0.95 : 1.0) * lerp(1.0, 0.48, lidAmt * lidS);
    }

    res.active = true;
    res.baseColorMul = colorMul;
    res.irisCausticAdd = causticAdd;
    res.corneaCoatNormalDeltaTS = corneaDelta;
    res.irisStromaNormalDeltaTS = stromaDelta;
    res.coatWeightTarget = coatWeight;
    res.coatRoughnessTarget = coatRough;

    if (debugOn) {
        if (isCaruncle) {
            res.debugTint = float3(0.10, 0.95, 0.95);
            res.debugAlpha = 0.75;
        } else if (limbusRing > 0.25) {
            res.debugTint = float3(1.00, 0.82, 0.12);
            res.debugAlpha = limbusRing * 0.85;
        } else if (stromaMask > 0.1) {
            res.debugTint = float3(0.62, 0.22, 1.00);
            res.debugAlpha = stromaMask * 0.55;
        }
    }
    return res;
}

public DynamicWrinkleEval evaluateDynamicFacialWrinkles(
    uint materialIndex,
    float2 uv,
    float3 geometryNormalWS,
    float mipLod)
{
    DynamicWrinkleEval res = {};
    res.active = false;
    res.normalDeltaTS = float2(0.0);
    res.cavity = 0.0;
    res.roughnessDelta = 0.0;
    res.coatRoughDelta = 0.0;
    res.tearLineWetness = 0.0;
    res.cheekBlush = 0.0;
    res.skinColorMul = float3(1.0);
    res.debugTint = float3(0.0);
    res.debugAlpha = 0.0;

    CharacterDynamicWrinkleParams p;
    if (!loadDynamicCharacterParams(p)) {
        return res;
    }
    if (materialIndex != p.targetMaterialIndex) {
        return res;
    }

    // Distance/footprint anti-aliasing so creases & tear-line stay crisp up close and shimmer-free from afar
    float aaFade = saturate(1.0 - max(mipLod - 2.2, 0.0) * 0.22);
    const bool debugOn = (p.flags & kWrinkleFlagDebugMask) != 0u;
    const bool tearOn  = (p.flags & kWrinkleFlagTearLine) != 0u;
    const bool blushOn = (p.flags & kWrinkleFlagBlush) != 0u;
    const bool anyWrinkleFlag = (p.flags & (kWrinkleFlagNormal | kWrinkleFlagRoughness | kWrinkleFlagCavity)) != 0u;
    if (!anyWrinkleFlag && !debugOn && !tearOn && !blushOn) {
        return res;
    }

    float cavity = 0.0;
    float ridge = 0.0;
    float3 dbgRgb = float3(0.0);
    float dbgA = 0.0;
    float2 normalDelta = float2(0.0);

    if ((anyWrinkleFlag || debugOn) && (aaFade > 1e-4 || debugOn)) {
        float h0 = evalFacialWrinkleHeight(uv, p, cavity, ridge, dbgRgb, dbgA);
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
    }

    // ------------------------------------------------------------------------
    // M4.5A Periocular Lower-Eyelid Tear-Line Meniscus & Inner Caruncle Tear Pool
    // Calibrated to exact measured lower-eyelid rim of AnnieFullBody_Head (adu in [0.082..0.158])
    // ------------------------------------------------------------------------
    const float uCenter = p.params2.y > 0.05 ? p.params2.y : 0.4836;
    const float adu = abs(uv.x - uCenter);
    const float v = uv.y;
    float2 periP = unpackUnorm2x16Max4(p.params2.w);
    float tearLineStr = tearOn ? clamp(periP.x, 0.0, 2.0) : 0.0;
    float blushInt    = blushOn ? clamp(periP.y, 0.0, 2.2) : 0.0;

    float tearWet = 0.0;
    float3 skinMul = float3(1.0);
    if ((tearOn || debugOn) && adu > 0.070 && adu < 0.168 && v > 0.344 && v < 0.382) {
        float tLid = saturate((adu - 0.082) / 0.076);
        float vRim = 0.357 + 0.0125 * sin(3.14159265 * tLid);
        float dRim = v - vRim;
        float alongMask = smoothstep(0.076, 0.086, adu) * (1.0 - smoothstep(0.152, 0.163, adu));
        float bandMask = exp(-pow(dRim / 0.0042, 2.0)) * alongMask;
        // World +Y shelf gate keeps waterline tightly hugged onto the upward-facing eyelid rim (nrm.y ~ +0.92)
        float shelfGate = smoothstep(-0.16, 0.34, geometryNormalWS.y);
        // Inner canthus tear pool (moist pink corner at adu ~ 0.086, v ~ 0.357)
        float2 cDelta = float2((adu - 0.086) / 0.010, (v - 0.357) / 0.0065);
        float carunclePool = exp(-dot(cDelta, cDelta) * 1.65);

        float rawTear = max(bandMask * shelfGate, carunclePool * 0.90);
        if (tearOn && tearLineStr > 1e-4 && rawTear > 1e-4) {
            tearWet = saturate(rawTear * tearLineStr * aaFade);
            // Subtle concave liquid meniscus micro-normal ridge catching pinpoint studio specular glints
            normalDelta += float2(0.0, clamp(-dRim / 0.0042, -1.5, 1.5) * 0.28 * bandMask * shelfGate * tearLineStr * aaFade);
            // Delicate healthy moist rosy tone right in the inner caruncle corner
            skinMul *= lerp(float3(1.0), float3(1.04, 0.85, 0.84), saturate(carunclePool * 0.45 * min(tearLineStr, 1.2)));
        }
        if (debugOn && rawTear > 0.08) {
            dbgRgb += float3(0.45, 1.00, 1.00) * rawTear;
            dbgA = max(dbgA, rawTear * 0.90);
        }
    }

    // ------------------------------------------------------------------------
    // M4.5A Dynamic Emotional Zygomatic Cheek Blush & Nasal Bridge Warmth
    // Measured cheek apple centered at adu ~ 0.118, v ~ 0.455
    // ------------------------------------------------------------------------
    float blushMask = 0.0;
    if ((blushOn || debugOn) && adu < 0.215 && v > 0.380 && v < 0.555) {
        float cx = (adu - 0.118) / 0.058;
        float cy = (v - (0.458 - (adu - 0.118) * 0.24)) / 0.044;
        float cheekBlob = exp(-(cx * cx + cy * cy) * 1.15) * (1.0 - smoothstep(0.492, 0.542, v));
        float nx = adu / 0.044;
        float ny = (v - 0.434) / 0.022;
        float noseWarmth = 0.26 * exp(-(nx * nx + ny * ny) * 1.35);
        float rawBlush = saturate(cheekBlob + noseWarmth);
        if (blushOn && blushInt > 1e-4 && rawBlush > 1e-4) {
            blushMask = saturate(rawBlush * blushInt * 0.74);
            // Hemoglobin capillary flush: slightly warm red, gently absorbing green & blue (never opaque paint)
            skinMul *= lerp(float3(1.0), float3(1.06, 0.77, 0.72), saturate(blushMask * 0.76));
        }
        if (debugOn && rawBlush > 0.15) {
            dbgRgb += float3(1.00, 0.36, 0.44) * (rawBlush * 0.45);
            dbgA = max(dbgA, rawBlush * 0.38);
        }
    }

    res.active = true;
    res.normalDeltaTS = clamp(normalDelta, float2(-0.90), float2(0.90));
    res.cavity = ((p.flags & kWrinkleFlagCavity) != 0u) ? saturate(cavity * p.weights1.w * aaFade) : 0.0;
    if ((p.flags & kWrinkleFlagRoughness) != 0u) {
        const float rGain = p.params2.x * aaFade;
        res.roughnessDelta = clamp((cavity * 0.14 - ridge * 0.045) * rGain, -0.18, 0.32);
        res.coatRoughDelta = clamp((cavity * 0.10 - ridge * 0.032) * rGain, -0.12, 0.24);
    }
    if (blushMask > 1e-4) {
        res.roughnessDelta -= 0.025 * blushMask;
    }
    res.tearLineWetness = tearWet;
    res.cheekBlush = blushMask;
    res.skinColorMul = skinMul;
    if (debugOn) {
        res.debugTint = dbgRgb;
        res.debugAlpha = saturate(dbgA);
    }
    return res;
}

} // namespace Metallic.CharacterWrinkles
