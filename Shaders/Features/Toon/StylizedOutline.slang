#language slang 2026
module StylizedOutline;
import ShaderCore;
import Material;
using Metallic;
using Metallic.Material;
#include "../../../Source/Runtime/Render/Core/StylizedOutlineParameters.h"
import ParameterRoot;

float outlineRevZToLinearZ(StylizedOutlineParams p, float revZ)
{
    float zNear = p.camFwd.w;
    float zFar  = p.camEye.w;
    if ((p.flags & kStylizedOutlineFlagOrtho) != 0u) {
        return lerp(zFar, zNear, revZ);
    }
    return (zNear * zFar) / max(zNear + revZ * (zFar - zNear), 1e-6);
}

bool isExemptFaceFeature(uint surfaceClass)
{
    return surfaceClass >= kToonSurfaceClassEyeLiner && surfaceClass <= kToonSurfaceClassEyelash;
}

float3 computeCameraViewDir(StylizedOutlineParams p, uint2 px)
{
    float2 ndc = ((float2(px) + 0.5) / float2(max(p.width, 1u), max(p.height, 1u))) * 2.0 - 1.0;
    if ((p.flags & kStylizedOutlineFlagOrtho) != 0u) {
        return normalize(-p.camFwd.xyz);
    }
    // Screen +Y is downward (-camUp), screen +X is +camRight.
    float3 rayDir = p.camFwd.xyz + p.camRight.xyz * (ndc.x * p.camRight.w) - p.camUp.xyz * (ndc.y * p.camUp.w);
    return normalize(-rayDir);
}

// A short occlusion gradient on the *recessed* lock. Only sample actual hair,
// since ears share the ink group and facial details can sit behind the fringe.
bool isInkHair(uint mask)
{
    uint surface = mask & kToonSurfaceClassMask;
    return ((mask >> kToonSurfaceOutlineShift) & 0xFu) == kToonOutlineGroupHairInk &&
           (surface == kToonSurfaceClassHairBangs || surface == kToonSurfaceClassHairMain);
}

float hairOverlap(StylizedOutlineParams p, int2 px, int2 maxCoord, float zC, float mPerPx, float slope,
                  bool fringe, out float fineStroke)
{
    // Match the width of the shadow to a few millimetres of hair at portrait scale.
    // Fade sub-pixel contacts out at distance rather than expanding them across a lock.
    float radius = (fringe ? 0.00165 : 0.0042) / mPerPx;
    float coverage = saturate(radius);
    static const int2 axes[4] = { int2(-1,0), int2(1,0), int2(0,-1), int2(0,1) };
    float shade = 0.0;
    float4 exposed = float4(0.0);
    [unroll]
    for (int i = 0; i < 4; ++i) {
        float side = 0.0;
        [unroll]
        for (int j = 1; j <= 3; ++j) {
            int stepPx = max(1, int(round(radius * (float(j) / 3.0))));
            int2 tap = clamp(px + axes[i] * stepPx, int2(0), maxCoord);
            uint mask = resolveUniform(p.toonSurfaceMask).Load(int3(tap, 0));
            bool hairTap = isInkHair(mask);
            if (hairTap || !fringe) {
                float depth = resolveUniform(p.sceneDepth).Load(int3(tap, 0));
                float dz = zC - outlineRevZToLinearZ(p, depth);
                float rise = mPerPx * float(stepPx) * slope;
                float weight = (4.0 - float(j)) / 6.0;
                if (hairTap) {
                    float contact = smoothstep(0.0015, 0.007, dz - rise) * (1.0 - smoothstep(0.025, 0.045, dz));
                    side += contact * weight;
                }
                // Use the reverse depth step at the same taps to measure how
                // quickly a foreground lock gives way to the layer behind it.
                if (!fringe) {
                    exposed[i] += smoothstep(0.0015, 0.0055, -dz - rise) * weight;
                }
            }
        }
        shade = max(shade, side);
    }
    // Require a drop on opposite sides. A single silhouette keeps its full
    // contour. Fade out the test when the three taps collapse to one pixel.
    float paired = max(min(exposed.x, exposed.y), min(exposed.z, exposed.w));
    fineStroke = smoothstep(0.20, 0.94, paired) * smoothstep(0.9, 2.8, radius);
    return coverage * shade;
}

// ============================================================================
// Distance-Adaptive Screen-Space Depth-Offset Anime Blade Rim Light
// ============================================================================
// Projects the world shading normal into screen pixel space and tests a
// 3-tap anti-aliased outward depth discontinuity so true 3D silhouettes and
// layer breaks receive a crisp, uniform-width cel highlight blade strictly
// on lit / backlit contours — zero grey haze on flat interior surfaces and
// zero eye/brow/lash haloing.
void evaluateDepthOffsetBladeRim(
    StylizedOutlineParams p,
    uint2 px,
    int2 maxCoord,
    uint centerGroup,
    uint centerClass,
    float zC,
    float3 nC,
    float mPerPx,
    float tanGrazing,
    float distRefM,
    out float outRimWeight,
    out float outCoolRatio)
{
    outRimWeight = 0.0;
    outCoolRatio = 0.0;

    float rimStrength = max(p.rimParams.x, 0.0);
    if (rimStrength <= 1e-4) {
        return;
    }

    // Project normal onto screen plane (+X right, +Y down = -camUp).
    float2 nScreen = float2(dot(nC, p.camRight.xyz), -dot(nC, p.camUp.xyz));
    float nScreenLen = length(nScreen);
    // Suppress false depth hits on front-facing planes whose normals barely point sideways.
    float grazingGate = smoothstep(0.10, 0.34, nScreenLen);
    if (grazingGate <= 1e-4) {
        return;
    }

    // Dual directional gate: primary key light + optional studio back-rim light.
    float keyDot = dot(nC, p.rimKeyLightDirAndWidth.xyz);
    float keyGate = smoothstep(-0.22, 0.32, keyDot);
    float backWeight = saturate(p.rimBackLightDirAndScale.w);
    float backDot = dot(nC, p.rimBackLightDirAndScale.xyz);
    float backGate = smoothstep(-0.26, 0.28, backDot) * backWeight;
    float lightGate = max(keyGate, backGate * 0.96);
    if (lightGate <= 1e-4) {
        return;
    }
    outCoolRatio = saturate(backGate / max(keyGate + backGate, 1e-4));

    // Semantic class rim scaling: crisp hero blade on hair/cloth/shoulders; keep front FaceSkin chin
    // framed by crisp dark GFL2 ink outline rather than a bright white border (allow delicate side-profile rim).
    bool isFaceSkin = (centerClass == kToonSurfaceClassFaceSkin);
    bool isBodySkin = (centerClass == kToonSurfaceClassBodySkin);
    float groupRimScale = 1.00;
    if (isFaceSkin) {
        groupRimScale = saturate(p.rimParams.z) * smoothstep(0.42, 0.74, nScreenLen);
    } else if (isBodySkin) {
        groupRimScale = 0.88;
    } else if (centerGroup == kToonOutlineGroupHair) {
        groupRimScale = 1.15;
    } else if (centerGroup == kToonOutlineGroupStocking) {
        groupRimScale = 0.72;
    } else if (centerGroup == kToonOutlineGroupMetal) {
        groupRimScale = 0.85;
    } else if (centerGroup == kToonOutlineGroupVelvet || centerGroup == kToonOutlineGroupBoot) {
        groupRimScale = 1.18;
    }
    if (groupRimScale <= 1e-4) {
        return;
    }

    float2 dirPx = nScreen / max(nScreenLen, 1e-4);
    float2 perpPx = float2(-dirPx.y, dirPx.x);

    float baseRimPx = max(p.rimKeyLightDirAndWidth.w, 0.8);
    float rimDistScale = clamp(pow(distRefM / max(zC, 0.34), 0.36), 0.74, 1.46);
    float rimOffsetPx = clamp(baseRimPx * rimDistScale * (isFaceSkin ? 0.66 : 1.0), 1.65, 5.8);

    float rimDepthRel = max(p.rimParams.y, 0.004);
    float slopeDz = rimOffsetPx * mPerPx * tanGrazing * 1.40;
    float rThresh = max(rimDepthRel * zC * (isFaceSkin ? 1.50 : 1.0), slopeDz + 0.011);

    // 3-tap anti-aliased fan at the outward normal projection distance.
    static const float kFanLat[3] = { 0.0, 0.75, -0.75 };
    static const float kFanW[3]   = { 0.54, 0.23, 0.23 };

    float rimAccum = 0.0;
    [unroll]
    for (int t = 0; t < 3; ++t) {
        float2 samplePos = float2(px) + dirPx * rimOffsetPx + perpPx * kFanLat[t];
        int2 tPx = clamp(int2(round(samplePos)), int2(0, 0), maxCoord);
        uint tMask = resolveUniform(p.toonSurfaceMask).Load(int3(tPx, 0));
        uint tClass = tMask & kToonSurfaceClassMask;
        // Exempt eyes/brows/lashes never trigger bright rim rings around eyelids.
        if (isExemptFaceFeature(tClass)) {
            continue;
        }
        float tRevZ = resolveUniform(p.sceneDepth).Load(int3(tPx, 0));
        float hit = 0.0;
        if (tRevZ <= 0.0) {
            hit = 1.0;
        } else {
            float zT = outlineRevZToLinearZ(p, tRevZ);
            float dz = zT - zC;
            if (dz > rThresh) {
                hit = smoothstep(rThresh, rThresh * 1.70, dz);
                // Keep inner bangs strands hovering just in front of the forehead delicate and pastel
                // instead of harsh white wire edges, while preserving full heroic rim on outer silhouettes.
                if (centerClass == kToonSurfaceClassHairBangs &&
                    tClass == kToonSurfaceClassFaceSkin && dz < 0.09) {
                    hit *= 0.34;
                }
            }
        }
        rimAccum += hit * kFanW[t];
    }

    // Crisp anime cel blade step (sharp brushstroke inner edge, anti-aliased by fan + DLSS).
    float blade = smoothstep(0.22, 0.54, rimAccum);
    outRimWeight = saturate(blade * grazingGate * lightGate * groupRimScale) * rimStrength;
}

[shader("compute")]
[numthreads(8, 8, 1)]
void stylizedOutlineMain(uint3 tid : SV_DispatchThreadID)
{
    StylizedOutlineParams p = getParameters<StylizedOutlineParams>();
    uint2 px = tid.xy;
    if (px.x >= p.width || px.y >= p.height) {
        return;
    }

    float4 src = resolveUniform(p.sourceColor).Load(int3(px, 0));
    bool preExposed = (p.flags & kStylizedOutlineFlagPreExposedHdr) != 0u;
    float preExposure = preExposed ? max(p.hdrPreExposure, 1e-6) : 1.0;
    float invPreExposure = preExposed ? rcp(preExposure) : 1.0;
    float3 color = preExposed ? min(max(src.rgb, float3(0.0)), float3(65000.0)) : max(src.rgb, float3(0.0));

    if ((p.flags & kStylizedOutlineFlagEnabled) == 0u) {
        resolveUniform(p.outColor)[px] = float4(color, src.a);
        return;
    }

    uint centerMask = resolveUniform(p.toonSurfaceMask).Load(int3(px, 0));
    uint centerGroup = (centerMask >> kToonSurfaceOutlineShift) & 0xFu;
    uint centerClass = centerMask & kToonSurfaceClassMask;
    bool isHair = centerGroup == kToonOutlineGroupHair || centerGroup == kToonOutlineGroupHairInk;

    // Fast zero-overhead passthrough for photoreal scenes, background sky/studio,
    // and outline-exempt facial features (Eyes, Liner, Eyebrows, Eyelashes, Lace, EarFluff).
    if (centerGroup == kToonOutlineGroupDisabled || isExemptFaceFeature(centerClass)) {
        resolveUniform(p.outColor)[px] = float4(color, src.a);
        return;
    }

    float centerRevZ = resolveUniform(p.sceneDepth).Load(int3(px, 0));
    if (centerRevZ <= 0.0) {
        resolveUniform(p.outColor)[px] = float4(color, src.a);
        return;
    }

    float zC = outlineRevZToLinearZ(p, centerRevZ);
    bool hasNormal = (p.flags & kStylizedOutlineFlagHasNormal) != 0u;
    bool hasAlbedo = (p.flags & kStylizedOutlineFlagHasAlbedo) != 0u;

    float3 nC = float3(0.0);
    bool nCValid = false;
    if (hasNormal) {
        nC = resolveUniform(p.sceneNormal).Load(int3(px, 0)).xyz;
        float nLen2 = dot(nC, nC);
        if (nLen2 > 0.25) {
            nC *= rsqrt(nLen2);
            nCValid = true;
        }
    }

    // Distance-adaptive line width in pixels: crisp hairline on FaceSkin & metallic trims,
    // refined silhouette weight across closeup / bust / fullbody.
    float baseWidthPx = p.widthParams.x;
    float faceWidthScale = p.widthParams.y;
    float distRefM = max(p.widthParams.z, 0.25);
    float opacity = saturate(p.widthParams.w);
    float minWidthPx = max(p.skinInkBias.w, 0.45);
    float maxWidthPx = max(p.clothInkBias.w, minWidthPx);

    float distScale = clamp(pow(distRefM / max(zC, 0.28), 0.42), 0.72, 1.45);
    float groupWidthScale = 1.0;
    float groupOpacityScale = 1.0;
    bool isFaceSkin = (centerClass == kToonSurfaceClassFaceSkin);
    bool isBodySkin = (centerClass == kToonSurfaceClassBodySkin);
    if (isFaceSkin) {
        groupWidthScale = faceWidthScale;
        groupOpacityScale = 0.96;
    } else if (isBodySkin) {
        groupWidthScale = lerp(faceWidthScale, 1.0, 0.68);
        groupOpacityScale = 0.92;
    } else if (centerGroup == kToonOutlineGroupMetal) {
        groupWidthScale = 0.72;
        groupOpacityScale = 0.82;
    } else if (centerGroup == kToonOutlineGroupFur) {
        groupWidthScale = 0.86;
        groupOpacityScale = 0.88;
    }

    float targetWidthPx = clamp(baseWidthPx * distScale * groupWidthScale, minWidthPx, maxWidthPx);
    float subpixelCoverage = saturate(targetWidthPx);
    float outerRadiusPx = max(targetWidthPx, 1.0);
    int outerStep = clamp(int(ceil(outerRadiusPx)), 1, 3);

    // Grazing-angle-aware depth slope estimate so curved cheeks/arms never zebra-stripe.
    float mPerPx = ((p.flags & kStylizedOutlineFlagOrtho) != 0u)
        ? (2.0 * p.camUp.w / float(max(p.height, 1u)))
        : (2.0 * zC * p.camUp.w / float(max(p.height, 1u)));
    float3 viewDir = computeCameraViewDir(p, px);
    float ndv = nCValid ? clamp(abs(dot(nC, viewDir)), 0.14, 1.0) : 0.65;
    float tanGrazing = sqrt(max(1.0 - ndv * ndv, 0.0)) / ndv;
    float depthThreshRel = max(p.edgeParams.x, 0.002);
    float normalThresh = clamp(p.edgeParams.y, 0.10, 1.80);
    float groupEdgeStrength = saturate(p.edgeParams.z);

    // Normal crease lines are strictly enabled on cloth/hair/boots and disabled on skin/metal
    // so nose bridges, cheeks, clavicles, and gold chains remain ultra-clean.
    bool allowNormalCrease = hasNormal && nCValid && !isFaceSkin && !isBodySkin &&
                             (centerGroup != kToonOutlineGroupMetal) &&
                             (centerGroup != kToonOutlineGroupFur) &&
                             (centerGroup != kToonOutlineGroupStocking);

    static const int2 kDirs8[8] = {
        int2( 1,  0), int2(-1,  0), int2( 0,  1), int2( 0, -1),
        int2( 1,  1), int2(-1,  1), int2( 1, -1), int2(-1, -1),
    };
    static const float kDirLen[8] = {
        1.0, 1.0, 1.0, 1.0,
        1.41421356, 1.41421356, 1.41421356, 1.41421356,
    };

    int2 maxCoord = int2(int(p.width) - 1, int(p.height) - 1);

    float fineStroke = 0.0;
    if (isInkHair(centerMask)) {
        // Thin overlapping bangs transmit more of the underlying pigment.
        // Keep the deeper, wider contact shadow on the bulk of the hair.
        bool fringe = centerClass == kToonSurfaceClassHairBangs;
        float3 contactTint = fringe ? float3(0.77, 0.64, 0.82) : float3(0.46, 0.49, 0.79);
        float overlap = hairOverlap(p, int2(px), maxCoord, zC, mPerPx, tanGrazing, fringe, fineStroke);
        color *= lerp(float3(1.0), contactTint, overlap);
    }

    // ------------------------------------------------------------------------
    // 1. Evaluate Screen-Space Depth-Offset Anime Blade Rim Light (inner edge)
    // ------------------------------------------------------------------------
    float rimWeight = 0.0;
    float rimCoolRatio = 0.0;
    bool inkOnly = centerGroup == kToonOutlineGroupHairInk || centerGroup == kToonOutlineGroupSkinInk;
    if (!inkOnly &&
        (p.flags & kStylizedOutlineFlagRimEnabled) != 0u && hasNormal && nCValid) {
        evaluateDepthOffsetBladeRim(
            p, px, maxCoord, centerGroup, centerClass,
            zC, nC, mPerPx, tanGrazing, distRefM,
            rimWeight, rimCoolRatio);
    }

    // ------------------------------------------------------------------------
    // 2. Evaluate Distance-Adaptive Chromatic Ink Outline (outer edge)
    // ------------------------------------------------------------------------
    // Evaluate ring 0 (1-px inner core) and ring 1 (outer extension) independently so
    // wider target widths NEVER dilute the crisp 1-px core silhouette!
    float bestEdge = 0.0;
    float silhouetteBoost = 0.0;

    int ringCount = (outerStep > 1 && targetWidthPx > 1.02) ? 2 : 1;

    [unroll]
    for (int ring = 0; ring < 2; ++ring) {
        if (ring >= ringCount) {
            break;
        }
        int stepMul = (ring == 0) ? 1 : outerStep;
        float ringWeight = (ring == 0)
            ? 1.0
            : saturate((targetWidthPx - float(outerStep - 1)) * 0.95);
        if (ringWeight <= 1e-4) {
            continue;
        }

        float rDepthSum = 0.0, rDepthMax = 0.0;
        float rGroupSum = 0.0, rGroupMax = 0.0;
        float rNormSum  = 0.0, rNormMax  = 0.0;
        float rWsum = 0.0;

        [unroll]
        for (int i = 0; i < 8; ++i) {
            if (ring == 1 && i >= 4 && targetWidthPx < 1.55) {
                continue;
            }
            int2 nPx = clamp(int2(px) + kDirs8[i] * stepMul, int2(0, 0), maxCoord);
            float dirWeight = (i < 4) ? 1.0 : 0.72;
            rWsum += dirWeight;

            uint nMask = resolveUniform(p.toonSurfaceMask).Load(int3(nPx, 0));
            uint nGroup = (nMask >> kToonSurfaceOutlineShift) & 0xFu;
            uint nClass = nMask & kToonSurfaceClassMask;
            float nRevZ = resolveUniform(p.sceneDepth).Load(int3(nPx, 0));

            // 1. Silhouette / Depth-Discontinuity Edge (foreground-owned -> zero DLSS ghosting!)
            float dEdge = 0.0;
            float zN = (nRevZ > 0.0) ? outlineRevZToLinearZ(p, nRevZ) : p.camEye.w;
            if (nRevZ <= 0.0) {
                dEdge = 1.0;
                silhouetteBoost = max(silhouetteBoost, ringWeight);
            } else {
                float dz = zN - zC;
                float stepDistPx = kDirLen[i] * float(stepMul);
                float expectedSlopeDz = stepDistPx * mPerPx * tanGrazing * 1.50;
                float classDepthMul = isFaceSkin ? 1.02 : (isHair ? 0.82 : 0.94);
                float dThresh = max(depthThreshRel * zC * classDepthMul, expectedSlopeDz + 0.0065);
                if (dz > dThresh) {
                    dEdge = smoothstep(dThresh, dThresh * 1.90, dz);
                    if (nGroup == kToonOutlineGroupDisabled && dz > 0.18) {
                        silhouetteBoost = max(silhouetteBoost, dEdge * ringWeight);
                    }
                }
            }

            // 2. Semantic OutlineGroup Boundary Edge (exempt eyes/brows/lashes never halo FaceSkin!)
            float gEdge = 0.0;
            if (nGroup != centerGroup && !isExemptFaceFeature(nClass)) {
                if (zN >= zC - 0.004 || nGroup == kToonOutlineGroupDisabled) {
                    float seamMul = (nGroup == kToonOutlineGroupDisabled) ? 0.98 : 0.84;
                    if (isFaceSkin && nClass == kToonSurfaceClassHairBangs) {
                        seamMul = 0.24;
                    }
                    gEdge = seamMul;
                }
            }

            // 3. Sharp Geometric Normal Crease Edge (GFL2 cloth folds & hair-lock ridges; OFF on skin/metal/fur)
            float nEdge = 0.0;
            if (allowNormalCrease && ring == 0 && nGroup == centerGroup && nRevZ > 0.0 && abs(zN - zC) < 0.025) {
                float3 nN = resolveUniform(p.sceneNormal).Load(int3(nPx, 0)).xyz;
                float nNLen2 = dot(nN, nN);
                if (nNLen2 > 0.25) {
                    nN *= rsqrt(nNLen2);
                    float nDiff = 1.0 - dot(nC, nN);
                    if (nDiff > normalThresh) {
                        nEdge = smoothstep(normalThresh, normalThresh * 1.75, nDiff) * 0.84;
                    }
                }
            }

            rDepthSum += dEdge * dirWeight;
            rDepthMax = max(rDepthMax, dEdge);
            rGroupSum += gEdge * dirWeight;
            rGroupMax = max(rGroupMax, gEdge);
            rNormSum  += nEdge * dirWeight;
            rNormMax  = max(rNormMax, nEdge);
        }

        float invW = 1.0 / max(rWsum, 1e-4);
        // Blend directional peak with ring coverage for crisp, continuous strokes without noisy dots.
        float depthSig  = saturate(lerp(rDepthSum * invW * 3.0, rDepthMax, 0.52));
        float groupSig  = saturate(lerp(rGroupSum * invW * 2.8, rGroupMax, 0.46)) * groupEdgeStrength;
        float normalSig = saturate(lerp(rNormSum  * invW * 2.8, rNormMax,  0.35));

        float ringEdge = max(depthSig, max(groupSig, normalSig));
        // Outer ring emphasizes true outer silhouette & strong depth contours (tapered inner seams).
        float ringScale = (ring == 0) ? 1.0 : (ringWeight * lerp(0.55, 0.92, silhouetteBoost));
        bestEdge = max(bestEdge, ringEdge * ringScale);
    }

    float crispEdge = smoothstep(0.18, 0.78, bestEdge);
    // Give outer character silhouettes slightly fuller ink authority than interior material seams.
    float effOpacity = saturate(opacity * groupOpacityScale * lerp(0.88, 1.08, silhouetteBoost));
    float inkAlpha = saturate(crispEdge * subpixelCoverage * effOpacity);
    // A tapered wisp becomes one tinted stroke across its entire width.
    inkAlpha = lerp(inkAlpha, 0.31 * subpixelCoverage * opacity, fineStroke);

    if (inkAlpha <= 1e-4 && rimWeight <= 1e-4) {
        resolveUniform(p.outColor)[px] = float4(color, src.a);
        return;
    }

    // Shared diffuse albedo reference for both chromatic blade rim and darkened ink coloring.
    float3 chromaRef = color * invPreExposure;
    if (hasAlbedo) {
        float4 alb = resolveUniform(p.diffuseAlbedo).Load(int3(px, 0));
        if (alb.a > 0.5) {
            chromaRef = max(alb.rgb, float3(0.01));
        }
    }
    float refLuma = max(Metallic.WorkingColor::luminance(chromaRef), 1e-4);
    float3 normalizedHue = saturate(chromaRef / refLuma);

    // ------------------------------------------------------------------------
    // 3. Apply Blade Rim Light FIRST (cleanly hugging INSIDE the ink outline)
    // ------------------------------------------------------------------------
    float3 litColor = color;
    if (rimWeight > 1e-4) {
        float rimAlbedoMix = saturate(p.rimTintAndAlbedoMix.w);
        float coolMix = saturate(p.rimParams.w) * rimCoolRatio;
        float3 baseRimTint = p.rimTintAndAlbedoMix.rgb;
        // Shift subtly warmer on skin key-lit edges and gently cooler moonlight-lavender on backlit contours.
        if (isFaceSkin || isBodySkin) {
            baseRimTint *= float3(1.04, 0.95, 0.92);
        }
        float3 coolRimTint = baseRimTint * float3(0.86, 0.92, 1.12);
        float3 dirRimTint = lerp(baseRimTint, coolRimTint, coolMix);
        // Albedo-tinted pastel highlight calibrated for Scene-Linear HDR -> ACES2 tonemapping:
        // clearly separates dark velvet/boots/hair & shoulders with a luminous anime ribbon
        // while keeping warm peach skin edges natural and never clipping to harsh flat white.
        float3 albedoLifted = lerp(float3(1.0), normalizedHue, 0.58) * (0.58 + 0.42 * saturate(refLuma * 1.5));
        float3 rimHighlight = lerp(dirRimTint, dirRimTint * (albedoLifted + float3(0.45)), rimAlbedoMix);

        float srcLuma = max(Metallic.WorkingColor::luminance(color * invPreExposure), 0.05);
        float rimRadianceScale = lerp(0.88, 1.42, saturate(srcLuma * 0.72)) * (1.0 - inkAlpha * 0.85);
        float rimEnergy = rimWeight * rimRadianceScale;
        rimEnergy = rimEnergy / (1.0 + 0.30 * rimEnergy);
        litColor = color + rimHighlight * (rimEnergy * preExposure);
    }

    // ------------------------------------------------------------------------
    // 4. Apply Chromatic Darkened Ink Outline SECOND (outer contour frame)
    // ------------------------------------------------------------------------
    float3 finalColor = litColor;
    if (inkAlpha > 1e-4) {
        float colorDarken = clamp(p.edgeParams.w, 0.05, 0.75);
        float3 chromaBoosted = lerp(float3(1.0), normalizedHue, 0.48);

        float3 inkBias = p.clothInkBias.rgb;
        if (isFaceSkin || isBodySkin) {
            inkBias = p.skinInkBias.rgb;
        } else if (centerGroup == kToonOutlineGroupMetal) {
            inkBias = float3(0.24, 0.16, 0.09);
        }

        float3 inkMultiplier = saturate(inkBias * chromaBoosted * (colorDarken / 0.18));
        float3 inkColor = color * inkMultiplier;
        finalColor = lerp(litColor, inkColor, inkAlpha);
    }

    resolveUniform(p.outColor)[px] = float4(preExposed ? min(max(finalColor, float3(0.0)), float3(65000.0)) : max(finalColor, float3(0.0)), src.a);
}
