#language slang 2026
module ToonFaceComposite;
import ShaderCore;
import Material;
using Metallic;
using Metallic.Material;
#include "../../../Source/Runtime/Render/Core/ToonFaceCompositeParameters.h"
import ParameterRoot;

float toonRevZToLinearZ(ToonFaceCompositeParams p, float revZ)
{
    float zNear = p.camFwd.w;
    float zFar  = p.camEye.w;
    if ((p.flags & kToonCompositeFlagOrtho) != 0u) {
        return lerp(zFar, zNear, revZ);
    }
    return (zNear * zFar) / max(zNear + revZ * (zFar - zNear), 1e-6);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void toonFaceCompositeMain(uint3 tid : SV_DispatchThreadID)
{
    ToonFaceCompositeParams p = getParameters<ToonFaceCompositeParams>();
    uint2 px = tid.xy;
    if (px.x >= p.width || px.y >= p.height) {
        return;
    }

    float4 src = resolveUniform(p.sourceColor).Load(int3(px, 0));
    float3 color = src.rgb;

    if ((p.flags & kToonCompositeFlagEnabled) == 0u) {
        resolveUniform(p.outColor)[px] = float4(max(color, float3(0.0)), src.a);
        return;
    }

    uint surfaceMask = resolveUniform(p.toonSurfaceMask).Load(int3(px, 0));
    uint surfaceClass = surfaceMask & kToonSurfaceClassMask;
    bool stylized = (surfaceMask & kToonSurfaceStylizedBit) != 0u;

    if (!stylized || surfaceClass == kToonSurfaceClassNone) {
        resolveUniform(p.outColor)[px] = float4(max(color, float3(0.0)), src.a);
        return;
    }

    float sceneRevZ = resolveUniform(p.sceneDepth).Load(int3(px, 0));
    if (sceneRevZ <= 0.0) {
        resolveUniform(p.outColor)[px] = float4(max(color, float3(0.0)), src.a);
        return;
    }
    float pixelLinearZ = toonRevZToLinearZ(p, sceneRevZ);

    // ------------------------------------------------------------------------
    // 1. High-Precision Face-Only Bangs Depth-Offset Shadow
    //    Strictly gated to FaceSkin (EyeOrLiner is 100% exempt).
    // ------------------------------------------------------------------------
    if (surfaceClass == kToonSurfaceClassFaceSkin && (p.flags & kToonCompositeFlagBangsShadow) != 0u) {
        float offsetM = p.lightDirAndOffset.w;
        float maxDepthDeltaM = max(p.bangsShadowParams.x, 1e-3);
        float softnessPx = max(p.bangsShadowParams.y, 0.25);
        float strength = saturate(p.bangsShadowParams.z);
        float maxPx = max(p.bangsShadowParams.w, 1.0);
        float minPx = max(p.bangsShadowTint.w, 0.5);

        if (offsetM > 1e-5 && strength > 1e-4) {
            float3 L = p.lightDirAndOffset.xyz;
            float lLen2 = dot(L, L);
            L = (lLen2 > 1e-8) ? (L * rsqrt(lLen2)) : float3(0.35, 0.72, 0.60);

            // Screen +X is camera right; screen +Y is downward (-camUp).
            // Direction from shaded forehead pixel TOWARD the occluding bangs is +L.
            float lx = dot(L, p.camRight.xyz);
            float ly = dot(L, p.camUp.xyz);
            float2 screenToBangs = float2(lx, -ly);
            // Gentle anime vertical drop bias so flat front light retains a clean browline shadow.
            screenToBangs.y -= 0.35;
            float sLen = length(screenToBangs);
            float2 dirPx = (sLen > 1e-4) ? (screenToBangs / sLen) : float2(0.0, -1.0);

            float pxPerMeterX = ((p.flags & kToonCompositeFlagOrtho) != 0u)
                ? (0.5 * float(p.width) / max(p.camRight.w, 1e-4))
                : (0.5 * float(p.width) / max(pixelLinearZ * p.camRight.w, 1e-4));
            float pxPerMeterY = ((p.flags & kToonCompositeFlagOrtho) != 0u)
                ? (0.5 * float(p.height) / max(p.camUp.w, 1e-4))
                : (0.5 * float(p.height) / max(pixelLinearZ * p.camUp.w, 1e-4));

            float2 rawOffsetPx = dirPx * (offsetM * float2(pxPerMeterX, pxPerMeterY));
            float rawLenPx = length(rawOffsetPx);
            float clampedLenPx = clamp(rawLenPx, minPx, maxPx);
            float2 offsetPx = (rawLenPx > 1e-4) ? (rawOffsetPx * (clampedLenPx / rawLenPx)) : (dirPx * minPx);

            static const float2 kTapOffsets[5] = {
                float2( 0.0,  0.0),
                float2( 0.7071,  0.7071),
                float2(-0.7071,  0.7071),
                float2( 0.7071, -0.7071),
                float2(-0.7071, -0.7071),
            };
            static const float kTapWeights[5] = { 0.36, 0.16, 0.16, 0.16, 0.16 };

            int2 maxCoord = int2(int(p.width) - 1, int(p.height) - 1);
            float shadowCov = 0.0;
            [unroll]
            for (int i = 0; i < 5; ++i) {
                float2 tapF = float2(px) + offsetPx + kTapOffsets[i] * softnessPx;
                int2 tapPx = clamp(int2(round(tapF)), int2(0, 0), maxCoord);
                uint tapMask = resolveUniform(p.toonSurfaceMask).Load(int3(tapPx, 0));
                if ((tapMask & kToonSurfaceClassMask) == kToonSurfaceClassHairBangs) {
                    float tapRevZ = resolveUniform(p.sceneDepth).Load(int3(tapPx, 0));
                    if (tapRevZ > 0.0) {
                        float bangLinearZ = toonRevZToLinearZ(p, tapRevZ);
                        float depthDelta = pixelLinearZ - bangLinearZ;
                        if (depthDelta > 0.0005 && depthDelta < maxDepthDeltaM) {
                            float depthFade = 1.0 - smoothstep(maxDepthDeltaM * 0.72, maxDepthDeltaM, depthDelta);
                            shadowCov += kTapWeights[i] * depthFade;
                        }
                    }
                }
            }

            float crispShadow = smoothstep(0.18, 0.78, shadowCov) * strength;
            color = lerp(color, color * p.bangsShadowTint.rgb, crispShadow);
        }
    }

    // ------------------------------------------------------------------------
    // 2. Near-Depth-Gated Eyebrow / Eyelash / Eye See-Through Composite
    //    Strictly gated to HairBangs (HairMain back hair & hands never reveal eyes).
    // ------------------------------------------------------------------------
    if (surfaceClass == kToonSurfaceClassHairBangs &&
        (p.flags & (kToonCompositeFlagSeeThrough | kToonCompositeFlagHasOverlay)) ==
        (kToonCompositeFlagSeeThrough | kToonCompositeFlagHasOverlay)) {
        float4 overlay = resolveUniform(p.toonOverlayLayer).Load(int3(px, 0));
        if (overlay.a > 0.5) {
            float overlayRevZ = resolveUniform(p.toonOverlayDepth).Load(int3(px, 0));
            if (overlayRevZ > 0.0) {
                float overlayLinearZ = toonRevZToLinearZ(p, overlayRevZ);
                float depthDelta = overlayLinearZ - pixelLinearZ;
                float maxSeeThroughDeltaM = max(p.seeThroughParams.x, 1e-3);
                if (depthDelta > 0.0002 && depthDelta < maxSeeThroughDeltaM) {
                    float distFade = 1.0 - smoothstep(maxSeeThroughDeltaM * 0.70, maxSeeThroughDeltaM, depthDelta);
                    float featureWeight = (overlay.a < 1.5)
                        ? p.seeThroughParams.y
                        : ((overlay.a < 2.5) ? p.seeThroughParams.z : p.seeThroughParams.w);
                    float blend = saturate(featureWeight * distFade);
                    color = lerp(color, max(overlay.rgb, float3(0.0)), blend);
                }
            }
        }
    }

    resolveUniform(p.outColor)[px] = float4(max(color, float3(0.0)), src.a);
}
