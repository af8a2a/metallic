#language slang 2026
module ToonFaceComposite;
import ShaderCore;
import Material;
import GPUDriven;
using Metallic;
using Metallic.Material;
using Metallic.GPUDriven;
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

float3 toonReconstructWorldPos(ToonFaceCompositeParams p, uint2 px, float linearZ)
{
    float2 ndc = ((float2(px) + 0.5) / float2(max(p.width, 1u), max(p.height, 1u))) * 2.0 - 1.0;
    if ((p.flags & kToonCompositeFlagOrtho) != 0u) {
        return p.camEye.xyz + p.camRight.xyz * (ndc.x * p.camRight.w) - p.camUp.xyz * (ndc.y * p.camUp.w)
             + p.camFwd.xyz * linearZ;
    }
    float3 rayDir = p.camFwd.xyz + p.camRight.xyz * (ndc.x * p.camRight.w) - p.camUp.xyz * (ndc.y * p.camUp.w);
    return p.camEye.xyz + rayDir * linearZ;
}

float toonInterleavedGradientNoise(uint2 px, uint frameIndex)
{
    float2 pf = float2(px) + 0.5;
    float base = fract(52.9829189 * fract(dot(pf, float2(0.06711056, 0.00583715))));
    return fract(base + 0.61803399 * float(frameIndex & 63u));
}

#if defined(METALLIC_TOON_RAYQUERY) && METALLIC_TOON_RAYQUERY
// 3D Hardware RayQuery Ground-Truth semantic bangs shadow:
// Traces stratified micro-cone rays directly against the live GPU-skinned CLAS TLAS,
// committing ONLY triangles whose material belongs to kToonSurfaceClassHairBangs.
// - Zero viewport clipping (works identically when bangs leave the top of the screen)
// - Zero macro maxPx clamp (exact 3D geometric parallax at any zoom distance)
// - Zero eyebrow/eyelash cutout notches (non-HairBangs candidates are transparently skipped)
// - Contact-hardening soft area-light penumbra via Vogel disk cone sampling
float evaluateRayQuery3DBangsShadow(
    ToonFaceCompositeParams p,
    uint2 px,
    float3 posWS,
    float3 normalWS,
    bool hasValidNormal)
{
    float3 L = p.lightDirAndOffset.xyz;
    float lLen2 = dot(L, L);
    L = (lLen2 > 1e-8) ? (L * rsqrt(lLen2)) : float3(0.45, 0.45, 0.77);

    // Optional stylized elevation floor so near-horizontal studio softboxes still
    // drape a clean downward anime bangs shadow while tracking true 3D light azimuth.
    float minElevation = clamp(p.rayQueryParams.y, 0.0, 0.85);
    if (L.y < minElevation) {
        L.y = minElevation;
        L = normalize(L);
    }

    float ndlGate = 1.0;
    if (hasValidNormal) {
        float ndl = dot(normalWS, L);
        ndlGate = smoothstep(-0.08, 0.14, ndl);
        if (ndlGate <= 1e-4) {
            return 0.0;
        }
    }

    float coneHalfAngle = clamp(p.rayQueryParams.x, 0.0, 0.35);
    float originBiasM   = clamp(p.rayQueryParams.z, 0.0005, 0.015);
    float maxRayDistM   = max(p.rayQueryParams.w, 0.01);
    uint sampleCount    = clamp(p.rayQuerySamples, 1u, 16u);

    float3 offsetDir = hasValidNormal ? normalWS : L;
    float3 rayOrigin = posWS + offsetDir * originBiasM;

    float3 refAxis = abs(L.y) < 0.95 ? float3(0.0, 1.0, 0.0) : float3(1.0, 0.0, 0.0);
    float3 tangent = normalize(cross(refAxis, L));
    float3 bitangent = cross(L, tangent);

    RaytracingAccelerationStructure tlas = resolveDescriptor(
        DescriptorHandle<RaytracingAccelerationStructure>(uint2(uint(p.tlas), uint(p.tlas >> 32u))));
    StructuredBuffer<StreamInstance> streamInstances = resolveUniform(p.streamInstances);
    StructuredBuffer<SceneMaterialData> materials = resolveUniform(p.materials);

    float tanCone = tan(coneHalfAngle);
    float phi0 = 6.2831853 * toonInterleavedGradientNoise(px, p.frameIndex);
    float shadowAccum = 0.0;

    [loop]
    for (uint s = 0u; s < sampleCount; ++s) {
        float3 rayDir = L;
        if (sampleCount > 1u && tanCone > 1e-4) {
            float r = sqrt((float(s) + 0.5) / float(sampleCount));
            float theta = phi0 + float(s) * 2.39996323;
            rayDir = normalize(L + (tangent * cos(theta) + bitangent * sin(theta)) * (r * tanCone));
        }

        RayDesc desc;
        desc.Origin = rayOrigin;
        desc.Direction = rayDir;
        desc.TMin = 0.0004;
        desc.TMax = maxRayDistM;

        // FORCE_NON_OPAQUE ensures every candidate triangle invokes Proceed() so only
        // kToonSurfaceClassHairBangs triangles commit; eyebrows, lashes, and skin wrinkles
        // are completely transparent to the shadow ray.
        RayQuery<RAY_FLAG_FORCE_NON_OPAQUE> q;
        q.TraceRayInline(tlas, RAY_FLAG_FORCE_NON_OPAQUE, 0xffu, desc);
        while (q.Proceed()) {
            if (q.CandidateType() == CANDIDATE_NON_OPAQUE_TRIANGLE) {
                uint instId = q.CandidateInstanceID();
                if ((instId & kToonHWRTGroomInstanceIdBit) == 0u && instId < p.streamInstanceCount) {
                    uint matIdx = streamInstances[instId].materialIndex;
                    if (matIdx < p.materialCount) {
                        uint hitMask = materials[matIdx].terrainLayerBinding.z & 0xffu;
                        if ((hitMask & kToonSurfaceClassMask) == kToonSurfaceClassHairBangs) {
                            q.CommitNonOpaqueTriangleHit();
                        }
                    }
                }
            }
        }

        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            float hitT = q.CommittedRayT();
            float distFade = 1.0 - smoothstep(maxRayDistM * 0.72, maxRayDistM, hitT);
            shadowAccum += distFade;
        }
    }

    return saturate(shadowAccum / float(sampleCount)) * ndlGate;
}
#endif

float evaluateScreenSpaceBangsShadow(ToonFaceCompositeParams p, uint2 px, float pixelLinearZ)
{
    float offsetM = p.lightDirAndOffset.w;
    float maxDepthDeltaM = max(p.bangsShadowParams.x, 1e-3);
    float softnessPx = max(p.bangsShadowParams.y, 0.25);
    float maxPx = max(p.bangsShadowParams.w, 1.0);
    float minPx = max(p.bangsShadowTint.w, 0.5);

    if (offsetM <= 1e-5) {
        return 0.0;
    }

    float3 L = p.lightDirAndOffset.xyz;
    float lLen2 = dot(L, L);
    L = (lLen2 > 1e-8) ? (L * rsqrt(lLen2)) : float3(0.35, 0.72, 0.60);

    float lx = dot(L, p.camRight.xyz);
    float ly = dot(L, p.camUp.xyz);
    float2 screenToBangs = float2(lx, -ly);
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

    return smoothstep(0.18, 0.78, shadowCov);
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
    // 1. Face-Only Bangs Shadow (Strictly gated to FaceSkin; EyeOrLiner exempt)
    //    Prefers 3D Hardware RayQuery Ground Truth when TLAS & materials are bound.
    // ------------------------------------------------------------------------
    if (surfaceClass == kToonSurfaceClassFaceSkin && (p.flags & kToonCompositeFlagBangsShadow) != 0u) {
        float strength = saturate(p.bangsShadowParams.z);
        if (strength > 1e-4) {
            float shadowWeight = 0.0;
#if defined(METALLIC_TOON_RAYQUERY) && METALLIC_TOON_RAYQUERY
            if ((p.flags & kToonCompositeFlagRayQuery3D) != 0u) {
                float3 posWS = toonReconstructWorldPos(p, px, pixelLinearZ);
                if ((p.flags & kToonCompositeFlagHasWorldPos) != 0u) {
                    float4 posSample = resolveUniform(p.scenePosition).Load(int3(px, 0));
                    if (posSample.w > 0.0) {
                        posWS = posSample.xyz;
                    }
                }
                float3 normalWS = float3(0.0, 0.0, 1.0);
                bool hasValidNormal = false;
                if ((p.flags & kToonCompositeFlagHasWorldNormal) != 0u) {
                    float3 nSample = resolveUniform(p.sceneNormal).Load(int3(px, 0)).xyz;
                    float nLen2 = dot(nSample, nSample);
                    if (nLen2 > 0.25) {
                        normalWS = nSample * rsqrt(nLen2);
                        hasValidNormal = true;
                    }
                }
                shadowWeight = evaluateRayQuery3DBangsShadow(p, px, posWS, normalWS, hasValidNormal);
            } else
#endif
            {
                shadowWeight = evaluateScreenSpaceBangsShadow(p, px, pixelLinearZ);
            }
            float finalShadow = saturate(shadowWeight * strength);
            color = lerp(color, color * p.bangsShadowTint.rgb, finalShadow);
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
