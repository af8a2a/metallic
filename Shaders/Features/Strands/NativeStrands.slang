module NativeStrands;

import ShaderCore;
import Material;
import MaterialProgram;
import FiberMaterial;
import FiberLighting;
import RTXCRFiber;
import RTXCRHair;
import RTXCRMaterialAdapter;
import RTXCRMaterialParameters;
using Metallic;
using Metallic.Material;
using Metallic.Lighting;
#include "../../../Source/Runtime/Render/Core/StrandParameters.h"
import ParameterRoot;

float3 safeNormalize(float3 v, float3 fallback) { return dot(v, v) > 1e-16 ? normalize(v) : fallback; }

static const float kStrandPi = 3.14159265359;
static const uint kStrandEnvFilterWidth = 256u;
static const uint kStrandEnvFilterHeight = 128u;
static const uint kStrandEnvFilterLayers = 8u;

float3 strandRotateEnvDir(float3 dir, float radians)
{
    float s = sin(radians);
    float c = cos(radians);
    return float3(c * dir.x - s * dir.z, dir.y, s * dir.x + c * dir.z);
}

float2 strandEnvDirToUv(float3 dir)
{
    return float2(atan2(dir.z, dir.x) / (2.0 * kStrandPi) + 0.5,
        acos(clamp(dir.y, -1.0, 1.0)) / kStrandPi);
}

float3 sampleStrandEnvRadiance(StrandParameters p, float3 worldDir)
{
    if (p.hasEnvRadiance == 0u || p.envParams.x <= 0.0) { return float3(0.0); }
    float3 localDir = strandRotateEnvDir(safeNormalize(worldDir, float3(0, 1, 0)), p.envParams.y);
    float2 uv = strandEnvDirToUv(localDir);
    return max(resolveUniform(p.envRadiance).SampleLevel(resolveUniform(p.envSampler), uv, 0.0).rgb, float3(0.0)) * p.envParams.x;
}

float3 sampleStrandEnvPrefilteredLayer(StrandParameters p, float3 localDir, uint layer)
{
    int2 size = int2(int(kStrandEnvFilterWidth), int(kStrandEnvFilterHeight));
    float2 texel = strandEnvDirToUv(localDir) * float2(size) - 0.5;
    int2 baseP = int2(floor(texel));
    float2 f = frac(texel);
    uint layerOffset = layer * kStrandEnvFilterWidth * kStrandEnvFilterHeight;
    int x0 = ((baseP.x % size.x) + size.x) % size.x;
    int x1 = (x0 + 1) % size.x;
    int y0 = clamp(baseP.y, 0, size.y - 1);
    int y1 = clamp(baseP.y + 1, 0, size.y - 1);
    float3 c00 = p.envPrefiltered.load(layerOffset + uint(y0 * size.x + x0)).rgb;
    float3 c10 = p.envPrefiltered.load(layerOffset + uint(y0 * size.x + x1)).rgb;
    float3 c01 = p.envPrefiltered.load(layerOffset + uint(y1 * size.x + x0)).rgb;
    float3 c11 = p.envPrefiltered.load(layerOffset + uint(y1 * size.x + x1)).rgb;
    return max(lerp(lerp(c00, c10, f.x), lerp(c01, c11, f.x), f.y), float3(0.0));
}

float3 sampleStrandEnvSpecular(StrandParameters p, float3 worldDir, float roughness)
{
    if (p.hasEnvIBL == 0u || p.envParams.x <= 0.0) { return float3(0.0); }
    float3 dir = safeNormalize(worldDir, float3(0, 1, 0));
    float3 localDir = strandRotateEnvDir(dir, p.envParams.y);
    float level = saturate(roughness) * float(kStrandEnvFilterLayers - 1u);
    uint lo = uint(floor(level));
    uint hi = min(lo + 1u, kStrandEnvFilterLayers - 1u);
    float3 a = (lo == 0u && p.hasEnvRadiance != 0u)
        ? sampleStrandEnvRadiance(p, dir)
        : sampleStrandEnvPrefilteredLayer(p, localDir, lo) * p.envParams.x;
    float3 b = sampleStrandEnvPrefilteredLayer(p, localDir, hi) * p.envParams.x;
    return lerp(a, b, frac(level));
}

float3 evaluateStrandEnvIrradianceSH(StrandParameters p, float3 worldNormal)
{
    if (p.hasEnvIBL == 0u || p.envParams.x <= 0.0) { return float3(0.0); }
    float3 localNormal = strandRotateEnvDir(safeNormalize(worldNormal, float3(0, 1, 0)), p.envParams.y);
    SH::L2RGB sh;
    [unroll] for (uint i = 0u; i < 9u; ++i) {
        sh.c[i] = p.envIrradianceSH.load(i).rgb;
    }
    return max(SH::evaluate(sh, localNormal), float3(0.0)) * p.envParams.x;
}

float3 strandCameraRayDirection(StrandCamera c, uint2 pixel, uint2 extent)
{
    float2 ndc = ((float2(pixel) + 0.5) / max(float2(extent), float2(1.0))) * 2.0 - 1.0;
    if (c.rightTan.w <= 0.0) {
        return safeNormalize(c.forwardFar.xyz, float3(0, 0, -1));
    }
    float3 dir = c.forwardFar.xyz +
        c.rightTan.xyz * (ndc.x * c.upAspect.w * c.rightTan.w) -
        c.upAspect.xyz * (ndc.y * c.rightTan.w);
    return safeNormalize(dir, c.forwardFar.xyz);
}

// UE5 Groom split-lobe environment IBL: R (primary specular) + TRT (internal glint) + TT (backlit transmission)
// + Dual-Scattering Multi-Scatter SH diffuse irradiance, occluded by root AO and DOM thickness proxy.
float3 evaluateStrandEnvironmentIBL(
    StrandParameters p,
    float3 tangentWS,
    float3 normalWS,
    float3 wo,
    Metallic.RTXCR.HairMaterialData hairData,
    float3 sigmaA,
    float3 scatterAlbedo,
    float opticalDepthHair,
    float shadowDensity,
    float multiScatterStrength,
    float rootOcclusion)
{
    if (p.hasEnvIBL == 0u || p.envParams.x <= 0.0) { return float3(0.0); }

    // 1. Construct UE5 pseudo-normal N_fake perpendicular to tangent T facing the camera
    float3 nFake = safeNormalize(wo - tangentWS * dot(wo, tangentWS), normalWS);
    float3 nEnv = safeNormalize(lerp(nFake, normalWS, 0.35), nFake);

    // 2. Cuticle-shifted reflection/transmission directions (R shifted toward root, TRT toward tip, TT backlit -wo)
    float alphaRad = hairData.cuticleAngleInDegrees * (kStrandPi / 180.0);
    float3 nR = safeNormalize(nFake - tangentWS * sin(2.0 * alphaRad), nFake);
    float3 nTRT = safeNormalize(nFake + tangentWS * sin(3.0 * alphaRad), nFake);
    float3 dirR = reflect(-wo, nR);
    float3 dirTRT = reflect(-wo, nTRT);
    float3 dirTT = safeNormalize(-wo + tangentWS * sin(alphaRad), -wo);

    // 3. Cylinder-averaged Fresnel and Chiang 2016 Beer-Lambert / multi-scatter reflectance
    float f0 = (hairData.ior - 1.0) / max(hairData.ior + 1.0, 1e-4);
    f0 = f0 * f0;
    // Cylinder cross-section average Fresnel (h in [-1, 1]) is moderately higher than normal-incidence f0
    float fCyl = lerp(f0, 0.16, 0.35);
    // Single-chord (TT, L ~= 2r) and double-chord (TRT, L ~= 4r) internal cylinder absorption
    float3 attTT = exp(-sigmaA * 2.0);
    float3 attTRT = exp(-sigmaA * 4.0);
    float betaM = clamp(hairData.longitudinalRoughness, 0.06, 0.95);
    float betaN = clamp(hairData.azimuthalRoughness, 0.06, 0.95);
    // Exact inverse of Chiang 2016 absorptionCoefficientFromColor (HairMaterial.slang:140):
    // maps volumetric absorption sigmaA -> effective infinite-bounce multi-scatter hair diffuse albedo.
    float chiangBetaPoly = 5.969 - 0.215 * betaN + 2.532 * betaN * betaN -
        10.73 * pow(betaN, 3.0) + 5.574 * pow(betaN, 4.0) + 0.245 * pow(betaN, 5.0);
    float3 multiScatterAlbedo = exp(-chiangBetaPoly * sqrt(max(sigmaA, float3(0.0))));

    // 4. Environment self-occlusion combining root AO + soft DOM volume depth attenuation
    float tauScaled = max(opticalDepthHair * shadowDensity, 0.0);
    float envVisDirect = rootOcclusion * lerp(1.0, exp(-tauScaled * 0.55), 0.72);
    float3 envVisScatter = rootOcclusion * lerp(float3(1.0), pow(scatterAlbedo, 0.70 * sqrt(tauScaled)), 0.72);

    float specScale = p.envParams.z;
    float transScale = p.envParams.w;
    float scatterScale = p.envScatterParams.x;

    // Lobe R: primary achromatic silky specular reflection
    float3 envR = sampleStrandEnvSpecular(p, dirR, betaM);
    float3 iblR = envR * (fCyl * 0.55 * envVisDirect * specScale);

    // Lobe TRT: shifted chromatic internal reflection glint
    float3 envTRT = sampleStrandEnvSpecular(p, dirTRT, clamp(betaM * 1.55 + 0.12, 0.18, 1.0));
    float trtWeight = (1.0 - fCyl) * (1.0 - fCyl) * fCyl * 1.45;
    float3 iblTRT = envTRT * (trtWeight * attTRT * envVisScatter * specScale);

    // Lobe TT: backlit environment transmission halo
    float3 envTT = sampleStrandEnvSpecular(p, dirTT, clamp(0.35 * betaM + 0.45 * betaN + 0.15, 0.25, 1.0));
    float ttWeight = (1.0 - fCyl) * (1.0 - fCyl) * 0.16;
    float3 iblTT = envTT * (ttWeight * attTT * envVisScatter * transScale);

    // Dual-Scattering Multi-Scatter Diffuse SH (cosine-convolved irradiance / pi * Chiang multiScatterAlbedo)
    float3 shIrradiance = evaluateStrandEnvIrradianceSH(p, nEnv);
    float3 iblMultiScatter = (shIrradiance / kStrandPi) * multiScatterAlbedo *
        envVisScatter * ((0.70 + 0.55 * multiScatterStrength) * scatterScale);

    return iblR + iblTRT + iblTT + iblMultiScatter;
}

uint floatToOrderedUint(float v)
{
    uint bits = asuint(v);
    uint mask = ((bits >> 31u) != 0u) ? 0xffffffffu : 0x80000000u;
    return bits ^ mask;
}

float orderedUintToFloat(uint u)
{
    uint mask = ((u >> 31u) != 0u) ? 0x80000000u : 0xffffffffu;
    return asfloat(u ^ mask);
}

void bufferAtomicAdd(RWBufferSpan<uint> span, uint index, uint value, out uint prev)
{
    prev = 0u;
    if (span.contains(index)) {
        resolveUniform(span.resource).InterlockedAdd(span.byteOffset + index * 4u, value, prev);
    }
}

void bufferAtomicMin(RWBufferSpan<uint> span, uint index, uint value)
{
    if (span.contains(index)) {
        uint prev;
        resolveUniform(span.resource).InterlockedMin(span.byteOffset + index * 4u, value, prev);
    }
}

void bufferAtomicAddUInt4Lane(RWBufferSpan<uint4> span, uint index, uint lane, uint value)
{
    if (span.contains(index) && lane < 4u) {
        uint prev;
        resolveUniform(span.resource).InterlockedAdd(span.byteOffset + index * 16u + lane * 4u, value, prev);
    }
}

float3 strandPosition(float3 p, float u, float phase, float amplitude)
{
    return p + float3(sin(phase) * amplitude * u * u, 0, 0);
}

float3 strandProject(float3 p, StrandCamera c, uint2 extent)
{
    float3 d = p - c.eyeNear.xyz;
    float z = dot(d, c.forwardFar.xyz);
    float scale = c.rightTan.w > 0 ? max(z, c.eyeNear.w) * c.rightTan.w : -c.rightTan.w;
    float2 ndc = float2(dot(d, c.rightTan.xyz) / c.upAspect.w, -dot(d, c.upAspect.xyz)) / scale;
    return float3((ndc * 0.5 + 0.5) * float2(extent), z);
}

float segmentDistanceSq2D(float2 p, float2 a, float2 b)
{
    float2 ab = b - a;
    float t = saturate(dot(p - a, ab) / max(dot(ab, ab), 1e-12));
    float2 d = p - (a + ab * t);
    return dot(d, d);
}

// Clip a segment to camera near/far planes and project its screen-space capsule bounds.
bool strandProjectSegment(
    StrandSegment s, StrandFrame f,
    out float2 pa, out float2 pb, out float maxPixelRadius, out float opacity)
{
    pa = 0; pb = 0; maxPixelRadius = 0; opacity = 0;
    opacity = s.shape.y * smoothstep(s.shape.z, s.shape.z + 0.03125, f.density);
    if (opacity <= 0.0) { return false; }
    float3 a = strandPosition(s.a.xyz, s.normalU.w, f.phase, f.amplitude);
    float3 b = strandPosition(s.b.xyz, s.shape.x, f.phase, f.amplitude);
    float za = dot(a - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz);
    float zb = dot(b - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz);
    float lo = 0.0, hi = 1.0, dz = zb - za;
    if (abs(dz) < 1e-12) {
        if (za < f.camera.eyeNear.w || za > f.camera.forwardFar.w) { return false; }
    } else {
        float t0 = (f.camera.eyeNear.w - za) / dz;
        float t1 = (f.camera.forwardFar.w - za) / dz;
        lo = max(0.0, min(t0, t1));
        hi = min(1.0, max(t0, t1));
        if (lo > hi) { return false; }
    }
    float3 p0 = strandProject(lerp(a, b, lo), f.camera, uint2(f.width, f.height));
    float3 p1 = strandProject(lerp(a, b, hi), f.camera, uint2(f.width, f.height));
    pa = p0.xy;
    pb = p1.xy;
    float scale0 = f.camera.rightTan.w > 0 ? max(p0.z, f.camera.eyeNear.w) * f.camera.rightTan.w : -f.camera.rightTan.w;
    float scale1 = f.camera.rightTan.w > 0 ? max(p1.z, f.camera.eyeNear.w) * f.camera.rightTan.w : -f.camera.rightTan.w;
    float r0 = lerp(s.a.w, s.b.w, lo) * float(f.height) * 0.5 / max(scale0, 1e-8);
    float r1 = lerp(s.a.w, s.b.w, hi) * float(f.height) * 0.5 / max(scale1, 1e-8);
    maxPixelRadius = max(r0, r1);
    float pad = maxPixelRadius + 1.0;
    float2 bmin = min(pa, pb) - pad;
    float2 bmax = max(pa, pb) + pad;
    if (bmax.x < 0.0 || bmax.y < 0.0 || bmin.x >= float(f.width) || bmin.y >= float(f.height)) {
        return false;
    }
    return true;
}

// Project a world position into light-space Deep Opacity Map coordinates (uv in [0,1], z in [-halfZ, +halfZ]).
float3 projectToDom(float3 pWS, StrandFrame f)
{
    float3 rel = pWS - f.lightOriginSlab.xyz;
    float x = dot(rel, f.lightRightHalfX.xyz) / max(f.lightRightHalfX.w, 1e-6);
    float y = dot(rel, f.lightUpHalfY.xyz) / max(f.lightUpHalfY.w, 1e-6);
    float z = dot(rel, f.lightFwdHalfZ.xyz);
    return float3(x * 0.5 + 0.5, y * 0.5 + 0.5, z);
}

// Analytic capsule footprint; original coordinates survive near/far clipping.
bool strandRaster(StrandSegment s, StrandFrame f, float2 pixel, out StrandVisibilityRecord hit, out float2 hRange)
{
    hit = (StrandVisibilityRecord)0; hRange = 0;
    float opacity = s.shape.y * smoothstep(s.shape.z, s.shape.z + 0.03125, f.density);
    if (opacity <= 0) { return false; }
    float3 a = strandPosition(s.a.xyz, s.normalU.w, f.phase, f.amplitude);
    float3 b = strandPosition(s.b.xyz, s.shape.x, f.phase, f.amplitude);
    float za = dot(a - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz);
    float zb = dot(b - f.camera.eyeNear.xyz, f.camera.forwardFar.xyz);
    float lo = 0, hi = 1, dz = zb - za;
    if (abs(dz) < 1e-12) {
        if (za < f.camera.eyeNear.w || za > f.camera.forwardFar.w) { return false; }
    } else {
        float t0 = (f.camera.eyeNear.w - za) / dz;
        float t1 = (f.camera.forwardFar.w - za) / dz;
        lo = max(0.0, min(t0, t1)); hi = min(1.0, max(t0, t1));
        if (lo > hi) { return false; }
    }
    float3 pa = strandProject(lerp(a, b, lo), f.camera, uint2(f.width, f.height));
    float3 pb = strandProject(lerp(a, b, hi), f.camera, uint2(f.width, f.height));
    float2 axis = pb.xy - pa.xy;
    float t = saturate(dot(pixel - pa.xy, axis) / max(dot(axis, axis), 1e-12));
    float perspectiveT = f.camera.rightTan.w > 0 ? (t / pb.z) / max((1 - t) / pa.z + t / pb.z, 1e-12) : t;
    hit.u = lerp(lo, hi, perspectiveT);
    hit.depth = lerp(za, zb, hit.u);
    float scale = f.camera.rightTan.w > 0 ? hit.depth * f.camera.rightTan.w : -f.camera.rightTan.w;
    float radius = lerp(s.a.w, s.b.w, hit.u) * float(f.height) * 0.5 / scale;
    float2 offset = pixel - lerp(pa.xy, pb.xy, t);
    hit.coverage = min(saturate(radius + 0.5 - length(offset)), min(2 * radius, 1.0)) * opacity;
    // Integrate the covered cross-section, rather than sampling h=+/-1 for
    // partially covered edge pixels. The same one-pixel box defines coverage.
    float center = -dot(offset, safeNormalize(float3(-axis.y, axis.x, 0), float3(1, 0, 0)).xy);
    hRange = clamp((center + float2(-0.5, 0.5)) / max(radius, 1e-8), -1.0, 1.0);
    return hit.coverage > 0;
}

bool strandBefore(StrandVisibilityRecord a, StrandVisibilityRecord b, StrandParameters p)
{
    if (a.depth != b.depth) { return a.depth < b.depth; }
    uint4 ia = p.segments.load(a.segment).identity, ib = p.segments.load(b.segment).identity;
    return ia.x != ib.x ? ia.x < ib.x : ia.y < ib.y;
}

void strandInsert(StrandVisibilityRecord hit, StrandParameters p, uint capacity,
    inout StrandVisibilityRecord layers[8], inout uint count, inout uint total)
{
    ++total;
    if (count < capacity) { layers[count++] = hit; }
    else if (strandBefore(hit, layers[count - 1], p)) { layers[count - 1] = hit; }
    for (uint j = count - 1; j > 0 && strandBefore(layers[j], layers[j - 1], p); --j) {
        StrandVisibilityRecord tmp = layers[j]; layers[j] = layers[j - 1]; layers[j - 1] = tmp;
    }
}

// ============================================================================
// Pass 1: Clear per-tile binning metadata & Deep Opacity Map buffers
// ============================================================================
[shader("compute")]
[numthreads(256, 1, 1)]
void strandClearMain(uint3 tid : SV_DispatchThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint idx = tid.x;
    uint tileTotal = f.tileGridX * f.tileGridY;
    uint metaWords = tileTotal * 3u + 1u;
    if (idx < metaWords) {
        p.tileMeta.store(idx, 0u);
    }
    if (f.hasDom != 0u) {
        uint domPixels = f.domResolution * f.domResolution;
        if (idx < domPixels) {
            p.domDepth.store(idx, 0xffffffffu);
            p.domOpacity.store(idx, uint4(0u));
        }
    }
}

// ============================================================================
// Pass 2: Bin count per 16x16 screen tile + DOM front-depth rasterization
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void strandBinCountMain(uint3 tid : SV_DispatchThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint segIdx = tid.x;
    if (segIdx >= f.segmentCount) { return; }

    StrandSegment s = p.segments.load(segIdx);
    float2 pa, pb;
    float maxRadius, opacity;
    if (strandProjectSegment(s, f, pa, pb, maxRadius, opacity)) {
        float pad = maxRadius + 0.75;
        float2 bmin = clamp(min(pa, pb) - pad, float2(0.0), float2(float(f.width - 1u), float(f.height - 1u)));
        float2 bmax = clamp(max(pa, pb) + pad, float2(0.0), float2(float(f.width - 1u), float(f.height - 1u)));
        uint2 tMin = uint2(bmin) / kStrandTileSize;
        uint2 tMax = min(uint2(bmax) / kStrandTileSize, uint2(f.tileGridX - 1u, f.tileGridY - 1u));
        float tileHalfDiag = float(kStrandTileSize) * 0.70710678 + pad;
        float rejectSq = tileHalfDiag * tileHalfDiag;
        for (uint ty = tMin.y; ty <= tMax.y; ++ty) {
            for (uint tx = tMin.x; tx <= tMax.x; ++tx) {
                float2 tileCenter = (float2(tx, ty) + 0.5) * float(kStrandTileSize);
                if (segmentDistanceSq2D(tileCenter, pa, pb) <= rejectSq) {
                    uint prev;
                    bufferAtomicAdd(p.tileMeta, ty * f.tileGridX + tx, 1u, prev);
                }
            }
        }
    }

    // Light-space Deep Opacity Map Pass 1: atomic min front hair depth
    if (f.hasDom != 0u) {
        float domOpacityVal = s.shape.y * smoothstep(s.shape.z, s.shape.z + 0.03125, f.density);
        if (domOpacityVal > 0.0) {
            float3 a = strandPosition(s.a.xyz, s.normalU.w, f.phase, f.amplitude);
            float3 b = strandPosition(s.b.xyz, s.shape.x, f.phase, f.amplitude);
            float3 da = projectToDom(a, f);
            float3 db = projectToDom(b, f);
            float2 ga = da.xy * float(f.domResolution);
            float2 gb = db.xy * float(f.domResolution);
            float segPixLen = length(gb - ga);
            uint steps = clamp(uint(ceil(segPixLen)) + 1u, 1u, 32u);
            for (uint k = 0u; k < steps; ++k) {
                float frac = steps > 1u ? float(k) / float(steps - 1u) : 0.5;
                float2 gp = lerp(ga, gb, frac);
                if (gp.x >= 0.0 && gp.y >= 0.0 && gp.x < float(f.domResolution) && gp.y < float(f.domResolution)) {
                    uint2 cell = uint2(gp);
                    float z = lerp(da.z, db.z, frac);
                    bufferAtomicMin(p.domDepth, cell.y * f.domResolution + cell.x, floatToOrderedUint(z));
                }
            }
        }
    }
}

// ============================================================================
// Pass 3: Exclusive prefix sum over screen tiles -> tileOffsets & tileCursors
// ============================================================================
groupshared uint gsScan[256];
groupshared uint gsRunningTotal;

[shader("compute")]
[numthreads(256, 1, 1)]
void strandBinPrefixMain(uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint lane = gtid.x;
    uint tileTotal = f.tileGridX * f.tileGridY;
    if (lane == 0u) { gsRunningTotal = 0u; }
    GroupMemoryBarrierWithGroupSync();

    uint chunks = (tileTotal + 255u) / 256u;
    for (uint chunk = 0u; chunk < chunks; ++chunk) {
        uint tileIdx = chunk * 256u + lane;
        uint val = tileIdx < tileTotal ? p.tileMeta.load(tileIdx) : 0u;
        gsScan[lane] = val;
        GroupMemoryBarrierWithGroupSync();

        for (uint offset = 1u; offset < 256u; offset <<= 1u) {
            uint addend = lane >= offset ? gsScan[lane - offset] : 0u;
            GroupMemoryBarrierWithGroupSync();
            gsScan[lane] += addend;
            GroupMemoryBarrierWithGroupSync();
        }

        uint excl = (lane > 0u ? gsScan[lane - 1u] : 0u) + gsRunningTotal;
        if (tileIdx < tileTotal) {
            p.tileMeta.store(tileTotal + tileIdx, excl);
            p.tileMeta.store(2u * tileTotal + tileIdx, excl);
        }
        GroupMemoryBarrierWithGroupSync();
        if (lane == 255u) {
            gsRunningTotal += gsScan[255u];
        }
        GroupMemoryBarrierWithGroupSync();
    }
    if (lane == 0u) {
        p.tileMeta.store(3u * tileTotal, gsRunningTotal);
    }
}

// ============================================================================
// Pass 4: Scatter segment indices into tiles + DOM 4-layer opacity accumulation
// ============================================================================
[shader("compute")]
[numthreads(64, 1, 1)]
void strandBinScatterMain(uint3 tid : SV_DispatchThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint segIdx = tid.x;
    if (segIdx >= f.segmentCount) { return; }

    StrandSegment s = p.segments.load(segIdx);
    uint tileTotal = f.tileGridX * f.tileGridY;
    float2 pa, pb;
    float maxRadius, opacity;
    if (strandProjectSegment(s, f, pa, pb, maxRadius, opacity)) {
        float pad = maxRadius + 0.75;
        float2 bmin = clamp(min(pa, pb) - pad, float2(0.0), float2(float(f.width - 1u), float(f.height - 1u)));
        float2 bmax = clamp(max(pa, pb) + pad, float2(0.0), float2(float(f.width - 1u), float(f.height - 1u)));
        uint2 tMin = uint2(bmin) / kStrandTileSize;
        uint2 tMax = min(uint2(bmax) / kStrandTileSize, uint2(f.tileGridX - 1u, f.tileGridY - 1u));
        float tileHalfDiag = float(kStrandTileSize) * 0.70710678 + pad;
        float rejectSq = tileHalfDiag * tileHalfDiag;
        for (uint ty = tMin.y; ty <= tMax.y; ++ty) {
            for (uint tx = tMin.x; tx <= tMax.x; ++tx) {
                float2 tileCenter = (float2(tx, ty) + 0.5) * float(kStrandTileSize);
                if (segmentDistanceSq2D(tileCenter, pa, pb) <= rejectSq) {
                    uint tileIdx = ty * f.tileGridX + tx;
                    uint slot;
                    bufferAtomicAdd(p.tileMeta, 2u * tileTotal + tileIdx, 1u, slot);
                    if (slot < f.maxTileEntries) {
                        p.tileSegments.store(slot, segIdx);
                    }
                }
            }
        }
    }

    // Light-space Deep Opacity Map Pass 2: accumulate 4-stratum hair optical density
    if (f.hasDom != 0u) {
        float domOpacityVal = s.shape.y * smoothstep(s.shape.z, s.shape.z + 0.03125, f.density);
        if (domOpacityVal > 0.0) {
            float3 a = strandPosition(s.a.xyz, s.normalU.w, f.phase, f.amplitude);
            float3 b = strandPosition(s.b.xyz, s.shape.x, f.phase, f.amplitude);
            float3 da = projectToDom(a, f);
            float3 db = projectToDom(b, f);
            float2 ga = da.xy * float(f.domResolution);
            float2 gb = db.xy * float(f.domResolution);
            float segPixLen = length(gb - ga);
            uint steps = clamp(uint(ceil(segPixLen)) + 1u, 1u, 32u);
            float texelWorldSize = (2.0 * max(f.lightRightHalfX.w, f.lightUpHalfY.w)) / max(float(f.domResolution), 1.0);
            float dzSlab = max(f.lightOriginSlab.w, 1e-4);
            for (uint k = 0u; k < steps; ++k) {
                float frac = steps > 1u ? float(k) / float(steps - 1u) : 0.5;
                float2 gp = lerp(ga, gb, frac);
                if (gp.x >= 0.0 && gp.y >= 0.0 && gp.x < float(f.domResolution) && gp.y < float(f.domResolution)) {
                    uint2 cell = uint2(gp);
                    uint cellIdx = cell.y * f.domResolution + cell.x;
                    uint frontBits = p.domDepth.load(cellIdx);
                    if (frontBits == 0xffffffffu) { continue; }
                    float zFront = orderedUintToFloat(frontBits);
                    float z = lerp(da.z, db.z, frac);
                    float dz = max(z - zFront, 0.0);
                    float radiusWS = lerp(s.a.w, s.b.w, frac);
                    // Effective texel coverage of this hair strand inside the DOM cell
                    float coverage = saturate((2.0 * radiusWS) / max(texelWorldSize, 1e-6)) * domOpacityVal;
                    uint fixedWeight = max(1u, uint(round(coverage * 1024.0)));
                    uint layer = 3u;
                    if (dz < dzSlab) { layer = 0u; }
                    else if (dz < 2.0 * dzSlab) { layer = 1u; }
                    else if (dz < 4.0 * dzSlab) { layer = 2u; }
                    bufferAtomicAddUInt4Lane(p.domOpacity, cellIdx, layer, fixedWeight);
                }
            }
        }
    }
}

// ============================================================================
// Pass 5: Per-tile canonical sort of segment indices (preserves exact joint union!)
// ============================================================================
groupshared uint gsTileSegs[kStrandTileSortCap];

[shader("compute")]
[numthreads(256, 1, 1)]
void strandTileSortMain(uint3 gid : SV_GroupID, uint3 gtid : SV_GroupThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    uint tileTotal = f.tileGridX * f.tileGridY;
    uint tileIdx = gid.x;
    if (tileIdx >= tileTotal) { return; }

    uint count = p.tileMeta.load(tileIdx);
    uint start = p.tileMeta.load(tileTotal + tileIdx);
    if (count <= 1u || start >= f.maxTileEntries) { return; }
    uint avail = min(count, f.maxTileEntries - start);
    uint sortN = min(avail, kStrandTileSortCap);

    // Next power of two >= sortN (capped at kStrandTileSortCap = 2048)
    uint pow2 = 1u;
    while (pow2 < sortN) { pow2 <<= 1u; }

    uint lane = gtid.x;
    for (uint i = lane; i < pow2; i += 256u) {
        gsTileSegs[i] = i < sortN ? p.tileSegments.load(start + i) : 0xffffffffu;
    }
    GroupMemoryBarrierWithGroupSync();

    // Parallel bitonic sort in groupshared memory
    for (uint k = 2u; k <= pow2; k <<= 1u) {
        for (uint j = k >> 1u; j > 0u; j >>= 1u) {
            for (uint i = lane; i < pow2; i += 256u) {
                uint ixj = i ^ j;
                if (ixj > i) {
                    uint a = gsTileSegs[i];
                    uint b = gsTileSegs[ixj];
                    bool ascending = (i & k) == 0u;
                    if ((ascending && a > b) || (!ascending && a < b)) {
                        gsTileSegs[i] = b;
                        gsTileSegs[ixj] = a;
                    }
                }
            }
            GroupMemoryBarrierWithGroupSync();
        }
    }

    for (uint i = lane; i < sortN; i += 256u) {
        p.tileSegments.store(start + i, gsTileSegs[i]);
    }
}

// ============================================================================
// Pass 6: Per-pixel tiled visibility + exact joint union + bounded K-buffer
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void strandVisibilityMain(uint3 tid : SV_DispatchThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    if (tid.x >= f.width || tid.y >= f.height) { return; }

    StrandVisibilityRecord layers[8];
    uint count = 0u, total = 0u;
    for (uint i = 0u; i < 8u; ++i) { layers[i] = (StrandVisibilityRecord)0; }

    float opaque = f.camera.forwardFar.w;
    if (p.hasOpaqueDepth != 0u) {
        float rawDepth = resolveUniform(p.opaqueDepth).Load(int3(tid.xy, 0)).x;
        if (p.opaqueDepthMode == 0u) {
            opaque = rawDepth;
        } else if (rawDepth > 0.0) {
            float nearZ = max(f.camera.eyeNear.w, 0.0001);
            float farZ = max(f.camera.forwardFar.w, nearZ + 0.0001);
            opaque = f.camera.rightTan.w <= 0.0
                ? (farZ - rawDepth * (farZ - nearZ))
                : (nearZ * farZ / max(nearZ + rawDepth * (farZ - nearZ), 1e-8));
        }
    }

    uint tileTotal = f.tileGridX * f.tileGridY;
    uint2 tileCoord = tid.xy / kStrandTileSize;
    uint tileIdx = tileCoord.y * f.tileGridX + tileCoord.x;
    uint tileCount = p.tileMeta.load(tileIdx);
    uint tileStart = p.tileMeta.load(tileTotal + tileIdx);
    uint iterCount = tileStart < f.maxTileEntries ? min(tileCount, f.maxTileEntries - tileStart) : 0u;

    StrandVisibilityRecord pending = (StrandVisibilityRecord)0;
    bool hasPending = false;
    uint2 lastIdentity = uint2(0xffffffffu);
    float lastDepth = 0.0;
    float2 pixelCenter = float2(tid.xy) + 0.5;

    for (uint k = 0u; k < iterCount; ++k) {
        uint segIdx = p.tileSegments.load(tileStart + k);
        StrandSegment s = p.segments.load(segIdx);
        StrandVisibilityRecord hit;
        float2 hRange;
        if (!strandRaster(s, f, pixelCenter, hit, hRange) || hit.depth >= opaque) { continue; }
        hit.segment = segIdx;
        // Tile segment list is canonically sorted by (strandId, segmentIndex). Form joint unions
        // BEFORE bounded insertion so candidate/overflow counts never depend on K.
        bool joined = hasPending && s.identity.x == lastIdentity.x && s.identity.y == lastIdentity.y + 1u &&
            abs(hit.depth - lastDepth) <= 2.0 * max(s.a.w, s.b.w);
        if (joined) {
            if (hit.coverage > pending.coverage) { pending = hit; }
        } else {
            if (hasPending) { strandInsert(pending, p, f.capacity, layers, count, total); }
            pending = hit;
            hasPending = true;
        }
        lastIdentity = s.identity.xy;
        lastDepth = hit.depth;
    }
    if (hasPending) { strandInsert(pending, p, f.capacity, layers, count, total); }

    uint offset = (tid.y * f.width + tid.x) * f.capacity;
    for (uint i = 0u; i < f.capacity; ++i) {
        p.records.store(offset + i, i < count ? layers[i] : (StrandVisibilityRecord)0);
    }
    resolveUniform(p.counts)[tid.xy] = uint4(count, total > count ? total - count : 0u, total, f.historyValid);
}

// ============================================================================
// Shadow evaluation: O(1) Deep Opacity Map (DOM) with 4-tap PCF + analytic fallback
// ============================================================================
float sampleDomOpticalDepthCell(StrandParameters p, StrandFrame f, int2 cell, float z)
{
    int res = int(f.domResolution);
    if (cell.x < 0 || cell.y < 0 || cell.x >= res || cell.y >= res) { return 0.0; }
    uint idx = uint(cell.y * res + cell.x);
    uint frontBits = p.domDepth.load(idx);
    if (frontBits == 0xffffffffu) { return 0.0; }
    float zFront = orderedUintToFloat(frontBits);
    float dz = z - zFront;
    float dzSlab = max(f.lightOriginSlab.w, 1e-4);
    // Tiny self-shadow bias prevents the frontmost hair from shadowing itself
    if (dz <= dzSlab * 0.08) { return 0.0; }

    float4 layers = float4(p.domOpacity.load(idx)) * (1.0 / 1024.0);
    // Piece-wise linear cumulative optical depth across the 4 DOM strata:
    // [0, dzSlab], [dzSlab, 2*dzSlab], [2*dzSlab, 4*dzSlab], [4*dzSlab, 8*dzSlab]
    if (dz < dzSlab) {
        return layers.x * saturate(dz / dzSlab);
    }
    if (dz < 2.0 * dzSlab) {
        return layers.x + layers.y * saturate((dz - dzSlab) / dzSlab);
    }
    if (dz < 4.0 * dzSlab) {
        return layers.x + layers.y + layers.z * saturate((dz - 2.0 * dzSlab) / (2.0 * dzSlab));
    }
    return layers.x + layers.y + layers.z + layers.w * saturate((dz - 4.0 * dzSlab) / (4.0 * dzSlab));
}

float sampleDomOpticalDepth(StrandParameters p, StrandFrame f, float3 positionWS)
{
    float3 domCoord = projectToDom(positionWS, f);
    if (domCoord.x <= 0.0 || domCoord.y <= 0.0 || domCoord.x >= 1.0 || domCoord.y >= 1.0) { return 0.0; }
    float2 gf = domCoord.xy * float(f.domResolution) - 0.5;
    int2 c0 = int2(floor(gf));
    float2 w = frac(gf);
    float t00 = sampleDomOpticalDepthCell(p, f, c0 + int2(0, 0), domCoord.z);
    float t10 = sampleDomOpticalDepthCell(p, f, c0 + int2(1, 0), domCoord.z);
    float t01 = sampleDomOpticalDepthCell(p, f, c0 + int2(0, 1), domCoord.z);
    float t11 = sampleDomOpticalDepthCell(p, f, c0 + int2(1, 1), domCoord.z);
    return lerp(lerp(t00, t10, w.x), lerp(t01, t11, w.x), w.y);
}

float strandAnalyticShadow(StrandParameters p, StrandFrame f, float3 origin, float3 direction, uint self)
{
    float transmission = 1.0;
    uint last = 0xffffffffu;
    for (uint i = 0u; i < f.segmentCount; ++i) {
        StrandSegment s = p.segments.load(i);
        if (s.identity.x == self || s.identity.x == last) { continue; }
        float3 a = strandPosition(s.a.xyz, s.normalU.w, f.phase, f.amplitude);
        float3 b = strandPosition(s.b.xyz, s.shape.x, f.phase, f.amplitude);
        float3 axis = b - a, w = origin - a;
        float ab = dot(direction, axis), bb = dot(axis, axis), aw = dot(direction, w), bw = dot(axis, w);
        float u = saturate((bw - ab * aw) / max(bb - ab * ab, 1e-12));
        float t = dot(a + u * axis - origin, direction);
        if (t <= 1e-5) { continue; }
        if (length(origin + t * direction - (a + u * axis)) < lerp(s.a.w, s.b.w, u)) {
            transmission *= 1.0 - s.shape.y * smoothstep(s.shape.z, s.shape.z + 0.03125, f.density);
            last = s.identity.x;
        }
    }
    return transmission;
}

bool sampleStrandSceneLight(StrandSceneLight light, float3 positionWS, out float3 lightDir, out float3 illuminance)
{
    lightDir = float3(0.0, 1.0, 0.0);
    illuminance = float3(0.0);
    float lightType = light.directionType.w;
    if (lightType < 0.5) {
        // Directional / celestial light
        lightDir = safeNormalize(-light.directionType.xyz, float3(0.0, 1.0, 0.0));
        illuminance = max(light.colorShadow.rgb, float3(0.0));
        return any(illuminance > float3(0.0));
    }
    if (lightType < 2.5) {
        // Point (1) or Spot (2) punctual light (candela -> lux via 1 / r^2)
        float3 delta = light.positionRange.xyz - positionWS;
        float distSq = dot(delta, delta);
        float dist = sqrt(max(distSq, 1e-12));
        lightDir = delta / dist;
        float att = 1.0 / max(distSq, 1e-4);
        if (light.positionRange.w > 0.0) {
            float ratio = dist / light.positionRange.w;
            att *= saturate(1.0 - ratio * ratio * ratio * ratio);
        }
        if (lightType > 1.5) {
            float cosTheta = dot(-lightDir, light.directionType.xyz);
            float cone = saturate((cosTheta - light.spotOrHalfWidth.y) / max(light.spotOrHalfWidth.x - light.spotOrHalfWidth.y, 1e-6));
            att *= cone * cone;
        }
        illuminance = max(light.colorShadow.rgb, float3(0.0)) * att;
        return any(illuminance > float3(1e-7));
    }
    // Rect softbox area light (3): closest representative point on oriented quad + projected solid-angle flux
    float3 rectCenter = light.positionRange.xyz;
    float3 rectNormal = safeNormalize(light.directionType.xyz, float3(0.0, -1.0, 0.0));
    float3 halfW = light.spotOrHalfWidth.xyz;
    float3 halfH = light.halfHeight.xyz;
    float lenW = length(halfW);
    float lenH = length(halfH);
    float area = 4.0 * lenW * lenH;
    if (area <= 1e-7) { return false; }
    float3 uAxis = lenW > 1e-6 ? halfW / lenW : float3(1.0, 0.0, 0.0);
    float3 vAxis = lenH > 1e-6 ? halfH / lenH : float3(0.0, 1.0, 0.0);
    float3 toPos = positionWS - rectCenter;
    float3 repPoint = rectCenter +
        uAxis * clamp(dot(toPos, uAxis), -lenW, lenW) +
        vAxis * clamp(dot(toPos, vAxis), -lenH, lenH);
    float3 delta = repPoint - positionWS;
    float distSq = dot(delta, delta);
    float dist = sqrt(max(distSq, 1e-12));
    lightDir = delta / dist;
    float emitCos = saturate(dot(-lightDir, rectNormal));
    if (emitCos <= 1e-5) { return false; }
    float solidAngle = (area * emitCos) / max(distSq + area / kStrandPi, 1e-4);
    if (light.positionRange.w > 0.0) {
        float ratio = length(toPos) / light.positionRange.w;
        solidAngle *= saturate(1.0 - ratio * ratio * ratio * ratio);
    }
    illuminance = max(light.colorShadow.rgb, float3(0.0)) * solidAngle;
    return any(illuminance > float3(1e-7));
}

// ============================================================================
// Pass 7: Chiang 2016 BCSDF + DOM Deep Shadow + Unreal Dual-Scattering Lighting
// ============================================================================
[shader("compute")]
[numthreads(8, 8, 1)]
void strandLightingMain(uint3 tid : SV_DispatchThreadID)
{
    StrandParameters p = getParameters<StrandParameters>();
    StrandFrame f = p.frame.load(0);
    if (tid.x >= f.width || tid.y >= f.height) { return; }

    uint4 counts = resolveUniform(p.counts)[tid.xy];
    float3 result = 0;
    float transmission = 1.0;
    float4 motion = 0;
    uint4 identity = uint4(0xffffffffu, 0xffffffffu, 0u, 0u);

    float3 keyDir = safeNormalize(p.light.xyz, float3(0, 0, 1));
    float3 rimDir = safeNormalize(p.rimLight.xyz, float3(-0.6, 0.5, -0.8));
    float multiScatterStrength = saturate(p.groomShading.x);
    float rootAO = saturate(p.groomShading.y);
    float strandVarAmp = saturate(p.groomShading.z);
    float shadowDensity = max(p.groomShading.w, 0.01);

    // Shadow path: Auto uses exact analytic ray-cylinder for small fixtures (<= 64 segs),
    // and O(1) Deep Opacity Map for real-time Grooms (> 64 segs).
    bool useDom = (p.hasDomInputs != 0u) && (f.hasDom != 0u) &&
        (p.shadowMode == 1u || (p.shadowMode == 0u && f.segmentCount > 64u));

    for (uint layer = 0u; layer < counts.x; ++layer) {
        StrandVisibilityRecord r = p.records.load((tid.y * f.width + tid.x) * f.capacity + layer);
        StrandSegment s = p.segments.load(r.segment);
        float u = lerp(s.normalU.w, s.shape.x, r.u);
        float3 a = strandPosition(s.a.xyz, s.normalU.w, f.phase, f.amplitude);
        float3 b = strandPosition(s.b.xyz, s.shape.x, f.phase, f.amplitude);

        FiberMaterialContext context = (FiberMaterialContext)0;
        context.positionWS = lerp(a, b, r.u);
        context.tangentWS = safeNormalize(b - a, float3(0, 1, 0));
        context.normalWS = safeNormalize(
            s.normalU.xyz - context.tangentWS * dot(s.normalU.xyz, context.tangentWS),
            safeNormalize(cross(context.tangentWS, float3(1, 0, 0)), float3(0, 0, 1)));
        context.bitangentWS = cross(context.normalWS, context.tangentWS);
        context.radius = lerp(s.a.w, s.b.w, r.u);
        context.strandParameter = u;
        StrandVisibilityRecord unused;
        float2 hRange;
        strandRaster(s, f, float2(tid.xy) + 0.5, unused, hRange);
        context.flags = kFiberHasRadius | kFiberHasStrandParameter | kFiberHasMaterialCoordinates | kFiberHasCrossSectionOffset;

        float3 wo = safeNormalize(f.camera.eyeNear.xyz - context.positionWS, context.normalWS);

        // Fetch fiber parameters and apply optional per-strand melanin/roughness micro-variation
        // Scale proportionally so near-zero melanin (Silver-White) and ultra-glossy (Wet) hair preserve their optical identity.
        RTXCRHairMaterialParameters fiberParams = sceneFiberParameters(p.materials.load(s.identity.z));
        if (strandVarAmp > 0.0) {
            float strandRand = s.shape.z; // deterministic per-strand hash in [0, 0.97)
            float delta = (strandRand - 0.5) * 2.0 * strandVarAmp;
            float melaninSpan = 0.004 + 0.24 * fiberParams.melanin.x * (1.0 - 0.55 * fiberParams.melanin.x);
            float roughSpan = 0.012 + 0.18 * fiberParams.roughnessIOR.x;
            fiberParams.melanin.x = saturate(fiberParams.melanin.x + delta * melaninSpan);
            fiberParams.roughnessIOR.x = clamp(fiberParams.roughnessIOR.x + delta * roughSpan, 0.04, 0.95);
        }

        // Compute shadow transmittance & Unreal Dual-Scattering chromatic multiple scattering
        float directShadow = 1.0;
        float opticalDepthHair = 0.0;
        if (p.shadows != 0u) {
            if (useDom) {
                opticalDepthHair = sampleDomOpticalDepth(p, f, context.positionWS);
                directShadow = exp(-opticalDepthHair * shadowDensity);
            } else {
                directShadow = strandAnalyticShadow(p, f, context.positionWS, keyDir, s.identity.x);
                opticalDepthHair = -log(max(directShadow, 1e-4)) / max(shadowDensity, 1e-4);
            }
        }

        // Chromatic hair scatter albedo from Chiang absorption sigma_a (strictly in [0.03, 0.92])
        Metallic.RTXCR.HairMaterialData hairData = makeRTXCRHairMaterial(fiberParams);
        float3 sigmaA = Metallic.RTXCR.computeAbsorptionCoefficient(hairData);
        float3 scatterAlbedo = clamp(exp(-sigmaA * 1.15), float3(0.03), float3(0.92));
        // Energy-conserving Dual-Scattering transmittance:
        // At opticalDepthHair == 0 -> 1.0; for opticalDepthHair > 0 -> strictly <= 1.0 (never adds energy!)
        float3 dualScatterTrans = pow(scatterAlbedo, sqrt(max(opticalDepthHair * shadowDensity, 0.0)));
        float3 keyTransmittance = lerp(float3(directShadow), min(dualScatterTrans, float3(1.0)), multiScatterStrength);
        // Root-to-tip ambient occlusion (roots nested near scalp receive deeper natural occlusion)
        float rootOcclusion = lerp(1.0 - rootAO, 1.0, smoothstep(0.0, 0.35, u));

        float3 radiance = 0;
        float3 domLightDir = safeNormalize(-f.lightFwdHalfZ.xyz, keyDir);
        float sceneLightScale = p.envScatterParams.y;
        // Deterministic four-point midpoint quadrature over the visible strand cross-section width.
        for (uint sample = 0u; sample < 4u; ++sample) {
            float h = lerp(hRange.x, hRange.y, (float(sample) + 0.5) * 0.25);
            context.crossSectionOffset = h;
            context.materialCoordinates = float2(u, h * 0.5 + 0.5);
            let material = evaluateSceneFiberMaterial(fiberParams, context, 1e-16);
            let prepared = material.closure.prepare(wo, TransportMode.Radiance);
            float3 sampleDirect = material.emission;
            if (p.light.w > 0.0) {
                sampleDirect += evaluateFiberDirect(prepared, keyDir, float3(p.light.w)) * keyTransmittance;
            }
            if (p.ambientTop.w > 0.0) {
                sampleDirect += evaluateFiberDirect(prepared, normalize(float3(-1, 1, 1)), p.ambientTop.rgb * p.ambientTop.w) * rootOcclusion;
            }
            if (p.rimLight.w > 0.0) {
                sampleDirect += evaluateFiberDirect(prepared, rimDir, float3(p.rimLight.w)) * lerp(float3(1.0), dualScatterTrans, 0.45);
            }
            if (p.useSceneLights != 0u && p.sceneLightCount > 0u && sceneLightScale > 0.0) {
                for (uint li = 0u; li < p.sceneLightCount; ++li) {
                    StrandSceneLight sl = p.sceneLights.load(li);
                    float3 slDir;
                    float3 slIllum;
                    if (sampleStrandSceneLight(sl, context.positionWS, slDir, slIllum)) {
                        float align = saturate(dot(slDir, domLightDir));
                        float domWeight = max(sl.colorShadow.w, align * align * align);
                        float3 slTrans = lerp(lerp(float3(1.0), dualScatterTrans, 0.35), keyTransmittance, domWeight);
                        sampleDirect += evaluateFiberDirect(prepared, slDir, slIllum * sceneLightScale) * slTrans;
                    }
                }
            }
            radiance += 0.25 * sampleDirect;
        }

        // Soft studio hemisphere multi-scatter bounce inside hair volume (legacy fallback when HDRI IBL is disabled)
        if (p.hasEnvIBL != 0u) {
            radiance += evaluateStrandEnvironmentIBL(
                p, context.tangentWS, context.normalWS, wo, hairData, sigmaA, scatterAlbedo,
                opticalDepthHair, shadowDensity, multiScatterStrength, rootOcclusion);
        } else if (any(p.ambientBottom.rgb > float3(0.0))) {
            float hemi = saturate(context.normalWS.y * 0.5 + 0.5);
            float3 envBounce = lerp(p.ambientBottom.rgb, p.ambientTop.rgb, hemi) * scatterAlbedo * scatterAlbedo * rootOcclusion * 0.25;
            radiance += envBounce * lerp(float3(0.35), dualScatterTrans, 0.65);
        }

        result += transmission * r.coverage * radiance;
        transmission *= 1.0 - r.coverage;

        if (layer == 0u) {
            float3 previous = lerp(
                strandPosition(s.previousA.xyz, s.normalU.w, f.previousPhase, f.previousAmplitude),
                strandPosition(s.previousB.xyz, s.shape.x, f.previousPhase, f.previousAmplitude), r.u);
            if (f.historyValid == 0u) { previous = context.positionWS; }
            float3 oldPixel = strandProject(previous, f.previousCamera, uint2(f.width, f.height));
            float3 pixel = strandProject(context.positionWS, f.camera, uint2(f.width, f.height));
            motion = float4(oldPixel.xy - pixel.xy, u, r.depth);
            identity = uint4(s.identity.xy, asuint(u), asuint(r.coverage));
        }
    }

    float3 background = p.background.rgb;
    if (p.hasOpaqueColor != 0u) {
        background = resolveUniform(p.opaqueColor).Load(int3(tid.xy, 0)).rgb;
    } else if (p.envBackground != 0u && p.hasEnvRadiance != 0u) {
        background = sampleStrandEnvRadiance(p, strandCameraRayDirection(f.camera, tid.xy, uint2(f.width, f.height)));
    }
    result += transmission * background;
    if (counts.y != 0u && p.overflowPolicy == 0u) { result = float3(1, 0, 1); }
    resolveUniform(p.color)[tid.xy] = float4(max(result, 0), 1.0 - transmission);
    resolveUniform(p.motion)[tid.xy] = motion;
    resolveUniform(p.identity)[tid.xy] = identity;
}
