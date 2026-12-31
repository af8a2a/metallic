// GenerateHairDataset.cu
// Unbiased 64-Bounce CUDA Volumetric Hair Multiple-Scattering Monte Carlo Simulator
// for Metallic Neural Hair Multiple Scattering (Locked Schema v4.2 / Chiang 2016 BCSDF,
// Full-Gamut Natural Melanin + White-Furnace + Achromatic Silver + Arbitrary Dyed RGB).
//
// Dual-Mode Build Support (Single Source of Truth, zero kernel duplication):
//   1. VS2026 + CUDA 13.3 NVRTC + Driver API (recommended on VS2026 / MSVC 14.52):
//      cl /nologo /TP /O2 /EHsc /std:c++17 /wd4819 /I"%CUDA_PATH%\include" ^
//         Tools\HairNeural\GenerateHairDataset.cu /Fe:GenerateHairDataset.exe ^
//         /link /LIBPATH:"%CUDA_PATH%\lib\x64" cuda.lib nvrtc.lib
//   2. Standard nvcc (on supported host compiler toolchains):
//      nvcc -O3 -std=c++17 -arch=sm_120 -o GenerateHairDataset.exe Tools/HairNeural/GenerateHairDataset.cu

#if !defined(HAIR_NVRTC_KERNEL_ONLY)
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#if defined(__CUDACC__)
#include <cuda_runtime.h>
#else
#include <cuda.h>
#include <nvrtc.h>
#endif
#endif

// ---------------------------------------------------------------------------
// Shared Constants & Binary Dataset Layout ("NHMS" v1 — spec §3.5)
// ---------------------------------------------------------------------------

typedef unsigned int       nh_u32;
typedef unsigned long long nh_u64;

static constexpr nh_u32 kFeatureDim         = 16u;
static constexpr nh_u32 kTargetDim          = 8u;

static constexpr int kVolX       = 64;
static constexpr int kVolY       = 64;
static constexpr int kVolZ       = 64;
static constexpr int kGridX      = 8; // kVolX / 8
static constexpr int kGridY      = 8; // kVolY / 8
static constexpr int kGridZ      = 8; // kVolZ / 8
static constexpr int kCellTexels = 8;

static constexpr float kPi      = 3.14159265358979323846f;
static constexpr float kTwoPi   = 6.28318530717958647692f;
static constexpr float kInv2Pi  = 0.15915494309189533577f;
static constexpr float kInvPi   = 0.31830988618379067154f;

#if !defined(HAIR_NVRTC_KERNEL_ONLY)
static constexpr nh_u32 kHairDatasetMagic     = 0x534D484Eu; // "NHMS"
static constexpr nh_u32 kHairDatasetVersion   = 1u;
static constexpr nh_u32 kFeatureSchemaVersion = 4u;          // Schema v4.2: signedBack f3, damped f5, non-vanishing skull f6, hair-only f7, bounce-1 r_env_ss
#endif

// Chiang 2016 locked defaults (§1.2)
static constexpr float kHairEta      = 1.55f;
static constexpr float kHairAlphaRad = 0.03490658503988659f; // 2.0 degrees
static constexpr float kTauHead      = 12.0f;

struct HairDatasetHeader {
    nh_u32 magic;
    nh_u32 version;
    nh_u32 numSamples;
    nh_u32 featureDim;
    nh_u32 targetDim;
    nh_u32 pathsPerQuery;
    nh_u32 sceneCount;
    nh_u32 reserved; // Low 8 bits: feature schema version (4 = Schema v4.2); bit 8: gamutMode (1 = full)
};
static_assert(sizeof(HairDatasetHeader) == 32, "HairDatasetHeader must be 32 bytes");

struct HairSampleRecord {
    float  features[kFeatureDim]; // 16D locked schema v4.2
    float  targets[kTargetDim];   // 0..2: phiMsRGB, 3..5: psiEnvRGB, 6: rUp, 7: rEnvSs (bounce-1 all lobes)
    float  phiSs[3];              // Diagnostic analytical single-scattering RGB
    nh_u32 sceneId;
    nh_u32 presetId;              // 0..4: natural presets, 5: cont melanin, 6: white-furnace, 7: achromatic, 8: metallic dyed, 9: independent RGB
};
static_assert(sizeof(HairSampleRecord) == 116, "HairSampleRecord must be 116 bytes");

struct HairSceneDesc {
    nh_u32 sceneId;
    nh_u32 archetype;      // 0 = Scalp Shell, 1 = Flowing Curtain, 2 = Clump/Calibration Slab, 3 = Compact Dense Ponytail
    nh_u32 subType;        // Archetype 0: 0 = gravity bust, 1 = swept-back ponytail scalp; Archetype 2: 0 = clump, 1 = slab
    nh_u32 hasHead;        // 1 = opaque mannequin head ellipsoid inside volume
    nh_u32 seed;
    nh_u32 forcedPreset;   // 0..9 override, 10 = forcedCustomSigmaA, 0xFFFFFFFF = standard mixed sampling
    nh_u32 uniformLight;   // 1 = strictly uniform sphere light sampling (for spherical-integral self-test)
    nh_u32 gamutMode;      // 0 = melanin-only (legacy), 1 = full-gamut (natural + achromatic + dyed + independent RGB)
    float  sizeX;
    float  sizeY;
    float  sizeZ;
    float  dVol;           // (1/sqrt(3)) * length(size)
    float  sigmaPeak;      // Peak extinction sigma_t [m^-1]
    float  headCenterX;
    float  headCenterY;
    float  headCenterZ;
    float  headRadiusX;
    float  headRadiusY;
    float  headRadiusZ;
    float  headAlbedo;     // Diffuse reflectance rho_head in [0.06, 0.22]
    float  shellThickness; // Normalized shell / curtain thickness fraction
    float  clumpStrength;  // Clumping modulation strength
    float  waveAmp;        // Tangent wave perturbation amplitude (radians)
    float  waveFreq;       // Spatial wave frequency
    float  uniformDensity; // > 0 overrides procedural density with uniform constant
    float  slabTanX;       // Base tangent direction for calibration slabs / bundles
    float  slabTanY;
    float  slabTanZ;
    float  forcedSigmaAX;  // Used only when forcedPreset == 10u
    float  forcedSigmaAY;
    float  forcedSigmaAZ;
};

// ---------------------------------------------------------------------------
// CUDA Device & Kernel Code (Compiled via NVRTC or nvcc)
// ---------------------------------------------------------------------------

#if defined(__CUDACC__) || defined(HAIR_NVRTC_KERNEL_ONLY)

__device__ __forceinline__ float saturatef(float x)
{
    return fminf(fmaxf(x, 0.0f), 1.0f);
}

__device__ __forceinline__ float clampf(float x, float lo, float hi)
{
    return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float lerpf(float a, float b, float t)
{
    return a + (b - a) * t;
}

__device__ __forceinline__ float smoothstepf(float e0, float e1, float x)
{
    float t = saturatef((x - e0) / fmaxf(e1 - e0, 1e-6f));
    return t * t * (3.0f - 2.0f * t);
}

__device__ __forceinline__ float3 f3(float x, float y, float z)
{
    return make_float3(x, y, z);
}

__device__ __forceinline__ float3 add3(float3 a, float3 b)
{
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 sub3(float3 a, float3 b)
{
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 mul3(float3 a, float3 b)
{
    return make_float3(a.x * b.x, a.y * b.y, a.z * b.z);
}

__device__ __forceinline__ float3 scale3(float3 a, float s)
{
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float dot3(float3 a, float3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 cross3(float3 a, float3 b)
{
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x);
}

__device__ __forceinline__ float3 normalize3(float3 v)
{
    float l2 = dot3(v, v);
    if (l2 <= 1e-20f) {
        return make_float3(0.0f, -1.0f, 0.0f);
    }
    return scale3(v, rsqrtf(l2));
}

__device__ __forceinline__ float lum3(float3 c)
{
    return 0.2126f * c.x + 0.7152f * c.y + 0.0722f * c.z;
}

__device__ __forceinline__ float max3f(float3 c)
{
    return fmaxf(c.x, fmaxf(c.y, c.z));
}

// Fast PCG32 PRNG
struct PcgRng {
    nh_u64 state;
    nh_u64 inc;

    __device__ __forceinline__ void init(nh_u64 seed, nh_u64 seq)
    {
        state = 0ULL;
        inc = (seq << 1ULL) | 1ULL;
        nextU32();
        state += seed;
        nextU32();
    }

    __device__ __forceinline__ nh_u32 nextU32()
    {
        nh_u64 oldstate = state;
        state = oldstate * 6364136223846793005ULL + inc;
        nh_u32 xorshifted = static_cast<nh_u32>(((oldstate >> 18u) ^ oldstate) >> 27u);
        nh_u32 rot = static_cast<nh_u32>(oldstate >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
    }

    __device__ __forceinline__ float nextFloat()
    {
        return static_cast<float>(nextU32() >> 8) * (1.0f / 16777216.0f);
    }
};

// Branchless orthonormal basis (Duff et al. 2017)
__device__ __forceinline__ void buildOnb(float3 n, float3& b1, float3& b2)
{
    float sign = copysignf(1.0f, n.z);
    float a = -1.0f / (sign + n.z);
    float b = n.x * n.y * a;
    b1 = make_float3(1.0f + sign * n.x * n.x * a, sign * b, -sign * n.x);
    b2 = make_float3(b, sign + n.y * n.y * a, -n.y);
}

// ---------------------------------------------------------------------------
// 3D Procedural Value / Perlin / Worley Noise for Hair Lock Clumping
// ---------------------------------------------------------------------------

__device__ __forceinline__ nh_u32 hashU32(nh_u32 x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ nh_u32 hash3(int x, int y, int z, nh_u32 seed)
{
    nh_u32 h = seed;
    h ^= hashU32(static_cast<nh_u32>(x) * 374761393u);
    h ^= hashU32(static_cast<nh_u32>(y) * 668265263u + 0x9e3779b9u);
    h ^= hashU32(static_cast<nh_u32>(z) * 2147483647u + 0x85ebca6bu);
    return hashU32(h);
}

__device__ __forceinline__ float fade5(float t)
{
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

__device__ __forceinline__ float3 grad3(nh_u32 h)
{
    switch (h % 12u) {
        case 0:  return f3( 1.0f,  1.0f,  0.0f);
        case 1:  return f3(-1.0f,  1.0f,  0.0f);
        case 2:  return f3( 1.0f, -1.0f,  0.0f);
        case 3:  return f3(-1.0f, -1.0f,  0.0f);
        case 4:  return f3( 1.0f,  0.0f,  1.0f);
        case 5:  return f3(-1.0f,  0.0f,  1.0f);
        case 6:  return f3( 1.0f,  0.0f, -1.0f);
        case 7:  return f3(-1.0f,  0.0f, -1.0f);
        case 8:  return f3( 0.0f,  1.0f,  1.0f);
        case 9:  return f3( 0.0f, -1.0f,  1.0f);
        case 10: return f3( 0.0f,  1.0f, -1.0f);
        default: return f3( 0.0f, -1.0f, -1.0f);
    }
}

__device__ float perlin3D(float3 p, nh_u32 seed)
{
    int ix = static_cast<int>(floorf(p.x));
    int iy = static_cast<int>(floorf(p.y));
    int iz = static_cast<int>(floorf(p.z));
    float fx = p.x - static_cast<float>(ix);
    float fy = p.y - static_cast<float>(iy);
    float fz = p.z - static_cast<float>(iz);
    float ux = fade5(fx), uy = fade5(fy), uz = fade5(fz);

    float n000 = dot3(grad3(hash3(ix,     iy,     iz,     seed)), f3(fx,        fy,        fz));
    float n100 = dot3(grad3(hash3(ix + 1, iy,     iz,     seed)), f3(fx - 1.0f, fy,        fz));
    float n010 = dot3(grad3(hash3(ix,     iy + 1, iz,     seed)), f3(fx,        fy - 1.0f, fz));
    float n110 = dot3(grad3(hash3(ix + 1, iy + 1, iz,     seed)), f3(fx - 1.0f, fy - 1.0f, fz));
    float n001 = dot3(grad3(hash3(ix,     iy,     iz + 1, seed)), f3(fx,        fy,        fz - 1.0f));
    float n101 = dot3(grad3(hash3(ix + 1, iy,     iz + 1, seed)), f3(fx - 1.0f, fy,        fz - 1.0f));
    float n011 = dot3(grad3(hash3(ix,     iy + 1, iz + 1, seed)), f3(fx,        fy - 1.0f, fz - 1.0f));
    float n111 = dot3(grad3(hash3(ix + 1, iy + 1, iz + 1, seed)), f3(fx - 1.0f, fy - 1.0f, fz - 1.0f));

    float nx00 = lerpf(n000, n100, ux);
    float nx10 = lerpf(n010, n110, ux);
    float nx01 = lerpf(n001, n101, ux);
    float nx11 = lerpf(n011, n111, ux);
    return lerpf(lerpf(nx00, nx10, uy), lerpf(nx01, nx11, uy), uz);
}

__device__ float worley3D(float3 p, nh_u32 seed)
{
    int ix = static_cast<int>(floorf(p.x));
    int iy = static_cast<int>(floorf(p.y));
    int iz = static_cast<int>(floorf(p.z));
    float fx = p.x - static_cast<float>(ix);
    float fy = p.y - static_cast<float>(iy);
    float fz = p.z - static_cast<float>(iz);

    float minD2 = 10.0f;
    for (int dz = -1; dz <= 1; ++dz) {
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                nh_u32 h = hash3(ix + dx, iy + dy, iz + dz, seed);
                float ox = static_cast<float>(h & 1023u) * (1.0f / 1024.0f);
                float oy = static_cast<float>((h >> 10) & 1023u) * (1.0f / 1024.0f);
                float oz = static_cast<float>((h >> 20) & 1023u) * (1.0f / 1024.0f);
                float rx = static_cast<float>(dx) + ox - fx;
                float ry = static_cast<float>(dy) + oy - fy;
                float rz = static_cast<float>(dz) + oz - fz;
                minD2 = fminf(minD2, rx * rx + ry * ry + rz * rz);
            }
        }
    }
    return saturatef(1.0f - sqrtf(minD2));
}

// ---------------------------------------------------------------------------
// Exact Chiang et al. (2016) Hair BCSDF (§1.1 - §1.8)
// ---------------------------------------------------------------------------

// Abramowitz & Stegun §9.8.1-9.8.2: e^{-|x|} I_0(x), relative error < 1.6e-7
__device__ __forceinline__ float besselI0ExpScaled(float x)
{
    float ax = fabsf(x);
    if (ax <= 3.75f) {
        float y = ax / 3.75f;
        float t = y * y;
        float poly = 1.0f + t * (3.5156229f + t * (3.0899424f + t * (1.2067492f
                   + t * (0.2659732f + t * (0.0360768f + t * 0.0045813f)))));
        return expf(-ax) * poly;
    }
    float t = 3.75f / ax;
    float poly = 0.39894228f + t * (0.01328592f + t * (0.00225319f + t * (-0.00157565f
               + t * (0.00916281f + t * (-0.02057706f + t * (0.02635537f
               + t * (-0.01647633f + t * 0.00392377f)))))));
    return poly * rsqrtf(ax);
}

// Overflow-free longitudinal distribution M_p (§1.5)
__device__ __forceinline__ float evalMp(
    float sinThetaI, float cosThetaI,
    float sinThetaOp, float cosThetaOp,
    float v)
{
    float invV = 1.0f / fmaxf(v, 1e-6f);
    float a = (cosThetaI * cosThetaOp) * invV;
    float b = (sinThetaI * sinThetaOp) * invV;
    float twoInvV = 2.0f * invV;
    float denom = (twoInvV < 1e-3f) ? (2.0f - twoInvV) : (v * (1.0f - expf(-twoInvV)));
    float expArg = fminf(a - b - invV, 0.0f);
    return (expf(expArg) * besselI0ExpScaled(a)) / fmaxf(denom, 1e-20f);
}

__device__ __forceinline__ float wrapPhiPi(float dphi)
{
    return dphi - kTwoPi * roundf(dphi * kInv2Pi);
}

// Exact TrimmedLogistic azimuthal distribution (§1.6)
__device__ __forceinline__ float evalTrimmedLogistic(float dphi, float s)
{
    float ax = fabsf(dphi);
    float invS = 1.0f / fmaxf(s, 1e-5f);
    float u = expf(-ax * invS);
    float logistic = u * invS / ((1.0f + u) * (1.0f + u));
    float z = tanhf(0.5f * kPi * invS);
    return logistic / fmaxf(z, 1e-8f);
}

// Exact dielectric Fresnel F(cosThetaI, 1.0, eta) (§1.6)
__device__ __forceinline__ float evalFresnelDielectric(float cosI, float eta)
{
    float c = clampf(cosI, 0.0f, 1.0f);
    float sin2T = (1.0f - c * c) / (eta * eta);
    if (sin2T >= 1.0f) {
        return 1.0f;
    }
    float ct = sqrtf(fmaxf(0.0f, 1.0f - sin2T));
    float rPar  = (eta * c - ct) / fmaxf(eta * c + ct, 1e-8f);
    float rPerp = (c - eta * ct) / fmaxf(c + eta * ct, 1e-8f);
    return 0.5f * (rPar * rPar + rPerp * rPerp);
}

struct HairRoughnessParams {
    float v[4];
    float s;
};

__device__ __forceinline__ HairRoughnessParams computeHairRoughness(float betaM, float betaN)
{
    float bm = clampf(betaM, 0.05f, 1.0f);
    float bn = clampf(betaN, 0.05f, 1.0f);
    float bm2 = bm * bm;
    float bm4 = bm2 * bm2;
    float bm20 = bm4 * bm4 * bm4 * bm4 * bm4;
    float tmp = 0.726f * bm + 0.812f * bm2 + 3.7f * bm20;
    float v0 = tmp * tmp;

    float bn2 = bn * bn;
    float bn4 = bn2 * bn2;
    float bn22 = bn4 * bn4 * bn4 * bn4 * bn4 * bn2;
    HairRoughnessParams p;
    p.v[0] = v0;
    p.v[1] = 0.25f * v0;
    p.v[2] = 4.0f * v0;
    p.v[3] = 4.0f * v0;
    p.s = 0.6266570686577501f * (0.265f * bn + 1.194f * bn2 + 5.372f * bn22);
    return p;
}

__device__ __forceinline__ void computeShiftedAngles(
    float sinThetaO, float cosThetaO,
    float sinOp[4], float cosOp[4])
{
    float sin1a, cos1a;
    sincosf(kHairAlphaRad, &sin1a, &cos1a);
    float sin2a = 2.0f * cos1a * sin1a;
    float cos2a = cos1a * cos1a - sin1a * sin1a;
    float sin4a = 2.0f * cos2a * sin2a;
    float cos4a = cos2a * cos2a - sin2a * sin2a;

    // p=0: R (theta_o - 2*alpha)
    sinOp[0] = clampf(sinThetaO * cos2a - cosThetaO * sin2a, -1.0f, 1.0f);
    cosOp[0] = fabsf(cosThetaO * cos2a + sinThetaO * sin2a);
    // p=1: TT (theta_o + alpha)
    sinOp[1] = clampf(sinThetaO * cos1a + cosThetaO * sin1a, -1.0f, 1.0f);
    cosOp[1] = fabsf(cosThetaO * cos1a - sinThetaO * sin1a);
    // p=2: TRT (theta_o + 4*alpha)
    sinOp[2] = clampf(sinThetaO * cos4a + cosThetaO * sin4a, -1.0f, 1.0f);
    cosOp[2] = fabsf(cosThetaO * cos4a - sinThetaO * sin4a);
    // p=3: TRRT+ (unshifted)
    sinOp[3] = sinThetaO;
    cosOp[3] = cosThetaO;
}

__device__ __forceinline__ void computeModeAttenuations(
    float h, float sinThetaO, float cosThetaO, float3 sigmaA,
    float3 A[4], float& outGammaO, float& outGammaT)
{
    float sinThetaT = sinThetaO / kHairEta;
    float cosThetaT = sqrtf(fmaxf(1e-8f, 1.0f - sinThetaT * sinThetaT));
    float etaP = sqrtf(fmaxf(kHairEta * kHairEta - sinThetaO * sinThetaO, 1e-6f))
               / fmaxf(cosThetaO, 1e-4f);

    float hc = clampf(h, -1.0f, 1.0f);
    float gammaO = asinf(hc);
    float cosGammaO = sqrtf(fmaxf(0.0f, 1.0f - hc * hc));
    float sinGammaT = clampf(hc / etaP, -1.0f, 1.0f);
    float gammaT = asinf(sinGammaT);
    float cosGammaT = sqrtf(fmaxf(0.0f, 1.0f - sinGammaT * sinGammaT));

    float F = evalFresnelDielectric(cosThetaO * cosGammaO, kHairEta);
    float pathScale = -2.0f * (cosGammaT / cosThetaT);
    float3 T = f3(
        expf(pathScale * fmaxf(sigmaA.x, 0.0f)),
        expf(pathScale * fmaxf(sigmaA.y, 0.0f)),
        expf(pathScale * fmaxf(sigmaA.z, 0.0f)));

    float omF = 1.0f - F;
    float omF2 = omF * omF;
    A[0] = f3(F, F, F);
    A[1] = scale3(T, omF2);
    A[2] = scale3(mul3(A[1], T), F);
    float3 FT = scale3(T, F);
    A[3] = f3(
        (A[2].x * FT.x) / fmaxf(1.0f - FT.x, 1e-6f),
        (A[2].y * FT.y) / fmaxf(1.0f - FT.y, 1e-6f),
        (A[2].z * FT.z) / fmaxf(1.0f - FT.z, 1e-6f));

    outGammaO = gammaO;
    outGammaT = gammaT;
}

// Fiber-integrated 6-point symmetric Gauss-Legendre curve scattering kernel S(wo, wi) (§1.7)
__device__ float3 evalChiangCurveKernel(
    float3 T, float3 wo, float3 wi,
    float3 sigmaA, const HairRoughnessParams& rp)
{
    float sinThetaO = clampf(dot3(wo, T), -1.0f, 1.0f);
    float cosThetaO = sqrtf(fmaxf(0.0f, 1.0f - sinThetaO * sinThetaO));
    float sinThetaI = clampf(dot3(wi, T), -1.0f, 1.0f);
    float cosThetaI = sqrtf(fmaxf(0.0f, 1.0f - sinThetaI * sinThetaI));

    float3 woPerp = sub3(wo, scale3(T, sinThetaO));
    float3 wiPerp = sub3(wi, scale3(T, sinThetaI));
    float perpLen2 = dot3(woPerp, woPerp) * dot3(wiPerp, wiPerp);
    float cosPhi = (perpLen2 > 1e-12f)
        ? clampf(dot3(woPerp, wiPerp) * rsqrtf(perpLen2), -1.0f, 1.0f)
        : 1.0f;
    float phi = acosf(cosPhi);

    float sinOp[4], cosOp[4];
    computeShiftedAngles(sinThetaO, cosThetaO, sinOp, cosOp);

    float Mp[4];
    for (int p = 0; p < 4; ++p) {
        Mp[p] = evalMp(sinThetaI, cosThetaI, sinOp[p], cosOp[p], rp.v[p]);
    }

    const float hNodes[3] = { 0.2386191861f, 0.6612093865f, 0.9324695142f };
    const float wNodes[3] = { 0.2339569673f, 0.1803807865f, 0.0856622462f };

    float3 sumAN[4];
    for (int p = 0; p < 4; ++p) {
        sumAN[p] = f3(0.0f, 0.0f, 0.0f);
    }

    for (int j = 0; j < 3; ++j) {
        float3 A[4];
        float gammaO, gammaT;
        computeModeAttenuations(hNodes[j], sinThetaO, cosThetaO, sigmaA, A, gammaO, gammaT);
        float w = wNodes[j];

        for (int p = 0; p < 3; ++p) {
            float PhiPos = 2.0f * static_cast<float>(p) * gammaT - 2.0f * gammaO + static_cast<float>(p) * kPi;
            float dPos = wrapPhiPi(phi - PhiPos);
            float dNeg = wrapPhiPi(phi + PhiPos); // Phi(-h) == -Phi(+h) mod 2*pi
            float nSum = evalTrimmedLogistic(dPos, rp.s) + evalTrimmedLogistic(dNeg, rp.s);
            sumAN[p] = add3(sumAN[p], scale3(A[p], w * nSum));
        }
        // p = 3: N_3(+h) + N_3(-h) = 2 / (2*pi) = 1 / pi
        sumAN[3] = add3(sumAN[3], scale3(A[3], w * kInvPi));
    }

    float3 S = f3(0.0f, 0.0f, 0.0f);
    for (int p = 0; p < 4; ++p) {
        S = add3(S, scale3(sumAN[p], Mp[p]));
    }
    return S;
}

// Exact analytical importance sampling of Chiang 2016 (§1.8)
// Returns sampled incident direction wi and multiplies throughput W by A_p / P(p).
__device__ float3 sampleChiangDir(
    float3 T, float3 wo,
    float3 sigmaA, const HairRoughnessParams& rp,
    PcgRng& rng, float3& throughputW)
{
    float sinThetaO = clampf(dot3(wo, T), -1.0f, 1.0f);
    float cosThetaO = sqrtf(fmaxf(0.0f, 1.0f - sinThetaO * sinThetaO));

    float h = 2.0f * rng.nextFloat() - 1.0f;
    float3 A[4];
    float gammaO, gammaT;
    computeModeAttenuations(h, sinThetaO, cosThetaO, sigmaA, A, gammaO, gammaT);

    float c[4];
    float cSum = 0.0f;
    for (int p = 0; p < 4; ++p) {
        c[p] = max3f(A[p]) + 1e-6f;
        cSum += c[p];
    }

    float uLobe = rng.nextFloat() * cSum;
    int lobe = 3;
    float acc = 0.0f;
    for (int p = 0; p < 3; ++p) {
        acc += c[p];
        if (uLobe <= acc) {
            lobe = p;
            break;
        }
    }
    float pLobe = c[lobe] / cSum;
    throughputW = mul3(throughputW, scale3(A[lobe], 1.0f / fmaxf(pLobe, 1e-8f)));

    // Exact longitudinal sample from M_p
    float sinOp[4], cosOp[4];
    computeShiftedAngles(sinThetaO, cosThetaO, sinOp, cosOp);
    float vp = rp.v[lobe];
    float u1 = fmaxf(rng.nextFloat(), 1e-5f);
    float u2 = rng.nextFloat();
    float cosT = clampf(1.0f + vp * logf(u1 + (1.0f - u1) * expf(-2.0f / fmaxf(vp, 1e-6f))), -1.0f, 1.0f);
    float sinT = sqrtf(fmaxf(0.0f, 1.0f - cosT * cosT));
    float sinThetaI = clampf(-cosT * sinOp[lobe] + sinT * cosf(kTwoPi * u2) * cosOp[lobe], -1.0f, 1.0f);
    float cosThetaI = sqrtf(fmaxf(0.0f, 1.0f - sinThetaI * sinThetaI));

    // Exact azimuthal sample from N_p
    float u3 = clampf(rng.nextFloat(), 1e-6f, 1.0f - 1e-6f);
    float phi;
    if (lobe < 3) {
        float k = tanhf(0.5f * kPi / fmaxf(rp.s, 1e-5f));
        float arg = k * (2.0f * u3 - 1.0f);
        float dphi = clampf(rp.s * logf(fmaxf(1.0f + arg, 1e-7f) / fmaxf(1.0f - arg, 1e-7f)), -kPi, kPi);
        float Phi = 2.0f * static_cast<float>(lobe) * gammaT - 2.0f * gammaO + static_cast<float>(lobe) * kPi;
        phi = Phi + dphi;
    } else {
        phi = kTwoPi * u3;
    }

    // Reconstruct world-space direction wi around fiber tangent T
    float3 woPerp = sub3(wo, scale3(T, sinThetaO));
    float perpLen2 = dot3(woPerp, woPerp);
    float3 uPerp, vPerp;
    if (perpLen2 > 1e-10f) {
        uPerp = scale3(woPerp, rsqrtf(perpLen2));
        vPerp = cross3(T, uPerp);
    } else {
        buildOnb(T, uPerp, vPerp);
    }

    float sinPhi, cosPhi;
    sincosf(phi, &sinPhi, &cosPhi);
    float3 dir = add3(
        scale3(T, sinThetaI),
        scale3(add3(scale3(uPerp, cosPhi), scale3(vPerp, sinPhi)), cosThetaI));
    return normalize3(dir);
}

// ---------------------------------------------------------------------------
// Hair Volume Geometry, Tangent Field, Head Ellipsoid & Volume Sampling
// ---------------------------------------------------------------------------

// Solid mannequin bust: head ellipsoid + neck cylinder + upper-shoulders elliptic cylinder (§9.4)
// Prevents unphysical backlit under-chin sun wrap-around onto shadowed front hairlines.
__device__ __forceinline__ bool isInsideHead(const HairSceneDesc& sc, float3 pos)
{
    if (!sc.hasHead) {
        return false;
    }
    float dx = pos.x - sc.headCenterX;
    float dy = pos.y - sc.headCenterY;
    float dz = pos.z - sc.headCenterZ;

    // 1. Cranium / head ellipsoid
    float nx = dx / sc.headRadiusX;
    float ny = dy / sc.headRadiusY;
    float nz = dz / sc.headRadiusZ;
    if (nx * nx + ny * ny + nz * nz <= 1.0f) {
        return true;
    }

    // 2. Neck cylinder extending from inside lower head down to y = 0
    float yNeckTop = sc.headCenterY - 0.50f * sc.headRadiusY;
    if (pos.y >= 0.0f && pos.y <= yNeckTop) {
        float rNeck = 0.58f * sc.headRadiusX;
        if (dx * dx + dz * dz <= rNeck * rNeck) {
            return true;
        }
    }

    // 3. Upper-shoulders / torso elliptic cylinder below collarbone down to y = 0
    float yShTop = sc.headCenterY - 1.35f * sc.headRadiusY;
    if (pos.y >= 0.0f && pos.y <= yShTop) {
        float rShX = 1.35f * sc.headRadiusX;
        float rShZ = 0.95f * sc.headRadiusZ;
        float sx = dx / rShX;
        float sz = dz / rShZ;
        if (sx * sx + sz * sz <= 1.0f) {
            return true;
        }
    }

    return false;
}

// Closed-form ray intersection against opaque mannequin bust (head + neck + shoulders, §9.4).
__device__ bool intersectHeadEllipsoid(
    const HairSceneDesc& sc, float3 pos, float3 dir, float tMax,
    float& outT, float3& outNormal)
{
    if (!sc.hasHead) {
        return false;
    }
    if (isInsideHead(sc, pos)) {
        return false;
    }

    bool   hitAny = false;
    float  tBest  = tMax;
    float3 nBest  = f3(0.0f, 1.0f, 0.0f);

    // 1. Head ellipsoid
    {
        float3 invR = f3(1.0f / sc.headRadiusX, 1.0f / sc.headRadiusY, 1.0f / sc.headRadiusZ);
        float3 o = mul3(sub3(pos, f3(sc.headCenterX, sc.headCenterY, sc.headCenterZ)), invR);
        float3 d = mul3(dir, invR);
        float A = dot3(d, d);
        float B = dot3(o, d);
        float C = dot3(o, o) - 1.0f;
        float disc = B * B - A * C;
        if (disc >= 0.0f) {
            float t = (-B - sqrtf(disc)) / fmaxf(A, 1e-12f);
            if (t > 1e-5f && t < tBest) {
                tBest = t;
                float3 hit = add3(pos, scale3(dir, t));
                float3 rel = sub3(hit, f3(sc.headCenterX, sc.headCenterY, sc.headCenterZ));
                nBest = normalize3(mul3(mul3(rel, invR), invR));
                hitAny = true;
            }
        }
    }

    // 2. Neck vertical cylinder (y in [0, yNeckTop], radius rNeck)
    {
        float yNeckTop = sc.headCenterY - 0.50f * sc.headRadiusY;
        if (yNeckTop > 1e-4f) {
            float rNeck = 0.58f * sc.headRadiusX;
            float ox = pos.x - sc.headCenterX;
            float oz = pos.z - sc.headCenterZ;
            float A = dir.x * dir.x + dir.z * dir.z;
            if (A > 1e-12f) {
                float B = ox * dir.x + oz * dir.z;
                float C = ox * ox + oz * oz - rNeck * rNeck;
                float disc = B * B - A * C;
                if (disc >= 0.0f) {
                    float t = (-B - sqrtf(disc)) / A;
                    if (t > 1e-5f && t < tBest) {
                        float yHit = pos.y + dir.y * t;
                        if (yHit >= 0.0f && yHit <= yNeckTop) {
                            tBest = t;
                            float hx = (ox + dir.x * t) / rNeck;
                            float hz = (oz + dir.z * t) / rNeck;
                            nBest = normalize3(f3(hx, 0.0f, hz));
                            hitAny = true;
                        }
                    }
                }
            }
        }
    }

    // 3. Upper-shoulders / torso elliptic cylinder (y in [0, yShTop], radii rShX, rShZ + top cap)
    {
        float yShTop = sc.headCenterY - 1.35f * sc.headRadiusY;
        if (yShTop > 1e-4f) {
            float invRx = 1.0f / (1.35f * sc.headRadiusX);
            float invRz = 1.0f / (0.95f * sc.headRadiusZ);
            float ox = (pos.x - sc.headCenterX) * invRx;
            float oz = (pos.z - sc.headCenterZ) * invRz;
            float dx = dir.x * invRx;
            float dz = dir.z * invRz;

            float A = dx * dx + dz * dz;
            if (A > 1e-12f) {
                float B = ox * dx + oz * dz;
                float C = ox * ox + oz * oz - 1.0f;
                float disc = B * B - A * C;
                if (disc >= 0.0f) {
                    float t = (-B - sqrtf(disc)) / A;
                    if (t > 1e-5f && t < tBest) {
                        float yHit = pos.y + dir.y * t;
                        if (yHit >= 0.0f && yHit <= yShTop) {
                            tBest = t;
                            float hx = (ox + dx * t) * invRx;
                            float hz = (oz + dz * t) * invRz;
                            nBest = normalize3(f3(hx, 0.0f, hz));
                            hitAny = true;
                        }
                    }
                }
            }
            if (dir.y < -1e-6f && pos.y > yShTop) {
                float tCap = (yShTop - pos.y) / dir.y;
                if (tCap > 1e-5f && tCap < tBest) {
                    float sx = ox + dx * tCap;
                    float sz = oz + dz * tCap;
                    if (sx * sx + sz * sz <= 1.0f) {
                        tBest = tCap;
                        nBest = f3(0.0f, 1.0f, 0.0f);
                        hitAny = true;
                    }
                }
            }
        }
    }

    if (hitAny) {
        outT = tBest;
        outNormal = nBest;
        return true;
    }
    return false;
}

// Analytic smooth unit root->tip tangent field T(x) (§3.1 & §9.4)
__device__ float3 evalHairTangent(const HairSceneDesc& sc, float3 pos)
{
    float3 uvw = f3(pos.x / sc.sizeX, pos.y / sc.sizeY, pos.z / sc.sizeZ);
    float3 baseT;

    if (sc.archetype == 0u) {
        // Scalp Hair Shell:
        //   subType 0: Gravity-draped downward bust (Ty in [-1.0, 0.0])
        //   subType 1: Swept-back ponytail scalp (Ty in [-1.0, +0.95])
        float3 rel = sub3(pos, f3(sc.headCenterX, sc.headCenterY, sc.headCenterZ));
        float3 nOut = normalize3(f3(
            rel.x / fmaxf(sc.headRadiusX, 1e-4f),
            rel.y / fmaxf(sc.headRadiusY, 1e-4f),
            rel.z / fmaxf(sc.headRadiusZ, 1e-4f)));
        float3 down = f3(0.0f, -1.0f, 0.0f);
        float3 radialH = f3(rel.x, 0.0f, rel.z);
        float rH = sqrtf(dot3(radialH, radialH));
        float3 outwardH = (rH > 1e-4f) ? scale3(radialH, 1.0f / rH) : f3(1.0f, 0.0f, 0.0f);

        if (sc.subType == 1u) {
            float3 tiePos = f3(
                sc.headCenterX,
                sc.headCenterY + 0.55f * sc.headRadiusY,
                sc.headCenterZ - 1.25f * sc.headRadiusZ);
            float3 toTie = sub3(tiePos, pos);
            float3 tieTang = sub3(toTie, scale3(nOut, dot3(toTie, nOut)));
            float ttLen = sqrtf(dot3(tieTang, tieTang));
            float3 sweptFlow = (ttLen > 1e-3f) ? scale3(tieTang, 1.0f / ttLen) : f3(0.0f, 0.2f, -0.98f);
            float skirtBlend = smoothstepf(-0.15f, -0.65f, nOut.y);
            baseT = normalize3(add3(scale3(sweptFlow, 1.0f - skirtBlend), scale3(down, skirtBlend)));
        } else {
            float3 gravTang = sub3(down, scale3(nOut, dot3(down, nOut)));
            float gtLen = sqrtf(dot3(gravTang, gravTang));
            float3 shellFlow = (gtLen > 1e-3f) ? scale3(gravTang, 1.0f / gtLen) : outwardH;

            float crownBlend = smoothstepf(0.15f, -0.25f, nOut.y);
            baseT = normalize3(add3(scale3(shellFlow, 1.0f - crownBlend), scale3(down, crownBlend)));
        }
    } else if (sc.archetype == 1u) {
        // Flowing Hair Curtain: downward flow with subtle lateral sway
        float sway = 0.22f * sinf(uvw.y * kTwoPi * sc.waveFreq + uvw.x * 4.0f);
        float zSway = 0.14f * cosf(uvw.y * kTwoPi * sc.waveFreq * 0.7f + uvw.z * 5.0f);
        baseT = normalize3(f3(sway, -1.0f, zSway));
    } else if (sc.archetype == 3u) {
        // Compact Dense Ponytail Cylinder (§9.4): downward curved axis root(+y)->tip(-y)
        float dCx = -sc.slabTanX * kPi * cosf(uvw.y * kPi);
        float dCz =  sc.slabTanZ * 1.5f * sqrtf(fmaxf(1.0f - uvw.y, 1e-4f));
        baseT = normalize3(f3(dCx, -1.0f, dCz));
    } else {
        // Clump bundle / calibration slab
        baseT = normalize3(f3(sc.slabTanX, sc.slabTanY, sc.slabTanZ));
    }

    if (sc.waveAmp > 1e-4f && sc.uniformDensity <= 0.0f) {
        float3 b1, b2;
        buildOnb(baseT, b1, b2);
        float p1 = perlin3D(scale3(uvw, 5.0f * sc.waveFreq), sc.seed + 701u);
        float p2 = perlin3D(scale3(uvw, 5.0f * sc.waveFreq), sc.seed + 919u);
        float3 perturbed = add3(baseT, add3(scale3(b1, p1 * sc.waveAmp), scale3(b2, p2 * sc.waveAmp)));
        return normalize3(perturbed);
    }
    return baseT;
}

// Exact FP32 trilinear density lookup from L2-cached 64^3 volume
__device__ __forceinline__ float sampleSigmaT(
    const float* __restrict__ vol, const HairSceneDesc& sc, float3 pos)
{
    if (pos.x < 0.0f || pos.x > sc.sizeX ||
        pos.y < 0.0f || pos.y > sc.sizeY ||
        pos.z < 0.0f || pos.z > sc.sizeZ) {
        return 0.0f;
    }
    if (sc.uniformDensity > 0.0f) {
        return sc.uniformDensity * sc.sigmaPeak;
    }

    float gx = (pos.x / sc.sizeX) * static_cast<float>(kVolX) - 0.5f;
    float gy = (pos.y / sc.sizeY) * static_cast<float>(kVolY) - 0.5f;
    float gz = (pos.z / sc.sizeZ) * static_cast<float>(kVolZ) - 0.5f;

    int x0 = static_cast<int>(floorf(gx));
    int y0 = static_cast<int>(floorf(gy));
    int z0 = static_cast<int>(floorf(gz));
    float fx = gx - static_cast<float>(x0);
    float fy = gy - static_cast<float>(y0);
    float fz = gz - static_cast<float>(z0);

    int ix0 = max(0, min(kVolX - 1, x0));
    int ix1 = max(0, min(kVolX - 1, x0 + 1));
    int iy0 = max(0, min(kVolY - 1, y0));
    int iy1 = max(0, min(kVolY - 1, y0 + 1));
    int iz0 = max(0, min(kVolZ - 1, z0));
    int iz1 = max(0, min(kVolZ - 1, z0 + 1));

    int row00 = (iz0 * kVolY + iy0) * kVolX;
    int row10 = (iz0 * kVolY + iy1) * kVolX;
    int row01 = (iz1 * kVolY + iy0) * kVolX;
    int row11 = (iz1 * kVolY + iy1) * kVolX;

    float c00 = lerpf(vol[row00 + ix0], vol[row00 + ix1], fx);
    float c10 = lerpf(vol[row10 + ix0], vol[row10 + ix1], fx);
    float c01 = lerpf(vol[row01 + ix0], vol[row01 + ix1], fx);
    float c11 = lerpf(vol[row11 + ix0], vol[row11 + ix1], fx);
    float c0 = lerpf(c00, c10, fy);
    float c1 = lerpf(c01, c11, fy);
    return fmaxf(lerpf(c0, c1, fz), 0.0f) * sc.sigmaPeak;
}

__device__ __forceinline__ float computeAabbExitDist(
    const HairSceneDesc& sc, float3 pos, float3 dir)
{
    float tExit = 1e30f;
    if (dir.x > 1e-8f)       tExit = fminf(tExit, (sc.sizeX - pos.x) / dir.x);
    else if (dir.x < -1e-8f) tExit = fminf(tExit, (0.0f     - pos.x) / dir.x);
    if (dir.y > 1e-8f)       tExit = fminf(tExit, (sc.sizeY - pos.y) / dir.y);
    else if (dir.y < -1e-8f) tExit = fminf(tExit, (0.0f     - pos.y) / dir.y);
    if (dir.z > 1e-8f)       tExit = fminf(tExit, (sc.sizeZ - pos.z) / dir.z);
    else if (dir.z < -1e-8f) tExit = fminf(tExit, (0.0f     - pos.z) / dir.z);
    return fmaxf(0.0f, tExit);
}

// ---------------------------------------------------------------------------
// Volume Generation & 8x8x8 Majorant Macro-Grid Kernels
// ---------------------------------------------------------------------------

extern "C" __global__ void generateHairVolumeKernel(float* volumeOut, HairSceneDesc sc)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= kVolX || y >= kVolY || z >= kVolZ) {
        return;
    }

    int idx = (z * kVolY + y) * kVolX + x;
    if (sc.uniformDensity > 0.0f) {
        volumeOut[idx] = sc.uniformDensity;
        return;
    }

    float3 uvw = f3(
        (static_cast<float>(x) + 0.5f) / static_cast<float>(kVolX),
        (static_cast<float>(y) + 0.5f) / static_cast<float>(kVolY),
        (static_cast<float>(z) + 0.5f) / static_cast<float>(kVolZ));
    float3 pos = f3(uvw.x * sc.sizeX, uvw.y * sc.sizeY, uvw.z * sc.sizeZ);

    // Anisotropic strand-lock clumping noise (stretched along flow axis)
    float3 lockCoord = f3(uvw.x * 7.0f, uvw.y * 2.5f, uvw.z * 7.0f);
    float clumpCell = worley3D(lockCoord, sc.seed + 101u);
    float fineStrands = 0.5f + 0.5f * perlin3D(f3(uvw.x * 14.0f, uvw.y * 4.0f, uvw.z * 14.0f), sc.seed + 211u);
    float lockMod = lerpf(1.0f, saturatef(0.25f + 0.85f * lerpf(clumpCell, fineStrands, 0.35f)), sc.clumpStrength);

    // Soft box margin so trilinear filtering stays clean at AABB faces
    float boxFade = smoothstepf(0.01f, 0.05f, uvw.x) * smoothstepf(0.01f, 0.05f, 1.0f - uvw.x) *
                    smoothstepf(0.01f, 0.05f, uvw.y) * smoothstepf(0.01f, 0.05f, 1.0f - uvw.y) *
                    smoothstepf(0.01f, 0.05f, uvw.z) * smoothstepf(0.01f, 0.05f, 1.0f - uvw.z);

    float density = 0.0f;

    if (sc.archetype == 0u) {
        // Archetype 0: Scalp Hair Shell around mannequin head + hanging side/back skirt
        float3 rel = sub3(pos, f3(sc.headCenterX, sc.headCenterY, sc.headCenterZ));
        float3 nr = f3(rel.x / sc.headRadiusX, rel.y / sc.headRadiusY, rel.z / sc.headRadiusZ);
        float ellipR = sqrtf(dot3(nr, nr));
        float shellNorm = sc.shellThickness * (sc.dVol / fmaxf(sc.headRadiusX, 1e-4f));

        // Upper/side scalp shell: ellipR in [1.0, 1.0 + shellNorm] (outer fade strictly >= 1.0!)
        float innerMask = smoothstepf(0.98f, 1.03f, ellipR);
        float outerR = 1.0f + shellNorm * (0.75f + 0.35f * clumpCell);
        float outerMask = 1.0f - smoothstepf(lerpf(1.0f, outerR, 0.55f), outerR, ellipR);
        float scalpShell = innerMask * outerMask;

        // Hanging hair skirt below equator (wraps sides & back, open at face +Z)
        float horizR = sqrtf(nr.x * nr.x + nr.z * nr.z);
        float skirtInner = smoothstepf(0.88f, 1.02f, horizR);
        float skirtOuterR = outerR * 1.08f;
        float skirtOuter = 1.0f - smoothstepf(lerpf(1.0f, skirtOuterR, 0.55f), skirtOuterR, horizR);
        float skirtVert = smoothstepf(0.06f, 0.18f, uvw.y) * (1.0f - smoothstepf(0.50f, 0.65f, uvw.y));
        float skirtShell = skirtInner * skirtOuter * skirtVert;

        // Open face cutout on front-lower (+Z) hemisphere
        float3 nDir = (ellipR > 1e-4f) ? scale3(nr, 1.0f / ellipR) : f3(0.0f, 1.0f, 0.0f);
        float faceRegion = smoothstepf(0.28f, 0.62f, nDir.z) * (1.0f - smoothstepf(0.22f, 0.55f, nDir.y));
        float hairMask = fmaxf(scalpShell, skirtShell) * (1.0f - 0.96f * faceRegion);

        // Strictly zero inside head, neck, or upper-shoulders solid bust
        if (isInsideHead(sc, pos)) {
            hairMask = 0.0f;
        }
        density = hairMask * lockMod * boxFade;
    } else if (sc.archetype == 1u) {
        // Archetype 1: Flowing Curved Hair Curtain (no head behind it)
        float bend = 0.14f * sinf((uvw.x - 0.5f) * kPi) + 0.05f * sinf(uvw.y * kTwoPi);
        float zCenter = 0.5f + bend;
        float halfThick = 0.5f * sc.shellThickness;
        float dz = fabsf(uvw.z - zCenter);
        float slabZ = 1.0f - smoothstepf(halfThick * 0.55f, halfThick, dz);
        float spanX = smoothstepf(0.08f, 0.20f, uvw.x) * smoothstepf(0.08f, 0.20f, 1.0f - uvw.x);
        float spanY = smoothstepf(0.04f, 0.16f, uvw.y) * smoothstepf(0.04f, 0.12f, 1.0f - uvw.y);
        // Wispy tapering tips near bottom
        float tipWisp = lerpf(saturatef(clumpCell * 1.35f - 0.25f), 1.0f, smoothstepf(0.06f, 0.30f, uvw.y));
        density = slabZ * spanX * spanY * lockMod * tipWisp * boxFade;
    } else if (sc.archetype == 3u) {
        // Archetype 3: Compact Dense Ponytail Cylinder (§9.4, hasHead=0, radius 0.06-0.14*dVol, tau 4..25)
        float cx = 0.5f + sc.slabTanX * sinf(uvw.y * kPi);
        float cz = 0.5f + sc.slabTanZ * powf(fmaxf(1.0f - uvw.y, 0.0f), 1.5f);
        float dx = (uvw.x - cx) * sc.sizeX;
        float dz = (uvw.z - cz) * sc.sizeZ;
        float rWorld = sqrtf(dx * dx + dz * dz);
        float rProfile = sc.shellThickness * sc.dVol * lerpf(0.72f, 1.15f, sinf(clampf(uvw.y, 0.05f, 0.95f) * kPi));
        float coreMask = 1.0f - smoothstepf(rProfile * 0.45f, rProfile, rWorld);
        float wispMask = (1.0f - smoothstepf(rProfile * 0.85f, rProfile * 1.45f, rWorld))
                       * saturatef(clumpCell * 1.45f - 0.55f) * 0.45f;
        float spanY = smoothstepf(0.04f, 0.14f, uvw.y) * smoothstepf(0.04f, 0.12f, 1.0f - uvw.y);
        float tipWisp = lerpf(saturatef(clumpCell * 1.40f - 0.30f), 1.0f, smoothstepf(0.06f, 0.24f, uvw.y));
        density = fmaxf(coreMask * lockMod, wispMask) * spanY * tipWisp * boxFade;
    } else {
        // Archetype 2: Clump Bundle (subType 0) or Smooth Calibration Slab (subType 1)
        if (sc.subType == 0u) {
            // 1..3 cylindrical locks along slabTan axis
            float3 tanDir = normalize3(f3(sc.slabTanX, sc.slabTanY, sc.slabTanZ));
            float3 b1, b2;
            buildOnb(tanDir, b1, b2);
            float3 rel = sub3(uvw, f3(0.5f, 0.5f, 0.5f));
            float u1 = dot3(rel, b1);
            float u2 = dot3(rel, b2);
            float along = dot3(rel, tanDir);

            float rad = 0.5f * sc.shellThickness;
            float r0 = sqrtf(u1 * u1 + u2 * u2);
            float mask = 1.0f - smoothstepf(rad * 0.55f, rad, r0);

            // Optional two flanking sub-locks
            float r1 = sqrtf((u1 - rad * 0.65f) * (u1 - rad * 0.65f) + (u2 + rad * 0.35f) * (u2 + rad * 0.35f));
            float r2 = sqrtf((u1 + rad * 0.55f) * (u1 + rad * 0.55f) + (u2 - rad * 0.45f) * (u2 - rad * 0.45f));
            mask = fmaxf(mask, 0.85f * (1.0f - smoothstepf(rad * 0.35f, rad * 0.72f, r1)));
            mask = fmaxf(mask, 0.80f * (1.0f - smoothstepf(rad * 0.30f, rad * 0.65f, r2)));
            float endFade = 1.0f - smoothstepf(0.36f, 0.47f, fabsf(along));
            density = mask * endFade * lockMod * boxFade;
        } else {
            // Smooth calibration slab (constant interior with clean edges)
            float halfT = 0.5f * sc.shellThickness;
            float slabZ = 1.0f - smoothstepf(halfT * 0.80f, halfT, fabsf(uvw.z - 0.5f));
            density = slabZ * boxFade;
        }
    }

    if (density < 1e-4f) {
        density = 0.0f;
    }
    volumeOut[idx] = density;
}

extern "C" __global__ void normalizeHairVolumeKernel(float* volume, float invMax)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = kVolX * kVolY * kVolZ;
    if (idx < total) {
        volume[idx] = saturatef(volume[idx] * invMax);
    }
}

extern "C" __global__ void buildHairMajorantKernel(const float* __restrict__ volume, float* majorantOut)
{
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    int cz = blockIdx.z * blockDim.z + threadIdx.z;
    if (cx >= kGridX || cy >= kGridY || cz >= kGridZ) {
        return;
    }

    float maxVal = 0.0f;
    int x0 = cx * kCellTexels - 1;
    int y0 = cy * kCellTexels - 1;
    int z0 = cz * kCellTexels - 1;
    for (int dz = 0; dz < kCellTexels + 2; ++dz) {
        int tz = max(0, min(kVolZ - 1, z0 + dz));
        for (int dy = 0; dy < kCellTexels + 2; ++dy) {
            int ty = max(0, min(kVolY - 1, y0 + dy));
            for (int dx = 0; dx < kCellTexels + 2; ++dx) {
                int tx = max(0, min(kVolX - 1, x0 + dx));
                float v = volume[(tz * kVolY + ty) * kVolX + tx];
                maxVal = fmaxf(maxVal, v);
            }
        }
    }
    majorantOut[(cz * kGridY + cy) * kGridX + cx] = (maxVal > 0.0f) ? (maxVal * 1.005f) : 0.0f;
}

// ---------------------------------------------------------------------------
// DDA Macro-Cell Delta Tracking, Ratio Tracking & Deterministic Feature Integrals
// ---------------------------------------------------------------------------

// Returns: 0 = escaped AABB, 1 = hair fiber collision (outPos), 2 = head hit (outPos, outNormal)
__device__ int ddaDeltaTrackHair(
    const float* __restrict__ vol, const float* __restrict__ majorant, const HairSceneDesc& sc,
    float3 pos, float3 dir, PcgRng& rng, float3& outPos, float3& outHeadNormal)
{
    float tExit = computeAabbExitDist(sc, pos, dir);
    if (tExit <= 1e-6f) {
        return 0;
    }

    float tHead = tExit + 1.0f;
    float3 headN = f3(0.0f, 1.0f, 0.0f);
    bool willHitHead = intersectHeadEllipsoid(sc, pos, dir, tExit, tHead, headN);
    float tMax = willHitHead ? tHead : tExit;

    float cellX = sc.sizeX * (1.0f / static_cast<float>(kGridX));
    float cellY = sc.sizeY * (1.0f / static_cast<float>(kGridY));
    float cellZ = sc.sizeZ * (1.0f / static_cast<float>(kGridZ));

    int ix = max(0, min(kGridX - 1, static_cast<int>(floorf(pos.x / cellX))));
    int iy = max(0, min(kGridY - 1, static_cast<int>(floorf(pos.y / cellY))));
    int iz = max(0, min(kGridZ - 1, static_cast<int>(floorf(pos.z / cellZ))));

    int stepX = 0, stepY = 0, stepZ = 0;
    float tMaxX = 1e30f, tMaxY = 1e30f, tMaxZ = 1e30f;
    float tDeltaX = 1e30f, tDeltaY = 1e30f, tDeltaZ = 1e30f;

    if (dir.x > 1e-8f)       { stepX = 1;  tMaxX = fmaxf(0.0f, (static_cast<float>(ix + 1) * cellX - pos.x) / dir.x); tDeltaX =  cellX / dir.x; }
    else if (dir.x < -1e-8f) { stepX = -1; tMaxX = fmaxf(0.0f, (static_cast<float>(ix)     * cellX - pos.x) / dir.x); tDeltaX = -cellX / dir.x; }
    if (dir.y > 1e-8f)       { stepY = 1;  tMaxY = fmaxf(0.0f, (static_cast<float>(iy + 1) * cellY - pos.y) / dir.y); tDeltaY =  cellY / dir.y; }
    else if (dir.y < -1e-8f) { stepY = -1; tMaxY = fmaxf(0.0f, (static_cast<float>(iy)     * cellY - pos.y) / dir.y); tDeltaY = -cellY / dir.y; }
    if (dir.z > 1e-8f)       { stepZ = 1;  tMaxZ = fmaxf(0.0f, (static_cast<float>(iz + 1) * cellZ - pos.z) / dir.z); tDeltaZ =  cellZ / dir.z; }
    else if (dir.z < -1e-8f) { stepZ = -1; tMaxZ = fmaxf(0.0f, (static_cast<float>(iz)     * cellZ - pos.z) / dir.z); tDeltaZ = -cellZ / dir.z; }

    float t = 0.0f;
    for (int dda = 0; dda < 64; ++dda) {
        if (ix < 0 || ix >= kGridX || iy < 0 || iy >= kGridY || iz < 0 || iz >= kGridZ) {
            break;
        }
        float tCellExit = fminf(tMax, fminf(tMaxX, fminf(tMaxY, tMaxZ)));
        float sigMaj = majorant[(iz * kGridY + iy) * kGridX + ix] * sc.sigmaPeak;

        if (sigMaj > 1e-7f && tCellExit > t) {
            while (true) {
                float u = fmaxf(1.0f - rng.nextFloat(), 1e-7f);
                float dt = -logf(u) / sigMaj;
                if (t + dt >= tCellExit) {
                    break;
                }
                t += dt;
                float3 cand = add3(pos, scale3(dir, t));
                float sig = sampleSigmaT(vol, sc, cand);
                if (rng.nextFloat() * sigMaj < sig) {
                    outPos = cand;
                    return 1;
                }
            }
        }

        if (tCellExit >= tMax - 1e-6f) {
            break;
        }
        t = tCellExit;
        if (tMaxX <= tMaxY && tMaxX <= tMaxZ)      { ix += stepX; tMaxX += tDeltaX; }
        else if (tMaxY <= tMaxZ)                   { iy += stepY; tMaxY += tDeltaY; }
        else                                       { iz += stepZ; tMaxZ += tDeltaZ; }
    }

    if (willHitHead) {
        outPos = add3(pos, scale3(dir, tHead));
        outHeadNormal = headN;
        return 2;
    }
    return 0;
}

// Unbiased Ratio Tracking for NEE Shadow Transmittance T_shadow(pos -> exit, wi)
__device__ float ddaRatioTrackHairShadow(
    const float* __restrict__ vol, const float* __restrict__ majorant, const HairSceneDesc& sc,
    float3 pos, float3 dir, PcgRng& rng)
{
    float tExit = computeAabbExitDist(sc, pos, dir);
    if (tExit <= 1e-6f) {
        return 1.0f;
    }
    float tHead = 0.0f;
    float3 headN;
    if (intersectHeadEllipsoid(sc, pos, dir, tExit, tHead, headN)) {
        return 0.0f;
    }

    float cellX = sc.sizeX * (1.0f / static_cast<float>(kGridX));
    float cellY = sc.sizeY * (1.0f / static_cast<float>(kGridY));
    float cellZ = sc.sizeZ * (1.0f / static_cast<float>(kGridZ));

    int ix = max(0, min(kGridX - 1, static_cast<int>(floorf(pos.x / cellX))));
    int iy = max(0, min(kGridY - 1, static_cast<int>(floorf(pos.y / cellY))));
    int iz = max(0, min(kGridZ - 1, static_cast<int>(floorf(pos.z / cellZ))));

    int stepX = 0, stepY = 0, stepZ = 0;
    float tMaxX = 1e30f, tMaxY = 1e30f, tMaxZ = 1e30f;
    float tDeltaX = 1e30f, tDeltaY = 1e30f, tDeltaZ = 1e30f;

    if (dir.x > 1e-8f)       { stepX = 1;  tMaxX = fmaxf(0.0f, (static_cast<float>(ix + 1) * cellX - pos.x) / dir.x); tDeltaX =  cellX / dir.x; }
    else if (dir.x < -1e-8f) { stepX = -1; tMaxX = fmaxf(0.0f, (static_cast<float>(ix)     * cellX - pos.x) / dir.x); tDeltaX = -cellX / dir.x; }
    if (dir.y > 1e-8f)       { stepY = 1;  tMaxY = fmaxf(0.0f, (static_cast<float>(iy + 1) * cellY - pos.y) / dir.y); tDeltaY =  cellY / dir.y; }
    else if (dir.y < -1e-8f) { stepY = -1; tMaxY = fmaxf(0.0f, (static_cast<float>(iy)     * cellY - pos.y) / dir.y); tDeltaY = -cellY / dir.y; }
    if (dir.z > 1e-8f)       { stepZ = 1;  tMaxZ = fmaxf(0.0f, (static_cast<float>(iz + 1) * cellZ - pos.z) / dir.z); tDeltaZ =  cellZ / dir.z; }
    else if (dir.z < -1e-8f) { stepZ = -1; tMaxZ = fmaxf(0.0f, (static_cast<float>(iz)     * cellZ - pos.z) / dir.z); tDeltaZ = -cellZ / dir.z; }

    float tr = 1.0f;
    float t = 0.0f;
    for (int dda = 0; dda < 64; ++dda) {
        if (ix < 0 || ix >= kGridX || iy < 0 || iy >= kGridY || iz < 0 || iz >= kGridZ) {
            return tr;
        }
        float tCellExit = fminf(tExit, fminf(tMaxX, fminf(tMaxY, tMaxZ)));
        float sigMaj = majorant[(iz * kGridY + iy) * kGridX + ix] * sc.sigmaPeak;

        if (sigMaj > 1e-7f && tCellExit > t) {
            while (true) {
                float u = fmaxf(1.0f - rng.nextFloat(), 1e-7f);
                float dt = -logf(u) / sigMaj;
                if (t + dt >= tCellExit) {
                    break;
                }
                t += dt;
                float sig = sampleSigmaT(vol, sc, add3(pos, scale3(dir, t)));
                tr *= fmaxf(0.0f, 1.0f - sig / sigMaj);
                if (tr < 1e-4f) {
                    if (rng.nextFloat() < 0.5f) {
                        return 0.0f;
                    }
                    tr *= 2.0f;
                }
            }
        }

        if (tCellExit >= tExit - 1e-6f) {
            return tr;
        }
        t = tCellExit;
        if (tMaxX <= tMaxY && tMaxX <= tMaxZ)      { ix += stepX; tMaxX += tDeltaX; }
        else if (tMaxY <= tMaxZ)                   { iy += stepY; tMaxY += tDeltaY; }
        else                                       { iz += stepZ; tMaxZ += tDeltaZ; }
    }
    return tr;
}

// Deterministic fine ray-march optical depth (for noise-free 16D input features, §3.2 & §4.2)
__device__ float integrateRayTau(
    const float* __restrict__ vol, const HairSceneDesc& sc,
    float3 pos, float3 dir, int steps, bool clampAtHead)
{
    float tExit = computeAabbExitDist(sc, pos, dir);
    if (tExit <= 1e-6f) {
        return 0.0f;
    }
    float tHead = tExit + 1.0f;
    float3 headN;
    bool hitHead = intersectHeadEllipsoid(sc, pos, dir, tExit, tHead, headN);
    float tEnd = hitHead ? tHead : tExit;

    float ds = tEnd / static_cast<float>(steps);
    float tau = 0.0f;
    for (int i = 0; i < steps; ++i) {
        float t = (static_cast<float>(i) + 0.5f) * ds;
        tau += sampleSigmaT(vol, sc, add3(pos, scale3(dir, t))) * ds;
    }
    if (hitHead) {
        tau += kTauHead;
        if (clampAtHead) {
            tau = fminf(tau, kTauHead);
        }
    }
    return tau;
}

// Schema v4.2 (§9.2 & §9.4): Hair-only light optical depth up to bust crossing if hitHead (NEVER adds +12 into near!)
__device__ void integrateLightTauAndNearHairOnly(
    const float* __restrict__ vol, const HairSceneDesc& sc,
    float3 pos, float3 dir, float dNear,
    float& outTauHair, float& outTauNearHair, bool& outHitHead)
{
    float tExit = computeAabbExitDist(sc, pos, dir);
    if (tExit <= 1e-6f) {
        outTauHair = 0.0f;
        outTauNearHair = 0.0f;
        outHitHead = false;
        return;
    }
    float tHead = tExit + 1.0f;
    float3 headN;
    bool hitHead = intersectHeadEllipsoid(sc, pos, dir, tExit, tHead, headN);
    float tEnd = hitHead ? tHead : tExit;

    float tSplit = fminf(dNear, tEnd);
    float tauNear = 0.0f;
    if (tSplit > 1e-6f) {
        const int nSteps = 24;
        float ds = tSplit / static_cast<float>(nSteps);
        for (int i = 0; i < nSteps; ++i) {
            float t = (static_cast<float>(i) + 0.5f) * ds;
            tauNear += sampleSigmaT(vol, sc, add3(pos, scale3(dir, t))) * ds;
        }
    }
    float tauFar = 0.0f;
    float tRem = tEnd - tSplit;
    if (tRem > 1e-6f) {
        const int fSteps = 72;
        float ds = tRem / static_cast<float>(fSteps);
        for (int i = 0; i < fSteps; ++i) {
            float t = tSplit + (static_cast<float>(i) + 0.5f) * ds;
            tauFar += sampleSigmaT(vol, sc, add3(pos, scale3(dir, t))) * ds;
        }
    }

    outTauHair = tauNear + tauFar;
    outTauNearHair = tauNear;
    outHitHead = hitHead;
}

// Exact Lebedev-14 degree-5 spherical optical context (§3.2)
__device__ void computeLebedev14Context(
    const float* __restrict__ vol, const HairSceneDesc& sc, float3 pos,
    float& outTauUp, float& outTauDown, float& outTauAvg)
{
    const float wAxis = 1.0f / 15.0f;
    const float wDiag = 3.0f / 40.0f;
    const float invS3 = 0.5773502691896258f;

    const float3 dirs[14] = {
        f3( 1.0f,  0.0f,  0.0f), f3(-1.0f,  0.0f,  0.0f),
        f3( 0.0f,  1.0f,  0.0f), f3( 0.0f, -1.0f,  0.0f),
        f3( 0.0f,  0.0f,  1.0f), f3( 0.0f,  0.0f, -1.0f),
        f3( invS3,  invS3,  invS3), f3( invS3,  invS3, -invS3),
        f3( invS3, -invS3,  invS3), f3( invS3, -invS3, -invS3),
        f3(-invS3,  invS3,  invS3), f3(-invS3,  invS3, -invS3),
        f3(-invS3, -invS3,  invS3), f3(-invS3, -invS3, -invS3)
    };

    float sumT = 0.0f;
    float tauUp = 0.0f;
    float tauDown = 0.0f;

    for (int k = 0; k < 14; ++k) {
        float tauK = integrateRayTau(vol, sc, pos, dirs[k], 48, true);
        tauK = fminf(tauK, kTauHead);
        if (k == 2) tauUp = tauK;
        if (k == 3) tauDown = tauK;
        float w = (k < 6) ? wAxis : wDiag;
        sumT += w * expf(-tauK);
    }

    const float minT = expf(-kTauHead);
    outTauUp = tauUp;
    outTauDown = tauDown;
    outTauAvg = clampf(-logf(fmaxf(sumT, minT)), 0.0f, kTauHead);
}

// ---------------------------------------------------------------------------
// Query & Material Samplers (§3.4 & §6.4)
// ---------------------------------------------------------------------------

__device__ float3 sampleUniformSphere(PcgRng& rng)
{
    float z = 1.0f - 2.0f * rng.nextFloat();
    float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    float phi = kTwoPi * rng.nextFloat();
    float s, c;
    sincosf(phi, &s, &c);
    return f3(r * c, z, r * s);
}

__device__ float3 sampleCosineHemisphere(float3 n, PcgRng& rng)
{
    float u1 = rng.nextFloat();
    float u2 = rng.nextFloat();
    float r = sqrtf(u1);
    float phi = kTwoPi * u2;
    float s, c;
    sincosf(phi, &s, &c);
    float z = sqrtf(fmaxf(0.0f, 1.0f - u1));
    float3 b1, b2;
    buildOnb(n, b1, b2);
    return normalize3(add3(add3(scale3(b1, r * c), scale3(b2, r * s)), scale3(n, z)));
}

__device__ float3 melaninToSigmaA(float ce, float cp)
{
    return f3(
        ce * 0.419f + cp * 0.187f,
        ce * 0.697f + cp * 0.400f,
        ce * 1.370f + cp * 1.050f);
}

// Metallic RTXCR normalized melanin basis (matches External/RTXCR-Material HairMaterial.hlsli)
__device__ float3 rtxcrMelaninToSigmaA(float melanin, float redness)
{
    float qty = -logf(fmaxf(1.0f - melanin, 1e-4f));
    float ce = qty * (1.0f - redness);
    float cp = qty * redness;
    return f3(
        ce * 0.506f + cp * 0.343f,
        ce * 0.841f + cp * 0.733f,
        ce * 1.653f + cp * 1.924f);
}

// Chiang 2016 color-to-absorption conversion (matches Metallic.RTXCR.absorptionCoefficientFromColor)
__device__ float3 chiangColorToSigmaA(float3 color, float betaN)
{
    float b2 = betaN * betaN;
    float b3 = b2 * betaN;
    float b4 = b2 * b2;
    float b5 = b4 * betaN;
    float denom = 5.969f - 0.215f * betaN + 2.532f * b2 - 10.73f * b3 + 5.574f * b4 + 0.245f * b5;
    float sx = logf(fmaxf(color.x, 1e-4f)) / denom;
    float sy = logf(fmaxf(color.y, 1e-4f)) / denom;
    float sz = logf(fmaxf(color.z, 1e-4f)) / denom;
    return f3(sx * sx, sy * sy, sz * sz);
}

__device__ float3 transRgbToSigmaA(float3 transRgb)
{
    return f3(
        -0.5f * logf(clampf(transRgb.x, 1e-4f, 1.0f)),
        -0.5f * logf(clampf(transRgb.y, 1e-4f, 1.0f)),
        -0.5f * logf(clampf(transRgb.z, 1e-4f, 1.0f)));
}

__device__ void sampleHairMaterial(
    const HairSceneDesc& sc, PcgRng& rng,
    nh_u32& outPresetId, float3& outSigmaA, float& outBetaM, float& outBetaN)
{
    const nh_u32 forcedPreset = sc.forcedPreset;
    const nh_u32 hasHead = sc.hasHead;

    // 5 locked natural melanin presets: blonde, auburn, brown, black, silver
    const float presetCe[5] = { 0.18f, 0.40f, 1.35f, 5.50f, 0.015f };
    const float presetCp[5] = { 0.28f, 1.65f, 0.45f, 0.10f, 0.010f };
    const float presetBm[5] = { 0.28f, 0.26f, 0.25f, 0.22f, 0.30f  };
    const float presetBn[5] = { 0.36f, 0.34f, 0.32f, 0.28f, 0.38f  };

    // 7 Metallic hero dyed / platinum / jewel presets (RGB reflectance for Chiang absorption)
    const float dyeR[7] = { 0.68f, 0.76f, 0.12f, 0.56f, 0.14f, 0.58f, 0.85f };
    const float dyeG[7] = { 0.70f, 0.20f, 0.22f, 0.08f, 0.62f, 0.36f, 0.66f };
    const float dyeB[7] = { 0.76f, 0.34f, 0.65f, 0.14f, 0.52f, 0.78f, 0.18f };

    if (forcedPreset == 10u) {
        outPresetId = 9u;
        outSigmaA = f3(fmaxf(sc.forcedSigmaAX, 0.0f), fmaxf(sc.forcedSigmaAY, 0.0f), fmaxf(sc.forcedSigmaAZ, 0.0f));
        outBetaM  = 0.24f;
        outBetaN  = 0.28f;
        return;
    }

    if (forcedPreset <= 9u) {
        outPresetId = forcedPreset;
        if (forcedPreset < 5u) {
            outSigmaA = melaninToSigmaA(presetCe[forcedPreset], presetCp[forcedPreset]);
            outBetaM  = presetBm[forcedPreset];
            outBetaN  = presetBn[forcedPreset];
        } else if (forcedPreset == 5u) {
            float ce = expf(logf(0.005f) + (logf(6.5f) - logf(0.005f)) * rng.nextFloat());
            float cp = expf(logf(0.005f) + (logf(2.5f) - logf(0.005f)) * rng.nextFloat());
            outSigmaA = melaninToSigmaA(ce, cp);
            outBetaM  = 0.12f + 0.58f * rng.nextFloat();
            outBetaN  = 0.15f + 0.60f * rng.nextFloat();
        } else if (forcedPreset == 6u) {
            outSigmaA = f3(0.0f, 0.0f, 0.0f);
            outBetaM  = 0.28f;
            outBetaN  = 0.36f;
        } else if (forcedPreset == 7u) {
            float tGray = 0.95f;
            outSigmaA = transRgbToSigmaA(f3(tGray, tGray, tGray));
            outBetaM  = 0.22f;
            outBetaN  = 0.26f;
        } else if (forcedPreset == 8u) {
            nh_u32 did = min(6u, static_cast<nh_u32>(rng.nextFloat() * 7.0f));
            outBetaM  = 0.20f + 0.18f * rng.nextFloat();
            outBetaN  = 0.22f + 0.20f * rng.nextFloat();
            outSigmaA = chiangColorToSigmaA(f3(dyeR[did], dyeG[did], dyeB[did]), outBetaN);
        } else {
            float tr = 0.03f + 0.97f * rng.nextFloat();
            float tg = 0.03f + 0.97f * rng.nextFloat();
            float tb = 0.03f + 0.97f * rng.nextFloat();
            outSigmaA = transRgbToSigmaA(f3(tr, tg, tb));
            outBetaM  = 0.12f + 0.58f * rng.nextFloat();
            outBetaN  = 0.15f + 0.60f * rng.nextFloat();
        }
        return;
    }

    if (sc.gamutMode == 0u) {
        // Legacy melanin-only distribution (50% presets, 45% continuous, 5% white-furnace)
        float uMode = rng.nextFloat();
        float contEnd = (hasHead == 0u) ? 0.90f : 1.00f;
        if (uMode < 0.50f) {
            nh_u32 pid = min(4u, static_cast<nh_u32>(rng.nextFloat() * 5.0f));
            outPresetId = pid;
            float ce = presetCe[pid];
            float cp = presetCp[pid];
            float bm = presetBm[pid];
            float bn = presetBn[pid];
            if (rng.nextFloat() >= 0.25f) {
                ce *= 0.85f + 0.30f * rng.nextFloat();
                cp *= 0.85f + 0.30f * rng.nextFloat();
                bm = clampf(bm * (0.85f + 0.30f * rng.nextFloat()), 0.08f, 0.85f);
                bn = clampf(bn * (0.85f + 0.30f * rng.nextFloat()), 0.08f, 0.85f);
            }
            outSigmaA = melaninToSigmaA(ce, cp);
            outBetaM  = bm;
            outBetaN  = bn;
        } else if (uMode < contEnd) {
            outPresetId = 5u;
            float ce = expf(logf(0.005f) + (logf(6.5f) - logf(0.005f)) * rng.nextFloat());
            float cp = expf(logf(0.005f) + (logf(2.5f) - logf(0.005f)) * rng.nextFloat());
            outSigmaA = melaninToSigmaA(ce, cp);
            outBetaM  = 0.12f + 0.58f * rng.nextFloat();
            outBetaN  = 0.15f + 0.60f * rng.nextFloat();
        } else {
            outPresetId = 6u;
            outSigmaA = f3(0.0f, 0.0f, 0.0f);
            outBetaM  = 0.12f + 0.58f * rng.nextFloat();
            outBetaN  = 0.15f + 0.60f * rng.nextFloat();
        }
        return;
    }

    // Full-Gamut Distribution (Phase 3.1):
    //   - Calibrated so headless WhiteFurnace slabs (hasHead==0, moderate tau) enforce exact energy
    //     conservation without saturating tauDown=12 and contradicting opaque head-collider scalp shells.
    //   28% Natural melanin presets (0..4)
    //   19% Continuous natural melanin (5: 50% Chiang/d'Eon + 50% Metallic RTXCR normalized melanin)
    //   ~3.2% Exact White-Furnace (6: sigmaA = 0 on no-head volumes, 8% rate on 40% no-head scenes)
    //   12% Achromatic Neutral / Platinum Silver (7: equal-channel T0 in [0.12, 0.999], ALL scenes incl. head)
    //   18% Metallic Hero Dyed Presets (8: PlatinumSilver, SakuraRose, MidnightBlue, CrimsonWine, Emerald, Violet, Gold)
    //   20% Independent Full-RGB Gamut (9: full [0.02, 1.0]^3 transmittance cube + vivid primaries/secondaries)
    float uMode = rng.nextFloat();
    float wfThreshold = (hasHead == 0u) ? 0.08f : 0.00f;
    if (uMode < wfThreshold) {
        outPresetId = 6u;
        outSigmaA = f3(0.0f, 0.0f, 0.0f);
        outBetaM  = 0.10f + 0.62f * rng.nextFloat();
        outBetaN  = 0.12f + 0.62f * rng.nextFloat();
        return;
    }

    // Remap remaining probability mass cleanly into [0, 1)
    float u = (uMode - wfThreshold) / fmaxf(1.0f - wfThreshold, 1e-5f);
    if (u < 0.29f) {
        // Natural melanin presets (0..4)
        nh_u32 pid = min(4u, static_cast<nh_u32>(rng.nextFloat() * 5.0f));
        outPresetId = pid;
        float ce = presetCe[pid];
        float cp = presetCp[pid];
        float bm = presetBm[pid];
        float bn = presetBn[pid];
        if (rng.nextFloat() >= 0.25f) {
            ce *= 0.85f + 0.30f * rng.nextFloat();
            cp *= 0.85f + 0.30f * rng.nextFloat();
            bm = clampf(bm * (0.85f + 0.30f * rng.nextFloat()), 0.08f, 0.85f);
            bn = clampf(bn * (0.85f + 0.30f * rng.nextFloat()), 0.08f, 0.85f);
        }
        outSigmaA = melaninToSigmaA(ce, cp);
        outBetaM  = bm;
        outBetaN  = bn;
    } else if (u < 0.49f) {
        // Continuous natural melanin spanning both Chiang/d'Eon and Metallic RTXCR normalized melanin
        outPresetId = 5u;
        if (rng.nextFloat() < 0.50f) {
            float ce = expf(logf(0.004f) + (logf(6.5f) - logf(0.004f)) * rng.nextFloat());
            float cp = expf(logf(0.004f) + (logf(2.5f) - logf(0.004f)) * rng.nextFloat());
            outSigmaA = melaninToSigmaA(ce, cp);
        } else {
            float mel = 0.01f + 0.96f * rng.nextFloat();
            float red = rng.nextFloat();
            outSigmaA = rtxcrMelaninToSigmaA(mel, red);
        }
        outBetaM  = 0.10f + 0.62f * rng.nextFloat();
        outBetaN  = 0.12f + 0.62f * rng.nextFloat();
    } else if (u < 0.62f) {
        // Exact Achromatic Neutral Gray & Platinum Silver across ALL optical depths (incl. head colliders!)
        // 65% concentrated in the steep high-albedo platinum/silver regime T0 in [0.84, 0.999]
        outPresetId = 7u;
        float tGray;
        if (rng.nextFloat() < 0.65f) {
            float uHi = rng.nextFloat();
            tGray = 1.0f - 0.16f * (uHi * uHi); // dense near 0.95..1.00
        } else {
            tGray = 0.12f + 0.72f * rng.nextFloat();
        }
        outSigmaA = transRgbToSigmaA(f3(tGray, tGray, tGray));
        outBetaM  = 0.10f + 0.60f * rng.nextFloat();
        outBetaN  = 0.12f + 0.60f * rng.nextFloat();
    } else if (u < 0.80f) {
        // Metallic Hero Dyed Presets (PlatinumSilver, SakuraRose, MidnightBlue, CrimsonWine, Emerald, Violet, Gold)
        outPresetId = 8u;
        nh_u32 did = min(6u, static_cast<nh_u32>(rng.nextFloat() * 7.0f));
        float r = dyeR[did];
        float g = dyeG[did];
        float b = dyeB[did];
        outBetaM = clampf(0.18f + 0.24f * rng.nextFloat(), 0.08f, 0.85f);
        outBetaN = clampf(0.20f + 0.26f * rng.nextFloat(), 0.08f, 0.85f);
        if (rng.nextFloat() >= 0.20f) {
            r = clampf(r * (0.80f + 0.40f * rng.nextFloat()), 0.01f, 0.98f);
            g = clampf(g * (0.80f + 0.40f * rng.nextFloat()), 0.01f, 0.98f);
            b = clampf(b * (0.80f + 0.40f * rng.nextFloat()), 0.01f, 0.98f);
        }
        outSigmaA = chiangColorToSigmaA(f3(r, g, b), outBetaN);
    } else {
        // Independent Full-RGB Transmittance Gamut [0.02, 1.0]^3
        outPresetId = 9u;
        float t[3];
        if (rng.nextFloat() < 0.55f) {
            // Power-law enriched toward high-albedo multiple-scattering regime
            for (int c = 0; c < 3; ++c) {
                float r0 = rng.nextFloat();
                t[c] = clampf(1.0f - 0.98f * (r0 * r0), 0.02f, 1.0f);
            }
        } else {
            // Vivid saturated hues: 1 or 2 high-transmittance channels + 1 or 2 absorbed channels
            int modeHue = static_cast<int>(rng.nextFloat() * 6.0f) % 6;
            float hi = 0.78f + 0.215f * rng.nextFloat();
            float mid = 0.35f + 0.50f * rng.nextFloat();
            float lo = 0.03f + 0.35f * rng.nextFloat();
            if (modeHue == 0)      { t[0] = hi;  t[1] = lo;  t[2] = lo;  } // Vivid Red
            else if (modeHue == 1) { t[0] = lo;  t[1] = hi;  t[2] = lo;  } // Vivid Green
            else if (modeHue == 2) { t[0] = lo;  t[1] = lo;  t[2] = hi;  } // Vivid Blue
            else if (modeHue == 3) { t[0] = hi;  t[1] = lo;  t[2] = mid; } // Rose / Magenta
            else if (modeHue == 4) { t[0] = lo;  t[1] = mid; t[2] = hi;  } // Cyan / Teal
            else                   { t[0] = hi;  t[1] = mid; t[2] = lo;  } // Gold / Orange
        }
        outSigmaA = transRgbToSigmaA(f3(t[0], t[1], t[2]));
        outBetaM  = 0.10f + 0.62f * rng.nextFloat();
        outBetaN  = 0.12f + 0.62f * rng.nextFloat();
    }
}

__device__ bool sampleHairQueryPoint(
    const float* __restrict__ vol, const float* __restrict__ majorant, const HairSceneDesc& sc,
    PcgRng& rng, float3& outPos, float3& outSuggestedWo, bool& hasSuggestedWo)
{
    hasSuggestedWo = false;
    float minSigma = fmaxf(sc.sigmaPeak * 1e-4f, 1e-5f);
    float mode = rng.nextFloat();

    // 82% camera-visible external rays: cast from outside AABB and delta-track to first fiber hit
    // (stopping before mannequin bust), so pos0 is strictly camera-visible along wo = -rayDir!
    if (mode < 0.82f && sc.uniformDensity <= 0.0f) {
        for (int attempt = 0; attempt < 48; ++attempt) {
            float3 rayDir = sampleUniformSphere(rng);
            float3 target = f3(
                (0.18f + 0.64f * rng.nextFloat()) * sc.sizeX,
                (0.14f + 0.72f * rng.nextFloat()) * sc.sizeY,
                (0.18f + 0.64f * rng.nextFloat()) * sc.sizeZ);
            float3 negDir = scale3(rayDir, -1.0f);
            float tBack = computeAabbExitDist(sc, target, negDir);
            float3 startPos = add3(target, scale3(negDir, fmaxf(0.0f, tBack - 1e-4f)));

            float3 hitPos, headN;
            int hitType = ddaDeltaTrackHair(vol, majorant, sc, startPos, rayDir, rng, hitPos, headN);
            if (hitType == 1 && !isInsideHead(sc, hitPos)) {
                float sig = sampleSigmaT(vol, sc, hitPos);
                if (sig > minSigma) {
                    outPos = hitPos;
                    outSuggestedWo = negDir; // toward external camera (guaranteed unoccluded by head!)
                    hasSuggestedWo = true;
                    return true;
                }
            }
        }
    }

    // 12% deep dense interior points (ensuring full tauAvg in [4..12] coverage) + 6% wispy outer tips
    bool preferDense = (mode >= 0.82f && mode < 0.94f) && (sc.uniformDensity <= 0.0f);
    bool preferWispy = (mode >= 0.94f) && (sc.uniformDensity <= 0.0f);
    for (int attempt = 0; attempt < 256; ++attempt) {
        float3 p = f3(
            (0.02f + 0.96f * rng.nextFloat()) * sc.sizeX,
            (0.02f + 0.96f * rng.nextFloat()) * sc.sizeY,
            (0.02f + 0.96f * rng.nextFloat()) * sc.sizeZ);
        if (isInsideHead(sc, p)) {
            continue;
        }
        float sig = sampleSigmaT(vol, sc, p);
        if (sig > minSigma) {
            if (preferDense && sig < 0.30f * sc.sigmaPeak && attempt < 180) {
                continue;
            }
            if (preferWispy && sig > 0.25f * sc.sigmaPeak && attempt < 180) {
                continue;
            }
            outPos = p;
            // Sample a physically unoccluded camera direction (never looking through opaque head)
            for (int wTry = 0; wTry < 16; ++wTry) {
                float3 candWo = sampleUniformSphere(rng);
                float tExit = computeAabbExitDist(sc, p, candWo);
                float tH = 0.0f;
                float3 hN;
                if (!intersectHeadEllipsoid(sc, p, candWo, tExit, tH, hN)) {
                    outSuggestedWo = candWo;
                    hasSuggestedWo = true;
                    break;
                }
            }
            return true;
        }
    }
    return false;
}

// ---------------------------------------------------------------------------
// Warp-Collaborative 64-Bounce Unbiased Hair MC Kernel (32 lanes = 1 query!)
// ---------------------------------------------------------------------------

__device__ __forceinline__ double warpSumDouble(double val)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

extern "C" __global__ void traceHairQueriesKernel(
    const float* __restrict__ vol,
    const float* __restrict__ majorant,
    HairSceneDesc sc,
    nh_u32 numQueries,
    nh_u32 pathsPerQuery,
    nh_u32 sampleOffsetSeed,
    int maxBouncesDefault,
    int rrStartBounce,
    HairSampleRecord* __restrict__ outRecords,
    float* __restrict__ outSplitHalfVar)
{
    nh_u32 globalTid = blockIdx.x * blockDim.x + threadIdx.x;
    nh_u32 qid = globalTid >> 5;
    nh_u32 lane = globalTid & 31u;
    if (qid >= numQueries) {
        return;
    }

    // All 32 lanes reconstruct the identical query (pos, wo, wi, material, features)
    // using the deterministic query RNG, then diverge with per-lane path RNGs!
    PcgRng qrng;
    qrng.init(
        static_cast<nh_u64>(sc.seed) * 1000003ULL + static_cast<nh_u64>(qid) * 9176ULL + 1337ULL,
        static_cast<nh_u64>(sampleOffsetSeed + qid + 1u));

    float3 pos0, suggestedWo;
    bool hasSuggestedWo = false;
    if (!sampleHairQueryPoint(vol, majorant, sc, qrng, pos0, suggestedWo, hasSuggestedWo)) {
        pos0 = f3(0.5f * sc.sizeX, 0.85f * sc.sizeY, 0.5f * sc.sizeZ);
    }

    float3 wo = hasSuggestedWo ? suggestedWo : sampleUniformSphere(qrng);

    // Key light sampling (§9.4): 35% backlit rim cone, 50% upper hemisphere + grazing, 15% uniform sphere
    // (or strictly uniform sphere when sc.uniformLight == 1 for white-furnace reciprocity verification)
    float3 wi;
    float uLight = qrng.nextFloat();
    if (sc.uniformLight != 0u) {
        wi = sampleUniformSphere(qrng);
    } else if (uLight < 0.35f) {
        // Backlit cone opposite wo for crisp TT + forward MS rim glow
        float3 opp = scale3(wo, -1.0f);
        float3 b1, b2;
        buildOnb(opp, b1, b2);
        float cosCone = 0.55f + 0.45f * qrng.nextFloat();
        float sinCone = sqrtf(fmaxf(0.0f, 1.0f - cosCone * cosCone));
        float az = kTwoPi * qrng.nextFloat();
        float s, c;
        sincosf(az, &s, &c);
        wi = normalize3(add3(scale3(opp, cosCone), add3(scale3(b1, sinCone * c), scale3(b2, sinCone * s))));
    } else if (uLight < 0.85f) {
        // Upper hemisphere + slight grazing (-15..+90 deg)
        float sinE = -0.25f + 1.25f * qrng.nextFloat();
        float cosE = sqrtf(fmaxf(0.0f, 1.0f - sinE * sinE));
        float az = kTwoPi * qrng.nextFloat();
        float s, c;
        sincosf(az, &s, &c);
        wi = normalize3(f3(cosE * c, sinE, cosE * s));
    } else {
        wi = sampleUniformSphere(qrng);
    }

    nh_u32 presetId = 0u;
    float3 sigmaA;
    float betaM = 0.28f, betaN = 0.36f;
    sampleHairMaterial(sc, qrng, presetId, sigmaA, betaM, betaN);

    HairRoughnessParams rp = computeHairRoughness(betaM, betaN);
    float3 T0 = evalHairTangent(sc, pos0);

    // Lane 0 computes deterministic noise-free 16D Schema v4.2 input features & analytical single-scattering
    float features[16];
    float3 phiSs = f3(0.0f, 0.0f, 0.0f);
    if (lane == 0u) {
        float dNear = 0.08f * sc.dVol;
        float tauHairLight = 0.0f, tauNearHair = 0.0f;
        bool  hitHeadLight = false;
        integrateLightTauAndNearHairOnly(vol, sc, pos0, wi, dNear, tauHairLight, tauNearHair, hitHeadLight);

        float tauUp = 0.0f, tauDown = 0.0f, tauAvg = 0.0f;
        computeLebedev14Context(vol, sc, pos0, tauUp, tauDown, tauAvg);

        float sinThetaO = clampf(dot3(wo, T0), -1.0f, 1.0f);
        float sinThetaI = clampf(dot3(wi, T0), -1.0f, 1.0f);
        float3 woPerp = sub3(wo, scale3(T0, sinThetaO));
        float3 wiPerp = sub3(wi, scale3(T0, sinThetaI));
        float perpLen2 = dot3(woPerp, woPerp) * dot3(wiPerp, wiPerp);
        float cosPhi = (perpLen2 > 1e-12f)
            ? clampf(dot3(woPerp, wiPerp) * rsqrtf(perpLen2), -1.0f, 1.0f)
            : 1.0f;

        // Schema v3/v4 (§7.1): Signed Back-Ray Transmittance along dirBack = -wo (48-step deterministic raymarch)
        float3 dirBack = scale3(wo, -1.0f);
        float tExitB = computeAabbExitDist(sc, pos0, dirBack);
        float tHeadB = tExitB + 1.0f;
        float3 headNB;
        bool hitHeadB = intersectHeadEllipsoid(sc, pos0, dirBack, tExitB, tHeadB, headNB);
        float tEndB = hitHeadB ? tHeadB : tExitB;
        float tauBack = 0.0f;
        if (tEndB > 1e-6f) {
            const int bSteps = 48;
            float ds = tEndB / static_cast<float>(bSteps);
            for (int i = 0; i < bSteps; ++i) {
                float t = (static_cast<float>(i) + 0.5f) * ds;
                tauBack += sampleSigmaT(vol, sc, add3(pos0, scale3(dirBack, t))) * ds;
            }
        }
        float tExpBack = expf(-fminf(tauBack, kTauHead));
        float signedBackTrans = hitHeadB ? -tExpBack : tExpBack;

        // Schema v4.2 (§9.2):
        //   f5 = damped total light-ray optical depth (tauHair + 12*hitHead -> skull-blocked sits in f5 >= 0.641!)
        //   f6 = non-vanishing Signed Light-Ray Transmittance: open -> (0, +1], skull -> [-1.0, -0.5] (strict >= 0.50 gap!)
        //   f7 = hair-only near-field scattering fraction (no +12 skull contamination!)
        float tauLH     = fmaxf(tauHairLight, 0.0f);
        float tauNH     = fmaxf(tauNearHair,  0.0f);
        float tauTotal  = fminf(tauLH + (hitHeadLight ? kTauHead : 0.0f), 24.0f);
        float tExpLight = expf(-fminf(tauLH, kTauHead));
        float signedLightTrans = hitHeadLight ? -(0.5f + 0.5f * tExpLight) : tExpLight;

        float tauU = fmaxf(tauUp,   0.0f);
        float tauD = fmaxf(tauDown, 0.0f);
        float tauA = fmaxf(tauAvg,  0.0f);
        float3 sa  = f3(fmaxf(sigmaA.x, 0.0f), fmaxf(sigmaA.y, 0.0f), fmaxf(sigmaA.z, 0.0f));

        // Exact locked 16D feature schema v4.2 (§4.1 + §7.1 + §9.2)
        features[0]  = sinThetaO;
        features[1]  = sinThetaI;
        features[2]  = cosPhi;
        features[3]  = signedBackTrans;
        features[4]  = clampf(T0.y, -1.0f, 1.0f);
        features[5]  = fminf(logf(1.0f + tauTotal) * 0.25f, 1.5f);
        features[6]  = signedLightTrans;
        features[7]  = 1.0f - expf(-tauNH);
        features[8]  = fminf(logf(1.0f + tauU) * 0.25f, 1.5f);
        features[9]  = fminf(logf(1.0f + tauD) * 0.25f, 1.5f);
        features[10] = fminf(logf(1.0f + tauA) * 0.25f, 1.5f);
        features[11] = expf(-2.0f * sa.x);
        features[12] = expf(-2.0f * sa.y);
        features[13] = expf(-2.0f * sa.z);
        features[14] = clampf(betaM, 0.05f, 1.0f);
        features[15] = clampf(betaN, 0.05f, 1.0f);

        float3 S0 = evalChiangCurveKernel(T0, wo, wi, sigmaA, rp);
        phiSs = hitHeadLight ? f3(0.0f, 0.0f, 0.0f) : scale3(S0, expf(-tauLH));
    }

    // Per-lane independent path tracing over pathsPerQuery / 32 paths
    PcgRng prng;
    prng.init(
        static_cast<nh_u64>(sc.seed) * 4294967ULL + static_cast<nh_u64>(qid) * 32ULL + static_cast<nh_u64>(lane) + 997ULL,
        static_cast<nh_u64>(sampleOffsetSeed) * 64ULL + static_cast<nh_u64>(lane) * 131ULL + 17ULL);

    // Allow deep escape on white-furnace and very high-albedo achromatic queries so energy conservation is exact
    bool isNearLossless = (presetId == 6u) || (sigmaA.x < 0.02f && sigmaA.y < 0.02f && sigmaA.z < 0.02f);
    int maxBounces = isNearLossless ? max(maxBouncesDefault, 256) : maxBouncesDefault;
    int rrStart = rrStartBounce;

    double sumPhiR = 0.0, sumPhiG = 0.0, sumPhiB = 0.0;
    double sumPsiR = 0.0, sumPsiG = 0.0, sumPsiB = 0.0;
    double sumPsiUp = 0.0, sumPsiEnvSs = 0.0;
    double sumPhiEven = 0.0, sumPhiOdd = 0.0;

    for (nh_u32 pIdx = lane; pIdx < pathsPerQuery; pIdx += 32u) {
        float3 curPos = pos0;
        float3 W = f3(1.0f, 1.0f, 1.0f);

        // Bounce k = 1 at x0: sample omega_1 via Chiang Sample_f (no NEE here; single-scattering is analytic)
        float3 curDir = sampleChiangDir(T0, wo, sigmaA, rp, prng, W);
        double pathPhiR = 0.0, pathPhiG = 0.0, pathPhiB = 0.0;

        for (int bounce = 1; bounce <= maxBounces; ++bounce) {
            float3 hitPos, headN;
            int hitType = ddaDeltaTrackHair(vol, majorant, sc, curPos, curDir, prng, hitPos, headN);

            if (hitType == 0) {
                // Path escaped hair AABB -> accumulate environment transfer.
                // Use strictly S3-symmetric mean(W) for rUp/rEnvSs so RGB channel permutations are exact!
                sumPsiR += static_cast<double>(W.x);
                sumPsiG += static_cast<double>(W.y);
                sumPsiB += static_cast<double>(W.z);
                float symW = (W.x + W.y + W.z) * (1.0f / 3.0f);
                if (curDir.y >= 0.0f) {
                    sumPsiUp += static_cast<double>(symW);
                }
                if (bounce == 1) {
                    sumPsiEnvSs += static_cast<double>(symW);
                }
                break;
            }

            if (hitType == 2) {
                // Hit opaque mannequin head (diffuse Lambertian rho_head)
                float3 safePos = add3(hitPos, scale3(headN, 1e-4f));
                float nDotL = dot3(headN, wi);
                if (nDotL > 0.0f) {
                    float tShad = ddaRatioTrackHairShadow(vol, majorant, sc, safePos, wi, prng);
                    if (tShad > 0.0f) {
                        float scale = (sc.headAlbedo * kInvPi) * nDotL * tShad;
                        pathPhiR += static_cast<double>(W.x * scale);
                        pathPhiG += static_cast<double>(W.y * scale);
                        pathPhiB += static_cast<double>(W.z * scale);
                    }
                }
                if (bounce == maxBounces) {
                    break;
                }
                W = scale3(W, sc.headAlbedo);
                if (bounce >= rrStart) {
                    float maxW = max3f(W);
                    if (maxW < 1e-6f) {
                        break;
                    }
                    if (maxW < 0.95f) {
                        float pSurv = fmaxf(maxW, 0.05f);
                        if (prng.nextFloat() >= pSurv) {
                            break;
                        }
                        W = scale3(W, 1.0f / pSurv);
                    }
                }
                curPos = safePos;
                curDir = sampleCosineHemisphere(headN, prng);
                continue;
            }

            // hitType == 1: real hair fiber collision at x' (order k+1 >= 2)
            float3 Tcur = evalHairTangent(sc, hitPos);
            float3 woLocal = scale3(curDir, -1.0f);

            // Next-Event Estimation (NEE) to Key Light
            float tShad = ddaRatioTrackHairShadow(vol, majorant, sc, hitPos, wi, prng);
            if (tShad > 0.0f) {
                float3 S = evalChiangCurveKernel(Tcur, woLocal, wi, sigmaA, rp);
                pathPhiR += static_cast<double>(W.x * S.x * tShad);
                pathPhiG += static_cast<double>(W.y * S.y * tShad);
                pathPhiB += static_cast<double>(W.z * S.z * tShad);
            }

            if (bounce == maxBounces) {
                break;
            }

            // Continue random walk using exact Chiang 2016 Sample_f
            curDir = sampleChiangDir(Tcur, woLocal, sigmaA, rp, prng, W);
            curPos = hitPos;

            // Russian Roulette (§3.3 updated): trigger only when k >= rrStart && maxW < 0.95
            // Keeps maxW <= 1.0 strictly, unbiased, with exact 0-variance white furnace!
            if (bounce >= rrStart) {
                float maxW = max3f(W);
                if (maxW < 1e-6f) {
                    break;
                }
                if (maxW < 0.95f) {
                    float pSurv = fmaxf(maxW, 0.05f);
                    if (prng.nextFloat() >= pSurv) {
                        break;
                    }
                    W = scale3(W, 1.0f / pSurv);
                }
            }
        }

        sumPhiR += pathPhiR;
        sumPhiG += pathPhiG;
        sumPhiB += pathPhiB;
        double pathLum = 0.2126 * pathPhiR + 0.7152 * pathPhiG + 0.0722 * pathPhiB;
        if ((pIdx & 1u) == 0u) {
            sumPhiEven += pathLum;
        } else {
            sumPhiOdd += pathLum;
        }
    }

    // Warp reduction to lane 0
    sumPhiR     = warpSumDouble(sumPhiR);
    sumPhiG     = warpSumDouble(sumPhiG);
    sumPhiB     = warpSumDouble(sumPhiB);
    sumPsiR     = warpSumDouble(sumPsiR);
    sumPsiG     = warpSumDouble(sumPsiG);
    sumPsiB     = warpSumDouble(sumPsiB);
    sumPsiUp    = warpSumDouble(sumPsiUp);
    sumPsiEnvSs = warpSumDouble(sumPsiEnvSs);
    sumPhiEven  = warpSumDouble(sumPhiEven);
    sumPhiOdd   = warpSumDouble(sumPhiOdd);

    if (lane == 0u) {
        double invP = 1.0 / static_cast<double>(pathsPerQuery);
        float phiR = fmaxf(static_cast<float>(sumPhiR * invP), 0.0f);
        float phiG = fmaxf(static_cast<float>(sumPhiG * invP), 0.0f);
        float phiB = fmaxf(static_cast<float>(sumPhiB * invP), 0.0f);
        float psiR = fmaxf(static_cast<float>(sumPsiR * invP), 0.0f);
        float psiG = fmaxf(static_cast<float>(sumPsiG * invP), 0.0f);
        float psiB = fmaxf(static_cast<float>(sumPsiB * invP), 0.0f);

        float psiSym = (psiR + psiG + psiB) * (1.0f / 3.0f);
        float denomSym = fmaxf(psiSym, 1e-5f);
        float rUp    = saturatef(static_cast<float>(sumPsiUp    * invP) / denomSym);
        float rEnvSs = saturatef(static_cast<float>(sumPsiEnvSs * invP) / denomSym);

        if (outSplitHalfVar != nullptr && pathsPerQuery >= 2u) {
            double halfN = static_cast<double>(pathsPerQuery / 2u);
            float mEven = static_cast<float>(sumPhiEven / halfN);
            float mOdd  = static_cast<float>(sumPhiOdd  / halfN);
            float dLog  = log1pf(fmaxf(mEven, 0.0f)) - log1pf(fmaxf(mOdd, 0.0f));
            outSplitHalfVar[qid] = 0.25f * dLog * dLog;
        }

        HairSampleRecord rec;
        for (int i = 0; i < 16; ++i) {
            rec.features[i] = features[i];
        }
        rec.targets[0] = phiR;
        rec.targets[1] = phiG;
        rec.targets[2] = phiB;
        rec.targets[3] = psiR;
        rec.targets[4] = psiG;
        rec.targets[5] = psiB;
        rec.targets[6] = rUp;
        rec.targets[7] = rEnvSs;
        rec.phiSs[0]   = fmaxf(phiSs.x, 0.0f);
        rec.phiSs[1]   = fmaxf(phiSs.y, 0.0f);
        rec.phiSs[2]   = fmaxf(phiSs.z, 0.0f);
        rec.sceneId    = sc.sceneId;
        rec.presetId   = presetId;
        outRecords[qid] = rec;
    }
}

#endif // defined(__CUDACC__) || defined(HAIR_NVRTC_KERNEL_ONLY)

// ---------------------------------------------------------------------------
// Host Harness (Supports both NVRTC+Driver API and Standard nvcc Runtime)
// ---------------------------------------------------------------------------

#if !defined(HAIR_NVRTC_KERNEL_ONLY)

static float hostRand01(uint64_t& state)
{
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>((state >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

static float hostLogUniform(uint64_t& state, float lo, float hi)
{
    return std::exp(std::log(lo) + (std::log(hi) - std::log(lo)) * hostRand01(state));
}

static HairSceneDesc makeBaseScene(uint32_t sceneId, uint32_t archetype, uint64_t& rng, uint32_t seedOffset)
{
    HairSceneDesc sc{};
    sc.sceneId = sceneId;
    sc.archetype = archetype;
    sc.seed = 1000u + sceneId * 7919u + seedOffset;
    sc.forcedPreset = 0xFFFFFFFFu;
    sc.uniformDensity = 0.0f;
    sc.slabTanX = 0.0f;
    sc.slabTanY = -1.0f;
    sc.slabTanZ = 0.0f;

    float tauTarget = 8.0f;
    if (archetype == 0u) {
        // 45%: Volumetric Human Scalp Hair Shell + Neck/Shoulders Bust (§3.1 & §9.4)
        sc.sizeX = 0.44f + 0.14f * hostRand01(rng);
        sc.sizeY = 0.54f + 0.16f * hostRand01(rng);
        sc.sizeZ = 0.44f + 0.14f * hostRand01(rng);
        sc.dVol = std::sqrt(sc.sizeX * sc.sizeX + sc.sizeY * sc.sizeY + sc.sizeZ * sc.sizeZ) / std::sqrt(3.0f);
        sc.hasHead = 1u;
        sc.subType = (sceneId / 2u) & 1u; // 50% downward bust + 50% swept-back ponytail scalp (Ty in [-1, +0.95])
        sc.headCenterX = 0.50f * sc.sizeX;
        sc.headCenterY = (0.55f + 0.05f * hostRand01(rng)) * sc.sizeY;
        sc.headCenterZ = 0.50f * sc.sizeZ;
        float rBase = (0.26f + 0.05f * hostRand01(rng)) * sc.dVol;
        sc.headRadiusX = rBase * 0.92f;
        sc.headRadiusY = rBase * 1.08f;
        sc.headRadiusZ = rBase * 1.00f;
        sc.headAlbedo = 0.09f + 0.14f * hostRand01(rng); // Studio bust albedo [0.09, 0.23] (§9.4)
        sc.shellThickness = 0.045f + 0.085f * hostRand01(rng); // Volumetric realistic human scalp [0.045, 0.13]*dVol
        sc.clumpStrength = 0.35f + 0.50f * hostRand01(rng);
        sc.waveAmp = 0.05f + 0.22f * hostRand01(rng); // up to ~15 deg
        sc.waveFreq = 0.8f + 1.4f * hostRand01(rng);
        tauTarget = hostLogUniform(rng, 1.0f, 45.0f);
        sc.sigmaPeak = tauTarget / (sc.shellThickness * sc.dVol * 1.5f);
    } else if (archetype == 1u) {
        // 25%: Flowing Hair Curtain (§9.4)
        sc.sizeX = 0.40f + 0.20f * hostRand01(rng);
        sc.sizeY = 0.55f + 0.25f * hostRand01(rng);
        sc.sizeZ = 0.30f + 0.15f * hostRand01(rng);
        sc.dVol = std::sqrt(sc.sizeX * sc.sizeX + sc.sizeY * sc.sizeY + sc.sizeZ * sc.sizeZ) / std::sqrt(3.0f);
        sc.hasHead = 0u;
        sc.shellThickness = 0.06f + 0.29f * hostRand01(rng);
        sc.clumpStrength = 0.30f + 0.55f * hostRand01(rng);
        sc.waveAmp = 0.08f + 0.28f * hostRand01(rng);
        sc.waveFreq = 0.7f + 1.6f * hostRand01(rng);
        tauTarget = hostLogUniform(rng, 0.2f, 20.0f);
        sc.sigmaPeak = tauTarget / (sc.shellThickness * sc.sizeZ * 1.1f);
    } else if (archetype == 3u) {
        // 15%: Compact Dense Ponytail Cylinder (§9.4)
        sc.sizeX = 0.30f + 0.14f * hostRand01(rng);
        sc.sizeY = 0.50f + 0.22f * hostRand01(rng);
        sc.sizeZ = 0.30f + 0.14f * hostRand01(rng);
        sc.dVol = std::sqrt(sc.sizeX * sc.sizeX + sc.sizeY * sc.sizeY + sc.sizeZ * sc.sizeZ) / std::sqrt(3.0f);
        sc.hasHead = 0u;
        sc.shellThickness = 0.06f + 0.08f * hostRand01(rng);
        sc.clumpStrength = 0.35f + 0.45f * hostRand01(rng);
        sc.waveAmp = 0.04f + 0.18f * hostRand01(rng);
        sc.waveFreq = 1.0f + 1.5f * hostRand01(rng);
        sc.slabTanX = (hostRand01(rng) * 2.0f - 1.0f) * 0.10f;
        sc.slabTanY = -1.0f;
        sc.slabTanZ = (hostRand01(rng) * 2.0f - 1.0f) * 0.12f;
        tauTarget = hostLogUniform(rng, 4.0f, 25.0f);
        sc.sigmaPeak = tauTarget / (2.0f * sc.shellThickness * sc.dVol);
    } else {
        // 15%: Clump Bundles (subType 0) & Calibration Slabs (subType 1) (§9.4)
        sc.sizeX = 0.36f + 0.18f * hostRand01(rng);
        sc.sizeY = 0.44f + 0.20f * hostRand01(rng);
        sc.sizeZ = 0.36f + 0.18f * hostRand01(rng);
        sc.dVol = std::sqrt(sc.sizeX * sc.sizeX + sc.sizeY * sc.sizeY + sc.sizeZ * sc.sizeZ) / std::sqrt(3.0f);
        sc.hasHead = 0u;
        sc.subType = (sceneId % 3u == 0u) ? 1u : 0u;
        sc.shellThickness = (sc.subType == 0u) ? (0.14f + 0.30f * hostRand01(rng)) : (0.18f + 0.52f * hostRand01(rng));
        sc.clumpStrength = (sc.subType == 0u) ? (0.35f + 0.50f * hostRand01(rng)) : 0.0f;
        sc.waveAmp = (sc.subType == 0u) ? (0.04f + 0.16f * hostRand01(rng)) : 0.0f;
        sc.waveFreq = 1.0f + 1.2f * hostRand01(rng);
        // Realistic hair tangent orientations: downward hanging to horizontal bangs & slight root lift (T.y in [-1.0, +0.25])
        float z = -1.0f + 1.25f * hostRand01(rng);
        float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
        float az = kTwoPi * hostRand01(rng);
        sc.slabTanX = r * std::cos(az);
        sc.slabTanY = z;
        sc.slabTanZ = r * std::sin(az);
        tauTarget = hostLogUniform(rng, 0.1f, 40.0f);
        sc.sigmaPeak = tauTarget / (sc.shellThickness * sc.dVol);
    }
    return sc;
}

static void buildSceneCatalog(
    std::vector<HairSceneDesc>& scenes, uint32_t sceneCount, uint64_t masterSeed, uint32_t gamutMode)
{
    scenes.resize(sceneCount);
    uint64_t rng = masterSeed;
    uint32_t seedOff = static_cast<uint32_t>(masterSeed & 0xFFFFu);
    // Exact §9.4 distribution every 20 scenes: 45% Scalp (9), 25% Curtain (5), 15% Ponytail (3), 15% Clump/Slab (3).
    // Trailing 12 scenes preserve balanced 5/3/2/2 archetype ratios for held-out validation.
    const uint32_t pattern[20] = { 0, 1, 0, 3, 0, 2, 0, 1, 0, 3, 0, 1, 0, 2, 0, 1, 0, 3, 1, 2 };
    for (uint32_t i = 0; i < sceneCount; ++i) {
        scenes[i] = makeBaseScene(i, pattern[i % 20u], rng, seedOff);
        scenes[i].gamutMode = gamutMode;
    }
}

// GPU Backend Abstraction (NVRTC Driver API when built with MSVC, CUDA Runtime when built with nvcc)
class GpuExecutor {
public:
    bool init(const std::string& kernelSrcPath)
    {
        const size_t volBytes = static_cast<size_t>(kVolX) * kVolY * kVolZ * sizeof(float);
        const size_t majBytes = static_cast<size_t>(kGridX) * kGridY * kGridZ * sizeof(float);
        hVolScratch_.resize(static_cast<size_t>(kVolX) * kVolY * kVolZ);

#if defined(__CUDACC__)
        int devCount = 0;
        if (cudaGetDeviceCount(&devCount) != cudaSuccess || devCount <= 0) {
            std::fprintf(stderr, "[HairMC] No CUDA GPU detected.\n");
            return false;
        }
        cudaDeviceProp prop{};
        cudaGetDeviceProperties(&prop, 0);
        std::printf("[HairMC] GPU (nvcc): %s (SM %d.%d, %d SMs, %.1f GiB VRAM)\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount,
            static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
        if (cudaMalloc(&dVol_, volBytes) != cudaSuccess || cudaMalloc(&dMaj_, majBytes) != cudaSuccess) {
            std::fprintf(stderr, "[HairMC] cudaMalloc failed.\n");
            return false;
        }
        return true;
#else
        if (cuInit(0) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[HairMC] cuInit failed.\n");
            return false;
        }
        int devCount = 0;
        if (cuDeviceGetCount(&devCount) != CUDA_SUCCESS || devCount <= 0) {
            std::fprintf(stderr, "[HairMC] No CUDA GPU detected.\n");
            return false;
        }
        CUdevice dev = 0;
        cuDeviceGet(&dev, 0);
        char name[256] = {};
        cuDeviceGetName(name, sizeof(name), dev);
        int major = 0, minor = 0, smCount = 0;
        cuDeviceGetAttribute(&major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
        cuDeviceGetAttribute(&minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
        cuDeviceGetAttribute(&smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
        size_t totalMem = 0;
        cuDeviceTotalMem(&totalMem, dev);
        std::printf("[HairMC] GPU (NVRTC): %s (SM %d.%d, %d SMs, %.1f GiB VRAM)\n",
            name, major, minor, smCount,
            static_cast<double>(totalMem) / (1024.0 * 1024.0 * 1024.0));

        if (cuCtxCreate(&ctx_, nullptr, 0, dev) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[HairMC] cuCtxCreate failed.\n");
            return false;
        }

        // Load this .cu file and compile device kernels via NVRTC
        std::ifstream ifs(kernelSrcPath, std::ios::binary);
        if (!ifs) {
            std::fprintf(stderr, "[HairMC] Failed to read kernel source: %s\n", kernelSrcPath.c_str());
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string src = oss.str();

        nvrtcProgram prog = nullptr;
        nvrtcResult nr = nvrtcCreateProgram(&prog, src.c_str(), "GenerateHairDataset.cu", 0, nullptr, nullptr);
        if (nr != NVRTC_SUCCESS) {
            std::fprintf(stderr, "[HairMC] nvrtcCreateProgram failed: %d\n", static_cast<int>(nr));
            return false;
        }

        std::string archOpt = "--gpu-architecture=compute_" + std::to_string(major * 10 + minor);
        const char* opts[] = {
            archOpt.c_str(),
            "--std=c++17",
            "-DHAIR_NVRTC_KERNEL_ONLY=1"
        };
        nr = nvrtcCompileProgram(prog, 3, opts);
        size_t logSz = 0;
        nvrtcGetProgramLogSize(prog, &logSz);
        if (logSz > 1) {
            std::vector<char> log(logSz);
            nvrtcGetProgramLog(prog, log.data());
            std::fprintf(stderr, "[HairMC] NVRTC log:\n%s\n", log.data());
        }
        if (nr != NVRTC_SUCCESS) {
            std::fprintf(stderr, "[HairMC] nvrtcCompileProgram failed: %d\n", static_cast<int>(nr));
            nvrtcDestroyProgram(&prog);
            return false;
        }

        size_t ptxSz = 0;
        nvrtcGetPTXSize(prog, &ptxSz);
        std::vector<char> ptx(ptxSz);
        nvrtcGetPTX(prog, ptx.data());
        nvrtcDestroyProgram(&prog);

        CUresult cr = cuModuleLoadData(&mod_, ptx.data());
        if (cr != CUDA_SUCCESS) {
            std::fprintf(stderr, "[HairMC] cuModuleLoadData failed: %d\n", static_cast<int>(cr));
            return false;
        }
        if (cuModuleGetFunction(&fnGenVol_, mod_, "generateHairVolumeKernel") != CUDA_SUCCESS ||
            cuModuleGetFunction(&fnNormVol_, mod_, "normalizeHairVolumeKernel") != CUDA_SUCCESS ||
            cuModuleGetFunction(&fnBuildMaj_, mod_, "buildHairMajorantKernel") != CUDA_SUCCESS ||
            cuModuleGetFunction(&fnTrace_, mod_, "traceHairQueriesKernel") != CUDA_SUCCESS) {
            std::fprintf(stderr, "[HairMC] Failed to resolve CUDA kernels from NVRTC module.\n");
            return false;
        }

        if (cuMemAlloc(&dVol_, volBytes) != CUDA_SUCCESS || cuMemAlloc(&dMaj_, majBytes) != CUDA_SUCCESS) {
            std::fprintf(stderr, "[HairMC] cuMemAlloc failed for volume buffers.\n");
            return false;
        }
        return true;
#endif
    }

    void ensureQueryBuffers(uint32_t maxQueries)
    {
        if (maxQueries <= maxQueries_) {
            return;
        }
        freeQueryBuffers();
        maxQueries_ = maxQueries;
        size_t recBytes = static_cast<size_t>(maxQueries) * sizeof(HairSampleRecord);
        size_t varBytes = static_cast<size_t>(maxQueries) * sizeof(float);
#if defined(__CUDACC__)
        cudaMalloc(&dRecords_, recBytes);
        cudaMalloc(&dSplitVar_, varBytes);
#else
        cuMemAlloc(&dRecords_, recBytes);
        cuMemAlloc(&dSplitVar_, varBytes);
#endif
    }

    void buildVolume(const HairSceneDesc& sc)
    {
        const size_t volCount = static_cast<size_t>(kVolX) * kVolY * kVolZ;
#if defined(__CUDACC__)
        dim3 volBlk(8, 4, 8), volGrd((kVolX + 7) / 8, (kVolY + 3) / 4, (kVolZ + 7) / 8);
        generateHairVolumeKernel<<<volGrd, volBlk>>>(dVol_, sc);
        if (sc.uniformDensity <= 0.0f) {
            cudaMemcpy(hVolScratch_.data(), dVol_, volCount * sizeof(float), cudaMemcpyDeviceToHost);
            float maxD = 0.0f;
            for (float v : hVolScratch_) maxD = std::max(maxD, v);
            if (maxD > 1e-5f) {
                normalizeHairVolumeKernel<<<static_cast<unsigned>((volCount + 255) / 256), 256>>>(dVol_, 1.0f / maxD);
            }
        }
        dim3 majBlk(8, 4, 8), majGrd((kGridX + 7) / 8, (kGridY + 3) / 4, (kGridZ + 7) / 8);
        buildHairMajorantKernel<<<majGrd, majBlk>>>(dVol_, dMaj_);
        cudaDeviceSynchronize();
#else
        HairSceneDesc scArg = sc;
        void* genArgs[] = { &dVol_, &scArg };
        cuLaunchKernel(fnGenVol_, (kVolX + 7) / 8, (kVolY + 3) / 4, (kVolZ + 7) / 8,
            8, 4, 8, 0, nullptr, genArgs, nullptr);
        cuCtxSynchronize();

        if (sc.uniformDensity <= 0.0f) {
            cuMemcpyDtoH(hVolScratch_.data(), dVol_, volCount * sizeof(float));
            float maxD = 0.0f;
            for (float v : hVolScratch_) maxD = std::max(maxD, v);
            if (maxD > 1e-5f) {
                float invMax = 1.0f / maxD;
                void* normArgs[] = { &dVol_, &invMax };
                cuLaunchKernel(fnNormVol_, static_cast<unsigned>((volCount + 255) / 256), 1, 1,
                    256, 1, 1, 0, nullptr, normArgs, nullptr);
            }
        }

        void* majArgs[] = { &dVol_, &dMaj_ };
        cuLaunchKernel(fnBuildMaj_, (kGridX + 7) / 8, (kGridY + 3) / 4, (kGridZ + 7) / 8,
            8, 4, 8, 0, nullptr, majArgs, nullptr);
        cuCtxSynchronize();
#endif
    }

    void traceQueries(
        const HairSceneDesc& sc,
        uint32_t numQueries,
        uint32_t pathsPerQuery,
        uint32_t sampleOffsetSeed,
        int maxBounces,
        int rrStartBounce,
        HairSampleRecord* hRecordsOut,
        float* hSplitVarOut)
    {
        ensureQueryBuffers(numQueries);
        // 32 lanes (1 warp) per query, 128 threads (4 warps) per block
        const unsigned threadsPerBlock = 128u;
        const unsigned totalThreads = numQueries * 32u;
        const unsigned blocks = (totalThreads + threadsPerBlock - 1u) / threadsPerBlock;

#if defined(__CUDACC__)
        float* dVarPtr = hSplitVarOut ? dSplitVar_ : nullptr;
        traceHairQueriesKernel<<<blocks, threadsPerBlock>>>(
            dVol_, dMaj_, sc, numQueries, pathsPerQuery, sampleOffsetSeed,
            maxBounces, rrStartBounce, dRecords_, dVarPtr);
        cudaError_t err = cudaDeviceSynchronize();
        if (err != cudaSuccess) {
            std::fprintf(stderr, "[HairMC] Kernel error: %s\n", cudaGetErrorString(err));
            std::exit(1);
        }
        cudaMemcpy(hRecordsOut, dRecords_, static_cast<size_t>(numQueries) * sizeof(HairSampleRecord), cudaMemcpyDeviceToHost);
        if (hSplitVarOut) {
            cudaMemcpy(hSplitVarOut, dSplitVar_, static_cast<size_t>(numQueries) * sizeof(float), cudaMemcpyDeviceToHost);
        }
#else
        HairSceneDesc scArg = sc;
        CUdeviceptr dVarPtr = hSplitVarOut ? dSplitVar_ : 0;
        void* args[] = {
            &dVol_, &dMaj_, &scArg, &numQueries, &pathsPerQuery, &sampleOffsetSeed,
            &maxBounces, &rrStartBounce, &dRecords_, &dVarPtr
        };
        CUresult cr = cuLaunchKernel(fnTrace_, blocks, 1, 1, threadsPerBlock, 1, 1, 0, nullptr, args, nullptr);
        if (cr != CUDA_SUCCESS) {
            std::fprintf(stderr, "[HairMC] cuLaunchKernel failed: %d\n", static_cast<int>(cr));
            std::exit(1);
        }
        cr = cuCtxSynchronize();
        if (cr != CUDA_SUCCESS) {
            std::fprintf(stderr, "[HairMC] cuCtxSynchronize failed: %d\n", static_cast<int>(cr));
            std::exit(1);
        }
        cuMemcpyDtoH(hRecordsOut, dRecords_, static_cast<size_t>(numQueries) * sizeof(HairSampleRecord));
        if (hSplitVarOut) {
            cuMemcpyDtoH(hSplitVarOut, dSplitVar_, static_cast<size_t>(numQueries) * sizeof(float));
        }
#endif
    }

    void release()
    {
        freeQueryBuffers();
#if defined(__CUDACC__)
        if (dVol_) { cudaFree(dVol_); dVol_ = nullptr; }
        if (dMaj_) { cudaFree(dMaj_); dMaj_ = nullptr; }
#else
        if (dVol_) { cuMemFree(dVol_); dVol_ = 0; }
        if (dMaj_) { cuMemFree(dMaj_); dMaj_ = 0; }
        if (mod_)  { cuModuleUnload(mod_); mod_ = nullptr; }
        if (ctx_)  { cuCtxDestroy(ctx_); ctx_ = nullptr; }
#endif
    }

private:
    void freeQueryBuffers()
    {
#if defined(__CUDACC__)
        if (dRecords_)  { cudaFree(dRecords_);  dRecords_ = nullptr; }
        if (dSplitVar_) { cudaFree(dSplitVar_); dSplitVar_ = nullptr; }
#else
        if (dRecords_)  { cuMemFree(dRecords_);  dRecords_ = 0; }
        if (dSplitVar_) { cuMemFree(dSplitVar_); dSplitVar_ = 0; }
#endif
        maxQueries_ = 0;
    }

    std::vector<float> hVolScratch_;
    uint32_t maxQueries_ = 0;
#if defined(__CUDACC__)
    float* dVol_ = nullptr;
    float* dMaj_ = nullptr;
    HairSampleRecord* dRecords_ = nullptr;
    float* dSplitVar_ = nullptr;
#else
    CUcontext   ctx_ = nullptr;
    CUmodule    mod_ = nullptr;
    CUfunction  fnGenVol_ = nullptr;
    CUfunction  fnNormVol_ = nullptr;
    CUfunction  fnBuildMaj_ = nullptr;
    CUfunction  fnTrace_ = nullptr;
    CUdeviceptr dVol_ = 0;
    CUdeviceptr dMaj_ = 0;
    CUdeviceptr dRecords_ = 0;
    CUdeviceptr dSplitVar_ = 0;
#endif
};

// Mandatory Physics Self-Tests (§3.4)
static bool runMandatorySelfTests(GpuExecutor& gpu)
{
    std::printf("[SelfTest] Running mandatory Chiang 2016 + 64-bounce Hair MC verification (§3.4)...\n");
    const uint32_t kTestQ = 1024u;
    const uint32_t kTestPaths = 512u;
    std::vector<HairSampleRecord> recs(kTestQ);

    // 1. White-Furnace Conservation: uniform slab without head, sigmaA = 0, tau in {1, 4, 16}
    const float testTaus[3] = { 1.0f, 4.0f, 16.0f };
    for (int ti = 0; ti < 3; ++ti) {
        HairSceneDesc sc{};
        sc.sceneId = static_cast<uint32_t>(ti);
        sc.archetype = 2u;
        sc.subType = 1u;
        sc.hasHead = 0u;
        sc.seed = 42u + static_cast<uint32_t>(ti) * 101u;
        sc.forcedPreset = 6u; // sigmaA = 0
        sc.uniformLight = 1u; // Strictly uniform sphere wi -> 4*pi*E[Phi_ss + Phi_ms] MUST equal 1.000!
        sc.sizeX = 0.50f;
        sc.sizeY = 0.50f;
        sc.sizeZ = 0.50f;
        sc.dVol = 0.50f;
        sc.sigmaPeak = testTaus[ti] / sc.sizeZ;
        sc.uniformDensity = 1.0f;
        sc.slabTanX = 0.0f;
        sc.slabTanY = -1.0f;
        sc.slabTanZ = 0.0f;

        gpu.buildVolume(sc);
        // White-furnace exact test: up to 512 bounces, no RR -> zero-variance energy conservation!
        gpu.traceQueries(sc, kTestQ, kTestPaths, 100u + static_cast<uint32_t>(ti), 512, 1024, recs.data(), nullptr);

        double meanPsi[3] = { 0.0, 0.0, 0.0 };
        double meanPhiTot = 0.0;
        for (const auto& r : recs) {
            meanPsi[0] += r.targets[3];
            meanPsi[1] += r.targets[4];
            meanPsi[2] += r.targets[5];
            double totR = static_cast<double>(r.phiSs[0]) + static_cast<double>(r.targets[0]);
            double totG = static_cast<double>(r.phiSs[1]) + static_cast<double>(r.targets[1]);
            double totB = static_cast<double>(r.phiSs[2]) + static_cast<double>(r.targets[2]);
            meanPhiTot += 0.2126 * totR + 0.7152 * totG + 0.0722 * totB;
        }
        for (int c = 0; c < 3; ++c) meanPsi[c] /= kTestQ;
        double sphericalIntegral = 4.0 * kPi * (meanPhiTot / kTestQ);
        std::printf("[SelfTest] 1.%d White-Furnace (tau=%4.1f, sigmaA=0): Psi_env=(%.5f, %.5f, %.5f) [expect 1.000], 4pi*E[Phi_ss+Phi_ms]=%.4f [expect ~1.00]\n",
            ti + 1, testTaus[ti], meanPsi[0], meanPsi[1], meanPsi[2], sphericalIntegral);
        for (int c = 0; c < 3; ++c) {
            if (std::fabs(meanPsi[c] - 1.0) >= 0.01) {
                std::fprintf(stderr, "[SelfTest] FAIL: White-furnace channel %d = %.5f out of tolerance!\n", c, meanPsi[c]);
                return false;
            }
        }
        if (std::fabs(sphericalIntegral - 1.0) >= 0.06) {
            std::fprintf(stderr, "[SelfTest] FAIL: NEE spherical integral %.4f deviates from 1.00!\n", sphericalIntegral);
            return false;
        }
    }

    // 2. Optically Thin Limit: tau = 0.01 -> lum(Phi_ms) < 0.01 and r_env_ss > 0.95
    {
        HairSceneDesc sc{};
        sc.sceneId = 10u;
        sc.archetype = 2u;
        sc.subType = 1u;
        sc.hasHead = 0u;
        sc.seed = 777u;
        sc.forcedPreset = 0u; // Blonde
        sc.sizeX = 0.50f;
        sc.sizeY = 0.50f;
        sc.sizeZ = 0.50f;
        sc.dVol = 0.50f;
        sc.sigmaPeak = 0.01f / sc.sizeZ;
        sc.uniformDensity = 1.0f;
        sc.slabTanY = -1.0f;

        gpu.buildVolume(sc);
        gpu.traceQueries(sc, kTestQ, kTestPaths, 200u, 64, 12, recs.data(), nullptr);

        double meanPhi = 0.0, meanREnvSs = 0.0;
        for (const auto& r : recs) {
            meanPhi += 0.2126 * r.targets[0] + 0.7152 * r.targets[1] + 0.0722 * r.targets[2];
            meanREnvSs += r.targets[7];
        }
        meanPhi /= kTestQ;
        meanREnvSs /= kTestQ;
        std::printf("[SelfTest] 2. Optically Thin (tau=0.01): meanLum(Phi_ms)=%.6f (<0.01), mean(r_env_ss)=%.5f (>0.95)\n",
            meanPhi, meanREnvSs);
        if (meanPhi >= 0.01 || meanREnvSs <= 0.95) {
            std::fprintf(stderr, "[SelfTest] FAIL: Optically thin limit violated!\n");
            return false;
        }
    }

    // 3. Melanin Monotonicity: Silver > Blonde > Auburn > Brown > Black on identical geometry
    {
        const uint32_t order[5] = { 4u, 0u, 1u, 2u, 3u }; // Silver, Blonde, Auburn, Brown, Black
        const char* names[5] = { "Silver", "Blonde", "Auburn", "Brown", "Black" };
        double lumPhi[5] = {}, lumPsi[5] = {};

        HairSceneDesc sc{};
        sc.sceneId = 20u;
        sc.archetype = 2u;
        sc.subType = 1u;
        sc.hasHead = 0u;
        sc.seed = 9001u;
        sc.sizeX = 0.50f;
        sc.sizeY = 0.50f;
        sc.sizeZ = 0.50f;
        sc.dVol = 0.50f;
        sc.sigmaPeak = 6.0f / sc.sizeZ;
        sc.uniformDensity = 1.0f;
        sc.slabTanY = -1.0f;
        gpu.buildVolume(sc);

        for (int i = 0; i < 5; ++i) {
            sc.forcedPreset = order[i];
            gpu.traceQueries(sc, kTestQ, kTestPaths, 300u, 64, 12, recs.data(), nullptr);
            for (const auto& r : recs) {
                lumPhi[i] += 0.2126 * r.targets[0] + 0.7152 * r.targets[1] + 0.0722 * r.targets[2];
                lumPsi[i] += 0.2126 * r.targets[3] + 0.7152 * r.targets[4] + 0.0722 * r.targets[5];
            }
            lumPhi[i] /= kTestQ;
            lumPsi[i] /= kTestQ;
            std::printf("[SelfTest] 3.%d Preset %-6s: meanLum(Phi_ms)=%.5f, meanLum(Psi_env)=%.5f\n",
                i + 1, names[i], lumPhi[i], lumPsi[i]);
        }
        for (int i = 0; i < 4; ++i) {
            if (!(lumPhi[i] > lumPhi[i + 1] && lumPsi[i] > lumPsi[i + 1])) {
                std::fprintf(stderr, "[SelfTest] FAIL: Melanin monotonicity broken between %s and %s!\n",
                    names[i], names[i + 1]);
                return false;
            }
        }
    }

    // 4. High-Tau Achromatic Neutrality: tau = 10.0, T = (0.95, 0.95, 0.95) -> R == G == B strictly
    {
        HairSceneDesc sc{};
        sc.sceneId = 30u;
        sc.archetype = 2u;
        sc.subType = 1u;
        sc.hasHead = 0u;
        sc.seed = 4242u;
        sc.forcedPreset = 7u; // Achromatic T=(0.95, 0.95, 0.95)
        sc.sizeX = 0.50f;
        sc.sizeY = 0.50f;
        sc.sizeZ = 0.50f;
        sc.dVol = 0.50f;
        sc.sigmaPeak = 10.0f / sc.sizeZ;
        sc.uniformDensity = 1.0f;
        sc.slabTanY = -1.0f;
        gpu.buildVolume(sc);
        gpu.traceQueries(sc, kTestQ, kTestPaths, 400u, 128, 16, recs.data(), nullptr);

        double maxPsiSpread = 0.0;
        double maxPhiSpread = 0.0;
        double meanPsi = 0.0;
        for (const auto& r : recs) {
            double pMin = std::min({r.targets[3], r.targets[4], r.targets[5]});
            double pMax = std::max({r.targets[3], r.targets[4], r.targets[5]});
            double fMin = std::min({r.targets[0], r.targets[1], r.targets[2]});
            double fMax = std::max({r.targets[0], r.targets[1], r.targets[2]});
            maxPsiSpread = std::max(maxPsiSpread, pMax - pMin);
            maxPhiSpread = std::max(maxPhiSpread, fMax - fMin);
            meanPsi += (r.targets[3] + r.targets[4] + r.targets[5]) / 3.0;
        }
        meanPsi /= kTestQ;
        std::printf("[SelfTest] 4. High-Tau Achromatic Neutrality (tau=10, T=0.95): meanPsi=%.4f, maxPsiSpread=%.2e, maxPhiSpread=%.2e\n",
            meanPsi, maxPsiSpread, maxPhiSpread);
        if (maxPsiSpread > 1e-4 || maxPhiSpread > 1e-4) {
            std::fprintf(stderr, "[SelfTest] FAIL: Achromatic neutrality broken (psiSpread=%.2e, phiSpread=%.2e)!\n",
                maxPsiSpread, maxPhiSpread);
            return false;
        }
    }

    // 5. Exact RGB Channel Permutation Equivariance (S3 symmetry for dyed hair!)
    {
        HairSceneDesc scA{};
        scA.sceneId = 40u;
        scA.archetype = 2u;
        scA.subType = 1u;
        scA.hasHead = 0u;
        scA.seed = 8080u;
        scA.forcedPreset = 10u; // Custom sigmaA
        scA.forcedSigmaAX = 0.28f;
        scA.forcedSigmaAY = 0.14f;
        scA.forcedSigmaAZ = 0.02f;
        scA.sizeX = 0.50f;
        scA.sizeY = 0.50f;
        scA.sizeZ = 0.50f;
        scA.dVol = 0.50f;
        scA.sigmaPeak = 6.0f / scA.sizeZ;
        scA.uniformDensity = 1.0f;
        scA.slabTanY = -1.0f;
        gpu.buildVolume(scA);

        std::vector<HairSampleRecord> recsA(kTestQ), recsB(kTestQ);
        gpu.traceQueries(scA, kTestQ, kTestPaths, 500u, 64, 12, recsA.data(), nullptr);

        // Permute (R, G, B) -> (B, R, G) with identical geometry & RNG seeds
        HairSceneDesc scB = scA;
        scB.forcedSigmaAX = scA.forcedSigmaAZ;
        scB.forcedSigmaAY = scA.forcedSigmaAX;
        scB.forcedSigmaAZ = scA.forcedSigmaAY;
        gpu.traceQueries(scB, kTestQ, kTestPaths, 500u, 64, 12, recsB.data(), nullptr);

        double maxErr = 0.0;
        for (uint32_t q = 0; q < kTestQ; ++q) {
            const auto& a = recsA[q].targets;
            const auto& b = recsB[q].targets;
            // b[0] corresponds to a[2], b[1] -> a[0], b[2] -> a[1]; same for psi [3..5]; rUp/rEnvSs identical
            maxErr = std::max(maxErr, std::fabs(double(b[0]) - double(a[2])));
            maxErr = std::max(maxErr, std::fabs(double(b[1]) - double(a[0])));
            maxErr = std::max(maxErr, std::fabs(double(b[2]) - double(a[1])));
            maxErr = std::max(maxErr, std::fabs(double(b[3]) - double(a[5])));
            maxErr = std::max(maxErr, std::fabs(double(b[4]) - double(a[3])));
            maxErr = std::max(maxErr, std::fabs(double(b[5]) - double(a[4])));
            maxErr = std::max(maxErr, std::fabs(double(b[6]) - double(a[6])));
            maxErr = std::max(maxErr, std::fabs(double(b[7]) - double(a[7])));
        }
        std::printf("[SelfTest] 5. RGB S3 Channel-Permutation Equivariance (8D target): maxErr=%.2e (<1e-3)\n", maxErr);
        if (maxErr > 1e-3) {
            std::fprintf(stderr, "[SelfTest] FAIL: RGB permutation equivariance violated (maxErr=%.2e)!\n", maxErr);
            return false;
        }
    }

    std::printf("[SelfTest] ALL 5 MANDATORY PHYSICS SELF-TESTS PASSED!\n");
    return true;
}

static std::string resolveKernelSourcePath(const std::string& explicitPath)
{
    if (!explicitPath.empty()) {
        return explicitPath;
    }
    const char* candidates[] = {
        __FILE__,
        "Tools/HairNeural/GenerateHairDataset.cu",
    };
    for (const char* c : candidates) {
        std::ifstream ifs(c);
        if (ifs.good()) {
            return std::string(c);
        }
    }
    return std::string(__FILE__);
}

int main(int argc, char** argv)
{
    std::string outPath = "hair_ms_dataset.bin";
    std::string kernelSrcPath;
    uint32_t sceneCount = 80u;
    uint32_t queriesPerScene = 4096u; // 80 * 4096 = 327,680 samples for full-gamut coverage
    uint32_t pathsPerQuery = 1024u;
    uint32_t gamutMode = 1u;          // 1 = full-gamut (default), 0 = melanin-only legacy
    uint64_t masterSeed = 20261225ULL;
    int maxBounces = 64;
    int rrStartBounce = 12;
    bool selfTestOnly = false;
    bool skipSelfTest = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            outPath = argv[++i];
        } else if (std::strcmp(argv[i], "--kernel-src") == 0 && i + 1 < argc) {
            kernelSrcPath = argv[++i];
        } else if (std::strcmp(argv[i], "--scenes") == 0 && i + 1 < argc) {
            sceneCount = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--queries-per-scene") == 0 && i + 1 < argc) {
            queriesPerScene = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--paths") == 0 && i + 1 < argc) {
            pathsPerQuery = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--gamut") == 0 && i + 1 < argc) {
            const char* gm = argv[++i];
            gamutMode = (std::strcmp(gm, "melanin") == 0) ? 0u : 1u;
        } else if (std::strcmp(argv[i], "--max-bounces") == 0 && i + 1 < argc) {
            maxBounces = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            masterSeed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--self-test") == 0 || std::strcmp(argv[i], "--selftest-only") == 0) {
            selfTestOnly = true;
        } else if (std::strcmp(argv[i], "--skip-self-test") == 0) {
            skipSelfTest = true;
        }
    }

    // Paths per query should be a multiple of 32 for warp-collaborative reduction
    pathsPerQuery = ((pathsPerQuery + 31u) / 32u) * 32u;

    GpuExecutor gpu;
    if (!gpu.init(resolveKernelSourcePath(kernelSrcPath))) {
        return 1;
    }

    if (!skipSelfTest) {
        if (!runMandatorySelfTests(gpu)) {
            gpu.release();
            return 2;
        }
    }
    if (selfTestOnly) {
        gpu.release();
        return 0;
    }

    const uint32_t totalSamples = sceneCount * queriesPerScene;
    std::printf("[HairMC] Generating %u samples (gamut=%s, %u scenes x %u queries x %u paths/query, maxBounces=%d, RR>=%d)...\n",
        totalSamples, gamutMode == 1u ? "full" : "melanin",
        sceneCount, queriesPerScene, pathsPerQuery, maxBounces, rrStartBounce);
    std::fflush(stdout);

    std::vector<HairSceneDesc> scenes;
    buildSceneCatalog(scenes, sceneCount, masterSeed, gamutMode);

    std::vector<HairSampleRecord> hRecs(queriesPerScene);
    std::vector<float> hSplitVar(queriesPerScene);

    FILE* fp = std::fopen(outPath.c_str(), "wb");
    if (!fp) {
        std::fprintf(stderr, "[HairMC] Failed to open output dataset path: %s\n", outPath.c_str());
        gpu.release();
        return 1;
    }

    HairDatasetHeader hdr{};
    hdr.magic = kHairDatasetMagic;
    hdr.version = kHairDatasetVersion;
    hdr.numSamples = totalSamples;
    hdr.featureDim = kFeatureDim;
    hdr.targetDim = kTargetDim;
    hdr.pathsPerQuery = pathsPerQuery;
    hdr.sceneCount = sceneCount;
    hdr.reserved = kFeatureSchemaVersion | ((gamutMode & 1u) << 8u);
    std::fwrite(&hdr, sizeof(hdr), 1, fp);

    auto tStart = std::chrono::steady_clock::now();
    double totalSplitVarSum = 0.0;
    double wfPsiMax = 0.0;
    float f3Min = 1e9f, f3Max = -1e9f;
    float f6Min = 1e9f, f6Max = -1e9f;
    uint64_t f3NegCount = 0;
    uint64_t f6NegCount = 0;
    uint64_t wfCount = 0;
    uint64_t presetCounts[10] = {};
    uint64_t nanCount = 0;

    for (uint32_t s = 0; s < sceneCount; ++s) {
        gpu.buildVolume(scenes[s]);
        gpu.traceQueries(
            scenes[s], queriesPerScene, pathsPerQuery,
            1000u + s * 997u, maxBounces, rrStartBounce,
            hRecs.data(), hSplitVar.data());

        for (uint32_t q = 0; q < queriesPerScene; ++q) {
            const HairSampleRecord& r = hRecs[q];
            totalSplitVarSum += static_cast<double>(hSplitVar[q]);
            f3Min = std::min(f3Min, r.features[3]);
            f3Max = std::max(f3Max, r.features[3]);
            if (r.features[3] < 0.0f) f3NegCount++;
            f6Min = std::min(f6Min, r.features[6]);
            f6Max = std::max(f6Max, r.features[6]);
            if (r.features[6] < 0.0f) f6NegCount++;
            if (r.presetId < 10u) presetCounts[r.presetId]++;
            if (r.presetId == 6u) {
                wfCount++;
                wfPsiMax = std::max(wfPsiMax, static_cast<double>(std::max({r.targets[3], r.targets[4], r.targets[5]})));
            }
            for (int k = 0; k < 16; ++k) if (!std::isfinite(r.features[k])) nanCount++;
            for (int k = 0; k < 8;  ++k) if (!std::isfinite(r.targets[k]))  nanCount++;
        }

        std::fwrite(hRecs.data(), sizeof(HairSampleRecord), queriesPerScene, fp);

        if ((s + 1u) % 10u == 0u || s + 1u == sceneCount) {
            auto tNow = std::chrono::steady_clock::now();
            double secs = std::chrono::duration<double>(tNow - tStart).count();
            std::printf("[HairMC] Scene %2u/%u complete (%.1fs, arch=%u, samples=%u)\n",
                s + 1u, sceneCount, secs, scenes[s].archetype, (s + 1u) * queriesPerScene);
            std::fflush(stdout);
        }
    }

    std::fclose(fp);
    auto tEnd = std::chrono::steady_clock::now();
    double elapsed = std::chrono::duration<double>(tEnd - tStart).count();
    double mcNoiseLogRmse = std::sqrt(totalSplitVarSum / static_cast<double>(totalSamples));
    double fileSizeMB = static_cast<double>(sizeof(HairDatasetHeader) +
        static_cast<size_t>(totalSamples) * sizeof(HairSampleRecord)) / (1024.0 * 1024.0);

    std::printf("[HairMC] DONE in %.2fs | %u samples (schema=v%u, gamut=%s, %.2f MiB) -> %s\n",
        elapsed, totalSamples, kFeatureSchemaVersion, gamutMode == 1u ? "full" : "melanin", fileSizeMB, outPath.c_str());
    std::printf("[HairMC] Schema v4 f3 (SignedBackTrans): [%.4f, %.4f], headBacked=%.1f%% | f6 (SignedLightTrans): [%.4f, %.4f], headLitBlocked=%.1f%%\n",
        f3Min, f3Max, 100.0 * static_cast<double>(f3NegCount) / static_cast<double>(totalSamples),
        f6Min, f6Max, 100.0 * static_cast<double>(f6NegCount) / static_cast<double>(totalSamples));
    std::printf("[HairMC] Split-half MC noise floor (log1p lum Phi_ms RMSE): %.5f | Non-finite: %llu\n",
        mcNoiseLogRmse, static_cast<unsigned long long>(nanCount));
    std::printf(
        "[HairMC] Preset counts: Blonde=%llu Auburn=%llu Brown=%llu Black=%llu Silver=%llu "
        "Cont=%llu WF=%llu Achrom=%llu Dyed=%llu IndepRGB=%llu (wfPsiMax=%.4f)\n",
        static_cast<unsigned long long>(presetCounts[0]),
        static_cast<unsigned long long>(presetCounts[1]),
        static_cast<unsigned long long>(presetCounts[2]),
        static_cast<unsigned long long>(presetCounts[3]),
        static_cast<unsigned long long>(presetCounts[4]),
        static_cast<unsigned long long>(presetCounts[5]),
        static_cast<unsigned long long>(presetCounts[6]),
        static_cast<unsigned long long>(presetCounts[7]),
        static_cast<unsigned long long>(presetCounts[8]),
        static_cast<unsigned long long>(presetCounts[9]),
        wfPsiMax);

    gpu.release();
    return (nanCount == 0u) ? 0 : 3;
}

#endif // !defined(HAIR_NVRTC_KERNEL_ONLY)

