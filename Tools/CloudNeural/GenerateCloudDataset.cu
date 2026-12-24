// GenerateCloudDataset.cu
// Unbiased 128-Bounce CUDA 3D Volumetric Cloud Monte Carlo Path Tracer
// for Metallic's Environmental Volumetric Neural Cloud Shading (EVNCS).
//
// Compile (Windows x64 VS2026 dev shell, RTX 5060 Blackwell sm_120):
//   nvcc -O3 -std=c++17 -arch=sm_120 --use_fast_math -o GenerateCloudDataset.exe GenerateCloudDataset.cu
// (Note: omit --use_fast_math if strict IEEE rounding is desired; we use safe clamped math throughout.)

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// ---------------------------------------------------------------------------
// Constants matching evncs_design_contract.md (Single Source of Truth)
// ---------------------------------------------------------------------------

static constexpr float kPi = 3.14159265358979323846f;
static constexpr float kInv4Pi = 0.07957747154594766788f;

// Section 1.1: Physical single-scattering albedo and 3-lobe Mie+HG phase
static constexpr float kOmega0 = 0.999f;
static constexpr float kPhaseW0 = 0.45f;
static constexpr float kPhaseG0 = 0.85f;
static constexpr float kPhaseW1 = 0.40f;
static constexpr float kPhaseG1 = 0.30f;
static constexpr float kPhaseW2 = 0.15f;
static constexpr float kPhaseG2 = -0.30f;

// Runtime alignment constants (VolumetricCloudLighting.slang)
static constexpr float kCloudShadowLengthKm = 15.0f;
static constexpr float kShellNearShadowLengthKm = 0.60f; // (2/10)^2 * 15 km = 600 m
static constexpr float kMaxChordKm = 50.0f;

// Volume and macro-grid dimensions
static constexpr int kVolX = 128;
static constexpr int kVolY = 64;
static constexpr int kVolZ = 128;
static constexpr int kGridX = 16; // kVolX / 8
static constexpr int kGridY = 8;  // kVolY / 8
static constexpr int kGridZ = 16; // kVolZ / 8
static constexpr int kCellTexels = 8;

static constexpr int kMaxBounces = 768;
static constexpr int kRrStartBounce = 16;

// Dataset binary format ("MCSD" v1)
static constexpr uint32_t kDatasetMagic = 0x4453434Du;
static constexpr uint32_t kDatasetVersion = 1u;
static constexpr uint32_t kFeatureDim = 16u;
static constexpr uint32_t kTargetDim = 6u; // [phi_ms, v_near, psi_zenith, psi_horizon, psi_ground, phi_ss]

struct CloudDatasetHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t numSamples;
    uint32_t featureDim;
    uint32_t targetDim;
    uint32_t pathsPerQuery;
    uint32_t sceneCount;
    uint32_t reserved;
};
static_assert(sizeof(CloudDatasetHeader) == 32, "CloudDatasetHeader size mismatch");

struct CloudSampleRecord {
    float features[kFeatureDim];
    float targets[kTargetDim]; // 0: phi_ms, 1: v_near, 2: psi_zenith, 3: psi_horizon, 4: psi_ground, 5: phi_ss
    uint32_t sceneId;
    uint32_t archetype;
};
static_assert(sizeof(CloudSampleRecord) == 96, "CloudSampleRecord size mismatch");

struct CloudSceneDesc {
    uint32_t sceneId;
    uint32_t archetype;     // 0: cumulus, 1: cb/anvil, 2: stratocumulus, 3: wispy, 4: overcast, 5: voxel
    uint32_t isVoxel;       // 0 = horizontally tiled shell, 1 = finite 3D voxel AABB
    uint32_t seed;
    float sizeKmX;
    float sizeKmY;          // Vertical layer thickness H in km
    float sizeKmZ;
    float sigmaPeakPerKm;   // Peak extinction sigma_t in km^-1
    float coverage;
    float erosionStrength;
    float baseHeight;
    float topHeight;
    float anvilStrength;
    float warpStrength;
    float uniformSlabDensity; // >0 overrides procedural volume with constant density (for self-test)
};

#define CUDA_CHECK(call)                                                                           \
    do {                                                                                           \
        cudaError_t err__ = (call);                                                                \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__,                  \
                cudaGetErrorString(err__));                                                        \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

// ---------------------------------------------------------------------------
// Device Math & RNG Utilities
// ---------------------------------------------------------------------------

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

__device__ __forceinline__ float3 operator+(float3 a, float3 b)
{
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 operator-(float3 a, float3 b)
{
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 operator*(float3 a, float s)
{
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float3 operator*(float s, float3 a)
{
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float dot3(float3 a, float3 b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float3 normalize3(float3 v)
{
    float len2 = dot3(v, v);
    if (len2 <= 1e-20f) {
        return make_float3(0.0f, 1.0f, 0.0f);
    }
    return v * rsqrtf(len2);
}

// Fast PCG32 PRNG (independent per thread, high quality, minimal register pressure)
struct PcgRng {
    uint64_t state;
    uint64_t inc;

    __device__ __forceinline__ void init(uint64_t seed, uint64_t seq)
    {
        state = 0u;
        inc = (seq << 1u) | 1u;
        nextU32();
        state += seed;
        nextU32();
    }

    __device__ __forceinline__ uint32_t nextU32()
    {
        uint64_t oldstate = state;
        state = oldstate * 6364136223846793005ULL + inc;
        uint32_t xorshifted = static_cast<uint32_t>(((oldstate >> 18u) ^ oldstate) >> 27u);
        uint32_t rot = static_cast<uint32_t>(oldstate >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((0u - rot) & 31u));
    }

    __device__ __forceinline__ float nextFloat()
    {
        // Strictly in [0, 1)
        return static_cast<float>(nextU32() >> 8) * (1.0f / 16777216.0f);
    }
};

// ---------------------------------------------------------------------------
// Periodic 3D Perlin & Worley Procedural Cloud Synthesis (GPU)
// ---------------------------------------------------------------------------

__device__ __forceinline__ uint32_t hashU32(uint32_t x)
{
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

__device__ __forceinline__ uint32_t hash3(int x, int y, int z, uint32_t seed)
{
    uint32_t h = seed;
    h ^= hashU32(static_cast<uint32_t>(x) * 374761393u);
    h ^= hashU32(static_cast<uint32_t>(y) * 668265263u + 0x9e3779b9u);
    h ^= hashU32(static_cast<uint32_t>(z) * 2147483647u + 0x85ebca6bu);
    return hashU32(h);
}

__device__ __forceinline__ int wrapInt(int x, int period)
{
    int r = x % period;
    return r < 0 ? r + period : r;
}

__device__ __forceinline__ float3 grad3(uint32_t h)
{
    // 12 canonical Perlin cube-edge gradients
    switch (h % 12u) {
        case 0:  return make_float3( 1.0f,  1.0f,  0.0f);
        case 1:  return make_float3(-1.0f,  1.0f,  0.0f);
        case 2:  return make_float3( 1.0f, -1.0f,  0.0f);
        case 3:  return make_float3(-1.0f, -1.0f,  0.0f);
        case 4:  return make_float3( 1.0f,  0.0f,  1.0f);
        case 5:  return make_float3(-1.0f,  0.0f,  1.0f);
        case 6:  return make_float3( 1.0f,  0.0f, -1.0f);
        case 7:  return make_float3(-1.0f,  0.0f, -1.0f);
        case 8:  return make_float3( 0.0f,  1.0f,  1.0f);
        case 9:  return make_float3( 0.0f, -1.0f,  1.0f);
        case 10: return make_float3( 0.0f,  1.0f, -1.0f);
        default: return make_float3( 0.0f, -1.0f, -1.0f);
    }
}

__device__ __forceinline__ float fade5(float t)
{
    return t * t * t * (t * (t * 6.0f - 15.0f) + 10.0f);
}

__device__ float perlin3DPeriodic(float3 p, int periodX, int periodY, int periodZ, uint32_t seed)
{
    int ix0 = static_cast<int>(floorf(p.x));
    int iy0 = static_cast<int>(floorf(p.y));
    int iz0 = static_cast<int>(floorf(p.z));
    float fx = p.x - static_cast<float>(ix0);
    float fy = p.y - static_cast<float>(iy0);
    float fz = p.z - static_cast<float>(iz0);

    float ux = fade5(fx);
    float uy = fade5(fy);
    float uz = fade5(fz);

    int x0 = wrapInt(ix0, periodX);
    int x1 = wrapInt(ix0 + 1, periodX);
    int y0 = wrapInt(iy0, periodY);
    int y1 = wrapInt(iy0 + 1, periodY);
    int z0 = wrapInt(iz0, periodZ);
    int z1 = wrapInt(iz0 + 1, periodZ);

    float n000 = dot3(grad3(hash3(x0, y0, z0, seed)), make_float3(fx, fy, fz));
    float n100 = dot3(grad3(hash3(x1, y0, z0, seed)), make_float3(fx - 1.0f, fy, fz));
    float n010 = dot3(grad3(hash3(x0, y1, z0, seed)), make_float3(fx, fy - 1.0f, fz));
    float n110 = dot3(grad3(hash3(x1, y1, z0, seed)), make_float3(fx - 1.0f, fy - 1.0f, fz));
    float n001 = dot3(grad3(hash3(x0, y0, z1, seed)), make_float3(fx, fy, fz - 1.0f));
    float n101 = dot3(grad3(hash3(x1, y0, z1, seed)), make_float3(fx - 1.0f, fy, fz - 1.0f));
    float n011 = dot3(grad3(hash3(x0, y1, z1, seed)), make_float3(fx, fy - 1.0f, fz - 1.0f));
    float n111 = dot3(grad3(hash3(x1, y1, z1, seed)), make_float3(fx - 1.0f, fy - 1.0f, fz - 1.0f));

    float nx00 = lerpf(n000, n100, ux);
    float nx10 = lerpf(n010, n110, ux);
    float nx01 = lerpf(n001, n101, ux);
    float nx11 = lerpf(n011, n111, ux);
    float nxy0 = lerpf(nx00, nx10, uy);
    float nxy1 = lerpf(nx01, nx11, uy);
    return lerpf(nxy0, nxy1, uz); // approx [-1, 1]
}

__device__ float worley3DPeriodic(float3 p, int periodX, int periodY, int periodZ, uint32_t seed)
{
    int ix = static_cast<int>(floorf(p.x));
    int iy = static_cast<int>(floorf(p.y));
    int iz = static_cast<int>(floorf(p.z));
    float fx = p.x - static_cast<float>(ix);
    float fy = p.y - static_cast<float>(iy);
    float fz = p.z - static_cast<float>(iz);

    float minDist2 = 10.0f;
    for (int dz = -1; dz <= 1; ++dz) {
        int cz = wrapInt(iz + dz, periodZ);
        for (int dy = -1; dy <= 1; ++dy) {
            int cy = wrapInt(iy + dy, periodY);
            for (int dx = -1; dx <= 1; ++dx) {
                int cx = wrapInt(ix + dx, periodX);
                uint32_t h = hash3(cx, cy, cz, seed);
                float ox = static_cast<float>(h & 1023u) * (1.0f / 1024.0f);
                float oy = static_cast<float>((h >> 10) & 1023u) * (1.0f / 1024.0f);
                float oz = static_cast<float>((h >> 20) & 1023u) * (1.0f / 1024.0f);
                float rx = static_cast<float>(dx) + ox - fx;
                float ry = static_cast<float>(dy) + oy - fy;
                float rz = static_cast<float>(dz) + oz - fz;
                float d2 = rx * rx + ry * ry + rz * rz;
                minDist2 = fminf(minDist2, d2);
            }
        }
    }
    return saturatef(1.0f - sqrtf(minDist2)); // inverted Worley: 1 at billow center, 0 at cell boundary
}

__device__ float fbmPerlin3D(float3 uvw, int baseFreqXZ, int baseFreqY, int octaves, uint32_t seed)
{
    float sum = 0.0f;
    float amp = 0.5f;
    float norm = 0.0f;
    int fxz = baseFreqXZ;
    int fy = baseFreqY;
    for (int i = 0; i < octaves; ++i) {
        float3 p = make_float3(uvw.x * fxz, uvw.y * fy, uvw.z * fxz);
        sum += amp * (0.5f + 0.5f * perlin3DPeriodic(p, fxz, fy, fxz, seed + i * 97u));
        norm += amp;
        amp *= 0.5f;
        fxz *= 2;
        fy *= 2;
    }
    return sum / norm;
}

__device__ float fbmWorley3D(float3 uvw, int baseFreqXZ, int baseFreqY, int octaves, uint32_t seed)
{
    float sum = 0.0f;
    float amp = 0.625f;
    float norm = 0.0f;
    int fxz = baseFreqXZ;
    int fy = baseFreqY;
    for (int i = 0; i < octaves; ++i) {
        float3 p = make_float3(uvw.x * fxz, uvw.y * fy, uvw.z * fxz);
        sum += amp * worley3DPeriodic(p, fxz, fy, fxz, seed + i * 131u);
        norm += amp;
        amp *= 0.5f;
        fxz *= 2;
        fy *= 2;
    }
    return sum / norm;
}

__device__ __forceinline__ float remapf(float v, float lo0, float hi0, float lo1, float hi1)
{
    return lo1 + (v - lo0) * (hi1 - lo1) / fmaxf(hi0 - lo0, 1e-6f);
}

__global__ void generateCloudVolumeKernel(float* volumeOut, CloudSceneDesc sc)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    int z = blockIdx.z * blockDim.z + threadIdx.z;
    if (x >= kVolX || y >= kVolY || z >= kVolZ) {
        return;
    }

    int idx = (z * kVolY + y) * kVolX + x;
    if (sc.uniformSlabDensity > 0.0f) {
        volumeOut[idx] = sc.uniformSlabDensity;
        return;
    }

    float3 uvw = make_float3(
        (static_cast<float>(x) + 0.5f) / static_cast<float>(kVolX),
        (static_cast<float>(y) + 0.5f) / static_cast<float>(kVolY),
        (static_cast<float>(z) + 0.5f) / static_cast<float>(kVolZ));
    float h = uvw.y;

    // 2D weather / macro coverage & cloud-top modulation (strictly periodic in X, Z)
    float3 weatherUVW = make_float3(uvw.x, 0.25f, uvw.z);
    float weatherNoise = fbmPerlin3D(weatherUVW, 2, 2, 3, sc.seed + 11u);
    float weatherCell = fbmWorley3D(weatherUVW, 3, 2, 2, sc.seed + 29u);
    float macroMap = saturatef(lerpf(weatherNoise, weatherCell, 0.45f));

    // Domain warp for realistic wind shear & turbulent wisps
    float wx = perlin3DPeriodic(make_float3(uvw.x * 4.0f, uvw.y * 4.0f, uvw.z * 4.0f), 4, 4, 4, sc.seed + 41u);
    float wz = perlin3DPeriodic(make_float3(uvw.x * 4.0f, uvw.y * 4.0f, uvw.z * 4.0f), 4, 4, 4, sc.seed + 53u);
    float wy = perlin3DPeriodic(make_float3(uvw.x * 4.0f, uvw.y * 4.0f, uvw.z * 4.0f), 4, 4, 4, sc.seed + 67u);
    float3 warped = make_float3(
        uvw.x + wx * sc.warpStrength * (0.3f + 0.7f * h),
        saturatef(uvw.y + wy * sc.warpStrength * 0.35f),
        uvw.z + wz * sc.warpStrength * (0.3f + 0.7f * h));

    float perlinBase = fbmPerlin3D(warped, 4, 3, 4, sc.seed + 101u);
    float worleyBase = fbmWorley3D(warped, 4, 3, 3, sc.seed + 211u);
    float billowDetail = fbmWorley3D(warped, 8, 6, 3, sc.seed + 307u);

    // Classic Perlin-Worley cumulus base shape
    float baseShape = saturatef(remapf(perlinBase, -(1.0f - worleyBase) * 0.65f, 1.0f, 0.0f, 1.0f));

    float density = 0.0f;

    if (sc.archetype == 5u) {
        // Archetype 5: Isolated 3D Voxel Cloud Hero Billow (finite 3D AABB, open sky on all 6 faces)
        // Construct 3-4 overlapping billowing lobes inside [0.12, 0.88] with flat base & towering top
        float3 c0 = make_float3(0.50f, 0.44f, 0.50f);
        float3 r0 = make_float3(0.32f, 0.34f, 0.32f);
        float3 d0 = make_float3((uvw.x - c0.x) / r0.x, (uvw.y - c0.y) / r0.y, (uvw.z - c0.z) / r0.z);
        float field = saturatef(1.0f - dot3(d0, d0));

        // Secondary towering turret & flanking puffs seeded per volume
        PcgRng lrng;
        lrng.init(sc.seed * 7919u + 17u, 1u);
        for (int b = 0; b < 4; ++b) {
            float bx = 0.30f + 0.40f * lrng.nextFloat();
            float by = 0.28f + 0.42f * lrng.nextFloat();
            float bz = 0.30f + 0.40f * lrng.nextFloat();
            float brx = 0.14f + 0.14f * lrng.nextFloat();
            float bry = 0.14f + 0.16f * lrng.nextFloat();
            float brz = 0.14f + 0.14f * lrng.nextFloat();
            float3 db = make_float3((uvw.x - bx) / brx, (uvw.y - by) / bry, (uvw.z - bz) / brz);
            field = fmaxf(field, saturatef(1.0f - dot3(db, db)));
        }

        // Flat cumulus base & smooth box-edge safety fade so all 6 faces are strictly zero
        float baseCut = smoothstepf(0.08f, 0.22f, h);
        float boxFade = smoothstepf(0.02f, 0.10f, uvw.x) * smoothstepf(0.02f, 0.10f, 1.0f - uvw.x) *
                        smoothstepf(0.02f, 0.10f, uvw.y) * smoothstepf(0.02f, 0.10f, 1.0f - uvw.y) *
                        smoothstepf(0.02f, 0.10f, uvw.z) * smoothstepf(0.02f, 0.10f, 1.0f - uvw.z);
        float shape = field * baseCut * boxFade;
        float body = saturatef(shape * 1.15f + (baseShape - 0.5f) * 0.45f);
        if (shape <= 0.01f) {
            body = 0.0f;
        }
        // Erode outer billows with inverted Worley (matching Nubis / SimpleVolumetricCloud)
        float erosion = (1.0f - billowDetail) * sc.erosionStrength * (1.0f - 0.55f * body);
        density = saturatef((body - erosion) / fmaxf(1.0f - erosion, 0.05f)) * boxFade;
    } else {
        // Shell archetypes 0..4
        float localTop = lerpf(sc.topHeight * 0.55f, sc.topHeight, macroMap);
        if (sc.archetype == 1u) {
            // Towering cumulonimbus / anvil: strong turrets + upper spreading shelf
            float turret = smoothstepf(0.45f, 0.85f, macroMap);
            localTop = lerpf(0.42f, 0.96f, turret);
        }
        float bottomFade = smoothstepf(sc.baseHeight, sc.baseHeight + 0.08f, h);
        float topFade = 1.0f - smoothstepf(fmaxf(sc.baseHeight + 0.10f, localTop - 0.18f), localTop, h);
        float heightProfile = bottomFade * topFade;

        // Add anvil overhang shelf near top for cumulonimbus
        if (sc.archetype == 1u && sc.anvilStrength > 0.0f) {
            float anvilBand = smoothstepf(0.68f, 0.78f, h) * (1.0f - smoothstepf(0.86f, 0.96f, h));
            float anvilMask = smoothstepf(0.28f, 0.65f, weatherNoise) * sc.anvilStrength;
            heightProfile = fmaxf(heightProfile, anvilBand * anvilMask * 0.85f);
        }

        // Coverage threshold shaping
        float covBoost = lerpf(macroMap, 1.0f, sc.coverage * 0.65f);
        float rawBody = baseShape * heightProfile * covBoost;
        float threshold = 1.0f - sc.coverage;
        float body = saturatef(remapf(rawBody, threshold * 0.65f, 1.0f, 0.0f, 1.0f));

        if (sc.archetype == 4u) {
            // Overcast / heterogeneous stratus slab: continuous deck with undulating density
            float slabProfile = smoothstepf(0.04f, 0.14f, h) * (1.0f - smoothstepf(0.84f, 0.96f, h));
            float variation = lerpf(0.35f, 1.0f, saturatef(0.55f * baseShape + 0.45f * macroMap));
            body = saturatef(lerpf(body, slabProfile * variation, sc.coverage));
        }

        // Height-dependent density ramp (denser in billowing upper cores, softer wisps at base)
        float heightDensityRamp = lerpf(0.55f, 1.0f, smoothstepf(sc.baseHeight, sc.baseHeight + 0.30f, h));
        // Billow erosion (matches Metallic erodeCloudBillows spirit)
        float erosion = (1.0f - billowDetail) * sc.erosionStrength * lerpf(1.0f, 0.35f, powf(fmaxf(body, 1e-4f), 0.25f));
        density = saturatef((body - erosion) / fmaxf(1.0f - erosion, 0.05f)) * heightDensityRamp;

        // Keep strictly inside [0.02, 0.98] matching Metallic's cloudMaterialContainsHeight
        float layerClamp = smoothstepf(0.015f, 0.035f, h) * (1.0f - smoothstepf(0.965f, 0.985f, h));
        density *= layerClamp;
    }

    if (density < 1e-4f) {
        density = 0.0f;
    }
    volumeOut[idx] = density;
}

__global__ void normalizeCloudVolumeKernel(float* volume, float invMax)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = kVolX * kVolY * kVolZ;
    if (idx < total) {
        volume[idx] = saturatef(volume[idx] * invMax);
    }
}

__global__ void buildMajorantGridKernel(const float* volume, float* majorantOut, uint32_t isVoxel)
{
    int cx = blockIdx.x * blockDim.x + threadIdx.x;
    int cy = blockIdx.y * blockDim.y + threadIdx.y;
    int cz = blockIdx.z * blockDim.z + threadIdx.z;
    if (cx >= kGridX || cy >= kGridY || cz >= kGridZ) {
        return;
    }

    // 1-texel halo on every side guarantees trilinear interpolation inside the cell
    // can NEVER exceed majorantOut[cell] (convex hull of the 8-texel filter footprint).
    float maxVal = 0.0f;
    int xStart = cx * kCellTexels - 1;
    int yStart = cy * kCellTexels - 1;
    int zStart = cz * kCellTexels - 1;
    for (int dz = 0; dz < kCellTexels + 2; ++dz) {
        int tz = zStart + dz;
        if (isVoxel) {
            tz = max(0, min(kVolZ - 1, tz));
        } else {
            tz = wrapInt(tz, kVolZ);
        }
        for (int dy = 0; dy < kCellTexels + 2; ++dy) {
            int ty = max(0, min(kVolY - 1, yStart + dy));
            for (int dx = 0; dx < kCellTexels + 2; ++dx) {
                int tx = xStart + dx;
                if (isVoxel) {
                    tx = max(0, min(kVolX - 1, tx));
                } else {
                    tx = wrapInt(tx, kVolX);
                }
                float v = volume[(tz * kVolY + ty) * kVolX + tx];
                maxVal = fmaxf(maxVal, v);
            }
        }
    }
    // Small safety factor against FP rounding in texture hardware interpolation
    majorantOut[(cz * kGridY + cy) * kGridX + cx] = maxVal > 0.0f ? maxVal * 1.002f : 0.0f;
}

// ---------------------------------------------------------------------------
// Exact 3-Lobe Mie+HG Phase Function & Inverse-CDF Sampling (Section 1.1)
// ---------------------------------------------------------------------------

__device__ __forceinline__ float hgPhase(float g, float mu)
{
    float g2 = g * g;
    float denom = fmaxf(1.0f + g2 - 2.0f * g * mu, 1e-6f);
    return (1.0f - g2) * kInv4Pi / (denom * sqrtf(denom));
}

__device__ __forceinline__ float evalCloudPhase(float mu)
{
    mu = clampf(mu, -1.0f, 1.0f);
    return kPhaseW0 * hgPhase(kPhaseG0, mu) +
           kPhaseW1 * hgPhase(kPhaseG1, mu) +
           kPhaseW2 * hgPhase(kPhaseG2, mu);
}

__device__ __forceinline__ float sampleHgCosTheta(float g, float u)
{
    if (fabsf(g) < 1e-4f) {
        return 1.0f - 2.0f * u;
    }
    float s = (1.0f - g * g) / fmaxf(1.0f - g + 2.0f * g * u, 1e-6f);
    return clampf((1.0f + g * g - s * s) / (2.0f * g), -1.0f, 1.0f);
}

// Branchless orthonormal basis (Duff et al. 2017)
__device__ __forceinline__ void buildOnb(float3 n, float3& b1, float3& b2)
{
    float sign = copysignf(1.0f, n.z);
    float a = -1.0f / (sign + n.z);
    float b = n.x * n.y * a;
    b1 = make_float3(1.0f + sign * n.x * n.x * a, sign * b, -sign * n.x);
    b2 = make_float3(b, sign + n.y * n.y * a, -n.y);
}

__device__ __forceinline__ float3 sampleCloudPhaseDir(float3 prevDir, PcgRng& rng)
{
    float uLobe = rng.nextFloat();
    float g = (uLobe < kPhaseW0) ? kPhaseG0 : ((uLobe < kPhaseW0 + kPhaseW1) ? kPhaseG1 : kPhaseG2);
    float mu = sampleHgCosTheta(g, rng.nextFloat());
    float sinTheta = sqrtf(fmaxf(0.0f, 1.0f - mu * mu));
    float phi = 2.0f * kPi * rng.nextFloat();
    float sinPhi, cosPhi;
    sincosf(phi, &sinPhi, &cosPhi);
    float3 t, b;
    buildOnb(prevDir, t, b);
    return normalize3(t * (sinTheta * cosPhi) + b * (sinTheta * sinPhi) + prevDir * mu);
}

// ---------------------------------------------------------------------------
// Volume Sampling, Domain Intersection, DDA Delta & Ratio Tracking
// ---------------------------------------------------------------------------

__device__ __forceinline__ float sampleSigmaTPerKm(
    cudaTextureObject_t volTex, const CloudSceneDesc& sc, float3 posKm)
{
    float v = posKm.y / sc.sizeKmY;
    if (v < 0.0f || v > 1.0f) {
        return 0.0f;
    }
    float u = posKm.x / sc.sizeKmX;
    float w = posKm.z / sc.sizeKmZ;
    if (sc.isVoxel) {
        if (u < 0.0f || u > 1.0f || w < 0.0f || w > 1.0f) {
            return 0.0f;
        }
    }
    float d = tex3D<float>(volTex, u, v, w);
    return fmaxf(d, 0.0f) * sc.sigmaPeakPerKm;
}

__device__ __forceinline__ float computeExitDistKm(
    const CloudSceneDesc& sc, float3 posKm, float3 dir, float maxRangeKm)
{
    float tExit = maxRangeKm;
    if (dir.y > 1e-7f) {
        tExit = fminf(tExit, (sc.sizeKmY - posKm.y) / dir.y);
    } else if (dir.y < -1e-7f) {
        tExit = fminf(tExit, (0.0f - posKm.y) / dir.y);
    }
    if (sc.isVoxel) {
        if (dir.x > 1e-7f) {
            tExit = fminf(tExit, (sc.sizeKmX - posKm.x) / dir.x);
        } else if (dir.x < -1e-7f) {
            tExit = fminf(tExit, (0.0f - posKm.x) / dir.x);
        }
        if (dir.z > 1e-7f) {
            tExit = fminf(tExit, (sc.sizeKmZ - posKm.z) / dir.z);
        } else if (dir.z < -1e-7f) {
            tExit = fminf(tExit, (0.0f - posKm.z) / dir.z);
        }
    }
    return fmaxf(0.0f, tExit);
}

__device__ __forceinline__ float computeChordKm(
    const CloudSceneDesc& sc, float3 posKm, float3 viewDir)
{
    float tFwd = computeExitDistKm(sc, posKm, viewDir, kMaxChordKm);
    float tBwd = computeExitDistKm(sc, posKm, make_float3(-viewDir.x, -viewDir.y, -viewDir.z), kMaxChordKm);
    return fminf(tFwd + tBwd, kMaxChordKm);
}

// Deterministic fine-step optical depth for noise-free input feature computation
__device__ void integrateRayOpticalDepth(
    cudaTextureObject_t volTex, const CloudSceneDesc& sc, float3 posKm, float3 dir,
    float maxRangeKm, float nearLimitKm, int steps, float& outTauTotal, float& outTauNear)
{
    float tExit = computeExitDistKm(sc, posKm, dir, maxRangeKm);
    if (tExit <= 1e-6f) {
        outTauTotal = 0.0f;
        outTauNear = 0.0f;
        return;
    }
    float tSplit = fminf(nearLimitKm, tExit);
    float tauNear = 0.0f;
    if (tSplit > 1e-6f) {
        int nearSteps = max(16, steps / 4);
        float ds = tSplit / static_cast<float>(nearSteps);
        for (int i = 0; i < nearSteps; ++i) {
            float t = (static_cast<float>(i) + 0.5f) * ds;
            tauNear += sampleSigmaTPerKm(volTex, sc, posKm + dir * t) * ds;
        }
    }
    float tauFar = 0.0f;
    float tRem = tExit - tSplit;
    if (tRem > 1e-6f) {
        int farSteps = max(32, steps);
        float ds = tRem / static_cast<float>(farSteps);
        for (int i = 0; i < farSteps; ++i) {
            float t = tSplit + (static_cast<float>(i) + 0.5f) * ds;
            tauFar += sampleSigmaTPerKm(volTex, sc, posKm + dir * t) * ds;
        }
    }
    outTauNear = tauNear;
    outTauTotal = tauNear + tauFar;
}

__device__ float integrateVerticalOpticalDepth(
    cudaTextureObject_t volTex, const CloudSceneDesc& sc, float3 posKm, float dirY, int steps)
{
    float distKm = (dirY > 0.0f) ? (sc.sizeKmY - posKm.y) : posKm.y;
    if (distKm <= 1e-6f) {
        return 0.0f;
    }
    float ds = distKm / static_cast<float>(steps);
    float tau = 0.0f;
    for (int i = 0; i < steps; ++i) {
        float y = posKm.y + dirY * ((static_cast<float>(i) + 0.5f) * ds);
        float3 p = make_float3(posKm.x, y, posKm.z);
        tau += sampleSigmaTPerKm(volTex, sc, p) * ds;
    }
    return tau;
}

// DDA Macro-Cell + Unbiased Woodcock Delta Tracking
// Returns true if a real collision occurred inside domain (sets hitPosKm), false if escaped.
__device__ bool ddaDeltaTrack(
    cudaTextureObject_t volTex, const float* __restrict__ majorant, const CloudSceneDesc& sc,
    float3 posKm, float3 dir, float maxRangeKm, PcgRng& rng, float3& hitPosKm)
{
    float tMax = computeExitDistKm(sc, posKm, dir, maxRangeKm);
    if (tMax <= 1e-6f) {
        return false;
    }

    float cellX = sc.sizeKmX * (1.0f / static_cast<float>(kGridX));
    float cellY = sc.sizeKmY * (1.0f / static_cast<float>(kGridY));
    float cellZ = sc.sizeKmZ * (1.0f / static_cast<float>(kGridZ));

    int ix = static_cast<int>(floorf(posKm.x / cellX));
    int iy = max(0, min(kGridY - 1, static_cast<int>(floorf(posKm.y / cellY))));
    int iz = static_cast<int>(floorf(posKm.z / cellZ));
    if (sc.isVoxel) {
        ix = max(0, min(kGridX - 1, ix));
        iz = max(0, min(kGridZ - 1, iz));
    }

    int stepX = 0, stepY = 0, stepZ = 0;
    float tMaxX = 1e30f, tMaxY = 1e30f, tMaxZ = 1e30f;
    float tDeltaX = 1e30f, tDeltaY = 1e30f, tDeltaZ = 1e30f;

    if (dir.x > 1e-8f) {
        stepX = 1;
        tMaxX = fmaxf(0.0f, (static_cast<float>(ix + 1) * cellX - posKm.x) / dir.x);
        tDeltaX = cellX / dir.x;
    } else if (dir.x < -1e-8f) {
        stepX = -1;
        tMaxX = fmaxf(0.0f, (static_cast<float>(ix) * cellX - posKm.x) / dir.x);
        tDeltaX = -cellX / dir.x;
    }
    if (dir.y > 1e-8f) {
        stepY = 1;
        tMaxY = fmaxf(0.0f, (static_cast<float>(iy + 1) * cellY - posKm.y) / dir.y);
        tDeltaY = cellY / dir.y;
    } else if (dir.y < -1e-8f) {
        stepY = -1;
        tMaxY = fmaxf(0.0f, (static_cast<float>(iy) * cellY - posKm.y) / dir.y);
        tDeltaY = -cellY / dir.y;
    }
    if (dir.z > 1e-8f) {
        stepZ = 1;
        tMaxZ = fmaxf(0.0f, (static_cast<float>(iz + 1) * cellZ - posKm.z) / dir.z);
        tDeltaZ = cellZ / dir.z;
    } else if (dir.z < -1e-8f) {
        stepZ = -1;
        tMaxZ = fmaxf(0.0f, (static_cast<float>(iz) * cellZ - posKm.z) / dir.z);
        tDeltaZ = -cellZ / dir.z;
    }

    float t = 0.0f;
    for (int ddaStep = 0; ddaStep < 512; ++ddaStep) {
        if (iy < 0 || iy >= kGridY) {
            return false;
        }
        int wx, wz;
        if (sc.isVoxel) {
            if (ix < 0 || ix >= kGridX || iz < 0 || iz >= kGridZ) {
                return false;
            }
            wx = ix;
            wz = iz;
        } else {
            wx = ix & (kGridX - 1);
            wz = iz & (kGridZ - 1);
        }

        float tCellExit = fminf(tMax, fminf(tMaxX, fminf(tMaxY, tMaxZ)));
        float sigMaj = majorant[(wz * kGridY + iy) * kGridX + wx] * sc.sigmaPeakPerKm;

        if (sigMaj > 1e-7f && tCellExit > t) {
            while (true) {
                float u = fmaxf(1.0f - rng.nextFloat(), 1e-7f);
                float dt = -logf(u) / sigMaj;
                if (t + dt >= tCellExit) {
                    break;
                }
                t += dt;
                float3 cand = posKm + dir * t;
                float sig = sampleSigmaTPerKm(volTex, sc, cand);
                if (rng.nextFloat() * sigMaj < sig) {
                    hitPosKm = cand;
                    return true;
                }
            }
        }

        if (tCellExit >= tMax - 1e-6f) {
            return false;
        }
        t = tCellExit;
        if (tMaxX <= tMaxY && tMaxX <= tMaxZ) {
            ix += stepX;
            tMaxX += tDeltaX;
        } else if (tMaxY <= tMaxZ) {
            iy += stepY;
            tMaxY += tDeltaY;
        } else {
            iz += stepZ;
            tMaxZ += tDeltaZ;
        }
    }
    return false;
}

// DDA Macro-Cell + Unbiased Ratio Tracking for Solar Transmittance T(pos -> exit, sunDir)
__device__ float ddaRatioTrackTransmittance(
    cudaTextureObject_t volTex, const float* __restrict__ majorant, const CloudSceneDesc& sc,
    float3 posKm, float3 dir, float maxRangeKm, PcgRng& rng)
{
    float tMax = computeExitDistKm(sc, posKm, dir, maxRangeKm);
    if (tMax <= 1e-6f) {
        return 1.0f;
    }

    float cellX = sc.sizeKmX * (1.0f / static_cast<float>(kGridX));
    float cellY = sc.sizeKmY * (1.0f / static_cast<float>(kGridY));
    float cellZ = sc.sizeKmZ * (1.0f / static_cast<float>(kGridZ));

    int ix = static_cast<int>(floorf(posKm.x / cellX));
    int iy = max(0, min(kGridY - 1, static_cast<int>(floorf(posKm.y / cellY))));
    int iz = static_cast<int>(floorf(posKm.z / cellZ));
    if (sc.isVoxel) {
        ix = max(0, min(kGridX - 1, ix));
        iz = max(0, min(kGridZ - 1, iz));
    }

    int stepX = 0, stepY = 0, stepZ = 0;
    float tMaxX = 1e30f, tMaxY = 1e30f, tMaxZ = 1e30f;
    float tDeltaX = 1e30f, tDeltaY = 1e30f, tDeltaZ = 1e30f;

    if (dir.x > 1e-8f) {
        stepX = 1;
        tMaxX = fmaxf(0.0f, (static_cast<float>(ix + 1) * cellX - posKm.x) / dir.x);
        tDeltaX = cellX / dir.x;
    } else if (dir.x < -1e-8f) {
        stepX = -1;
        tMaxX = fmaxf(0.0f, (static_cast<float>(ix) * cellX - posKm.x) / dir.x);
        tDeltaX = -cellX / dir.x;
    }
    if (dir.y > 1e-8f) {
        stepY = 1;
        tMaxY = fmaxf(0.0f, (static_cast<float>(iy + 1) * cellY - posKm.y) / dir.y);
        tDeltaY = cellY / dir.y;
    } else if (dir.y < -1e-8f) {
        stepY = -1;
        tMaxY = fmaxf(0.0f, (static_cast<float>(iy) * cellY - posKm.y) / dir.y);
        tDeltaY = -cellY / dir.y;
    }
    if (dir.z > 1e-8f) {
        stepZ = 1;
        tMaxZ = fmaxf(0.0f, (static_cast<float>(iz + 1) * cellZ - posKm.z) / dir.z);
        tDeltaZ = cellZ / dir.z;
    } else if (dir.z < -1e-8f) {
        stepZ = -1;
        tMaxZ = fmaxf(0.0f, (static_cast<float>(iz) * cellZ - posKm.z) / dir.z);
        tDeltaZ = -cellZ / dir.z;
    }

    float tr = 1.0f;
    float t = 0.0f;
    for (int ddaStep = 0; ddaStep < 512; ++ddaStep) {
        if (iy < 0 || iy >= kGridY) {
            return tr;
        }
        int wx, wz;
        if (sc.isVoxel) {
            if (ix < 0 || ix >= kGridX || iz < 0 || iz >= kGridZ) {
                return tr;
            }
            wx = ix;
            wz = iz;
        } else {
            wx = ix & (kGridX - 1);
            wz = iz & (kGridZ - 1);
        }

        float tCellExit = fminf(tMax, fminf(tMaxX, fminf(tMaxY, tMaxZ)));
        float sigMaj = majorant[(wz * kGridY + iy) * kGridX + wx] * sc.sigmaPeakPerKm;

        if (sigMaj > 1e-7f && tCellExit > t) {
            while (true) {
                float u = fmaxf(1.0f - rng.nextFloat(), 1e-7f);
                float dt = -logf(u) / sigMaj;
                if (t + dt >= tCellExit) {
                    break;
                }
                t += dt;
                float sig = sampleSigmaTPerKm(volTex, sc, posKm + dir * t);
                tr *= fmaxf(0.0f, 1.0f - sig / sigMaj);
                if (tr < 1e-4f) {
                    if (rng.nextFloat() < 0.5f) {
                        return 0.0f;
                    }
                    tr *= 2.0f;
                }
            }
        }

        if (tCellExit >= tMax - 1e-6f) {
            return tr;
        }
        t = tCellExit;
        if (tMaxX <= tMaxY && tMaxX <= tMaxZ) {
            ix += stepX;
            tMaxX += tDeltaX;
        } else if (tMaxY <= tMaxZ) {
            iy += stepY;
            tMaxY += tDeltaY;
        } else {
            iz += stepZ;
            tMaxZ += tDeltaZ;
        }
    }
    return tr;
}

// ---------------------------------------------------------------------------
// Query Sampler & 128-Bounce Unbiased Monte Carlo Kernel
// ---------------------------------------------------------------------------

__device__ float3 sampleUniformSphere(PcgRng& rng)
{
    float z = 1.0f - 2.0f * rng.nextFloat();
    float r = sqrtf(fmaxf(0.0f, 1.0f - z * z));
    float phi = 2.0f * kPi * rng.nextFloat();
    float s, c;
    sincosf(phi, &s, &c);
    return make_float3(r * c, z, r * s);
}

__device__ float3 sampleSunDir(PcgRng& rng)
{
    // Stratified sun elevation in [-5 deg, 90 deg]
    float uStrat = rng.nextFloat();
    float elevDeg;
    if (uStrat < 0.25f) {
        elevDeg = -5.0f + 17.0f * rng.nextFloat(); // [-5, 12] deg: twilight / golden hour
    } else if (uStrat < 0.75f) {
        elevDeg = 12.0f + 48.0f * rng.nextFloat(); // [12, 60] deg: daytime
    } else {
        elevDeg = 60.0f + 30.0f * rng.nextFloat(); // [60, 90] deg: high sun / zenith
    }
    float elevRad = elevDeg * (kPi / 180.0f);
    float sinE, cosE;
    sincosf(elevRad, &sinE, &cosE);
    float az = 2.0f * kPi * rng.nextFloat();
    float sinA, cosA;
    sincosf(az, &sinA, &cosA);
    return normalize3(make_float3(cosE * cosA, sinE, cosE * sinA));
}

__device__ float3 sampleViewDir(float3 sunDir, PcgRng& rng)
{
    // 70% full uniform sphere, 30% forward-cone enriched around sunDir for crisp silver-lining
    if (rng.nextFloat() < 0.30f) {
        float g = rng.nextFloat() < 0.5f ? 0.85f : 0.60f;
        float mu = sampleHgCosTheta(g, rng.nextFloat());
        float sinT = sqrtf(fmaxf(0.0f, 1.0f - mu * mu));
        float phi = 2.0f * kPi * rng.nextFloat();
        float s, c;
        sincosf(phi, &s, &c);
        float3 t, b;
        buildOnb(sunDir, t, b);
        return normalize3(t * (sinT * c) + b * (sinT * s) + sunDir * mu);
    }
    return sampleUniformSphere(rng);
}

__device__ bool sampleOccupiedPosition(
    cudaTextureObject_t volTex, const float* __restrict__ majorant, const CloudSceneDesc& sc,
    PcgRng& rng, float3& outPosKm, float& outSigmaPerKm)
{
    float minSigma = fmaxf(sc.sigmaPeakPerKm * 1e-4f, 1e-5f);
    float mode = rng.nextFloat();

    if (mode < 0.30f && sc.uniformSlabDensity <= 0.0f) {
        // Boundary / surface-biased stratum: cast a ray from outside into cloud and sample
        // near the outer optically-active shell (tau in [0.05, 4.0]) where camera visibility peaks!
        for (int attempt = 0; attempt < 24; ++attempt) {
            float3 rayDir = sampleUniformSphere(rng);
            float3 startPos;
            if (sc.isVoxel) {
                // Start on an outside face targeting interior
                float3 target = make_float3(
                    (0.2f + 0.6f * rng.nextFloat()) * sc.sizeKmX,
                    (0.2f + 0.6f * rng.nextFloat()) * sc.sizeKmY,
                    (0.2f + 0.6f * rng.nextFloat()) * sc.sizeKmZ);
                float tBack = computeExitDistKm(sc, target, make_float3(-rayDir.x, -rayDir.y, -rayDir.z), 50.0f);
                startPos = target - rayDir * fmaxf(0.0f, tBack - 1e-4f);
            } else {
                // Enter from cloud top or base (or oblique side)
                bool fromTop = rng.nextFloat() < 0.55f;
                float sy = fromTop ? (sc.sizeKmY - 1e-4f) : 1e-4f;
                rayDir.y = fromTop ? -fabsf(rayDir.y) - 0.08f : fabsf(rayDir.y) + 0.08f;
                rayDir = normalize3(rayDir);
                startPos = make_float3(rng.nextFloat() * sc.sizeKmX, sy, rng.nextFloat() * sc.sizeKmZ);
            }
            float3 hitPos;
            if (ddaDeltaTrack(volTex, majorant, sc, startPos, rayDir, 15.0f, rng, hitPos)) {
                float sig = sampleSigmaTPerKm(volTex, sc, hitPos);
                if (sig > minSigma) {
                    outPosKm = hitPos;
                    outSigmaPerKm = sig;
                    return true;
                }
            }
        }
    }

    bool preferWispy = (mode >= 0.80f) && (sc.uniformSlabDensity <= 0.0f);
    for (int attempt = 0; attempt < 256; ++attempt) {
        float3 p = make_float3(
            rng.nextFloat() * sc.sizeKmX,
            (0.02f + 0.96f * rng.nextFloat()) * sc.sizeKmY,
            rng.nextFloat() * sc.sizeKmZ);
        float sig = sampleSigmaTPerKm(volTex, sc, p);
        if (sig > minSigma) {
            if (preferWispy && sig > 0.25f * sc.sigmaPeakPerKm && attempt < 180) {
                continue;
            }
            outPosKm = p;
            outSigmaPerKm = sig;
            return true;
        }
    }
    return false;
}

__global__ void traceCloudQueriesKernel(
    cudaTextureObject_t volTex,
    const float* __restrict__ majorant,
    CloudSceneDesc sc,
    uint32_t numQueries,
    uint32_t pathsPerQuery,
    uint32_t sampleOffsetSeed,
    float omega0Override,
    int rrStartOverride,
    int maxBouncesOverride,
    CloudSampleRecord* __restrict__ outRecords,
    float* __restrict__ outSplitHalfDiffSq) // optional diagnostic array (may be nullptr)
{
    uint32_t qid = blockIdx.x * blockDim.x + threadIdx.x;
    if (qid >= numQueries) {
        return;
    }

    PcgRng rng;
    rng.init(static_cast<uint64_t>(sc.seed) * 1000003ULL + static_cast<uint64_t>(qid) * 9176ULL + 1337ULL,
        static_cast<uint64_t>(sampleOffsetSeed + qid + 1u));

    float3 posKm;
    float sigmaPerKm = 0.0f;
    if (!sampleOccupiedPosition(volTex, majorant, sc, rng, posKm, sigmaPerKm)) {
        // Fallback: center of volume
        posKm = make_float3(0.5f * sc.sizeKmX, 0.5f * sc.sizeKmY, 0.5f * sc.sizeKmZ);
        sigmaPerKm = fmaxf(sampleSigmaTPerKm(volTex, sc, posKm), 1e-4f);
    }

    float3 sunDir = sampleSunDir(rng);
    float3 viewDir = sampleViewDir(sunDir, rng);

    // Compute exact deterministic features matching evncs_design_contract.md Section 2.1
    float h = saturatef(posKm.y / sc.sizeKmY);

    float nearLimitKm;
    if (sc.isVoxel) {
        float voxelSunExit = computeExitDistKm(sc, posKm, sunDir, kCloudShadowLengthKm);
        nearLimitKm = 0.20f * voxelSunExit; // First 2 of 10 uniform taps in voxel mode
    } else {
        // Default 10 quadratic taps over 15 km => (2/10)^2 * 15 = 0.60 km.
        // Slightly vary across {8, 10, 12} taps on 15% of queries for setting robustness.
        float uTap = rng.nextFloat();
        if (uTap < 0.075f) {
            nearLimitKm = 15.0f * (2.0f / 8.0f) * (2.0f / 8.0f);  // 0.9375 km
        } else if (uTap < 0.15f) {
            nearLimitKm = 15.0f * (2.0f / 12.0f) * (2.0f / 12.0f); // 0.4167 km
        } else {
            nearLimitKm = kShellNearShadowLengthKm; // 0.60 km (exact 10-tap runtime default)
        }
    }

    float tauSun = 0.0f, tauNear = 0.0f;
    integrateRayOpticalDepth(volTex, sc, posKm, sunDir, kCloudShadowLengthKm, nearLimitKm, 160, tauSun, tauNear);
    float tauUp = integrateVerticalOpticalDepth(volTex, sc, posKm, +1.0f, 96);
    float tauDown = integrateVerticalOpticalDepth(volTex, sc, posKm, -1.0f, 96);
    float chordKm = computeChordKm(sc, posKm, viewDir);

    float cloudThicknessMeters = sc.sizeKmY * 1000.0f;
    float sigmaTPerMeter = sigmaPerKm * 0.001f;

    // Sample segmentMeters matching Metallic runtime step distributions
    float segmentMeters;
    if (sc.isVoxel) {
        segmentMeters = 12.0f + 52.0f * rng.nextFloat(); // 12..64 m (16m base + 1x..3x adaptive merge)
    } else {
        float stepCount = fmaxf(2.0f, 96.0f * saturatef(chordKm / 15.0f));
        float baseStep = (fmaxf(chordKm, 0.1f) * 1000.0f) / stepCount;
        float jitter = expf((rng.nextFloat() * 2.0f - 1.0f) * 0.65f);
        segmentMeters = clampf(baseStep * jitter, 12.0f, 600.0f);
    }

    float mu = clampf(dot3(viewDir, sunDir), -1.0f, 1.0f);
    float sinSunElev = clampf(sunDir.y, -0.1f, 1.0f);
    float sinViewElev = clampf(viewDir.y, -1.0f, 1.0f);

    float3 vH = make_float3(viewDir.x, 0.0f, viewDir.z);
    float3 lH = make_float3(sunDir.x, 0.0f, sunDir.z);
    float vH2 = dot3(vH, vH);
    float lH2 = dot3(lH, lH);
    float cosRelAzimuth = 0.0f;
    if (vH2 > 1e-6f && lH2 > 1e-6f) {
        cosRelAzimuth = clampf(dot3(vH, lH) * rsqrtf(vH2 * lH2), -1.0f, 1.0f);
    }

    // Trace unbiased 128-bounce Monte Carlo paths (accumulated in double for precision)
    double sumPhiMsEven = 0.0, sumPhiMsOdd = 0.0;
    double sumPsiZenith = 0.0;
    double sumPsiHorizon = 0.0;
    double sumPsiGround = 0.0;

    float omega0 = omega0Override;
    int rrStart = rrStartOverride;
    int maxBounces = maxBouncesOverride;
    float mcMaxSegKm = sc.isVoxel ? 50.0f : 30.0f;

    for (uint32_t pIdx = 0; pIdx < pathsPerQuery; ++pIdx) {
        float3 curPos = posKm;
        // Reverse path direction at x0: sampled around viewDir with exact 3-lobe phase
        float3 curDir = sampleCloudPhaseDir(viewDir, rng);
        float beta = omega0;
        double pathPhiMs = 0.0;

        for (int bounce = 1; bounce <= maxBounces; ++bounce) {
            float3 hitPos;
            bool collided = ddaDeltaTrack(volTex, majorant, sc, curPos, curDir, mcMaxSegKm, rng, hitPos);
            if (!collided) {
                // Path escaped cloud domain -> environment transfer (1..128 bounces!)
                if (curDir.y >= 0.0f) {
                    sumPsiZenith += static_cast<double>(beta * curDir.y);
                    sumPsiHorizon += static_cast<double>(beta * (1.0f - curDir.y));
                } else {
                    sumPsiGround += static_cast<double>(beta);
                }
                break;
            }

            // Real collision at scattering order k = bounce + 1 >= 2
            // Next-Event Estimation (NEE) for solar multi-scattering
            float sunTrans = ddaRatioTrackTransmittance(
                volTex, majorant, sc, hitPos, sunDir, kCloudShadowLengthKm, rng);
            if (sunTrans > 0.0f) {
                float phaseVal = evalCloudPhase(dot3(curDir, sunDir));
                pathPhiMs += static_cast<double>(beta * omega0 * phaseVal * sunTrans);
            }

            // Scatter into next bounce
            if (bounce == maxBounces) {
                break;
            }
            if (bounce < rrStart) {
                // Deterministic albedo decay for low-order bounces (zero absorption variance)
                beta *= omega0;
            } else {
                // Exact physical droplet absorption Russian roulette (q = omega0):
                // keeps beta <= omega0^rrStart forever -> ZERO weight blow-up,
                // ZERO RR fireflies, and deterministic white-furnace psiSum <= 0.999!
                if (rng.nextFloat() >= omega0) {
                    break;
                }
            }
            curPos = hitPos;
            curDir = sampleCloudPhaseDir(curDir, rng);
        }

        if ((pIdx & 1u) == 0u) {
            sumPhiMsEven += pathPhiMs;
        } else {
            sumPhiMsOdd += pathPhiMs;
        }
    }

    double invPaths = 1.0 / static_cast<double>(pathsPerQuery);
    float gtPhiMs = static_cast<float>((sumPhiMsEven + sumPhiMsOdd) * invPaths);
    float gtVNear = expf(-fmaxf(tauNear, 0.0f));
    float gtPsiZenith = static_cast<float>(sumPsiZenith * invPaths);
    float gtPsiHorizon = static_cast<float>(sumPsiHorizon * invPaths);
    float gtPsiGround = static_cast<float>(sumPsiGround * invPaths);
    float gtPhiSs = omega0 * expf(-fmaxf(tauSun, 0.0f)) * evalCloudPhase(mu);

    if (outSplitHalfDiffSq != nullptr && pathsPerQuery >= 2u) {
        double halfN = static_cast<double>(pathsPerQuery / 2u);
        float mEven = static_cast<float>(sumPhiMsEven / halfN);
        float mOdd = static_cast<float>(sumPhiMsOdd / halfN);
        float dLog = log1pf(fmaxf(mEven, 0.0f)) - log1pf(fmaxf(mOdd, 0.0f));
        // Var(mean of N) = 0.25 * E[(half1 - half2)^2]
        outSplitHalfDiffSq[qid] = 0.25f * dLog * dLog;
    }

    CloudSampleRecord rec;
    rec.features[0]  = h;
    rec.features[1]  = fminf(logf(1.0f + fmaxf(tauSun, 0.0f)) / 6.0f, 1.5f);
    rec.features[2]  = 1.0f - expf(-fmaxf(tauSun, 0.0f));
    rec.features[3]  = 1.0f - expf(-fmaxf(tauNear, 0.0f));
    rec.features[4]  = fminf(logf(1.0f + fmaxf(tauUp, 0.0f)) / 5.0f, 1.5f);
    rec.features[5]  = 1.0f - expf(-fmaxf(tauUp, 0.0f));
    rec.features[6]  = fminf(logf(1.0f + fmaxf(tauDown, 0.0f)) / 5.0f, 1.5f);
    rec.features[7]  = 1.0f - expf(-fmaxf(tauDown, 0.0f));
    rec.features[8]  = fminf(logf(1.0f + fmaxf(chordKm, 0.0f)) / 4.0f, 1.5f);
    rec.features[9]  = fminf(logf(1.0f + fmaxf(sigmaTPerMeter * cloudThicknessMeters, 0.0f)) / 6.0f, 1.5f);
    rec.features[10] = mu;
    rec.features[11] = powf(fmaxf(mu, 0.0f), 4.0f);
    rec.features[12] = sinSunElev;
    rec.features[13] = sinViewElev;
    rec.features[14] = cosRelAzimuth;
    rec.features[15] = 1.0f - expf(-fmaxf(sigmaTPerMeter * segmentMeters, 0.0f));

    rec.targets[0] = fmaxf(gtPhiMs, 0.0f);
    rec.targets[1] = saturatef(gtVNear);
    rec.targets[2] = fmaxf(gtPsiZenith, 0.0f);
    rec.targets[3] = fmaxf(gtPsiHorizon, 0.0f);
    rec.targets[4] = fmaxf(gtPsiGround, 0.0f);
    rec.targets[5] = fmaxf(gtPhiSs, 0.0f);

    rec.sceneId = sc.sceneId;
    rec.archetype = sc.archetype;
    outRecords[qid] = rec;
}

// ---------------------------------------------------------------------------
// Host Scene Builder & Execution Harness
// ---------------------------------------------------------------------------

static float hostRand01(uint64_t& state)
{
    state = state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<float>((state >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

static float hostLogUniform(uint64_t& state, float lo, float hi)
{
    return expf(logf(lo) + (logf(hi) - logf(lo)) * hostRand01(state));
}

static void buildSceneCatalog(CloudSceneDesc* scenes, uint32_t sceneCount, uint64_t masterSeed)
{
    uint64_t rng = masterSeed;

    for (uint32_t i = 0; i < sceneCount; ++i) {
        CloudSceneDesc sc{};
        sc.sceneId = i;
        sc.archetype = i % 6u;
        sc.isVoxel = (sc.archetype == 5u) ? 1u : 0u;
        sc.seed = 1000u + i * 7919u + static_cast<uint32_t>(masterSeed & 0xFFFFu);
        sc.uniformSlabDensity = 0.0f;

        float tauH = 10.0f; // target peak sigma_t * H
        switch (sc.archetype) {
            case 0: // Fair-weather broken cumulus
                sc.sizeKmX = 12.0f + 10.0f * hostRand01(rng);
                sc.sizeKmZ = sc.sizeKmX;
                sc.sizeKmY = 1.4f + 1.8f * hostRand01(rng);
                tauH = hostLogUniform(rng, 8.0f, 65.0f);
                sc.coverage = 0.25f + 0.30f * hostRand01(rng);
                sc.erosionStrength = 0.25f + 0.25f * hostRand01(rng);
                sc.baseHeight = 0.05f + 0.06f * hostRand01(rng);
                sc.topHeight = 0.68f + 0.24f * hostRand01(rng);
                sc.anvilStrength = 0.0f;
                sc.warpStrength = 0.04f + 0.05f * hostRand01(rng);
                break;
            case 1: // Towering cumulus / cumulonimbus anvils
                sc.sizeKmX = 14.0f + 10.0f * hostRand01(rng);
                sc.sizeKmZ = sc.sizeKmX;
                sc.sizeKmY = 2.5f + 2.5f * hostRand01(rng);
                tauH = hostLogUniform(rng, 35.0f, 200.0f);
                sc.coverage = 0.30f + 0.35f * hostRand01(rng);
                sc.erosionStrength = 0.20f + 0.22f * hostRand01(rng);
                sc.baseHeight = 0.04f + 0.05f * hostRand01(rng);
                sc.topHeight = 0.88f + 0.08f * hostRand01(rng);
                sc.anvilStrength = 0.45f + 0.55f * hostRand01(rng);
                sc.warpStrength = 0.04f + 0.06f * hostRand01(rng);
                break;
            case 2: // Stratocumulus / cellular decks
                sc.sizeKmX = 10.0f + 10.0f * hostRand01(rng);
                sc.sizeKmZ = sc.sizeKmX;
                sc.sizeKmY = 0.8f + 1.5f * hostRand01(rng);
                tauH = hostLogUniform(rng, 5.0f, 55.0f);
                sc.coverage = 0.52f + 0.33f * hostRand01(rng);
                sc.erosionStrength = 0.20f + 0.25f * hostRand01(rng);
                sc.baseHeight = 0.06f + 0.08f * hostRand01(rng);
                sc.topHeight = 0.72f + 0.22f * hostRand01(rng);
                sc.anvilStrength = 0.0f;
                sc.warpStrength = 0.03f + 0.05f * hostRand01(rng);
                break;
            case 3: // Thin wispy cumulus / altocumulus / translucent edges
                sc.sizeKmX = 12.0f + 12.0f * hostRand01(rng);
                sc.sizeKmZ = sc.sizeKmX;
                sc.sizeKmY = 0.6f + 1.8f * hostRand01(rng);
                tauH = hostLogUniform(rng, 0.2f, 6.0f);
                sc.coverage = 0.22f + 0.48f * hostRand01(rng);
                sc.erosionStrength = 0.35f + 0.30f * hostRand01(rng);
                sc.baseHeight = 0.08f + 0.12f * hostRand01(rng);
                sc.topHeight = 0.62f + 0.30f * hostRand01(rng);
                sc.anvilStrength = 0.0f;
                sc.warpStrength = 0.08f + 0.08f * hostRand01(rng);
                break;
            case 4: // Thick overcast & heterogeneous stratus slabs
                sc.sizeKmX = 14.0f + 10.0f * hostRand01(rng);
                sc.sizeKmZ = sc.sizeKmX;
                sc.sizeKmY = 1.0f + 2.5f * hostRand01(rng);
                tauH = hostLogUniform(rng, 10.0f, 200.0f);
                sc.coverage = 0.82f + 0.18f * hostRand01(rng);
                sc.erosionStrength = 0.10f + 0.15f * hostRand01(rng);
                sc.baseHeight = 0.04f + 0.05f * hostRand01(rng);
                sc.topHeight = 0.85f + 0.11f * hostRand01(rng);
                sc.anvilStrength = 0.0f;
                sc.warpStrength = 0.03f + 0.04f * hostRand01(rng);
                break;
            default: // Archetype 5: Isolated 3D Voxel Cloud Hero Billows
                sc.sizeKmX = 1.6f + 3.4f * hostRand01(rng);
                sc.sizeKmZ = 1.6f + 3.4f * hostRand01(rng);
                sc.sizeKmY = 1.0f + 2.5f * hostRand01(rng);
                tauH = hostLogUniform(rng, 2.0f, 120.0f);
                sc.coverage = 0.50f;
                sc.erosionStrength = 0.22f + 0.22f * hostRand01(rng);
                sc.baseHeight = 0.08f;
                sc.topHeight = 0.92f;
                sc.anvilStrength = 0.0f;
                sc.warpStrength = 0.04f + 0.05f * hostRand01(rng);
                break;
        }
        sc.sigmaPeakPerKm = tauH / sc.sizeKmY;
        scenes[i] = sc;
    }
}

struct GpuVolumeResources {
    float* dVolume = nullptr;
    float* dMajorant = nullptr;
    float* hVolumeScratch = nullptr;
    cudaArray_t cuArray = nullptr;
    cudaTextureObject_t texShell = 0;
    cudaTextureObject_t texVoxel = 0;

    void allocate()
    {
        size_t volCount = static_cast<size_t>(kVolX) * kVolY * kVolZ;
        CUDA_CHECK(cudaMalloc(&dVolume, volCount * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&dMajorant, static_cast<size_t>(kGridX) * kGridY * kGridZ * sizeof(float)));
        hVolumeScratch = static_cast<float*>(std::malloc(volCount * sizeof(float)));

        cudaChannelFormatDesc chDesc = cudaCreateChannelDesc<float>();
        cudaExtent extent = make_cudaExtent(kVolX, kVolY, kVolZ);
        CUDA_CHECK(cudaMalloc3DArray(&cuArray, &chDesc, extent));

        cudaResourceDesc resDesc{};
        resDesc.resType = cudaResourceTypeArray;
        resDesc.res.array.array = cuArray;

        cudaTextureDesc texDesc{};
        texDesc.normalizedCoords = 1;
        texDesc.filterMode = cudaFilterModeLinear;
        texDesc.readMode = cudaReadModeElementType;

        // Shell texture: periodic wrap on X/Z, clamp on Y
        texDesc.addressMode[0] = cudaAddressModeWrap;
        texDesc.addressMode[1] = cudaAddressModeClamp;
        texDesc.addressMode[2] = cudaAddressModeWrap;
        CUDA_CHECK(cudaCreateTextureObject(&texShell, &resDesc, &texDesc, nullptr));

        // Voxel texture: clamp on all 3 axes
        texDesc.addressMode[0] = cudaAddressModeClamp;
        texDesc.addressMode[1] = cudaAddressModeClamp;
        texDesc.addressMode[2] = cudaAddressModeClamp;
        CUDA_CHECK(cudaCreateTextureObject(&texVoxel, &resDesc, &texDesc, nullptr));
    }

    void normalizeProceduralVolume(const CloudSceneDesc& sc)
    {
        if (sc.uniformSlabDensity > 0.0f) {
            return;
        }
        size_t volCount = static_cast<size_t>(kVolX) * kVolY * kVolZ;
        CUDA_CHECK(cudaMemcpy(hVolumeScratch, dVolume, volCount * sizeof(float), cudaMemcpyDeviceToHost));
        float maxD = 0.0f;
        for (size_t i = 0; i < volCount; ++i) {
            if (hVolumeScratch[i] > maxD) {
                maxD = hVolumeScratch[i];
            }
        }
        if (maxD > 1e-5f) {
            // Normalize peak density to 1.0 so sigmaPeakPerKm * sizeKmY matches exact target tauH!
            float invMax = 1.0f / maxD;
            normalizeCloudVolumeKernel<<<static_cast<unsigned>((volCount + 255) / 256), 256>>>(dVolume, invMax);
        }
    }

    void uploadVolumeToArray()
    {
        cudaMemcpy3DParms p{};
        p.srcPtr = make_cudaPitchedPtr(dVolume, kVolX * sizeof(float), kVolX, kVolY);
        p.dstArray = cuArray;
        p.extent = make_cudaExtent(kVolX, kVolY, kVolZ);
        p.kind = cudaMemcpyDeviceToDevice;
        CUDA_CHECK(cudaMemcpy3D(&p));
    }

    void release()
    {
        if (texShell) { cudaDestroyTextureObject(texShell); }
        if (texVoxel) { cudaDestroyTextureObject(texVoxel); }
        if (cuArray) { cudaFreeArray(cuArray); }
        if (dVolume) { cudaFree(dVolume); }
        if (dMajorant) { cudaFree(dMajorant); }
        if (hVolumeScratch) { std::free(hVolumeScratch); hVolumeScratch = nullptr; }
    }
};

static void runSelfTest(GpuVolumeResources& res)
{
    std::printf("[SelfTest] Running unbiased white-furnace & analytical physics verification...\n");
    const uint32_t kTestQueries = 4096;
    const uint32_t kTestPaths = 512;

    CloudSampleRecord* dRecs = nullptr;
    CUDA_CHECK(cudaMalloc(&dRecs, kTestQueries * sizeof(CloudSampleRecord)));
    CloudSampleRecord* hRecs = static_cast<CloudSampleRecord*>(
        std::malloc(kTestQueries * sizeof(CloudSampleRecord)));

    dim3 volBlk(8, 4, 8);
    dim3 volGrd((kVolX + 7) / 8, (kVolY + 3) / 4, (kVolZ + 7) / 8);
    dim3 majBlk(8, 4, 8);
    dim3 majGrd((kGridX + 7) / 8, (kGridY + 3) / 4, (kGridZ + 7) / 8);

    // Test 1: Pure white furnace (omega0 = 1.0, uniform slab tau = 4.0, no RR) -> psiSum == 1.000
    {
        CloudSceneDesc sc{};
        sc.sceneId = 0;
        sc.archetype = 4;
        sc.isVoxel = 0;
        sc.seed = 42;
        sc.sizeKmX = 20.0f;
        sc.sizeKmY = 2.0f;
        sc.sizeKmZ = 20.0f;
        sc.sigmaPeakPerKm = 2.0f; // tau_H = 4.0
        sc.uniformSlabDensity = 1.0f;

        generateCloudVolumeKernel<<<volGrd, volBlk>>>(res.dVolume, sc);
        buildMajorantGridKernel<<<majGrd, majBlk>>>(res.dVolume, res.dMajorant, sc.isVoxel);
        res.uploadVolumeToArray();

        traceCloudQueriesKernel<<<(kTestQueries + 127) / 128, 128>>>(
            res.texShell, res.dMajorant, sc, kTestQueries, kTestPaths, 1u,
            1.0f, 1024, 256, dRecs, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hRecs, dRecs, kTestQueries * sizeof(CloudSampleRecord), cudaMemcpyDeviceToHost));

        double sumPsi = 0.0, sumPhi = 0.0;
        for (uint32_t i = 0; i < kTestQueries; ++i) {
            const CloudSampleRecord& r = hRecs[i];
            sumPsi += r.targets[2] + r.targets[3] + r.targets[4];
            sumPhi += r.targets[0];
        }
        double meanPsi = sumPsi / kTestQueries;
        double meanPhi = sumPhi / kTestQueries;
        std::printf("[SelfTest] 1. White-furnace (omega0=1.0, tau=4.0): mean(psiSum)=%.6f (expect ~1.0000), mean(phi_ms)=%.4f\n",
            meanPsi, meanPhi);
        if (std::fabs(meanPsi - 1.0) > 0.01) {
            std::fprintf(stderr, "[SelfTest] FAIL: White-furnace invariant violated!\n");
            std::exit(2);
        }
    }

    // Test 2: Physical omega0 = 0.999, thick slab tau = 20.0 with standard RR (bounce 16, max 128)
    {
        CloudSceneDesc sc{};
        sc.sceneId = 1;
        sc.archetype = 4;
        sc.isVoxel = 0;
        sc.seed = 99;
        sc.sizeKmX = 20.0f;
        sc.sizeKmY = 2.0f;
        sc.sizeKmZ = 20.0f;
        sc.sigmaPeakPerKm = 10.0f; // tau_H = 20.0
        sc.uniformSlabDensity = 1.0f;

        generateCloudVolumeKernel<<<volGrd, volBlk>>>(res.dVolume, sc);
        buildMajorantGridKernel<<<majGrd, majBlk>>>(res.dVolume, res.dMajorant, sc.isVoxel);
        res.uploadVolumeToArray();

        traceCloudQueriesKernel<<<(kTestQueries + 127) / 128, 128>>>(
            res.texShell, res.dMajorant, sc, kTestQueries, kTestPaths, 2u,
            kOmega0, kRrStartBounce, kMaxBounces, dRecs, nullptr);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(hRecs, dRecs, kTestQueries * sizeof(CloudSampleRecord), cudaMemcpyDeviceToHost));

        double sumPsi = 0.0, sumFwdPhi = 0.0, sumBackPhi = 0.0;
        int nFwd = 0, nBack = 0;
        for (uint32_t i = 0; i < kTestQueries; ++i) {
            const CloudSampleRecord& r = hRecs[i];
            sumPsi += r.targets[2] + r.targets[3] + r.targets[4];
            if (r.features[10] > 0.8f) {
                sumFwdPhi += r.targets[0];
                ++nFwd;
            } else if (r.features[10] < -0.2f) {
                sumBackPhi += r.targets[0];
                ++nBack;
            }
        }
        double meanPsi = sumPsi / kTestQueries;
        double meanFwd = nFwd > 0 ? sumFwdPhi / nFwd : 0.0;
        double meanBack = nBack > 0 ? sumBackPhi / nBack : 0.0;
        std::printf("[SelfTest] 2. Physical slab (omega0=0.999, tau=20.0): mean(psiSum)=%.5f (<=0.999), fwdPhiMs=%.4f vs backPhiMs=%.4f\n",
            meanPsi, meanFwd, meanBack);
        if (meanPsi > 1.005 || meanPsi < 0.85 || meanFwd <= meanBack) {
            std::fprintf(stderr, "[SelfTest] FAIL: Physical slab sanity check failed!\n");
            std::exit(2);
        }
    }

    std::free(hRecs);
    CUDA_CHECK(cudaFree(dRecs));
    std::printf("[SelfTest] PASSED!\n");
}

int main(int argc, char** argv)
{
    const char* outPath = "evncs_dataset.bin";
    uint32_t sceneCount = 48;
    uint32_t queriesPerScene = 12800; // 48 * 12800 = 614,400 samples!
    uint32_t pathsPerQuery = 512;
    uint64_t masterSeed = 20260417ULL;
    bool selfTestOnly = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            outPath = argv[++i];
        } else if (std::strcmp(argv[i], "--scenes") == 0 && i + 1 < argc) {
            sceneCount = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--queries-per-scene") == 0 && i + 1 < argc) {
            queriesPerScene = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--paths") == 0 && i + 1 < argc) {
            pathsPerQuery = static_cast<uint32_t>(std::atoi(argv[++i]));
        } else if (std::strcmp(argv[i], "--seed") == 0 && i + 1 < argc) {
            masterSeed = static_cast<uint64_t>(std::strtoull(argv[++i], nullptr, 10));
        } else if (std::strcmp(argv[i], "--selftest-only") == 0) {
            selfTestOnly = true;
        }
    }

    int devCount = 0;
    CUDA_CHECK(cudaGetDeviceCount(&devCount));
    if (devCount <= 0) {
        std::fprintf(stderr, "No CUDA GPU detected.\n");
        return 1;
    }
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("[EVNCS-MC] GPU: %s (SM %d.%d, %d SMs, %.1f GiB VRAM)\n",
        prop.name, prop.major, prop.minor, prop.multiProcessorCount,
        static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

    GpuVolumeResources res;
    res.allocate();

    runSelfTest(res);
    if (selfTestOnly) {
        res.release();
        return 0;
    }

    uint32_t totalSamples = sceneCount * queriesPerScene;
    std::printf("[EVNCS-MC] Generating %u samples (%u scenes x %u queries x %u paths/query, up to %d bounces)...\n",
        totalSamples, sceneCount, queriesPerScene, pathsPerQuery, kMaxBounces);

    CloudSceneDesc* scenes = static_cast<CloudSceneDesc*>(
        std::malloc(sceneCount * sizeof(CloudSceneDesc)));
    buildSceneCatalog(scenes, sceneCount, masterSeed);

    CloudSampleRecord* dRecords = nullptr;
    float* dSplitVar = nullptr;
    CUDA_CHECK(cudaMalloc(&dRecords, static_cast<size_t>(queriesPerScene) * sizeof(CloudSampleRecord)));
    CUDA_CHECK(cudaMalloc(&dSplitVar, static_cast<size_t>(queriesPerScene) * sizeof(float)));

    CloudSampleRecord* hSceneRecs = static_cast<CloudSampleRecord*>(
        std::malloc(static_cast<size_t>(queriesPerScene) * sizeof(CloudSampleRecord)));
    float* hSplitVar = static_cast<float*>(
        std::malloc(static_cast<size_t>(queriesPerScene) * sizeof(float)));

    FILE* fp = std::fopen(outPath, "wb");
    if (!fp) {
        std::fprintf(stderr, "Failed to open output file: %s\n", outPath);
        return 1;
    }
    CloudDatasetHeader hdr{};
    hdr.magic = kDatasetMagic;
    hdr.version = kDatasetVersion;
    hdr.numSamples = totalSamples;
    hdr.featureDim = kFeatureDim;
    hdr.targetDim = kTargetDim;
    hdr.pathsPerQuery = pathsPerQuery;
    hdr.sceneCount = sceneCount;
    hdr.reserved = 0u;
    std::fwrite(&hdr, sizeof(hdr), 1, fp);

    dim3 volBlk(8, 4, 8);
    dim3 volGrd((kVolX + 7) / 8, (kVolY + 3) / 4, (kVolZ + 7) / 8);
    dim3 majBlk(8, 4, 8);
    dim3 majGrd((kGridX + 7) / 8, (kGridY + 3) / 4, (kGridZ + 7) / 8);

    cudaEvent_t evStart, evStop;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));
    CUDA_CHECK(cudaEventRecord(evStart));

    // Global dataset sanity accumulators
    double sumPhiMs = 0.0, sumPhiSs = 0.0, sumVNear = 0.0;
    double sumPsiZ = 0.0, sumPsiH = 0.0, sumPsiG = 0.0, sumPsiTotal = 0.0;
    double sumFwdPhiMs = 0.0, sumBackPhiMs = 0.0;
    double sumLogVar = 0.0;
    uint64_t nFwd = 0, nBack = 0, nNonFinite = 0, nNeg = 0, nPsiOver105 = 0;
    float maxPhiMs = 0.0f, maxPsiTotal = 0.0f;

    for (uint32_t s = 0; s < sceneCount; ++s) {
        const CloudSceneDesc& sc = scenes[s];
        generateCloudVolumeKernel<<<volGrd, volBlk>>>(res.dVolume, sc);
        res.normalizeProceduralVolume(sc);
        buildMajorantGridKernel<<<majGrd, majBlk>>>(res.dVolume, res.dMajorant, sc.isVoxel);
        res.uploadVolumeToArray();

        cudaTextureObject_t tex = sc.isVoxel ? res.texVoxel : res.texShell;
        traceCloudQueriesKernel<<<(queriesPerScene + 127) / 128, 128>>>(
            tex, res.dMajorant, sc, queriesPerScene, pathsPerQuery,
            s * queriesPerScene, kOmega0, kRrStartBounce, kMaxBounces,
            dRecords, dSplitVar);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaMemcpy(hSceneRecs, dRecords,
            static_cast<size_t>(queriesPerScene) * sizeof(CloudSampleRecord), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(hSplitVar, dSplitVar,
            static_cast<size_t>(queriesPerScene) * sizeof(float), cudaMemcpyDeviceToHost));

        std::fwrite(hSceneRecs, sizeof(CloudSampleRecord), queriesPerScene, fp);

        double scenePsi = 0.0, scenePhi = 0.0;
        for (uint32_t i = 0; i < queriesPerScene; ++i) {
            const CloudSampleRecord& r = hSceneRecs[i];
            for (uint32_t f = 0; f < kFeatureDim; ++f) {
                if (!std::isfinite(r.features[f])) { ++nNonFinite; }
            }
            for (uint32_t t = 0; t < kTargetDim; ++t) {
                if (!std::isfinite(r.targets[t])) { ++nNonFinite; }
                if (r.targets[t] < 0.0f) { ++nNeg; }
            }
            float phiMs = r.targets[0];
            float vNear = r.targets[1];
            float psiZ = r.targets[2];
            float psiH = r.targets[3];
            float psiG = r.targets[4];
            float phiSs = r.targets[5];
            float psiTot = psiZ + psiH + psiG;

            sumPhiMs += phiMs;
            sumVNear += vNear;
            sumPsiZ += psiZ;
            sumPsiH += psiH;
            sumPsiG += psiG;
            sumPsiTotal += psiTot;
            sumPhiSs += phiSs;
            sumLogVar += hSplitVar[i];
            scenePsi += psiTot;
            scenePhi += phiMs;

            maxPhiMs = phiMs > maxPhiMs ? phiMs : maxPhiMs;
            maxPsiTotal = psiTot > maxPsiTotal ? psiTot : maxPsiTotal;
            if (psiTot > 1.05f) { ++nPsiOver105; }
            if (r.features[10] > 0.85f) { sumFwdPhiMs += phiMs; ++nFwd; }
            if (r.features[10] < -0.20f) { sumBackPhiMs += phiMs; ++nBack; }
        }

        if ((s + 1u) % 6u == 0u || s + 1u == sceneCount) {
            std::printf("  [%2u/%2u] arch=%u %s tauPeak=%.1f meanPhiMs=%.4f meanPsiSum=%.4f\n",
                s + 1u, sceneCount, sc.archetype, sc.isVoxel ? "voxel" : "shell",
                sc.sigmaPeakPerKm * sc.sizeKmY,
                scenePhi / queriesPerScene, scenePsi / queriesPerScene);
            std::fflush(stdout);
        }
    }

    CUDA_CHECK(cudaEventRecord(evStop));
    CUDA_CHECK(cudaEventSynchronize(evStop));
    float elapsedMs = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsedMs, evStart, evStop));

    std::fflush(fp);
    std::fclose(fp);
    std::free(scenes);
    std::free(hSceneRecs);
    std::free(hSplitVar);

    double invN = 1.0 / static_cast<double>(totalSamples);
    double mcLogRmse = std::sqrt(sumLogVar * invN);
    std::printf("\n[EVNCS-MC] Completed %u samples in %.2f s (%.1f M paths/s)\n",
        totalSamples, elapsedMs * 0.001f,
        (static_cast<double>(totalSamples) * pathsPerQuery) / (elapsedMs * 1000.0));
    std::printf("[EVNCS-MC] Output: %s (%.2f MiB)\n", outPath,
        static_cast<double>(sizeof(CloudDatasetHeader) + static_cast<size_t>(totalSamples) * sizeof(CloudSampleRecord)) / (1024.0 * 1024.0));
    std::printf("[EVNCS-MC] Sanity Summary:\n");
    std::printf("  nonFinite=%llu, negative=%llu, psiSum>1.05=%llu (%.3f%%)\n",
        static_cast<unsigned long long>(nNonFinite),
        static_cast<unsigned long long>(nNeg),
        static_cast<unsigned long long>(nPsiOver105),
        100.0 * static_cast<double>(nPsiOver105) * invN);
    std::printf("  mean(phi_ms)=%.5f, max(phi_ms)=%.4f, mean(phi_ss)=%.5f, mean(v_near)=%.4f\n",
        sumPhiMs * invN, maxPhiMs, sumPhiSs * invN, sumVNear * invN);
    std::printf("  forward_peak(mu>0.85)=%.5f vs back(mu<-0.2)=%.5f (ratio=%.2fx)\n",
        nFwd ? sumFwdPhiMs / nFwd : 0.0, nBack ? sumBackPhiMs / nBack : 0.0,
        (nFwd && nBack && sumBackPhiMs > 0.0) ? (sumFwdPhiMs / nFwd) / (sumBackPhiMs / nBack) : 0.0);
    std::printf("  mean(psi_zenith)=%.4f, mean(psi_horizon)=%.4f, mean(psi_ground)=%.4f\n",
        sumPsiZ * invN, sumPsiH * invN, sumPsiG * invN);
    std::printf("  WHITE-FURNACE mean(psiSum)=%.5f (max=%.4f)\n",
        sumPsiTotal * invN, maxPsiTotal);
    std::printf("  MC noise floor (split-half log1p std err of phi_ms)=%.5f\n", mcLogRmse);

    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));
    CUDA_CHECK(cudaFree(dRecords));
    CUDA_CHECK(cudaFree(dSplitVar));
    res.release();
    return (nNonFinite == 0 && nNeg == 0) ? 0 : 3;
}
