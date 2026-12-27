#include "Runtime/IO/Utf8Path.h"
#include "Runtime/Render/Subsystem/CharacterRigSubsystem.h"

#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Subsystem/GPUSceneSubsystem.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/SceneComponents.h"
#include "Runtime/Scene/SceneDocument.h"

#include <json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>
#include <unordered_set>

namespace metallic::render {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDegToRad = kPi / 180.0f;
constexpr float kRadToDeg = 180.0f / kPi;

float smoothstep01(float edge0, float edge1, float x)
{
    const float denom = std::max(edge1 - edge0, 1e-6f);
    const float u = std::clamp((x - edge0) / denom, 0.0f, 1.0f);
    return u * u * (3.0f - 2.0f * u);
}

float hash01(uint32_t x)
{
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return static_cast<float>(x & 0x00ffffffu) * (1.0f / 16777216.0f);
}

// Natural human blink envelope (fast 65ms close, 28ms dwell, soft 125ms ease-out open; total ~218ms)
float evalBlinkEnvelope(float dt)
{
    constexpr float kCloseDur = 0.065f;
    constexpr float kHoldDur = 0.028f;
    constexpr float kOpenDur = 0.125f;
    if (dt <= 0.0f || dt >= (kCloseDur + kHoldDur + kOpenDur)) {
        return 0.0f;
    }
    if (dt < kCloseDur) {
        const float u = dt / kCloseDur;
        return std::sin(u * (0.5f * kPi));
    }
    if (dt < kCloseDur + kHoldDur) {
        return 1.0f;
    }
    const float u = (dt - kCloseDur - kHoldDur) / kOpenDur;
    const float s = 1.0f - u;
    return s * s * (3.0f - 2.0f * s);
}

// Deterministic irregular natural blink schedule (always wide open at t=0..~2.0s so initial frames never catch mid-blink)
float evalProceduralBlink(float t, float intervalSeconds, bool autoEnabled, float manualTriggerStart)
{
    float pulse = 0.0f;
    if (manualTriggerStart > -50.0f) {
        pulse = std::max(pulse, evalBlinkEnvelope(t - manualTriggerStart));
    }
    if (!autoEnabled || t < 0.0f) {
        return pulse;
    }
    const float baseInt = std::clamp(intervalSeconds, 1.2f, 10.0f);
    const uint32_t cycle = static_cast<uint32_t>(std::floor(t / baseInt));
    const float localT = t - static_cast<float>(cycle) * baseInt;
    // Place blink in the [0.58 .. 0.84] window of each cycle (jittered deterministically per cycle)
    const float startFrac = 0.58f + 0.26f * hash01(cycle * 7919u + 131u);
    const float blinkStart = startFrac * baseInt;
    pulse = std::max(pulse, evalBlinkEnvelope(localT - blinkStart));
    // Natural ~20% probability of a soft double-blink ~260ms after the primary blink
    if (hash01(cycle * 3571u + 977u) < 0.20f) {
        pulse = std::max(pulse, 0.92f * evalBlinkEnvelope(localT - (blinkStart + 0.26f)));
    }
    // Check overlap from previous cycle tail just in case
    if (cycle > 0u) {
        const float prevFrac = 0.58f + 0.26f * hash01((cycle - 1u) * 7919u + 131u);
        const float prevLocal = localT + baseInt;
        const float prevStart = prevFrac * baseInt;
        pulse = std::max(pulse, evalBlinkEnvelope(prevLocal - prevStart));
        if (hash01((cycle - 1u) * 3571u + 977u) < 0.20f) {
            pulse = std::max(pulse, 0.92f * evalBlinkEnvelope(prevLocal - (prevStart + 0.26f)));
        }
    }
    return pulse;
}

// Deterministic fixation + crisp 45ms micro-saccade gaze offset (degrees)
void evalMicroSaccadeDeg(float t, float amplitudeDeg, float& outYawDeg, float& outPitchDeg)
{
    outYawDeg = 0.0f;
    outPitchDeg = 0.0f;
    const float amp = std::clamp(amplitudeDeg, 0.0f, 6.0f);
    if (amp <= 1e-4f || t < 0.0f) {
        return;
    }
    // Non-uniform fixation epochs averaging ~1.35s
    constexpr float kEpoch = 1.35f;
    const uint32_t idx = static_cast<uint32_t>(std::floor(t / kEpoch));
    const float u = t - static_cast<float>(idx) * kEpoch;
    auto fixationTarget = [amp](uint32_t k, float& yaw, float& pitch) {
        if (k == 0u) {
            // Epoch 0 starts centered so initial static shots look straight on target
            yaw = 0.0f;
            pitch = 0.0f;
            return;
        }
        // Subtle 2-sample sum approximates Gaussian fixation distribution around target
        const float rx = (hash01(k * 2654435761u + 17u) + hash01(k * 2246822519u + 43u) - 1.0f);
        const float ry = (hash01(k * 3266489917u + 71u) + hash01(k * 668265263u + 109u) - 1.0f);
        yaw = rx * amp;
        pitch = ry * (amp * 0.55f);
    };
    float prevYaw = 0.0f, prevPitch = 0.0f;
    float currYaw = 0.0f, currPitch = 0.0f;
    fixationTarget(idx > 0u ? (idx - 1u) : 0u, prevYaw, prevPitch);
    fixationTarget(idx, currYaw, currPitch);
    // Crisp ~48ms saccadic transition at start of each fixation epoch
    const float blend = (idx == 0u) ? 1.0f : smoothstep01(0.0f, 0.048f, u);
    // Tiny organic ocular drift during fixation hold
    const float driftYaw = 0.14f * amp * std::sin(2.0f * kPi * 0.37f * t + 0.4f);
    const float driftPitch = 0.09f * amp * std::sin(2.0f * kPi * 0.29f * t + 1.9f);
    outYawDeg = std::lerp(prevYaw, currYaw, blend) + driftYaw;
    outPitchDeg = std::lerp(prevPitch, currPitch, blend) + driftPitch;
}

// Double-precision algebraic least-squares sphere fit for exact eyeball rotation center
bool fitSphereCenterLeastSquares(const std::vector<float3>& pts, float3& outCenter, float& outRadius)
{
    if (pts.size() < 8u) {
        return false;
    }
    double mx = 0.0, my = 0.0, mz = 0.0;
    for (const float3& p : pts) {
        mx += double(p.x);
        my += double(p.y);
        mz += double(p.z);
    }
    const double invN = 1.0 / double(pts.size());
    mx *= invN; my *= invN; mz *= invN;

    double A[4][5]{}; // Augmented 4x4 normal equations [A | b]
    for (const float3& p : pts) {
        const double x = double(p.x) - mx;
        const double y = double(p.y) - my;
        const double z = double(p.z) - mz;
        const double row[4] = {2.0 * x, 2.0 * y, 2.0 * z, 1.0};
        const double rhs = x * x + y * y + z * z;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < 4; ++c) {
                A[r][c] += row[r] * row[c];
            }
            A[r][4] += row[r] * rhs;
        }
    }

    // Gaussian elimination with partial pivoting
    for (int col = 0; col < 4; ++col) {
        int pivot = col;
        double maxAbs = std::abs(A[col][col]);
        for (int r = col + 1; r < 4; ++r) {
            if (std::abs(A[r][col]) > maxAbs) {
                maxAbs = std::abs(A[r][col]);
                pivot = r;
            }
        }
        if (maxAbs < 1e-14) {
            return false;
        }
        if (pivot != col) {
            for (int c = col; c < 5; ++c) {
                std::swap(A[col][c], A[pivot][c]);
            }
        }
        const double invDiag = 1.0 / A[col][col];
        for (int c = col; c < 5; ++c) {
            A[col][c] *= invDiag;
        }
        for (int r = 0; r < 4; ++r) {
            if (r == col) { continue; }
            const double f = A[r][col];
            for (int c = col; c < 5; ++c) {
                A[r][c] -= f * A[col][c];
            }
        }
    }

    const double cx = A[0][4];
    const double cy = A[1][4];
    const double cz = A[2][4];
    const double r2 = A[3][4] + cx * cx + cy * cy + cz * cz;
    if (!(r2 > 0.0)) {
        return false;
    }
    const double rad = std::sqrt(r2);
    if (!std::isfinite(rad) || rad < 0.006 || rad > 0.045) {
        return false;
    }
    outCenter = float3(static_cast<float>(mx + cx), static_cast<float>(my + cy), static_cast<float>(mz + cz));
    outRadius = static_cast<float>(rad);
    return true;
}

float4x4 fromRowMajor16(const float* m)
{
    return float4x4(
        m[0],  m[1],  m[2],  m[3],
        m[4],  m[5],  m[6],  m[7],
        m[8],  m[9],  m[10], m[11],
        m[12], m[13], m[14], m[15]);
}

bool readRowMajorJsonMatrix(const nlohmann::json& j, float4x4& out)
{
    if (!j.is_array() || j.size() != 16u) {
        return false;
    }
    float vals[16]{};
    for (size_t i = 0; i < 16u; ++i) {
        if (!j[i].is_number()) {
            return false;
        }
        vals[i] = j[i].get<float>();
        if (!std::isfinite(vals[i])) {
            return false;
        }
    }
    out = fromRowMajor16(vals);
    return true;
}

float3 matrixTranslation(const float4x4& m)
{
    return float3(m.a03, m.a13, m.a23);
}

float3 transformPoint3x4(const float4x4& m, float3 p)
{
    return float3(
        m.a00 * p.x + m.a01 * p.y + m.a02 * p.z + m.a03,
        m.a10 * p.x + m.a11 * p.y + m.a12 * p.z + m.a13,
        m.a20 * p.x + m.a21 * p.y + m.a22 * p.z + m.a23);
}

float3 transformVector3x3(const float4x4& m, float3 v)
{
    return float3(
        m.a00 * v.x + m.a01 * v.y + m.a02 * v.z,
        m.a10 * v.x + m.a11 * v.y + m.a12 * v.z,
        m.a20 * v.x + m.a21 * v.y + m.a22 * v.z);
}

float3 closestPointOnSegment(float3 p, float3 a, float3 b, float* outT = nullptr)
{
    const float3 ab = b - a;
    const float len2 = dot(ab, ab);
    if (len2 < 1e-10f) {
        if (outT) { *outT = 0.0f; }
        return a;
    }
    const float t = std::clamp(dot(p - a, ab) / len2, 0.0f, 1.0f);
    if (outT) { *outT = t; }
    return a + ab * t;
}

float4x4 setMatrixTranslation(const float4x4& rotPart, float3 t)
{
    return float4x4(
        rotPart.a00, rotPart.a01, rotPart.a02, t.x,
        rotPart.a10, rotPart.a11, rotPart.a12, t.y,
        rotPart.a20, rotPart.a21, rotPart.a22, t.z,
        0.0f,        0.0f,        0.0f,        1.0f);
}

bool containsCaseInsensitive(std::string_view hay, std::string_view needle)
{
    if (needle.empty() || needle.size() > hay.size()) {
        return false;
    }
    for (size_t i = 0; i + needle.size() <= hay.size(); ++i) {
        bool match = true;
        for (size_t j = 0; j < needle.size(); ++j) {
            const unsigned char a = static_cast<unsigned char>(hay[i + j]);
            const unsigned char b = static_cast<unsigned char>(needle[j]);
            if (std::tolower(a) != std::tolower(b)) {
                match = false;
                break;
            }
        }
        if (match) {
            return true;
        }
    }
    return false;
}

float4x4 makeRotationAxisAngle(float3 axis, float angleRad)
{
    const float len2 = dot(axis, axis);
    if (len2 < 1e-12f || std::abs(angleRad) < 1e-7f) {
        return float4x4::Identity();
    }
    const float3 u = axis * (1.0f / std::sqrt(len2));
    const float c = std::cos(angleRad);
    const float s = std::sin(angleRad);
    const float omc = 1.0f - c;
    const float x = u.x, y = u.y, z = u.z;
    return float4x4(
        c + x * x * omc,     x * y * omc - z * s, x * z * omc + y * s, 0.0f,
        y * x * omc + z * s, c + y * y * omc,     y * z * omc - x * s, 0.0f,
        z * x * omc - y * s, z * y * omc + x * s, c + z * z * omc,     0.0f,
        0.0f,                0.0f,                0.0f,                1.0f);
}

float4x4 makeRotationFromTo(float3 fromDir, float3 toDir)
{
    const float l0 = dot(fromDir, fromDir);
    const float l1 = dot(toDir, toDir);
    if (l0 < 1e-12f || l1 < 1e-12f) {
        return float4x4::Identity();
    }
    const float3 a = fromDir * (1.0f / std::sqrt(l0));
    const float3 b = toDir * (1.0f / std::sqrt(l1));
    const float cosTheta = std::clamp(dot(a, b), -1.0f, 1.0f);
    if (cosTheta > 0.999999f) {
        return float4x4::Identity();
    }
    float3 axis = cross(a, b);
    const float axisLen2 = dot(axis, axis);
    if (axisLen2 < 1e-10f) {
        // 180 degree fallback
        axis = std::abs(a.x) < 0.9f ? cross(a, float3(1.0f, 0.0f, 0.0f)) : cross(a, float3(0.0f, 1.0f, 0.0f));
        return makeRotationAxisAngle(axis, kPi);
    }
    const float angle = std::acos(cosTheta);
    return makeRotationAxisAngle(axis, angle);
}

float4x4 upper3x3Only(const float4x4& m)
{
    return float4x4(
        m.a00, m.a01, m.a02, 0.0f,
        m.a10, m.a11, m.a12, 0.0f,
        m.a20, m.a21, m.a22, 0.0f,
        0.0f,  0.0f,  0.0f,  1.0f);
}

float4x4 transpose3x3(const float4x4& m)
{
    return float4x4(
        m.a00, m.a10, m.a20, 0.0f,
        m.a01, m.a11, m.a21, 0.0f,
        m.a02, m.a12, m.a22, 0.0f,
        0.0f,  0.0f,  0.0f,  1.0f);
}

// Orthonormalize upper 3x3 (removes tiny floating-point drift before quaternion extraction).
float4x4 orthonormalize3x3(const float4x4& m)
{
    float3 c0(m.a00, m.a10, m.a20);
    float3 c1(m.a01, m.a11, m.a21);
    const float l0 = std::sqrt(std::max(dot(c0, c0), 1e-12f));
    c0 = c0 * (1.0f / l0);
    c1 = c1 - c0 * dot(c0, c1);
    const float l1 = std::sqrt(std::max(dot(c1, c1), 1e-12f));
    c1 = c1 * (1.0f / l1);
    float3 c2 = cross(c0, c1);
    return float4x4(
        c0.x, c1.x, c2.x, 0.0f,
        c0.y, c1.y, c2.y, 0.0f,
        c0.z, c1.z, c2.z, 0.0f,
        0.0f, 0.0f, 0.0f, 1.0f);
}

CharacterBoneSkinData packBoneSkinData(const float4x4& skinMat)
{
    CharacterBoneSkinData out{};
    out.row0[0] = skinMat.a00; out.row0[1] = skinMat.a01; out.row0[2] = skinMat.a02; out.row0[3] = skinMat.a03;
    out.row1[0] = skinMat.a10; out.row1[1] = skinMat.a11; out.row1[2] = skinMat.a12; out.row1[3] = skinMat.a13;
    out.row2[0] = skinMat.a20; out.row2[1] = skinMat.a21; out.row2[2] = skinMat.a22; out.row2[3] = skinMat.a23;

    const float4x4 rot = orthonormalize3x3(skinMat);
    float4 qr = rot.GetQuaternion();
    const float qLen2 = dot(qr, qr);
    if (qLen2 > 1e-12f) {
        qr = qr * (1.0f / std::sqrt(qLen2));
    } else {
        qr = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    if (qr.w < 0.0f) {
        qr = -qr;
    }

    const float3 t(skinMat.a03, skinMat.a13, skinMat.a23);
    const float3 qv(qr.x, qr.y, qr.z);
    // q_dual = 0.5 * (t, 0) * q_real  =>  xyz = 0.5*(qr.w*t + cross(t, qv)), w = -0.5*dot(t, qv)
    const float3 qdXyz = (t * qr.w + cross(t, qv)) * 0.5f;
    const float qdW = -0.5f * dot(t, qv);

    out.dqReal[0] = qr.x; out.dqReal[1] = qr.y; out.dqReal[2] = qr.z; out.dqReal[3] = qr.w;
    out.dqDual[0] = qdXyz.x; out.dqDual[1] = qdXyz.y; out.dqDual[2] = qdXyz.z; out.dqDual[3] = qdW;
    return out;
}

float3 decodeOctahedron(float2 oct)
{
    float3 n(oct.x, oct.y, 1.0f - std::abs(oct.x) - std::abs(oct.y));
    if (n.z < 0.0f) {
        const float ox = n.x;
        const float oy = n.y;
        n.x = (1.0f - std::abs(oy)) * (ox >= 0.0f ? 1.0f : -1.0f);
        n.y = (1.0f - std::abs(ox)) * (oy >= 0.0f ? 1.0f : -1.0f);
    }
    const float l2 = dot(n, n);
    return l2 > 1e-12f ? (n * (1.0f / std::sqrt(l2))) : float3(0.0f, 1.0f, 0.0f);
}

float3 decodePackedNormal(uint32_t packed)
{
    const int16_t qx = static_cast<int16_t>(packed & 0xffffu);
    const int16_t qy = static_cast<int16_t>((packed >> 16u) & 0xffffu);
    return decodeOctahedron(float2(
        std::clamp(static_cast<float>(qx) / 32767.0f, -1.0f, 1.0f),
        std::clamp(static_cast<float>(qy) / 32767.0f, -1.0f, 1.0f)));
}

float4 decodePackedTangent(uint32_t packed)
{
    if ((packed & 0x80000000u) == 0u) {
        return float4(1.0f, 0.0f, 0.0f, 1.0f);
    }
    auto signExtend15 = [](uint32_t bits) -> int32_t {
        const uint32_t v = bits & 0x7fffu;
        return (v & 0x4000u) != 0u ? static_cast<int32_t>(v | 0xffff8000u) : static_cast<int32_t>(v);
    };
    const int32_t qx = signExtend15(packed);
    const int32_t qy = signExtend15(packed >> 15u);
    const float3 dir = decodeOctahedron(float2(
        std::clamp(static_cast<float>(qx) / 16383.0f, -1.0f, 1.0f),
        std::clamp(static_cast<float>(qy) / 16383.0f, -1.0f, 1.0f)));
    const float sign = (packed & 0x40000000u) != 0u ? -1.0f : 1.0f;
    return float4(dir.x, dir.y, dir.z, sign);
}

bool uploadCharacterRigHostBuffer(Buffer* buffer, const void* data, size_t size)
{
    if (!buffer || !data || size == 0) {
        return false;
    }
    void* mapped = buffer->map();
    if (!mapped) {
        return false;
    }
    std::memcpy(mapped, data, size);
    buffer->flush({0, size});
    buffer->unmap();
    return true;
}

Result<std::shared_ptr<Buffer>> createUploadDeviceBuffer(
    Device& device,
    CommandBuffer& commands,
    const void* data,
    size_t size,
    BufferUsageBits extraUsage,
    bool zeroFillIfNull = false)
{
    const size_t allocSize = std::max<size_t>(size, 16u);
    auto devRes = device.createBuffer(BufferDesc{
        .size = allocSize,
        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination | extraUsage,
        .memoryLocation = MemoryLocation::Device,
    });
    if (!devRes || !*devRes) {
        return makeError(devRes ? Error::Failure : devRes.error());
    }
    std::shared_ptr<Buffer> devBuf(std::move(*devRes));

    if (data != nullptr && size > 0) {
        auto stgRes = device.createBuffer(BufferDesc{
            .size = size,
            .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload,
        });
        if (!stgRes || !*stgRes) {
            return makeError(stgRes ? Error::Failure : stgRes.error());
        }
        std::shared_ptr<Buffer> staging(std::move(*stgRes));
        if (!uploadCharacterRigHostBuffer(staging.get(), data, size)) {
            return makeError(Error::Failure);
        }
        if (auto r = commands.retainResource(staging); !r) { return makeError(r.error()); }
        commands.hostWriteBarrier();
        const auto srcSlice = staging->slice({0, size});
        const auto dstSlice = devBuf->slice({0, size});
        if (!srcSlice || !dstSlice) { return makeError(Error::InvalidArgument); }
        if (auto r = commands.copyBuffer(*srcSlice, *dstSlice); !r) { return makeError(r.error()); }
    } else if (zeroFillIfNull) {
        std::vector<uint8_t> zeros(allocSize, 0u);
        auto stgRes = device.createBuffer(BufferDesc{
            .size = allocSize,
            .usage = BufferUsageBits::TransferSource,
            .memoryLocation = MemoryLocation::HostUpload,
        });
        if (!stgRes || !*stgRes) {
            return makeError(stgRes ? Error::Failure : stgRes.error());
        }
        std::shared_ptr<Buffer> staging(std::move(*stgRes));
        if (!uploadCharacterRigHostBuffer(staging.get(), zeros.data(), allocSize)) {
            return makeError(Error::Failure);
        }
        if (auto r = commands.retainResource(staging); !r) { return makeError(r.error()); }
        commands.hostWriteBarrier();
        const auto srcSlice = staging->slice({0, allocSize});
        const auto dstSlice = devBuf->slice({0, allocSize});
        if (!srcSlice || !dstSlice) { return makeError(Error::InvalidArgument); }
        if (auto r = commands.copyBuffer(*srcSlice, *dstSlice); !r) { return makeError(r.error()); }
    }
    return devBuf;
}

struct SpatialKey {
    int32_t x, y, z;
    bool operator==(const SpatialKey&) const = default;
};

struct SpatialKeyHash {
    size_t operator()(const SpatialKey& k) const noexcept
    {
        uint64_t h = uint64_t(uint32_t(k.x)) * 73856093ull ^
                     uint64_t(uint32_t(k.y)) * 19349663ull ^
                     uint64_t(uint32_t(k.z)) * 83492791ull;
        return static_cast<size_t>(h);
    }
};

uint64_t fnv1aHashBytes(const void* data, size_t size, uint64_t seed = 14695981039346656037ull)
{
    uint64_t h = seed;
    const auto* bytes = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < size; ++i) {
        h ^= bytes[i];
        h *= 1099511628211ull;
    }
    return h;
}

uint32_t packMorphSliderAndNormal(uint32_t sliderIdx, float3 dn)
{
    auto packI8 = [](float v) -> uint32_t {
        const int32_t q = std::clamp(static_cast<int32_t>(std::lround(v * 127.0f)), -127, 127);
        return static_cast<uint32_t>(static_cast<int8_t>(q)) & 0xffu;
    };
    return (sliderIdx & 0xffu) | (packI8(dn.x) << 8u) | (packI8(dn.y) << 16u) | (packI8(dn.z) << 24u);
}

struct CuratedMorphEntryDef {
    const char* group;
    const char* name;
};

constexpr std::array<CuratedMorphEntryDef, 28> kDefaultCuratedMorphs{{
    {"Chest", "Breasts"},        {"Chest", "BreastsSmall"},  {"Chest", "BreastsNewSH"},
    {"Chest", "BreastsFantasy"}, {"Chest", "BreastHeight"},  {"Chest", "BreastCleavage"},
    {"Chest", "BreastGravity2"},
    {"Torso", "Waist"},          {"Torso", "WideWaistLine"}, {"Torso", "BigTorso"},
    {"Torso", "ShoulderWidth"},  {"Torso", "Belly"},         {"Torso", "TummyTuck"},
    {"Torso", "ChubbyWaist"},
    {"Hips",  "Hips"},           {"Hips",  "BigButt"},       {"Hips",  "Butt"},
    {"Hips",  "ButtSmall"},      {"Hips",  "AppleCheeks"},   {"Hips",  "HipBone"},
    {"Limbs", "Thighs"},         {"Limbs", "SlimThighs"},    {"Limbs", "ChubbyLegs"},
    {"Limbs", "CalfSize"},       {"Limbs", "Arms"},          {"Limbs", "ChubbyArms"},
    {"Limbs", "WristSize"},      {"Limbs", "AnkleSize"},
}};

constexpr std::array<CuratedMorphEntryDef, 31> kCuratedFacialMorphs{{
    {"Face", "BlinkLeft"},       {"Face", "BlinkRight"},
    {"Face", "SquintLeft"},      {"Face", "SquintRight"},
    {"Face", "LookUp"},          {"Face", "LookDown"},
    {"Face", "BrowUpLeft"},      {"Face", "BrowUpRight"},
    {"Face", "BrowDownLeft"},    {"Face", "BrowDownRight"},
    {"Face", "BrowInLeft"},      {"Face", "BrowInRight"},
    {"Face", "MoodHappy"},       {"Face", "DialogueHappy"},
    {"Face", "MoodSurprise"},    {"Face", "MoodSad"},
    {"Face", "MoodAnger"},       {"Face", "MoodPuzzled"},
    {"Face", "MoodFear"},        {"Face", "MoodDisgusted"},
    {"Face", "Aah"},             {"Face", "BigAah"},
    {"Face", "Oh"},              {"Face", "Eee"},
    {"Face", "OohQ"},
    // M4.5C Extended co-articulated speech visemes (already baked in AnnieFullBody.mcmorph.bin Head + Mouth)
    {"Face", "BMP"},             {"Face", "FV"},
    {"Face", "Eh"},              {"Face", "ChJSh"},
    {"Face", "Th"},              {"Face", "W"},
}};

void buildMeshMorphCsrWithNormalDeltas(
    const scene::RenderPrimitive& prim,
    const std::vector<std::pair<uint32_t, std::vector<std::pair<uint32_t, float3>>>>& sliderDeltas,
    std::vector<uint32_t>& outOffsets,
    std::vector<CharacterMorphEntry>& outEntries)
{
    const uint32_t nv = static_cast<uint32_t>(prim.positions.size());
    outOffsets.assign(size_t(nv) + 1u, 0u);
    outEntries.clear();
    if (nv == 0u || sliderDeltas.empty()) {
        return;
    }

    // Build vertex -> incident triangle list once for fast exact finite-difference smooth normal deltas
    const uint32_t nTris = static_cast<uint32_t>(prim.indices.size() / 3u);
    std::vector<std::vector<uint32_t>> vertTris;
    if (nTris > 0u) {
        vertTris.resize(nv);
        for (uint32_t ti = 0u; ti < nTris; ++ti) {
            const uint32_t i0 = prim.indices[size_t(ti) * 3u + 0u];
            const uint32_t i1 = prim.indices[size_t(ti) * 3u + 1u];
            const uint32_t i2 = prim.indices[size_t(ti) * 3u + 2u];
            if (i0 < nv) { vertTris[i0].push_back(ti); }
            if (i1 < nv) { vertTris[i1].push_back(ti); }
            if (i2 < nv) { vertTris[i2].push_back(ti); }
        }
    }

    std::vector<std::vector<CharacterMorphEntry>> perVert(nv);
    std::vector<float3> deltaScratch(nv, float3(0.0f));
    std::vector<uint32_t> vertMark(nv, 0u);
    std::vector<uint32_t> triMark(nTris, 0u);
    std::vector<float3> nOrig(nv, float3(0.0f));
    std::vector<float3> nMorph(nv, float3(0.0f));
    std::vector<uint32_t> touchedTris;
    uint32_t stamp = 0u;

    for (const auto& [sliderIdx, sparseList] : sliderDeltas) {
        if (sparseList.empty() || sliderIdx >= 256u) { continue; }
        ++stamp;
        touchedTris.clear();

        for (const auto& [vi, dp] : sparseList) {
            if (vi >= nv) { continue; }
            vertMark[vi] = stamp;
            deltaScratch[vi] = dp;
            nOrig[vi] = float3(0.0f);
            nMorph[vi] = float3(0.0f);
            if (!vertTris.empty()) {
                for (uint32_t ti : vertTris[vi]) {
                    if (triMark[ti] != stamp) {
                        triMark[ti] = stamp;
                        touchedTris.push_back(ti);
                    }
                }
            }
        }

        for (uint32_t ti : touchedTris) {
            const uint32_t i0 = prim.indices[size_t(ti) * 3u + 0u];
            const uint32_t i1 = prim.indices[size_t(ti) * 3u + 1u];
            const uint32_t i2 = prim.indices[size_t(ti) * 3u + 2u];
            if (i0 >= nv || i1 >= nv || i2 >= nv) { continue; }
            const float3 p0 = prim.positions[i0];
            const float3 p1 = prim.positions[i1];
            const float3 p2 = prim.positions[i2];
            const float3 fn0 = cross(p1 - p0, p2 - p0);
            const float3 m0 = p0 + (vertMark[i0] == stamp ? deltaScratch[i0] : float3(0.0f));
            const float3 m1 = p1 + (vertMark[i1] == stamp ? deltaScratch[i1] : float3(0.0f));
            const float3 m2 = p2 + (vertMark[i2] == stamp ? deltaScratch[i2] : float3(0.0f));
            const float3 fn1 = cross(m1 - m0, m2 - m0);
            if (vertMark[i0] == stamp) { nOrig[i0] += fn0; nMorph[i0] += fn1; }
            if (vertMark[i1] == stamp) { nOrig[i1] += fn0; nMorph[i1] += fn1; }
            if (vertMark[i2] == stamp) { nOrig[i2] += fn0; nMorph[i2] += fn1; }
        }

        for (const auto& [vi, dp] : sparseList) {
            if (vi >= nv) { continue; }
            float3 dn(0.0f);
            const float l0 = dot(nOrig[vi], nOrig[vi]);
            const float l1 = dot(nMorph[vi], nMorph[vi]);
            if (l0 > 1e-14f && l1 > 1e-14f) {
                dn = (nMorph[vi] * (1.0f / std::sqrt(l1))) - (nOrig[vi] * (1.0f / std::sqrt(l0)));
            }
            CharacterMorphEntry me{};
            me.dx = dp.x;
            me.dy = dp.y;
            me.dz = dp.z;
            me.sliderAndNormal = packMorphSliderAndNormal(sliderIdx, dn);
            perVert[vi].push_back(me);
        }
    }

    size_t total = 0u;
    for (uint32_t vi = 0u; vi < nv; ++vi) {
        outOffsets[vi] = static_cast<uint32_t>(total);
        total += perVert[vi].size();
    }
    outOffsets[nv] = static_cast<uint32_t>(total);
    outEntries.reserve(total);
    for (uint32_t vi = 0u; vi < nv; ++vi) {
        outEntries.insert(outEntries.end(), perVert[vi].begin(), perVert[vi].end());
    }
}

bool readFileBytes(const std::filesystem::path& path, std::vector<uint8_t>& out)
{
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in.good()) {
        return false;
    }
    const auto size = in.tellg();
    if (size < 0) {
        return false;
    }
    out.resize(static_cast<size_t>(size));
    in.seekg(0, std::ios::beg);
    if (size > 0) {
        in.read(reinterpret_cast<char*>(out.data()), size);
    }
    return in.good();
}

} // namespace

Result<> CharacterRigSubsystem::initialize(const RenderSubsystemInitContext& context, std::string& log)
{
    (void)log;
    device_ = &context.device;
    host_ = &context.host;
    if (const auto* cfg = context.host.configuration<CharacterRigSubsystem>()) {
        controls_ = cfg->initialControls;
        poseDirty_ = true;
    }
    return {};
}

void CharacterRigSubsystem::onWorldChanged(RenderWorld* world)
{
    world_ = world;
    const scene::Scene* scene = world_ ? world_->scene() : nullptr;
    if (scene != observedScene_) {
        clearRigData();
    }
}

void CharacterRigSubsystem::clearRigData()
{
    if (host_) {
        for (auto& b : boneDataUploadRing_) {
            if (b) { host_->retire(b); b.reset(); }
        }
        for (auto& b : morphWeightsUploadRing_) {
            if (b) { host_->retire(b); b.reset(); }
        }
        for (auto& b : dynamicWrinklesUploadRing_) {
            if (b) { host_->retire(b); b.reset(); }
        }
        if (skinnedVerticesBuffer_) { host_->retire(skinnedVerticesBuffer_); skinnedVerticesBuffer_.reset(); }
        if (skinnedClustersBuffer_) { host_->retire(skinnedClustersBuffer_); skinnedClustersBuffer_.reset(); }
        if (morphEntriesBuffer_) { host_->retire(morphEntriesBuffer_); morphEntriesBuffer_.reset(); }
        if (prevStreamPositionsBuffer_) { host_->retire(prevStreamPositionsBuffer_); prevStreamPositionsBuffer_.reset(); }
        if (prevStreamPageTableBuffer_) { host_->retire(prevStreamPageTableBuffer_); prevStreamPageTableBuffer_.reset(); }
        if (scalpRestSkinBuffer_) { host_->retire(scalpRestSkinBuffer_); scalpRestSkinBuffer_.reset(); }
        if (scalpMorphEntriesBuffer_) { host_->retire(scalpMorphEntriesBuffer_); scalpMorphEntriesBuffer_.reset(); }
        if (scalpCurrPrevBuffer_) { host_->retire(scalpCurrPrevBuffer_); scalpCurrPrevBuffer_.reset(); }
    } else {
        for (auto& b : boneDataUploadRing_) { b.reset(); }
        for (auto& b : morphWeightsUploadRing_) { b.reset(); }
        for (auto& b : dynamicWrinklesUploadRing_) { b.reset(); }
        skinnedVerticesBuffer_.reset();
        skinnedClustersBuffer_.reset();
        morphEntriesBuffer_.reset();
        prevStreamPositionsBuffer_.reset();
        prevStreamPageTableBuffer_.reset();
        scalpRestSkinBuffer_.reset();
        scalpMorphEntriesBuffer_.reset();
        scalpCurrPrevBuffer_.reset();
    }
    observedScene_ = nullptr;
    observedSceneIdentity_ = 0;
    pipelineSkinning_.clear();
    pipelineSkinningActive_ = false;
    pipelineSkinBoundPageCount_ = 0u;
    pipelineSkinningUploadedFrame_ = UINT64_MAX;
    pipelineSkinningUploadedPoseVersion_ = UINT64_MAX;
    skinnedRenderNodeIndices_.clear();
    pipelineSkinWeightsCpu_.clear();
    pipelineSkinPageTableCpu_.clear();
    rigLoaded_ = false;
    poseEvaluated_ = false;
    loadedRigName_.clear();
    xpmsseBoneCount_ = 0u;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
    geometryChangedThisFrame_ = true;
    prevFrameMoved_ = false;
    bonePaletteUploadedThisFrame_ = false;
    morphWeightsUploadedThisFrame_ = false;
    dynamicWrinklesUploadedThisFrame_ = false;
    scalpResetPending_ = true;
    animTimeSeconds_ = 0.0f;
    manualBlinkTriggerStart_ = -100.0f;
    manifestHighHeelMode_ = HighHeelPostureMode::Flat;
    manifestHighHeelLiftMeters_ = 0.0f;
    lastProceduralLiftMeters_ = 0.0f;
    poseSignatureHash_ = 0;
    bones_.clear();
    meshSkins_.clear();
    morphSliders_.clear();
    morphWeights_.clear();
    effectiveMorphWeights_.clear();
    facialSliderCount_ = 0u;
    activeFacialPreset_ = CharacterFacialExpressionPreset::Neutral;
    mBlinkL_ = mBlinkR_ = mLookUp_ = mLookDown_ = -1;
    mSquintL_ = mSquintR_ = mBrowUpL_ = mBrowUpR_ = -1;
    mAah_ = mBigAah_ = mOh_ = -1;
    mMoodSurprise_ = mMoodFear_ = mMoodAnger_ = -1;
    mMoodHappy_ = mDialogueHappy_ = -1;
    bEyeL_ = bEyeR_ = -1;
    eyeRadiusL_ = eyeRadiusR_ = 0.012f;
    headGazeInitialized_ = false;
    headGazeConverging_ = false;
    smoothedHeadGazeYawDeg_ = 0.0f;
    smoothedHeadGazePitchDeg_ = 0.0f;
    smoothedHeadGazeRollDeg_ = 0.0f;
    lastEvalEyeYawDeg_ = 0.0f;
    lastEvalEyePitchDeg_ = 0.0f;
    lastEvalBreathLipParting_ = 0.0f;
    lastEvalBlinkW_ = 0.0f;
    lastEvalLookDownW_ = 0.0f;
    lastEvalEmotionBlush_ = 0.0f;
    ozzRuntime_.clear();
    ozzBaseBones_.clear();
    activeClipOzzId_ = UINT32_MAX;
    lastEvalUsedOzz_ = false;
    lastAnimEvalUs_ = 0.0f;
    lastOzzEvalUs_ = 0.0f;
    lastLegacyEvalUs_ = 0.0f;
    ozzPartialTimeSec_ = 0.0f;
    ozzAdditiveTimeSec_ = 0.0f;
    ozzLastPartialActive_ = false;
    ozzLastPartialClipLabel_.clear();
    ozzLastAdditiveActive_ = false;
    ozzLastAdditiveClipLabel_.clear();
    ozzLastTwoBoneIkActive_ = false;
    ozzLastLeftLegReached_ = true;
    ozzLastRightLegReached_ = true;
    ozzLastAimIkActive_ = false;
    ozzLastAimReached_ = true;
    footLock_ = {};
    footLockResetPending_ = true;
    smoothedPelvisDropM_ = 0.0f;
    ozzLastFootLockActive_ = false;
    ozzLastMinToeY_ = 0.0f;
    currentWorldMats_.clear();
    currentSkinMats_.clear();
    cpuBoneSkinData_.clear();
    lastEvaluatedLocalMats_.clear();
    activeClipTrackToBone_.clear();
    activeClipMatchedTrackCount_ = 0u;
    crossFadeFromTrs_.clear();
    crossFadeElapsedSec_ = 0.0f;
    crossFadeDurationSec_ = 0.0f;
    crossFadeActive_ = false;
    clipBank_.clear();
    smCurrent_ = {};
    smOutgoing_ = {};
    smHasOutgoing_ = false;
    smBlendFromSnapshot_.clear();
    smBlendFromSnapshotActive_ = false;
    smBlendActive_ = false;
    smBlendElapsedSec_ = 0.0f;
    smHeadingYawDeg_ = 0.0f;
    smTimelineTimeSec_ = 0.0f;
    smTimelineLoopCount_ = 0u;
    smLastTimelineSegIdx_ = -1;
    smLastClipLabel_.clear();
    smLastOutgoingLabel_.clear();
    smLastBlendActive_ = false;
    smLastBlendAlpha_ = 1.0f;
    smLastSegLabel_.clear();
    smLastSegIdx_ = 0u;
    lastMaxBoneStepDeg_ = 0.0f;
    lastMinFootY_ = 0.0f;
    rootMotionInitialized_ = false;
    rootMotionResetPending_ = true;
    lastRootMotionMode_ = CharacterRootMotionMode::InPlace;
    rootWorldPos_ = float3(0.0f, 0.0f, 0.0f);
    rootWorldVel_ = float3(0.0f, 0.0f, 0.0f);
    rootWorldYawDeg_ = 0.0f;
    rootSmoothedSpeedMps_ = 0.0f;
    rootTotalDistanceMeters_ = 0.0f;
    rootPrevFootLocalFwd_ = {0.0f, 0.0f};
    rootPrevFootLocalValid_ = false;
    runwayPhase_ = RunwayPathPhase::OutboundWalk;
    runwayPhaseElapsedSec_ = 0.0f;
    runwayLapCount_ = 0u;
    rootPathPhaseLabel_.clear();
    lastSmpHemTrailMeters_ = 0.0f;
    lastSoftBodyMaxDispMeters_ = 0.0f;
    clearWalkableTerrainGrid();
    terrainLastActive_ = false;
    terrainLastRootGroundY_ = 0.0f;
    terrainLastFootGroundY_ = {0.0f, 0.0f};
    terrainLastSlopePitchDeg_ = {0.0f, 0.0f};
    terrainLastSlopeRollDeg_ = {0.0f, 0.0f};
    terrainLastMaxFootErrMm_ = 0.0f;
    clearInteractiveStageAndProps();
    simBone_ = CharacterSimulationBone{};
    motionControlLastMode_ = CharacterMotionControlMode::Off;
    motionControlDemoTimeSec_ = 0.0f;
    motionLiveInputMoveXZ_ = float2(0.0f, 0.0f);
    motionLiveInputFacingYawDeg_ = 0.0f;
    motionLiveInputHasExplicitFacing_ = false;
    motionLiveInputGait_ = CharacterMotionGait::Idle;
    motionLiveInputActive_ = false;
    motionLiveGamepadConnected_ = false;
    motionControlLastActive_ = false;
    motionLastSimRootLagMm_ = 0.0f;
    motionLastBackendCost_ = 0.0f;
    motionLastBackendEvalUs_ = 0.0f;
    motionCoreBonesResolved_ = false;
    motionPrevPoseFeaturesValid_ = false;
    lastBoneStepPrevDeg_ = 0.0f;
    motionDbBoundClips_.clear();
    classicMmBackendPtr_ = nullptr;
    learnedMmBackendPtr_ = nullptr;
    lmmModelSet_.reset();
    lmmLastDecompUs_ = 0.0f;
    lmmLastStepperUs_ = 0.0f;
    lmmLastProjectorUs_ = 0.0f;
    lmmLastProjectionCount_ = 0u;
    lmmLastDeadBlendCutCount_ = 0u;
    lmmLastActiveStyleWeights_ = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
    activeMotionBackendKind_ = CharacterMotionBackendKind::StateMachineAdapter;
    motionLastMatchedClipName_.clear();
    motionLastMatchedClipTimeSec_ = 0.0f;
    motionLastSearchUs_ = 0.0f;
    motionLastPrunedPct_ = 0.0f;
    motionLastClipSwitchCount_ = 0u;
    motionLastSearchCount_ = 0u;
    if (motionSynthesisBackend_) {
        motionSynthesisBackend_->reset();
    }
    bLFTwist1_ = bLFTwist2_ = bRFTwist1_ = bRFTwist2_ = -1;
    for (auto& sideArr : armFingerBones_) {
        for (auto& fArr : sideArr) {
            fArr.fill(-1);
        }
    }
    armSmoothedWeight_ = {0.0f, 0.0f};
    armTargetValid_ = {false, false};
    handrailLockedSide_ = -1;
    propPendulumInitialized_ = false;
    propPendulumAnglesRad_ = float2(0.0f, 0.0f);
    propPendulumVelRad_ = float2(0.0f, 0.0f);
    handIkLastActive_ = false;
    handrailLastActive_ = false;
    handrailLastSide_ = -1;
    armLastReached_ = {true, true};
    armLastErrMm_ = {0.0f, 0.0f};
    armLastTwistDeg_ = {0.0f, 0.0f};
    propLastAttachedActive_ = false;
    propLastPendulumSwingDeg_ = 0.0f;
    propLastSecondaryErrMm_ = 0.0f;
    inertialInitialized_ = false;
    inertialMacroVel_ = float3(0.0f, 0.0f, 0.0f);
    inertialPrevVel_ = float3(0.0f, 0.0f, 0.0f);
    inertialPrevYawDeg_ = 0.0f;
    inertialSmoothedAccelW_ = float3(0.0f, 0.0f, 0.0f);
    inertialSmoothedYawRateRad_ = 0.0f;
    inertialPitchRad_ = 0.0f;
    inertialPitchVelRad_ = 0.0f;
    inertialBankRad_ = 0.0f;
    inertialBankVelRad_ = 0.0f;
    inertialOrientYawRad_ = 0.0f;
    inertialLastAccelFwdMps2_ = 0.0f;
    inertialLastCentripetalLatMps2_ = 0.0f;
    inertialLastSlopePitchDeg_ = 0.0f;
    inertialLastComShiftMm_ = 0.0f;
    inertialLastActive_ = false;
    strideWarpLastActive_ = false;
    strideWarpLastScale_ = 1.0f;
    orientWarpLastActive_ = false;
    orientWarpLastYawDeg_ = 0.0f;
    turnInPlaceActive_ = false;
    turnInPlaceDwellSec_ = 0.0f;
    turnInPlaceCooldownSec_ = 0.0f;
    turnInPlaceLastYawErrDeg_ = 0.0f;
    turnInPlaceTriggerCount_ = 0u;
    propPedestals_.clear();
    pedestalRenderNodes_.clear();
    hasScenePedestals_ = false;
    propInteractLastMode_ = CharacterPropInteractMode::Off;
    propInteractPhase_ = CharacterPropInteractPhase::Idle;
    propInteractPhaseTimeSec_ = 0.0f;
    propRestingPedestal_ = 0;
    propSourcePedestal_ = 0;
    propDestPedestal_ = 1;
    propCarrySide_ = -1;
    propTransferFromSide_ = -1;
    propTransferToSide_ = -1;
    propTransferPending_ = false;
    propTransferSwitched_ = false;
    propInteractGripCurl_ = 0.0f;
    propInteractSpineBendRad_ = 0.0f;
    propInteractSpineYawRad_ = 0.0f;
    propInteractGazeActive_ = false;
    propLastWorldPosValid_ = false;
    propHandoffCheckPending_ = false;
    propLastHandoffJumpMm_ = 0.0f;
    propLastPlaceErrMm_ = 0.0f;
    propInteractDeliveryCount_ = 0u;
    propInteractTransferCount_ = 0u;
    propInteractLastActive_ = false;
    facialPerfTimeSec_ = 0.0f;
    facialPerfLastActive_ = false;
    facialPerfLastCueLabel_.clear();
    facialPerfLastViseme_.clear();
    facialPerfLastCueIdx_ = 0u;
    facialPerfLastSpeechEnv_ = 0.0f;
    rigLogicEvaluator_.unload();
    dnaSearchDir_.clear();
    rigLogicGuiValues_.clear();
    faceSliderToDnaRaw_.clear();
    dnaRawBlinkL_ = dnaRawBlinkR_ = dnaRawLookUp_ = dnaRawLookDown_ = -1;
    dnaRawSquintL_ = dnaRawSquintR_ = dnaRawBrowUpL_ = dnaRawBrowUpR_ = -1;
    dnaRawBrowDownL_ = dnaRawBrowDownR_ = dnaRawBrowInL_ = dnaRawBrowInR_ = -1;
    dnaRawAah_ = dnaRawBigAah_ = dnaRawOh_ = dnaRawEee_ = dnaRawOohQ_ = -1;
    dnaRawMoodSurprise_ = dnaRawMoodFear_ = dnaRawMoodAnger_ = -1;
    dnaRawMoodHappy_ = dnaRawDialogueHappy_ = dnaRawMoodSad_ = dnaRawMoodPuzzled_ = -1;
    dnaRawEyeLeftL_ = dnaRawEyeRightL_ = dnaRawEyeUpL_ = dnaRawEyeDownL_ = -1;
    dnaRawEyeLeftR_ = dnaRawEyeRightR_ = dnaRawEyeUpR_ = dnaRawEyeDownR_ = -1;
    dnaAnimMapForehead_ = dnaAnimMapGlabella_ = -1;
    dnaAnimMapCrowsL_ = dnaAnimMapCrowsR_ = -1;
    dnaAnimMapNasoL_ = dnaAnimMapNasoR_ = -1;
    headMaterialIndex_ = UINT32_MAX;
    eyeMaterialIndex_ = UINT32_MAX;
    headUvCenterU_ = 0.4836f;
    bRoot_ = bCom_ = bPelvis_ = -1;
    bSpine_ = bSpine1_ = bSpine2_ = bNeck_ = bHead_ = -1;
    bLClav_ = bLUArm_ = bLFArm_ = bLHand_ = -1;
    bRClav_ = bRUArm_ = bRFArm_ = bRHand_ = -1;
    bLThigh_ = bLCalf_ = bLFoot_ = bLToe_ = -1;
    bRThigh_ = bRCalf_ = bRFoot_ = bRToe_ = -1;
    bLButt_ = bRButt_ = bBelly_ = -1;
    leftFingerBones_.clear();
    rightFingerBones_.clear();
    softBodyNodes_.clear();
    softBodyBreastBoneCount_ = 0u;
    softBodyGluteBoneCount_ = 0u;
    softBodyBellyBoneCount_ = 0u;
    softBodyResetPending_ = true;
    smpBodyColliders_.clear();
    smpBodySampleVerts_.clear();
    smpBodySampleMorphs_.clear();
    smpChains_.clear();
    smpLateralLinks_.clear();
    smpLeaves_.clear();
    smpBoneMorphSummaries_.clear();
    smpMorphRadiusHash_ = 0;
    smpInitialized_ = false;
    smpResetPending_ = true;
    smpChainBoneTotal_ = 0u;
    smpPrewarmRemaining_ = 0u;
    smpSimTimeSeconds_ = 0.0f;
    lastWallClockNs_ = 0;
    boundStreamPageCount_ = 0;
    boundSkinnedVertexCount_ = 0;
    boundSkinnedClusterCount_ = 0;
    boundMorphEntryCount_ = 0;
    boundTotalPrevSlots_ = 0;
    dynamicPages_.clear();
    streamRuntimeStates_.clear();
    poseVersion_ = 1;
    scalpVertexCount_ = 0;
    scalpMorphEntryCount_ = 0u;
    headNodeWorldMatrix_ = float4x4::Identity();
    headNodeWorldMatrixInv_ = float4x4::Identity();
    scalpPublishedOnce_ = false;
}

void CharacterRigSubsystem::shutdown()
{
    clearRigData();
    activeClip_.reset();
    animationsSearchDir_.clear();
    skinStreamKernel_.clear();
    refitClustersKernel_.clear();
    publishScalpKernel_.clear();
    kernelsCompiled_ = false;
    device_ = nullptr;
    host_ = nullptr;
    world_ = nullptr;
}

bool CharacterRigSubsystem::hasActiveRigForScene(const scene::Scene* scene) const
{
    return rigLoaded_ && scene != nullptr && scene == observedScene_;
}

bool CharacterRigSubsystem::wantsContinuousAnimation(const scene::Scene* scene) const
{
    if (!hasActiveRigForScene(scene) || !controls_.enabled) {
        return false;
    }
    if (controls_.breathingEnabled) {
        return true;
    }
    if (controls_.posePreset == CharacterPosePreset::CatwalkWalk) {
        return true;
    }
    if (controls_.posePreset == CharacterPosePreset::AnimationClip &&
        activeClip_ && (activeClip_->valid() || activeClipOzzId_ != UINT32_MAX) && controls_.clipPlaying) {
        return true;
    }
    if (controls_.posePreset == CharacterPosePreset::AnimationStateMachine &&
        (controls_.clipPlaying || smBlendActive_)) {
        return true;
    }
    if (controls_.rootMotionMode != CharacterRootMotionMode::InPlace && controls_.clipPlaying) {
        return true;
    }
    if (crossFadeActive_) {
        return true;
    }
    if (controls_.idleMicroMotionEnabled && controls_.idleMicroMotionScale > 1e-4f &&
        controls_.posePreset != CharacterPosePreset::BindAPose &&
        controls_.posePreset != CharacterPosePreset::AnimationClip &&
        controls_.posePreset != CharacterPosePreset::AnimationStateMachine) {
        return true;
    }
    if (controls_.smpPhysicsEnabled && hasSmpPhysicsBodies()) {
        return true;
    }
    if (controls_.softBodyEnabled && hasSoftBodyBones()) {
        return true;
    }
    if (controls_.facialAnimationEnabled &&
        ((controls_.autoBlinkEnabled && hasFacialMorphs()) ||
         (controls_.eyeMicroSaccadesEnabled && hasEyeRig()) ||
         (controls_.facialPerformancePreset != CharacterFacialPerformancePreset::Off &&
          controls_.facialPerformancePlaying && hasFacialMorphs()) ||
         headGazeConverging_)) {
        return true;
    }
    if (controls_.inertialPostureEnabled &&
        (std::abs(inertialPitchRad_) > 1e-3f || std::abs(inertialPitchVelRad_) > 1e-3f ||
         std::abs(inertialBankRad_) > 1e-3f || std::abs(inertialBankVelRad_) > 1e-3f)) {
        return true;
    }
    if (controls_.motionControlMode != CharacterMotionControlMode::Off) {
        return true;
    }
    if (controls_.deadBlendingEnabled && ozzRuntime_.deadBlendStatus().active) {
        return true;
    }
    if (controls_.turnInPlaceEnabled && (turnInPlaceActive_ || turnInPlaceDwellSec_ > 1e-4f)) {
        return true;
    }
    if (controls_.handIkEnabled && controls_.propInteractMode != CharacterPropInteractMode::Off) {
        return true;
    }
    return false;
}

void CharacterRigSubsystem::resetSmpSimulation()
{
    smpResetPending_ = true;
    softBodyResetPending_ = true;
    smpPrewarmRemaining_ = controls_.smpPrewarmFrames;
    smpSimTimeSeconds_ = 0.0f;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
}

void CharacterRigSubsystem::setGazeCameraWorldPos(float3 worldPos)
{
    if (!std::isfinite(worldPos.x) || !std::isfinite(worldPos.y) || !std::isfinite(worldPos.z)) {
        return;
    }
    gazeCameraWorldPos_ = worldPos;
    hasGazeCameraWorldPos_ = true;
}

void CharacterRigSubsystem::triggerBlinkNow()
{
    const float t = (controls_.fixedTimeSeconds >= 0.0f) ? controls_.fixedTimeSeconds : animTimeSeconds_;
    manualBlinkTriggerStart_ = t;
    poseDirty_ = true;
}

void CharacterRigSubsystem::rebindActiveClipToSkeleton()
{
    activeClipTrackToBone_.clear();
    activeClipMatchedTrackCount_ = 0u;
    activeClipOzzId_ = UINT32_MAX;
    if (!activeClip_ || bones_.empty()) {
        return;
    }
    const bool isNativeOzz = !activeClip_->filePath.empty() &&
        activeClip_->filePath.filename().string().ends_with(kCharacterOzzAnimExtension);
    if (isNativeOzz) {
        if (ozzRuntime_.isReady()) {
            std::string ozzErr;
            auto ozzRes = ozzRuntime_.loadNativeOzzClip(activeClip_->filePath, &ozzErr);
            if (ozzRes) {
                activeClipOzzId_ = *ozzRes;
                activeClipMatchedTrackCount_ = ozzRuntime_.jointCount();
                activeClip_->durationSeconds = ozzRuntime_.clipDuration(activeClipOzzId_);
            } else {
                spdlog::warn("[CharacterOzz] Native clip rebind failed ({}): {}", activeClip_->filePath.string(), ozzErr);
            }
        }
        return;
    }
    if (!activeClip_->valid()) {
        return;
    }
    std::unordered_map<std::string_view, int32_t> boneLookup;
    boneLookup.reserve(bones_.size() * 2u);
    for (const auto& b : bones_) {
        boneLookup.emplace(b.name, static_cast<int32_t>(b.index));
    }
    activeClipTrackToBone_.assign(activeClip_->tracks.size(), -1);
    for (size_t i = 0u; i < activeClip_->tracks.size(); ++i) {
        const auto it = boneLookup.find(activeClip_->tracks[i].boneName);
        if (it != boneLookup.end()) {
            activeClipTrackToBone_[i] = it->second;
            ++activeClipMatchedTrackCount_;
        }
    }
    if (ozzRuntime_.isReady() && !ozzBaseBones_.empty()) {
        std::string ozzErr;
        auto ozzRes = ozzRuntime_.ensureClipFromMcAnim(*activeClip_, ozzBaseBones_, &ozzErr);
        if (ozzRes) {
            activeClipOzzId_ = *ozzRes;
        } else {
            spdlog::warn("[CharacterOzz] Clip '{}' bake failed (falling back to scalar): {}", activeClip_->name, ozzErr);
        }
    }
}

void CharacterRigSubsystem::rebindRigLogicToCharacter()
{
    faceSliderToDnaRaw_.clear();
    dnaRawBlinkL_ = dnaRawBlinkR_ = dnaRawLookUp_ = dnaRawLookDown_ = -1;
    dnaRawSquintL_ = dnaRawSquintR_ = dnaRawBrowUpL_ = dnaRawBrowUpR_ = -1;
    dnaRawBrowDownL_ = dnaRawBrowDownR_ = dnaRawBrowInL_ = dnaRawBrowInR_ = -1;
    dnaRawAah_ = dnaRawBigAah_ = dnaRawOh_ = dnaRawEee_ = dnaRawOohQ_ = -1;
    dnaRawMoodSurprise_ = dnaRawMoodFear_ = dnaRawMoodAnger_ = -1;
    dnaRawMoodHappy_ = dnaRawDialogueHappy_ = dnaRawMoodSad_ = dnaRawMoodPuzzled_ = -1;
    dnaRawEyeLeftL_ = dnaRawEyeRightL_ = dnaRawEyeUpL_ = dnaRawEyeDownL_ = -1;
    dnaRawEyeLeftR_ = dnaRawEyeRightR_ = dnaRawEyeUpR_ = dnaRawEyeDownR_ = -1;
    dnaAnimMapForehead_ = dnaAnimMapGlabella_ = -1;
    dnaAnimMapCrowsL_ = dnaAnimMapCrowsR_ = -1;
    dnaAnimMapNasoL_ = dnaAnimMapNasoR_ = -1;

    if (!rigLogicEvaluator_.loaded()) {
        rigLogicGuiValues_.clear();
        return;
    }

    // Bind DNA joints -> CharacterRig bones by exact name
    const auto& dnaJoints = rigLogicEvaluator_.jointOutputs();
    uint32_t boundJoints = 0u;
    for (uint16_t j = 0u; j < dnaJoints.size(); ++j) {
        const int32_t bIdx = findBone(dnaJoints[j].name);
        rigLogicEvaluator_.bindJointIndex(j, bIdx);
        if (bIdx >= 0) {
            ++boundJoints;
        }
    }

    // Bind DNA blendshape channels -> CharacterRig morph sliders by exact name
    std::unordered_map<std::string_view, uint32_t> sliderLookup;
    sliderLookup.reserve(morphSliders_.size() * 2u);
    for (const auto& s : morphSliders_) {
        sliderLookup.emplace(s.name, s.index);
    }
    const auto& dnaBs = rigLogicEvaluator_.blendShapeBindings();
    uint32_t boundBlendShapes = 0u;
    for (uint16_t i = 0u; i < dnaBs.size(); ++i) {
        const auto it = sliderLookup.find(dnaBs[i].name);
        const int32_t sIdx = (it != sliderLookup.end()) ? static_cast<int32_t>(it->second) : -1;
        rigLogicEvaluator_.bindBlendShapeSlider(i, sIdx);
        if (sIdx >= 0) {
            ++boundBlendShapes;
        }
    }

    // Map "Face" morph sliders -> DNA Raw Control indices for zero-lookup per-frame feeding
    for (const auto& s : morphSliders_) {
        if (s.group != "Face") {
            continue;
        }
        const int32_t rawIdx = rigLogicEvaluator_.findRawControlIndex(s.name);
        if (rawIdx >= 0) {
            faceSliderToDnaRaw_.emplace_back(s.index, static_cast<uint16_t>(rawIdx));
        }
    }

    dnaRawBlinkL_      = rigLogicEvaluator_.findRawControlIndex("BlinkLeft");
    dnaRawBlinkR_      = rigLogicEvaluator_.findRawControlIndex("BlinkRight");
    dnaRawLookUp_      = rigLogicEvaluator_.findRawControlIndex("LookUp");
    dnaRawLookDown_    = rigLogicEvaluator_.findRawControlIndex("LookDown");
    dnaRawSquintL_     = rigLogicEvaluator_.findRawControlIndex("SquintLeft");
    dnaRawSquintR_     = rigLogicEvaluator_.findRawControlIndex("SquintRight");
    dnaRawBrowUpL_     = rigLogicEvaluator_.findRawControlIndex("BrowUpLeft");
    dnaRawBrowUpR_     = rigLogicEvaluator_.findRawControlIndex("BrowUpRight");
    dnaRawBrowDownL_   = rigLogicEvaluator_.findRawControlIndex("BrowDownLeft");
    dnaRawBrowDownR_   = rigLogicEvaluator_.findRawControlIndex("BrowDownRight");
    dnaRawBrowInL_     = rigLogicEvaluator_.findRawControlIndex("BrowInLeft");
    dnaRawBrowInR_     = rigLogicEvaluator_.findRawControlIndex("BrowInRight");
    dnaRawAah_         = rigLogicEvaluator_.findRawControlIndex("Aah");
    dnaRawBigAah_      = rigLogicEvaluator_.findRawControlIndex("BigAah");
    dnaRawOh_          = rigLogicEvaluator_.findRawControlIndex("Oh");
    dnaRawEee_         = rigLogicEvaluator_.findRawControlIndex("Eee");
    dnaRawOohQ_        = rigLogicEvaluator_.findRawControlIndex("OohQ");
    dnaRawMoodSurprise_ = rigLogicEvaluator_.findRawControlIndex("MoodSurprise");
    dnaRawMoodFear_    = rigLogicEvaluator_.findRawControlIndex("MoodFear");
    dnaRawMoodAnger_   = rigLogicEvaluator_.findRawControlIndex("MoodAnger");
    dnaRawMoodHappy_   = rigLogicEvaluator_.findRawControlIndex("MoodHappy");
    dnaRawDialogueHappy_ = rigLogicEvaluator_.findRawControlIndex("DialogueHappy");
    dnaRawMoodSad_     = rigLogicEvaluator_.findRawControlIndex("MoodSad");
    dnaRawMoodPuzzled_ = rigLogicEvaluator_.findRawControlIndex("MoodPuzzled");
    dnaRawEyeLeftL_  = rigLogicEvaluator_.findRawControlIndex("EyeLookLeftL");
    dnaRawEyeRightL_ = rigLogicEvaluator_.findRawControlIndex("EyeLookRightL");
    dnaRawEyeUpL_    = rigLogicEvaluator_.findRawControlIndex("EyeLookUpL");
    dnaRawEyeDownL_  = rigLogicEvaluator_.findRawControlIndex("EyeLookDownL");
    dnaRawEyeLeftR_  = rigLogicEvaluator_.findRawControlIndex("EyeLookLeftR");
    dnaRawEyeRightR_ = rigLogicEvaluator_.findRawControlIndex("EyeLookRightR");
    dnaRawEyeUpR_    = rigLogicEvaluator_.findRawControlIndex("EyeLookUpR");
    dnaRawEyeDownR_  = rigLogicEvaluator_.findRawControlIndex("EyeLookDownR");

    const auto& ams = rigLogicEvaluator_.animatedMaps();
    for (size_t ai = 0u; ai < ams.size(); ++ai) {
        const std::string& nm = ams[ai].name;
        if (nm == "wrinkle_forehead")          { dnaAnimMapForehead_ = static_cast<int32_t>(ai); }
        else if (nm == "wrinkle_glabella")     { dnaAnimMapGlabella_ = static_cast<int32_t>(ai); }
        else if (nm == "wrinkle_crowsfeet_L")  { dnaAnimMapCrowsL_   = static_cast<int32_t>(ai); }
        else if (nm == "wrinkle_crowsfeet_R")  { dnaAnimMapCrowsR_   = static_cast<int32_t>(ai); }
        else if (nm == "wrinkle_nasolabial_L") { dnaAnimMapNasoL_    = static_cast<int32_t>(ai); }
        else if (nm == "wrinkle_nasolabial_R") { dnaAnimMapNasoR_    = static_cast<int32_t>(ai); }
    }

    const size_t guiCount = rigLogicEvaluator_.summary().guiControlCount;
    if (rigLogicGuiValues_.size() != guiCount) {
        rigLogicGuiValues_.assign(guiCount, 0.0f);
    }

    spdlog::info(
        "[CharacterRig] Bound OpenRigLogic DNA '{}' -> {}/{} joints, {}/{} blendshapes, {} face raw sliders",
        rigLogicEvaluator_.summary().dnaName,
        boundJoints,
        dnaJoints.size(),
        boundBlendShapes,
        dnaBs.size(),
        faceSliderToDnaRaw_.size());
}

Result<> CharacterRigSubsystem::loadRigLogicDna(
    const std::filesystem::path& dnaPath,
    std::string* outError)
{
    std::filesystem::path resolved = dnaPath;
    std::error_code ec;
    if (!resolved.empty() && !std::filesystem::is_regular_file(resolved, ec)) {
        if (!dnaSearchDir_.empty()) {
            const auto candidate = dnaSearchDir_ / resolved;
            if (std::filesystem::is_regular_file(candidate, ec)) {
                resolved = candidate;
            }
        }
        if (!std::filesystem::is_regular_file(resolved, ec)) {
            const auto repoCandidate = std::filesystem::path(PROJECT_SOURCE_DIR) / resolved;
            if (std::filesystem::is_regular_file(repoCandidate, ec)) {
                resolved = repoCandidate;
            }
        }
    }

    std::string loadErr;
    auto res = rigLogicEvaluator_.loadFromFile(resolved, &loadErr);
    if (!res) {
        lastLog_ = loadErr.empty() ? errorToString(res.error()) : loadErr;
        if (outError != nullptr) {
            *outError = lastLog_;
        }
        return res;
    }

    ++rigLogicSerial_;
    controls_.rigLogicDnaPath = resolved.lexically_normal().generic_string();
    rigLogicGuiValues_.assign(rigLogicEvaluator_.summary().guiControlCount, 0.0f);
    rebindRigLogicToCharacter();
    poseDirty_ = true;
    return {};
}

void CharacterRigSubsystem::unloadRigLogicDna()
{
    rigLogicEvaluator_.unload();
    rigLogicGuiValues_.clear();
    faceSliderToDnaRaw_.clear();
    dnaRawBlinkL_ = dnaRawBlinkR_ = dnaRawLookUp_ = dnaRawLookDown_ = -1;
    dnaRawSquintL_ = dnaRawSquintR_ = dnaRawBrowUpL_ = dnaRawBrowUpR_ = -1;
    dnaRawBrowDownL_ = dnaRawBrowDownR_ = dnaRawBrowInL_ = dnaRawBrowInR_ = -1;
    dnaRawAah_ = dnaRawBigAah_ = dnaRawOh_ = dnaRawEee_ = dnaRawOohQ_ = -1;
    dnaRawMoodSurprise_ = dnaRawMoodFear_ = dnaRawMoodAnger_ = -1;
    dnaRawMoodHappy_ = dnaRawDialogueHappy_ = dnaRawMoodSad_ = dnaRawMoodPuzzled_ = -1;
    dnaRawEyeLeftL_ = dnaRawEyeRightL_ = dnaRawEyeUpL_ = dnaRawEyeDownL_ = -1;
    dnaRawEyeLeftR_ = dnaRawEyeRightR_ = dnaRawEyeUpR_ = dnaRawEyeDownR_ = -1;
    dnaAnimMapForehead_ = dnaAnimMapGlabella_ = -1;
    dnaAnimMapCrowsL_ = dnaAnimMapCrowsR_ = -1;
    dnaAnimMapNasoL_ = dnaAnimMapNasoR_ = -1;
    ++rigLogicSerial_;
    controls_.rigLogicDnaPath.clear();
    poseDirty_ = true;
}

bool CharacterRigSubsystem::setRigLogicGuiControl(uint16_t guiIndex, float value)
{
    if (guiIndex >= rigLogicGuiValues_.size() || !std::isfinite(value)) {
        return false;
    }
    const float clamped = std::clamp(value, -1.0f, 1.0f);
    if (std::abs(rigLogicGuiValues_[guiIndex] - clamped) <= 1e-6f) {
        return false;
    }
    rigLogicGuiValues_[guiIndex] = clamped;
    poseDirty_ = true;
    return true;
}

bool CharacterRigSubsystem::setRigLogicGuiControlByName(std::string_view name, float value)
{
    const int32_t idx = rigLogicEvaluator_.findGuiControlIndex(name);
    if (idx < 0) {
        return false;
    }
    return setRigLogicGuiControl(static_cast<uint16_t>(idx), value);
}

void CharacterRigSubsystem::resetRigLogicGuiControls()
{
    bool changed = false;
    for (float& v : rigLogicGuiValues_) {
        if (std::abs(v) > 1e-6f) {
            v = 0.0f;
            changed = true;
        }
    }
    if (changed) {
        poseDirty_ = true;
    }
}

std::map<std::string, float> CharacterRigSubsystem::exportActiveRigLogicGuiControls(float epsilon) const
{
    std::map<std::string, float> out;
    const auto& names = rigLogicEvaluator_.guiControlNames();
    const size_t n = std::min(names.size(), rigLogicGuiValues_.size());
    for (size_t i = 0u; i < n; ++i) {
        if (std::abs(rigLogicGuiValues_[i]) > epsilon) {
            out.emplace(names[i], rigLogicGuiValues_[i]);
        }
    }
    return out;
}

void CharacterRigSubsystem::triggerPoseCrossFade(float durationSeconds)
{
    const float dur = (durationSeconds >= 0.0f)
        ? durationSeconds
        : std::clamp(controls_.clipCrossFadeDurationSec, 0.0f, 1.5f);
    if (dur <= 1e-4f || !rigLoaded_ || bones_.empty()) {
        crossFadeActive_ = false;
        crossFadeFromTrs_.clear();
        ozzRuntime_.clearSnapshot();
        return;
    }
    if (lastEvalUsedOzz_ && ozzRuntime_.isReady()) {
        ozzRuntime_.captureSnapshotFromWorking();
        // Also populate lastEvaluatedLocalMats_ once in case the target pose is procedural/legacy
        if (lastEvaluatedLocalMats_.size() != bones_.size()) {
            lastEvaluatedLocalMats_.resize(bones_.size());
            for (size_t i = 0u; i < bones_.size(); ++i) {
                lastEvaluatedLocalMats_[i] = bones_[i].restLocal;
            }
        }
        ozzRuntime_.exportWorkingToLocalMats(lastEvaluatedLocalMats_);
    } else if (lastEvaluatedLocalMats_.size() == bones_.size()) {
        if (ozzRuntime_.isReady()) {
            ozzRuntime_.captureSnapshotFromLocalMats(lastEvaluatedLocalMats_);
        }
    } else {
        crossFadeActive_ = false;
        crossFadeFromTrs_.clear();
        ozzRuntime_.clearSnapshot();
        return;
    }
    crossFadeFromTrs_.resize(bones_.size());
    for (size_t i = 0u; i < bones_.size(); ++i) {
        crossFadeFromTrs_[i] = animDecomposeMat4(lastEvaluatedLocalMats_[i]);
    }
    crossFadeElapsedSec_ = 0.0f;
    crossFadeDurationSec_ = dur;
    crossFadeActive_ = true;
    poseDirty_ = true;
}

Result<> CharacterRigSubsystem::loadAnimationClip(
    const std::filesystem::path& clipPath,
    bool switchToClipMode,
    bool crossFade,
    std::string* outError)
{
    std::filesystem::path resolved = clipPath;
    std::error_code ec;
    if (!std::filesystem::is_regular_file(resolved, ec)) {
        resolved = resolveCharacterAnimationClipPath(clipPath.string(), animationsSearchDir_);
    }
    if (resolved.empty() || !std::filesystem::is_regular_file(resolved, ec)) {
        const std::string msg = "CharacterRigSubsystem: animation clip not found: " + clipPath.string();
        lastLog_ = msg;
        if (outError != nullptr) { *outError = msg; }
        return makeError(Error::InvalidArgument);
    }

    const bool isNativeOzz = resolved.filename().string().ends_with(kCharacterOzzAnimExtension);
    std::shared_ptr<CharacterAnimationClip> nextClip;
    uint32_t nativeOzzId = UINT32_MAX;
    if (isNativeOzz) {
        if (!ozzRuntime_.isReady()) {
            const std::string msg = "CharacterRigSubsystem: native .ozz clip requires an active ozz skeleton";
            lastLog_ = msg;
            if (outError != nullptr) { *outError = msg; }
            return makeError(Error::Unsupported);
        }
        std::string ozzErr;
        auto ozzRes = ozzRuntime_.loadNativeOzzClip(resolved, &ozzErr);
        if (!ozzRes) {
            lastLog_ = ozzErr.empty() ? errorToString(ozzRes.error()) : ozzErr;
            if (outError != nullptr) { *outError = lastLog_; }
            return makeError(ozzRes.error());
        }
        nativeOzzId = *ozzRes;
        nextClip = std::make_shared<CharacterAnimationClip>();
        nextClip->filePath = resolved;
        nextClip->name = resolved.stem().string();
        nextClip->label = nextClip->name + " [ozz]";
        nextClip->category = "Ozz";
        nextClip->flags = kCharacterAnimFlagLoopingHint;
        nextClip->durationSeconds = ozzRuntime_.clipDuration(nativeOzzId);
        nextClip->sampleRateHz = 30.0f;
        nextClip->frameCount = std::max(1u, static_cast<uint32_t>(std::lround(nextClip->durationSeconds * 30.0f)) + 1u);
    } else {
        std::string loadErr;
        auto loaded = CharacterAnimationClip::loadFromFile(resolved, &loadErr);
        if (!loaded) {
            lastLog_ = loadErr.empty() ? errorToString(loaded.error()) : loadErr;
            if (outError != nullptr) { *outError = lastLog_; }
            return makeError(loaded.error());
        }
        nextClip = std::make_shared<CharacterAnimationClip>(std::move(*loaded));
    }

    if (crossFade && poseEvaluated_) {
        triggerPoseCrossFade();
    }

    activeClip_ = std::move(nextClip);
    ++activeClipSerial_;
    clipTimeSeconds_ = 0.0f;
    controls_.animationClipPath = resolved.generic_string();
    controls_.clipLoop = activeClip_->loopHint();
    if (switchToClipMode) {
        controls_.posePreset = CharacterPosePreset::AnimationClip;
    }
    if (isNativeOzz) {
        activeClipTrackToBone_.clear();
        activeClipOzzId_ = nativeOzzId;
        activeClipMatchedTrackCount_ = ozzRuntime_.jointCount();
    } else {
        rebindActiveClipToSkeleton();
    }
    poseDirty_ = true;

    spdlog::info(
        "[CharacterRig] Loaded clip '{}' ({:.2f}s @ {:.1f}Hz, {} frames, {}/{} tracks, ozzId={})",
        activeClip_->label,
        activeClip_->durationSeconds,
        activeClip_->sampleRateHz,
        activeClip_->frameCount,
        activeClipMatchedTrackCount_,
        activeClip_->tracks.size(),
        activeClipOzzId_ != UINT32_MAX ? static_cast<int>(activeClipOzzId_) : -1);
    return {};
}

void CharacterRigSubsystem::unloadAnimationClip()
{
    if (controls_.posePreset == CharacterPosePreset::AnimationClip) {
        triggerPoseCrossFade();
        controls_.posePreset = CharacterPosePreset::RelaxedStudio;
    }
    activeClip_.reset();
    activeClipTrackToBone_.clear();
    activeClipMatchedTrackCount_ = 0u;
    activeClipOzzId_ = UINT32_MAX;
    ++activeClipSerial_;
    clipTimeSeconds_ = 0.0f;
    controls_.animationClipPath.clear();
    poseDirty_ = true;
}

void CharacterRigSubsystem::setClipTimeSeconds(float timeSeconds)
{
    if (!std::isfinite(timeSeconds)) {
        return;
    }
    if (activeClip_ && (activeClip_->valid() || activeClipOzzId_ != UINT32_MAX)) {
        clipTimeSeconds_ = activeClip_->wrapOrClampTime(timeSeconds, controls_.clipLoop);
    } else {
        clipTimeSeconds_ = std::max(0.0f, timeSeconds);
    }
    poseDirty_ = true;
}

void CharacterRigSubsystem::initDefaultStateMachineBindings()
{
    for (size_t i = 0u; i < kCharacterAnimStateCount; ++i) {
        if (!smStateClipNames_[i].empty()) {
            continue;
        }
        const auto state = static_cast<CharacterAnimStateId>(i);
        const auto cands = characterAnimStateDefaultClipCandidates(state);
        for (const std::string_view cand : cands) {
            const auto resolved = resolveCharacterAnimationClipPath(cand, animationsSearchDir_);
            if (!resolved.empty()) {
                smStateClipNames_[i] = std::string(cand);
                break;
            }
        }
        if (smStateClipNames_[i].empty() && !cands.empty()) {
            smStateClipNames_[i] = std::string(cands.front());
        }
    }
}

void CharacterRigSubsystem::rebindClipBankToSkeleton()
{
    if (bones_.empty() || clipBank_.empty()) {
        return;
    }
    std::unordered_map<std::string_view, int32_t> boneLookup;
    boneLookup.reserve(bones_.size() * 2u);
    for (const auto& b : bones_) {
        boneLookup.emplace(b.name, static_cast<int32_t>(b.index));
    }
    for (auto& [key, entry] : clipBank_) {
        if (!entry || !entry->clip) {
            continue;
        }
        entry->ozzClipId = UINT32_MAX;
        entry->ozzAdditiveClipId = UINT32_MAX;
        const bool isNativeOzz = !entry->clip->filePath.empty() &&
            entry->clip->filePath.filename().string().ends_with(kCharacterOzzAnimExtension);
        if (isNativeOzz) {
            if (ozzRuntime_.isReady()) {
                std::string ozzErr;
                auto ozzRes = ozzRuntime_.loadNativeOzzClip(entry->clip->filePath, &ozzErr);
                if (ozzRes) {
                    entry->ozzClipId = *ozzRes;
                    entry->matchedTrackCount = ozzRuntime_.jointCount();
                }
            }
            continue;
        }
        if (!entry->clip->valid()) {
            continue;
        }
        entry->trackToBone.assign(entry->clip->tracks.size(), -1);
        entry->matchedTrackCount = 0u;
        for (size_t i = 0u; i < entry->clip->tracks.size(); ++i) {
            const auto it = boneLookup.find(entry->clip->tracks[i].boneName);
            if (it != boneLookup.end()) {
                entry->trackToBone[i] = it->second;
                ++entry->matchedTrackCount;
            }
        }
        if (ozzRuntime_.isReady() && !ozzBaseBones_.empty()) {
            std::string ozzErr;
            auto ozzRes = ozzRuntime_.ensureClipFromMcAnim(*entry->clip, ozzBaseBones_, &ozzErr);
            if (ozzRes) {
                entry->ozzClipId = *ozzRes;
            }
        }
    }
}

const CharacterRigSubsystem::BoundAnimClip* CharacterRigSubsystem::resolveAndLoadBoundClip(
    std::string_view clipNameOrPath,
    std::string* outError)
{
    if (clipNameOrPath.empty()) {
        if (outError != nullptr) { *outError = "Empty clip name or path."; }
        return nullptr;
    }
    std::string key(clipNameOrPath);
    if (const auto it = clipBank_.find(key); it != clipBank_.end() && it->second && it->second->clip &&
        (it->second->clip->valid() || it->second->ozzClipId != UINT32_MAX)) {
        return it->second.get();
    }

    std::filesystem::path resolved(clipNameOrPath);
    std::error_code ec;
    if (!std::filesystem::is_regular_file(resolved, ec)) {
        resolved = resolveCharacterAnimationClipPath(clipNameOrPath, animationsSearchDir_);
    }
    if (resolved.empty() || !std::filesystem::is_regular_file(resolved, ec)) {
        if (outError != nullptr) {
            *outError = "Animation clip not found: " + key;
        }
        return nullptr;
    }

    const std::string canonicalKey = resolved.generic_string();
    if (const auto it = clipBank_.find(canonicalKey); it != clipBank_.end() && it->second && it->second->clip &&
        (it->second->clip->valid() || it->second->ozzClipId != UINT32_MAX)) {
        return it->second.get();
    }

    auto bound = std::make_unique<BoundAnimClip>();
    const bool isNativeOzz = resolved.filename().string().ends_with(kCharacterOzzAnimExtension);
    if (isNativeOzz) {
        if (!ozzRuntime_.isReady()) {
            if (outError != nullptr) { *outError = "Native .ozz clip requires active ozz skeleton."; }
            return nullptr;
        }
        std::string ozzErr;
        auto ozzRes = ozzRuntime_.loadNativeOzzClip(resolved, &ozzErr);
        if (!ozzRes) {
            if (outError != nullptr) { *outError = ozzErr.empty() ? std::string(errorToString(ozzRes.error())) : ozzErr; }
            return nullptr;
        }
        bound->ozzClipId = *ozzRes;
        bound->matchedTrackCount = ozzRuntime_.jointCount();
        bound->clip = std::make_shared<CharacterAnimationClip>();
        bound->clip->filePath = resolved;
        bound->clip->name = resolved.stem().string();
        bound->clip->label = bound->clip->name + " [ozz]";
        bound->clip->category = "Ozz";
        bound->clip->flags = kCharacterAnimFlagLoopingHint;
        bound->clip->durationSeconds = ozzRuntime_.clipDuration(bound->ozzClipId);
        bound->clip->sampleRateHz = 30.0f;
        bound->clip->frameCount = std::max(1u, static_cast<uint32_t>(std::lround(bound->clip->durationSeconds * 30.0f)) + 1u);
    } else {
        std::string loadErr;
        auto loaded = CharacterAnimationClip::loadFromFile(resolved, &loadErr);
        if (!loaded) {
            if (outError != nullptr) {
                *outError = loadErr.empty() ? std::string(errorToString(loaded.error())) : loadErr;
            }
            return nullptr;
        }

        bound->clip = std::make_shared<CharacterAnimationClip>(std::move(*loaded));
        if (!bones_.empty()) {
            std::unordered_map<std::string_view, int32_t> boneLookup;
            boneLookup.reserve(bones_.size() * 2u);
            for (const auto& b : bones_) {
                boneLookup.emplace(b.name, static_cast<int32_t>(b.index));
            }
            bound->trackToBone.assign(bound->clip->tracks.size(), -1);
            for (size_t i = 0u; i < bound->clip->tracks.size(); ++i) {
                const auto it = boneLookup.find(bound->clip->tracks[i].boneName);
                if (it != boneLookup.end()) {
                    bound->trackToBone[i] = it->second;
                    ++bound->matchedTrackCount;
                }
            }
        }
        if (ozzRuntime_.isReady() && !ozzBaseBones_.empty()) {
            std::string ozzErr;
            auto ozzRes = ozzRuntime_.ensureClipFromMcAnim(*bound->clip, ozzBaseBones_, &ozzErr);
            if (ozzRes) {
                bound->ozzClipId = *ozzRes;
            } else {
                spdlog::warn("[CharacterOzz] State clip '{}' bake failed (scalar fallback): {}", bound->clip->name, ozzErr);
            }
        }
    }

    spdlog::info(
        "[CharacterRig][AnimSM] Cached clip '{}' ({:.2f}s @ {:.1f}Hz, {}/{} tracks, ozzId={}, turnYaw={:+.0f}deg)",
        bound->clip->label,
        bound->clip->durationSeconds,
        bound->clip->sampleRateHz,
        bound->matchedTrackCount,
        bound->clip->tracks.size(),
        bound->ozzClipId != UINT32_MAX ? static_cast<int>(bound->ozzClipId) : -1,
        bound->clip->turnYawDeg);

    const BoundAnimClip* ptr = bound.get();
    clipBank_.emplace(key, std::move(bound));
    return ptr;
}

const CharacterRigSubsystem::BoundAnimClip* CharacterRigSubsystem::resolveBoundClipForState(
    CharacterAnimStateId state,
    std::string_view clipOverride)
{
    if (!clipOverride.empty()) {
        if (const auto* b = resolveAndLoadBoundClip(clipOverride)) {
            return b;
        }
    }
    const size_t idx = static_cast<size_t>(state);
    if (idx < kCharacterAnimStateCount && !smStateClipNames_[idx].empty()) {
        if (const auto* b = resolveAndLoadBoundClip(smStateClipNames_[idx])) {
            return b;
        }
    }
    for (const std::string_view cand : characterAnimStateDefaultClipCandidates(state)) {
        if (const auto* b = resolveAndLoadBoundClip(cand)) {
            if (idx < kCharacterAnimStateCount) {
                smStateClipNames_[idx] = std::string(cand);
            }
            return b;
        }
    }
    return nullptr;
}

void CharacterRigSubsystem::sampleBoundClipToLocalMats(
    const BoundAnimClip& bound,
    float clipTimeSeconds,
    bool loop,
    std::vector<float4x4>& outLocalMats) const
{
    const size_t n = bones_.size();
    outLocalMats.resize(n);
    for (size_t i = 0u; i < n; ++i) {
        outLocalMats[i] = bones_[i].restLocal;
    }
    if (!bound.clip || !bound.clip->valid()) {
        return;
    }
    uint32_t f0 = 0u, f1 = 0u;
    float frameAlpha = 0.0f;
    const float wrappedT = bound.clip->wrapOrClampTime(clipTimeSeconds, loop);
    bound.clip->resolveFrameBracket(wrappedT, loop, f0, f1, frameAlpha);
    const size_t trackCount = std::min(bound.clip->tracks.size(), bound.trackToBone.size());
    for (size_t ti = 0u; ti < trackCount; ++ti) {
        const int32_t boneIdx = bound.trackToBone[ti];
        if (boneIdx < 0 || static_cast<size_t>(boneIdx) >= n) {
            continue;
        }
        const auto sample = bound.clip->sampleTrack(static_cast<uint32_t>(ti), f0, f1, frameAlpha);
        const AnimDecomposedTrs& rest = bones_[boneIdx].restTrs;
        const float3 pos = sample.hasPos ? (rest.pos + sample.posDelta) : rest.pos;
        const AnimQuat rot = sample.hasRot
            ? (sample.rotRestRelative ? animQuatNormalize(animQuatMul(rest.rot, sample.rot)) : sample.rot)
            : rest.rot;
        const float3 scl = sample.hasScale
            ? float3(rest.scale.x * sample.scaleMult.x, rest.scale.y * sample.scaleMult.y, rest.scale.z * sample.scaleMult.z)
            : rest.scale;
        outLocalMats[boneIdx] = animMat4FromTrs(pos, rot, scl);
    }
}

void CharacterRigSubsystem::rebuildTimelineIfNeeded()
{
    if (smBuiltTimelinePreset_ == controls_.animTimelinePreset &&
        (controls_.animTimelinePreset == CharacterAnimTimelinePreset::Off || !smTimelineSegments_.empty())) {
        return;
    }
    smBuiltTimelinePreset_ = controls_.animTimelinePreset;
    smTimelineSegments_ = buildCharacterAnimTimeline(controls_.animTimelinePreset);
    smTimelineTotalSec_ = 0.0f;
    for (const auto& seg : smTimelineSegments_) {
        smTimelineTotalSec_ += std::max(seg.durationSec, 0.05f);
    }
    smLastTimelineSegIdx_ = -1;
}

Result<> CharacterRigSubsystem::requestAnimState(
    CharacterAnimStateId state,
    float blendDurationSec,
    bool switchToStateMachine,
    std::string* outError)
{
    if (static_cast<size_t>(state) >= kCharacterAnimStateCount) {
        if (outError != nullptr) { *outError = "Invalid animation state ID."; }
        return makeError(Error::InvalidArgument);
    }

    initDefaultStateMachineBindings();
    const BoundAnimClip* nextBound = resolveBoundClipForState(state);
    if (nextBound == nullptr || !nextBound->clip ||
        (!nextBound->clip->valid() && nextBound->ozzClipId == UINT32_MAX)) {
        const std::string msg = std::string("CharacterRigSubsystem: no clip available for state '") +
            characterAnimStateDisplayName(state) + "'";
        lastLog_ = msg;
        if (outError != nullptr) { *outError = msg; }
        return makeError(Error::InvalidArgument);
    }

    const bool wasInStateMachine = (controls_.posePreset == CharacterPosePreset::AnimationStateMachine);
    const bool wasInTimeline = wasInStateMachine && (controls_.animTimelinePreset != CharacterAnimTimelinePreset::Off);
    const CharacterAnimStateId prevState = smCurrent_.state;
    const float blendScale = std::clamp(controls_.animStateBlendScale, 0.25f, 2.5f);
    const float resolvedBlend = (blendDurationSec >= 0.0f)
        ? std::clamp(blendDurationSec, 0.0f, 1.5f)
        : std::clamp(characterAnimDefaultBlendSec(prevState, state) * blendScale, 0.05f, 1.5f);

    // Phase-match normalized stride cycle on cyclic locomotion transitions (Walk <-> Run)
    float startClipTime = 0.0f;
    if (wasInStateMachine && !wasInTimeline && smCurrent_.bound != nullptr &&
        smCurrent_.bound->clip->durationSeconds > 1e-4f &&
        characterAnimStateIsCyclicLocomotion(prevState) &&
        characterAnimStateIsCyclicLocomotion(state)) {
        const float phase = std::fmod(smCurrent_.clipTimeSec / smCurrent_.bound->clip->durationSeconds, 1.0f);
        startClipTime = (phase < 0.0f ? phase + 1.0f : phase) * nextBound->clip->durationSeconds;
    }

    // Set up seamless M6.1 Orangeduck SoA Dead Blending (momentum-preserving single-sample cut!)
    // OR legacy C2 quintic dual-clip / snapshot cross-fade when Dead Blending is disabled.
    const bool useDeadBlendCut = controls_.deadBlendingEnabled && ozzRuntime_.isReady() &&
        lastEvalUsedOzz_ && resolvedBlend > 1e-4f && poseEvaluated_ && !bones_.empty();
    if (useDeadBlendCut) {
        ozzRuntime_.triggerDeadBlend(
            std::clamp(controls_.deadBlendHalflifeSec, 0.03f, 0.35f),
            std::clamp(controls_.deadBlendDurationSec > 1e-3f ? controls_.deadBlendDurationSec : resolvedBlend, 0.08f, 0.55f));
        smBlendActive_ = false;
        smHasOutgoing_ = false;
        smBlendFromSnapshotActive_ = false;
        smBlendFromSnapshot_.clear();
    } else if (resolvedBlend > 1e-4f && poseEvaluated_ &&
        (lastEvalUsedOzz_ || lastEvaluatedLocalMats_.size() == bones_.size()) && !bones_.empty()) {
        const bool canLiveDualBlend = wasInStateMachine && !wasInTimeline &&
            !smBlendActive_ && smCurrent_.bound != nullptr && smCurrent_.bound->clip;
        if (canLiveDualBlend) {
            smOutgoing_ = smCurrent_;
            smHasOutgoing_ = true;
            smBlendFromSnapshotActive_ = false;
            smBlendFromSnapshot_.clear();
        } else {
            if (lastEvalUsedOzz_ && ozzRuntime_.isReady()) {
                ozzRuntime_.captureSnapshotFromWorking();
                if (lastEvaluatedLocalMats_.size() != bones_.size()) {
                    lastEvaluatedLocalMats_.resize(bones_.size());
                    for (size_t i = 0u; i < bones_.size(); ++i) {
                        lastEvaluatedLocalMats_[i] = bones_[i].restLocal;
                    }
                }
                ozzRuntime_.exportWorkingToLocalMats(lastEvaluatedLocalMats_);
            } else if (ozzRuntime_.isReady() && lastEvaluatedLocalMats_.size() == bones_.size()) {
                ozzRuntime_.captureSnapshotFromLocalMats(lastEvaluatedLocalMats_);
            }
            smBlendFromSnapshot_.resize(bones_.size());
            for (size_t i = 0u; i < bones_.size(); ++i) {
                smBlendFromSnapshot_[i] = animDecomposeMat4(lastEvaluatedLocalMats_[i]);
            }
            smBlendFromSnapshotActive_ = true;
            smHasOutgoing_ = false;
        }
        smBlendElapsedSec_ = 0.0f;
        smBlendDurationSec_ = resolvedBlend;
        smBlendActive_ = true;
    } else {
        smBlendActive_ = false;
        smHasOutgoing_ = false;
        smBlendFromSnapshotActive_ = false;
    }

    const bool oneShot = characterAnimStateIsOneShot(state);
    if (!oneShot) {
        smReturnState_ = state;
    } else if (!characterAnimStateIsOneShot(prevState)) {
        smReturnState_ = prevState;
    } else {
        smReturnState_ = CharacterAnimStateId::Idle;
    }

    float yawDelta = nextBound->clip->turnYawDeg;
    if (std::abs(yawDelta) < 1e-3f) {
        yawDelta = characterAnimStateDefaultYawDeltaDeg(state);
    }

    smCurrent_.state = state;
    smCurrent_.clipKey = nextBound->clip->name;
    smCurrent_.bound = nextBound;
    smCurrent_.clipTimeSec = startClipTime;
    smCurrent_.playbackSpeed = 1.0f;
    smCurrent_.loop = !oneShot && nextBound->clip->loopHint();
    smCurrent_.turnYawStartDeg = smHeadingYawDeg_;
    smCurrent_.turnYawDeltaDeg = yawDelta;

    controls_.animTargetState = state;
    controls_.animTimelinePreset = CharacterAnimTimelinePreset::Off;
    if (switchToStateMachine) {
        controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
    }
    ++smStateSerial_;
    poseDirty_ = true;

    spdlog::info(
        "[CharacterRig][AnimSM] State '{}' -> '{}' (clip='{}', blend={:.2f}s, liveDual={}, yawDelta={:+.0f}deg)",
        characterAnimStateDisplayName(prevState),
        characterAnimStateDisplayName(state),
        nextBound->clip->label,
        resolvedBlend,
        smHasOutgoing_ ? "true" : "snapshot",
        yawDelta);
    return {};
}

Result<> CharacterRigSubsystem::setAnimStateClipBinding(
    CharacterAnimStateId state,
    std::string_view clipNameOrPath,
    std::string* outError)
{
    const size_t idx = static_cast<size_t>(state);
    if (idx >= kCharacterAnimStateCount) {
        if (outError != nullptr) { *outError = "Invalid animation state ID."; }
        return makeError(Error::InvalidArgument);
    }
    const BoundAnimClip* bound = resolveAndLoadBoundClip(clipNameOrPath, outError);
    if (bound == nullptr) {
        return makeError(Error::InvalidArgument);
    }
    smStateClipNames_[idx] = bound->clip->name;
    if (controls_.posePreset == CharacterPosePreset::AnimationStateMachine &&
        controls_.animTimelinePreset == CharacterAnimTimelinePreset::Off &&
        smCurrent_.state == state) {
        return requestAnimState(state, -1.0f, true, outError);
    }
    poseDirty_ = true;
    return {};
}

std::string CharacterRigSubsystem::animStateClipBinding(CharacterAnimStateId state) const
{
    const size_t idx = static_cast<size_t>(state);
    return (idx < kCharacterAnimStateCount) ? smStateClipNames_[idx] : std::string{};
}

void CharacterRigSubsystem::setAnimTimelinePreset(
    CharacterAnimTimelinePreset preset,
    bool switchToStateMachine,
    bool resetTime)
{
    const bool changed = (controls_.animTimelinePreset != preset);
    controls_.animTimelinePreset = preset;
    if (switchToStateMachine) {
        if (controls_.posePreset != CharacterPosePreset::AnimationStateMachine && poseEvaluated_) {
            triggerPoseCrossFade();
        }
        controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
    }
    rebuildTimelineIfNeeded();
    if (resetTime || changed) {
        smTimelineTimeSec_ = 0.0f;
        smTimelineLoopCount_ = 0u;
        smLastTimelineSegIdx_ = -1;
        if (preset != CharacterAnimTimelinePreset::Off) {
            smHeadingYawDeg_ = 0.0f;
            smBlendActive_ = false;
            smHasOutgoing_ = false;
            smBlendFromSnapshotActive_ = false;
        }
    }
    ++smStateSerial_;
    poseDirty_ = true;
}

void CharacterRigSubsystem::setAnimTimelineTimeSeconds(float timeSeconds)
{
    if (!std::isfinite(timeSeconds)) {
        return;
    }
    rebuildTimelineIfNeeded();
    if (smTimelineTotalSec_ > 1e-4f) {
        if (controls_.animTimelineLoop) {
            float wrapped = std::fmod(timeSeconds, smTimelineTotalSec_);
            if (wrapped < 0.0f) { wrapped += smTimelineTotalSec_; }
            smTimelineTimeSec_ = wrapped;
        } else {
            smTimelineTimeSec_ = std::clamp(timeSeconds, 0.0f, smTimelineTotalSec_);
        }
    } else {
        smTimelineTimeSec_ = std::max(0.0f, timeSeconds);
    }
    ++smStateSerial_;
    poseDirty_ = true;
}

void CharacterRigSubsystem::resetAnimStateMachineHeading()
{
    if (poseEvaluated_ && lastEvaluatedLocalMats_.size() == bones_.size()) {
        triggerPoseCrossFade(0.32f);
    }
    smHeadingYawDeg_ = 0.0f;
    smCurrent_.turnYawStartDeg = 0.0f;
    smCurrent_.turnYawDeltaDeg = 0.0f;
    rootWorldYawDeg_ = 0.0f;
    ++smStateSerial_;
    poseDirty_ = true;
}

void CharacterRigSubsystem::resetRootMotionPose()
{
    rootMotionInitialized_ = false;
    rootMotionResetPending_ = true;
    rootWorldPos_ = float3(0.0f, 0.0f, 0.0f);
    rootWorldVel_ = float3(0.0f, 0.0f, 0.0f);
    rootWorldYawDeg_ = 0.0f;
    smHeadingYawDeg_ = 0.0f;
    smCurrent_.turnYawStartDeg = 0.0f;
    smCurrent_.turnYawDeltaDeg = 0.0f;
    rootSmoothedSpeedMps_ = 0.0f;
    rootTotalDistanceMeters_ = 0.0f;
    rootPrevFootLocalFwd_ = {0.0f, 0.0f};
    rootPrevFootLocalValid_ = false;
    runwayPhase_ = RunwayPathPhase::OutboundWalk;
    runwayPhaseElapsedSec_ = 0.0f;
    runwayLapCount_ = 0u;
    rootPathPhaseLabel_.clear();
    footLockResetPending_ = true;
    smpResetPending_ = true;
    softBodyResetPending_ = true;
    inertialInitialized_ = false;
    inertialPitchRad_ = 0.0f;
    inertialPitchVelRad_ = 0.0f;
    inertialBankRad_ = 0.0f;
    inertialBankVelRad_ = 0.0f;
    inertialOrientYawRad_ = 0.0f;
    turnInPlaceActive_ = false;
    turnInPlaceDwellSec_ = 0.0f;
    turnInPlaceCooldownSec_ = 0.0f;
    resetHistoryNextFrame_ = true;
    ++smStateSerial_;
    poseDirty_ = true;
}

void CharacterRigSubsystem::setRootWorldPose(float3 worldPos, float headingYawDeg, bool resetVelocity)
{
    auto wrapDeg = [](float deg) -> float {
        float w = std::fmod(deg + 180.0f, 360.0f);
        if (w < 0.0f) { w += 360.0f; }
        return w - 180.0f;
    };
    const float yaw = wrapDeg(headingYawDeg);
    rootWorldPos_ = worldPos;
    rootWorldYawDeg_ = yaw;
    smHeadingYawDeg_ = yaw;
    smCurrent_.turnYawStartDeg = yaw;
    smCurrent_.turnYawDeltaDeg = 0.0f;
    if (resetVelocity) {
        rootWorldVel_ = float3(0.0f, 0.0f, 0.0f);
        rootSmoothedSpeedMps_ = 0.0f;
        rootTotalDistanceMeters_ = 0.0f;
        inertialInitialized_ = false;
        inertialPitchRad_ = 0.0f;
        inertialPitchVelRad_ = 0.0f;
        inertialBankRad_ = 0.0f;
        inertialBankVelRad_ = 0.0f;
        inertialOrientYawRad_ = 0.0f;
        simBone_.reset(worldPos, yaw * kDegToRad);
        motionControlResetPending_ = true;
        motionPrevPoseFeaturesValid_ = false;
    } else if (simBone_.initialized) {
        simBone_.worldPos = worldPos;
        simBone_.worldYawRad = motionWrapAngleRad(yaw * kDegToRad);
    }
    turnInPlaceActive_ = false;
    turnInPlaceDwellSec_ = 0.0f;
    turnInPlaceCooldownSec_ = 0.0f;
    rootMotionInitialized_ = true;
    rootMotionResetPending_ = false;
    rootPrevFootLocalValid_ = false;
    footLockResetPending_ = true;
    smpResetPending_ = true;
    softBodyResetPending_ = true;
    resetHistoryNextFrame_ = true;
    ++smStateSerial_;
    poseDirty_ = true;
}

void CharacterRigSubsystem::clearWalkableTerrainGrid()
{
    terrainWalkableTris_.clear();
    terrainGridCellOffsets_.clear();
    terrainGridTriIndices_.clear();
    terrainGridMinX_ = 0.0f;
    terrainGridMinZ_ = 0.0f;
    terrainGridCellSize_ = 0.16f;
    terrainGridCellsX_ = 0u;
    terrainGridCellsZ_ = 0u;
}

void CharacterRigSubsystem::buildWalkableTerrainGrid(const scene::Scene& scene)
{
    clearWalkableTerrainGrid();

    std::unordered_set<int32_t> skinnedPrims;
    skinnedPrims.reserve(meshSkins_.size() * 2u + 4u);
    for (const auto& ms : meshSkins_) {
        if (ms.renderPrimitiveIndex >= 0) {
            skinnedPrims.insert(ms.renderPrimitiveIndex);
        }
    }

    const auto& rNodes = scene.renderNodes();
    const auto& rPrims = scene.renderPrimitives();
    float minX =  1e9f, maxX = -1e9f;
    float minZ =  1e9f, maxZ = -1e9f;

    for (size_t ni = 0u; ni < rNodes.size(); ++ni) {
        const auto& rn = rNodes[ni];
        if (rn.renderPrimitiveIndex < 0 ||
            static_cast<size_t>(rn.renderPrimitiveIndex) >= rPrims.size()) {
            continue;
        }
        if (skinnedPrims.find(rn.renderPrimitiveIndex) != skinnedPrims.end()) {
            continue;
        }
        const auto& prim = rPrims[static_cast<size_t>(rn.renderPrimitiveIndex)];
        if (prim.positions.empty() || prim.indices.size() < 3u) {
            continue;
        }
        // M5.4C / M5.5B Exclude non-walkable handrail tubes, balustrades, pedestals & handheld props from ground raycasting
        if (containsCaseInsensitive(prim.name, "handrail") ||
            containsCaseInsensitive(prim.name, "balustrade") ||
            containsCaseInsensitive(prim.name, "pedestal") ||
            containsCaseInsensitive(prim.name, "prop_") ||
            containsCaseInsensitive(prim.name, "lantern") ||
            containsCaseInsensitive(prim.name, "staff")) {
            continue;
        }

        // Compute world bounds of this static node to skip tiny elevated floating props/accessories
        float nMinX = 1e9f, nMaxX = -1e9f, nMinY = 1e9f, nMaxY = -1e9f, nMinZ = 1e9f, nMaxZ = -1e9f;
        for (const float3& lp : prim.positions) {
            const float3 wp = transformPoint3x4(rn.worldMatrix, lp);
            nMinX = std::min(nMinX, wp.x); nMaxX = std::max(nMaxX, wp.x);
            nMinY = std::min(nMinY, wp.y); nMaxY = std::max(nMaxY, wp.y);
            nMinZ = std::min(nMinZ, wp.z); nMaxZ = std::max(nMaxZ, wp.z);
        }
        const float horizSpan = std::max(nMaxX - nMinX, nMaxZ - nMinZ);
        if (horizSpan < 0.35f && nMinY > 0.50f) {
            continue;
        }

        const size_t triCount = prim.indices.size() / 3u;
        terrainWalkableTris_.reserve(terrainWalkableTris_.size() + triCount / 2u + 8u);
        for (size_t ti = 0u; ti < triCount; ++ti) {
            const uint32_t i0 = prim.indices[ti * 3u + 0u];
            const uint32_t i1 = prim.indices[ti * 3u + 1u];
            const uint32_t i2 = prim.indices[ti * 3u + 2u];
            if (i0 >= prim.positions.size() || i1 >= prim.positions.size() || i2 >= prim.positions.size()) {
                continue;
            }
            const float3 v0 = transformPoint3x4(rn.worldMatrix, prim.positions[i0]);
            const float3 v1 = transformPoint3x4(rn.worldMatrix, prim.positions[i1]);
            const float3 v2 = transformPoint3x4(rn.worldMatrix, prim.positions[i2]);
            const float3 e1 = v1 - v0;
            const float3 e2 = v2 - v0;
            const float3 cr = cross(e1, e2);
            const float crLen = length(cr);
            if (crLen < 1e-6f) {
                continue;
            }
            const float3 n = cr * (1.0f / crLen);
            // Keep strictly upward-facing walkable surfaces (<= 60 deg slope), rejecting walls, stair risers & undersides
            if (n.y < 0.50f) {
                continue;
            }
            WalkableTriangle wt{};
            wt.v0 = v0;
            wt.v1 = v1;
            wt.v2 = v2;
            wt.normal = n;
            wt.minX = std::min({v0.x, v1.x, v2.x});
            wt.maxX = std::max({v0.x, v1.x, v2.x});
            wt.minZ = std::min({v0.z, v1.z, v2.z});
            wt.maxZ = std::max({v0.z, v1.z, v2.z});
            wt.minY = std::min({v0.y, v1.y, v2.y});
            wt.maxY = std::max({v0.y, v1.y, v2.y});
            wt.renderNodeIndex = static_cast<int32_t>(ni);
            minX = std::min(minX, wt.minX);
            maxX = std::max(maxX, wt.maxX);
            minZ = std::min(minZ, wt.minZ);
            maxZ = std::max(maxZ, wt.maxZ);
            terrainWalkableTris_.push_back(wt);
        }
    }

    if (terrainWalkableTris_.empty()) {
        return;
    }

    constexpr float kPad = 0.05f;
    minX -= kPad; maxX += kPad;
    minZ -= kPad; maxZ += kPad;
    const float spanX = std::max(maxX - minX, 0.25f);
    const float spanZ = std::max(maxZ - minZ, 0.25f);
    constexpr uint32_t kMaxGridDim = 256u;
    const float cellSz = std::max({0.16f, spanX / float(kMaxGridDim), spanZ / float(kMaxGridDim)});
    const uint32_t cellsX = std::clamp(static_cast<uint32_t>(std::ceil(spanX / cellSz)), 1u, kMaxGridDim);
    const uint32_t cellsZ = std::clamp(static_cast<uint32_t>(std::ceil(spanZ / cellSz)), 1u, kMaxGridDim);

    terrainGridMinX_ = minX;
    terrainGridMinZ_ = minZ;
    terrainGridCellSize_ = cellSz;
    terrainGridCellsX_ = cellsX;
    terrainGridCellsZ_ = cellsZ;

    const size_t cellCount = size_t(cellsX) * size_t(cellsZ);
    std::vector<uint32_t> counts(cellCount, 0u);
    auto cellRange = [&](const WalkableTriangle& t, uint32_t& x0, uint32_t& x1, uint32_t& z0, uint32_t& z1) {
        const float invCell = 1.0f / cellSz;
        x0 = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::floor((t.minX - minX) * invCell)), 0, int(cellsX) - 1));
        x1 = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::floor((t.maxX - minX) * invCell)), 0, int(cellsX) - 1));
        z0 = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::floor((t.minZ - minZ) * invCell)), 0, int(cellsZ) - 1));
        z1 = static_cast<uint32_t>(std::clamp<int>(static_cast<int>(std::floor((t.maxZ - minZ) * invCell)), 0, int(cellsZ) - 1));
    };

    for (const auto& t : terrainWalkableTris_) {
        uint32_t x0, x1, z0, z1;
        cellRange(t, x0, x1, z0, z1);
        for (uint32_t cz = z0; cz <= z1; ++cz) {
            for (uint32_t cx = x0; cx <= x1; ++cx) {
                ++counts[size_t(cz) * size_t(cellsX) + size_t(cx)];
            }
        }
    }

    terrainGridCellOffsets_.assign(cellCount + 1u, 0u);
    uint32_t running = 0u;
    for (size_t c = 0u; c < cellCount; ++c) {
        terrainGridCellOffsets_[c] = running;
        running += counts[c];
    }
    terrainGridCellOffsets_[cellCount] = running;
    terrainGridTriIndices_.assign(running, 0u);
    std::vector<uint32_t> cursor(terrainGridCellOffsets_.begin(), terrainGridCellOffsets_.begin() + cellCount);

    for (uint32_t ti = 0u; ti < static_cast<uint32_t>(terrainWalkableTris_.size()); ++ti) {
        uint32_t x0, x1, z0, z1;
        cellRange(terrainWalkableTris_[ti], x0, x1, z0, z1);
        for (uint32_t cz = z0; cz <= z1; ++cz) {
            for (uint32_t cx = x0; cx <= x1; ++cx) {
                const size_t c = size_t(cz) * size_t(cellsX) + size_t(cx);
                terrainGridTriIndices_[cursor[c]++] = ti;
            }
        }
    }

    spdlog::info(
        "[CharacterRig][Terrain] Built static walkable XZ grid: {} tris, {}x{} cells (cell={:.2f}m, X=[{:.2f},{:.2f}], Z=[{:.2f},{:.2f}])",
        terrainWalkableTris_.size(), cellsX, cellsZ, cellSz, minX, maxX, minZ, maxZ);
}

void CharacterRigSubsystem::clearInteractiveStageAndProps()
{
    if (propGpuOverridesActive_ && host_ != nullptr) {
        if (auto* gpuSceneSub = host_->get<GPUSceneSubsystem>()) {
            gpuSceneSub->clearDynamicInstanceTransforms();
        }
    }
    propGpuOverridesActive_ = false;
    handrailSegments_.clear();
    handrailRenderNodes_.clear();
    hasSceneHandrail_ = false;
    propPedestals_.clear();
    pedestalRenderNodes_.clear();
    hasScenePedestals_ = false;
    propLanternNodes_.clear();
    propStaffNodes_.clear();
}

void CharacterRigSubsystem::discoverInteractiveStageAndProps(const scene::Scene& scene)
{
    clearInteractiveStageAndProps();
    const auto& rNodes = scene.renderNodes();
    const auto& rPrims = scene.renderPrimitives();

    for (size_t ni = 0u; ni < rNodes.size(); ++ni) {
        const auto& rn = rNodes[ni];
        if (rn.renderPrimitiveIndex < 0 ||
            static_cast<size_t>(rn.renderPrimitiveIndex) >= rPrims.size()) {
            continue;
        }
        const std::string& pName = rPrims[static_cast<size_t>(rn.renderPrimitiveIndex)].name;
        if (containsCaseInsensitive(pName, "Stage_Handrail") ||
            containsCaseInsensitive(pName, "Handrail_BrassRail")) {
            handrailRenderNodes_.push_back(static_cast<uint32_t>(ni));
            hasSceneHandrail_ = true;
        } else if (containsCaseInsensitive(pName, "Stage_Pedestal")) {
            pedestalRenderNodes_.push_back(static_cast<uint32_t>(ni));
            hasScenePedestals_ = true;
        } else if (containsCaseInsensitive(pName, "Prop_Lantern")) {
            DynamicPropNodeRecord rec{};
            rec.renderNodeIndex = static_cast<uint32_t>(ni);
            rec.authoredWorldMatrix = rn.worldMatrix;
            rec.currWorldMatrix = rn.worldMatrix;
            rec.prevWorldMatrix = rn.worldMatrix;
            rec.currVisible = rn.visible;
            propLanternNodes_.push_back(rec);
        } else if (containsCaseInsensitive(pName, "Prop_Staff")) {
            DynamicPropNodeRecord rec{};
            rec.renderNodeIndex = static_cast<uint32_t>(ni);
            rec.authoredWorldMatrix = rn.worldMatrix;
            rec.currWorldMatrix = rn.worldMatrix;
            rec.prevWorldMatrix = rn.worldMatrix;
            rec.currVisible = rn.visible;
            propStaffNodes_.push_back(rec);
        }
    }

    if (hasSceneHandrail_) {
        // Exact polyline synchronized with Tools/GenerateCharacterPropsGlb.py (X = -0.42 m, r = 0.020 m)
        constexpr float kX = -0.42f;
        constexpr float kH = 1.04f;
        constexpr float kDeck = 0.40f;
        constexpr float kR = 0.020f;
        const std::array<float3, 6> knots = {{
            float3(kX, kH + kDeck, -2.25f),
            float3(kX, kH + kDeck, -1.85f),
            float3(kX, kH,         -0.35f),
            float3(kX, kH,         +0.35f),
            float3(kX, kH + kDeck, +1.95f),
            float3(kX, kH + kDeck, +2.35f),
        }};
        handrailSegments_.reserve(knots.size() - 1u);
        for (size_t i = 0u; i + 1u < knots.size(); ++i) {
            handrailSegments_.push_back(HandrailSegment{knots[i], knots[i + 1u], kR});
        }
    }

    // M5.5B Populate architectural pedestal anchors (synchronized with Tools/GenerateCharacterPropsGlb.py)
    // Always available as analytical anchors so TransferDemo & audits work cleanly even on bare scenes.
    propPedestals_.clear();
    propPedestals_.push_back(InteractivePedestalAnchor{
        .name = "Pedestal A (Center Plaza)",
        .basePos = float3(0.58f, 0.00f, 0.02f),
        .topSurfaceY = 0.72f,
        .standPos = float3(0.29f, 0.00f, 0.02f),
        .standYawDeg = 90.0f,
    });
    propPedestals_.push_back(InteractivePedestalAnchor{
        .name = "Pedestal B (Front Deck)",
        .basePos = float3(0.56f, 0.40f, 2.15f),
        .topSurfaceY = 1.12f,
        .standPos = float3(0.27f, 0.40f, 2.15f),
        .standYawDeg = 90.0f,
    });
    propPedestals_.push_back(InteractivePedestalAnchor{
        .name = "Pedestal C (Rear Deck)",
        .basePos = float3(0.56f, 0.40f, -2.10f),
        .topSurfaceY = 1.12f,
        .standPos = float3(0.27f, 0.40f, -2.10f),
        .standYawDeg = 90.0f,
    });

    if (hasSceneHandrail_ || hasScenePedestals_ || !propLanternNodes_.empty() || !propStaffNodes_.empty()) {
        spdlog::info(
            "[CharacterRig][M54C/M55B] Discovered interactive scene assets: handrail={} ({} segs) | pedestals={} ({} nodes) | lanternNodes={} | staffNodes={}",
            hasSceneHandrail_, handrailSegments_.size(),
            hasScenePedestals_, pedestalRenderNodes_.size(),
            propLanternNodes_.size(), propStaffNodes_.size());
    }
}

void CharacterRigSubsystem::syncDynamicPropsToGpuScene()
{
    if (host_ == nullptr || (propLanternNodes_.empty() && propStaffNodes_.empty())) {
        return;
    }
    auto* gpuSceneSub = host_->get<GPUSceneSubsystem>();
    if (gpuSceneSub == nullptr) {
        return;
    }
    const bool manageProps = controls_.enabled && controls_.handIkEnabled &&
        (!propLanternNodes_.empty() || !propStaffNodes_.empty());
    if (!manageProps) {
        if (propGpuOverridesActive_) {
            gpuSceneSub->clearDynamicInstanceTransforms();
            propGpuOverridesActive_ = false;
        }
        return;
    }
    auto pushList = [&](const std::vector<DynamicPropNodeRecord>& list) {
        for (const auto& rec : list) {
            gpuSceneSub->setDynamicInstanceTransform(
                rec.renderNodeIndex,
                rec.currWorldMatrix,
                rec.hasPrev ? rec.prevWorldMatrix : rec.currWorldMatrix,
                rec.currVisible);
        }
    };
    pushList(propLanternNodes_);
    pushList(propStaffNodes_);
    propGpuOverridesActive_ = true;
}

bool CharacterRigSubsystem::hasActiveTerrainSurface() const
{
    if (!controls_.terrainAdaptationEnabled || controls_.terrainMode == CharacterTerrainMode::FlatFloor) {
        return false;
    }
    if (controls_.terrainMode == CharacterTerrainMode::RunwayRampAndStairs ||
        controls_.terrainMode == CharacterTerrainMode::GentleHillSlope) {
        return true;
    }
    // AutoScene: active iff static walkable meshes are visible OR SceneDocument carries a TerrainHeightField
    if (!terrainWalkableTris_.empty()) {
        if (observedScene_ != nullptr) {
            const auto& rNodes = observedScene_->renderNodes();
            for (const auto& wt : terrainWalkableTris_) {
                if (wt.renderNodeIndex >= 0 &&
                    static_cast<size_t>(wt.renderNodeIndex) < rNodes.size() &&
                    rNodes[static_cast<size_t>(wt.renderNodeIndex)].visible) {
                    return true;
                }
            }
        } else {
            return true;
        }
    }
    if (externalTerrainHeightField_ != nullptr) {
        return true;
    }
    return false;
}

CharacterRigSubsystem::TerrainGroundSample CharacterRigSubsystem::sampleTerrainSurface(
    float worldX,
    float worldZ,
    float refY,
    bool ignoreEnableFlag) const
{
    TerrainGroundSample out{};
    if ((!ignoreEnableFlag && !controls_.terrainAdaptationEnabled) ||
        controls_.terrainMode == CharacterTerrainMode::FlatFloor) {
        return out;
    }

    if (controls_.terrainMode == CharacterTerrainMode::RunwayRampAndStairs) {
        // Exact metric profile synchronized with Tools/GenerateRunwayStageGlb.py
        constexpr float kHalfX = 2.20f;
        constexpr float kRampZ0 = 0.35f;
        constexpr float kRampZ1 = 1.95f;
        constexpr float kDeckY = 0.40f;
        constexpr float kFrontZEnd = 3.10f;
        constexpr float kStairZ0 = -0.35f;
        constexpr int   kStairCount = 5;
        constexpr float kStairTread = 0.30f;
        constexpr float kStairRise = kDeckY / static_cast<float>(kStairCount); // 0.08 m
        constexpr float kStairZEnd = kStairZ0 - static_cast<float>(kStairCount) * kStairTread; // -1.85 m
        constexpr float kRearZEnd = -3.10f;

        if (std::abs(worldX) > kHalfX || worldZ > kFrontZEnd || worldZ < kRearZEnd) {
            return out;
        }
        out.hit = true;
        if (worldZ >= kRampZ1) {
            out.heightY = kDeckY;
            out.normal = float3(0.0f, 1.0f, 0.0f);
        } else if (worldZ > kRampZ0) {
            const float u = (worldZ - kRampZ0) / (kRampZ1 - kRampZ0);
            out.heightY = kDeckY * u;
            const float slope = kDeckY / (kRampZ1 - kRampZ0);
            const float invLen = 1.0f / std::hypot(1.0f, slope);
            out.normal = float3(0.0f, invLen, -slope * invLen);
        } else if (worldZ >= kStairZ0) {
            out.heightY = 0.0f;
            out.normal = float3(0.0f, 1.0f, 0.0f);
        } else if (worldZ > kStairZEnd) {
            const float d = kStairZ0 - worldZ;
            const int stepIdx = std::clamp(static_cast<int>(std::floor(d / kStairTread)) + 1, 1, kStairCount);
            out.heightY = static_cast<float>(stepIdx) * kStairRise;
            out.normal = float3(0.0f, 1.0f, 0.0f);
            const float inStep = std::fmod(d, kStairTread);
            out.isStairEdge = (inStep < 0.035f || inStep > (kStairTread - 0.035f));
        } else {
            out.heightY = kDeckY;
            out.normal = float3(0.0f, 1.0f, 0.0f);
        }
        return out;
    }

    if (controls_.terrainMode == CharacterTerrainMode::GentleHillSlope) {
        // C-infinity smooth analytical rolling hill with simultaneous forward pitch & lateral camber
        const float sx = std::sin(0.95f * worldX);
        const float cx = std::cos(0.95f * worldX);
        const float sz = std::sin(0.85f * worldZ);
        const float cz = std::cos(0.85f * worldZ);
        const float s45z = std::sin(0.45f * worldZ);
        const float c45z = std::cos(0.45f * worldZ);
        out.heightY = 0.22f * sz + 0.14f * sx * c45z;
        const float dhdx = 0.14f * 0.95f * cx * c45z;
        const float dhdz = 0.22f * 0.85f * cz - 0.14f * 0.45f * sx * s45z;
        out.normal = normalize(float3(-dhdx, 1.0f, -dhdz));
        out.hit = true;
        return out;
    }

    // AutoScene: 1) Static walkable scene mesh uniform grid raycast (respecting live node visibility)
    if (!terrainWalkableTris_.empty() && terrainGridCellsX_ > 0u && terrainGridCellsZ_ > 0u) {
        const float fx = (worldX - terrainGridMinX_) / terrainGridCellSize_;
        const float fz = (worldZ - terrainGridMinZ_) / terrainGridCellSize_;
        if (fx >= 0.0f && fz >= 0.0f &&
            fx < static_cast<float>(terrainGridCellsX_) &&
            fz < static_cast<float>(terrainGridCellsZ_)) {
            const uint32_t cx = static_cast<uint32_t>(fx);
            const uint32_t cz = static_cast<uint32_t>(fz);
            const size_t cell = size_t(cz) * size_t(terrainGridCellsX_) + size_t(cx);
            const uint32_t beginIdx = terrainGridCellOffsets_[cell];
            const uint32_t endIdx = terrainGridCellOffsets_[cell + 1u];

            const auto* rNodes = (observedScene_ != nullptr) ? &observedScene_->renderNodes() : nullptr;
            const float maxAllowedY = refY + 0.58f;
            bool foundBelowMax = false;
            float bestBelowY = -1e9f;
            float3 bestBelowN(0.0f, 1.0f, 0.0f);
            bool foundAboveMax = false;
            float bestAboveY = 1e9f;
            float3 bestAboveN(0.0f, 1.0f, 0.0f);

            for (uint32_t k = beginIdx; k < endIdx; ++k) {
                const WalkableTriangle& tri = terrainWalkableTris_[terrainGridTriIndices_[k]];
                if (worldX < tri.minX - 5e-4f || worldX > tri.maxX + 5e-4f ||
                    worldZ < tri.minZ - 5e-4f || worldZ > tri.maxZ + 5e-4f) {
                    continue;
                }
                if (rNodes != nullptr && tri.renderNodeIndex >= 0 &&
                    static_cast<size_t>(tri.renderNodeIndex) < rNodes->size() &&
                    !(*rNodes)[static_cast<size_t>(tri.renderNodeIndex)].visible) {
                    continue;
                }
                const float e1x = tri.v1.x - tri.v0.x;
                const float e1z = tri.v1.z - tri.v0.z;
                const float e2x = tri.v2.x - tri.v0.x;
                const float e2z = tri.v2.z - tri.v0.z;
                const float det = e1x * e2z - e1z * e2x;
                if (std::abs(det) < 1e-10f) {
                    continue;
                }
                const float invDet = 1.0f / det;
                const float px = worldX - tri.v0.x;
                const float pz = worldZ - tri.v0.z;
                const float u = (px * e2z - pz * e2x) * invDet;
                const float v = (e1x * pz - e1z * px) * invDet;
                constexpr float kEps = -2.5e-4f;
                if (u < kEps || v < kEps || (u + v) > (1.0f - kEps)) {
                    continue;
                }
                const float uc = std::clamp(u, 0.0f, 1.0f);
                const float vc = std::clamp(v, 0.0f, 1.0f - uc);
                const float wc = 1.0f - uc - vc;
                const float hitY = wc * tri.v0.y + uc * tri.v1.y + vc * tri.v2.y;
                if (hitY <= maxAllowedY) {
                    if (!foundBelowMax || hitY > bestBelowY) {
                        foundBelowMax = true;
                        bestBelowY = hitY;
                        bestBelowN = tri.normal;
                    }
                } else {
                    if (!foundAboveMax || hitY < bestAboveY) {
                        foundAboveMax = true;
                        bestAboveY = hitY;
                        bestAboveN = tri.normal;
                    }
                }
            }
            if (foundBelowMax) {
                out.heightY = bestBelowY;
                out.normal = bestBelowN;
                out.hit = true;
                return out;
            }
            if (foundAboveMax) {
                out.heightY = bestAboveY;
                out.normal = bestAboveN;
                out.hit = true;
                return out;
            }
        }
    }

    // AutoScene: 2) Optional TerrainHeightField fallback
    if (externalTerrainHeightField_ != nullptr) {
        if (auto s = externalTerrainHeightField_->sample(worldX, worldZ)) {
            out.heightY = s->position.y;
            out.normal = (length(s->normal) > 1e-5f) ? normalize(s->normal) : float3(0.0f, 1.0f, 0.0f);
            out.hit = true;
            return out;
        }
    }

    return out;
}

void CharacterRigSubsystem::setRootMotionMode(CharacterRootMotionMode mode, bool resetOrigin)
{
    const bool modeChanged = (controls_.rootMotionMode != mode);
    controls_.rootMotionMode = mode;
    if (mode == CharacterRootMotionMode::InPlace) {
        if (modeChanged || resetOrigin) {
            resetRootMotionPose();
        }
        return;
    }
    if (resetOrigin) {
        resetRootMotionPose();
    } else {
        rootPrevFootLocalValid_ = false;
        footLockResetPending_ = true;
    }
    if (mode == CharacterRootMotionMode::RunwayCatwalk ||
        mode == CharacterRootMotionMode::CircularShowcase) {
        controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
        controls_.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        controls_.clipPlaying = true;
        controls_.animApplyTurnRootYaw = true;
        initDefaultStateMachineBindings();
        if (mode == CharacterRootMotionMode::RunwayCatwalk) {
            runwayPhase_ = RunwayPathPhase::OutboundWalk;
            runwayPhaseElapsedSec_ = 0.0f;
            if (smCurrent_.state != CharacterAnimStateId::Walk &&
                smCurrent_.state != CharacterAnimStateId::Run) {
                (void)requestAnimState(CharacterAnimStateId::Walk, 0.28f, true);
            }
        } else {
            if (smCurrent_.state != CharacterAnimStateId::Walk &&
                smCurrent_.state != CharacterAnimStateId::Run) {
                (void)requestAnimState(CharacterAnimStateId::Walk, 0.28f, true);
            }
        }
    }
    lastRootMotionMode_ = mode;
    ++smStateSerial_;
    poseDirty_ = true;
}

void CharacterRigSubsystem::resetPropInteractionState(uint8_t restingPedestal)
{
    const int32_t maxPed = propPedestals_.empty() ? 2 : static_cast<int32_t>(propPedestals_.size() - 1u);
    propRestingPedestal_ = std::clamp(static_cast<int32_t>(restingPedestal), 0, maxPed);
    propInteractPhase_ = CharacterPropInteractPhase::Idle;
    propInteractPhaseTimeSec_ = 0.0f;
    propCarrySide_ = -1;
    propTransferFromSide_ = -1;
    propTransferToSide_ = -1;
    propTransferPending_ = false;
    propTransferSwitched_ = false;
    propInteractGripCurl_ = 0.0f;
    propInteractSpineBendRad_ = 0.0f;
    propInteractSpineYawRad_ = 0.0f;
    propInteractGazeActive_ = false;
    propHandoffCheckPending_ = false;
    propLastHandoffJumpMm_ = 0.0f;
    propLastPlaceErrMm_ = 0.0f;
    propLastWorldPosValid_ = false;
    if (!propPedestals_.empty()) {
        const auto& ped = propPedestals_[static_cast<size_t>(propRestingPedestal_)];
        propLastWorldPos_ = float3(ped.basePos.x, ped.topSurfaceY + 0.288f, ped.basePos.z);
    }
    ++smStateSerial_;
    poseDirty_ = true;
}

void CharacterRigSubsystem::setPropInteractMode(CharacterPropInteractMode mode, bool restart)
{
    const bool changed = (controls_.propInteractMode != mode) || restart;
    controls_.propInteractMode = mode;
    propInteractLastMode_ = mode;
    if (mode == CharacterPropInteractMode::Off) {
        propInteractPhase_ = CharacterPropInteractPhase::Idle;
        propInteractPhaseTimeSec_ = 0.0f;
        propCarrySide_ = -1;
        propTransferPending_ = false;
        propInteractSpineBendRad_ = 0.0f;
        propInteractSpineYawRad_ = 0.0f;
        propInteractGazeActive_ = false;
        ++smStateSerial_;
        poseDirty_ = true;
        return;
    }

    controls_.enabled = true;
    controls_.handIkEnabled = true;
    controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
    controls_.animTimelinePreset = CharacterAnimTimelinePreset::Off;
    controls_.clipPlaying = true;
    controls_.animApplyTurnRootYaw = true;
    initDefaultStateMachineBindings();

    if (!changed) {
        poseDirty_ = true;
        return;
    }

    const int32_t prefSide = controls_.propInteractPreferredHandRight ? 1 : 0;
    propTransferPending_ = false;
    propTransferSwitched_ = false;
    propInteractPhaseTimeSec_ = 0.0f;
    propLastHandoffJumpMm_ = 0.0f;
    propLastPlaceErrMm_ = 0.0f;
    propHandoffCheckPending_ = false;
    propLastWorldPosValid_ = false;
    propInteractDeliveryCount_ = 0u;
    propInteractTransferCount_ = 0u;

    switch (mode) {
    case CharacterPropInteractMode::DeliverAtoB:
        controls_.propInteractSourcePedestal = 0u;
        controls_.propInteractDestPedestal = 1u;
        propSourcePedestal_ = 0;
        propDestPedestal_ = 1;
        propRestingPedestal_ = 0;
        propCarrySide_ = -1;
        propInteractPhase_ = CharacterPropInteractPhase::ApproachSource;
        (void)requestAnimState(CharacterAnimStateId::Walk, 0.25f, true);
        break;
    case CharacterPropInteractMode::DeliverBtoC:
        controls_.propInteractSourcePedestal = 1u;
        controls_.propInteractDestPedestal = 2u;
        propSourcePedestal_ = 1;
        propDestPedestal_ = 2;
        propRestingPedestal_ = 1;
        propCarrySide_ = -1;
        propInteractPhase_ = CharacterPropInteractPhase::ApproachSource;
        (void)requestAnimState(CharacterAnimStateId::Walk, 0.25f, true);
        break;
    case CharacterPropInteractMode::RoundTripPatrol:
        controls_.propInteractSourcePedestal = 0u;
        controls_.propInteractDestPedestal = 1u;
        propSourcePedestal_ = 0;
        propDestPedestal_ = 1;
        propRestingPedestal_ = 0;
        propCarrySide_ = -1;
        propInteractPhase_ = CharacterPropInteractPhase::ApproachSource;
        (void)requestAnimState(CharacterAnimStateId::Walk, 0.25f, true);
        break;
    case CharacterPropInteractMode::PickupAndCarry:
        propSourcePedestal_ = std::clamp(static_cast<int32_t>(controls_.propInteractSourcePedestal), 0, 2);
        propDestPedestal_ = std::clamp(static_cast<int32_t>(controls_.propInteractDestPedestal), 0, 2);
        propRestingPedestal_ = propSourcePedestal_;
        propCarrySide_ = -1;
        propInteractPhase_ = CharacterPropInteractPhase::ApproachSource;
        (void)requestAnimState(CharacterAnimStateId::Walk, 0.25f, true);
        break;
    case CharacterPropInteractMode::TransferDemo:
        propSourcePedestal_ = 0;
        propDestPedestal_ = 1;
        propRestingPedestal_ = -1;
        propCarrySide_ = prefSide;
        propInteractPhase_ = CharacterPropInteractPhase::CarryTransport;
        (void)requestAnimState(CharacterAnimStateId::Idle, 0.25f, true);
        break;
    case CharacterPropInteractMode::Off:
    default:
        break;
    }
    ++smStateSerial_;
    poseDirty_ = true;
}

void CharacterRigSubsystem::startPropDeliveryTask(uint8_t sourcePedestal, uint8_t destPedestal, bool autoTransfer)
{
    const uint8_t src = std::min<uint8_t>(sourcePedestal, 2u);
    const uint8_t dst = std::min<uint8_t>(destPedestal, 2u);
    controls_.propInteractSourcePedestal = src;
    controls_.propInteractDestPedestal = dst;
    controls_.propInteractAutoHandTransfer = autoTransfer;
    if (src == 0u && dst == 1u) {
        setPropInteractMode(CharacterPropInteractMode::DeliverAtoB, true);
    } else if (src == 1u && dst == 2u) {
        setPropInteractMode(CharacterPropInteractMode::DeliverBtoC, true);
    } else {
        setPropInteractMode(CharacterPropInteractMode::DeliverAtoB, true);
        controls_.propInteractSourcePedestal = src;
        controls_.propInteractDestPedestal = dst;
        propSourcePedestal_ = static_cast<int32_t>(src);
        propDestPedestal_ = static_cast<int32_t>(dst);
        propRestingPedestal_ = static_cast<int32_t>(src);
    }
}

void CharacterRigSubsystem::triggerPropHandTransfer()
{
    if (controls_.propInteractMode != CharacterPropInteractMode::Off && propCarrySide_ >= 0 &&
        propInteractPhase_ != CharacterPropInteractPhase::HandTransfer) {
        propTransferPending_ = true;
        poseDirty_ = true;
    } else if (controls_.propInteractMode == CharacterPropInteractMode::Off) {
        // Quick toggle in classic M5.4C mode as well
        if (controls_.handheldPropPreset == CharacterHandheldPropPreset::BrassLanternRight) {
            controls_.handheldPropPreset = CharacterHandheldPropPreset::BrassLanternLeft;
            poseDirty_ = true;
        } else if (controls_.handheldPropPreset == CharacterHandheldPropPreset::BrassLanternLeft) {
            controls_.handheldPropPreset = CharacterHandheldPropPreset::BrassLanternRight;
            poseDirty_ = true;
        }
    }
}

void CharacterRigSubsystem::setMotionSynthesisBackend(std::unique_ptr<IMotionSynthesisBackend> backend)
{
    classicMmBackendPtr_ = nullptr;
    learnedMmBackendPtr_ = nullptr;
    if (backend) {
        motionSynthesisBackend_ = std::move(backend);
        motionSynthesisBackend_->reset();
        controls_.motionBackendKind = motionSynthesisBackend_->kind();
        activeMotionBackendKind_ = controls_.motionBackendKind;
        motionLastBackendName_ = motionSynthesisBackend_->name();
        if (activeMotionBackendKind_ == CharacterMotionBackendKind::ClassicMotionMatching) {
            classicMmBackendPtr_ = dynamic_cast<ClassicMotionMatchingBackend*>(motionSynthesisBackend_.get());
        } else if (activeMotionBackendKind_ == CharacterMotionBackendKind::LearnedMotionMatching) {
            learnedMmBackendPtr_ = dynamic_cast<LearnedMotionMatchingBackend*>(motionSynthesisBackend_.get());
            if (learnedMmBackendPtr_ != nullptr && motionCoreBonesResolved_) {
                learnedMmBackendPtr_->setCoreSkeletonBinding(motionCoreBoneIndices_, motionCoreRestTrs_);
            }
        }
    } else {
        motionSynthesisBackend_ = std::make_unique<StateMachineMotionSynthesisAdapter>();
        controls_.motionBackendKind = CharacterMotionBackendKind::StateMachineAdapter;
        activeMotionBackendKind_ = CharacterMotionBackendKind::StateMachineAdapter;
        motionLastBackendName_ = motionSynthesisBackend_->name();
    }
    poseDirty_ = true;
}

bool CharacterRigSubsystem::loadLearnedMotionMatchingModel(const std::filesystem::path& manifestPath, std::string* outError)
{
    auto modelSet = std::make_shared<LearnedMotionMatchingModelSet>();
    std::string err;
    if (!modelSet->loadFromManifest(manifestPath, &err)) {
        if (outError != nullptr) { *outError = err; }
        spdlog::warn("[CharacterRig][NeuralLMM] Failed to load '{}': {}", manifestPath.string(), err);
        return false;
    }
    lmmModelSet_ = std::move(modelSet);
    if (learnedMmBackendPtr_ != nullptr) {
        learnedMmBackendPtr_->setModelSet(lmmModelSet_);
        if (motionCoreBonesResolved_) {
            learnedMmBackendPtr_->setCoreSkeletonBinding(motionCoreBoneIndices_, motionCoreRestTrs_);
        }
    }
    spdlog::info(
        "[CharacterRig][NeuralLMM] Loaded '{}' | Runtime='{}' | Weights={:.2f} MiB | TrainedFrames={} | RotErr={:.2f}deg FootErr={:.2f}mm",
        manifestPath.filename().string(),
        lmmModelSet_->decompressor() ? lmmModelSet_->decompressor()->runtimeName() : "unknown",
        static_cast<double>(lmmModelSet_->totalWeightBytes()) / (1024.0 * 1024.0),
        lmmModelSet_->trainingFrames(),
        lmmModelSet_->trainedMeanRotErrDeg(),
        lmmModelSet_->trainedMeanFootErrMm());
    poseDirty_ = true;
    return true;
}

LearnedMotionMatchingTelemetry CharacterRigSubsystem::liveLearnedMotionMatchingTelemetry() const
{
    if (learnedMmBackendPtr_ != nullptr) {
        return learnedMmBackendPtr_->telemetry();
    }
    LearnedMotionMatchingTelemetry t{};
    if (lmmModelSet_ && lmmModelSet_->isLoaded()) {
        t.loaded = true;
        t.runtimeName = lmmModelSet_->decompressor() ? lmmModelSet_->decompressor()->runtimeName() : "";
        t.manifestPath = lmmModelSet_->manifestPath().string();
        t.totalWeightBytes = lmmModelSet_->totalWeightBytes();
        t.trainingFrames = lmmModelSet_->trainingFrames();
        t.trainedMeanRotErrDeg = lmmModelSet_->trainedMeanRotErrDeg();
        t.trainedMeanFootErrMm = lmmModelSet_->trainedMeanFootErrMm();
    }
    t.lastDecompUs = lmmLastDecompUs_;
    t.lastStepperUs = lmmLastStepperUs_;
    t.lastProjectorUs = lmmLastProjectorUs_;
    t.projectionCount = lmmLastProjectionCount_;
    t.deadBlendCutCount = lmmLastDeadBlendCutCount_;
    t.activeStyleWeights = lmmLastActiveStyleWeights_;
    return t;
}

bool CharacterRigSubsystem::loadMotionMatchingDatabase(const std::filesystem::path& dbPath, std::string* outError)
{
    auto db = std::make_shared<MotionMatchingDatabase>();
    std::string err;
    if (!db->loadFromFile(dbPath, &err)) {
        if (outError != nullptr) { *outError = err; }
        spdlog::warn("[CharacterRig][MotionDB] Failed to load '{}': {}", dbPath.string(), err);
        return false;
    }
    motionDb_ = std::move(db);
    motionDbBoundClips_.assign(motionDb_->clipCount(), nullptr);
    if (classicMmBackendPtr_ != nullptr) {
        classicMmBackendPtr_->setDatabase(motionDb_);
    }
    spdlog::info(
        "[CharacterRig][MotionDB] Loaded '{}' | {} clip segments, {} frames ({} searchable @ {:.0f}Hz) | AABB {}L/{}S blocks",
        dbPath.filename().string(),
        motionDb_->clipCount(),
        motionDb_->frameCount(),
        motionDb_->searchableFrameCount(),
        motionDb_->sampleRateHz(),
        motionDb_->largeBlockCount(),
        motionDb_->smallBlockCount());
    poseDirty_ = true;
    return true;
}

bool CharacterRigSubsystem::selectMotionSynthesisBackendKind(CharacterMotionBackendKind kind, bool resetPose)
{
    controls_.motionBackendKind = kind;
    syncMotionSynthesisBackendFromControls();
    if (resetPose) {
        motionControlResetPending_ = true;
        if (motionSynthesisBackend_) {
            motionSynthesisBackend_->reset();
        }
    } else if (controls_.deadBlendingEnabled && ozzRuntime_.isReady()) {
        ozzRuntime_.triggerDeadBlend(controls_.deadBlendHalflifeSec, controls_.deadBlendDurationSec);
    }
    ++smStateSerial_;
    poseDirty_ = true;
    return activeMotionBackendKind_ == kind;
}

MotionMatchingTelemetry CharacterRigSubsystem::liveMotionMatchingTelemetry() const
{
    if (classicMmBackendPtr_ != nullptr) {
        return classicMmBackendPtr_->telemetry();
    }
    MotionMatchingTelemetry t{};
    if (motionDb_ && motionDb_->isLoaded()) {
        t.dbLoaded = true;
        t.clipCount = motionDb_->clipCount();
        t.totalFrames = motionDb_->frameCount();
        t.searchableFrames = motionDb_->searchableFrameCount();
    }
    t.activeClipName = motionLastMatchedClipName_;
    t.activeClipTimeSec = motionLastMatchedClipTimeSec_;
    t.lastMatchCost = motionLastBackendCost_;
    t.lastSearchUs = motionLastSearchUs_;
    t.lastPrunedPct = motionLastPrunedPct_;
    t.clipSwitchCount = motionLastClipSwitchCount_;
    t.searchCount = motionLastSearchCount_;
    return t;
}

const CharacterRigSubsystem::BoundAnimClip* CharacterRigSubsystem::resolveMotionDbClip(uint32_t dbClipIndex)
{
    if (!motionDb_ || !motionDb_->isLoaded() || dbClipIndex >= motionDb_->clipCount()) {
        return nullptr;
    }
    if (motionDbBoundClips_.size() != motionDb_->clipCount()) {
        motionDbBoundClips_.assign(motionDb_->clipCount(), nullptr);
    }
    if (motionDbBoundClips_[dbClipIndex] != nullptr) {
        return motionDbBoundClips_[dbClipIndex];
    }
    const auto& cInfo = motionDb_->clips()[dbClipIndex];
    const auto& dir = motionDb_->clipsDirectory();
    std::error_code ec;
    const std::filesystem::path ozzPath = dir / (cInfo.clipFileStem + ".ozz");
    const std::filesystem::path binPath = dir / (cInfo.clipFileStem + ".mcanim.bin");
    const BoundAnimClip* bound = nullptr;
    if (std::filesystem::is_regular_file(ozzPath, ec)) {
        bound = resolveAndLoadBoundClip(ozzPath.string());
    }
    if (bound == nullptr && std::filesystem::is_regular_file(binPath, ec)) {
        bound = resolveAndLoadBoundClip(binPath.string());
    }
    if (bound == nullptr) {
        bound = resolveAndLoadBoundClip(cInfo.clipFileStem);
    }
    motionDbBoundClips_[dbClipIndex] = bound;
    return bound;
}

void CharacterRigSubsystem::syncMotionSynthesisBackendFromControls()
{
    const CharacterMotionBackendKind desired = controls_.motionBackendKind;
    if (!motionSynthesisBackend_ || activeMotionBackendKind_ != desired) {
        if (desired == CharacterMotionBackendKind::LearnedMotionMatching &&
            lmmModelSet_ && lmmModelSet_->isLoaded() && motionCoreBonesResolved_) {
            auto lmm = std::make_unique<LearnedMotionMatchingBackend>(lmmModelSet_);
            lmm->setCoreSkeletonBinding(motionCoreBoneIndices_, motionCoreRestTrs_);
            classicMmBackendPtr_ = nullptr;
            learnedMmBackendPtr_ = lmm.get();
            motionSynthesisBackend_ = std::move(lmm);
            activeMotionBackendKind_ = CharacterMotionBackendKind::LearnedMotionMatching;
            motionLastBackendName_ = motionSynthesisBackend_->name();
            if (controls_.deadBlendingEnabled && ozzRuntime_.isReady() && poseEvaluated_) {
                ozzRuntime_.triggerDeadBlend(controls_.deadBlendHalflifeSec, controls_.deadBlendDurationSec);
            }
        } else if (desired == CharacterMotionBackendKind::ClassicMotionMatching && motionDb_ && motionDb_->isLoaded()) {
            auto mm = std::make_unique<ClassicMotionMatchingBackend>(motionDb_);
            learnedMmBackendPtr_ = nullptr;
            classicMmBackendPtr_ = mm.get();
            motionSynthesisBackend_ = std::move(mm);
            activeMotionBackendKind_ = CharacterMotionBackendKind::ClassicMotionMatching;
            motionLastBackendName_ = motionSynthesisBackend_->name();
            if (controls_.deadBlendingEnabled && ozzRuntime_.isReady() && poseEvaluated_) {
                ozzRuntime_.triggerDeadBlend(controls_.deadBlendHalflifeSec, controls_.deadBlendDurationSec);
            }
        } else {
            classicMmBackendPtr_ = nullptr;
            learnedMmBackendPtr_ = nullptr;
            motionSynthesisBackend_ = std::make_unique<StateMachineMotionSynthesisAdapter>();
            activeMotionBackendKind_ = CharacterMotionBackendKind::StateMachineAdapter;
            motionLastBackendName_ = motionSynthesisBackend_->name();
        }
    }
    if (classicMmBackendPtr_ != nullptr) {
        auto& cfg = classicMmBackendPtr_->searchConfig();
        cfg.preferredStyle = controls_.motionMatchingStyle;
        cfg.trajectoryWeight = std::clamp(controls_.motionMatchingTrajectoryWeight, 0.2f, 3.5f);
        cfg.poseWeight = std::clamp(controls_.motionMatchingPoseWeight, 0.2f, 3.5f);
        cfg.continuationBias = std::clamp(controls_.motionMatchingContinuationBias, 0.0f, 0.85f);
        cfg.searchIntervalSec = std::clamp(controls_.motionMatchingSearchIntervalSec, 0.016f, 0.25f);
        cfg.allowDodgeMatching = controls_.motionMatchingAllowDodge;
    }
    if (learnedMmBackendPtr_ != nullptr) {
        auto& cfg = learnedMmBackendPtr_->config();
        cfg.preferredStyle = controls_.motionMatchingStyle;
        cfg.useContinuousStyleMorph = controls_.lmmStyleMorphEnabled;
        cfg.styleWeights = controls_.lmmStyleWeights;
        cfg.trajectoryWeight = std::clamp(controls_.motionMatchingTrajectoryWeight, 0.2f, 3.5f);
        cfg.poseWeight = std::clamp(controls_.motionMatchingPoseWeight, 0.2f, 3.5f);
        cfg.continuationBias = std::clamp(controls_.motionMatchingContinuationBias, 0.0f, 0.85f);
        cfg.searchIntervalSec = std::clamp(controls_.motionMatchingSearchIntervalSec, 0.016f, 0.25f);
        cfg.manifoldAnchorRate = std::clamp(controls_.lmmManifoldAnchorRate, 0.02f, 0.40f);
    }
}

const char* CharacterRigSubsystem::motionSynthesisBackendName() const
{
    if (motionSynthesisBackend_) {
        return motionSynthesisBackend_->name();
    }
    return motionLastBackendName_.c_str();
}

void CharacterRigSubsystem::setMotionControlMode(CharacterMotionControlMode mode, bool resetPose)
{
    const bool changed = (controls_.motionControlMode != mode);
    controls_.motionControlMode = mode;
    motionControlLastMode_ = mode;
    if (mode != CharacterMotionControlMode::Off) {
        controls_.enabled = true;
        controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
        controls_.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        controls_.clipPlaying = true;
        controls_.propInteractMode = CharacterPropInteractMode::Off;
        syncMotionSynthesisBackendFromControls();
        motionLastBackendName_ = motionSynthesisBackend_ ? motionSynthesisBackend_->name() : motionLastBackendName_;
        if (changed || resetPose) {
            motionSynthesisBackend_->reset();
            motionControlDemoTimeSec_ = 0.0f;
            motionControlResetPending_ = true;
            if (resetPose) {
                setRootWorldPose(float3(0.0f, 0.0f, 0.0f), 0.0f, true);
            } else {
                simBone_.reset(rootWorldPos_, rootWorldYawDeg_ * kDegToRad);
            }
            (void)requestAnimState(CharacterAnimStateId::Idle, 0.0f, true);
        }
    } else {
        clearMotionControlLiveInput();
    }
    ++smStateSerial_;
    poseDirty_ = true;
}

void CharacterRigSubsystem::setMotionControlLiveInput(
    float2 desiredMoveWorldXZ,
    float desiredFacingYawDeg,
    bool hasExplicitFacing,
    CharacterMotionGait requestedGait,
    bool gamepadConnected)
{
    const float mag = std::hypot(desiredMoveWorldXZ.x, desiredMoveWorldXZ.y);
    if (mag > 1.0f) {
        desiredMoveWorldXZ.x /= mag;
        desiredMoveWorldXZ.y /= mag;
    }
    motionLiveInputMoveXZ_ = desiredMoveWorldXZ;
    motionLiveInputFacingYawDeg_ = desiredFacingYawDeg;
    motionLiveInputHasExplicitFacing_ = hasExplicitFacing;
    motionLiveInputGait_ = requestedGait;
    motionLiveInputActive_ = true;
    motionLiveGamepadConnected_ = gamepadConnected;
}

void CharacterRigSubsystem::clearMotionControlLiveInput()
{
    motionLiveInputMoveXZ_ = float2(0.0f, 0.0f);
    motionLiveInputHasExplicitFacing_ = false;
    motionLiveInputGait_ = CharacterMotionGait::Idle;
    motionLiveInputActive_ = false;
}

void CharacterRigSubsystem::triggerDeadBlendNow(float halflifeSec, float durationSec)
{
    if (!ozzRuntime_.isReady()) {
        return;
    }
    const float hl = (halflifeSec > 1e-4f) ? halflifeSec : controls_.deadBlendHalflifeSec;
    const float dur = (durationSec > 1e-4f) ? durationSec : controls_.deadBlendDurationSec;
    ozzRuntime_.triggerDeadBlend(hl, dur);
    poseDirty_ = true;
}

void CharacterRigSubsystem::advanceDeterministicPose(float dtSeconds)
{
    if (!rigLoaded_ || bones_.empty()) {
        return;
    }
    bool geomChanged = false;
    evaluatePose(std::max(dtSeconds, 0.0f), geomChanged);
    if (geomChanged) {
        ++poseVersion_;
        geometryChangedThisFrame_ = true;
    }
    bonePaletteUploadedThisFrame_ = false;
    morphWeightsUploadedThisFrame_ = false;
    dynamicWrinklesUploadedThisFrame_ = false;
}

void CharacterRigSubsystem::rebuildFacialPerformanceIfNeeded()
{
    if (facialPerfBuiltPreset_ == controls_.facialPerformancePreset &&
        (controls_.facialPerformancePreset == CharacterFacialPerformancePreset::Off || !facialPerfCues_.empty())) {
        return;
    }
    facialPerfBuiltPreset_ = controls_.facialPerformancePreset;
    facialPerfCues_ = buildCharacterFacialPerformanceCues(controls_.facialPerformancePreset);
    facialPerfTotalSec_ = 0.0f;
    for (const auto& c : facialPerfCues_) {
        facialPerfTotalSec_ += std::max(c.durationSec, 0.05f);
    }
}

void CharacterRigSubsystem::setFacialPerformancePreset(CharacterFacialPerformancePreset preset, bool resetTime)
{
    const bool changed = (controls_.facialPerformancePreset != preset);
    controls_.facialPerformancePreset = preset;
    if (preset != CharacterFacialPerformancePreset::Off) {
        controls_.facialAnimationEnabled = true;
    }
    rebuildFacialPerformanceIfNeeded();
    if (resetTime || changed) {
        facialPerfTimeSec_ = 0.0f;
    }
    ++facialPerfSerial_;
    poseDirty_ = true;
}

void CharacterRigSubsystem::setFacialPerformanceTimeSeconds(float timeSeconds)
{
    if (!std::isfinite(timeSeconds)) {
        return;
    }
    rebuildFacialPerformanceIfNeeded();
    if (facialPerfTotalSec_ > 1e-4f) {
        if (controls_.facialPerformanceLoop) {
            float w = std::fmod(timeSeconds, facialPerfTotalSec_);
            if (w < 0.0f) { w += facialPerfTotalSec_; }
            facialPerfTimeSec_ = w;
        } else {
            facialPerfTimeSec_ = std::clamp(timeSeconds, 0.0f, facialPerfTotalSec_);
        }
    } else {
        facialPerfTimeSec_ = std::max(0.0f, timeSeconds);
    }
    ++facialPerfSerial_;
    poseDirty_ = true;
}

float3 CharacterRigSubsystem::effectiveWindVector() const
{
    const float az = controls_.smpWindAzimuthDeg * kDegToRad;
    const float mag = std::max(0.0f, controls_.smpWindStrength);
    return float3(std::cos(az) * mag, 0.0f, std::sin(az) * mag);
}

void CharacterRigSubsystem::setUsePipelineNativeSkinning(bool enabled)
{
    if (controls_.usePipelineNativeSkinning == enabled) { return; }
    controls_.usePipelineNativeSkinning = enabled;
    resetHistoryNextFrame_ = true;
    geometryChangedThisFrame_ = true;
    pipelineSkinningUploadedFrame_ = UINT64_MAX;
    pipelineSkinningUploadedPoseVersion_ = UINT64_MAX;
}

Buffer* CharacterRigSubsystem::prevStreamPositionsBuffer(const scene::Scene* scene) const
{
    if (!hasActiveRigForScene(scene) || pipelineSkinningActive_) { return nullptr; }
    return prevStreamPositionsBuffer_.get();
}

Buffer* CharacterRigSubsystem::prevStreamPageTableBuffer(const scene::Scene* scene) const
{
    if (!hasActiveRigForScene(scene) || pipelineSkinningActive_) { return nullptr; }
    return prevStreamPageTableBuffer_.get();
}

Buffer* CharacterRigSubsystem::dynamicWrinklesBuffer(const scene::Scene* scene) const
{
    if (!hasActiveRigForScene(scene)) {
        return nullptr;
    }
    return dynamicWrinklesUploadRing_[boneRingCursor_].get();
}

CharacterDynamicWrinkleParams CharacterRigSubsystem::currentDynamicWrinkleParams() const
{
    CharacterDynamicWrinkleParams p{};
    p.enabled = 0u;
    p.targetMaterialIndex = headMaterialIndex_;
    p.flags = 0u;
    p.eyeMaterialIndex = eyeMaterialIndex_;
    p.params2[1] = headUvCenterU_;
    p.headForwardWS[0] = 0.0f;
    p.headForwardWS[1] = 0.0f;
    p.headForwardWS[2] = 1.0f;
    p.headForwardWS[3] = 0.0f;
    p.headRightWS[0] = 1.0f;
    p.headRightWS[1] = 0.0f;
    p.headRightWS[2] = 0.0f;
    p.headRightWS[3] = 0.0f;

    if (!rigLoaded_ || !controls_.enabled) {
        return p;
    }

    // 0. Live animated head bone world-space orthonormal basis (Face SDF shading in StylizedToon)
    bool hasHeadBasis = false;
    float3 headFwdW(0.0f, 0.0f, 1.0f);
    float3 headRightW(1.0f, 0.0f, 0.0f);
    if (bHead_ >= 0 && static_cast<size_t>(bHead_) < bones_.size()) {
        const size_t headIdx = static_cast<size_t>(bHead_);
        const float4x4& headM = (poseEvaluated_ && headIdx < currentWorldMats_.size())
            ? currentWorldMats_[headIdx]
            : bones_[headIdx].restWorld;
        const float4x4 restInvR = transpose3x3(orthonormalize3x3(bones_[headIdx].restWorld));
        const float4x4 liveR = orthonormalize3x3(headM);
        const float4x4 nodeR = orthonormalize3x3(headNodeWorldMatrix_);
        const float3 fwdChar = transformVector3x3(liveR, transformVector3x3(restInvR, float3(0.0f, 0.0f, 1.0f)));
        const float3 rightChar = transformVector3x3(liveR, transformVector3x3(restInvR, float3(1.0f, 0.0f, 0.0f)));
        const float3 fwdRaw = transformVector3x3(nodeR, fwdChar);
        const float fwdLen = length(fwdRaw);
        if (fwdLen > 1e-5f) {
            headFwdW = fwdRaw * (1.0f / fwdLen);
            float3 rightRaw = transformVector3x3(nodeR, rightChar);
            rightRaw = rightRaw - headFwdW * dot(rightRaw, headFwdW);
            const float rightLen = length(rightRaw);
            if (rightLen > 1e-5f) {
                headRightW = rightRaw * (1.0f / rightLen);
            } else {
                const float3 refUp = std::abs(headFwdW.y) < 0.995f
                    ? float3(0.0f, 1.0f, 0.0f)
                    : float3(0.0f, 0.0f, -1.0f);
                headRightW = normalize(cross(refUp, headFwdW));
            }
            hasHeadBasis = true;
        }
    }

    auto packUnorm2x16 = [](float a, float b) -> float {
        const uint32_t lo = static_cast<uint32_t>(std::lround(std::clamp(a, 0.0f, 4.0f) * (65535.0f / 4.0f)));
        const uint32_t hi = static_cast<uint32_t>(std::lround(std::clamp(b, 0.0f, 4.0f) * (65535.0f / 4.0f)));
        const uint32_t packed = (lo & 0xffffu) | ((hi & 0xffffu) << 16u);
        float out = 0.0f;
        std::memcpy(&out, &packed, sizeof(out));
        return out;
    };

    // 1. M4.3 6-channel OpenRigLogic AnimatedMaps (dynamic facial creases on HeadSkin)
    float wForehead = 0.0f, wGlabella = 0.0f;
    float wCrowsL = 0.0f, wCrowsR = 0.0f;
    float wNasoL = 0.0f, wNasoR = 0.0f;
    const bool wrinklesActive = controls_.facialAnimationEnabled && controls_.rigLogicEnabled &&
        controls_.dynamicWrinklesEnabled && rigLogicEvaluator_.loaded() && headMaterialIndex_ != UINT32_MAX;
    if (wrinklesActive) {
        const auto& ams = rigLogicEvaluator_.animatedMaps();
        auto readAm = [&](int32_t idx) -> float {
            if (idx >= 0 && static_cast<size_t>(idx) < ams.size() && std::isfinite(ams[idx].value)) {
                return std::clamp(ams[idx].value, 0.0f, 1.0f);
            }
            return 0.0f;
        };
        wForehead = readAm(dnaAnimMapForehead_);
        wGlabella = readAm(dnaAnimMapGlabella_);
        wCrowsL   = readAm(dnaAnimMapCrowsL_);
        wCrowsR   = readAm(dnaAnimMapCrowsR_);
        wNasoL    = readAm(dnaAnimMapNasoL_);
        wNasoR    = readAm(dnaAnimMapNasoR_);
    }

    const float nStr = std::clamp(controls_.dynamicWrinkleNormalStrength, 0.0f, 2.5f);
    const float cStr = std::clamp(controls_.dynamicWrinkleCavityStrength, 0.0f, 2.5f);
    const float rStr = std::clamp(controls_.dynamicWrinkleRoughnessStrength, 0.0f, 2.5f);
    const float maxW = std::max({wForehead, wGlabella, wCrowsL, wCrowsR, wNasoL, wNasoR});

    // 2. M4.5A Eye Corneal Optics, Dynamic Upper-Lid Shadow, Tear-Line Meniscus & Cheek Blush
    const bool eyeOpticsOn = controls_.eyeOpticsEnabled &&
        controls_.eyeOpticsStrength > 1e-4f && eyeMaterialIndex_ != UINT32_MAX;
    const float eyeOpticsStr = eyeOpticsOn ? std::clamp(controls_.eyeOpticsStrength, 0.0f, 2.0f) : 0.0f;
    const float eyeLidShadow = eyeOpticsOn
        ? std::clamp(std::max(lastEvalBlinkW_, 0.85f * lastEvalLookDownW_), 0.0f, 1.5f)
        : 0.0f;

    const bool tearLineOn = controls_.tearLineWetnessEnabled &&
        controls_.tearLineWetnessStrength > 1e-4f && headMaterialIndex_ != UINT32_MAX;
    const float tearLineStr = tearLineOn ? std::clamp(controls_.tearLineWetnessStrength, 0.0f, 2.0f) : 0.0f;

    const bool blushOn = controls_.cheekBlushEnabled &&
        controls_.cheekBlushStrength > 1e-4f && headMaterialIndex_ != UINT32_MAX;
    const float rawBlush = std::clamp(controls_.cheekBlushBase, 0.0f, 1.0f) + lastEvalEmotionBlush_;
    const float cheekBlush = blushOn
        ? std::clamp(rawBlush * std::clamp(controls_.cheekBlushStrength, 0.0f, 2.0f), 0.0f, 2.2f)
        : 0.0f;

    const bool debugOn = controls_.dynamicWrinkleDebugMask &&
        (headMaterialIndex_ != UINT32_MAX || eyeMaterialIndex_ != UINT32_MAX);
    const bool anyWrinkle = wrinklesActive && maxW > 1e-4f;
    if (!anyWrinkle && !eyeOpticsOn && !tearLineOn && !(blushOn && cheekBlush > 1e-4f) && !debugOn && !hasHeadBasis) {
        return p;
    }

    p.enabled = 1u;
    p.flags = 0u;
    if (anyWrinkle) {
        if (nStr > 1e-4f) { p.flags |= kCharacterWrinkleFlagNormal; }
        if (rStr > 1e-4f) { p.flags |= kCharacterWrinkleFlagRoughness; }
        if (cStr > 1e-4f) { p.flags |= kCharacterWrinkleFlagCavity; }
    }
    if (debugOn)      { p.flags |= kCharacterWrinkleFlagDebugMask; }
    if (eyeOpticsOn)  { p.flags |= kCharacterWrinkleFlagEyeOptics; }
    if (tearLineOn)   { p.flags |= kCharacterWrinkleFlagTearLine; }
    if (blushOn && cheekBlush > 1e-4f) { p.flags |= kCharacterWrinkleFlagBlush; }
    if (hasHeadBasis) { p.flags |= kCharacterWrinkleFlagHeadBasis; }

    p.weights0[0] = wForehead;
    p.weights0[1] = wGlabella;
    p.weights0[2] = wCrowsL;
    p.weights0[3] = wCrowsR;
    p.weights1[0] = wNasoL;
    p.weights1[1] = wNasoR;
    p.weights1[2] = nStr;
    p.weights1[3] = cStr;
    p.params2[0] = rStr;
    p.params2[1] = headUvCenterU_;
    p.params2[2] = packUnorm2x16(eyeOpticsStr, eyeLidShadow);
    p.params2[3] = packUnorm2x16(tearLineStr, cheekBlush);
    p.headForwardWS[0] = headFwdW.x;
    p.headForwardWS[1] = headFwdW.y;
    p.headForwardWS[2] = headFwdW.z;
    p.headForwardWS[3] = hasHeadBasis ? 1.0f : 0.0f;
    p.headRightWS[0] = headRightW.x;
    p.headRightWS[1] = headRightW.y;
    p.headRightWS[2] = headRightW.z;
    p.headRightWS[3] = 0.0f;
    return p;
}

Buffer* CharacterRigSubsystem::groomScalpCurrPrevBuffer(const scene::Scene* scene, uint32_t& outVertexCount) const
{
    if (!hasActiveRigForScene(scene) || !scalpCurrPrevBuffer_ || !scalpPublishedOnce_ || scalpVertexCount_ == 0u) {
        outVertexCount = 0u;
        return nullptr;
    }
    outVertexCount = scalpVertexCount_;
    return scalpCurrPrevBuffer_.get();
}

float CharacterRigSubsystem::effectiveVerticalLiftMeters() const
{
    if (!rigLoaded_ || !controls_.enabled) {
        return 0.0f;
    }
    return lastProceduralLiftMeters_;
}

bool CharacterRigSubsystem::getLiveEyeAutoFocusWorldPos(
    const scene::Scene* scene,
    float3 cameraWorldPos,
    float3 cameraForwardDir,
    CharacterEyeAutoFocusResult& outResult) const
{
    outResult = CharacterEyeAutoFocusResult{};
    if (!rigLoaded_ || scene == nullptr || scene != observedScene_ ||
        scene->resourceIdentity() != observedSceneIdentity_ || bones_.empty()) {
        return false;
    }

    auto evalBoneMat = [&](int32_t idx) -> const float4x4& {
        if (controls_.enabled && poseEvaluated_ && static_cast<size_t>(idx) < currentWorldMats_.size()) {
            return currentWorldMats_[idx];
        }
        return bones_[idx].restWorld;
    };

    if (hasEyeRig() &&
        static_cast<size_t>(bEyeL_) < bones_.size() &&
        static_cast<size_t>(bEyeR_) < bones_.size()) {
        auto evalCorneaWorld = [&](int32_t eyeIdx, float radiusM) -> float3 {
            const float4x4& eyeM = evalBoneMat(eyeIdx);
            const float3 centerChar = matrixTranslation(eyeM);
            float3 fwdChar = transformVector3x3(eyeM, float3(0.0f, 0.0f, 1.0f));
            const float fwdLen = length(fwdChar);
            fwdChar = (fwdLen > 1e-5f) ? (fwdChar * (1.0f / fwdLen)) : float3(0.0f, 0.0f, 1.0f);
            const float corneaOffset = std::clamp(radiusM, 0.008f, 0.020f) * 0.95f;
            return transformPoint3x4(headNodeWorldMatrix_, centerChar + fwdChar * corneaOffset);
        };

        const float3 leftW = evalCorneaWorld(bEyeL_, eyeRadiusL_);
        const float3 rightW = evalCorneaWorld(bEyeR_, eyeRadiusR_);
        const float3 midW = (leftW + rightW) * 0.5f;

        outResult.leftCorneaWorldPos = leftW;
        outResult.rightCorneaWorldPos = rightW;
        outResult.hasExactEyeRig = true;
        outResult.anchorWorldPos = midW;

        if (std::isfinite(cameraWorldPos.x) && std::isfinite(cameraWorldPos.y) && std::isfinite(cameraWorldPos.z)) {
            float3 fwd = cameraForwardDir;
            const float fwdLen = (std::isfinite(fwd.x) && std::isfinite(fwd.y) && std::isfinite(fwd.z))
                ? length(fwd)
                : 0.0f;
            if (fwdLen > 1e-5f) {
                fwd = fwd * (1.0f / fwdLen);
            } else {
                const float3 toMid = midW - cameraWorldPos;
                const float toLen = length(toMid);
                fwd = (toLen > 1e-5f) ? (toMid * (1.0f / toLen)) : float3(0.0f, 0.0f, -1.0f);
            }

            const float zL = dot(leftW - cameraWorldPos, fwd);
            const float zR = dot(rightW - cameraWorldPos, fwd);
            if (zL > 0.05f && zR > 0.05f) {
                const float3 nearEye = (zL <= zR) ? leftW : rightW;
                const float3 farEye = (zL <= zR) ? rightW : leftW;
                const float dz = std::abs(zL - zR);
                const float smoothT = 0.5f - 0.35f * smoothstep01(0.0f, 0.015f, dz);
                const float t = (dz > 1e-4f) ? std::min(smoothT, 0.0025f / dz) : 0.5f;
                outResult.anchorWorldPos = nearEye * (1.0f - t) + farEye * t;
            } else if (zL > 0.05f) {
                outResult.anchorWorldPos = leftW;
            } else if (zR > 0.05f) {
                outResult.anchorWorldPos = rightW;
            }
        }
        return true;
    }

    if (bHead_ >= 0 && static_cast<size_t>(bHead_) < bones_.size()) {
        const float4x4& headM = evalBoneMat(bHead_);
        const float3 headPos = matrixTranslation(headM);
        float3 headUp = transformVector3x3(headM, float3(0.0f, 1.0f, 0.0f));
        float3 headFwd = transformVector3x3(headM, float3(0.0f, 0.0f, 1.0f));
        const float upLen = length(headUp);
        const float fwdLen = length(headFwd);
        headUp = (upLen > 1e-5f) ? (headUp * (1.0f / upLen)) : float3(0.0f, 1.0f, 0.0f);
        headFwd = (fwdLen > 1e-5f) ? (headFwd * (1.0f / fwdLen)) : float3(0.0f, 0.0f, 1.0f);
        const float3 approxW = transformPoint3x4(headNodeWorldMatrix_, headPos + headUp * 0.055f + headFwd * 0.095f);
        outResult.anchorWorldPos = approxW;
        outResult.leftCorneaWorldPos = approxW;
        outResult.rightCorneaWorldPos = approxW;
        outResult.hasExactEyeRig = false;
        return true;
    }

    return false;
}

bool CharacterRigSubsystem::getLiveEyeAutoFocusWorldPos(
    const scene::Scene* scene,
    float3 cameraWorldPos,
    float3& outAnchorWorldPos) const
{
    CharacterEyeAutoFocusResult res{};
    if (!getLiveEyeAutoFocusWorldPos(scene, cameraWorldPos, float3(0.0f, 0.0f, 0.0f), res)) {
        return false;
    }
    outAnchorWorldPos = res.anchorWorldPos;
    return true;
}

bool CharacterRigSubsystem::setMorphWeight(uint32_t sliderIndex, float weight)
{
    if (sliderIndex >= morphWeights_.size() || !std::isfinite(weight)) {
        return false;
    }
    const auto& desc = morphSliders_[sliderIndex];
    const float clamped = std::clamp(weight, desc.minValue, desc.maxValue);
    if (std::abs(morphWeights_[sliderIndex] - clamped) < 1e-6f) {
        return false;
    }
    morphWeights_[sliderIndex] = clamped;
    poseDirty_ = true;
    return true;
}

bool CharacterRigSubsystem::setMorphWeightByName(std::string_view name, float weight)
{
    for (const auto& s : morphSliders_) {
        if (s.name == name) {
            return setMorphWeight(s.index, weight);
        }
    }
    return false;
}

void CharacterRigSubsystem::resetAllMorphWeights()
{
    activeFacialPreset_ = CharacterFacialExpressionPreset::Neutral;
    bool changed = false;
    for (float& w : morphWeights_) {
        if (std::abs(w) > 1e-6f) {
            w = 0.0f;
            changed = true;
        }
    }
    if (changed) {
        poseDirty_ = true;
    }
}

void CharacterRigSubsystem::resetBodyMorphWeights()
{
    bool changed = false;
    for (const auto& s : morphSliders_) {
        if (s.group != "Face" && s.index < morphWeights_.size() && std::abs(morphWeights_[s.index]) > 1e-6f) {
            morphWeights_[s.index] = 0.0f;
            changed = true;
        }
    }
    if (changed) {
        poseDirty_ = true;
    }
}

void CharacterRigSubsystem::resetFacialMorphWeights()
{
    activeFacialPreset_ = CharacterFacialExpressionPreset::Neutral;
    bool changed = false;
    for (const auto& s : morphSliders_) {
        if (s.group == "Face" && s.index < morphWeights_.size() && std::abs(morphWeights_[s.index]) > 1e-6f) {
            morphWeights_[s.index] = 0.0f;
            changed = true;
        }
    }
    if (changed) {
        poseDirty_ = true;
    }
}

void CharacterRigSubsystem::applyMorphPreset(std::span<const std::pair<std::string_view, float>> overrides)
{
    // Reset only body/outfit sliders so facial expressions are preserved
    for (const auto& s : morphSliders_) {
        if (s.group != "Face" && s.index < morphWeights_.size()) {
            morphWeights_[s.index] = 0.0f;
        }
    }
    for (const auto& [name, val] : overrides) {
        for (const auto& s : morphSliders_) {
            if (s.name == name && s.index < morphWeights_.size()) {
                morphWeights_[s.index] = std::clamp(val, s.minValue, s.maxValue);
                break;
            }
        }
    }
    poseDirty_ = true;
}

std::span<const std::pair<std::string_view, float>> CharacterRigSubsystem::facialExpressionPresetWeights(
    CharacterFacialExpressionPreset preset)
{
    static constexpr std::pair<std::string_view, float> kSoftSmile[] = {
        {"DialogueHappy", 0.65f}, {"MoodHappy", 0.25f},
        {"SquintLeft", 0.30f}, {"SquintRight", 0.30f},
        {"BrowUpLeft", 0.15f}, {"BrowUpRight", 0.15f},
    };
    static constexpr std::pair<std::string_view, float> kWarmSmile[] = {
        {"MoodHappy", 0.78f}, {"DialogueHappy", 0.35f},
        {"SquintLeft", 0.65f}, {"SquintRight", 0.65f},
        {"BrowUpLeft", 0.25f}, {"BrowUpRight", 0.25f},
    };
    static constexpr std::pair<std::string_view, float> kSurprised[] = {
        {"MoodSurprise", 0.78f}, {"BrowUpLeft", 0.85f}, {"BrowUpRight", 0.85f},
        {"LookUp", 0.28f}, {"Oh", 0.25f},
    };
    static constexpr std::pair<std::string_view, float> kPensive[] = {
        {"MoodSad", 0.55f}, {"BrowInLeft", 0.55f}, {"BrowInRight", 0.55f},
        {"BrowUpLeft", 0.22f}, {"BrowUpRight", 0.22f}, {"LookDown", 0.22f},
    };
    static constexpr std::pair<std::string_view, float> kFierce[] = {
        {"MoodAnger", 0.80f}, {"BrowDownLeft", 0.85f}, {"BrowDownRight", 0.85f},
        {"BrowInLeft", 0.75f}, {"BrowInRight", 0.75f},
        {"SquintLeft", 0.55f}, {"SquintRight", 0.55f},
    };
    static constexpr std::pair<std::string_view, float> kPlayfulWink[] = {
        {"BlinkLeft", 0.90f}, {"SquintLeft", 0.60f}, {"SquintRight", 0.35f},
        {"MoodHappy", 0.55f}, {"DialogueHappy", 0.45f},
        {"BrowUpRight", 0.45f}, {"BrowDownLeft", 0.20f},
    };
    static constexpr std::pair<std::string_view, float> kEyesClosed[] = {
        {"BlinkLeft", 0.90f}, {"BlinkRight", 0.90f},
        {"DialogueHappy", 0.30f}, {"BrowUpLeft", 0.10f}, {"BrowUpRight", 0.10f},
    };
    switch (preset) {
    case CharacterFacialExpressionPreset::Neutral:     return {};
    case CharacterFacialExpressionPreset::SoftSmile:   return kSoftSmile;
    case CharacterFacialExpressionPreset::WarmSmile:   return kWarmSmile;
    case CharacterFacialExpressionPreset::Surprised:   return kSurprised;
    case CharacterFacialExpressionPreset::Pensive:     return kPensive;
    case CharacterFacialExpressionPreset::Fierce:      return kFierce;
    case CharacterFacialExpressionPreset::PlayfulWink: return kPlayfulWink;
    case CharacterFacialExpressionPreset::EyesClosed:  return kEyesClosed;
    }
    return {};
}

void CharacterRigSubsystem::applyFacialExpressionPreset(CharacterFacialExpressionPreset preset)
{
    activeFacialPreset_ = preset;
    for (const auto& s : morphSliders_) {
        if (s.group == "Face" && s.index < morphWeights_.size()) {
            morphWeights_[s.index] = 0.0f;
        }
    }
    for (const auto& [name, v] : facialExpressionPresetWeights(preset)) {
        for (const auto& s : morphSliders_) {
            if (s.name == name && s.index < morphWeights_.size()) {
                morphWeights_[s.index] = std::clamp(v, s.minValue, s.maxValue);
                break;
            }
        }
    }
    poseDirty_ = true;
}

std::map<std::string, float> CharacterRigSubsystem::exportActiveBodyMorphWeights(float epsilon) const
{
    std::map<std::string, float> out;
    const float eps = std::max(0.0f, epsilon);
    for (const auto& s : morphSliders_) {
        if (s.group == "Face" || s.index >= morphWeights_.size()) {
            continue;
        }
        const float w = morphWeights_[s.index];
        if (std::isfinite(w) && std::abs(w) > eps) {
            out.emplace(s.name, w);
        }
    }
    return out;
}

std::map<std::string, float> CharacterRigSubsystem::exportFacialMorphOverrides(float epsilon) const
{
    std::map<std::string, float> out;
    const float eps = std::max(0.0f, epsilon);
    const auto presetWeights = facialExpressionPresetWeights(activeFacialPreset_);
    for (const auto& s : morphSliders_) {
        if (s.group != "Face" || s.index >= morphWeights_.size()) {
            continue;
        }
        float baseline = 0.0f;
        for (const auto& [pName, pVal] : presetWeights) {
            if (pName == s.name) {
                baseline = std::clamp(pVal, s.minValue, s.maxValue);
                break;
            }
        }
        const float w = morphWeights_[s.index];
        if (std::isfinite(w) && std::abs(w - baseline) > eps) {
            out.emplace(s.name, w);
        }
    }
    return out;
}

void CharacterRigSubsystem::applyMorphAndFacialState(
    CharacterFacialExpressionPreset facialPreset,
    const std::map<std::string, float>& facialMorphOverrides,
    const std::map<std::string, float>& bodyMorphWeights)
{
    controls_.initialFacialPreset = facialPreset;
    controls_.initialMorphOverrides.clear();
    controls_.initialMorphOverrides.reserve(bodyMorphWeights.size() + facialMorphOverrides.size());
    for (const auto& [name, val] : bodyMorphWeights) {
        if (std::isfinite(val)) {
            controls_.initialMorphOverrides.emplace_back(name, val);
        }
    }
    for (const auto& [name, val] : facialMorphOverrides) {
        if (std::isfinite(val)) {
            controls_.initialMorphOverrides.emplace_back(name, val);
        }
    }

    activeFacialPreset_ = facialPreset;
    if (!rigLoaded_) {
        poseDirty_ = true;
        return;
    }

    resetBodyMorphWeights();
    for (const auto& [name, val] : bodyMorphWeights) {
        if (!std::isfinite(val)) {
            continue;
        }
        for (const auto& s : morphSliders_) {
            if (s.group != "Face" && s.name == name) {
                (void)setMorphWeight(s.index, val);
                break;
            }
        }
    }

    applyFacialExpressionPreset(facialPreset);
    for (const auto& [name, val] : facialMorphOverrides) {
        if (!std::isfinite(val)) {
            continue;
        }
        for (const auto& s : morphSliders_) {
            if (s.group == "Face" && s.name == name) {
                (void)setMorphWeight(s.index, val);
                break;
            }
        }
    }
    poseDirty_ = true;
}

bool CharacterRigSubsystem::hasActiveMorphs() const
{
    const auto& weights = effectiveMorphWeights_.empty() ? morphWeights_ : effectiveMorphWeights_;
    for (float w : weights) {
        if (std::abs(w) > 1e-5f) {
            return true;
        }
    }
    return false;
}

CharacterRigStatus CharacterRigSubsystem::status() const
{
    CharacterRigStatus st{};
    st.loaded = rigLoaded_;
    st.rigName = loadedRigName_;
    st.xpmsseBoneCount = xpmsseBoneCount_;
    uint32_t smpCustomBones = 0u;
    for (size_t i = xpmsseBoneCount_; i < bones_.size(); ++i) {
        if (bones_[i].category != "VirtualEye") {
            ++smpCustomBones;
        }
    }
    st.customBoneCount = smpCustomBones;
    st.matchedMeshCount = static_cast<uint32_t>(meshSkins_.size());
    st.skinnedVertexCount = boundSkinnedVertexCount_;
    st.morphEntryCount = boundMorphEntryCount_;
    st.smpChainCount = static_cast<uint32_t>(smpChains_.size());
    st.smpChainBoneCount = smpChainBoneTotal_;
    st.smpLeafBoneCount = static_cast<uint32_t>(smpLeaves_.size());
    st.smpLateralLinkCount = static_cast<uint32_t>(smpLateralLinks_.size());
    st.smpBodyColliderCount = static_cast<uint32_t>(smpBodyColliders_.size());
    st.softBodyBreastBoneCount = softBodyBreastBoneCount_;
    st.softBodyGluteBoneCount = softBodyGluteBoneCount_;
    st.softBodyBellyBoneCount = softBodyBellyBoneCount_;
    st.facialSliderCount = facialSliderCount_;
    st.hasEyeRig = hasEyeRig();
    st.manifestHighHeelMode = manifestHighHeelMode_;
    st.manifestHighHeelLiftMeters = manifestHighHeelLiftMeters_;
    st.effectiveProceduralLiftMeters = lastProceduralLiftMeters_;
    if (activeClip_ && (activeClip_->valid() || activeClipOzzId_ != UINT32_MAX)) {
        st.hasLoadedClip = true;
        st.loadedClipName = activeClip_->name;
        st.loadedClipLabel = activeClip_->label;
        st.loadedClipDurationSeconds = activeClip_->durationSeconds;
        st.loadedClipTimeSeconds = clipTimeSeconds_;
        st.loadedClipMatchedTrackCount = activeClipMatchedTrackCount_;
    }
    st.crossFadeActive = crossFadeActive_;
    if (rigLogicEvaluator_.loaded()) {
        const auto& rlSum = rigLogicEvaluator_.summary();
        st.hasRigLogicDna = true;
        st.rigLogicActive = controls_.rigLogicEnabled && controls_.facialAnimationEnabled;
        st.rigLogicDnaName = rlSum.dnaName;
        st.rigLogicGuiControlCount = rlSum.guiControlCount;
        st.rigLogicRawControlCount = rlSum.rawControlCount;
        st.rigLogicPsdCount = rlSum.psdCount;
        st.rigLogicJointCount = rlSum.jointCount;
        st.rigLogicBlendShapeCount = rlSum.blendShapeChannelCount;
        st.rigLogicAnimatedMapCount = rlSum.animatedMapCount;
        st.rigLogicPsdCorrectiveRuleCount = rlSum.psdCorrectiveRuleCount;
        st.rigLogicEvalMicroseconds = rlSum.lastEvalMicroseconds;
    }
    st.liveHeadGazeYawDeg = smoothedHeadGazeYawDeg_;
    st.liveHeadGazePitchDeg = smoothedHeadGazePitchDeg_;
    st.liveHeadGazeRollDeg = smoothedHeadGazeRollDeg_;
    st.liveEyeYawDeg = lastEvalEyeYawDeg_;
    st.liveEyePitchDeg = lastEvalEyePitchDeg_;
    st.liveBreathLipParting = lastEvalBreathLipParting_;
    st.liveEyeLidShadow = std::clamp(std::max(lastEvalBlinkW_, 0.85f * lastEvalLookDownW_), 0.0f, 1.5f);
    st.liveCheekBlush = controls_.cheekBlushEnabled
        ? std::clamp((std::clamp(controls_.cheekBlushBase, 0.0f, 1.0f) + lastEvalEmotionBlush_) *
            std::clamp(controls_.cheekBlushStrength, 0.0f, 2.0f), 0.0f, 2.2f)
        : 0.0f;
    st.animStateMachineActive = (controls_.posePreset == CharacterPosePreset::AnimationStateMachine);
    st.animCurrentState = smCurrent_.state;
    st.animOutgoingState = smOutgoing_.state;
    st.animCurrentClipLabel = smLastClipLabel_;
    st.animOutgoingClipLabel = smLastOutgoingLabel_;
    st.animTransitionBlending = smLastBlendActive_;
    st.animTransitionAlpha = smLastBlendAlpha_;
    st.animHeadingYawDeg = smHeadingYawDeg_;
    st.animTimelinePreset = controls_.animTimelinePreset;
    st.animTimelineSegmentLabel = smLastSegLabel_;
    st.animTimelineSegmentIndex = smLastSegIdx_;
    st.animTimelineSegmentCount = static_cast<uint32_t>(smTimelineSegments_.size());
    st.animTimelineTimeSeconds = smTimelineTimeSec_;
    st.animTimelineDurationSeconds = smTimelineTotalSec_;
    st.animCachedClipCount = static_cast<uint32_t>(clipBank_.size());
    st.lastMaxBoneStepDeg = lastMaxBoneStepDeg_;
    st.lastMinFootY = lastMinFootY_;
    st.facialPerformanceActive = facialPerfLastActive_;
    st.facialPerformancePreset = controls_.facialPerformancePreset;
    st.facialPerformanceCueLabel = facialPerfLastCueLabel_;
    st.facialPerformanceActiveViseme = facialPerfLastViseme_;
    st.facialPerformanceCueIndex = facialPerfLastCueIdx_;
    st.facialPerformanceCueCount = static_cast<uint32_t>(facialPerfCues_.size());
    st.facialPerformanceTimeSeconds = facialPerfTimeSec_;
    st.facialPerformanceDurationSeconds = facialPerfTotalSec_;
    st.facialPerformanceSpeechEnvelope = facialPerfLastSpeechEnv_;
    const CharacterOzzStatus ozzSt = ozzRuntime_.status();
    st.ozzCompiledIn = ozzSt.compiledIn;
    st.ozzActive = ozzSt.skeletonReady && controls_.ozzAnimationEnabled;
    st.ozzJointCount = ozzSt.jointCount;
    st.ozzSoaJointCount = ozzSt.soaJointCount;
    st.ozzCachedClipCount = ozzSt.cachedClipCount;
    st.ozzDiskCacheHitCount = ozzSt.diskCacheHitCount;
    st.ozzBakedClipCount = ozzSt.bakedClipCount;
    st.ozzNativeOzzClipCount = ozzSt.nativeOzzClipCount;
    st.ozzTotalSourceBytes = ozzSt.totalSourceBytes;
    st.ozzTotalCompressedBytes = ozzSt.totalOzzBytes;
    st.lastAnimEvalMicroseconds = lastAnimEvalUs_;
    st.lastOzzEvalMicroseconds = lastOzzEvalUs_;
    st.lastLegacyEvalMicroseconds = lastLegacyEvalUs_;
    st.ozzAdditiveClipCount = ozzSt.additiveClipCount;
    st.ozzPartialLayerActive = ozzLastPartialActive_;
    st.ozzPartialMask = controls_.ozzPartialMask;
    st.ozzPartialClipLabel = ozzLastPartialClipLabel_;
    st.ozzPartialMaskedJointCount = ozzRuntime_.maskedJointCount(controls_.ozzPartialMask);
    st.ozzAdditiveLayerActive = ozzLastAdditiveActive_;
    st.ozzAdditiveClipLabel = ozzLastAdditiveClipLabel_;
    st.ozzTwoBoneIkActive = ozzLastTwoBoneIkActive_;
    st.ozzLeftLegIkReached = ozzLastLeftLegReached_;
    st.ozzRightLegIkReached = ozzLastRightLegReached_;
    st.ozzAimIkActive = ozzLastAimIkActive_;
    st.ozzAimIkReached = ozzLastAimReached_;
    st.ozzFootLockActive = ozzLastFootLockActive_;
    st.ozzLeftFootLockWeight = footLock_[0].lockWeight;
    st.ozzRightFootLockWeight = footLock_[1].lockWeight;
    st.ozzLeftFootGroundWeight = footLock_[0].groundWeight;
    st.ozzRightFootGroundWeight = footLock_[1].groundWeight;
    st.ozzPelvisDropMeters = smoothedPelvisDropM_;
    st.ozzLeftFootSlideMm = footLock_[0].lastSlideMm;
    st.ozzRightFootSlideMm = footLock_[1].lastSlideMm;
    st.ozzMinToeY = ozzLastMinToeY_;
    st.rootMotionActive = (controls_.rootMotionMode != CharacterRootMotionMode::InPlace);
    st.rootMotionMode = controls_.rootMotionMode;
    st.rootWorldPosition = rootWorldPos_;
    st.rootWorldVelocity = rootWorldVel_;
    st.rootWorldSpeedMps = length(float3(rootWorldVel_.x, 0.0f, rootWorldVel_.z));
    st.rootWorldHeadingYawDeg = rootWorldYawDeg_;
    st.rootTotalDistanceMeters = rootTotalDistanceMeters_;
    st.rootPathPhaseLabel = rootPathPhaseLabel_;
    st.lastSmpHemTrailMm = lastSmpHemTrailMeters_ * 1000.0f;
    st.lastSoftBodyDispMm = lastSoftBodyMaxDispMeters_ * 1000.0f;
    st.terrainAdaptationActive = terrainLastActive_;
    st.terrainMode = controls_.terrainMode;
    st.terrainWalkableTriCount = static_cast<uint32_t>(terrainWalkableTris_.size());
    st.terrainRootGroundY = terrainLastRootGroundY_;
    st.terrainLeftFootGroundY = terrainLastFootGroundY_[0];
    st.terrainRightFootGroundY = terrainLastFootGroundY_[1];
    st.terrainLeftSlopePitchDeg = terrainLastSlopePitchDeg_[0];
    st.terrainRightSlopePitchDeg = terrainLastSlopePitchDeg_[1];
    st.terrainLeftSlopeRollDeg = terrainLastSlopeRollDeg_[0];
    st.terrainRightSlopeRollDeg = terrainLastSlopeRollDeg_[1];
    st.terrainMaxFootHeightErrMm = terrainLastMaxFootErrMm_;
    st.handIkActive = handIkLastActive_;
    st.handrailDetected = hasSceneHandrail_;
    st.handrailContactActive = handrailLastActive_;
    st.handrailActiveSide = handrailLastSide_;
    st.leftArmIkWeight = armSmoothedWeight_[0];
    st.rightArmIkWeight = armSmoothedWeight_[1];
    st.leftArmIkReached = armLastReached_[0];
    st.rightArmIkReached = armLastReached_[1];
    st.leftHandTargetErrMm = armLastErrMm_[0];
    st.rightHandTargetErrMm = armLastErrMm_[1];
    st.leftForearmTwistDeg = armLastTwistDeg_[0];
    st.rightForearmTwistDeg = armLastTwistDeg_[1];
    st.activeHandheldProp = controls_.handheldPropPreset;
    st.propAttachedActive = propLastAttachedActive_;
    st.hasLanternProp = !propLanternNodes_.empty();
    st.hasStaffProp = !propStaffNodes_.empty();
    st.propPendulumSwingDeg = propLastPendulumSwingDeg_;
    st.propSecondaryGripErrMm = propLastSecondaryErrMm_;
    st.inertialPostureActive = inertialLastActive_;
    st.inertialLeanPitchDeg = inertialPitchRad_ * kRadToDeg;
    st.inertialBankRollDeg = inertialBankRad_ * kRadToDeg;
    st.inertialAccelFwdMps2 = inertialLastAccelFwdMps2_;
    st.inertialCentripetalLatMps2 = inertialLastCentripetalLatMps2_;
    st.inertialSlopePitchDeg = inertialLastSlopePitchDeg_;
    st.inertialComShiftMm = inertialLastComShiftMm_;
    st.strideWarpingActive = strideWarpLastActive_;
    st.strideWarpEffectiveScale = strideWarpLastScale_;
    st.orientationWarpingActive = orientWarpLastActive_;
    st.orientationWarpYawDeg = orientWarpLastYawDeg_;
    st.turnInPlaceActive = turnInPlaceActive_;
    st.turnInPlaceYawErrDeg = turnInPlaceLastYawErrDeg_;
    st.turnInPlaceTriggerCount = turnInPlaceTriggerCount_;
    st.propInteractActive = propInteractLastActive_;
    st.propInteractMode = controls_.propInteractMode;
    st.propInteractPhase = propInteractPhase_;
    st.propInteractPhaseLabel = characterPropInteractPhaseLabel(propInteractPhase_);
    st.propPedestalsDetected = hasScenePedestals_;
    st.propRestingPedestal = propRestingPedestal_;
    st.propSourcePedestal = propSourcePedestal_;
    st.propDestPedestal = propDestPedestal_;
    st.propCarryHandSide = propCarrySide_;
    st.propLiveWorldPos = propLastWorldPos_;
    st.propLastHandoffJumpMm = propLastHandoffJumpMm_;
    st.propLastPlaceErrorMm = propLastPlaceErrMm_;
    st.propInteractDeliveryCount = propInteractDeliveryCount_;
    st.propInteractTransferCount = propInteractTransferCount_;
    const CharacterOzzDeadBlendStatus dbSt = ozzRuntime_.deadBlendStatus();
    st.deadBlendingActive = dbSt.active;
    st.deadBlendMaxResidualDeg = dbSt.maxResidualDeg;
    st.deadBlendCutCount = dbSt.cutCount;
    st.deadBlendEvalUs = dbSt.lastEvalUs;
    st.motionControlActive = motionControlLastActive_;
    st.motionControlMode = controls_.motionControlMode;
    st.motionControlGait = simBone_.activeGait;
    st.motionBackendKind = motionSynthesisBackend_ ? motionSynthesisBackend_->kind() : controls_.motionBackendKind;
    st.motionSynthesisBackendName = motionSynthesisBackend_ ? motionSynthesisBackend_->name() : motionLastBackendName_;
    st.simBoneWorldPos = simBone_.worldPos;
    st.simBoneWorldVel = simBone_.worldVel;
    st.simBoneHeadingYawDeg = simBone_.worldYawRad * kRadToDeg;
    st.simToRootLagMm = motionLastSimRootLagMm_;
    for (size_t ti = 0u; ti < kMotionTrajectoryHorizonCount; ++ti) {
        st.predictedTrajectoryWorldPos[ti] = simBone_.futureSamples[ti].worldPos;
        st.predictedTrajectoryYawDeg[ti] = simBone_.futureSamples[ti].worldYawRad * kRadToDeg;
    }
    st.motionSynthesisCost = motionLastBackendCost_;
    st.motionSynthesisEvalUs = motionLastBackendEvalUs_;
    st.motionControlGamepadConnected = motionLiveGamepadConnected_;
    st.motionDbLoaded = (motionDb_ != nullptr && motionDb_->isLoaded());
    if (st.motionDbLoaded) {
        st.motionDbClipCount = motionDb_->clipCount();
        st.motionDbFrameCount = motionDb_->frameCount();
        st.motionDbSearchableFrames = motionDb_->searchableFrameCount();
    }
    st.motionMatchedClipName = motionLastMatchedClipName_;
    st.motionMatchedClipTimeSec = motionLastMatchedClipTimeSec_;
    st.motionLastSearchUs = motionLastSearchUs_;
    st.motionLastPrunedPct = motionLastPrunedPct_;
    st.motionClipSwitchCount = motionLastClipSwitchCount_;
    st.motionSearchCount = motionLastSearchCount_;
    st.lmmModelLoaded = (lmmModelSet_ != nullptr && lmmModelSet_->isLoaded());
    if (st.lmmModelLoaded) {
        st.lmmRuntimeName = lmmModelSet_->decompressor() ? lmmModelSet_->decompressor()->runtimeName() : "";
        st.lmmTotalWeightBytes = lmmModelSet_->totalWeightBytes();
        st.lmmTrainingFrames = lmmModelSet_->trainingFrames();
        st.lmmTrainedRotErrDeg = lmmModelSet_->trainedMeanRotErrDeg();
        st.lmmTrainedFootErrMm = lmmModelSet_->trainedMeanFootErrMm();
    }
    st.lmmLastDecompUs = lmmLastDecompUs_;
    st.lmmLastStepperUs = lmmLastStepperUs_;
    st.lmmLastProjectorUs = lmmLastProjectorUs_;
    st.lmmProjectionCount = lmmLastProjectionCount_;
    st.lmmDeadBlendCutCount = lmmLastDeadBlendCutCount_;
    st.lmmActiveStyleWeights = lmmLastActiveStyleWeights_;
    return st;
}

std::vector<CharacterRigSubsystem::OzzBenchmarkCase> CharacterRigSubsystem::runOzzVsLegacyBenchmark(
    uint32_t iterationsPerCase)
{
    std::vector<OzzBenchmarkCase> results;
    if (!rigLoaded_ || !ozzRuntime_.isReady() || xpmsseBoneCount_ == 0u) {
        return results;
    }
    const uint32_t iters = std::max(iterationsPerCase, 20u);

    // Save current rig controls & state so benchmark is non-destructive
    const CharacterRigRuntimeControls savedControls = controls_;
    const float savedTimelineT = smTimelineTimeSec_;

    controls_.enabled = true;
    controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
    controls_.animTimelinePreset = CharacterAnimTimelinePreset::RunwayShowcase;
    controls_.animTimelineLoop = true;
    controls_.animApplyTurnRootYaw = true;
    controls_.clipPlaying = false;
    controls_.clipAdditiveBreathing = true;
    controls_.clipFloorContactIk = true;
    controls_.smpPhysicsEnabled = false;
    controls_.softBodyEnabled = false;
    controls_.facialAnimationEnabled = false;
    controls_.ozzPartialMask = CharacterOzzPartialMask::Off;
    controls_.ozzAdditiveLayerEnabled = false;
    controls_.ozzTwoBoneIkEnabled = false;
    controls_.ozzAimIkEnabled = false;
    controls_.ozzFootLockEnabled = false;
    controls_.ozzFootAnkleAlignEnabled = false;
    rebuildTimelineIfNeeded();

    struct CaseSpec {
        const char* label;
        float baseT;
        float spanSec;
        bool isDualBlend;
    };
    const std::array<CaseSpec, 4> specs = {{
        {"SingleClip_Walk_Stride",       3.10f, 1.40f, false},
        {"DualBlend_WalkToTurn_C2",      5.25f, 0.24f, true},
        {"DualBlend_TurnToHipPose_C2",   6.96f, 0.24f, true},
        {"SingleClip_Wave_Greeting",    11.80f, 1.40f, false},
    }};

    for (const auto& sp : specs) {
        OzzBenchmarkCase out{};
        out.label = sp.label;
        out.sampleTimeSec = sp.baseT;
        out.dualClipBlending = sp.isDualBlend;

        // 1. Exact 260-bone world matrix parity check at sp.baseT
        bool geoChanged = false;
        controls_.fixedTimeSeconds = sp.baseT;
        controls_.ozzAnimationEnabled = false;
        poseDirty_ = true;
        resetHistoryNextFrame_ = true;
        evaluatePose(1.0f / 60.0f, geoChanged);
        const std::vector<float4x4> legacyWorlds = currentWorldMats_;

        controls_.fixedTimeSeconds = sp.baseT;
        controls_.ozzAnimationEnabled = true;
        poseDirty_ = true;
        resetHistoryNextFrame_ = true;
        evaluatePose(1.0f / 60.0f, geoChanged);
        const std::vector<float4x4> ozzWorlds = currentWorldMats_;

        const size_t checkN = std::min<size_t>({xpmsseBoneCount_, legacyWorlds.size(), ozzWorlds.size(), bones_.size()});
        float maxPosMm = 0.0f;
        float maxRotDeg = 0.0f;
        std::string worstName;
        for (size_t i = 0u; i < checkN; ++i) {
            const float3 pLeg = matrixTranslation(legacyWorlds[i]);
            const float3 pOzz = matrixTranslation(ozzWorlds[i]);
            const float posMm = length(pOzz - pLeg) * 1000.0f;
            const AnimQuat qLeg = animQuatFromMat3(legacyWorlds[i]);
            const AnimQuat qOzz = animQuatFromMat3(ozzWorlds[i]);
            const float d = std::min(1.0f, std::abs(qLeg.x * qOzz.x + qLeg.y * qOzz.y + qLeg.z * qOzz.z + qLeg.w * qOzz.w));
            const float rotDeg = 2.0f * std::acos(d) * kRadToDeg;
            if (posMm > maxPosMm) {
                maxPosMm = posMm;
                worstName = bones_[i].name;
            }
            if (rotDeg > maxRotDeg) {
                maxRotDeg = rotDeg;
                if (worstName.empty()) { worstName = bones_[i].name; }
            }
        }
        out.maxBonePosDiffMm = maxPosMm;
        out.maxBoneRotDiffDeg = maxRotDeg;
        out.worstBoneName = worstName;

        // 2. Warmup + Timed 60Hz Sweep: Legacy Scalar
        controls_.ozzAnimationEnabled = false;
        for (uint32_t w = 0u; w < 10u; ++w) {
            controls_.fixedTimeSeconds = sp.baseT + (static_cast<float>(w) / 10.0f) * sp.spanSec;
            poseDirty_ = true;
            evaluatePose(1.0f / 60.0f, geoChanged);
        }
        double legacySumUs = 0.0;
        for (uint32_t k = 0u; k < iters; ++k) {
            controls_.fixedTimeSeconds = sp.baseT + (static_cast<float>(k % 60u) / 60.0f) * sp.spanSec;
            poseDirty_ = true;
            evaluatePose(1.0f / 60.0f, geoChanged);
            legacySumUs += static_cast<double>(lastAnimEvalUs_);
        }
        out.legacyMeanUs = static_cast<float>(legacySumUs / static_cast<double>(iters));

        // 3. Warmup + Timed 60Hz Sweep: ozz-animation SIMD
        controls_.ozzAnimationEnabled = true;
        for (uint32_t w = 0u; w < 10u; ++w) {
            controls_.fixedTimeSeconds = sp.baseT + (static_cast<float>(w) / 10.0f) * sp.spanSec;
            poseDirty_ = true;
            evaluatePose(1.0f / 60.0f, geoChanged);
        }
        double ozzSumUs = 0.0;
        for (uint32_t k = 0u; k < iters; ++k) {
            controls_.fixedTimeSeconds = sp.baseT + (static_cast<float>(k % 60u) / 60.0f) * sp.spanSec;
            poseDirty_ = true;
            evaluatePose(1.0f / 60.0f, geoChanged);
            ozzSumUs += static_cast<double>(lastAnimEvalUs_);
        }
        out.ozzMeanUs = static_cast<float>(ozzSumUs / static_cast<double>(iters));
        out.speedupRatio = (out.ozzMeanUs > 1e-3f) ? (out.legacyMeanUs / out.ozzMeanUs) : 1.0f;

        results.push_back(std::move(out));
    }

    // Restore original controls
    controls_ = savedControls;
    smTimelineTimeSec_ = savedTimelineT;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
    return results;
}

CharacterRigSubsystem::OzzBatchBakeSummary CharacterRigSubsystem::prebakeAllDiscoveredOzzClips(
    bool includeAdditive,
    bool forceRebuild)
{
    OzzBatchBakeSummary summary{};
    if (!rigLoaded_ || !ozzRuntime_.isReady() || ozzBaseBones_.empty()) {
        return summary;
    }
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<std::pair<DiscoveredCharacterAnimationClip, bool>> bakeList;
    for (const auto& dc : discoverCharacterAnimationClips(animationsSearchDir_)) {
        if (!dc.isNativeOzz) {
            bakeList.emplace_back(dc, includeAdditive);
        }
    }
    // M6.2: Also pre-bake all MotionDB locomotion clips into native .ozz (base archive only, compact & instant!)
    std::error_code mdbEc;
    const std::filesystem::path motionDbDir = animationsSearchDir_ / "MotionDB";
    if (std::filesystem::is_directory(motionDbDir, mdbEc)) {
        for (const auto& dc : discoverCharacterAnimationClips(motionDbDir)) {
            if (!dc.isNativeOzz) {
                bakeList.emplace_back(dc, false);
            }
        }
    }
    for (const auto& [dc, bakeAdd] : bakeList) {
        ++summary.totalClips;
        OzzBatchBakeClipEntry entry{};
        entry.name = dc.name;
        entry.label = dc.label;

        std::string loadErr;
        auto clipRes = CharacterAnimationClip::loadFromFile(dc.filePath, &loadErr);
        if (!clipRes || !clipRes->valid()) {
            entry.ok = false;
            entry.error = loadErr.empty() ? "Failed to load .mcanim.bin" : loadErr;
            ++summary.failedCount;
            summary.clips.push_back(std::move(entry));
            continue;
        }

        std::string baseErr;
        auto baseRes = ozzRuntime_.ensureClipFromMcAnim(*clipRes, ozzBaseBones_, &baseErr, forceRebuild);
        if (!baseRes) {
            entry.ok = false;
            entry.error = baseErr.empty() ? "Base .ozz bake failed" : baseErr;
            ++summary.failedCount;
            summary.clips.push_back(std::move(entry));
            continue;
        }
        if (const auto* bStats = ozzRuntime_.clipStats(*baseRes)) {
            entry.sourceBytes = bStats->sourceBytes;
            entry.baseOzzBytes = bStats->ozzBytes;
            entry.baseCacheHit = bStats->loadedFromDiskCache;
            summary.totalSourceBytes += bStats->sourceBytes;
            summary.totalBaseOzzBytes += bStats->ozzBytes;
            if (bStats->loadedFromDiskCache) { ++summary.baseCacheHits; }
            else { ++summary.baseNewlyBaked; }
        }

        if (bakeAdd) {
            std::string addErr;
            auto addRes = ozzRuntime_.ensureAdditiveClipFromMcAnim(*clipRes, ozzBaseBones_, &addErr, forceRebuild);
            if (!addRes) {
                entry.ok = false;
                entry.error = addErr.empty() ? "Additive .additive.ozz bake failed" : addErr;
                ++summary.failedCount;
                summary.clips.push_back(std::move(entry));
                continue;
            }
            if (const auto* aStats = ozzRuntime_.clipStats(*addRes)) {
                entry.additiveOzzBytes = aStats->ozzBytes;
                entry.additiveCacheHit = aStats->loadedFromDiskCache;
                summary.totalAdditiveOzzBytes += aStats->ozzBytes;
                if (aStats->loadedFromDiskCache) { ++summary.additiveCacheHits; }
                else { ++summary.additiveNewlyBaked; }
            }
        }

        // Update clipBank_ IDs if already loaded in memory
        std::error_code ec;
        const auto absPath = std::filesystem::weakly_canonical(dc.filePath, ec);
        std::string key = (ec ? dc.filePath : absPath).generic_string();
        std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return char(std::tolower(c)); });
        if (auto it = clipBank_.find(key); it != clipBank_.end() && it->second) {
            it->second->ozzClipId = *baseRes;
            if (bakeAdd) {
                std::string dummy;
                if (auto addId = ozzRuntime_.ensureAdditiveClipFromMcAnim(*clipRes, ozzBaseBones_, &dummy, false)) {
                    it->second->ozzAdditiveClipId = *addId;
                }
            }
        }

        entry.ok = true;
        summary.clips.push_back(std::move(entry));
    }

    summary.elapsedMs = std::chrono::duration<float, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    spdlog::info(
        "[CharacterOzz][PreBake] {} clips in {:.1f}ms | Base: {} cached + {} baked ({:.1f} KiB) | Add: {} cached + {} baked ({:.1f} KiB) | Source: {:.1f} KiB",
        summary.totalClips,
        summary.elapsedMs,
        summary.baseCacheHits,
        summary.baseNewlyBaked,
        static_cast<double>(summary.totalBaseOzzBytes) / 1024.0,
        summary.additiveCacheHits,
        summary.additiveNewlyBaked,
        static_cast<double>(summary.totalAdditiveOzzBytes) / 1024.0,
        static_cast<double>(summary.totalSourceBytes) / 1024.0);
    return summary;
}

std::vector<CharacterRigSubsystem::GaitGroundingCaseMetrics> CharacterRigSubsystem::runM53GaitGroundingAudit()
{
    std::vector<GaitGroundingCaseMetrics> results;
    if (!rigLoaded_ || !ozzRuntime_.isReady() ||
        bLFoot_ < 0 || bRFoot_ < 0 || bLToe_ < 0 || bRToe_ < 0) {
        return results;
    }

    const CharacterRigRuntimeControls savedControls = controls_;
    const float savedTimelineT = smTimelineTimeSec_;
    const float savedYaw = smHeadingYawDeg_;

    const float restLFootY = matrixTranslation(bones_[bLFoot_].restWorld).y;
    const float restRFootY = matrixTranslation(bones_[bRFoot_].restWorld).y;
    const float restLToeY  = matrixTranslation(bones_[bLToe_].restWorld).y;
    const float restRToeY  = matrixTranslation(bones_[bRToe_].restWorld).y;
    const float engageH = std::clamp(controls_.ozzFootLockEngageHeightM, 0.005f, 0.08f);

    struct AuditCaseSpec {
        const char* label;
        bool useTimeline;
        CharacterAnimStateId state;
        float startT;
        float durationSec;
        bool measurePivotSlide; // true for Turn & Transition cases where stance feet should remain XZ-anchored
    };
    const std::array<AuditCaseSpec, 4> cases = {{
        {"Walk_Cycle_RunwayWalk",          false, CharacterAnimStateId::Walk,     0.00f, 1.20f, false},
        {"Run_Cycle_GoetiaMageRun",        false, CharacterAnimStateId::Run,      0.00f, 0.80f, false},
        {"Turn_Left90_PivotLock",          false, CharacterAnimStateId::TurnLeft, 0.00f, 1.65f, true},
        {"Transition_WalkToTurnToHipPose", true,  CharacterAnimStateId::Walk,     4.50f, 3.50f, true},
    }};

    constexpr float kDt = 1.0f / 60.0f;

    for (const auto& cs : cases) {
        const uint32_t frameCount = std::max(2u, static_cast<uint32_t>(std::round(cs.durationSec / kDt)));
        GaitGroundingCaseMetrics out{};
        out.label = cs.label;
        out.frameCount = frameCount;
        out.durationSec = cs.durationSec;
        out.frames.resize(frameCount);

        for (int pass = 0; pass < 2; ++pass) {
            const bool lockOn = (pass == 1);
            controls_ = savedControls;
            controls_.enabled = true;
            controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
            controls_.animTimelinePreset = cs.useTimeline
                ? CharacterAnimTimelinePreset::RunwayShowcase
                : CharacterAnimTimelinePreset::Off;
            controls_.animTargetState = cs.state;
            controls_.animTimelineLoop = true;
            controls_.animApplyTurnRootYaw = true;
            controls_.clipPlaying = false;
            controls_.clipAdditiveBreathing = true;
            controls_.clipFloorContactIk = true;
            controls_.legIkEnabled = true;
            controls_.ozzAnimationEnabled = true;
            controls_.ozzPartialMask = CharacterOzzPartialMask::Off;
            controls_.ozzAdditiveLayerEnabled = false;
            controls_.ozzTwoBoneIkEnabled = true;
            controls_.ozzLegIkSoften = 0.97f;
            controls_.ozzAimIkEnabled = false;
            controls_.ozzFootLockEnabled = lockOn;
            controls_.ozzFootAnkleAlignEnabled = lockOn;
            controls_.ozzFootLockWeight = 1.0f;
            controls_.ozzFootAnkleAlignStrength = 0.88f;
            controls_.smpPhysicsEnabled = false;
            controls_.softBodyEnabled = false;
            controls_.facialAnimationEnabled = false;

            if (cs.useTimeline) {
                setAnimTimelinePreset(CharacterAnimTimelinePreset::RunwayShowcase, true, true);
            } else {
                setAnimTimelinePreset(CharacterAnimTimelinePreset::Off, true, true);
                resetAnimStateMachineHeading();
                (void)requestAnimState(cs.state, 0.0f, true);
            }
            footLock_ = {};
            footLockResetPending_ = true;
            smoothedPelvisDropM_ = 0.0f;

            float maxAnklePenMm = 0.0f;
            float maxToePenMm = 0.0f;
            double rollDegSum = 0.0;
            uint32_t stanceRollSamples = 0u;
            double totalSlideMm = 0.0;
            float maxSlideMps = 0.0f;
            float maxPelvisDropMm = 0.0f;
            double lockDutySum = 0.0;
            double evalUsSum = 0.0;
            float3 prevFootL(0.0f), prevFootR(0.0f);
            bool hasPrev = false;

            for (uint32_t fi = 0u; fi < frameCount; ++fi) {
                const float curT = cs.startT + static_cast<float>(fi) * kDt;
                controls_.fixedTimeSeconds = curT;
                poseDirty_ = true;
                if (fi == 0u) {
                    resetHistoryNextFrame_ = true;
                    footLockResetPending_ = true;
                }
                bool geoChanged = false;
                evaluatePose(kDt, geoChanged);
                evalUsSum += static_cast<double>(lastAnimEvalUs_);

                const float3 fL = matrixTranslation(currentWorldMats_[bLFoot_]);
                const float3 fR = matrixTranslation(currentWorldMats_[bRFoot_]);
                const float3 tL = matrixTranslation(currentWorldMats_[bLToe_]);
                const float3 tR = matrixTranslation(currentWorldMats_[bRToe_]);

                const float anklePenL = std::max(0.0f, (restLFootY - fL.y) * 1000.0f);
                const float anklePenR = std::max(0.0f, (restRFootY - fR.y) * 1000.0f);
                const float toePenL   = std::max(0.0f, (restLToeY  - tL.y) * 1000.0f);
                const float toePenR   = std::max(0.0f, (restRToeY  - tR.y) * 1000.0f);
                const float anklePen = std::max(anklePenL, anklePenR);
                const float toePen = std::max(toePenL, toePenR);
                maxAnklePenMm = std::max(maxAnklePenMm, anklePen);
                maxToePenMm = std::max(maxToePenMm, toePen);

                // Measure sole lateral roll angle (deg) on grounded stance feet
                auto measureRollDeg = [&](int32_t footIdx, int side) -> float {
                    const float3 rW = normalize(transformVector3x3(
                        orthonormalize3x3(currentWorldMats_[footIdx]), ozzFootLocalRight_[side]));
                    return std::abs(std::asin(std::clamp(rW.y, -1.0f, 1.0f))) * kRadToDeg;
                };
                const float clearL = std::min(fL.y - restLFootY, tL.y - restLToeY);
                const float clearR = std::min(fR.y - restRFootY, tR.y - restRToeY);
                if (clearL <= engageH) {
                    rollDegSum += static_cast<double>(measureRollDeg(bLFoot_, 0));
                    ++stanceRollSamples;
                }
                if (clearR <= engageH) {
                    rollDegSum += static_cast<double>(measureRollDeg(bRFoot_, 1));
                    ++stanceRollSamples;
                }

                // Measure support-foot horizontal slide during pivot turns & C2 transitions
                float framePivotSlideMm = 0.0f;
                if (hasPrev) {
                    const float dL = std::hypot(fL.x - prevFootL.x, fL.z - prevFootL.z);
                    const float dR = std::hypot(fR.x - prevFootR.x, fR.z - prevFootR.z);
                    // Lower support foot is the grounded pivot foot
                    const bool leftLower = (clearL <= clearR);
                    const float supportClear = leftLower ? clearL : clearR;
                    const float supportSlideM = leftLower ? dL : dR;
                    if (supportClear <= engageH) {
                        framePivotSlideMm = supportSlideM * 1000.0f;
                        totalSlideMm += static_cast<double>(framePivotSlideMm);
                        maxSlideMps = std::max(maxSlideMps, supportSlideM / kDt);
                    }
                }
                prevFootL = fL;
                prevFootR = fR;
                hasPrev = true;

                auto& fs = out.frames[fi];
                fs.timeSec = curT;
                if (!lockOn) {
                    fs.offMinFootY = std::min(fL.y, fR.y);
                    fs.offMinToeY = std::min(tL.y, tR.y);
                    fs.offAnklePenMm = anklePen;
                    fs.offToePenMm = toePen;
                    fs.offPivotSlideMm = framePivotSlideMm;
                } else {
                    fs.onMinFootY = std::min(fL.y, fR.y);
                    fs.onMinToeY = std::min(tL.y, tR.y);
                    fs.onAnklePenMm = anklePen;
                    fs.onToePenMm = toePen;
                    fs.onPivotSlideMm = framePivotSlideMm;
                    fs.leftLockWeight = footLock_[0].lockWeight;
                    fs.rightLockWeight = footLock_[1].lockWeight;
                    fs.pelvisDropMm = smoothedPelvisDropM_ * 1000.0f;
                    maxPelvisDropMm = std::max(maxPelvisDropMm, fs.pelvisDropMm);
                    lockDutySum += static_cast<double>(std::max(footLock_[0].lockWeight, footLock_[1].lockWeight));
                }
            }

            const float meanRoll = (stanceRollSamples > 0u)
                ? static_cast<float>(rollDegSum / static_cast<double>(stanceRollSamples))
                : 0.0f;
            const float meanUs = static_cast<float>(evalUsSum / static_cast<double>(frameCount));
            if (!lockOn) {
                out.offMaxAnklePenMm = maxAnklePenMm;
                out.offMaxToePenMm = maxToePenMm;
                out.offMeanStanceRollDeg = meanRoll;
                out.offTotalPivotSlideMm = static_cast<float>(totalSlideMm);
                out.offMaxPivotSlideMps = maxSlideMps;
                out.offMeanEvalUs = meanUs;
            } else {
                out.onMaxAnklePenMm = maxAnklePenMm;
                out.onMaxToePenMm = maxToePenMm;
                out.onMeanStanceRollDeg = meanRoll;
                out.onTotalPivotSlideMm = static_cast<float>(totalSlideMm);
                out.onMaxPivotSlideMps = maxSlideMps;
                out.onMaxPelvisDropMm = maxPelvisDropMm;
                out.onMeanLockDutyPct = static_cast<float>(100.0 * lockDutySum / static_cast<double>(frameCount));
                out.onMeanEvalUs = meanUs;
            }
        }

        spdlog::info(
            "[M53GaitAudit] {:30s} | AnklePen {:.2f}->{:.2f}mm | ToePen {:.2f}->{:.2f}mm | Roll {:.2f}->{:.2f}deg | PivotSlide {:.1f}->{:.1f}mm ({:.2f}->{:.2f}m/s) | PelvisDrop={:.1f}mm",
            out.label,
            out.offMaxAnklePenMm, out.onMaxAnklePenMm,
            out.offMaxToePenMm, out.onMaxToePenMm,
            out.offMeanStanceRollDeg, out.onMeanStanceRollDeg,
            out.offTotalPivotSlideMm, out.onTotalPivotSlideMm,
            out.offMaxPivotSlideMps, out.onMaxPivotSlideMps,
            out.onMaxPelvisDropMm);
        results.push_back(std::move(out));
    }

    // Restore original controls cleanly
    controls_ = savedControls;
    smTimelineTimeSec_ = savedTimelineT;
    smHeadingYawDeg_ = savedYaw;
    footLock_ = {};
    footLockResetPending_ = true;
    smoothedPelvisDropM_ = 0.0f;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
    return results;
}

std::vector<CharacterRigSubsystem::RootMotionAuditCaseMetrics> CharacterRigSubsystem::runM54RootMotionAudit()
{
    std::vector<RootMotionAuditCaseMetrics> results;
    if (!rigLoaded_ || !ozzRuntime_.isReady() ||
        bLThigh_ < 0 || bLCalf_ < 0 || bLFoot_ < 0 ||
        bRThigh_ < 0 || bRCalf_ < 0 || bRFoot_ < 0) {
        return results;
    }

    // Save full live rig controls & state so audit leaves runtime completely intact
    const CharacterRigRuntimeControls savedControls = controls_;
    const float savedAnimTime = animTimeSeconds_;
    const float savedClipTime = clipTimeSeconds_;
    const float savedSmTimelineTime = smTimelineTimeSec_;
    const uint32_t savedSmLoopCount = smTimelineLoopCount_;
    const float savedSmHeading = smHeadingYawDeg_;
    const StateMachineSlot savedSmCurrent = smCurrent_;
    const StateMachineSlot savedSmOutgoing = smOutgoing_;
    const bool savedSmHasOutgoing = smHasOutgoing_;
    const bool savedSmBlendActive = smBlendActive_;
    const float savedSmBlendElapsed = smBlendElapsedSec_;
    const float savedSmBlendDur = smBlendDurationSec_;
    const float3 savedRootPos = rootWorldPos_;
    const float3 savedRootVel = rootWorldVel_;
    const float savedRootYaw = rootWorldYawDeg_;
    const float savedRootSpeed = rootSmoothedSpeedMps_;
    const float savedRootDist = rootTotalDistanceMeters_;
    const RunwayPathPhase savedRunwayPhase = runwayPhase_;
    const float savedRunwayElapsed = runwayPhaseElapsedSec_;
    const uint32_t savedRunwayLaps = runwayLapCount_;
    const std::string savedPathLabel = rootPathPhaseLabel_;

    const float restLFootY = matrixTranslation(bones_[bLFoot_].restWorld).y;
    const float restRFootY = matrixTranslation(bones_[bRFoot_].restWorld).y;
    const float restLToeY = (bLToe_ >= 0) ? matrixTranslation(bones_[bLToe_].restWorld).y : 0.005f;
    const float restRToeY = (bRToe_ >= 0) ? matrixTranslation(bones_[bRToe_].restWorld).y : 0.005f;
    const std::array<int32_t, 2> footIds = {bLFoot_, bRFoot_};
    const std::array<int32_t, 2> toeIds  = {bLToe_,  bRToe_};
    const std::array<float, 2> restFY    = {restLFootY, restRFootY};
    const std::array<float, 2> restTY    = {restLToeY,  restRToeY};

    constexpr float kDt = 1.0f / 60.0f;

    struct AuditSpec {
        const char* label;
        CharacterRootMotionMode mode;
        CharacterAnimStateId initialState;
        float durationSec;
        bool compareOffVsOn;
        float runwayLenM;
        float circleRadM;
        float holdSec;
    };
    const std::array<AuditSpec, 4> specs = {{
        {"Walk_World_FootLock_AB",   CharacterRootMotionMode::FreeLocomotion,   CharacterAnimStateId::Walk, 4.0f,  true,  3.2f, 1.35f, 1.6f},
        {"Run_World_FootLock_AB",    CharacterRootMotionMode::FreeLocomotion,   CharacterAnimStateId::Run,  3.5f,  true,  3.2f, 1.35f, 1.6f},
        {"RunwayCatwalk_OutAndBack", CharacterRootMotionMode::RunwayCatwalk,    CharacterAnimStateId::Walk, 16.0f, false, 3.2f, 1.35f, 1.6f},
        {"CircularShowcase_Orbit",   CharacterRootMotionMode::CircularShowcase, CharacterAnimStateId::Walk, 14.0f, false, 3.2f, 1.35f, 1.6f},
    }};

    auto makeBaseControls = [&](const AuditSpec& sp, bool footLockOn) {
        CharacterRigRuntimeControls c{};
        c.enabled = true;
        c.posePreset = CharacterPosePreset::AnimationStateMachine;
        c.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        c.animTargetState = sp.initialState;
        c.animApplyTurnRootYaw = true;
        c.animTimelineSyncExpressions = false;
        c.clipPlaying = true;
        c.clipLoop = true;
        c.clipPlaybackSpeed = 1.0f;
        c.clipFloorContactIk = true;
        c.clipAdditiveBreathing = true;
        c.breathingEnabled = true;
        c.legIkEnabled = true;
        c.ozzAnimationEnabled = true;
        c.ozzTwoBoneIkEnabled = true;
        c.ozzLegIkSoften = 0.97f;
        c.ozzAimIkEnabled = false;
        c.ozzFootLockEnabled = footLockOn;
        c.ozzFootLockWeight = footLockOn ? 1.0f : 0.0f;
        c.ozzFootAnkleAlignEnabled = footLockOn;
        c.ozzFootAnkleAlignStrength = footLockOn ? 0.88f : 0.0f;
        c.ozzFootPelvisDropMaxM = 0.035f;
        c.rootMotionMode = sp.mode;
        c.rootMotionSpeedScale = 1.0f;
        c.rootMotionRunwayLengthM = sp.runwayLenM;
        c.rootMotionCircleRadiusM = sp.circleRadM;
        c.rootMotionCircleClockwise = false;
        c.rootMotionTurnHoldSec = sp.holdSec;
        c.smpPhysicsEnabled = true;
        c.smpWindStrength = 0.0f; // Pure locomotion airflow test!
        c.softBodyEnabled = true;
        c.facialAnimationEnabled = false;
        c.fixedTimeSeconds = -1.0f;
        c.fixedStepDeltaSeconds = kDt;
        return c;
    };

    struct PassStats {
        float totalDistanceM = 0.0f;
        float speedSum = 0.0f;
        float maxSpeedMps = 0.0f;
        float minX = 1e6f, maxX = -1e6f;
        float minZ = 1e6f, maxZ = -1e6f;
        float headingAccumDeg = 0.0f;
        float radialErrSumMm = 0.0f;
        uint32_t radialErrCount = 0u;
        float totalStanceSlipMm = 0.0f;
        float maxStanceSlipMps = 0.0f;
        float maxAnklePenMm = 0.0f;
        float maxToePenMm = 0.0f;
        float maxPelvisDropMm = 0.0f;
        double lockDutySum = 0.0;
        float maxSmpTrailMm = 0.0f;
        float maxSoftBodyDispMm = 0.0f;
        double evalUsSum = 0.0;
        std::vector<float> posX, posZ, yawDeg, spdMps, slipMm, toePenMm, lLockW, rLockW, dropMm, smpMm, softMm;
    };

    auto runPass = [&](const AuditSpec& sp, bool footLockOn, uint32_t frames) -> PassStats {
        PassStats ps{};
        ps.posX.resize(frames, 0.0f);
        ps.posZ.resize(frames, 0.0f);
        ps.yawDeg.resize(frames, 0.0f);
        ps.spdMps.resize(frames, 0.0f);
        ps.slipMm.resize(frames, 0.0f);
        ps.toePenMm.resize(frames, 0.0f);
        ps.lLockW.resize(frames, 0.0f);
        ps.rLockW.resize(frames, 0.0f);
        ps.dropMm.resize(frames, 0.0f);
        ps.smpMm.resize(frames, 0.0f);
        ps.softMm.resize(frames, 0.0f);

        controls_ = makeBaseControls(sp, footLockOn);
        resetAnimationHistory();
        resetRootMotionPose();
        smCurrent_ = {};
        smOutgoing_ = {};
        smHasOutgoing_ = false;
        smBlendActive_ = false;
        (void)requestAnimState(sp.initialState, 0.0f, true);
        if (sp.mode == CharacterRootMotionMode::RunwayCatwalk) {
            runwayPhase_ = RunwayPathPhase::OutboundWalk;
            runwayPhaseElapsedSec_ = 0.0f;
        }

        std::array<float3, 2> prevFootW{};
        bool hasPrevFoot = false;
        float prevYawDeg = 0.0f;

        for (uint32_t f = 0u; f < frames; ++f) {
            bool geomChanged = false;
            evaluatePose(kDt, geomChanged);
            resetHistoryNextFrame_ = false;

            const float spd = std::hypot(rootWorldVel_.x, rootWorldVel_.z);
            ps.posX[f] = rootWorldPos_.x;
            ps.posZ[f] = rootWorldPos_.z;
            ps.yawDeg[f] = rootWorldYawDeg_;
            ps.spdMps[f] = spd;
            ps.minX = std::min(ps.minX, rootWorldPos_.x);
            ps.maxX = std::max(ps.maxX, rootWorldPos_.x);
            ps.minZ = std::min(ps.minZ, rootWorldPos_.z);
            ps.maxZ = std::max(ps.maxZ, rootWorldPos_.z);
            ps.speedSum += spd;
            ps.maxSpeedMps = std::max(ps.maxSpeedMps, spd);
            if (f > 0u) {
                float dy = std::fmod(rootWorldYawDeg_ - prevYawDeg + 540.0f, 360.0f) - 180.0f;
                ps.headingAccumDeg += std::abs(dy);
            }
            prevYawDeg = rootWorldYawDeg_;

            const float tSec = static_cast<float>(f) * kDt;
            if (sp.mode == CharacterRootMotionMode::RunwayCatwalk) {
                ps.radialErrSumMm += std::abs(rootWorldPos_.x) * 1000.0f;
                ++ps.radialErrCount;
            } else if (sp.mode == CharacterRootMotionMode::CircularShowcase && tSec >= 2.5f) {
                const float r = std::hypot(rootWorldPos_.x, rootWorldPos_.z);
                ps.radialErrSumMm += std::abs(r - sp.circleRadM) * 1000.0f;
                ++ps.radialErrCount;
            }

            float frameSlipMm = 0.0f;
            float frameToePenMm = 0.0f;
            for (size_t s = 0u; s < 2u; ++s) {
                const float3 fp = matrixTranslation(currentWorldMats_[footIds[s]]);
                const float3 tp = (toeIds[s] >= 0) ? matrixTranslation(currentWorldMats_[toeIds[s]]) : fp;
                const float aPen = std::max(0.0f, restFY[s] - fp.y) * 1000.0f;
                const float tPen = std::max(0.0f, restTY[s] - tp.y) * 1000.0f;
                ps.maxAnklePenMm = std::max(ps.maxAnklePenMm, aPen);
                ps.maxToePenMm = std::max(ps.maxToePenMm, tPen);
                frameToePenMm = std::max(frameToePenMm, tPen);

                const float soleClear = std::min(fp.y - restFY[s], tp.y - restTY[s]);
                if (hasPrevFoot && soleClear <= 0.025f) {
                    const float slipM = std::hypot(fp.x - prevFootW[s].x, fp.z - prevFootW[s].z);
                    const float slipMm = slipM * 1000.0f;
                    const float slipMps = slipM / kDt;
                    frameSlipMm = std::max(frameSlipMm, slipMm);
                    ps.totalStanceSlipMm += slipMm;
                    ps.maxStanceSlipMps = std::max(ps.maxStanceSlipMps, slipMps);
                }
                prevFootW[s] = fp;
            }
            hasPrevFoot = true;

            ps.slipMm[f] = frameSlipMm;
            ps.toePenMm[f] = frameToePenMm;
            ps.lLockW[f] = footLock_[0].lockWeight;
            ps.rLockW[f] = footLock_[1].lockWeight;
            ps.dropMm[f] = smoothedPelvisDropM_ * 1000.0f;
            ps.smpMm[f] = lastSmpHemTrailMeters_ * 1000.0f;
            ps.softMm[f] = lastSoftBodyMaxDispMeters_ * 1000.0f;
            ps.maxPelvisDropMm = std::max(ps.maxPelvisDropMm, ps.dropMm[f]);
            ps.maxSmpTrailMm = std::max(ps.maxSmpTrailMm, ps.smpMm[f]);
            ps.maxSoftBodyDispMm = std::max(ps.maxSoftBodyDispMm, ps.softMm[f]);
            if (footLock_[0].lockWeight > 0.35f || footLock_[1].lockWeight > 0.35f) {
                ps.lockDutySum += 1.0;
            }
            ps.evalUsSum += static_cast<double>(lastAnimEvalUs_);
        }
        ps.totalDistanceM = rootTotalDistanceMeters_;
        return ps;
    };

    for (const auto& sp : specs) {
        const uint32_t frames = static_cast<uint32_t>(std::round(sp.durationSec / kDt));
        PassStats offStats{};
        if (sp.compareOffVsOn) {
            offStats = runPass(sp, /*footLockOn=*/false, frames);
        }
        const PassStats onStats = runPass(sp, /*footLockOn=*/true, frames);

        RootMotionAuditCaseMetrics m{};
        m.label = sp.label;
        m.mode = sp.mode;
        m.frameCount = frames;
        m.durationSec = sp.durationSec;
        m.totalDistanceMeters = onStats.totalDistanceM;
        m.meanSpeedMps = (frames > 0u) ? (onStats.speedSum / static_cast<float>(frames)) : 0.0f;
        m.maxSpeedMps = onStats.maxSpeedMps;
        m.minPosX = onStats.minX;
        m.maxPosX = onStats.maxX;
        m.minPosZ = onStats.minZ;
        m.maxPosZ = onStats.maxZ;
        m.headingSpanDeg = onStats.headingAccumDeg;
        m.pathRadialErrorMm = (onStats.radialErrCount > 0u)
            ? (onStats.radialErrSumMm / static_cast<float>(onStats.radialErrCount))
            : 0.0f;
        m.offTotalStanceSlipMm = sp.compareOffVsOn ? offStats.totalStanceSlipMm : 0.0f;
        m.onTotalStanceSlipMm = onStats.totalStanceSlipMm;
        m.offMaxStanceSlipMps = sp.compareOffVsOn ? offStats.maxStanceSlipMps : 0.0f;
        m.onMaxStanceSlipMps = onStats.maxStanceSlipMps;
        m.offMaxToePenMm = sp.compareOffVsOn ? offStats.maxToePenMm : 0.0f;
        m.onMaxToePenMm = onStats.maxToePenMm;
        m.onMaxAnklePenMm = onStats.maxAnklePenMm;
        m.onMaxPelvisDropMm = onStats.maxPelvisDropMm;
        m.onMeanLockDutyPct = (frames > 0u) ? static_cast<float>(100.0 * onStats.lockDutySum / static_cast<double>(frames)) : 0.0f;
        m.maxSmpTrailMm = onStats.maxSmpTrailMm;
        m.maxSoftBodyDispMm = onStats.maxSoftBodyDispMm;
        m.onMeanEvalUs = (frames > 0u) ? static_cast<float>(onStats.evalUsSum / static_cast<double>(frames)) : 0.0f;

        m.frames.resize(frames);
        for (uint32_t f = 0u; f < frames; ++f) {
            auto& fr = m.frames[f];
            fr.timeSec = static_cast<float>(f) * kDt;
            fr.posX = onStats.posX[f];
            fr.posZ = onStats.posZ[f];
            fr.headingYawDeg = onStats.yawDeg[f];
            fr.speedMps = onStats.spdMps[f];
            fr.offStanceSlipMm = sp.compareOffVsOn ? offStats.slipMm[f] : 0.0f;
            fr.onStanceSlipMm = onStats.slipMm[f];
            fr.offToePenMm = sp.compareOffVsOn ? offStats.toePenMm[f] : 0.0f;
            fr.onToePenMm = onStats.toePenMm[f];
            fr.leftLockWeight = onStats.lLockW[f];
            fr.rightLockWeight = onStats.rLockW[f];
            fr.pelvisDropMm = onStats.dropMm[f];
            fr.smpTrailMm = onStats.smpMm[f];
            fr.softBodyDispMm = onStats.softMm[f];
        }
        results.push_back(std::move(m));
    }

    // Restore full live state cleanly
    controls_ = savedControls;
    animTimeSeconds_ = savedAnimTime;
    clipTimeSeconds_ = savedClipTime;
    smTimelineTimeSec_ = savedSmTimelineTime;
    smTimelineLoopCount_ = savedSmLoopCount;
    smHeadingYawDeg_ = savedSmHeading;
    smCurrent_ = savedSmCurrent;
    smOutgoing_ = savedSmOutgoing;
    smHasOutgoing_ = savedSmHasOutgoing;
    smBlendActive_ = savedSmBlendActive;
    smBlendElapsedSec_ = savedSmBlendElapsed;
    smBlendDurationSec_ = savedSmBlendDur;
    rootWorldPos_ = savedRootPos;
    rootWorldVel_ = savedRootVel;
    rootWorldYawDeg_ = savedRootYaw;
    rootSmoothedSpeedMps_ = savedRootSpeed;
    rootTotalDistanceMeters_ = savedRootDist;
    runwayPhase_ = savedRunwayPhase;
    runwayPhaseElapsedSec_ = savedRunwayElapsed;
    runwayLapCount_ = savedRunwayLaps;
    rootPathPhaseLabel_ = savedPathLabel;
    footLockResetPending_ = true;
    smpResetPending_ = true;
    softBodyResetPending_ = true;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
    bool dummyChanged = false;
    evaluatePose(0.0f, dummyChanged);
    return results;
}

std::vector<CharacterRigSubsystem::TerrainAdaptationAuditCaseMetrics> CharacterRigSubsystem::runM54BTerrainAdaptationAudit()
{
    std::vector<TerrainAdaptationAuditCaseMetrics> results;
    if (!rigLoaded_ || !ozzRuntime_.isReady() || bLFoot_ < 0 || bRFoot_ < 0 || bRoot_ < 0) {
        return results;
    }

    // Save full live state so the 60 Hz audit is 100% non-destructive
    const CharacterRigRuntimeControls savedControls = controls_;
    const float savedAnimTime = animTimeSeconds_;
    const float savedClipTime = clipTimeSeconds_;
    const float savedSmTimelineTime = smTimelineTimeSec_;
    const uint32_t savedSmLoopCount = smTimelineLoopCount_;
    const float savedSmHeading = smHeadingYawDeg_;
    const StateMachineSlot savedSmCurrent = smCurrent_;
    const StateMachineSlot savedSmOutgoing = smOutgoing_;
    const bool savedSmHasOutgoing = smHasOutgoing_;
    const bool savedSmBlendActive = smBlendActive_;
    const float savedSmBlendElapsed = smBlendElapsedSec_;
    const float savedSmBlendDur = smBlendDurationSec_;
    const float3 savedRootPos = rootWorldPos_;
    const float3 savedRootVel = rootWorldVel_;
    const float savedRootYaw = rootWorldYawDeg_;
    const float savedRootSpeed = rootSmoothedSpeedMps_;
    const float savedRootDist = rootTotalDistanceMeters_;
    const RunwayPathPhase savedRunwayPhase = runwayPhase_;
    const float savedRunwayElapsed = runwayPhaseElapsedSec_;
    const uint32_t savedRunwayLaps = runwayLapCount_;
    const std::string savedPathLabel = rootPathPhaseLabel_;

    const bool hasSceneWalkable = !terrainWalkableTris_.empty();
    const CharacterTerrainMode stageMode = hasSceneWalkable
        ? CharacterTerrainMode::AutoScene
        : CharacterTerrainMode::RunwayRampAndStairs;

    struct AuditCaseSpec {
        const char* label;
        CharacterTerrainMode terrainMode;
        CharacterRootMotionMode rootMode;
        CharacterAnimStateId startState;
        float durationSec;
        float runwayLenM;
        float circleRadM;
        float3 startPos;
        float startYawDeg;
    };
    const std::array<AuditCaseSpec, 4> kCases = {{
        {"Ramp_14deg_AscentDescent_AB",  stageMode,                            CharacterRootMotionMode::RunwayCatwalk,    CharacterAnimStateId::Walk, 8.6f,  4.4f, 1.35f, float3(0.0f, 0.0f, 0.0f),   0.0f},
        {"Stairs_5Step_Climb_AB",        stageMode,                            CharacterRootMotionMode::FreeLocomotion,   CharacterAnimStateId::Walk, 2.25f, 4.4f, 1.35f, float3(0.0f, 0.0f, -0.10f), 180.0f},
        {"CrossSlope_SideCamber_Roll_AB",stageMode,                            CharacterRootMotionMode::CircularShowcase, CharacterAnimStateId::Walk, 9.6f,  4.4f, 1.35f, float3(0.0f, 0.0f, 0.0f),   0.0f},
        {"GentleHill_MultiAxis_AB",      CharacterTerrainMode::GentleHillSlope,CharacterRootMotionMode::CircularShowcase, CharacterAnimStateId::Walk, 8.0f,  4.4f, 1.35f, float3(0.0f, 0.0f, 0.0f),   0.0f},
    }};

    constexpr float kDt = 1.0f / 60.0f;
    const float restLFY = matrixTranslation(bones_[bLFoot_].restWorld).y;
    const float restRFY = matrixTranslation(bones_[bRFoot_].restWorld).y;
    const float restLTY = (bLToe_ >= 0 && static_cast<size_t>(bLToe_) < bones_.size())
        ? matrixTranslation(bones_[bLToe_].restWorld).y : 0.005f;
    const float restRTY = (bRToe_ >= 0 && static_cast<size_t>(bRToe_) < bones_.size())
        ? matrixTranslation(bones_[bRToe_].restWorld).y : 0.005f;

    auto runPass = [&](const AuditCaseSpec& spec, bool terrainEnabled) {
        struct PassOut {
            std::vector<float> posX, posY, posZ, groundRootY, lGroundY, rGroundY;
            std::vector<float> maxFootErrMm, maxToePenMm, lPitchDeg, rPitchDeg, lRollDeg, rRollDeg;
            std::vector<float> pelvisDropMm, stanceSlipMm;
            float minRootY = 1e9f, maxRootY = -1e9f;
            float maxPitchDeg = 0.0f, maxRollDeg = 0.0f;
            float maxFootErr = 0.0f, sumFootErr = 0.0f;
            uint32_t stanceErrCount = 0u;
            float maxToePen = 0.0f, maxAnklePen = 0.0f, maxPelvisDrop = 0.0f;
            float totalSlipMm = 0.0f;
            double evalUsSum = 0.0;
        };
        const uint32_t frameCount = static_cast<uint32_t>(std::round(spec.durationSec / kDt));
        PassOut ps{};
        ps.posX.resize(frameCount, 0.0f);
        ps.posY.resize(frameCount, 0.0f);
        ps.posZ.resize(frameCount, 0.0f);
        ps.groundRootY.resize(frameCount, 0.0f);
        ps.lGroundY.resize(frameCount, 0.0f);
        ps.rGroundY.resize(frameCount, 0.0f);
        ps.maxFootErrMm.resize(frameCount, 0.0f);
        ps.maxToePenMm.resize(frameCount, 0.0f);
        ps.lPitchDeg.resize(frameCount, 0.0f);
        ps.rPitchDeg.resize(frameCount, 0.0f);
        ps.lRollDeg.resize(frameCount, 0.0f);
        ps.rRollDeg.resize(frameCount, 0.0f);
        ps.pelvisDropMm.resize(frameCount, 0.0f);
        ps.stanceSlipMm.resize(frameCount, 0.0f);

        controls_ = savedControls;
        controls_.enabled = true;
        controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
        controls_.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        controls_.clipPlaying = true;
        controls_.clipLoop = true;
        controls_.clipPlaybackSpeed = 1.0f;
        controls_.clipFloorContactIk = true;
        controls_.legIkEnabled = true;
        controls_.animApplyTurnRootYaw = true;
        controls_.ozzAnimationEnabled = true;
        controls_.ozzTwoBoneIkEnabled = true;
        controls_.ozzFootLockEnabled = true;
        controls_.ozzFootAnkleAlignEnabled = true;
        controls_.ozzFootLockWeight = 1.0f;
        controls_.ozzFootAnkleAlignStrength = 0.88f;
        controls_.rootMotionMode = spec.rootMode;
        controls_.rootMotionSpeedScale = 1.0f;
        controls_.rootMotionRunwayLengthM = spec.runwayLenM;
        controls_.rootMotionCircleRadiusM = spec.circleRadM;
        controls_.rootMotionCircleClockwise = false;
        controls_.rootMotionTurnHoldSec = 1.2f;
        controls_.terrainAdaptationEnabled = terrainEnabled;
        controls_.terrainMode = spec.terrainMode;
        controls_.terrainNormalAlignStrength = 0.92f;
        controls_.terrainMaxSlopeDeg = 32.0f;
        controls_.terrainMaxPelvisDropM = 0.16f;
        controls_.smpPhysicsEnabled = false;
        controls_.softBodyEnabled = false;
        controls_.fixedTimeSeconds = -1.0f;
        controls_.fixedStepDeltaSeconds = kDt;

        resetRootMotionPose();
        initDefaultStateMachineBindings();
        (void)requestAnimState(spec.startState, 0.0f, true);
        if (spec.rootMode == CharacterRootMotionMode::CircularShowcase) {
            setRootWorldPose(float3(spec.circleRadM, 0.0f, 0.0f), 0.0f, true);
        } else if (length(spec.startPos) > 1e-4f || std::abs(spec.startYawDeg) > 1e-4f) {
            setRootWorldPose(spec.startPos, spec.startYawDeg, true);
        }
        smCurrent_.clipTimeSec = 0.0f;
        smBlendActive_ = false;
        smHasOutgoing_ = false;

        bool prevFeetValid = false;
        std::array<float3, 2> prevFeet{};
        for (uint32_t f = 0u; f < frameCount; ++f) {
            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(kDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            ps.evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            const float procLift = lastProceduralLiftMeters_;
            const float3 pFL = matrixTranslation(currentWorldMats_[bLFoot_]);
            const float3 pFR = matrixTranslation(currentWorldMats_[bRFoot_]);
            const float3 pTL = (bLToe_ >= 0 && static_cast<size_t>(bLToe_) < currentWorldMats_.size())
                ? matrixTranslation(currentWorldMats_[bLToe_]) : pFL;
            const float3 pTR = (bRToe_ >= 0 && static_cast<size_t>(bRToe_) < currentWorldMats_.size())
                ? matrixTranslation(currentWorldMats_[bRToe_]) : pFR;

            // Always evaluate true terrain surface (even in OFF pass!) so error is measured against real stage/hill
            const TerrainGroundSample gRoot = sampleTerrainSurface(rootWorldPos_.x, rootWorldPos_.z, rootWorldPos_.y, true);
            const TerrainGroundSample gFL = sampleTerrainSurface(pFL.x, pFL.z, rootWorldPos_.y, true);
            const TerrainGroundSample gFR = sampleTerrainSurface(pFR.x, pFR.z, rootWorldPos_.y, true);
            const TerrainGroundSample gTL = sampleTerrainSurface(pTL.x, pTL.z, rootWorldPos_.y, true);
            const TerrainGroundSample gTR = sampleTerrainSurface(pTR.x, pTR.z, rootWorldPos_.y, true);

            const float expAnkleL = restLFY + procLift + gFL.heightY;
            const float expAnkleR = restRFY + procLift + gFR.heightY;
            const float expToeL   = restLTY + procLift + gTL.heightY;
            const float expToeR   = restRTY + procLift + gTR.heightY;

            const float aPenL = std::max(0.0f, (expAnkleL - pFL.y) * 1000.0f);
            const float aPenR = std::max(0.0f, (expAnkleR - pFR.y) * 1000.0f);
            const float tPenL = std::max(0.0f, (expToeL - pTL.y) * 1000.0f);
            const float tPenR = std::max(0.0f, (expToeR - pTR.y) * 1000.0f);
            const float frameAnklePen = std::max(aPenL, aPenR);
            const float frameToePen = std::max(tPenL, tPenR);

            // Stance sole vertical contact error: penetration + min(heel gap, toe gap) so natural push-off heel lift is not miscounted as error
            float frameFootErr = std::max(frameAnklePen, frameToePen);
            if (terrainEnabled) {
                if (footLock_[0].groundWeight > 0.55f && std::abs(gFL.heightY - gTL.heightY) < 0.025f) {
                    const float soleGapL = std::min(std::abs(pFL.y - expAnkleL), std::abs(pTL.y - expToeL)) * 1000.0f;
                    frameFootErr = std::max(frameFootErr, soleGapL);
                }
                if (footLock_[1].groundWeight > 0.55f && std::abs(gFR.heightY - gTR.heightY) < 0.025f) {
                    const float soleGapR = std::min(std::abs(pFR.y - expAnkleR), std::abs(pTR.y - expToeR)) * 1000.0f;
                    frameFootErr = std::max(frameFootErr, soleGapR);
                }
            } else {
                // In OFF baseline, grounded flat feet deviate from true terrain elevation directly
                frameFootErr = std::max({frameFootErr,
                    std::abs(pFL.y - expAnkleL) * 1000.0f,
                    std::abs(pFR.y - expAnkleR) * 1000.0f});
            }

            float frameSlip = 0.0f;
            if (prevFeetValid) {
                if (footLock_[0].lockWeight > 0.35f) {
                    frameSlip = std::max(frameSlip, std::hypot(pFL.x - prevFeet[0].x, pFL.z - prevFeet[0].z) * 1000.0f);
                }
                if (footLock_[1].lockWeight > 0.35f) {
                    frameSlip = std::max(frameSlip, std::hypot(pFR.x - prevFeet[1].x, pFR.z - prevFeet[1].z) * 1000.0f);
                }
            }
            prevFeet = {pFL, pFR};
            prevFeetValid = true;

            ps.posX[f] = rootWorldPos_.x;
            ps.posY[f] = rootWorldPos_.y;
            ps.posZ[f] = rootWorldPos_.z;
            ps.groundRootY[f] = gRoot.heightY;
            ps.lGroundY[f] = gFL.heightY;
            ps.rGroundY[f] = gFR.heightY;
            ps.maxFootErrMm[f] = frameFootErr;
            ps.maxToePenMm[f] = frameToePen;
            ps.lPitchDeg[f] = terrainLastSlopePitchDeg_[0];
            ps.rPitchDeg[f] = terrainLastSlopePitchDeg_[1];
            ps.lRollDeg[f] = terrainLastSlopeRollDeg_[0];
            ps.rRollDeg[f] = terrainLastSlopeRollDeg_[1];
            ps.pelvisDropMm[f] = smoothedPelvisDropM_ * 1000.0f;
            ps.stanceSlipMm[f] = frameSlip;

            ps.minRootY = std::min(ps.minRootY, rootWorldPos_.y);
            ps.maxRootY = std::max(ps.maxRootY, rootWorldPos_.y);
            ps.maxPitchDeg = std::max({ps.maxPitchDeg, std::abs(terrainLastSlopePitchDeg_[0]), std::abs(terrainLastSlopePitchDeg_[1])});
            ps.maxRollDeg  = std::max({ps.maxRollDeg,  std::abs(terrainLastSlopeRollDeg_[0]),  std::abs(terrainLastSlopeRollDeg_[1])});
            ps.maxFootErr = std::max(ps.maxFootErr, frameFootErr);
            ps.sumFootErr += frameFootErr;
            ++ps.stanceErrCount;
            ps.maxToePen = std::max(ps.maxToePen, frameToePen);
            ps.maxAnklePen = std::max(ps.maxAnklePen, frameAnklePen);
            ps.maxPelvisDrop = std::max(ps.maxPelvisDrop, smoothedPelvisDropM_ * 1000.0f);
            ps.totalSlipMm += frameSlip;
        }
        return ps;
    };

    results.reserve(kCases.size());
    for (const auto& spec : kCases) {
        const auto offPass = runPass(spec, false);
        const auto onPass  = runPass(spec, true);
        const uint32_t nF = static_cast<uint32_t>(onPass.posX.size());

        TerrainAdaptationAuditCaseMetrics m{};
        m.label = spec.label;
        m.terrainMode = spec.terrainMode;
        m.rootMotionMode = spec.rootMode;
        m.frameCount = nF;
        m.durationSec = static_cast<float>(nF) * kDt;
        m.walkableTriCount = static_cast<uint32_t>(terrainWalkableTris_.size());
        m.minRootY = onPass.minRootY;
        m.maxRootY = onPass.maxRootY;
        m.maxSlopePitchDeg = onPass.maxPitchDeg;
        m.maxSlopeRollDeg = onPass.maxRollDeg;
        m.offMaxFootErrMm = offPass.maxFootErr;
        m.onMaxFootErrMm = onPass.maxFootErr;
        m.offMeanFootErrMm = offPass.stanceErrCount > 0u ? (offPass.sumFootErr / static_cast<float>(offPass.stanceErrCount)) : 0.0f;
        m.onMeanFootErrMm = onPass.stanceErrCount > 0u ? (onPass.sumFootErr / static_cast<float>(onPass.stanceErrCount)) : 0.0f;
        m.offMaxToePenMm = offPass.maxToePen;
        m.onMaxToePenMm = onPass.maxToePen;
        m.onMaxAnklePenMm = onPass.maxAnklePen;
        m.onMaxPelvisDropMm = onPass.maxPelvisDrop;
        m.onTotalStanceSlipMm = onPass.totalSlipMm;
        m.onMeanEvalUs = nF > 0u ? static_cast<float>(onPass.evalUsSum / static_cast<double>(nF)) : 0.0f;
        m.frames.resize(nF);
        for (uint32_t f = 0u; f < nF; ++f) {
            auto& fs = m.frames[f];
            fs.timeSec = static_cast<float>(f) * kDt;
            fs.posX = onPass.posX[f];
            fs.posY = onPass.posY[f];
            fs.posZ = onPass.posZ[f];
            fs.groundRootY = onPass.groundRootY[f];
            fs.leftFootGroundY = onPass.lGroundY[f];
            fs.rightFootGroundY = onPass.rGroundY[f];
            fs.offMaxFootErrMm = offPass.maxFootErrMm[f];
            fs.onMaxFootErrMm = onPass.maxFootErrMm[f];
            fs.offMaxToePenMm = offPass.maxToePenMm[f];
            fs.onMaxToePenMm = onPass.maxToePenMm[f];
            fs.leftSlopePitchDeg = onPass.lPitchDeg[f];
            fs.rightSlopePitchDeg = onPass.rPitchDeg[f];
            fs.leftSlopeRollDeg = onPass.lRollDeg[f];
            fs.rightSlopeRollDeg = onPass.rRollDeg[f];
            fs.pelvisDropMm = onPass.pelvisDropMm[f];
            fs.onStanceSlipMm = onPass.stanceSlipMm[f];
        }
        results.push_back(std::move(m));
    }

    // Restore full live state cleanly
    controls_ = savedControls;
    animTimeSeconds_ = savedAnimTime;
    clipTimeSeconds_ = savedClipTime;
    smTimelineTimeSec_ = savedSmTimelineTime;
    smTimelineLoopCount_ = savedSmLoopCount;
    smHeadingYawDeg_ = savedSmHeading;
    smCurrent_ = savedSmCurrent;
    smOutgoing_ = savedSmOutgoing;
    smHasOutgoing_ = savedSmHasOutgoing;
    smBlendActive_ = savedSmBlendActive;
    smBlendElapsedSec_ = savedSmBlendElapsed;
    smBlendDurationSec_ = savedSmBlendDur;
    rootWorldPos_ = savedRootPos;
    rootWorldVel_ = savedRootVel;
    rootWorldYawDeg_ = savedRootYaw;
    rootSmoothedSpeedMps_ = savedRootSpeed;
    rootTotalDistanceMeters_ = savedRootDist;
    runwayPhase_ = savedRunwayPhase;
    runwayPhaseElapsedSec_ = savedRunwayElapsed;
    runwayLapCount_ = savedRunwayLaps;
    rootPathPhaseLabel_ = savedPathLabel;
    footLockResetPending_ = true;
    smpResetPending_ = true;
    softBodyResetPending_ = true;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
    bool dummyChanged = false;
    evaluatePose(0.0f, dummyChanged);
    return results;
}

std::vector<CharacterRigSubsystem::HandInteractionAuditCaseMetrics>
CharacterRigSubsystem::runM54CHandInteractionAudit()
{
    std::vector<HandInteractionAuditCaseMetrics> results;
    if (!rigLoaded_ || bLUArm_ < 0 || bLFArm_ < 0 || bLHand_ < 0 ||
        bRUArm_ < 0 || bRFArm_ < 0 || bRHand_ < 0 ||
        bLFoot_ < 0 || bRFoot_ < 0) {
        return results;
    }

    // Save full live controls & animation/root/M5.4C state so audit is 100% non-destructive
    const CharacterRigRuntimeControls savedControls = controls_;
    const float savedAnimTime = animTimeSeconds_;
    const float savedClipTime = clipTimeSeconds_;
    const float savedSmTimelineTime = smTimelineTimeSec_;
    const uint32_t savedSmLoopCount = smTimelineLoopCount_;
    const float savedSmHeading = smHeadingYawDeg_;
    const StateMachineSlot savedSmCurrent = smCurrent_;
    const StateMachineSlot savedSmOutgoing = smOutgoing_;
    const bool savedSmHasOutgoing = smHasOutgoing_;
    const bool savedSmBlendActive = smBlendActive_;
    const float savedSmBlendElapsed = smBlendElapsedSec_;
    const float savedSmBlendDur = smBlendDurationSec_;
    const float3 savedRootPos = rootWorldPos_;
    const float3 savedRootVel = rootWorldVel_;
    const float savedRootYaw = rootWorldYawDeg_;
    const float savedRootSpeed = rootSmoothedSpeedMps_;
    const float savedRootDist = rootTotalDistanceMeters_;
    const auto savedRunwayPhase = runwayPhase_;
    const float savedRunwayElapsed = runwayPhaseElapsedSec_;
    const uint32_t savedRunwayLaps = runwayLapCount_;
    const std::string savedPathLabel = rootPathPhaseLabel_;

    constexpr float kDt = 1.0f / 60.0f;

    struct CaseSpec {
        const char* label;
        uint32_t frames;
        CharacterRootMotionMode rootMode;
        CharacterTerrainMode terrainMode;
        CharacterAnimStateId startState;
        float3 startPos;
        float startYawDeg;
        float runwayLenM;
        bool handrailOn;
        CharacterHandheldPropPreset propPreset;
        bool worldReachOn;
    };

    const std::array<CaseSpec, 4> kCases = {{
        {
            "Handrail_RampAndStairs_AutoSwitch",
            450u,
            CharacterRootMotionMode::RunwayCatwalk,
            CharacterTerrainMode::AutoScene,
            CharacterAnimStateId::Walk,
            float3(0.0f, 0.0f, 0.65f),
            0.0f,
            3.8f,
            true,
            CharacterHandheldPropPreset::None,
            false,
        },
        {
            "Lantern_RightHand_Pendulum_RampStairs",
            240u,
            CharacterRootMotionMode::RunwayCatwalk,
            CharacterTerrainMode::AutoScene,
            CharacterAnimStateId::Walk,
            float3(0.0f, 0.0f, -0.30f),
            0.0f,
            4.2f,
            false,
            CharacterHandheldPropPreset::BrassLanternRight,
            false,
        },
        {
            "Staff_TwoHanded_SecondaryIK_Walk",
            240u,
            CharacterRootMotionMode::RunwayCatwalk,
            CharacterTerrainMode::AutoScene,
            CharacterAnimStateId::Walk,
            float3(0.0f, 0.0f, -0.40f),
            0.0f,
            4.2f,
            false,
            CharacterHandheldPropPreset::CeremonialStaffTwoHand,
            false,
        },
        {
            "WorldReach_3DTarget_ArmIK_Clavicle",
            180u,
            CharacterRootMotionMode::InPlace,
            CharacterTerrainMode::FlatFloor,
            CharacterAnimStateId::Idle,
            float3(0.0f, 0.0f, 0.0f),
            0.0f,
            4.0f,
            false,
            CharacterHandheldPropPreset::None,
            true,
        },
    }};

    results.reserve(kCases.size());
    for (const auto& sp : kCases) {
        controls_ = savedControls;
        controls_.enabled = true;
        controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
        controls_.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        controls_.clipPlaying = true;
        controls_.clipLoop = true;
        controls_.clipPlaybackSpeed = 1.0f;
        controls_.clipFloorContactIk = true;
        controls_.legIkEnabled = true;
        controls_.animApplyTurnRootYaw = true;
        controls_.ozzAnimationEnabled = true;
        controls_.ozzTwoBoneIkEnabled = true;
        controls_.ozzFootLockEnabled = true;
        controls_.ozzFootAnkleAlignEnabled = true;
        controls_.ozzFootLockWeight = 1.0f;
        controls_.ozzFootAnkleAlignStrength = 0.88f;
        controls_.rootMotionMode = sp.rootMode;
        controls_.rootMotionSpeedScale = 1.0f;
        controls_.rootMotionRunwayLengthM = sp.runwayLenM;
        controls_.rootMotionTurnHoldSec = 0.45f;
        controls_.terrainAdaptationEnabled = (sp.terrainMode != CharacterTerrainMode::FlatFloor);
        controls_.terrainMode = sp.terrainMode;
        controls_.terrainNormalAlignStrength = 0.92f;
        controls_.terrainMaxSlopeDeg = 32.0f;
        controls_.terrainMaxPelvisDropM = 0.16f;
        controls_.handIkEnabled = true;
        controls_.armIkSoften = 0.96f;
        controls_.armClavicleLeadWeight = 0.35f;
        controls_.forearmTwistDistribution = 1.0f;
        controls_.handrailContactEnabled = sp.handrailOn;
        controls_.handrailContactWeight = 1.0f;
        controls_.handheldPropPreset = sp.propPreset;
        controls_.propPendulumEnabled = true;
        controls_.propPendulumAmplitude = 1.0f;
        controls_.propTwoHandedIkEnabled = true;
        controls_.worldReachEnabled = sp.worldReachOn;
        controls_.worldReachRightHand = true;
        controls_.worldReachWeight = 1.0f;
        controls_.worldReachGazeGlance = sp.worldReachOn;
        controls_.smpPhysicsEnabled = false;
        controls_.softBodyEnabled = false;
        controls_.fixedTimeSeconds = -1.0f;
        controls_.fixedStepDeltaSeconds = kDt;

        resetRootMotionPose();
        armSmoothedWeight_ = {0.0f, 0.0f};
        armTargetValid_ = {false, false};
        handrailLockedSide_ = -1;
        propPendulumInitialized_ = false;
        propPendulumAnglesRad_ = float2(0.0f, 0.0f);
        propPendulumVelRad_ = float2(0.0f, 0.0f);
        initDefaultStateMachineBindings();
        (void)requestAnimState(sp.startState, 0.0f, true);
        if (length(sp.startPos) > 1e-4f || std::abs(sp.startYawDeg) > 1e-4f) {
            setRootWorldPose(sp.startPos, sp.startYawDeg, true);
        }
        smCurrent_.clipTimeSec = 0.0f;
        smBlendActive_ = false;
        smHasOutgoing_ = false;

        HandInteractionAuditCaseMetrics m{};
        m.label = sp.label;
        m.frameCount = sp.frames;
        m.durationSec = static_cast<float>(sp.frames) * kDt;
        m.frames.resize(sp.frames);

        double errSum = 0.0;
        uint32_t errCnt = 0u;
        uint32_t railActiveFrames = 0u;
        bool sawRailLeft = false;
        bool sawRailRight = false;
        double evalUsSum = 0.0;
        resetHistoryNextFrame_ = false;

        for (uint32_t f = 0u; f < sp.frames; ++f) {
            const float fTime = static_cast<float>(f) * kDt;
            if (sp.worldReachOn) {
                // Smooth figure-8 / elliptical 3D reach sweep comfortably inside Right shoulder envelope
                const float ang = fTime * (2.0f * kPi / 3.0f);
                controls_.worldReachTargetPos = float3(
                    -0.28f + 0.11f * std::sin(ang),
                    1.34f + 0.10f * std::cos(ang * 2.0f),
                    0.34f + 0.07f * std::cos(ang));
            }

            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(kDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            auto& fs = m.frames[f];
            fs.timeSec = fTime;
            fs.posX = rootWorldPos_.x;
            fs.posY = rootWorldPos_.y;
            fs.posZ = rootWorldPos_.z;
            fs.leftArmW = armSmoothedWeight_[0];
            fs.rightArmW = armSmoothedWeight_[1];
            fs.leftErrMm = (armSmoothedWeight_[0] > 0.95f) ? armLastErrMm_[0] : 0.0f;
            fs.rightErrMm = (armSmoothedWeight_[1] > 0.95f) ? armLastErrMm_[1] : 0.0f;
            fs.leftTwistDeg = armLastTwistDeg_[0];
            fs.rightTwistDeg = armLastTwistDeg_[1];
            fs.pendulumDeg = propLastPendulumSwingDeg_;
            fs.secondaryErrMm = (armSmoothedWeight_[0] > 0.95f) ? propLastSecondaryErrMm_ : 0.0f;
            fs.handrailSide = handrailLastActive_ ? handrailLastSide_ : -1;

            if (armSmoothedWeight_[0] > 0.95f) {
                m.maxLeftErrMm = std::max(m.maxLeftErrMm, armLastErrMm_[0]);
                m.maxSecondaryGripErrMm = std::max(m.maxSecondaryGripErrMm, propLastSecondaryErrMm_);
                errSum += armLastErrMm_[0];
                ++errCnt;
            }
            if (armSmoothedWeight_[1] > 0.95f) {
                m.maxRightErrMm = std::max(m.maxRightErrMm, armLastErrMm_[1]);
                errSum += armLastErrMm_[1];
                ++errCnt;
            }
            m.maxForearmTwistDeg = std::max({m.maxForearmTwistDeg, std::abs(armLastTwistDeg_[0]), std::abs(armLastTwistDeg_[1])});
            m.maxPendulumSwingDeg = std::max(m.maxPendulumSwingDeg, propLastPendulumSwingDeg_);
            if (handrailLastActive_) {
                ++railActiveFrames;
                if (handrailLastSide_ == 0) { sawRailLeft = true; }
                if (handrailLastSide_ == 1) { sawRailRight = true; }
            }
        }

        m.meanActiveErrMm = errCnt > 0u ? static_cast<float>(errSum / static_cast<double>(errCnt)) : 0.0f;
        m.handrailActiveDutyPct = sp.frames > 0u
            ? (100.0f * static_cast<float>(railActiveFrames) / static_cast<float>(sp.frames))
            : 0.0f;
        m.switchedHandrailSides = (sawRailLeft && sawRailRight);
        m.meanEvalUs = sp.frames > 0u ? static_cast<float>(evalUsSum / static_cast<double>(sp.frames)) : 0.0f;
        results.push_back(std::move(m));
    }

    // Restore full live state cleanly
    controls_ = savedControls;
    animTimeSeconds_ = savedAnimTime;
    clipTimeSeconds_ = savedClipTime;
    smTimelineTimeSec_ = savedSmTimelineTime;
    smTimelineLoopCount_ = savedSmLoopCount;
    smHeadingYawDeg_ = savedSmHeading;
    smCurrent_ = savedSmCurrent;
    smOutgoing_ = savedSmOutgoing;
    smHasOutgoing_ = savedSmHasOutgoing;
    smBlendActive_ = savedSmBlendActive;
    smBlendElapsedSec_ = savedSmBlendElapsed;
    smBlendDurationSec_ = savedSmBlendDur;
    rootWorldPos_ = savedRootPos;
    rootWorldVel_ = savedRootVel;
    rootWorldYawDeg_ = savedRootYaw;
    rootSmoothedSpeedMps_ = savedRootSpeed;
    rootTotalDistanceMeters_ = savedRootDist;
    runwayPhase_ = savedRunwayPhase;
    runwayPhaseElapsedSec_ = savedRunwayElapsed;
    runwayLapCount_ = savedRunwayLaps;
    rootPathPhaseLabel_ = savedPathLabel;
    armSmoothedWeight_ = {0.0f, 0.0f};
    armTargetValid_ = {false, false};
    handrailLockedSide_ = -1;
    propPendulumInitialized_ = false;
    propPendulumAnglesRad_ = float2(0.0f, 0.0f);
    propPendulumVelRad_ = float2(0.0f, 0.0f);
    footLockResetPending_ = true;
    smpResetPending_ = true;
    softBodyResetPending_ = true;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
    bool dummyChanged = false;
    evaluatePose(0.0f, dummyChanged);
    return results;
}

std::vector<CharacterRigSubsystem::InertialWarpingAuditCaseMetrics>
CharacterRigSubsystem::runM55AInertialAndWarpingAudit()
{
    std::vector<InertialWarpingAuditCaseMetrics> results;
    if (!rigLoaded_ || bPelvis_ < 0 || bSpine_ < 0 || bLFoot_ < 0 || bRFoot_ < 0) {
        return results;
    }

    // Save full live controls & animation/root/gaze/M5.5A state so audit is 100% non-destructive
    const CharacterRigRuntimeControls savedControls = controls_;
    const float savedAnimTime = animTimeSeconds_;
    const float savedClipTime = clipTimeSeconds_;
    const float savedSmTimelineTime = smTimelineTimeSec_;
    const uint32_t savedSmLoopCount = smTimelineLoopCount_;
    const float savedSmHeading = smHeadingYawDeg_;
    const StateMachineSlot savedSmCurrent = smCurrent_;
    const StateMachineSlot savedSmOutgoing = smOutgoing_;
    const bool savedSmHasOutgoing = smHasOutgoing_;
    const bool savedSmBlendActive = smBlendActive_;
    const float savedSmBlendElapsed = smBlendElapsedSec_;
    const float savedSmBlendDur = smBlendDurationSec_;
    const float3 savedRootPos = rootWorldPos_;
    const float3 savedRootVel = rootWorldVel_;
    const float savedRootYaw = rootWorldYawDeg_;
    const float savedRootSpeed = rootSmoothedSpeedMps_;
    const float savedRootDist = rootTotalDistanceMeters_;
    const auto savedRunwayPhase = runwayPhase_;
    const float savedRunwayElapsed = runwayPhaseElapsedSec_;
    const uint32_t savedRunwayLaps = runwayLapCount_;
    const std::string savedPathLabel = rootPathPhaseLabel_;
    const bool savedHasGazeCam = hasGazeCameraWorldPos_;
    const float3 savedGazeCam = gazeCameraWorldPos_;
    const uint32_t savedTipCount = turnInPlaceTriggerCount_;

    constexpr float kDt = 1.0f / 60.0f;
    auto wrapDegAudit = [](float deg) -> float {
        float w = std::fmod(deg + 180.0f, 360.0f);
        if (w < 0.0f) { w += 360.0f; }
        return w - 180.0f;
    };

    auto configureBaseAuditControls = [&]() {
        controls_ = savedControls;
        controls_.enabled = true;
        controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
        controls_.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        controls_.clipPlaying = true;
        controls_.clipLoop = true;
        controls_.clipPlaybackSpeed = 1.0f;
        controls_.clipFloorContactIk = true;
        controls_.legIkEnabled = true;
        controls_.animApplyTurnRootYaw = true;
        controls_.ozzAnimationEnabled = true;
        controls_.ozzTwoBoneIkEnabled = true;
        controls_.ozzAimIkEnabled = true;
        controls_.ozzFootLockEnabled = true;
        controls_.ozzFootAnkleAlignEnabled = true;
        controls_.ozzFootLockWeight = 1.0f;
        controls_.ozzFootAnkleAlignStrength = 0.88f;
        controls_.handIkEnabled = true;
        controls_.handrailContactEnabled = true;
        controls_.handheldPropPreset = CharacterHandheldPropPreset::None;
        controls_.worldReachEnabled = false;
        controls_.inertialPostureEnabled = true;
        controls_.inertialPostureStrength = 1.0f;
        controls_.inertialMaxPitchDeg = 16.0f;
        controls_.inertialMaxBankDeg = 18.0f;
        controls_.inertialSlopeLeanGain = 0.52f;
        controls_.inertialPropCounterGain = 1.0f;
        controls_.strideWarpingEnabled = true;
        controls_.strideWarpStrength = 1.0f;
        controls_.orientationWarpingEnabled = true;
        controls_.orientationWarpMaxDeg = 22.0f;
        controls_.turnInPlaceEnabled = false;
        controls_.turnInPlaceTriggerDeg = 62.0f;
        controls_.turnInPlaceDwellSec = 0.28f;
        controls_.smpPhysicsEnabled = false;
        controls_.softBodyEnabled = false;
        controls_.fixedTimeSeconds = -1.0f;
        controls_.fixedStepDeltaSeconds = kDt;
        initDefaultStateMachineBindings();
    };

    auto recordFrameSample = [&](
        InertialWarpingFrameSample& fs,
        float fTime,
        float expectedBankDeg)
    {
        fs.timeSec = fTime;
        fs.posX = rootWorldPos_.x;
        fs.posY = rootWorldPos_.y;
        fs.posZ = rootWorldPos_.z;
        fs.rootYawDeg = rootWorldYawDeg_;
        fs.speedMps = std::hypot(rootWorldVel_.x, rootWorldVel_.z);
        fs.accelFwdMps2 = inertialLastAccelFwdMps2_;
        fs.centripetalLatMps2 = inertialLastCentripetalLatMps2_;
        fs.leanPitchDeg = inertialPitchRad_ * kRadToDeg;
        fs.bankRollDeg = inertialBankRad_ * kRadToDeg;
        fs.expectedBankDeg = expectedBankDeg;
        fs.slopePitchDeg = inertialLastSlopePitchDeg_;
        fs.strideScale = strideWarpLastScale_;
        fs.orientWarpYawDeg = orientWarpLastYawDeg_;
        // Report genuine planted-stance slip (only while foot is actively locked, excluding mid-air swing release)
        float lockedSlip = 0.0f;
        for (size_t s = 0u; s < 2u; ++s) {
            if (footLock_[s].locked && footLock_[s].lockWeight > 0.75f) {
                lockedSlip = std::max(lockedSlip, footLock_[s].lastSlideMm);
            }
        }
        fs.footSlideMm = lockedSlip;
        fs.footErrMm = terrainLastMaxFootErrMm_;
        fs.camYawErrDeg = turnInPlaceLastYawErrDeg_;
        fs.turnInPlaceActive = turnInPlaceActive_;
    };

    results.reserve(4u);

    // ------------------------------------------------------------------------
    // Case 1: CircleRun_CentripetalBank_OrientWarp (Circular R=1.35m CCW Run)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kFrames = 240u;
        configureBaseAuditControls();
        controls_.rootMotionMode = CharacterRootMotionMode::CircularShowcase;
        controls_.rootMotionCircleRadiusM = 1.35f;
        controls_.rootMotionCircleClockwise = false;
        controls_.rootMotionSpeedScale = 1.0f;
        controls_.terrainAdaptationEnabled = false;
        controls_.terrainMode = CharacterTerrainMode::FlatFloor;
        controls_.handrailContactEnabled = false;
        resetRootMotionPose();
        (void)requestAnimState(CharacterAnimStateId::Run, 0.0f, true);
        setRootWorldPose(float3(1.35f, 0.0f, 0.0f), 0.0f, true);
        smCurrent_.clipTimeSec = 0.0f;
        smBlendActive_ = false;
        smHasOutgoing_ = false;
        resetHistoryNextFrame_ = false;

        InertialWarpingAuditCaseMetrics m{};
        m.label = "CircleRun_CentripetalBank_OrientWarp";
        m.frameCount = kFrames;
        m.durationSec = static_cast<float>(kFrames) * kDt;
        m.frames.resize(kFrames);

        double bankErrSum = 0.0;
        uint32_t bankErrCnt = 0u;
        double evalUsSum = 0.0;
        for (uint32_t f = 0u; f < kFrames; ++f) {
            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(kDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            const float maxB = controls_.inertialMaxBankDeg;
            const float expBankDeg = std::clamp(
                -std::atan2(inertialLastCentripetalLatMps2_, 9.81f) * kRadToDeg,
                -maxB, maxB);
            auto& fs = m.frames[f];
            recordFrameSample(fs, static_cast<float>(f) * kDt, expBankDeg);
            m.minLeanPitchDeg = std::min(m.minLeanPitchDeg, fs.leanPitchDeg);
            m.maxLeanPitchDeg = std::max(m.maxLeanPitchDeg, fs.leanPitchDeg);
            m.maxAbsBankRollDeg = std::max(m.maxAbsBankRollDeg, std::abs(fs.bankRollDeg));
            m.maxOrientWarpYawDeg = std::max(m.maxOrientWarpYawDeg, std::abs(fs.orientWarpYawDeg));
            m.totalStanceSlideMm += fs.footSlideMm;
            m.maxFootErrMm = std::max(m.maxFootErrMm, fs.footErrMm);
            if (f >= 45u) {
                bankErrSum += std::abs(fs.bankRollDeg - expBankDeg);
                ++bankErrCnt;
            }
        }
        m.meanBankPhysicsErrDeg = bankErrCnt > 0u ? static_cast<float>(bankErrSum / static_cast<double>(bankErrCnt)) : 0.0f;
        m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(kFrames));
        results.push_back(std::move(m));
    }

    // ------------------------------------------------------------------------
    // Case 2: Ramp14_StartStop_SlopeAndAccelLean (Accel + 14 deg Uphill + Brake + Downhill)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kFrames = 420u;
        configureBaseAuditControls();
        controls_.rootMotionMode = CharacterRootMotionMode::RunwayCatwalk;
        controls_.rootMotionRunwayLengthM = 4.2f;
        controls_.rootMotionTurnHoldSec = 0.70f;
        controls_.rootMotionSpeedScale = 1.0f;
        controls_.terrainAdaptationEnabled = true;
        controls_.terrainMode = terrainWalkableTris_.empty()
            ? CharacterTerrainMode::RunwayRampAndStairs
            : CharacterTerrainMode::AutoScene;
        resetRootMotionPose();
        (void)requestAnimState(CharacterAnimStateId::Idle, 0.0f, true);
        setRootWorldPose(float3(0.0f, 0.0f, 0.15f), 0.0f, true);
        runwayPhase_ = RunwayPathPhase::OutboundWalk;
        runwayPhaseElapsedSec_ = 0.0f;
        smCurrent_.clipTimeSec = 0.0f;
        smBlendActive_ = false;
        smHasOutgoing_ = false;
        resetHistoryNextFrame_ = false;

        InertialWarpingAuditCaseMetrics m{};
        m.label = "Ramp14_StartStop_SlopeAndAccelLean";
        m.frameCount = kFrames;
        m.durationSec = static_cast<float>(kFrames) * kDt;
        m.frames.resize(kFrames);

        double evalUsSum = 0.0;
        for (uint32_t f = 0u; f < kFrames; ++f) {
            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(kDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            auto& fs = m.frames[f];
            recordFrameSample(fs, static_cast<float>(f) * kDt, 0.0f);
            m.minLeanPitchDeg = std::min(m.minLeanPitchDeg, fs.leanPitchDeg);
            m.maxLeanPitchDeg = std::max(m.maxLeanPitchDeg, fs.leanPitchDeg);
            m.maxAbsBankRollDeg = std::max(m.maxAbsBankRollDeg, std::abs(fs.bankRollDeg));
            m.maxOrientWarpYawDeg = std::max(m.maxOrientWarpYawDeg, std::abs(fs.orientWarpYawDeg));
            m.totalStanceSlideMm += fs.footSlideMm;
            m.maxFootErrMm = std::max(m.maxFootErrMm, fs.footErrMm);
        }
        m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(kFrames));
        results.push_back(std::move(m));
    }

    // ------------------------------------------------------------------------
    // Case 3: StrideWarp_Slow055x_vs_Fast145x (Measured Stride Span Ratio & Anti-Slide)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kHalf = 120u;
        constexpr uint32_t kFrames = kHalf * 2u;
        configureBaseAuditControls();
        controls_.rootMotionMode = CharacterRootMotionMode::FreeLocomotion;
        controls_.terrainAdaptationEnabled = false;
        controls_.terrainMode = CharacterTerrainMode::FlatFloor;
        controls_.handrailContactEnabled = false;
        controls_.strideWarpingEnabled = true;
        controls_.strideWarpStrength = 1.0f;

        InertialWarpingAuditCaseMetrics m{};
        m.label = "StrideWarp_Slow055x_vs_Fast145x";
        m.frameCount = kFrames;
        m.durationSec = static_cast<float>(kFrames) * kDt;
        m.minStrideScale = 10.0f;
        m.maxStrideScale = 0.0f;
        m.frames.resize(kFrames);

        float slowMaxSpanM = 0.0f;
        float fastMaxSpanM = 0.0f;
        double evalUsSum = 0.0;

        for (uint32_t phase = 0u; phase < 2u; ++phase) {
            controls_.rootMotionSpeedScale = (phase == 0u) ? 0.55f : 1.45f;
            resetRootMotionPose();
            (void)requestAnimState(CharacterAnimStateId::Walk, 0.0f, true);
            setRootWorldPose(float3(0.0f, 0.0f, -1.2f), 0.0f, true);
            smCurrent_.clipTimeSec = 0.0f;
            smBlendActive_ = false;
            smHasOutgoing_ = false;
            resetHistoryNextFrame_ = false;

            for (uint32_t lf = 0u; lf < kHalf; ++lf) {
                const uint32_t f = phase * kHalf + lf;
                bool changed = false;
                const auto t0 = std::chrono::steady_clock::now();
                evaluatePose(kDt, changed);
                const auto t1 = std::chrono::steady_clock::now();
                evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

                const float3 fL = matrixTranslation(currentWorldMats_[bLFoot_]);
                const float3 fR = matrixTranslation(currentWorldMats_[bRFoot_]);
                const float strideSpanM = std::abs(fL.z - fR.z);
                if (lf >= 15u) {
                    if (phase == 0u) { slowMaxSpanM = std::max(slowMaxSpanM, strideSpanM); }
                    else             { fastMaxSpanM = std::max(fastMaxSpanM, strideSpanM); }
                }

                auto& fs = m.frames[f];
                recordFrameSample(fs, static_cast<float>(f) * kDt, 0.0f);
                m.minStrideScale = std::min(m.minStrideScale, fs.strideScale);
                m.maxStrideScale = std::max(m.maxStrideScale, fs.strideScale);
                m.minLeanPitchDeg = std::min(m.minLeanPitchDeg, fs.leanPitchDeg);
                m.maxLeanPitchDeg = std::max(m.maxLeanPitchDeg, fs.leanPitchDeg);
                if (lf >= 12u) {
                    m.totalStanceSlideMm += fs.footSlideMm;
                }
                m.maxFootErrMm = std::max(m.maxFootErrMm, fs.footErrMm);
            }
        }
        m.measuredStrideRatio = (slowMaxSpanM > 1e-4f) ? (fastMaxSpanM / slowMaxSpanM) : 1.0f;
        m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(kFrames));
        results.push_back(std::move(m));
    }

    // ------------------------------------------------------------------------
    // Case 4: Idle_CameraOrbit_AutoTurnInPlace (Orbit +105 deg Left -> -52 deg 180 Pivot)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kFrames = 270u;
        configureBaseAuditControls();
        controls_.rootMotionMode = CharacterRootMotionMode::InPlace;
        controls_.terrainAdaptationEnabled = false;
        controls_.terrainMode = CharacterTerrainMode::FlatFloor;
        controls_.handrailContactEnabled = false;
        controls_.turnInPlaceEnabled = true;
        controls_.turnInPlaceTriggerDeg = 62.0f;
        controls_.turnInPlaceDwellSec = 0.25f;
        resetRootMotionPose();
        turnInPlaceTriggerCount_ = 0u;
        (void)requestAnimState(CharacterAnimStateId::Idle, 0.0f, true);
        setRootWorldPose(float3(0.0f, 0.0f, 0.0f), 0.0f, true);
        smCurrent_.clipTimeSec = 0.0f;
        smBlendActive_ = false;
        smHasOutgoing_ = false;
        hasGazeCameraWorldPos_ = true;
        gazeCameraWorldPos_ = float3(0.0f, 1.45f, 2.40f);
        resetHistoryNextFrame_ = false;

        InertialWarpingAuditCaseMetrics m{};
        m.label = "Idle_CameraOrbit_AutoTurnInPlace";
        m.frameCount = kFrames;
        m.durationSec = static_cast<float>(kFrames) * kDt;
        m.frames.resize(kFrames);

        double evalUsSum = 0.0;
        for (uint32_t f = 0u; f < kFrames; ++f) {
            if (f == 12u) {
                // Orbit camera to +105 deg (Left-Rear) -> triggers TurnLeft (+105 deg)
                const float r = 2.40f;
                const float ang = 105.0f * kDegToRad;
                gazeCameraWorldPos_ = float3(std::sin(ang) * r, 1.45f, std::cos(ang) * r);
            } else if (f == 138u) {
                // Orbit camera to -52 deg (err = -157 deg from +105 deg) -> triggers Turn180 (-157 deg)
                const float r = 2.40f;
                const float ang = -52.0f * kDegToRad;
                gazeCameraWorldPos_ = float3(std::sin(ang) * r, 1.45f, std::cos(ang) * r);
            }
            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(kDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            auto& fs = m.frames[f];
            recordFrameSample(fs, static_cast<float>(f) * kDt, 0.0f);
            m.totalStanceSlideMm += fs.footSlideMm;
            m.maxFootErrMm = std::max(m.maxFootErrMm, fs.footErrMm);
        }
        m.turnInPlaceTriggers = turnInPlaceTriggerCount_;
        const float finalCamYawDeg = std::atan2(gazeCameraWorldPos_.x, gazeCameraWorldPos_.z) * kRadToDeg;
        m.finalCamYawErrDeg = std::abs(wrapDegAudit(finalCamYawDeg - smHeadingYawDeg_));
        m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(kFrames));
        results.push_back(std::move(m));
    }

    // Restore full live state cleanly
    controls_ = savedControls;
    animTimeSeconds_ = savedAnimTime;
    clipTimeSeconds_ = savedClipTime;
    smTimelineTimeSec_ = savedSmTimelineTime;
    smTimelineLoopCount_ = savedSmLoopCount;
    smHeadingYawDeg_ = savedSmHeading;
    smCurrent_ = savedSmCurrent;
    smOutgoing_ = savedSmOutgoing;
    smHasOutgoing_ = savedSmHasOutgoing;
    smBlendActive_ = savedSmBlendActive;
    smBlendElapsedSec_ = savedSmBlendElapsed;
    smBlendDurationSec_ = savedSmBlendDur;
    rootWorldPos_ = savedRootPos;
    rootWorldVel_ = savedRootVel;
    rootWorldYawDeg_ = savedRootYaw;
    rootSmoothedSpeedMps_ = savedRootSpeed;
    rootTotalDistanceMeters_ = savedRootDist;
    runwayPhase_ = savedRunwayPhase;
    runwayPhaseElapsedSec_ = savedRunwayElapsed;
    runwayLapCount_ = savedRunwayLaps;
    rootPathPhaseLabel_ = savedPathLabel;
    hasGazeCameraWorldPos_ = savedHasGazeCam;
    gazeCameraWorldPos_ = savedGazeCam;
    turnInPlaceTriggerCount_ = savedTipCount;
    inertialInitialized_ = false;
    inertialPitchRad_ = 0.0f;
    inertialPitchVelRad_ = 0.0f;
    inertialBankRad_ = 0.0f;
    inertialBankVelRad_ = 0.0f;
    inertialOrientYawRad_ = 0.0f;
    turnInPlaceActive_ = false;
    turnInPlaceDwellSec_ = 0.0f;
    turnInPlaceCooldownSec_ = 0.0f;
    footLockResetPending_ = true;
    smpResetPending_ = true;
    softBodyResetPending_ = true;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
    bool dummyChanged = false;
    evaluatePose(0.0f, dummyChanged);
    return results;
}

std::vector<CharacterRigSubsystem::PropInteractAuditCaseMetrics>
CharacterRigSubsystem::runM55BPropInteractionAudit()
{
    std::vector<PropInteractAuditCaseMetrics> results;
    if (!rigLoaded_ || bLUArm_ < 0 || bLFArm_ < 0 || bLHand_ < 0 ||
        bRUArm_ < 0 || bRFArm_ < 0 || bRHand_ < 0 ||
        bLFoot_ < 0 || bRFoot_ < 0 || propPedestals_.size() < 3u) {
        return results;
    }

    // Save full live controls & state so audit is 100% non-destructive
    const CharacterRigRuntimeControls savedControls = controls_;
    const float savedAnimTime = animTimeSeconds_;
    const float savedClipTime = clipTimeSeconds_;
    const float savedSmTimelineTime = smTimelineTimeSec_;
    const uint32_t savedSmLoopCount = smTimelineLoopCount_;
    const float savedSmHeading = smHeadingYawDeg_;
    const StateMachineSlot savedSmCurrent = smCurrent_;
    const StateMachineSlot savedSmOutgoing = smOutgoing_;
    const bool savedSmHasOutgoing = smHasOutgoing_;
    const bool savedSmBlendActive = smBlendActive_;
    const float savedSmBlendElapsed = smBlendElapsedSec_;
    const float savedSmBlendDur = smBlendDurationSec_;
    const float3 savedRootPos = rootWorldPos_;
    const float3 savedRootVel = rootWorldVel_;
    const float savedRootYaw = rootWorldYawDeg_;
    const float savedRootSpeed = rootSmoothedSpeedMps_;
    const float savedRootDist = rootTotalDistanceMeters_;
    const auto savedRunwayPhase = runwayPhase_;
    const float savedRunwayElapsed = runwayPhaseElapsedSec_;
    const uint32_t savedRunwayLaps = runwayLapCount_;
    const std::string savedPathLabel = rootPathPhaseLabel_;
    const auto savedInteractMode = propInteractLastMode_;
    const auto savedInteractPhase = propInteractPhase_;
    const int32_t savedRestPed = propRestingPedestal_;
    const int32_t savedCarrySide = propCarrySide_;

    constexpr float kDt = 1.0f / 60.0f;

    struct CaseSpec {
        const char* label;
        uint32_t frames;
        CharacterPropInteractMode mode;
        bool preferredRight;
        bool autoTransfer;
        float3 startPos;
        float startYawDeg;
    };

    const std::array<CaseSpec, 4> kCases = {{
        {
            "DeliverAtoB_Ramp14_AutoTransfer_Handrail",
            480u,
            CharacterPropInteractMode::DeliverAtoB,
            true,
            true,
            float3(0.0f, 0.0f, -0.32f),
            0.0f,
        },
        {
            "DeliverBtoC_RampDown_Stairs5_Handrail",
            660u,
            CharacterPropInteractMode::DeliverBtoC,
            false,
            true,
            float3(0.02f, 0.40f, 1.78f),
            0.0f,
        },
        {
            "HandTransfer_RightLeft_ZeroSnap_Loop",
            240u,
            CharacterPropInteractMode::TransferDemo,
            true,
            true,
            float3(0.24f, 0.0f, 0.0f),
            0.0f,
        },
        {
            "RoundTrip_AtoB_toC_Autonomous_Patrol",
            960u,
            CharacterPropInteractMode::RoundTripPatrol,
            true,
            true,
            float3(0.0f, 0.0f, -0.32f),
            0.0f,
        },
    }};

    results.reserve(kCases.size());
    for (const auto& sp : kCases) {
        controls_ = savedControls;
        controls_.enabled = true;
        controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
        controls_.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        controls_.clipPlaying = true;
        controls_.clipLoop = true;
        controls_.clipPlaybackSpeed = 1.0f;
        controls_.clipFloorContactIk = true;
        controls_.legIkEnabled = true;
        controls_.animApplyTurnRootYaw = true;
        controls_.ozzAnimationEnabled = true;
        controls_.ozzTwoBoneIkEnabled = true;
        controls_.ozzAimIkEnabled = true;
        controls_.ozzFootLockEnabled = true;
        controls_.ozzFootAnkleAlignEnabled = true;
        controls_.ozzFootLockWeight = 1.0f;
        controls_.ozzFootAnkleAlignStrength = 0.88f;
        controls_.rootMotionMode = CharacterRootMotionMode::InPlace;
        controls_.rootMotionSpeedScale = 1.0f;
        controls_.terrainAdaptationEnabled = true;
        controls_.terrainMode = terrainWalkableTris_.empty()
            ? CharacterTerrainMode::RunwayRampAndStairs
            : CharacterTerrainMode::AutoScene;
        controls_.terrainNormalAlignStrength = 0.92f;
        controls_.terrainMaxSlopeDeg = 32.0f;
        controls_.terrainMaxPelvisDropM = 0.16f;
        controls_.handIkEnabled = true;
        controls_.armIkSoften = 0.96f;
        controls_.armClavicleLeadWeight = 0.28f;
        controls_.forearmTwistDistribution = 1.0f;
        controls_.handrailContactEnabled = true;
        controls_.handrailContactWeight = 1.0f;
        controls_.handheldPropPreset = CharacterHandheldPropPreset::None;
        controls_.propPendulumEnabled = true;
        controls_.propPendulumAmplitude = 1.0f;
        controls_.worldReachEnabled = false;
        controls_.inertialPostureEnabled = true;
        controls_.inertialPostureStrength = 1.0f;
        controls_.strideWarpingEnabled = true;
        controls_.orientationWarpingEnabled = true;
        controls_.turnInPlaceEnabled = false;
        controls_.propInteractAutoHandTransfer = sp.autoTransfer;
        controls_.propInteractPreferredHandRight = sp.preferredRight;
        controls_.propInteractSpeedScale = 1.0f;
        controls_.propInteractSpineBendDeg = 11.0f;
        controls_.propInteractGazeLock = true;
        controls_.smpPhysicsEnabled = false;
        controls_.softBodyEnabled = false;
        controls_.fixedTimeSeconds = -1.0f;
        controls_.fixedStepDeltaSeconds = kDt;

        resetRootMotionPose();
        armSmoothedWeight_ = {0.0f, 0.0f};
        armTargetValid_ = {false, false};
        handrailLockedSide_ = -1;
        propPendulumInitialized_ = false;
        setPropInteractMode(sp.mode, true);
        setRootWorldPose(sp.startPos, sp.startYawDeg, true);
        smCurrent_.clipTimeSec = 0.0f;
        smBlendActive_ = false;
        smHasOutgoing_ = false;
        resetHistoryNextFrame_ = false;

        PropInteractAuditCaseMetrics m{};
        m.label = sp.label;
        m.frameCount = sp.frames;
        m.durationSec = static_cast<float>(sp.frames) * kDt;
        m.frames.resize(sp.frames);

        uint32_t carryFrames = 0u;
        uint32_t railDuringCarryFrames = 0u;
        double evalUsSum = 0.0;

        for (uint32_t f = 0u; f < sp.frames; ++f) {
            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(kDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            auto& fs = m.frames[f];
            fs.timeSec = static_cast<float>(f) * kDt;
            fs.phase = static_cast<uint8_t>(propInteractPhase_);
            fs.posX = rootWorldPos_.x;
            fs.posY = rootWorldPos_.y;
            fs.posZ = rootWorldPos_.z;
            fs.propX = propLastWorldPos_.x;
            fs.propY = propLastWorldPos_.y;
            fs.propZ = propLastWorldPos_.z;
            fs.leftArmW = armSmoothedWeight_[0];
            fs.rightArmW = armSmoothedWeight_[1];
            const float activeErr = (propCarrySide_ == 0) ? armLastErrMm_[0]
                : ((propCarrySide_ == 1) ? armLastErrMm_[1] : std::max(armLastErrMm_[0], armLastErrMm_[1]));
            fs.handErrMm = activeErr;
            fs.handoffJumpMm = propLastHandoffJumpMm_;
            fs.pendulumDeg = propLastPendulumSwingDeg_;
            fs.spineLeanDeg = inertialPitchRad_ * kRadToDeg;
            fs.carrySide = propCarrySide_;
            fs.handrailSide = handrailLastActive_ ? handrailLastSide_ : -1;

            if (propInteractPhase_ == CharacterPropInteractPhase::LiftFromSource ||
                propInteractPhase_ == CharacterPropInteractPhase::CarryTransport) {
                m.reachedPickup = true;
            }
            if (propInteractPhase_ == CharacterPropInteractPhase::HandTransfer) {
                m.reachedTransfer = true;
            }
            if (propInteractPhase_ == CharacterPropInteractPhase::ReleaseAtDest ||
                propInteractPhase_ == CharacterPropInteractPhase::RetractComplete) {
                m.reachedPlacement = true;
            }
            if (propInteractPhase_ == CharacterPropInteractPhase::GraspClose ||
                propInteractPhase_ == CharacterPropInteractPhase::HandTransfer) {
                if (armSmoothedWeight_[0] > 0.95f) {
                    m.maxGraspReachErrMm = std::max(m.maxGraspReachErrMm, armLastErrMm_[0]);
                }
                if (armSmoothedWeight_[1] > 0.95f) {
                    m.maxGraspReachErrMm = std::max(m.maxGraspReachErrMm, armLastErrMm_[1]);
                }
            }
            if (propInteractPhase_ == CharacterPropInteractPhase::CarryTransport) {
                ++carryFrames;
                if (handrailLastActive_) {
                    ++railDuringCarryFrames;
                }
            }
            m.maxHandoffJumpMm = std::max(m.maxHandoffJumpMm, propLastHandoffJumpMm_);
            m.maxPendulumDeg = std::max(m.maxPendulumDeg, propLastPendulumSwingDeg_);
        }

        m.deliveriesCompleted = propInteractDeliveryCount_;
        m.transfersCompleted = propInteractTransferCount_;
        m.finalPlaceErrMm = propLastPlaceErrMm_;
        m.handrailCarryDutyPct = carryFrames > 0u
            ? (100.0f * static_cast<float>(railDuringCarryFrames) / static_cast<float>(carryFrames))
            : 0.0f;
        m.meanEvalUs = sp.frames > 0u ? static_cast<float>(evalUsSum / static_cast<double>(sp.frames)) : 0.0f;
        results.push_back(std::move(m));
    }

    // Restore full live state cleanly
    controls_ = savedControls;
    animTimeSeconds_ = savedAnimTime;
    clipTimeSeconds_ = savedClipTime;
    smTimelineTimeSec_ = savedSmTimelineTime;
    smTimelineLoopCount_ = savedSmLoopCount;
    smHeadingYawDeg_ = savedSmHeading;
    smCurrent_ = savedSmCurrent;
    smOutgoing_ = savedSmOutgoing;
    smHasOutgoing_ = savedSmHasOutgoing;
    smBlendActive_ = savedSmBlendActive;
    smBlendElapsedSec_ = savedSmBlendElapsed;
    smBlendDurationSec_ = savedSmBlendDur;
    rootWorldPos_ = savedRootPos;
    rootWorldVel_ = savedRootVel;
    rootWorldYawDeg_ = savedRootYaw;
    rootSmoothedSpeedMps_ = savedRootSpeed;
    rootTotalDistanceMeters_ = savedRootDist;
    runwayPhase_ = savedRunwayPhase;
    runwayPhaseElapsedSec_ = savedRunwayElapsed;
    runwayLapCount_ = savedRunwayLaps;
    rootPathPhaseLabel_ = savedPathLabel;
    propInteractLastMode_ = savedInteractMode;
    propInteractPhase_ = savedInteractPhase;
    propRestingPedestal_ = savedRestPed;
    propCarrySide_ = savedCarrySide;
    armSmoothedWeight_ = {0.0f, 0.0f};
    armTargetValid_ = {false, false};
    handrailLockedSide_ = -1;
    propPendulumInitialized_ = false;
    footLockResetPending_ = true;
    smpResetPending_ = true;
    softBodyResetPending_ = true;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
    bool dummyChanged = false;
    evaluatePose(0.0f, dummyChanged);
    return results;
}

std::vector<CharacterRigSubsystem::MotionControlAuditCaseMetrics>
CharacterRigSubsystem::runM61ControlAndDeadBlendAudit()
{
    std::vector<MotionControlAuditCaseMetrics> results;
    if (!rigLoaded_ || !ozzRuntime_.isReady() || bLFoot_ < 0 || bRFoot_ < 0 || bRoot_ < 0) {
        return results;
    }

    // Save full live controls & state so audit is 100% non-destructive
    const CharacterRigRuntimeControls savedControls = controls_;
    const float savedAnimTime = animTimeSeconds_;
    const float savedClipTime = clipTimeSeconds_;
    const float savedSmTimelineTime = smTimelineTimeSec_;
    const uint32_t savedSmLoopCount = smTimelineLoopCount_;
    const float savedSmHeading = smHeadingYawDeg_;
    const StateMachineSlot savedSmCurrent = smCurrent_;
    const StateMachineSlot savedSmOutgoing = smOutgoing_;
    const bool savedSmHasOutgoing = smHasOutgoing_;
    const bool savedSmBlendActive = smBlendActive_;
    const float savedSmBlendElapsed = smBlendElapsedSec_;
    const float savedSmBlendDur = smBlendDurationSec_;
    const float3 savedRootPos = rootWorldPos_;
    const float3 savedRootVel = rootWorldVel_;
    const float savedRootYaw = rootWorldYawDeg_;
    const float savedRootSpeed = rootSmoothedSpeedMps_;
    const float savedRootDist = rootTotalDistanceMeters_;
    const auto savedRunwayPhase = runwayPhase_;
    const float savedRunwayElapsed = runwayPhaseElapsedSec_;
    const uint32_t savedRunwayLaps = runwayLapCount_;
    const std::string savedPathLabel = rootPathPhaseLabel_;
    const bool savedHasGazeCam = hasGazeCameraWorldPos_;
    const float3 savedGazeCam = gazeCameraWorldPos_;

    constexpr float kDt = 1.0f / 60.0f;

    auto initCommonControls = [&]() {
        controls_ = savedControls;
        controls_.enabled = true;
        controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
        controls_.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        controls_.clipPlaying = true;
        controls_.clipLoop = true;
        controls_.clipPlaybackSpeed = 1.0f;
        controls_.clipFloorContactIk = true;
        controls_.legIkEnabled = true;
        controls_.animApplyTurnRootYaw = true;
        controls_.ozzAnimationEnabled = true;
        controls_.ozzTwoBoneIkEnabled = true;
        controls_.ozzAimIkEnabled = true;
        controls_.ozzFootLockEnabled = true;
        controls_.ozzFootAnkleAlignEnabled = true;
        controls_.ozzFootLockWeight = 1.0f;
        controls_.ozzFootAnkleAlignStrength = 0.88f;
        controls_.rootMotionMode = CharacterRootMotionMode::InPlace;
        controls_.rootMotionSpeedScale = 1.0f;
        controls_.terrainAdaptationEnabled = true;
        controls_.terrainMode = terrainWalkableTris_.empty()
            ? CharacterTerrainMode::RunwayRampAndStairs
            : CharacterTerrainMode::AutoScene;
        controls_.terrainNormalAlignStrength = 0.92f;
        controls_.terrainMaxSlopeDeg = 32.0f;
        controls_.terrainMaxPelvisDropM = 0.16f;
        controls_.handIkEnabled = true;
        controls_.handrailContactEnabled = true;
        controls_.handrailContactWeight = 1.0f;
        controls_.handheldPropPreset = CharacterHandheldPropPreset::None;
        controls_.worldReachEnabled = false;
        controls_.propInteractMode = CharacterPropInteractMode::Off;
        controls_.inertialPostureEnabled = true;
        controls_.inertialPostureStrength = 1.0f;
        controls_.strideWarpingEnabled = true;
        controls_.orientationWarpingEnabled = true;
        controls_.turnInPlaceEnabled = false;
        controls_.deadBlendingEnabled = true;
        controls_.deadBlendHalflifeSec = 0.11f;
        controls_.deadBlendDurationSec = 0.26f;
        controls_.motionControlMode = CharacterMotionControlMode::Off;
        controls_.motionControlPosHalflifeSec = 0.22f;
        controls_.motionControlRotHalflifeSec = 0.16f;
        controls_.motionControlRootClampM = 0.14f;
        controls_.motionControlStageBoundsClamp = true;
        controls_.smpPhysicsEnabled = false;
        controls_.softBodyEnabled = false;
        controls_.fixedTimeSeconds = -1.0f;
        controls_.fixedStepDeltaSeconds = kDt;
    };
    auto sampleLockedFootSlideMm = [&]() -> float {
        float lockedSlip = 0.0f;
        for (size_t s = 0u; s < 2u; ++s) {
            if (footLock_[s].locked && footLock_[s].lockWeight > 0.75f) {
                lockedSlip = std::max(lockedSlip, footLock_[s].lastSlideMm);
            }
        }
        return lockedSlip;
    };

    // ------------------------------------------------------------------------
    // Case 1: DeadBlend_vs_CrossFade_RapidReCuts (A/B Rapid Chained Cuts Every 0.22s!)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kFrames = 240u;
        MotionControlAuditCaseMetrics m{};
        m.label = "DeadBlend_vs_CrossFade_RapidReCuts";
        m.frameCount = kFrames;
        m.durationSec = static_cast<float>(kFrames) * kDt;
        m.frames.resize(kFrames);

        const std::array<CharacterAnimStateId, 12> seq = {{
            CharacterAnimStateId::Walk,
            CharacterAnimStateId::Run,
            CharacterAnimStateId::TurnLeft,
            CharacterAnimStateId::Walk,
            CharacterAnimStateId::TurnRight,
            CharacterAnimStateId::Idle,
            CharacterAnimStateId::Run,
            CharacterAnimStateId::Walk,
            CharacterAnimStateId::Turn180,
            CharacterAnimStateId::Run,
            CharacterAnimStateId::Idle,
            CharacterAnimStateId::Walk,
        }};

        for (int pass = 0; pass < 2; ++pass) {
            const bool useDeadBlend = (pass == 1);
            initCommonControls();
            controls_.terrainAdaptationEnabled = false;
            controls_.terrainMode = CharacterTerrainMode::FlatFloor;
            controls_.handrailContactEnabled = false;
            controls_.deadBlendingEnabled = useDeadBlend;
            controls_.deadBlendHalflifeSec = 0.11f;
            controls_.deadBlendDurationSec = 0.24f;
            resetRootMotionPose();
            ozzRuntime_.resetDeadBlend();
            initDefaultStateMachineBindings();
            (void)requestAnimState(CharacterAnimStateId::Idle, 0.0f, true);
            setRootWorldPose(float3(0.0f, 0.0f, 0.0f), 0.0f, true);
            resetHistoryNextFrame_ = false;
            float prevStep = 0.0f;
            double evalUsSum = 0.0;
            double dbUsSum = 0.0;

            for (uint32_t f = 0u; f < kFrames; ++f) {
                if (f > 0u && (f % 14u) == 0u) {
                    const size_t sIdx = (f / 14u) % seq.size();
                    (void)requestAnimState(seq[sIdx], 0.24f, true);
                }
                bool changed = false;
                const auto t0 = std::chrono::steady_clock::now();
                evaluatePose(kDt, changed);
                const auto t1 = std::chrono::steady_clock::now();
                evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

                const float stepDeg = lastMaxBoneStepDeg_;
                const float accelDeg = (f > 1u) ? std::abs(stepDeg - prevStep) : 0.0f;
                prevStep = stepDeg;
                const auto dbSt = ozzRuntime_.deadBlendStatus();
                dbUsSum += dbSt.lastEvalUs;

                if (!useDeadBlend) {
                    if (f > 1u) {
                        m.crossFadeMaxBoneStepDeg = std::max(m.crossFadeMaxBoneStepDeg, stepDeg);
                        m.crossFadePeakAccelDeg = std::max(m.crossFadePeakAccelDeg, accelDeg);
                    }
                } else {
                    if (f > 1u) {
                        m.deadBlendMaxBoneStepDeg = std::max(m.deadBlendMaxBoneStepDeg, stepDeg);
                        m.deadBlendPeakAccelDeg = std::max(m.deadBlendPeakAccelDeg, accelDeg);
                    }
                    auto& fs = m.frames[f];
                    fs.timeSec = static_cast<float>(f) * kDt;
                    fs.maxBoneStepDeg = stepDeg;
                    fs.boneAccelSpikeDeg = accelDeg;
                    fs.deadBlendResidualDeg = dbSt.maxResidualDeg;
                    fs.footSlideMm = sampleLockedFootSlideMm();
                    m.totalFootSlideMm += fs.footSlideMm;
                }
            }
            if (useDeadBlend) {
                m.deadBlendCuts = ozzRuntime_.deadBlendStatus().cutCount;
                m.deadBlendEvalUs = static_cast<float>(dbUsSum / static_cast<double>(kFrames));
                m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(kFrames));
            }
        }
        results.push_back(std::move(m));
    }

    // ------------------------------------------------------------------------
    // Case 2: SpringSimBone_Figure8_And_180Reversal (AutoTrajectoryDemo 8.0s)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kFrames = 480u;
        initCommonControls();
        controls_.terrainAdaptationEnabled = false;
        controls_.terrainMode = CharacterTerrainMode::FlatFloor;
        controls_.handrailContactEnabled = false;
        controls_.motionControlStageBoundsClamp = false;
        setMotionControlMode(CharacterMotionControlMode::AutoTrajectoryDemo, true);
        setRootWorldPose(float3(0.0f, 0.0f, 0.0f), 0.0f, true);
        ozzRuntime_.resetDeadBlend();
        resetHistoryNextFrame_ = false;

        MotionControlAuditCaseMetrics m{};
        m.label = "SpringSimBone_Figure8_And_180Reversal";
        m.frameCount = kFrames;
        m.durationSec = static_cast<float>(kFrames) * kDt;
        m.frames.resize(kFrames);

        float prevStep = 0.0f;
        double evalUsSum = 0.0;
        double backendUsSum = 0.0;
        double dbUsSum = 0.0;
        for (uint32_t f = 0u; f < kFrames; ++f) {
            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(kDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            const float stepDeg = lastMaxBoneStepDeg_;
            const float accelDeg = (f > 1u) ? std::abs(stepDeg - prevStep) : 0.0f;
            prevStep = stepDeg;
            const auto dbSt = ozzRuntime_.deadBlendStatus();
            dbUsSum += dbSt.lastEvalUs;
            backendUsSum += motionLastBackendEvalUs_;

            auto& fs = m.frames[f];
            fs.timeSec = static_cast<float>(f) * kDt;
            fs.posX = rootWorldPos_.x;
            fs.posY = rootWorldPos_.y;
            fs.posZ = rootWorldPos_.z;
            fs.simX = simBone_.worldPos.x;
            fs.simZ = simBone_.worldPos.z;
            fs.rootYawDeg = rootWorldYawDeg_;
            fs.simSpeedMps = std::hypot(simBone_.worldVel.x, simBone_.worldVel.z);
            fs.simToRootLagMm = motionLastSimRootLagMm_;
            fs.maxBoneStepDeg = stepDeg;
            fs.boneAccelSpikeDeg = accelDeg;
            fs.deadBlendResidualDeg = dbSt.maxResidualDeg;
            fs.footSlideMm = sampleLockedFootSlideMm();
            fs.leanPitchDeg = inertialPitchRad_ * kRadToDeg;
            fs.bankRollDeg = inertialBankRad_ * kRadToDeg;
            fs.handrailSide = handrailLastActive_ ? handrailLastSide_ : -1;
            fs.gait = static_cast<uint8_t>(simBone_.activeGait);

            if (f > 1u) {
                m.deadBlendMaxBoneStepDeg = std::max(m.deadBlendMaxBoneStepDeg, stepDeg);
                m.deadBlendPeakAccelDeg = std::max(m.deadBlendPeakAccelDeg, accelDeg);
            }
            m.maxSimToRootLagMm = std::max(m.maxSimToRootLagMm, fs.simToRootLagMm);
            m.maxSpeedMps = std::max(m.maxSpeedMps, fs.simSpeedMps);
            m.totalFootSlideMm += fs.footSlideMm;
            m.maxFootErrMm = std::max(m.maxFootErrMm, terrainLastMaxFootErrMm_);
        }
        m.totalDistanceM = rootTotalDistanceMeters_;
        m.deadBlendCuts = ozzRuntime_.deadBlendStatus().cutCount;
        m.deadBlendEvalUs = static_cast<float>(dbUsSum / static_cast<double>(kFrames));
        m.meanBackendUs = static_cast<float>(backendUsSum / static_cast<double>(kFrames));
        m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(kFrames));
        results.push_back(std::move(m));
    }

    // ------------------------------------------------------------------------
    // Case 3: ThirdPerson_Ramp14_Stairs5_InteractiveLoop (Virtual Stick Across Stage)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kFrames = 540u;
        initCommonControls();
        controls_.motionControlStageBoundsClamp = true;
        setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
        setRootWorldPose(float3(-0.02f, 0.0f, -0.25f), 0.0f, true);
        ozzRuntime_.resetDeadBlend();
        resetHistoryNextFrame_ = false;

        MotionControlAuditCaseMetrics m{};
        m.label = "ThirdPerson_Ramp14_Stairs5_InteractiveLoop";
        m.frameCount = kFrames;
        m.durationSec = static_cast<float>(kFrames) * kDt;
        m.frames.resize(kFrames);

        uint32_t railFrames = 0u;
        float prevStep = 0.0f;
        double evalUsSum = 0.0;
        double backendUsSum = 0.0;
        double dbUsSum = 0.0;
        for (uint32_t f = 0u; f < kFrames; ++f) {
            const float ft = static_cast<float>(f) * kDt;
            // Drive Annie interactively up the +14 deg ramp (+Z), pause on Front Deck, then run back down & up 5-step stairs (-Z)!
            if (ft < 2.3f) {
                setMotionControlLiveInput(float2(0.0f, 1.0f), 0.0f, false, CharacterMotionGait::Walk, true);
            } else if (ft < 3.0f) {
                setMotionControlLiveInput(float2(0.0f, 0.0f), 0.0f, false, CharacterMotionGait::Idle, true);
            } else if (ft < 4.5f) {
                setMotionControlLiveInput(float2(0.0f, -1.0f), 180.0f, false, CharacterMotionGait::Run, true);
            } else if (ft < 7.8f) {
                setMotionControlLiveInput(float2(0.0f, -0.95f), 180.0f, false, CharacterMotionGait::Walk, true);
            } else {
                setMotionControlLiveInput(float2(0.0f, 0.0f), 180.0f, false, CharacterMotionGait::Idle, true);
            }

            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(kDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            const float stepDeg = lastMaxBoneStepDeg_;
            const float accelDeg = (f > 1u) ? std::abs(stepDeg - prevStep) : 0.0f;
            prevStep = stepDeg;
            const auto dbSt = ozzRuntime_.deadBlendStatus();
            dbUsSum += dbSt.lastEvalUs;
            backendUsSum += motionLastBackendEvalUs_;
            if (handrailLastActive_) { ++railFrames; }

            auto& fs = m.frames[f];
            fs.timeSec = ft;
            fs.posX = rootWorldPos_.x;
            fs.posY = rootWorldPos_.y;
            fs.posZ = rootWorldPos_.z;
            fs.simX = simBone_.worldPos.x;
            fs.simZ = simBone_.worldPos.z;
            fs.rootYawDeg = rootWorldYawDeg_;
            fs.simSpeedMps = std::hypot(simBone_.worldVel.x, simBone_.worldVel.z);
            fs.simToRootLagMm = motionLastSimRootLagMm_;
            fs.maxBoneStepDeg = stepDeg;
            fs.boneAccelSpikeDeg = accelDeg;
            fs.deadBlendResidualDeg = dbSt.maxResidualDeg;
            fs.footSlideMm = sampleLockedFootSlideMm();
            fs.leanPitchDeg = inertialPitchRad_ * kRadToDeg;
            fs.bankRollDeg = inertialBankRad_ * kRadToDeg;
            fs.handrailSide = handrailLastActive_ ? handrailLastSide_ : -1;
            fs.gait = static_cast<uint8_t>(simBone_.activeGait);

            if (f > 1u) {
                m.deadBlendMaxBoneStepDeg = std::max(m.deadBlendMaxBoneStepDeg, stepDeg);
                m.deadBlendPeakAccelDeg = std::max(m.deadBlendPeakAccelDeg, accelDeg);
            }
            m.maxSimToRootLagMm = std::max(m.maxSimToRootLagMm, fs.simToRootLagMm);
            m.maxSpeedMps = std::max(m.maxSpeedMps, fs.simSpeedMps);
            m.totalFootSlideMm += fs.footSlideMm;
            m.maxFootErrMm = std::max(m.maxFootErrMm, terrainLastMaxFootErrMm_);
        }
        m.totalDistanceM = rootTotalDistanceMeters_;
        m.handrailActiveDutyPct = 100.0f * static_cast<float>(railFrames) / static_cast<float>(kFrames);
        m.deadBlendCuts = ozzRuntime_.deadBlendStatus().cutCount;
        m.deadBlendEvalUs = static_cast<float>(dbUsSum / static_cast<double>(kFrames));
        m.meanBackendUs = static_cast<float>(backendUsSum / static_cast<double>(kFrames));
        m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(kFrames));
        results.push_back(std::move(m));
    }

    // ------------------------------------------------------------------------
    // Case 4: StrafeLockOn_360Orbit_DeadBlend (Camera-Facing Strafe & Orbit)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kFrames = 240u;
        initCommonControls();
        controls_.terrainAdaptationEnabled = false;
        controls_.terrainMode = CharacterTerrainMode::FlatFloor;
        controls_.handrailContactEnabled = false;
        controls_.motionControlStageBoundsClamp = false;
        setMotionControlMode(CharacterMotionControlMode::StrafeLockOn, true);
        setRootWorldPose(float3(0.0f, 0.0f, 0.0f), 0.0f, true);
        ozzRuntime_.resetDeadBlend();
        resetHistoryNextFrame_ = false;

        MotionControlAuditCaseMetrics m{};
        m.label = "StrafeLockOn_360Orbit_DeadBlend";
        m.frameCount = kFrames;
        m.durationSec = static_cast<float>(kFrames) * kDt;
        m.frames.resize(kFrames);

        float prevStep = 0.0f;
        double evalUsSum = 0.0;
        double backendUsSum = 0.0;
        double dbUsSum = 0.0;
        for (uint32_t f = 0u; f < kFrames; ++f) {
            const float ft = static_cast<float>(f) * kDt;
            const float orbitRad = ft * (2.0f * kPi / 4.0f);
            // Orbiting movement while keeping character locked facing the camera target
            const float moveX = std::cos(orbitRad) * 0.85f;
            const float moveZ = std::sin(orbitRad) * 0.85f;
            const float camYawDeg = std::atan2(std::sin(orbitRad * 0.5f), std::cos(orbitRad * 0.5f)) * kRadToDeg;
            setMotionControlLiveInput(float2(moveX, moveZ), camYawDeg, true, CharacterMotionGait::Walk, true);

            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(kDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            const float stepDeg = lastMaxBoneStepDeg_;
            const float accelDeg = (f > 1u) ? std::abs(stepDeg - prevStep) : 0.0f;
            prevStep = stepDeg;
            const auto dbSt = ozzRuntime_.deadBlendStatus();
            dbUsSum += dbSt.lastEvalUs;
            backendUsSum += motionLastBackendEvalUs_;

            auto& fs = m.frames[f];
            fs.timeSec = ft;
            fs.posX = rootWorldPos_.x;
            fs.posY = rootWorldPos_.y;
            fs.posZ = rootWorldPos_.z;
            fs.simX = simBone_.worldPos.x;
            fs.simZ = simBone_.worldPos.z;
            fs.rootYawDeg = rootWorldYawDeg_;
            fs.simSpeedMps = std::hypot(simBone_.worldVel.x, simBone_.worldVel.z);
            fs.simToRootLagMm = motionLastSimRootLagMm_;
            fs.maxBoneStepDeg = stepDeg;
            fs.boneAccelSpikeDeg = accelDeg;
            fs.deadBlendResidualDeg = dbSt.maxResidualDeg;
            fs.footSlideMm = sampleLockedFootSlideMm();
            fs.leanPitchDeg = inertialPitchRad_ * kRadToDeg;
            fs.bankRollDeg = inertialBankRad_ * kRadToDeg;
            fs.gait = static_cast<uint8_t>(simBone_.activeGait);

            if (f > 1u) {
                m.deadBlendMaxBoneStepDeg = std::max(m.deadBlendMaxBoneStepDeg, stepDeg);
                m.deadBlendPeakAccelDeg = std::max(m.deadBlendPeakAccelDeg, accelDeg);
            }
            m.maxSimToRootLagMm = std::max(m.maxSimToRootLagMm, fs.simToRootLagMm);
            m.maxSpeedMps = std::max(m.maxSpeedMps, fs.simSpeedMps);
            m.totalFootSlideMm += fs.footSlideMm;
        }
        m.totalDistanceM = rootTotalDistanceMeters_;
        m.deadBlendCuts = ozzRuntime_.deadBlendStatus().cutCount;
        m.deadBlendEvalUs = static_cast<float>(dbUsSum / static_cast<double>(kFrames));
        m.meanBackendUs = static_cast<float>(backendUsSum / static_cast<double>(kFrames));
        m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(kFrames));
        results.push_back(std::move(m));
    }

    // Restore full live state cleanly
    controls_ = savedControls;
    animTimeSeconds_ = savedAnimTime;
    clipTimeSeconds_ = savedClipTime;
    smTimelineTimeSec_ = savedSmTimelineTime;
    smTimelineLoopCount_ = savedSmLoopCount;
    smHeadingYawDeg_ = savedSmHeading;
    smCurrent_ = savedSmCurrent;
    smOutgoing_ = savedSmOutgoing;
    smHasOutgoing_ = savedSmHasOutgoing;
    smBlendActive_ = savedSmBlendActive;
    smBlendElapsedSec_ = savedSmBlendElapsed;
    smBlendDurationSec_ = savedSmBlendDur;
    rootWorldPos_ = savedRootPos;
    rootWorldVel_ = savedRootVel;
    rootWorldYawDeg_ = savedRootYaw;
    rootSmoothedSpeedMps_ = savedRootSpeed;
    rootTotalDistanceMeters_ = savedRootDist;
    runwayPhase_ = savedRunwayPhase;
    runwayPhaseElapsedSec_ = savedRunwayElapsed;
    runwayLapCount_ = savedRunwayLaps;
    rootPathPhaseLabel_ = savedPathLabel;
    hasGazeCameraWorldPos_ = savedHasGazeCam;
    gazeCameraWorldPos_ = savedGazeCam;
    clearMotionControlLiveInput();
    simBone_.reset(rootWorldPos_, rootWorldYawDeg_ * kDegToRad);
    ozzRuntime_.resetDeadBlend();
    footLockResetPending_ = true;
    smpResetPending_ = true;
    softBodyResetPending_ = true;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
    bool dummyChanged = false;
    evaluatePose(0.0f, dummyChanged);
    return results;
}

std::vector<CharacterRigSubsystem::MotionMatchingAuditCaseMetrics>
CharacterRigSubsystem::runM62MotionMatchingAudit()
{
    std::vector<MotionMatchingAuditCaseMetrics> results;
    if (!rigLoaded_ || !ozzRuntime_.isReady() || !hasMotionMatchingDatabase() ||
        bPelvis_ < 0 || bLFoot_ < 0 || bRFoot_ < 0) {
        return results;
    }

    // Save full live controls & runtime state so the 60 Hz audit is 100% non-destructive
    const CharacterRigRuntimeControls savedControls = controls_;
    const float savedAnimTime = animTimeSeconds_;
    const float savedClipTime = clipTimeSeconds_;
    const float savedSmTimelineTime = smTimelineTimeSec_;
    const uint32_t savedSmLoopCount = smTimelineLoopCount_;
    const float savedSmHeading = smHeadingYawDeg_;
    const StateMachineSlot savedSmCurrent = smCurrent_;
    const StateMachineSlot savedSmOutgoing = smOutgoing_;
    const bool savedSmHasOutgoing = smHasOutgoing_;
    const bool savedSmBlendActive = smBlendActive_;
    const float savedSmBlendElapsed = smBlendElapsedSec_;
    const float savedSmBlendDur = smBlendDurationSec_;
    const float3 savedRootPos = rootWorldPos_;
    const float3 savedRootVel = rootWorldVel_;
    const float savedRootYaw = rootWorldYawDeg_;
    const float savedRootSpeed = rootSmoothedSpeedMps_;
    const float savedRootDist = rootTotalDistanceMeters_;
    const auto savedRunwayPhase = runwayPhase_;
    const float savedRunwayElapsed = runwayPhaseElapsedSec_;
    const uint32_t savedRunwayLaps = runwayLapCount_;
    const std::string savedPathLabel = rootPathPhaseLabel_;
    const bool savedHasGazeCam = hasGazeCameraWorldPos_;
    const float3 savedGazeCam = gazeCameraWorldPos_;

    // Pre-warm all unique MotionDB .ozz archives into ozzRuntime_ so steady-state CPU timings exclude cold disk I/O
    if (motionDb_ && motionDb_->isLoaded()) {
        for (uint32_t ci = 0u; ci < motionDb_->clipCount(); ++ci) {
            (void)resolveMotionDbClip(ci);
        }
    }

    constexpr float kDt = 1.0f / 60.0f;
    auto initMmControls = [&](CharacterMotionBackendKind backendKind) {
        controls_ = savedControls;
        controls_.enabled = true;
        controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
        controls_.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        controls_.clipPlaying = true;
        controls_.clipLoop = true;
        controls_.clipPlaybackSpeed = 1.0f;
        controls_.clipFloorContactIk = true;
        controls_.legIkEnabled = true;
        controls_.animApplyTurnRootYaw = true;
        controls_.ozzAnimationEnabled = true;
        controls_.ozzPartialMask = CharacterOzzPartialMask::Off;
        controls_.ozzAdditiveLayerEnabled = false;
        controls_.ozzTwoBoneIkEnabled = true;
        controls_.ozzAimIkEnabled = true;
        controls_.ozzFootLockEnabled = true;
        controls_.ozzFootAnkleAlignEnabled = true;
        controls_.ozzFootLockWeight = 1.0f;
        controls_.ozzFootAnkleAlignStrength = 0.88f;
        controls_.rootMotionMode = CharacterRootMotionMode::InPlace;
        controls_.rootMotionSpeedScale = 1.0f;
        controls_.terrainAdaptationEnabled = false;
        controls_.terrainMode = CharacterTerrainMode::FlatFloor;
        controls_.terrainNormalAlignStrength = 0.92f;
        controls_.terrainMaxSlopeDeg = 32.0f;
        controls_.terrainMaxPelvisDropM = 0.16f;
        controls_.handIkEnabled = true;
        controls_.handrailContactEnabled = false;
        controls_.handrailContactWeight = 1.0f;
        controls_.handheldPropPreset = CharacterHandheldPropPreset::None;
        controls_.worldReachEnabled = false;
        controls_.propInteractMode = CharacterPropInteractMode::Off;
        controls_.inertialPostureEnabled = true;
        controls_.inertialPostureStrength = 1.0f;
        controls_.strideWarpingEnabled = true;
        controls_.orientationWarpingEnabled = true;
        controls_.turnInPlaceEnabled = false;
        controls_.deadBlendingEnabled = true;
        controls_.deadBlendHalflifeSec = 0.11f;
        controls_.deadBlendDurationSec = 0.24f;
        controls_.motionBackendKind = backendKind;
        controls_.motionMatchingStyle = CharacterMotionStyle::AutoAll;
        controls_.motionMatchingTrajectoryWeight = 1.35f;
        controls_.motionMatchingPoseWeight = 1.00f;
        controls_.motionMatchingContinuationBias = 0.32f;
        controls_.motionMatchingSearchIntervalSec = 0.10f;
        controls_.motionMatchingAllowDodge = false;
        controls_.motionControlPosHalflifeSec = 0.22f;
        controls_.motionControlRotHalflifeSec = 0.16f;
        controls_.motionControlRootClampM = 0.14f;
        controls_.motionControlStageBoundsClamp = false;
        controls_.smpPhysicsEnabled = false;
        controls_.softBodyEnabled = false;
        controls_.fixedTimeSeconds = -1.0f;
        controls_.fixedStepDeltaSeconds = kDt;
    };
    auto sampleLockedFootSlideMm = [&]() -> float {
        float lockedSlip = 0.0f;
        for (size_t s = 0u; s < 2u; ++s) {
            if (footLock_[s].locked && footLock_[s].lockWeight > 0.75f) {
                lockedSlip = std::max(lockedSlip, footLock_[s].lastSlideMm);
            }
        }
        return lockedSlip;
    };
    auto extractDirBucket = [](const std::string& clipName) -> std::string {
        if (clipName.find("_FL") != std::string::npos) { return "FL"; }
        if (clipName.find("_FR") != std::string::npos) { return "FR"; }
        if (clipName.find("_BL") != std::string::npos) { return "BL"; }
        if (clipName.find("_BR") != std::string::npos) { return "BR"; }
        if (clipName.find("_L") != std::string::npos)  { return "L"; }
        if (clipName.find("_R") != std::string::npos)  { return "R"; }
        if (clipName.find("_B") != std::string::npos)  { return "B"; }
        if (clipName.find("_F") != std::string::npos)  { return "F"; }
        return "Other";
    };

    // ------------------------------------------------------------------------
    // Case 1: MM_vs_SM_ContinuousTurning_Figure8 (8.0s A/B: Classic MM vs M6.1 SM Adapter)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kFrames = 480u;
        // 1A: Baseline M6.1 State-Machine Adapter
        float smMaxStep = 0.0f;
        float smTotalSlide = 0.0f;
        std::unordered_set<std::string> smClips;
        {
            initMmControls(CharacterMotionBackendKind::StateMachineAdapter);
            (void)selectMotionSynthesisBackendKind(CharacterMotionBackendKind::StateMachineAdapter, true);
            setMotionControlMode(CharacterMotionControlMode::AutoTrajectoryDemo, true);
            setRootWorldPose(float3(0.0f, 0.0f, 0.0f), 0.0f, true);
            ozzRuntime_.resetDeadBlend();
            resetHistoryNextFrame_ = false;
            for (uint32_t f = 0u; f < kFrames; ++f) {
                bool changed = false;
                evaluatePose(kDt, changed);
                if (f > 1u) { smMaxStep = std::max(smMaxStep, lastMaxBoneStepDeg_); }
                smTotalSlide += sampleLockedFootSlideMm();
                if (!smLastClipLabel_.empty()) { smClips.insert(smLastClipLabel_); }
            }
        }

        // 1B: M6.2 Classic Motion Matching (SIMD 2-Level AABB + SoA Dead Blending)
        initMmControls(CharacterMotionBackendKind::ClassicMotionMatching);
        (void)selectMotionSynthesisBackendKind(CharacterMotionBackendKind::ClassicMotionMatching, true);
        setMotionControlMode(CharacterMotionControlMode::AutoTrajectoryDemo, true);
        setRootWorldPose(float3(0.0f, 0.0f, 0.0f), 0.0f, true);
        ozzRuntime_.resetDeadBlend();
        resetHistoryNextFrame_ = false;

        MotionMatchingAuditCaseMetrics m{};
        m.label = "MM_vs_SM_ContinuousTurning_Figure8";
        m.backendName = motionSynthesisBackendName();
        m.frameCount = kFrames;
        m.durationSec = static_cast<float>(kFrames) * kDt;
        m.smBaselineMaxBoneStepDeg = smMaxStep;
        m.smBaselineTotalFootSlideMm = smTotalSlide;
        m.smBaselineUniqueClips = static_cast<uint32_t>(smClips.size());
        m.frames.resize(kFrames);

        std::unordered_set<std::string> uniqClips;
        std::unordered_set<std::string> uniqDirs;
        std::unordered_set<uint8_t> uniqStyles;
        double evalUsSum = 0.0, searchUsSum = 0.0, pruneSum = 0.0, costSum = 0.0;
        uint32_t searchSamples = 0u;
        uint32_t prevSearchCount = 0u;
        float prevStep = 0.0f;

        for (uint32_t f = 0u; f < kFrames; ++f) {
            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(kDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            const MotionMatchingTelemetry mt = liveMotionMatchingTelemetry();
            if (mt.searchCount > prevSearchCount) {
                searchUsSum += mt.lastSearchUs;
                pruneSum += mt.lastPrunedPct;
                costSum += mt.lastMatchCost;
                ++searchSamples;
                prevSearchCount = mt.searchCount;
            }
            if (!mt.activeClipName.empty()) {
                uniqClips.insert(mt.activeClipName);
                uniqDirs.insert(extractDirBucket(mt.activeClipName));
            }
            uint8_t curStyle = 0u;
            if (motionDb_ && mt.activeClipIndex < motionDb_->clipCount()) {
                curStyle = motionDb_->clips()[mt.activeClipIndex].styleId;
                uniqStyles.insert(curStyle);
            }

            const float stepDeg = lastMaxBoneStepDeg_;
            const float accelDeg = (f > 1u) ? std::abs(stepDeg - prevStep) : 0.0f;
            prevStep = stepDeg;

            auto& fs = m.frames[f];
            fs.timeSec = static_cast<float>(f) * kDt;
            fs.posX = rootWorldPos_.x;
            fs.posY = rootWorldPos_.y;
            fs.posZ = rootWorldPos_.z;
            fs.rootYawDeg = rootWorldYawDeg_;
            fs.simSpeedMps = std::hypot(simBone_.worldVel.x, simBone_.worldVel.z);
            fs.simToRootLagMm = motionLastSimRootLagMm_;
            fs.matchCost = mt.lastMatchCost;
            fs.searchUs = mt.lastSearchUs;
            fs.prunedPct = mt.lastPrunedPct;
            fs.maxBoneStepDeg = stepDeg;
            fs.footSlideMm = sampleLockedFootSlideMm();
            fs.leanPitchDeg = inertialPitchRad_ * kRadToDeg;
            fs.bankRollDeg = inertialBankRad_ * kRadToDeg;
            fs.activeClipId = mt.activeClipIndex;
            fs.styleId = curStyle;
            fs.gait = static_cast<uint8_t>(simBone_.activeGait);

            if (f > 1u) {
                m.maxBoneStepDeg = std::max(m.maxBoneStepDeg, stepDeg);
                m.peakAccelDeg = std::max(m.peakAccelDeg, accelDeg);
            }
            m.maxSimToRootLagMm = std::max(m.maxSimToRootLagMm, fs.simToRootLagMm);
            m.maxSpeedMps = std::max(m.maxSpeedMps, fs.simSpeedMps);
            m.totalFootSlideMm += fs.footSlideMm;
        }
        const MotionMatchingTelemetry endMt = liveMotionMatchingTelemetry();
        m.uniqueClipsMatched = static_cast<uint32_t>(uniqClips.size());
        m.uniqueDirectionsMatched = static_cast<uint32_t>(uniqDirs.size());
        m.uniqueStylesMatched = static_cast<uint32_t>(uniqStyles.size());
        m.clipSwitches = endMt.clipSwitchCount;
        m.deadBlendCuts = ozzRuntime_.deadBlendStatus().cutCount;
        m.meanMatchCost = searchSamples > 0u ? static_cast<float>(costSum / searchSamples) : 0.0f;
        m.meanSearchUs = searchSamples > 0u ? static_cast<float>(searchUsSum / searchSamples) : 0.0f;
        m.meanPrunedPct = searchSamples > 0u ? static_cast<float>(pruneSum / searchSamples) : 0.0f;
        m.totalDistanceM = rootTotalDistanceMeters_;
        m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(kFrames));
        m.matchedClipNames.assign(uniqClips.begin(), uniqClips.end());
        std::sort(m.matchedClipNames.begin(), m.matchedClipNames.end());
        results.push_back(std::move(m));
    }

    // ------------------------------------------------------------------------
    // Case 2: MM_8Way_StrafeLockOn_360Sweep (6.0s Full 8-Direction Coverage)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kFrames = 360u;
        initMmControls(CharacterMotionBackendKind::ClassicMotionMatching);
        controls_.motionMatchingStyle = CharacterMotionStyle::SQ8Way;
        (void)selectMotionSynthesisBackendKind(CharacterMotionBackendKind::ClassicMotionMatching, true);
        setMotionControlMode(CharacterMotionControlMode::StrafeLockOn, true);
        setRootWorldPose(float3(0.0f, 0.0f, 0.0f), 0.0f, true);
        ozzRuntime_.resetDeadBlend();
        resetHistoryNextFrame_ = false;

        MotionMatchingAuditCaseMetrics m{};
        m.label = "MM_8Way_StrafeLockOn_360Sweep";
        m.backendName = motionSynthesisBackendName();
        m.frameCount = kFrames;
        m.durationSec = static_cast<float>(kFrames) * kDt;
        m.frames.resize(kFrames);

        std::unordered_set<std::string> uniqClips;
        std::unordered_set<std::string> uniqDirs;
        std::unordered_set<uint8_t> uniqStyles;
        double evalUsSum = 0.0, searchUsSum = 0.0, pruneSum = 0.0, costSum = 0.0;
        uint32_t searchSamples = 0u, prevSearchCount = 0u;
        float prevStep = 0.0f;

        for (uint32_t f = 0u; f < kFrames; ++f) {
            const float ft = static_cast<float>(f) * kDt;
            // Sweep stick cleanly across all 8 cardinal & diagonal directions (0..360 deg) while facing +Z!
            const float sweepRad = ft * (2.0f * kPi / 5.4f);
            const CharacterMotionGait g = (ft > 2.7f && ft < 5.4f) ? CharacterMotionGait::Run : CharacterMotionGait::Walk;
            const float mag = (ft < 5.4f) ? 0.95f : 0.0f;
            setMotionControlLiveInput(
                float2(std::sin(sweepRad) * mag, std::cos(sweepRad) * mag),
                0.0f,
                true,
                mag > 0.1f ? g : CharacterMotionGait::Idle,
                true);

            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(kDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            const MotionMatchingTelemetry mt = liveMotionMatchingTelemetry();
            if (mt.searchCount > prevSearchCount) {
                searchUsSum += mt.lastSearchUs;
                pruneSum += mt.lastPrunedPct;
                costSum += mt.lastMatchCost;
                ++searchSamples;
                prevSearchCount = mt.searchCount;
            }
            if (!mt.activeClipName.empty()) {
                uniqClips.insert(mt.activeClipName);
                uniqDirs.insert(extractDirBucket(mt.activeClipName));
            }
            uint8_t curStyle = 0u;
            if (motionDb_ && mt.activeClipIndex < motionDb_->clipCount()) {
                curStyle = motionDb_->clips()[mt.activeClipIndex].styleId;
                uniqStyles.insert(curStyle);
            }

            const float stepDeg = lastMaxBoneStepDeg_;
            const float accelDeg = (f > 1u) ? std::abs(stepDeg - prevStep) : 0.0f;
            prevStep = stepDeg;

            auto& fs = m.frames[f];
            fs.timeSec = ft;
            fs.posX = rootWorldPos_.x;
            fs.posY = rootWorldPos_.y;
            fs.posZ = rootWorldPos_.z;
            fs.rootYawDeg = rootWorldYawDeg_;
            fs.simSpeedMps = std::hypot(simBone_.worldVel.x, simBone_.worldVel.z);
            fs.simToRootLagMm = motionLastSimRootLagMm_;
            fs.matchCost = mt.lastMatchCost;
            fs.searchUs = mt.lastSearchUs;
            fs.prunedPct = mt.lastPrunedPct;
            fs.maxBoneStepDeg = stepDeg;
            fs.footSlideMm = sampleLockedFootSlideMm();
            fs.leanPitchDeg = inertialPitchRad_ * kRadToDeg;
            fs.bankRollDeg = inertialBankRad_ * kRadToDeg;
            fs.activeClipId = mt.activeClipIndex;
            fs.styleId = curStyle;
            fs.gait = static_cast<uint8_t>(simBone_.activeGait);

            if (f > 1u) {
                m.maxBoneStepDeg = std::max(m.maxBoneStepDeg, stepDeg);
                m.peakAccelDeg = std::max(m.peakAccelDeg, accelDeg);
            }
            m.maxSimToRootLagMm = std::max(m.maxSimToRootLagMm, fs.simToRootLagMm);
            m.maxSpeedMps = std::max(m.maxSpeedMps, fs.simSpeedMps);
            m.totalFootSlideMm += fs.footSlideMm;
        }
        const MotionMatchingTelemetry endMt = liveMotionMatchingTelemetry();
        m.uniqueClipsMatched = static_cast<uint32_t>(uniqClips.size());
        m.uniqueDirectionsMatched = static_cast<uint32_t>(uniqDirs.size());
        m.uniqueStylesMatched = static_cast<uint32_t>(uniqStyles.size());
        m.clipSwitches = endMt.clipSwitchCount;
        m.deadBlendCuts = ozzRuntime_.deadBlendStatus().cutCount;
        m.meanMatchCost = searchSamples > 0u ? static_cast<float>(costSum / searchSamples) : 0.0f;
        m.meanSearchUs = searchSamples > 0u ? static_cast<float>(searchUsSum / searchSamples) : 0.0f;
        m.meanPrunedPct = searchSamples > 0u ? static_cast<float>(pruneSum / searchSamples) : 0.0f;
        m.totalDistanceM = rootTotalDistanceMeters_;
        m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(kFrames));
        m.matchedClipNames.assign(uniqClips.begin(), uniqClips.end());
        std::sort(m.matchedClipNames.begin(), m.matchedClipNames.end());
        results.push_back(std::move(m));
    }

    // ------------------------------------------------------------------------
    // Case 3: MM_MultiStyle_Runway_Goetia_Vanargand_Leviathan_Sprint (8.0s)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kFrames = 480u;
        initMmControls(CharacterMotionBackendKind::ClassicMotionMatching);
        (void)selectMotionSynthesisBackendKind(CharacterMotionBackendKind::ClassicMotionMatching, true);
        setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
        setRootWorldPose(float3(0.0f, 0.0f, 0.0f), 0.0f, true);
        ozzRuntime_.resetDeadBlend();
        resetHistoryNextFrame_ = false;

        MotionMatchingAuditCaseMetrics m{};
        m.label = "MM_MultiStyle_4Packs_And_Sprint";
        m.backendName = motionSynthesisBackendName();
        m.frameCount = kFrames;
        m.durationSec = static_cast<float>(kFrames) * kDt;
        m.frames.resize(kFrames);

        std::unordered_set<std::string> uniqClips;
        std::unordered_set<std::string> uniqDirs;
        std::unordered_set<uint8_t> uniqStyles;
        double evalUsSum = 0.0, searchUsSum = 0.0, pruneSum = 0.0, costSum = 0.0;
        uint32_t searchSamples = 0u, prevSearchCount = 0u;
        float prevStep = 0.0f;

        for (uint32_t f = 0u; f < kFrames; ++f) {
            const float ft = static_cast<float>(f) * kDt;
            if (ft < 1.6f) {
                controls_.motionMatchingStyle = CharacterMotionStyle::Runway;
                setMotionControlLiveInput(float2(0.0f, 1.0f), 0.0f, false, CharacterMotionGait::Walk, true);
            } else if (ft < 3.2f) {
                controls_.motionMatchingStyle = CharacterMotionStyle::Goetia;
                setMotionControlLiveInput(float2(0.25f, 0.96f), 0.0f, false, CharacterMotionGait::Sprint, true);
            } else if (ft < 4.8f) {
                controls_.motionMatchingStyle = CharacterMotionStyle::Vanargand;
                setMotionControlLiveInput(float2(-0.35f, 0.93f), 0.0f, false, CharacterMotionGait::Run, true);
            } else if (ft < 6.4f) {
                controls_.motionMatchingStyle = CharacterMotionStyle::Leviathan;
                setMotionControlLiveInput(float2(0.0f, 1.0f), 0.0f, false, CharacterMotionGait::Sprint, true);
            } else if (ft < 7.3f) {
                controls_.motionMatchingStyle = CharacterMotionStyle::SQ8Way;
                setMotionControlLiveInput(float2(0.0f, -1.0f), 180.0f, false, CharacterMotionGait::Walk, true);
            } else {
                controls_.motionMatchingStyle = CharacterMotionStyle::Runway;
                setMotionControlLiveInput(float2(0.0f, 0.0f), 180.0f, false, CharacterMotionGait::Idle, true);
            }

            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(kDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            const MotionMatchingTelemetry mt = liveMotionMatchingTelemetry();
            if (mt.searchCount > prevSearchCount) {
                searchUsSum += mt.lastSearchUs;
                pruneSum += mt.lastPrunedPct;
                costSum += mt.lastMatchCost;
                ++searchSamples;
                prevSearchCount = mt.searchCount;
            }
            if (!mt.activeClipName.empty()) {
                uniqClips.insert(mt.activeClipName);
                uniqDirs.insert(extractDirBucket(mt.activeClipName));
            }
            uint8_t curStyle = 0u;
            if (motionDb_ && mt.activeClipIndex < motionDb_->clipCount()) {
                curStyle = motionDb_->clips()[mt.activeClipIndex].styleId;
                uniqStyles.insert(curStyle);
            }

            const float stepDeg = lastMaxBoneStepDeg_;
            const float accelDeg = (f > 1u) ? std::abs(stepDeg - prevStep) : 0.0f;
            prevStep = stepDeg;

            auto& fs = m.frames[f];
            fs.timeSec = ft;
            fs.posX = rootWorldPos_.x;
            fs.posY = rootWorldPos_.y;
            fs.posZ = rootWorldPos_.z;
            fs.rootYawDeg = rootWorldYawDeg_;
            fs.simSpeedMps = std::hypot(simBone_.worldVel.x, simBone_.worldVel.z);
            fs.simToRootLagMm = motionLastSimRootLagMm_;
            fs.matchCost = mt.lastMatchCost;
            fs.searchUs = mt.lastSearchUs;
            fs.prunedPct = mt.lastPrunedPct;
            fs.maxBoneStepDeg = stepDeg;
            fs.footSlideMm = sampleLockedFootSlideMm();
            fs.leanPitchDeg = inertialPitchRad_ * kRadToDeg;
            fs.bankRollDeg = inertialBankRad_ * kRadToDeg;
            fs.activeClipId = mt.activeClipIndex;
            fs.styleId = curStyle;
            fs.gait = static_cast<uint8_t>(simBone_.activeGait);

            if (f > 1u) {
                m.maxBoneStepDeg = std::max(m.maxBoneStepDeg, stepDeg);
                m.peakAccelDeg = std::max(m.peakAccelDeg, accelDeg);
            }
            m.maxSimToRootLagMm = std::max(m.maxSimToRootLagMm, fs.simToRootLagMm);
            m.maxSpeedMps = std::max(m.maxSpeedMps, fs.simSpeedMps);
            m.totalFootSlideMm += fs.footSlideMm;
        }
        const MotionMatchingTelemetry endMt = liveMotionMatchingTelemetry();
        m.uniqueClipsMatched = static_cast<uint32_t>(uniqClips.size());
        m.uniqueDirectionsMatched = static_cast<uint32_t>(uniqDirs.size());
        m.uniqueStylesMatched = static_cast<uint32_t>(uniqStyles.size());
        m.clipSwitches = endMt.clipSwitchCount;
        m.deadBlendCuts = ozzRuntime_.deadBlendStatus().cutCount;
        m.meanMatchCost = searchSamples > 0u ? static_cast<float>(costSum / searchSamples) : 0.0f;
        m.meanSearchUs = searchSamples > 0u ? static_cast<float>(searchUsSum / searchSamples) : 0.0f;
        m.meanPrunedPct = searchSamples > 0u ? static_cast<float>(pruneSum / searchSamples) : 0.0f;
        m.totalDistanceM = rootTotalDistanceMeters_;
        m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(kFrames));
        m.matchedClipNames.assign(uniqClips.begin(), uniqClips.end());
        std::sort(m.matchedClipNames.begin(), m.matchedClipNames.end());
        results.push_back(std::move(m));
    }

    // ------------------------------------------------------------------------
    // Case 4: MM_Ramp14_Stairs5_Handrail_Interactive (9.0s Stage Full Stack)
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kFrames = 540u;
        initMmControls(CharacterMotionBackendKind::ClassicMotionMatching);
        controls_.terrainAdaptationEnabled = true;
        controls_.terrainMode = terrainWalkableTris_.empty()
            ? CharacterTerrainMode::RunwayRampAndStairs
            : CharacterTerrainMode::AutoScene;
        controls_.handrailContactEnabled = true;
        controls_.motionControlStageBoundsClamp = true;
        controls_.motionMatchingStyle = CharacterMotionStyle::Runway;
        (void)selectMotionSynthesisBackendKind(CharacterMotionBackendKind::ClassicMotionMatching, true);
        setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
        setRootWorldPose(float3(-0.02f, 0.0f, -0.25f), 0.0f, true);
        ozzRuntime_.resetDeadBlend();
        resetHistoryNextFrame_ = false;

        MotionMatchingAuditCaseMetrics m{};
        m.label = "MM_Ramp14_Stairs5_Handrail_Interactive";
        m.backendName = motionSynthesisBackendName();
        m.frameCount = kFrames;
        m.durationSec = static_cast<float>(kFrames) * kDt;
        m.frames.resize(kFrames);

        std::unordered_set<std::string> uniqClips;
        std::unordered_set<std::string> uniqDirs;
        std::unordered_set<uint8_t> uniqStyles;
        uint32_t railFrames = 0u;
        double evalUsSum = 0.0, searchUsSum = 0.0, pruneSum = 0.0, costSum = 0.0;
        uint32_t searchSamples = 0u, prevSearchCount = 0u;
        float prevStep = 0.0f;

        for (uint32_t f = 0u; f < kFrames; ++f) {
            const float ft = static_cast<float>(f) * kDt;
            if (ft < 2.3f) {
                setMotionControlLiveInput(float2(0.0f, 1.0f), 0.0f, false, CharacterMotionGait::Walk, true);
            } else if (ft < 3.0f) {
                setMotionControlLiveInput(float2(0.0f, 0.0f), 0.0f, false, CharacterMotionGait::Idle, true);
            } else if (ft < 4.5f) {
                setMotionControlLiveInput(float2(0.0f, -1.0f), 180.0f, false, CharacterMotionGait::Run, true);
            } else if (ft < 7.8f) {
                setMotionControlLiveInput(float2(0.0f, -0.95f), 180.0f, false, CharacterMotionGait::Walk, true);
            } else {
                setMotionControlLiveInput(float2(0.0f, 0.0f), 180.0f, false, CharacterMotionGait::Idle, true);
            }

            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(kDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            const MotionMatchingTelemetry mt = liveMotionMatchingTelemetry();
            if (mt.searchCount > prevSearchCount) {
                searchUsSum += mt.lastSearchUs;
                pruneSum += mt.lastPrunedPct;
                costSum += mt.lastMatchCost;
                ++searchSamples;
                prevSearchCount = mt.searchCount;
            }
            if (!mt.activeClipName.empty()) {
                uniqClips.insert(mt.activeClipName);
                uniqDirs.insert(extractDirBucket(mt.activeClipName));
            }
            uint8_t curStyle = 0u;
            if (motionDb_ && mt.activeClipIndex < motionDb_->clipCount()) {
                curStyle = motionDb_->clips()[mt.activeClipIndex].styleId;
                uniqStyles.insert(curStyle);
            }
            if (handrailLastActive_) { ++railFrames; }

            const float stepDeg = lastMaxBoneStepDeg_;
            const float accelDeg = (f > 1u) ? std::abs(stepDeg - prevStep) : 0.0f;
            prevStep = stepDeg;

            auto& fs = m.frames[f];
            fs.timeSec = ft;
            fs.posX = rootWorldPos_.x;
            fs.posY = rootWorldPos_.y;
            fs.posZ = rootWorldPos_.z;
            fs.rootYawDeg = rootWorldYawDeg_;
            fs.simSpeedMps = std::hypot(simBone_.worldVel.x, simBone_.worldVel.z);
            fs.simToRootLagMm = motionLastSimRootLagMm_;
            fs.matchCost = mt.lastMatchCost;
            fs.searchUs = mt.lastSearchUs;
            fs.prunedPct = mt.lastPrunedPct;
            fs.maxBoneStepDeg = stepDeg;
            fs.footSlideMm = sampleLockedFootSlideMm();
            fs.leanPitchDeg = inertialPitchRad_ * kRadToDeg;
            fs.bankRollDeg = inertialBankRad_ * kRadToDeg;
            fs.activeClipId = mt.activeClipIndex;
            fs.handrailSide = handrailLastActive_ ? handrailLastSide_ : -1;
            fs.styleId = curStyle;
            fs.gait = static_cast<uint8_t>(simBone_.activeGait);

            if (f > 1u) {
                m.maxBoneStepDeg = std::max(m.maxBoneStepDeg, stepDeg);
                m.peakAccelDeg = std::max(m.peakAccelDeg, accelDeg);
            }
            m.maxSimToRootLagMm = std::max(m.maxSimToRootLagMm, fs.simToRootLagMm);
            m.maxSpeedMps = std::max(m.maxSpeedMps, fs.simSpeedMps);
            m.totalFootSlideMm += fs.footSlideMm;
            m.maxFootErrMm = std::max(m.maxFootErrMm, terrainLastMaxFootErrMm_);
        }
        const MotionMatchingTelemetry endMt = liveMotionMatchingTelemetry();
        m.uniqueClipsMatched = static_cast<uint32_t>(uniqClips.size());
        m.uniqueDirectionsMatched = static_cast<uint32_t>(uniqDirs.size());
        m.uniqueStylesMatched = static_cast<uint32_t>(uniqStyles.size());
        m.clipSwitches = endMt.clipSwitchCount;
        m.deadBlendCuts = ozzRuntime_.deadBlendStatus().cutCount;
        m.meanMatchCost = searchSamples > 0u ? static_cast<float>(costSum / searchSamples) : 0.0f;
        m.meanSearchUs = searchSamples > 0u ? static_cast<float>(searchUsSum / searchSamples) : 0.0f;
        m.meanPrunedPct = searchSamples > 0u ? static_cast<float>(pruneSum / searchSamples) : 0.0f;
        m.totalDistanceM = rootTotalDistanceMeters_;
        m.handrailActiveDutyPct = 100.0f * static_cast<float>(railFrames) / static_cast<float>(kFrames);
        m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(kFrames));
        m.matchedClipNames.assign(uniqClips.begin(), uniqClips.end());
        std::sort(m.matchedClipNames.begin(), m.matchedClipNames.end());
        results.push_back(std::move(m));
    }

    // ------------------------------------------------------------------------
    // Case 5: MM_LiveWASD_TwitchStress_RearCam (8.0s Live Play Anti-Twitch Regression!)
    // Reproduces erratic binary WASD tapping, 90/180 deg direction flips, mid-stride
    // ThirdPersonPlay <-> StrafeLockOn toggle, rear camera + turnInPlaceEnabled=true
    // (must record 0 Turn-in-Place conflicts!), and realistic Editor FPS jitter (14..26ms).
    // ------------------------------------------------------------------------
    {
        constexpr uint32_t kFrames = 480u;
        const bool savedHasGazeCam = hasGazeCameraWorldPos_;
        const float3 savedGazeCam = gazeCameraWorldPos_;
        const uint32_t savedTipCount = turnInPlaceTriggerCount_;

        initMmControls(CharacterMotionBackendKind::ClassicMotionMatching);
        controls_.motionMatchingStyle = CharacterMotionStyle::Runway;
        controls_.turnInPlaceEnabled = true; // Must be suppressed automatically during Motion Control!
        turnInPlaceTriggerCount_ = 0u;
        turnInPlaceActive_ = false;
        turnInPlaceDwellSec_ = 0.0f;
        turnInPlaceCooldownSec_ = 0.0f;
        (void)selectMotionSynthesisBackendKind(CharacterMotionBackendKind::ClassicMotionMatching, true);
        setMotionControlMode(CharacterMotionControlMode::ThirdPersonPlay, true);
        setRootWorldPose(float3(0.0f, 0.0f, 0.0f), 0.0f, true);
        ozzRuntime_.resetDeadBlend();
        resetHistoryNextFrame_ = false;

        MotionMatchingAuditCaseMetrics m{};
        m.label = "MM_LiveWASD_TwitchStress_RearCam";
        m.backendName = motionSynthesisBackendName();
        m.frameCount = kFrames;
        m.durationSec = static_cast<float>(kFrames) * kDt;
        m.frames.resize(kFrames);

        std::unordered_set<std::string> uniqClips;
        std::unordered_set<std::string> uniqDirs;
        std::unordered_set<uint8_t> uniqStyles;
        double evalUsSum = 0.0, searchUsSum = 0.0, pruneSum = 0.0, costSum = 0.0;
        uint32_t searchSamples = 0u, prevSearchCount = 0u;
        float prevStep = 0.0f;
        float2 smoothedKb(0.0f, 0.0f);
        float simTime = 0.0f;

        for (uint32_t f = 0u; f < kFrames; ++f) {
            // Simulate realistic real-time Editor frame-time jitter (14ms..25ms)
            const float jitterDt = kDt * (0.85f + 0.65f * ((f * 37u) % 11u) / 10.0f);
            const float ft = simTime;
            simTime += jitterDt;

            // Keep camera behind the character to stress M5.5A Auto Turn-in-Place suppression!
            const float yawRad = rootWorldYawDeg_ * kDegToRad;
            hasGazeCameraWorldPos_ = true;
            gazeCameraWorldPos_ = float3(
                rootWorldPos_.x - std::sin(yawRad) * 2.5f,
                rootWorldPos_.y + 1.45f,
                rootWorldPos_.z - std::cos(yawRad) * 2.5f);

            // Erratic WASD tapping + diagonal edges + 180 flip + mid-stride Strafe toggle + idle dwell
            float2 rawKb(0.0f, 0.0f);
            bool strafe = false;
            CharacterMotionGait g = CharacterMotionGait::Walk;
            if (ft < 0.70f) {
                rawKb = float2(0.0f, 1.0f); // W
            } else if (ft < 1.15f) {
                rawKb = float2(0.707f, 0.707f); // W+D diagonal tap
            } else if (ft < 1.65f) {
                rawKb = float2(1.0f, 0.0f); // D
            } else if (ft < 2.25f) {
                rawKb = float2(0.0f, -1.0f); // S reversal
            } else if (ft < 3.10f) {
                // Mid-stride Strafe Lock-On toggle (must NOT wipe velocity or hard-snap!)
                rawKb = float2(-0.707f, 0.707f);
                strafe = true;
            } else if (ft < 4.20f) {
                rawKb = float2(0.0f, 1.0f); // Release Strafe -> Run forward
                g = CharacterMotionGait::Run;
            } else if (ft < 5.10f) {
                rawKb = float2(-1.0f, 0.0f); // Quick left cut at Run
                g = CharacterMotionGait::Run;
            } else if (ft < 5.95f) {
                rawKb = float2(0.0f, 0.0f); // Idle stop with camera behind character
                g = CharacterMotionGait::Idle;
            } else if (ft < 6.03f) {
                // Brief 80ms micro-tap & release from Idle (must either take 1 clean step or zero idle hover-slide!)
                rawKb = float2(0.0f, 1.0f);
                g = CharacterMotionGait::Walk;
            } else if (ft < 6.85f) {
                rawKb = float2(0.0f, 0.0f); // Release & settle back to Idle with camera behind character
                g = CharacterMotionGait::Idle;
            } else {
                rawKb = float2(0.35f, 0.93f); // Smooth restart walk
                g = CharacterMotionGait::Walk;
            }

            // Mirror Editor asymmetric keyboard filter + live ThirdPersonPlay <-> StrafeLockOn toggle
            const float rawMag = std::hypot(rawKb.x, rawKb.y);
            const float prevMag = std::hypot(smoothedKb.x, smoothedKb.y);
            const float kbTau = (rawMag > 0.05f && prevMag > 0.25f) ? 0.065f : 0.025f;
            const float kbAlpha = 1.0f - std::exp(-jitterDt / kbTau);
            smoothedKb = smoothedKb + (rawKb - smoothedKb) * kbAlpha;
            controls_.motionControlMode = strafe
                ? CharacterMotionControlMode::StrafeLockOn
                : CharacterMotionControlMode::ThirdPersonPlay;
            setMotionControlLiveInput(smoothedKb, 0.0f, strafe, g, false);

            bool changed = false;
            const auto t0 = std::chrono::steady_clock::now();
            evaluatePose(jitterDt, changed);
            const auto t1 = std::chrono::steady_clock::now();
            evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

            const MotionMatchingTelemetry mt = liveMotionMatchingTelemetry();
            if (mt.searchCount > prevSearchCount) {
                searchUsSum += mt.lastSearchUs;
                pruneSum += mt.lastPrunedPct;
                costSum += mt.lastMatchCost;
                ++searchSamples;
                prevSearchCount = mt.searchCount;
            }
            if (!mt.activeClipName.empty()) {
                uniqClips.insert(mt.activeClipName);
                uniqDirs.insert(extractDirBucket(mt.activeClipName));
            }
            uint8_t curStyle = 0u;
            if (motionDb_ && mt.activeClipIndex < motionDb_->clipCount()) {
                curStyle = motionDb_->clips()[mt.activeClipIndex].styleId;
                uniqStyles.insert(curStyle);
            }

            const float stepDeg = lastMaxBoneStepDeg_;
            const float accelDeg = (f > 1u) ? std::abs(stepDeg - prevStep) : 0.0f;
            prevStep = stepDeg;

            auto& fs = m.frames[f];
            fs.timeSec = ft;
            fs.posX = rootWorldPos_.x;
            fs.posY = rootWorldPos_.y;
            fs.posZ = rootWorldPos_.z;
            fs.rootYawDeg = rootWorldYawDeg_;
            fs.simSpeedMps = std::hypot(simBone_.worldVel.x, simBone_.worldVel.z);
            fs.simToRootLagMm = motionLastSimRootLagMm_;
            fs.matchCost = mt.lastMatchCost;
            fs.searchUs = mt.lastSearchUs;
            fs.prunedPct = mt.lastPrunedPct;
            fs.maxBoneStepDeg = stepDeg;
            fs.footSlideMm = sampleLockedFootSlideMm();
            fs.leanPitchDeg = inertialPitchRad_ * kRadToDeg;
            fs.bankRollDeg = inertialBankRad_ * kRadToDeg;
            fs.activeClipId = mt.activeClipIndex;
            fs.styleId = curStyle;
            fs.gait = static_cast<uint8_t>(simBone_.activeGait);

            if (f > 1u) {
                m.maxBoneStepDeg = std::max(m.maxBoneStepDeg, stepDeg);
                m.peakAccelDeg = std::max(m.peakAccelDeg, accelDeg);
            }
            m.maxSimToRootLagMm = std::max(m.maxSimToRootLagMm, fs.simToRootLagMm);
            m.maxSpeedMps = std::max(m.maxSpeedMps, fs.simSpeedMps);
            m.totalFootSlideMm += fs.footSlideMm;
        }
        const MotionMatchingTelemetry endMt = liveMotionMatchingTelemetry();
        m.durationSec = simTime;
        m.uniqueClipsMatched = static_cast<uint32_t>(uniqClips.size());
        m.uniqueDirectionsMatched = static_cast<uint32_t>(uniqDirs.size());
        m.uniqueStylesMatched = static_cast<uint32_t>(uniqStyles.size());
        m.clipSwitches = endMt.clipSwitchCount;
        m.deadBlendCuts = ozzRuntime_.deadBlendStatus().cutCount;
        m.turnInPlaceTriggers = turnInPlaceTriggerCount_;
        m.meanMatchCost = searchSamples > 0u ? static_cast<float>(costSum / searchSamples) : 0.0f;
        m.meanSearchUs = searchSamples > 0u ? static_cast<float>(searchUsSum / searchSamples) : 0.0f;
        m.meanPrunedPct = searchSamples > 0u ? static_cast<float>(pruneSum / searchSamples) : 0.0f;
        m.totalDistanceM = rootTotalDistanceMeters_;
        m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(kFrames));
        m.matchedClipNames.assign(uniqClips.begin(), uniqClips.end());
        std::sort(m.matchedClipNames.begin(), m.matchedClipNames.end());
        results.push_back(std::move(m));

        hasGazeCameraWorldPos_ = savedHasGazeCam;
        gazeCameraWorldPos_ = savedGazeCam;
        turnInPlaceTriggerCount_ = savedTipCount;
        turnInPlaceActive_ = false;
        turnInPlaceDwellSec_ = 0.0f;
        turnInPlaceCooldownSec_ = 0.0f;
    }

    // Restore full live state cleanly
    controls_ = savedControls;
    syncMotionSynthesisBackendFromControls();
    animTimeSeconds_ = savedAnimTime;
    clipTimeSeconds_ = savedClipTime;
    smTimelineTimeSec_ = savedSmTimelineTime;
    smTimelineLoopCount_ = savedSmLoopCount;
    smHeadingYawDeg_ = savedSmHeading;
    smCurrent_ = savedSmCurrent;
    smOutgoing_ = savedSmOutgoing;
    smHasOutgoing_ = savedSmHasOutgoing;
    smBlendActive_ = savedSmBlendActive;
    smBlendElapsedSec_ = savedSmBlendElapsed;
    smBlendDurationSec_ = savedSmBlendDur;
    rootWorldPos_ = savedRootPos;
    rootWorldVel_ = savedRootVel;
    rootWorldYawDeg_ = savedRootYaw;
    rootSmoothedSpeedMps_ = savedRootSpeed;
    rootTotalDistanceMeters_ = savedRootDist;
    runwayPhase_ = savedRunwayPhase;
    runwayPhaseElapsedSec_ = savedRunwayElapsed;
    runwayLapCount_ = savedRunwayLaps;
    rootPathPhaseLabel_ = savedPathLabel;
    hasGazeCameraWorldPos_ = savedHasGazeCam;
    gazeCameraWorldPos_ = savedGazeCam;
    clearMotionControlLiveInput();
    simBone_.reset(rootWorldPos_, rootWorldYawDeg_ * kDegToRad);
    ozzRuntime_.resetDeadBlend();
    footLockResetPending_ = true;
    smpResetPending_ = true;
    softBodyResetPending_ = true;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
    bool dummyChanged = false;
    evaluatePose(0.0f, dummyChanged);
    return results;
}

std::vector<CharacterRigSubsystem::MotionMatchingAuditCaseMetrics> CharacterRigSubsystem::runM63LearnedVsClassicAudit()
{
    std::vector<MotionMatchingAuditCaseMetrics> results;
    if (!rigLoaded_ || !ozzRuntime_.isReady() || !hasLearnedMotionMatchingModel() || !motionCoreBonesResolved_) {
        return results;
    }

    const CharacterRigRuntimeControls savedControls = controls_;
    const float savedAnimTime = animTimeSeconds_;
    const float savedClipTime = clipTimeSeconds_;
    const float savedSmTimelineTime = smTimelineTimeSec_;
    const uint32_t savedSmLoopCount = smTimelineLoopCount_;
    const float savedSmHeading = smHeadingYawDeg_;
    const StateMachineSlot savedSmCurrent = smCurrent_;
    const StateMachineSlot savedSmOutgoing = smOutgoing_;
    const bool savedSmHasOutgoing = smHasOutgoing_;
    const bool savedSmBlendActive = smBlendActive_;
    const float savedSmBlendElapsed = smBlendElapsedSec_;
    const float savedSmBlendDur = smBlendDurationSec_;
    const float3 savedRootPos = rootWorldPos_;
    const float3 savedRootVel = rootWorldVel_;
    const float savedRootYaw = rootWorldYawDeg_;
    const float savedRootSpeed = rootSmoothedSpeedMps_;
    const float savedRootDist = rootTotalDistanceMeters_;
    const auto savedRunwayPhase = runwayPhase_;
    const float savedRunwayElapsed = runwayPhaseElapsedSec_;
    const uint32_t savedRunwayLaps = runwayLapCount_;
    const std::string savedPathLabel = rootPathPhaseLabel_;
    const bool savedHasGazeCam = hasGazeCameraWorldPos_;
    const float3 savedGazeCam = gazeCameraWorldPos_;
    const uint32_t savedTipCount = turnInPlaceTriggerCount_;

    if (motionDb_ && motionDb_->isLoaded()) {
        for (uint32_t ci = 0u; ci < motionDb_->clipCount(); ++ci) {
            (void)resolveMotionDbClip(ci);
        }
    }

    constexpr float kDt = 1.0f / 60.0f;
    auto initAuditControls = [&](CharacterMotionBackendKind backendKind) {
        controls_ = savedControls;
        controls_.enabled = true;
        controls_.posePreset = CharacterPosePreset::AnimationStateMachine;
        controls_.animTimelinePreset = CharacterAnimTimelinePreset::Off;
        controls_.clipPlaying = true;
        controls_.clipLoop = true;
        controls_.clipPlaybackSpeed = 1.0f;
        controls_.clipFloorContactIk = true;
        controls_.legIkEnabled = true;
        controls_.animApplyTurnRootYaw = true;
        controls_.ozzAnimationEnabled = true;
        controls_.ozzPartialMask = CharacterOzzPartialMask::Off;
        controls_.ozzAdditiveLayerEnabled = false;
        controls_.ozzTwoBoneIkEnabled = true;
        controls_.ozzAimIkEnabled = true;
        controls_.ozzFootLockEnabled = true;
        controls_.ozzFootAnkleAlignEnabled = true;
        controls_.ozzFootLockWeight = 1.0f;
        controls_.ozzFootAnkleAlignStrength = 0.88f;
        controls_.rootMotionMode = CharacterRootMotionMode::InPlace;
        controls_.rootMotionSpeedScale = 1.0f;
        controls_.terrainAdaptationEnabled = false;
        controls_.terrainMode = CharacterTerrainMode::FlatFloor;
        controls_.terrainNormalAlignStrength = 0.92f;
        controls_.terrainMaxSlopeDeg = 32.0f;
        controls_.terrainMaxPelvisDropM = 0.16f;
        controls_.handIkEnabled = true;
        controls_.handrailContactEnabled = false;
        controls_.handrailContactWeight = 1.0f;
        controls_.handheldPropPreset = CharacterHandheldPropPreset::None;
        controls_.worldReachEnabled = false;
        controls_.propInteractMode = CharacterPropInteractMode::Off;
        controls_.inertialPostureEnabled = true;
        controls_.inertialPostureStrength = 1.0f;
        controls_.strideWarpingEnabled = true;
        controls_.orientationWarpingEnabled = true;
        controls_.turnInPlaceEnabled = false;
        controls_.deadBlendingEnabled = true;
        controls_.deadBlendHalflifeSec = 0.11f;
        controls_.deadBlendDurationSec = 0.24f;
        controls_.motionBackendKind = backendKind;
        controls_.motionMatchingStyle = CharacterMotionStyle::Runway;
        controls_.motionMatchingTrajectoryWeight = 1.35f;
        controls_.motionMatchingPoseWeight = 1.00f;
        controls_.motionMatchingContinuationBias = 0.32f;
        controls_.motionMatchingSearchIntervalSec = 0.10f;
        controls_.motionMatchingAllowDodge = false;
        controls_.lmmStyleMorphEnabled = false;
        controls_.lmmStyleWeights = {0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
        controls_.lmmManifoldAnchorRate = 0.14f;
        controls_.motionControlPosHalflifeSec = 0.22f;
        controls_.motionControlRotHalflifeSec = 0.16f;
        controls_.motionControlRootClampM = 0.14f;
        controls_.motionControlStageBoundsClamp = false;
        controls_.smpPhysicsEnabled = false;
        controls_.softBodyEnabled = false;
        controls_.fixedTimeSeconds = -1.0f;
        controls_.fixedStepDeltaSeconds = kDt;
    };
    auto sampleLockedFootSlideMm = [&]() -> float {
        float lockedSlip = 0.0f;
        for (size_t s = 0u; s < 2u; ++s) {
            if (footLock_[s].locked && footLock_[s].lockWeight > 0.75f) {
                lockedSlip = std::max(lockedSlip, footLock_[s].lastSlideMm);
            }
        }
        return lockedSlip;
    };

    const bool hasClassicDb = (motionDb_ && motionDb_->isLoaded());
    std::vector<CharacterMotionBackendKind> backendsToRun;
    if (hasClassicDb) {
        backendsToRun.push_back(CharacterMotionBackendKind::ClassicMotionMatching);
    }
    backendsToRun.push_back(CharacterMotionBackendKind::LearnedMotionMatching);

    enum class AuditScenario : uint8_t {
        Fig8Turning = 0,
        Strafe8Way = 1,
        StyleMorph5Way = 2,
        RampStairsRail = 3,
        LiveWasdStress = 4,
    };
    struct ScenarioSpec {
        AuditScenario id;
        const char* baseName;
        uint32_t frames;
    };
    const std::array<ScenarioSpec, 5> scenarios = {{
        {AuditScenario::Fig8Turning,    "01_Fig8_ContinuousTurning",  480u},
        {AuditScenario::Strafe8Way,     "02_Strafe8Way_LockOn",       480u},
        {AuditScenario::StyleMorph5Way, "03_StyleMorph_5Way",         480u},
        {AuditScenario::RampStairsRail, "04_RampStairs_Handrail",     480u},
        {AuditScenario::LiveWasdStress, "05_LiveWASD_TwitchStress",   480u},
    }};

    for (const auto& sc : scenarios) {
        for (const auto bk : backendsToRun) {
            const bool isLmm = (bk == CharacterMotionBackendKind::LearnedMotionMatching);
            initAuditControls(bk);
            if (sc.id == AuditScenario::Strafe8Way) {
                controls_.motionMatchingStyle = CharacterMotionStyle::SQ8Way;
            } else if (sc.id == AuditScenario::RampStairsRail) {
                controls_.terrainAdaptationEnabled = true;
                controls_.terrainMode = CharacterTerrainMode::AutoScene;
                controls_.handrailContactEnabled = true;
                controls_.motionControlStageBoundsClamp = true;
            } else if (sc.id == AuditScenario::LiveWasdStress) {
                controls_.turnInPlaceEnabled = true;
                turnInPlaceTriggerCount_ = 0u;
                turnInPlaceActive_ = false;
                turnInPlaceDwellSec_ = 0.0f;
                turnInPlaceCooldownSec_ = 0.0f;
            }

            (void)selectMotionSynthesisBackendKind(bk, true);
            const CharacterMotionControlMode initMode =
                (sc.id == AuditScenario::Fig8Turning)
                    ? CharacterMotionControlMode::AutoTrajectoryDemo
                    : (sc.id == AuditScenario::Strafe8Way
                        ? CharacterMotionControlMode::StrafeLockOn
                        : CharacterMotionControlMode::ThirdPersonPlay);
            setMotionControlMode(initMode, true);
            if (sc.id == AuditScenario::RampStairsRail) {
                setRootWorldPose(float3(-0.02f, 0.0f, -2.25f), 0.0f, true);
            } else {
                setRootWorldPose(float3(0.0f, 0.0f, 0.0f), 0.0f, true);
            }
            ozzRuntime_.resetDeadBlend();
            resetHistoryNextFrame_ = false;

            MotionMatchingAuditCaseMetrics m{};
            m.label = std::string(sc.baseName) + (isLmm ? "_LMM" : "_ClassicMM");
            m.backendName = motionSynthesisBackendName();
            m.frameCount = sc.frames;
            m.durationSec = static_cast<float>(sc.frames) * kDt;
            m.frames.resize(sc.frames);

            double evalUsSum = 0.0, searchUsSum = 0.0, pruneSum = 0.0, costSum = 0.0;
            double decompUsSum = 0.0, stepUsSum = 0.0, projUsSum = 0.0;
            uint32_t searchSamples = 0u, prevSearchCount = 0u;
            uint32_t projSamples = 0u, prevProjCount = 0u;
            uint32_t railFrames = 0u;
            float prevStep = 0.0f;
            float2 smoothedKb(0.0f, 0.0f);
            float simTime = 0.0f;

            for (uint32_t f = 0u; f < sc.frames; ++f) {
                float stepDt = kDt;
                if (sc.id == AuditScenario::LiveWasdStress) {
                    stepDt = kDt * (0.85f + 0.65f * ((f * 37u) % 11u) / 10.0f);
                }
                const float ft = simTime;
                simTime += stepDt;

                if (sc.id == AuditScenario::Strafe8Way) {
                    const uint32_t dirBucket = std::min<uint32_t>(7u, f / 60u);
                    const float ang = static_cast<float>(dirBucket) * (0.25f * kPi);
                    const CharacterMotionGait g = ((dirBucket & 1u) == 0u)
                        ? CharacterMotionGait::Walk : CharacterMotionGait::Run;
                    setMotionControlLiveInput(float2(std::sin(ang), std::cos(ang)), 0.0f, true, g, true);
                } else if (sc.id == AuditScenario::StyleMorph5Way) {
                    // Continuous 5-style sweep across Runway -> Goetia -> Vanargand -> Leviathan -> SQ!
                    const float u = std::clamp(ft / 8.0f, 0.0f, 0.9999f);
                    static constexpr std::array<uint32_t, 5> kOrder = {1u, 2u, 3u, 4u, 0u};
                    const float segF = u * 4.0f;
                    const uint32_t s0 = std::min<uint32_t>(3u, static_cast<uint32_t>(segF));
                    const float frac = segF - static_cast<float>(s0);
                    if (isLmm) {
                        controls_.lmmStyleMorphEnabled = true;
                        controls_.lmmStyleWeights.fill(0.0f);
                        controls_.lmmStyleWeights[kOrder[s0]] = 1.0f - frac;
                        controls_.lmmStyleWeights[kOrder[s0 + 1u]] = frac;
                    } else {
                        const uint32_t pick = kOrder[frac < 0.5f ? s0 : (s0 + 1u)];
                        controls_.motionMatchingStyle = static_cast<CharacterMotionStyle>(pick + 1u);
                    }
                    const CharacterMotionGait g = (ft > 2.4f && ft < 5.6f)
                        ? CharacterMotionGait::Run : CharacterMotionGait::Walk;
                    const float ang = 0.45f * std::sin(ft * 0.9f);
                    setMotionControlLiveInput(float2(std::sin(ang), std::cos(ang)), 0.0f, false, g, true);
                } else if (sc.id == AuditScenario::RampStairsRail) {
                    if (ft < 2.3f) {
                        setMotionControlLiveInput(float2(0.0f, 1.0f), 0.0f, false, CharacterMotionGait::Walk, true);
                    } else if (ft < 3.0f) {
                        setMotionControlLiveInput(float2(0.0f, 0.0f), 0.0f, false, CharacterMotionGait::Idle, true);
                    } else if (ft < 4.5f) {
                        setMotionControlLiveInput(float2(0.0f, -1.0f), 180.0f, false, CharacterMotionGait::Run, true);
                    } else if (ft < 7.8f) {
                        setMotionControlLiveInput(float2(0.0f, -0.95f), 180.0f, false, CharacterMotionGait::Walk, true);
                    } else {
                        setMotionControlLiveInput(float2(0.0f, 0.0f), 180.0f, false, CharacterMotionGait::Idle, true);
                    }
                } else if (sc.id == AuditScenario::LiveWasdStress) {
                    const float yawRad = rootWorldYawDeg_ * kDegToRad;
                    hasGazeCameraWorldPos_ = true;
                    gazeCameraWorldPos_ = float3(
                        rootWorldPos_.x - std::sin(yawRad) * 2.5f,
                        rootWorldPos_.y + 1.45f,
                        rootWorldPos_.z - std::cos(yawRad) * 2.5f);
                    float2 rawKb(0.0f, 0.0f);
                    bool strafe = false;
                    CharacterMotionGait g = CharacterMotionGait::Walk;
                    if (ft < 0.70f) { rawKb = float2(0.0f, 1.0f); }
                    else if (ft < 1.15f) { rawKb = float2(0.707f, 0.707f); }
                    else if (ft < 1.65f) { rawKb = float2(1.0f, 0.0f); }
                    else if (ft < 2.25f) { rawKb = float2(0.0f, -1.0f); }
                    else if (ft < 3.10f) { rawKb = float2(-0.707f, 0.707f); strafe = true; }
                    else if (ft < 4.20f) { rawKb = float2(0.0f, 1.0f); g = CharacterMotionGait::Run; }
                    else if (ft < 5.10f) { rawKb = float2(-1.0f, 0.0f); g = CharacterMotionGait::Run; }
                    else if (ft < 5.95f) { rawKb = float2(0.0f, 0.0f); g = CharacterMotionGait::Idle; }
                    else if (ft < 6.03f) { rawKb = float2(0.0f, 1.0f); g = CharacterMotionGait::Walk; }
                    else if (ft < 6.85f) { rawKb = float2(0.0f, 0.0f); g = CharacterMotionGait::Idle; }
                    else { rawKb = float2(0.35f, 0.93f); g = CharacterMotionGait::Walk; }
                    const float rawMag = std::hypot(rawKb.x, rawKb.y);
                    const float prevMag = std::hypot(smoothedKb.x, smoothedKb.y);
                    const float kbTau = (rawMag > 0.05f && prevMag > 0.25f) ? 0.065f : 0.025f;
                    const float kbAlpha = 1.0f - std::exp(-stepDt / kbTau);
                    smoothedKb = smoothedKb + (rawKb - smoothedKb) * kbAlpha;
                    controls_.motionControlMode = strafe
                        ? CharacterMotionControlMode::StrafeLockOn
                        : CharacterMotionControlMode::ThirdPersonPlay;
                    setMotionControlLiveInput(smoothedKb, 0.0f, strafe, g, false);
                }

                bool changed = false;
                const auto t0 = std::chrono::steady_clock::now();
                evaluatePose(stepDt, changed);
                const auto t1 = std::chrono::steady_clock::now();
                evalUsSum += std::chrono::duration<double, std::micro>(t1 - t0).count();

                if (isLmm) {
                    const LearnedMotionMatchingTelemetry lt = liveLearnedMotionMatchingTelemetry();
                    decompUsSum += lt.lastDecompUs;
                    stepUsSum += lt.lastStepperUs;
                    if (lt.projectionCount > prevProjCount) {
                        projUsSum += lt.lastProjectorUs;
                        costSum += motionLastBackendCost_;
                        ++projSamples;
                        prevProjCount = lt.projectionCount;
                    }
                } else {
                    const MotionMatchingTelemetry mt = liveMotionMatchingTelemetry();
                    if (mt.searchCount > prevSearchCount) {
                        searchUsSum += mt.lastSearchUs;
                        pruneSum += mt.lastPrunedPct;
                        costSum += mt.lastMatchCost;
                        ++searchSamples;
                        prevSearchCount = mt.searchCount;
                    }
                }
                if (handrailLastActive_) { ++railFrames; }

                const float stepDeg = lastMaxBoneStepDeg_;
                const float accelDeg = (f > 2u) ? std::abs(stepDeg - prevStep) : 0.0f;
                prevStep = stepDeg;

                auto& fs = m.frames[f];
                fs.timeSec = ft;
                fs.posX = rootWorldPos_.x;
                fs.posY = rootWorldPos_.y;
                fs.posZ = rootWorldPos_.z;
                fs.rootYawDeg = rootWorldYawDeg_;
                fs.simSpeedMps = std::hypot(simBone_.worldVel.x, simBone_.worldVel.z);
                fs.simToRootLagMm = motionLastSimRootLagMm_;
                fs.matchCost = motionLastBackendCost_;
                fs.searchUs = motionLastSearchUs_;
                fs.prunedPct = motionLastPrunedPct_;
                fs.maxBoneStepDeg = stepDeg;
                fs.footSlideMm = sampleLockedFootSlideMm();
                fs.leanPitchDeg = inertialPitchRad_ * kRadToDeg;
                fs.bankRollDeg = inertialBankRad_ * kRadToDeg;
                fs.handrailSide = handrailLastActive_ ? handrailLastSide_ : -1;
                fs.gait = static_cast<uint8_t>(simBone_.activeGait);

                if (f > 1u) {
                    m.maxBoneStepDeg = std::max(m.maxBoneStepDeg, stepDeg);
                    m.peakAccelDeg = std::max(m.peakAccelDeg, accelDeg);
                }
                m.maxSimToRootLagMm = std::max(m.maxSimToRootLagMm, fs.simToRootLagMm);
                m.maxSpeedMps = std::max(m.maxSpeedMps, fs.simSpeedMps);
                m.totalFootSlideMm += fs.footSlideMm;
                m.maxFootErrMm = std::max(m.maxFootErrMm, terrainLastMaxFootErrMm_);
            }

            m.durationSec = simTime;
            m.deadBlendCuts = ozzRuntime_.deadBlendStatus().cutCount;
            m.totalDistanceM = rootTotalDistanceMeters_;
            m.handrailActiveDutyPct = 100.0f * static_cast<float>(railFrames) / static_cast<float>(sc.frames);
            m.meanEvalUs = static_cast<float>(evalUsSum / static_cast<double>(sc.frames));
            if (isLmm) {
                const LearnedMotionMatchingTelemetry endLt = liveLearnedMotionMatchingTelemetry();
                m.clipSwitches = endLt.deadBlendCutCount;
                m.lmmProjectionCount = endLt.projectionCount;
                m.lmmMeanDecompUs = static_cast<float>(decompUsSum / static_cast<double>(sc.frames));
                m.lmmMeanStepperUs = static_cast<float>(stepUsSum / static_cast<double>(sc.frames));
                m.lmmMeanProjectorUs = projSamples > 0u ? static_cast<float>(projUsSum / projSamples) : 0.0f;
                m.meanSearchUs = m.lmmMeanProjectorUs;
                m.meanPrunedPct = 100.0f;
                m.meanMatchCost = projSamples > 0u ? static_cast<float>(costSum / projSamples) : 0.0f;
            } else {
                const MotionMatchingTelemetry endMt = liveMotionMatchingTelemetry();
                m.clipSwitches = endMt.clipSwitchCount;
                m.meanMatchCost = searchSamples > 0u ? static_cast<float>(costSum / searchSamples) : 0.0f;
                m.meanSearchUs = searchSamples > 0u ? static_cast<float>(searchUsSum / searchSamples) : 0.0f;
                m.meanPrunedPct = searchSamples > 0u ? static_cast<float>(pruneSum / searchSamples) : 0.0f;
            }
            if (sc.id == AuditScenario::LiveWasdStress) {
                m.turnInPlaceTriggers = turnInPlaceTriggerCount_;
                hasGazeCameraWorldPos_ = savedHasGazeCam;
                gazeCameraWorldPos_ = savedGazeCam;
                turnInPlaceTriggerCount_ = savedTipCount;
            }
            results.push_back(std::move(m));
        }
    }

    // Restore full live state cleanly
    controls_ = savedControls;
    syncMotionSynthesisBackendFromControls();
    animTimeSeconds_ = savedAnimTime;
    clipTimeSeconds_ = savedClipTime;
    smTimelineTimeSec_ = savedSmTimelineTime;
    smTimelineLoopCount_ = savedSmLoopCount;
    smHeadingYawDeg_ = savedSmHeading;
    smCurrent_ = savedSmCurrent;
    smOutgoing_ = savedSmOutgoing;
    smHasOutgoing_ = savedSmHasOutgoing;
    smBlendActive_ = savedSmBlendActive;
    smBlendElapsedSec_ = savedSmBlendElapsed;
    smBlendDurationSec_ = savedSmBlendDur;
    rootWorldPos_ = savedRootPos;
    rootWorldVel_ = savedRootVel;
    rootWorldYawDeg_ = savedRootYaw;
    rootSmoothedSpeedMps_ = savedRootSpeed;
    rootTotalDistanceMeters_ = savedRootDist;
    runwayPhase_ = savedRunwayPhase;
    runwayPhaseElapsedSec_ = savedRunwayElapsed;
    runwayLapCount_ = savedRunwayLaps;
    rootPathPhaseLabel_ = savedPathLabel;
    hasGazeCameraWorldPos_ = savedHasGazeCam;
    gazeCameraWorldPos_ = savedGazeCam;
    turnInPlaceTriggerCount_ = savedTipCount;
    clearMotionControlLiveInput();
    simBone_.reset(rootWorldPos_, rootWorldYawDeg_ * kDegToRad);
    ozzRuntime_.resetDeadBlend();
    footLockResetPending_ = true;
    smpResetPending_ = true;
    softBodyResetPending_ = true;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
    bool dummyChanged = false;
    evaluatePose(0.0f, dummyChanged);
    return results;
}

std::filesystem::path CharacterRigSubsystem::locateRigManifest(const scene::Scene& scene)
{
    auto tryDirStem = [](const std::filesystem::path& dir, const std::string& stem) -> std::filesystem::path {
        if (dir.empty() || stem.empty()) {
            return {};
        }
        std::filesystem::path candidate = dir / io::pathFromUtf8(stem + ".mcrig.json");
        std::error_code ec;
        if (std::filesystem::is_regular_file(candidate, ec)) {
            return candidate;
        }
        return {};
    };

    auto tryDirStemWithSuffixFallback = [&](const std::filesystem::path& searchDir, const std::string& fullStem) -> std::filesystem::path {
        if (auto p = tryDirStem(searchDir, fullStem); !p.empty()) {
            return p;
        }
        // Allow stage/environment scene variants (e.g. AnnieFullBody_FawniaPBR_RunwayStage)
        // to automatically bind the base character's .mcrig.json without duplicating manifests.
        std::string cur = fullStem;
        while (true) {
            const size_t pos = cur.rfind('_');
            if (pos == std::string::npos || pos < 4u) {
                break;
            }
            cur.resize(pos);
            if (auto p = tryDirStem(searchDir, cur); !p.empty()) {
                return p;
            }
        }
        return {};
    };

    const std::filesystem::path& sceneFile = scene.filename();
    if (sceneFile.empty()) {
        return {};
    }
    const std::string name = io::pathUtf8(sceneFile.filename());
    const std::filesystem::path dir = sceneFile.parent_path();
    static constexpr std::string_view kMetallicSceneSuffix = ".metallic_scene.json";
    if (name.size() > kMetallicSceneSuffix.size() && name.ends_with(kMetallicSceneSuffix)) {
        const std::string stem = name.substr(0, name.size() - kMetallicSceneSuffix.size());
        if (auto p = tryDirStemWithSuffixFallback(dir, stem); !p.empty()) {
            return p;
        }
    }
    const std::string stem = io::pathUtf8(sceneFile.stem());
    if (auto p = tryDirStemWithSuffixFallback(dir, stem); !p.empty()) {
        return p;
    }
    // Single-source v3 scenes store character GLB in <LocalCharacters>/<Char>/<Char>.glb
    // while the .mcrig.json sits beside the .metallic_scene.json in <LocalCharacters>/.
    if (dir.has_parent_path()) {
        if (auto p = tryDirStemWithSuffixFallback(dir.parent_path(), stem); !p.empty()) {
            return p;
        }
    }
    return {};
}

int32_t CharacterRigSubsystem::findBone(std::string_view name) const
{
    for (const auto& b : bones_) {
        if (b.name == name) {
            return static_cast<int32_t>(b.index);
        }
    }
    for (const auto& b : bones_) {
        if (b.name.starts_with(name)) {
            return static_cast<int32_t>(b.index);
        }
    }
    return -1;
}

bool CharacterRigSubsystem::loadRigManifest(
    const scene::Scene& scene,
    const std::filesystem::path& rigPath,
    std::string& error)
{
    clearRigData();

    std::ifstream rigIn(rigPath);
    if (!rigIn.good()) {
        error = "Failed to open rig manifest: " + rigPath.string();
        return false;
    }
    nlohmann::json rigJson;
    try {
        rigIn >> rigJson;
    } catch (const std::exception& e) {
        error = std::string("Invalid JSON in rig manifest: ") + e.what();
        return false;
    }
    if (rigJson.value("schema", std::string{}) != "Metallic.CharacterRig") {
        error = "Unexpected rig manifest schema in " + rigPath.string();
        return false;
    }

    const std::filesystem::path rigDir = rigPath.parent_path();
    const std::string mccharRel = rigJson.value("mcchar", std::string{});
    const std::filesystem::path mccharPath = std::filesystem::path(mccharRel).is_absolute()
        ? std::filesystem::path(mccharRel)
        : (rigDir / mccharRel);

    std::ifstream mcIn(mccharPath);
    if (!mcIn.good()) {
        error = "Failed to open mcchar package: " + mccharPath.string();
        return false;
    }
    nlohmann::json mcJson;
    try {
        mcIn >> mcJson;
    } catch (const std::exception& e) {
        error = std::string("Invalid JSON in mcchar: ") + e.what();
        return false;
    }

    const std::filesystem::path mcDir = mccharPath.parent_path();
    const std::filesystem::path baseSkinBinPath = mcDir / mcJson.value("skinBinaryFile", std::string{});
    std::vector<uint8_t> baseSkinBytes;
    if (!readFileBytes(baseSkinBinPath, baseSkinBytes)) {
        error = "Failed to read base skin binary: " + baseSkinBinPath.string();
        return false;
    }

    // 1. Parse XPMSSE base skeleton (260 bones) + IBMs from baseSkinBytes
    const auto& skelJson = mcJson.at("skeleton");
    const uint32_t xpmsseCount = skelJson.value("boneCount", 0u);
    const auto& ibmDesc = skelJson.at("inverseBindMatrices");
    const size_t ibmOffset = ibmDesc.value("byteOffset", size_t{0});
    const size_t ibmBytes = ibmDesc.value("byteLength", size_t{0});
    if (xpmsseCount == 0u || ibmOffset + ibmBytes > baseSkinBytes.size() ||
        ibmBytes < size_t(xpmsseCount) * 16u * sizeof(float)) {
        error = "Invalid skeleton IBM buffer range in " + baseSkinBinPath.string();
        return false;
    }

    const auto& jsonBones = skelJson.at("bones");
    const uint32_t customCount = rigJson.value("customBoneCount", 0u);
    bones_.resize(xpmsseCount + customCount);

    for (const auto& jb : jsonBones) {
        const uint32_t idx = jb.at("index").get<uint32_t>();
        if (idx >= xpmsseCount) { continue; }
        BoneDef& bd = bones_[idx];
        bd.index = idx;
        bd.parent = jb.value("parent", -1);
        bd.name = jb.value("name", std::string{});
        bd.category = jb.value("category", std::string{});
        if (!readRowMajorJsonMatrix(jb.at("restLocalMatrix"), bd.restLocal)) {
            bd.restLocal = float4x4::Identity();
        }
        bd.restTrs = animDecomposeMat4(bd.restLocal);
        const auto* ibmPtr = reinterpret_cast<const float*>(baseSkinBytes.data() + ibmOffset) + size_t(idx) * 16u;
        bd.invBind = fromRowMajor16(ibmPtr);
    }

    // 2. Append custom outfit SMP bones (indices xpmsseCount .. xpmsseCount + customCount - 1)
    if (rigJson.contains("customBones") && rigJson["customBones"].is_array()) {
        for (const auto& cb : rigJson["customBones"]) {
            const uint32_t idx = cb.at("index").get<uint32_t>();
            if (idx < xpmsseCount || idx >= bones_.size()) { continue; }
            BoneDef& bd = bones_[idx];
            bd.index = idx;
            bd.parent = cb.value("parent", -1);
            bd.name = cb.value("name", std::string{});
            bd.category = cb.value("category", std::string("CustomSMP"));
            if (!readRowMajorJsonMatrix(cb.at("restLocalMatrix"), bd.restLocal)) {
                bd.restLocal = float4x4::Identity();
            }
            bd.restTrs = animDecomposeMat4(bd.restLocal);
            if (!readRowMajorJsonMatrix(cb.at("invBindMatrix"), bd.invBind)) {
                bd.invBind = float4x4::Identity();
            }
        }
    }

    // Compute restWorld in topological order (parents always have lower index, run 2 passes to be safe)
    for (uint32_t i = 0; i < bones_.size(); ++i) {
        bones_[i].restWorld = bones_[i].restLocal;
    }
    for (int pass = 0; pass < 2; ++pass) {
        for (uint32_t i = 0; i < bones_.size(); ++i) {
            const int32_t p = bones_[i].parent;
            if (p >= 0 && static_cast<size_t>(p) < bones_.size()) {
                bones_[i].restWorld = bones_[p].restWorld * bones_[i].restLocal;
            } else {
                bones_[i].restWorld = bones_[i].restLocal;
            }
        }
    }

    // 3. Parse manifest high-heel metadata
    const std::string hhStr = rigJson.value("highHeelMode", std::string("Flat"));
    if (hhStr == "PrePosedBaked") {
        manifestHighHeelMode_ = HighHeelPostureMode::PrePosedBaked;
    } else if (hhStr == "ProceduralAnklePose") {
        manifestHighHeelMode_ = HighHeelPostureMode::ProceduralAnklePose;
    } else {
        manifestHighHeelMode_ = HighHeelPostureMode::Flat;
    }
    manifestHighHeelLiftMeters_ = rigJson.value("highHeelLiftMeters", 0.0f);

    // 4. Cache key XPMSSE bone indices
    bRoot_    = findBone("NPC Root [Root]");
    bCom_     = findBone("NPC COM [COM ]");
    bPelvis_  = findBone("NPC Pelvis [Pelv]");
    bSpine_   = findBone("NPC Spine [Spn0]");
    bSpine1_  = findBone("NPC Spine1 [Spn1]");
    bSpine2_  = findBone("NPC Spine2 [Spn2]");
    bNeck_    = findBone("NPC Neck [Neck]");
    bHead_    = findBone("NPC Head [Head]");
    bLClav_   = findBone("NPC L Clavicle [LClv]");
    bLUArm_   = findBone("NPC L UpperArm [LUar]");
    bLFArm_   = findBone("NPC L Forearm [LLar]");
    bLHand_   = findBone("NPC L Hand [LHnd]");
    bRClav_   = findBone("NPC R Clavicle [RClv]");
    bRUArm_   = findBone("NPC R UpperArm [RUar]");
    bRFArm_   = findBone("NPC R Forearm [RLar]");
    bRHand_   = findBone("NPC R Hand [RHnd]");
    bLFTwist1_ = findBone("NPC L ForearmTwist1 [LLt1]");
    bLFTwist2_ = findBone("NPC L ForearmTwist2 [LLt2]");
    bRFTwist1_ = findBone("NPC R ForearmTwist1 [RLt1]");
    bRFTwist2_ = findBone("NPC R ForearmTwist2 [RLt2]");
    // M5.4C Exact 5x3 articulated hand finger bones per side (0=Thumb..4=Pinky, 0=MCP..2=DIP)
    for (size_t s = 0u; s < 2u; ++s) {
        const char sideChar = (s == 0u) ? 'L' : 'R';
        for (size_t f = 0u; f < 5u; ++f) {
            for (size_t p = 0u; p < 3u; ++p) {
                char bn[48];
                std::snprintf(bn, sizeof(bn), "NPC %c Finger%u%u [%cF%u%u]",
                    sideChar, static_cast<unsigned>(f), static_cast<unsigned>(p),
                    sideChar, static_cast<unsigned>(f), static_cast<unsigned>(p));
                armFingerBones_[s][f][p] = findBone(bn);
            }
        }
    }
    bLThigh_  = findBone("NPC L Thigh [LThg]");
    bLCalf_   = findBone("NPC L Calf [LClf]");
    bLFoot_   = findBone("NPC L Foot [Lft ]");
    bLToe_    = findBone("NPC L Toe0 [LToe]");
    bRThigh_  = findBone("NPC R Thigh [RThg]");
    bRCalf_   = findBone("NPC R Calf [RClf]");
    bRFoot_   = findBone("NPC R Foot [Rft ]");
    bRToe_    = findBone("NPC R Toe0 [RToe]");
    bLButt_   = findBone("NPC L Butt");
    bRButt_   = findBone("NPC R Butt");
    bBelly_   = findBone("NPC Belly");

    // M6.1 Resolve canonical 24-bone XPMSSE locomotion core indices & restLocal TRS for IMotionSynthesisBackend
    motionCoreBonesResolved_ = true;
    for (size_t ci = 0u; ci < kMotionCoreBoneCount; ++ci) {
        const int32_t bi = findBone(kMotionCoreXpmsseBoneNames[ci]);
        motionCoreBoneIndices_[ci] = (bi >= 0 && static_cast<size_t>(bi) < bones_.size())
            ? static_cast<uint16_t>(bi)
            : uint16_t(0u);
        if (bi >= 0 && static_cast<size_t>(bi) < bones_.size()) {
            motionCoreRestTrs_[ci] = bones_[bi].restTrs;
        } else {
            motionCoreRestTrs_[ci] = AnimDecomposedTrs{};
            motionCoreBonesResolved_ = false;
        }
    }

    // Cache index/middle/ring/pinky finger bones (exclude thumb Finger00..02 from main curl)
    for (const auto& b : bones_) {
        if (b.name.starts_with("NPC L Finger") && !b.name.starts_with("NPC L Finger0")) {
            leftFingerBones_.push_back(static_cast<int32_t>(b.index));
        } else if (b.name.starts_with("NPC R Finger") && !b.name.starts_with("NPC R Finger0")) {
            rightFingerBones_.push_back(static_cast<int32_t>(b.index));
        }
    }

    // 5. Build (sourceId, meshName) -> renderPrimitiveIndex lookup from the live scene
    struct ScenePrimEntry {
        std::string sourceId;
        std::string primName;
        std::string nodeName;
        int32_t renderPrimitiveIndex = -1;
        uint64_t vertexCount = 0;
    };
    std::vector<ScenePrimEntry> scenePrims;
    scenePrims.reserve(scene.renderNodes().size());
    std::unordered_set<int32_t> seenPrims;
    for (const auto& rn : scene.renderNodes()) {
        if (rn.renderPrimitiveIndex < 0 ||
            static_cast<size_t>(rn.renderPrimitiveIndex) >= scene.renderPrimitives().size()) {
            continue;
        }
        if (!seenPrims.insert(rn.renderPrimitiveIndex).second) {
            continue;
        }
        ScenePrimEntry e;
        e.renderPrimitiveIndex = rn.renderPrimitiveIndex;
        const auto& rp = scene.renderPrimitives()[rn.renderPrimitiveIndex];
        e.primName = rp.name;
        e.vertexCount = rp.vertexCount;
        if (rn.nodeIndex >= 0 && static_cast<size_t>(rn.nodeIndex) < scene.nodes().size()) {
            e.nodeName = scene.nodes()[rn.nodeIndex].name;
            const auto obj = scene.objectForNode(rn.nodeIndex);
            if (const auto* sc = obj.tryGetComponent<scene::SourceNodeComponent>()) {
                e.sourceId = sc->sourceId;
            }
        }
        scenePrims.push_back(std::move(e));
    }

    // 6. Load per-source skinning weights & M2.2 lock-step sparse morphs
    std::unordered_map<std::string, uint32_t> sliderNameToIdx;
    if (rigJson.contains("morphSliders") && rigJson["morphSliders"].is_array() && !rigJson["morphSliders"].empty()) {
        for (const auto& sj : rigJson["morphSliders"]) {
            CharacterMorphSliderDesc d{};
            d.index = sj.value("index", static_cast<uint32_t>(morphSliders_.size()));
            d.name = sj.value("name", std::string{});
            d.group = sj.value("group", std::string("Body"));
            d.minValue = sj.value("min", -1.0f);
            d.maxValue = sj.value("max", 1.5f);
            if (!d.name.empty() && d.index < 256u) {
                sliderNameToIdx.emplace(d.name, d.index);
                morphSliders_.push_back(std::move(d));
            }
        }
    } else if (mcJson.contains("morphCatalog") && mcJson["morphCatalog"].is_object()) {
        // Fallback for v1 / bare-character .mcrig.json: expose curated 28 CBBE 3BA sliders from mcchar.json
        for (const auto& def : kDefaultCuratedMorphs) {
            CharacterMorphSliderDesc d{};
            d.index = static_cast<uint32_t>(morphSliders_.size());
            d.name = def.name;
            d.group = def.group;
            sliderNameToIdx.emplace(d.name, d.index);
            morphSliders_.push_back(std::move(d));
        }
    }

    // M3.1 Auto-register curated Skyrim Head/Mouth facial expression sliders whenever mcchar.json has head/mouth morphCatalog
    facialSliderCount_ = 0u;
    if (mcJson.contains("morphCatalog") && mcJson["morphCatalog"].is_object() &&
        (mcJson["morphCatalog"].contains("head") || mcJson["morphCatalog"].contains("mouth"))) {
        for (const auto& def : kCuratedFacialMorphs) {
            if (sliderNameToIdx.contains(def.name) || morphSliders_.size() >= 256u) {
                continue;
            }
            CharacterMorphSliderDesc d{};
            d.index = static_cast<uint32_t>(morphSliders_.size());
            d.name = def.name;
            d.group = def.group;
            d.minValue = 0.0f;
            d.maxValue = 1.2f;
            sliderNameToIdx.emplace(d.name, d.index);
            morphSliders_.push_back(std::move(d));
            ++facialSliderCount_;
        }
    }
    morphWeights_.assign(morphSliders_.size(), 0.0f);
    effectiveMorphWeights_.assign(morphSliders_.size(), 0.0f);
    auto findSliderIdx = [&](std::string_view nm) -> int32_t {
        auto it = sliderNameToIdx.find(std::string(nm));
        return (it != sliderNameToIdx.end()) ? static_cast<int32_t>(it->second) : -1;
    };
    mBlinkL_       = findSliderIdx("BlinkLeft");
    mBlinkR_       = findSliderIdx("BlinkRight");
    mLookUp_       = findSliderIdx("LookUp");
    mLookDown_     = findSliderIdx("LookDown");
    mSquintL_      = findSliderIdx("SquintLeft");
    mSquintR_      = findSliderIdx("SquintRight");
    mBrowUpL_      = findSliderIdx("BrowUpLeft");
    mBrowUpR_      = findSliderIdx("BrowUpRight");
    mBrowDownL_    = findSliderIdx("BrowDownLeft");
    mBrowDownR_    = findSliderIdx("BrowDownRight");
    mBrowInL_      = findSliderIdx("BrowInLeft");
    mBrowInR_      = findSliderIdx("BrowInRight");
    mAah_          = findSliderIdx("Aah");
    mBigAah_       = findSliderIdx("BigAah");
    mOh_           = findSliderIdx("Oh");
    mEee_          = findSliderIdx("Eee");
    mOohQ_         = findSliderIdx("OohQ");
    mBMP_          = findSliderIdx("BMP");
    mFV_           = findSliderIdx("FV");
    mEh_           = findSliderIdx("Eh");
    mChJSh_        = findSliderIdx("ChJSh");
    mTh_           = findSliderIdx("Th");
    mW_            = findSliderIdx("W");
    mMoodSurprise_ = findSliderIdx("MoodSurprise");
    mMoodFear_     = findSliderIdx("MoodFear");
    mMoodAnger_    = findSliderIdx("MoodAnger");
    mMoodHappy_    = findSliderIdx("MoodHappy");
    mDialogueHappy_ = findSliderIdx("DialogueHappy");
    mMoodSad_      = findSliderIdx("MoodSad");
    mMoodPuzzled_  = findSliderIdx("MoodPuzzled");

    // Optional canonical .mcmorph.bin fallback for bare-character v1 manifests
    std::vector<uint8_t> mcMorphBytes;
    const std::string mcMorphRel = mcJson.value("morphBinaryFile", std::string{});
    if (!mcMorphRel.empty()) {
        (void)readFileBytes(mcDir / mcMorphRel, mcMorphBytes);
    }

    std::unordered_map<std::string, std::vector<uint8_t>> skinFileCache;
    std::unordered_map<std::string, std::vector<uint8_t>> morphFileCache;
    uint32_t matchedMeshes = 0;
    uint32_t unmatchedMeshes = 0;
    uint32_t totalLoadedMorphEntries = 0;

    if (rigJson.contains("sources") && rigJson["sources"].is_array()) {
        for (const auto& srcJson : rigJson["sources"]) {
            const std::string sourceId = srcJson.value("sourceId", std::string{});
            const std::string skinRel = srcJson.value("skinBinary", std::string{});
            const std::filesystem::path skinPath = std::filesystem::path(skinRel).is_absolute()
                ? std::filesystem::path(skinRel)
                : (rigDir / skinRel);

            const std::string cacheKey = skinPath.lexically_normal().string();
            auto itBuf = skinFileCache.find(cacheKey);
            if (itBuf == skinFileCache.end()) {
                std::vector<uint8_t> bytes;
                if (!readFileBytes(skinPath, bytes)) {
                    spdlog::warn("[CharacterRig] Missing skin binary for source '{}': {}", sourceId, skinPath.string());
                    continue;
                }
                itBuf = skinFileCache.emplace(cacheKey, std::move(bytes)).first;
            }
            const auto& binBytes = itBuf->second;

            // Load per-source morph binary if present in .mcrig.json v2
            const std::vector<uint8_t>* srcMorphBytes = nullptr;
            if (srcJson.contains("morphBinary") && srcJson["morphBinary"].is_string()) {
                const std::string morphRel = srcJson["morphBinary"].get<std::string>();
                if (!morphRel.empty()) {
                    const std::filesystem::path morphPath = std::filesystem::path(morphRel).is_absolute()
                        ? std::filesystem::path(morphRel)
                        : (rigDir / morphRel);
                    const std::string mKey = morphPath.lexically_normal().string();
                    auto itM = morphFileCache.find(mKey);
                    if (itM == morphFileCache.end()) {
                        std::vector<uint8_t> mb;
                        if (readFileBytes(morphPath, mb)) {
                            itM = morphFileCache.emplace(mKey, std::move(mb)).first;
                        }
                    }
                    if (itM != morphFileCache.end()) {
                        srcMorphBytes = &itM->second;
                    }
                }
            }

            if (!srcJson.contains("meshes") || !srcJson["meshes"].is_array()) {
                continue;
            }
            for (const auto& mJson : srcJson["meshes"]) {
                const std::string meshName = mJson.value("meshName", std::string{});
                const uint32_t vertCount = mJson.value("vertexCount", 0u);
                const size_t jOff = mJson.value("jointsByteOffset", size_t{0});
                const size_t jLen = mJson.value("jointsByteLength", size_t{0});
                const size_t wOff = mJson.value("weightsByteOffset", size_t{0});
                const size_t wLen = mJson.value("weightsByteLength", size_t{0});
                if (vertCount == 0u ||
                    jOff + jLen > binBytes.size() || wOff + wLen > binBytes.size() ||
                    jLen < size_t(vertCount) * 4u * sizeof(uint16_t) ||
                    wLen < size_t(vertCount) * 4u * sizeof(float)) {
                    spdlog::warn("[CharacterRig] Invalid skin slice for {}/{}", sourceId, meshName);
                    continue;
                }

                // Match against scene renderPrimitive
                int32_t matchedPrim = -1;
                for (const auto& sp : scenePrims) {
                    if (sp.sourceId == sourceId &&
                        (sp.primName == meshName || sp.nodeName == meshName) &&
                        sp.vertexCount == vertCount) {
                        matchedPrim = sp.renderPrimitiveIndex;
                        break;
                    }
                }
                if (matchedPrim < 0) {
                    // Single-source or relaxed name fallback (exact vertexCount still enforced)
                    for (const auto& sp : scenePrims) {
                        if ((sp.primName == meshName || sp.nodeName == meshName) &&
                            sp.vertexCount == vertCount) {
                            matchedPrim = sp.renderPrimitiveIndex;
                            break;
                        }
                    }
                }
                if (matchedPrim < 0) {
                    ++unmatchedMeshes;
                    spdlog::warn("[CharacterRig] Unmatched rig mesh {}/{} (verts={})", sourceId, meshName, vertCount);
                    continue;
                }

                RigMeshSkin rms;
                rms.sourceId = sourceId;
                rms.meshName = meshName;
                rms.renderPrimitiveIndex = matchedPrim;
                rms.vertexCount = vertCount;
                rms.joints.resize(size_t(vertCount) * 4u);
                rms.weights.resize(size_t(vertCount) * 4u);
                std::memcpy(rms.joints.data(), binBytes.data() + jOff, size_t(vertCount) * 4u * sizeof(uint16_t));
                std::memcpy(rms.weights.data(), binBytes.data() + wOff, size_t(vertCount) * 4u * sizeof(float));

                // Parse sparse morph deltas for this mesh (from .mcrig.json v2 OR mcchar morphCatalog fallback)
                std::vector<std::pair<uint32_t, std::vector<std::pair<uint32_t, float3>>>> sliderDeltas;
                if (srcMorphBytes != nullptr && mJson.contains("morphs") && mJson["morphs"].is_array()) {
                    for (const auto& mj : mJson["morphs"]) {
                        const uint32_t sIdx = mj.value("sliderIndex", UINT32_MAX);
                        const uint32_t cnt = mj.value("count", 0u);
                        const size_t iOff = mj.value("indicesByteOffset", size_t{0});
                        const size_t dOff = mj.value("deltasByteOffset", size_t{0});
                        if (sIdx >= morphSliders_.size() || cnt == 0u ||
                            iOff + size_t(cnt) * sizeof(uint32_t) > srcMorphBytes->size() ||
                            dOff + size_t(cnt) * 3u * sizeof(float) > srcMorphBytes->size()) {
                            continue;
                        }
                        const auto* idxPtr = reinterpret_cast<const uint32_t*>(srcMorphBytes->data() + iOff);
                        const auto* delPtr = reinterpret_cast<const float*>(srcMorphBytes->data() + dOff);
                        std::vector<std::pair<uint32_t, float3>> list;
                        list.reserve(cnt);
                        for (uint32_t k = 0u; k < cnt; ++k) {
                            const uint32_t vi = idxPtr[k];
                            if (vi < vertCount) {
                                list.emplace_back(vi, float3(delPtr[k * 3u], delPtr[k * 3u + 1u], delPtr[k * 3u + 2u]));
                            }
                        }
                        if (!list.empty()) {
                            sliderDeltas.emplace_back(sIdx, std::move(list));
                        }
                    }
                }
                // Also load M3.1 facial morphs (_Head/_Mouth) or v1 bare-character body morphs from canonical mcchar .mcmorph.bin
                if (!mcMorphBytes.empty() && mcJson.contains("morphCatalog") && mcJson["morphCatalog"].is_object()) {
                    std::string partKey;
                    if (meshName.ends_with("_Head")) { partKey = "head"; }
                    else if (meshName.ends_with("_Mouth")) { partKey = "mouth"; }
                    else if (sliderDeltas.empty()) {
                        if (meshName.ends_with("_Body")) { partKey = "body"; }
                        else if (meshName.ends_with("_Hands")) { partKey = "hands"; }
                        else if (meshName.ends_with("_Feet")) { partKey = "feet"; }
                    }
                    if (!partKey.empty() && mcJson["morphCatalog"].contains(partKey) &&
                        mcJson["morphCatalog"][partKey].is_array()) {
                        for (const auto& mj : mcJson["morphCatalog"][partKey]) {
                            const std::string mName = mj.value("name", std::string{});
                            auto itS = sliderNameToIdx.find(mName);
                            if (itS == sliderNameToIdx.end()) { continue; }
                            const uint32_t cnt = mj.value("count", 0u);
                            const size_t iOff = mj.value("indicesByteOffset", size_t{0});
                            const size_t dOff = mj.value("deltasByteOffset", size_t{0});
                            if (cnt == 0u ||
                                iOff + size_t(cnt) * sizeof(uint32_t) > mcMorphBytes.size() ||
                                dOff + size_t(cnt) * 3u * sizeof(float) > mcMorphBytes.size()) {
                                continue;
                            }
                            const auto* idxPtr = reinterpret_cast<const uint32_t*>(mcMorphBytes.data() + iOff);
                            const auto* delPtr = reinterpret_cast<const float*>(mcMorphBytes.data() + dOff);
                            std::vector<std::pair<uint32_t, float3>> list;
                            list.reserve(cnt);
                            for (uint32_t k = 0u; k < cnt; ++k) {
                                const uint32_t vi = idxPtr[k];
                                if (vi < vertCount) {
                                    list.emplace_back(vi, float3(delPtr[k * 3u], delPtr[k * 3u + 1u], delPtr[k * 3u + 2u]));
                                }
                            }
                            if (!list.empty()) {
                                sliderDeltas.emplace_back(itS->second, std::move(list));
                            }
                        }
                    }
                }

                if (!sliderDeltas.empty() &&
                    static_cast<size_t>(matchedPrim) < scene.renderPrimitives().size() &&
                    scene.renderPrimitives()[matchedPrim].positions.size() == vertCount) {
                    buildMeshMorphCsrWithNormalDeltas(
                        scene.renderPrimitives()[matchedPrim],
                        sliderDeltas,
                        rms.morphOffsets,
                        rms.morphEntries);
                    totalLoadedMorphEntries += static_cast<uint32_t>(rms.morphEntries.size());
                }

                meshSkins_.push_back(std::move(rms));
                ++matchedMeshes;
            }
        }
    }

    // M3.1 Synthesize exact spherical virtual eyeball bones (__Metallic_EyeL / __Metallic_EyeR)
    // parented to NPC Head [Head] so eyeballs rotate rigidly around their true anatomical centers!
    bEyeL_ = -1;
    bEyeR_ = -1;
    if (bHead_ >= 0 && static_cast<size_t>(bHead_) < bones_.size()) {
        for (auto& ms : meshSkins_) {
            if (!ms.meshName.ends_with("_Eyes")) {
                continue;
            }
            if (ms.renderPrimitiveIndex < 0 ||
                static_cast<size_t>(ms.renderPrimitiveIndex) >= scene.renderPrimitives().size()) {
                continue;
            }
            const auto& eyePrim = scene.renderPrimitives()[ms.renderPrimitiveIndex];
            if (eyePrim.positions.size() != ms.vertexCount || ms.vertexCount < 16u) {
                continue;
            }
            std::vector<float3> leftPts;
            std::vector<float3> rightPts;
            leftPts.reserve(ms.vertexCount / 2u + 4u);
            rightPts.reserve(ms.vertexCount / 2u + 4u);
            for (const float3& p : eyePrim.positions) {
                if (p.x >= 0.0f) { leftPts.push_back(p); }
                else { rightPts.push_back(p); }
            }
            float3 centerL(0.0f), centerR(0.0f);
            float radL = 0.0f, radR = 0.0f;
            if (fitSphereCenterLeastSquares(leftPts, centerL, radL) &&
                fitSphereCenterLeastSquares(rightPts, centerR, radR)) {
                float4x4 headRestInv = bones_[bHead_].restWorld;
                headRestInv.Invert();

                auto addVirtualEyeBone = [&](const char* name, float3 center) -> int32_t {
                    BoneDef eb{};
                    eb.index = static_cast<uint32_t>(bones_.size());
                    eb.parent = bHead_;
                    eb.name = name;
                    eb.category = "VirtualEye";
                    eb.restWorld = setMatrixTranslation(float4x4::Identity(), center);
                    eb.restLocal = headRestInv * eb.restWorld;
                    eb.restTrs = animDecomposeMat4(eb.restLocal);
                    eb.invBind = setMatrixTranslation(float4x4::Identity(), -center);
                    bones_.push_back(std::move(eb));
                    return static_cast<int32_t>(bones_.size() - 1u);
                };

                bEyeL_ = addVirtualEyeBone("__Metallic_EyeL", centerL);
                bEyeR_ = addVirtualEyeBone("__Metallic_EyeR", centerR);
                eyeRadiusL_ = radL;
                eyeRadiusR_ = radR;

                for (uint32_t vi = 0u; vi < ms.vertexCount; ++vi) {
                    const uint16_t eyeBone = static_cast<uint16_t>(eyePrim.positions[vi].x >= 0.0f ? bEyeL_ : bEyeR_);
                    ms.joints[size_t(vi) * 4u + 0u] = eyeBone;
                    ms.joints[size_t(vi) * 4u + 1u] = 0u;
                    ms.joints[size_t(vi) * 4u + 2u] = 0u;
                    ms.joints[size_t(vi) * 4u + 3u] = 0u;
                    ms.weights[size_t(vi) * 4u + 0u] = 1.0f;
                    ms.weights[size_t(vi) * 4u + 1u] = 0.0f;
                    ms.weights[size_t(vi) * 4u + 2u] = 0.0f;
                    ms.weights[size_t(vi) * 4u + 3u] = 0.0f;
                }

                spdlog::info(
                    "[CharacterRig] Fitted virtual Eye rig on '{}': EyeL=({:.5f},{:.5f},{:.5f}) r={:.2f}mm, EyeR=({:.5f},{:.5f},{:.5f}) r={:.2f}mm",
                    ms.meshName,
                    centerL.x, centerL.y, centerL.z, radL * 1000.0f,
                    centerR.x, centerR.y, centerR.z, radR * 1000.0f);
                break;
            }
        }
    }

    // Apply configured initial facial preset first, then any explicit CLI --morph overrides on top
    if (controls_.initialFacialPreset != CharacterFacialExpressionPreset::Neutral) {
        applyFacialExpressionPreset(controls_.initialFacialPreset);
    }
    for (const auto& [mName, mVal] : controls_.initialMorphOverrides) {
        (void)setMorphWeightByName(mName, mVal);
    }

    if (meshSkins_.empty()) {
        error = "CharacterRig loaded 0 matched meshes from " + rigPath.string();
        clearRigData();
        return false;
    }

    // 7. Identify Head renderNode for GPU Groom scalp direct bridge
    int32_t headRenderNode = 0;
    for (const auto& g : scene.groomInstances()) {
        if (g.attachedRenderNode >= 0 &&
            static_cast<size_t>(g.attachedRenderNode) < scene.renderNodes().size()) {
            headRenderNode = g.attachedRenderNode;
            break;
        }
    }
    if (headRenderNode >= 0 && static_cast<size_t>(headRenderNode) < scene.renderNodes().size()) {
        const auto& headRn = scene.renderNodes()[headRenderNode];
        headNodeWorldMatrix_ = headRn.worldMatrix;
        headNodeWorldMatrixInv_ = headNodeWorldMatrix_;
        headNodeWorldMatrixInv_.Invert();

        // M4.3 Resolve exact HeadSkin materialIndex and frontal UV symmetry centerline (uCenter)
        int32_t matIdx = headRn.materialIndex;
        if (headRn.renderPrimitiveIndex >= 0 &&
            static_cast<size_t>(headRn.renderPrimitiveIndex) < scene.renderPrimitives().size()) {
            const auto& headPrim = scene.renderPrimitives()[headRn.renderPrimitiveIndex];
            if (matIdx < 0) {
                matIdx = headPrim.materialIndex;
            }
            if (headPrim.positions.size() == headPrim.texcoords0.size() && !headPrim.positions.empty()) {
                float minZ = 1e9f, maxZ = -1e9f;
                for (const float3& pos : headPrim.positions) {
                    minZ = std::min(minZ, pos.z);
                    maxZ = std::max(maxZ, pos.z);
                }
                const float frontZ = minZ + 0.65f * (maxZ - minZ);
                double sumU = 0.0;
                uint32_t cntU = 0u;
                for (size_t vi = 0u; vi < headPrim.positions.size(); ++vi) {
                    const float3& pos = headPrim.positions[vi];
                    if (pos.z > frontZ && std::abs(pos.x) < 0.004f) {
                        const float u = headPrim.texcoords0[vi].x;
                        if (std::isfinite(u) && u > 0.25f && u < 0.75f) {
                            sumU += static_cast<double>(u);
                            ++cntU;
                        }
                    }
                }
                if (cntU >= 4u) {
                    headUvCenterU_ = static_cast<float>(sumU / static_cast<double>(cntU));
                }
            }
        }
        headMaterialIndex_ = (matIdx >= 0) ? static_cast<uint32_t>(matIdx) : UINT32_MAX;

        // M4.5A Resolve exact Eyes materialIndex for corneal Snell parallax, iris caustics & dynamic lid shadow
        eyeMaterialIndex_ = UINT32_MAX;
        for (const auto& ms : meshSkins_) {
            std::string lowName = ms.meshName;
            for (char& c : lowName) { c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }
            if (lowName.find("eye") == std::string::npos ||
                lowName.find("lash") != std::string::npos ||
                lowName.find("brow") != std::string::npos) {
                continue;
            }
            int32_t eMat = -1;
            if (ms.renderPrimitiveIndex >= 0 &&
                static_cast<size_t>(ms.renderPrimitiveIndex) < scene.renderPrimitives().size()) {
                for (const auto& rn : scene.renderNodes()) {
                    if (rn.renderPrimitiveIndex == ms.renderPrimitiveIndex && rn.materialIndex >= 0) {
                        eMat = rn.materialIndex;
                        break;
                    }
                }
                if (eMat < 0) {
                    eMat = scene.renderPrimitives()[ms.renderPrimitiveIndex].materialIndex;
                }
            }
            if (eMat >= 0) {
                eyeMaterialIndex_ = static_cast<uint32_t>(eMat);
                break;
            }
        }
        spdlog::info(
            "[CharacterRig] Periocular targets resolved: HeadSkin mat={} (uC={:.4f}) | Eyes mat={}",
            headMaterialIndex_,
            headUvCenterU_,
            eyeMaterialIndex_);
    }

    observedScene_ = &scene;
    observedSceneIdentity_ = scene.resourceIdentity();
    rigLoaded_ = true;
    loadedRigName_ = rigPath.stem().string();
    xpmsseBoneCount_ = xpmsseCount;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
    geometryChangedThisFrame_ = true;
    prevFrameMoved_ = false;
    bonePaletteUploadedThisFrame_ = false;
    scalpResetPending_ = true;
    currentWorldMats_.assign(bones_.size(), float4x4::Identity());
    currentSkinMats_.assign(bones_.size(), float4x4::Identity());
    cpuBoneSkinData_.assign(bones_.size(), packBoneSkinData(float4x4::Identity()));
    lastEvaluatedLocalMats_.assign(bones_.size(), float4x4::Identity());
    for (size_t i = 0u; i < bones_.size(); ++i) {
        lastEvaluatedLocalMats_[i] = bones_[i].restLocal;
    }

    // M5.1 Build (or load validated disk cache of) ozz-animation runtime skeleton from stable XPMSSE base bones
    ozzBaseBones_.clear();
    ozzBaseBones_.reserve(xpmsseCount);
    for (uint32_t i = 0u; i < xpmsseCount; ++i) {
        CharacterOzzBoneDesc desc{};
        desc.index = bones_[i].index;
        desc.parent = bones_[i].parent;
        desc.name = bones_[i].name;
        desc.restTrs = bones_[i].restTrs;
        ozzBaseBones_.push_back(std::move(desc));
    }
    if (CharacterOzzRuntime::isCompiledIn() && !ozzBaseBones_.empty()) {
        const std::string skelStem = mcJson.value("name", rigPath.stem().string());
        const std::filesystem::path skelOzzPath = mcDir / (skelStem + std::string(kCharacterOzzSkeletonExtension));
        std::string ozzErr;
        auto ozzSkelRes = ozzRuntime_.buildSkeleton(ozzBaseBones_, skelOzzPath, &ozzErr);
        if (!ozzSkelRes) {
            spdlog::warn("[CharacterOzz] Skeleton init skipped (legacy scalar active): {}",
                ozzErr.empty() ? errorToString(ozzSkelRes.error()) : ozzErr);
        } else {
            // M5.2 Configure hierarchical partial-body weight masks & exact rest-pose IK local axes
            ozzRuntime_.configureStandardBodyMasks(
                bSpine1_, bSpine2_, bNeck_, bHead_, bLClav_, bLUArm_, bRClav_, bRUArm_);
            auto worldAxisInRestLocal = [&](int32_t boneIdx, float3 axisW, float3 fallback) -> float3 {
                if (boneIdx < 0 || static_cast<size_t>(boneIdx) >= bones_.size()) {
                    return fallback;
                }
                const float4x4 rT = transpose3x3(orthonormalize3x3(bones_[static_cast<size_t>(boneIdx)].restWorld));
                const float3 v = transformVector3x3(rT, axisW);
                const float len = length(v);
                return (len > 1e-5f) ? (v * (1.0f / len)) : fallback;
            };
            // In RH metric space (+X left, +Y up, +Z forward), +rot around -X opens the knee (straightens calf forward)
            ozzLeftKneeMidAxisLocal_  = worldAxisInRestLocal(bLCalf_, float3(-1.0f, 0.0f, 0.0f), float3(-1.0f, 0.0f, 0.0f));
            ozzRightKneeMidAxisLocal_ = worldAxisInRestLocal(bRCalf_, float3(-1.0f, 0.0f, 0.0f), float3(-1.0f, 0.0f, 0.0f));
            ozzHeadForwardLocal_      = worldAxisInRestLocal(bHead_,  float3( 0.0f, 0.0f, 1.0f), float3( 0.0f, 0.0f, 1.0f));
            ozzHeadUpLocal_           = worldAxisInRestLocal(bHead_,  float3( 0.0f, 1.0f, 0.0f), float3( 0.0f, 1.0f, 0.0f));
            ozzNeckUpLocal_           = worldAxisInRestLocal(bNeck_,  float3( 0.0f, 1.0f, 0.0f), float3( 0.0f, 1.0f, 0.0f));
            ozzSpine2UpLocal_         = worldAxisInRestLocal(bSpine2_, float3(0.0f, 1.0f, 0.0f), float3( 0.0f, 1.0f, 0.0f));
            // M5.3 Precompute exact rest foot local axes & leg segment lengths for Foot-Locking & Ankle Floor Alignment
            const std::array<int32_t, 2> footIds = {bLFoot_, bRFoot_};
            const std::array<int32_t, 2> toeIds  = {bLToe_,  bRToe_};
            const std::array<int32_t, 2> thighIds = {bLThigh_, bRThigh_};
            const std::array<int32_t, 2> calfIds  = {bLCalf_,  bRCalf_};
            for (size_t s = 0u; s < 2u; ++s) {
                ozzFootLocalRight_[s] = worldAxisInRestLocal(footIds[s], float3(1.0f, 0.0f, 0.0f), float3(1.0f, 0.0f, 0.0f));
                ozzFootLocalUp_[s]    = worldAxisInRestLocal(footIds[s], float3(0.0f, 1.0f, 0.0f), float3(0.0f, 1.0f, 0.0f));
                ozzFootLocalFwd_[s]   = worldAxisInRestLocal(footIds[s], float3(0.0f, 0.0f, 1.0f), float3(0.0f, 0.0f, 1.0f));
                if (footIds[s] >= 0 && toeIds[s] >= 0 &&
                    static_cast<size_t>(footIds[s]) < bones_.size() &&
                    static_cast<size_t>(toeIds[s]) < bones_.size()) {
                    const float3 fP = matrixTranslation(bones_[footIds[s]].restWorld);
                    const float3 tP = matrixTranslation(bones_[toeIds[s]].restWorld);
                    ozzFootRestLen_[s] = std::max(0.08f, std::hypot(tP.x - fP.x, tP.z - fP.z));
                }
                if (thighIds[s] >= 0 && calfIds[s] >= 0 && footIds[s] >= 0 &&
                    static_cast<size_t>(thighIds[s]) < bones_.size() &&
                    static_cast<size_t>(calfIds[s]) < bones_.size() &&
                    static_cast<size_t>(footIds[s]) < bones_.size()) {
                    const float3 pT = matrixTranslation(bones_[thighIds[s]].restWorld);
                    const float3 pC = matrixTranslation(bones_[calfIds[s]].restWorld);
                    const float3 pF = matrixTranslation(bones_[footIds[s]].restWorld);
                    ozzLegUpperLen_[s] = std::max(0.20f, length(pC - pT));
                    ozzLegLowerLen_[s] = std::max(0.20f, length(pF - pC));
                }
            }
            // M5.4C Precompute exact rest arm lengths, elbow hinge axes, forearm twist axes & 15-bone palm/finger axes
            const std::array<int32_t, 2> uArmIds   = {bLUArm_, bRUArm_};
            const std::array<int32_t, 2> fArmIds   = {bLFArm_, bRFArm_};
            const std::array<int32_t, 2> handIds   = {bLHand_, bRHand_};
            const std::array<int32_t, 2> twist1Ids = {bLFTwist1_, bRFTwist1_};
            const std::array<int32_t, 2> twist2Ids = {bLFTwist2_, bRFTwist2_};
            for (size_t s = 0u; s < 2u; ++s) {
                if (uArmIds[s] >= 0 && fArmIds[s] >= 0 && handIds[s] >= 0 &&
                    static_cast<size_t>(uArmIds[s]) < bones_.size() &&
                    static_cast<size_t>(fArmIds[s]) < bones_.size() &&
                    static_cast<size_t>(handIds[s]) < bones_.size()) {
                    const float3 pU = matrixTranslation(bones_[uArmIds[s]].restWorld);
                    const float3 pF = matrixTranslation(bones_[fArmIds[s]].restWorld);
                    const float3 pH = matrixTranslation(bones_[handIds[s]].restWorld);
                    ozzArmUpperLen_[s] = std::max(0.18f, length(pF - pU));
                    ozzArmLowerLen_[s] = std::max(0.14f, length(pH - pF));
                    const float3 vU = normalize(pF - pU);
                    const float3 vA = normalize(pH - pF);
                    // In ozz::IKTwoBoneJob, +rot around mid_axis opens (straightens) the elbow hinge!
                    const float3 elbowCross = cross(vA, vU);
                    const float3 elbowAxisW = (length(elbowCross) > 1e-4f) ? normalize(elbowCross) : float3(1.0f, 0.0f, 0.0f);
                    ozzElbowMidAxisLocal_[s] = worldAxisInRestLocal(fArmIds[s], elbowAxisW, float3(1.0f, 0.0f, 0.0f));
                    ozzForearmAxisLocal_[s]  = worldAxisInRestLocal(fArmIds[s], vA, float3(0.0f, -1.0f, 0.0f));
                    ozzFTwist1AxisLocal_[s]  = worldAxisInRestLocal(twist1Ids[s], vA, float3(0.0f, -1.0f, 0.0f));
                    ozzFTwist2AxisLocal_[s]  = worldAxisInRestLocal(twist2Ids[s], vA, float3(0.0f, -1.0f, 0.0f));

                    // Compute exact rest palm basis from Hand + Index MCP (10) + Middle MCP (20) + Pinky MCP (40)
                    const int32_t bF10 = armFingerBones_[s][1][0];
                    const int32_t bF20 = armFingerBones_[s][2][0];
                    const int32_t bF40 = armFingerBones_[s][4][0];
                    const float3 vFingerW = (bF20 >= 0 && static_cast<size_t>(bF20) < bones_.size())
                        ? normalize(matrixTranslation(bones_[bF20].restWorld) - pH)
                        : vA;
                    const float3 vIndexW = (bF10 >= 0 && bF40 >= 0 &&
                        static_cast<size_t>(bF10) < bones_.size() &&
                        static_cast<size_t>(bF40) < bones_.size())
                        ? normalize(matrixTranslation(bones_[bF10].restWorld) - matrixTranslation(bones_[bF40].restWorld))
                        : float3(0.0f, 0.0f, 1.0f);
                    // Palm normal points OUT OF PALM (inward toward torso: -X for Left, +X for Right in rest pose)
                    const float3 palmCross = (s == 0u) ? cross(vFingerW, vIndexW) : cross(vIndexW, vFingerW);
                    const float3 palmNormalW = (length(palmCross) > 1e-4f)
                        ? normalize(palmCross)
                        : float3(s == 0u ? -1.0f : 1.0f, 0.0f, 0.0f);
                    ozzHandFingerDirLocal_[s]  = worldAxisInRestLocal(handIds[s], vFingerW, float3(0.0f, -1.0f, 0.0f));
                    ozzHandIndexDirLocal_[s]   = worldAxisInRestLocal(handIds[s], vIndexW, float3(0.0f, 0.0f, 1.0f));
                    ozzHandPalmNormalLocal_[s] = worldAxisInRestLocal(handIds[s], palmNormalW, float3(s == 0u ? -1.0f : 1.0f, 0.0f, 0.0f));

                    float4x4 handRestInv = bones_[handIds[s]].restWorld;
                    handRestInv.Invert();
                    const float3 palmGripW = pH + vFingerW * 0.052f + palmNormalW * 0.020f;
                    ozzHandPalmOffsetLocal_[s] = transformPoint3x4(handRestInv, palmGripW);

                    // Precompute exact finger curl axes (rotating vFingerW -> palmNormalW) & thumb opposition axis
                    const float3 curlAxisW = normalize(cross(vFingerW, palmNormalW));
                    const int32_t bF00 = armFingerBones_[s][0][0];
                    const int32_t bF02 = armFingerBones_[s][0][2];
                    const float3 vThumbW = (bF00 >= 0 && bF02 >= 0 &&
                        static_cast<size_t>(bF00) < bones_.size() &&
                        static_cast<size_t>(bF02) < bones_.size())
                        ? normalize(matrixTranslation(bones_[bF02].restWorld) - matrixTranslation(bones_[bF00].restWorld))
                        : vFingerW;
                    const float3 thumbOppW = (length(cross(vThumbW, palmNormalW)) > 1e-4f)
                        ? normalize(cross(vThumbW, palmNormalW))
                        : curlAxisW;
                    ozzThumbOppAxisLocal_[s] = worldAxisInRestLocal(bF00, thumbOppW, float3(0.0f, 0.0f, 1.0f));
                    for (size_t f = 0u; f < 5u; ++f) {
                        const float3 fAxisW = (f == 0u) ? thumbOppW : curlAxisW;
                        for (size_t p = 0u; p < 3u; ++p) {
                            ozzFingerCurlAxisLocal_[s][f][p] = worldAxisInRestLocal(
                                armFingerBones_[s][f][p], fAxisW, float3(0.0f, 0.0f, 1.0f));
                        }
                    }
                }
            }
            if (bHead_ >= 0 && static_cast<size_t>(bHead_) < bones_.size() &&
                bEyeL_ >= 0 && static_cast<size_t>(bEyeL_) < bones_.size() &&
                bEyeR_ >= 0 && static_cast<size_t>(bEyeR_) < bones_.size()) {
                const float3 eyeMidW = (matrixTranslation(bones_[bEyeL_].restWorld) + matrixTranslation(bones_[bEyeR_].restWorld)) * 0.5f;
                float4x4 headRestInv = bones_[bHead_].restWorld;
                headRestInv.Invert();
                ozzHeadEyeOffsetLocal_ = transformPoint3x4(headRestInv, eyeMidW);
            } else {
                ozzHeadEyeOffsetLocal_ = float3(0.0f, 0.04f, 0.08f);
            }
        }
    }

    // M4.1 Locate animation clip search folder & bind/load active .mcanim.bin / .ozz clip
    animationsSearchDir_ = mcDir / "Animations";
    // M6.2 Auto-discover unified Motion Matching Database (.mcmdb.bin) under Animations/MotionDB
    {
        std::error_code mdbEc;
        const std::filesystem::path motionDbDir = animationsSearchDir_ / "MotionDB";
        if (std::filesystem::is_directory(motionDbDir, mdbEc)) {
            std::filesystem::path dbCandidate = motionDbDir / "AnnieMotionDB.mcmdb.bin";
            if (!std::filesystem::is_regular_file(dbCandidate, mdbEc)) {
                dbCandidate.clear();
                for (const auto& ent : std::filesystem::directory_iterator(motionDbDir, mdbEc)) {
                    if (ent.is_regular_file(mdbEc) && ent.path().filename().string().ends_with(".mcmdb.bin")) {
                        dbCandidate = ent.path();
                        break;
                    }
                }
            }
            if (!dbCandidate.empty()) {
                (void)loadMotionMatchingDatabase(dbCandidate);
            }
            // M6.3 Auto-discover Neural Learned Motion Matching manifest (Decompressor / Stepper / Projector)
            const std::filesystem::path lmmDir = motionDbDir / "NeuralLMM";
            if (std::filesystem::is_directory(lmmDir, mdbEc)) {
                std::filesystem::path lmmCandidate = lmmDir / "AnnieLearnedMM.mclmm.json";
                if (!std::filesystem::is_regular_file(lmmCandidate, mdbEc)) {
                    lmmCandidate.clear();
                    for (const auto& ent : std::filesystem::directory_iterator(lmmDir, mdbEc)) {
                        if (ent.is_regular_file(mdbEc) && ent.path().filename().string().ends_with(".mclmm.json")) {
                            lmmCandidate = ent.path();
                            break;
                        }
                    }
                }
                if (!lmmCandidate.empty()) {
                    (void)loadLearnedMotionMatchingModel(lmmCandidate);
                }
            }
        }
    }
    // M4.5B Initialize default state-to-clip bindings & timeline if requested
    initDefaultStateMachineBindings();
    rebindClipBankToSkeleton();
    if (controls_.animTimelinePreset != CharacterAnimTimelinePreset::Off) {
        rebuildTimelineIfNeeded();
    } else if (controls_.posePreset == CharacterPosePreset::AnimationStateMachine) {
        std::string smErr;
        auto smRes = requestAnimState(controls_.animTargetState, 0.0f, true, &smErr);
        if (!smRes) {
            spdlog::warn("[CharacterRig][AnimSM] Initial state bind skipped: {}", smErr);
        }
    }
    // M4.2 Auto-discover or load OpenRigLogic .dna rig asset
    dnaSearchDir_ = mcDir;
    if (CharacterRigLogicEvaluator::isSupported()) {
        std::filesystem::path dnaCandidate;
        std::error_code dnaEc;
        if (!controls_.rigLogicDnaPath.empty()) {
            dnaCandidate = std::filesystem::path(controls_.rigLogicDnaPath);
        } else {
            const std::string charName = mcJson.value("name", std::string{});
            const std::array<std::filesystem::path, 3> candidates = {
                charName.empty() ? std::filesystem::path{} : (mcDir / (charName + ".dna")),
                mcDir / (rigPath.stem().string() + ".dna"),
                rigDir / (rigPath.stem().string() + ".dna"),
            };
            for (const auto& c : candidates) {
                if (!c.empty() && std::filesystem::is_regular_file(c, dnaEc)) {
                    dnaCandidate = c;
                    break;
                }
            }
        }
        if (!dnaCandidate.empty()) {
            std::string dnaErr;
            auto dnaRes = loadRigLogicDna(dnaCandidate, &dnaErr);
            if (!dnaRes) {
                spdlog::warn("[CharacterRig] OpenRigLogic DNA load skipped ({}): {}",
                    dnaCandidate.string(),
                    dnaErr.empty() ? errorToString(dnaRes.error()) : dnaErr);
            }
        }
    }
    if (!controls_.animationClipPath.empty()) {
        const bool alreadySame = activeClip_ && activeClip_->valid() &&
            (activeClip_->filePath.generic_string() == controls_.animationClipPath ||
             activeClip_->name == controls_.animationClipPath);
        if (alreadySame) {
            rebindActiveClipToSkeleton();
        } else {
            const bool wantClipMode = (controls_.posePreset == CharacterPosePreset::AnimationClip);
            std::string clipErr;
            auto clipRes = loadAnimationClip(controls_.animationClipPath, wantClipMode, false, &clipErr);
            if (!clipRes) {
                spdlog::warn("[CharacterRig] Initial animation clip load skipped: {}",
                    clipErr.empty() ? errorToString(clipRes.error()) : clipErr);
            }
        }
    } else if (activeClip_ && activeClip_->valid()) {
        rebindActiveClipToSkeleton();
    }

    // M2.3 Build automatic SMP cloth chains, vine/accessory leaf springs, and morph-coupled body colliders
    buildSmpPhysicsSystem(scene);
    // M2.4 Discover active CBBE 3BA soft-body bones (L/R Breast01..03, NPC L/R Butt, NPC Belly)
    buildSoftBodyPhysicsSystem();
    // M5.4B Build lightweight static walkable scene mesh XZ uniform grid (AutoScene terrain sampling)
    buildWalkableTerrainGrid(scene);
    // M5.4C Discover optional stage brass handrail & handheld rigid prop nodes
    discoverInteractiveStageAndProps(scene);
    smpPrewarmRemaining_ = controls_.smpPrewarmFrames;

    spdlog::info(
        "[CharacterRig] Loaded '{}' ({} XPMSSE + {} custom = {} bones, {} matched / {} unmatched meshes, {} sliders / {} morph entries, SMP={} chains/{} chainBones/{} leaves/{} links/{} colliders, SoftBody={}B/{}G/{}Belly, hhMode={}, hhLift={:.4f}m)",
        rigPath.filename().string(),
        xpmsseCount,
        customCount,
        bones_.size(),
        matchedMeshes,
        unmatchedMeshes,
        morphSliders_.size(),
        totalLoadedMorphEntries,
        smpChains_.size(),
        smpChainBoneTotal_,
        smpLeaves_.size(),
        smpLateralLinks_.size(),
        smpBodyColliders_.size(),
        softBodyBreastBoneCount_,
        softBodyGluteBoneCount_,
        softBodyBellyBoneCount_,
        hhStr,
        manifestHighHeelLiftMeters_);
    return true;
}

Result<> CharacterRigSubsystem::ensureKernelsCompiled(std::string& log)
{
    if (kernelsCompiled_) {
        return {};
    }
    if (!device_) {
        return makeError(Error::InvalidArgument);
    }
    if (auto r = ShaderRegistry::instance().getComputeKernel(
            *device_,
            {.moduleName = "Features/Character/CharacterSkinning",
             .entryPointName = "characterSkinStreamPagesMain",
             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<CharacterSkinStreamParams>(kCharacterSkinStreamABI),
             .debugName = "CharacterSkinStreamPages"},
            skinStreamKernel_,
            log);
        !r) {
        return r;
    }
    if (auto r = ShaderRegistry::instance().getComputeKernel(
            *device_,
            {.moduleName = "Features/Character/CharacterSkinning",
             .entryPointName = "characterRefitStreamClustersMain",
             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<CharacterRefitClustersParams>(kCharacterRefitClustersABI),
             .debugName = "CharacterRefitStreamClusters"},
            refitClustersKernel_,
            log);
        !r) {
        return r;
    }
    if (auto r = ShaderRegistry::instance().getComputeKernel(
            *device_,
            {.moduleName = "Features/Character/CharacterSkinning",
             .entryPointName = "characterPublishGroomScalpMain",
             .searchPath = PROJECT_SOURCE_DIR "/Shaders"},
            {.parameters = parameterAbi<CharacterPublishScalpParams>(kCharacterPublishScalpABI),
             .debugName = "CharacterPublishGroomScalp"},
            publishScalpKernel_,
            log);
        !r) {
        return r;
    }
    kernelsCompiled_ = true;
    return {};
}

void CharacterRigSubsystem::applyWorldDeltaRotation(
    std::vector<float4x4>& localMats,
    int32_t boneIdx,
    float3 axisWorld,
    float angleRad) const
{
    if (boneIdx < 0 || static_cast<size_t>(boneIdx) >= bones_.size() || std::abs(angleRad) < 1e-6f) {
        return;
    }
    // Orthonormalize restWorld before conjugating so scaled bones (e.g. XPMSSE Hand scale=0.852)
    // preserve their exact rest scale and keep M_skin = W_curr * IBM strictly rigid (det == +1)!
    const float4x4 Rw = orthonormalize3x3(bones_[boneIdx].restWorld);
    const float4x4 RwT = transpose3x3(Rw);
    const float4x4 RdeltaW = makeRotationAxisAngle(axisWorld, angleRad);
    const float4x4 RdeltaLocal = RwT * RdeltaW * Rw;
    localMats[boneIdx] = localMats[boneIdx] * RdeltaLocal;
}

void CharacterRigSubsystem::solveTwoBoneLegIk(
    std::vector<float4x4>& worldMats,
    std::vector<float4x4>& localMats,
    int32_t thighIdx,
    int32_t calfIdx,
    int32_t footIdx,
    int32_t toeIdx,
    float3 targetFootWorldPos,
    float poleForwardBias,
    CharacterOzzRuntime* ozzRuntime) const
{
    if (thighIdx < 0 || calfIdx < 0 || footIdx < 0) {
        return;
    }

    auto refreshSubtree = [&](int32_t rootBone) {
        std::vector<uint8_t> inSubtree(bones_.size(), 0u);
        inSubtree[rootBone] = 1u;
        const int32_t rp = bones_[rootBone].parent;
        worldMats[rootBone] = (rp >= 0) ? (worldMats[rp] * localMats[rootBone]) : localMats[rootBone];
        for (size_t i = static_cast<size_t>(rootBone) + 1u; i < bones_.size(); ++i) {
            const int32_t p = bones_[i].parent;
            if (p >= 0 && inSubtree[p] != 0u) {
                inSubtree[i] = 1u;
                worldMats[i] = worldMats[p] * localMats[i];
            }
        }
        // Second pass for any custom bone whose parent has higher index (defensive)
        for (size_t i = 0; i < bones_.size(); ++i) {
            const int32_t p = bones_[i].parent;
            if (p >= 0 && inSubtree[p] != 0u && inSubtree[i] == 0u) {
                inSubtree[i] = 1u;
                worldMats[i] = worldMats[p] * localMats[i];
            }
        }
    };

    const float3 A = matrixTranslation(worldMats[thighIdx]);
    const float3 B = matrixTranslation(worldMats[calfIdx]);
    const float3 C = matrixTranslation(worldMats[footIdx]);

    const float L1 = length(B - A);
    const float L2 = length(C - B);
    if (L1 < 0.05f || L2 < 0.05f) {
        return;
    }

    const float3 toTarget = targetFootWorldPos - A;
    const float rawDist = length(toTarget);
    if (rawDist < 1e-4f) {
        return;
    }
    const float minDist = std::abs(L1 - L2) + 0.005f;
    const float maxDist = (L1 + L2) * 0.9990f;
    const float d = std::clamp(rawDist, minDist, maxDist);
    const float3 u = toTarget * (1.0f / rawDist);

    const float cosAlpha = std::clamp((L1 * L1 + d * d - L2 * L2) / (2.0f * L1 * d), -1.0f, 1.0f);
    const float sinAlpha = std::sqrt(std::max(0.0f, 1.0f - cosAlpha * cosAlpha));

    // Pole vector points forward (+Z) in the live root facing frame so knees track naturally over toes at ANY turn heading
    float3 poleDir(poleForwardBias, 0.0f, 1.0f);
    if (bRoot_ >= 0 && static_cast<size_t>(bRoot_) < worldMats.size() && static_cast<size_t>(bRoot_) < bones_.size()) {
        const float4x4 rRootDelta = orthonormalize3x3(worldMats[bRoot_]) *
            transpose3x3(orthonormalize3x3(bones_[bRoot_].restWorld));
        poleDir = transformVector3x3(rRootDelta, poleDir);
    }
    float3 bendNormal = cross(u, poleDir);
    if (dot(bendNormal, bendNormal) < 1e-8f) {
        bendNormal = float3(1.0f, 0.0f, 0.0f);
    }
    bendNormal = normalize(bendNormal);
    float3 inPlaneFwd = normalize(cross(bendNormal, u));
    if (dot(inPlaneFwd, poleDir) < 0.0f) {
        inPlaneFwd = -inPlaneFwd;
    }

    const float3 desiredKnee = A + u * (L1 * cosAlpha) + inPlaneFwd * (L1 * sinAlpha);
    const float3 desiredFoot = A + u * d;

    // 1. Rotate Thigh so (A -> B) aligns with (A -> desiredKnee)
    {
        const float4x4 dR = makeRotationFromTo(B - A, desiredKnee - A);
        const float4x4 Rcur = orthonormalize3x3(worldMats[thighIdx]);
        const float4x4 dLocal = transpose3x3(Rcur) * dR * Rcur;
        if (ozzRuntime != nullptr) {
            ozzRuntime->postMultiplyLocalRotMat3(thighIdx, dLocal);
            ozzRuntime->runLocalToModelSubtree(thighIdx, worldMats);
        } else {
            localMats[thighIdx] = localMats[thighIdx] * dLocal;
            refreshSubtree(thighIdx);
        }
    }

    // 2. Rotate Calf so (B_cur -> C_cur) aligns with (B_cur -> desiredFoot)
    {
        const float3 Bcur = matrixTranslation(worldMats[calfIdx]);
        const float3 Ccur = matrixTranslation(worldMats[footIdx]);
        const float4x4 dR = makeRotationFromTo(Ccur - Bcur, desiredFoot - Bcur);
        const float4x4 Rcur = orthonormalize3x3(worldMats[calfIdx]);
        const float4x4 dLocal = transpose3x3(Rcur) * dR * Rcur;
        if (ozzRuntime != nullptr) {
            ozzRuntime->postMultiplyLocalRotMat3(calfIdx, dLocal);
            ozzRuntime->runLocalToModelSubtree(calfIdx, worldMats);
        } else {
            localMats[calfIdx] = localMats[calfIdx] * dLocal;
            refreshSubtree(calfIdx);
        }
    }

    (void)toeIdx;
}

void CharacterRigSubsystem::buildSmpPhysicsSystem(const scene::Scene& scene)
{
    smpBodyColliders_.clear();
    smpBodySampleVerts_.clear();
    smpBodySampleMorphs_.clear();
    smpChains_.clear();
    smpLateralLinks_.clear();
    smpLeaves_.clear();
    smpBoneMorphSummaries_.clear();
    smpMorphRadiusHash_ = 0;
    smpInitialized_ = false;
    smpResetPending_ = true;
    smpChainBoneTotal_ = 0u;

    const size_t totalBones = bones_.size();
    if (totalBones <= xpmsseBoneCount_ || xpmsseBoneCount_ == 0u) {
        return;
    }

    // ------------------------------------------------------------------------
    // 1. Gather per-custom-bone skinned vertex centroids, radii & morph summaries
    // ------------------------------------------------------------------------
    std::vector<float3> boneVertCentroidSum(totalBones, float3(0.0f));
    std::vector<float> boneVertWeightSum(totalBones, 0.0f);
    std::vector<float> boneVertMaxR(totalBones, 0.0f);
    std::vector<uint32_t> boneVertCount(totalBones, 0u);
    smpBoneMorphSummaries_.resize(totalBones);

    // Per custom bone: sliderIdx -> (sumWeight * delta, sumWeight)
    std::vector<std::unordered_map<uint32_t, std::pair<float3, float>>> customMorphAccum(totalBones);
    std::vector<bool> meshIsInnerBody(meshSkins_.size(), false);

    for (size_t mi = 0; mi < meshSkins_.size(); ++mi) {
        const auto& ms = meshSkins_[mi];
        if (ms.renderPrimitiveIndex < 0 ||
            static_cast<size_t>(ms.renderPrimitiveIndex) >= scene.renderPrimitives().size()) {
            continue;
        }
        const auto& rp = scene.renderPrimitives()[ms.renderPrimitiveIndex];
        if (rp.positions.size() != ms.vertexCount || ms.vertexCount == 0u) {
            continue;
        }

        uint32_t customInfluencedVerts = 0u;
        for (uint32_t vi = 0u; vi < ms.vertexCount; ++vi) {
            const float3 p = rp.positions[vi];
            const uint16_t* jp = &ms.joints[size_t(vi) * 4u];
            const float* wp = &ms.weights[size_t(vi) * 4u];
            bool vertHasCustom = false;
            for (int k = 0; k < 4; ++k) {
                const uint32_t bi = jp[k];
                const float w = wp[k];
                if (bi >= xpmsseBoneCount_ && bi < totalBones && bones_[bi].category != "VirtualEye" && w > 0.05f) {
                    vertHasCustom = true;
                    boneVertCentroidSum[bi] += p * w;
                    boneVertWeightSum[bi] += w;
                    boneVertCount[bi] += 1u;
                    const float3 bp = matrixTranslation(bones_[bi].restWorld);
                    boneVertMaxR[bi] = std::max(boneVertMaxR[bi], length(p - bp));

                    if (vi + 1u < ms.morphOffsets.size()) {
                        const uint32_t mBeg = ms.morphOffsets[vi];
                        const uint32_t mEnd = ms.morphOffsets[vi + 1u];
                        auto& accMap = customMorphAccum[bi];
                        for (uint32_t ei = mBeg; ei < mEnd && ei < ms.morphEntries.size(); ++ei) {
                            const auto& me = ms.morphEntries[ei];
                            const uint32_t sIdx = me.sliderAndNormal & 0xffu;
                            auto& pairVal = accMap[sIdx];
                            pairVal.first += float3(me.dx, me.dy, me.dz) * w;
                            pairVal.second += w;
                        }
                    }
                }
            }
            if (vertHasCustom) {
                ++customInfluencedVerts;
            }
        }

        // Non-SMP inner body / tight garment meshes fit anatomical body capsules cleanly
        const bool isHeadOrEye = containsCaseInsensitive(ms.meshName, "head") ||
            containsCaseInsensitive(ms.meshName, "eye") ||
            containsCaseInsensitive(ms.meshName, "lash") ||
            containsCaseInsensitive(ms.meshName, "brow") ||
            containsCaseInsensitive(ms.meshName, "hair") ||
            containsCaseInsensitive(ms.meshName, "mouth") ||
            containsCaseInsensitive(ms.meshName, "teeth") ||
            containsCaseInsensitive(ms.meshName, "hand") ||
            containsCaseInsensitive(ms.meshName, "glove");
        if (!isHeadOrEye && customInfluencedVerts * 20u < ms.vertexCount) {
            meshIsInnerBody[mi] = true;
        }
    }

    for (size_t bi = xpmsseBoneCount_; bi < totalBones; ++bi) {
        if (boneVertWeightSum[bi] <= 1e-4f) { continue; }
        auto& outList = smpBoneMorphSummaries_[bi];
        for (const auto& [sIdx, pairVal] : customMorphAccum[bi]) {
            if (pairVal.second > 1e-4f) {
                const float3 avg = pairVal.first * (1.0f / pairVal.second);
                if (dot(avg, avg) > 1e-8f) {
                    outList.push_back(SmpBoneMorphSummary{sIdx, avg});
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2. Build 11 Anatomical Lower/Mid-Body Collision Capsules on XPMSSE Bones
    // ------------------------------------------------------------------------
    auto addCollider = [&](int32_t boneIdx, float3 worldP0, float3 worldP1,
                           float defaultR, float minR, float maxR, float margin) {
        if (boneIdx < 0 || static_cast<size_t>(boneIdx) >= totalBones ||
            smpBodyColliders_.size() >= kMaxSmpBodyColliders) {
            return;
        }
        float4x4 invRest = bones_[boneIdx].restWorld;
        invRest.Invert();
        SmpBodyCollider col{};
        col.boneIdx = boneIdx;
        col.localP0 = transformPoint3x4(invRest, worldP0);
        col.localP1 = transformPoint3x4(invRest, worldP1);
        col.baseRadius = defaultR;
        col.liveRadius = defaultR;
        col.minRadius = minR;
        col.maxRadius = maxR;
        col.margin = margin;
        col.worldP0 = worldP0;
        col.worldP1 = worldP1;
        smpBodyColliders_.push_back(col);
    };

    auto restPosOf = [&](int32_t idx) -> float3 {
        return matrixTranslation(bones_[idx].restWorld);
    };

    if (bPelvis_ >= 0) {
        const float3 pPelv = restPosOf(bPelvis_);
        addCollider(bPelvis_, pPelv + float3(0.0f, -0.045f, -0.010f), pPelv + float3(0.0f, +0.055f, -0.015f),
            0.105f, 0.065f, 0.175f, 0.011f);
        const float3 pLButt = (bLButt_ >= 0) ? restPosOf(bLButt_) : (pPelv + float3(+0.062f, +0.045f, -0.110f));
        const float3 pRButt = (bRButt_ >= 0) ? restPosOf(bRButt_) : (pPelv + float3(-0.062f, +0.045f, -0.110f));
        // Glute capsules extend slightly down-forward toward upper hip/pelvis
        addCollider(bPelvis_, pLButt + float3(0.0f, -0.055f, +0.030f), pLButt + float3(0.0f, +0.015f, +0.025f),
            0.095f, 0.055f, 0.175f, 0.011f);
        addCollider(bPelvis_, pRButt + float3(0.0f, -0.055f, +0.030f), pRButt + float3(0.0f, +0.015f, +0.025f),
            0.095f, 0.055f, 0.175f, 0.011f);
    }
    if (bSpine_ >= 0 && bSpine1_ >= 0) {
        addCollider(bSpine_, restPosOf(bSpine_), restPosOf(bSpine1_), 0.105f, 0.065f, 0.185f, 0.010f);
    }
    if (bSpine1_ >= 0 && bSpine2_ >= 0) {
        addCollider(bSpine1_, restPosOf(bSpine1_), restPosOf(bSpine2_), 0.115f, 0.070f, 0.195f, 0.010f);
    }
    if (bLThigh_ >= 0 && bLCalf_ >= 0) {
        const float3 a = restPosOf(bLThigh_);
        const float3 b = restPosOf(bLCalf_);
        const float3 mid = a * 0.50f + b * 0.50f;
        addCollider(bLThigh_, a, mid, 0.092f, 0.055f, 0.165f, 0.012f);
        addCollider(bLThigh_, mid, b, 0.064f, 0.042f, 0.125f, 0.012f);
    }
    if (bRThigh_ >= 0 && bRCalf_ >= 0) {
        const float3 a = restPosOf(bRThigh_);
        const float3 b = restPosOf(bRCalf_);
        const float3 mid = a * 0.50f + b * 0.50f;
        addCollider(bRThigh_, a, mid, 0.092f, 0.055f, 0.165f, 0.012f);
        addCollider(bRThigh_, mid, b, 0.064f, 0.042f, 0.125f, 0.012f);
    }
    if (bLCalf_ >= 0 && bLFoot_ >= 0) {
        addCollider(bLCalf_, restPosOf(bLCalf_), restPosOf(bLFoot_), 0.056f, 0.036f, 0.105f, 0.011f);
    }
    if (bRCalf_ >= 0 && bRFoot_ >= 0) {
        addCollider(bRCalf_, restPosOf(bRCalf_), restPosOf(bRFoot_), 0.056f, 0.036f, 0.105f, 0.011f);
    }
    // Forearm + Hand capsules prevent side-blown skirts from clipping through lowered hands/wrists
    if (bLFArm_ >= 0 && bLHand_ >= 0) {
        const float3 a = restPosOf(bLFArm_);
        const float3 b = restPosOf(bLHand_);
        const float3 dir = normalize(b - a);
        addCollider(bLFArm_, a, b + dir * 0.085f, 0.042f, 0.034f, 0.068f, 0.012f);
    }
    if (bRFArm_ >= 0 && bRHand_ >= 0) {
        const float3 a = restPosOf(bRFArm_);
        const float3 b = restPosOf(bRHand_);
        const float3 dir = normalize(b - a);
        addCollider(bRFArm_, a, b + dir * 0.085f, 0.042f, 0.034f, 0.068f, 0.012f);
    }

    // Build bone-affinity bitmask so each sampled body vertex fits ONLY its anatomical collider(s)
    // (prevents hanging arms/hands or opposite thigh from inflating thigh/pelvis radii!)
    std::vector<uint16_t> boneColliderAffinity(xpmsseBoneCount_, 0u);
    for (uint32_t bi = 0u; bi < xpmsseBoneCount_; ++bi) {
        const std::string& bn = bones_[bi].name;
        for (size_t ci = 0; ci < smpBodyColliders_.size(); ++ci) {
            const int32_t cb = smpBodyColliders_[ci].boneIdx;
            bool match = (static_cast<int32_t>(bi) == cb);
            if (!match) {
                if (cb == bPelvis_ && (containsCaseInsensitive(bn, "pelvis") || containsCaseInsensitive(bn, "butt") ||
                                       containsCaseInsensitive(bn, "belly"))) {
                    match = true;
                } else if (cb == bSpine_ && (containsCaseInsensitive(bn, "spine [") || containsCaseInsensitive(bn, "belly") ||
                                             containsCaseInsensitive(bn, "pelvis"))) {
                    match = true;
                } else if (cb == bSpine1_ && (containsCaseInsensitive(bn, "spine1") || containsCaseInsensitive(bn, "spine2"))) {
                    match = true;
                } else if (cb == bLThigh_ && containsCaseInsensitive(bn, "l ") && containsCaseInsensitive(bn, "thigh")) {
                    match = true;
                } else if (cb == bRThigh_ && containsCaseInsensitive(bn, "r ") && containsCaseInsensitive(bn, "thigh")) {
                    match = true;
                } else if (cb == bLCalf_ && containsCaseInsensitive(bn, "l ") && containsCaseInsensitive(bn, "calf")) {
                    match = true;
                } else if (cb == bRCalf_ && containsCaseInsensitive(bn, "r ") && containsCaseInsensitive(bn, "calf")) {
                    match = true;
                }
            }
            if (match) {
                boneColliderAffinity[bi] |= static_cast<uint16_t>(1u << ci);
            }
        }
    }

    // Subsample inner-body vertices (~3,600 max) for fast exact rest & live morph radius fitting
    uint64_t totalInnerVerts = 0u;
    for (size_t mi = 0; mi < meshSkins_.size(); ++mi) {
        if (meshIsInnerBody[mi]) {
            totalInnerVerts += meshSkins_[mi].vertexCount;
        }
    }
    const uint32_t sampleStride = std::max<uint32_t>(1u, static_cast<uint32_t>(totalInnerVerts / 3600u));
    for (size_t mi = 0; mi < meshSkins_.size(); ++mi) {
        if (!meshIsInnerBody[mi]) { continue; }
        const auto& ms = meshSkins_[mi];
        const auto& rp = scene.renderPrimitives()[ms.renderPrimitiveIndex];
        for (uint32_t vi = 0u; vi < ms.vertexCount; vi += sampleStride) {
            const uint16_t primaryBone = ms.joints[size_t(vi) * 4u];
            if (primaryBone >= xpmsseBoneCount_) { continue; }
            const uint16_t aff = boneColliderAffinity[primaryBone];
            if (aff == 0u) { continue; }
            const float3 p = rp.positions[vi];
            uint16_t mask = 0u;
            for (size_t ci = 0; ci < smpBodyColliders_.size(); ++ci) {
                if ((aff & (1u << ci)) == 0u) { continue; }
                const auto& col = smpBodyColliders_[ci];
                float segT = 0.0f;
                const float3 cl = closestPointOnSegment(p, col.worldP0, col.worldP1, &segT);
                const float d = length(p - cl);
                if (d < col.maxRadius * 1.15f) {
                    mask |= static_cast<uint16_t>(1u << ci);
                }
            }
            if (mask == 0u) { continue; }
            SmpBodySampleVertex sv{};
            sv.restPos = p;
            sv.colliderMask = mask;
            if (vi + 1u < ms.morphOffsets.size()) {
                const uint32_t mBeg = ms.morphOffsets[vi];
                const uint32_t mEnd = ms.morphOffsets[vi + 1u];
                if (mEnd > mBeg && mEnd <= ms.morphEntries.size()) {
                    sv.morphOffset = static_cast<uint32_t>(smpBodySampleMorphs_.size());
                    sv.morphCount = mEnd - mBeg;
                    smpBodySampleMorphs_.insert(
                        smpBodySampleMorphs_.end(),
                        ms.morphEntries.begin() + mBeg,
                        ms.morphEntries.begin() + mEnd);
                }
            }
            smpBodySampleVerts_.push_back(sv);
        }
    }

    // Fit exact baseRadius from unmorphed rest inner-body surface
    {
        std::array<std::vector<float>, kMaxSmpBodyColliders> dists;
        for (const auto& sv : smpBodySampleVerts_) {
            for (size_t ci = 0; ci < smpBodyColliders_.size(); ++ci) {
                if ((sv.colliderMask & (1u << ci)) == 0u) { continue; }
                const auto& col = smpBodyColliders_[ci];
                const float d = length(sv.restPos - closestPointOnSegment(sv.restPos, col.worldP0, col.worldP1));
                dists[ci].push_back(d);
            }
        }
        for (size_t ci = 0; ci < smpBodyColliders_.size(); ++ci) {
            auto& dv = dists[ci];
            if (dv.size() >= 12u) {
                const size_t kIdx = std::min(dv.size() - 1u, (dv.size() * 88u) / 100u);
                std::nth_element(dv.begin(), dv.begin() + kIdx, dv.end());
                smpBodyColliders_[ci].baseRadius = std::clamp(
                    dv[kIdx], smpBodyColliders_[ci].minRadius, smpBodyColliders_[ci].maxRadius);
                smpBodyColliders_[ci].liveRadius = smpBodyColliders_[ci].baseRadius;
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3. Automatic Topology Classification: Multi-Joint Chains vs Leaf Springs
    // ------------------------------------------------------------------------
    std::vector<std::vector<int32_t>> customChildren(totalBones);
    for (size_t bi = xpmsseBoneCount_; bi < totalBones; ++bi) {
        const int32_t p = bones_[bi].parent;
        if (p >= static_cast<int32_t>(xpmsseBoneCount_) && static_cast<size_t>(p) < totalBones) {
            customChildren[p].push_back(static_cast<int32_t>(bi));
        }
    }

    // Compute subtree depth through custom children
    std::vector<uint32_t> subtreeDepth(totalBones, 0u);
    for (int pass = 0; pass < 16; ++pass) {
        bool changed = false;
        for (size_t bi = xpmsseBoneCount_; bi < totalBones; ++bi) {
            uint32_t best = 0u;
            for (int32_t ch : customChildren[bi]) {
                best = std::max(best, subtreeDepth[ch] + 1u);
            }
            if (best > subtreeDepth[bi]) {
                subtreeDepth[bi] = best;
                changed = true;
            }
        }
        if (!changed) { break; }
    }

    std::vector<uint8_t> assignedToChain(totalBones, 0u);

    // 3a. Extract all multi-joint articulated chains (depth >= 2 from a custom root)
    for (size_t bi = xpmsseBoneCount_; bi < totalBones; ++bi) {
        if (bones_[bi].category == "VirtualEye") { continue; }
        const int32_t p = bones_[bi].parent;
        if (p >= static_cast<int32_t>(xpmsseBoneCount_)) { continue; } // Not a custom root
        if (subtreeDepth[bi] < 2u) { continue; } // Depth 0/1 star accessories handled as leaf springs

        // Walk linear/branching chain via depth-first linear extraction
        std::vector<int32_t> chainBones;
        int32_t cur = static_cast<int32_t>(bi);
        while (cur >= 0 && static_cast<size_t>(cur) < totalBones && !assignedToChain[cur]) {
            chainBones.push_back(cur);
            assignedToChain[cur] = 1u;
            if (customChildren[cur].empty()) {
                break;
            }
            // Pick deepest child as primary continuation
            int32_t next = -1;
            uint32_t bestD = 0u;
            for (int32_t ch : customChildren[cur]) {
                if (!assignedToChain[ch] && (next < 0 || subtreeDepth[ch] > bestD)) {
                    next = ch;
                    bestD = subtreeDepth[ch];
                }
            }
            cur = next;
        }
        if (chainBones.size() < 3u) {
            for (int32_t cb : chainBones) { assignedToChain[cb] = 0u; }
            continue;
        }

        SmpChain ch{};
        ch.parentXpmsseBone = p;
        ch.rootHasSkinnedVerts = (boneVertCount[chainBones.front()] > 0u);
        const float3 rootPos = matrixTranslation(bones_[chainBones.front()].restWorld);
        ch.phaseOffset = std::atan2(rootPos.z, rootPos.x) * 1.7f + static_cast<float>(smpChains_.size()) * 0.41f;

        const size_t numReal = chainBones.size();
        ch.nodes.resize(numReal + 1u); // +1 virtual hem tip particle

        for (size_t k = 0; k < numReal; ++k) {
            SmpChainNode& nd = ch.nodes[k];
            nd.boneIdx = chainBones[k];
            const float3 wPos = matrixTranslation(bones_[nd.boneIdx].restWorld);
            nd.pos = wPos;
            nd.prevPos = wPos;
            nd.targetPos = wPos;
            nd.restColliderCap.fill(1e6f);

            const float u = static_cast<float>(k) / static_cast<float>(numReal);
            if (k == 0u) {
                nd.segmentLength = 0.0f;
                nd.invMass = 0.0f; // Kinematic waist/pelvis anchor
                nd.stiffnessWeight = 0.0f;
                nd.windWeight = 0.0f;
                nd.maxConeRad = 0.0f;
                nd.colliderBlend = 0.0f;
            } else {
                const float3 prevWPos = matrixTranslation(bones_[chainBones[k - 1u]].restWorld);
                nd.segmentLength = std::max(length(wPos - prevWPos), 0.005f);
                nd.invMass = 1.0f;
                // Waist hinge stays crisp & tailored; lower skirt hem becomes progressively softer
                nd.stiffnessWeight = (k == 1u) ? 2.60f : std::lerp(1.50f, 0.40f, std::pow(u, 0.85f));
                nd.windWeight = (k == 1u) ? 0.18f : std::pow(u, 1.10f);
                nd.maxConeRad = (k == 1u ? 16.0f : std::lerp(28.0f, 54.0f, u)) * kDegToRad;
                nd.colliderBlend = (k == 1u) ? 0.55f : 1.0f;
            }
        }

        // Virtual hem tip particle extending beyond the terminal real bone
        {
            const int32_t lastBone = chainBones.back();
            const float3 lastPos = matrixTranslation(bones_[lastBone].restWorld);
            const float3 prevPos = matrixTranslation(bones_[chainBones[numReal - 2u]].restWorld);
            float3 tipDir = lastPos - prevPos;
            float tipLen = std::clamp(length(tipDir), 0.035f, 0.075f);
            if (boneVertWeightSum[lastBone] > 1e-4f) {
                const float3 cent = boneVertCentroidSum[lastBone] * (1.0f / boneVertWeightSum[lastBone]);
                const float3 toCent = cent - lastPos;
                if (length(toCent) > 0.012f) {
                    tipDir = toCent;
                    tipLen = std::clamp(length(toCent) * 1.15f, 0.035f, 0.080f);
                }
            }
            const float tdLen = length(tipDir);
            const float3 tipWorld = lastPos + (tdLen > 1e-5f ? (tipDir * (tipLen / tdLen)) : float3(0.0f, -tipLen, 0.0f));
            float4x4 invLast = bones_[lastBone].restWorld;
            invLast.Invert();

            SmpChainNode& tip = ch.nodes[numReal];
            tip.boneIdx = -1;
            tip.segmentLength = tipLen;
            tip.restTipOffsetLocal = transformPoint3x4(invLast, tipWorld);
            tip.invMass = 1.0f;
            tip.stiffnessWeight = 0.35f;
            tip.windWeight = 1.0f;
            tip.maxConeRad = 58.0f * kDegToRad;
            tip.colliderBlend = 1.0f;
            tip.pos = tipWorld;
            tip.prevPos = tipWorld;
            tip.targetPos = tipWorld;
            tip.restColliderCap.fill(1e6f);
        }

        // Record exact rest-pose collider clearance caps (prevents rest-pose bulging!)
        for (size_t k = 1u; k < ch.nodes.size(); ++k) {
            SmpChainNode& nd = ch.nodes[k];
            for (size_t ci = 0; ci < smpBodyColliders_.size(); ++ci) {
                const auto& col = smpBodyColliders_[ci];
                const float d = length(nd.pos - closestPointOnSegment(nd.pos, col.worldP0, col.worldP1));
                if (d < col.baseRadius + col.margin) {
                    nd.restColliderCap[ci] = std::max(0.0f, d - 0.002f);
                } else {
                    nd.restColliderCap[ci] = 1e6f;
                }
            }
        }

        smpChainBoneTotal_ += static_cast<uint32_t>(numReal);
        smpChains_.push_back(std::move(ch));
    }

    // 3b. Automatically build lateral cloth ring/panel links between adjacent chains at matching depth
    for (size_t ci = 0; ci < smpChains_.size(); ++ci) {
        const auto& cA = smpChains_[ci];
        for (size_t k = 1u; k < cA.nodes.size(); ++k) {
            const float3 pA = cA.nodes[k].pos;
            struct Cand { uint16_t cj; float d; };
            std::vector<Cand> cands;
            for (size_t cj = ci + 1u; cj < smpChains_.size(); ++cj) {
                const auto& cB = smpChains_[cj];
                if (k >= cB.nodes.size()) { continue; }
                const float3 pB = cB.nodes[k].pos;
                const float d = length(pB - pA);
                if (d > 0.020f && d < 0.165f && std::abs(pB.y - pA.y) < 0.065f) {
                    cands.push_back(Cand{static_cast<uint16_t>(cj), d});
                }
            }
            std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.d < b.d; });
            const size_t maxLinks = std::min<size_t>(cands.size(), 2u);
            for (size_t li = 0; li < maxLinks; ++li) {
                SmpLateralLink lk{};
                lk.chainA = static_cast<uint16_t>(ci);
                lk.nodeA = static_cast<uint16_t>(k);
                lk.chainB = cands[li].cj;
                lk.nodeB = static_cast<uint16_t>(k);
                lk.restDist = cands[li].d;
                lk.compliance = 0.0012f;
                smpLateralLinks_.push_back(lk);
            }
        }
    }

    // 3c. Extract single-joint flutter leaves / collar & vine pendants
    for (size_t bi = xpmsseBoneCount_; bi < totalBones; ++bi) {
        if (bones_[bi].category == "VirtualEye") { continue; }
        if (assignedToChain[bi]) { continue; }
        if (!customChildren[bi].empty()) { continue; } // Unused star root (e.g. CollarL_00) stays kinematic
        if (boneVertCount[bi] == 0u || boneVertWeightSum[bi] <= 1e-4f) { continue; }

        const float3 bp = matrixTranslation(bones_[bi].restWorld);
        const float3 cent = boneVertCentroidSum[bi] * (1.0f / boneVertWeightSum[bi]);
        float3 dir = cent - bp;
        float dLen = length(dir);
        if (dLen < 0.006f) {
            const int32_t p = bones_[bi].parent;
            dir = (p >= 0) ? (bp - matrixTranslation(bones_[p].restWorld)) : float3(0.0f, -1.0f, 0.0f);
            dLen = length(dir);
        }
        const float tipLen = std::clamp(std::max(dLen * 1.15f, boneVertMaxR[bi] * 0.55f), 0.025f, 0.065f);
        const float3 tipWorld = bp + (dLen > 1e-5f ? (dir * (tipLen / dLen)) : float3(0.0f, -tipLen, 0.0f));
        float4x4 invB = bones_[bi].restWorld;
        invB.Invert();

        SmpLeafSpring lf{};
        lf.boneIdx = static_cast<int32_t>(bi);
        lf.parentBoneIdx = bones_[bi].parent;
        lf.tipOffsetLocal = transformPoint3x4(invB, tipWorld);
        lf.tipLength = tipLen;
        lf.phaseOffset = dot(bp, float3(13.7f, 7.3f, 11.1f)) + static_cast<float>(smpLeaves_.size()) * 0.63f;
        lf.maxSwingRad = 22.0f * kDegToRad;
        lf.tipPos = tipWorld;
        lf.tipVel = float3(0.0f);
        lf.prevPivotPos = bp;
        smpLeaves_.push_back(lf);
    }

    // Apply initial morph radii (e.g. if initialMorphOverrides were passed via CLI)
    updateBodyColliderRadiiFromMorphs();
    smpInitialized_ = true;
    smpResetPending_ = true;
}

void CharacterRigSubsystem::updateBodyColliderRadiiFromMorphs()
{
    if (smpBodyColliders_.empty() && smpChains_.empty()) {
        return;
    }
    const uint64_t mHash = morphWeights_.empty()
        ? 0ull
        : fnv1aHashBytes(morphWeights_.data(), morphWeights_.size() * sizeof(float));
    if (mHash == smpMorphRadiusHash_ && smpInitialized_) {
        return;
    }
    smpMorphRadiusHash_ = mHash;

    // 1. Update morph-coupled anatomical body capsule radii in rest space
    if (!smpBodySampleVerts_.empty() && !smpBodyColliders_.empty()) {
        // Compute rest-world endpoints of each collider from bones_.restWorld
        std::array<float3, kMaxSmpBodyColliders> rP0{};
        std::array<float3, kMaxSmpBodyColliders> rP1{};
        for (size_t ci = 0; ci < smpBodyColliders_.size(); ++ci) {
            const auto& col = smpBodyColliders_[ci];
            rP0[ci] = transformPoint3x4(bones_[col.boneIdx].restWorld, col.localP0);
            rP1[ci] = transformPoint3x4(bones_[col.boneIdx].restWorld, col.localP1);
        }

        std::array<std::vector<float>, kMaxSmpBodyColliders> dists;
        for (const auto& sv : smpBodySampleVerts_) {
            float3 p = sv.restPos;
            for (uint32_t k = 0u; k < sv.morphCount; ++k) {
                const auto& me = smpBodySampleMorphs_[sv.morphOffset + k];
                const uint32_t sIdx = me.sliderAndNormal & 0xffu;
                if (sIdx < morphWeights_.size()) {
                    const float w = morphWeights_[sIdx];
                    if (std::abs(w) > 1e-5f) {
                        p += float3(me.dx, me.dy, me.dz) * w;
                    }
                }
            }
            for (size_t ci = 0; ci < smpBodyColliders_.size(); ++ci) {
                if ((sv.colliderMask & (1u << ci)) == 0u) { continue; }
                const float d = length(p - closestPointOnSegment(p, rP0[ci], rP1[ci]));
                dists[ci].push_back(d);
            }
        }
        for (size_t ci = 0; ci < smpBodyColliders_.size(); ++ci) {
            auto& dv = dists[ci];
            if (dv.size() >= 12u) {
                const size_t kIdx = std::min(dv.size() - 1u, (dv.size() * 88u) / 100u);
                std::nth_element(dv.begin(), dv.begin() + kIdx, dv.end());
                smpBodyColliders_[ci].liveRadius = std::clamp(
                    dv[kIdx], smpBodyColliders_[ci].minRadius, smpBodyColliders_[ci].maxRadius);
            } else {
                smpBodyColliders_[ci].liveRadius = smpBodyColliders_[ci].baseRadius;
            }
        }
    }

    // 2. Update per-chain-node average morph delta (prevents double-counting morph growth on lock-step skirts)
    for (auto& ch : smpChains_) {
        for (size_t k = 0; k < ch.nodes.size(); ++k) {
            auto& nd = ch.nodes[k];
            const int32_t srcBone = (nd.boneIdx >= 0)
                ? nd.boneIdx
                : (k > 0u ? ch.nodes[k - 1u].boneIdx : -1);
            float3 avgDelta(0.0f);
            if (srcBone >= 0 && static_cast<size_t>(srcBone) < smpBoneMorphSummaries_.size()) {
                for (const auto& ms : smpBoneMorphSummaries_[srcBone]) {
                    if (ms.sliderIdx < morphWeights_.size()) {
                        avgDelta += ms.avgDelta * morphWeights_[ms.sliderIdx];
                    }
                }
            }
            nd.restMorphOffsetLocal = avgDelta;
        }
    }
}

void CharacterRigSubsystem::updateSmpBodyCollidersWorld()
{
    for (auto& col : smpBodyColliders_) {
        if (col.boneIdx >= 0 && static_cast<size_t>(col.boneIdx) < currentWorldMats_.size()) {
            const float4x4& w = currentWorldMats_[col.boneIdx];
            col.worldP0 = transformPoint3x4(w, col.localP0);
            col.worldP1 = transformPoint3x4(w, col.localP1);
        }
    }
}

void CharacterRigSubsystem::resetSmpStatesToCurrentPose()
{
    updateSmpBodyCollidersWorld();
    for (auto& ch : smpChains_) {
        for (size_t k = 0; k < ch.nodes.size(); ++k) {
            auto& nd = ch.nodes[k];
            float3 p(0.0f);
            if (nd.boneIdx >= 0) {
                p = matrixTranslation(currentWorldMats_[nd.boneIdx]);
            } else if (k > 0u && ch.nodes[k - 1u].boneIdx >= 0) {
                p = transformPoint3x4(currentWorldMats_[ch.nodes[k - 1u].boneIdx], nd.restTipOffsetLocal);
            }
            nd.pos = p;
            nd.prevPos = p;
            nd.targetPos = p;
            nd.vel = float3(0.0f);
        }
    }
    for (auto& lf : smpLeaves_) {
        if (lf.boneIdx < 0 || static_cast<size_t>(lf.boneIdx) >= currentWorldMats_.size()) { continue; }
        const float4x4& w = currentWorldMats_[lf.boneIdx];
        lf.prevPivotPos = matrixTranslation(w);
        lf.tipPos = transformPoint3x4(w, lf.tipOffsetLocal);
        lf.tipVel = float3(0.0f);
    }
    smpResetPending_ = false;
}

void CharacterRigSubsystem::stepSmpPhysics(float dtSeconds, float simTimeSeconds)
{
    if (!hasSmpPhysicsBodies()) {
        return;
    }

    updateBodyColliderRadiiFromMorphs();
    updateSmpBodyCollidersWorld();

    // Snapshot kinematic animated rest transforms of every SMP bone before physics override
    std::vector<std::vector<float4x4>> chainTargetWorlds(smpChains_.size());
    std::vector<float4x4> chainParentDeltaRot(smpChains_.size(), float4x4::Identity());
    for (size_t ci = 0; ci < smpChains_.size(); ++ci) {
        auto& ch = smpChains_[ci];
        auto& tw = chainTargetWorlds[ci];
        tw.resize(ch.nodes.size(), float4x4::Identity());
        if (ch.parentXpmsseBone >= 0 && static_cast<size_t>(ch.parentXpmsseBone) < currentWorldMats_.size()) {
            const float4x4 rCurr = orthonormalize3x3(currentWorldMats_[ch.parentXpmsseBone]);
            const float4x4 rRest = orthonormalize3x3(bones_[ch.parentXpmsseBone].restWorld);
            chainParentDeltaRot[ci] = rCurr * transpose3x3(rRest);
        }
        for (size_t k = 0; k < ch.nodes.size(); ++k) {
            auto& nd = ch.nodes[k];
            if (nd.boneIdx >= 0) {
                tw[k] = currentWorldMats_[nd.boneIdx];
                nd.targetPos = matrixTranslation(tw[k]);
            } else if (k > 0u) {
                nd.targetPos = transformPoint3x4(tw[k - 1u], nd.restTipOffsetLocal);
            }
        }
    }

    if (smpResetPending_) {
        resetSmpStatesToCurrentPose();
    }

    const float clampedDt = std::clamp(dtSeconds, 0.0f, 1.0f / 30.0f);
    const uint32_t totalSteps = (smpPrewarmRemaining_ > 0u)
        ? (smpPrewarmRemaining_ + (clampedDt > 1e-5f ? 1u : 0u))
        : (clampedDt > 1e-5f ? 1u : 0u);
    smpPrewarmRemaining_ = 0u;

    // M5.4A Couple world Root Motion translational airflow (-v_root) into SMP cloth aerodynamics
    // so walking/running in still studio air naturally trails skirt hems & ribbons behind the character.
    const float3 baseWind = effectiveWindVector() - float3(rootWorldVel_.x, 0.0f, rootWorldVel_.z) * 0.85f;
    const float windMag = length(baseWind);
    const float3 windDir = (windMag > 1e-4f) ? (baseWind * (1.0f / windMag)) : float3(1.0f, 0.0f, 0.0f);
    const float3 windPerp(-windDir.z, 0.0f, windDir.x);

    const float stiffScale = std::clamp(controls_.smpStiffness, 0.05f, 3.0f);
    const float dampRate = std::clamp(controls_.smpDamping, 0.5f, 15.0f);
    const float gravScale = std::clamp(controls_.smpGravityScale, 0.0f, 2.5f);
    const float turb = std::clamp(controls_.smpWindTurbulence, 0.0f, 1.5f);
    const bool useCollision = controls_.smpBodyCollisionEnabled && !smpBodyColliders_.empty();

    constexpr uint32_t kSubsteps = 4u;
    constexpr uint32_t kConstraintIters = 4u;

    float tCursor = simTimeSeconds;
    for (uint32_t stepIdx = 0u; stepIdx < totalSteps; ++stepIdx) {
        const float stepDt = (stepIdx + 1u == totalSteps && clampedDt > 1e-5f) ? clampedDt : (1.0f / 60.0f);
        const float subDt = stepDt / static_cast<float>(kSubsteps);
        const float dampFactor = std::exp(-dampRate * subDt);

        for (uint32_t sub = 0u; sub < kSubsteps; ++sub) {
            tCursor += subDt;

            // 1. Predict dynamic chain particle positions under spring + gravity + gusty wind
            for (size_t ci = 0; ci < smpChains_.size(); ++ci) {
                auto& ch = smpChains_[ci];
                if (ch.nodes.empty()) { continue; }
                ch.nodes[0].pos = ch.nodes[0].targetPos;
                ch.nodes[0].prevPos = ch.nodes[0].targetPos;
                ch.nodes[0].vel = float3(0.0f);

                for (size_t k = 1u; k < ch.nodes.size(); ++k) {
                    auto& nd = ch.nodes[k];
                    const float kSpring = 75.0f * stiffScale * nd.stiffnessWeight;
                    const float3 aSpring = (nd.targetPos - nd.pos) * kSpring;
                    const float3 aGrav(0.0f, -2.4f * gravScale * nd.windWeight, 0.0f);

                    float3 aWind(0.0f);
                    if (windMag > 1e-4f) {
                        const float sp = dot(nd.pos, float3(5.5f, 3.2f, 4.7f)) + ch.phaseOffset;
                        const float gust = 1.0f + turb * (
                            0.55f * std::sin(2.4f * tCursor + sp * 0.70f) +
                            0.30f * std::sin(5.3f * tCursor + sp * 1.40f + float(k) * 0.65f) +
                            0.15f * std::sin(9.1f * tCursor + float(k) * 1.30f + ch.phaseOffset * 2.0f));
                        const float flutter = turb * 0.35f *
                            std::sin(4.1f * tCursor + sp * 1.10f + float(k) * 0.90f);
                        const float lift = 0.24f * std::max(0.0f, gust);
                        const float drag = (0.70f * windMag + 0.24f * windMag * windMag) * nd.windWeight;
                        aWind = (windDir * std::max(0.0f, gust) + windPerp * flutter + float3(0.0f, lift, 0.0f)) * drag;
                    }

                    nd.vel += (aSpring + aGrav + aWind) * subDt;
                    nd.vel *= dampFactor;
                    nd.prevPos = nd.pos;
                    nd.pos += nd.vel * subDt;
                }
            }

            // 2. XPBD Constraint Projection (length + cone + lateral pleats + anatomical body collision)
            auto projectBodyCollisions = [&]() {
                if (!useCollision) { return; }
                for (size_t ci = 0; ci < smpChains_.size(); ++ci) {
                    auto& ch = smpChains_[ci];
                    const float4x4& pDeltaR = chainParentDeltaRot[ci];
                    for (size_t k = 1u; k < ch.nodes.size(); ++k) {
                        auto& nd = ch.nodes[k];
                        const float3 morphShiftW = transformVector3x3(pDeltaR, nd.restMorphOffsetLocal);
                        for (size_t colIdx = 0; colIdx < smpBodyColliders_.size(); ++colIdx) {
                            const auto& col = smpBodyColliders_[colIdx];
                            const float morphGrowth = std::max(0.0f, col.liveRadius - col.baseRadius);
                            const float rEff = std::min(col.liveRadius + col.margin, nd.restColliderCap[colIdx] + morphGrowth);
                            if (rEff <= 1e-4f) { continue; }
                            const float3 effPos = nd.pos + morphShiftW;
                            const float3 cl = closestPointOnSegment(effPos, col.worldP0, col.worldP1);
                            const float3 diff = effPos - cl;
                            const float dist2 = dot(diff, diff);
                            if (dist2 < rEff * rEff) {
                                float3 pushDir(0.0f, 0.0f, 1.0f);
                                float dist = std::sqrt(std::max(dist2, 0.0f));
                                if (dist > 1e-5f) {
                                    pushDir = diff * (1.0f / dist);
                                } else {
                                    const float3 fb = nd.targetPos - cl;
                                    const float fbl = length(fb);
                                    if (fbl > 1e-5f) { pushDir = fb * (1.0f / fbl); }
                                }
                                nd.pos += pushDir * ((rEff - dist) * nd.colliderBlend);
                            }
                        }
                        if (nd.pos.y < 0.015f) {
                            nd.pos.y = 0.015f;
                        }
                    }
                }
            };

            for (uint32_t iter = 0u; iter < kConstraintIters; ++iter) {
                // 2a. Segment inextensibility & cone swing limit
                for (auto& ch : smpChains_) {
                    if (ch.nodes.size() < 2u) { continue; }
                    ch.nodes[0].pos = ch.nodes[0].targetPos;
                    for (size_t k = 1u; k < ch.nodes.size(); ++k) {
                        auto& prev = ch.nodes[k - 1u];
                        auto& curr = ch.nodes[k];
                        float3 seg = curr.pos - prev.pos;
                        float segLen = length(seg);
                        const float3 restSeg = curr.targetPos - prev.targetPos;
                        const float restLen = std::max(length(restSeg), 1e-5f);
                        const float3 restDir = restSeg * (1.0f / restLen);

                        float3 dir = (segLen > 1e-5f) ? (seg * (1.0f / segLen)) : restDir;
                        const float cosMax = std::cos(curr.maxConeRad);
                        const float cosAng = dot(dir, restDir);
                        if (cosAng < cosMax) {
                            // Project dir onto cone boundary around restDir
                            float3 tang = dir - restDir * cosAng;
                            const float tLen = length(tang);
                            if (tLen > 1e-5f) {
                                tang = tang * (1.0f / tLen);
                                const float sinMax = std::sqrt(std::max(0.0f, 1.0f - cosMax * cosMax));
                                dir = normalize(restDir * cosMax + tang * sinMax);
                            } else {
                                dir = restDir;
                            }
                            curr.pos = prev.pos + dir * curr.segmentLength;
                            segLen = curr.segmentLength;
                        }

                        const float err = segLen - curr.segmentLength;
                        const float w0 = (k == 1u) ? 0.0f : 0.18f;
                        const float w1 = 1.0f - w0;
                        prev.pos += dir * (err * w0);
                        curr.pos -= dir * (err * w1);
                    }
                }

                // 2b. Soft lateral cloth panel / pleat links
                const float invSubDt2 = 1.0f / std::max(subDt * subDt, 1e-8f);
                for (const auto& lk : smpLateralLinks_) {
                    auto& nA = smpChains_[lk.chainA].nodes[lk.nodeA];
                    auto& nB = smpChains_[lk.chainB].nodes[lk.nodeB];
                    const float3 d = nB.pos - nA.pos;
                    const float len = length(d);
                    if (len < 1e-5f) { continue; }
                    const float minD = lk.restDist * 0.86f;
                    const float maxD = lk.restDist * 1.16f;
                    float C = 0.0f;
                    if (len < minD) { C = len - minD; }
                    else if (len > maxD) { C = len - maxD; }
                    else { continue; }
                    const float alpha = lk.compliance * invSubDt2;
                    const float corr = C / (2.0f + alpha);
                    const float3 dir = d * (1.0f / len);
                    nA.pos += dir * corr;
                    nB.pos -= dir * corr;
                }

                // 2c. Anatomical body capsules + floor
                projectBodyCollisions();
            }

            // Final strict top-down length lock + collision re-check (zero stretch, zero clipping)
            for (auto& ch : smpChains_) {
                if (ch.nodes.size() < 2u) { continue; }
                ch.nodes[0].pos = ch.nodes[0].targetPos;
                for (size_t k = 1u; k < ch.nodes.size(); ++k) {
                    const float3 seg = ch.nodes[k].pos - ch.nodes[k - 1u].pos;
                    const float sl = length(seg);
                    if (sl > 1e-5f) {
                        ch.nodes[k].pos = ch.nodes[k - 1u].pos + seg * (ch.nodes[k].segmentLength / sl);
                    }
                }
            }
            projectBodyCollisions();

            // 3. Derive XPBD velocities with speed clamp
            const float invSubDt = 1.0f / std::max(subDt, 1e-5f);
            for (auto& ch : smpChains_) {
                for (size_t k = 1u; k < ch.nodes.size(); ++k) {
                    auto& nd = ch.nodes[k];
                    nd.vel = (nd.pos - nd.prevPos) * invSubDt;
                    const float spd = length(nd.vel);
                    if (spd > 4.5f) {
                        nd.vel = nd.vel * (4.5f / spd);
                    }
                }
            }

            // 4. Single-joint leaf / vine / collar accessory rotational flutter springs
            if (controls_.smpLeafFlutterEnabled && !smpLeaves_.empty()) {
                const float kLeaf = 145.0f * stiffScale;
                const float leafDamp = std::exp(-std::max(2.0f, dampRate * 1.35f) * subDt);
                for (auto& lf : smpLeaves_) {
                    if (lf.boneIdx < 0 || static_cast<size_t>(lf.boneIdx) >= currentWorldMats_.size()) { continue; }
                    const float4x4& baseW = currentWorldMats_[lf.boneIdx];
                    const float3 pivot = matrixTranslation(baseW);
                    const float3 targetTip = transformPoint3x4(baseW, lf.tipOffsetLocal);

                    // Carry tip along with kinematic pivot shift + subtle inertial drag
                    const float3 pivotDelta = pivot - lf.prevPivotPos;
                    lf.tipPos += pivotDelta * 0.72f;
                    lf.prevPivotPos = pivot;

                    float3 aWind(0.0f);
                    if (windMag > 1e-4f) {
                        const float ph = lf.phaseOffset;
                        const float gust = 0.65f + turb * (
                            0.55f * std::sin(5.2f * tCursor + ph) +
                            0.45f * std::sin(11.7f * tCursor + ph * 1.9f));
                        const float flutter = (0.45f + 0.55f * turb) * std::sin(8.9f * tCursor + ph * 1.3f);
                        const float drag = 0.85f * windMag + 0.25f * windMag * windMag;
                        aWind = (windDir * gust + windPerp * flutter + float3(0.0f, 0.25f * flutter, 0.0f)) * drag;
                    }
                    const float3 aSpring = (targetTip - lf.tipPos) * kLeaf;
                    lf.tipVel += (aSpring + aWind) * subDt;
                    lf.tipVel *= leafDamp;
                    lf.tipPos += lf.tipVel * subDt;

                    // Lock stem length & angular flutter cone around pivot
                    const float3 restDir = normalize(targetTip - pivot);
                    float3 curVec = lf.tipPos - pivot;
                    const float curLen = length(curVec);
                    float3 curDir = (curLen > 1e-5f) ? (curVec * (1.0f / curLen)) : restDir;
                    const float cosMax = std::cos(lf.maxSwingRad);
                    const float cosAng = dot(curDir, restDir);
                    if (cosAng < cosMax) {
                        float3 tang = curDir - restDir * cosAng;
                        const float tLen = length(tang);
                        if (tLen > 1e-5f) {
                            const float sinMax = std::sqrt(std::max(0.0f, 1.0f - cosMax * cosMax));
                            curDir = normalize(restDir * cosMax + (tang * (1.0f / tLen)) * sinMax);
                        } else {
                            curDir = restDir;
                        }
                    }
                    lf.tipPos = pivot + curDir * lf.tipLength;
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 5. Parallel-Transport Twist-Free Bone World Matrix Reconstruction
    // ------------------------------------------------------------------------
    for (size_t ci = 0; ci < smpChains_.size(); ++ci) {
        const auto& ch = smpChains_[ci];
        const auto& tw = chainTargetWorlds[ci];
        if (ch.nodes.size() < 2u) { continue; }

        float4x4 rAccum = float4x4::Identity();
        if (ch.rootHasSkinnedVerts && ch.nodes[0].boneIdx >= 0) {
            const float3 restSeg0 = ch.nodes[1].targetPos - ch.nodes[0].targetPos;
            const float3 currSeg0 = ch.nodes[1].pos - ch.nodes[0].pos;
            rAccum = makeRotationFromTo(restSeg0, currSeg0);
            currentWorldMats_[ch.nodes[0].boneIdx] = setMatrixTranslation(
                rAccum * upper3x3Only(tw[0]), ch.nodes[0].pos);
        }

        for (size_t k = 1u; k + 1u < ch.nodes.size(); ++k) {
            const int32_t bIdx = ch.nodes[k].boneIdx;
            if (bIdx < 0) { continue; }
            const float3 restSeg = ch.nodes[k + 1u].targetPos - ch.nodes[k].targetPos;
            const float3 predSeg = transformVector3x3(rAccum, restSeg);
            const float3 currSeg = ch.nodes[k + 1u].pos - ch.nodes[k].pos;
            const float4x4 rDelta = makeRotationFromTo(predSeg, currSeg);
            rAccum = orthonormalize3x3(rDelta * rAccum);
            currentWorldMats_[bIdx] = setMatrixTranslation(rAccum * upper3x3Only(tw[k]), ch.nodes[k].pos);
        }
    }

    if (controls_.smpLeafFlutterEnabled) {
        for (const auto& lf : smpLeaves_) {
            if (lf.boneIdx < 0 || static_cast<size_t>(lf.boneIdx) >= currentWorldMats_.size()) { continue; }
            const float4x4& baseW = currentWorldMats_[lf.boneIdx];
            const float3 pivot = matrixTranslation(baseW);
            const float3 targetTip = transformPoint3x4(baseW, lf.tipOffsetLocal);
            const float4x4 rSwing = makeRotationFromTo(targetTip - pivot, lf.tipPos - pivot);
            currentWorldMats_[lf.boneIdx] = setMatrixTranslation(rSwing * upper3x3Only(baseW), pivot);
        }
    }

    float maxHemTrail = 0.0f;
    for (const auto& ch : smpChains_) {
        if (ch.nodes.size() >= 2u) {
            const auto& tip = ch.nodes.back();
            const float3 d = tip.pos - tip.targetPos;
            maxHemTrail = std::max(maxHemTrail, std::hypot(d.x, d.z));
        }
    }
    lastSmpHemTrailMeters_ = maxHemTrail;
    smpSimTimeSeconds_ = tCursor;
}

void CharacterRigSubsystem::buildSoftBodyPhysicsSystem()
{
    softBodyNodes_.clear();
    softBodyBreastBoneCount_ = 0u;
    softBodyGluteBoneCount_ = 0u;
    softBodyBellyBoneCount_ = 0u;
    softBodyResetPending_ = true;

    if (bones_.empty() || meshSkins_.empty()) {
        return;
    }

    // Count skinned vertices per bone so we bind strictly to bones that actually deform loaded meshes
    // (automatically handles 3BA 3-bone L/R Breast01..03 chains AND legacy 1-bone NPC L/R Breast rigs!)
    std::vector<uint32_t> boneVertCounts(bones_.size(), 0u);
    for (const auto& ms : meshSkins_) {
        for (uint32_t vi = 0u; vi < ms.vertexCount; ++vi) {
            const uint16_t* jp = &ms.joints[size_t(vi) * 4u];
            const float* wp = &ms.weights[size_t(vi) * 4u];
            for (int k = 0; k < 4; ++k) {
                if (jp[k] < bones_.size() && wp[k] > 0.05f) {
                    ++boneVertCounts[jp[k]];
                }
            }
        }
    }

    auto findExactBone = [&](std::string_view name) -> int32_t {
        for (const auto& b : bones_) {
            if (b.name == name) {
                return static_cast<int32_t>(b.index);
            }
        }
        return -1;
    };

    auto makeAnchorLocalRef = [&](int32_t anchorIdx, float3 worldRefPos) -> float3 {
        float4x4 invAnchor = bones_[anchorIdx].restWorld;
        invAnchor.Invert();
        return transformPoint3x4(invAnchor, worldRefPos);
    };

    // 1. Left & Right Breast Soft-Body Chains (anchor: Spine2)
    auto addBreastSide = [&](SoftBodyRegion region, bool isLeft) {
        if (bSpine2_ < 0) { return; }
        const int32_t b3ba1 = findExactBone(isLeft ? "L Breast01" : "R Breast01");
        const int32_t b3ba2 = findExactBone(isLeft ? "L Breast02" : "R Breast02");
        const int32_t b3ba3 = findExactBone(isLeft ? "L Breast03" : "R Breast03");
        const int32_t bLeg0 = findExactBone(isLeft ? "NPC L Breast" : "NPC R Breast");
        const int32_t bLeg1 = findExactBone(isLeft ? "NPC L Breast01" : "NPC R Breast01");

        std::vector<SoftBodyBoneTarget> targets;
        float3 refPos(0.0f);
        const float yawSign = isLeft ? 1.0f : 1.0f; // +X disp yaws +Y on both sides
        const bool has3ba = (b3ba1 >= 0 && boneVertCounts[b3ba1] > 0u) ||
                            (b3ba2 >= 0 && boneVertCounts[b3ba2] > 0u) ||
                            (b3ba3 >= 0 && boneVertCounts[b3ba3] > 0u);
        if (has3ba) {
            if (b3ba1 >= 0 && boneVertCounts[b3ba1] > 0u) {
                targets.push_back({b3ba1, 0.30f, 0.00f, 3.2f, 2.2f * yawSign});
                refPos = matrixTranslation(bones_[b3ba1].restWorld);
            }
            if (b3ba2 >= 0 && boneVertCounts[b3ba2] > 0u) {
                targets.push_back({b3ba2, 0.72f, 0.30f, 5.2f, 3.4f * yawSign});
                refPos = matrixTranslation(bones_[b3ba2].restWorld);
            }
            if (b3ba3 >= 0 && boneVertCounts[b3ba3] > 0u) {
                targets.push_back({b3ba3, 1.00f, 0.70f, 6.8f, 4.2f * yawSign});
            }
        } else {
            if (bLeg0 >= 0 && boneVertCounts[bLeg0] > 0u) {
                targets.push_back({bLeg0, 0.85f, 0.00f, 4.8f, 3.0f * yawSign});
                refPos = matrixTranslation(bones_[bLeg0].restWorld);
            }
            if (bLeg1 >= 0 && boneVertCounts[bLeg1] > 0u) {
                targets.push_back({bLeg1, 1.00f, 0.50f, 6.2f, 3.8f * yawSign});
                if (dot(refPos, refPos) < 1e-6f) {
                    refPos = matrixTranslation(bones_[bLeg1].restWorld);
                }
            }
        }
        if (targets.empty()) { return; }

        SoftBodyNode node{};
        node.region = region;
        node.anchorBoneIdx = bSpine2_;
        node.anchorLocalRef = makeAnchorLocalRef(bSpine2_, refPos);
        node.baseFreqRad = float3(17.5f, 14.5f, 20.5f);
        node.baseDampingRatio = 0.44f; // Controlled realistic damped settle (~1.5 cycles)
        node.maxNegMeters = float3(-0.0065f, -0.0115f, -0.0045f);
        node.maxPosMeters = float3(+0.0065f, +0.0085f, +0.0055f);
        node.gravitySensitivity = 0.32f;
        node.inertialGain = 1.05f;
        node.targets = std::move(targets);
        softBodyBreastBoneCount_ += static_cast<uint32_t>(node.targets.size());
        softBodyNodes_.push_back(std::move(node));
    };
    addBreastSide(SoftBodyRegion::LeftBreast, true);
    addBreastSide(SoftBodyRegion::RightBreast, false);

    // 2. Left & Right Glute Soft-Body Nodes (anchor: Pelvis)
    auto addGluteSide = [&](SoftBodyRegion region, int32_t buttBoneIdx) {
        if (bPelvis_ < 0 || buttBoneIdx < 0 || static_cast<size_t>(buttBoneIdx) >= bones_.size() ||
            boneVertCounts[buttBoneIdx] == 0u) {
            return;
        }
        SoftBodyNode node{};
        node.region = region;
        node.anchorBoneIdx = bPelvis_;
        node.anchorLocalRef = makeAnchorLocalRef(bPelvis_, matrixTranslation(bones_[buttBoneIdx].restWorld));
        node.baseFreqRad = float3(21.0f, 17.5f, 22.0f);
        node.baseDampingRatio = 0.50f;
        node.maxNegMeters = float3(-0.0040f, -0.0070f, -0.0045f);
        node.maxPosMeters = float3(+0.0040f, +0.0055f, +0.0045f);
        node.gravitySensitivity = 0.22f;
        node.inertialGain = 0.90f;
        node.targets.push_back({buttBoneIdx, 1.0f, 0.0f, -3.2f, 2.0f});
        ++softBodyGluteBoneCount_;
        softBodyNodes_.push_back(std::move(node));
    };
    addGluteSide(SoftBodyRegion::LeftGlute, bLButt_);
    addGluteSide(SoftBodyRegion::RightGlute, bRButt_);

    // 3. Belly Soft-Body & Diaphragmatic Breathing Node (anchor: Spine1)
    if (bSpine1_ >= 0 && bBelly_ >= 0 && static_cast<size_t>(bBelly_) < bones_.size() &&
        boneVertCounts[bBelly_] > 0u) {
        SoftBodyNode node{};
        node.region = SoftBodyRegion::Belly;
        node.anchorBoneIdx = bSpine1_;
        node.anchorLocalRef = makeAnchorLocalRef(bSpine1_, matrixTranslation(bones_[bBelly_].restWorld));
        node.baseFreqRad = float3(20.0f, 18.0f, 18.0f);
        node.baseDampingRatio = 0.55f;
        node.maxNegMeters = float3(-0.0030f, -0.0040f, -0.0035f);
        node.maxPosMeters = float3(+0.0030f, +0.0035f, +0.0045f);
        node.gravitySensitivity = 0.15f;
        node.inertialGain = 0.65f;
        node.targets.push_back({bBelly_, 1.0f, 0.0f, 0.0f, 0.0f});
        softBodyBellyBoneCount_ = 1u;
        softBodyNodes_.push_back(std::move(node));
    }
}

void CharacterRigSubsystem::stepSoftBodyPhysics(float dtSeconds, float breathPhase)
{
    if (softBodyNodes_.empty()) {
        return;
    }

    // Subtle morph-coupled mass scaling (larger Breasts/BigButt morphs carry slightly more inertia)
    auto findMorphVal = [&](std::string_view name) -> float {
        for (const auto& s : morphSliders_) {
            if (s.name == name && s.index < morphWeights_.size()) {
                return morphWeights_[s.index];
            }
        }
        return 0.0f;
    };
    const float breastMassScale = std::clamp(
        1.0f + 0.30f * findMorphVal("Breasts") + 0.15f * findMorphVal("BreastsNewSH") - 0.25f * findMorphVal("BreastsSmall"),
        0.72f, 1.45f);
    const float gluteMassScale = std::clamp(
        1.0f + 0.28f * findMorphVal("BigButt") + 0.12f * findMorphVal("Butt") - 0.22f * findMorphVal("ButtSmall"),
        0.75f, 1.40f);

    const float ampScale = std::clamp(controls_.softBodyAmplitude, 0.0f, 2.0f);
    const float stiffMult = std::clamp(controls_.softBodyStiffness, 0.35f, 2.5f);
    const float dampMult = std::clamp(controls_.softBodyDamping, 0.35f, 2.0f);
    const float clampedDt = std::clamp(dtSeconds, 0.0f, 1.0f / 30.0f);
    constexpr uint32_t kSubsteps = 4u;

    for (auto& node : softBodyNodes_) {
        if (node.anchorBoneIdx < 0 || static_cast<size_t>(node.anchorBoneIdx) >= currentWorldMats_.size()) {
            continue;
        }
        const float4x4& anchorW = currentWorldMats_[node.anchorBoneIdx];
        const float4x4 anchorR = orthonormalize3x3(anchorW);
        const float4x4 restAnchorR = orthonormalize3x3(bones_[node.anchorBoneIdx].restWorld);
        // R_delta maps canonical anatomical axes (+X Left, +Y Up, +Z Forward) to live world space
        const float4x4 rDelta = anchorR * transpose3x3(restAnchorR);
        const float4x4 rDeltaT = transpose3x3(rDelta);

        const float3 anchorPosW = transformPoint3x4(anchorW, node.anchorLocalRef);

        if (!node.stateValid || softBodyResetPending_) {
            node.prevAnchorWorldPos = anchorPosW;
            node.prevAnchorWorldVel = float3(0.0f);
            node.dispLocal = float3(0.0f);
            node.velLocal = float3(0.0f);
            node.tipDispLocal = float3(0.0f);
            node.tipVelLocal = float3(0.0f);
            node.stateValid = true;
        }

        const bool isBreast = (node.region == SoftBodyRegion::LeftBreast || node.region == SoftBodyRegion::RightBreast);
        const bool isGlute = (node.region == SoftBodyRegion::LeftGlute || node.region == SoftBodyRegion::RightGlute);
        const float massScale = isBreast ? breastMassScale : (isGlute ? gluteMassScale : 1.0f);
        const float freqScale = std::sqrt(stiffMult / massScale);
        const float envScale = ampScale * std::sqrt(massScale);

        if (clampedDt > 1e-5f && ampScale > 1e-4f) {
            float3 currVelW = (anchorPosW - node.prevAnchorWorldPos) * (1.0f / clampedDt);
            const float vLen = length(currVelW);
            if (vLen > 2.8f) { currVelW = currVelW * (2.8f / vLen); }

            float3 accelW = (currVelW - node.prevAnchorWorldVel) * (1.0f / clampedDt);
            const float aLen = length(accelW);
            if (aLen > 16.0f) { accelW = accelW * (16.0f / aLen); }

            node.prevAnchorWorldPos = anchorPosW;
            node.prevAnchorWorldVel = currVelW;

            // Differential tilt gravity (0 in upright neutral rest pose, shifts smoothly on lean/sway)
            const float3 gWorld(0.0f, -9.81f, 0.0f);
            const float3 dgAnat = transformVector3x3(rDeltaT, gWorld) - gWorld;
            const float3 aInertialAnat = transformVector3x3(rDeltaT, -accelW) * (node.inertialGain * ampScale);
            const float3 aExt = aInertialAnat + dgAnat * (node.gravitySensitivity * ampScale);

            const float3 omega = node.baseFreqRad * freqScale;
            const float zeta = std::clamp(node.baseDampingRatio * dampMult, 0.18f, 1.35f);
            const float3 minB = node.maxNegMeters * envScale;
            const float3 maxB = node.maxPosMeters * envScale;
            const float subDt = clampedDt / static_cast<float>(kSubsteps);

            for (uint32_t sub = 0u; sub < kSubsteps; ++sub) {
                const float3 aSpring(
                    -omega.x * omega.x * node.dispLocal.x - 2.0f * zeta * omega.x * node.velLocal.x,
                    -omega.y * omega.y * node.dispLocal.y - 2.0f * zeta * omega.y * node.velLocal.y,
                    -omega.z * omega.z * node.dispLocal.z - 2.0f * zeta * omega.z * node.velLocal.z);
                node.velLocal += (aSpring + aExt) * subDt;
                node.dispLocal += node.velLocal * subDt;

                // Strict anatomical bounding clamp with outward velocity absorption
                auto clampAxis = [](float& x, float& v, float lo, float hi) {
                    if (x < lo) { x = lo; if (v < 0.0f) { v *= -0.15f; } }
                    else if (x > hi) { x = hi; if (v > 0.0f) { v *= -0.15f; } }
                };
                clampAxis(node.dispLocal.x, node.velLocal.x, minB.x, maxB.x);
                clampAxis(node.dispLocal.y, node.velLocal.y, minB.y, maxB.y);
                clampAxis(node.dispLocal.z, node.velLocal.z, minB.z, maxB.z);

                // Subtle secondary follow-through spring for 3BA outer Breast02/03 tip lag
                if (isBreast) {
                    const float wTip = 22.0f * freqScale;
                    const float zTip = std::clamp(0.48f * dampMult, 0.20f, 1.30f);
                    const float3 aTip = (node.dispLocal - node.tipDispLocal) * (wTip * wTip) -
                                        node.tipVelLocal * (2.0f * zTip * wTip);
                    node.tipVelLocal += aTip * subDt;
                    node.tipDispLocal += node.tipVelLocal * subDt;
                    clampAxis(node.tipDispLocal.x, node.tipVelLocal.x, minB.x * 1.1f, maxB.x * 1.1f);
                    clampAxis(node.tipDispLocal.y, node.tipVelLocal.y, minB.y * 1.1f, maxB.y * 1.1f);
                    clampAxis(node.tipDispLocal.z, node.tipVelLocal.z, minB.z * 1.1f, maxB.z * 1.1f);
                }
            }
        } else {
            node.prevAnchorWorldPos = anchorPosW;
        }

        // Diaphragmatic belly forward expansion coupled directly with live thoracic breathing
        float3 extraBreathAnat(0.0f);
        if (node.region == SoftBodyRegion::Belly && controls_.breathingEnabled) {
            extraBreathAnat.z = 0.0026f * breathPhase;
        }

        // Apply controlled displacement + micro-tilt cleanly to each target bone's world matrix
        for (const auto& tgt : node.targets) {
            if (tgt.boneIdx < 0 || static_cast<size_t>(tgt.boneIdx) >= currentWorldMats_.size()) {
                continue;
            }
            const float3 blendedAnat =
                node.dispLocal * (1.0f - tgt.lagWeight) +
                node.tipDispLocal * tgt.lagWeight;
            const float3 dAnat = blendedAnat * tgt.dispWeight + extraBreathAnat;
            if (dot(dAnat, dAnat) < 1e-11f) {
                continue;
            }

            const float3 dWorld = transformVector3x3(rDelta, dAnat);
            float4x4& curW = currentWorldMats_[tgt.boneIdx];
            const float3 newPos = matrixTranslation(curW) + dWorld;

            // Gentle anatomically-clamped pitch & yaw micro-rotation (<= 6.5 deg)
            const float pitchRad = std::clamp(-dAnat.y * tgt.pitchScaleRadPerM, -0.11f, 0.11f);
            const float yawRad = std::clamp(dAnat.x * tgt.yawScaleRadPerM, -0.09f, 0.09f);
            float4x4 rTilt = float4x4::Identity();
            if (std::abs(pitchRad) > 1e-5f || std::abs(yawRad) > 1e-5f) {
                const float3 axisX = transformVector3x3(rDelta, float3(1.0f, 0.0f, 0.0f));
                const float3 axisY = transformVector3x3(rDelta, float3(0.0f, 1.0f, 0.0f));
                rTilt = makeRotationAxisAngle(axisY, yawRad) * makeRotationAxisAngle(axisX, pitchRad);
            }
            curW = setMatrixTranslation(rTilt * upper3x3Only(curW), newPos);
        }
    }

    float maxSoftDisp = 0.0f;
    for (const auto& node : softBodyNodes_) {
        maxSoftDisp = std::max(maxSoftDisp, length(node.dispLocal));
    }
    lastSoftBodyMaxDispMeters_ = maxSoftDisp;
    softBodyResetPending_ = false;
}

void CharacterRigSubsystem::evaluatePose(float dtSeconds, bool& outGeometryChanged)
{
    outGeometryChanged = false;
    if (!rigLoaded_ || bones_.empty()) {
        return;
    }

    const float t = (controls_.fixedTimeSeconds >= 0.0f) ? controls_.fixedTimeSeconds : animTimeSeconds_;

    // Resolve effective high-heel mode
    HighHeelPostureMode hhMode = controls_.highHeelMode;
    if (hhMode == HighHeelPostureMode::Auto) {
        hhMode = manifestHighHeelMode_;
    }

    const bool smpActive = controls_.enabled && controls_.smpPhysicsEnabled && hasSmpPhysicsBodies();
    const bool softBodyActive = controls_.enabled && controls_.softBodyEnabled && hasSoftBodyBones();
    const bool clipModeActive = controls_.enabled &&
        controls_.posePreset == CharacterPosePreset::AnimationClip &&
        activeClip_ && (activeClip_->valid() || activeClipOzzId_ != UINT32_MAX);
    const bool stateMachineActive = controls_.enabled &&
        controls_.posePreset == CharacterPosePreset::AnimationStateMachine;
    const bool anyClipDrivenMode = clipModeActive || stateMachineActive;
    const bool clipPlayingActive = clipModeActive && controls_.clipPlaying;
    const bool smPlayingActive = stateMachineActive && (controls_.clipPlaying || smBlendActive_);
    const bool walkActive = controls_.enabled && controls_.posePreset == CharacterPosePreset::CatwalkWalk;
    const bool idleMicroActive = controls_.enabled && controls_.idleMicroMotionEnabled &&
        controls_.idleMicroMotionScale > 1e-4f &&
        (controls_.posePreset == CharacterPosePreset::RelaxedStudio ||
         controls_.posePreset == CharacterPosePreset::Runway);
    const bool facialActive = controls_.enabled && controls_.facialAnimationEnabled &&
        (hasFacialMorphs() || hasEyeRig());
    const bool autoBlinkActive = facialActive && hasFacialMorphs() &&
        (controls_.autoBlinkEnabled || (manualBlinkTriggerStart_ > -50.0f && (t - manualBlinkTriggerStart_) < 0.30f)) &&
        controls_.manualBlinkOverride < 1e-4f;
    const bool eyeSaccadeActive = facialActive && hasEyeRig() && controls_.eyeMicroSaccadesEnabled &&
        controls_.eyeSaccadeAmplitudeDeg > 1e-4f;
    const bool facialPerfRequested = facialActive && hasFacialMorphs() &&
        controls_.facialPerformancePreset != CharacterFacialPerformancePreset::Off;
    if (facialPerfRequested) {
        rebuildFacialPerformanceIfNeeded();
    }
    const bool facialPerfActive = facialPerfRequested && !facialPerfCues_.empty() && facialPerfTotalSec_ > 1e-4f;
    const bool facialPerfPlayingActive = facialPerfActive && controls_.facialPerformancePlaying;
    const bool propInteractRequested = controls_.enabled && controls_.handIkEnabled &&
        controls_.propInteractMode != CharacterPropInteractMode::Off &&
        !propPedestals_.empty();
    const bool motionControlActive = controls_.enabled &&
        controls_.motionControlMode != CharacterMotionControlMode::Off &&
        !propInteractRequested;
    const bool rootMotionActive = controls_.enabled &&
        (controls_.rootMotionMode != CharacterRootMotionMode::InPlace || propInteractRequested || motionControlActive);
    const bool deadBlendRunning = controls_.enabled && controls_.deadBlendingEnabled &&
        ozzRuntime_.deadBlendStatus().active;
    const bool continuousTimeActive = controls_.breathingEnabled || walkActive || idleMicroActive ||
        clipPlayingActive || smPlayingActive || facialPerfPlayingActive || crossFadeActive_ ||
        smpActive || softBodyActive || autoBlinkActive || eyeSaccadeActive ||
        (rootMotionActive && controls_.clipPlaying) || propInteractRequested ||
        motionControlActive || deadBlendRunning;

    const float clipSpeed = std::clamp(controls_.clipPlaybackSpeed, 0.05f, 3.0f);
    if (stateMachineActive) {
        initDefaultStateMachineBindings();
        rebuildTimelineIfNeeded();
    }
    const float sampleClipTime = clipModeActive
        ? activeClip_->wrapOrClampTime(
            (controls_.fixedTimeSeconds >= 0.0f) ? (controls_.fixedTimeSeconds * clipSpeed) : clipTimeSeconds_,
            controls_.clipLoop)
        : 0.0f;
    const float smTimelineSampleTime = (stateMachineActive && controls_.animTimelinePreset != CharacterAnimTimelinePreset::Off &&
        smTimelineTotalSec_ > 1e-4f)
        ? [&]() -> float {
            const float raw = (controls_.fixedTimeSeconds >= 0.0f) ? (controls_.fixedTimeSeconds * clipSpeed) : smTimelineTimeSec_;
            if (controls_.animTimelineLoop) {
                float w = std::fmod(raw, smTimelineTotalSec_);
                if (w < 0.0f) { w += smTimelineTotalSec_; }
                return w;
            }
            return std::clamp(raw, 0.0f, smTimelineTotalSec_);
        }()
        : 0.0f;
    const float facialPerfSpeed = std::clamp(controls_.facialPerformanceSpeed, 0.25f, 2.0f);
    const bool facialPerfSlavedToBody = facialPerfActive && controls_.facialPerformanceSyncBodyTimeline &&
        stateMachineActive && controls_.animTimelinePreset != CharacterAnimTimelinePreset::Off &&
        smTimelineTotalSec_ > 1e-4f;
    const float facialPerfSampleTime = facialPerfActive
        ? (facialPerfSlavedToBody
            ? smTimelineSampleTime
            : ((controls_.fixedTimeSeconds >= 0.0f) ? (controls_.fixedTimeSeconds * facialPerfSpeed) : facialPerfTimeSec_))
        : 0.0f;
    const float crossFadeAlpha = (crossFadeActive_ && crossFadeDurationSec_ > 1e-5f)
        ? animQuinticSmoothstep(crossFadeElapsedSec_ / crossFadeDurationSec_)
        : 1.0f;

    const float proceduralBlinkFrac = facialActive && hasFacialMorphs()
        ? ((controls_.manualBlinkOverride > 1e-4f)
            ? std::clamp(controls_.manualBlinkOverride, 0.0f, 1.0f)
            : evalProceduralBlink(t, controls_.blinkIntervalSeconds, controls_.autoBlinkEnabled, manualBlinkTriggerStart_))
        : 0.0f;
    float saccYawDeg = 0.0f;
    float saccPitchDeg = 0.0f;
    if (eyeSaccadeActive) {
        evalMicroSaccadeDeg(t, controls_.eyeSaccadeAmplitudeDeg, saccYawDeg, saccPitchDeg);
    }

    // Compute exact deterministic pose hash so static captures skip redundant CLAS rebuilds
    struct PoseParamsKey {
        uint8_t enabled;
        uint8_t preset;
        uint8_t hhMode;
        uint8_t legIk;
        uint8_t dqs;
        uint8_t breathing;
        uint8_t smpEnabled;
        uint8_t softBodyEnabled;
        uint8_t idleMicroEnabled;
        uint8_t facialEnabled;
        uint8_t eyeGazeMode;
        uint8_t hasGazeCam;
        uint8_t clipFloorIk;
        uint8_t clipBreath;
        uint8_t clipLoop;
        uint8_t crossFade;
        uint8_t rigLogicActive;
        uint8_t headGazeEnabled;
        uint8_t breathLipEnabled;
        uint8_t smActive;
        uint8_t smTimeline;
        uint8_t smApplyYaw;
        uint8_t smBlend;
        uint8_t fpActive;
        uint8_t fpPreset;
        uint8_t fpSpeech;
        uint8_t fpHeadGaze;
        uint8_t ozzActive;
        uint8_t ozzPartialMask;
        uint8_t ozzAdditiveEnabled;
        uint8_t ozzAdditiveMask;
        uint8_t ozzTwoBoneIk;
        uint8_t ozzAimIk;
        uint8_t ozzFootLock;
        uint8_t ozzFootAnkleAlign;
        uint8_t rootMotionMode;
        uint8_t rootCircleCw;
        uint8_t terrainActiveKey;
        uint8_t terrainModeKey;
        uint8_t handIkEnabledKey;
        uint8_t handrailContactKey;
        uint8_t worldReachEnabledKey;
        uint8_t worldReachRightKey;
        uint8_t worldReachGazeKey;
        uint8_t handheldPropKey;
        uint8_t propPendulumKey;
        uint8_t propTwoHandKey;
        uint8_t inertialPostureKey;
        uint8_t strideWarpKey;
        uint8_t orientWarpKey;
        uint8_t turnInPlaceKey;
        uint8_t propInteractModeKey;
        uint8_t propInteractSrcKey;
        uint8_t propInteractDstKey;
        uint8_t propInteractAutoXferKey;
        uint8_t propInteractPrefRKey;
        uint8_t propInteractGazeKey;
        uint8_t deadBlendEnabledKey;
        uint8_t motionControlModeKey;
        uint8_t motionBackendKindKey;
        uint8_t lmmStyleMorphKey;
        uint64_t clipSerial;
        uint64_t smSerial;
        uint64_t fpSerial;
        uint64_t rigLogicSerial;
        float procHeel;
        float rootSpeedScaleKey;
        float rootRunwayLenKey;
        float rootCircleRadKey;
        float rootPosXKey;
        float rootPosYKey;
        float rootPosZKey;
        float rootYawKey;
        float terrainNormalAlignKey;
        float terrainMaxSlopeKey;
        float terrainMaxPelvisDropKey;
        float armIkSoftenKey;
        float armClavicleLeadKey;
        float forearmTwistDistKey;
        float handrailWeightKey;
        float worldReachWeightKey;
        float worldReachXKey;
        float worldReachYKey;
        float worldReachZKey;
        float propPendulumAmpKey;
        float inertialStrengthKey;
        float inertialMaxPitchKey;
        float inertialMaxBankKey;
        float inertialSlopeGainKey;
        float inertialPropGainKey;
        float strideWarpStrengthKey;
        float orientWarpMaxDegKey;
        float turnInPlaceTriggerKey;
        float turnInPlaceDwellKey;
        float propInteractSpeedKey;
        float propInteractBendKey;
        float ozzPartialWeightKey;
        float ozzPartialTimeKey;
        float ozzAdditiveWeightKey;
        float ozzAdditiveTimeKey;
        float ozzLegSoftenKey;
        float ozzFootLockWeightKey;
        float ozzFootAnkleAlignKey;
        float ozzFootPelvisDropKey;
        float breathPhase;
        float breathLipKey;
        float timeKey;
        float clipTimeKey;
        float smTimeKey;
        float smBlendKey;
        float fpTimeKey;
        float fpIntensityKey;
        float fpSpeechKey;
        float crossFadeKey;
        float blinkKey;
        float eyeYawKey;
        float eyePitchKey;
        float gazeFollowKey;
        float eyelidYawCoupleKey;
        float gazeBrowLiftKey;
        float headGazeWeightKey;
        float headGazeMaxYawKey;
        float headGazeMaxPitchKey;
        float gazeCamX;
        float gazeCamY;
        float gazeCamZ;
    };
    const bool breathingApplied = controls_.breathingEnabled &&
        (!anyClipDrivenMode || controls_.clipAdditiveBreathing);
    const float breathTheta = 2.0f * kPi * controls_.breathingRateHz * t;
    const float breathPhase = breathingApplied
        ? std::sin(breathTheta) * controls_.breathingAmplitude *
          (anyClipDrivenMode ? 0.45f : 1.0f)
        : 0.0f;
    // Respiratory airway-flow phase lags chest rise slightly (~0.32 rad), staying softly closed on quiet end-exhale
    // and gently parting lips on peak inhale -> early exhale.
    const bool breathLipApplied = facialActive && breathingApplied &&
        controls_.breathLipPartingEnabled && controls_.breathLipPartingAmplitude > 1e-4f && hasFacialMorphs();
    const float breathLipEnv = breathLipApplied
        ? std::pow(smoothstep01(-0.10f, 0.92f, std::sin(breathTheta - 0.32f)), 1.35f) *
          std::clamp(controls_.breathingAmplitude, 0.0f, 2.0f) *
          std::clamp(controls_.breathLipPartingAmplitude, 0.0f, 2.0f) *
          (anyClipDrivenMode ? 0.55f : 1.0f)
        : 0.0f;
    const bool trackCamera = facialActive && hasEyeRig() &&
        controls_.eyeGazeMode == CharacterEyeGazeMode::LookAtCamera && hasGazeCameraWorldPos_;
    const bool headGazeActive = trackCamera && controls_.headGazeFollowEnabled &&
        controls_.headGazeFollowWeight > 1e-4f && bHead_ >= 0;
    const bool rigLogicActive = facialActive && controls_.rigLogicEnabled && rigLogicEvaluator_.loaded();
    const bool ozzWanted = controls_.ozzAnimationEnabled && ozzRuntime_.isReady();
    const bool ozzPartialRequested = ozzWanted && anyClipDrivenMode &&
        controls_.ozzPartialMask != CharacterOzzPartialMask::Off &&
        controls_.ozzPartialWeight > 1e-4f && !controls_.ozzPartialClipName.empty();
    const bool ozzAdditiveRequested = ozzWanted && anyClipDrivenMode &&
        controls_.ozzAdditiveLayerEnabled &&
        controls_.ozzAdditiveWeight > 1e-4f && !controls_.ozzAdditiveClipName.empty();
    const float ozzPartialSampleTime = ozzPartialRequested
        ? ((controls_.fixedTimeSeconds >= 0.0f)
            ? (controls_.fixedTimeSeconds * std::clamp(controls_.ozzPartialPlaybackSpeed, 0.25f, 2.5f))
            : ozzPartialTimeSec_)
        : 0.0f;
    const float ozzAdditiveSampleTime = ozzAdditiveRequested
        ? ((controls_.fixedTimeSeconds >= 0.0f)
            ? (controls_.fixedTimeSeconds * std::clamp(controls_.ozzAdditivePlaybackSpeed, 0.25f, 2.5f))
            : ozzAdditiveTimeSec_)
        : 0.0f;
    const bool terrainActive = hasActiveTerrainSurface();
    const PoseParamsKey key{
        uint8_t(controls_.enabled ? 1 : 0),
        static_cast<uint8_t>(controls_.posePreset),
        static_cast<uint8_t>(hhMode),
        uint8_t(controls_.legIkEnabled ? 1 : 0),
        uint8_t(controls_.useDualQuaternionSkinning ? 1 : 0),
        uint8_t(breathingApplied ? 1 : 0),
        uint8_t(smpActive ? 1 : 0),
        uint8_t(softBodyActive ? 1 : 0),
        uint8_t(idleMicroActive ? 1 : 0),
        uint8_t(facialActive ? 1 : 0),
        static_cast<uint8_t>(controls_.eyeGazeMode),
        uint8_t(trackCamera ? 1 : 0),
        uint8_t(controls_.clipFloorContactIk ? 1 : 0),
        uint8_t(controls_.clipAdditiveBreathing ? 1 : 0),
        uint8_t(controls_.clipLoop ? 1 : 0),
        uint8_t(crossFadeActive_ ? 1 : 0),
        uint8_t(rigLogicActive ? 1 : 0),
        uint8_t(headGazeActive ? 1 : 0),
        uint8_t(breathLipApplied ? 1 : 0),
        uint8_t(stateMachineActive ? 1 : 0),
        static_cast<uint8_t>(controls_.animTimelinePreset),
        uint8_t(controls_.animApplyTurnRootYaw ? 1 : 0),
        uint8_t(smBlendActive_ ? 1 : 0),
        uint8_t(facialPerfActive ? 1 : 0),
        static_cast<uint8_t>(controls_.facialPerformancePreset),
        uint8_t(controls_.facialPerformanceSpeechEnabled ? 1 : 0),
        uint8_t(controls_.facialPerformanceHeadGazeAccents ? 1 : 0),
        uint8_t(ozzWanted ? 1 : 0),
        static_cast<uint8_t>(controls_.ozzPartialMask),
        uint8_t(ozzAdditiveRequested ? 1 : 0),
        static_cast<uint8_t>(controls_.ozzAdditiveMask),
        uint8_t(controls_.ozzTwoBoneIkEnabled ? 1 : 0),
        uint8_t(controls_.ozzAimIkEnabled ? 1 : 0),
        uint8_t(controls_.ozzFootLockEnabled ? 1 : 0),
        uint8_t(controls_.ozzFootAnkleAlignEnabled ? 1 : 0),
        static_cast<uint8_t>(controls_.rootMotionMode),
        uint8_t(controls_.rootMotionCircleClockwise ? 1 : 0),
        uint8_t(terrainActive ? 1 : 0),
        static_cast<uint8_t>(controls_.terrainMode),
        uint8_t(controls_.handIkEnabled ? 1 : 0),
        uint8_t(controls_.handrailContactEnabled ? 1 : 0),
        uint8_t(controls_.worldReachEnabled ? 1 : 0),
        uint8_t(controls_.worldReachRightHand ? 1 : 0),
        uint8_t(controls_.worldReachGazeGlance ? 1 : 0),
        static_cast<uint8_t>(controls_.handheldPropPreset),
        uint8_t(controls_.propPendulumEnabled ? 1 : 0),
        uint8_t(controls_.propTwoHandedIkEnabled ? 1 : 0),
        uint8_t(controls_.inertialPostureEnabled ? 1 : 0),
        uint8_t(controls_.strideWarpingEnabled ? 1 : 0),
        uint8_t(controls_.orientationWarpingEnabled ? 1 : 0),
        uint8_t(controls_.turnInPlaceEnabled ? 1 : 0),
        static_cast<uint8_t>(controls_.propInteractMode),
        controls_.propInteractSourcePedestal,
        controls_.propInteractDestPedestal,
        uint8_t(controls_.propInteractAutoHandTransfer ? 1 : 0),
        uint8_t(controls_.propInteractPreferredHandRight ? 1 : 0),
        uint8_t(controls_.propInteractGazeLock ? 1 : 0),
        uint8_t(controls_.deadBlendingEnabled ? 1 : 0),
        static_cast<uint8_t>(controls_.motionControlMode),
        static_cast<uint8_t>(controls_.motionBackendKind),
        uint8_t(controls_.lmmStyleMorphEnabled ? 1 : 0),
        clipModeActive ? activeClipSerial_ : 0u,
        stateMachineActive ? smStateSerial_ : 0u,
        facialPerfActive ? facialPerfSerial_ : 0u,
        rigLogicActive ? rigLogicSerial_ : 0u,
        controls_.proceduralHeelHeightMeters,
        std::round(controls_.rootMotionSpeedScale * 1000.0f),
        std::round(controls_.rootMotionRunwayLengthM * 1000.0f),
        std::round(controls_.rootMotionCircleRadiusM * 1000.0f),
        std::round(rootWorldPos_.x * 1000.0f),
        std::round(rootWorldPos_.y * 1000.0f),
        std::round(rootWorldPos_.z * 1000.0f),
        std::round(rootWorldYawDeg_ * 100.0f),
        terrainActive ? std::round(controls_.terrainNormalAlignStrength * 1000.0f) : 0.0f,
        terrainActive ? std::round(controls_.terrainMaxSlopeDeg * 100.0f) : 0.0f,
        terrainActive ? std::round(controls_.terrainMaxPelvisDropM * 10000.0f) : 0.0f,
        controls_.handIkEnabled ? std::round(controls_.armIkSoften * 1000.0f) : 0.0f,
        controls_.handIkEnabled ? std::round(controls_.armClavicleLeadWeight * 1000.0f) : 0.0f,
        controls_.handIkEnabled ? std::round(controls_.forearmTwistDistribution * 1000.0f) : 0.0f,
        controls_.handIkEnabled ? std::round(controls_.handrailContactWeight * 1000.0f) : 0.0f,
        (controls_.handIkEnabled && controls_.worldReachEnabled) ? std::round(controls_.worldReachWeight * 1000.0f) : 0.0f,
        (controls_.handIkEnabled && controls_.worldReachEnabled) ? std::round(controls_.worldReachTargetPos.x * 1000.0f) : 0.0f,
        (controls_.handIkEnabled && controls_.worldReachEnabled) ? std::round(controls_.worldReachTargetPos.y * 1000.0f) : 0.0f,
        (controls_.handIkEnabled && controls_.worldReachEnabled) ? std::round(controls_.worldReachTargetPos.z * 1000.0f) : 0.0f,
        controls_.handIkEnabled ? std::round(controls_.propPendulumAmplitude * 1000.0f) : 0.0f,
        controls_.inertialPostureEnabled ? std::round(controls_.inertialPostureStrength * 1000.0f) : 0.0f,
        controls_.inertialPostureEnabled ? std::round(controls_.inertialMaxPitchDeg * 100.0f) : 0.0f,
        controls_.inertialPostureEnabled ? std::round(controls_.inertialMaxBankDeg * 100.0f) : 0.0f,
        controls_.inertialPostureEnabled ? std::round(controls_.inertialSlopeLeanGain * 1000.0f) : 0.0f,
        controls_.inertialPostureEnabled ? std::round(controls_.inertialPropCounterGain * 1000.0f) : 0.0f,
        controls_.strideWarpingEnabled ? std::round(controls_.strideWarpStrength * 1000.0f) : 0.0f,
        controls_.orientationWarpingEnabled ? std::round(controls_.orientationWarpMaxDeg * 100.0f) : 0.0f,
        controls_.turnInPlaceEnabled ? std::round(controls_.turnInPlaceTriggerDeg * 100.0f) : 0.0f,
        controls_.turnInPlaceEnabled ? std::round(controls_.turnInPlaceDwellSec * 1000.0f) : 0.0f,
        propInteractRequested ? std::round(controls_.propInteractSpeedScale * 1000.0f) : 0.0f,
        propInteractRequested ? std::round(controls_.propInteractSpineBendDeg * 100.0f) : 0.0f,
        ozzPartialRequested ? std::round(controls_.ozzPartialWeight * 1000.0f) : 0.0f,
        ozzPartialRequested ? std::round(ozzPartialSampleTime * 10000.0f) : 0.0f,
        ozzAdditiveRequested ? std::round(controls_.ozzAdditiveWeight * 1000.0f) : 0.0f,
        ozzAdditiveRequested ? std::round(ozzAdditiveSampleTime * 10000.0f) : 0.0f,
        std::round(controls_.ozzLegIkSoften * 1000.0f),
        std::round(controls_.ozzFootLockWeight * 1000.0f),
        std::round(controls_.ozzFootAnkleAlignStrength * 1000.0f),
        std::round(controls_.ozzFootPelvisDropMaxM * 10000.0f),
        std::round(breathPhase * 10000.0f),
        std::round(breathLipEnv * 10000.0f),
        (walkActive || idleMicroActive) ? std::round(t * 1000.0f) : 0.0f,
        clipModeActive ? std::round(sampleClipTime * 10000.0f) : 0.0f,
        stateMachineActive ? std::round((controls_.animTimelinePreset != CharacterAnimTimelinePreset::Off ? smTimelineSampleTime : smCurrent_.clipTimeSec) * 10000.0f) : 0.0f,
        (stateMachineActive && smBlendActive_) ? std::round(smBlendElapsedSec_ * 10000.0f) : 0.0f,
        facialPerfActive ? std::round(facialPerfSampleTime * 10000.0f) : 0.0f,
        facialPerfActive ? std::round(controls_.facialPerformanceIntensity * 1000.0f) : 0.0f,
        facialPerfActive ? std::round(controls_.facialPerformanceSpeechIntensity * 1000.0f) : 0.0f,
        crossFadeActive_ ? std::round(crossFadeAlpha * 10000.0f) : 0.0f,
        std::round(proceduralBlinkFrac * controls_.blinkClosurePeak * 10000.0f),
        std::round((controls_.eyeManualYawDeg + saccYawDeg) * 1000.0f),
        std::round((controls_.eyeManualPitchDeg + saccPitchDeg) * 1000.0f),
        std::round(controls_.eyelidGazeFollowStrength * 1000.0f),
        std::round(controls_.eyelidYawCouplingStrength * 1000.0f),
        std::round(controls_.gazeBrowLiftStrength * 1000.0f),
        headGazeActive ? std::round(controls_.headGazeFollowWeight * 1000.0f) : 0.0f,
        headGazeActive ? std::round(controls_.headGazeMaxYawDeg * 100.0f) : 0.0f,
        headGazeActive ? std::round(controls_.headGazeMaxPitchDeg * 100.0f) : 0.0f,
        trackCamera ? std::round(gazeCameraWorldPos_.x * 1000.0f) : 0.0f,
        trackCamera ? std::round(gazeCameraWorldPos_.y * 1000.0f) : 0.0f,
        trackCamera ? std::round(gazeCameraWorldPos_.z * 1000.0f) : 0.0f,
    };
    uint64_t sig = fnv1aHashBytes(&key, sizeof(key));
    if (!morphWeights_.empty()) {
        sig = fnv1aHashBytes(morphWeights_.data(), morphWeights_.size() * sizeof(float), sig);
    }
    if (rigLogicActive && !rigLogicGuiValues_.empty()) {
        sig = fnv1aHashBytes(rigLogicGuiValues_.data(), rigLogicGuiValues_.size() * sizeof(float), sig);
    }
    if (ozzPartialRequested) {
        sig = fnv1aHashBytes(controls_.ozzPartialClipName.data(), controls_.ozzPartialClipName.size(), sig);
    }
    if (ozzAdditiveRequested) {
        sig = fnv1aHashBytes(controls_.ozzAdditiveClipName.data(), controls_.ozzAdditiveClipName.size(), sig);
    }
    if (controls_.motionBackendKind == CharacterMotionBackendKind::LearnedMotionMatching) {
        sig = fnv1aHashBytes(controls_.lmmStyleWeights.data(), sizeof(controls_.lmmStyleWeights), sig);
        const float anchorKey = std::round(controls_.lmmManifoldAnchorRate * 1000.0f);
        sig = fnv1aHashBytes(&anchorKey, sizeof(anchorKey), sig);
    }
    const bool lanternPendulumActive = controls_.enabled && controls_.handIkEnabled &&
        controls_.propPendulumEnabled &&
        (controls_.handheldPropPreset == CharacterHandheldPropPreset::BrassLanternRight ||
         controls_.handheldPropPreset == CharacterHandheldPropPreset::BrassLanternLeft);
    const bool inertialSettling = controls_.enabled && controls_.inertialPostureEnabled &&
        (std::abs(inertialPitchRad_) > 1e-3f || std::abs(inertialPitchVelRad_) > 1e-3f ||
         std::abs(inertialBankRad_) > 1e-3f || std::abs(inertialBankVelRad_) > 1e-3f);
    const bool turnInPlaceWatchActive = controls_.enabled && controls_.turnInPlaceEnabled &&
        stateMachineActive && !motionControlActive && hasGazeCameraWorldPos_ &&
        (turnInPlaceActive_ || turnInPlaceDwellSec_ > 1e-4f || turnInPlaceCooldownSec_ > 1e-4f);
    if (!smpActive && !softBodyActive && !walkActive && !idleMicroActive &&
        !clipPlayingActive && !smPlayingActive && !facialPerfPlayingActive &&
        !crossFadeActive_ && !headGazeConverging_ && !rootMotionActive && !lanternPendulumActive &&
        !inertialSettling && !turnInPlaceWatchActive && !propInteractRequested &&
        !motionControlActive && !deadBlendRunning &&
        !poseDirty_ && sig == poseSignatureHash_ && !resetHistoryNextFrame_) {
        if (controls_.fixedTimeSeconds < 0.0f && continuousTimeActive) {
            animTimeSeconds_ += dtSeconds;
        }
        return;
    }
    poseSignatureHash_ = sig;
    poseDirty_ = false;
    outGeometryChanged = true;

    // ------------------------------------------------------------------------
    // Stage 1.5: M6.1 Implementation-Agnostic Motion Synthesis & Spring Simulation Bone
    // Advances critically-damped Simulation Bone + +0.20/0.40/0.60s future trajectory,
    // queries the active IMotionSynthesisBackend (M6.1 StateMachineAdapter / M6.2 Classic MM /
    // M6.4 Learned Neural MM), and dispatches crisp cuts into SoA Dead Blending!
    // ------------------------------------------------------------------------
    motionControlLastActive_ = motionControlActive;
    MotionSynthesisFrame motionSynthFrame{};
    bool hasDirectMotionSynthPose = false;
    bool motionSynthUsingDirectClip = false;
    if (motionControlActive) {
        syncMotionSynthesisBackendFromControls();
        motionLastBackendName_ = motionSynthesisBackend_ ? motionSynthesisBackend_->name() : motionLastBackendName_;
        const float dtCtrl = (dtSeconds > 1e-5f) ? std::clamp(dtSeconds, 1.0f / 240.0f, 1.0f / 15.0f) : 0.0f;
        const bool modeTransitionRequiresReset =
            (motionControlLastMode_ == CharacterMotionControlMode::Off) ||
            (motionControlLastMode_ == CharacterMotionControlMode::AutoTrajectoryDemo) ||
            (controls_.motionControlMode == CharacterMotionControlMode::AutoTrajectoryDemo);
        const bool motionDidReset =
            ((motionControlLastMode_ != controls_.motionControlMode) && modeTransitionRequiresReset) ||
            !simBone_.initialized ||
            motionControlResetPending_;
        if (motionDidReset) {
            simBone_.reset(rootWorldPos_, rootWorldYawDeg_ * kDegToRad);
            motionSynthesisBackend_->reset();
            motionControlDemoTimeSec_ = 0.0f;
            motionPrevPoseFeaturesValid_ = false;
            motionFilteredFootVelL_ = float3(0.0f, 0.0f, 0.0f);
            motionFilteredFootVelR_ = float3(0.0f, 0.0f, 0.0f);
            motionFilteredHipVel_ = float3(0.0f, 0.0f, 0.0f);
            motionRootMoveAuth_ = 0.0f;
            motionControlResetPending_ = false;
        }
        motionControlLastMode_ = controls_.motionControlMode;
        motionControlDemoTimeSec_ += dtCtrl;

        float3 desiredVelW(0.0f, 0.0f, 0.0f);
        float desiredYawRad = simBone_.worldYawRad;
        CharacterMotionGait reqGait = CharacterMotionGait::Idle;
        const bool isStrafe = (controls_.motionControlMode == CharacterMotionControlMode::StrafeLockOn);

        if (controls_.motionControlMode == CharacterMotionControlMode::AutoTrajectoryDemo) {
            // Deterministic 8.0s Showcase Course: Smooth Walk/Run Figure-8 -> Sharp 180 Reversal -> Crisp Stop!
            const float td = std::fmod(motionControlDemoTimeSec_, 8.0f);
            float dirX = 0.0f, dirZ = 0.0f, spd = 0.0f;
            if (td < 2.4f) {
                // Smooth curving right-hand figure-8 lobe at crisp Walk -> brisk Walk
                const float ang = (td / 2.4f) * (1.25f * kPi);
                dirX = std::sin(ang);
                dirZ = std::cos(ang);
                spd = std::lerp(controls_.motionControlWalkSpeedMps, controls_.motionControlRunSpeedMps * 0.72f, smoothstep01(0.4f, 1.8f, td));
                reqGait = CharacterMotionGait::Walk;
            } else if (td < 4.4f) {
                // Sharp 180 deg direction reversal & Run burst!
                const float u = (td - 2.4f) / 2.0f;
                const float ang = kPi + 0.55f * std::sin(u * kPi);
                dirX = std::sin(ang);
                dirZ = std::cos(ang);
                spd = controls_.motionControlRunSpeedMps;
                reqGait = CharacterMotionGait::Run;
            } else if (td < 6.0f) {
                // Sweeping S-curve return at brisk Walk
                const float u = (td - 4.4f) / 1.6f;
                const float ang = 0.25f * kPi - u * 0.60f * kPi;
                dirX = std::sin(ang);
                dirZ = std::cos(ang);
                spd = controls_.motionControlWalkSpeedMps * 1.15f;
                reqGait = CharacterMotionGait::Walk;
            } else {
                // Crisp braking deceleration to full Idle stance
                spd = 0.0f;
                reqGait = CharacterMotionGait::Idle;
            }
            desiredVelW = float3(dirX * spd, 0.0f, dirZ * spd);
            if (spd > 0.08f) {
                desiredYawRad = std::atan2(dirX, dirZ);
            }
        } else {
            // Live Third-Person Play / Strafe Lock-On input (from Editor WASD/Gamepad or CLI/Audit)
            const float moveMag = std::hypot(motionLiveInputMoveXZ_.x, motionLiveInputMoveXZ_.y);
            float maxSpd = controls_.motionControlWalkSpeedMps;
            if (motionLiveInputGait_ == CharacterMotionGait::Sprint) {
                maxSpd = controls_.motionControlSprintSpeedMps;
            } else if (motionLiveInputGait_ == CharacterMotionGait::Run) {
                maxSpd = controls_.motionControlRunSpeedMps;
            } else if (motionLiveInputGait_ == CharacterMotionGait::Idle && moveMag < 0.05f) {
                maxSpd = 0.0f;
            }
            const float targetSpd = (moveMag > 0.04f) ? (maxSpd * std::clamp(moveMag, 0.0f, 1.0f)) : 0.0f;
            if (targetSpd > 1e-4f && moveMag > 1e-4f) {
                desiredVelW = float3(
                    (motionLiveInputMoveXZ_.x / moveMag) * targetSpd,
                    0.0f,
                    (motionLiveInputMoveXZ_.y / moveMag) * targetSpd);
            }
            reqGait = (targetSpd < 0.12f) ? CharacterMotionGait::Idle : motionLiveInputGait_;
            if (isStrafe && motionLiveInputHasExplicitFacing_) {
                desiredYawRad = motionLiveInputFacingYawDeg_ * kDegToRad;
            } else if (targetSpd > 0.30f) {
                desiredYawRad = std::atan2(desiredVelW.x, desiredVelW.z);
            } else if (isStrafe && motionLiveInputHasExplicitFacing_) {
                desiredYawRad = motionLiveInputFacingYawDeg_ * kDegToRad;
            } else {
                // Freeze heading cleanly on key release / braking tail so uneven W+D releases never whip-turn!
                desiredYawRad = simBone_.worldYawRad;
            }
        }

        // Gather live stage bounds & pedestal obstacle cylinders
        std::array<MotionStageObstacleCylinder, 4> obstacles{};
        size_t obsCount = 0u;
        if (controls_.motionControlStageBoundsClamp && hasScenePedestals_) {
            for (const auto& ped : propPedestals_) {
                if (obsCount < obstacles.size()) {
                    obstacles[obsCount++] = MotionStageObstacleCylinder{
                        float2(ped.basePos.x, ped.basePos.z),
                        0.36f,
                    };
                }
            }
        }
        // Match real architectural runway deck width [-2.20..+2.20] x [-3.10..+3.10] clear of X=-0.42 glass handrail!
        const bool stageClamp = controls_.motionControlStageBoundsClamp && (hasSceneHandrail_ || hasScenePedestals_);
        const float minX = stageClamp ? -0.22f : -6.0f;
        const float maxX = stageClamp ? +1.88f : +6.0f;
        const float minZ = stageClamp ? -2.80f : -6.0f;
        const float maxZ = stageClamp ? +2.80f : +6.0f;

        const bool sharpInputChange = simBone_.stepAndPredict(
            desiredVelW,
            desiredYawRad,
            std::clamp(controls_.motionControlPosHalflifeSec, 0.04f, 0.60f),
            std::clamp(controls_.motionControlRotHalflifeSec, 0.04f, 0.60f),
            dtCtrl,
            rootWorldPos_,
            rootWorldYawDeg_ * kDegToRad,
            stageClamp,
            minX, maxX, minZ, maxZ,
            std::span<const MotionStageObstacleCylinder>(obstacles.data(), obsCount),
            /*headingCoupledFreePlay=*/!isStrafe);

        // Build standardized 27-D MotionControlQuery (shared verbatim by M6.1 Adapter, M6.2 Classic MM & M6.4 LMM!)
        MotionControlQuery mQuery{};
        mQuery.dtSeconds = dtCtrl;
        mQuery.resetState = motionDidReset;
        mQuery.forceResearch = sharpInputChange;
        for (size_t i = 0u; i < kMotionTrajectoryHorizonCount; ++i) {
            mQuery.futurePosXZ[i] = simBone_.futureSamples[i].localPosXZ;
            mQuery.futureFacingXZ[i] = simBone_.futureSamples[i].localFacingXZ;
        }
        mQuery.pastPosXZ = simBone_.pastPosLocalXZ;
        mQuery.simSpeedMps = std::hypot(simBone_.worldVel.x, simBone_.worldVel.z);
        mQuery.desiredSpeedMps = std::hypot(desiredVelW.x, desiredVelW.z);
        // True remaining turn error between current root facing and active target steering heading
        mQuery.headingErrorRad = motionWrapAngleRad(simBone_.desiredYawRad - rootWorldYawDeg_ * kDegToRad);
        mQuery.gait = simBone_.activeGait;
        mQuery.strafeMode = isStrafe;
        mQuery.terrainSlopePitchRad = inertialLastSlopePitchDeg_ * kDegToRad;

        // Populate 15-D live pose feature feedback in character root-local frame from previous evaluated world pose
        const float rYaw = rootWorldYawDeg_ * kDegToRad;
        const float cY = std::cos(rYaw);
        const float sY = std::sin(rYaw);
        const float3 refVelW = (std::hypot(rootWorldVel_.x, rootWorldVel_.z) > 1e-3f) ? rootWorldVel_ : simBone_.worldVel;
        const float3 rootVelLocal(
            refVelW.x * cY - refVelW.z * sY,
            0.0f,
            refVelW.x * sY + refVelW.z * cY);
        mQuery.hipVelLocal = rootVelLocal;
        if (bLFoot_ >= 0 && bRFoot_ >= 0 &&
            static_cast<size_t>(bLFoot_) < bones_.size() &&
            static_cast<size_t>(bRFoot_) < bones_.size()) {
            mQuery.leftFootPosLocal = matrixTranslation(bones_[bLFoot_].restWorld);
            mQuery.rightFootPosLocal = matrixTranslation(bones_[bRFoot_].restWorld);
        }
        if (poseEvaluated_ && bLFoot_ >= 0 && bRFoot_ >= 0 && bPelvis_ >= 0 &&
            static_cast<size_t>(bLFoot_) < currentWorldMats_.size() &&
            static_cast<size_t>(bRFoot_) < currentWorldMats_.size() &&
            static_cast<size_t>(bPelvis_) < currentWorldMats_.size()) {
            auto toRootLocal = [&](const float3& pW) -> float3 {
                const float dx = pW.x - rootWorldPos_.x;
                const float dy = std::clamp(pW.y - rootWorldPos_.y - lastProceduralLiftMeters_, -0.10f, 1.50f);
                const float dz = pW.z - rootWorldPos_.z;
                return float3(dx * cY - dz * sY, dy, dx * sY + dz * cY);
            };
            auto clampVel3 = [](const float3& v, float maxAbs) -> float3 {
                return float3(
                    std::clamp(v.x, -maxAbs, maxAbs),
                    std::clamp(v.y, -maxAbs * 0.5f, maxAbs * 0.5f),
                    std::clamp(v.z, -maxAbs, maxAbs));
            };
            const float3 fl = toRootLocal(matrixTranslation(currentWorldMats_[bLFoot_]));
            const float3 fr = toRootLocal(matrixTranslation(currentWorldMats_[bRFoot_]));
            const float3 hp = toRootLocal(matrixTranslation(currentWorldMats_[bPelvis_]));
            mQuery.leftFootPosLocal = fl;
            mQuery.rightFootPosLocal = fr;
            if (motionPrevPoseFeaturesValid_ && dtCtrl > 1e-5f) {
                const float invD = 1.0f / dtCtrl;
                const float3 rawL = clampVel3((fl - motionPrevFootLocalL_) * invD, 3.8f);
                const float3 rawR = clampVel3((fr - motionPrevFootLocalR_) * invD, 3.8f);
                const float3 rawH = clampVel3((hp - motionPrevHipLocal_) * invD, 2.5f) + rootVelLocal;
                const float vAlpha = 1.0f - std::exp(-dtCtrl / 0.035f);
                motionFilteredFootVelL_ = motionFilteredFootVelL_ + (rawL - motionFilteredFootVelL_) * vAlpha;
                motionFilteredFootVelR_ = motionFilteredFootVelR_ + (rawR - motionFilteredFootVelR_) * vAlpha;
                motionFilteredHipVel_ = motionFilteredHipVel_ + (rawH - motionFilteredHipVel_) * vAlpha;
                mQuery.leftFootVelLocal = motionFilteredFootVelL_;
                mQuery.rightFootVelLocal = motionFilteredFootVelR_;
                mQuery.hipVelLocal = motionFilteredHipVel_;
            } else {
                motionFilteredFootVelL_ = float3(0.0f, 0.0f, 0.0f);
                motionFilteredFootVelR_ = float3(0.0f, 0.0f, 0.0f);
                motionFilteredHipVel_ = rootVelLocal;
                mQuery.hipVelLocal = rootVelLocal;
            }
            motionPrevFootLocalL_ = fl;
            motionPrevFootLocalR_ = fr;
            motionPrevHipLocal_ = hp;
            motionPrevPoseFeaturesValid_ = true;
        }

        const auto mbT0 = std::chrono::steady_clock::now();
        const bool backendOk = motionSynthesisBackend_->step(mQuery, motionSynthFrame);
        motionLastBackendEvalUs_ = std::chrono::duration<float, std::micro>(
            std::chrono::steady_clock::now() - mbT0).count();
        if (backendOk) {
            motionLastBackendCost_ = motionSynthFrame.matchCost;
            if (classicMmBackendPtr_ != nullptr) {
                const auto& mmt = classicMmBackendPtr_->telemetry();
                motionLastMatchedClipName_ = mmt.activeClipName;
                motionLastMatchedClipTimeSec_ = mmt.activeClipTimeSec;
                motionLastSearchUs_ = mmt.lastSearchUs;
                motionLastPrunedPct_ = mmt.lastPrunedPct;
                motionLastClipSwitchCount_ = mmt.clipSwitchCount;
                motionLastSearchCount_ = mmt.searchCount;
            } else if (learnedMmBackendPtr_ != nullptr) {
                const auto& lmt = learnedMmBackendPtr_->telemetry();
                lmmLastDecompUs_ = lmt.lastDecompUs;
                lmmLastStepperUs_ = lmt.lastStepperUs;
                lmmLastProjectorUs_ = lmt.lastProjectorUs;
                lmmLastProjectionCount_ = lmt.projectionCount;
                lmmLastDeadBlendCutCount_ = lmt.deadBlendCutCount;
                lmmLastActiveStyleWeights_ = lmt.activeStyleWeights;
                motionLastMatchedClipName_ = "NeuralLMM";
                motionLastMatchedClipTimeSec_ = 0.0f;
                motionLastSearchUs_ = lmt.lastProjectorUs;
                motionLastPrunedPct_ = 100.0f;
                motionLastClipSwitchCount_ = lmt.deadBlendCutCount;
                motionLastSearchCount_ = lmt.projectionCount;
            }
            if (motionSynthFrame.writesDirectCorePose && !motionSynthFrame.coreBoneIndices.empty()) {
                hasDirectMotionSynthPose = true;
                if (motionSynthFrame.poseCutTriggered && controls_.deadBlendingEnabled && ozzRuntime_.isReady()) {
                    ozzRuntime_.triggerDeadBlend(
                        motionSynthFrame.suggestedBlendHalflifeSec,
                        controls_.deadBlendDurationSec);
                }
                // Keep all 236 non-core XPMSSE bones (fingers, twists, face) on clean relaxed Idle base
                // while Stage 3.55 overwrites the 24 core locomotion bones directly with neural TRS!
                smCurrent_.state = motionSynthFrame.recommendedState;
                if (const BoundAnimClip* idleBase = resolveBoundClipForState(CharacterAnimStateId::Idle, {})) {
                    smCurrent_.bound = idleBase;
                }
                smCurrent_.clipTimeSec = 0.0f;
                smCurrent_.loop = true;
                smCurrent_.playbackSpeed = 1.0f;
                smCurrent_.turnYawDeltaDeg = 0.0f;
                smBlendActive_ = false;
                smHasOutgoing_ = false;
                smBlendFromSnapshotActive_ = false;
            } else if (motionSynthFrame.selectedClipId != UINT32_MAX) {
                // M6.2 Direct DB Clip & Arbitrary Timestamp Dispatch (Single-Sample ozz + SoA Dead Blending!)
                if (const BoundAnimClip* mmBound = resolveMotionDbClip(motionSynthFrame.selectedClipId)) {
                    motionSynthUsingDirectClip = true;
                    if (motionSynthFrame.poseCutTriggered && controls_.deadBlendingEnabled && ozzRuntime_.isReady()) {
                        ozzRuntime_.triggerDeadBlend(
                            motionSynthFrame.suggestedBlendHalflifeSec,
                            controls_.deadBlendDurationSec);
                    }
                    smCurrent_.state = motionSynthFrame.recommendedState;
                    smCurrent_.bound = mmBound;
                    smCurrent_.clipTimeSec = motionSynthFrame.selectedClipTimeSec;
                    smCurrent_.loop = motionSynthFrame.selectedClipLoop;
                    smCurrent_.playbackSpeed = motionSynthFrame.recommendedPlaybackSpeed;
                    smCurrent_.turnYawDeltaDeg = 0.0f;
                    smBlendActive_ = false;
                    smHasOutgoing_ = false;
                    smBlendFromSnapshotActive_ = false;
                }
            } else {
                if (motionSynthFrame.recommendedState != smCurrent_.state || motionSynthFrame.poseCutTriggered) {
                    (void)requestAnimState(
                        motionSynthFrame.recommendedState,
                        controls_.deadBlendDurationSec,
                        true);
                }
                smCurrent_.playbackSpeed = motionSynthFrame.recommendedPlaybackSpeed;
            }
        }
    }

    ozzLastPartialActive_ = false;
    ozzLastPartialClipLabel_.clear();
    ozzLastAdditiveActive_ = false;
    ozzLastAdditiveClipLabel_.clear();
    ozzLastTwoBoneIkActive_ = false;
    ozzLastLeftLegReached_ = false;
    ozzLastRightLegReached_ = false;
    ozzLastAimIkActive_ = false;
    ozzLastAimReached_ = false;
    ozzLastFootLockActive_ = false;
    footLock_[0].lastSlideMm = 0.0f;
    footLock_[1].lastSlideMm = 0.0f;
    terrainLastActive_ = terrainActive;
    terrainLastRootGroundY_ = 0.0f;
    terrainLastFootGroundY_ = {0.0f, 0.0f};
    terrainLastSlopePitchDeg_ = {0.0f, 0.0f};
    terrainLastSlopeRollDeg_ = {0.0f, 0.0f};
    terrainLastMaxFootErrMm_ = 0.0f;
    handIkLastActive_ = false;
    handrailLastActive_ = false;
    handrailLastSide_ = -1;
    armLastReached_ = {true, true};
    armLastErrMm_ = {0.0f, 0.0f};
    armLastTwistDeg_ = {0.0f, 0.0f};
    propLastAttachedActive_ = false;
    propLastPendulumSwingDeg_ = 0.0f;
    propLastSecondaryErrMm_ = 0.0f;
    inertialLastActive_ = false;
    inertialLastAccelFwdMps2_ = 0.0f;
    inertialLastCentripetalLatMps2_ = 0.0f;
    inertialLastSlopePitchDeg_ = 0.0f;
    inertialLastComShiftMm_ = 0.0f;
    strideWarpLastActive_ = false;
    strideWarpLastScale_ = 1.0f;
    orientWarpLastActive_ = false;
    orientWarpLastYawDeg_ = 0.0f;
    propInteractLastActive_ = false;

    // Evaluate M4.5C Parallel Procedural Facial Performance & Co-Articulated Speech Visemes once per frame
    CharacterFacialPerformanceSample perfSample{};
    if (facialPerfActive) {
        perfSample = evaluateCharacterFacialPerformance(
            facialPerfCues_,
            facialPerfSampleTime,
            controls_.facialPerformanceLoop,
            controls_.facialPerformanceIntensity,
            controls_.facialPerformanceSpeechIntensity,
            controls_.facialPerformanceSpeechEnabled,
            controls_.facialPerformanceHeadGazeAccents);
        facialPerfLastActive_ = perfSample.active;
        facialPerfLastCueLabel_ = perfSample.cueLabel;
        facialPerfLastViseme_ = perfSample.activeVisemeLabel;
        facialPerfLastCueIdx_ = perfSample.cueIndex;
        facialPerfLastSpeechEnv_ = perfSample.speechEnvelope;
        if (facialPerfSlavedToBody) {
            facialPerfTimeSec_ = std::fmod(facialPerfSampleTime, std::max(facialPerfTotalSec_, 1e-4f));
        }
    } else {
        facialPerfLastActive_ = false;
        facialPerfLastCueLabel_.clear();
        facialPerfLastViseme_.clear();
        facialPerfLastCueIdx_ = 0u;
        facialPerfLastSpeechEnv_ = 0.0f;
    }

    // Pre-sync optional facial expression preset when entering a new M4.5B choreography segment
    // (yields cleanly to M4.5C continuous performance timeline when M4.5C is active!)
    if (!perfSample.active && stateMachineActive && controls_.animTimelinePreset != CharacterAnimTimelinePreset::Off &&
        !smTimelineSegments_.empty() && controls_.animTimelineSyncExpressions) {
        float accT = 0.0f;
        uint32_t curSeg = static_cast<uint32_t>(smTimelineSegments_.size() - 1u);
        for (size_t i = 0u; i < smTimelineSegments_.size(); ++i) {
            const float segDur = std::max(smTimelineSegments_[i].durationSec, 0.05f);
            if (smTimelineSampleTime < accT + segDur || i + 1u == smTimelineSegments_.size()) {
                curSeg = static_cast<uint32_t>(i);
                break;
            }
            accT += segDur;
        }
        if (static_cast<int32_t>(curSeg) != smLastTimelineSegIdx_) {
            const auto& seg = smTimelineSegments_[curSeg];
            if (seg.syncExpression && seg.facialPresetIndex <= static_cast<uint8_t>(CharacterFacialExpressionPreset::EyesClosed)) {
                applyFacialExpressionPreset(static_cast<CharacterFacialExpressionPreset>(seg.facialPresetIndex));
            }
            smLastTimelineSegIdx_ = static_cast<int32_t>(curSeg);
        }
    }

    const size_t n = bones_.size();
    effectiveMorphWeights_ = morphWeights_;
    if (!controls_.enabled) {
        lastProceduralLiftMeters_ = 0.0f;
        smpResetPending_ = true;
        softBodyResetPending_ = true;
        for (size_t i = 0; i < n; ++i) {
            currentWorldMats_[i] = bones_[i].restWorld;
            currentSkinMats_[i] = float4x4::Identity();
            cpuBoneSkinData_[i] = packBoneSkinData(float4x4::Identity());
        }
        poseEvaluated_ = true;
        return;
    }

    const auto animEvalT0 = std::chrono::steady_clock::now();
    bool ozzPathUsed = false;
    bool ozzBreathAppliedInBlendingJob = false;
    std::vector<float4x4> localMats;
    auto ensureLocalMatsInitialized = [&]() {
        if (localMats.size() == n) {
            return;
        }
        localMats.resize(n);
        for (size_t i = 0; i < n; ++i) {
            localMats[i] = bones_[i].restLocal;
        }
    };
    if (!ozzWanted || !anyClipDrivenMode) {
        ensureLocalMatsInitialized();
    }

    // M5.2 Unified ozz-animation single-pass SIMD multi-layer evaluator:
    // Base (1 or 2 clips) + optional Partial-Body Mask Layer + optional Additive Clip + Procedural Breathing Additive.
    auto evaluateOzzBaseAndLayers = [&](
        uint32_t baseInClipId, float baseInTimeSec, bool baseInLoop,
        uint32_t baseOutClipId, float baseOutTimeSec, bool baseOutLoop, float baseBlendAlpha) -> bool
    {
        if (!ozzWanted || baseInClipId == UINT32_MAX) {
            return false;
        }
        CharacterOzzLayeredEvalRequest req{};
        req.baseInClipId = baseInClipId;
        req.baseInTimeSec = baseInTimeSec;
        req.baseInLoop = baseInLoop;
        req.baseOutClipId = baseOutClipId;
        req.baseOutTimeSec = baseOutTimeSec;
        req.baseOutLoop = baseOutLoop;
        req.baseBlendAlpha = baseBlendAlpha;

        std::string resolvedPartialLabel;
        if (ozzPartialRequested) {
            if (const BoundAnimClip* pBound = resolveAndLoadBoundClip(controls_.ozzPartialClipName);
                pBound != nullptr && pBound->ozzClipId != UINT32_MAX) {
                req.partialClipId = pBound->ozzClipId;
                req.partialTimeSec = ozzPartialSampleTime;
                req.partialLoop = controls_.ozzPartialLoop;
                req.partialMask = controls_.ozzPartialMask;
                req.partialWeight = std::clamp(controls_.ozzPartialWeight, 0.0f, 1.0f);
                resolvedPartialLabel = pBound->clip ? pBound->clip->label : controls_.ozzPartialClipName;
            }
        }

        std::string resolvedAdditiveLabel;
        if (ozzAdditiveRequested) {
            if (const BoundAnimClip* aBound = resolveAndLoadBoundClip(controls_.ozzAdditiveClipName);
                aBound != nullptr && aBound->clip && aBound->clip->valid()) {
                if (aBound->ozzAdditiveClipId == UINT32_MAX && !ozzBaseBones_.empty()) {
                    std::string addErr;
                    auto addRes = ozzRuntime_.ensureAdditiveClipFromMcAnim(*aBound->clip, ozzBaseBones_, &addErr);
                    if (addRes) {
                        aBound->ozzAdditiveClipId = *addRes;
                    } else {
                        spdlog::warn("[CharacterOzz] Additive delta bake failed for '{}': {}",
                            aBound->clip->name, addErr);
                    }
                }
                if (aBound->ozzAdditiveClipId != UINT32_MAX) {
                    req.additiveClipId = aBound->ozzAdditiveClipId;
                    req.additiveTimeSec = ozzAdditiveSampleTime;
                    req.additiveLoop = true;
                    req.additiveWeight = std::clamp(controls_.ozzAdditiveWeight, 0.0f, 1.0f);
                    req.additiveMask = controls_.ozzAdditiveMask;
                    resolvedAdditiveLabel = aBound->clip->label;
                }
            }
        }

        const bool hasDualBase = (baseOutClipId != UINT32_MAX && baseBlendAlpha > 0.0001f && baseBlendAlpha < 0.9999f);
        const bool hasPartialLayer = (req.partialClipId != UINT32_MAX && req.partialWeight > 1e-4f &&
            req.partialMask != CharacterOzzPartialMask::Off);
        const bool hasAdditiveClipLayer = (req.additiveClipId != UINT32_MAX && req.additiveWeight > 1e-4f);

        // When BlendingJob runs (dual blend, partial layer, or additive clip), fold thoracic breathing directly
        // into BlendingJob::additive_layers in the same 4-wide SIMD pass!
        if (!hasDirectMotionSynthPose && breathingApplied && std::abs(breathPhase) > 1e-6f &&
            (hasDualBase || hasPartialLayer || hasAdditiveClipLayer)) {
            ozzRuntime_.resetProceduralAdditive();
            auto addBreathBone = [&](int32_t boneIdx, float3 axisWorld, float angleRad) {
                if (boneIdx < 0 || static_cast<size_t>(boneIdx) >= n || std::abs(angleRad) < 1e-7f) {
                    return;
                }
                const float4x4 Rrest = orthonormalize3x3(bones_[boneIdx].restWorld);
                const float4x4 dLocal = transpose3x3(Rrest) * makeRotationAxisAngle(axisWorld, angleRad) * Rrest;
                ozzRuntime_.setProceduralAdditiveRotMat3(boneIdx, dLocal);
            };
            const float bp = breathPhase;
            addBreathBone(bSpine1_, float3(1.0f, 0.0f, 0.0f), -0.9f * bp * kDegToRad);
            addBreathBone(bSpine2_, float3(1.0f, 0.0f, 0.0f), -1.3f * bp * kDegToRad);
            addBreathBone(bLClav_,  float3(0.0f, 0.0f, 1.0f),  0.8f * bp * kDegToRad);
            addBreathBone(bRClav_,  float3(0.0f, 0.0f, 1.0f), -0.8f * bp * kDegToRad);
            addBreathBone(bHead_,   float3(1.0f, 0.0f, 0.0f),  1.2f * bp * kDegToRad);
            req.includeProceduralAdditive = true;
            req.proceduralAdditiveWeight = 1.0f;
        }

        if (!ozzRuntime_.evaluateLayeredPose(req)) {
            return false;
        }
        ozzBreathAppliedInBlendingJob = req.includeProceduralAdditive;
        ozzLastPartialActive_ = hasPartialLayer;
        if (hasPartialLayer) {
            ozzLastPartialClipLabel_ = std::move(resolvedPartialLabel);
        }
        ozzLastAdditiveActive_ = hasAdditiveClipLayer;
        if (hasAdditiveClipLayer) {
            ozzLastAdditiveClipLabel_ = std::move(resolvedAdditiveLabel);
        }
        return true;
    };

    // ------------------------------------------------------------------------
    // Stage 1: Procedural Ankle High-Heel Driver (only in ProceduralAnklePose)
    // ------------------------------------------------------------------------
    float anklePlantarRad = 0.0f;
    float proceduralLift = 0.0f;
    if (hhMode == HighHeelPostureMode::ProceduralAnklePose &&
        controls_.proceduralHeelHeightMeters > 1e-4f &&
        bLFoot_ >= 0 && bLToe_ >= 0) {
        const float h = std::clamp(controls_.proceduralHeelHeightMeters, 0.0f, 0.115f);
        const float3 restFoot = matrixTranslation(bones_[bLFoot_].restWorld);
        const float3 restToe = matrixTranslation(bones_[bLToe_].restWorld);
        const float3 footToToe = restToe - restFoot;
        const float archLen = std::max(std::hypot(footToToe.x, footToToe.z) * 1.25f, 0.135f);
        anklePlantarRad = std::asin(std::clamp(h / archLen, 0.0f, 0.85f));

        // Exact vertical drop of Toe0 under plantarflexion around world +X about ankle pivot
        const float4x4 rPlantar = makeRotationAxisAngle(float3(1.0f, 0.0f, 0.0f), anklePlantarRad);
        const float4 rotatedFootToToe = rPlantar * float4(footToToe.x, footToToe.y, footToToe.z, 0.0f);
        const float newToeY = restFoot.y + rotatedFootToToe.y;
        proceduralLift = std::max(0.0f, restToe.y - newToeY);
    }
    lastProceduralLiftMeters_ = proceduralLift;

    // ------------------------------------------------------------------------
    // Stage 2: Base Pose Preset (World-Axis Conjugated FK)
    // Right-handed glTF metric space: +X = Character Left, +Y = Up, +Z = Forward
    //   +X rot tilts +Y -> +Z (forward), -Y -> -Z (backward), +Z -> -Y (down)
    //   +Y rot turns +Z -> +X (character left / viewer right)
    //   +Z rot tilts +X -> +Y (up), +Y -> -X (character right), -Y -> +X (left)
    // ------------------------------------------------------------------------
    float3 comShift(0.0f, proceduralLift, 0.0f);
    float leftFootFwdOffset = 0.0f;
    float rightFootFwdOffset = 0.0f;
    float leftFootLiftOffset = 0.0f;
    float rightFootLiftOffset = 0.0f;
    float leftFootLatOffset = 0.0f;
    float rightFootLatOffset = 0.0f;
    float leftFootYawDeg = 0.0f;
    float rightFootYawDeg = 0.0f;
    float leftFootPitchDeg = 0.0f;
    float rightFootPitchDeg = 0.0f;
    float leftToePitchDeg = 0.0f;
    float rightToePitchDeg = 0.0f;

    if (controls_.posePreset == CharacterPosePreset::RelaxedStudio) {
        // Gentle contrapposto weight onto right leg (-X), natural lowered arms, warm gaze
        comShift.x = -0.016f;
        comShift.y += -0.005f; // tiny natural knee softness so legs aren't hyper-extended
        comShift.z = 0.004f;
        leftFootFwdOffset = 0.032f;
        leftFootLatOffset = -0.025f;  // bring wide A-pose feet slightly closer together
        rightFootLatOffset = 0.028f;
        leftFootYawDeg = 9.0f;        // left toe slightly turned out (+X)
        rightFootYawDeg = -5.0f;      // right toe slightly turned out (-X)

        // Pelvis contrapposto hip tilt (left hip drops slightly => +Z tilts +X up, so -Z drops +X down)
        applyWorldDeltaRotation(localMats, bPelvis_, float3(0.0f, 0.0f, 1.0f), -2.8f * kDegToRad);
        applyWorldDeltaRotation(localMats, bPelvis_, float3(0.0f, 1.0f, 0.0f), -3.5f * kDegToRad);

        // Spine natural S-curve counter-balance
        applyWorldDeltaRotation(localMats, bSpine_,  float3(0.0f, 0.0f, 1.0f),  1.4f * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine_,  float3(0.0f, 1.0f, 0.0f),  1.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine1_, float3(0.0f, 0.0f, 1.0f),  1.6f * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine1_, float3(1.0f, 0.0f, 0.0f), -1.8f * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine2_, float3(0.0f, 0.0f, 1.0f),  1.0f * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine2_, float3(0.0f, 1.0f, 0.0f),  2.5f * kDegToRad);

        // Relaxed neck & head gaze (slight chin-down poise + gentle head tilt)
        applyWorldDeltaRotation(localMats, bNeck_, float3(0.0f, 1.0f, 0.0f),  2.0f * kDegToRad);
        applyWorldDeltaRotation(localMats, bNeck_, float3(1.0f, 0.0f, 0.0f),  1.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bHead_, float3(0.0f, 1.0f, 0.0f),  3.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bHead_, float3(0.0f, 0.0f, 1.0f),  2.8f * kDegToRad);
        applyWorldDeltaRotation(localMats, bHead_, float3(1.0f, 0.0f, 0.0f),  1.5f * kDegToRad);

        // Drop shoulders & relax arms out of rigid A-pose
        // Left arm (+X): -Z lowers toward torso; Right arm (-X): +Z lowers toward torso
        applyWorldDeltaRotation(localMats, bLClav_, float3(0.0f, 0.0f, 1.0f), -3.0f * kDegToRad);
        applyWorldDeltaRotation(localMats, bRClav_, float3(0.0f, 0.0f, 1.0f),  2.5f * kDegToRad);

        applyWorldDeltaRotation(localMats, bLUArm_, float3(0.0f, 0.0f, 1.0f), -12.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bLUArm_, float3(1.0f, 0.0f, 0.0f),   2.0f * kDegToRad);
        applyWorldDeltaRotation(localMats, bLFArm_, float3(1.0f, 0.0f, 0.0f), -10.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bLFArm_, float3(0.0f, 0.0f, 1.0f),  -1.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bLHand_, float3(0.0f, 0.0f, 1.0f),  -4.0f * kDegToRad);

        applyWorldDeltaRotation(localMats, bRUArm_, float3(0.0f, 0.0f, 1.0f),  11.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bRUArm_, float3(1.0f, 0.0f, 0.0f),   1.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bRFArm_, float3(1.0f, 0.0f, 0.0f),  -9.0f * kDegToRad);
        applyWorldDeltaRotation(localMats, bRFArm_, float3(0.0f, 0.0f, 1.0f),   1.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bRHand_, float3(0.0f, 0.0f, 1.0f),   4.0f * kDegToRad);

        // Soft natural finger curl inward toward palms
        for (int32_t fb : leftFingerBones_) {
            applyWorldDeltaRotation(localMats, fb, float3(0.0f, 0.0f, 1.0f), -7.5f * kDegToRad);
        }
        for (int32_t fb : rightFingerBones_) {
            applyWorldDeltaRotation(localMats, fb, float3(0.0f, 0.0f, 1.0f),  7.5f * kDegToRad);
        }
    } else if (controls_.posePreset == CharacterPosePreset::Runway) {
        // Editorial fashion runway contrapposto: stronger hip sway, left foot stepped forward
        comShift.x = -0.028f;
        comShift.y += -0.008f;
        comShift.z = 0.012f;
        leftFootFwdOffset = 0.085f;
        leftFootLatOffset = -0.045f;
        rightFootLatOffset = 0.042f;
        leftFootYawDeg = 12.0f;
        rightFootYawDeg = -10.0f;

        applyWorldDeltaRotation(localMats, bPelvis_, float3(0.0f, 0.0f, 1.0f), -5.0f * kDegToRad);
        applyWorldDeltaRotation(localMats, bPelvis_, float3(0.0f, 1.0f, 0.0f), -7.0f * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine_,  float3(0.0f, 0.0f, 1.0f),  2.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine_,  float3(0.0f, 1.0f, 0.0f),  3.0f * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine1_, float3(0.0f, 0.0f, 1.0f),  2.8f * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine1_, float3(1.0f, 0.0f, 0.0f), -2.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine2_, float3(0.0f, 1.0f, 0.0f),  5.0f * kDegToRad);
        applyWorldDeltaRotation(localMats, bNeck_,   float3(0.0f, 1.0f, 0.0f),  2.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bHead_,   float3(0.0f, 1.0f, 0.0f),  5.0f * kDegToRad);
        applyWorldDeltaRotation(localMats, bHead_,   float3(0.0f, 0.0f, 1.0f),  3.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bHead_,   float3(1.0f, 0.0f, 0.0f),  2.0f * kDegToRad);

        applyWorldDeltaRotation(localMats, bLClav_, float3(0.0f, 0.0f, 1.0f), -3.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bRClav_, float3(0.0f, 0.0f, 1.0f),  3.0f * kDegToRad);
        applyWorldDeltaRotation(localMats, bLUArm_, float3(0.0f, 0.0f, 1.0f), -14.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bLUArm_, float3(1.0f, 0.0f, 0.0f),   4.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bLFArm_, float3(1.0f, 0.0f, 0.0f), -12.0f * kDegToRad);
        applyWorldDeltaRotation(localMats, bRUArm_, float3(0.0f, 0.0f, 1.0f),  11.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bRUArm_, float3(1.0f, 0.0f, 0.0f),  -4.0f * kDegToRad);
        applyWorldDeltaRotation(localMats, bRFArm_, float3(1.0f, 0.0f, 0.0f), -16.0f * kDegToRad);

        for (int32_t fb : leftFingerBones_) {
            applyWorldDeltaRotation(localMats, fb, float3(0.0f, 0.0f, 1.0f), -8.5f * kDegToRad);
        }
        for (int32_t fb : rightFingerBones_) {
            applyWorldDeltaRotation(localMats, fb, float3(0.0f, 0.0f, 1.0f),  8.5f * kDegToRad);
        }
    } else if (controls_.posePreset == CharacterPosePreset::CatwalkWalk) {
        // M2.4 Graceful slow catwalk walk-in-place cycle (double-support + swing arc + figure-8 hip sway)
        const float cad = std::clamp(controls_.walkCadenceHz, 0.35f, 1.40f);
        const float stride = std::clamp(controls_.walkStrideScale, 0.40f, 1.40f);
        const float phi = 2.0f * kPi * cad * t;
        const float sinPhi = std::sin(phi);
        const float cosPhi = std::cos(phi);

        struct FootGait { float fwdZ; float liftY; float pitchDeg; float toeDeg; };
        auto evalFoot = [&](float phaseRad) -> FootGait {
            float u = std::fmod(phaseRad / (2.0f * kPi), 1.0f);
            if (u < 0.0f) { u += 1.0f; }
            const float halfStride = 0.165f * stride;
            constexpr float kStanceFrac = 0.55f;
            FootGait fg{};
            if (u < kStanceFrac) {
                const float s = u / kStanceFrac; // 0 = heel-strike (+halfStride), 1 = toe-off (-halfStride)
                fg.fwdZ = halfStride * (1.0f - 2.0f * s);
                fg.liftY = 0.0f;
                if (s < 0.18f) {
                    const float a = 1.0f - s / 0.18f;
                    fg.pitchDeg = -6.5f * a * stride; // Gentle heel-strike dorsiflexion
                } else if (s > 0.72f) {
                    const float a = (s - 0.72f) / 0.28f;
                    fg.pitchDeg = 13.5f * a * a * stride; // Heel rises into push-off
                    fg.toeDeg = -13.0f * a * a * stride;  // Forefoot stays planted
                }
            } else {
                const float v = (u - kStanceFrac) / (1.0f - kStanceFrac); // 0..1 swing
                fg.fwdZ = halfStride * (-std::cos(kPi * v));
                fg.liftY = 0.070f * stride * std::pow(std::max(0.0f, std::sin(kPi * v)), 1.15f);
                // Smooth trailing plantarflexion -> mid-swing level -> pre-strike dorsiflexion
                fg.pitchDeg = std::lerp(11.0f, -6.5f, v) * stride;
                fg.toeDeg = -5.0f * (1.0f - v) * stride;
            }
            return fg;
        };

        const FootGait rFoot = evalFoot(phi);
        const FootGait lFoot = evalFoot(phi + kPi);
        rightFootFwdOffset = rFoot.fwdZ;
        rightFootLiftOffset = rFoot.liftY;
        rightFootPitchDeg = rFoot.pitchDeg;
        rightToePitchDeg = rFoot.toeDeg;
        leftFootFwdOffset = lFoot.fwdZ;
        leftFootLiftOffset = lFoot.liftY;
        leftFootPitchDeg = lFoot.pitchDeg;
        leftToePitchDeg = lFoot.toeDeg;

        // Narrow catwalk foot track with clean inner-boot clearance (zero knee/boot clipping)
        leftFootLatOffset = -0.068f;
        rightFootLatOffset = +0.068f;
        leftFootYawDeg = 5.0f;
        rightFootYawDeg = -5.0f;

        // COM double-frequency vertical bounce (peaks at mid-stance, dips at heel-strike) + lateral weight transfer
        comShift.x = -0.028f * stride * sinPhi;
        comShift.y += (-0.016f + 0.017f * (-std::cos(2.0f * phi))) * stride;
        comShift.z = 0.008f;

        // Pelvis catwalk figure-8 hip drop & twist (+Y yaw advances right hip when right foot leads)
        const float pelvRoll = -4.6f * stride * sinPhi;
        const float pelvYaw  =  6.5f * stride * cosPhi;
        applyWorldDeltaRotation(localMats, bPelvis_, float3(0.0f, 0.0f, 1.0f), pelvRoll * kDegToRad);
        applyWorldDeltaRotation(localMats, bPelvis_, float3(0.0f, 1.0f, 0.0f), pelvYaw  * kDegToRad);
        applyWorldDeltaRotation(localMats, bPelvis_, float3(1.0f, 0.0f, 0.0f),  1.8f * kDegToRad);

        // Counter-rotating S-curve spine stabilizes shoulders & gaze
        applyWorldDeltaRotation(localMats, bSpine_,  float3(0.0f, 0.0f, 1.0f), -0.35f * pelvRoll * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine_,  float3(0.0f, 1.0f, 0.0f), -0.35f * pelvYaw  * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine1_, float3(0.0f, 0.0f, 1.0f), -0.38f * pelvRoll * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine1_, float3(0.0f, 1.0f, 0.0f), -0.45f * pelvYaw  * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine1_, float3(1.0f, 0.0f, 0.0f), -2.2f * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine2_, float3(0.0f, 0.0f, 1.0f), -0.22f * pelvRoll * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine2_, float3(0.0f, 1.0f, 0.0f), -0.45f * pelvYaw  * kDegToRad);

        // Composed runway head poise with gentle forward gaze
        applyWorldDeltaRotation(localMats, bNeck_, float3(0.0f, 1.0f, 0.0f), 0.20f * pelvYaw * kDegToRad);
        applyWorldDeltaRotation(localMats, bHead_, float3(0.0f, 1.0f, 0.0f), (0.25f * pelvYaw + 2.0f * std::sin(0.5f * phi)) * kDegToRad);
        applyWorldDeltaRotation(localMats, bHead_, float3(1.0f, 0.0f, 0.0f), (1.2f + 0.8f * std::cos(2.0f * phi)) * kDegToRad);

        // Relaxed lowered shoulders + clean sagittal counter-phase arm swing beside the hips
        // (-X pitch swings arm forward +Z; slight outward elbow clearance avoids crossing torso)
        applyWorldDeltaRotation(localMats, bLClav_, float3(0.0f, 0.0f, 1.0f), -2.5f * kDegToRad);
        applyWorldDeltaRotation(localMats, bRClav_, float3(0.0f, 0.0f, 1.0f),  2.5f * kDegToRad);

        const float lFwd = std::max(0.0f, cosPhi);
        const float rFwd = std::max(0.0f, -cosPhi);
        const float lArmSwingDeg = -10.5f * stride * cosPhi;
        const float rArmSwingDeg =  10.5f * stride * cosPhi;
        applyWorldDeltaRotation(localMats, bLUArm_, float3(0.0f, 0.0f, 1.0f), (-9.5f + 2.5f * lFwd) * kDegToRad);
        applyWorldDeltaRotation(localMats, bLUArm_, float3(1.0f, 0.0f, 0.0f), lArmSwingDeg * kDegToRad);
        applyWorldDeltaRotation(localMats, bLFArm_, float3(1.0f, 0.0f, 0.0f), (-5.5f - 5.0f * lFwd) * kDegToRad);
        applyWorldDeltaRotation(localMats, bLFArm_, float3(0.0f, 0.0f, 1.0f), ( 2.5f + 3.5f * lFwd) * kDegToRad);
        applyWorldDeltaRotation(localMats, bLHand_, float3(0.0f, 0.0f, 1.0f), -3.5f * kDegToRad);

        applyWorldDeltaRotation(localMats, bRUArm_, float3(0.0f, 0.0f, 1.0f), ( 9.5f - 2.5f * rFwd) * kDegToRad);
        applyWorldDeltaRotation(localMats, bRUArm_, float3(1.0f, 0.0f, 0.0f), rArmSwingDeg * kDegToRad);
        applyWorldDeltaRotation(localMats, bRFArm_, float3(1.0f, 0.0f, 0.0f), (-5.5f - 5.0f * rFwd) * kDegToRad);
        applyWorldDeltaRotation(localMats, bRFArm_, float3(0.0f, 0.0f, 1.0f), (-2.5f - 3.5f * rFwd) * kDegToRad);
        applyWorldDeltaRotation(localMats, bRHand_, float3(0.0f, 0.0f, 1.0f),  3.5f * kDegToRad);

        for (int32_t fb : leftFingerBones_) {
            applyWorldDeltaRotation(localMats, fb, float3(0.0f, 0.0f, 1.0f), -8.0f * kDegToRad);
        }
        for (int32_t fb : rightFingerBones_) {
            applyWorldDeltaRotation(localMats, fb, float3(0.0f, 0.0f, 1.0f),  8.0f * kDegToRad);
        }
    } else if (clipModeActive) {
        if (ozzWanted && activeClipOzzId_ != UINT32_MAX &&
            evaluateOzzBaseAndLayers(activeClipOzzId_, sampleClipTime, controls_.clipLoop, UINT32_MAX, 0.0f, true, 1.0f)) {
            // M5.1/M5.2 ozz-animation 4-wide SIMD SamplingJob + Layered BlendingJob
            ozzPathUsed = true;
        } else if (activeClip_ && activeClip_->valid()) {
            ensureLocalMatsInitialized();
            // M4.1 Legacy Scalar Keyframe Sampling with Rest-Pose Delta Retargeting
            uint32_t f0 = 0u, f1 = 0u;
            float frameAlpha = 0.0f;
            activeClip_->resolveFrameBracket(sampleClipTime, controls_.clipLoop, f0, f1, frameAlpha);
            const size_t trackCount = std::min(activeClip_->tracks.size(), activeClipTrackToBone_.size());
            for (size_t ti = 0u; ti < trackCount; ++ti) {
                const int32_t boneIdx = activeClipTrackToBone_[ti];
                if (boneIdx < 0 || static_cast<size_t>(boneIdx) >= n) {
                    continue;
                }
                const auto sample = activeClip_->sampleTrack(static_cast<uint32_t>(ti), f0, f1, frameAlpha);
                const AnimDecomposedTrs& rest = bones_[boneIdx].restTrs;
                const float3 pos = sample.hasPos ? (rest.pos + sample.posDelta) : rest.pos;
                const AnimQuat rot = sample.hasRot
                    ? (sample.rotRestRelative ? animQuatNormalize(animQuatMul(rest.rot, sample.rot)) : sample.rot)
                    : rest.rot;
                const float3 scl = sample.hasScale
                    ? float3(rest.scale.x * sample.scaleMult.x, rest.scale.y * sample.scaleMult.y, rest.scale.z * sample.scaleMult.z)
                    : rest.scale;
                localMats[boneIdx] = animMat4FromTrs(pos, rot, scl);
            }
        } else {
            ensureLocalMatsInitialized();
        }
    }

    // M4.5B / M5.1 Multi-HKX Skeletal Animation State Machine & Choreography Timeline Evaluation
    float smAppliedRootYawDeg = 0.0f;
    bool smSnapshotBlendPending = false;
    float smSnapshotBlendAlpha = 1.0f;
    if (stateMachineActive) {
        auto blendTrsMats = [&](const std::vector<float4x4>& fromMats, std::vector<float4x4>& inOutToMats, float alpha) {
            if (fromMats.size() != n || inOutToMats.size() != n || alpha >= 0.9999f) {
                return;
            }
            const float a = std::clamp(alpha, 0.0f, 1.0f);
            for (size_t i = 0u; i < n; ++i) {
                const AnimDecomposedTrs fromTrs = animDecomposeMat4(fromMats[i]);
                const AnimDecomposedTrs toTrs = animDecomposeMat4(inOutToMats[i]);
                const float3 pos = fromTrs.pos * (1.0f - a) + toTrs.pos * a;
                const AnimQuat rot = animQuatSlerp(fromTrs.rot, toTrs.rot, a);
                const float3 scl = fromTrs.scale * (1.0f - a) + toTrs.scale * a;
                inOutToMats[i] = animMat4FromTrs(pos, rot, scl);
            }
        };

        smLastBlendActive_ = false;
        smLastBlendAlpha_ = 1.0f;
        smLastOutgoingLabel_.clear();

        const bool usePathChoreography = rootMotionActive &&
            (propInteractRequested ||
             controls_.rootMotionMode == CharacterRootMotionMode::RunwayCatwalk ||
             controls_.rootMotionMode == CharacterRootMotionMode::CircularShowcase);
        if (!usePathChoreography && controls_.animTimelinePreset != CharacterAnimTimelinePreset::Off && !smTimelineSegments_.empty()) {
            // Deterministic timeline evaluation: supports both continuous 60Hz playback AND exact time scrubbing
            float accT = 0.0f;
            float baseYawDeg = 0.0f;
            uint32_t segIdx = static_cast<uint32_t>(smTimelineSegments_.size() - 1u);
            float localT = 0.0f;
            for (size_t i = 0u; i < smTimelineSegments_.size(); ++i) {
                const float segDur = std::max(smTimelineSegments_[i].durationSec, 0.05f);
                if (smTimelineSampleTime < accT + segDur || i + 1u == smTimelineSegments_.size()) {
                    segIdx = static_cast<uint32_t>(i);
                    localT = std::clamp(smTimelineSampleTime - accT, 0.0f, segDur);
                    break;
                }
                accT += segDur;
                baseYawDeg += smTimelineSegments_[i].turnYawDeltaDeg;
            }

            const auto& seg = smTimelineSegments_[segIdx];
            const float segDur = std::max(seg.durationSec, 0.05f);
            const float segFrac = std::clamp(localT / segDur, 0.0f, 1.0f);
            const float yawSweep = animQuinticSmoothstep((segFrac - 0.10f) / 0.80f);
            smHeadingYawDeg_ = controls_.animApplyTurnRootYaw ? (baseYawDeg + seg.turnYawDeltaDeg * yawSweep) : 0.0f;
            smAppliedRootYawDeg = smHeadingYawDeg_;

            const BoundAnimClip* inBound = resolveBoundClipForState(seg.state, seg.clipOverride);
            const float blendScale = std::clamp(controls_.animStateBlendScale, 0.25f, 2.5f);
            const float blendDur = std::min(seg.blendInSec * blendScale, segDur * 0.48f);
            const bool canBlendPrev = (segIdx > 0u) ||
                (controls_.animTimelineLoop && (smTimelineLoopCount_ > 0u ||
                    (controls_.fixedTimeSeconds >= smTimelineTotalSec_ && smTimelineTotalSec_ > 1e-4f)));
            const BoundAnimClip* outBound = nullptr;
            float outTime = 0.0f;
            bool outLoop = true;
            float blendAlpha = 1.0f;
            CharacterAnimStateId outState = CharacterAnimStateId::Idle;
            if (canBlendPrev && blendDur > 1e-4f && localT < blendDur) {
                const uint32_t prevIdx = (segIdx == 0u)
                    ? static_cast<uint32_t>(smTimelineSegments_.size() - 1u)
                    : (segIdx - 1u);
                const auto& prevSeg = smTimelineSegments_[prevIdx];
                outBound = resolveBoundClipForState(prevSeg.state, prevSeg.clipOverride);
                if (outBound != nullptr) {
                    outTime = (std::max(prevSeg.durationSec, 0.05f) + localT) * prevSeg.playbackSpeed;
                    outLoop = prevSeg.loopClip;
                    blendAlpha = animQuinticSmoothstep(localT / blendDur);
                    outState = prevSeg.state;
                }
            }

            if (inBound != nullptr) {
                smCurrent_.state = seg.state;
                smCurrent_.bound = inBound;
                smCurrent_.clipKey = inBound->clip->name;
                smLastClipLabel_ = inBound->clip->label;
            }
            smLastSegLabel_ = seg.label;
            smLastSegIdx_ = segIdx;

            if (ozzWanted && inBound != nullptr && inBound->ozzClipId != UINT32_MAX &&
                (outBound == nullptr || outBound->ozzClipId != UINT32_MAX)) {
                // M5.1/M5.2 ozz-animation SIMD SamplingJob + Multi-Layer BlendingJob (zero mat4 <-> TRS decomposition!)
                if (outBound != nullptr) {
                    ozzPathUsed = evaluateOzzBaseAndLayers(
                        inBound->ozzClipId, localT * seg.playbackSpeed, seg.loopClip,
                        outBound->ozzClipId, outTime, outLoop, blendAlpha);
                    smOutgoing_.state = outState;
                    smLastOutgoingLabel_ = outBound->clip->label;
                    smLastBlendActive_ = true;
                    smLastBlendAlpha_ = blendAlpha;
                } else {
                    ozzPathUsed = evaluateOzzBaseAndLayers(
                        inBound->ozzClipId, localT * seg.playbackSpeed, seg.loopClip,
                        UINT32_MAX, 0.0f, true, 1.0f);
                }
            }
            if (!ozzPathUsed) {
                ensureLocalMatsInitialized();
                if (inBound != nullptr) {
                    sampleBoundClipToLocalMats(*inBound, localT * seg.playbackSpeed, seg.loopClip, localMats);
                }
                if (outBound != nullptr) {
                    std::vector<float4x4> outgoingMats;
                    sampleBoundClipToLocalMats(*outBound, outTime, outLoop, outgoingMats);
                    blendTrsMats(outgoingMats, localMats, blendAlpha);
                    smOutgoing_.state = outState;
                    smLastOutgoingLabel_ = outBound->clip->label;
                    smLastBlendActive_ = true;
                    smLastBlendAlpha_ = blendAlpha;
                }
            }
        } else {
            // Manual Interactive Multi-State Machine (also driven by M5.4A RunwayCatwalk & CircularShowcase)
            if (smCurrent_.bound == nullptr) {
                const CharacterAnimStateId bootState = usePathChoreography
                    ? CharacterAnimStateId::Walk
                    : controls_.animTargetState;
                (void)requestAnimState(bootState, 0.0f, true);
            }
            // M5.5A Auto Turn-in-Place (Locked-Foot Pivot when camera orbits behind Idle)
            {
                auto wrapDegTip = [](float deg) -> float {
                    float w = std::fmod(deg + 180.0f, 360.0f);
                    if (w < 0.0f) { w += 360.0f; }
                    return w - 180.0f;
                };
                const float dtTip = (dtSeconds > 1e-5f) ? std::clamp(dtSeconds, 1.0f / 240.0f, 1.0f / 15.0f) : 0.0f;
                if (turnInPlaceCooldownSec_ > 0.0f && dtTip > 0.0f) {
                    turnInPlaceCooldownSec_ = std::max(0.0f, turnInPlaceCooldownSec_ - dtTip);
                }
                const bool tipEligible = controls_.turnInPlaceEnabled && controls_.animApplyTurnRootYaw &&
                    controls_.clipPlaying && !usePathChoreography && !motionControlActive && hasGazeCameraWorldPos_ &&
                    (controls_.rootMotionMode == CharacterRootMotionMode::InPlace ||
                     controls_.rootMotionMode == CharacterRootMotionMode::FreeLocomotion);
                const bool currentlyTurning = (smCurrent_.state == CharacterAnimStateId::TurnLeft ||
                    smCurrent_.state == CharacterAnimStateId::TurnRight ||
                    smCurrent_.state == CharacterAnimStateId::Turn180);
                if (tipEligible) {
                    const float camDx = gazeCameraWorldPos_.x - rootWorldPos_.x;
                    const float camDz = gazeCameraWorldPos_.z - rootWorldPos_.z;
                    if (std::hypot(camDx, camDz) > 0.25f) {
                        const float camYawDeg = std::atan2(camDx, camDz) * kRadToDeg;
                        const float yawErrDeg = wrapDegTip(camYawDeg - smHeadingYawDeg_);
                        turnInPlaceLastYawErrDeg_ = yawErrDeg;
                        const float triggerDeg = std::clamp(controls_.turnInPlaceTriggerDeg, 35.0f, 110.0f);
                        const float dwellReq = std::clamp(controls_.turnInPlaceDwellSec, 0.05f, 1.5f);
                        if (smCurrent_.state == CharacterAnimStateId::Idle && !smBlendActive_) {
                            turnInPlaceActive_ = false;
                            if (turnInPlaceCooldownSec_ <= 0.0f && std::abs(yawErrDeg) >= triggerDeg) {
                                turnInPlaceDwellSec_ += dtTip;
                                if (turnInPlaceDwellSec_ >= dwellReq) {
                                    const CharacterAnimStateId turnState = (std::abs(yawErrDeg) >= 135.0f)
                                        ? CharacterAnimStateId::Turn180
                                        : ((yawErrDeg > 0.0f) ? CharacterAnimStateId::TurnLeft : CharacterAnimStateId::TurnRight);
                                    const float startYaw = smHeadingYawDeg_;
                                    if (requestAnimState(turnState, 0.22f, true)) {
                                        smCurrent_.turnYawStartDeg = startYaw;
                                        smCurrent_.turnYawDeltaDeg = yawErrDeg;
                                        smReturnState_ = CharacterAnimStateId::Idle;
                                        turnInPlaceActive_ = true;
                                        turnInPlaceDwellSec_ = 0.0f;
                                        turnInPlaceCooldownSec_ = 0.22f;
                                        ++turnInPlaceTriggerCount_;
                                        spdlog::info(
                                            "[CharacterRig][TurnInPlace] Auto pivot '{}' (camErr={:+.1f}deg, count={})",
                                            characterAnimStateDisplayName(turnState), yawErrDeg, turnInPlaceTriggerCount_);
                                    }
                                }
                            } else {
                                turnInPlaceDwellSec_ = std::max(0.0f, turnInPlaceDwellSec_ - dtTip * 2.5f);
                            }
                        } else if (!currentlyTurning) {
                            turnInPlaceActive_ = false;
                            turnInPlaceDwellSec_ = 0.0f;
                        }
                    }
                } else {
                    if (!currentlyTurning) {
                        turnInPlaceActive_ = false;
                    }
                    turnInPlaceDwellSec_ = 0.0f;
                }
            }
            if (smCurrent_.bound != nullptr && smCurrent_.bound->clip) {
                const float inTime = (controls_.fixedTimeSeconds >= 0.0f)
                    ? (controls_.fixedTimeSeconds * clipSpeed * smCurrent_.playbackSpeed)
                    : smCurrent_.clipTimeSec;
                smLastClipLabel_ = smCurrent_.bound->clip->label;
                smLastSegLabel_ = characterAnimStateDisplayName(smCurrent_.state);
                smLastSegIdx_ = static_cast<uint32_t>(smCurrent_.state);

                if (controls_.animApplyTurnRootYaw && std::abs(smCurrent_.turnYawDeltaDeg) > 1e-3f &&
                    smCurrent_.bound->clip->durationSeconds > 1e-3f) {
                    const float u = std::clamp(inTime / smCurrent_.bound->clip->durationSeconds, 0.0f, 1.0f);
                    // Complete quintic turn yaw sweep cleanly by u=0.80 before one-shot auto-return blend engages
                    smHeadingYawDeg_ = smCurrent_.turnYawStartDeg +
                        smCurrent_.turnYawDeltaDeg * animQuinticSmoothstep((u - 0.08f) / 0.72f);
                } else if (!controls_.animApplyTurnRootYaw) {
                    smHeadingYawDeg_ = 0.0f;
                }
                smAppliedRootYawDeg = smHeadingYawDeg_;
                if (!rootMotionActive) {
                    rootWorldYawDeg_ = smHeadingYawDeg_;
                }

                const bool liveBlend = smBlendActive_ && smBlendDurationSec_ > 1e-5f;
                const float alpha = liveBlend ? animQuinticSmoothstep(smBlendElapsedSec_ / smBlendDurationSec_) : 1.0f;
                if (liveBlend) {
                    smLastBlendActive_ = true;
                    smLastBlendAlpha_ = alpha;
                }

                const bool useSnapBlend = liveBlend && smBlendFromSnapshotActive_ &&
                    (smBlendFromSnapshot_.size() == n || ozzRuntime_.hasSnapshot());
                const bool useDualBlend = liveBlend && !useSnapBlend &&
                    smHasOutgoing_ && smOutgoing_.bound != nullptr && smOutgoing_.bound->clip;

                if (ozzWanted && smCurrent_.bound->ozzClipId != UINT32_MAX &&
                    (!useDualBlend || smOutgoing_.bound->ozzClipId != UINT32_MAX)) {
                    if (useDualBlend) {
                        ozzPathUsed = evaluateOzzBaseAndLayers(
                            smCurrent_.bound->ozzClipId, inTime, smCurrent_.loop,
                            smOutgoing_.bound->ozzClipId, smOutgoing_.clipTimeSec, smOutgoing_.loop,
                            alpha);
                        smLastOutgoingLabel_ = smOutgoing_.bound->clip->label;
                    } else {
                        ozzPathUsed = evaluateOzzBaseAndLayers(
                            smCurrent_.bound->ozzClipId, inTime, smCurrent_.loop,
                            UINT32_MAX, 0.0f, true, 1.0f);
                        if (useSnapBlend) {
                            smSnapshotBlendPending = true;
                            smSnapshotBlendAlpha = alpha;
                            smLastOutgoingLabel_ = smOutgoing_.bound && smOutgoing_.bound->clip
                                ? smOutgoing_.bound->clip->label : std::string("Previous Pose");
                        }
                    }
                }
                if (!ozzPathUsed) {
                    ensureLocalMatsInitialized();
                    sampleBoundClipToLocalMats(*smCurrent_.bound, inTime, smCurrent_.loop, localMats);
                    if (useSnapBlend) {
                        smSnapshotBlendPending = true;
                        smSnapshotBlendAlpha = alpha;
                        smLastOutgoingLabel_ = smOutgoing_.bound && smOutgoing_.bound->clip
                            ? smOutgoing_.bound->clip->label : std::string("Previous Pose");
                    } else if (useDualBlend) {
                        std::vector<float4x4> outgoingMats;
                        sampleBoundClipToLocalMats(*smOutgoing_.bound, smOutgoing_.clipTimeSec, smOutgoing_.loop, outgoingMats);
                        blendTrsMats(outgoingMats, localMats, alpha);
                        smLastOutgoingLabel_ = smOutgoing_.bound->clip->label;
                    }
                }
            } else {
                ensureLocalMatsInitialized();
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 2.5: M2.4 Natural Idle Micro-Motions (Weight-Shift Sway & Gaze Drift)
    // ------------------------------------------------------------------------
    if (idleMicroActive) {
        const float m = std::clamp(controls_.idleMicroMotionScale, 0.0f, 2.0f);
        // Non-repeating organic multi-harmonic lateral weight transfer (feet remain pinned by Leg IK)
        const float sway = (0.65f * std::sin(2.0f * kPi * 0.145f * t) +
                            0.35f * std::sin(2.0f * kPi * 0.089f * t + 1.15f)) * m;
        const float swayFwd = std::sin(2.0f * kPi * 0.112f * t + 0.6f) * m;
        comShift.x += 0.015f * sway;
        comShift.y += -0.0018f * sway * sway;
        comShift.z += 0.0045f * swayFwd;

        applyWorldDeltaRotation(localMats, bPelvis_, float3(0.0f, 0.0f, 1.0f),  1.65f * sway * kDegToRad);
        applyWorldDeltaRotation(localMats, bPelvis_, float3(0.0f, 1.0f, 0.0f),  1.40f * sway * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine_,  float3(0.0f, 0.0f, 1.0f), -0.65f * sway * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine1_, float3(0.0f, 0.0f, 1.0f), -0.85f * sway * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine2_, float3(0.0f, 1.0f, 0.0f), -1.10f * sway * kDegToRad);
        applyWorldDeltaRotation(localMats, bLUArm_,  float3(0.0f, 0.0f, 1.0f),  1.15f * sway * kDegToRad);
        applyWorldDeltaRotation(localMats, bRUArm_,  float3(0.0f, 0.0f, 1.0f),  1.15f * sway * kDegToRad);

        // Lifelike head & gaze micro-motion with soft dwell plateaus (tanh-shaped slow glances)
        const float gazeYawDeg = 5.4f * std::tanh(
            1.55f * std::sin(2.0f * kPi * 0.108f * t + 0.35f) +
            0.70f * std::sin(2.0f * kPi * 0.064f * t + 2.05f)) * m;
        const float gazePitchDeg = 2.2f * std::sin(2.0f * kPi * 0.165f * t + 0.85f) * m;
        const float gazeRollDeg = 2.0f * std::sin(2.0f * kPi * 0.128f * t + 1.85f) * m;
        applyWorldDeltaRotation(localMats, bNeck_, float3(0.0f, 1.0f, 0.0f), 0.35f * gazeYawDeg   * kDegToRad);
        applyWorldDeltaRotation(localMats, bNeck_, float3(1.0f, 0.0f, 0.0f), 0.35f * gazePitchDeg * kDegToRad);
        applyWorldDeltaRotation(localMats, bHead_, float3(0.0f, 1.0f, 0.0f), 0.65f * gazeYawDeg   * kDegToRad);
        applyWorldDeltaRotation(localMats, bHead_, float3(1.0f, 0.0f, 0.0f), 0.65f * gazePitchDeg * kDegToRad);
        applyWorldDeltaRotation(localMats, bHead_, float3(0.0f, 0.0f, 1.0f),         gazeRollDeg  * kDegToRad);
    }

    auto applyBoneWorldDelta = [&](int32_t boneIdx, float3 axisWorld, float angleRad) {
        if (boneIdx < 0 || static_cast<size_t>(boneIdx) >= n || std::abs(angleRad) < 1e-7f) {
            return;
        }
        if (ozzPathUsed) {
            const float4x4 Rrest = orthonormalize3x3(bones_[boneIdx].restWorld);
            const float4x4 dLocal = transpose3x3(Rrest) * makeRotationAxisAngle(axisWorld, angleRad) * Rrest;
            ozzRuntime_.postMultiplyLocalRotMat3(boneIdx, dLocal);
        } else {
            applyWorldDeltaRotation(localMats, boneIdx, axisWorld, angleRad);
        }
    };

    // ------------------------------------------------------------------------
    // Stage 2.8: M6.3 Direct Core-Bone Neural Synthesis Write (24 XPMSSE Core Bones)
    // Writes neural Decompressor local TRS into the 24 core locomotion bones right BEFORE
    // Stage 3 thoracic breathing, high-heel COM lift & Stage 3.55 SoA Dead Blending!
    // ------------------------------------------------------------------------
    if (hasDirectMotionSynthPose && !motionSynthFrame.coreBoneIndices.empty()) {
        if (ozzPathUsed) {
            ozzRuntime_.writeCoreBoneLocalTrs(
                motionSynthFrame.coreBoneIndices,
                motionSynthFrame.coreBoneLocalTrs);
        } else {
            ensureLocalMatsInitialized();
            const size_t cnt = std::min(motionSynthFrame.coreBoneIndices.size(), motionSynthFrame.coreBoneLocalTrs.size());
            for (size_t i = 0u; i < cnt; ++i) {
                const uint16_t bi = motionSynthFrame.coreBoneIndices[i];
                if (bi < n) {
                    const auto& trs = motionSynthFrame.coreBoneLocalTrs[i];
                    localMats[bi] = animMat4FromTrs(trs.pos, trs.rot, trs.scale);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3: Subtle Live Thoracic Breathing Layer (even in BindAPose / Clip mode if enabled)
    // (Skipped when already folded into ozz BlendingJob::additive_layers above!)
    // ------------------------------------------------------------------------
    if (breathingApplied && std::abs(breathPhase) > 1e-6f && !ozzBreathAppliedInBlendingJob) {
        const float bp = breathPhase;
        applyBoneWorldDelta(bSpine1_, float3(1.0f, 0.0f, 0.0f), -0.9f * bp * kDegToRad);
        applyBoneWorldDelta(bSpine2_, float3(1.0f, 0.0f, 0.0f), -1.3f * bp * kDegToRad);
        applyBoneWorldDelta(bLClav_,  float3(0.0f, 0.0f, 1.0f),  0.8f * bp * kDegToRad);
        applyBoneWorldDelta(bRClav_,  float3(0.0f, 0.0f, 1.0f), -0.8f * bp * kDegToRad);
        // Subtle head counter-stabilization so gaze stays calm while chest breathes
        applyBoneWorldDelta(bHead_,   float3(1.0f, 0.0f, 0.0f),  1.2f * bp * kDegToRad);
    }

    // Apply COM translation in world space (conjugating through parent of COM)
    if (bCom_ >= 0 && (std::abs(comShift.x) > 1e-6f || std::abs(comShift.y) > 1e-6f || std::abs(comShift.z) > 1e-6f)) {
        const int32_t p = bones_[bCom_].parent;
        const float4x4 RparentT = (p >= 0) ? transpose3x3(orthonormalize3x3(bones_[p].restWorld)) : float4x4::Identity();
        const float4 dLocal = RparentT * float4(comShift.x, comShift.y, comShift.z, 0.0f);
        if (ozzPathUsed) {
            ozzRuntime_.addLocalTranslation(bCom_, float3(dLocal.x, dLocal.y, dLocal.z));
        } else {
            localMats[bCom_].AddTranslation(float3(dLocal.x, dLocal.y, dLocal.z));
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3.55: M6.1 Per-Joint SoA Dead Blending
    // Runs strictly in CHARACTER-LOCAL skeletal space BEFORE bRoot_ world yaw/translation
    // is applied so world root tracking never lags while all limbs/spine preserve exact momentum!
    // ------------------------------------------------------------------------
    if (ozzPathUsed) {
        ozzRuntime_.applyDeadBlendAndTrackVelocity(
            dtSeconds,
            controls_.deadBlendingEnabled,
            poseEvaluated_ && !resetHistoryNextFrame_);
    }

    // M4.5B / M5.4A Apply smooth Turn / Path root heading yaw around world +Y onto NPC Root [Root]
    auto wrapDeg180Local = [](float deg) -> float {
        float w = std::fmod(deg + 180.0f, 360.0f);
        if (w < 0.0f) { w += 360.0f; }
        return w - 180.0f;
    };
    if (!rootMotionActive) {
        if (lastRootMotionMode_ != CharacterRootMotionMode::InPlace || rootMotionResetPending_) {
            rootWorldPos_ = float3(0.0f, 0.0f, 0.0f);
            rootWorldVel_ = float3(0.0f, 0.0f, 0.0f);
            rootSmoothedSpeedMps_ = 0.0f;
            rootPrevFootLocalValid_ = false;
            rootPathPhaseLabel_.clear();
            rootMotionResetPending_ = false;
            lastRootMotionMode_ = CharacterRootMotionMode::InPlace;
        }
        rootWorldYawDeg_ = stateMachineActive ? wrapDeg180Local(smAppliedRootYawDeg) : 0.0f;
    } else {
        if (lastRootMotionMode_ != controls_.rootMotionMode) {
            rootPrevFootLocalValid_ = false;
            footLockResetPending_ = true;
            if (controls_.rootMotionMode == CharacterRootMotionMode::RunwayCatwalk) {
                runwayPhase_ = RunwayPathPhase::OutboundWalk;
                runwayPhaseElapsedSec_ = 0.0f;
            }
            lastRootMotionMode_ = controls_.rootMotionMode;
        }
        if (controls_.rootMotionMode == CharacterRootMotionMode::FreeLocomotion) {
            rootWorldYawDeg_ = stateMachineActive ? wrapDeg180Local(smAppliedRootYawDeg) : rootWorldYawDeg_;
        } else if (controls_.rootMotionMode == CharacterRootMotionMode::RunwayCatwalk &&
                   (runwayPhase_ == RunwayPathPhase::FrontTurn180 || runwayPhase_ == RunwayPathPhase::BackTurn180)) {
            rootWorldYawDeg_ = wrapDeg180Local(smAppliedRootYawDeg);
        }
    }
    const float preRootStageYawDeg = rootMotionActive
        ? rootWorldYawDeg_
        : (stateMachineActive ? smAppliedRootYawDeg : 0.0f);
    if (bRoot_ >= 0 && std::abs(preRootStageYawDeg) > 1e-4f) {
        applyBoneWorldDelta(bRoot_, float3(0.0f, 1.0f, 0.0f), preRootStageYawDeg * kDegToRad);
    }

    // M4.5B Inertial-safe snapshot blend (used when entering State Machine from procedural pose or mid-blend interrupt)
    if (smSnapshotBlendPending && smSnapshotBlendAlpha < 0.9999f) {
        if (ozzPathUsed && ozzRuntime_.hasSnapshot()) {
            ozzRuntime_.blendFromSnapshotToWorking(smSnapshotBlendAlpha);
        } else if (!ozzPathUsed && smBlendFromSnapshot_.size() == n) {
            for (size_t i = 0u; i < n; ++i) {
                const AnimDecomposedTrs targetTrs = animDecomposeMat4(localMats[i]);
                const AnimDecomposedTrs& fromTrs = smBlendFromSnapshot_[i];
                const float3 blendedPos = fromTrs.pos * (1.0f - smSnapshotBlendAlpha) + targetTrs.pos * smSnapshotBlendAlpha;
                const AnimQuat blendedRot = animQuatSlerp(fromTrs.rot, targetTrs.rot, smSnapshotBlendAlpha);
                const float3 blendedScl = fromTrs.scale * (1.0f - smSnapshotBlendAlpha) + targetTrs.scale * smSnapshotBlendAlpha;
                localMats[i] = animMat4FromTrs(blendedPos, blendedRot, blendedScl);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3.5: M4.1 Smooth TRS Cross-Fade Blending (Pose <-> Clip / Pose <-> StateMachine)
    // ------------------------------------------------------------------------
    if (crossFadeActive_ && crossFadeAlpha < 0.9999f) {
        if (ozzPathUsed && ozzRuntime_.hasSnapshot()) {
            ozzRuntime_.blendFromSnapshotToWorking(crossFadeAlpha);
        } else if (!ozzPathUsed && crossFadeFromTrs_.size() == n) {
            for (size_t i = 0u; i < n; ++i) {
                const AnimDecomposedTrs targetTrs = animDecomposeMat4(localMats[i]);
                const AnimDecomposedTrs& fromTrs = crossFadeFromTrs_[i];
                const float3 blendedPos = fromTrs.pos * (1.0f - crossFadeAlpha) + targetTrs.pos * crossFadeAlpha;
                const AnimQuat blendedRot = animQuatSlerp(fromTrs.rot, targetTrs.rot, crossFadeAlpha);
                const float3 blendedScl = fromTrs.scale * (1.0f - crossFadeAlpha) + targetTrs.scale * crossFadeAlpha;
                localMats[i] = animMat4FromTrs(blendedPos, blendedRot, blendedScl);
            }
        }
    }

    // Measure live frame-to-frame XPMSSE bone angular continuity (deg) for transition verification telemetry
    if (ozzPathUsed) {
        lastMaxBoneStepDeg_ = ozzRuntime_.computeMaxBoneStepDegAndUpdatePrev(poseEvaluated_ && !resetHistoryNextFrame_);
    } else {
        if (poseEvaluated_ && !resetHistoryNextFrame_ && lastEvaluatedLocalMats_.size() == n) {
            float maxStepDeg = 0.0f;
            const size_t checkBones = std::min<size_t>(n, xpmsseBoneCount_ > 0u ? xpmsseBoneCount_ : n);
            for (size_t i = 0u; i < checkBones; ++i) {
                const AnimQuat qPrev = animQuatFromMat3(lastEvaluatedLocalMats_[i]);
                const AnimQuat qCurr = animQuatFromMat3(localMats[i]);
                const float d = std::min(1.0f, std::abs(qPrev.x * qCurr.x + qPrev.y * qCurr.y + qPrev.z * qCurr.z + qPrev.w * qCurr.w));
                const float angDeg = 2.0f * std::acos(d) * kRadToDeg;
                if (angDeg > maxStepDeg) {
                    maxStepDeg = angDeg;
                }
            }
            lastMaxBoneStepDeg_ = maxStepDeg;
        } else {
            lastMaxBoneStepDeg_ = 0.0f;
        }
        lastEvaluatedLocalMats_ = localMats;
    }

    // Custom SMP & VirtualEye suffix FK refresh (indices xpmsseBoneCount_ .. n - 1)
    auto refreshCustomSuffixBones = [&]() {
        const size_t startIdx = std::min<size_t>(xpmsseBoneCount_, n);
        for (size_t i = startIdx; i < n; ++i) {
            const int32_t p = bones_[i].parent;
            if (p >= 0 && static_cast<size_t>(p) < n) {
                currentWorldMats_[i] = currentWorldMats_[p] * bones_[i].restLocal;
            } else {
                currentWorldMats_[i] = bones_[i].restLocal;
            }
        }
        for (size_t i = startIdx; i < n; ++i) {
            const int32_t p = bones_[i].parent;
            if (p >= 0 && static_cast<size_t>(p) > i && static_cast<size_t>(p) < n) {
                currentWorldMats_[i] = currentWorldMats_[p] * bones_[i].restLocal;
            }
        }
    };

    // Forward Kinematics pass 1 (ozz SIMD LocalToModelJob vs legacy scalar FK)
    auto runFk = [&]() {
        if (ozzPathUsed) {
            ozzRuntime_.runLocalToModel(currentWorldMats_);
            refreshCustomSuffixBones();
            return;
        }
        for (size_t i = 0; i < n; ++i) {
            const int32_t p = bones_[i].parent;
            if (p >= 0 && static_cast<size_t>(p) < n) {
                currentWorldMats_[i] = currentWorldMats_[p] * localMats[i];
            } else {
                currentWorldMats_[i] = localMats[i];
            }
        }
        // Second pass for any custom bone whose parent index > bone index (safety)
        for (size_t i = 0; i < n; ++i) {
            const int32_t p = bones_[i].parent;
            if (p >= 0 && static_cast<size_t>(p) > i && static_cast<size_t>(p) < n) {
                currentWorldMats_[i] = currentWorldMats_[p] * localMats[i];
            }
        }
    };
    runFk();

    // Record exact Sampling + Blending + FK CPU latency (microseconds) for ozz vs legacy comparison
    {
        const float evalUs = std::chrono::duration<float, std::micro>(
            std::chrono::steady_clock::now() - animEvalT0).count();
        lastEvalUsedOzz_ = ozzPathUsed;
        lastAnimEvalUs_ = evalUs;
        if (ozzPathUsed) {
            lastOzzEvalUs_ = evalUs;
        } else if (anyClipDrivenMode) {
            lastLegacyEvalUs_ = evalUs;
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3.8: M5.4A Stride-Matched World Root Motion Extraction & Path Choreography
    // Extracts forward linear speed directly from the pre-IK, pre-translation grounded stance foot
    // backward displacement (-dFootFwd / dt) along headingFwd, avoiding any feedback loop with
    // Stage 4 world-space Foot-Locking while achieving zero-skating world Walk/Run locomotion.
    // ------------------------------------------------------------------------
    if (rootMotionActive && bRoot_ >= 0 && bLFoot_ >= 0 && bRFoot_ >= 0) {
        const float dtRm = (dtSeconds > 1e-5f) ? std::clamp(dtSeconds, 1.0f / 240.0f, 1.0f / 15.0f) : 0.0f;
        const bool doRmReset = !rootMotionInitialized_ || rootMotionResetPending_ || resetHistoryNextFrame_;
        if (doRmReset) {
            rootMotionInitialized_ = true;
            rootMotionResetPending_ = false;
            rootPrevFootLocalValid_ = false;
            rootWorldVel_ = float3(0.0f, 0.0f, 0.0f);
        }

        const float preYawRad = preRootStageYawDeg * kDegToRad;
        const float3 preHeadingFwd(std::sin(preYawRad), 0.0f, std::cos(preYawRad));

        const float3 rawFL = matrixTranslation(currentWorldMats_[bLFoot_]);
        const float3 rawFR = matrixTranslation(currentWorldMats_[bRFoot_]);
        const float3 rawTL = (bLToe_ >= 0 && static_cast<size_t>(bLToe_) < n) ? matrixTranslation(currentWorldMats_[bLToe_]) : rawFL;
        const float3 rawTR = (bRToe_ >= 0 && static_cast<size_t>(bRToe_) < n) ? matrixTranslation(currentWorldMats_[bRToe_]) : rawFR;
        const float restFYL = matrixTranslation(bones_[bLFoot_].restWorld).y + proceduralLift;
        const float restFYR = matrixTranslation(bones_[bRFoot_].restWorld).y + proceduralLift;
        const float restTYL = (bLToe_ >= 0 && static_cast<size_t>(bLToe_) < n)
            ? (matrixTranslation(bones_[bLToe_].restWorld).y + proceduralLift)
            : 0.005f;
        const float restTYR = (bRToe_ >= 0 && static_cast<size_t>(bRToe_) < n)
            ? (matrixTranslation(bones_[bRToe_].restWorld).y + proceduralLift)
            : 0.005f;
        const std::array<float, 2> rawSoleClear = {
            std::min(rawFL.y - restFYL, rawTL.y - restTYL),
            std::min(rawFR.y - restFYR, rawTR.y - restTYR),
        };
        const std::array<float, 2> footLocalFwd = {
            dot(float3(rawFL.x, 0.0f, rawFL.z), preHeadingFwd),
            dot(float3(rawFR.x, 0.0f, rawFR.z), preHeadingFwd),
        };

        // Determine locomotion blend authority [0..1] and physically calibrated speed prior
        float locoWeight = 0.0f;
        float locoPriorMps = 0.0f;
        if (walkActive) {
            locoWeight = 1.0f;
            const float cad = std::clamp(controls_.walkCadenceHz, 0.35f, 1.40f);
            const float stride = std::clamp(controls_.walkStrideScale, 0.40f, 1.40f);
            locoPriorMps = (2.0f * 0.165f * stride / 0.55f) * cad;
        } else if (stateMachineActive) {
            auto stateLocoW = [](CharacterAnimStateId s) -> float {
                return (s == CharacterAnimStateId::Walk || s == CharacterAnimStateId::Run) ? 1.0f : 0.0f;
            };
            auto statePriorV = [](CharacterAnimStateId s) -> float {
                if (s == CharacterAnimStateId::Run)  { return 3.60f; }
                if (s == CharacterAnimStateId::Walk) { return 1.15f; }
                return 0.0f;
            };
            if (smLastBlendActive_) {
                const float a = std::clamp(smLastBlendAlpha_, 0.0f, 1.0f);
                locoWeight = (1.0f - a) * stateLocoW(smOutgoing_.state) + a * stateLocoW(smCurrent_.state);
                locoPriorMps = ((1.0f - a) * statePriorV(smOutgoing_.state) + a * statePriorV(smCurrent_.state)) * clipSpeed;
            } else {
                locoWeight = stateLocoW(smCurrent_.state);
                locoPriorMps = statePriorV(smCurrent_.state) * clipSpeed;
            }
        } else if (clipModeActive && activeClip_) {
            const bool isRunClip = containsCaseInsensitive(activeClip_->name, "run") ||
                containsCaseInsensitive(activeClip_->name, "jog") ||
                containsCaseInsensitive(activeClip_->name, "sprint");
            const bool isWalkClip = isRunClip || activeClip_->category == "Locomotion" ||
                containsCaseInsensitive(activeClip_->name, "walk");
            if (isWalkClip) {
                locoWeight = 1.0f;
                locoPriorMps = (isRunClip ? 3.60f : 1.15f) * clipSpeed;
            }
        }

        // Extract instantaneous stance-foot backward speed strictly during true mid-stance floor contact
        // so Walk (~0.95 m/s) and authored Run (~3.8-4.1 m/s at 1.0x) match their true stride without skating.
        const bool isRunLoco = (stateMachineActive && smCurrent_.state == CharacterAnimStateId::Run) ||
            (clipModeActive && activeClip_ &&
             (containsCaseInsensitive(activeClip_->name, "run") ||
              containsCaseInsensitive(activeClip_->name, "jog") ||
              containsCaseInsensitive(activeClip_->name, "sprint")));
        const float maxBiomechSpeed = (isRunLoco ? 4.80f : 1.85f) * clipSpeed;
        float measuredSpeedMps = -1.0f;
        if (rootPrevFootLocalValid_ && dtRm > 1e-5f && locoWeight > 0.05f && controls_.clipPlaying) {
            constexpr float kMidStanceMaxClear = 0.024f;
            float wSum = 0.0f;
            float vSum = 0.0f;
            for (size_t s = 0u; s < 2u; ++s) {
                const float dFwd = footLocalFwd[s] - rootPrevFootLocalFwd_[s];
                if (std::abs(dFwd) > 0.14f) {
                    continue; // Guard clip wrap or seek jump
                }
                const float gw = 1.0f - smoothstep01(0.004f, kMidStanceMaxClear, rawSoleClear[s]);
                if (gw > 0.15f && dFwd < -1e-5f) {
                    const float vBack = std::clamp((-dFwd) / dtRm, 0.0f, maxBiomechSpeed);
                    wSum += gw;
                    vSum += gw * vBack;
                }
            }
            if (wSum > 0.15f) {
                measuredSpeedMps = vSum / wSum;
            }
        }
        rootPrevFootLocalFwd_ = footLocalFwd;
        rootPrevFootLocalValid_ = true;

        const float speedScale = std::clamp(controls_.rootMotionSpeedScale, 0.25f, 2.0f);
        if (!controls_.clipPlaying || dtRm <= 1e-5f) {
            rootWorldVel_ = float3(0.0f, 0.0f, 0.0f);
        } else {
            if (locoWeight <= 1e-3f) {
                const float alpha = 1.0f - std::exp(-dtRm / 0.055f);
                rootSmoothedSpeedMps_ += (0.0f - rootSmoothedSpeedMps_) * alpha;
                if (rootSmoothedSpeedMps_ < 0.01f) { rootSmoothedSpeedMps_ = 0.0f; }
            } else {
                if (doRmReset && rootSmoothedSpeedMps_ < 1e-3f) {
                    rootSmoothedSpeedMps_ = locoPriorMps * locoWeight;
                }
                const float targetSpd = (measuredSpeedMps >= 0.0f)
                    ? (measuredSpeedMps * locoWeight)
                    : (rootSmoothedSpeedMps_ * 0.85f + (locoPriorMps * locoWeight) * 0.15f);
                const float alpha = 1.0f - std::exp(-dtRm / 0.075f);
                rootSmoothedSpeedMps_ += (targetSpd - rootSmoothedSpeedMps_) * alpha;
            }

            const float linearSpeed = std::clamp(rootSmoothedSpeedMps_ * speedScale, 0.0f, 6.0f);
            bool propInteractLockStep = false;

            // Path choreography steering & automated phase transitions
            if (propInteractRequested && stateMachineActive) {
                if (propInteractLastMode_ != controls_.propInteractMode) {
                    setPropInteractMode(controls_.propInteractMode, true);
                }
                const float tempo = std::clamp(controls_.propInteractSpeedScale, 0.5f, 2.0f);
                const float dtP = dtRm * tempo;
                propInteractPhaseTimeSec_ += dtP;
                propInteractLastActive_ = true;
                propInteractGazeActive_ = false;
                rootPathPhaseLabel_ = characterPropInteractPhaseLabel(propInteractPhase_);

                const int32_t maxPed = static_cast<int32_t>(propPedestals_.size() - 1u);
                propSourcePedestal_ = std::clamp(propSourcePedestal_, 0, maxPed);
                propDestPedestal_ = std::clamp(propDestPedestal_, 0, maxPed);
                const auto& srcPed = propPedestals_[static_cast<size_t>(propSourcePedestal_)];
                const auto& dstPed = propPedestals_[static_cast<size_t>(propDestPedestal_)];
                const float3 srcGripW(srcPed.basePos.x, srcPed.topSurfaceY + 0.288f, srcPed.basePos.z);
                const float3 dstGripW(dstPed.basePos.x, dstPed.topSurfaceY + 0.288f, dstPed.basePos.z);

                auto steerToStandMark = [&](const InteractivePedestalAnchor& targetPed) -> bool {
                    const float dx = targetPed.standPos.x - rootWorldPos_.x;
                    const float dz = targetPed.standPos.z - rootWorldPos_.z;
                    const float dist = std::hypot(dx, dz);
                    if (dist <= 0.11f) {
                        if (smCurrent_.state != CharacterAnimStateId::Idle) {
                            (void)requestAnimState(CharacterAnimStateId::Idle, 0.24f, true);
                        }
                        return true;
                    }
                    if (smCurrent_.state != CharacterAnimStateId::Walk &&
                        smCurrent_.state != CharacterAnimStateId::Run) {
                        (void)requestAnimState(CharacterAnimStateId::Walk, 0.26f, true);
                    }
                    // Corridor waypoint navigation: hug X = -0.02 m while traversing ramp/stairs so free hand glides along X=-0.42 brass rail!
                    float wpX = targetPed.standPos.x;
                    float wpZ = targetPed.standPos.z;
                    if (std::abs(dz) > 0.42f) {
                        wpX = -0.02f;
                        wpZ = rootWorldPos_.z + ((dz > 0.0f) ? 0.65f : -0.65f);
                    }
                    const float steerYaw = std::atan2(wpX - rootWorldPos_.x, wpZ - rootWorldPos_.z) * kRadToDeg;
                    const float err = wrapDeg180Local(steerYaw - rootWorldYawDeg_);
                    const float maxRate = (dist < 0.55f) ? 165.0f : 115.0f;
                    rootWorldYawDeg_ = wrapDeg180Local(rootWorldYawDeg_ + std::clamp(err, -maxRate * dtRm, maxRate * dtRm));
                    smHeadingYawDeg_ = rootWorldYawDeg_;
                    return false;
                };

                auto alignAtStandMark = [&](const InteractivePedestalAnchor& targetPed) -> bool {
                    propInteractLockStep = true;
                    if (smCurrent_.state != CharacterAnimStateId::Idle) {
                        (void)requestAnimState(CharacterAnimStateId::Idle, 0.22f, true);
                    }
                    // Smoothly settle residual <= 12 cm arrival offset & rotate cleanly to standYawDeg
                    const float dx = targetPed.standPos.x - rootWorldPos_.x;
                    const float dz = targetPed.standPos.z - rootWorldPos_.z;
                    const float remD = std::hypot(dx, dz);
                    if (remD > 1e-3f) {
                        const float moveStep = std::min(remD, 0.42f * dtRm);
                        rootWorldPos_.x += (dx / remD) * moveStep;
                        rootWorldPos_.z += (dz / remD) * moveStep;
                    }
                    const float yawErr = wrapDeg180Local(targetPed.standYawDeg - rootWorldYawDeg_);
                    rootWorldYawDeg_ = wrapDeg180Local(rootWorldYawDeg_ + std::clamp(yawErr, -145.0f * dtRm, 145.0f * dtRm));
                    smHeadingYawDeg_ = rootWorldYawDeg_;
                    return (remD < 0.015f && std::abs(yawErr) < 2.2f && propInteractPhaseTimeSec_ >= 0.16f);
                };

                float desiredSpineBendDeg = 0.0f;
                switch (propInteractPhase_) {
                case CharacterPropInteractPhase::Idle: {
                    propInteractLockStep = true;
                    if (smCurrent_.state != CharacterAnimStateId::Idle) {
                        (void)requestAnimState(CharacterAnimStateId::Idle, 0.28f, true);
                    }
                    if (controls_.propInteractMode == CharacterPropInteractMode::RoundTripPatrol &&
                        propInteractPhaseTimeSec_ >= 0.45f) {
                        propSourcePedestal_ = propRestingPedestal_;
                        propDestPedestal_ = (propSourcePedestal_ + 1) % static_cast<int32_t>(propPedestals_.size());
                        controls_.propInteractSourcePedestal = static_cast<uint8_t>(propSourcePedestal_);
                        controls_.propInteractDestPedestal = static_cast<uint8_t>(propDestPedestal_);
                        propInteractPhase_ = CharacterPropInteractPhase::ApproachSource;
                        propInteractPhaseTimeSec_ = 0.0f;
                    }
                    break;
                }
                case CharacterPropInteractPhase::ApproachSource: {
                    if (steerToStandMark(srcPed)) {
                        propInteractPhase_ = CharacterPropInteractPhase::AlignToSource;
                        propInteractPhaseTimeSec_ = 0.0f;
                    }
                    if (std::hypot(srcPed.basePos.x - rootWorldPos_.x, srcPed.basePos.z - rootWorldPos_.z) < 1.15f) {
                        propInteractGazeActive_ = true;
                        propInteractGazeTargetW_ = srcGripW;
                    }
                    break;
                }
                case CharacterPropInteractPhase::AlignToSource: {
                    propInteractGazeActive_ = true;
                    propInteractGazeTargetW_ = srcGripW;
                    if (alignAtStandMark(srcPed)) {
                        propInteractPhase_ = CharacterPropInteractPhase::ReachToSource;
                        propInteractPhaseTimeSec_ = 0.0f;
                        propCarrySide_ = controls_.propInteractPreferredHandRight ? 1 : 0;
                    }
                    break;
                }
                case CharacterPropInteractPhase::ReachToSource: {
                    propInteractLockStep = true;
                    propInteractGazeActive_ = true;
                    propInteractGazeTargetW_ = srcGripW;
                    const float u = std::clamp(propInteractPhaseTimeSec_ / 0.52f, 0.0f, 1.0f);
                    desiredSpineBendDeg = controls_.propInteractSpineBendDeg * animQuinticSmoothstep(u);
                    if (propInteractPhaseTimeSec_ >= 0.52f) {
                        propInteractPhase_ = CharacterPropInteractPhase::GraspClose;
                        propInteractPhaseTimeSec_ = 0.0f;
                    }
                    break;
                }
                case CharacterPropInteractPhase::GraspClose: {
                    propInteractLockStep = true;
                    propInteractGazeActive_ = true;
                    propInteractGazeTargetW_ = srcGripW;
                    desiredSpineBendDeg = controls_.propInteractSpineBendDeg;
                    if (propInteractPhaseTimeSec_ >= 0.22f) {
                        // ZERO-SNAP HANDOFF: World Pedestal -> Active Hand!
                        propHandoffRefPos_ = propLastWorldPos_;
                        propHandoffCheckPending_ = true;
                        propRestingPedestal_ = -1;
                        propPendulumInitialized_ = false;
                        propInteractPhase_ = CharacterPropInteractPhase::LiftFromSource;
                        propInteractPhaseTimeSec_ = 0.0f;
                    }
                    break;
                }
                case CharacterPropInteractPhase::LiftFromSource: {
                    propInteractLockStep = true;
                    const float u = std::clamp(propInteractPhaseTimeSec_ / 0.46f, 0.0f, 1.0f);
                    desiredSpineBendDeg = controls_.propInteractSpineBendDeg * (1.0f - animQuinticSmoothstep(u));
                    if (u < 0.55f) {
                        propInteractGazeActive_ = true;
                        propInteractGazeTargetW_ = propLastWorldPos_;
                    }
                    if (propInteractPhaseTimeSec_ >= 0.46f) {
                        propInteractPhase_ = CharacterPropInteractPhase::CarryTransport;
                        propInteractPhaseTimeSec_ = 0.0f;
                    }
                    break;
                }
                case CharacterPropInteractPhase::CarryTransport: {
                    if (controls_.propInteractMode == CharacterPropInteractMode::TransferDemo) {
                        propInteractLockStep = true;
                        if (smCurrent_.state != CharacterAnimStateId::Idle) {
                            (void)requestAnimState(CharacterAnimStateId::Idle, 0.25f, true);
                        }
                        if (propInteractPhaseTimeSec_ >= 0.48f || propTransferPending_) {
                            propTransferPending_ = false;
                            propTransferFromSide_ = (propCarrySide_ == 0) ? 0 : 1;
                            propTransferToSide_ = 1 - propTransferFromSide_;
                            propTransferSwitched_ = false;
                            propInteractPhase_ = CharacterPropInteractPhase::HandTransfer;
                            propInteractPhaseTimeSec_ = 0.0f;
                        }
                    } else if (controls_.propInteractMode == CharacterPropInteractMode::PickupAndCarry) {
                        propInteractLockStep = true;
                        if (smCurrent_.state != CharacterAnimStateId::Idle) {
                            (void)requestAnimState(CharacterAnimStateId::Idle, 0.28f, true);
                        }
                        if (propTransferPending_) {
                            propTransferPending_ = false;
                            propTransferFromSide_ = (propCarrySide_ == 0) ? 0 : 1;
                            propTransferToSide_ = 1 - propTransferFromSide_;
                            propTransferSwitched_ = false;
                            propInteractPhase_ = CharacterPropInteractPhase::HandTransfer;
                            propInteractPhaseTimeSec_ = 0.0f;
                        }
                    } else {
                        // Autonomous delivery across ramp / stairs toward Destination Pedestal!
                        // Handrail-aware Auto Hand-to-Hand Transfer: free the handrail-facing hand mid-stride!
                        bool wantAutoTransfer = propTransferPending_;
                        if (!wantAutoTransfer && controls_.propInteractAutoHandTransfer &&
                            controls_.handrailContactEnabled && hasSceneHandrail_ &&
                            propCarrySide_ >= 0 && propInteractPhaseTimeSec_ >= 0.30f) {
                            const float dzRem = dstPed.standPos.z - rootWorldPos_.z;
                            const bool walkingNorthRamp = (dzRem > 0.55f && std::abs(wrapDeg180Local(rootWorldYawDeg_)) < 60.0f);
                            const bool walkingSouthStairs = (dzRem < -0.55f && std::abs(wrapDeg180Local(rootWorldYawDeg_ - 180.0f)) < 60.0f);
                            // Brass handrail is at X=-0.42: on RIGHT (1) when walking +Z, on LEFT (0) when walking -Z!
                            if (walkingNorthRamp && propCarrySide_ == 1) {
                                wantAutoTransfer = true;
                            } else if (walkingSouthStairs && propCarrySide_ == 0) {
                                wantAutoTransfer = true;
                            }
                        }
                        if (wantAutoTransfer) {
                            propTransferPending_ = false;
                            propTransferFromSide_ = (propCarrySide_ == 0) ? 0 : 1;
                            propTransferToSide_ = 1 - propTransferFromSide_;
                            propTransferSwitched_ = false;
                            propInteractPhase_ = CharacterPropInteractPhase::HandTransfer;
                            propInteractPhaseTimeSec_ = 0.0f;
                        }
                        if (steerToStandMark(dstPed)) {
                            propInteractPhase_ = CharacterPropInteractPhase::AlignToDest;
                            propInteractPhaseTimeSec_ = 0.0f;
                        }
                    }
                    break;
                }
                case CharacterPropInteractPhase::HandTransfer: {
                    const float durXfer = 0.86f;
                    const float u = std::clamp(propInteractPhaseTimeSec_ / durXfer, 0.0f, 1.0f);
                    propInteractGazeActive_ = true;
                    propInteractGazeTargetW_ = propLastWorldPos_;
                    if (controls_.propInteractMode == CharacterPropInteractMode::TransferDemo ||
                        controls_.propInteractMode == CharacterPropInteractMode::PickupAndCarry) {
                        propInteractLockStep = true;
                    } else {
                        // Keep smoothly walking along corridor while passing lantern across chest!
                        (void)steerToStandMark(dstPed);
                    }
                    if (!propTransferSwitched_ && u >= 0.50f) {
                        // ZERO-SNAP HAND-TO-HAND HANDOFF!
                        propHandoffRefPos_ = propLastWorldPos_;
                        propHandoffCheckPending_ = true;
                        propCarrySide_ = propTransferToSide_;
                        propTransferSwitched_ = true;
                        ++propInteractTransferCount_;
                    }
                    if (propInteractPhaseTimeSec_ >= durXfer) {
                        propInteractPhase_ = CharacterPropInteractPhase::CarryTransport;
                        propInteractPhaseTimeSec_ = 0.0f;
                    }
                    break;
                }
                case CharacterPropInteractPhase::ApproachDest: {
                    if (steerToStandMark(dstPed)) {
                        propInteractPhase_ = CharacterPropInteractPhase::AlignToDest;
                        propInteractPhaseTimeSec_ = 0.0f;
                    }
                    break;
                }
                case CharacterPropInteractPhase::AlignToDest: {
                    propInteractGazeActive_ = true;
                    propInteractGazeTargetW_ = dstGripW;
                    if (alignAtStandMark(dstPed)) {
                        propInteractPhase_ = CharacterPropInteractPhase::ReachToDest;
                        propInteractPhaseTimeSec_ = 0.0f;
                    }
                    break;
                }
                case CharacterPropInteractPhase::ReachToDest: {
                    propInteractLockStep = true;
                    propInteractGazeActive_ = true;
                    propInteractGazeTargetW_ = dstGripW;
                    const float u = std::clamp(propInteractPhaseTimeSec_ / 0.58f, 0.0f, 1.0f);
                    desiredSpineBendDeg = controls_.propInteractSpineBendDeg * animQuinticSmoothstep(u);
                    if (propInteractPhaseTimeSec_ >= 0.58f) {
                        // ZERO-SNAP HANDOFF: Active Hand -> Destination Pedestal World Rest!
                        propHandoffRefPos_ = propLastWorldPos_;
                        propHandoffCheckPending_ = true;
                        propRestingPedestal_ = propDestPedestal_;
                        propInteractPhase_ = CharacterPropInteractPhase::ReleaseAtDest;
                        propInteractPhaseTimeSec_ = 0.0f;
                    }
                    break;
                }
                case CharacterPropInteractPhase::ReleaseAtDest: {
                    propInteractLockStep = true;
                    propInteractGazeActive_ = true;
                    propInteractGazeTargetW_ = dstGripW;
                    desiredSpineBendDeg = controls_.propInteractSpineBendDeg;
                    if (propInteractPhaseTimeSec_ >= 0.26f) {
                        propInteractPhase_ = CharacterPropInteractPhase::RetractComplete;
                        propInteractPhaseTimeSec_ = 0.0f;
                    }
                    break;
                }
                case CharacterPropInteractPhase::RetractComplete: {
                    propInteractLockStep = true;
                    const float u = std::clamp(propInteractPhaseTimeSec_ / 0.44f, 0.0f, 1.0f);
                    desiredSpineBendDeg = controls_.propInteractSpineBendDeg * (1.0f - animQuinticSmoothstep(u));
                    if (propInteractPhaseTimeSec_ >= 0.44f) {
                        propCarrySide_ = -1;
                        ++propInteractDeliveryCount_;
                        propInteractPhase_ = CharacterPropInteractPhase::Idle;
                        propInteractPhaseTimeSec_ = 0.0f;
                    }
                    break;
                }
                }

                const float bendAlpha = 1.0f - std::exp(-dtRm / 0.12f);
                const float targetBendRad = std::clamp(desiredSpineBendDeg, 0.0f, 20.0f) * kDegToRad;
                propInteractSpineBendRad_ += (targetBendRad - propInteractSpineBendRad_) * bendAlpha;
            } else if (controls_.rootMotionMode == CharacterRootMotionMode::RunwayCatwalk && stateMachineActive) {
                const float halfLen = 0.5f * std::clamp(controls_.rootMotionRunwayLengthM, 1.5f, 8.0f);
                const float holdSec = std::clamp(controls_.rootMotionTurnHoldSec, 0.5f, 5.0f);
                runwayPhaseElapsedSec_ += dtRm;

                switch (runwayPhase_) {
                case RunwayPathPhase::OutboundWalk: {
                    rootPathPhaseLabel_ = "Runway Outbound (+Z)";
                    if (smCurrent_.state != CharacterAnimStateId::Walk &&
                        smCurrent_.state != CharacterAnimStateId::Run) {
                        (void)requestAnimState(CharacterAnimStateId::Walk, 0.28f, true);
                    }
                    const float targetYaw = std::clamp(-rootWorldPos_.x * 16.0f, -12.0f, 12.0f);
                    const float err = wrapDeg180Local(targetYaw - rootWorldYawDeg_);
                    rootWorldYawDeg_ = wrapDeg180Local(rootWorldYawDeg_ + std::clamp(err, -60.0f * dtRm, 60.0f * dtRm));
                    smHeadingYawDeg_ = rootWorldYawDeg_;
                    if (rootWorldPos_.z >= halfLen) {
                        runwayPhase_ = RunwayPathPhase::FrontHoldPose;
                        runwayPhaseElapsedSec_ = 0.0f;
                        const CharacterAnimStateId endPose = ((runwayLapCount_ & 1u) != 0u)
                            ? CharacterAnimStateId::Wave
                            : CharacterAnimStateId::Pose;
                        (void)requestAnimState(endPose, 0.36f, true);
                        smReturnState_ = CharacterAnimStateId::Pose;
                        if (controls_.animTimelineSyncExpressions && !perfSample.active) {
                            applyFacialExpressionPreset(CharacterFacialExpressionPreset::WarmSmile);
                        }
                    }
                    break;
                }
                case RunwayPathPhase::FrontHoldPose: {
                    rootPathPhaseLabel_ = "Front Mark Editorial Pose";
                    smHeadingYawDeg_ = rootWorldYawDeg_;
                    if (runwayPhaseElapsedSec_ >= holdSec) {
                        runwayPhase_ = RunwayPathPhase::FrontTurn180;
                        runwayPhaseElapsedSec_ = 0.0f;
                        smHeadingYawDeg_ = rootWorldYawDeg_;
                        (void)requestAnimState(CharacterAnimStateId::Turn180, 0.28f, true);
                        smCurrent_.turnYawStartDeg = rootWorldYawDeg_;
                        smCurrent_.turnYawDeltaDeg = 180.0f;
                        smReturnState_ = CharacterAnimStateId::Walk;
                    }
                    break;
                }
                case RunwayPathPhase::FrontTurn180: {
                    rootPathPhaseLabel_ = "Front Pivot Turn 180 deg";
                    rootWorldYawDeg_ = wrapDeg180Local(smHeadingYawDeg_);
                    if (smCurrent_.state == CharacterAnimStateId::Walk || runwayPhaseElapsedSec_ >= 2.6f) {
                        runwayPhase_ = RunwayPathPhase::ReturnWalk;
                        runwayPhaseElapsedSec_ = 0.0f;
                        if (smCurrent_.state != CharacterAnimStateId::Walk) {
                            (void)requestAnimState(CharacterAnimStateId::Walk, 0.30f, true);
                        }
                        if (controls_.animTimelineSyncExpressions && !perfSample.active) {
                            applyFacialExpressionPreset(CharacterFacialExpressionPreset::SoftSmile);
                        }
                    }
                    break;
                }
                case RunwayPathPhase::ReturnWalk: {
                    rootPathPhaseLabel_ = "Runway Return (-Z)";
                    if (smCurrent_.state != CharacterAnimStateId::Walk &&
                        smCurrent_.state != CharacterAnimStateId::Run) {
                        (void)requestAnimState(CharacterAnimStateId::Walk, 0.28f, true);
                    }
                    const float targetYaw = wrapDeg180Local(180.0f + std::clamp(rootWorldPos_.x * 16.0f, -12.0f, 12.0f));
                    const float err = wrapDeg180Local(targetYaw - rootWorldYawDeg_);
                    rootWorldYawDeg_ = wrapDeg180Local(rootWorldYawDeg_ + std::clamp(err, -60.0f * dtRm, 60.0f * dtRm));
                    smHeadingYawDeg_ = rootWorldYawDeg_;
                    if (rootWorldPos_.z <= -halfLen) {
                        runwayPhase_ = RunwayPathPhase::BackTurn180;
                        runwayPhaseElapsedSec_ = 0.0f;
                        smHeadingYawDeg_ = rootWorldYawDeg_;
                        (void)requestAnimState(CharacterAnimStateId::Turn180, 0.28f, true);
                        smCurrent_.turnYawStartDeg = rootWorldYawDeg_;
                        smCurrent_.turnYawDeltaDeg = 180.0f;
                        smReturnState_ = CharacterAnimStateId::Idle;
                    }
                    break;
                }
                case RunwayPathPhase::BackTurn180: {
                    rootPathPhaseLabel_ = "Back Pivot Turn 180 deg";
                    rootWorldYawDeg_ = wrapDeg180Local(smHeadingYawDeg_);
                    if (smCurrent_.state != CharacterAnimStateId::Turn180 || runwayPhaseElapsedSec_ >= 2.6f) {
                        runwayPhase_ = RunwayPathPhase::BackHoldPose;
                        runwayPhaseElapsedSec_ = 0.0f;
                        if (smCurrent_.state != CharacterAnimStateId::Idle) {
                            (void)requestAnimState(CharacterAnimStateId::Idle, 0.32f, true);
                        }
                    }
                    break;
                }
                case RunwayPathPhase::BackHoldPose: {
                    rootPathPhaseLabel_ = "Back Mark Poise";
                    smHeadingYawDeg_ = rootWorldYawDeg_;
                    if (runwayPhaseElapsedSec_ >= std::min(holdSec * 0.45f, 0.90f)) {
                        ++runwayLapCount_;
                        runwayPhase_ = RunwayPathPhase::OutboundWalk;
                        runwayPhaseElapsedSec_ = 0.0f;
                        (void)requestAnimState(CharacterAnimStateId::Walk, 0.34f, true);
                    }
                    break;
                }
                }
            } else if (controls_.rootMotionMode == CharacterRootMotionMode::CircularShowcase) {
                const float R = std::clamp(controls_.rootMotionCircleRadiusM, 0.75f, 3.5f);
                const float dirSign = controls_.rootMotionCircleClockwise ? -1.0f : 1.0f;
                const bool isRunning = (stateMachineActive && smCurrent_.state == CharacterAnimStateId::Run);
                char phaseBuf[64];
                std::snprintf(phaseBuf, sizeof(phaseBuf), "Circle %s (R=%.2fm %s)",
                    isRunning ? "Run" : "Patrol", R, controls_.rootMotionCircleClockwise ? "CW" : "CCW");
                rootPathPhaseLabel_ = phaseBuf;

                if (stateMachineActive &&
                    smCurrent_.state != CharacterAnimStateId::Walk &&
                    smCurrent_.state != CharacterAnimStateId::Run) {
                    (void)requestAnimState(CharacterAnimStateId::Walk, 0.28f, true);
                }

                const float r = std::hypot(rootWorldPos_.x, rootWorldPos_.z);
                if (r > 0.08f && linearSpeed > 0.05f) {
                    const float invR = 1.0f / r;
                    const float radX = rootWorldPos_.x * invR;
                    const float radZ = rootWorldPos_.z * invR;
                    const float tanX = -radZ * dirSign;
                    const float tanZ =  radX * dirSign;
                    const float radialPull = std::clamp((R - r) * 1.35f, -0.85f, 0.85f);
                    float steerX = tanX + radX * radialPull;
                    float steerZ = tanZ + radZ * radialPull;
                    const float sLen = std::hypot(steerX, steerZ);
                    if (sLen > 1e-5f) {
                        steerX /= sLen;
                        steerZ /= sLen;
                        const float desiredYawDeg = std::atan2(steerX, steerZ) * kRadToDeg;
                        const float maxTurnRate = std::max(35.0f, (linearSpeed / std::max(R, 0.5f)) * kRadToDeg * 2.6f);
                        const float errDeg = wrapDeg180Local(desiredYawDeg - rootWorldYawDeg_);
                        const float stepDeg = std::clamp(errDeg, -maxTurnRate * dtRm, maxTurnRate * dtRm);
                        rootWorldYawDeg_ = wrapDeg180Local(rootWorldYawDeg_ + stepDeg);
                        smHeadingYawDeg_ = rootWorldYawDeg_;
                    }
                }
            } else {
                rootPathPhaseLabel_ = (linearSpeed > 0.05f) ? "Free World Locomotion" : "Free World Stance";
            }

            const float postYawRad = rootWorldYawDeg_ * kDegToRad;
            const float3 postHeadingFwd(std::sin(postYawRad), 0.0f, std::cos(postYawRad));
            const float3 prevRootPos = rootWorldPos_;
            // On sloped surfaces, project 3D stride speed onto horizontal XZ by cos(slope) = normal.y
            // so 3D travel along the slope matches exact foot stride speed with zero leg stretch/slip!
            float slopeHorizCos = 1.0f;
            if (terrainActive) {
                const TerrainGroundSample curSurf = sampleTerrainSurface(rootWorldPos_.x, rootWorldPos_.z, rootWorldPos_.y);
                if (curSurf.hit) {
                    slopeHorizCos = std::clamp(curSurf.normal.y, 0.72f, 1.0f);
                }
            }
            float stepDist = propInteractLockStep ? 0.0f : (linearSpeed * dtRm);
            if (motionControlActive) {
                rootWorldYawDeg_ = wrapDeg180Local(simBone_.worldYawRad * kRadToDeg);
                smHeadingYawDeg_ = rootWorldYawDeg_;
                // Animation-coupled root displacement: never hover-slide a stationary Idle/Turn pose!
                const bool clipIsStepping = (smCurrent_.state == CharacterAnimStateId::Walk ||
                                             smCurrent_.state == CharacterAnimStateId::Run);
                const float targetAuth = clipIsStepping ? 1.0f : 0.0f;
                const float authTau = clipIsStepping ? 0.032f : 0.038f;
                const float authAlpha = doRmReset ? 1.0f : (1.0f - std::exp(-dtRm / authTau));
                motionRootMoveAuth_ += (targetAuth - motionRootMoveAuth_) * authAlpha;
                if (!clipIsStepping && motionRootMoveAuth_ < 0.02f) {
                    motionRootMoveAuth_ = 0.0f;
                }

                // When settled in Idle with no active movement command, damp leftover spring velocity
                // and smoothly re-center simBone_ onto rootWorldPos_ (Lag -> 0mm, zero idle gliding!).
                const float desiredHorizSpd = std::hypot(simBone_.desiredVelWorld.x, simBone_.desiredVelWorld.z);
                if (!clipIsStepping && desiredHorizSpd < 0.12f) {
                    const float stopAlpha = 1.0f - std::exp(-dtRm / 0.045f);
                    simBone_.worldVel = simBone_.worldVel * (1.0f - stopAlpha);
                    simBone_.worldAccel = simBone_.worldAccel * (1.0f - stopAlpha);
                    if (std::hypot(simBone_.worldVel.x, simBone_.worldVel.z) < 0.015f) {
                        simBone_.worldVel = float3(0.0f, 0.0f, 0.0f);
                        simBone_.worldAccel = float3(0.0f, 0.0f, 0.0f);
                    }
                    const float recenterAlpha = 1.0f - std::exp(-dtRm / 0.075f);
                    simBone_.worldPos.x += (rootWorldPos_.x - simBone_.worldPos.x) * recenterAlpha;
                    simBone_.worldPos.z += (rootWorldPos_.z - simBone_.worldPos.z) * recenterAlpha;
                }

                const float simDx = simBone_.worldVel.x * dtRm * slopeHorizCos * motionRootMoveAuth_;
                const float simDz = simBone_.worldVel.z * dtRm * slopeHorizCos * motionRootMoveAuth_;
                rootWorldPos_.x += simDx;
                rootWorldPos_.z += simDz;
                if (clipIsStepping) {
                    motionLastSimRootLagMm_ = simBone_.clampRootPosXZ(rootWorldPos_, controls_.motionControlRootClampM) * 1000.0f;
                } else {
                    motionLastSimRootLagMm_ = std::hypot(
                        simBone_.worldPos.x - rootWorldPos_.x,
                        simBone_.worldPos.z - rootWorldPos_.z) * 1000.0f;
                }
                stepDist = std::hypot(simDx, simDz);
                char ctrlBuf[64];
                std::snprintf(ctrlBuf, sizeof(ctrlBuf), "%s: %s (%.2fm/s)",
                    controls_.motionControlMode == CharacterMotionControlMode::StrafeLockOn ? "Strafe"
                        : (controls_.motionControlMode == CharacterMotionControlMode::AutoTrajectoryDemo ? "Demo" : "Play"),
                    characterMotionGaitLabel(simBone_.activeGait),
                    std::hypot(simBone_.worldVel.x, simBone_.worldVel.z));
                rootPathPhaseLabel_ = ctrlBuf;
            } else {
                rootWorldPos_.x += postHeadingFwd.x * (stepDist * slopeHorizCos);
                rootWorldPos_.z += postHeadingFwd.z * (stepDist * slopeHorizCos);
            }

            // M5.4B / M6.2.5 Virtual-Slope Terrain Root Elevation:
            // Symmetric 5-point longitudinal footprint [-0.26, -0.13, 0, +0.13, +0.26]m along heading gives
            // exact 0mm bias on flat floors & continuous ramps while converting discrete 30cm stair treads into
            // a glassy-smooth virtual ramp (eliminating pelvis sawtooth & ankle clearance lock chatter!).
            if (terrainActive) {
                const TerrainGroundSample sC = sampleTerrainSurface(rootWorldPos_.x, rootWorldPos_.z, rootWorldPos_.y);
                terrainLastRootGroundY_ = sC.heightY;
                constexpr std::array<float, 5> kProbeOffs = {-0.26f, -0.13f, 0.0f, 0.13f, 0.26f};
                constexpr std::array<float, 5> kProbeWts  = {0.14f,  0.20f, 0.32f, 0.20f, 0.14f};
                float hSum = 0.0f;
                float wSum = 0.0f;
                bool anyStairStep = sC.isStairEdge;
                float minProbeH = sC.hit ? sC.heightY : 0.0f;
                float maxProbeH = sC.hit ? sC.heightY : 0.0f;
                for (size_t pi = 0u; pi < kProbeOffs.size(); ++pi) {
                    const float px = rootWorldPos_.x + postHeadingFwd.x * kProbeOffs[pi];
                    const float pz = rootWorldPos_.z + postHeadingFwd.z * kProbeOffs[pi];
                    const TerrainGroundSample sp = sampleTerrainSurface(px, pz, rootWorldPos_.y);
                    if (sp.hit) {
                        hSum += sp.heightY * kProbeWts[pi];
                        wSum += kProbeWts[pi];
                        if (sp.isStairEdge) { anyStairStep = true; }
                        minProbeH = std::min(minProbeH, sp.heightY);
                        maxProbeH = std::max(maxProbeH, sp.heightY);
                    }
                }
                const float virtualRampY = (wSum > 1e-4f) ? (hSum / wSum) : sC.heightY;
                // Detect discrete stairs (flat treads with multi-level height span) vs continuous ramps
                const bool onDiscreteStairs = anyStairStep ||
                    ((maxProbeH - minProbeH) > 0.035f && sC.hit && sC.normal.y > 0.96f);
                float targetY = virtualRampY;
                if (!onDiscreteStairs) {
                    const float dSteerRad = wrapDeg180Local(rootWorldYawDeg_ - preRootStageYawDeg) * kDegToRad;
                    const float cs = std::cos(dSteerRad);
                    const float sn = std::sin(dSteerRad);
                    const float fLx = rootWorldPos_.x + (rawFL.x * cs + rawFL.z * sn);
                    const float fLz = rootWorldPos_.z + (-rawFL.x * sn + rawFL.z * cs);
                    const float fRx = rootWorldPos_.x + (rawFR.x * cs + rawFR.z * sn);
                    const float fRz = rootWorldPos_.z + (-rawFR.x * sn + rawFR.z * cs);
                    const TerrainGroundSample sL = sampleTerrainSurface(fLx, fLz, rootWorldPos_.y);
                    const TerrainGroundSample sR = sampleTerrainSurface(fRx, fRz, rootWorldPos_.y);
                    const float hFeetMid = 0.5f * (sL.heightY + sR.heightY);
                    const float hFeetLow = std::min(sL.heightY, sR.heightY);
                    targetY = 0.50f * virtualRampY + 0.32f * hFeetMid + 0.18f * hFeetLow;
                }
                const float yTau = onDiscreteStairs ? 0.095f : (motionControlActive ? 0.055f : 0.065f);
                const float yAlpha = doRmReset ? 1.0f : (1.0f - std::exp(-dtRm / yTau));
                rootWorldPos_.y += (targetY - rootWorldPos_.y) * yAlpha;
            } else {
                const float yAlpha = doRmReset ? 1.0f : (1.0f - std::exp(-dtRm / 0.065f));
                rootWorldPos_.y += (0.0f - rootWorldPos_.y) * yAlpha;
                if (std::abs(rootWorldPos_.y) < 1e-4f) { rootWorldPos_.y = 0.0f; }
            }
            // Keep M6.1 Simulation Bone & future trajectory samples draped cleanly onto live terrain surface!
            if (motionControlActive) {
                simBone_.worldPos.y = rootWorldPos_.y;
                for (auto& fs : simBone_.futureSamples) {
                    fs.worldPos.y = terrainActive
                        ? sampleTerrainSurface(fs.worldPos.x, fs.worldPos.z, rootWorldPos_.y).heightY
                        : 0.0f;
                }
            }
            rootWorldVel_ = (rootWorldPos_ - prevRootPos) * (1.0f / dtRm);
            rootTotalDistanceMeters_ += stepDist;
        }

        // Static / paused frame terrain root Y snap/update so initial poses sit flush on stage/terrain
        if (!controls_.clipPlaying || dtRm <= 1e-5f) {
            if (terrainActive) {
                const TerrainGroundSample sC = sampleTerrainSurface(rootWorldPos_.x, rootWorldPos_.z, rootWorldPos_.y);
                const TerrainGroundSample sL = sampleTerrainSurface(rootWorldPos_.x + rawFL.x, rootWorldPos_.z + rawFL.z, rootWorldPos_.y);
                const TerrainGroundSample sR = sampleTerrainSurface(rootWorldPos_.x + rawFR.x, rootWorldPos_.z + rawFR.z, rootWorldPos_.y);
                terrainLastRootGroundY_ = sC.heightY;
                const float hFeetMid = 0.5f * (sL.heightY + sR.heightY);
                const float hFeetLow = std::min(sL.heightY, sR.heightY);
                rootWorldPos_.y = 0.45f * sC.heightY + 0.35f * hFeetMid + 0.20f * hFeetLow;
            } else {
                rootWorldPos_.y = 0.0f;
            }
        }

        // Apply incremental steering yaw delta (if path steering updated yaw) + 3D world root translation onto bRoot_
        const float deltaSteerYawDeg = wrapDeg180Local(rootWorldYawDeg_ - preRootStageYawDeg);
        bool rootMovedIn38 = false;
        if (std::abs(deltaSteerYawDeg) > 1e-4f) {
            applyBoneWorldDelta(bRoot_, float3(0.0f, 1.0f, 0.0f), deltaSteerYawDeg * kDegToRad);
            rootMovedIn38 = true;
        }
        if (std::abs(rootWorldPos_.x) > 1e-6f ||
            std::abs(rootWorldPos_.y) > 1e-6f ||
            std::abs(rootWorldPos_.z) > 1e-6f) {
            const int32_t rootParent = bones_[bRoot_].parent;
            const float4x4 rParentT = (rootParent >= 0 && static_cast<size_t>(rootParent) < currentWorldMats_.size())
                ? transpose3x3(orthonormalize3x3(currentWorldMats_[rootParent]))
                : float4x4::Identity();
            const float4 dLocal = rParentT * float4(rootWorldPos_.x, rootWorldPos_.y, rootWorldPos_.z, 0.0f);
            if (ozzPathUsed) {
                ozzRuntime_.addLocalTranslation(bRoot_, float3(dLocal.x, dLocal.y, dLocal.z));
            } else {
                localMats[bRoot_].AddTranslation(float3(dLocal.x, dLocal.y, dLocal.z));
            }
            rootMovedIn38 = true;
        }
        if (rootMovedIn38) {
            runFk();
        }
    } else if (terrainActive && bRoot_ >= 0 && bLFoot_ >= 0 && bRFoot_ >= 0) {
        // M5.4B In-Place mode on a non-flat terrain: still elevate root cleanly onto terrain surface
        const float3 rawFL = matrixTranslation(currentWorldMats_[bLFoot_]);
        const float3 rawFR = matrixTranslation(currentWorldMats_[bRFoot_]);
        const TerrainGroundSample sC = sampleTerrainSurface(rootWorldPos_.x, rootWorldPos_.z, rootWorldPos_.y);
        const TerrainGroundSample sL = sampleTerrainSurface(rootWorldPos_.x + rawFL.x, rootWorldPos_.z + rawFL.z, rootWorldPos_.y);
        const TerrainGroundSample sR = sampleTerrainSurface(rootWorldPos_.x + rawFR.x, rootWorldPos_.z + rawFR.z, rootWorldPos_.y);
        terrainLastRootGroundY_ = sC.heightY;
        const float hFeetMid = 0.5f * (sL.heightY + sR.heightY);
        const float hFeetLow = std::min(sL.heightY, sR.heightY);
        const float targetY = 0.45f * sC.heightY + 0.35f * hFeetMid + 0.20f * hFeetLow;
        const float dtLoc = (dtSeconds > 1e-5f) ? std::clamp(dtSeconds, 1.0f / 240.0f, 1.0f / 15.0f) : 0.0f;
        const float yAlpha = (resetHistoryNextFrame_ || dtLoc <= 1e-5f) ? 1.0f : (1.0f - std::exp(-dtLoc / 0.065f));
        rootWorldPos_.y += (targetY - rootWorldPos_.y) * yAlpha;
        if (std::abs(rootWorldPos_.y) > 1e-6f) {
            const int32_t rootParent = bones_[bRoot_].parent;
            const float4x4 rParentT = (rootParent >= 0 && static_cast<size_t>(rootParent) < currentWorldMats_.size())
                ? transpose3x3(orthonormalize3x3(currentWorldMats_[rootParent]))
                : float4x4::Identity();
            const float4 dLocal = rParentT * float4(0.0f, rootWorldPos_.y, 0.0f, 0.0f);
            if (ozzPathUsed) {
                ozzRuntime_.addLocalTranslation(bRoot_, float3(dLocal.x, dLocal.y, dLocal.z));
            } else {
                localMats[bRoot_].AddTranslation(float3(dLocal.x, dLocal.y, dLocal.z));
            }
            runFk();
        }
    }

    // ------------------------------------------------------------------------
    // Stage 3.85: M5.5A Full-Body Inertial COM Posture Feedback & Orientation Warping
    // Runs right after Stage 3.8 Root Motion / Terrain Y and right before Stage 4 Leg IK,
    // Stage 4.1 Gaze & Stage 4.15 Dual-Arm IK so feet stay locked, eyes stay level, and
    // hands stay glued to handrails/props while spine & COM respond physically to inertia!
    // ------------------------------------------------------------------------
    if (controls_.enabled && bPelvis_ >= 0 && bSpine_ >= 0 &&
        (controls_.inertialPostureEnabled || controls_.orientationWarpingEnabled || std::abs(propInteractSpineBendRad_) > 1e-4f)) {
        auto wrapDegInertial = [](float deg) -> float {
            float w = std::fmod(deg + 180.0f, 360.0f);
            if (w < 0.0f) { w += 360.0f; }
            return w - 180.0f;
        };
        const float activeYawDeg = rootMotionActive ? rootWorldYawDeg_ : smAppliedRootYawDeg;
        const float yawRad = activeYawDeg * kDegToRad;
        const float3 hFwd(std::sin(yawRad), 0.0f, std::cos(yawRad));
        const float3 hLeft(std::cos(yawRad), 0.0f, -std::sin(yawRad));
        const float dtI = (dtSeconds > 1e-5f) ? std::clamp(dtSeconds, 1.0f / 240.0f, 1.0f / 15.0f) : 0.0f;
        const bool doInertialReset = !inertialInitialized_ || resetHistoryNextFrame_ || rootMotionResetPending_;

        const bool freePlayInertial = motionControlActive &&
            controls_.motionControlMode != CharacterMotionControlMode::StrafeLockOn;
        const bool motionSettlingIdle = motionControlActive &&
            (smCurrent_.state == CharacterAnimStateId::Idle) &&
            (std::hypot(simBone_.desiredVelWorld.x, simBone_.desiredVelWorld.z) < 0.12f);
        if (doInertialReset) {
            inertialInitialized_ = true;
            inertialMacroVel_ = freePlayInertial ? simBone_.worldVel : rootWorldVel_;
            inertialPrevVel_ = freePlayInertial ? simBone_.worldVel : rootWorldVel_;
            inertialPrevYawDeg_ = activeYawDeg;
            inertialSmoothedAccelW_ = float3(0.0f, 0.0f, 0.0f);
            inertialSmoothedFwdAccel_ = 0.0f;
            inertialSmoothedYawRateRad_ = 0.0f;
            inertialPitchRad_ = 0.0f;
            inertialPitchVelRad_ = 0.0f;
            inertialBankRad_ = 0.0f;
            inertialBankVelRad_ = 0.0f;
            inertialOrientYawRad_ = 0.0f;
        } else if (dtI > 1e-5f) {
            // M6.2.5 Low-latency TDM-responsive filtering during interactive Motion Control (~110ms accel, ~65ms yaw-rate),
            // preserving smooth macro filtering (260ms/160ms) for scripted catwalk/prop choreography!
            const float3 liveVelRef = freePlayInertial ? simBone_.worldVel : rootWorldVel_;
            const float velTau = motionControlActive ? 0.085f : 0.26f;
            const float alphaVel = 1.0f - std::exp(-dtI / velTau);
            const float3 prevMacroVel = inertialMacroVel_;
            inertialMacroVel_ = inertialMacroVel_ + (liveVelRef - inertialMacroVel_) * alphaVel;
            float3 rawAccelW = (inertialMacroVel_ - prevMacroVel) * (1.0f / dtI);
            const float aLen = std::hypot(rawAccelW.x, rawAccelW.z);
            if (aLen > 5.5f) {
                const float s = 5.5f / aLen;
                rawAccelW.x *= s;
                rawAccelW.z *= s;
            }
            rawAccelW.y = std::clamp(rawAccelW.y, -5.5f, 5.5f);
            const float rawYawRateRad = motionControlActive
                ? std::clamp(simBone_.instantYawRateRad, -12.5f, 12.5f)
                : std::clamp(wrapDegInertial(activeYawDeg - inertialPrevYawDeg_) * kDegToRad / dtI, -5.5f, 5.5f);
            const float alphaA = 1.0f - std::exp(-dtI / (motionControlActive ? 0.065f : 0.16f));
            const float alphaW = 1.0f - std::exp(-dtI / (motionControlActive ? 0.065f : 0.095f));
            inertialSmoothedAccelW_ = inertialSmoothedAccelW_ + (rawAccelW - inertialSmoothedAccelW_) * alphaA;
            if (freePlayInertial) {
                // Exact scalar longitudinal acceleration d(|v|)/dt — zero world-frame yaw rotation contamination!
                // Never feed Stage 3.8's artificial Idle stop-damp (tau=45ms) as physical braking once settled in Idle!
                const float curSimSpd = std::hypot(simBone_.worldVel.x, simBone_.worldVel.z);
                const float prevSimSpd = std::hypot(inertialPrevVel_.x, inertialPrevVel_.z);
                const float rawScalarFwdA = motionSettlingIdle
                    ? 0.0f
                    : std::clamp((curSimSpd - prevSimSpd) / dtI, -4.5f, 4.5f);
                const float fwdTau = motionSettlingIdle ? 0.040f : 0.085f;
                const float alphaFwd = 1.0f - std::exp(-dtI / fwdTau);
                inertialSmoothedFwdAccel_ += (rawScalarFwdA - inertialSmoothedFwdAccel_) * alphaFwd;
            } else {
                inertialSmoothedFwdAccel_ = motionSettlingIdle ? 0.0f : dot(inertialSmoothedAccelW_, hFwd);
            }
            inertialSmoothedYawRateRad_ += (rawYawRateRad - inertialSmoothedYawRateRad_) * alphaW;
            inertialPrevVel_ = liveVelRef;
            inertialPrevYawDeg_ = activeYawDeg;
        }

        const float horizSpeed = std::hypot(rootWorldVel_.x, rootWorldVel_.z);
        const float accelFwd = freePlayInertial ? inertialSmoothedFwdAccel_ : (motionSettlingIdle ? 0.0f : dot(inertialSmoothedAccelW_, hFwd));
        const float centripetalLat = horizSpeed * inertialSmoothedYawRateRad_; // + = CCW left turn, - = CW right turn
        inertialLastAccelFwdMps2_ = accelFwd;
        inertialLastCentripetalLatMps2_ = centripetalLat;

        // 1. Compute physical target pitch & bank angles
        float targetPitchRad = 0.0f;
        float targetBankRad = 0.0f;
        if (controls_.inertialPostureEnabled && controls_.inertialPostureStrength > 1e-4f) {
            const float strength = std::clamp(controls_.inertialPostureStrength, 0.0f, 2.0f);
            const float maxPitchRad = std::clamp(controls_.inertialMaxPitchDeg, 4.0f, 24.0f) * kDegToRad;
            const float maxBankRad  = std::clamp(controls_.inertialMaxBankDeg, 4.0f, 28.0f) * kDegToRad;
            const float slopeGain   = std::clamp(controls_.inertialSlopeLeanGain, 0.0f, 1.0f);
            const float propGain    = std::clamp(controls_.inertialPropCounterGain, 0.0f, 2.0f);

            // (a) Longitudinal accel forward pitch / braking backward brace + subtle athletic run carry
            float accelPitchRad = std::atan2(accelFwd * 0.95f, 9.81f) +
                (0.042f * smoothstep01(0.85f, 2.40f, horizSpeed));
            if (motionControlActive) {
                // Biomechanically calibrated interactive acceleration/braking pitch:
                // - Casual Walk stop (<= 1.25 m/s): upright graceful halt (<= 1.4 deg while moving, 0 deg in Idle)
                // - Run/Sprint braking: athletic backward brace ONLY while decelerating at speed (fades to 0 by 0.35 m/s
                //   so character never leans backward AFTER coming to a stop!)
                const float refSpd = std::max(horizSpeed, std::hypot(simBone_.worldVel.x, simBone_.worldVel.z));
                const float runFrac = smoothstep01(1.30f, 2.55f, refSpd);
                const float sprintFrac = smoothstep01(2.85f, 3.80f, refSpd);
                const float maxFwdAccelRad = std::min(maxPitchRad, (3.2f + 4.3f * runFrac + 3.5f * sprintFrac) * kDegToRad);
                const float maxBrakeRad    = std::min(maxPitchRad, (1.4f + 3.4f * runFrac + 2.7f * sprintFrac) * kDegToRad);
                const float brakeGate = motionSettlingIdle ? 0.0f : smoothstep01(0.35f, 1.35f, refSpd);
                const float rawPitch = (accelFwd >= 0.0f)
                    ? std::min(std::atan2(accelFwd * 0.55f, 9.81f), maxFwdAccelRad)
                    : std::max(std::atan2(accelFwd * 0.45f, 9.81f) * brakeGate, -maxBrakeRad * brakeGate);
                accelPitchRad = rawPitch + (0.042f * smoothstep01(1.15f, 2.55f, refSpd));
            }

            // (b) Exact centripetal curve banking: tan(phi) = v*omega / g
            // +bank around +hFwd leans Right (-X); -bank leans Left (+X) -> CCW turn (centripetalLat > 0) banks LEFT (-)
            // M6.2.5 Free Play TDM-calibrated leaning: graceful <= 4.5 deg on Walk, athletic <= 11.5 deg on Run, <= 14 deg Sprint!
            float bankTurnRad = -std::atan2(centripetalLat, 9.81f);
            if (motionControlActive && controls_.motionControlMode != CharacterMotionControlMode::StrafeLockOn) {
                const float moveGate = smoothstep01(0.10f, 0.45f, horizSpeed);
                const float runFrac = smoothstep01(1.15f, 2.55f, horizSpeed);
                const float sprintFrac = smoothstep01(2.85f, 3.80f, horizSpeed);
                const float gaitBankCapRad = std::min(
                    maxBankRad,
                    (4.5f + 7.0f * runFrac + 2.5f * sprintFrac) * kDegToRad);
                const float tdmLat = (horizSpeed + 0.35f * runFrac) * inertialSmoothedYawRateRad_ *
                    (0.55f + 0.55f * runFrac);
                bankTurnRad = std::clamp(-std::atan2(tdmLat, 9.81f) * 1.15f * moveGate, -gaitBankCapRad, gaitBankCapRad);
            }

            // (c) Terrain slope uphill forward lean / downhill backward braking brace + cross-slope counter-bank
            float slopePitchRad = 0.0f;
            float slopeRollRad = 0.0f;
            if (terrainActive && slopeGain > 1e-4f) {
                const TerrainGroundSample gS = sampleTerrainSurface(rootWorldPos_.x, rootWorldPos_.z, rootWorldPos_.y);
                if (gS.hit) {
                    const float ny = std::max(gS.normal.y, 0.35f);
                    const float rawSlopePitch = std::atan2(-dot(hFwd, gS.normal), ny); // + uphill, - downhill
                    const float rawSlopeRoll  = std::atan2(dot(hLeft, gS.normal), ny);
                    inertialLastSlopePitchDeg_ = rawSlopePitch * kRadToDeg;
                    const float slopeScale = (rawSlopePitch >= 0.0f) ? slopeGain : (slopeGain * 1.12f);
                    slopePitchRad = rawSlopePitch * slopeScale;
                    slopeRollRad  = rawSlopeRoll * (slopeGain * 0.30f);
                }
            }

            // (d) Weighted handheld prop spine counter-balance (supports both M5.4C static & M5.5B live carried prop!)
            float propPitchRad = 0.0f;
            float propBankRad = 0.0f;
            if (controls_.handIkEnabled && propGain > 1e-4f) {
                CharacterHandheldPropPreset effProp = controls_.handheldPropPreset;
                if (propInteractRequested) {
                    if (propRestingPedestal_ < 0 && propCarrySide_ == 0) {
                        effProp = CharacterHandheldPropPreset::BrassLanternLeft;
                    } else if (propRestingPedestal_ < 0 && propCarrySide_ == 1) {
                        effProp = CharacterHandheldPropPreset::BrassLanternRight;
                    } else {
                        effProp = CharacterHandheldPropPreset::None;
                    }
                }
                switch (effProp) {
                case CharacterHandheldPropPreset::BrassLanternRight:
                    propPitchRad = -1.6f * kDegToRad * propGain;
                    propBankRad  = -2.8f * kDegToRad * propGain; // counter-lean slightly Left away from Right lantern
                    break;
                case CharacterHandheldPropPreset::BrassLanternLeft:
                    propPitchRad = -1.6f * kDegToRad * propGain;
                    propBankRad  = +2.8f * kDegToRad * propGain; // counter-lean slightly Right away from Left lantern
                    break;
                case CharacterHandheldPropPreset::CeremonialStaffRight:
                    propPitchRad = -2.0f * kDegToRad * propGain;
                    propBankRad  = -2.2f * kDegToRad * propGain;
                    break;
                case CharacterHandheldPropPreset::CeremonialStaffTwoHand:
                    propPitchRad = -2.6f * kDegToRad * propGain; // subtle lumbar brace for front-held staff
                    break;
                case CharacterHandheldPropPreset::None:
                default:
                    break;
                }
            }

            targetPitchRad = std::clamp((accelPitchRad + slopePitchRad + propPitchRad) * strength + propInteractSpineBendRad_, -maxPitchRad, maxPitchRad);
            targetBankRad  = std::clamp((bankTurnRad + slopeRollRad + propBankRad) * strength, -maxBankRad, maxBankRad);
            inertialLastActive_ = true;
        } else if (std::abs(propInteractSpineBendRad_) > 1e-4f) {
            targetPitchRad = propInteractSpineBendRad_;
        }

        // 2. Integrate critically-damped 2nd-order spine spring (omega_n = 11.5 rad/s, zeta = 0.98 — zero rebound!)
        if (doInertialReset || dtI <= 1e-5f) {
            inertialPitchRad_ = targetPitchRad;
            inertialPitchVelRad_ = 0.0f;
            inertialBankRad_ = targetBankRad;
            inertialBankVelRad_ = 0.0f;
        } else {
            const float kOmega = motionControlActive ? 15.5f : 11.5f;
            constexpr float kZeta  = 0.98f;
            const int subSteps = (dtI > 0.01f) ? 2 : 1;
            const float h = dtI / static_cast<float>(subSteps);
            for (int si = 0; si < subSteps; ++si) {
                const float ap = kOmega * kOmega * (targetPitchRad - inertialPitchRad_) - 2.0f * kZeta * kOmega * inertialPitchVelRad_;
                inertialPitchVelRad_ += ap * h;
                inertialPitchRad_    += inertialPitchVelRad_ * h;
                const float ab = kOmega * kOmega * (targetBankRad - inertialBankRad_) - 2.0f * kZeta * kOmega * inertialBankVelRad_;
                inertialBankVelRad_ += ab * h;
                inertialBankRad_    += inertialBankVelRad_ * h;
            }
        }

        // 3. Orientation Warping: monotonic zero-overshoot upper-torso turn-lead S-twist
        float targetOrientRad = 0.0f;
        const bool freePlayOrientMode = motionControlActive &&
            controls_.motionControlMode != CharacterMotionControlMode::StrafeLockOn;
        float freePlayRemTurnRad = 0.0f;
        if (controls_.orientationWarpingEnabled && controls_.orientationWarpMaxDeg > 0.1f && anyClipDrivenMode) {
            const float maxOrientRad = std::clamp(controls_.orientationWarpMaxDeg, 0.0f, 35.0f) * kDegToRad;
            const float moveMask = smoothstep01(0.15f, 0.75f, horizSpeed);
            if (freePlayOrientMode) {
                // Anticipate strictly a fraction of the remaining turn angle toward desiredYawRad (<= 12 deg)
                // matched to simBone_.worldYawVelRad's exact spin direction across +/-180 deg branch cuts
                // so root + spine NEVER twist past desiredYawRad or flicker on U-turns!
                freePlayRemTurnRad = motionWrapAngleRad(simBone_.desiredYawRad - activeYawDeg * kDegToRad);
                if (std::abs(freePlayRemTurnRad) > 165.0f * kDegToRad && std::abs(simBone_.worldYawVelRad) > 0.1f) {
                    freePlayRemTurnRad = ((simBone_.worldYawVelRad >= 0.0f) ? 1.0f : -1.0f) * std::abs(freePlayRemTurnRad);
                }
                const float leadCapRad = std::min(maxOrientRad, 12.0f * kDegToRad);
                targetOrientRad = std::clamp(freePlayRemTurnRad * 0.24f * moveMask, -leadCapRad, leadCapRad);
            } else {
                targetOrientRad = std::clamp(inertialSmoothedYawRateRad_ * 0.24f * moveMask, -maxOrientRad, maxOrientRad);
            }
            orientWarpLastActive_ = (std::abs(targetOrientRad) > 1e-3f || std::abs(inertialOrientYawRad_) > 1e-3f);
        }
        if (doInertialReset || dtI <= 1e-5f) {
            inertialOrientYawRad_ = targetOrientRad;
        } else {
            const float oTau = freePlayOrientMode ? 0.036f : 0.10f;
            const float oAlpha = 1.0f - std::exp(-dtI / oTau);
            inertialOrientYawRad_ += (targetOrientRad - inertialOrientYawRad_) * oAlpha;
            if (freePlayOrientMode) {
                // Monotonic clamp: torso lead never exceeds remaining turn error (0 deg overshoot guarantee!)
                const float remAbs = std::abs(freePlayRemTurnRad) * 0.50f;
                if (std::abs(inertialOrientYawRad_) > remAbs) {
                    const float clampAlpha = 1.0f - std::exp(-dtI / 0.018f);
                    const float bounded = std::clamp(inertialOrientYawRad_, -remAbs, remAbs);
                    inertialOrientYawRad_ += (bounded - inertialOrientYawRad_) * clampAlpha;
                }
            }
        }
        orientWarpLastYawDeg_ = inertialOrientYawRad_ * kRadToDeg;

        // 4. Apply exact world-frame chain deltas down Pelvis -> Spine -> Spine1 -> Spine2 -> Neck -> Head + COM shift
        const bool applyAnySpine = (std::abs(inertialPitchRad_) > 1e-5f ||
            std::abs(inertialBankRad_) > 1e-5f || std::abs(inertialOrientYawRad_) > 1e-5f);
        if (applyAnySpine) {
            float4x4 rAcc = float4x4::Identity();
            auto applyChainWorldRot = [&](int32_t boneIdx, float pitchFrac, float bankFrac, float yawFrac) {
                if (boneIdx < 0 || static_cast<size_t>(boneIdx) >= n) {
                    return;
                }
                const float pA = inertialPitchRad_ * pitchFrac;
                const float bA = inertialBankRad_ * bankFrac;
                const float yA = inertialOrientYawRad_ * yawFrac;
                if (std::abs(pA) < 1e-6f && std::abs(bA) < 1e-6f && std::abs(yA) < 1e-6f) {
                    return;
                }
                float4x4 rDelta = float4x4::Identity();
                if (std::abs(yA) >= 1e-6f) { rDelta = makeRotationAxisAngle(float3(0.0f, 1.0f, 0.0f), yA) * rDelta; }
                if (std::abs(bA) >= 1e-6f) { rDelta = makeRotationAxisAngle(hFwd, bA) * rDelta; }
                if (std::abs(pA) >= 1e-6f) { rDelta = makeRotationAxisAngle(hLeft, pA) * rDelta; }
                const float4x4 rCurrEff = rAcc * orthonormalize3x3(currentWorldMats_[boneIdx]);
                const float4x4 dLocal = transpose3x3(rCurrEff) * rDelta * rCurrEff;
                if (ozzPathUsed) {
                    ozzRuntime_.postMultiplyLocalRotMat3(boneIdx, dLocal);
                } else {
                    localMats[boneIdx] = localMats[boneIdx] * dLocal;
                }
                rAcc = rDelta * rAcc;
            };

            // Anatomical spine distribution (Pelvis+Spine+Spine1+Spine2 = 1.00 pitch/bank; S-twist net +1.00 yaw)
            applyChainWorldRot(bPelvis_,  0.18f,  0.22f, -0.22f);
            applyChainWorldRot(bSpine_,   0.28f,  0.28f, +0.32f);
            applyChainWorldRot(bSpine1_,  0.28f,  0.26f, +0.45f);
            applyChainWorldRot(bSpine2_,  0.26f,  0.24f, +0.45f);
            // Vestibulo-ocular horizon counter-stabilization on Neck & Head (~72% horizon level)
            applyChainWorldRot(bNeck_,   -0.34f, -0.36f,  0.00f);
            applyChainWorldRot(bHead_,   -0.38f, -0.36f,  0.00f);

            // Subtle world-space COM shift matching inertia & bank into turn
            if (bCom_ >= 0 && static_cast<size_t>(bCom_) < n) {
                const float shiftFwd =  0.045f * std::sin(inertialPitchRad_);
                const float shiftLeft = -0.055f * std::sin(inertialBankRad_);
                const float shiftDown = -0.014f * std::max(0.0f, 1.0f - std::cos(inertialPitchRad_) * std::cos(inertialBankRad_));
                const float3 comShiftW = hFwd * shiftFwd + hLeft * shiftLeft + float3(0.0f, shiftDown, 0.0f);
                inertialLastComShiftMm_ = std::hypot(shiftFwd, shiftLeft) * 1000.0f;
                if (length(comShiftW) > 1e-6f) {
                    const int32_t comP = bones_[bCom_].parent;
                    const float4x4 rComParentT = (comP >= 0 && static_cast<size_t>(comP) < currentWorldMats_.size())
                        ? transpose3x3(orthonormalize3x3(currentWorldMats_[comP]))
                        : float4x4::Identity();
                    const float4 dLocalCom = rComParentT * float4(comShiftW.x, comShiftW.y, comShiftW.z, 0.0f);
                    if (ozzPathUsed) {
                        ozzRuntime_.addLocalTranslation(bCom_, float3(dLocalCom.x, dLocalCom.y, dLocalCom.z));
                    } else {
                        localMats[bCom_].AddTranslation(float3(dLocalCom.x, dLocalCom.y, dLocalCom.z));
                    }
                }
            }
            runFk();
        }
    }

    // ------------------------------------------------------------------------
    // Stage 4: M5.2 Industrial ozz::IKTwoBoneJob (Soften Anti-Pop) / Analytical Leg IK + Foot Leveling
    // ------------------------------------------------------------------------
    bool ozzIkReady = ozzPathUsed;
    auto ensureOzzIkReady = [&]() -> bool {
        if (ozzIkReady) {
            return true;
        }
        if (!ozzWanted || !ozzRuntime_.isReady()) {
            return false;
        }
        ensureLocalMatsInitialized();
        ozzRuntime_.loadWorkingFromLocalMats(localMats);
        ozzRuntime_.runLocalToModel(currentWorldMats_);
        refreshCustomSuffixBones();
        ozzIkReady = true;
        return true;
    };
    auto computeLegPoleDir = [&](float lateralBias) -> float3 {
        float3 poleDir(lateralBias, 0.0f, 1.0f);
        if (bRoot_ >= 0 && static_cast<size_t>(bRoot_) < currentWorldMats_.size() &&
            static_cast<size_t>(bRoot_) < bones_.size()) {
            const float4x4 rRootDelta = orthonormalize3x3(currentWorldMats_[bRoot_]) *
                transpose3x3(orthonormalize3x3(bones_[bRoot_].restWorld));
            poleDir = transformVector3x3(rRootDelta, poleDir);
        }
        const float pLen = length(poleDir);
        return (pLen > 1e-5f) ? (poleDir * (1.0f / pLen)) : float3(0.0f, 0.0f, 1.0f);
    };

    if (anyClipDrivenMode) {
        // M5.3 Industrial Foot-Locking (Anti-Slide), Pelvis Drop Compensation, ozz::IKTwoBoneJob & Ankle Floor Alignment
        bool clipLegAdjusted = false;
        const bool legsReady = controls_.legIkEnabled && controls_.clipFloorContactIk &&
            bLThigh_ >= 0 && bLCalf_ >= 0 && bLFoot_ >= 0 &&
            bRThigh_ >= 0 && bRCalf_ >= 0 && bRFoot_ >= 0;
        const bool wantM53FootLock = legsReady && controls_.ozzTwoBoneIkEnabled &&
            (controls_.ozzFootLockEnabled || controls_.ozzFootAnkleAlignEnabled || terrainActive) && ensureOzzIkReady();

        if (wantM53FootLock) {
            const float dtEff = (dtSeconds > 1e-5f) ? std::clamp(dtSeconds, 1.0f / 240.0f, 1.0f / 20.0f) : (1.0f / 60.0f);
            const float engageH = std::clamp(controls_.ozzFootLockEngageHeightM, 0.005f, 0.08f);
            const float releaseH = std::max(engageH + 0.012f, std::clamp(controls_.ozzFootLockReleaseHeightM, 0.015f, 0.14f));
            const float engageSpeed = std::clamp(controls_.ozzFootLockEngageSpeedMps, 0.10f, 1.50f);
            const float lockMasterW = controls_.ozzFootLockEnabled ? std::clamp(controls_.ozzFootLockWeight, 0.0f, 1.0f) : 0.0f;
            const float alignMasterW = controls_.ozzFootAnkleAlignEnabled ? std::clamp(controls_.ozzFootAnkleAlignStrength, 0.0f, 1.0f) : 0.0f;
            const float terrainAlignW = terrainActive ? std::clamp(controls_.terrainNormalAlignStrength, 0.0f, 1.0f) : 0.0f;
            const float maxSlopeRad = std::clamp(controls_.terrainMaxSlopeDeg, 10.0f, 45.0f) * kDegToRad;
            const float maxPelvisDropFlat = std::clamp(controls_.ozzFootPelvisDropMaxM, 0.0f, 0.08f);
            const float maxPelvisDrop = terrainActive
                ? std::max(maxPelvisDropFlat, std::clamp(controls_.terrainMaxPelvisDropM, 0.03f, 0.24f))
                : maxPelvisDropFlat;

            const bool isSteadyTreadmillWalkOrRun = stateMachineActive && !smLastBlendActive_ &&
                (smCurrent_.state == CharacterAnimStateId::Walk || smCurrent_.state == CharacterAnimStateId::Run);
            const bool clipIsLocomotion = clipModeActive && activeClip_ &&
                (activeClip_->category == "Locomotion" ||
                 containsCaseInsensitive(activeClip_->name, "walk") ||
                 containsCaseInsensitive(activeClip_->name, "run"));
            // M5.4A: When World Root Motion is active, Walk/Run travel through true world space,
            // unlocking 100% world-space XZ Foot-Locking on EVERY grounded stance phase!
            const bool isSteadyTreadmill = !rootMotionActive &&
                (isSteadyTreadmillWalkOrRun || (clipIsLocomotion && !crossFadeActive_));
            const bool isRunningWorld = rootMotionActive &&
                ((stateMachineActive && smCurrent_.state == CharacterAnimStateId::Run) ||
                 (clipModeActive && activeClip_ && containsCaseInsensitive(activeClip_->name, "run")));
            const float effEngageSpeed = rootMotionActive
                ? std::max(engageSpeed, isRunningWorld ? 0.95f : 0.65f)
                : engageSpeed;
            const bool isTurnOrBlend = (stateMachineActive &&
                (smLastBlendActive_ ||
                 smCurrent_.state == CharacterAnimStateId::TurnLeft ||
                 smCurrent_.state == CharacterAnimStateId::TurnRight ||
                 smCurrent_.state == CharacterAnimStateId::Turn180)) || crossFadeActive_;

            // Live root heading basis on XZ plane
            float3 headingFwd = computeLegPoleDir(0.0f);
            headingFwd.y = 0.0f;
            const float hfLen = length(headingFwd);
            headingFwd = (hfLen > 1e-5f) ? (headingFwd * (1.0f / hfLen)) : float3(0.0f, 0.0f, 1.0f);
            const float3 headingRight(headingFwd.z, 0.0f, -headingFwd.x); // perpendicular on XZ

            auto clampNormalToMaxSlope = [maxSlopeRad](float3 nIn) -> float3 {
                const float nLen = length(nIn);
                float3 n = (nLen > 1e-5f) ? (nIn * (1.0f / nLen)) : float3(0.0f, 1.0f, 0.0f);
                if (n.y < 0.0f) { n = -n; }
                const float minCos = std::cos(maxSlopeRad);
                if (n.y < minCos) {
                    const float horizLen = std::hypot(n.x, n.z);
                    if (horizLen > 1e-5f) {
                        const float sinMax = std::sin(maxSlopeRad);
                        n = float3((n.x / horizLen) * sinMax, minCos, (n.z / horizLen) * sinMax);
                    } else {
                        n = float3(0.0f, 1.0f, 0.0f);
                    }
                }
                return normalize(n);
            };

            auto evaluateFootTerrain = [&](
                float ankleX, float ankleZ,
                float toeX, float toeZ,
                float refY,
                float& outHAnkle,
                float& outHToe,
                float3& outSurfNormal,
                bool& outIsStairEdge,
                float& outStairSwingBoost) {
                outHAnkle = 0.0f;
                outHToe = 0.0f;
                outSurfNormal = float3(0.0f, 1.0f, 0.0f);
                outIsStairEdge = false;
                outStairSwingBoost = 0.0f;
                if (!terrainActive) {
                    return;
                }
                const TerrainGroundSample gHeel = sampleTerrainSurface(ankleX, ankleZ, refY);
                const TerrainGroundSample gToe  = sampleTerrainSurface(toeX, toeZ, refY);
                if (!gHeel.hit && !gToe.hit) {
                    return;
                }
                const float hH = gHeel.hit ? gHeel.heightY : gToe.heightY;
                const float hT = gToe.hit  ? gToe.heightY  : gHeel.heightY;
                const float3 nH = gHeel.hit ? gHeel.normal : gToe.normal;
                const float3 nT = gToe.hit  ? gToe.normal  : gHeel.normal;

                // Discriminate continuous slope vs discrete stair riser between heel & toe
                const float dx = toeX - ankleX;
                const float dz = toeZ - ankleZ;
                const float hToePred = hH - (nH.x * dx + nH.z * dz) / std::max(nH.y, 0.35f);
                const bool flatTreads = (nH.y > 0.94f && nT.y > 0.94f);
                const bool stepDiscontinuity = flatTreads &&
                    (std::abs(hT - hH) >= 0.025f) &&
                    (std::abs(hT - hToePred) >= 0.025f);

                if (stepDiscontinuity) {
                    outIsStairEdge = true;
                    outSurfNormal = float3(0.0f, 1.0f, 0.0f);
                    if (hT > hH + 0.025f) {
                        // Climbing stairs: forefoot crossed onto upper tread — promote support cleanly so vamp/toe never clips riser
                        outHAnkle = hT;
                        outHToe = hT;
                        outStairSwingBoost = 0.028f * smoothstep01(0.015f, 0.075f, hT - hH);
                    } else {
                        // Descending stairs: heel still supported on upper tread — keep sole horizontal until heel clears nosing
                        outHAnkle = hH;
                        outHToe = hH;
                    }
                } else {
                    outHAnkle = hH;
                    outHToe = hT;
                    outSurfNormal = clampNormalToMaxSlope(nH + nT);
                }
            };

            const std::array<int32_t, 2> thighIds = {bLThigh_, bRThigh_};
            const std::array<int32_t, 2> calfIds  = {bLCalf_,  bRCalf_};
            const std::array<int32_t, 2> footIds  = {bLFoot_,  bRFoot_};
            const std::array<int32_t, 2> toeIds   = {bLToe_,   bRToe_};
            const std::array<float3, 2> midAxes   = {ozzLeftKneeMidAxisLocal_, ozzRightKneeMidAxisLocal_};
            const std::array<float, 2> poleBiases = {+0.10f, -0.10f};

            std::array<float3, 2> rawFootPos{};
            std::array<float3, 2> rawToePos{};
            std::array<float, 2> floorAnkleY{};
            std::array<float, 2> floorToeY{};
            std::array<float, 2> footGroundH{0.0f, 0.0f};
            std::array<float3, 2> footSurfNormal{{{0.0f, 1.0f, 0.0f}, {0.0f, 1.0f, 0.0f}}};
            std::array<bool, 2> footIsStairEdge{false, false};
            std::array<float, 2> soleClearY{};
            std::array<float3, 2> targetFootPos{};
            std::array<bool, 2> legNeedsIk = {false, false};
            std::array<float, 2> legIkWeight = {1.0f, 1.0f};

            // M5.5A Dynamic Stride Warping: scale fore-aft foot trajectory around live Pelvis
            // along headingFwd to match rootMotionSpeedScale BEFORE Terrain Sampling & Foot-Locking!
            const bool isLocoForStrideWarp = isSteadyTreadmillWalkOrRun || clipIsLocomotion ||
                (stateMachineActive && (smCurrent_.state == CharacterAnimStateId::Walk ||
                                        smCurrent_.state == CharacterAnimStateId::Run));
            const float strideWarpStr = controls_.strideWarpingEnabled
                ? std::clamp(controls_.strideWarpStrength, 0.0f, 1.0f)
                : 0.0f;
            float desiredStrideRatio = std::clamp(controls_.rootMotionSpeedScale, 0.45f, 1.55f);
            // M6.2.5 Turn-Slowdown Coupled Stride Scaling: shrink fore-aft stride smoothly into compact pivot
            // steps when InertiaSE sharp-turn slowdown or braking reduces live ground speed below clip nominal!
            const bool freePlayPivotContext = motionControlActive &&
                controls_.motionControlMode != CharacterMotionControlMode::StrafeLockOn;
            if (freePlayPivotContext && isLocoForStrideWarp) {
                const float nomGaitSpd = (smCurrent_.state == CharacterAnimStateId::Run)
                    ? std::max(controls_.motionControlRunSpeedMps, 1.80f)
                    : std::max(controls_.motionControlWalkSpeedMps, 0.90f);
                const float liveSpdNow = std::hypot(simBone_.worldVel.x, simBone_.worldVel.z);
                const float speedStrideRatio = std::clamp(liveSpdNow / nomGaitSpd, 0.42f, 1.18f);
                desiredStrideRatio = std::clamp(desiredStrideRatio * speedStrideRatio, 0.42f, 1.45f);
            }
            const float effStrideScale = (isLocoForStrideWarp && strideWarpStr > 1e-4f)
                ? (1.0f + (desiredStrideRatio - 1.0f) * strideWarpStr)
                : 1.0f;
            // M6.2.5 Pivot Foot-Lock Clean Release: during high-angular-velocity in-place/tight-arc pivots (>180 deg/s),
            // cleanly unlock stale pre-turn world-XZ anchors so the stance foot spins gracefully without wrenching
            // knees OR snapping back to a stale anchor when the spin finishes (vertical floor contact stays 100% enforced!).
            const float pivotYawRateDeg = freePlayPivotContext
                ? (std::abs(simBone_.instantYawRateRad) * kRadToDeg)
                : 0.0f;
            const float pivotSpinFrac = smoothstep01(140.0f, 340.0f, pivotYawRateDeg);
            const bool mmPivotSpinning = (pivotSpinFrac > 0.35f);
            const bool applyStrideWarp = isLocoForStrideWarp && std::abs(effStrideScale - 1.0f) > 1e-3f;
            strideWarpLastActive_ = isLocoForStrideWarp && strideWarpStr > 1e-4f;
            strideWarpLastScale_ = effStrideScale;
            const float3 stridePelvisPos = (bPelvis_ >= 0 && static_cast<size_t>(bPelvis_) < n)
                ? matrixTranslation(currentWorldMats_[bPelvis_])
                : float3(rootWorldPos_.x, rootWorldPos_.y + 0.96f, rootWorldPos_.z);

            // Pass 4A: Dual-point Terrain Sampling, Contact Detection & Hysteresis XZ Foot-Lock anchor update
            for (size_t s = 0u; s < 2u; ++s) {
                auto& fl = footLock_[s];
                const int32_t fIdx = footIds[s];
                const int32_t tIdx = toeIds[s];
                rawFootPos[s] = matrixTranslation(currentWorldMats_[fIdx]);
                const float restFY = matrixTranslation(bones_[fIdx].restWorld).y;
                const float restTY = (tIdx >= 0 && static_cast<size_t>(tIdx) < bones_.size())
                    ? matrixTranslation(bones_[tIdx].restWorld).y
                    : 0.005f;
                rawToePos[s] = (tIdx >= 0 && static_cast<size_t>(tIdx) < n)
                    ? matrixTranslation(currentWorldMats_[tIdx])
                    : (rawFootPos[s] + float3(0.0f, restTY - restFY, ozzFootRestLen_[s]));

                if (applyStrideWarp) {
                    const float3 relFoot = rawFootPos[s] - stridePelvisPos;
                    const float fwdProj = dot(relFoot, headingFwd);
                    float deltaFwd = fwdProj * (effStrideScale - 1.0f);
                    // Guard against hyperextending leg reach on extreme fast strides
                    const float3 hipP = matrixTranslation(currentWorldMats_[thighIds[s]]);
                    const float maxSafeReach = (ozzLegUpperLen_[s] + ozzLegLowerLen_[s]) * 0.985f + maxPelvisDrop;
                    float3 candFoot = rawFootPos[s] + headingFwd * deltaFwd;
                    const float candDist = length(candFoot - hipP);
                    if (candDist > maxSafeReach && std::abs(deltaFwd) > 1e-5f) {
                        const float shrink = std::clamp((maxSafeReach / candDist), 0.25f, 1.0f);
                        deltaFwd *= shrink;
                        candFoot = rawFootPos[s] + headingFwd * deltaFwd;
                    }
                    const float3 warpDelta = candFoot - rawFootPos[s];
                    rawFootPos[s] += warpDelta;
                    rawToePos[s]  += warpDelta;
                    // Proportional swing arc clearance: crisp brisk strides lift gently higher, slow strolls stay graceful
                    const float preAnimClear = rawFootPos[s].y - (restFY + proceduralLift + rootWorldPos_.y);
                    if (preAnimClear > 0.008f) {
                        const float arcScale = std::clamp(std::sqrt(effStrideScale), 0.72f, 1.24f);
                        const float dyArc = (preAnimClear - 0.008f) * (arcScale - 1.0f);
                        rawFootPos[s].y += dyArc;
                        rawToePos[s].y  += dyArc;
                    }
                }

                // Animation's own sole clearance relative to root ground elevation (invariant to slope/stair delta!)
                const float animFloorAnkleY = restFY + proceduralLift + rootWorldPos_.y;
                const float animFloorToeY   = restTY + proceduralLift + rootWorldPos_.y;
                const float animAnkleClear  = rawFootPos[s].y - animFloorAnkleY;
                const float animToeClear    = rawToePos[s].y - animFloorToeY;

                // Evaluate dual-point terrain surface under raw heel & toe
                float hAnkleW = 0.0f;
                float hToeW = 0.0f;
                float3 rawSurfN(0.0f, 1.0f, 0.0f);
                bool isStairEdge = false;
                float stairSwingBoost = 0.0f;
                evaluateFootTerrain(
                    rawFootPos[s].x, rawFootPos[s].z,
                    rawToePos[s].x, rawToePos[s].z,
                    rootWorldPos_.y,
                    hAnkleW, hToeW, rawSurfN, isStairEdge, stairSwingBoost);
                // Direct heel-only tread height (used to latch planted stance tread & avoid toe-overhang chatter!)
                const TerrainGroundSample gDirectHeel = terrainActive
                    ? sampleTerrainSurface(rawFootPos[s].x, rawFootPos[s].z, rootWorldPos_.y)
                    : TerrainGroundSample{};
                float hHeelOnlyW = gDirectHeel.hit ? gDirectHeel.heightY : hAnkleW;

                floorAnkleY[s] = restFY + proceduralLift + hAnkleW;
                floorToeY[s]   = restTY + proceduralLift + hToeW;

                // Use animation-relative sole clearance on active terrain so downhill/uphill stance feet
                // always detect contact accurately regardless of root-to-foot elevation offset!
                const float ankleClear = terrainActive ? animAnkleClear : (rawFootPos[s].y - floorAnkleY[s]);
                const float toeClear   = terrainActive ? animToeClear   : (rawToePos[s].y - floorToeY[s]);
                soleClearY[s] = std::min(ankleClear, toeClear);

                const bool doReset = !fl.initialized || footLockResetPending_ || resetHistoryNextFrame_ ||
                    length(rawFootPos[s] - fl.prevRawFootPos) > 0.30f;
                float speedXZ = 0.0f;
                if (doReset) {
                    fl.initialized = true;
                    fl.locked = false;
                    fl.needsLiftBeforeRelock = false;
                    fl.lockWeight = 0.0f;
                    fl.groundWeight = 1.0f - smoothstep01(engageH * 0.45f, releaseH, soleClearY[s]);
                    fl.anchorWorldPos = float3(rawFootPos[s].x, floorAnkleY[s] + std::max(0.0f, animAnkleClear), rawFootPos[s].z);
                    fl.prevRawFootPos = rawFootPos[s];
                    fl.hasPrevSolved = false;
                    fl.stanceLateralValid = false;
                    fl.smoothedSurfNormal = rawSurfN;
                    fl.smoothedGroundY = hAnkleW;
                    fl.lockedGroundH = hHeelOnlyW;
                    fl.smoothedTargetY = std::max(rawFootPos[s].y, floorAnkleY[s]);
                    fl.hasSmoothedTargetY = true;
                    fl.terrainStateValid = true;
                } else {
                    const float dx = rawFootPos[s].x - fl.prevRawFootPos.x;
                    const float dz = rawFootPos[s].z - fl.prevRawFootPos.z;
                    speedXZ = std::hypot(dx, dz) / dtEff;
                    fl.prevRawFootPos = rawFootPos[s];
                }

                // Continuous smooth stance ground weight (1 = on floor/terrain, 0 = mid-swing)
                const float targetGroundW = 1.0f - smoothstep01(engageH * 0.45f, releaseH, soleClearY[s]);
                const float gTau = (targetGroundW >= fl.groundWeight) ? 0.028f : 0.045f;
                const float gAlpha = doReset ? 1.0f : (1.0f - std::exp(-dtEff / gTau));
                fl.groundWeight += (targetGroundW - fl.groundWeight) * gAlpha;
                if (fl.groundWeight < 1e-3f) { fl.groundWeight = 0.0f; }

                // Hysteresis XZ Foot-Lock state machine (active on World Walk/Run, Turns, Dual-Clip Blends, Idle & Pose)
                const float3 hipPos = matrixTranslation(currentWorldMats_[thighIds[s]]);
                const float maxLegReach = (ozzLegUpperLen_[s] + ozzLegLowerLen_[s]) * 0.992f;
                const bool mmPoseCutJustFired = motionControlActive && motionSynthFrame.poseCutTriggered;
                const bool mmDeadBlendHighResidual = motionControlActive &&
                    ozzRuntime_.deadBlendStatus().active &&
                    (ozzRuntime_.deadBlendStatus().maxResidualDeg > 10.0f);
                if (lockMasterW > 1e-4f && !isSteadyTreadmill) {
                    // On Motion Matching clip cuts or rapid in-place pivots (>180 deg/s), cleanly unlock any
                    // existing stale world-XZ anchor so the leg glides smoothly via unlockTau with zero snap-back!
                    if ((mmPoseCutJustFired || mmPivotSpinning) && fl.locked) {
                        fl.locked = false;
                    }
                    if (!fl.locked) {
                        if (fl.needsLiftBeforeRelock &&
                            (soleClearY[s] > engageH * 1.15f || fl.lockWeight < 0.06f)) {
                            fl.needsLiftBeforeRelock = false;
                        }
                        const float lockEngageH = mmDeadBlendHighResidual ? (engageH * 0.72f) : engageH;
                        const float lockEngageSpd = mmDeadBlendHighResidual ? std::min(effEngageSpeed, 0.35f) : effEngageSpeed;
                        if (!fl.needsLiftBeforeRelock &&
                            !mmPoseCutJustFired &&
                            !mmPivotSpinning &&
                            soleClearY[s] <= lockEngageH &&
                            (speedXZ <= lockEngageSpd || isTurnOrBlend)) {
                            fl.locked = true;
                            if (!doReset && fl.hasPrevSolved && fl.lockWeight > 0.05f) {
                                const float snapBlend = 1.0f - std::clamp(fl.lockWeight, 0.0f, 1.0f);
                                fl.anchorWorldPos = float3(
                                    fl.prevSolvedFootPos.x + (rawFootPos[s].x - fl.prevSolvedFootPos.x) * snapBlend,
                                    floorAnkleY[s],
                                    fl.prevSolvedFootPos.z + (rawFootPos[s].z - fl.prevSolvedFootPos.z) * snapBlend);
                            } else {
                                fl.anchorWorldPos = float3(
                                    rawFootPos[s].x,
                                    floorAnkleY[s],
                                    rawFootPos[s].z);
                            }
                            if (doReset) {
                                fl.lockWeight = 1.0f;
                            }
                            // Latch exact planted tread elevation under the locked anchor heel so toe flex near
                            // a stair nosing can NEVER flip a planted stance foot +/-8 cm between treads!
                            if (terrainActive) {
                                const TerrainGroundSample gLockH = sampleTerrainSurface(
                                    fl.anchorWorldPos.x, fl.anchorWorldPos.z, rootWorldPos_.y);
                                fl.lockedGroundH = gLockH.hit ? gLockH.heightY : hHeelOnlyW;
                            } else {
                                fl.lockedGroundH = 0.0f;
                            }
                        }
                    } else {
                        // On active terrain, keep locked stance foot rock-solid on its latched tread elevation
                        // (re-sampling only the anchor heel so stance toe wobble never jumps onto an upper stair!).
                        if (terrainActive) {
                            const TerrainGroundSample gAnchorH = sampleTerrainSurface(
                                fl.anchorWorldPos.x, fl.anchorWorldPos.z, rootWorldPos_.y);
                            const float anchorTreadH = gAnchorH.hit ? gAnchorH.heightY : fl.lockedGroundH;
                            const bool flatTread = (!gAnchorH.hit || gAnchorH.normal.y > 0.94f);
                            if (flatTread && std::abs(anchorTreadH - fl.lockedGroundH) > 0.025f) {
                                // Guard against minor anchor creep across a stair nosing: stay on latched tread!
                                hAnkleW = fl.lockedGroundH;
                                hToeW = fl.lockedGroundH;
                                hHeelOnlyW = fl.lockedGroundH;
                                rawSurfN = float3(0.0f, 1.0f, 0.0f);
                                isStairEdge = true;
                            } else {
                                fl.lockedGroundH = anchorTreadH;
                                hAnkleW = anchorTreadH;
                                hToeW = anchorTreadH;
                                hHeelOnlyW = anchorTreadH;
                                if (gAnchorH.hit) {
                                    rawSurfN = clampNormalToMaxSlope(gAnchorH.normal);
                                }
                                isStairEdge = gAnchorH.isStairEdge;
                            }
                            floorAnkleY[s] = restFY + proceduralLift + hAnkleW;
                            floorToeY[s]   = restTY + proceduralLift + hToeW;
                        }
                        fl.anchorWorldPos.y = floorAnkleY[s];
                        const float dxDrift = rawFootPos[s].x - fl.anchorWorldPos.x;
                        const float dzDrift = rawFootPos[s].z - fl.anchorWorldPos.z;
                        const float driftXZ = std::hypot(dxDrift, dzDrift);
                        const float hipToAnchor = length(fl.anchorWorldPos - hipPos);
                        const float maxDrift = isTurnOrBlend
                            ? 0.28f
                            : (rootMotionActive ? (0.24f - 0.11f * pivotSpinFrac) : 0.16f);
                        // Gentle anchor creep when approaching maxDrift prevents abrupt multi-cm unlock snaps
                        if (driftXZ > maxDrift * 0.72f && driftXZ > 1e-5f) {
                            const float excess = driftXZ - maxDrift * 0.72f;
                            const float creepFrac = std::min(excess * 0.22f / driftXZ, 0.35f);
                            fl.anchorWorldPos.x += dxDrift * creepFrac;
                            fl.anchorWorldPos.z += dzDrift * creepFrac;
                        }
                        const bool liftedAirborne = (soleClearY[s] > releaseH);
                        const bool limitExceeded = (driftXZ > maxDrift || hipToAnchor > maxLegReach + maxPelvisDrop);
                        if (liftedAirborne || limitExceeded) {
                            fl.locked = false;
                            if (!liftedAirborne) {
                                // Unlocked on ground by reach/drift bound: require genuine swing lift or
                                // smooth release completion before re-anchoring (zero single-frame teleport).
                                fl.needsLiftBeforeRelock = true;
                            }
                        }
                    }
                    const float targetLockW = fl.locked ? 1.0f : 0.0f;
                    // Ground-clearance-aware release tau: smooth peel while sole is near floor, crisp release once airborne
                    const float airFrac = smoothstep01(0.020f, releaseH, soleClearY[s]);
                    const float unlockTau = mmPivotSpinning
                        ? 0.048f
                        : (rootMotionActive
                            ? (0.095f * (1.0f - airFrac) + 0.028f * airFrac)
                            : (0.085f * (1.0f - airFrac) + 0.045f * airFrac));
                    const float lTau = fl.locked
                        ? (rootMotionActive ? 0.022f : 0.035f)
                        : unlockTau;
                    const float lAlpha = doReset ? 1.0f : (1.0f - std::exp(-dtEff / lTau));
                    fl.lockWeight += (targetLockW - fl.lockWeight) * lAlpha;
                    if (fl.lockWeight < 1e-3f) { fl.lockWeight = 0.0f; }
                } else {
                    fl.locked = false;
                    fl.needsLiftBeforeRelock = false;
                    const float lAlpha = doReset ? 1.0f : (1.0f - std::exp(-dtEff / 0.055f));
                    fl.lockWeight += (0.0f - fl.lockWeight) * lAlpha;
                    if (fl.lockWeight < 1e-3f) { fl.lockWeight = 0.0f; }
                }

                // M6.2.5 Proactive Stair-Climb Anticipation & Smooth Support Elevation:
                // When swinging forward toward an upcoming stair riser (+0.10m / +0.20m ahead of toe), smoothly
                // pre-elevate support target & add a natural parabolic knee-lift arc BEFORE the toe crosses the nosing!
                float targetGroundSupportH = hAnkleW;
                float proactiveStairArcLift = 0.0f;
                if (terrainActive && !fl.locked) {
                    const float moveSpdNow = std::hypot(rootWorldVel_.x, rootWorldVel_.z);
                    if (moveSpdNow > 0.12f) {
                        const float3 travelDir(rootWorldVel_.x / moveSpdNow, 0.0f, rootWorldVel_.z / moveSpdNow);
                        const TerrainGroundSample gLookNear = sampleTerrainSurface(
                            rawToePos[s].x + travelDir.x * 0.10f,
                            rawToePos[s].z + travelDir.z * 0.10f,
                            rootWorldPos_.y);
                        const TerrainGroundSample gLookFar = sampleTerrainSurface(
                            rawToePos[s].x + travelDir.x * 0.20f,
                            rawToePos[s].z + travelDir.z * 0.20f,
                            rootWorldPos_.y);
                        const float hNear = (gLookNear.hit && gLookNear.normal.y > 0.94f) ? gLookNear.heightY : hHeelOnlyW;
                        const float hFar  = (gLookFar.hit  && gLookFar.normal.y  > 0.94f) ? gLookFar.heightY  : hHeelOnlyW;
                        const float riseNear = std::clamp(hNear - hHeelOnlyW, 0.0f, 0.16f);
                        const float riseFar  = std::clamp(hFar  - hHeelOnlyW, 0.0f, 0.16f);
                        const float swingFrac = 1.0f - fl.groundWeight;
                        if ((riseNear > 0.025f || riseFar > 0.025f) && swingFrac > 0.08f) {
                            const float preElev = std::max(riseNear * 0.85f, riseFar * 0.45f);
                            targetGroundSupportH = std::max(targetGroundSupportH, hHeelOnlyW + preElev);
                            proactiveStairArcLift = std::max(riseNear, riseFar) * 0.28f * swingFrac;
                        }
                    }
                }
                if (!fl.terrainStateValid || doReset) {
                    fl.smoothedSurfNormal = rawSurfN;
                    fl.smoothedGroundY = targetGroundSupportH;
                    fl.terrainStateValid = true;
                } else {
                    const float nAlpha = 1.0f - std::exp(-dtEff / 0.040f);
                    fl.smoothedSurfNormal = clampNormalToMaxSlope(
                        fl.smoothedSurfNormal * (1.0f - nAlpha) + rawSurfN * nAlpha);
                    const float hTau = (targetGroundSupportH >= fl.smoothedGroundY) ? 0.042f : 0.058f;
                    const float hAlpha = 1.0f - std::exp(-dtEff / hTau);
                    fl.smoothedGroundY += (targetGroundSupportH - fl.smoothedGroundY) * hAlpha;
                }
                footGroundH[s] = hAnkleW;
                footSurfNormal[s] = terrainActive ? fl.smoothedSurfNormal : float3(0.0f, 1.0f, 0.0f);
                footIsStairEdge[s] = isStairEdge;
                terrainLastFootGroundY_[s] = hAnkleW;

                // Compute final grounded + locked target ankle position
                float3 tgt = rawFootPos[s];
                const float effXZLockW = fl.lockWeight * lockMasterW;
                if (effXZLockW > 1e-4f) {
                    tgt.x = rawFootPos[s].x * (1.0f - effXZLockW) + fl.anchorWorldPos.x * effXZLockW;
                    tgt.z = rawFootPos[s].z * (1.0f - effXZLockW) + fl.anchorWorldPos.z * effXZLockW;
                    // Velocity-clamped release while sole is still near floor eliminates single-frame unlock snaps
                    if (rootMotionActive && !fl.locked && fl.hasPrevSolved && !doReset &&
                        soleClearY[s] < 0.035f && effXZLockW > 0.05f) {
                        const float airBlend = smoothstep01(0.014f, 0.035f, soleClearY[s]);
                        const float maxStepM = (0.72f * (1.0f - airBlend) + 3.20f * airBlend) * dtEff;
                        const float stepDx = tgt.x - fl.prevSolvedFootPos.x;
                        const float stepDz = tgt.z - fl.prevSolvedFootPos.z;
                        const float stepLen = std::hypot(stepDx, stepDz);
                        if (stepLen > maxStepM && stepLen > 1e-5f) {
                            const float sc = maxStepM / stepLen;
                            tgt.x = fl.prevSolvedFootPos.x + stepDx * sc;
                            tgt.z = fl.prevSolvedFootPos.z + stepDz * sc;
                            fl.anchorWorldPos.x = tgt.x;
                            fl.anchorWorldPos.z = tgt.z;
                        }
                    }
                    legNeedsIk[s] = true;
                } else if (lockMasterW > 1e-4f && isSteadyTreadmill && fl.groundWeight > 0.35f) {
                    // During steady in-place Walk/Run stance: damp lateral foot wobble while preserving full fore-aft stride
                    const float latNow = dot(float3(rawFootPos[s].x, 0.0f, rawFootPos[s].z), headingRight);
                    if (!fl.stanceLateralValid || doReset) {
                        fl.stanceLateralCoord = latNow;
                        fl.stanceLateralValid = true;
                    } else {
                        const float latAlpha = 1.0f - std::exp(-dtEff / 0.14f);
                        fl.stanceLateralCoord += (latNow - fl.stanceLateralCoord) * latAlpha;
                    }
                    const float latCorr = (fl.stanceLateralCoord - latNow) * (0.45f * fl.groundWeight * lockMasterW);
                    tgt.x += headingRight.x * latCorr;
                    tgt.z += headingRight.z * latCorr;
                    if (std::abs(latCorr) > 1e-4f) {
                        legNeedsIk[s] = true;
                    }
                } else {
                    fl.stanceLateralValid = false;
                }

                // Vertical terrain/floor placement & rate-limited stair-smooth anti-penetration
                if (terrainActive) {
                    // Re-sample exact surface at final target XZ when smoothly unlocking from stance
                    if (effXZLockW > 1e-4f && !fl.locked) {
                        const float toeOffX = rawToePos[s].x - rawFootPos[s].x;
                        const float toeOffZ = rawToePos[s].z - rawFootPos[s].z;
                        float finalHAnkle = hAnkleW, finalHToe = hToeW, finalSwingBoost = stairSwingBoost;
                        float3 finalSurfN = rawSurfN;
                        bool finalStair = isStairEdge;
                        evaluateFootTerrain(
                            tgt.x, tgt.z, tgt.x + toeOffX, tgt.z + toeOffZ, rootWorldPos_.y,
                            finalHAnkle, finalHToe, finalSurfN, finalStair, finalSwingBoost);
                        const TerrainGroundSample gFinalHeel = sampleTerrainSurface(tgt.x, tgt.z, rootWorldPos_.y);
                        hHeelOnlyW = gFinalHeel.hit ? gFinalHeel.heightY : finalHAnkle;
                        floorAnkleY[s] = restFY + proceduralLift + finalHAnkle;
                        floorToeY[s]   = restTY + proceduralLift + finalHToe;
                        footGroundH[s] = finalHAnkle;
                        terrainLastFootGroundY_[s] = finalHAnkle;
                        stairSwingBoost = finalSwingBoost;
                    }
                    const float swingArchBoost = (!fl.locked)
                        ? (std::max(stairSwingBoost, proactiveStairArcLift) * (1.0f - fl.lockWeight))
                        : 0.0f;
                    // On discrete stair edges while swinging, rely on smoothedGroundY (which smoothly includes
                    // proactive look-ahead) instead of jumping instantaneously +8cm on raw toe-crossing!
                    const float blendedSupportH = fl.locked
                        ? fl.lockedGroundH
                        : ((isStairEdge && fl.groundWeight < 0.85f)
                            ? fl.smoothedGroundY
                            : (fl.groundWeight * footGroundH[s] + (1.0f - fl.groundWeight) * fl.smoothedGroundY));
                    const float smoothBaseY = restFY + proceduralLift + blendedSupportH;
                    float desiredY = smoothBaseY + std::max(0.0f, animAnkleClear) + swingArchBoost;
                    // Gently settle stance micro-hover onto exact terrain height without driving toe below slope
                    if (fl.groundWeight > 0.02f && animAnkleClear > 0.0f && animAnkleClear < engageH) {
                        const float settleW = std::clamp(fl.groundWeight * 0.85f, 0.0f, 0.92f);
                        desiredY -= animAnkleClear * settleW;
                    }
                    // Hard floor guarantee against actual heel tread (continuous ramps & flat treads stay flush,
                    // while discrete stair toe-overhang rises smoothly via fl.smoothedTargetY without 1-frame teleports!)
                    const float directHeelFloorY = restFY + proceduralLift + (fl.locked ? fl.lockedGroundH : hHeelOnlyW);
                    desiredY = std::max(desiredY, isStairEdge ? directHeelFloorY : floorAnkleY[s]);

                    if (!fl.hasSmoothedTargetY || doReset) {
                        fl.smoothedTargetY = desiredY;
                        fl.hasSmoothedTargetY = true;
                    } else {
                        const float yTrackTau = fl.locked
                            ? 0.025f
                            : ((desiredY >= fl.smoothedTargetY) ? 0.036f : 0.052f);
                        const float yTrackAlpha = 1.0f - std::exp(-dtEff / yTrackTau);
                        float nextY = fl.smoothedTargetY + (desiredY - fl.smoothedTargetY) * yTrackAlpha;
                        // Physical vertical slew limiter eliminates all single-frame +8cm stair nosing pops!
                        const float maxStepUp = 1.65f * dtEff;
                        const float maxStepDn = 1.35f * dtEff;
                        nextY = std::clamp(nextY, fl.smoothedTargetY - maxStepDn, fl.smoothedTargetY + maxStepUp);
                        // Still prevent direct heel sinking below the continuous surface directly under the heel
                        if (!isStairEdge) {
                            nextY = std::max(nextY, directHeelFloorY - 0.002f);
                        }
                        fl.smoothedTargetY = nextY;
                    }
                    tgt.y = fl.smoothedTargetY;
                    if (std::abs(tgt.y - rawFootPos[s].y) > 0.0004f) {
                        legNeedsIk[s] = true;
                    }
                } else {
                    // Classic M5.3/M5.4A flat floor vertical protection (zero regression on flat studio scenes)
                    if (rawFootPos[s].y < floorAnkleY[s] - 0.0005f) {
                        tgt.y = floorAnkleY[s];
                        legNeedsIk[s] = true;
                    } else if (lockMasterW > 1e-4f && fl.groundWeight > 0.02f &&
                               ankleClear < engageH && toeClear > 0.002f && toeClear < engageH) {
                        const float safeDrop = std::min(ankleClear, std::max(0.0f, toeClear - 0.001f));
                        const float settleW = std::clamp(fl.groundWeight * lockMasterW * 0.72f, 0.0f, 0.85f);
                        tgt.y = rawFootPos[s].y - safeDrop * settleW;
                        if (std::abs(tgt.y - rawFootPos[s].y) > 0.0005f) {
                            legNeedsIk[s] = true;
                        }
                    }
                    if (toeClear < -0.002f && ankleClear < 0.030f && alignMasterW < 0.25f) {
                        tgt.y = std::max(tgt.y, rawFootPos[s].y + (-toeClear) * 0.65f);
                        legNeedsIk[s] = true;
                    }
                }

                if (applyStrideWarp) {
                    legNeedsIk[s] = true;
                }
                targetFootPos[s] = tgt;
                legIkWeight[s] = 1.0f;
            }

            // Pass 4B: Smooth Adaptive Pelvis Vertical Drop Compensation (up to 16-24 cm on slopes & stairs)
            float neededPelvisDrop = 0.0f;
            if ((lockMasterW > 1e-4f || terrainActive || applyStrideWarp) && maxPelvisDrop > 1e-4f && bCom_ >= 0) {
                for (size_t s = 0u; s < 2u; ++s) {
                    if (!legNeedsIk[s]) { continue; }
                    const float3 hipPos = matrixTranslation(currentWorldMats_[thighIds[s]]);
                    const float dist = length(targetFootPos[s] - hipPos);
                    const float comfortReach = (ozzLegUpperLen_[s] + ozzLegLowerLen_[s]) * (terrainActive ? 0.985f : 0.996f);
                    if (dist > comfortReach) {
                        neededPelvisDrop = std::max(neededPelvisDrop, (dist - comfortReach) * 1.15f);
                    }
                }
                neededPelvisDrop = std::clamp(neededPelvisDrop, 0.0f, maxPelvisDrop);
            }
            const float pAlpha = (footLockResetPending_ || resetHistoryNextFrame_)
                ? 1.0f
                : (1.0f - std::exp(-dtEff / 0.045f));
            smoothedPelvisDropM_ += (neededPelvisDrop - smoothedPelvisDropM_) * pAlpha;
            if (smoothedPelvisDropM_ < 1e-5f) { smoothedPelvisDropM_ = 0.0f; }

            if (smoothedPelvisDropM_ > 1e-5f && bCom_ >= 0) {
                const int32_t comParent = bones_[bCom_].parent;
                const float4x4 rParentT = (comParent >= 0 && static_cast<size_t>(comParent) < currentWorldMats_.size())
                    ? transpose3x3(orthonormalize3x3(currentWorldMats_[comParent]))
                    : float4x4::Identity();
                const float4 dLocal = rParentT * float4(0.0f, -smoothedPelvisDropM_, 0.0f, 0.0f);
                ozzRuntime_.addLocalTranslation(bCom_, float3(dLocal.x, dLocal.y, dLocal.z));
                ozzRuntime_.runLocalToModel(currentWorldMats_);
                refreshCustomSuffixBones();
                clipLegAdjusted = true;
                // Re-enable Leg IK for any grounded foot so pelvis drop doesn't push it below the floor/terrain
                for (size_t s = 0u; s < 2u; ++s) {
                    if (footLock_[s].groundWeight > 0.05f ||
                        matrixTranslation(currentWorldMats_[footIds[s]]).y < floorAnkleY[s]) {
                        legNeedsIk[s] = true;
                        targetFootPos[s].y = std::max(targetFootPos[s].y, floorAnkleY[s]);
                    }
                }
            }

            // Pass 4C: Solve ozz::IKTwoBoneJob + 3D Terrain Surface-Normal Ankle Pitch/Roll Alignment & Hard Toe Guard
            float maxGroundedErrMm = 0.0f;
            for (size_t s = 0u; s < 2u; ++s) {
                const int32_t fIdx = footIds[s];
                const int32_t tIdx = toeIds[s];
                if (legNeedsIk[s]) {
                    bool reached = false;
                    if (ozzRuntime_.solveTwoBoneIk(
                            thighIds[s], calfIds[s], fIdx,
                            targetFootPos[s],
                            midAxes[s],
                            computeLegPoleDir(poleBiases[s]),
                            controls_.ozzLegIkSoften,
                            legIkWeight[s],
                            0.0f,
                            currentWorldMats_,
                            &reached)) {
                        ozzLastTwoBoneIkActive_ = true;
                        if (s == 0u) { ozzLastLeftLegReached_ = reached; }
                        else         { ozzLastRightLegReached_ = reached; }
                        clipLegAdjusted = true;
                    }
                }

                // 3D Terrain & Floor Ankle Alignment (pitch + roll matching surface normal + hard forefoot anti-penetration)
                const float effAlignMaster = std::max(alignMasterW, terrainAlignW);
                const float alignW = std::clamp(footLock_[s].groundWeight * effAlignMaster, 0.0f, 1.0f);
                float3 liveAnkle = matrixTranslation(currentWorldMats_[fIdx]);
                float3 liveToe = (tIdx >= 0 && static_cast<size_t>(tIdx) < n)
                    ? matrixTranslation(currentWorldMats_[tIdx])
                    : (liveAnkle + float3(0.0f, floorToeY[s] - floorAnkleY[s], ozzFootRestLen_[s]));

                // M5.4B Post-IK Live-Toe Terrain Guard:
                // IKTwoBoneJob rotates thigh+calf, which can nudge liveToe 1-3 cm in XZ across a stair riser
                // or higher slope point compared to the pre-IK rawToePos sampled in Pass 4A. Re-sampling at
                // the actual post-IK liveToe XZ eliminates every single-frame stair-riser / slope toe clip!
                if (terrainActive) {
                    const float restFY = matrixTranslation(bones_[fIdx].restWorld).y;
                    const float restTY = (tIdx >= 0 && static_cast<size_t>(tIdx) < bones_.size())
                        ? matrixTranslation(bones_[tIdx].restWorld).y
                        : 0.005f;
                    const TerrainGroundSample gPostA = sampleTerrainSurface(liveAnkle.x, liveAnkle.z, rootWorldPos_.y);
                    const TerrainGroundSample gPostT = sampleTerrainSurface(liveToe.x, liveToe.z, rootWorldPos_.y);
                    const float hPA = gPostA.hit ? gPostA.heightY : footGroundH[s];
                    const float hPT = gPostT.hit ? gPostT.heightY : hPA;
                    const bool postFlatTreads = (!gPostA.hit || gPostA.normal.y > 0.94f) &&
                                                (!gPostT.hit || gPostT.normal.y > 0.94f);
                    const bool postRiserClimb = gPostT.hit && postFlatTreads && (hPT > hPA + 0.025f);
                    const bool postRiserDescend = gPostA.hit && postFlatTreads && (hPA > hPT + 0.025f);
                    if (postRiserClimb) {
                        const float riserAnkleY = restFY + proceduralLift + hPT;
                        const float riserToeY   = restTY + proceduralLift + hPT;
                        footSurfNormal[s] = float3(0.0f, 1.0f, 0.0f);
                        if (!footLock_[s].locked) {
                            // Never snap a planted stance toe 39 deg up onto the next tread; for swinging feet,
                            // lift smoothly via rate-limited smoothedTargetY and bound toe pitch softly!
                            const float maxLift = 1.65f * dtEff;
                            if (liveAnkle.y < riserAnkleY - 0.0005f) {
                                const float boundedY = std::min(riserAnkleY, targetFootPos[s].y + maxLift);
                                if (boundedY > targetFootPos[s].y + 0.0004f) {
                                    targetFootPos[s].y = boundedY;
                                    footLock_[s].smoothedTargetY = std::max(footLock_[s].smoothedTargetY, boundedY);
                                    bool reachedRetry = false;
                                    if (ozzRuntime_.solveTwoBoneIk(
                                            thighIds[s], calfIds[s], fIdx,
                                            targetFootPos[s],
                                            midAxes[s],
                                            computeLegPoleDir(poleBiases[s]),
                                            controls_.ozzLegIkSoften,
                                            legIkWeight[s],
                                            0.0f,
                                            currentWorldMats_,
                                            &reachedRetry)) {
                                        liveAnkle = matrixTranslation(currentWorldMats_[fIdx]);
                                        liveToe = (tIdx >= 0 && static_cast<size_t>(tIdx) < n)
                                            ? matrixTranslation(currentWorldMats_[tIdx])
                                            : (liveAnkle + float3(0.0f, floorToeY[s] - floorAnkleY[s], ozzFootRestLen_[s]));
                                        clipLegAdjusted = true;
                                    }
                                }
                            }
                            floorToeY[s] = std::max(floorToeY[s], std::min(riserToeY, liveToe.y + 0.022f));
                        }
                    } else if (gPostT.hit && !postRiserDescend && !footLock_[s].locked) {
                        floorToeY[s] = std::max(floorToeY[s], restTY + proceduralLift + hPT);
                    }
                    if (gPostA.hit && !footLock_[s].locked) {
                        const float exactAnkleFloor = restFY + proceduralLift + hPA;
                        if (exactAnkleFloor > floorAnkleY[s] + 0.0005f && liveAnkle.y < exactAnkleFloor - 0.0005f) {
                            const float maxLift = 1.65f * dtEff;
                            const float boundedY = std::min(exactAnkleFloor, targetFootPos[s].y + maxLift);
                            if (boundedY > targetFootPos[s].y + 0.0004f) {
                                targetFootPos[s].y = boundedY;
                                footLock_[s].smoothedTargetY = std::max(footLock_[s].smoothedTargetY, boundedY);
                                bool reachedRetry = false;
                                if (ozzRuntime_.solveTwoBoneIk(
                                        thighIds[s], calfIds[s], fIdx,
                                        targetFootPos[s],
                                        midAxes[s],
                                        computeLegPoleDir(poleBiases[s]),
                                        controls_.ozzLegIkSoften,
                                        legIkWeight[s],
                                        0.0f,
                                        currentWorldMats_,
                                        &reachedRetry)) {
                                    liveAnkle = matrixTranslation(currentWorldMats_[fIdx]);
                                    liveToe = (tIdx >= 0 && static_cast<size_t>(tIdx) < n)
                                        ? matrixTranslation(currentWorldMats_[tIdx])
                                        : (liveAnkle + float3(0.0f, floorToeY[s] - floorAnkleY[s], ozzFootRestLen_[s]));
                                    clipLegAdjusted = true;
                                }
                            }
                        }
                    }
                }
                const float toePen = floorToeY[s] - liveToe.y;

                const float4x4 rFoot = orthonormalize3x3(currentWorldMats_[fIdx]);
                const float3 footRightW = normalize(transformVector3x3(rFoot, ozzFootLocalRight_[s]));
                const float3 footFwdW   = normalize(transformVector3x3(rFoot, ozzFootLocalFwd_[s]));
                float3 horizRight(footRightW.x, 0.0f, footRightW.z);
                const float hrLen = length(horizRight);
                horizRight = (hrLen > 1e-5f) ? (horizRight * (1.0f / hrLen)) : headingRight;
                float3 horizFwd(footFwdW.x, 0.0f, footFwdW.z);
                const float hfwLen = length(horizFwd);
                horizFwd = (hfwLen > 1e-5f) ? (horizFwd * (1.0f / hfwLen)) : headingFwd;

                const float3 nSurf = footSurfNormal[s];
                const float desiredSlopePitchRad = terrainActive
                    ? std::atan2(-dot(horizFwd, nSurf), std::max(nSurf.y, 0.25f))
                    : 0.0f;
                const float desiredSlopeRollRad = terrainActive
                    ? std::atan2(-dot(horizRight, nSurf), std::max(nSurf.y, 0.25f))
                    : 0.0f;
                terrainLastSlopePitchDeg_[s] = desiredSlopePitchRad * kRadToDeg;
                terrainLastSlopeRollDeg_[s]  = desiredSlopeRollRad * kRadToDeg;

                if (effAlignMaster > 1e-4f && (alignW > 1e-3f || toePen > 0.0003f)) {
                    // 1. Align sideways sole roll around foot forward axis (+angle tilts footRightW UP)
                    const float curRollRad = std::asin(std::clamp(footRightW.y, -0.60f, 0.60f));
                    const float rollLimit = terrainActive ? 0.60f : 0.32f;
                    const float rollCorrRad = std::clamp(desiredSlopeRollRad - curRollRad, -rollLimit, rollLimit) * alignW;

                    // 2. Align fore-aft ankle pitch to terrain slope (-angle lifts toe UP) + exact toe anti-penetration
                    float anklePitchCorrRad = 0.0f;
                    float toePitchCorrRad = 0.0f;
                    const float liveAnkleClear = liveAnkle.y - floorAnkleY[s];
                    const float curPitchRad = std::asin(std::clamp(footFwdW.y, -0.75f, 0.75f));
                    const float slopePitchW = terrainActive
                        ? std::clamp(footLock_[s].groundWeight * terrainAlignW, 0.0f, 1.0f)
                        : 0.0f;
                    const float slopePitchDelta = (slopePitchW > 1e-3f && std::abs(desiredSlopePitchRad) > 0.008f)
                        ? std::clamp(-(desiredSlopePitchRad - curPitchRad) * slopePitchW, -0.62f, 0.58f)
                        : 0.0f;

                    if (toePen > 0.0003f) {
                        const float3 aToT = liveToe - liveAnkle;
                        const float foot3dLen = std::max(0.08f, length(aToT));
                        const float horizToeDist = std::max(0.055f, std::hypot(aToT.x, aToT.z));
                        const float curSin = std::clamp(aToT.y / foot3dLen, -0.95f, 0.95f);
                        const float desSin = std::clamp((floorToeY[s] - liveAnkle.y) / foot3dLen, -0.95f, 0.95f);
                        const float exactLiftRad = std::max(0.0f, std::asin(desSin) - std::asin(curSin));
                        const float fallbackLiftRad = std::asin(std::clamp(toePen / horizToeDist, 0.0f, 0.78f));
                        const float liftRad = std::clamp(std::max(exactLiftRad, fallbackLiftRad), 0.0f, 0.68f);
                        // Negative = lift UP; take min so uphill slope alignment never under-lifts below the surface
                        anklePitchCorrRad = std::min(slopePitchDelta, -liftRad);
                        if (liveAnkleClear >= 0.020f) {
                            toePitchCorrRad = +0.55f * liftRad * alignW;
                        }
                    } else if (terrainActive && std::abs(slopePitchDelta) > 1e-3f) {
                        // On slopes (especially downhill), pitch sole cleanly onto slope while guarding against toe penetration
                        if (slopePitchDelta > 0.0f) {
                            const float3 aToT = liveToe - liveAnkle;
                            const float horizToeDist = std::max(0.055f, std::hypot(aToT.x, aToT.z));
                            const float safeDownRad = std::atan2(std::max(0.0f, liveToe.y - floorToeY[s]), horizToeDist);
                            const float pushOffGate = 1.0f - smoothstep01(0.022f, 0.055f, liveAnkleClear);
                            anklePitchCorrRad = std::min(slopePitchDelta * pushOffGate, safeDownRad);
                        } else {
                            anklePitchCorrRad = slopePitchDelta;
                        }
                    } else if (footLock_[s].lockWeight > 0.45f && liveAnkleClear < 0.015f &&
                               (liveToe.y - floorToeY[s]) > 0.004f && (liveToe.y - floorToeY[s]) < 0.038f) {
                        const float dropRad = std::asin(std::clamp((liveToe.y - floorToeY[s]) / ozzFootRestLen_[s], 0.0f, 0.35f));
                        anklePitchCorrRad = +dropRad * (0.55f * alignW * footLock_[s].lockWeight);
                    }

                    if (std::abs(rollCorrRad) > 1e-4f || std::abs(anklePitchCorrRad) > 1e-4f || std::abs(toePitchCorrRad) > 1e-4f) {
                        if (std::abs(rollCorrRad) > 1e-4f || std::abs(anklePitchCorrRad) > 1e-4f) {
                            float4x4 rDeltaW = float4x4::Identity();
                            if (std::abs(rollCorrRad) > 1e-4f) {
                                rDeltaW = rDeltaW * makeRotationAxisAngle(horizFwd, rollCorrRad);
                            }
                            if (std::abs(anklePitchCorrRad) > 1e-4f) {
                                rDeltaW = rDeltaW * makeRotationAxisAngle(horizRight, anklePitchCorrRad);
                            }
                            const float4x4 dFootLocal = transpose3x3(rFoot) * rDeltaW * rFoot;
                            ozzRuntime_.postMultiplyLocalRotMat3(fIdx, dFootLocal);
                        }
                        if (tIdx >= 0 && std::abs(toePitchCorrRad) > 1e-4f) {
                            const float4x4 rToe = orthonormalize3x3(currentWorldMats_[tIdx]);
                            const float4x4 dToeLocal = transpose3x3(rToe) *
                                makeRotationAxisAngle(horizRight, toePitchCorrRad) * rToe;
                            ozzRuntime_.postMultiplyLocalRotMat3(tIdx, dToeLocal);
                        }
                        ozzRuntime_.runLocalToModelSubtree(fIdx, currentWorldMats_);
                        clipLegAdjusted = true;

                        // Post-rotation hard toe penetration guard (handles combined 3D roll + pitch edge cases)
                        if (tIdx >= 0 && static_cast<size_t>(tIdx) < n) {
                            const float3 postAnkle = matrixTranslation(currentWorldMats_[fIdx]);
                            const float3 postToe = matrixTranslation(currentWorldMats_[tIdx]);
                            const float postPen = floorToeY[s] - postToe.y;
                            if (postPen > 0.0005f) {
                                const float3 paToT = postToe - postAnkle;
                                const float horizD = std::max(0.055f, std::hypot(paToT.x, paToT.z));
                                const float fixLift = std::clamp(std::asin(std::clamp(postPen / horizD, 0.0f, 0.75f)), 0.0f, 0.50f);
                                const float4x4 rFoot2 = orthonormalize3x3(currentWorldMats_[fIdx]);
                                const float4x4 dFix = transpose3x3(rFoot2) *
                                    makeRotationAxisAngle(horizRight, -fixLift) * rFoot2;
                                ozzRuntime_.postMultiplyLocalRotMat3(fIdx, dFix);
                                ozzRuntime_.runLocalToModelSubtree(fIdx, currentWorldMats_);
                            }
                        }
                    }
                }

                // Measure post-IK residual horizontal slip & stance sole-to-terrain contact error for telemetry
                const float3 solvedPos = matrixTranslation(currentWorldMats_[fIdx]);
                const float3 solvedToe = (tIdx >= 0 && static_cast<size_t>(tIdx) < n)
                    ? matrixTranslation(currentWorldMats_[tIdx])
                    : solvedPos;
                if (terrainActive) {
                    const float aPen = std::max(0.0f, (floorAnkleY[s] - solvedPos.y) * 1000.0f);
                    const float tPen = std::max(0.0f, (floorToeY[s] - solvedToe.y) * 1000.0f);
                    maxGroundedErrMm = std::max({maxGroundedErrMm, aPen, tPen});
                    if (footLock_[s].locked && footLock_[s].groundWeight > 0.75f && !footIsStairEdge[s]) {
                        const float soleGap = std::min(
                            std::abs(solvedPos.y - floorAnkleY[s]),
                            std::abs(solvedToe.y - floorToeY[s])) * 1000.0f;
                        maxGroundedErrMm = std::max(maxGroundedErrMm, soleGap);
                    }
                }
                if (footLock_[s].hasPrevSolved && !footLockResetPending_ && !resetHistoryNextFrame_ &&
                    footLock_[s].lockWeight > 0.25f) {
                    footLock_[s].lastSlideMm = std::hypot(
                        solvedPos.x - footLock_[s].prevSolvedFootPos.x,
                        solvedPos.z - footLock_[s].prevSolvedFootPos.z) * 1000.0f;
                }
                footLock_[s].prevSolvedFootPos = solvedPos;
                footLock_[s].hasPrevSolved = true;
            }
            terrainLastMaxFootErrMm_ = maxGroundedErrMm;

            ozzLastFootLockActive_ = (footLock_[0].lockWeight > 1e-3f || footLock_[1].lockWeight > 1e-3f ||
                                      footLock_[0].groundWeight > 1e-3f || footLock_[1].groundWeight > 1e-3f);
            footLockResetPending_ = false;
        } else {
            // Baseline M5.2 floor-penetration clamp fallback (used when Foot-Lock & Ankle-Align are disabled or in legacy mode)
            footLockResetPending_ = true;
            smoothedPelvisDropM_ = 0.0f;
            if (legsReady) {
                const float restLFootY = matrixTranslation(bones_[bLFoot_].restWorld).y;
                const float restRFootY = matrixTranslation(bones_[bRFoot_].restWorld).y;
                const float floorLFootY = restLFootY + proceduralLift;
                const float floorRFootY = restRFootY + proceduralLift;
                const float3 curLFoot = matrixTranslation(currentWorldMats_[bLFoot_]);
                const float3 curRFoot = matrixTranslation(currentWorldMats_[bRFoot_]);
                const bool useOzzLegIk = controls_.ozzTwoBoneIkEnabled && ensureOzzIkReady();
                if (curLFoot.y < floorLFootY - 0.001f) {
                    const float3 clampedL(curLFoot.x, floorLFootY, curLFoot.z);
                    if (useOzzLegIk) {
                        bool reachedL = false;
                        if (ozzRuntime_.solveTwoBoneIk(
                                bLThigh_, bLCalf_, bLFoot_, clampedL,
                                ozzLeftKneeMidAxisLocal_, computeLegPoleDir(+0.10f),
                                controls_.ozzLegIkSoften, 1.0f, 0.0f, currentWorldMats_, &reachedL)) {
                            ozzLastTwoBoneIkActive_ = true;
                            ozzLastLeftLegReached_ = reachedL;
                            clipLegAdjusted = true;
                        }
                    } else {
                        solveTwoBoneLegIk(currentWorldMats_, localMats, bLThigh_, bLCalf_, bLFoot_, bLToe_, clampedL, +0.10f,
                            ozzIkReady ? &ozzRuntime_ : nullptr);
                        clipLegAdjusted = true;
                    }
                }
                if (curRFoot.y < floorRFootY - 0.001f) {
                    const float3 clampedR(curRFoot.x, floorRFootY, curRFoot.z);
                    if (useOzzLegIk) {
                        bool reachedR = false;
                        if (ozzRuntime_.solveTwoBoneIk(
                                bRThigh_, bRCalf_, bRFoot_, clampedR,
                                ozzRightKneeMidAxisLocal_, computeLegPoleDir(-0.10f),
                                controls_.ozzLegIkSoften, 1.0f, 0.0f, currentWorldMats_, &reachedR)) {
                            ozzLastTwoBoneIkActive_ = true;
                            ozzLastRightLegReached_ = reachedR;
                            clipLegAdjusted = true;
                        }
                    } else {
                        solveTwoBoneLegIk(currentWorldMats_, localMats, bRThigh_, bRCalf_, bRFoot_, bRToe_, clampedR, -0.10f,
                            ozzIkReady ? &ozzRuntime_ : nullptr);
                        clipLegAdjusted = true;
                    }
                }
            }
        }
        if (anklePlantarRad > 1e-5f) {
            applyBoneWorldDelta(bLFoot_, float3(1.0f, 0.0f, 0.0f),  anklePlantarRad);
            applyBoneWorldDelta(bRFoot_, float3(1.0f, 0.0f, 0.0f),  anklePlantarRad);
            applyBoneWorldDelta(bLToe_,  float3(1.0f, 0.0f, 0.0f), -anklePlantarRad * 0.85f);
            applyBoneWorldDelta(bRToe_,  float3(1.0f, 0.0f, 0.0f), -anklePlantarRad * 0.85f);
            if (ozzIkReady) {
                ozzRuntime_.runLocalToModelSubtree(bLFoot_, currentWorldMats_);
                ozzRuntime_.runLocalToModelSubtree(bRFoot_, currentWorldMats_);
            }
            clipLegAdjusted = true;
        }
        if (clipLegAdjusted) {
            if (ozzIkReady) {
                refreshCustomSuffixBones();
            } else {
                runFk();
            }
        }
    } else {
        footLockResetPending_ = true;
        smoothedPelvisDropM_ = 0.0f;
        const bool applyLegIk = controls_.legIkEnabled &&
            (controls_.posePreset != CharacterPosePreset::BindAPose || proceduralLift > 1e-4f);

        if (applyLegIk && bLThigh_ >= 0 && bLCalf_ >= 0 && bLFoot_ >= 0 &&
            bRThigh_ >= 0 && bRCalf_ >= 0 && bRFoot_ >= 0) {
            const float3 restLFoot = matrixTranslation(bones_[bLFoot_].restWorld);
            const float3 restRFoot = matrixTranslation(bones_[bRFoot_].restWorld);
            const float4x4 rRootYaw = rootMotionActive
                ? makeRotationAxisAngle(float3(0.0f, 1.0f, 0.0f), rootWorldYawDeg_ * kDegToRad)
                : float4x4::Identity();
            const float3 localLTarget(
                restLFoot.x + leftFootLatOffset,
                restLFoot.y + proceduralLift + leftFootLiftOffset,
                restLFoot.z + leftFootFwdOffset);
            const float3 localRTarget(
                restRFoot.x + rightFootLatOffset,
                restRFoot.y + proceduralLift + rightFootLiftOffset,
                restRFoot.z + rightFootFwdOffset);
            float3 targetLFoot = rootMotionActive
                ? (transformVector3x3(rRootYaw, localLTarget) + rootWorldPos_)
                : (localLTarget + float3(0.0f, rootWorldPos_.y, 0.0f));
            float3 targetRFoot = rootMotionActive
                ? (transformVector3x3(rRootYaw, localRTarget) + rootWorldPos_)
                : (localRTarget + float3(0.0f, rootWorldPos_.y, 0.0f));

            float3 procNormalL(0.0f, 1.0f, 0.0f);
            float3 procNormalR(0.0f, 1.0f, 0.0f);
            if (terrainActive) {
                const TerrainGroundSample sL = sampleTerrainSurface(targetLFoot.x, targetLFoot.z, rootWorldPos_.y);
                const TerrainGroundSample sR = sampleTerrainSurface(targetRFoot.x, targetRFoot.z, rootWorldPos_.y);
                targetLFoot.y = restLFoot.y + proceduralLift + leftFootLiftOffset + (sL.hit ? sL.heightY : 0.0f);
                targetRFoot.y = restRFoot.y + proceduralLift + rightFootLiftOffset + (sR.hit ? sR.heightY : 0.0f);
                if (sL.hit) { procNormalL = sL.normal; }
                if (sR.hit) { procNormalR = sR.normal; }
                terrainLastFootGroundY_[0] = sL.hit ? sL.heightY : 0.0f;
                terrainLastFootGroundY_[1] = sR.hit ? sR.heightY : 0.0f;
            }

            const bool useOzzLegIk = controls_.ozzTwoBoneIkEnabled && ensureOzzIkReady();
            // M5.4B Pelvis vertical drop for procedural poses on slopes/stairs
            if (terrainActive && bCom_ >= 0) {
                const float maxDrop = std::clamp(controls_.terrainMaxPelvisDropM, 0.03f, 0.24f);
                const float3 hipL = matrixTranslation(currentWorldMats_[bLThigh_]);
                const float3 hipR = matrixTranslation(currentWorldMats_[bRThigh_]);
                const float dL = length(targetLFoot - hipL) - (ozzLegUpperLen_[0] + ozzLegLowerLen_[0]) * 0.985f;
                const float dR = length(targetRFoot - hipR) - (ozzLegUpperLen_[1] + ozzLegLowerLen_[1]) * 0.985f;
                const float drop = std::clamp(std::max({0.0f, dL, dR}) * 1.15f, 0.0f, maxDrop);
                smoothedPelvisDropM_ = drop;
                if (drop > 1e-5f) {
                    const int32_t comParent = bones_[bCom_].parent;
                    const float4x4 rParentT = (comParent >= 0 && static_cast<size_t>(comParent) < currentWorldMats_.size())
                        ? transpose3x3(orthonormalize3x3(currentWorldMats_[comParent]))
                        : float4x4::Identity();
                    const float4 dLocal = rParentT * float4(0.0f, -drop, 0.0f, 0.0f);
                    if (useOzzLegIk) {
                        ozzRuntime_.addLocalTranslation(bCom_, float3(dLocal.x, dLocal.y, dLocal.z));
                        ozzRuntime_.runLocalToModel(currentWorldMats_);
                        refreshCustomSuffixBones();
                    } else {
                        localMats[bCom_].AddTranslation(float3(dLocal.x, dLocal.y, dLocal.z));
                        runFk();
                    }
                }
            }
            if (useOzzLegIk) {
                bool reachedL = false;
                bool reachedR = false;
                const bool okL = ozzRuntime_.solveTwoBoneIk(
                    bLThigh_, bLCalf_, bLFoot_, targetLFoot,
                    ozzLeftKneeMidAxisLocal_, computeLegPoleDir(+0.10f),
                    controls_.ozzLegIkSoften, 1.0f, 0.0f, currentWorldMats_, &reachedL);
                const bool okR = ozzRuntime_.solveTwoBoneIk(
                    bRThigh_, bRCalf_, bRFoot_, targetRFoot,
                    ozzRightKneeMidAxisLocal_, computeLegPoleDir(-0.10f),
                    controls_.ozzLegIkSoften, 1.0f, 0.0f, currentWorldMats_, &reachedR);
                ozzLastTwoBoneIkActive_ = (okL || okR);
                ozzLastLeftLegReached_ = reachedL;
                ozzLastRightLegReached_ = reachedR;
            } else {
                solveTwoBoneLegIk(currentWorldMats_, localMats, bLThigh_, bLCalf_, bLFoot_, bLToe_, targetLFoot, +0.10f);
                solveTwoBoneLegIk(currentWorldMats_, localMats, bRThigh_, bRCalf_, bRFoot_, bRToe_, targetRFoot, -0.10f);
            }

            // Keep both feet aligned with floor/terrain (+ procedural plantarflexion + walk heel/toe pitch + turnout yaw)
            auto levelFoot = [&](size_t sideIdx, int32_t footIdx, int32_t toeIdx, float yawDeg, float extraPitchDeg, float extraToeDeg, float3 surfN) {
                if (footIdx < 0) { return; }
                const float totalYawDeg = yawDeg + (rootMotionActive ? rootWorldYawDeg_ : 0.0f);
                const float yawRad = totalYawDeg * kDegToRad;
                float slopePitchRad = 0.0f;
                float slopeRollRad = 0.0f;
                if (terrainActive) {
                    const float tAlignW = std::clamp(controls_.terrainNormalAlignStrength, 0.0f, 1.0f);
                    const float3 hFwd(std::sin(yawRad), 0.0f, std::cos(yawRad));
                    const float3 hRight(std::cos(yawRad), 0.0f, -std::sin(yawRad));
                    const float maxSlopeRad = std::clamp(controls_.terrainMaxSlopeDeg, 10.0f, 45.0f) * kDegToRad;
                    slopePitchRad = std::clamp(std::atan2(-dot(hFwd, surfN), std::max(surfN.y, 0.25f)), -maxSlopeRad, maxSlopeRad) * tAlignW;
                    slopeRollRad  = std::clamp(std::atan2(-dot(hRight, surfN), std::max(surfN.y, 0.25f)), -maxSlopeRad, maxSlopeRad) * tAlignW;
                    terrainLastSlopePitchDeg_[sideIdx] = slopePitchRad * kRadToDeg;
                    terrainLastSlopeRollDeg_[sideIdx]  = slopeRollRad * kRadToDeg;
                }
                const float totalAnklePitch = anklePlantarRad + extraPitchDeg * kDegToRad - slopePitchRad;
                const float4x4 RdesiredFoot =
                    makeRotationAxisAngle(float3(0.0f, 1.0f, 0.0f), yawRad) *
                    makeRotationAxisAngle(float3(0.0f, 0.0f, 1.0f), slopeRollRad) *
                    makeRotationAxisAngle(float3(1.0f, 0.0f, 0.0f), totalAnklePitch) *
                    orthonormalize3x3(bones_[footIdx].restWorld);
                const float4x4 Rcur = orthonormalize3x3(currentWorldMats_[footIdx]);
                const float4x4 dLocal = transpose3x3(Rcur) * RdesiredFoot;
                const float totalToeRad = -anklePlantarRad * 0.85f + extraToeDeg * kDegToRad;
                if (ozzIkReady) {
                    ozzRuntime_.postMultiplyLocalRotMat3(footIdx, dLocal);
                    if (toeIdx >= 0 && std::abs(totalToeRad) > 1e-5f) {
                        const float4x4 RrestToe = orthonormalize3x3(bones_[toeIdx].restWorld);
                        const float4x4 dToe = transpose3x3(RrestToe) *
                            makeRotationAxisAngle(float3(1.0f, 0.0f, 0.0f), totalToeRad) * RrestToe;
                        ozzRuntime_.postMultiplyLocalRotMat3(toeIdx, dToe);
                    }
                    ozzRuntime_.runLocalToModelSubtree(footIdx, currentWorldMats_);
                } else {
                    localMats[footIdx] = localMats[footIdx] * dLocal;
                    if (toeIdx >= 0 && std::abs(totalToeRad) > 1e-5f) {
                        applyWorldDeltaRotation(localMats, toeIdx, float3(1.0f, 0.0f, 0.0f), totalToeRad);
                    }
                }
            };
            levelFoot(0u, bLFoot_, bLToe_, leftFootYawDeg, leftFootPitchDeg, leftToePitchDeg, procNormalL);
            levelFoot(1u, bRFoot_, bRToe_, rightFootYawDeg, rightFootPitchDeg, rightToePitchDeg, procNormalR);

            if (ozzIkReady) {
                refreshCustomSuffixBones();
            } else {
                runFk();
            }
        } else if (anklePlantarRad > 1e-5f) {
            // Pure ankle high-heel without Leg IK (e.g., BindAPose + --procedural-heel)
            applyWorldDeltaRotation(localMats, bLFoot_, float3(1.0f, 0.0f, 0.0f),  anklePlantarRad);
            applyWorldDeltaRotation(localMats, bRFoot_, float3(1.0f, 0.0f, 0.0f),  anklePlantarRad);
            applyWorldDeltaRotation(localMats, bLToe_,  float3(1.0f, 0.0f, 0.0f), -anklePlantarRad * 0.85f);
            applyWorldDeltaRotation(localMats, bRToe_,  float3(1.0f, 0.0f, 0.0f), -anklePlantarRad * 0.85f);
            runFk();
        }
    }

    // ------------------------------------------------------------------------
    // Stage 4.1: M4.4 RaceMenu-Style Coordinated Spine2 + Neck + Head Gaze Tracking
    // Runs after Leg IK (final body height) and before Soft-Body/SMP/Eye Look-At so
    // hair, groom, soft-body, and both eyeballs seamlessly inherit the turned head,
    // letting Stage 4.8 compute exact residual binocular vergence without double-rotation.
    // ------------------------------------------------------------------------
    {
        float targetHeadYawDeg = 0.0f;
        float targetHeadPitchDeg = 0.0f;
        float targetHeadRollDeg = 0.0f;

        const bool propInteractGlance = propInteractRequested && controls_.propInteractGazeLock &&
            propInteractGazeActive_ && bHead_ >= 0 && static_cast<size_t>(bHead_) < n;
        const bool worldReachGlance = controls_.enabled && controls_.handIkEnabled &&
            controls_.worldReachEnabled && controls_.worldReachGazeGlance &&
            controls_.worldReachWeight > 0.10f && bHead_ >= 0 && static_cast<size_t>(bHead_) < n;
        const bool freePlayLookAheadGaze = motionControlActive &&
            controls_.motionControlMode != CharacterMotionControlMode::StrafeLockOn &&
            std::hypot(simBone_.worldVel.x, simBone_.worldVel.z) > 0.35f &&
            bHead_ >= 0 && static_cast<size_t>(bHead_) < n;
        if ((headGazeActive || worldReachGlance || propInteractGlance || freePlayLookAheadGaze) && static_cast<size_t>(bHead_) < n) {
            const float3 headOrigin = (hasEyeRig() && static_cast<size_t>(bEyeL_) < n && static_cast<size_t>(bEyeR_) < n)
                ? ((matrixTranslation(currentWorldMats_[bEyeL_]) + matrixTranslation(currentWorldMats_[bEyeR_])) * 0.5f)
                : matrixTranslation(currentWorldMats_[bHead_]);
            float3 gazeTargetWorld = gazeCameraWorldPos_;
            if (propInteractGlance) {
                gazeTargetWorld = propInteractGazeTargetW_;
            } else if (worldReachGlance) {
                gazeTargetWorld = controls_.worldReachTargetPos;
            } else if (freePlayLookAheadGaze) {
                // Lead every free-play turn smoothly toward desiredYawRad (never overshooting past target heading!)
                const float lookYaw = simBone_.desiredYawRad;
                const float3 headWorld = transformPoint3x4(headNodeWorldMatrix_, headOrigin);
                const float3 lookDirRig(std::sin(lookYaw), -0.04f, std::cos(lookYaw));
                const float3 lookDirW = normalize(transformVector3x3(orthonormalize3x3(headNodeWorldMatrix_), lookDirRig));
                gazeTargetWorld = headWorld + lookDirW * 2.5f;
            }
            const float3 targetChar = transformPoint3x4(headNodeWorldMatrixInv_, gazeTargetWorld);

            // Measure camera direction in current live upper-torso frame (stable, oscillation-free even during .hkx clips)
            const int32_t refBone = (bSpine2_ >= 0 && static_cast<size_t>(bSpine2_) < n)
                ? bSpine2_
                : ((bSpine1_ >= 0 && static_cast<size_t>(bSpine1_) < n) ? bSpine1_ : bHead_);
            const float4x4 RrefWorld = orthonormalize3x3(
                currentWorldMats_[refBone] * transpose3x3(orthonormalize3x3(bones_[refBone].restWorld)));
            const float3 toTarget = targetChar - headOrigin;
            const float dist = length(toTarget);
            if (dist > 0.08f) {
                const float4 d4 = transpose3x3(RrefWorld) * float4(toTarget.x, toTarget.y, toTarget.z, 0.0f);
                const float3 d(d4.x, d4.y, d4.z);
                const float cosA = std::clamp(d.z / dist, -1.0f, 1.0f);
                const float totalAngleDeg = std::acos(cosA) * kRadToDeg;
                // Smooth RaceMenu behind-character release so head never hyper-twists when orbiting behind her back
                const float behindRelease = 1.0f - smoothstep01(80.0f, 128.0f, totalAngleDeg);
                if (behindRelease > 1e-4f) {
                    const float rawYawDeg = std::atan2(d.x, std::max(d.z, 1e-4f)) * kRadToDeg;
                    const float rawPitchDeg = std::atan2(d.y, std::max(std::hypot(d.x, d.z), 1e-4f)) * kRadToDeg;

                    // Soft C1 central deadzone: tiny <= 3 deg camera moves are absorbed naturally by the eyes alone
                    auto applySoftDeadzone = [](float deg, float dz) -> float {
                        const float a = std::abs(deg);
                        if (a <= dz) { return 0.0f; }
                        const float excess = a - dz;
                        const float ramp = excess / (excess + dz * 0.5f);
                        return (deg >= 0.0f ? 1.0f : -1.0f) * excess * ramp;
                    };
                    const float effWeight = std::clamp(controls_.headGazeFollowWeight, 0.0f, 1.2f) * behindRelease;
                    const float maxYaw = std::clamp(controls_.headGazeMaxYawDeg, 0.0f, 55.0f);
                    const float maxPitch = std::clamp(controls_.headGazeMaxPitchDeg, 0.0f, 35.0f);

                    const float dzYaw = applySoftDeadzone(rawYawDeg, 3.0f) * effWeight;
                    const float dzPitch = applySoftDeadzone(rawPitchDeg, 2.2f) * effWeight;
                    targetHeadYawDeg = (maxYaw > 1e-3f) ? (maxYaw * std::tanh(dzYaw / maxYaw)) : 0.0f;
                    targetHeadPitchDeg = (maxPitch > 1e-3f) ? (maxPitch * std::tanh(dzPitch / maxPitch)) : 0.0f;
                    // Subtle RaceMenu editorial contrapposto head roll when glancing sideways
                    targetHeadRollDeg = std::clamp(-0.11f * targetHeadYawDeg, -5.0f, 5.0f);
                }
            }
        }
        // M4.5C Layer subtle conversational head nod / curious attitude tilt cleanly onto RaceMenu head tracking
        if (perfSample.active && controls_.facialPerformanceHeadGazeAccents) {
            targetHeadYawDeg   = std::clamp(targetHeadYawDeg   + perfSample.headYawAccentDeg,   -48.0f, 48.0f);
            targetHeadPitchDeg = std::clamp(targetHeadPitchDeg + perfSample.headPitchAccentDeg, -28.0f, 28.0f);
            targetHeadRollDeg  = std::clamp(targetHeadRollDeg  + perfSample.headRollAccentDeg,  -10.0f, 10.0f);
        }

        const bool snapHeadGaze = !headGazeInitialized_ || resetHistoryNextFrame_ ||
            controls_.fixedTimeSeconds >= 0.0f || controls_.headGazeSmoothingSec <= 1e-4f || dtSeconds <= 1e-5f;
        if (snapHeadGaze) {
            smoothedHeadGazeYawDeg_ = targetHeadYawDeg;
            smoothedHeadGazePitchDeg_ = targetHeadPitchDeg;
            smoothedHeadGazeRollDeg_ = targetHeadRollDeg;
            headGazeInitialized_ = true;
            headGazeConverging_ = false;
        } else {
            const float baseTau = std::clamp(controls_.headGazeSmoothingSec, 0.02f, 0.80f);
            // In free-play walking, keep look-ahead head lead crisp (<= 65ms) and unwind quickly
            // as bRoot_ aligns so the head NEVER trails past the turn target and snaps back!
            const bool unwindingFreeLook = freePlayLookAheadGaze &&
                (std::abs(targetHeadYawDeg) < std::abs(smoothedHeadGazeYawDeg_));
            const float tau = freePlayLookAheadGaze
                ? std::min(baseTau, unwindingFreeLook ? 0.038f : 0.065f)
                : baseTau;
            const float alpha = 1.0f - std::exp(-dtSeconds / tau);
            smoothedHeadGazeYawDeg_   += (targetHeadYawDeg   - smoothedHeadGazeYawDeg_)   * alpha;
            smoothedHeadGazePitchDeg_ += (targetHeadPitchDeg - smoothedHeadGazePitchDeg_) * alpha;
            smoothedHeadGazeRollDeg_  += (targetHeadRollDeg  - smoothedHeadGazeRollDeg_)  * alpha;
            const float err =
                std::abs(targetHeadYawDeg - smoothedHeadGazeYawDeg_) +
                std::abs(targetHeadPitchDeg - smoothedHeadGazePitchDeg_) +
                std::abs(targetHeadRollDeg - smoothedHeadGazeRollDeg_);
            headGazeConverging_ = (err > 0.03f);
            if (!headGazeConverging_) {
                smoothedHeadGazeYawDeg_ = targetHeadYawDeg;
                smoothedHeadGazePitchDeg_ = targetHeadPitchDeg;
                smoothedHeadGazeRollDeg_ = targetHeadRollDeg;
            }
        }

        const float totalMag = std::abs(smoothedHeadGazeYawDeg_) + std::abs(smoothedHeadGazePitchDeg_) + std::abs(smoothedHeadGazeRollDeg_);
        if (totalMag > 1e-3f) {
            const int32_t torsoRef = (bSpine2_ >= 0 && static_cast<size_t>(bSpine2_) < n)
                ? bSpine2_
                : ((bSpine1_ >= 0 && static_cast<size_t>(bSpine1_) < n) ? bSpine1_ : bHead_);
            const float4x4 Rtorso = orthonormalize3x3(
                currentWorldMats_[torsoRef] * transpose3x3(orthonormalize3x3(bones_[torsoRef].restWorld)));
            const float3 yawAxisW(0.0f, 1.0f, 0.0f);
            const float3 pitchAxisW = transformVector3x3(Rtorso, float3(1.0f, 0.0f, 0.0f));
            const float3 rollAxisW  = transformVector3x3(Rtorso, float3(0.0f, 0.0f, 1.0f));

            const bool hasNeck = (bNeck_ >= 0 && static_cast<size_t>(bNeck_) < n);
            const bool hasSpine2 = (bSpine2_ >= 0 && static_cast<size_t>(bSpine2_) < n);
            bool solvedByOzzAim = false;

            // M5.2 Child-to-parent ozz::IKAimJob chain (Head -> Neck -> Spine2) with ONE LocalToModelJob pass:
            // Preserves 100% of RaceMenu anatomical limits, deadzone, behind-release, smoothing & M4.5C accents,
            // while keeping Neck/Spine2 natural contrapposto tilt intact via per-joint pole vectors.
            if (controls_.ozzAimIkEnabled && bHead_ >= 0 && static_cast<size_t>(bHead_) < n && ensureOzzIkReady()) {
                const float4x4 RdeltaW =
                    makeRotationAxisAngle(yawAxisW, smoothedHeadGazeYawDeg_ * kDegToRad) *
                    makeRotationAxisAngle(pitchAxisW, -smoothedHeadGazePitchDeg_ * kDegToRad);
                const float3 curHeadFwdMs = normalize(transformVector3x3(
                    orthonormalize3x3(currentWorldMats_[bHead_]), ozzHeadForwardLocal_));
                const float3 eyeOriginMs = transformPoint3x4(currentWorldMats_[bHead_], ozzHeadEyeOffsetLocal_);
                const float3 desiredAimDirMs = normalize(transformVector3x3(RdeltaW, curHeadFwdMs));
                const float3 virtualAimTargetMs = eyeOriginMs + desiredAimDirMs * 2.5f;

                auto jointCurUpMs = [&](int32_t boneIdx, const float3& localUp) -> float3 {
                    const float3 u = transformVector3x3(orthonormalize3x3(currentWorldMats_[boneIdx]), localUp);
                    const float l = length(u);
                    return (l > 1e-5f) ? (u * (1.0f / l)) : float3(0.0f, 1.0f, 0.0f);
                };

                const float wHeadStep = (hasNeck || hasSpine2) ? 0.52f : 1.0f;
                const float wNeckStep = hasSpine2 ? 0.75f : 1.0f; // 0.75 * (1 - 0.52) = 36%, Spine2 takes final 12%
                const float3 headUpPole = normalize(
                    jointCurUpMs(bHead_, ozzHeadUpLocal_) * 0.45f + float3(0.0f, 1.0f, 0.0f) * 0.55f);

                std::array<CharacterOzzAimJointSpec, 3> chain{};
                size_t chainCount = 0u;
                chain[chainCount++] = CharacterOzzAimJointSpec{
                    .rigBoneIdx = bHead_,
                    .weight = wHeadStep,
                    .localUp = ozzHeadUpLocal_,
                    .poleVectorModel = headUpPole,
                    .twistAngleRad = (smoothedHeadGazeRollDeg_ * kDegToRad) / std::max(wHeadStep, 0.25f),
                };
                if (hasNeck) {
                    chain[chainCount++] = CharacterOzzAimJointSpec{
                        .rigBoneIdx = bNeck_,
                        .weight = wNeckStep,
                        .localUp = ozzNeckUpLocal_,
                        .poleVectorModel = jointCurUpMs(bNeck_, ozzNeckUpLocal_),
                        .twistAngleRad = 0.0f,
                    };
                }
                if (hasSpine2) {
                    chain[chainCount++] = CharacterOzzAimJointSpec{
                        .rigBoneIdx = bSpine2_,
                        .weight = 1.0f,
                        .localUp = ozzSpine2UpLocal_,
                        .poleVectorModel = jointCurUpMs(bSpine2_, ozzSpine2UpLocal_),
                        .twistAngleRad = 0.0f,
                    };
                }

                bool aimReached = false;
                if (ozzRuntime_.solveAimIkChain(
                        std::span<const CharacterOzzAimJointSpec>(chain.data(), chainCount),
                        ozzHeadForwardLocal_,
                        ozzHeadEyeOffsetLocal_,
                        virtualAimTargetMs,
                        currentWorldMats_,
                        &aimReached)) {
                    refreshCustomSuffixBones();
                    ozzLastAimIkActive_ = true;
                    ozzLastAimReached_ = aimReached;
                    solvedByOzzAim = true;
                }
            }

            if (!solvedByOzzAim) {
                auto applyLiveWorldDelta = [&](int32_t boneIdx, float yawDeg, float pitchDeg, float rollDeg) {
                    if (boneIdx < 0 || static_cast<size_t>(boneIdx) >= n) { return; }
                    if (std::abs(yawDeg) < 1e-4f && std::abs(pitchDeg) < 1e-4f && std::abs(rollDeg) < 1e-4f) { return; }
                    float4x4 RdeltaW = float4x4::Identity();
                    if (std::abs(yawDeg) > 1e-4f) {
                        RdeltaW = RdeltaW * makeRotationAxisAngle(yawAxisW, yawDeg * kDegToRad);
                    }
                    if (std::abs(pitchDeg) > 1e-4f) {
                        // Right-hand rule around character +X (left): -pitchDeg tilts chin UP toward +Y
                        RdeltaW = RdeltaW * makeRotationAxisAngle(pitchAxisW, -pitchDeg * kDegToRad);
                    }
                    if (std::abs(rollDeg) > 1e-4f) {
                        RdeltaW = RdeltaW * makeRotationAxisAngle(rollAxisW, rollDeg * kDegToRad);
                    }
                    const float4x4 Rcurr = orthonormalize3x3(currentWorldMats_[boneIdx]);
                    const float4x4 RdeltaLocal = transpose3x3(Rcurr) * RdeltaW * Rcurr;
                    if (ozzIkReady) {
                        ozzRuntime_.postMultiplyLocalRotMat3(boneIdx, RdeltaLocal);
                    } else {
                        localMats[boneIdx] = localMats[boneIdx] * RdeltaLocal;
                    }
                };

                // Anatomical recruitment split: upper chest participates subtly (~12%), neck ~36%, head ~52%
                const float wSpine = hasSpine2 ? 0.12f : 0.0f;
                const float wNeck  = hasNeck ? 0.36f : 0.0f;
                const float wHead  = 1.0f - wSpine - wNeck;

                if (hasSpine2) {
                    applyLiveWorldDelta(bSpine2_, smoothedHeadGazeYawDeg_ * wSpine, smoothedHeadGazePitchDeg_ * (wSpine * 0.75f), 0.0f);
                    if (ozzIkReady) { ozzRuntime_.runLocalToModelSubtree(bSpine2_, currentWorldMats_); } else { runFk(); }
                }
                if (hasNeck) {
                    applyLiveWorldDelta(bNeck_, smoothedHeadGazeYawDeg_ * wNeck, smoothedHeadGazePitchDeg_ * wNeck, 0.0f);
                    if (ozzIkReady) { ozzRuntime_.runLocalToModelSubtree(bNeck_, currentWorldMats_); } else { runFk(); }
                }
                if (bHead_ >= 0 && static_cast<size_t>(bHead_) < n) {
                    applyLiveWorldDelta(bHead_, smoothedHeadGazeYawDeg_ * wHead, smoothedHeadGazePitchDeg_ * (1.0f - wSpine * 0.75f - wNeck), smoothedHeadGazeRollDeg_);
                    if (ozzIkReady) { ozzRuntime_.runLocalToModelSubtree(bHead_, currentWorldMats_); } else { runFk(); }
                }
                if (ozzIkReady) {
                    // Propagate turned Spine2/Head into VirtualEye eyeballs & upper-body SMP cloth bones
                    refreshCustomSuffixBones();
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // Stage 4.15: M5.4C Dual-Arm ozz::IKTwoBoneJob, Clavicle Lead, ForearmTwist1/2,
    //             15-Bone Hand Grip, Stage Handrail Sliding Contact & Handheld Props
    // Runs right after Stage 4.1 (Head/Spine2 Gaze) and before Stage 4.2/4.5
    // (Soft-Body & SMP) so torso rotation never dislodges hand contacts and cloth
    // colliders immediately inherit final post-IK arms.
    // ------------------------------------------------------------------------
    {
        const bool armRigReady =
            bLUArm_ >= 0 && bLFArm_ >= 0 && bLHand_ >= 0 &&
            bRUArm_ >= 0 && bRFArm_ >= 0 && bRHand_ >= 0 &&
            static_cast<size_t>(bLHand_) < n && static_cast<size_t>(bRHand_) < n;

        const std::array<int32_t, 2> clavIds   = {bLClav_, bRClav_};
        const std::array<int32_t, 2> uArmIds   = {bLUArm_, bRUArm_};
        const std::array<int32_t, 2> fArmIds   = {bLFArm_, bRFArm_};
        const std::array<int32_t, 2> handIds   = {bLHand_, bRHand_};
        const std::array<int32_t, 2> twist1Ids = {bLFTwist1_, bRFTwist1_};
        const std::array<int32_t, 2> twist2Ids = {bLFTwist2_, bRFTwist2_};

        const bool useOzzArmIk = controls_.ozzTwoBoneIkEnabled && ensureOzzIkReady();

        // Helper: exact right-handed hand world orientation from desired palm normal & finger direction (det = +1)
        auto buildHandRotationFromPalmAndFinger = [&](size_t s, float3 desiredPalmN, float3 desiredFingerD) -> float4x4 {
            float3 wP = (length(desiredPalmN) > 1e-5f) ? normalize(desiredPalmN) : float3(s == 0u ? -1.0f : 1.0f, 0.0f, 0.0f);
            float3 wF = desiredFingerD - wP * dot(desiredFingerD, wP);
            if (length(wF) < 1e-4f) {
                const float3 ref = (std::abs(wP.y) < 0.9f) ? float3(0.0f, 1.0f, 0.0f) : float3(0.0f, 0.0f, 1.0f);
                wF = normalize(cross(ref, wP));
            } else {
                wF = normalize(wF);
            }
            const float3 wB = normalize(cross(wP, wF));

            float3 lP = normalize(ozzHandPalmNormalLocal_[s]);
            float3 lF = ozzHandFingerDirLocal_[s] - lP * dot(ozzHandFingerDirLocal_[s], lP);
            lF = (length(lF) > 1e-4f) ? normalize(lF) : float3(0.0f, -1.0f, 0.0f);
            const float3 lB = normalize(cross(lP, lF));

            const float4x4 W(
                wP.x, wF.x, wB.x, 0.0f,
                wP.y, wF.y, wB.y, 0.0f,
                wP.z, wF.z, wB.z, 0.0f,
                0.0f, 0.0f, 0.0f, 1.0f);
            const float4x4 Lt(
                lP.x, lP.y, lP.z, 0.0f,
                lF.x, lF.y, lF.z, 0.0f,
                lB.x, lB.y, lB.z, 0.0f,
                0.0f, 0.0f, 0.0f, 1.0f);
            return orthonormalize3x3(W * Lt);
        };

        // Helper: exact right-handed hand orientation from desired cylinder/shaft grip axis (= vIndex) & palm normal
        auto buildHandRotationFromIndexAndPalm = [&](size_t s, float3 desiredIndexAxis, float3 desiredPalmN) -> float4x4 {
            const float3 wI = (length(desiredIndexAxis) > 1e-5f) ? normalize(desiredIndexAxis) : float3(0.0f, 1.0f, 0.0f);
            float3 wP = desiredPalmN - wI * dot(desiredPalmN, wI);
            if (length(wP) < 1e-4f) {
                const float3 ref = (std::abs(wI.z) < 0.9f) ? float3(0.0f, 0.0f, 1.0f) : float3(1.0f, 0.0f, 0.0f);
                wP = normalize(cross(wI, ref));
            } else {
                wP = normalize(wP);
            }
            // Match exact rest-hand handedness: Left has pN = cross(vF, vI) => vF = cross(vI, pN); Right has pN = cross(vI, vF) => vF = cross(pN, vI)
            const float3 wF = (s == 0u) ? normalize(cross(wI, wP)) : normalize(cross(wP, wI));
            return buildHandRotationFromPalmAndFinger(s, wP, wF);
        };

        auto palmGripWorldOffsetInHandFrame = [&](size_t s, CharacterHandGripPose grip) -> float3 {
            // Exact hollow center in WORLD meters along Hand's orthonormalized local axes
            // (divided by live Hand bone scale when transformed via currentWorldMats_[hIdx], e.g. 0.8517 on Annie!)
            const float3 lF = ozzHandFingerDirLocal_[s];
            const float3 lP = ozzHandPalmNormalLocal_[s];
            switch (grip) {
            case CharacterHandGripPose::HandrailGlide:
                return lF * 0.044f + lP * 0.015f;
            case CharacterHandGripPose::CylinderGrip:
                return lF * 0.050f + lP * 0.027f;
            case CharacterHandGripPose::PointReach:
                return lF * 0.048f + lP * 0.013f;
            default:
                return ozzHandPalmOffsetLocal_[s];
            }
        };

        auto setBoneLocalRotFromRestDelta = [&](int32_t boneIdx, const float4x4& deltaFromRestLocal, float blendW) {
            if (boneIdx < 0 || static_cast<size_t>(boneIdx) >= n || blendW <= 1e-4f) {
                return;
            }
            const int32_t pIdx = bones_[boneIdx].parent;
            const float4x4 rParent = (pIdx >= 0 && static_cast<size_t>(pIdx) < n)
                ? orthonormalize3x3(currentWorldMats_[pIdx])
                : float4x4::Identity();
            const float4x4 rCurLocal = orthonormalize3x3(transpose3x3(rParent) * orthonormalize3x3(currentWorldMats_[boneIdx]));
            const float4x4 rDesLocal = orthonormalize3x3(orthonormalize3x3(bones_[boneIdx].restLocal) * deltaFromRestLocal);
            const AnimQuat qBlend = animQuatSlerp(animQuatFromMat3(rCurLocal), animQuatFromMat3(rDesLocal), std::clamp(blendW, 0.0f, 1.0f));
            const float4x4 rBlend = animMat4FromTrs(float3(0.0f), qBlend, float3(1.0f));
            const float4x4 dLocal = transpose3x3(rCurLocal) * rBlend;
            if (ozzIkReady) {
                ozzRuntime_.postMultiplyLocalRotMat3(boneIdx, dLocal);
            } else {
                localMats[boneIdx] = localMats[boneIdx] * dLocal;
            }
        };

        auto applyHandGripPose = [&](size_t s, CharacterHandGripPose grip, float weight) {
            const float w = std::clamp(weight, 0.0f, 1.0f);
            if (w <= 1e-4f || grip == CharacterHandGripPose::OpenRelaxed) {
                return;
            }
            // Per-finger [0=Thumb, 1=Index, 2=Middle, 3=Ring, 4=Pinky] x [MCP, PIP, DIP] curl angles in degrees
            // Positive angle rotates around precomputed ozzFingerCurlAxisLocal_ -> curls INWARD toward palm!
            std::array<std::array<float, 3>, 5> deg{};
            if (grip == CharacterHandGripPose::HandrailGlide) {
                deg[0] = {16.0f, 18.0f, 12.0f}; // Thumb gently follows inner rail contour
                deg[1] = {24.0f, 28.0f, 18.0f}; // Index draped gracefully over brass top
                deg[2] = {28.0f, 34.0f, 22.0f}; // Middle cups outer-top curve
                deg[3] = {32.0f, 38.0f, 24.0f}; // Ring softly curled
                deg[4] = {35.0f, 40.0f, 26.0f}; // Pinky naturally relaxed tuck
            } else if (grip == CharacterHandGripPose::CylinderGrip) {
                // Rest hand already has ~42 deg natural curve: +105..120 deg delta wraps snugly around r=11..15mm
                // lantern bail & staff shaft with ZERO over-curl back-of-hand penetration!
                deg[0] = {18.0f, 22.0f, 16.0f}; // Thumb opposes cleanly across top/front of handle
                deg[1] = {34.0f, 44.0f, 26.0f}; // Index wraps snugly around bail / shaft
                deg[2] = {36.0f, 46.0f, 28.0f}; // Middle firm grip
                deg[3] = {38.0f, 48.0f, 30.0f}; // Ring firm grip
                deg[4] = {40.0f, 48.0f, 30.0f}; // Pinky wraps cleanly without crossing palm
            } else if (grip == CharacterHandGripPose::PointReach) {
                deg[0] = {10.0f, 12.0f,  8.0f};
                deg[1] = { 6.0f,  8.0f,  5.0f}; // Index extended gracefully toward target
                deg[2] = {14.0f, 16.0f, 10.0f};
                deg[3] = {20.0f, 22.0f, 14.0f};
                deg[4] = {24.0f, 26.0f, 16.0f};
            }
            for (size_t f = 0u; f < 5u; ++f) {
                for (size_t p = 0u; p < 3u; ++p) {
                    const int32_t fb = armFingerBones_[s][f][p];
                    if (fb < 0 || static_cast<size_t>(fb) >= n) { continue; }
                    const float4x4 dRest = makeRotationAxisAngle(ozzFingerCurlAxisLocal_[s][f][p], deg[f][p] * kDegToRad);
                    setBoneLocalRotFromRestDelta(fb, dRest, w);
                }
            }
            if (ozzIkReady) {
                ozzRuntime_.runLocalToModelSubtree(handIds[s], currentWorldMats_);
            } else {
                runFk();
            }
        };

        auto refreshArmSubtree = [&](int32_t rootBone) {
            if (ozzIkReady) {
                ozzRuntime_.runLocalToModelSubtree(rootBone, currentWorldMats_);
            } else {
                runFk();
            }
        };

        // Compute live torso frame (Spine2 or Root) for ergonomic offsets, collision guard & elbow poles
        const int32_t torsoBone = (bSpine2_ >= 0 && static_cast<size_t>(bSpine2_) < n)
            ? bSpine2_
            : ((bSpine1_ >= 0 && static_cast<size_t>(bSpine1_) < n) ? bSpine1_ : bRoot_);
        const float4x4 rTorsoDelta = (torsoBone >= 0 && static_cast<size_t>(torsoBone) < n)
            ? orthonormalize3x3(currentWorldMats_[torsoBone] * transpose3x3(orthonormalize3x3(bones_[torsoBone].restWorld)))
            : makeRotationAxisAngle(float3(0.0f, 1.0f, 0.0f), rootWorldYawDeg_ * kDegToRad);
        const float3 torsoLeftRig = normalize(transformVector3x3(rTorsoDelta, float3(1.0f, 0.0f, 0.0f)));
        const float3 torsoUpRig   = normalize(transformVector3x3(rTorsoDelta, float3(0.0f, 1.0f, 0.0f)));
        const float3 torsoFwdRig  = normalize(transformVector3x3(rTorsoDelta, float3(0.0f, 0.0f, 1.0f)));
        const float3 spine1PosRig = (bSpine1_ >= 0 && static_cast<size_t>(bSpine1_) < n)
            ? matrixTranslation(currentWorldMats_[bSpine1_]) : float3(0.0f, 1.15f, 0.0f);
        const float3 spine2PosRig = (bSpine2_ >= 0 && static_cast<size_t>(bSpine2_) < n)
            ? matrixTranslation(currentWorldMats_[bSpine2_]) : (spine1PosRig + float3(0.0f, 0.16f, 0.0f));

        // Heading-level horizontal frame (stable for walking carry & handrail side detection)
        const float yawRadLive = (rootMotionActive ? rootWorldYawDeg_ : smHeadingYawDeg_) * kDegToRad;
        const float3 headingFwdRig(std::sin(yawRadLive), 0.0f, std::cos(yawRadLive));
        const float3 headingLeftRig(std::cos(yawRadLive), 0.0f, -std::sin(yawRadLive));

        auto solveArmAndHandIk = [&](
            size_t s,
            float3 targetPalmRig,
            const float4x4& desiredHandRotRig,
            CharacterHandGripPose gripPose,
            float blendW,
            float3 extraPoleBiasRig,
            float3& outLivePalmRig,
            float4x4& outLiveHandMatRig,
            float gripCurlScale = 1.0f) -> bool
        {
            const float w = std::clamp(blendW, 0.0f, 1.0f);
            if (!armRigReady || w <= 1e-4f) {
                outLivePalmRig = matrixTranslation(currentWorldMats_[handIds[s]]);
                outLiveHandMatRig = currentWorldMats_[handIds[s]];
                return false;
            }
            const int32_t clavIdx = clavIds[s];
            const int32_t uIdx    = uArmIds[s];
            const int32_t fIdx    = fArmIds[s];
            const int32_t hIdx    = handIds[s];
            const int32_t tw1Idx  = twist1Ids[s];
            const int32_t tw2Idx  = twist2Ids[s];
            const float sideSign  = (s == 0u) ? 1.0f : -1.0f; // +1 Left (+X), -1 Right (-X)

            // 1. Torso cylinder collision guard: prevent wrist/hand from clipping through ribcage
            const float3 palmOffsetMetric = palmGripWorldOffsetInHandFrame(s, gripPose);
            const float3 handCol0(currentWorldMats_[hIdx].a00, currentWorldMats_[hIdx].a10, currentWorldMats_[hIdx].a20);
            const float handScale = std::clamp(length(handCol0), 0.5f, 1.5f);
            const float3 palmOffsetLocalScaled = palmOffsetMetric * (1.0f / handScale);
            float3 targetWristRig = targetPalmRig - transformVector3x3(desiredHandRotRig, palmOffsetMetric);
            const float3 torsoClosest = closestPointOnSegment(targetWristRig, spine1PosRig - float3(0.0f, 0.14f, 0.0f), spine2PosRig + float3(0.0f, 0.12f, 0.0f));
            const float3 fromTorso = targetWristRig - torsoClosest;
            const float distTorso = length(fromTorso);
            constexpr float kMinTorsoRadiusM = 0.165f;
            if (distTorso < kMinTorsoRadiusM && distTorso > 1e-5f) {
                const float3 pushDir = fromTorso * (1.0f / distTorso);
                const float pushAmt = kMinTorsoRadiusM - distTorso;
                targetWristRig += pushDir * pushAmt;
                targetPalmRig  += pushDir * pushAmt;
            }

            // 2. Anatomical Clavicle Lead (subtle scapulohumeral rhythm when reaching forward/upward/far)
            const float clavLeadW = std::clamp(controls_.armClavicleLeadWeight, 0.0f, 0.65f) * w;
            if (clavLeadW > 1e-4f && clavIdx >= 0 && static_cast<size_t>(clavIdx) < n) {
                const float3 pClav = matrixTranslation(currentWorldMats_[clavIdx]);
                const float3 pShld = matrixTranslation(currentWorldMats_[uIdx]);
                const float3 curDir = pShld - pClav;
                const float3 toTgt  = targetWristRig - pClav;
                const float curLen = length(curDir);
                const float tgtLen = length(toTgt);
                if (curLen > 0.02f && tgtLen > 0.05f) {
                    const float reachRatio = length(targetWristRig - pShld) /
                        std::max(ozzArmUpperLen_[s] + ozzArmLowerLen_[s], 0.25f);
                    // Engage clavicle more as arm extends beyond 68% reach or reaches forward/upward
                    const float reachBoost = std::lerp(0.32f, 1.0f, smoothstep01(0.62f, 1.05f, reachRatio));
                    const float4x4 dFull = makeRotationFromTo(curDir, toTgt);
                    const AnimQuat qFull = animQuatFromMat3(dFull);
                    const float fullAng = 2.0f * std::acos(std::clamp(std::abs(qFull.w), 0.0f, 1.0f));
                    const float maxClavRad = 18.0f * kDegToRad;
                    const float scaledFrac = (fullAng > 1e-4f)
                        ? std::min(clavLeadW * reachBoost, maxClavRad / fullAng)
                        : 0.0f;
                    if (scaledFrac > 1e-4f) {
                        const AnimQuat qClavW = animQuatSlerp(animQuatIdentity(), qFull, scaledFrac);
                        const float4x4 dRClavW = animMat4FromTrs(float3(0.0f), qClavW, float3(1.0f));
                        const float4x4 rClavCur = orthonormalize3x3(currentWorldMats_[clavIdx]);
                        const float4x4 dClavLocal = transpose3x3(rClavCur) * dRClavW * rClavCur;
                        if (ozzIkReady) {
                            ozzRuntime_.postMultiplyLocalRotMat3(clavIdx, dClavLocal);
                        } else {
                            localMats[clavIdx] = localMats[clavIdx] * dClavLocal;
                        }
                        refreshArmSubtree(clavIdx);
                    }
                }
            }

            // 3. Two-Bone Arm IK (ozz::animation::IKTwoBoneJob with soft-limit anti-pop!)
            // Anatomical elbow pole points backward (-torsoFwd), outward (sideSign * torsoLeft), and downward (-torsoUp)
            const float3 elbowPoleRaw =
                torsoLeftRig * (0.58f * sideSign) -
                torsoUpRig   * 0.42f -
                torsoFwdRig  * 0.78f +
                extraPoleBiasRig;
            const float3 elbowPoleRig = (length(elbowPoleRaw) > 1e-4f) ? normalize(elbowPoleRaw) : float3(sideSign, -0.4f, -0.8f);
            bool armReached = false;
            const float armSoften = std::clamp(controls_.armIkSoften, 0.85f, 1.0f);
            if (useOzzArmIk) {
                (void)ozzRuntime_.solveTwoBoneIk(
                    uIdx, fIdx, hIdx,
                    targetWristRig,
                    ozzElbowMidAxisLocal_[s],
                    elbowPoleRig,
                    armSoften,
                    w,
                    0.0f,
                    currentWorldMats_,
                    &armReached);
            } else {
                // Scalar fallback using exact same pole vector
                const float3 A = matrixTranslation(currentWorldMats_[uIdx]);
                const float3 B = matrixTranslation(currentWorldMats_[fIdx]);
                const float3 C = matrixTranslation(currentWorldMats_[hIdx]);
                const float L1 = length(B - A);
                const float L2 = length(C - B);
                const float3 toT = targetWristRig - A;
                const float rawD = length(toT);
                if (L1 > 0.05f && L2 > 0.05f && rawD > 1e-4f) {
                    const float maxD = (L1 + L2) * armSoften;
                    const float d = std::clamp(rawD, std::abs(L1 - L2) + 0.01f, maxD);
                    armReached = (rawD <= maxD + 1e-3f);
                    const float3 u = toT * (1.0f / rawD);
                    const float cosA = std::clamp((L1 * L1 + d * d - L2 * L2) / (2.0f * L1 * d), -1.0f, 1.0f);
                    const float sinA = std::sqrt(std::max(0.0f, 1.0f - cosA * cosA));
                    float3 bn = cross(u, elbowPoleRig);
                    if (length(bn) < 1e-4f) { bn = float3(1.0f, 0.0f, 0.0f); }
                    bn = normalize(bn);
                    float3 inP = normalize(cross(bn, u));
                    if (dot(inP, elbowPoleRig) < 0.0f) { inP = -inP; }
                    const float3 desElbow = A + u * (L1 * cosA) + inP * (L1 * sinA);
                    const float3 desWrist = A + u * d;
                    auto rotAlign = [&](int32_t bi, float3 fDir, float3 tDir) {
                        const float4x4 dFull = makeRotationFromTo(fDir, tDir);
                        const AnimQuat q = animQuatSlerp(animQuatIdentity(), animQuatFromMat3(dFull), w);
                        const float4x4 dR = animMat4FromTrs(float3(0.0f), q, float3(1.0f));
                        const float4x4 rCur = orthonormalize3x3(currentWorldMats_[bi]);
                        localMats[bi] = localMats[bi] * (transpose3x3(rCur) * dR * rCur);
                        refreshArmSubtree(bi);
                    };
                    rotAlign(uIdx, B - A, desElbow - A);
                    rotAlign(fIdx, matrixTranslation(currentWorldMats_[hIdx]) - matrixTranslation(currentWorldMats_[fIdx]),
                        desWrist - matrixTranslation(currentWorldMats_[fIdx]));
                }
            }

            // 4. Wrist Orientation Alignment (smooth slerp from post-IK hand to desiredHandRotRig)
            const float4x4 rHandPre = orthonormalize3x3(currentWorldMats_[hIdx]);
            const AnimQuat qHandTarget = animQuatSlerp(animQuatFromMat3(rHandPre), animQuatFromMat3(desiredHandRotRig), w);
            const float4x4 rHandTarget = animMat4FromTrs(float3(0.0f), qHandTarget, float3(1.0f));
            const float4x4 dHandLocal = transpose3x3(rHandPre) * rHandTarget;
            if (ozzIkReady) {
                ozzRuntime_.postMultiplyLocalRotMat3(hIdx, dHandLocal);
            } else {
                localMats[hIdx] = localMats[hIdx] * dHandLocal;
            }
            refreshArmSubtree(hIdx);

            // 5. Exact ForearmTwist1 (33%) & ForearmTwist2 (67%) Swing-Twist Distribution (Zero Candy-Wrapper!)
            // In XPMSSE, ForearmTwist1, ForearmTwist2, and Hand are ALL siblings directly under CME Forearm!
            const float4x4 rHandRestRelF = orthonormalize3x3(
                transpose3x3(orthonormalize3x3(bones_[fIdx].restWorld)) * orthonormalize3x3(bones_[hIdx].restWorld));
            const float4x4 rHandLiveRelF = orthonormalize3x3(
                transpose3x3(orthonormalize3x3(currentWorldMats_[fIdx])) * orthonormalize3x3(currentWorldMats_[hIdx]));
            const float4x4 rWristDeltaInF = orthonormalize3x3(rHandLiveRelF * transpose3x3(rHandRestRelF));
            const AnimQuat qWristDelta = animQuatFromMat3(rWristDeltaInF);
            const float3 fAxis = normalize(ozzForearmAxisLocal_[s]);
            const float proj = qWristDelta.x * fAxis.x + qWristDelta.y * fAxis.y + qWristDelta.z * fAxis.z;
            float twistRad = 2.0f * std::atan2(proj, qWristDelta.w);
            while (twistRad > kPi) { twistRad -= 2.0f * kPi; }
            while (twistRad < -kPi) { twistRad += 2.0f * kPi; }
            twistRad = std::clamp(twistRad, -125.0f * kDegToRad, 125.0f * kDegToRad);
            armLastTwistDeg_[s] = twistRad * kRadToDeg;

            const float twistDist = std::clamp(controls_.forearmTwistDistribution, 0.0f, 1.0f);
            if (twistDist > 1e-4f) {
                if (tw1Idx >= 0 && static_cast<size_t>(tw1Idx) < n) {
                    setBoneLocalRotFromRestDelta(tw1Idx,
                        makeRotationAxisAngle(ozzFTwist1AxisLocal_[s], twistRad * 0.33f * twistDist), w);
                }
                if (tw2Idx >= 0 && static_cast<size_t>(tw2Idx) < n) {
                    setBoneLocalRotFromRestDelta(tw2Idx,
                        makeRotationAxisAngle(ozzFTwist2AxisLocal_[s], twistRad * 0.67f * twistDist), w);
                }
                refreshArmSubtree(fIdx);
            }

            // 6. 15-Bone Articulated Finger Grip Pose
            applyHandGripPose(s, gripPose, w * std::clamp(gripCurlScale, 0.0f, 1.0f));

            // 7. Record live post-IK palm hollow position & residual contact error (exact scale-compensated!)
            outLiveHandMatRig = currentWorldMats_[hIdx];
            outLivePalmRig = transformPoint3x4(outLiveHandMatRig, palmOffsetLocalScaled);
            armLastReached_[s] = armReached;
            armLastErrMm_[s] = length(outLivePalmRig - targetPalmRig) * 1000.0f;
            return true;
        };

        // Track which arms are claimed this frame & target weights for smooth temporal blending
        std::array<bool, 2> armClaimed{false, false};
        std::array<float, 2> armTargetWeight{0.0f, 0.0f};
        bool showLanternProp = false;
        bool showStaffProp = false;
        float4x4 lanternWorldMat = float4x4::Identity();
        float4x4 staffWorldMat = float4x4::Identity();

        const bool handIkMasterOn = controls_.enabled && controls_.handIkEnabled && armRigReady;
        const bool snapArms = resetHistoryNextFrame_ || dtSeconds <= 1e-5f || controls_.fixedTimeSeconds >= 0.0f;
        const float armAlphaIn  = snapArms ? 1.0f : (1.0f - std::exp(-dtSeconds / 0.11f));
        const float armAlphaOut = snapArms ? 1.0f : (1.0f - std::exp(-dtSeconds / 0.14f));

        auto updateArmWeight = [&](size_t s, float targetW) -> float {
            const float a = (targetW >= armSmoothedWeight_[s]) ? armAlphaIn : armAlphaOut;
            armSmoothedWeight_[s] += (targetW - armSmoothedWeight_[s]) * a;
            if (std::abs(armSmoothedWeight_[s] - targetW) < 1e-3f) {
                armSmoothedWeight_[s] = targetW;
            }
            return armSmoothedWeight_[s];
        };

        if (handIkMasterOn) {
            // ----------------------------------------------------------------
            // Priority 0: M5.5B World Prop Pickup / Carry / Hand-to-Hand Transfer / Placement
            // ----------------------------------------------------------------
            const bool runM55BPropIk = propInteractRequested && !propPedestals_.empty();
            if (runM55BPropIk) {
                auto pedestalLanternMat = [&](int32_t pedIdx) -> float4x4 {
                    const int32_t clamped = std::clamp(pedIdx, 0, static_cast<int32_t>(propPedestals_.size() - 1u));
                    const auto& ped = propPedestals_[static_cast<size_t>(clamped)];
                    // Rotate 90 deg around world Y so horizontal bail bar (Lantern local +X) aligns with World Z,
                    // perpendicular to Annie's +X pedestal approach -> natural zero-twist grasp!
                    return float4x4(
                        0.0f, 0.0f,  1.0f, ped.basePos.x,
                        0.0f, 1.0f,  0.0f, ped.topSurfaceY + 0.288f,
                       -1.0f, 0.0f,  0.0f, ped.basePos.z,
                        0.0f, 0.0f,  0.0f, 1.0f);
                };
                auto evalLanternCarryPosRig = [&](size_t s) -> float3 {
                    const float sideSign = (s == 0u) ? 1.0f : -1.0f;
                    const float3 shldRig = matrixTranslation(currentWorldMats_[uArmIds[s]]);
                    const float walkBob = std::sin(t * 4.4f) * (anyClipDrivenMode ? 0.010f : 0.004f);
                    return shldRig +
                        headingLeftRig * (0.068f * sideSign) +
                        headingFwdRig  * 0.295f +
                        float3(0.0f, -0.250f + walkBob, 0.0f);
                };
                auto evalLanternHandRotRig = [&](size_t s) -> float4x4 {
                    const float sideSign = (s == 0u) ? 1.0f : -1.0f;
                    const float3 desPalmN = normalize(float3(0.0f, -0.90f, 0.0f) - headingLeftRig * (0.34f * sideSign) - headingFwdRig * 0.24f);
                    const float3 desFingerD = normalize(headingFwdRig * 0.92f - headingLeftRig * (0.28f * sideSign) - float3(0.0f, 0.25f, 0.0f));
                    return buildHandRotationFromPalmAndFinger(s, desPalmN, desFingerD);
                };
                auto solveHeldLanternTransform = [&](size_t s, const float3& livePalmRig, const float4x4& liveHandMat, float pendulumScale) {
                    const float3 gripWorldPos = transformPoint3x4(headNodeWorldMatrix_, livePalmRig);
                    if (!propPendulumInitialized_ || dtSeconds <= 1e-5f) {
                        propPrevGripWorldPos_ = gripWorldPos;
                        propPrevGripWorldVel_ = float3(0.0f);
                        propPendulumAnglesRad_ = float2(0.0f, 0.0f);
                        propPendulumVelRad_ = float2(0.0f, 0.0f);
                        propPendulumInitialized_ = true;
                    }
                    if (controls_.propPendulumEnabled && dtSeconds > 1e-5f) {
                        const float dtClamped = std::clamp(dtSeconds, 1.0f / 240.0f, 1.0f / 20.0f);
                        const float3 curVel = (gripWorldPos - propPrevGripWorldPos_) * (1.0f / dtClamped);
                        float3 accel = (curVel - propPrevGripWorldVel_) * (1.0f / dtClamped);
                        const float accelMag = length(accel);
                        if (accelMag > 16.0f) { accel = accel * (16.0f / accelMag); }
                        propPrevGripWorldPos_ = gripWorldPos;
                        propPrevGripWorldVel_ = curVel;

                        constexpr float kG = 9.81f;
                        constexpr float kLeff = 0.22f;
                        constexpr float kOmega0Sq = kG / kLeff;
                        const float omega0 = std::sqrt(kOmega0Sq);
                        const float damp = 2.0f * (0.36f + (1.0f - pendulumScale) * 0.65f) * omega0;
                        const float amp = std::clamp(controls_.propPendulumAmplitude, 0.0f, 2.0f) * pendulumScale;
                        const float ambientSwayX = std::sin(t * 2.15f) * 0.40f * amp;
                        const float ambientSwayZ = std::cos(t * 1.65f + 0.7f) * 0.30f * amp;
                        const float subDt = dtClamped * 0.25f;
                        const float maxAng = 26.0f * kDegToRad;
                        for (int sub = 0; sub < 4; ++sub) {
                            const float alphaPitch = -kOmega0Sq * std::sin(propPendulumAnglesRad_.x)
                                - damp * propPendulumVelRad_.x + (accel.z * amp + ambientSwayZ) / kLeff;
                            const float alphaRoll  = -kOmega0Sq * std::sin(propPendulumAnglesRad_.y)
                                - damp * propPendulumVelRad_.y - (accel.x * amp + ambientSwayX) / kLeff;
                            propPendulumVelRad_.x += alphaPitch * subDt;
                            propPendulumVelRad_.y += alphaRoll * subDt;
                            propPendulumAnglesRad_.x = std::clamp(propPendulumAnglesRad_.x + propPendulumVelRad_.x * subDt, -maxAng, maxAng);
                            propPendulumAnglesRad_.y = std::clamp(propPendulumAnglesRad_.y + propPendulumVelRad_.y * subDt, -maxAng, maxAng);
                        }
                        if (pendulumScale < 0.99f) {
                            propPendulumAnglesRad_ = propPendulumAnglesRad_ * pendulumScale;
                        }
                    } else {
                        propPendulumAnglesRad_ = float2(0.0f, 0.0f);
                        propPendulumVelRad_ = float2(0.0f, 0.0f);
                    }

                    const float4x4 rPend =
                        makeRotationAxisAngle(float3(1.0f, 0.0f, 0.0f), propPendulumAnglesRad_.x) *
                        makeRotationAxisAngle(float3(0.0f, 0.0f, 1.0f), propPendulumAnglesRad_.y);
                    const float3 lanternUpW = normalize(transformVector3x3(rPend, float3(0.0f, 1.0f, 0.0f)));
                    const float3 liveIndexRig = transformVector3x3(orthonormalize3x3(liveHandMat), ozzHandIndexDirLocal_[s]);
                    const float3 liveIndexW = transformVector3x3(orthonormalize3x3(headNodeWorldMatrix_), liveIndexRig);
                    float3 lanternXW = liveIndexW - lanternUpW * dot(liveIndexW, lanternUpW);
                    lanternXW = (length(lanternXW) > 1e-4f) ? normalize(lanternXW) : float3(0.0f, 0.0f, -1.0f);
                    const float3 lanternZW = normalize(cross(lanternXW, lanternUpW));
                    lanternXW = normalize(cross(lanternUpW, lanternZW));
                    lanternWorldMat = float4x4(
                        lanternXW.x, lanternUpW.x, lanternZW.x, gripWorldPos.x,
                        lanternXW.y, lanternUpW.y, lanternZW.y, gripWorldPos.y,
                        lanternXW.z, lanternUpW.z, lanternZW.z, gripWorldPos.z,
                        0.0f,        0.0f,         0.0f,        1.0f);
                    propLastPendulumSwingDeg_ = std::hypot(propPendulumAnglesRad_.x, propPendulumAnglesRad_.y) * kRadToDeg;
                };

                showLanternProp = true;
                propLastAttachedActive_ = (propRestingPedestal_ < 0);
                const float tempo = std::clamp(controls_.propInteractSpeedScale, 0.5f, 2.0f);
                (void)tempo;

                const auto& srcPed = propPedestals_[static_cast<size_t>(std::clamp(propSourcePedestal_, 0, static_cast<int32_t>(propPedestals_.size() - 1u)))];
                const auto& dstPed = propPedestals_[static_cast<size_t>(std::clamp(propDestPedestal_, 0, static_cast<int32_t>(propPedestals_.size() - 1u)))];
                const float3 srcGripRig = transformPoint3x4(headNodeWorldMatrixInv_, float3(srcPed.basePos.x, srcPed.topSurfaceY + 0.288f, srcPed.basePos.z));
                const float3 dstGripRig = transformPoint3x4(headNodeWorldMatrixInv_, float3(dstPed.basePos.x, dstPed.topSurfaceY + 0.288f, dstPed.basePos.z));

                if (propRestingPedestal_ >= 0) {
                    // World-Anchored Lantern on resting pedestal (live Lumen GI glows continuously!)
                    lanternWorldMat = pedestalLanternMat(propRestingPedestal_);
                    const auto& restPed = propPedestals_[static_cast<size_t>(std::clamp(propRestingPedestal_, 0, static_cast<int32_t>(propPedestals_.size() - 1u)))];
                    propLastPlaceErrMm_ = std::abs((matrixTranslation(lanternWorldMat).y - 0.288f) - restPed.topSurfaceY) * 1000.0f;

                    const size_t s = (propCarrySide_ == 0) ? 0u : 1u;
                    const float sideSign = (s == 0u) ? 1.0f : -1.0f;
                    if (propInteractPhase_ == CharacterPropInteractPhase::ReachToSource) {
                        const float u = std::clamp(propInteractPhaseTimeSec_ / 0.52f, 0.0f, 1.0f);
                        const float w = animQuinticSmoothstep(u);
                        armClaimed[s] = true;
                        armSmoothedWeight_[s] = w;
                        float3 liveP(0.0f); float4x4 liveM = float4x4::Identity();
                        if (solveArmAndHandIk(s, srcGripRig, evalLanternHandRotRig(s), CharacterHandGripPose::CylinderGrip, w,
                                headingLeftRig * (0.28f * sideSign) - float3(0.0f, 0.35f, 0.0f), liveP, liveM, 0.14f)) {
                            handIkLastActive_ = true;
                        }
                    } else if (propInteractPhase_ == CharacterPropInteractPhase::GraspClose) {
                        const float u = std::clamp(propInteractPhaseTimeSec_ / 0.22f, 0.0f, 1.0f);
                        const float curl = 0.14f + 0.86f * animQuinticSmoothstep(u);
                        propInteractGripCurl_ = curl;
                        armClaimed[s] = true;
                        armSmoothedWeight_[s] = 1.0f;
                        float3 liveP(0.0f); float4x4 liveM = float4x4::Identity();
                        if (solveArmAndHandIk(s, srcGripRig, evalLanternHandRotRig(s), CharacterHandGripPose::CylinderGrip, 1.0f,
                                headingLeftRig * (0.28f * sideSign) - float3(0.0f, 0.35f, 0.0f), liveP, liveM, curl)) {
                            handIkLastActive_ = true;
                        }
                    } else if (propInteractPhase_ == CharacterPropInteractPhase::ReleaseAtDest) {
                        const float u = std::clamp(propInteractPhaseTimeSec_ / 0.26f, 0.0f, 1.0f);
                        const float curl = 1.0f - 0.90f * animQuinticSmoothstep(u);
                        propInteractGripCurl_ = curl;
                        armClaimed[s] = true;
                        armSmoothedWeight_[s] = 1.0f;
                        const float3 liftOff = float3(0.0f, 0.032f * animQuinticSmoothstep(std::max(0.0f, (u - 0.45f) / 0.55f)), 0.0f);
                        float3 liveP(0.0f); float4x4 liveM = float4x4::Identity();
                        if (solveArmAndHandIk(s, dstGripRig + liftOff, evalLanternHandRotRig(s), CharacterHandGripPose::CylinderGrip, 1.0f,
                                headingLeftRig * (0.28f * sideSign) - float3(0.0f, 0.35f, 0.0f), liveP, liveM, curl)) {
                            handIkLastActive_ = true;
                        }
                    } else if (propInteractPhase_ == CharacterPropInteractPhase::RetractComplete) {
                        const float u = std::clamp(propInteractPhaseTimeSec_ / 0.44f, 0.0f, 1.0f);
                        const float w = 1.0f - animQuinticSmoothstep(u);
                        armClaimed[s] = true;
                        armSmoothedWeight_[s] = w;
                        if (w > 1e-3f) {
                            float3 liveP(0.0f); float4x4 liveM = float4x4::Identity();
                            if (solveArmAndHandIk(s, dstGripRig + float3(0.0f, 0.06f, 0.0f), evalLanternHandRotRig(s),
                                    CharacterHandGripPose::CylinderGrip, w,
                                    headingLeftRig * (0.28f * sideSign) - float3(0.0f, 0.35f, 0.0f), liveP, liveM, 0.08f)) {
                                handIkLastActive_ = true;
                            }
                        }
                    }
                } else {
                    // Hand-Held Lantern (LiftFromSource / CarryTransport / HandTransfer / ApproachDest / AlignToDest / ReachToDest)
                    const size_t s = (propCarrySide_ == 0) ? 0u : 1u;
                    const float sideSign = (s == 0u) ? 1.0f : -1.0f;
                    const float3 carryRig = evalLanternCarryPosRig(s);

                    if (propInteractPhase_ == CharacterPropInteractPhase::LiftFromSource) {
                        const float u = std::clamp(propInteractPhaseTimeSec_ / 0.46f, 0.0f, 1.0f);
                        const float k = animQuinticSmoothstep(u);
                        const float sArch = std::sin(kPi * k);
                        const float clearArch = 0.14f * sArch * sArch;
                        const float3 tgtRig = srcGripRig * (1.0f - k) + carryRig * k + float3(0.0f, clearArch, 0.0f);
                        armClaimed[s] = true;
                        armSmoothedWeight_[s] = 1.0f;
                        float3 liveP(0.0f); float4x4 liveM = float4x4::Identity();
                        if (solveArmAndHandIk(s, tgtRig, evalLanternHandRotRig(s), CharacterHandGripPose::CylinderGrip, 1.0f,
                                headingLeftRig * (0.25f * sideSign) - float3(0.0f, 0.35f, 0.0f), liveP, liveM, 1.0f)) {
                            handIkLastActive_ = true;
                            solveHeldLanternTransform(s, liveP, liveM, smoothstep01(0.15f, 0.85f, u));
                        }
                    } else if (propInteractPhase_ == CharacterPropInteractPhase::HandTransfer) {
                        const size_t fromS = (propTransferFromSide_ == 0) ? 0u : 1u;
                        const size_t toS   = 1u - fromS;
                        const float fromSign = (fromS == 0u) ? 1.0f : -1.0f;
                        const float toSign   = -fromSign;
                        const float u = std::clamp(propInteractPhaseTimeSec_ / 0.86f, 0.0f, 1.0f);

                        // Mid-chest exchange anchor right in front of sternum
                        const float3 chestRig = spine1PosRig + headingFwdRig * 0.275f + float3(0.0f, -0.040f, 0.0f);
                        const float3 fromCarry = evalLanternCarryPosRig(fromS);
                        const float3 toCarry   = evalLanternCarryPosRig(toS);

                        float fromW = 1.0f, toW = 1.0f;
                        float fromCurl = 1.0f, toCurl = 1.0f;
                        float3 fromTgt = chestRig, toTgt = chestRig;
                        const float3 sideSep = headingLeftRig * (0.016f * toSign);

                        if (u < 0.38f) {
                            const float k = animQuinticSmoothstep(u / 0.38f);
                            fromTgt = fromCarry * (1.0f - k) + chestRig * k;
                            toTgt   = chestRig + sideSep + float3(0.0f, -0.03f * (1.0f - k), 0.0f);
                            fromW = 1.0f; toW = k;
                            fromCurl = 1.0f; toCurl = 0.14f;
                        } else if (u < 0.62f) {
                            fromTgt = chestRig;
                            toTgt   = chestRig;
                            fromW = 1.0f; toW = 1.0f;
                            if (u < 0.50f) {
                                const float kc = animQuinticSmoothstep((u - 0.38f) / 0.12f);
                                fromCurl = 1.0f;
                                toCurl   = 0.14f + 0.86f * kc;
                            } else {
                                const float ko = animQuinticSmoothstep((u - 0.50f) / 0.12f);
                                fromCurl = 1.0f - 0.88f * ko;
                                toCurl   = 1.0f;
                            }
                        } else {
                            const float k = animQuinticSmoothstep((u - 0.62f) / 0.38f);
                            toTgt   = chestRig * (1.0f - k) + toCarry * k;
                            fromTgt = chestRig - sideSep * 2.0f;
                            toW = 1.0f; fromW = 1.0f - k;
                            toCurl = 1.0f; fromCurl = 0.10f;
                        }

                        armClaimed[fromS] = true;
                        armClaimed[toS] = true;
                        armSmoothedWeight_[fromS] = fromW;
                        armSmoothedWeight_[toS] = toW;
                        float3 liveFromP(0.0f), liveToP(0.0f);
                        float4x4 liveFromM = float4x4::Identity(), liveToM = float4x4::Identity();
                        const bool okFrom = (fromW > 1e-3f) && solveArmAndHandIk(
                            fromS, fromTgt, evalLanternHandRotRig(fromS), CharacterHandGripPose::CylinderGrip, fromW,
                            headingLeftRig * (0.25f * fromSign) - float3(0.0f, 0.35f, 0.0f), liveFromP, liveFromM, fromCurl);
                        const bool okTo = (toW > 1e-3f) && solveArmAndHandIk(
                            toS, toTgt, evalLanternHandRotRig(toS), CharacterHandGripPose::CylinderGrip, toW,
                            headingLeftRig * (0.25f * toSign) - float3(0.0f, 0.35f, 0.0f), liveToP, liveToM, toCurl);
                        if (okFrom || okTo) {
                            handIkLastActive_ = true;
                            const bool ownerIsTo = (propCarrySide_ == static_cast<int32_t>(toS)) && okTo;
                            if (propHandoffCheckPending_ && okFrom && okTo) {
                                // Measure exact palm-to-palm handoff continuity (invariant to mid-stride walking motion!)
                                propLastHandoffJumpMm_ = length(liveToP - liveFromP) * 1000.0f;
                                propHandoffCheckPending_ = false;
                            }
                            solveHeldLanternTransform(
                                ownerIsTo ? toS : fromS,
                                ownerIsTo ? liveToP : liveFromP,
                                ownerIsTo ? liveToM : liveFromM,
                                0.55f);
                        }
                    } else if (propInteractPhase_ == CharacterPropInteractPhase::ReachToDest) {
                        const float u = std::clamp(propInteractPhaseTimeSec_ / 0.58f, 0.0f, 1.0f);
                        const float k = animQuinticSmoothstep(u);
                        const float sArch = std::sin(kPi * k);
                        const float clearArch = 0.12f * sArch * sArch;
                        const float3 tgtRig = carryRig * (1.0f - k) + dstGripRig * k + float3(0.0f, clearArch, 0.0f);
                        armClaimed[s] = true;
                        armSmoothedWeight_[s] = 1.0f;
                        float3 liveP(0.0f); float4x4 liveM = float4x4::Identity();
                        if (solveArmAndHandIk(s, tgtRig, evalLanternHandRotRig(s), CharacterHandGripPose::CylinderGrip, 1.0f,
                                headingLeftRig * (0.25f * sideSign) - float3(0.0f, 0.35f, 0.0f), liveP, liveM, 1.0f)) {
                            handIkLastActive_ = true;
                            // Smoothly damp pendulum to dead-vertical 0 deg before landing on marble pedestal!
                            const float pendScale = 1.0f - smoothstep01(0.35f, 0.92f, u);
                            solveHeldLanternTransform(s, liveP, liveM, pendScale);
                        }
                    } else {
                        // CarryTransport / ApproachDest / AlignToDest: ergonomic side carry, opposite arm free for brass handrail!
                        armClaimed[s] = true;
                        const float w = updateArmWeight(s, 1.0f);
                        float3 liveP(0.0f); float4x4 liveM = float4x4::Identity();
                        if (solveArmAndHandIk(s, carryRig, evalLanternHandRotRig(s), CharacterHandGripPose::CylinderGrip, w,
                                headingLeftRig * (0.25f * sideSign) - float3(0.0f, 0.35f, 0.0f), liveP, liveM, 1.0f)) {
                            handIkLastActive_ = true;
                            solveHeldLanternTransform(s, liveP, liveM, 1.0f);
                        }
                    }
                }

                // Measure exact zero-snap handoff position continuity across World <-> Hand and Hand <-> Hand switches!
                const float3 curPropW = matrixTranslation(lanternWorldMat);
                if (propHandoffCheckPending_ && propLastWorldPosValid_) {
                    propLastHandoffJumpMm_ = length(curPropW - propHandoffRefPos_) * 1000.0f;
                    propHandoffCheckPending_ = false;
                }
                propLastWorldPos_ = curPropW;
                propLastWorldPosValid_ = true;
            }

            // ----------------------------------------------------------------
            // Priority 1: Handheld Interactive Props (Lantern w/ 2-DOF Pendulum OR Ceremonial Staff)
            // ----------------------------------------------------------------
            const auto propPreset = runM55BPropIk ? CharacterHandheldPropPreset::None : controls_.handheldPropPreset;
            if (propPreset == CharacterHandheldPropPreset::BrassLanternRight ||
                propPreset == CharacterHandheldPropPreset::BrassLanternLeft) {
                const size_t s = (propPreset == CharacterHandheldPropPreset::BrassLanternLeft) ? 0u : 1u;
                const float sideSign = (s == 0u) ? 1.0f : -1.0f;
                armClaimed[s] = true;
                armTargetWeight[s] = 1.0f;
                const float w = updateArmWeight(s, 1.0f);

                // Ergonomic forward lantern carry position (held comfortably ahead & clear of stage handrail
                // so warm amber lantern hangs clearly at thigh-to-waist height and casts Lumen GI onto face & ramp!)
                const float3 shldRig = matrixTranslation(currentWorldMats_[uArmIds[s]]);
                const float walkBob = std::sin(t * 4.4f) * (anyClipDrivenMode ? 0.010f : 0.004f);
                const float3 lanternCarryRig =
                    shldRig +
                    headingLeftRig * (0.062f * sideSign) +
                    headingFwdRig  * 0.295f +
                    float3(0.0f, -0.250f + walkBob, 0.0f);

                // Hand orientation for carrying horizontal bail bar:
                // Palm faces downward-inward, fingers point forward-inward -> vIndex (grip cylinder axis) runs HORIZONTAL SIDEWAYS!
                const float3 desPalmN = normalize(float3(0.0f, -0.90f, 0.0f) - headingLeftRig * (0.34f * sideSign) - headingFwdRig * 0.24f);
                const float3 desFingerD = normalize(headingFwdRig * 0.92f - headingLeftRig * (0.28f * sideSign) - float3(0.0f, 0.25f, 0.0f));
                const float4x4 desHandRot = buildHandRotationFromPalmAndFinger(s, desPalmN, desFingerD);

                float3 livePalmRig(0.0f);
                float4x4 liveHandMat = float4x4::Identity();
                if (solveArmAndHandIk(s, lanternCarryRig, desHandRot, CharacterHandGripPose::CylinderGrip, w,
                        headingLeftRig * (0.25f * sideSign) - float3(0.0f, 0.35f, 0.0f), livePalmRig, liveHandMat)) {
                    handIkLastActive_ = true;
                    propLastAttachedActive_ = true;
                    showLanternProp = true;

                    // 2-DOF damped gravity pendulum around exact bail origin (0,0,0) driven by world grip acceleration!
                    const float3 gripWorldPos = transformPoint3x4(headNodeWorldMatrix_, livePalmRig);
                    if (!propPendulumInitialized_ || dtSeconds <= 1e-5f) {
                        propPrevGripWorldPos_ = gripWorldPos;
                        propPrevGripWorldVel_ = float3(0.0f);
                        propPendulumAnglesRad_ = float2(0.0f, 0.0f);
                        propPendulumVelRad_ = float2(0.0f, 0.0f);
                        propPendulumInitialized_ = true;
                    }
                    if (controls_.propPendulumEnabled && dtSeconds > 1e-5f) {
                        const float dtClamped = std::clamp(dtSeconds, 1.0f / 240.0f, 1.0f / 20.0f);
                        const float3 curVel = (gripWorldPos - propPrevGripWorldPos_) * (1.0f / dtClamped);
                        float3 accel = (curVel - propPrevGripWorldVel_) * (1.0f / dtClamped);
                        const float accelMag = length(accel);
                        if (accelMag > 16.0f) {
                            accel = accel * (16.0f / accelMag);
                        }
                        propPrevGripWorldPos_ = gripWorldPos;
                        propPrevGripWorldVel_ = curVel;

                        constexpr float kG = 9.81f;
                        constexpr float kLeff = 0.22f;
                        constexpr float kOmega0Sq = kG / kLeff; // ~44.6 rad^2/s^2
                        const float omega0 = std::sqrt(kOmega0Sq);
                        const float damp = 2.0f * 0.36f * omega0; // Graceful underdamped brass lantern sway
                        const float amp = std::clamp(controls_.propPendulumAmplitude, 0.0f, 2.0f);
                        // Gentle ambient breeze excitation when moving or standing with wind
                        const float ambientSwayX = std::sin(t * 2.15f) * 0.45f * amp;
                        const float ambientSwayZ = std::cos(t * 1.65f + 0.7f) * 0.35f * amp;

                        // 4 substeps for rock-solid explicit symplectic stability at any framerate
                        const float subDt = dtClamped * 0.25f;
                        const float maxAng = 28.0f * kDegToRad;
                        for (int sub = 0; sub < 4; ++sub) {
                            // Pendulum hanging along -Y: +accel.z pushes bottom backward (-Z) -> +pitch around world X
                            // +accel.x pushes bottom sideways (-X) -> -roll around world Z
                            const float alphaPitch = -kOmega0Sq * std::sin(propPendulumAnglesRad_.x)
                                - damp * propPendulumVelRad_.x + (accel.z * amp + ambientSwayZ) / kLeff;
                            const float alphaRoll  = -kOmega0Sq * std::sin(propPendulumAnglesRad_.y)
                                - damp * propPendulumVelRad_.y - (accel.x * amp + ambientSwayX) / kLeff;
                            propPendulumVelRad_.x += alphaPitch * subDt;
                            propPendulumVelRad_.y += alphaRoll * subDt;
                            propPendulumAnglesRad_.x = std::clamp(propPendulumAnglesRad_.x + propPendulumVelRad_.x * subDt, -maxAng, maxAng);
                            propPendulumAnglesRad_.y = std::clamp(propPendulumAnglesRad_.y + propPendulumVelRad_.y * subDt, -maxAng, maxAng);
                        }
                    } else if (!controls_.propPendulumEnabled) {
                        propPendulumAnglesRad_ = float2(0.0f, 0.0f);
                        propPendulumVelRad_ = float2(0.0f, 0.0f);
                    }

                    // Align Lantern local +X with live hand grip axis (horizontal projection), local +Y with gravity pendulum up!
                    const float4x4 rPend =
                        makeRotationAxisAngle(float3(1.0f, 0.0f, 0.0f), propPendulumAnglesRad_.x) *
                        makeRotationAxisAngle(float3(0.0f, 0.0f, 1.0f), propPendulumAnglesRad_.y);
                    const float3 lanternUpW = normalize(transformVector3x3(rPend, float3(0.0f, 1.0f, 0.0f)));
                    const float3 liveIndexRig = transformVector3x3(orthonormalize3x3(liveHandMat), ozzHandIndexDirLocal_[s]);
                    const float3 liveIndexW = transformVector3x3(orthonormalize3x3(headNodeWorldMatrix_), liveIndexRig);
                    float3 lanternXW = liveIndexW - lanternUpW * dot(liveIndexW, lanternUpW);
                    if (length(lanternXW) < 1e-4f) {
                        lanternXW = float3(1.0f, 0.0f, 0.0f);
                    } else {
                        lanternXW = normalize(lanternXW);
                    }
                    const float3 lanternZW = normalize(cross(lanternXW, lanternUpW));
                    lanternXW = normalize(cross(lanternUpW, lanternZW));
                    lanternWorldMat = float4x4(
                        lanternXW.x, lanternUpW.x, lanternZW.x, gripWorldPos.x,
                        lanternXW.y, lanternUpW.y, lanternZW.y, gripWorldPos.y,
                        lanternXW.z, lanternUpW.z, lanternZW.z, gripWorldPos.z,
                        0.0f,        0.0f,         0.0f,        1.0f);
                    propLastPendulumSwingDeg_ = std::hypot(propPendulumAnglesRad_.x, propPendulumAnglesRad_.y) * kRadToDeg;
                }
            } else if (propPreset == CharacterHandheldPropPreset::CeremonialStaffRight ||
                       propPreset == CharacterHandheldPropPreset::CeremonialStaffTwoHand) {
                const bool twoHanded = (propPreset == CharacterHandheldPropPreset::CeremonialStaffTwoHand) &&
                    controls_.propTwoHandedIkEnabled;
                armClaimed[1] = true;
                armTargetWeight[1] = 1.0f;
                const float wR = updateArmWeight(1u, 1.0f);

                const float3 shldR = matrixTranslation(currentWorldMats_[bRUArm_]);
                const float walkBob = std::sin(t * 4.4f) * (anyClipDrivenMode ? 0.008f : 0.003f);
                float3 staffGripRig(0.0f);
                float3 staffAxisUpRig(0.0f, 1.0f, 0.0f);
                if (twoHanded) {
                    // Graceful diagonal ceremonial hold across chest/waist so Right hand grips primary lower band (Y=0)
                    // and Left hand reaches comfortably across to the upper gold collar (Y=+0.28 m)
                    staffGripRig =
                        spine1PosRig -
                        headingLeftRig * 0.145f +
                        headingFwdRig  * 0.255f +
                        float3(0.0f, -0.055f + walkBob, 0.0f);
                    staffAxisUpRig = normalize(
                        float3(0.0f, 0.88f, 0.0f) +
                        headingLeftRig * 0.44f +
                        headingFwdRig  * 0.14f);
                } else {
                    // Upright single-hand ceremonial carry at Right side, slightly forward & tilted out
                    staffGripRig =
                        shldR -
                        headingLeftRig * 0.115f +
                        headingFwdRig  * 0.235f +
                        float3(0.0f, -0.345f + walkBob, 0.0f);
                    staffAxisUpRig = normalize(
                        float3(0.0f, 0.96f, 0.0f) -
                        headingLeftRig * 0.10f +
                        headingFwdRig  * 0.24f);
                }
                const float3 desPalmNR = normalize(headingLeftRig * 0.86f - headingFwdRig * 0.45f);
                const float4x4 desHandRotR = buildHandRotationFromIndexAndPalm(1u, staffAxisUpRig, desPalmNR);

                float3 livePalmRRig(0.0f);
                float4x4 liveHandMatR = float4x4::Identity();
                if (solveArmAndHandIk(1u, staffGripRig, desHandRotR, CharacterHandGripPose::CylinderGrip, wR,
                        -headingLeftRig * 0.25f - float3(0.0f, 0.25f, 0.0f), livePalmRRig, liveHandMatR)) {
                    handIkLastActive_ = true;
                    propLastAttachedActive_ = true;
                    showStaffProp = true;

                    // Lock Staff origin to live Right palm hollow and align Staff +Y with live Right vIndex axis
                    const float3 liveStaffUpRig = normalize(
                        transformVector3x3(orthonormalize3x3(liveHandMatR), ozzHandIndexDirLocal_[1]));
                    float3 staffFwdRig = headingFwdRig - liveStaffUpRig * dot(headingFwdRig, liveStaffUpRig);
                    staffFwdRig = (length(staffFwdRig) > 1e-4f) ? normalize(staffFwdRig) : float3(0.0f, 0.0f, 1.0f);
                    const float3 staffRightRig = normalize(cross(liveStaffUpRig, staffFwdRig));
                    staffFwdRig = normalize(cross(staffRightRig, liveStaffUpRig));
                    const float4x4 staffRigMat(
                        staffRightRig.x, liveStaffUpRig.x, staffFwdRig.x, livePalmRRig.x,
                        staffRightRig.y, liveStaffUpRig.y, staffFwdRig.y, livePalmRRig.y,
                        staffRightRig.z, liveStaffUpRig.z, staffFwdRig.z, livePalmRRig.z,
                        0.0f,            0.0f,             0.0f,          1.0f);
                    staffWorldMat = headNodeWorldMatrix_ * staffRigMat;

                    // Secondary Left-Arm ozz::IKTwoBoneJob locking onto exact Staff gold collar at local Y = +0.28 m!
                    if (twoHanded) {
                        armClaimed[0] = true;
                        armTargetWeight[0] = 1.0f;
                        const float wL = updateArmWeight(0u, 1.0f);
                        const float3 collarRig = transformPoint3x4(staffRigMat, float3(0.0f, 0.28f, 0.0f));
                        const float3 desPalmNL = normalize(-headingLeftRig * 0.80f - headingFwdRig * 0.56f);
                        const float4x4 desHandRotL = buildHandRotationFromIndexAndPalm(0u, liveStaffUpRig, desPalmNL);
                        float3 livePalmLRig(0.0f);
                        float4x4 liveHandMatL = float4x4::Identity();
                        if (solveArmAndHandIk(0u, collarRig, desHandRotL, CharacterHandGripPose::CylinderGrip, wL,
                                headingLeftRig * 0.25f - float3(0.0f, 0.30f, 0.0f), livePalmLRig, liveHandMatL)) {
                            propLastSecondaryErrMm_ = length(livePalmLRig - collarRig) * 1000.0f;
                        }
                    }
                }
            }

            // ----------------------------------------------------------------
            // Priority 2: Interactive 3D World-Space Reach Target
            // ----------------------------------------------------------------
            if (controls_.worldReachEnabled && controls_.worldReachWeight > 1e-3f) {
                const size_t s = controls_.worldReachRightHand ? 1u : 0u;
                if (!armClaimed[s]) {
                    armClaimed[s] = true;
                    const float targetW = std::clamp(controls_.worldReachWeight, 0.0f, 1.0f);
                    armTargetWeight[s] = targetW;
                    const float w = updateArmWeight(s, targetW);
                    const float sideSign = (s == 0u) ? 1.0f : -1.0f;

                    const float3 reachTargetRig = transformPoint3x4(headNodeWorldMatrixInv_, controls_.worldReachTargetPos);
                    const float3 shldRig = matrixTranslation(currentWorldMats_[uArmIds[s]]);
                    const float3 reachDir = (length(reachTargetRig - shldRig) > 1e-4f)
                        ? normalize(reachTargetRig - shldRig)
                        : headingFwdRig;
                    const float3 desPalmN = normalize(float3(0.0f, -0.78f, 0.0f) - headingLeftRig * (0.48f * sideSign));
                    const float4x4 desHandRot = buildHandRotationFromPalmAndFinger(s, desPalmN, reachDir);

                    float3 livePalmRig(0.0f);
                    float4x4 liveHandMat = float4x4::Identity();
                    if (solveArmAndHandIk(s, reachTargetRig, desHandRot, CharacterHandGripPose::PointReach, w,
                            headingLeftRig * (0.28f * sideSign) - float3(0.0f, 0.45f, 0.0f), livePalmRig, liveHandMat)) {
                        handIkLastActive_ = true;
                    }
                }
            }

            // ----------------------------------------------------------------
            // Priority 3: Automatic Stage Brass Handrail Sliding Contact IK
            // Automatically picks Right Hand (outbound +Z ramp) or Left Hand (return -Z ramp & 5-step stairs),
            // slides smoothly ahead along rail tangent, and coexists seamlessly with opposite-hand Lantern!
            // ----------------------------------------------------------------
            const bool suppressHandrailForTransferDemo =
                runM55BPropIk && controls_.propInteractMode == CharacterPropInteractMode::TransferDemo;
            if (!suppressHandrailForTransferDemo &&
                controls_.handrailContactEnabled && controls_.handrailContactWeight > 1e-3f &&
                hasSceneHandrail_ && !handrailSegments_.empty()) {
                // Check live handrail visibility in scene (respects Editor slot toggle!)
                bool handrailVisible = true;
                if (observedScene_ && !handrailRenderNodes_.empty()) {
                    handrailVisible = false;
                    for (uint32_t rni : handrailRenderNodes_) {
                        if (rni < observedScene_->renderNodes().size() && observedScene_->renderNodes()[rni].visible) {
                            handrailVisible = true;
                            break;
                        }
                    }
                }
                if (handrailVisible) {
                    const float3 spineWorld = transformPoint3x4(headNodeWorldMatrix_, spine2PosRig);
                    // Project Spine2 onto handrail polyline to find closest rail point & tangent
                    float bestDist2 = 1e9f;
                    size_t bestSeg = 0u;
                    float bestT = 0.0f;
                    float3 bestPtW(0.0f);
                    for (size_t si = 0u; si < handrailSegments_.size(); ++si) {
                        const auto& seg = handrailSegments_[si];
                        float st = 0.0f;
                        const float3 cp = closestPointOnSegment(spineWorld, seg.p0, seg.p1, &st);
                        const float d2 = dot(cp - spineWorld, cp - spineWorld);
                        if (d2 < bestDist2) {
                            bestDist2 = d2;
                            bestSeg = si;
                            bestT = st;
                            bestPtW = cp;
                        }
                    }

                    // Determine character side facing the rail (with hysteresis around turnaround!)
                    const float3 bestPtRig = transformPoint3x4(headNodeWorldMatrixInv_, bestPtW);
                    const float3 toRailHoriz = float3(bestPtRig.x - spine2PosRig.x, 0.0f, bestPtRig.z - spine2PosRig.z);
                    const float latLeft = dot(toRailHoriz, headingLeftRig); // + = rail is on Left, - = rail is on Right
                    int32_t chosenSide = -1;
                    if (handrailLockedSide_ == 0 && latLeft > 0.05f) {
                        chosenSide = 0;
                    } else if (handrailLockedSide_ == 1 && latLeft < -0.05f) {
                        chosenSide = 1;
                    } else if (latLeft > 0.14f) {
                        chosenSide = 0;
                    } else if (latLeft < -0.14f) {
                        chosenSide = 1;
                    }

                    if (chosenSide >= 0 && !armClaimed[static_cast<size_t>(chosenSide)]) {
                        const size_t s = static_cast<size_t>(chosenSide);
                        const float sideSign = (s == 0u) ? 1.0f : -1.0f;

                        // Advance target +0.11 m ahead along the rail in character's facing direction (natural gliding reach!)
                        const float3 headingFwdW = normalize(transformVector3x3(orthonormalize3x3(headNodeWorldMatrix_), headingFwdRig));
                        const float3 segDir = handrailSegments_[bestSeg].p1 - handrailSegments_[bestSeg].p0;
                        const float segLen = std::max(length(segDir), 1e-4f);
                        const float3 segTan = segDir * (1.0f / segLen);
                        const float travelSign = (dot(segTan, headingFwdW) >= 0.0f) ? 1.0f : -1.0f;

                        // Walk polyline forward by leadDist = 0.085 m (natural relaxed glide along ramp & stairs!)
                        float remainLead = 0.085f;
                        size_t curSeg = bestSeg;
                        float curT = bestT;
                        float3 leadPtW = bestPtW;
                        float3 leadTanW = segTan * travelSign;
                        float leadRadM = handrailSegments_[curSeg].radiusM;
                        while (remainLead > 1e-4f) {
                            const auto& cs = handrailSegments_[curSeg];
                            const float csLen = std::max(length(cs.p1 - cs.p0), 1e-4f);
                            const float3 csTan = (cs.p1 - cs.p0) * (1.0f / csLen);
                            leadTanW = csTan * travelSign;
                            leadRadM = cs.radiusM;
                            if (travelSign > 0.0f) {
                                const float avail = (1.0f - curT) * csLen;
                                if (remainLead <= avail || curSeg + 1u >= handrailSegments_.size()) {
                                    curT = std::clamp(curT + remainLead / csLen, 0.0f, 1.0f);
                                    leadPtW = cs.p0 + (cs.p1 - cs.p0) * curT;
                                    break;
                                }
                                remainLead -= avail;
                                ++curSeg;
                                curT = 0.0f;
                            } else {
                                const float avail = curT * csLen;
                                if (remainLead <= avail || curSeg == 0u) {
                                    curT = std::clamp(curT - remainLead / csLen, 0.0f, 1.0f);
                                    leadPtW = cs.p0 + (cs.p1 - cs.p0) * curT;
                                    break;
                                }
                                remainLead -= avail;
                                --curSeg;
                                curT = 1.0f;
                            }
                        }

                        // Compute shoulder-to-rail reachability & proximity blend weight
                        const float3 leadPtRig = transformPoint3x4(headNodeWorldMatrixInv_, leadPtW);
                        const float3 leadTanRig = normalize(transformVector3x3(orthonormalize3x3(headNodeWorldMatrixInv_), leadTanW));
                        const float3 railRightRig = normalize(cross(float3(0.0f, 1.0f, 0.0f), leadTanRig));
                        const float3 railUpRig = normalize(cross(leadTanRig, railRightRig));
                        // Contact point right on the top crest of the r=20 mm brass tube (clean palm contact, zero clip!)
                        const float3 targetRailRig =
                            leadPtRig +
                            railUpRig * (leadRadM + 0.007f) -
                            headingLeftRig * (sideSign * 0.003f);

                        const float3 shldRig = matrixTranslation(currentWorldMats_[uArmIds[s]]);
                        const float reachDist = length(targetRailRig - shldRig);
                        const float armMaxReach = ozzArmUpperLen_[s] + ozzArmLowerLen_[s] + 0.055f; // Includes Clavicle lead reach
                        const float horizDist = std::hypot(leadPtRig.x - spine2PosRig.x, leadPtRig.z - spine2PosRig.z);
                        // Physiological handrail gate: only rest palm on rail when body is aligned along the rail
                        // (not facing perpendicular/turning briskly/sprinting), avoiding backward shoulder twist!
                        const float railAlignCos = std::abs(dot(headingFwdW, segTan));
                        const float railAlignW = smoothstep01(0.45f, 0.72f, railAlignCos);
                        const float liveHorizSpd = std::hypot(rootWorldVel_.x, rootWorldVel_.z);
                        const float railCalmW = motionControlActive
                            ? ((1.0f - smoothstep01(1.35f, 2.35f, std::abs(inertialSmoothedYawRateRad_))) *
                               (1.0f - smoothstep01(1.85f, 2.55f, liveHorizSpd)))
                            : 1.0f;
                        const float proxW =
                            smoothstep01(0.14f, 0.24f, std::abs(latLeft)) *
                            (1.0f - smoothstep01(armMaxReach * 0.98f, armMaxReach * 1.18f, reachDist)) *
                            (1.0f - smoothstep01(0.56f, 0.72f, horizDist)) *
                            railAlignW * railCalmW;

                        if (proxW > 0.05f) {
                            handrailLockedSide_ = chosenSide;
                            armClaimed[s] = true;
                            const float targetW = std::clamp(controls_.handrailContactWeight, 0.0f, 1.0f) * proxW;
                            armTargetWeight[s] = targetW;
                            const float w = updateArmWeight(s, targetW);

                            // Smooth target position gently across ramp/stair bends without lag
                            if (!armTargetValid_[s] || snapArms) {
                                armSmoothedTargetRig_[s] = targetRailRig;
                                armTargetValid_[s] = true;
                            } else {
                                const float posAlpha = 1.0f - std::exp(-dtSeconds / 0.045f);
                                armSmoothedTargetRig_[s] += (targetRailRig - armSmoothedTargetRig_[s]) * posAlpha;
                            }

                            // Palm rests gently downward onto top of brass tube, fingers drape forward-outward along rail
                            const float3 desPalmN = normalize(-railUpRig * 0.94f - headingLeftRig * (0.28f * sideSign));
                            const float3 desFingerD = normalize(leadTanRig * 0.86f + headingLeftRig * (0.48f * sideSign));
                            const float4x4 desHandRot = buildHandRotationFromPalmAndFinger(s, desPalmN, desFingerD);

                            float3 livePalmRig(0.0f);
                            float4x4 liveHandMat = float4x4::Identity();
                            if (solveArmAndHandIk(s, armSmoothedTargetRig_[s], desHandRot, CharacterHandGripPose::HandrailGlide, w,
                                    headingLeftRig * (0.35f * sideSign) - float3(0.0f, 0.45f, 0.0f), livePalmRig, liveHandMat)) {
                                handIkLastActive_ = true;
                                handrailLastActive_ = (w > 0.15f);
                                handrailLastSide_ = chosenSide;
                            }
                        } else {
                            handrailLockedSide_ = -1;
                        }
                    } else if (chosenSide < 0) {
                        handrailLockedSide_ = -1;
                    }
                }
            } else {
                handrailLockedSide_ = -1;
            }
        } else {
            handrailLockedSide_ = -1;
        }

        // Smoothly decay any unclaimed arm weights toward 0 so release is C1 continuous
        for (size_t s = 0u; s < 2u; ++s) {
            if (!armClaimed[s]) {
                (void)updateArmWeight(s, 0.0f);
                if (armSmoothedWeight_[s] <= 1e-3f) {
                    armTargetValid_[s] = false;
                }
            }
        }

        if (!showLanternProp) {
            propPendulumInitialized_ = false;
            propPendulumAnglesRad_ = float2(0.0f, 0.0f);
            propPendulumVelRad_ = float2(0.0f, 0.0f);
        }
        // Propagate final post-IK upper-body poses to custom outfit SMP suffix bones
        if (handIkLastActive_ && ozzIkReady) {
            refreshCustomSuffixBones();
        }

        // Update dynamic rigid prop GPU transforms & visibility (exact previousWorldMatrix for DLSS MV!)
        auto updatePropNodes = [&](std::vector<DynamicPropNodeRecord>& nodes, bool show, const float4x4& worldMat) {
            for (auto& rec : nodes) {
                const bool wasVis = rec.currVisible;
                if (show) {
                    if (!rec.hasPrev || !wasVis || resetHistoryNextFrame_) {
                        rec.prevWorldMatrix = worldMat;
                    } else {
                        rec.prevWorldMatrix = rec.currWorldMatrix;
                    }
                    rec.currWorldMatrix = worldMat;
                    rec.currVisible = true;
                    rec.hasPrev = true;
                } else {
                    rec.currWorldMatrix = rec.authoredWorldMatrix;
                    rec.prevWorldMatrix = rec.authoredWorldMatrix;
                    rec.currVisible = false;
                    rec.hasPrev = false;
                }
            }
        };
        if (!propLanternNodes_.empty()) {
            updatePropNodes(propLanternNodes_, showLanternProp, lanternWorldMat);
            propGpuOverridesActive_ = true;
        }
        if (!propStaffNodes_.empty()) {
            updatePropNodes(propStaffNodes_, showStaffProp, staffWorldMat);
            propGpuOverridesActive_ = true;
        }
    }

    // ------------------------------------------------------------------------
    // Stage 4.2: M2.4 CBBE 3BA Controlled Damped Soft-Body Inertial Springs
    // ------------------------------------------------------------------------
    if (softBodyActive) {
        stepSoftBodyPhysics(dtSeconds, breathPhase);
    } else if (hasSoftBodyBones()) {
        softBodyResetPending_ = true;
    }

    // ------------------------------------------------------------------------
    // Stage 4.5: M2.3 Custom Outfit SMP Secondary Dynamics & Body Collision
    // ------------------------------------------------------------------------
    if (smpActive) {
        stepSmpPhysics(dtSeconds, smpSimTimeSeconds_);
    } else if (hasSmpPhysicsBodies()) {
        // Keep SMP state cleanly synced to kinematic pose when paused/disabled so re-enabling never pops
        smpResetPending_ = true;
    }

    // ------------------------------------------------------------------------
    // Stage 4.8: M3.1/M4.2/M4.4 Facial Vitality, Eye-Lid Coupling, Micro-Breath Lip Parting & OpenRigLogic
    // ------------------------------------------------------------------------
    lastEvalEyeYawDeg_ = 0.0f;
    lastEvalEyePitchDeg_ = 0.0f;
    lastEvalBreathLipParting_ = 0.0f;
    lastEvalBlinkW_ = 0.0f;
    lastEvalLookDownW_ = 0.0f;
    lastEvalEmotionBlush_ = 0.0f;
    if (facialActive) {
        float yawL = 0.0f, pitchL = 0.0f;
        float yawR = 0.0f, pitchR = 0.0f;
        if (hasEyeRig() && static_cast<size_t>(bEyeL_) < n && static_cast<size_t>(bEyeR_) < n) {
            float3 targetChar(0.0f, 1.60f, 1.20f);
            if (trackCamera) {
                targetChar = transformPoint3x4(headNodeWorldMatrixInv_, gazeCameraWorldPos_);
            }
            auto computeEyeAngles = [&](int32_t eyeIdx, float& outYawDeg, float& outPitchDeg) {
                float yawDeg = 0.0f;
                float pitchDeg = 0.0f;
                if (controls_.eyeGazeMode == CharacterEyeGazeMode::Manual) {
                    yawDeg = std::clamp(controls_.eyeManualYawDeg, -16.0f, 16.0f);
                    pitchDeg = std::clamp(controls_.eyeManualPitchDeg, -11.0f, 11.0f);
                } else if (trackCamera) {
                    const float3 eyeOrigin = matrixTranslation(currentWorldMats_[eyeIdx]);
                    const float4x4 Rbase = orthonormalize3x3(currentWorldMats_[eyeIdx]);
                    const float3 toTarget = targetChar - eyeOrigin;
                    const float dist = length(toTarget);
                    if (dist > 0.04f) {
                        const float4 d4 = transpose3x3(Rbase) * float4(toTarget.x, toTarget.y, toTarget.z, 0.0f);
                        const float3 d(d4.x, d4.y, d4.z);
                        if (d.z > 0.01f) {
                            const float rawYaw = std::atan2(d.x, d.z) * kRadToDeg;
                            const float rawPitch = std::atan2(d.y, std::hypot(d.x, d.z)) * kRadToDeg;
                            const float cosA = std::clamp(d.z / dist, -1.0f, 1.0f);
                            const float totalDeg = std::acos(cosA) * kRadToDeg;
                            const float behindFade = 1.0f - smoothstep01(55.0f, 95.0f, totalDeg);
                            yawDeg = std::clamp(rawYaw * behindFade, -15.0f, 15.0f);
                            pitchDeg = std::clamp(rawPitch * behindFade, -11.0f, 11.0f);
                        }
                    }
                }
                const float perfGazeYaw = (perfSample.active && controls_.facialPerformanceHeadGazeAccents)
                    ? perfSample.gazeYawOffsetDeg : 0.0f;
                const float perfGazePitch = (perfSample.active && controls_.facialPerformanceHeadGazeAccents)
                    ? perfSample.gazePitchOffsetDeg : 0.0f;
                // When an acting cue intentionally looks shyly/pensively away or downward,
                // smoothly release camera eye-lock instead of fighting it into an upward stare.
                const float avertMag = std::hypot(perfGazeYaw, std::max(0.0f, -perfGazePitch));
                const float gazeAversion = std::clamp(avertMag / 8.5f, 0.0f, 0.90f);
                const float baseYaw = yawDeg * (1.0f - gazeAversion);
                const float basePitch = pitchDeg * (1.0f - gazeAversion);
                outYawDeg = std::clamp(baseYaw + saccYawDeg + perfGazeYaw, -16.0f, 16.0f);
                outPitchDeg = std::clamp(basePitch + saccPitchDeg + perfGazePitch, -11.0f, 11.0f);
            };
            computeEyeAngles(bEyeL_, yawL, pitchL);
            computeEyeAngles(bEyeR_, yawR, pitchR);
        }
        const float avgEyeYawDeg = 0.5f * (yawL + yawR);
        const float avgEyePitchDeg = 0.5f * (pitchL + pitchR);
        lastEvalEyeYawDeg_ = avgEyeYawDeg;
        lastEvalEyePitchDeg_ = avgEyePitchDeg;

        const float blinkW = std::clamp(proceduralBlinkFrac * controls_.blinkClosurePeak, 0.0f, 1.15f);
        const float gazeFollow = std::clamp(controls_.eyelidGazeFollowStrength, 0.0f, 1.5f);
        const float yawCouple = std::clamp(controls_.eyelidYawCouplingStrength, 0.0f, 1.5f);
        const float browLift = std::clamp(controls_.gazeBrowLiftStrength, 0.0f, 1.5f);

        // Compute M4.4 physiological eyelid & brow coupling deltas from per-eye gaze angles:
        //  - Looking down: LookDown + per-eye upper-lid drape (prevents exposed upper sclera strip)
        //  - Looking up:   LookUp + synergistic frontalis brow lift assist (also awakens subtle M4.3 forehead creases!)
        //  - Side glances: asymmetric outer-canthus (abducting eye) lower-lid squint + gentle upper-lid contour
        float coupleLookUp = 0.0f;
        float coupleLookDown = 0.0f;
        float coupleBlinkL = 0.0f;
        float coupleBlinkR = 0.0f;
        float coupleSquintL = 0.0f;
        float coupleSquintR = 0.0f;
        float coupleBrowUpL = 0.0f;
        float coupleBrowUpR = 0.0f;

        if (gazeFollow > 1e-4f) {
            if (avgEyePitchDeg > 0.20f) {
                const float upNorm = std::clamp(avgEyePitchDeg / 11.0f, 0.0f, 1.0f);
                coupleLookUp = 0.85f * upNorm * gazeFollow;
                if (browLift > 1e-4f) {
                    const float lift = 0.30f * std::pow(upNorm, 1.25f) * browLift;
                    coupleBrowUpL += lift;
                    coupleBrowUpR += lift;
                }
            } else if (avgEyePitchDeg < -0.20f) {
                const float downNorm = std::clamp(-avgEyePitchDeg / 11.0f, 0.0f, 1.0f);
                const float downL = std::clamp(-pitchL / 11.0f, 0.0f, 1.0f);
                const float downR = std::clamp(-pitchR / 11.0f, 0.0f, 1.0f);
                coupleLookDown = 0.92f * downNorm * gazeFollow;
                coupleBlinkL += 0.24f * std::pow(downL, 1.15f) * gazeFollow;
                coupleBlinkR += 0.24f * std::pow(downR, 1.15f) * gazeFollow;
            }
        }
        if (yawCouple > 1e-4f) {
            // Left eye (+yawL = abducting outer left canthus, -yawL = adducting inner medial canthus)
            if (yawL > 1.5f) {
                const float abdL = std::clamp((yawL - 1.5f) / 14.5f, 0.0f, 1.0f);
                coupleSquintL += 0.16f * abdL * yawCouple;
                coupleBlinkL  += 0.06f * abdL * yawCouple;
            } else if (yawL < -1.5f) {
                const float addL = std::clamp((-yawL - 1.5f) / 14.5f, 0.0f, 1.0f);
                coupleSquintL += 0.06f * addL * yawCouple;
            }
            // Right eye (-yawR = abducting outer right canthus, +yawR = adducting inner medial canthus)
            if (yawR < -1.5f) {
                const float abdR = std::clamp((-yawR - 1.5f) / 14.5f, 0.0f, 1.0f);
                coupleSquintR += 0.16f * abdR * yawCouple;
                coupleBlinkR  += 0.06f * abdR * yawCouple;
            } else if (yawR > 1.5f) {
                const float addR = std::clamp((yawR - 1.5f) / 14.5f, 0.0f, 1.0f);
                coupleSquintR += 0.06f * addR * yawCouple;
            }
        }

        if (rigLogicActive) {
            // Unified OpenRigLogic DNA path:
            //   GUI -> Raw ConditionalTable + Face Morph Sliders + Blink + Gaze + M4.4 Coupling + Micro-Breath Lip
            //   -> PSDNet (anti-clipping/antagonism) -> BPCM Joint Matrix + BlendShapes + AnimatedMaps
            bool hasGuiInput = false;
            for (float gv : rigLogicGuiValues_) {
                if (std::abs(gv) > 1e-6f) {
                    hasGuiInput = true;
                    break;
                }
            }
            if (hasGuiInput) {
                rigLogicEvaluator_.resetGuiControls();
                for (uint16_t gi = 0u; gi < rigLogicGuiValues_.size(); ++gi) {
                    if (std::abs(rigLogicGuiValues_[gi]) > 1e-6f) {
                        rigLogicEvaluator_.setGuiControl(gi, rigLogicGuiValues_[gi]);
                    }
                }
                rigLogicEvaluator_.mapGuiToRaw();
            } else {
                rigLogicEvaluator_.resetRawControls();
            }

            auto readRaw = [&](int32_t rawIdx) -> float {
                return (rawIdx >= 0) ? rigLogicEvaluator_.getRawControl(static_cast<uint16_t>(rawIdx)) : 0.0f;
            };
            auto layerRawMax = [&](int32_t rawIdx, float val) {
                if (rawIdx >= 0 && val > 1e-6f) {
                    const uint16_t ri = static_cast<uint16_t>(rawIdx);
                    const float prev = rigLogicEvaluator_.getRawControl(ri);
                    rigLogicEvaluator_.setRawControl(ri, std::clamp(std::max(prev, val), 0.0f, 1.2f));
                }
            };
            auto layerRawAdd = [&](int32_t rawIdx, float addVal, float maxCap = 1.2f) {
                if (rawIdx >= 0 && addVal > 1e-6f) {
                    const uint16_t ri = static_cast<uint16_t>(rawIdx);
                    const float prev = rigLogicEvaluator_.getRawControl(ri);
                    rigLogicEvaluator_.setRawControl(ri, std::clamp(prev + addVal, 0.0f, maxCap));
                }
            };

            // Layer curated Face morph sliders / expression presets onto DNA Raw controls
            for (const auto& [sliderIdx, rawIdx] : faceSliderToDnaRaw_) {
                if (sliderIdx < morphWeights_.size() && morphWeights_[sliderIdx] > 1e-6f) {
                    layerRawMax(static_cast<int32_t>(rawIdx), morphWeights_[sliderIdx]);
                }
            }

            // M4.5C Layer continuous multi-segment facial performance emotions, brows, expressive blinks/winks & DNA visemes
            if (perfSample.active) {
                layerRawMax(dnaRawMoodHappy_,     perfSample.moodHappy);
                layerRawMax(dnaRawDialogueHappy_, perfSample.dialogueHappy);
                layerRawMax(dnaRawMoodSurprise_,  perfSample.moodSurprise);
                layerRawMax(dnaRawMoodSad_,       perfSample.moodSad);
                layerRawMax(dnaRawMoodPuzzled_,   perfSample.moodPuzzled);
                layerRawMax(dnaRawMoodFear_,      perfSample.moodFear);
                layerRawMax(dnaRawMoodAnger_,     perfSample.moodAnger);
                layerRawMax(dnaRawSquintL_,       perfSample.squintL);
                layerRawMax(dnaRawSquintR_,       perfSample.squintR);
                layerRawMax(dnaRawBrowUpL_,       perfSample.browUpL);
                layerRawMax(dnaRawBrowUpR_,       perfSample.browUpR);
                layerRawMax(dnaRawBrowDownL_,     perfSample.browDownL);
                layerRawMax(dnaRawBrowDownR_,     perfSample.browDownR);
                layerRawMax(dnaRawBrowInL_,       perfSample.browInL);
                layerRawMax(dnaRawBrowInR_,       perfSample.browInR);
                layerRawMax(dnaRawBlinkL_,        perfSample.blinkL);
                layerRawMax(dnaRawBlinkR_,        perfSample.blinkR);
                layerRawMax(dnaRawAah_,           perfSample.vAah);
                layerRawMax(dnaRawBigAah_,        perfSample.vBigAah);
                layerRawMax(dnaRawOh_,            perfSample.vOh);
                layerRawMax(dnaRawEee_,           perfSample.vEee);
                layerRawMax(dnaRawOohQ_,          perfSample.vOohQ);
            }

            // Layer M4.4 physiological eyelid, canthus squint, and upward brow-lift coupling
            // (applied before procedural blink max; OpenRigLogic PSD_Blink_LookDown/Up/Squint prevents over-closure!)
            layerRawAdd(dnaRawLookUp_,   coupleLookUp);
            layerRawAdd(dnaRawLookDown_, coupleLookDown);
            layerRawAdd(dnaRawBlinkL_,   coupleBlinkL, 0.92f);
            layerRawAdd(dnaRawBlinkR_,   coupleBlinkR, 0.92f);
            layerRawAdd(dnaRawSquintL_,  coupleSquintL);
            layerRawAdd(dnaRawSquintR_,  coupleSquintR);
            layerRawAdd(dnaRawBrowUpL_,  coupleBrowUpL);
            layerRawAdd(dnaRawBrowUpR_,  coupleBrowUpR);

            // Layer procedural/override blink
            layerRawMax(dnaRawBlinkL_, blinkW);
            layerRawMax(dnaRawBlinkR_, blinkW);

            // Layer M4.4 micro-breathing lip parting (expression-aware gated, PSD-harmonized with MoodHappy)
            if (breathLipApplied && breathLipEnv > 1e-4f) {
                const float alreadyOpen = std::max({
                    readRaw(dnaRawAah_),
                    readRaw(dnaRawBigAah_),
                    readRaw(dnaRawOh_),
                    0.50f * readRaw(dnaRawMoodSurprise_),
                    0.50f * readRaw(dnaRawMoodFear_),
                });
                const float clenched = readRaw(dnaRawMoodAnger_);
                const float exprGate =
                    (1.0f - smoothstep01(0.12f, 0.45f, alreadyOpen)) *
                    (1.0f - smoothstep01(0.25f, 0.75f, clenched));
                const float speechGate = perfSample.active
                    ? (1.0f - smoothstep01(0.05f, 0.28f, perfSample.speechEnvelope))
                    : 1.0f;
                const float effLip = breathLipEnv * exprGate * speechGate;
                if (effLip > 1e-4f) {
                    layerRawAdd(dnaRawAah_, 0.16f * effLip);
                    layerRawAdd(dnaRawOh_,  0.065f * effLip);
                    lastEvalBreathLipParting_ = effLip;
                }
            }

            // Feed per-eye gaze into DNA Raw gaze controls (driven through BPCM Joint Matrix + blink PSD)
            if (yawL > 1e-4f)  { layerRawMax(dnaRawEyeLeftL_,  std::clamp( yawL / 16.0f, 0.0f, 1.0f)); }
            if (yawL < -1e-4f) { layerRawMax(dnaRawEyeRightL_, std::clamp(-yawL / 16.0f, 0.0f, 1.0f)); }
            if (pitchL > 1e-4f)  { layerRawMax(dnaRawEyeUpL_,   std::clamp( pitchL / 11.0f, 0.0f, 1.0f)); }
            if (pitchL < -1e-4f) { layerRawMax(dnaRawEyeDownL_, std::clamp(-pitchL / 11.0f, 0.0f, 1.0f)); }
            if (yawR > 1e-4f)  { layerRawMax(dnaRawEyeLeftR_,  std::clamp( yawR / 16.0f, 0.0f, 1.0f)); }
            if (yawR < -1e-4f) { layerRawMax(dnaRawEyeRightR_, std::clamp(-yawR / 16.0f, 0.0f, 1.0f)); }
            if (pitchR > 1e-4f)  { layerRawMax(dnaRawEyeUpR_,   std::clamp( pitchR / 11.0f, 0.0f, 1.0f)); }
            if (pitchR < -1e-4f) { layerRawMax(dnaRawEyeDownR_, std::clamp(-pitchR / 11.0f, 0.0f, 1.0f)); }

            // Record M4.5A live Blink/LookDown upper-lid occlusion & emotional cheek blush signals
            lastEvalBlinkW_ = std::max(readRaw(dnaRawBlinkL_), readRaw(dnaRawBlinkR_));
            lastEvalLookDownW_ = readRaw(dnaRawLookDown_);
            lastEvalEmotionBlush_ = std::clamp(
                0.55f * readRaw(dnaRawMoodHappy_) +
                0.30f * readRaw(dnaRawDialogueHappy_) +
                0.35f * readRaw(dnaRawMoodSurprise_) +
                0.25f * readRaw(dnaRawMoodFear_),
                0.0f, 1.0f);

            // Execute OpenRigLogic SIMD evaluation (PSD + BPCM Joints + BlendShapes + AnimatedMaps)
            rigLogicEvaluator_.evaluate();

            // Apply evaluated Joint deltas (e.g. __Metallic_EyeL/R rotations + any MetaHuman facial bones)
            for (const auto& jOut : rigLogicEvaluator_.jointOutputs()) {
                if (jOut.boundBoneIndex < 0 || static_cast<size_t>(jOut.boundBoneIndex) >= n) {
                    continue;
                }
                const float mag =
                    std::abs(jOut.tx) + std::abs(jOut.ty) + std::abs(jOut.tz) +
                    std::abs(jOut.rxDeg) + std::abs(jOut.ryDeg) + std::abs(jOut.rzDeg);
                if (mag <= 1e-4f) {
                    continue;
                }
                float4x4 deltaM = float4x4::Identity();
                if (std::abs(jOut.rzDeg) > 1e-4f) {
                    deltaM = deltaM * makeRotationAxisAngle(float3(0.0f, 0.0f, 1.0f), jOut.rzDeg * kDegToRad);
                }
                if (std::abs(jOut.ryDeg) > 1e-4f) {
                    deltaM = deltaM * makeRotationAxisAngle(float3(0.0f, 1.0f, 0.0f), jOut.ryDeg * kDegToRad);
                }
                if (std::abs(jOut.rxDeg) > 1e-4f) {
                    deltaM = deltaM * makeRotationAxisAngle(float3(1.0f, 0.0f, 0.0f), jOut.rxDeg * kDegToRad);
                }
                if (std::abs(jOut.tx) > 1e-6f || std::abs(jOut.ty) > 1e-6f || std::abs(jOut.tz) > 1e-6f) {
                    deltaM = setMatrixTranslation(deltaM, float3(jOut.tx, jOut.ty, jOut.tz));
                }
                currentWorldMats_[jOut.boundBoneIndex] = currentWorldMats_[jOut.boundBoneIndex] * deltaM;
            }

            // Write evaluated & PSD-corrected BlendShape weights into effectiveMorphWeights_
            const auto& bsBindings = rigLogicEvaluator_.blendShapeBindings();
            const auto bsWeights = rigLogicEvaluator_.evaluatedBlendShapeWeights();
            const size_t bsCount = std::min(bsBindings.size(), bsWeights.size());
            for (size_t bi = 0u; bi < bsCount; ++bi) {
                const int32_t sIdx = bsBindings[bi].boundMorphSliderIndex;
                if (sIdx >= 0 && static_cast<size_t>(sIdx) < effectiveMorphWeights_.size()) {
                    effectiveMorphWeights_[sIdx] = std::clamp(bsWeights[bi], 0.0f, 1.2f);
                }
            }
            // M4.5C Layer 6 extended speech visemes (BMP/FV/Eh/ChJSh/Th/W) + bilabial lip-closure suppression
            if (perfSample.active && controls_.facialPerformanceSpeechEnabled) {
                auto layerExtViseme = [&](int32_t sIdx, float val) {
                    if (sIdx >= 0 && static_cast<size_t>(sIdx) < effectiveMorphWeights_.size() && val > 1e-5f) {
                        effectiveMorphWeights_[sIdx] = std::clamp(std::max(effectiveMorphWeights_[sIdx], val), 0.0f, 1.15f);
                    }
                };
                layerExtViseme(mBMP_,   perfSample.vBMP);
                layerExtViseme(mFV_,    perfSample.vFV);
                layerExtViseme(mEh_,    perfSample.vEh);
                layerExtViseme(mChJSh_, perfSample.vChJSh);
                layerExtViseme(mTh_,    perfSample.vTh);
                layerExtViseme(mW_,     perfSample.vW);
                if (perfSample.vBMP > 1e-4f) {
                    const float sup = 1.0f - std::clamp(perfSample.vBMP * 0.85f, 0.0f, 0.85f);
                    auto scaleOpen = [&](int32_t sIdx) {
                        if (sIdx >= 0 && static_cast<size_t>(sIdx) < effectiveMorphWeights_.size()) {
                            effectiveMorphWeights_[sIdx] *= sup;
                        }
                    };
                    scaleOpen(mAah_);
                    scaleOpen(mBigAah_);
                    scaleOpen(mOh_);
                }
            }
        } else {
            // Legacy M3.1 direct linear facial path (preserved for A/B comparison and DNA-less rigs)
            auto applyEyeMatrix = [&](int32_t eyeIdx, float yawDeg, float pitchDeg) {
                if (eyeIdx >= 0 && static_cast<size_t>(eyeIdx) < n &&
                    (std::abs(yawDeg) > 1e-4f || std::abs(pitchDeg) > 1e-4f)) {
                    const float4x4 Rgaze =
                        makeRotationAxisAngle(float3(0.0f, 1.0f, 0.0f), yawDeg * kDegToRad) *
                        makeRotationAxisAngle(float3(1.0f, 0.0f, 0.0f), -pitchDeg * kDegToRad);
                    currentWorldMats_[eyeIdx] = currentWorldMats_[eyeIdx] * Rgaze;
                }
            };
            applyEyeMatrix(bEyeL_, yawL, pitchL);
            applyEyeMatrix(bEyeR_, yawR, pitchR);

            auto readMorph = [&](int32_t idx) -> float {
                return (idx >= 0 && static_cast<size_t>(idx) < effectiveMorphWeights_.size()) ? effectiveMorphWeights_[idx] : 0.0f;
            };
            auto addMorph = [&](int32_t idx, float delta, float cap = 1.2f) {
                if (idx >= 0 && static_cast<size_t>(idx) < effectiveMorphWeights_.size() && delta > 1e-6f) {
                    effectiveMorphWeights_[idx] = std::clamp(effectiveMorphWeights_[idx] + delta, 0.0f, cap);
                }
            };
            auto maxMorph = [&](int32_t idx, float val, float cap = 1.2f) {
                if (idx >= 0 && static_cast<size_t>(idx) < effectiveMorphWeights_.size() && val > 1e-6f) {
                    effectiveMorphWeights_[idx] = std::clamp(std::max(effectiveMorphWeights_[idx], val), 0.0f, cap);
                }
            };
            if (perfSample.active) {
                maxMorph(mMoodHappy_,     perfSample.moodHappy);
                maxMorph(mDialogueHappy_, perfSample.dialogueHappy);
                maxMorph(mMoodSurprise_,  perfSample.moodSurprise);
                maxMorph(mMoodSad_,       perfSample.moodSad);
                maxMorph(mMoodPuzzled_,   perfSample.moodPuzzled);
                maxMorph(mMoodFear_,      perfSample.moodFear);
                maxMorph(mMoodAnger_,     perfSample.moodAnger);
                maxMorph(mSquintL_,       perfSample.squintL);
                maxMorph(mSquintR_,       perfSample.squintR);
                maxMorph(mBrowUpL_,       perfSample.browUpL);
                maxMorph(mBrowUpR_,       perfSample.browUpR);
                maxMorph(mBrowDownL_,     perfSample.browDownL);
                maxMorph(mBrowDownR_,     perfSample.browDownR);
                maxMorph(mBrowInL_,       perfSample.browInL);
                maxMorph(mBrowInR_,       perfSample.browInR);
                maxMorph(mBlinkL_,        perfSample.blinkL);
                maxMorph(mBlinkR_,        perfSample.blinkR);
                maxMorph(mAah_,           perfSample.vAah);
                maxMorph(mBigAah_,        perfSample.vBigAah);
                maxMorph(mOh_,            perfSample.vOh);
                maxMorph(mEee_,           perfSample.vEee);
                maxMorph(mOohQ_,          perfSample.vOohQ);
                maxMorph(mBMP_,           perfSample.vBMP);
                maxMorph(mFV_,            perfSample.vFV);
                maxMorph(mEh_,            perfSample.vEh);
                maxMorph(mChJSh_,         perfSample.vChJSh);
                maxMorph(mTh_,            perfSample.vTh);
                maxMorph(mW_,             perfSample.vW);
            }

            float maxEffBlink = 0.0f;
            if (mBlinkL_ >= 0 && static_cast<size_t>(mBlinkL_) < effectiveMorphWeights_.size()) {
                effectiveMorphWeights_[mBlinkL_] = std::clamp(std::max(effectiveMorphWeights_[mBlinkL_], blinkW), 0.0f, 1.2f);
                maxEffBlink = std::max(maxEffBlink, effectiveMorphWeights_[mBlinkL_]);
            }
            if (mBlinkR_ >= 0 && static_cast<size_t>(mBlinkR_) < effectiveMorphWeights_.size()) {
                effectiveMorphWeights_[mBlinkR_] = std::clamp(std::max(effectiveMorphWeights_[mBlinkR_], blinkW), 0.0f, 1.2f);
                maxEffBlink = std::max(maxEffBlink, effectiveMorphWeights_[mBlinkR_]);
            }

            const float openFactor = std::clamp(1.0f - maxEffBlink / std::max(controls_.blinkClosurePeak, 0.5f), 0.0f, 1.0f);
            if (openFactor > 1e-4f) {
                addMorph(mLookUp_,   coupleLookUp * openFactor);
                addMorph(mLookDown_, coupleLookDown * openFactor);
                addMorph(mBlinkL_,   coupleBlinkL * openFactor, 0.92f);
                addMorph(mBlinkR_,   coupleBlinkR * openFactor, 0.92f);
                addMorph(mSquintL_,  coupleSquintL * openFactor);
                addMorph(mSquintR_,  coupleSquintR * openFactor);
                addMorph(mBrowUpL_,  coupleBrowUpL * openFactor);
                addMorph(mBrowUpR_,  coupleBrowUpR * openFactor);
            }

            if (breathLipApplied && breathLipEnv > 1e-4f) {
                const float alreadyOpen = std::max({
                    readMorph(mAah_),
                    readMorph(mBigAah_),
                    readMorph(mOh_),
                    0.50f * readMorph(mMoodSurprise_),
                    0.50f * readMorph(mMoodFear_),
                });
                const float clenched = readMorph(mMoodAnger_);
                const float exprGate =
                    (1.0f - smoothstep01(0.12f, 0.45f, alreadyOpen)) *
                    (1.0f - smoothstep01(0.25f, 0.75f, clenched));
                const float speechGate = perfSample.active
                    ? (1.0f - smoothstep01(0.05f, 0.28f, perfSample.speechEnvelope))
                    : 1.0f;
                const float effLip = breathLipEnv * exprGate * speechGate;
                if (effLip > 1e-4f) {
                    addMorph(mAah_, 0.16f * effLip);
                    addMorph(mOh_,  0.065f * effLip);
                    lastEvalBreathLipParting_ = effLip;
                }
            }
            lastEvalBlinkW_ = maxEffBlink;
            lastEvalLookDownW_ = readMorph(mLookDown_);
            lastEvalEmotionBlush_ = std::clamp(
                0.55f * readMorph(mMoodHappy_) +
                0.30f * readMorph(mDialogueHappy_) +
                0.35f * readMorph(mMoodSurprise_) +
                0.25f * readMorph(mMoodFear_),
                0.0f, 1.0f);
        }
    }

    // Record minimum foot & toe height for ground-contact continuity verification
    if (bLFoot_ >= 0 && bRFoot_ >= 0 &&
        static_cast<size_t>(bLFoot_) < n && static_cast<size_t>(bRFoot_) < n) {
        lastMinFootY_ = std::min(
            matrixTranslation(currentWorldMats_[bLFoot_]).y,
            matrixTranslation(currentWorldMats_[bRFoot_]).y);
    }
    if (bLToe_ >= 0 && bRToe_ >= 0 &&
        static_cast<size_t>(bLToe_) < n && static_cast<size_t>(bRToe_) < n) {
        ozzLastMinToeY_ = std::min(
            matrixTranslation(currentWorldMats_[bLToe_]).y,
            matrixTranslation(currentWorldMats_[bRToe_]).y);
    }

    // ------------------------------------------------------------------------
    // Stage 5: Compute Skinning Palette W_curr * IBM + Pack Dual Quaternions
    // ------------------------------------------------------------------------
    for (size_t i = 0; i < n; ++i) {
        currentSkinMats_[i] = currentWorldMats_[i] * bones_[i].invBind;
        cpuBoneSkinData_[i] = packBoneSkinData(currentSkinMats_[i]);
    }
    poseEvaluated_ = true;

    if (controls_.fixedTimeSeconds < 0.0f && continuousTimeActive) {
        animTimeSeconds_ += dtSeconds;
    }
    if (controls_.fixedTimeSeconds < 0.0f && clipPlayingActive) {
        clipTimeSeconds_ = activeClip_->wrapOrClampTime(clipTimeSeconds_ + dtSeconds * clipSpeed, controls_.clipLoop);
    }
    if (controls_.fixedTimeSeconds < 0.0f && stateMachineActive) {
        if (controls_.animTimelinePreset != CharacterAnimTimelinePreset::Off && smTimelineTotalSec_ > 1e-4f) {
            if (controls_.clipPlaying) {
                smTimelineTimeSec_ += dtSeconds * clipSpeed;
                if (smTimelineTimeSec_ >= smTimelineTotalSec_) {
                    if (controls_.animTimelineLoop) {
                        smTimelineTimeSec_ = std::fmod(smTimelineTimeSec_, smTimelineTotalSec_);
                        ++smTimelineLoopCount_;
                    } else {
                        smTimelineTimeSec_ = smTimelineTotalSec_;
                    }
                }
            }
        } else if (!motionSynthUsingDirectClip) {
            if (controls_.clipPlaying && smCurrent_.bound != nullptr && smCurrent_.bound->clip) {
                smCurrent_.clipTimeSec = smCurrent_.bound->clip->wrapOrClampTime(
                    smCurrent_.clipTimeSec + dtSeconds * clipSpeed * smCurrent_.playbackSpeed,
                    smCurrent_.loop);
            }
            if (smBlendActive_) {
                if (smHasOutgoing_ && smOutgoing_.bound != nullptr && smOutgoing_.bound->clip) {
                    smOutgoing_.clipTimeSec = smOutgoing_.bound->clip->wrapOrClampTime(
                        smOutgoing_.clipTimeSec + dtSeconds * clipSpeed * smOutgoing_.playbackSpeed,
                        smOutgoing_.loop);
                }
                smBlendElapsedSec_ += dtSeconds;
                if (smBlendElapsedSec_ >= smBlendDurationSec_) {
                    smBlendActive_ = false;
                    smHasOutgoing_ = false;
                    smBlendFromSnapshotActive_ = false;
                    smBlendFromSnapshot_.clear();
                }
            }
            // Auto-return one-shot Turn/Wave states smoothly before final-frame hold
            if (controls_.clipPlaying && !smCurrent_.loop && !smBlendActive_ &&
                smCurrent_.bound != nullptr && smCurrent_.bound->clip) {
                const float dur = smCurrent_.bound->clip->durationSeconds;
                const float lead = std::min(0.24f * std::clamp(controls_.animStateBlendScale, 0.25f, 2.5f), dur * 0.25f);
                if (dur > 0.1f && smCurrent_.clipTimeSec >= dur - lead) {
                    (void)requestAnimState(smReturnState_, -1.0f, true);
                }
            }
        }
    }
    if (controls_.fixedTimeSeconds < 0.0f && facialPerfPlayingActive && !facialPerfSlavedToBody && facialPerfTotalSec_ > 1e-4f) {
        facialPerfTimeSec_ += dtSeconds * facialPerfSpeed;
        if (facialPerfTimeSec_ >= facialPerfTotalSec_) {
            if (controls_.facialPerformanceLoop) {
                facialPerfTimeSec_ = std::fmod(facialPerfTimeSec_, facialPerfTotalSec_);
            } else {
                facialPerfTimeSec_ = facialPerfTotalSec_;
            }
        }
    }
    if (controls_.fixedTimeSeconds < 0.0f && ozzPartialRequested && controls_.clipPlaying) {
        ozzPartialTimeSec_ += dtSeconds * std::clamp(controls_.ozzPartialPlaybackSpeed, 0.25f, 2.5f);
    }
    if (controls_.fixedTimeSeconds < 0.0f && ozzAdditiveRequested && controls_.clipPlaying) {
        ozzAdditiveTimeSec_ += dtSeconds * std::clamp(controls_.ozzAdditivePlaybackSpeed, 0.25f, 2.5f);
    }
    if (crossFadeActive_) {
        crossFadeElapsedSec_ += dtSeconds;
        if (crossFadeElapsedSec_ >= crossFadeDurationSec_) {
            crossFadeActive_ = false;
            crossFadeFromTrs_.clear();
        }
    }
}

Result<> CharacterRigSubsystem::beginFrame(
    const RenderSubsystemFrameContext& context,
    RenderChangeBits& changes,
    std::string& log)
{
    (void)log;
    const scene::Scene* scene = world_ ? world_->scene() : nullptr;
    if (scene == nullptr) {
        if (rigLoaded_) {
            clearRigData();
        }
        return {};
    }

    if (scene != observedScene_ || scene->resourceIdentity() != observedSceneIdentity_) {
        const auto rigPath = locateRigManifest(*scene);
        if (rigPath.empty()) {
            clearRigData();
            observedScene_ = scene;
            observedSceneIdentity_ = scene->resourceIdentity();
            return {};
        }
        std::string err;
        if (!loadRigManifest(*scene, rigPath, err)) {
            spdlog::warn("[CharacterRig] {}", err);
            lastLog_ = err;
            observedScene_ = scene;
            observedSceneIdentity_ = scene->resourceIdentity();
            return {};
        }
        changes = changes | RenderChangeBits::Geometry;
    }

    if (!hasActiveRigForScene(scene)) {
        return {};
    }

    // Advance animation once per unique frameIndex
    float dt = 1.0f / 60.0f;
    if (context.frameIndex == lastFrameIndex_) {
        dt = 0.0f;
    } else if (controls_.fixedStepDeltaSeconds > 1e-5f) {
        dt = std::clamp(controls_.fixedStepDeltaSeconds, 1.0f / 240.0f, 1.0f / 15.0f);
    } else if (controls_.fixedTimeSeconds < 0.0f && controls_.smpPrewarmFrames == 0u) {
        const uint64_t nowNs = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now().time_since_epoch()).count());
        if (lastWallClockNs_ != 0u && nowNs > lastWallClockNs_) {
            const float wallDt = static_cast<float>(nowNs - lastWallClockNs_) * 1e-9f;
            dt = std::clamp(wallDt, 1.0f / 240.0f, 1.0f / 30.0f);
        }
        lastWallClockNs_ = nowNs;
    }
    lastFrameIndex_ = context.frameIndex;

    bool geomChanged = false;
    evaluatePose(dt, geomChanged);
    // M5.4C Push zero-lag same-frame dynamic prop matrices into GPUScene before recordPreGraph uploads
    syncDynamicPropsToGpuScene();
    if (geomChanged) {
        ++poseVersion_;
        geometryChangedThisFrame_ = true;
        changes = changes | RenderChangeBits::Geometry;
    }
    bonePaletteUploadedThisFrame_ = false;
    morphWeightsUploadedThisFrame_ = false;
    dynamicWrinklesUploadedThisFrame_ = false;
    return {};
}

Result<> CharacterRigSubsystem::ensureBonePaletteUploaded(CommandBuffer& commandBuffer)
{
    if (!device_ || bones_.empty()) {
        return {};
    }
    const size_t boneBytes = std::max<size_t>(bones_.size() * sizeof(CharacterBoneSkinData), 80u);
    for (auto& slot : boneDataUploadRing_) {
        if (!slot || slot->desc().size < boneBytes) {
            auto bRes = device_->createBuffer(BufferDesc{
                .size = boneBytes,
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostUpload,
            });
            if (!bRes || !*bRes) {
                return makeError(bRes ? Error::Failure : bRes.error());
            }
            if (slot && host_) { host_->retire(slot); }
            slot = std::shared_ptr<Buffer>(std::move(*bRes));
        }
    }
    if (!bonePaletteUploadedThisFrame_) {
        boneRingCursor_ = (boneRingCursor_ + 1u) % 3u;
        std::shared_ptr<Buffer> boneBuf = boneDataUploadRing_[boneRingCursor_];
        if (!uploadCharacterRigHostBuffer(boneBuf.get(), cpuBoneSkinData_.data(), cpuBoneSkinData_.size() * sizeof(CharacterBoneSkinData))) {
            return makeError(Error::Failure);
        }
        commandBuffer.hostWriteBarrier();
        bonePaletteUploadedThisFrame_ = true;
        morphWeightsUploadedThisFrame_ = false;
        dynamicWrinklesUploadedThisFrame_ = false;
    }
    return commandBuffer.retainResource(boneDataUploadRing_[boneRingCursor_]);
}

Result<> CharacterRigSubsystem::ensureMorphWeightsUploaded(CommandBuffer& commandBuffer)
{
    if (!device_) {
        return {};
    }
    const auto& srcWeights = effectiveMorphWeights_.empty() ? morphWeights_ : effectiveMorphWeights_;
    const size_t weightBytes = std::max<size_t>(std::max(morphSliders_.size(), srcWeights.size()) * sizeof(float), 16u);
    for (auto& slot : morphWeightsUploadRing_) {
        if (!slot || slot->desc().size < weightBytes) {
            auto wRes = device_->createBuffer(BufferDesc{
                .size = weightBytes,
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostUpload,
            });
            if (!wRes || !*wRes) {
                return makeError(wRes ? Error::Failure : wRes.error());
            }
            if (slot && host_) { host_->retire(slot); }
            slot = std::shared_ptr<Buffer>(std::move(*wRes));
        }
    }
    if (!morphWeightsUploadedThisFrame_) {
        std::shared_ptr<Buffer> morphWeightBuf = morphWeightsUploadRing_[boneRingCursor_];
        const float zeroWeight = 0.0f;
        if (!uploadCharacterRigHostBuffer(
                morphWeightBuf.get(),
                srcWeights.empty() ? &zeroWeight : srcWeights.data(),
                srcWeights.empty() ? sizeof(float) : srcWeights.size() * sizeof(float))) {
            return makeError(Error::Failure);
        }
        commandBuffer.hostWriteBarrier();
        morphWeightsUploadedThisFrame_ = true;
    }
    return commandBuffer.retainResource(morphWeightsUploadRing_[boneRingCursor_]);
}

Result<> CharacterRigSubsystem::ensureDynamicWrinklesUploaded(CommandBuffer& commandBuffer)
{
    if (!device_) {
        return {};
    }
    for (auto& slot : dynamicWrinklesUploadRing_) {
        if (!slot || slot->desc().size < sizeof(CharacterDynamicWrinkleParams)) {
            auto wRes = device_->createBuffer(BufferDesc{
                .size = sizeof(CharacterDynamicWrinkleParams),
                .usage = BufferUsageBits::Storage,
                .memoryLocation = MemoryLocation::HostUpload,
            });
            if (!wRes || !*wRes) {
                return makeError(wRes ? Error::Failure : wRes.error());
            }
            if (slot && host_) { host_->retire(slot); }
            slot = std::shared_ptr<Buffer>(std::move(*wRes));
        }
    }
    if (!dynamicWrinklesUploadedThisFrame_) {
        const CharacterDynamicWrinkleParams params = currentDynamicWrinkleParams();
        std::shared_ptr<Buffer> wrinkleBuf = dynamicWrinklesUploadRing_[boneRingCursor_];
        if (!uploadCharacterRigHostBuffer(wrinkleBuf.get(), &params, sizeof(params))) {
            return makeError(Error::Failure);
        }
        commandBuffer.hostWriteBarrier();
        dynamicWrinklesUploadedThisFrame_ = true;
    }
    return commandBuffer.retainResource(dynamicWrinklesUploadRing_[boneRingCursor_]);
}

Result<> CharacterRigSubsystem::ensureScalpBridgeBuilt(CommandBuffer& commandBuffer, const scene::Scene& scene)
{
    if (scalpRestSkinBuffer_ && scalpMorphEntriesBuffer_ && scalpCurrPrevBuffer_ && scalpVertexCount_ > 0u) {
        return {};
    }
    if (!device_ || scene.renderNodes().empty()) {
        return {};
    }
    int32_t headRnIdx = 0;
    for (const auto& g : scene.groomInstances()) {
        if (g.attachedRenderNode >= 0 &&
            static_cast<size_t>(g.attachedRenderNode) < scene.renderNodes().size()) {
            headRnIdx = g.attachedRenderNode;
            break;
        }
    }
    const auto& headRn = scene.renderNodes()[headRnIdx];
    headNodeWorldMatrix_ = headRn.worldMatrix;
    headNodeWorldMatrixInv_ = headNodeWorldMatrix_;
    headNodeWorldMatrixInv_.Invert();

    const RigMeshSkin* headSkin = nullptr;
    for (const auto& ms : meshSkins_) {
        if (ms.renderPrimitiveIndex == headRn.renderPrimitiveIndex) {
            headSkin = &ms;
            break;
        }
    }
    if (!headSkin || headRn.renderPrimitiveIndex < 0 ||
        static_cast<size_t>(headRn.renderPrimitiveIndex) >= scene.renderPrimitives().size()) {
        return {};
    }
    const auto& headPrim = scene.renderPrimitives()[headRn.renderPrimitiveIndex];
    if (headPrim.positions.size() != headSkin->vertexCount || headSkin->vertexCount == 0u) {
        return {};
    }

    std::vector<CharacterSkinnedScalpVertex> scalpVerts(headSkin->vertexCount);
    const bool headHasMorphs = headSkin->morphOffsets.size() == size_t(headSkin->vertexCount) + 1u &&
        !headSkin->morphEntries.empty();
    for (uint32_t vi = 0u; vi < headSkin->vertexCount; ++vi) {
        auto& sv = scalpVerts[vi];
        const float3 p = headPrim.positions[vi];
        sv.restPos[0] = p.x; sv.restPos[1] = p.y; sv.restPos[2] = p.z; sv.restPos[3] = 1.0f;
        const uint16_t* jp = &headSkin->joints[size_t(vi) * 4u];
        const float* wp = &headSkin->weights[size_t(vi) * 4u];
        sv.weights[0] = wp[0]; sv.weights[1] = wp[1]; sv.weights[2] = wp[2]; sv.weights[3] = wp[3];
        sv.jointsPad[0] = uint32_t(jp[0]) | (uint32_t(jp[1]) << 16u);
        sv.jointsPad[1] = uint32_t(jp[2]) | (uint32_t(jp[3]) << 16u);
        sv.jointsPad[2] = vi;
        sv.jointsPad[3] = 0u;
        if (headHasMorphs) {
            const uint32_t mOff = headSkin->morphOffsets[vi];
            const uint32_t mEnd = headSkin->morphOffsets[vi + 1u];
            sv.morphMeta[0] = mOff;
            sv.morphMeta[1] = (mEnd > mOff && mEnd <= headSkin->morphEntries.size()) ? (mEnd - mOff) : 0u;
        } else {
            sv.morphMeta[0] = 0u;
            sv.morphMeta[1] = 0u;
        }
        sv.morphMeta[2] = 0u;
        sv.morphMeta[3] = 0u;
    }

    auto srBuf = createUploadDeviceBuffer(
        *device_, commandBuffer, scalpVerts.data(),
        scalpVerts.size() * sizeof(CharacterSkinnedScalpVertex),
        BufferUsageBits::None);
    if (!srBuf) { return makeError(srBuf.error()); }
    scalpRestSkinBuffer_ = std::move(*srBuf);

    const CharacterMorphEntry dummyScalpMorph{};
    auto smBuf = createUploadDeviceBuffer(
        *device_, commandBuffer,
        headHasMorphs ? headSkin->morphEntries.data() : &dummyScalpMorph,
        headHasMorphs ? headSkin->morphEntries.size() * sizeof(CharacterMorphEntry) : sizeof(CharacterMorphEntry),
        BufferUsageBits::None);
    if (!smBuf) { return makeError(smBuf.error()); }
    scalpMorphEntriesBuffer_ = std::move(*smBuf);
    scalpMorphEntryCount_ = headHasMorphs ? static_cast<uint32_t>(headSkin->morphEntries.size()) : 0u;

    auto scBuf = createUploadDeviceBuffer(
        *device_, commandBuffer, nullptr,
        size_t(headSkin->vertexCount) * 2u * sizeof(float[4]),
        BufferUsageBits::TransferSource, /*zeroFillIfNull=*/true);
    if (!scBuf) { return makeError(scBuf.error()); }
    scalpCurrPrevBuffer_ = std::move(*scBuf);
    scalpVertexCount_ = headSkin->vertexCount;
    scalpResetPending_ = true;

    const MemoryBarrierDesc transferToCompute{
        .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    return commandBuffer.synchronize({.memory = {&transferToCompute, 1}});
}

Result<> CharacterRigSubsystem::recordPreGraph(const RenderSubsystemFrameContext& context, std::string& log)
{
    const scene::Scene* scene = world_ ? world_->scene() : nullptr;
    if (!hasActiveRigForScene(scene) || !device_ || !context.commandBuffer) {
        return {};
    }
    CommandBuffer& cmd = *context.commandBuffer;
    if (auto r = ensureKernelsCompiled(log); !r) { return r; }
    if (auto r = ensureBonePaletteUploaded(cmd); !r) { return r; }
    if (auto r = ensureMorphWeightsUploaded(cmd); !r) { return r; }
    if (auto r = ensureDynamicWrinklesUploaded(cmd); !r) { return r; }
    if (auto r = ensureScalpBridgeBuilt(cmd, *scene); !r) { return r; }

    const bool needScalp = (scalpVertexCount_ > 0u && scalpRestSkinBuffer_ && scalpMorphEntriesBuffer_ && scalpCurrPrevBuffer_) &&
        (geometryChangedThisFrame_ || resetHistoryNextFrame_ || scalpResetPending_ || !scalpPublishedOnce_ || prevFrameMoved_);
    if (!needScalp) {
        if (scalpCurrPrevBuffer_) {
            if (auto r = cmd.retainResource(scalpCurrPrevBuffer_); !r) { return r; }
        }
        return {};
    }
    if (auto r = cmd.retainResource(scalpRestSkinBuffer_); !r) { return r; }
    if (auto r = cmd.retainResource(scalpMorphEntriesBuffer_); !r) { return r; }
    if (auto r = cmd.retainResource(scalpCurrPrevBuffer_); !r) { return r; }

    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(cmd));

    CharacterPublishScalpParams gp{};
    gp.bones = writer.bufferSpan<CharacterBoneSkinData>(boneDataUploadRing_[boneRingCursor_].get());
    gp.scalpVertices = writer.bufferSpan<CharacterSkinnedScalpVertex>(scalpRestSkinBuffer_.get());
    gp.outScalpCurrPrev = writer.bufferSpan<float[4]>(scalpCurrPrevBuffer_.get());
    gp.morphEntries = writer.bufferSpan<CharacterMorphEntry>(scalpMorphEntriesBuffer_.get());
    gp.morphWeights = writer.bufferSpan<float>(morphWeightsUploadRing_[boneRingCursor_].get());
    gp.vertexCount = scalpVertexCount_;
    gp.boneCount = static_cast<uint32_t>(bones_.size());
    gp.resetHistory = (!scalpPublishedOnce_ || scalpResetPending_ || resetHistoryNextFrame_) ? 1u : 0u;
    gp.useDualQuaternion = controls_.useDualQuaternionSkinning ? 1u : 0u;
    gp.morphActive = (controls_.enabled && scalpMorphEntryCount_ > 0u && hasActiveMorphs()) ? 1u : 0u;
    gp.morphSliderCount = static_cast<uint32_t>(morphSliders_.size());
    gp.headWorldRow0[0] = headNodeWorldMatrix_.a00; gp.headWorldRow0[1] = headNodeWorldMatrix_.a01;
    gp.headWorldRow0[2] = headNodeWorldMatrix_.a02; gp.headWorldRow0[3] = headNodeWorldMatrix_.a03;
    gp.headWorldRow1[0] = headNodeWorldMatrix_.a10; gp.headWorldRow1[1] = headNodeWorldMatrix_.a11;
    gp.headWorldRow1[2] = headNodeWorldMatrix_.a12; gp.headWorldRow1[3] = headNodeWorldMatrix_.a13;
    gp.headWorldRow2[0] = headNodeWorldMatrix_.a20; gp.headWorldRow2[1] = headNodeWorldMatrix_.a21;
    gp.headWorldRow2[2] = headNodeWorldMatrix_.a22; gp.headWorldRow2[3] = headNodeWorldMatrix_.a23;

    auto encScalp = writer.encode(gp, kCharacterPublishScalpABI);
    if (!encScalp) { return makeError(encScalp.error()); }
    const uint32_t scalpGroups = (scalpVertexCount_ + 63u) / 64u;
    if (auto r = publishScalpKernel_.dispatch(cmd, *encScalp, scalpGroups, 1u, 1u); !r) {
        return r;
    }
    const MemoryBarrierDesc scalpBarrier{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::Transfer | PipelineStageBits::ComputeShader,
                  AccessBits::TransferRead | AccessBits::ShaderRead},
    };
    if (auto r = cmd.synchronize({.memory = {&scalpBarrier, 1}}); !r) {
        return r;
    }
    scalpPublishedOnce_ = true;
    scalpResetPending_ = false;
    return {};
}

Result<> CharacterRigSubsystem::preparePipelineNativeSkinning(
    const scene::Scene& scene,
    MeshletStreamRuntime& streamRuntime,
    std::string& log)
{
    if (!device_ || !hasActiveRigForScene(&scene) || !controls_.usePipelineNativeSkinning) {
        return {};
    }
    const bool morphActiveNow = controls_.enabled && boundMorphEntryCount_ > 0u && hasActiveMorphs();
    if (morphActiveNow || bones_.empty() || cpuBoneSkinData_.size() != bones_.size()) {
        return {};
    }

    const auto& asset = streamRuntime.asset();
    const uint32_t pageCount = asset.pageCount();
    if (pageCount == 0u) { return {}; }

    if (pipelineSkinBoundPageCount_ != pageCount || !pipelineSkinning_.initialized()) {
        const auto pages = asset.pages();
        const auto streamPrims = asset.primitives();
        std::unordered_map<int32_t, const RigMeshSkin*> skinByRenderPrim;
        for (const auto& ms : meshSkins_) {
            skinByRenderPrim.emplace(ms.renderPrimitiveIndex, &ms);
        }
        skinnedRenderNodeIndices_.clear();
        for (uint32_t nodeIdx = 0u; nodeIdx < static_cast<uint32_t>(scene.renderNodes().size()); ++nodeIdx) {
            if (skinByRenderPrim.contains(scene.renderNodes()[nodeIdx].renderPrimitiveIndex)) {
                skinnedRenderNodeIndices_.push_back(nodeIdx);
            }
        }
        if (skinnedRenderNodeIndices_.empty()) {
            pipelineSkinBoundPageCount_ = pageCount;
            return {};
        }

        constexpr float kCellSize = 0.004f;
        struct PrimLookup {
            const scene::RenderPrimitive* prim = nullptr;
            const RigMeshSkin* skin = nullptr;
            std::unordered_map<SpatialKey, std::vector<uint32_t>, SpatialKeyHash> grid;
        };
        std::unordered_map<int32_t, PrimLookup> primLookups;
        for (const auto& [rpIdx, skinPtr] : skinByRenderPrim) {
            if (rpIdx < 0 || static_cast<size_t>(rpIdx) >= scene.renderPrimitives().size()) { continue; }
            const auto& rp = scene.renderPrimitives()[rpIdx];
            if (rp.positions.size() != skinPtr->vertexCount) { continue; }
            PrimLookup lk;
            lk.prim = &rp;
            lk.skin = skinPtr;
            lk.grid.reserve(rp.positions.size());
            for (uint32_t vi = 0u; vi < static_cast<uint32_t>(rp.positions.size()); ++vi) {
                const float3 p = rp.positions[vi];
                lk.grid[SpatialKey{
                    static_cast<int32_t>(std::floor(p.x / kCellSize)),
                    static_cast<int32_t>(std::floor(p.y / kCellSize)),
                    static_cast<int32_t>(std::floor(p.z / kCellSize)),
                }].push_back(vi);
            }
            primLookups.emplace(rpIdx, std::move(lk));
        }

        pipelineSkinPageTableCpu_.assign(pageCount, UINT32_MAX);
        pipelineSkinWeightsCpu_.clear();
        std::vector<uint8_t> scratchPayload;
        for (uint32_t pageIdx = 0u; pageIdx < pageCount; ++pageIdx) {
            const auto& pageInfo = pages[pageIdx];
            if (pageInfo.primitiveIndex >= streamPrims.size()) { continue; }
            const int32_t rpIdx = static_cast<int32_t>(streamPrims[pageInfo.primitiveIndex].renderPrimitiveIndex);
            auto itLk = primLookups.find(rpIdx);
            if (itLk == primLookups.end()) { continue; }
            const PrimLookup& lk = itLk->second;
            std::span<const uint8_t> devPayload;
            std::string decodeReason;
            if (!scene::decodeMeshletStreamPayloadForDevice(pageInfo, asset.pagePayload(pageIdx), scratchPayload, devPayload, decodeReason)) {
                continue;
            }
            if (devPayload.size() < sizeof(scene::MeshletStreamPayloadHeader)) { continue; }
            scene::MeshletStreamPayloadHeader hdr{};
            std::memcpy(&hdr, devPayload.data(), sizeof(hdr));
            const uint32_t posStride = scene::meshletStreamPositionStride(hdr.positionFormat);
            if (hdr.vertexCount == 0u || posStride < 12u ||
                hdr.positionOffsetBytes + uint64_t(hdr.vertexCount) * posStride > devPayload.size()) {
                continue;
            }
            pipelineSkinPageTableCpu_[pageIdx] = static_cast<uint32_t>(pipelineSkinWeightsCpu_.size());
            for (uint32_t vi = 0u; vi < hdr.vertexCount; ++vi) {
                float3 pos;
                std::memcpy(&pos.x, devPayload.data() + hdr.positionOffsetBytes + size_t(vi) * posStride, 12u);
                const int32_t cx = static_cast<int32_t>(std::floor(pos.x / kCellSize));
                const int32_t cy = static_cast<int32_t>(std::floor(pos.y / kCellSize));
                const int32_t cz = static_cast<int32_t>(std::floor(pos.z / kCellSize));
                uint32_t bestCanon = 0u;
                float bestScore = std::numeric_limits<float>::max();
                bool foundCell = false;
                for (int32_t dz = -1; dz <= 1; ++dz) {
                    for (int32_t dy = -1; dy <= 1; ++dy) {
                        for (int32_t dx = -1; dx <= 1; ++dx) {
                            auto itCell = lk.grid.find(SpatialKey{cx + dx, cy + dy, cz + dz});
                            if (itCell == lk.grid.end()) { continue; }
                            for (uint32_t cand : itCell->second) {
                                const float3 d = lk.prim->positions[cand] - pos;
                                const float score = dot(d, d);
                                if (score < bestScore) {
                                    bestScore = score;
                                    bestCanon = cand;
                                    foundCell = true;
                                }
                            }
                        }
                    }
                }
                if (!foundCell) {
                    for (uint32_t cand = 0u; cand < static_cast<uint32_t>(lk.prim->positions.size()); ++cand) {
                        const float3 d = lk.prim->positions[cand] - pos;
                        const float score = dot(d, d);
                        if (score < bestScore) { bestScore = score; bestCanon = cand; }
                    }
                }
                const uint16_t* jp = &lk.skin->joints[size_t(bestCanon) * 4u];
                const float* wp = &lk.skin->weights[size_t(bestCanon) * 4u];
                const uint16_t packedJoints[4] = {jp[0], jp[1], jp[2], jp[3]};
                const float packedWeights[4] = {wp[0], wp[1], wp[2], wp[3]};
                pipelineSkinWeightsCpu_.push_back(packStreamSkinningWeight(packedJoints, packedWeights));
            }
        }
        if (pipelineSkinWeightsCpu_.empty()) {
            pipelineSkinBoundPageCount_ = pageCount;
            return {};
        }
        const uint32_t maxInst = std::max<uint32_t>(static_cast<uint32_t>(scene.renderNodes().size()) + 16u, 32u);
        if (auto r = pipelineSkinning_.initialize(*device_, maxInst, static_cast<uint32_t>(bones_.size()), log); !r) {
            return r;
        }
        if (auto r = pipelineSkinning_.setPageWeights(
                *device_, pageCount, pipelineSkinPageTableCpu_, pipelineSkinWeightsCpu_, log); !r) {
            return r;
        }
        pipelineSkinBoundPageCount_ = pageCount;
    }

    if (!pipelineSkinning_.initialized() || skinnedRenderNodeIndices_.empty()) {
        return {};
    }

    if (pipelineSkinningActive_ &&
        pipelineSkinningUploadedFrame_ == lastFrameIndex_ &&
        pipelineSkinningUploadedPoseVersion_ == poseVersion_) {
        streamRuntime.setStreamSkinningView(pipelineSkinning_.bindingView());
        return {};
    }

    static_assert(sizeof(CharacterBoneSkinData) == sizeof(StreamSkinningBone));
    std::vector<StreamSkinningBone> bonesCopy(cpuBoneSkinData_.size());
    std::memcpy(bonesCopy.data(), cpuBoneSkinData_.data(), cpuBoneSkinData_.size() * sizeof(StreamSkinningBone));

    float maxBoneTranslation = 0.0f;
    for (const auto& b : bonesCopy) {
        const float d = std::sqrt(b.row0[3] * b.row0[3] + b.row1[3] * b.row1[3] + b.row2[3] * b.row2[3]);
        if (std::isfinite(d)) { maxBoneTranslation = std::max(maxBoneTranslation, d); }
    }
    const float boundsPadding = maxBoneTranslation + length(rootWorldPos_) + 0.55f;

    pipelineSkinning_.beginFrame(resetHistoryNextFrame_ || !pipelineSkinningActive_);
    for (uint32_t nodeIdx : skinnedRenderNodeIndices_) {
        if (nodeIdx >= pipelineSkinning_.maxInstances()) { continue; }
        if (auto r = pipelineSkinning_.setInstanceBones(
                nodeIdx, 0u, bonesCopy, controls_.useDualQuaternionSkinning, boundsPadding); !r) {
            log = "CharacterRigSubsystem: failed to bind pipeline-native instance bones";
            return r;
        }
    }
    if (auto r = pipelineSkinning_.upload(log); !r) {
        return r;
    }
    streamRuntime.setStreamSkinningView(pipelineSkinning_.bindingView());
    pipelineSkinningActive_ = true;
    pipelineSkinningUploadedFrame_ = lastFrameIndex_;
    pipelineSkinningUploadedPoseVersion_ = poseVersion_;
    return {};
}

Result<> CharacterRigSubsystem::recordGpuDeform(
    CommandBuffer& commandBuffer,
    const scene::Scene& scene,
    MeshletStreamRuntime& streamRuntime,
    std::string& log)
{
    if (!hasActiveRigForScene(&scene) || !device_) {
        return {};
    }
    const bool morphActiveNow = controls_.enabled && hasActiveMorphs();
    if (controls_.usePipelineNativeSkinning && !morphActiveNow &&
        !bones_.empty() && !meshSkins_.empty()) {
        if (auto r = preparePipelineNativeSkinning(scene, streamRuntime, log); !r) { return r; }
        if (!propLanternNodes_.empty() || !propStaffNodes_.empty()) {
            std::vector<MeshletStreamRuntime::DynamicInstanceTransformOverride> propOverrides;
            propOverrides.reserve(propLanternNodes_.size() + propStaffNodes_.size());
            auto appendProps = [&](const std::vector<DynamicPropNodeRecord>& list) {
                for (const auto& rec : list) {
                    propOverrides.push_back(MeshletStreamRuntime::DynamicInstanceTransformOverride{
                        .renderNodeIndex = rec.renderNodeIndex,
                        .worldMatrix = rec.currWorldMatrix,
                        .visible = rec.currVisible,
                    });
                }
            };
            appendProps(propLanternNodes_);
            appendProps(propStaffNodes_);
            if (auto rProp = streamRuntime.updateDynamicInstanceTransforms(propOverrides, &commandBuffer); !rProp) {
                return rProp;
            }
        }
        geometryChangedThisFrame_ = false;
        resetHistoryNextFrame_ = false;
        return {};
    }
    Buffer* pageBuffer = streamRuntime.pageBuffer();
    Buffer* pageTableBuffer = streamRuntime.pageTableBuffer();
    if (!pageBuffer || !pageTableBuffer) {
        return {};
    }

    if (auto r = ensureKernelsCompiled(log); !r) {
        return r;
    }

    // Lazily build stream-page vertex/cluster binding + GPU buffers once per asset page layout
    if (boundStreamPageCount_ != streamRuntime.asset().pageCount() ||
        !skinnedVerticesBuffer_) {
        if (host_) {
            if (skinnedVerticesBuffer_) { host_->retire(skinnedVerticesBuffer_); }
            if (skinnedClustersBuffer_) { host_->retire(skinnedClustersBuffer_); }
            if (morphEntriesBuffer_) { host_->retire(morphEntriesBuffer_); }
            if (prevStreamPositionsBuffer_) { host_->retire(prevStreamPositionsBuffer_); }
            if (prevStreamPageTableBuffer_) { host_->retire(prevStreamPageTableBuffer_); }
        }
        skinnedVerticesBuffer_.reset();
        skinnedClustersBuffer_.reset();
        morphEntriesBuffer_.reset();
        boundMorphEntryCount_ = 0u;
        prevStreamPositionsBuffer_.reset();
        prevStreamPageTableBuffer_.reset();
        dynamicPages_.clear();
        streamRuntimeStates_.clear();

        const auto& asset = streamRuntime.asset();
        const uint32_t pageCount = asset.pageCount();
        const auto pages = asset.pages();
        const auto streamPrims = asset.primitives();

        std::unordered_map<int32_t, const RigMeshSkin*> skinByRenderPrim;
        for (const auto& ms : meshSkins_) {
            skinByRenderPrim.emplace(ms.renderPrimitiveIndex, &ms);
        }

        constexpr float kCellSize = 0.004f;
        struct PrimLookup {
            const scene::RenderPrimitive* prim = nullptr;
            const RigMeshSkin* skin = nullptr;
            std::unordered_map<SpatialKey, std::vector<uint32_t>, SpatialKeyHash> grid;
        };
        std::unordered_map<int32_t, PrimLookup> primLookups;
        for (const auto& [rpIdx, skinPtr] : skinByRenderPrim) {
            if (rpIdx < 0 || static_cast<size_t>(rpIdx) >= scene.renderPrimitives().size()) { continue; }
            const auto& rp = scene.renderPrimitives()[rpIdx];
            if (rp.positions.size() != skinPtr->vertexCount) { continue; }
            PrimLookup lk;
            lk.prim = &rp;
            lk.skin = skinPtr;
            lk.grid.reserve(rp.positions.size());
            for (uint32_t vi = 0u; vi < static_cast<uint32_t>(rp.positions.size()); ++vi) {
                const float3 p = rp.positions[vi];
                lk.grid[SpatialKey{
                    static_cast<int32_t>(std::floor(p.x / kCellSize)),
                    static_cast<int32_t>(std::floor(p.y / kCellSize)),
                    static_cast<int32_t>(std::floor(p.z / kCellSize)),
                }].push_back(vi);
            }
            primLookups.emplace(rpIdx, std::move(lk));
        }

        std::vector<CharacterSkinnedStreamVertex> cpuVerts;
        std::vector<CharacterSkinnedCluster> cpuClusters;
        std::vector<CharacterMorphEntry> cpuMorphEntries;
        std::vector<uint32_t> prevPageTable(std::max(pageCount, 1u), 0xffffffffu);
        pipelineSkinPageTableCpu_.assign(std::max(pageCount, 1u), UINT32_MAX);
        pipelineSkinWeightsCpu_.clear();
        skinnedRenderNodeIndices_.clear();
        for (uint32_t nodeIdx = 0u; nodeIdx < static_cast<uint32_t>(scene.renderNodes().size()); ++nodeIdx) {
            if (skinByRenderPrim.contains(scene.renderNodes()[nodeIdx].renderPrimitiveIndex)) {
                skinnedRenderNodeIndices_.push_back(nodeIdx);
            }
        }
        uint32_t totalPrevSlots = 0u;
        std::vector<uint8_t> scratchPayload;
        uint32_t exactMatches = 0u;
        uint32_t nearestMatches = 0u;

        for (uint32_t pageIdx = 0u; pageIdx < pageCount; ++pageIdx) {
            const auto& pageInfo = pages[pageIdx];
            if (pageInfo.primitiveIndex >= streamPrims.size()) { continue; }
            const int32_t rpIdx = static_cast<int32_t>(streamPrims[pageInfo.primitiveIndex].renderPrimitiveIndex);
            auto itLk = primLookups.find(rpIdx);
            if (itLk == primLookups.end()) { continue; }

            const PrimLookup& lk = itLk->second;
            const auto storedPayload = asset.pagePayload(pageIdx);
            std::span<const uint8_t> devPayload;
            std::string decodeReason;
            if (!scene::decodeMeshletStreamPayloadForDevice(pageInfo, storedPayload, scratchPayload, devPayload, decodeReason)) {
                spdlog::warn("[CharacterRig] Skip stream page {} decode error: {}", pageIdx, decodeReason);
                continue;
            }
            if (devPayload.size() < sizeof(scene::MeshletStreamPayloadHeader)) { continue; }
            scene::MeshletStreamPayloadHeader hdr{};
            std::memcpy(&hdr, devPayload.data(), sizeof(hdr));
            if (hdr.vertexCount == 0u) { continue; }

            const uint32_t posStride = scene::meshletStreamPositionStride(hdr.positionFormat);
            if (posStride == 0u || hdr.positionOffsetBytes + uint64_t(hdr.vertexCount) * posStride > devPayload.size()) {
                continue;
            }

            const uint32_t pagePrevBase = totalPrevSlots;
            prevPageTable[pageIdx] = pagePrevBase;
            pipelineSkinPageTableCpu_[pageIdx] = static_cast<uint32_t>(pipelineSkinWeightsCpu_.size());
            totalPrevSlots += hdr.vertexCount;
            dynamicPages_.push_back(pageIdx);

            for (uint32_t ci = 0u; ci < hdr.clusterCount; ++ci) {
                CharacterSkinnedCluster cl{};
                cl.pageIndex = pageIdx;
                cl.clusterIndex = ci;
                cpuClusters.push_back(cl);
            }

            const bool hasNormal = (hdr.attributeFlags & scene::kMeshletStreamPayloadAttributeNormal) != 0u;
            const bool hasTangent = (hdr.attributeFlags & scene::kMeshletStreamPayloadAttributeTangent) != 0u;
            const bool hasUv = (hdr.attributeFlags & scene::kMeshletStreamPayloadAttributeTexcoord0) != 0u &&
                hdr.texcoord0Format == static_cast<uint32_t>(scene::MeshletStreamPayloadFormat::Float32x2) &&
                hdr.texcoord0OffsetBytes + uint64_t(hdr.vertexCount) * 8u <= devPayload.size();
            const bool primHasUv = lk.prim->texcoords0.size() == lk.prim->positions.size();

            for (uint32_t vi = 0u; vi < hdr.vertexCount; ++vi) {
                float3 pos(0.0f);
                std::memcpy(&pos.x, devPayload.data() + hdr.positionOffsetBytes + size_t(vi) * posStride, 12u);

                float3 nrm(0.0f, 1.0f, 0.0f);
                if (hasNormal) {
                    if (hdr.normalFormat == static_cast<uint32_t>(scene::MeshletStreamPayloadFormat::OctahedralNormal) &&
                        hdr.normalOffsetBytes + uint64_t(vi + 1u) * 4u <= devPayload.size()) {
                        uint32_t packed = 0u;
                        std::memcpy(&packed, devPayload.data() + hdr.normalOffsetBytes + size_t(vi) * 4u, 4u);
                        nrm = decodePackedNormal(packed);
                    } else if (hdr.normalFormat == static_cast<uint32_t>(scene::MeshletStreamPayloadFormat::Float32x4) &&
                               hdr.normalOffsetBytes + uint64_t(vi + 1u) * 16u <= devPayload.size()) {
                        std::memcpy(&nrm.x, devPayload.data() + hdr.normalOffsetBytes + size_t(vi) * 16u, 12u);
                    }
                }

                float4 tan(1.0f, 0.0f, 0.0f, 1.0f);
                if (hasTangent) {
                    if (hdr.tangentFormat == static_cast<uint32_t>(scene::MeshletStreamPayloadFormat::OctahedralTangent) &&
                        hdr.tangentOffsetBytes + uint64_t(vi + 1u) * 4u <= devPayload.size()) {
                        uint32_t packed = 0u;
                        std::memcpy(&packed, devPayload.data() + hdr.tangentOffsetBytes + size_t(vi) * 4u, 4u);
                        tan = decodePackedTangent(packed);
                    } else if (hdr.tangentFormat == static_cast<uint32_t>(scene::MeshletStreamPayloadFormat::Float32x4) &&
                               hdr.tangentOffsetBytes + uint64_t(vi + 1u) * 16u <= devPayload.size()) {
                        std::memcpy(&tan.x, devPayload.data() + hdr.tangentOffsetBytes + size_t(vi) * 16u, 16u);
                    }
                }

                float2 uv(0.0f, 0.0f);
                if (hasUv) {
                    std::memcpy(&uv.x, devPayload.data() + hdr.texcoord0OffsetBytes + size_t(vi) * 8u, 8u);
                }

                const int32_t cx = static_cast<int32_t>(std::floor(pos.x / kCellSize));
                const int32_t cy = static_cast<int32_t>(std::floor(pos.y / kCellSize));
                const int32_t cz = static_cast<int32_t>(std::floor(pos.z / kCellSize));
                uint32_t bestCanon = 0u;
                float bestScore = std::numeric_limits<float>::max();
                bool foundCell = false;

                for (int32_t dz = -1; dz <= 1; ++dz) {
                    for (int32_t dy = -1; dy <= 1; ++dy) {
                        for (int32_t dx = -1; dx <= 1; ++dx) {
                            auto itCell = lk.grid.find(SpatialKey{cx + dx, cy + dy, cz + dz});
                            if (itCell == lk.grid.end()) { continue; }
                            for (uint32_t cand : itCell->second) {
                                const float3 d = lk.prim->positions[cand] - pos;
                                float score = dot(d, d);
                                if (hasUv && primHasUv) {
                                    const float2 duv = lk.prim->texcoords0[cand] - uv;
                                    score += 1e-7f * dot(duv, duv);
                                }
                                if (score < bestScore) {
                                    bestScore = score;
                                    bestCanon = cand;
                                    foundCell = true;
                                }
                            }
                        }
                    }
                }
                if (!foundCell) {
                    for (uint32_t cand = 0u; cand < static_cast<uint32_t>(lk.prim->positions.size()); ++cand) {
                        const float3 d = lk.prim->positions[cand] - pos;
                        const float score = dot(d, d);
                        if (score < bestScore) {
                            bestScore = score;
                            bestCanon = cand;
                        }
                    }
                    ++nearestMatches;
                } else if (bestScore < 1e-8f) {
                    ++exactMatches;
                } else {
                    ++nearestMatches;
                }

                CharacterSkinnedStreamVertex sv{};
                sv.restPos[0] = pos.x; sv.restPos[1] = pos.y; sv.restPos[2] = pos.z; sv.restPos[3] = 0.0f;
                sv.restNormal[0] = nrm.x; sv.restNormal[1] = nrm.y; sv.restNormal[2] = nrm.z; sv.restNormal[3] = 0.0f;
                sv.restTangent[0] = tan.x; sv.restTangent[1] = tan.y; sv.restTangent[2] = tan.z; sv.restTangent[3] = tan.w;
                const uint16_t* jp = &lk.skin->joints[size_t(bestCanon) * 4u];
                const float* wp = &lk.skin->weights[size_t(bestCanon) * 4u];
                sv.weights[0] = wp[0]; sv.weights[1] = wp[1]; sv.weights[2] = wp[2]; sv.weights[3] = wp[3];
                sv.meta0[0] = uint32_t(jp[0]) | (uint32_t(jp[1]) << 16u);
                sv.meta0[1] = uint32_t(jp[2]) | (uint32_t(jp[3]) << 16u);
                sv.meta0[2] = pageIdx;
                sv.meta0[3] = vi;
                sv.meta1[0] = pagePrevBase + vi;
                sv.meta1[1] = 0u;
                sv.meta1[2] = 0u;
                sv.meta1[3] = 0u;
                if (bestCanon + 1u < lk.skin->morphOffsets.size()) {
                    const uint32_t cOff = lk.skin->morphOffsets[bestCanon];
                    const uint32_t cEnd = lk.skin->morphOffsets[bestCanon + 1u];
                    if (cEnd > cOff && cEnd <= lk.skin->morphEntries.size()) {
                        sv.meta1[1] = static_cast<uint32_t>(cpuMorphEntries.size());
                        sv.meta1[2] = cEnd - cOff;
                        cpuMorphEntries.insert(
                            cpuMorphEntries.end(),
                            lk.skin->morphEntries.begin() + cOff,
                            lk.skin->morphEntries.begin() + cEnd);
                    }
                }
                cpuVerts.push_back(sv);
                const uint16_t packedJoints[4] = {jp[0], jp[1], jp[2], jp[3]};
                const float packedWeights[4] = {wp[0], wp[1], wp[2], wp[3]};
                pipelineSkinWeightsCpu_.push_back(packStreamSkinningWeight(packedJoints, packedWeights));
            }
        }

        if (cpuVerts.empty()) {
            boundStreamPageCount_ = pageCount;
            return {};
        }

        // Upload bound vertices, clusters, prev page table, and zero-initialized prev positions buffer
        auto vBuf = createUploadDeviceBuffer(
            *device_, commandBuffer, cpuVerts.data(), cpuVerts.size() * sizeof(CharacterSkinnedStreamVertex),
            BufferUsageBits::None);
        if (!vBuf) { return makeError(vBuf.error()); }
        skinnedVerticesBuffer_ = std::move(*vBuf);

        auto cBuf = createUploadDeviceBuffer(
            *device_, commandBuffer, cpuClusters.data(), cpuClusters.size() * sizeof(CharacterSkinnedCluster),
            BufferUsageBits::None);
        if (!cBuf) { return makeError(cBuf.error()); }
        skinnedClustersBuffer_ = std::move(*cBuf);

        const CharacterMorphEntry dummyMorph{};
        auto mBuf = createUploadDeviceBuffer(
            *device_,
            commandBuffer,
            cpuMorphEntries.empty() ? &dummyMorph : cpuMorphEntries.data(),
            cpuMorphEntries.empty() ? sizeof(CharacterMorphEntry) : cpuMorphEntries.size() * sizeof(CharacterMorphEntry),
            BufferUsageBits::None);
        if (!mBuf) { return makeError(mBuf.error()); }
        morphEntriesBuffer_ = std::move(*mBuf);
        boundMorphEntryCount_ = static_cast<uint32_t>(cpuMorphEntries.size());

        const size_t weightBytes = std::max<size_t>(morphSliders_.size() * sizeof(float), 16u);
        for (auto& slot : morphWeightsUploadRing_) {
            if (!slot || slot->desc().size < weightBytes) {
                auto wRes = device_->createBuffer(BufferDesc{
                    .size = weightBytes,
                    .usage = BufferUsageBits::Storage,
                    .memoryLocation = MemoryLocation::HostUpload,
                });
                if (!wRes || !*wRes) { return makeError(wRes ? Error::Failure : wRes.error()); }
                if (slot && host_) { host_->retire(slot); }
                slot = std::shared_ptr<Buffer>(std::move(*wRes));
            }
        }

        auto ptBuf = createUploadDeviceBuffer(
            *device_, commandBuffer, prevPageTable.data(), prevPageTable.size() * sizeof(uint32_t),
            BufferUsageBits::None);
        if (!ptBuf) { return makeError(ptBuf.error()); }
        prevStreamPageTableBuffer_ = std::move(*ptBuf);

        auto ppBuf = createUploadDeviceBuffer(
            *device_, commandBuffer, nullptr, size_t(std::max(totalPrevSlots, 1u)) * sizeof(float[4]),
            BufferUsageBits::None, /*zeroFillIfNull=*/true);
        if (!ppBuf) { return makeError(ppBuf.error()); }
        prevStreamPositionsBuffer_ = std::move(*ppBuf);

        // Synchronize initial staging copies -> ComputeShader reads/writes
        const MemoryBarrierDesc initTransferBarrier{
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
        };
        if (auto r = commandBuffer.synchronize({.memory = {&initTransferBarrier, 1}}); !r) {
            return r;
        }

        boundStreamPageCount_ = pageCount;
        boundSkinnedVertexCount_ = static_cast<uint32_t>(cpuVerts.size());
        boundSkinnedClusterCount_ = static_cast<uint32_t>(cpuClusters.size());
        boundTotalPrevSlots_ = totalPrevSlots;
        streamRuntimeStates_.clear();
        resetHistoryNextFrame_ = true;
        geometryChangedThisFrame_ = true;

        if (!pipelineSkinWeightsCpu_.empty() && !bones_.empty()) {
            const uint32_t maxInst = std::max<uint32_t>(static_cast<uint32_t>(scene.renderNodes().size()) + 16u, 32u);
            std::string pipeLog;
            if (auto rInit = pipelineSkinning_.initialize(*device_, maxInst, static_cast<uint32_t>(bones_.size()), pipeLog); rInit) {
                if (pipelineSkinning_.setPageWeights(
                        *device_, pageCount, pipelineSkinPageTableCpu_, pipelineSkinWeightsCpu_, pipeLog)) {
                    pipelineSkinBoundPageCount_ = pageCount;
                }
            }
        }

        spdlog::info(
            "[CharacterRig] Bound {} stream vertices ({} exact / {} coarse-LOD), {} clusters, {} GPU morph entries across {} pages (scalpVerts={})",
            boundSkinnedVertexCount_,
            exactMatches,
            nearestMatches,
            boundSkinnedClusterCount_,
            boundMorphEntryCount_,
            dynamicPages_.size(),
            scalpVertexCount_);
    }

    if (boundSkinnedVertexCount_ == 0u || dynamicPages_.empty()) {
        return {};
    }

    // Check which dynamic pages are currently resident & whether any newly streamed in for THIS streamRuntime!
    auto& rtState = streamRuntimeStates_[&streamRuntime];
    if (rtState.pageBufferPtr != pageBuffer || rtState.lastResidentPageOffset.size() != boundStreamPageCount_) {
        rtState.pageBufferPtr = pageBuffer;
        rtState.lastResidentPageOffset.assign(boundStreamPageCount_, UINT64_MAX);
        rtState.needsInitialSkin = true;
        rtState.prevFrameMoved = false;
        rtState.lastPoseVersionSkinned = UINT64_MAX;
    }

    const auto& residency = streamRuntime.residency();
    std::vector<uint32_t> residentDynamicPages;
    std::vector<uint32_t> newlyResidentDynamicPages;
    residentDynamicPages.reserve(dynamicPages_.size());
    bool anyNewlyResident = false;

    for (uint32_t p : dynamicPages_) {
        if (residency.pageResident(p)) {
            residentDynamicPages.push_back(p);
            const uint64_t off = residency.deviceOffsetForPage(p);
            if (p < rtState.lastResidentPageOffset.size() && rtState.lastResidentPageOffset[p] != off) {
                rtState.lastResidentPageOffset[p] = off;
                newlyResidentDynamicPages.push_back(p);
                anyNewlyResident = true;
            }
        } else if (p < rtState.lastResidentPageOffset.size()) {
            rtState.lastResidentPageOffset[p] = UINT64_MAX;
        }
    }

    if (pipelineSkinningActive_) {
        streamRuntime.setStreamSkinningView({});
        pipelineSkinningActive_ = false;
        rtState.needsInitialSkin = true;
    }

    const bool needPoseSkin = rtState.needsInitialSkin ||
        (rtState.lastPoseVersionSkinned != poseVersion_) ||
        resetHistoryNextFrame_;
    const bool needStreamDispatch = !residentDynamicPages.empty() &&
        (needPoseSkin || anyNewlyResident || rtState.prevFrameMoved);

    if (!needStreamDispatch) {
        return {};
    }

    // Reuse bone palette & effective morph weights uploaded in recordPreGraph (or upload now if invoked directly)
    if (auto r = ensureBonePaletteUploaded(commandBuffer); !r) { return r; }
    if (auto r = ensureMorphWeightsUploaded(commandBuffer); !r) { return r; }
    std::shared_ptr<Buffer> boneBuf = boneDataUploadRing_[boneRingCursor_];
    std::shared_ptr<Buffer> morphWeightBuf = morphWeightsUploadRing_[boneRingCursor_];
    if (auto r = commandBuffer.retainResource(morphEntriesBuffer_); !r) { return r; }
    if (auto r = commandBuffer.retainResource(skinnedVerticesBuffer_); !r) { return r; }
    if (auto r = commandBuffer.retainResource(skinnedClustersBuffer_); !r) { return r; }
    if (auto r = commandBuffer.retainResource(prevStreamPositionsBuffer_); !r) { return r; }
    if (auto r = commandBuffer.retainResource(prevStreamPageTableBuffer_); !r) { return r; }

    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) {
        return makeError(registry.error());
    }
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(commandBuffer));

    const uint32_t pageWordCount = static_cast<uint32_t>(pageBuffer->desc().size / sizeof(uint32_t));
    const uint32_t useDqs = controls_.useDualQuaternionSkinning ? 1u : 0u;
    const uint32_t resetHist = resetHistoryNextFrame_ ? 1u : 0u;
    const uint32_t morphActive = (controls_.enabled && boundMorphEntryCount_ > 0u && hasActiveMorphs()) ? 1u : 0u;

    // ------------------------------------------------------------------------
    // Stage A+B: In-place GPU Sparse Morph + DQS Skinning + Cluster Sphere/Cone Refit
    // ------------------------------------------------------------------------
    if (auto r = streamRuntime.cmdBeginDynamicPageWrite(commandBuffer); !r) {
        return r;
    }

    CharacterSkinStreamParams sp{};
    sp.bones = writer.bufferSpan<CharacterBoneSkinData>(boneBuf.get());
    sp.vertices = writer.bufferSpan<CharacterSkinnedStreamVertex>(skinnedVerticesBuffer_.get());
    sp.streamPageTable = writer.bufferSpan<uint32_t[2]>(pageTableBuffer);
    sp.streamPages = writer.bufferSpan<uint32_t>(pageBuffer);
    sp.prevPositions = writer.bufferSpan<float[4]>(prevStreamPositionsBuffer_.get());
    sp.morphEntries = writer.bufferSpan<CharacterMorphEntry>(morphEntriesBuffer_.get());
    sp.morphWeights = writer.bufferSpan<float>(morphWeightBuf.get());
    sp.vertexCount = boundSkinnedVertexCount_;
    sp.boneCount = static_cast<uint32_t>(bones_.size());
    sp.pageCount = boundStreamPageCount_;
    sp.pageWordCount = pageWordCount;
    sp.resetHistory = resetHist;
    sp.useDualQuaternion = useDqs;
    sp.morphActive = morphActive;
    sp.morphSliderCount = static_cast<uint32_t>(morphSliders_.size());

    auto encSkin = writer.encode(sp, kCharacterSkinStreamABI);
    if (!encSkin) { return makeError(encSkin.error()); }
    const uint32_t skinGroups = (boundSkinnedVertexCount_ + 63u) / 64u;
    if (auto r = skinStreamKernel_.dispatch(commandBuffer, *encSkin, skinGroups, 1u, 1u); !r) {
        return r;
    }

    // Barrier: Skin write -> Refit read/write & Deferred prevPositions read
    const MemoryBarrierDesc skinToRefit{
        .before = {PipelineStageBits::ComputeShader, AccessBits::ShaderWrite},
        .after = {PipelineStageBits::ComputeShader, AccessBits::ShaderRead | AccessBits::ShaderWrite},
    };
    if (auto r = commandBuffer.synchronize({.memory = {&skinToRefit, 1}}); !r) {
        return r;
    }

    if (boundSkinnedClusterCount_ > 0u) {
        CharacterRefitClustersParams rp{};
        rp.clusters = writer.bufferSpan<CharacterSkinnedCluster>(skinnedClustersBuffer_.get());
        rp.streamPageTable = writer.bufferSpan<uint32_t[2]>(pageTableBuffer);
        rp.streamPages = writer.bufferSpan<uint32_t>(pageBuffer);
        rp.clusterCount = boundSkinnedClusterCount_;
        rp.pageCount = boundStreamPageCount_;
        rp.pageWordCount = pageWordCount;

        auto encRefit = writer.encode(rp, kCharacterRefitClustersABI);
        if (!encRefit) { return makeError(encRefit.error()); }
        if (auto r = refitClustersKernel_.dispatch(commandBuffer, *encRefit, boundSkinnedClusterCount_, 1u, 1u); !r) {
            return r;
        }
    }

    // M5.4C Sync same-frame dynamic rigid prop matrices & visibility into MeshletStreamRuntime (TLAS + raster + bounds)
    if (!propLanternNodes_.empty() || !propStaffNodes_.empty()) {
        std::vector<MeshletStreamRuntime::DynamicInstanceTransformOverride> propOverrides;
        propOverrides.reserve(propLanternNodes_.size() + propStaffNodes_.size());
        auto appendProps = [&](const std::vector<DynamicPropNodeRecord>& list) {
            for (const auto& rec : list) {
                propOverrides.push_back(MeshletStreamRuntime::DynamicInstanceTransformOverride{
                    .renderNodeIndex = rec.renderNodeIndex,
                    .worldMatrix = rec.currWorldMatrix,
                    .visible = rec.currVisible,
                });
            }
        };
        appendProps(propLanternNodes_);
        appendProps(propStaffNodes_);
        if (auto rProp = streamRuntime.updateDynamicInstanceTransforms(propOverrides, &commandBuffer); !rProp) {
            return rProp;
        }
    }

    const bool clasRefreshNeeded = needPoseSkin || anyNewlyResident;
    const std::span<const uint32_t> pagesToRefresh = needPoseSkin
        ? std::span<const uint32_t>(residentDynamicPages)
        : std::span<const uint32_t>(newlyResidentDynamicPages);
    const float rootTravelDist = length(rootWorldPos_);
    const float dynamicBoundsMargin = (rootTravelDist > 1e-3f) ? (rootTravelDist + 0.55f) : 0.0f;
    if (auto r = streamRuntime.cmdEndDynamicPageWrite(
            commandBuffer, pagesToRefresh, clasRefreshNeeded, dynamicBoundsMargin); !r) {
        return r;
    }

    rtState.prevFrameMoved = needPoseSkin;
    rtState.needsInitialSkin = false;
    rtState.lastPoseVersionSkinned = poseVersion_;
    prevFrameMoved_ = needPoseSkin;
    geometryChangedThisFrame_ = false;
    resetHistoryNextFrame_ = false;
    return {};
}

uint32_t CharacterRigSubsystem::transformGroomAutoColliders(
    const scene::Scene* scene,
    std::span<const GroomSimColliderCapsule> restColliders,
    GroomSimColliderCapsule (&outColliders)[kGroomMaxColliders]) const
{
    const uint32_t count = static_cast<uint32_t>(std::min<size_t>(restColliders.size(), kGroomMaxColliders));
    if (count == 0u) {
        return 0u;
    }
    if (!hasActiveRigForScene(scene) || currentSkinMats_.empty()) {
        for (uint32_t i = 0u; i < count; ++i) {
            outColliders[i] = restColliders[i];
        }
        return count;
    }

    // Anatomical slot assignment matching GroomSubsystem::fitAnatomicalHeadColliders:
    //   0: Cranium, 1: Mid-Face/Cheeks, 2: Jaw/Chin, 3: Lower Occiput -> Head
    //   4: Neck capsule -> Neck
    //   5: Shoulders/Upper Chest capsule -> Spine2
    //   6: Upper Back/Trapezius capsule -> Spine1 (or Spine2 fallback)
    auto worldSkinForBone = [&](int32_t boneIdx) -> float4x4 {
        if (boneIdx < 0 || static_cast<size_t>(boneIdx) >= currentSkinMats_.size()) {
            return float4x4::Identity();
        }
        return headNodeWorldMatrix_ * currentSkinMats_[boneIdx] * headNodeWorldMatrixInv_;
    };

    const float4x4 headM = worldSkinForBone(bHead_);
    const float4x4 neckM = worldSkinForBone(bNeck_ >= 0 ? bNeck_ : bHead_);
    const float4x4 spine2M = worldSkinForBone(bSpine2_ >= 0 ? bSpine2_ : (bNeck_ >= 0 ? bNeck_ : bHead_));
    const float4x4 spine1M = worldSkinForBone(bSpine1_ >= 0 ? bSpine1_ : bSpine2_);

    for (uint32_t i = 0u; i < count; ++i) {
        GroomSimColliderCapsule c = restColliders[i];
        const float4x4& m = (i <= 3u) ? headM : (i == 4u ? neckM : (i == 5u ? spine2M : spine1M));
        const float4 p0 = m * float4(c.p0Radius[0], c.p0Radius[1], c.p0Radius[2], 1.0f);
        c.p0Radius[0] = p0.x;
        c.p0Radius[1] = p0.y;
        c.p0Radius[2] = p0.z;
        if (c.p0Radius[3] >= 0.0f) {
            // Capsule (p0..p1): transform p1 as well! (Ellipsoid p0Radius.w < 0 keeps p1Radius as radii)
            const float4 p1 = m * float4(c.p1Radius[0], c.p1Radius[1], c.p1Radius[2], 1.0f);
            c.p1Radius[0] = p1.x;
            c.p1Radius[1] = p1.y;
            c.p1Radius[2] = p1.z;
        }
        outColliders[i] = c;
    }
    return count;
}

} // namespace metallic::render
