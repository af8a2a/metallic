#include "Runtime/Render/Subsystem/CharacterRigSubsystem.h"

#include "Runtime/Render/Core/ShaderRegistry.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Streamer/MeshletStreamRuntime.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"
#include "Runtime/Scene/MeshletStreamAsset.h"
#include "Runtime/Scene/SceneComponents.h"
#include "Runtime/Scene/SceneDocument.h"

#include <json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <array>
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

bool uploadHostBuffer(Buffer* buffer, const void* data, size_t size)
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
        if (!uploadHostBuffer(staging.get(), data, size)) {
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
        if (!uploadHostBuffer(staging.get(), zeros.data(), allocSize)) {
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
        if (skinnedVerticesBuffer_) { host_->retire(skinnedVerticesBuffer_); skinnedVerticesBuffer_.reset(); }
        if (skinnedClustersBuffer_) { host_->retire(skinnedClustersBuffer_); skinnedClustersBuffer_.reset(); }
        if (morphEntriesBuffer_) { host_->retire(morphEntriesBuffer_); morphEntriesBuffer_.reset(); }
        if (prevStreamPositionsBuffer_) { host_->retire(prevStreamPositionsBuffer_); prevStreamPositionsBuffer_.reset(); }
        if (prevStreamPageTableBuffer_) { host_->retire(prevStreamPageTableBuffer_); prevStreamPageTableBuffer_.reset(); }
        if (scalpRestSkinBuffer_) { host_->retire(scalpRestSkinBuffer_); scalpRestSkinBuffer_.reset(); }
        if (scalpCurrPrevBuffer_) { host_->retire(scalpCurrPrevBuffer_); scalpCurrPrevBuffer_.reset(); }
    } else {
        for (auto& b : boneDataUploadRing_) { b.reset(); }
        for (auto& b : morphWeightsUploadRing_) { b.reset(); }
        skinnedVerticesBuffer_.reset();
        skinnedClustersBuffer_.reset();
        morphEntriesBuffer_.reset();
        prevStreamPositionsBuffer_.reset();
        prevStreamPageTableBuffer_.reset();
        scalpRestSkinBuffer_.reset();
        scalpCurrPrevBuffer_.reset();
    }
    observedScene_ = nullptr;
    observedSceneIdentity_ = 0;
    rigLoaded_ = false;
    loadedRigName_.clear();
    xpmsseBoneCount_ = 0u;
    poseDirty_ = true;
    resetHistoryNextFrame_ = true;
    geometryChangedThisFrame_ = true;
    prevFrameMoved_ = false;
    bonePaletteUploadedThisFrame_ = false;
    scalpResetPending_ = true;
    animTimeSeconds_ = 0.0f;
    manifestHighHeelMode_ = HighHeelPostureMode::Flat;
    manifestHighHeelLiftMeters_ = 0.0f;
    lastProceduralLiftMeters_ = 0.0f;
    poseSignatureHash_ = 0;
    bones_.clear();
    meshSkins_.clear();
    morphSliders_.clear();
    morphWeights_.clear();
    currentWorldMats_.clear();
    currentSkinMats_.clear();
    cpuBoneSkinData_.clear();
    bRoot_ = bCom_ = bPelvis_ = -1;
    bSpine_ = bSpine1_ = bSpine2_ = bNeck_ = bHead_ = -1;
    bLClav_ = bLUArm_ = bLFArm_ = bLHand_ = -1;
    bRClav_ = bRUArm_ = bRFArm_ = bRHand_ = -1;
    bLThigh_ = bLCalf_ = bLFoot_ = bLToe_ = -1;
    bRThigh_ = bRCalf_ = bRFoot_ = bRToe_ = -1;
    leftFingerBones_.clear();
    rightFingerBones_.clear();
    boundStreamRuntime_ = nullptr;
    boundStreamPageCount_ = 0;
    boundSkinnedVertexCount_ = 0;
    boundSkinnedClusterCount_ = 0;
    boundMorphEntryCount_ = 0;
    boundTotalPrevSlots_ = 0;
    dynamicPages_.clear();
    lastResidentPageOffset_.clear();
    scalpVertexCount_ = 0;
    headNodeWorldMatrix_ = float4x4::Identity();
    headNodeWorldMatrixInv_ = float4x4::Identity();
    scalpPublishedOnce_ = false;
}

void CharacterRigSubsystem::shutdown()
{
    clearRigData();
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

Buffer* CharacterRigSubsystem::prevStreamPositionsBuffer(const scene::Scene* scene) const
{
    return hasActiveRigForScene(scene) ? prevStreamPositionsBuffer_.get() : nullptr;
}

Buffer* CharacterRigSubsystem::prevStreamPageTableBuffer(const scene::Scene* scene) const
{
    return hasActiveRigForScene(scene) ? prevStreamPageTableBuffer_.get() : nullptr;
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

void CharacterRigSubsystem::applyMorphPreset(std::span<const std::pair<std::string_view, float>> overrides)
{
    std::fill(morphWeights_.begin(), morphWeights_.end(), 0.0f);
    for (const auto& [name, val] : overrides) {
        for (const auto& s : morphSliders_) {
            if (s.name == name) {
                morphWeights_[s.index] = std::clamp(val, s.minValue, s.maxValue);
                break;
            }
        }
    }
    poseDirty_ = true;
}

bool CharacterRigSubsystem::hasActiveMorphs() const
{
    for (float w : morphWeights_) {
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
    st.customBoneCount = bones_.size() > xpmsseBoneCount_ ? static_cast<uint32_t>(bones_.size() - xpmsseBoneCount_) : 0u;
    st.matchedMeshCount = static_cast<uint32_t>(meshSkins_.size());
    st.skinnedVertexCount = boundSkinnedVertexCount_;
    st.morphEntryCount = boundMorphEntryCount_;
    st.manifestHighHeelMode = manifestHighHeelMode_;
    st.manifestHighHeelLiftMeters = manifestHighHeelLiftMeters_;
    st.effectiveProceduralLiftMeters = lastProceduralLiftMeters_;
    return st;
}

std::filesystem::path CharacterRigSubsystem::locateRigManifest(const scene::Scene& scene)
{
    auto tryDirStem = [](const std::filesystem::path& dir, const std::string& stem) -> std::filesystem::path {
        if (dir.empty() || stem.empty()) {
            return {};
        }
        std::filesystem::path candidate = dir / (stem + ".mcrig.json");
        std::error_code ec;
        if (std::filesystem::is_regular_file(candidate, ec)) {
            return candidate;
        }
        return {};
    };

    const std::filesystem::path& sceneFile = scene.filename();
    if (sceneFile.empty()) {
        return {};
    }
    const std::string name = sceneFile.filename().string();
    const std::filesystem::path dir = sceneFile.parent_path();
    static constexpr std::string_view kMetallicSceneSuffix = ".metallic_scene.json";
    if (name.size() > kMetallicSceneSuffix.size() && name.ends_with(kMetallicSceneSuffix)) {
        const std::string stem = name.substr(0, name.size() - kMetallicSceneSuffix.size());
        if (auto p = tryDirStem(dir, stem); !p.empty()) {
            return p;
        }
    }
    const std::string stem = sceneFile.stem().string();
    if (auto p = tryDirStem(dir, stem); !p.empty()) {
        return p;
    }
    // Single-source v3 scenes store character GLB in <LocalCharacters>/<Char>/<Char>.glb
    // while the .mcrig.json sits beside the .metallic_scene.json in <LocalCharacters>/.
    if (dir.has_parent_path()) {
        if (auto p = tryDirStem(dir.parent_path(), stem); !p.empty()) {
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
    bLThigh_  = findBone("NPC L Thigh [LThg]");
    bLCalf_   = findBone("NPC L Calf [LClf]");
    bLFoot_   = findBone("NPC L Foot [Lft ]");
    bLToe_    = findBone("NPC L Toe0 [LToe]");
    bRThigh_  = findBone("NPC R Thigh [RThg]");
    bRCalf_   = findBone("NPC R Calf [RClf]");
    bRFoot_   = findBone("NPC R Foot [Rft ]");
    bRToe_    = findBone("NPC R Toe0 [RToe]");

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
    morphWeights_.assign(morphSliders_.size(), 0.0f);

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
                } else if (!mcMorphBytes.empty() && mcJson.contains("morphCatalog") && mcJson["morphCatalog"].is_object()) {
                    // Bare-character fallback: map _Body / _Hands / _Feet directly to mcchar morphCatalog
                    std::string partKey;
                    if (meshName.ends_with("_Body")) { partKey = "body"; }
                    else if (meshName.ends_with("_Hands")) { partKey = "hands"; }
                    else if (meshName.ends_with("_Feet")) { partKey = "feet"; }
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

    // Apply any configured initial morph overrides (e.g. CLI --morph flags)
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

    spdlog::info(
        "[CharacterRig] Loaded '{}' ({} XPMSSE + {} custom = {} bones, {} matched / {} unmatched meshes, {} sliders / {} morph entries, hhMode={}, hhLift={:.4f}m)",
        rigPath.filename().string(),
        xpmsseCount,
        customCount,
        bones_.size(),
        matchedMeshes,
        unmatchedMeshes,
        morphSliders_.size(),
        totalLoadedMorphEntries,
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
    float poleForwardBias) const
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

    // Pole vector points forward (+Z) with slight lateral bias so knees track naturally over toes
    float3 poleDir(poleForwardBias, 0.0f, 1.0f);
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
        localMats[thighIdx] = localMats[thighIdx] * dLocal;
        refreshSubtree(thighIdx);
    }

    // 2. Rotate Calf so (B_cur -> C_cur) aligns with (B_cur -> desiredFoot)
    {
        const float3 Bcur = matrixTranslation(worldMats[calfIdx]);
        const float3 Ccur = matrixTranslation(worldMats[footIdx]);
        const float4x4 dR = makeRotationFromTo(Ccur - Bcur, desiredFoot - Bcur);
        const float4x4 Rcur = orthonormalize3x3(worldMats[calfIdx]);
        const float4x4 dLocal = transpose3x3(Rcur) * dR * Rcur;
        localMats[calfIdx] = localMats[calfIdx] * dLocal;
        refreshSubtree(calfIdx);
    }

    (void)toeIdx;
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

    // Compute exact deterministic pose hash so static captures skip redundant CLAS rebuilds
    struct PoseParamsKey {
        uint8_t enabled;
        uint8_t preset;
        uint8_t hhMode;
        uint8_t legIk;
        uint8_t dqs;
        uint8_t breathing;
        float procHeel;
        float breathPhase;
    };
    const float breathPhase = controls_.breathingEnabled
        ? std::sin(2.0f * kPi * controls_.breathingRateHz * t) * controls_.breathingAmplitude
        : 0.0f;
    const PoseParamsKey key{
        uint8_t(controls_.enabled ? 1 : 0),
        static_cast<uint8_t>(controls_.posePreset),
        static_cast<uint8_t>(hhMode),
        uint8_t(controls_.legIkEnabled ? 1 : 0),
        uint8_t(controls_.useDualQuaternionSkinning ? 1 : 0),
        uint8_t(controls_.breathingEnabled ? 1 : 0),
        controls_.proceduralHeelHeightMeters,
        std::round(breathPhase * 10000.0f),
    };
    uint64_t sig = fnv1aHashBytes(&key, sizeof(key));
    if (!morphWeights_.empty()) {
        sig = fnv1aHashBytes(morphWeights_.data(), morphWeights_.size() * sizeof(float), sig);
    }
    if (!poseDirty_ && sig == poseSignatureHash_ && !resetHistoryNextFrame_) {
        if (controls_.fixedTimeSeconds < 0.0f && controls_.breathingEnabled) {
            animTimeSeconds_ += dtSeconds;
        }
        return;
    }
    poseSignatureHash_ = sig;
    poseDirty_ = false;
    outGeometryChanged = true;

    const size_t n = bones_.size();
    if (!controls_.enabled) {
        lastProceduralLiftMeters_ = 0.0f;
        for (size_t i = 0; i < n; ++i) {
            currentWorldMats_[i] = bones_[i].restWorld;
            currentSkinMats_[i] = float4x4::Identity();
            cpuBoneSkinData_[i] = packBoneSkinData(float4x4::Identity());
        }
        return;
    }

    std::vector<float4x4> localMats(n);
    for (size_t i = 0; i < n; ++i) {
        localMats[i] = bones_[i].restLocal;
    }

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
    float leftFootLatOffset = 0.0f;
    float rightFootLatOffset = 0.0f;
    float leftFootYawDeg = 0.0f;
    float rightFootYawDeg = 0.0f;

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
    }

    // ------------------------------------------------------------------------
    // Stage 3: Subtle Live Thoracic Breathing Layer (even in BindAPose if enabled)
    // ------------------------------------------------------------------------
    if (controls_.breathingEnabled && std::abs(breathPhase) > 1e-6f) {
        const float bp = breathPhase;
        applyWorldDeltaRotation(localMats, bSpine1_, float3(1.0f, 0.0f, 0.0f), -0.9f * bp * kDegToRad);
        applyWorldDeltaRotation(localMats, bSpine2_, float3(1.0f, 0.0f, 0.0f), -1.3f * bp * kDegToRad);
        applyWorldDeltaRotation(localMats, bLClav_,  float3(0.0f, 0.0f, 1.0f),  0.8f * bp * kDegToRad);
        applyWorldDeltaRotation(localMats, bRClav_,  float3(0.0f, 0.0f, 1.0f), -0.8f * bp * kDegToRad);
        // Subtle head counter-stabilization so gaze stays calm while chest breathes
        applyWorldDeltaRotation(localMats, bHead_,   float3(1.0f, 0.0f, 0.0f),  1.2f * bp * kDegToRad);
    }

    // Apply COM translation in world space (conjugating through parent of COM)
    if (bCom_ >= 0 && (std::abs(comShift.x) > 1e-6f || std::abs(comShift.y) > 1e-6f || std::abs(comShift.z) > 1e-6f)) {
        const int32_t p = bones_[bCom_].parent;
        const float4x4 RparentT = (p >= 0) ? transpose3x3(orthonormalize3x3(bones_[p].restWorld)) : float4x4::Identity();
        const float4 dLocal = RparentT * float4(comShift.x, comShift.y, comShift.z, 0.0f);
        localMats[bCom_].AddTranslation(float3(dLocal.x, dLocal.y, dLocal.z));
    }

    // Forward Kinematics pass 1
    auto runFk = [&]() {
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

    // ------------------------------------------------------------------------
    // Stage 4: 2-Bone Analytical Leg IK + Ground Pinning + Foot Leveling
    // ------------------------------------------------------------------------
    const bool applyLegIk = controls_.legIkEnabled &&
        (controls_.posePreset != CharacterPosePreset::BindAPose || proceduralLift > 1e-4f);

    if (applyLegIk && bLThigh_ >= 0 && bLCalf_ >= 0 && bLFoot_ >= 0 &&
        bRThigh_ >= 0 && bRCalf_ >= 0 && bRFoot_ >= 0) {
        const float3 restLFoot = matrixTranslation(bones_[bLFoot_].restWorld);
        const float3 restRFoot = matrixTranslation(bones_[bRFoot_].restWorld);

        const float3 targetLFoot(
            restLFoot.x + leftFootLatOffset,
            restLFoot.y + proceduralLift,
            restLFoot.z + leftFootFwdOffset);
        const float3 targetRFoot(
            restRFoot.x + rightFootLatOffset,
            restRFoot.y + proceduralLift,
            restRFoot.z);

        solveTwoBoneLegIk(currentWorldMats_, localMats, bLThigh_, bLCalf_, bLFoot_, bLToe_, targetLFoot, +0.10f);
        solveTwoBoneLegIk(currentWorldMats_, localMats, bRThigh_, bRCalf_, bRFoot_, bRToe_, targetRFoot, -0.10f);

        // Keep both feet flat on floor (+ procedural plantarflexion + optional turnout yaw)
        auto levelFoot = [&](int32_t footIdx, int32_t toeIdx, float yawDeg) {
            if (footIdx < 0) { return; }
            const float4x4 RdesiredFoot =
                makeRotationAxisAngle(float3(0.0f, 1.0f, 0.0f), yawDeg * kDegToRad) *
                makeRotationAxisAngle(float3(1.0f, 0.0f, 0.0f), anklePlantarRad) *
                orthonormalize3x3(bones_[footIdx].restWorld);
            const float4x4 Rcur = orthonormalize3x3(currentWorldMats_[footIdx]);
            const float4x4 dLocal = transpose3x3(Rcur) * RdesiredFoot;
            localMats[footIdx] = localMats[footIdx] * dLocal;
            if (toeIdx >= 0 && anklePlantarRad > 1e-5f) {
                // Counter-dorsiflex toes so the forefoot stays flush on Y=0!
                applyWorldDeltaRotation(localMats, toeIdx, float3(1.0f, 0.0f, 0.0f), -anklePlantarRad * 0.85f);
            }
        };
        levelFoot(bLFoot_, bLToe_, leftFootYawDeg);
        levelFoot(bRFoot_, bRToe_, rightFootYawDeg);

        runFk();
    } else if (anklePlantarRad > 1e-5f) {
        // Pure ankle high-heel without Leg IK (e.g., BindAPose + --procedural-heel)
        applyWorldDeltaRotation(localMats, bLFoot_, float3(1.0f, 0.0f, 0.0f),  anklePlantarRad);
        applyWorldDeltaRotation(localMats, bRFoot_, float3(1.0f, 0.0f, 0.0f),  anklePlantarRad);
        applyWorldDeltaRotation(localMats, bLToe_,  float3(1.0f, 0.0f, 0.0f), -anklePlantarRad * 0.85f);
        applyWorldDeltaRotation(localMats, bRToe_,  float3(1.0f, 0.0f, 0.0f), -anklePlantarRad * 0.85f);
        runFk();
    }

    // ------------------------------------------------------------------------
    // Stage 5: Compute Skinning Palette W_curr * IBM + Pack Dual Quaternions
    // ------------------------------------------------------------------------
    for (size_t i = 0; i < n; ++i) {
        currentSkinMats_[i] = currentWorldMats_[i] * bones_[i].invBind;
        cpuBoneSkinData_[i] = packBoneSkinData(currentSkinMats_[i]);
    }

    if (controls_.fixedTimeSeconds < 0.0f && controls_.breathingEnabled) {
        animTimeSeconds_ += dtSeconds;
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
    }
    lastFrameIndex_ = context.frameIndex;

    bool geomChanged = false;
    evaluatePose(dt, geomChanged);
    if (geomChanged) {
        geometryChangedThisFrame_ = true;
        changes = changes | RenderChangeBits::Geometry;
    }
    bonePaletteUploadedThisFrame_ = false;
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
        if (!uploadHostBuffer(boneBuf.get(), cpuBoneSkinData_.data(), cpuBoneSkinData_.size() * sizeof(CharacterBoneSkinData))) {
            return makeError(Error::Failure);
        }
        commandBuffer.hostWriteBarrier();
        bonePaletteUploadedThisFrame_ = true;
    }
    return commandBuffer.retainResource(boneDataUploadRing_[boneRingCursor_]);
}

Result<> CharacterRigSubsystem::ensureScalpBridgeBuilt(CommandBuffer& commandBuffer, const scene::Scene& scene)
{
    if (scalpRestSkinBuffer_ && scalpCurrPrevBuffer_ && scalpVertexCount_ > 0u) {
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
    }

    auto srBuf = createUploadDeviceBuffer(
        *device_, commandBuffer, scalpVerts.data(),
        scalpVerts.size() * sizeof(CharacterSkinnedScalpVertex),
        BufferUsageBits::None);
    if (!srBuf) { return makeError(srBuf.error()); }
    scalpRestSkinBuffer_ = std::move(*srBuf);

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
    if (auto r = ensureScalpBridgeBuilt(cmd, *scene); !r) { return r; }

    const bool needScalp = (scalpVertexCount_ > 0u && scalpRestSkinBuffer_ && scalpCurrPrevBuffer_) &&
        (geometryChangedThisFrame_ || resetHistoryNextFrame_ || scalpResetPending_ || !scalpPublishedOnce_ || prevFrameMoved_);
    if (!needScalp) {
        if (scalpCurrPrevBuffer_) {
            if (auto r = cmd.retainResource(scalpCurrPrevBuffer_); !r) { return r; }
        }
        return {};
    }
    if (auto r = cmd.retainResource(scalpRestSkinBuffer_); !r) { return r; }
    if (auto r = cmd.retainResource(scalpCurrPrevBuffer_); !r) { return r; }

    auto registry = ResourceRegistry::forDevice(*device_);
    if (!registry) { return makeError(registry.error()); }
    ParameterWriter writer(*device_, **registry, RenderFrameContext::from(cmd));

    CharacterPublishScalpParams gp{};
    gp.bones = writer.bufferSpan<CharacterBoneSkinData>(boneDataUploadRing_[boneRingCursor_].get());
    gp.scalpVertices = writer.bufferSpan<CharacterSkinnedScalpVertex>(scalpRestSkinBuffer_.get());
    gp.outScalpCurrPrev = writer.bufferSpan<float[4]>(scalpCurrPrevBuffer_.get());
    gp.vertexCount = scalpVertexCount_;
    gp.boneCount = static_cast<uint32_t>(bones_.size());
    gp.resetHistory = (!scalpPublishedOnce_ || scalpResetPending_ || resetHistoryNextFrame_) ? 1u : 0u;
    gp.useDualQuaternion = controls_.useDualQuaternionSkinning ? 1u : 0u;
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

Result<> CharacterRigSubsystem::recordGpuDeform(
    CommandBuffer& commandBuffer,
    const scene::Scene& scene,
    MeshletStreamRuntime& streamRuntime,
    std::string& log)
{
    if (!hasActiveRigForScene(&scene) || !device_) {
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

    // Lazily build stream-page vertex/cluster binding + GPU buffers on first encounter of this streamRuntime
    if (boundStreamRuntime_ != &streamRuntime ||
        boundStreamPageCount_ != streamRuntime.asset().pageCount() ||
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
        lastResidentPageOffset_.clear();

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
            }
        }

        if (cpuVerts.empty()) {
            boundStreamRuntime_ = &streamRuntime;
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

        boundStreamRuntime_ = &streamRuntime;
        boundStreamPageCount_ = pageCount;
        boundSkinnedVertexCount_ = static_cast<uint32_t>(cpuVerts.size());
        boundSkinnedClusterCount_ = static_cast<uint32_t>(cpuClusters.size());
        boundTotalPrevSlots_ = totalPrevSlots;
        lastResidentPageOffset_.assign(pageCount, UINT64_MAX);
        resetHistoryNextFrame_ = true;
        geometryChangedThisFrame_ = true;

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

    // Check which dynamic pages are currently resident & whether any newly streamed in!
    const auto& residency = streamRuntime.residency();
    std::vector<uint32_t> residentDynamicPages;
    std::vector<uint32_t> newlyResidentDynamicPages;
    residentDynamicPages.reserve(dynamicPages_.size());
    bool anyNewlyResident = false;

    for (uint32_t p : dynamicPages_) {
        if (residency.pageResident(p)) {
            residentDynamicPages.push_back(p);
            const uint64_t off = residency.deviceOffsetForPage(p);
            if (p < lastResidentPageOffset_.size() && lastResidentPageOffset_[p] != off) {
                lastResidentPageOffset_[p] = off;
                newlyResidentDynamicPages.push_back(p);
                anyNewlyResident = true;
            }
        } else if (p < lastResidentPageOffset_.size()) {
            lastResidentPageOffset_[p] = UINT64_MAX;
        }
    }

    const bool needPoseSkin = geometryChangedThisFrame_ || resetHistoryNextFrame_;
    const bool needStreamDispatch = !residentDynamicPages.empty() &&
        (needPoseSkin || anyNewlyResident || prevFrameMoved_);

    if (!needStreamDispatch) {
        return {};
    }

    // Reuse bone palette uploaded in recordPreGraph (or upload now if invoked directly)
    if (auto r = ensureBonePaletteUploaded(commandBuffer); !r) { return r; }
    std::shared_ptr<Buffer> boneBuf = boneDataUploadRing_[boneRingCursor_];
    std::shared_ptr<Buffer> morphWeightBuf = morphWeightsUploadRing_[boneRingCursor_];
    const float zeroWeight = 0.0f;
    if (!uploadHostBuffer(
            morphWeightBuf.get(),
            morphWeights_.empty() ? &zeroWeight : morphWeights_.data(),
            morphWeights_.empty() ? sizeof(float) : morphWeights_.size() * sizeof(float))) {
        return makeError(Error::Failure);
    }
    commandBuffer.hostWriteBarrier();
    if (auto r = commandBuffer.retainResource(morphWeightBuf); !r) { return r; }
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

    const bool clasRefreshNeeded = needPoseSkin || anyNewlyResident;
    const std::span<const uint32_t> pagesToRefresh = needPoseSkin
        ? std::span<const uint32_t>(residentDynamicPages)
        : std::span<const uint32_t>(newlyResidentDynamicPages);
    if (auto r = streamRuntime.cmdEndDynamicPageWrite(commandBuffer, pagesToRefresh, clasRefreshNeeded); !r) {
        return r;
    }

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
