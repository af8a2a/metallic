#include "Runtime/Render/Subsystem/GroomSubsystem.h"
#include "Runtime/Render/GAPI/RHI.h"
#include "Runtime/Render/Subsystem/RenderWorld.h"

#include "Runtime/Material/MaterialAsset.h"
#include "json.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>

namespace metallic::render {
namespace {

constexpr uint32_t kMinSegmentBufferCapacity = 4096u;

std::filesystem::path resolveGroomAssetPath(const std::filesystem::path& rawPath)
{
    std::filesystem::path resolved = rawPath;
    if (resolved.is_relative()) {
        resolved = std::filesystem::path(PROJECT_SOURCE_DIR) / resolved;
    }
    std::error_code ec;
    const auto canonical = std::filesystem::weakly_canonical(resolved, ec);
    return ec ? resolved.lexically_normal() : canonical;
}

bool matricesEqual(const float4x4& lhs, const float4x4& rhs)
{
    for (int i = 0; i < 16; ++i) {
        if (std::abs(lhs.a[i] - rhs.a[i]) > 1e-6f) {
            return false;
        }
    }
    return true;
}

float3 transformPoint(const float4x4& m, const std::array<float, 3>& p)
{
    const float4 v = m * float4(p[0], p[1], p[2], 1.0f);
    return float3(v.x, v.y, v.z);
}

float computeRadiusScale(const float4x4& m)
{
    const float4 c0 = m * float4(1.0f, 0.0f, 0.0f, 0.0f);
    const float4 c1 = m * float4(0.0f, 1.0f, 0.0f, 0.0f);
    const float4 c2 = m * float4(0.0f, 0.0f, 1.0f, 0.0f);
    const float sx = length(float3(c0.x, c0.y, c0.z));
    const float sy = length(float3(c1.x, c1.y, c1.z));
    const float sz = length(float3(c2.x, c2.y, c2.z));
    return std::max({sx, sy, sz, 1e-6f});
}

struct NormalMatrix3 {
    float3 col0{1.0f, 0.0f, 0.0f};
    float3 col1{0.0f, 1.0f, 0.0f};
    float3 col2{0.0f, 0.0f, 1.0f};

    float3 transformNormalized(const std::array<float, 3>& n) const
    {
        const float3 r = col0 * n[0] + col1 * n[1] + col2 * n[2];
        const float len2 = dot(r, r);
        return len2 > 1e-12f ? (r * (1.0f / std::sqrt(len2))) : float3(0.0f, 0.0f, 1.0f);
    }
};

GroomSimColliderCapsule makeEllipsoidCollider(float3 center, float3 radii)
{
    GroomSimColliderCapsule col{};
    col.p0Radius[0] = center.x;
    col.p0Radius[1] = center.y;
    col.p0Radius[2] = center.z;
    col.p0Radius[3] = -1.0f; // Ellipsoid tag
    col.p1Radius[0] = std::max(radii.x, 1e-4f);
    col.p1Radius[1] = std::max(radii.y, 1e-4f);
    col.p1Radius[2] = std::max(radii.z, 1e-4f);
    col.p1Radius[3] = 0.0f;
    return col;
}

GroomSimColliderCapsule makeCapsuleCollider(float3 p0, float r0, float3 p1, float r1)
{
    GroomSimColliderCapsule col{};
    col.p0Radius[0] = p0.x;
    col.p0Radius[1] = p0.y;
    col.p0Radius[2] = p0.z;
    col.p0Radius[3] = std::max(r0, 1e-4f);
    col.p1Radius[0] = p1.x;
    col.p1Radius[1] = p1.y;
    col.p1Radius[2] = p1.z;
    col.p1Radius[3] = std::max(r1, 1e-4f);
    return col;
}

// Fits a 6-primitive anatomical collider set (Cranium, Mid-Face/Cheeks, Jaw/Chin, Lower Occiput,
// Tapered Neck Capsule, and Horizontal Shoulders Capsule) directly from a world-space head/bust mesh.
// Uses density-invariant slice bounds so high-density eye/mouth topology never biases the fit.
uint32_t fitAnatomicalHeadColliders(
    const std::array<float, 4>* verts,
    size_t count,
    std::array<GroomSimColliderCapsule, kGroomMaxColliders>& out)
{
    out.fill({});
    if (verts == nullptr || count < 64u) {
        return 0u;
    }

    float3 bMin(std::numeric_limits<float>::max());
    float3 bMax(std::numeric_limits<float>::lowest());
    for (size_t i = 0; i < count; ++i) {
        const float3 p(verts[i][0], verts[i][1], verts[i][2]);
        bMin = float3(std::min(bMin.x, p.x), std::min(bMin.y, p.y), std::min(bMin.z, p.z));
        bMax = float3(std::max(bMax.x, p.x), std::max(bMax.y, p.y), std::max(bMax.z, p.z));
    }
    const float H = bMax.y - bMin.y;
    if (H < 1e-3f) {
        return 0u;
    }
    const float cx0 = 0.5f * (bMin.x + bMax.x);
    const float cz0 = 0.5f * (bMin.z + bMax.z);

    auto bandBounds = [&](auto&& predicate, float3& lo, float3& hi) -> bool {
        lo = float3(std::numeric_limits<float>::max());
        hi = float3(std::numeric_limits<float>::lowest());
        uint32_t hits = 0u;
        for (size_t i = 0; i < count; ++i) {
            const float3 p(verts[i][0], verts[i][1], verts[i][2]);
            const float hn = (p.y - bMin.y) / H;
            if (!predicate(p, hn)) {
                continue;
            }
            lo = float3(std::min(lo.x, p.x), std::min(lo.y, p.y), std::min(lo.z, p.z));
            hi = float3(std::max(hi.x, p.x), std::max(hi.y, p.y), std::max(hi.z, p.z));
            ++hits;
        }
        return hits >= 16u;
    };

    uint32_t n = 0u;
    float cranRx = 0.25f * H;

    // 1. Cranium ellipsoid (forehead, temples, crown, upper occiput)
    if (float3 lo, hi; bandBounds([](const float3&, float hn) { return hn >= 0.56f && hn <= 1.00f; }, lo, hi)) {
        const float3 c(cx0, 0.5f * (lo.y + hi.y), 0.5f * (lo.z + hi.z));
        const float3 r(0.5f * (hi.x - lo.x) * 0.90f, 0.5f * (hi.y - lo.y) * 0.95f, 0.5f * (hi.z - lo.z) * 0.92f);
        cranRx = r.x;
        if (n < kGroomMaxColliders) {
            out[n++] = makeEllipsoidCollider(c, r);
        }
    }

    // 2. Mid-face & Cheeks ellipsoid (excludes protruding ear tips via |x - cx0| <= cranRx * 1.05)
    if (float3 lo, hi; bandBounds(
            [&](const float3& p, float hn) {
                return hn >= 0.40f && hn <= 0.68f && std::abs(p.x - cx0) <= cranRx * 1.05f;
            },
            lo, hi)) {
        const float3 c(cx0, 0.5f * (lo.y + hi.y), 0.5f * (lo.z + hi.z));
        const float3 r(0.5f * (hi.x - lo.x) * 0.90f, 0.5f * (hi.y - lo.y) * 0.92f, 0.5f * (hi.z - lo.z) * 0.88f);
        if (n < kGroomMaxColliders) {
            out[n++] = makeEllipsoidCollider(c, r);
        }
    }

    // 3. Lower Jaw & Chin ellipsoid (front lower face)
    if (float3 lo, hi; bandBounds(
            [&](const float3& p, float hn) { return hn >= 0.23f && hn <= 0.46f && p.z > cz0 - 0.05f * H; },
            lo, hi)) {
        const float3 c(cx0, 0.5f * (lo.y + hi.y), 0.5f * (lo.z + hi.z));
        const float3 r(0.5f * (hi.x - lo.x) * 0.84f, 0.5f * (hi.y - lo.y) * 0.90f, 0.5f * (hi.z - lo.z) * 0.88f);
        if (n < kGroomMaxColliders) {
            out[n++] = makeEllipsoidCollider(c, r);
        }
    }

    // 4. Lower Occiput / Back of Head ellipsoid
    if (float3 lo, hi; bandBounds(
            [&](const float3& p, float hn) {
                return hn >= 0.36f && hn <= 0.62f && p.z < cz0 + 0.05f * H && std::abs(p.x - cx0) <= cranRx * 0.98f;
            },
            lo, hi)) {
        const float3 c(cx0, 0.5f * (lo.y + hi.y), 0.5f * (lo.z + hi.z));
        const float3 r(0.5f * (hi.x - lo.x) * 0.88f, 0.5f * (hi.y - lo.y) * 0.90f, 0.5f * (hi.z - lo.z) * 0.88f);
        if (n < kGroomMaxColliders) {
            out[n++] = makeEllipsoidCollider(c, r);
        }
    }

    // 5. Neck tapered capsule (connects upper chest into skull base behind jaw)
    {
        float3 lo0, hi0, lo1, hi1;
        const bool ok0 = bandBounds(
            [&](const float3& p, float hn) { return hn >= 0.14f && hn <= 0.22f && p.z < cz0 + 0.16f * H; },
            lo0, hi0);
        const bool ok1 = bandBounds(
            [&](const float3& p, float hn) { return hn >= 0.28f && hn <= 0.38f && p.z < cz0 + 0.16f * H; },
            lo1, hi1);
        if (ok0 && ok1 && n < kGroomMaxColliders) {
            const float3 p0(cx0, 0.5f * (lo0.y + hi0.y), 0.5f * (lo0.z + hi0.z));
            const float3 p1(cx0, 0.5f * (lo1.y + hi1.y), 0.5f * (lo1.z + hi1.z));
            const float r0 = std::min(0.5f * (hi0.x - lo0.x), 0.5f * (hi0.z - lo0.z)) * 0.82f;
            const float r1 = std::min(0.5f * (hi1.x - lo1.x), 0.5f * (hi1.z - lo1.z)) * 0.82f;
            out[n++] = makeCapsuleCollider(p0, r0, p1, r1);
        }
    }

    // 6. Shoulders / Upper Chest horizontal capsule (keeps long lob tips gliding over clavicle/shoulders)
    if (float3 lo, hi; bandBounds([](const float3&, float hn) { return hn >= 0.00f && hn <= 0.18f; }, lo, hi)) {
        const float shY = lo.y + 0.40f * (hi.y - lo.y);
        const float shZ = 0.5f * (lo.z + hi.z);
        const float shR = 0.5f * (hi.z - lo.z) * 0.90f;
        const float shSpan = std::max(0.5f * (hi.x - lo.x) - shR * 0.88f, 0.01f);
        if (n < kGroomMaxColliders) {
            out[n++] = makeCapsuleCollider(float3(cx0 - shSpan, shY, shZ), shR, float3(cx0 + shSpan, shY, shZ), shR);
        }
    }

    // 7. Upper-Back / Trapezius ellipsoid (hugs the rear upper-back/shoulder-blade slope so +Z wind
    // cannot push lower back hair into the opaque back skin when viewed from behind).
    if (float3 lo, hi; bandBounds(
            [&](const float3& p, float hn) { return hn >= 0.02f && hn <= 0.26f && p.z < cz0; },
            lo, hi)) {
        const float3 c(cx0, lo.y + 0.42f * (hi.y - lo.y), 0.5f * (lo.z + hi.z));
        const float3 r(0.5f * (hi.x - lo.x) * 0.88f, 0.5f * (hi.y - lo.y) * 0.94f, 0.5f * (hi.z - lo.z) * 0.95f);
        if (n < kGroomMaxColliders) {
            out[n++] = makeEllipsoidCollider(c, r);
        }
    }

    return n;
}

NormalMatrix3 computeNormalMatrix(const float4x4& m)
{
    const float4 c0v = m * float4(1.0f, 0.0f, 0.0f, 0.0f);
    const float4 c1v = m * float4(0.0f, 1.0f, 0.0f, 0.0f);
    const float4 c2v = m * float4(0.0f, 0.0f, 1.0f, 0.0f);
    const float3 c0(c0v.x, c0v.y, c0v.z);
    const float3 c1(c1v.x, c1v.y, c1v.z);
    const float3 c2(c2v.x, c2v.y, c2v.z);
    float3 n0 = cross(c1, c2);
    float3 n1 = cross(c2, c0);
    float3 n2 = cross(c0, c1);
    const float det = dot(c0, n0);
    if (det < 0.0f) {
        n0 = -n0;
        n1 = -n1;
        n2 = -n2;
    }
    return NormalMatrix3{n0, n1, n2};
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

Result<> stageAndCopyBuffer(
    Device& device,
    CommandBuffer& commands,
    Buffer* dst,
    uint64_t dstOffset,
    const void* data,
    size_t size,
    bool& wroteTransfer)
{
    if (size == 0) {
        return {};
    }
    auto stagingResult = device.createBuffer(BufferDesc{
        .size = size,
        .usage = BufferUsageBits::TransferSource,
        .memoryLocation = MemoryLocation::HostUpload,
    });
    if (!stagingResult || !*stagingResult) {
        return makeError(stagingResult ? Error::Failure : stagingResult.error());
    }
    std::shared_ptr<Buffer> staging(std::move(*stagingResult));
    if (!uploadHostBuffer(staging.get(), data, size)) {
        return makeError(Error::Failure);
    }
    if (auto retained = commands.retainResource(staging); !retained) {
        return retained;
    }
    commands.hostWriteBarrier();
    const auto srcSlice = staging->slice({0, size});
    const auto dstSlice = dst->slice({dstOffset, size});
    if (!srcSlice || !dstSlice) {
        return makeError(Error::InvalidArgument);
    }
    if (auto copied = commands.copyBuffer(*srcSlice, *dstSlice); !copied) {
        return copied;
    }
    wroteTransfer = true;
    return {};
}

uint32_t computeBufferCapacity(uint32_t requiredSegments)
{
    uint32_t cap = kMinSegmentBufferCapacity;
    while (cap < requiredSegments && cap < scene::kMaxStrandSegments) {
        cap = cap <= (scene::kMaxStrandSegments / 2u) ? (cap * 2u) : scene::kMaxStrandSegments;
    }
    return std::clamp(cap, kMinSegmentBufferCapacity, scene::kMaxStrandSegments);
}

bool lowerHairMaterialSlot(
    material::MaterialAssetLibrary& library,
    const std::string& uri,
    SceneMaterialData& outPayload,
    scene::RenderMaterial& outSemantic,
    std::string& log)
{
    material::ResolvedMaterialInstance instance;
    if (!library.resolve(uri, instance, log) ||
        !material::lowerMaterialInstance(instance, {}, outSemantic, log) ||
        !outSemantic.rtxcrHair) {
        log += " Strand geometry requires a Fiber material asset";
        return false;
    }
    outPayload = SceneMaterialData{};
    outPayload.textureParams[2] = float(outSemantic.rtxcrHairFarField
        ? MaterialProgramId::RTXCRFarField : MaterialProgramId::RTXCRChiang);
    outPayload.rtxcrHairBaseColor[0] = outSemantic.rtxcrHairBaseColor.x;
    outPayload.rtxcrHairBaseColor[1] = outSemantic.rtxcrHairBaseColor.y;
    outPayload.rtxcrHairBaseColor[2] = outSemantic.rtxcrHairBaseColor.z;
    outPayload.rtxcrHairBaseColor[3] = outSemantic.rtxcrHairFarField ? 2.0f : 1.0f;
    outPayload.rtxcrHairParams0[0] = outSemantic.rtxcrHairLongitudinalRoughness;
    outPayload.rtxcrHairParams0[1] = outSemantic.rtxcrHairAzimuthalRoughness;
    outPayload.rtxcrHairParams0[2] = outSemantic.rtxcrHairIor;
    outPayload.rtxcrHairParams0[3] = outSemantic.rtxcrHairCuticleAngleDegrees;
    outPayload.rtxcrHairParams1[0] = outSemantic.rtxcrHairMelanin;
    outPayload.rtxcrHairParams1[1] = outSemantic.rtxcrHairMelaninRedness;
    outPayload.rtxcrHairParams1[2] = outSemantic.rtxcrHairDiffuseReflectionWeight;
    outPayload.rtxcrHairParams1[3] =
        outSemantic.rtxcrHairAbsorptionModel == scene::RenderMaterial::HairAbsorptionModel::PhysicsMelanin ? 2.0f : 0.0f;
    outPayload.rtxcrHairDiffuseTint[0] = outSemantic.rtxcrHairDiffuseReflectionTint.x;
    outPayload.rtxcrHairDiffuseTint[1] = outSemantic.rtxcrHairDiffuseReflectionTint.y;
    outPayload.rtxcrHairDiffuseTint[2] = outSemantic.rtxcrHairDiffuseReflectionTint.z;
    outPayload.rtxcrHairDiffuseTint[3] =
        outSemantic.rtxcrHairAbsorptionModel == scene::RenderMaterial::HairAbsorptionModel::Color ? 1.0f : 0.0f;
    return true;
}

enum class GroomHairRole : uint8_t {
    ScalpHair = 0,
    Eyebrow,
    Eyelash
};

std::string toLowerAsciiCopy(std::string_view text)
{
    std::string out;
    out.reserve(text.size());
    for (unsigned char c : text) {
        out.push_back(char(std::tolower(c)));
    }
    return out;
}

GroomHairRole classifyGroomInstanceRole(const scene::GroomInstance& inst)
{
    const std::string combined = toLowerAsciiCopy(inst.name) + " " + toLowerAsciiCopy(inst.assetPath.generic_string());
    if (combined.find("eyelash") != std::string::npos || combined.find("lash") != std::string::npos) {
        return GroomHairRole::Eyelash;
    }
    if (combined.find("eyebrow") != std::string::npos || combined.find("brow") != std::string::npos) {
        return GroomHairRole::Eyebrow;
    }
    return GroomHairRole::ScalpHair;
}

bool hairAppearanceOverridesEqual(const GroomHairAppearanceOverride& a, const GroomHairAppearanceOverride& b)
{
    return a.enabled == b.enabled &&
        a.preset == b.preset &&
        a.harmonizeEyebrows == b.harmonizeEyebrows &&
        std::abs(a.melanin - b.melanin) <= 1e-5f &&
        std::abs(a.melaninRedness - b.melaninRedness) <= 1e-5f &&
        std::abs(a.dyeWeight - b.dyeWeight) <= 1e-5f &&
        std::abs(a.dyeTint.x - b.dyeTint.x) <= 1e-5f &&
        std::abs(a.dyeTint.y - b.dyeTint.y) <= 1e-5f &&
        std::abs(a.dyeTint.z - b.dyeTint.z) <= 1e-5f &&
        std::abs(a.longitudinalRoughness - b.longitudinalRoughness) <= 1e-5f &&
        std::abs(a.azimuthalRoughness - b.azimuthalRoughness) <= 1e-5f &&
        std::abs(a.cuticleAngleDegrees - b.cuticleAngleDegrees) <= 1e-5f &&
        std::abs(a.diffuseReflectionWeight - b.diffuseReflectionWeight) <= 1e-5f;
}

void applyHairAppearanceOverride(
    const GroomHairAppearanceOverride& ov,
    GroomHairRole role,
    size_t slot,
    SceneMaterialData& payload,
    scene::RenderMaterial& semantic)
{
    if (!ov.enabled || role == GroomHairRole::Eyelash) {
        return;
    }

    const float clampedDyeWeight = std::clamp(ov.dyeWeight, 0.0f, 1.0f);
    const float3 clampedDyeTint(
        std::clamp(ov.dyeTint.x, 0.002f, 0.98f),
        std::clamp(ov.dyeTint.y, 0.002f, 0.98f),
        std::clamp(ov.dyeTint.z, 0.002f, 0.98f));

    if (role == GroomHairRole::Eyebrow) {
        if (!ov.harmonizeEyebrows) {
            return;
        }
        const float dyeLuma = std::clamp(
            0.2126f * clampedDyeTint.x + 0.7152f * clampedDyeTint.y + 0.0722f * clampedDyeTint.z,
            0.0f,
            1.0f);
        const float targetDarkness = (1.0f - clampedDyeWeight * 0.65f) * std::clamp(ov.melanin, 0.0f, 1.0f) +
            (clampedDyeWeight * 0.65f) * (1.0f - std::sqrt(dyeLuma));
        const float browMelanin = std::clamp(targetDarkness * 0.72f + 0.24f, 0.30f, 0.90f);
        const float browRedness = std::clamp(ov.melaninRedness * 0.72f, 0.0f, 0.72f);
        const float browDyeWeight = std::clamp(clampedDyeWeight * 0.35f, 0.0f, 0.40f);
        const float3 browTint(
            std::clamp(clampedDyeTint.x * 0.42f + 0.04f, 0.005f, 0.60f),
            std::clamp(clampedDyeTint.y * 0.42f + 0.04f, 0.005f, 0.60f),
            std::clamp(clampedDyeTint.z * 0.42f + 0.04f, 0.005f, 0.60f));

        semantic.rtxcrHairMelanin = browMelanin;
        semantic.rtxcrHairMelaninRedness = browRedness;
        semantic.rtxcrHairBaseColor = browTint;
        semantic.rtxcrHairDiffuseReflectionTint = browTint * 0.50f;

        payload.rtxcrHairParams1[0] = browMelanin;
        payload.rtxcrHairParams1[1] = browRedness;
        payload.rtxcrHairBaseColor[0] = browTint.x;
        payload.rtxcrHairBaseColor[1] = browTint.y;
        payload.rtxcrHairBaseColor[2] = browTint.z;
        payload.rtxcrHairDiffuseTint[0] = semantic.rtxcrHairDiffuseReflectionTint.x;
        payload.rtxcrHairDiffuseTint[1] = semantic.rtxcrHairDiffuseReflectionTint.y;
        payload.rtxcrHairDiffuseTint[2] = semantic.rtxcrHairDiffuseReflectionTint.z;
        payload.rtxcrHairDiffuseTint[3] = browDyeWeight;
        return;
    }

    // Preserve natural 3-slot fiber depth (0 = Base, 1 = Deep Underlayer, 2 = Highlight Tips).
    float melaninDelta = 0.0f;
    float tintScale = 1.0f;
    float roughDelta = 0.0f;
    if (slot == 1u) {
        melaninDelta = 0.07f;
        tintScale = 0.80f;
        roughDelta = 0.02f;
    }
    else if (slot >= 2u) {
        melaninDelta = -0.07f;
        tintScale = 1.15f;
        roughDelta = -0.02f;
    }

    const float melanin = std::clamp(ov.melanin + melaninDelta, 0.02f, 0.98f);
    const float redness = std::clamp(ov.melaninRedness, 0.0f, 1.0f);
    const float longRough = std::clamp(ov.longitudinalRoughness + roughDelta, 0.06f, 0.85f);
    const float azimRough = std::clamp(ov.azimuthalRoughness + roughDelta, 0.08f, 0.85f);
    const float cuticle = std::clamp(ov.cuticleAngleDegrees, -10.0f, 10.0f);
    const float diffuseWeight = std::clamp(ov.diffuseReflectionWeight, 0.0f, 0.35f);
    const float3 slotTint(
        std::clamp(clampedDyeTint.x * tintScale, 0.002f, 0.96f),
        std::clamp(clampedDyeTint.y * tintScale, 0.002f, 0.96f),
        std::clamp(clampedDyeTint.z * tintScale, 0.002f, 0.96f));
    const float3 diffuseTint = slotTint * 0.58f;

    semantic.rtxcrHairBaseColor = slotTint;
    semantic.rtxcrHairLongitudinalRoughness = longRough;
    semantic.rtxcrHairAzimuthalRoughness = azimRough;
    semantic.rtxcrHairCuticleAngleDegrees = cuticle;
    semantic.rtxcrHairMelanin = melanin;
    semantic.rtxcrHairMelaninRedness = redness;
    semantic.rtxcrHairDiffuseReflectionWeight = diffuseWeight;
    semantic.rtxcrHairDiffuseReflectionTint = diffuseTint;

    payload.rtxcrHairBaseColor[0] = slotTint.x;
    payload.rtxcrHairBaseColor[1] = slotTint.y;
    payload.rtxcrHairBaseColor[2] = slotTint.z;
    payload.rtxcrHairBaseColor[3] = 1.0f;
    payload.rtxcrHairParams0[0] = longRough;
    payload.rtxcrHairParams0[1] = azimRough;
    payload.rtxcrHairParams0[3] = cuticle;
    payload.rtxcrHairParams1[0] = melanin;
    payload.rtxcrHairParams1[1] = redness;
    payload.rtxcrHairParams1[2] = diffuseWeight;
    payload.rtxcrHairDiffuseTint[0] = diffuseTint.x;
    payload.rtxcrHairDiffuseTint[1] = diffuseTint.y;
    payload.rtxcrHairDiffuseTint[2] = diffuseTint.z;
    payload.rtxcrHairDiffuseTint[3] = clampedDyeWeight;
}

uint32_t peekSingleAssetSegmentCount(const std::filesystem::path& rawPath)
{
    try {
        const auto path = resolveGroomAssetPath(rawPath);
        std::ifstream stream(path);
        if (!stream.good()) {
            return 0u;
        }
        const auto json = nlohmann::json::parse(stream);
        if (json.contains("binaryData") && json.at("binaryData").is_string()) {
            const auto binPath = path.parent_path() / json.at("binaryData").get<std::string>();
            std::ifstream bin(binPath, std::ios::binary);
            uint32_t header[4]{};
            bin.read(reinterpret_cast<char*>(header), sizeof(header));
            if (bin.good() && header[0] == scene::kStrandBinaryMagic &&
                (header[1] == scene::kStrandBinaryVersion || header[1] == scene::kStrandBinaryVersionV2) &&
                header[3] > header[2]) {
                return std::min(header[3] - header[2], scene::kMaxStrandSegments);
            }
        }
        if (json.contains("strands") && json.at("strands").is_array()) {
            uint64_t total = 0;
            for (const auto& s : json.at("strands")) {
                if (s.is_object() && s.contains("points") && s.at("points").is_array()) {
                    const size_t n = s.at("points").size();
                    if (n >= 2) {
                        total += uint64_t(n - 1);
                    }
                }
            }
            return uint32_t(std::min<uint64_t>(total, scene::kMaxStrandSegments));
        }
    }
    catch (...) {
    }
    return 0u;
}

uint32_t peekSingleAssetGuidePointCount(const std::filesystem::path& rawPath)
{
    try {
        const auto path = resolveGroomAssetPath(rawPath);
        std::ifstream stream(path);
        if (!stream.good()) {
            return 0u;
        }
        const auto json = nlohmann::json::parse(stream);
        if (json.contains("binaryData") && json.at("binaryData").is_string()) {
            const auto binPath = path.parent_path() / json.at("binaryData").get<std::string>();
            std::ifstream bin(binPath, std::ios::binary);
            uint32_t header[6]{};
            bin.read(reinterpret_cast<char*>(header), sizeof(header));
            if (bin.good() && header[0] == scene::kStrandBinaryMagic &&
                header[1] == scene::kStrandBinaryVersionV2 && header[5] > 0u) {
                return std::min(header[5], scene::kMaxStrandSegments);
            }
        }
    }
    catch (...) {
    }
    return 0u;
}

uint64_t hashCombineU64(uint64_t h, uint64_t v)
{
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

} // namespace

uint32_t GroomSubsystem::peekSceneSegmentCount(const scene::Scene* scene)
{
    if (scene == nullptr) {
        return 0u;
    }
    uint64_t total = 0;
    for (const scene::GroomInstance& inst : scene->groomInstances()) {
        if (inst.assetPath.empty()) {
            continue;
        }
        total += peekSingleAssetSegmentCount(inst.assetPath);
        if (total >= scene::kMaxStrandSegments) {
            return scene::kMaxStrandSegments;
        }
    }
    return uint32_t(total);
}

uint32_t GroomSubsystem::peekSceneGuidePointCount(const scene::Scene* scene)
{
    if (scene == nullptr) {
        return 0u;
    }
    uint64_t total = 0;
    for (const scene::GroomInstance& inst : scene->groomInstances()) {
        if (inst.assetPath.empty()) {
            continue;
        }
        total += peekSingleAssetGuidePointCount(inst.assetPath);
        if (total >= scene::kMaxStrandSegments) {
            return scene::kMaxStrandSegments;
        }
    }
    return uint32_t(total);
}

uint32_t GroomSubsystem::peekSceneScalpVertexCount(const scene::Scene* scene)
{
    if (scene == nullptr || scene->groomInstances().empty()) {
        return 0u;
    }
    const auto& nodes = scene->renderNodes();
    const auto& primitives = scene->renderPrimitives();
    uint64_t total = 0;
    for (const scene::GroomInstance& inst : scene->groomInstances()) {
        if (!inst.visible || inst.assetPath.empty()) {
            continue;
        }
        size_t nodeIdx = size_t(-1);
        if (inst.attachedRenderNode < nodes.size()) {
            nodeIdx = inst.attachedRenderNode;
        }
        else {
            for (size_t i = 0; i < nodes.size(); ++i) {
                const int32_t pi = nodes[i].renderPrimitiveIndex;
                if (nodes[i].visible && pi >= 0 && size_t(pi) < primitives.size() &&
                    !primitives[size_t(pi)].positions.empty()) {
                    nodeIdx = i;
                    break;
                }
            }
        }
        if (nodeIdx < nodes.size()) {
            const int32_t pi = nodes[nodeIdx].renderPrimitiveIndex;
            if (pi >= 0 && size_t(pi) < primitives.size()) {
                total += primitives[size_t(pi)].positions.size();
            }
        }
    }
    return uint32_t(std::min<uint64_t>(total, 1048576u));
}

Result<> GroomSubsystem::initialize(const RenderSubsystemInitContext& context, std::string& log)
{
    device_ = &context.device;
    log.clear();
    return {};
}

void GroomSubsystem::onWorldChanged(RenderWorld* world)
{
    world_ = world;
    observedScene_ = nullptr;
    observedSceneIdentity_ = 0;
    observedGroomGeometryRevision_ = 0;
    observedGroomMaterialRevision_ = 0;
    hasBuiltOnce_ = false;
    hadDynamicMotionLastFrame_ = false;
    lastBuiltWorldMatrices_.clear();
}

const scene::StrandAsset* GroomSubsystem::loadOrCacheAsset(
    const std::filesystem::path& rawPath,
    std::string& error)
{
    const std::filesystem::path resolved = resolveGroomAssetPath(rawPath);
    const std::string key = resolved.generic_string();

    std::error_code ec;
    const auto mtime = std::filesystem::last_write_time(resolved, ec);
    const bool hasMtime = !ec;

    if (const auto it = assetCache_.find(key); it != assetCache_.end()) {
        if (!hasMtime || (it->second.hasWriteTime && it->second.lastWriteTime == mtime)) {
            ++snapshot_.assetCacheHits;
            return &it->second.asset;
        }
    }

    scene::StrandAsset loaded;
    if (!scene::loadStrandAsset(resolved, loaded, error)) {
        return nullptr;
    }
    ++snapshot_.assetCacheMisses;
    CachedStrandAsset entry;
    entry.lastWriteTime = mtime;
    entry.hasWriteTime = hasMtime;
    entry.asset = std::move(loaded);
    auto [inserted, _] = assetCache_.insert_or_assign(key, std::move(entry));
    return &inserted->second.asset;
}

void GroomSubsystem::clearSnapshotData(RenderSubsystemHost* host)
{
    if (host != nullptr) {
        if (snapshot_.segmentsBuffer) {
            host->retire(snapshot_.segmentsBuffer);
        }
        if (snapshot_.materialsBuffer) {
            host->retire(snapshot_.materialsBuffer);
        }
        if (snapshot_.guideCurvesBuffer) {
            host->retire(snapshot_.guideCurvesBuffer);
        }
        if (snapshot_.guideRestPointsBuffer) {
            host->retire(snapshot_.guideRestPointsBuffer);
        }
        if (snapshot_.segmentBindingsBuffer) {
            host->retire(snapshot_.segmentBindingsBuffer);
        }
        if (snapshot_.guideScalpBindingsBuffer) {
            host->retire(snapshot_.guideScalpBindingsBuffer);
        }
        if (snapshot_.strandScalpBindingsBuffer) {
            host->retire(snapshot_.strandScalpBindingsBuffer);
        }
        if (snapshot_.scalpRestVerticesBuffer) {
            host->retire(snapshot_.scalpRestVerticesBuffer);
        }
        if (snapshot_.scalpIndicesBuffer) {
            host->retire(snapshot_.scalpIndicesBuffer);
        }
    }
    snapshot_.segmentsBuffer.reset();
    snapshot_.materialsBuffer.reset();
    snapshot_.guideCurvesBuffer.reset();
    snapshot_.guideRestPointsBuffer.reset();
    snapshot_.segmentBindingsBuffer.reset();
    snapshot_.guideScalpBindingsBuffer.reset();
    snapshot_.strandScalpBindingsBuffer.reset();
    snapshot_.scalpRestVerticesBuffer.reset();
    snapshot_.scalpIndicesBuffer.reset();
    snapshot_.segmentCount = 0;
    snapshot_.segmentCapacity = 0;
    snapshot_.hotRegionBytes = 0;
    snapshot_.coldRegionBytes = 0;
    snapshot_.guideCount = 0;
    snapshot_.guidePointCount = 0;
    snapshot_.guideCapacity = 0;
    snapshot_.guidePointCapacity = 0;
    snapshot_.strandScalpBindingCount = 0;
    snapshot_.scalpVertexCount = 0;
    snapshot_.scalpIndexCount = 0;
    snapshot_.materialCount = 0;
    snapshot_.visibleInstanceCount = 0;
    snapshot_.hasNearFieldMaterial = false;
    snapshot_.autoColliders.fill({});
    snapshot_.autoColliderCount = 0;
    snapshot_.boundsMin = float3(0.0f, 0.0f, 0.0f);
    snapshot_.boundsMax = float3(0.0f, 0.0f, 0.0f);
    snapshot_.maxRadius = 0.001f;
    snapshot_.effectiveLodBias = 1.0f;
    snapshot_.materialGeneration.reset();
    pendingHot_.clear();
    pendingCold_.clear();
    pendingGuideCurves_.clear();
    pendingGuideRestPoints_.clear();
    pendingSegmentBindings_.clear();
    pendingGuideScalpBindings_.clear();
    pendingStrandScalpBindings_.clear();
    pendingScalpRestVertices_.clear();
    pendingScalpIndices_.clear();
    pendingMaterials_.clear();
    lastBuiltMaterials_.clear();
    lastGuideTopologyHash_ = 0;
    pendingGeometryUpload_ = false;
    pendingMaterialUpload_ = false;
}

Result<> GroomSubsystem::rebuildMaterialsOnly(const scene::Scene& scene, std::string& log)
{
    std::vector<SceneMaterialData> payloads;
    std::vector<scene::RenderMaterial> authored;
    for (const scene::GroomInstance& inst : scene.groomInstances()) {
        if (!inst.visible || inst.densityScale <= 0.0f) {
            continue;
        }
        const scene::StrandAsset* asset = loadOrCacheAsset(inst.assetPath, log);
        if (!asset) {
            return makeError(Error::InvalidArgument);
        }
        material::MaterialAssetLibrary library(asset->materialRoot);
        for (size_t slot = 0; slot < asset->materials.size(); ++slot) {
            if (payloads.size() >= kMaxMaterials) {
                log = "GroomSubsystem exceeded maximum combined material slot count (64)";
                return makeError(Error::InvalidArgument);
            }
            const std::string& uri =
                (slot < inst.materialOverrides.size() && !inst.materialOverrides[slot].empty())
                    ? inst.materialOverrides[slot]
                    : asset->materials[slot];
            SceneMaterialData payload{};
            scene::RenderMaterial semantic{};
            if (!lowerHairMaterialSlot(library, uri, payload, semantic, log)) {
                return makeError(Error::InvalidArgument);
            }
            applyHairAppearanceOverride(
                hairAppearanceOverride_,
                classifyGroomInstanceRole(inst),
                slot,
                payload,
                semantic);
            payloads.push_back(payload);
            authored.push_back(semantic);
        }
    }

    if (payloads.empty()) {
        snapshot_.materialCount = 0;
        snapshot_.hasNearFieldMaterial = false;
        snapshot_.materialGeneration.reset();
        pendingMaterials_.clear();
        pendingMaterialUpload_ = false;
        return {};
    }

    auto generation = MaterialGeneration::create(payloads, 0, log, authored);
    if (!generation || !generation->supports(MaterialEvaluationTarget::StrandVisibility, log)) {
        return makeError(Error::InvalidArgument);
    }

    pendingMaterials_.assign(generation->parameters().begin(), generation->parameters().end());
    lastBuiltMaterials_ = pendingMaterials_;
    snapshot_.materialCount = uint32_t(pendingMaterials_.size());
    snapshot_.hasNearFieldMaterial = std::any_of(
        pendingMaterials_.begin(),
        pendingMaterials_.end(),
        [](const SceneMaterialData& mat) { return mat.rtxcrHairBaseColor[3] <= 1.5f; });
    snapshot_.materialGeneration = std::move(generation);
    pendingMaterialUpload_ = true;
    ++snapshot_.materialRevision;
    ++snapshot_.revision;
    return {};
}

Result<> GroomSubsystem::rebuildGeometryAndMaterials(
    const scene::Scene& scene,
    const std::unordered_map<uint32_t, float4x4>& currentWorlds,
    bool& outHadDynamicMotion,
    std::string& log)
{
    std::vector<StrandSegmentHot> segmentsHot;
    std::vector<StrandSegmentCold> segmentsCold;
    std::vector<GroomSimGuideCurve> guideCurves;
    std::vector<GroomSimGuidePoint> guideRestPoints;
    std::vector<GroomSimSegmentBinding> segmentBindings;
    std::vector<GroomSimScalpBinding> guideScalpBindings;
    std::vector<GroomSimScalpBinding> strandScalpBindings;
    std::vector<std::array<float, 4>> scalpRestVertices;
    std::vector<uint32_t> scalpIndices;
    std::vector<SceneMaterialData> payloads;
    std::vector<scene::RenderMaterial> authored;

    float3 boundsMin(std::numeric_limits<float>::max());
    float3 boundsMax(std::numeric_limits<float>::lowest());
    float maxRadius = 0.001f;
    float effectiveLodBias = 1.0f;
    uint32_t visibleCount = 0u;
    bool hasCustomLodBias = false;
    bool anyInstanceHasGuides = false;
    uint32_t primaryScalpVertOffset = 0u;
    uint32_t primaryScalpVertCount = 0u;
    uint64_t guideTopologyHash = 14695981039346656037ull;
    outHadDynamicMotion = false;

    for (const scene::GroomInstance& inst : scene.groomInstances()) {
        if (!inst.visible || inst.densityScale <= 0.0f) {
            continue;
        }
        const scene::StrandAsset* asset = loadOrCacheAsset(inst.assetPath, log);
        if (!asset) {
            return makeError(Error::InvalidArgument);
        }

        const uint32_t materialBase = uint32_t(payloads.size());
        material::MaterialAssetLibrary library(asset->materialRoot);
        for (size_t slot = 0; slot < asset->materials.size(); ++slot) {
            if (payloads.size() >= kMaxMaterials) {
                log = "GroomSubsystem exceeded maximum combined material slot count (64)";
                return makeError(Error::InvalidArgument);
            }
            const std::string& uri =
                (slot < inst.materialOverrides.size() && !inst.materialOverrides[slot].empty())
                    ? inst.materialOverrides[slot]
                    : asset->materials[slot];
            SceneMaterialData payload{};
            scene::RenderMaterial semantic{};
            if (!lowerHairMaterialSlot(library, uri, payload, semantic, log)) {
                return makeError(Error::InvalidArgument);
            }
            applyHairAppearanceOverride(
                hairAppearanceOverride_,
                classifyGroomInstanceRole(inst),
                slot,
                payload,
                semantic);
            payloads.push_back(payload);
            authored.push_back(semantic);
        }

        const float4x4 worldMatrix = currentWorlds.at(inst.id);
        float4x4 prevWorldMatrix = worldMatrix;
        if (const auto prevIt = lastBuiltWorldMatrices_.find(inst.id); prevIt != lastBuiltWorldMatrices_.end()) {
            prevWorldMatrix = prevIt->second;
            if (!matricesEqual(worldMatrix, prevWorldMatrix)) {
                outHadDynamicMotion = true;
            }
        }
        const float radiusScale = computeRadiusScale(worldMatrix);
        const NormalMatrix3 normalMatrix = computeNormalMatrix(worldMatrix);

        const uint32_t instanceIndex = visibleCount;
        ++visibleCount;
        effectiveLodBias = hasCustomLodBias ? std::max(effectiveLodBias, inst.lodBias) : inst.lodBias;
        hasCustomLodBias = true;

        const bool instHasGuides = asset->hasGuides();
        const uint32_t guideBase = uint32_t(guideCurves.size());

        // Resolve matching scalp primitive from the scene for .mgrm v2 GPU scalp deformation.
        bool instHasScalp = false;
        uint32_t instScalpVertBase = 0u;
        uint32_t instScalpIdxBase = 0u;
        uint32_t instScalpTriCount = 0u;
        if (asset->hasScalpBindings()) {
            uint32_t maxTri = 0u;
            for (const auto& sb : asset->scalpBindings) {
                if (sb.bound()) { maxTri = std::max(maxTri, sb.triangleIndex); }
            }
            for (const auto& gb : asset->guideScalpBindings) {
                if (gb.bound()) { maxTri = std::max(maxTri, gb.triangleIndex); }
            }
            const auto& renderNodes = scene.renderNodes();
            const auto& renderPrims = scene.renderPrimitives();
            size_t scalpNodeIdx = size_t(-1);
            if (inst.attachedRenderNode < renderNodes.size()) {
                scalpNodeIdx = inst.attachedRenderNode;
            }
            else {
                for (size_t ni = 0; ni < renderNodes.size(); ++ni) {
                    const int32_t pi = renderNodes[ni].renderPrimitiveIndex;
                    if (!renderNodes[ni].visible || pi < 0 || size_t(pi) >= renderPrims.size()) {
                        continue;
                    }
                    const auto& prim = renderPrims[size_t(pi)];
                    const size_t triCnt = !prim.indices.empty() ? (prim.indices.size() / 3u) : (prim.positions.size() / 3u);
                    if (triCnt > maxTri) {
                        scalpNodeIdx = ni;
                        break;
                    }
                }
            }
            if (scalpNodeIdx < renderNodes.size()) {
                const int32_t pi = renderNodes[scalpNodeIdx].renderPrimitiveIndex;
                if (pi >= 0 && size_t(pi) < renderPrims.size()) {
                    const auto& prim = renderPrims[size_t(pi)];
                    const size_t triCnt = !prim.indices.empty() ? (prim.indices.size() / 3u) : (prim.positions.size() / 3u);
                    if (triCnt > maxTri && !prim.positions.empty()) {
                        instScalpVertBase = uint32_t(scalpRestVertices.size());
                        instScalpIdxBase = uint32_t(scalpIndices.size());
                        instScalpTriCount = uint32_t(triCnt);
                        // When attachedRenderNode is bound, worldMatrix already includes
                        // renderNodes[scalpNodeIdx].worldMatrix (e.g. high-heel mountMatrix lift);
                        // only compose with the node matrix for detached crowd offsets.
                        const float4x4 scalpMat = (inst.attachedRenderNode >= 0)
                            ? worldMatrix
                            : (worldMatrix * renderNodes[scalpNodeIdx].worldMatrix);
                        scalpRestVertices.reserve(scalpRestVertices.size() + prim.positions.size());
                        for (const float3& vp : prim.positions) {
                            const float4 wv = scalpMat * float4(vp.x, vp.y, vp.z, 1.0f);
                            scalpRestVertices.push_back({wv.x, wv.y, wv.z, 1.0f});
                        }
                        if (!prim.indices.empty()) {
                            scalpIndices.reserve(scalpIndices.size() + triCnt * 3u);
                            for (size_t ti = 0; ti < triCnt * 3u; ++ti) {
                                scalpIndices.push_back(prim.indices[ti]);
                            }
                        }
                        else {
                            scalpIndices.reserve(scalpIndices.size() + triCnt * 3u);
                            for (uint32_t ti = 0; ti < uint32_t(triCnt * 3u); ++ti) {
                                scalpIndices.push_back(ti);
                            }
                        }
                        if (primaryScalpVertCount == 0u) {
                            primaryScalpVertOffset = instScalpVertBase;
                            primaryScalpVertCount = uint32_t(prim.positions.size());
                        }
                        instHasScalp = true;
                    }
                }
            }
        }

        auto packScalpBinding = [&](const scene::StrandScalpBinding& sb) -> GroomSimScalpBinding {
            GroomSimScalpBinding out{};
            if (instHasScalp && sb.bound() && sb.triangleIndex < instScalpTriCount) {
                const float3 rp = transformPoint(worldMatrix, sb.restPosition);
                const float3 rn = normalMatrix.transformNormalized(sb.restNormal);
                const float3 rt = normalMatrix.transformNormalized(sb.restTangent);
                out.triMeta[0] = sb.triangleIndex;
                out.triMeta[1] = instScalpVertBase;
                out.triMeta[2] = instScalpIdxBase;
                out.triMeta[3] = 1u;
                out.baryOffset[0] = sb.barycentricUV[0];
                out.baryOffset[1] = sb.barycentricUV[1];
                out.baryOffset[2] = sb.rootOffset * radiusScale;
                out.baryOffset[3] = 0.0f;
                out.restPosition[0] = rp.x;
                out.restPosition[1] = rp.y;
                out.restPosition[2] = rp.z;
                out.restNormal[0] = rn.x;
                out.restNormal[1] = rn.y;
                out.restNormal[2] = rn.z;
                out.restTangent[0] = rt.x;
                out.restTangent[1] = rt.y;
                out.restTangent[2] = rt.z;
            }
            return out;
        };

        if (instHasGuides) {
            anyInstanceHasGuides = true;
            guideTopologyHash = hashCombineU64(guideTopologyHash, inst.id);
            guideTopologyHash = hashCombineU64(
                guideTopologyHash,
                uint64_t(std::hash<std::string>{}(inst.assetPath.generic_string())));
            guideTopologyHash = hashCombineU64(guideTopologyHash, asset->guides.size());
            for (size_t gIdx = 0; gIdx < asset->guides.size(); ++gIdx) {
                const scene::StrandGuide& g = asset->guides[gIdx];
                const uint32_t ptCount = uint32_t(std::min<size_t>(g.points.size(), kGroomMaxGuidePoints));
                if (ptCount < 2u) {
                    continue;
                }
                guideTopologyHash = hashCombineU64(guideTopologyHash, ptCount);
                GroomSimGuideCurve curve{};
                curve.pointOffset = uint32_t(guideRestPoints.size());
                curve.pointCount = ptCount;
                curve.instanceIndex = instanceIndex;
                curve.flags = 1u;

                std::vector<float3> gWorld(ptCount);
                std::vector<float> gLen(ptCount, 0.0f);
                for (uint32_t i = 0; i < ptCount; ++i) {
                    gWorld[i] = transformPoint(worldMatrix, g.points[i].position);
                    if (i > 0u) {
                        const float3 d = gWorld[i] - gWorld[i - 1u];
                        gLen[i] = gLen[i - 1u] + std::sqrt(dot(d, d));
                    }
                }
                const float invTotalG = gLen.back() > 1e-12f ? (1.0f / gLen.back()) : 1.0f;
                for (uint32_t i = 0; i < ptCount; ++i) {
                    GroomSimGuidePoint gp{};
                    gp.restPosInvMass[0] = gWorld[i].x;
                    gp.restPosInvMass[1] = gWorld[i].y;
                    gp.restPosInvMass[2] = gWorld[i].z;
                    const float u = gLen[i] * invTotalG;
                    // Root (i == 0) is pinned (invMass = 0); tips have slightly lighter mass (higher invMass).
                    gp.restPosInvMass[3] = (i == 0u) ? 0.0f : (0.65f + 0.70f * u);
                    gp.restMeta[0] = (i > 0u) ? length(gWorld[i] - gWorld[i - 1u]) : 0.0f;
                    gp.restMeta[1] = (i >= 2u) ? length(gWorld[i] - gWorld[i - 2u]) : 0.0f;
                    gp.restMeta[2] = g.points[i].radius * radiusScale;
                    gp.restMeta[3] = u;
                    guideRestPoints.push_back(gp);
                }
                guideCurves.push_back(curve);
                if (instHasScalp && gIdx < asset->guideScalpBindings.size()) {
                    guideScalpBindings.push_back(packScalpBinding(asset->guideScalpBindings[gIdx]));
                }
                else {
                    guideScalpBindings.push_back(GroomSimScalpBinding{});
                }
            }
        }

        for (size_t strandIdx = 0; strandIdx < asset->strands.size(); ++strandIdx) {
            const scene::NativeStrand& strand = asset->strands[strandIdx];
            if (strand.points.size() < 2u) {
                continue;
            }
            const uint32_t namespacedStrandId = (inst.id << 20u) | (strand.id & 0xFFFFFu);
            uint32_t hash = namespacedStrandId * 747796405u + 2891336453u;
            hash = ((hash >> ((hash >> 28) + 4)) ^ hash) * 277803737u;
            hash = (hash >> 22) ^ hash;
            const float lodRank = float(hash & 0xffffffu) / float(0x1000000u) * 0.96875f;
            if (inst.densityScale < 1.0f && lodRank >= inst.densityScale) {
                continue;
            }

            const uint32_t strandSegments = uint32_t(strand.points.size() - 1u);
            if (segmentsHot.size() + strandSegments > scene::kMaxStrandSegments) {
                log = "GroomSubsystem combined visible segments exceed kMaxStrandSegments";
                return makeError(Error::InvalidArgument);
            }

            std::vector<float3> worldPos(strand.points.size());
            std::vector<float3> prevWorldPos(strand.points.size());
            std::vector<float> lengths(strand.points.size(), 0.0f);
            for (size_t i = 0; i < strand.points.size(); ++i) {
                const auto& pt = strand.points[i];
                const float3 wp = transformPoint(worldMatrix, pt.position);
                const float3 pwp = transformPoint(prevWorldMatrix, pt.previousPosition);
                worldPos[i] = wp;
                prevWorldPos[i] = pwp;
                boundsMin.x = std::min(boundsMin.x, wp.x);
                boundsMin.y = std::min(boundsMin.y, wp.y);
                boundsMin.z = std::min(boundsMin.z, wp.z);
                boundsMax.x = std::max(boundsMax.x, wp.x);
                boundsMax.y = std::max(boundsMax.y, wp.y);
                boundsMax.z = std::max(boundsMax.z, wp.z);
                maxRadius = std::max(maxRadius, pt.radius * radiusScale);
                if (i > 0) {
                    const float3 d = wp - worldPos[i - 1];
                    lengths[i] = lengths[i - 1] + std::sqrt(dot(d, d));
                }
            }
            const float invTotalLen = lengths.back() > 1e-12f ? (1.0f / lengths.back()) : 1.0f;
            const float3 worldNormal = normalMatrix.transformNormalized(strand.normal);
            const uint32_t globalMaterial = materialBase + strand.material;

            GroomSimSegmentBinding segBind{};
            if (instHasGuides && strandIdx < asset->guideBindings.size()) {
                const scene::StrandGuideBinding& gb = asset->guideBindings[strandIdx];
                segBind.guideIndices[0] = guideBase + gb.guideIndices[0];
                segBind.guideIndices[1] = guideBase + gb.guideIndices[1];
                segBind.guideIndices[2] = guideBase + gb.guideIndices[2];
                segBind.guideIndices[3] = 1u;
                segBind.guideWeightsClump[0] = gb.guideWeights[0];
                segBind.guideWeightsClump[1] = gb.guideWeights[1];
                segBind.guideWeightsClump[2] = gb.guideWeights[2];
                segBind.guideWeightsClump[3] = gb.clumpWeight;
            }
            if (instHasScalp && strandIdx < asset->scalpBindings.size()) {
                const uint32_t scalpIdx = uint32_t(strandScalpBindings.size());
                strandScalpBindings.push_back(packScalpBinding(asset->scalpBindings[strandIdx]));
                segBind.guideIndices[3] |= 0x80000000u | ((scalpIdx & 0x3FFFFFFFu) << 1u);
            }

            for (uint32_t i = 0; i + 1 < strand.points.size(); ++i) {
                StrandSegmentHot hot{};
                StrandSegmentCold cold{};
                hot.a[0] = worldPos[i].x;
                hot.a[1] = worldPos[i].y;
                hot.a[2] = worldPos[i].z;
                hot.a[3] = strand.points[i].radius * radiusScale;
                hot.b[0] = worldPos[i + 1].x;
                hot.b[1] = worldPos[i + 1].y;
                hot.b[2] = worldPos[i + 1].z;
                hot.b[3] = strand.points[i + 1].radius * radiusScale;
                hot.params[0] = lengths[i] * invTotalLen;
                hot.params[1] = lengths[i + 1] * invTotalLen;
                hot.params[2] = strand.opacity;
                hot.params[3] = lodRank;
                hot.identity[0] = namespacedStrandId;
                hot.identity[1] = i;
                hot.identity[2] = globalMaterial;
                hot.identity[3] = packStrandOctNormal(worldNormal.x, worldNormal.y, worldNormal.z);

                cold.normal[0] = worldNormal.x;
                cold.normal[1] = worldNormal.y;
                cold.normal[2] = worldNormal.z;
                cold.normal[3] = 0.0f;
                cold.previousA[0] = prevWorldPos[i].x;
                cold.previousA[1] = prevWorldPos[i].y;
                cold.previousA[2] = prevWorldPos[i].z;
                cold.previousA[3] = 0.0f;
                cold.previousB[0] = prevWorldPos[i + 1].x;
                cold.previousB[1] = prevWorldPos[i + 1].y;
                cold.previousB[2] = prevWorldPos[i + 1].z;
                cold.previousB[3] = 0.0f;

                segmentsHot.push_back(hot);
                segmentsCold.push_back(cold);
                segmentBindings.push_back(segBind);
            }
        }
    }

    if (segmentsHot.empty()) {
        snapshot_.segmentCount = 0;
        snapshot_.guideCount = 0;
        snapshot_.guidePointCount = 0;
        snapshot_.materialCount = 0;
        snapshot_.visibleInstanceCount = 0;
        snapshot_.hasNearFieldMaterial = false;
        snapshot_.boundsMin = float3(0.0f, 0.0f, 0.0f);
        snapshot_.boundsMax = float3(0.0f, 0.0f, 0.0f);
        snapshot_.maxRadius = 0.001f;
        snapshot_.effectiveLodBias = 1.0f;
        snapshot_.materialGeneration.reset();
        pendingHot_.clear();
        pendingCold_.clear();
        pendingGuideCurves_.clear();
        pendingGuideRestPoints_.clear();
        pendingSegmentBindings_.clear();
        pendingMaterials_.clear();
        lastBuiltMaterials_.clear();
        lastGuideTopologyHash_ = 0;
        pendingGeometryUpload_ = false;
        pendingMaterialUpload_ = false;
        ++snapshot_.geometryRevision;
        ++snapshot_.materialRevision;
        ++snapshot_.guideTopologyRevision;
        ++snapshot_.revision;
        return {};
    }

    auto generation = MaterialGeneration::create(payloads, 0, log, authored);
    if (!generation || !generation->supports(MaterialEvaluationTarget::StrandVisibility, log)) {
        return makeError(Error::InvalidArgument);
    }

    pendingHot_ = std::move(segmentsHot);
    pendingCold_ = std::move(segmentsCold);
    if (anyInstanceHasGuides && !guideCurves.empty() && !guideRestPoints.empty()) {
        pendingGuideCurves_ = std::move(guideCurves);
        pendingGuideRestPoints_ = std::move(guideRestPoints);
        snapshot_.guideCount = uint32_t(pendingGuideCurves_.size());
        snapshot_.guidePointCount = uint32_t(pendingGuideRestPoints_.size());
        if (guideTopologyHash != lastGuideTopologyHash_) {
            lastGuideTopologyHash_ = guideTopologyHash;
            ++snapshot_.guideTopologyRevision;
        }
    }
    else {
        pendingGuideCurves_.clear();
        pendingGuideRestPoints_.clear();
        snapshot_.guideCount = 0;
        snapshot_.guidePointCount = 0;
        if (lastGuideTopologyHash_ != 0) {
            lastGuideTopologyHash_ = 0;
            ++snapshot_.guideTopologyRevision;
        }
    }

    const bool guidesMatchScalp = (snapshot_.guideCount == 0u) ||
        (guideScalpBindings.size() == pendingGuideCurves_.size());
    if (!scalpRestVertices.empty() && !scalpIndices.empty() &&
        !strandScalpBindings.empty() && guidesMatchScalp) {
        pendingGuideScalpBindings_ = (snapshot_.guideCount > 0u)
            ? std::move(guideScalpBindings)
            : std::vector<GroomSimScalpBinding>{};
        pendingStrandScalpBindings_ = std::move(strandScalpBindings);
        pendingScalpRestVertices_ = std::move(scalpRestVertices);
        pendingScalpIndices_ = std::move(scalpIndices);
        snapshot_.strandScalpBindingCount = uint32_t(pendingStrandScalpBindings_.size());
        snapshot_.scalpVertexCount = uint32_t(pendingScalpRestVertices_.size());
        snapshot_.scalpIndexCount = uint32_t(pendingScalpIndices_.size());
        if (primaryScalpVertCount > 0u &&
            size_t(primaryScalpVertOffset) + size_t(primaryScalpVertCount) <= pendingScalpRestVertices_.size()) {
            snapshot_.autoColliderCount = fitAnatomicalHeadColliders(
                pendingScalpRestVertices_.data() + primaryScalpVertOffset,
                primaryScalpVertCount,
                snapshot_.autoColliders);
        }
        else {
            snapshot_.autoColliders.fill({});
            snapshot_.autoColliderCount = 0;
        }
    }
    else {
        pendingGuideScalpBindings_.clear();
        pendingStrandScalpBindings_.clear();
        pendingScalpRestVertices_.clear();
        pendingScalpIndices_.clear();
        snapshot_.strandScalpBindingCount = 0;
        snapshot_.scalpVertexCount = 0;
        snapshot_.scalpIndexCount = 0;
        snapshot_.autoColliders.fill({});
        snapshot_.autoColliderCount = 0;
    }

    if ((snapshot_.guideCount > 0u || snapshot_.strandScalpBindingCount > 0u) && !segmentBindings.empty()) {
        pendingSegmentBindings_ = std::move(segmentBindings);
    }
    else {
        pendingSegmentBindings_.clear();
    }
    pendingGeometryUpload_ = true;

    const auto& genParams = generation->parameters();
    const bool materialsChanged =
        !snapshot_.materialsBuffer ||
        genParams.size() != lastBuiltMaterials_.size() ||
        (!genParams.empty() &&
         std::memcmp(genParams.data(), lastBuiltMaterials_.data(), genParams.size_bytes()) != 0);
    if (materialsChanged) {
        pendingMaterials_.assign(genParams.begin(), genParams.end());
        lastBuiltMaterials_ = pendingMaterials_;
        pendingMaterialUpload_ = true;
        ++snapshot_.materialRevision;
    }

    snapshot_.segmentCount = uint32_t(pendingHot_.size());
    snapshot_.materialCount = uint32_t(genParams.size());
    snapshot_.visibleInstanceCount = visibleCount;
    snapshot_.hasNearFieldMaterial = std::any_of(
        genParams.begin(),
        genParams.end(),
        [](const SceneMaterialData& mat) { return mat.rtxcrHairBaseColor[3] <= 1.5f; });
    snapshot_.boundsMin = boundsMin;
    snapshot_.boundsMax = boundsMax;
    snapshot_.maxRadius = maxRadius;
    snapshot_.effectiveLodBias = effectiveLodBias;
    snapshot_.materialGeneration = std::move(generation);
    ++snapshot_.geometryRevision;
    ++snapshot_.revision;
    return {};
}

Result<> GroomSubsystem::beginFrame(
    const RenderSubsystemFrameContext& context,
    RenderChangeBits& changes,
    std::string& log)
{
    changes = RenderChangeBits::None;
    lastLog_.clear();
    world_ = context.world;
    const scene::Scene* scene = world_ != nullptr ? world_->scene() : nullptr;

    if (scene == nullptr) {
        if (observedScene_ != nullptr || snapshot_.segmentCount > 0u) {
            clearSnapshotData(&context.host);
            observedScene_ = nullptr;
            observedSceneIdentity_ = 0;
            observedGroomGeometryRevision_ = 0;
            observedGroomMaterialRevision_ = 0;
            hasBuiltOnce_ = false;
            hadDynamicMotionLastFrame_ = false;
            lastBuiltWorldMatrices_.clear();
            ++snapshot_.geometryRevision;
            ++snapshot_.revision;
            changes |= RenderChangeBits::Geometry | RenderChangeBits::InvalidateTemporalHistory;
        }
        return {};
    }

    const uint64_t sceneIdentity = scene->resourceIdentity();
    const bool sceneChanged =
        !hasBuiltOnce_ || observedScene_ != scene || observedSceneIdentity_ != sceneIdentity;
    if (sceneChanged) {
        lastBuiltWorldMatrices_.clear();
        hadDynamicMotionLastFrame_ = false;
    }

    std::unordered_map<uint32_t, float4x4> currentWorlds;
    bool transformChanged = false;
    for (const scene::GroomInstance& inst : scene->groomInstances()) {
        if (!inst.visible || inst.densityScale <= 0.0f) {
            continue;
        }
        const float4x4 worldMat = scene->groomInstanceWorldMatrix(inst);
        currentWorlds.emplace(inst.id, worldMat);
        const auto prevIt = lastBuiltWorldMatrices_.find(inst.id);
        if (prevIt == lastBuiltWorldMatrices_.end() || !matricesEqual(prevIt->second, worldMat)) {
            transformChanged = true;
        }
    }
    if (currentWorlds.size() != lastBuiltWorldMatrices_.size()) {
        transformChanged = true;
    }

    const uint64_t geomRev = scene->groomGeometryRevision();
    const uint64_t matRev = scene->groomMaterialRevision();
    const bool geometryRevChanged = sceneChanged || geomRev != observedGroomGeometryRevision_;
    const bool materialRevChanged =
        sceneChanged ||
        matRev != observedGroomMaterialRevision_ ||
        hairAppearanceRevision_ != observedHairAppearanceRevision_;
    const bool needGeometryRebuild = geometryRevChanged || transformChanged || hadDynamicMotionLastFrame_;

    if (!needGeometryRebuild && !materialRevChanged) {
        return {};
    }

    if (needGeometryRebuild) {
        bool hadDynamicMotion = false;
        if (auto r = rebuildGeometryAndMaterials(*scene, currentWorlds, hadDynamicMotion, log); !r) {
            lastLog_ = log;
            return r;
        }
        hadDynamicMotionLastFrame_ = hadDynamicMotion;
        lastBuiltWorldMatrices_ = std::move(currentWorlds);
        if (geometryRevChanged || transformChanged) {
            changes |= RenderChangeBits::Geometry | RenderChangeBits::InvalidateTemporalHistory;
        }
        if (materialRevChanged) {
            changes |= RenderChangeBits::Material;
        }
    }
    else if (materialRevChanged) {
        if (auto r = rebuildMaterialsOnly(*scene, log); !r) {
            lastLog_ = log;
            return r;
        }
        changes |= RenderChangeBits::Material | RenderChangeBits::InvalidateTemporalHistory;
    }

    observedScene_ = scene;
    observedSceneIdentity_ = sceneIdentity;
    observedGroomGeometryRevision_ = geomRev;
    observedGroomMaterialRevision_ = matRev;
    observedHairAppearanceRevision_ = hairAppearanceRevision_;
    hasBuiltOnce_ = true;
    return {};
}

const char* groomHairDyePresetName(GroomHairDyePreset preset)
{
    switch (preset) {
    case GroomHairDyePreset::AssetDefault: return "asset-default";
    case GroomHairDyePreset::JetObsidian: return "jet-obsidian";
    case GroomHairDyePreset::EspressoBrown: return "espresso-brown";
    case GroomHairDyePreset::ChestnutCopper: return "chestnut-copper";
    case GroomHairDyePreset::HoneyBlonde: return "honey-blonde";
    case GroomHairDyePreset::PlatinumSilver: return "platinum-silver";
    case GroomHairDyePreset::SakuraRose: return "sakura-rose";
    case GroomHairDyePreset::CrimsonWine: return "crimson-wine";
    case GroomHairDyePreset::MidnightBlue: return "midnight-blue";
    default: return "asset-default";
    }
}

const char* groomHairDyePresetLabel(GroomHairDyePreset preset)
{
    switch (preset) {
    case GroomHairDyePreset::AssetDefault: return "Asset Default";
    case GroomHairDyePreset::JetObsidian: return "Jet Obsidian";
    case GroomHairDyePreset::EspressoBrown: return "Espresso Brown";
    case GroomHairDyePreset::ChestnutCopper: return "Chestnut Copper";
    case GroomHairDyePreset::HoneyBlonde: return "Honey Blonde";
    case GroomHairDyePreset::PlatinumSilver: return "Platinum Silver";
    case GroomHairDyePreset::SakuraRose: return "Sakura Rose";
    case GroomHairDyePreset::CrimsonWine: return "Crimson Wine";
    case GroomHairDyePreset::MidnightBlue: return "Midnight Blue";
    default: return "Asset Default";
    }
}

bool parseGroomHairDyePreset(std::string_view text, GroomHairDyePreset& outPreset)
{
    std::string key;
    key.reserve(text.size());
    for (unsigned char c : text) {
        if (std::isalnum(c)) {
            key.push_back(char(std::tolower(c)));
        }
    }
    if (key.empty() || key == "default" || key == "asset" || key == "assetdefault" || key == "none") {
        outPreset = GroomHairDyePreset::AssetDefault;
        return true;
    }
    if (key == "black" || key == "obsidian" || key == "jetobsidian" || key == "jetblack" || key == "raven") {
        outPreset = GroomHairDyePreset::JetObsidian;
        return true;
    }
    if (key == "brown" || key == "espresso" || key == "espressobrown" || key == "darkbrown") {
        outPreset = GroomHairDyePreset::EspressoBrown;
        return true;
    }
    if (key == "copper" || key == "chestnut" || key == "chestnutcopper" || key == "auburn" || key == "ginger") {
        outPreset = GroomHairDyePreset::ChestnutCopper;
        return true;
    }
    if (key == "blonde" || key == "blond" || key == "honey" || key == "honeyblonde" || key == "gold" || key == "golden") {
        outPreset = GroomHairDyePreset::HoneyBlonde;
        return true;
    }
    if (key == "silver" || key == "platinum" || key == "platinumsilver" || key == "white" || key == "ash") {
        outPreset = GroomHairDyePreset::PlatinumSilver;
        return true;
    }
    if (key == "pink" || key == "rose" || key == "sakura" || key == "sakurarose" || key == "pastelpink") {
        outPreset = GroomHairDyePreset::SakuraRose;
        return true;
    }
    if (key == "red" || key == "crimson" || key == "wine" || key == "crimsonwine" || key == "burgundy") {
        outPreset = GroomHairDyePreset::CrimsonWine;
        return true;
    }
    if (key == "blue" || key == "midnight" || key == "midnightblue" || key == "sapphire" || key == "navy") {
        outPreset = GroomHairDyePreset::MidnightBlue;
        return true;
    }
    return false;
}

GroomHairAppearanceOverride makeGroomHairDyeOverride(GroomHairDyePreset preset)
{
    GroomHairAppearanceOverride ov{};
    ov.preset = preset;
    ov.harmonizeEyebrows = true;
    switch (preset) {
    case GroomHairDyePreset::AssetDefault:
        ov.enabled = false;
        return ov;
    case GroomHairDyePreset::JetObsidian:
        ov.enabled = true;
        ov.melanin = 0.94f;
        ov.melaninRedness = 0.06f;
        ov.dyeWeight = 0.0f;
        ov.dyeTint = float3(0.04f, 0.04f, 0.05f);
        ov.longitudinalRoughness = 0.22f;
        ov.azimuthalRoughness = 0.24f;
        ov.cuticleAngleDegrees = 2.6f;
        ov.diffuseReflectionWeight = 0.015f;
        return ov;
    case GroomHairDyePreset::EspressoBrown:
        ov.enabled = true;
        ov.melanin = 0.74f;
        ov.melaninRedness = 0.24f;
        ov.dyeWeight = 0.0f;
        ov.dyeTint = float3(0.14f, 0.08f, 0.05f);
        ov.longitudinalRoughness = 0.25f;
        ov.azimuthalRoughness = 0.27f;
        ov.cuticleAngleDegrees = 2.8f;
        ov.diffuseReflectionWeight = 0.025f;
        return ov;
    case GroomHairDyePreset::ChestnutCopper:
        ov.enabled = true;
        ov.melanin = 0.44f;
        ov.melaninRedness = 0.78f;
        ov.dyeWeight = 0.0f;
        ov.dyeTint = float3(0.42f, 0.14f, 0.05f);
        ov.longitudinalRoughness = 0.24f;
        ov.azimuthalRoughness = 0.26f;
        ov.cuticleAngleDegrees = 2.9f;
        ov.diffuseReflectionWeight = 0.035f;
        return ov;
    case GroomHairDyePreset::HoneyBlonde:
        ov.enabled = true;
        ov.melanin = 0.17f;
        ov.melaninRedness = 0.34f;
        ov.dyeWeight = 0.0f;
        ov.dyeTint = float3(0.68f, 0.48f, 0.20f);
        ov.longitudinalRoughness = 0.24f;
        ov.azimuthalRoughness = 0.27f;
        ov.cuticleAngleDegrees = 2.8f;
        ov.diffuseReflectionWeight = 0.045f;
        return ov;
    case GroomHairDyePreset::PlatinumSilver:
        ov.enabled = true;
        ov.melanin = 0.06f;
        ov.melaninRedness = 0.05f;
        ov.dyeWeight = 1.0f;
        ov.dyeTint = float3(0.68f, 0.70f, 0.76f);
        ov.longitudinalRoughness = 0.21f;
        ov.azimuthalRoughness = 0.25f;
        ov.cuticleAngleDegrees = 2.5f;
        ov.diffuseReflectionWeight = 0.070f;
        return ov;
    case GroomHairDyePreset::SakuraRose:
        ov.enabled = true;
        ov.melanin = 0.18f;
        ov.melaninRedness = 0.55f;
        ov.dyeWeight = 1.0f;
        ov.dyeTint = float3(0.76f, 0.20f, 0.34f);
        ov.longitudinalRoughness = 0.23f;
        ov.azimuthalRoughness = 0.26f;
        ov.cuticleAngleDegrees = 2.7f;
        ov.diffuseReflectionWeight = 0.080f;
        return ov;
    case GroomHairDyePreset::CrimsonWine:
        ov.enabled = true;
        ov.melanin = 0.55f;
        ov.melaninRedness = 0.85f;
        ov.dyeWeight = 1.0f;
        ov.dyeTint = float3(0.34f, 0.025f, 0.045f);
        ov.longitudinalRoughness = 0.22f;
        ov.azimuthalRoughness = 0.25f;
        ov.cuticleAngleDegrees = 2.8f;
        ov.diffuseReflectionWeight = 0.060f;
        return ov;
    case GroomHairDyePreset::MidnightBlue:
        ov.enabled = true;
        ov.melanin = 0.62f;
        ov.melaninRedness = 0.05f;
        ov.dyeWeight = 1.0f;
        ov.dyeTint = float3(0.022f, 0.065f, 0.32f);
        ov.longitudinalRoughness = 0.22f;
        ov.azimuthalRoughness = 0.25f;
        ov.cuticleAngleDegrees = 2.6f;
        ov.diffuseReflectionWeight = 0.060f;
        return ov;
    default:
        ov.enabled = false;
        return ov;
    }
}

void GroomSubsystem::setHairAppearanceOverride(const GroomHairAppearanceOverride& overrideParams)
{
    if (hairAppearanceOverridesEqual(hairAppearanceOverride_, overrideParams)) {
        return;
    }
    hairAppearanceOverride_ = overrideParams;
    ++hairAppearanceRevision_;
}

Result<> GroomSubsystem::recordPreGraph(const RenderSubsystemFrameContext& context, std::string& log)
{
    if (!pendingGeometryUpload_ && !pendingMaterialUpload_) {
        return {};
    }
    if (device_ == nullptr || context.commandBuffer == nullptr) {
        log = "GroomSubsystem::recordPreGraph requires initialized device and active command buffer";
        lastLog_ = log;
        return makeError(Error::InvalidArgument);
    }

    CommandBuffer& commands = *context.commandBuffer;
    bool wroteTransfer = false;

    if (pendingGeometryUpload_ && !pendingHot_.empty()) {
        const uint32_t requiredSegs = uint32_t(pendingHot_.size());
        if (!snapshot_.segmentsBuffer || snapshot_.segmentCapacity < requiredSegs) {
            const uint32_t newCap = computeBufferCapacity(requiredSegs);
            const uint64_t totalBytes = uint64_t(newCap) * kStrandSegmentTotalStride;
            auto bufResult = device_->createBuffer(BufferDesc{
                .size = totalBytes,
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource |
                    BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::Device,
            });
            if (!bufResult || !*bufResult) {
                log = "GroomSubsystem failed to allocate Device segmentsBuffer";
                lastLog_ = log;
                return makeError(bufResult ? Error::Failure : bufResult.error());
            }
            if (snapshot_.segmentsBuffer) {
                context.host.retire(snapshot_.segmentsBuffer);
            }
            snapshot_.segmentsBuffer = std::shared_ptr<Buffer>(std::move(*bufResult));
            snapshot_.segmentCapacity = newCap;
            snapshot_.hotRegionBytes = uint64_t(newCap) * sizeof(StrandSegmentHot);
            snapshot_.coldRegionBytes = uint64_t(newCap) * sizeof(StrandSegmentCold);
        }

        if (auto r = stageAndCopyBuffer(*device_, commands, snapshot_.segmentsBuffer.get(), 0u,
                                        pendingHot_.data(), pendingHot_.size() * sizeof(StrandSegmentHot),
                                        wroteTransfer);
            !r) {
            log = "GroomSubsystem failed to upload StrandSegmentHot buffer";
            lastLog_ = log;
            return r;
        }
        if (auto r = stageAndCopyBuffer(*device_, commands, snapshot_.segmentsBuffer.get(),
                                        snapshot_.hotRegionBytes, pendingCold_.data(),
                                        pendingCold_.size() * sizeof(StrandSegmentCold), wroteTransfer);
            !r) {
            log = "GroomSubsystem failed to upload StrandSegmentCold buffer";
            lastLog_ = log;
            return r;
        }

        if (!pendingGuideCurves_.empty() && !pendingGuideRestPoints_.empty() &&
            pendingSegmentBindings_.size() == pendingHot_.size()) {
            const uint32_t reqGuides = uint32_t(pendingGuideCurves_.size());
            if (!snapshot_.guideCurvesBuffer || snapshot_.guideCapacity < reqGuides) {
                const uint32_t newCap = std::max(reqGuides, 256u);
                auto bufResult = device_->createBuffer(BufferDesc{
                    .size = uint64_t(newCap) * sizeof(GroomSimGuideCurve),
                    .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
                    .memoryLocation = MemoryLocation::Device,
                });
                if (!bufResult || !*bufResult) {
                    log = "GroomSubsystem failed to allocate Device guideCurvesBuffer";
                    lastLog_ = log;
                    return makeError(bufResult ? Error::Failure : bufResult.error());
                }
                if (snapshot_.guideCurvesBuffer) {
                    context.host.retire(snapshot_.guideCurvesBuffer);
                }
                snapshot_.guideCurvesBuffer = std::shared_ptr<Buffer>(std::move(*bufResult));
                snapshot_.guideCapacity = newCap;
            }
            const uint32_t reqGuidePts = uint32_t(pendingGuideRestPoints_.size());
            if (!snapshot_.guideRestPointsBuffer || snapshot_.guidePointCapacity < reqGuidePts) {
                const uint32_t newCap = std::max(reqGuidePts, 4096u);
                auto bufResult = device_->createBuffer(BufferDesc{
                    .size = uint64_t(newCap) * sizeof(GroomSimGuidePoint),
                    .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
                    .memoryLocation = MemoryLocation::Device,
                });
                if (!bufResult || !*bufResult) {
                    log = "GroomSubsystem failed to allocate Device guideRestPointsBuffer";
                    lastLog_ = log;
                    return makeError(bufResult ? Error::Failure : bufResult.error());
                }
                if (snapshot_.guideRestPointsBuffer) {
                    context.host.retire(snapshot_.guideRestPointsBuffer);
                }
                snapshot_.guideRestPointsBuffer = std::shared_ptr<Buffer>(std::move(*bufResult));
                snapshot_.guidePointCapacity = newCap;
            }
            if (auto r = stageAndCopyBuffer(*device_, commands, snapshot_.guideCurvesBuffer.get(), 0u,
                                            pendingGuideCurves_.data(),
                                            pendingGuideCurves_.size() * sizeof(GroomSimGuideCurve), wroteTransfer);
                !r) {
                log = "GroomSubsystem failed to upload guideCurvesBuffer";
                lastLog_ = log;
                return r;
            }
            if (auto r = stageAndCopyBuffer(*device_, commands, snapshot_.guideRestPointsBuffer.get(), 0u,
                                            pendingGuideRestPoints_.data(),
                                            pendingGuideRestPoints_.size() * sizeof(GroomSimGuidePoint), wroteTransfer);
                !r) {
                log = "GroomSubsystem failed to upload guideRestPointsBuffer";
                lastLog_ = log;
                return r;
            }
        }
        if (!pendingSegmentBindings_.empty()) {
            if (!snapshot_.segmentBindingsBuffer ||
                snapshot_.segmentBindingsBuffer->desc().size <
                    uint64_t(snapshot_.segmentCapacity) * sizeof(GroomSimSegmentBinding)) {
                auto bufResult = device_->createBuffer(BufferDesc{
                    .size = uint64_t(snapshot_.segmentCapacity) * sizeof(GroomSimSegmentBinding),
                    .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
                    .memoryLocation = MemoryLocation::Device,
                });
                if (!bufResult || !*bufResult) {
                    log = "GroomSubsystem failed to allocate Device segmentBindingsBuffer";
                    lastLog_ = log;
                    return makeError(bufResult ? Error::Failure : bufResult.error());
                }
                if (snapshot_.segmentBindingsBuffer) {
                    context.host.retire(snapshot_.segmentBindingsBuffer);
                }
                snapshot_.segmentBindingsBuffer = std::shared_ptr<Buffer>(std::move(*bufResult));
            }
            if (auto r = stageAndCopyBuffer(*device_, commands, snapshot_.segmentBindingsBuffer.get(), 0u,
                                            pendingSegmentBindings_.data(),
                                            pendingSegmentBindings_.size() * sizeof(GroomSimSegmentBinding),
                                            wroteTransfer);
                !r) {
                log = "GroomSubsystem failed to upload segmentBindingsBuffer";
                lastLog_ = log;
                return r;
            }
        }
        if (!pendingStrandScalpBindings_.empty() &&
            !pendingScalpRestVertices_.empty() && !pendingScalpIndices_.empty()) {
            auto ensureAndUpload = [&](std::shared_ptr<Buffer>& buf, const void* data, size_t bytes, const char* label) -> Result<> {
                if (!buf || buf->desc().size < bytes) {
                    auto created = device_->createBuffer(BufferDesc{
                        .size = std::max<size_t>(bytes, 256u),
                        .usage = BufferUsageBits::Storage | BufferUsageBits::TransferDestination,
                        .memoryLocation = MemoryLocation::Device,
                    });
                    if (!created || !*created) {
                        log = std::string("GroomSubsystem failed to allocate Device ") + label;
                        lastLog_ = log;
                        return makeError(created ? Error::Failure : created.error());
                    }
                    if (buf) {
                        context.host.retire(buf);
                    }
                    buf = std::shared_ptr<Buffer>(std::move(*created));
                }
                if (auto r = stageAndCopyBuffer(*device_, commands, buf.get(), 0u, data, bytes, wroteTransfer); !r) {
                    log = std::string("GroomSubsystem failed to upload ") + label;
                    lastLog_ = log;
                    return r;
                }
                return {};
            };
            if (!pendingGuideScalpBindings_.empty()) {
                if (auto r = ensureAndUpload(snapshot_.guideScalpBindingsBuffer, pendingGuideScalpBindings_.data(),
                                             pendingGuideScalpBindings_.size() * sizeof(GroomSimScalpBinding),
                                             "guideScalpBindingsBuffer");
                    !r) { return r; }
            }
            if (auto r = ensureAndUpload(snapshot_.strandScalpBindingsBuffer, pendingStrandScalpBindings_.data(),
                                         pendingStrandScalpBindings_.size() * sizeof(GroomSimScalpBinding),
                                         "strandScalpBindingsBuffer");
                !r) { return r; }
            if (auto r = ensureAndUpload(snapshot_.scalpRestVerticesBuffer, pendingScalpRestVertices_.data(),
                                         pendingScalpRestVertices_.size() * sizeof(std::array<float, 4>),
                                         "scalpRestVerticesBuffer");
                !r) { return r; }
            if (auto r = ensureAndUpload(snapshot_.scalpIndicesBuffer, pendingScalpIndices_.data(),
                                         pendingScalpIndices_.size() * sizeof(uint32_t),
                                         "scalpIndicesBuffer");
                !r) { return r; }
        }
        ++snapshot_.geometryUploadCount;
        pendingHot_.clear();
        pendingCold_.clear();
        pendingGuideCurves_.clear();
        pendingGuideRestPoints_.clear();
        pendingSegmentBindings_.clear();
        pendingGuideScalpBindings_.clear();
        pendingStrandScalpBindings_.clear();
        pendingScalpRestVertices_.clear();
        pendingScalpIndices_.clear();
        pendingGeometryUpload_ = false;
    }

    if (pendingMaterialUpload_ && !pendingMaterials_.empty()) {
        if (!snapshot_.materialsBuffer) {
            auto bufResult = device_->createBuffer(BufferDesc{
                .size = uint64_t(kMaxMaterials) * sizeof(SceneMaterialData),
                .usage = BufferUsageBits::Storage | BufferUsageBits::TransferSource |
                    BufferUsageBits::TransferDestination,
                .memoryLocation = MemoryLocation::Device,
            });
            if (!bufResult || !*bufResult) {
                log = "GroomSubsystem failed to allocate Device materialsBuffer";
                lastLog_ = log;
                return makeError(bufResult ? Error::Failure : bufResult.error());
            }
            snapshot_.materialsBuffer = std::shared_ptr<Buffer>(std::move(*bufResult));
        }

        if (auto r = stageAndCopyBuffer(*device_, commands, snapshot_.materialsBuffer.get(), 0u,
                                        pendingMaterials_.data(),
                                        pendingMaterials_.size() * sizeof(SceneMaterialData), wroteTransfer);
            !r) {
            log = "GroomSubsystem failed to upload SceneMaterialData buffer";
            lastLog_ = log;
            return r;
        }
        ++snapshot_.materialUploadCount;
        pendingMaterials_.clear();
        pendingMaterialUpload_ = false;
    }

    if (wroteTransfer) {
        if (snapshot_.segmentsBuffer) {
            if (auto r = commands.retainResource(snapshot_.segmentsBuffer); !r) {
                return r;
            }
        }
        if (snapshot_.materialsBuffer) {
            if (auto r = commands.retainResource(snapshot_.materialsBuffer); !r) {
                return r;
            }
        }
        if (snapshot_.guideCurvesBuffer) {
            if (auto r = commands.retainResource(snapshot_.guideCurvesBuffer); !r) {
                return r;
            }
        }
        if (snapshot_.guideRestPointsBuffer) {
            if (auto r = commands.retainResource(snapshot_.guideRestPointsBuffer); !r) {
                return r;
            }
        }
        if (snapshot_.segmentBindingsBuffer) {
            if (auto r = commands.retainResource(snapshot_.segmentBindingsBuffer); !r) {
                return r;
            }
        }
        if (snapshot_.guideScalpBindingsBuffer) {
            if (auto r = commands.retainResource(snapshot_.guideScalpBindingsBuffer); !r) {
                return r;
            }
        }
        if (snapshot_.strandScalpBindingsBuffer) {
            if (auto r = commands.retainResource(snapshot_.strandScalpBindingsBuffer); !r) {
                return r;
            }
        }
        if (snapshot_.scalpRestVerticesBuffer) {
            if (auto r = commands.retainResource(snapshot_.scalpRestVerticesBuffer); !r) {
                return r;
            }
        }
        if (snapshot_.scalpIndicesBuffer) {
            if (auto r = commands.retainResource(snapshot_.scalpIndicesBuffer); !r) {
                return r;
            }
        }
        const MemoryBarrierDesc memory{
            .before = {PipelineStageBits::Transfer, AccessBits::TransferWrite},
            .after = {PipelineStageBits::Transfer | PipelineStageBits::ComputeShader |
                          PipelineStageBits::VertexShader,
                      AccessBits::TransferRead | AccessBits::ShaderRead},
        };
        if (auto r = commands.synchronize({.memory = {&memory, 1}}); !r) {
            log = "GroomSubsystem failed to record post-upload transfer barrier";
            lastLog_ = log;
            return r;
        }
    }
    return {};
}

void GroomSubsystem::shutdown()
{
    clearSnapshotData(nullptr);
    assetCache_.clear();
    lastBuiltWorldMatrices_.clear();
    observedScene_ = nullptr;
    observedSceneIdentity_ = 0;
    observedGroomGeometryRevision_ = 0;
    observedGroomMaterialRevision_ = 0;
    hasBuiltOnce_ = false;
    hadDynamicMotionLastFrame_ = false;
    device_ = nullptr;
    world_ = nullptr;
    lastLog_.clear();
}

} // namespace metallic::render
