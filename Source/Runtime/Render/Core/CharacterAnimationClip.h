#pragma once

#include "Runtime/Render/GAPI/RHIResult.h"
#include "Runtime/Scene/scene.h"

#include <json.hpp>

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace metallic::render {

// ============================================================================
// MCAN v1 Binary Animation Clip Format (converted from Skyrim SE 64-bit .hkx)
// ============================================================================

inline constexpr std::array<char, 4> kCharacterAnimMagic{'M', 'C', 'A', 'N'};
inline constexpr uint32_t kCharacterAnimVersion = 1u;
inline constexpr std::string_view kCharacterAnimBinExtension = ".mcanim.bin";
inline constexpr std::string_view kCharacterOzzAnimExtension = ".ozz";
inline constexpr std::string_view kCharacterOzzAdditiveExtension = ".additive.ozz";
inline constexpr std::string_view kCharacterOzzSkeletonExtension = ".skeleton.ozz";
inline constexpr const char* kDefaultLocalAnimRelativeDir =
    "Asset/LookDev/GroomShowcase/LocalCharacters/AnnieFullBody/Animations";

inline constexpr uint32_t kCharacterAnimFlagLoopingHint = 1u << 0u;
inline constexpr uint32_t kCharacterAnimFlagAdditive = 1u << 1u;
inline constexpr uint32_t kCharacterAnimFlagHasRootMotion = 1u << 2u;
inline constexpr uint32_t kCharacterAnimFlagRestRelative = 1u << 3u;

inline constexpr uint32_t kCharacterAnimTrackHasRot = 1u << 0u;
inline constexpr uint32_t kCharacterAnimTrackRotDynamic = 1u << 1u;
inline constexpr uint32_t kCharacterAnimTrackHasPos = 1u << 2u;
inline constexpr uint32_t kCharacterAnimTrackPosDynamic = 1u << 3u;
inline constexpr uint32_t kCharacterAnimTrackHasScale = 1u << 4u;
inline constexpr uint32_t kCharacterAnimTrackScaleDynamic = 1u << 5u;
inline constexpr uint32_t kCharacterAnimTrackRotRestRelative = 1u << 6u;

struct AnimQuat {
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float w = 1.0f;
};

inline AnimQuat animQuatIdentity()
{
    return AnimQuat{0.0f, 0.0f, 0.0f, 1.0f};
}

inline AnimQuat animQuatNormalize(AnimQuat q)
{
    const float n2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    if (!(n2 > 1e-12f) || !std::isfinite(n2)) {
        return animQuatIdentity();
    }
    const float invN = 1.0f / std::sqrt(n2);
    return AnimQuat{q.x * invN, q.y * invN, q.z * invN, q.w * invN};
}

inline AnimQuat animQuatMul(const AnimQuat& a, const AnimQuat& b)
{
    return AnimQuat{
        a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
        a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
        a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
    };
}

inline AnimQuat animQuatSlerp(AnimQuat a, AnimQuat b, float t)
{
    t = std::clamp(t, 0.0f, 1.0f);
    float d = a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    if (d < 0.0f) {
        d = -d;
        b.x = -b.x;
        b.y = -b.y;
        b.z = -b.z;
        b.w = -b.w;
    }
    if (d > 0.9995f) {
        return animQuatNormalize(AnimQuat{
            a.x + (b.x - a.x) * t,
            a.y + (b.y - a.y) * t,
            a.z + (b.z - a.z) * t,
            a.w + (b.w - a.w) * t,
        });
    }
    const float theta0 = std::acos(std::clamp(d, -1.0f, 1.0f));
    const float sinTheta0 = std::sin(theta0);
    if (sinTheta0 < 1e-6f) {
        return animQuatNormalize(a);
    }
    const float s0 = std::sin((1.0f - t) * theta0) / sinTheta0;
    const float s1 = std::sin(t * theta0) / sinTheta0;
    return animQuatNormalize(AnimQuat{
        s0 * a.x + s1 * b.x,
        s0 * a.y + s1 * b.y,
        s0 * a.z + s1 * b.z,
        s0 * a.w + s1 * b.w,
    });
}

inline AnimQuat animQuatFromMat3(const float4x4& m)
{
    // Shepperd's method on orthonormalized upper 3x3
    float3 c0(m.a00, m.a10, m.a20);
    float3 c1(m.a01, m.a11, m.a21);
    float3 c2(m.a02, m.a12, m.a22);
    const float l0 = length(c0);
    const float l1 = length(c1);
    const float l2 = length(c2);
    if (l0 > 1e-6f) { c0 = c0 * (1.0f / l0); } else { c0 = float3(1.0f, 0.0f, 0.0f); }
    if (l1 > 1e-6f) { c1 = c1 * (1.0f / l1); } else { c1 = float3(0.0f, 1.0f, 0.0f); }
    if (l2 > 1e-6f) { c2 = c2 * (1.0f / l2); } else { c2 = float3(0.0f, 0.0f, 1.0f); }

    const float r00 = c0.x, r01 = c1.x, r02 = c2.x;
    const float r10 = c0.y, r11 = c1.y, r12 = c2.y;
    const float r20 = c0.z, r21 = c1.z, r22 = c2.z;
    const float trace = r00 + r11 + r22;
    AnimQuat q{};
    if (trace > 0.0f) {
        const float s = std::sqrt(trace + 1.0f) * 2.0f;
        q.w = 0.25f * s;
        q.x = (r21 - r12) / s;
        q.y = (r02 - r20) / s;
        q.z = (r10 - r01) / s;
    } else if (r00 > r11 && r00 > r22) {
        const float s = std::sqrt(std::max(1.0f + r00 - r11 - r22, 1e-12f)) * 2.0f;
        q.w = (r21 - r12) / s;
        q.x = 0.25f * s;
        q.y = (r01 + r10) / s;
        q.z = (r02 + r20) / s;
    } else if (r11 > r22) {
        const float s = std::sqrt(std::max(1.0f + r11 - r00 - r22, 1e-12f)) * 2.0f;
        q.w = (r02 - r20) / s;
        q.x = (r01 + r10) / s;
        q.y = 0.25f * s;
        q.z = (r12 + r21) / s;
    } else {
        const float s = std::sqrt(std::max(1.0f + r22 - r00 - r11, 1e-12f)) * 2.0f;
        q.w = (r10 - r01) / s;
        q.x = (r02 + r20) / s;
        q.y = (r12 + r21) / s;
        q.z = 0.25f * s;
    }
    return animQuatNormalize(q);
}

inline float4x4 animMat4FromTrs(float3 pos, const AnimQuat& rot, float3 scale)
{
    const AnimQuat q = animQuatNormalize(rot);
    const float xx = q.x * q.x, yy = q.y * q.y, zz = q.z * q.z;
    const float xy = q.x * q.y, xz = q.x * q.z, yz = q.y * q.z;
    const float wx = q.w * q.x, wy = q.w * q.y, wz = q.w * q.z;

    const float r00 = (1.0f - 2.0f * (yy + zz)) * scale.x;
    const float r01 = (2.0f * (xy - wz)) * scale.y;
    const float r02 = (2.0f * (xz + wy)) * scale.z;

    const float r10 = (2.0f * (xy + wz)) * scale.x;
    const float r11 = (1.0f - 2.0f * (xx + zz)) * scale.y;
    const float r12 = (2.0f * (yz - wx)) * scale.z;

    const float r20 = (2.0f * (xz - wy)) * scale.x;
    const float r21 = (2.0f * (yz + wx)) * scale.y;
    const float r22 = (1.0f - 2.0f * (xx + yy)) * scale.z;

    return float4x4(
        r00, r01, r02, pos.x,
        r10, r11, r12, pos.y,
        r20, r21, r22, pos.z,
        0.0f, 0.0f, 0.0f, 1.0f);
}

struct AnimDecomposedTrs {
    float3 pos{0.0f, 0.0f, 0.0f};
    AnimQuat rot{};
    float3 scale{1.0f, 1.0f, 1.0f};
};

inline AnimDecomposedTrs animDecomposeMat4(const float4x4& m)
{
    AnimDecomposedTrs trs{};
    trs.pos = float3(m.a03, m.a13, m.a23);
    const float3 c0(m.a00, m.a10, m.a20);
    const float3 c1(m.a01, m.a11, m.a21);
    const float3 c2(m.a02, m.a12, m.a22);
    const float sx = length(c0);
    const float sy = length(c1);
    const float sz = length(c2);
    trs.scale = float3(sx > 1e-6f ? sx : 1.0f, sy > 1e-6f ? sy : 1.0f, sz > 1e-6f ? sz : 1.0f);
    trs.rot = animQuatFromMat3(m);
    return trs;
}

struct CharacterAnimationTrack {
    std::string boneName;
    uint32_t flags = 0u;
    uint32_t rotStartIndex = 0u;
    uint32_t posStartIndex = 0u;
    uint32_t scaleStartIndex = 0u;
};

struct CharacterAnimationTrackSample {
    bool hasRot = false;
    bool rotRestRelative = true;
    AnimQuat rot = animQuatIdentity();
    bool hasPos = false;
    float3 posDelta{0.0f, 0.0f, 0.0f};
    bool hasScale = false;
    float3 scaleMult{1.0f, 1.0f, 1.0f};
};

struct DiscoveredCharacterAnimationClip {
    std::string name;
    std::string label;
    std::string category;
    float durationSeconds = 0.0f;
    float sampleRateHz = 30.0f;
    uint32_t frameCount = 0u;
    bool loopHint = true;
    float turnYawDeg = 0.0f;
    bool isNativeOzz = false;
    std::filesystem::path filePath;
};

struct CharacterAnimationClip {
    std::string name;
    std::string label;
    std::string category;
    std::filesystem::path filePath;
    uint32_t flags = 0u;
    uint32_t frameCount = 0u;
    float durationSeconds = 0.0f;
    float sampleRateHz = 30.0f;
    float ankleYRestMeters = 0.0785f;
    float turnYawDeg = 0.0f;
    std::vector<CharacterAnimationTrack> tracks;
    std::vector<AnimQuat> rotSamples;
    std::vector<float3> posSamples;
    std::vector<float3> scaleSamples;

    bool valid() const { return frameCount > 0u && !tracks.empty(); }
    bool loopHint() const { return (flags & kCharacterAnimFlagLoopingHint) != 0u; }
    bool isAdditive() const { return (flags & kCharacterAnimFlagAdditive) != 0u; }

    float wrapOrClampTime(float timeSeconds, bool loop) const
    {
        if (!std::isfinite(timeSeconds) || durationSeconds <= 1e-5f || frameCount <= 1u) {
            return 0.0f;
        }
        if (loop) {
            float wrapped = std::fmod(timeSeconds, durationSeconds);
            if (wrapped < 0.0f) {
                wrapped += durationSeconds;
            }
            return wrapped;
        }
        return std::clamp(timeSeconds, 0.0f, durationSeconds);
    }

    void resolveFrameBracket(float timeSeconds, bool loop, uint32_t& outF0, uint32_t& outF1, float& outAlpha) const
    {
        if (frameCount <= 1u || durationSeconds <= 1e-5f) {
            outF0 = 0u;
            outF1 = 0u;
            outAlpha = 0.0f;
            return;
        }
        const float clampedT = wrapOrClampTime(timeSeconds, loop);
        const float maxIndexF = static_cast<float>(frameCount - 1u);
        const float fPos = std::clamp((clampedT / durationSeconds) * maxIndexF, 0.0f, maxIndexF);
        const uint32_t f0 = std::min(static_cast<uint32_t>(std::floor(fPos)), frameCount - 1u);
        const uint32_t f1 = std::min(f0 + 1u, frameCount - 1u);
        outF0 = f0;
        outF1 = f1;
        outAlpha = std::clamp(fPos - static_cast<float>(f0), 0.0f, 1.0f);
    }

    CharacterAnimationTrackSample sampleTrack(uint32_t trackIndex, uint32_t f0, uint32_t f1, float alpha) const
    {
        CharacterAnimationTrackSample out{};
        if (trackIndex >= tracks.size()) {
            return out;
        }
        const auto& tr = tracks[trackIndex];
        out.rotRestRelative = (tr.flags & kCharacterAnimTrackRotRestRelative) != 0u;

        if ((tr.flags & kCharacterAnimTrackHasRot) != 0u) {
            out.hasRot = true;
            if ((tr.flags & kCharacterAnimTrackRotDynamic) != 0u) {
                const AnimQuat& q0 = rotSamples[tr.rotStartIndex + f0];
                const AnimQuat& q1 = rotSamples[tr.rotStartIndex + f1];
                out.rot = (f0 == f1 || alpha <= 1e-6f) ? q0 : animQuatSlerp(q0, q1, alpha);
            } else {
                out.rot = rotSamples[tr.rotStartIndex];
            }
        }

        if ((tr.flags & kCharacterAnimTrackHasPos) != 0u) {
            out.hasPos = true;
            if ((tr.flags & kCharacterAnimTrackPosDynamic) != 0u) {
                const float3& p0 = posSamples[tr.posStartIndex + f0];
                const float3& p1 = posSamples[tr.posStartIndex + f1];
                out.posDelta = p0 * (1.0f - alpha) + p1 * alpha;
            } else {
                out.posDelta = posSamples[tr.posStartIndex];
            }
        }

        if ((tr.flags & kCharacterAnimTrackHasScale) != 0u) {
            out.hasScale = true;
            if ((tr.flags & kCharacterAnimTrackScaleDynamic) != 0u) {
                const float3& s0 = scaleSamples[tr.scaleStartIndex + f0];
                const float3& s1 = scaleSamples[tr.scaleStartIndex + f1];
                out.scaleMult = s0 * (1.0f - alpha) + s1 * alpha;
            } else {
                out.scaleMult = scaleSamples[tr.scaleStartIndex];
            }
        }
        return out;
    }

    static Result<CharacterAnimationClip> loadFromFile(
        const std::filesystem::path& binPath,
        std::string* outError = nullptr)
    {
        auto fail = [&](Error err, std::string msg) -> Result<CharacterAnimationClip> {
            if (outError != nullptr) {
                *outError = std::move(msg);
            }
            return makeError(err);
        };

        std::error_code ec;
        if (!std::filesystem::is_regular_file(binPath, ec)) {
            return fail(Error::InvalidArgument, "CharacterAnimationClip: file does not exist: " + binPath.string());
        }

        std::ifstream in(binPath, std::ios::binary | std::ios::ate);
        if (!in.good()) {
            return fail(Error::Failure, "CharacterAnimationClip: failed to open: " + binPath.string());
        }
        const std::streamsize rawSize = in.tellg();
        if (rawSize < 64) {
            return fail(Error::InvalidArgument, "CharacterAnimationClip: file too small for MCAN header: " + binPath.string());
        }
        std::vector<uint8_t> bytes(static_cast<size_t>(rawSize));
        in.seekg(0, std::ios::beg);
        if (!in.read(reinterpret_cast<char*>(bytes.data()), rawSize)) {
            return fail(Error::Failure, "CharacterAnimationClip: failed reading bytes: " + binPath.string());
        }

        struct RawHeader {
            char magic[4];
            uint32_t version;
            uint32_t flags;
            uint32_t frameCount;
            uint32_t trackCount;
            float durationSeconds;
            float sampleRateHz;
            float ankleYRestMeters;
            uint32_t boneNameBlobBytes;
            uint32_t trackDescOffset;
            uint32_t boneNameBlobOffset;
            uint32_t rotDataOffset;
            uint32_t posDataOffset;
            uint32_t scaleDataOffset;
            uint32_t rootMotionOffset;
            uint32_t reserved;
        };
        static_assert(sizeof(RawHeader) == 64u);

        RawHeader hdr{};
        std::memcpy(&hdr, bytes.data(), sizeof(RawHeader));
        if (std::memcmp(hdr.magic, kCharacterAnimMagic.data(), 4u) != 0) {
            return fail(Error::InvalidArgument, "CharacterAnimationClip: invalid MCAN magic in " + binPath.string());
        }
        if (hdr.version != kCharacterAnimVersion) {
            return fail(Error::InvalidArgument, "CharacterAnimationClip: unsupported MCAN version " + std::to_string(hdr.version));
        }
        if (hdr.frameCount == 0u || hdr.frameCount > 200000u || hdr.trackCount == 0u || hdr.trackCount > 2048u) {
            return fail(Error::InvalidArgument, "CharacterAnimationClip: invalid frameCount or trackCount in " + binPath.string());
        }
        if (!std::isfinite(hdr.durationSeconds) || hdr.durationSeconds < 0.0f ||
            !std::isfinite(hdr.sampleRateHz) || hdr.sampleRateHz <= 0.0f) {
            return fail(Error::InvalidArgument, "CharacterAnimationClip: non-finite timing fields in " + binPath.string());
        }

        const size_t totalBytes = bytes.size();
        auto checkRange = [&](size_t off, size_t len, const char* what) -> bool {
            if (off > totalBytes || len > totalBytes - off) {
                if (outError != nullptr) {
                    *outError = std::string("CharacterAnimationClip: out-of-bounds ") + what + " in " + binPath.string();
                }
                return false;
            }
            return true;
        };

        struct RawTrackDesc {
            uint32_t nameOffset;
            uint32_t nameLength;
            uint32_t flags;
            uint32_t rotStartIndex;
            uint32_t posStartIndex;
            uint32_t scaleStartIndex;
            uint32_t reserved0;
            uint32_t reserved1;
        };
        static_assert(sizeof(RawTrackDesc) == 32u);

        if (!checkRange(hdr.trackDescOffset, size_t(hdr.trackCount) * sizeof(RawTrackDesc), "trackDescs")) {
            return makeError(Error::InvalidArgument);
        }
        if (!checkRange(hdr.boneNameBlobOffset, hdr.boneNameBlobBytes, "boneNameBlob")) {
            return makeError(Error::InvalidArgument);
        }

        CharacterAnimationClip clip{};
        clip.filePath = binPath;
        clip.flags = hdr.flags;
        clip.frameCount = hdr.frameCount;
        clip.durationSeconds = hdr.durationSeconds;
        clip.sampleRateHz = hdr.sampleRateHz;
        clip.ankleYRestMeters = (std::isfinite(hdr.ankleYRestMeters) && hdr.ankleYRestMeters > 0.02f && hdr.ankleYRestMeters < 0.25f)
            ? hdr.ankleYRestMeters
            : 0.0785f;

        // Derive base clip name by stripping ".mcanim.bin"
        {
            std::string fn = binPath.filename().string();
            if (fn.size() > kCharacterAnimBinExtension.size() &&
                fn.ends_with(kCharacterAnimBinExtension)) {
                fn.resize(fn.size() - kCharacterAnimBinExtension.size());
            } else {
                fn = binPath.stem().string();
            }
            clip.name = fn;
            clip.label = fn;
            clip.category = "OAR";
        }

        // Read optional companion .mcanim.json metadata for display label & category
        {
            std::filesystem::path metaPath = binPath;
            std::string fn = binPath.filename().string();
            if (fn.ends_with(kCharacterAnimBinExtension)) {
                fn.replace(fn.size() - kCharacterAnimBinExtension.size(), kCharacterAnimBinExtension.size(), ".mcanim.json");
                metaPath = binPath.parent_path() / fn;
            }
            if (std::filesystem::is_regular_file(metaPath, ec)) {
                std::ifstream metaIn(metaPath);
                if (metaIn.good()) {
                    try {
                        nlohmann::json mj;
                        metaIn >> mj;
                        if (mj.is_object()) {
                            if (mj.contains("name") && mj["name"].is_string() && !mj["name"].get<std::string>().empty()) {
                                clip.name = mj["name"].get<std::string>();
                            }
                            if (mj.contains("label") && mj["label"].is_string() && !mj["label"].get<std::string>().empty()) {
                                clip.label = mj["label"].get<std::string>();
                            }
                            if (mj.contains("category") && mj["category"].is_string()) {
                                clip.category = mj["category"].get<std::string>();
                            }
                            if (mj.contains("turnYawDeg") && mj["turnYawDeg"].is_number()) {
                                const float ty = mj["turnYawDeg"].get<float>();
                                if (std::isfinite(ty)) {
                                    clip.turnYawDeg = ty;
                                }
                            }
                        }
                    } catch (...) {
                        // Optional metadata sidecar is advisory; binary clip remains valid.
                    }
                }
            }
        }

        clip.tracks.resize(hdr.trackCount);
        uint32_t maxRotEnd = 0u;
        uint32_t maxPosEnd = 0u;
        uint32_t maxScaleEnd = 0u;

        for (uint32_t i = 0u; i < hdr.trackCount; ++i) {
            RawTrackDesc td{};
            std::memcpy(&td, bytes.data() + hdr.trackDescOffset + size_t(i) * sizeof(RawTrackDesc), sizeof(RawTrackDesc));
            if (td.nameOffset > hdr.boneNameBlobBytes || td.nameLength > hdr.boneNameBlobBytes - td.nameOffset) {
                return fail(Error::InvalidArgument, "CharacterAnimationClip: out-of-bounds track bone name in " + binPath.string());
            }
            auto& tr = clip.tracks[i];
            tr.boneName.assign(
                reinterpret_cast<const char*>(bytes.data() + hdr.boneNameBlobOffset + td.nameOffset),
                td.nameLength);
            tr.flags = td.flags;
            tr.rotStartIndex = td.rotStartIndex;
            tr.posStartIndex = td.posStartIndex;
            tr.scaleStartIndex = td.scaleStartIndex;

            if ((td.flags & kCharacterAnimTrackHasRot) != 0u) {
                const uint32_t cnt = ((td.flags & kCharacterAnimTrackRotDynamic) != 0u) ? hdr.frameCount : 1u;
                maxRotEnd = std::max(maxRotEnd, td.rotStartIndex + cnt);
            }
            if ((td.flags & kCharacterAnimTrackHasPos) != 0u) {
                const uint32_t cnt = ((td.flags & kCharacterAnimTrackPosDynamic) != 0u) ? hdr.frameCount : 1u;
                maxPosEnd = std::max(maxPosEnd, td.posStartIndex + cnt);
            }
            if ((td.flags & kCharacterAnimTrackHasScale) != 0u) {
                const uint32_t cnt = ((td.flags & kCharacterAnimTrackScaleDynamic) != 0u) ? hdr.frameCount : 1u;
                maxScaleEnd = std::max(maxScaleEnd, td.scaleStartIndex + cnt);
            }
        }

        if (maxRotEnd > 0u) {
            if (!checkRange(hdr.rotDataOffset, size_t(maxRotEnd) * sizeof(AnimQuat), "rotData")) {
                return makeError(Error::InvalidArgument);
            }
            clip.rotSamples.resize(maxRotEnd);
            std::memcpy(clip.rotSamples.data(), bytes.data() + hdr.rotDataOffset, size_t(maxRotEnd) * sizeof(AnimQuat));
            for (AnimQuat& q : clip.rotSamples) {
                q = animQuatNormalize(q);
            }
        }
        if (maxPosEnd > 0u) {
            if (!checkRange(hdr.posDataOffset, size_t(maxPosEnd) * sizeof(float) * 3u, "posData")) {
                return makeError(Error::InvalidArgument);
            }
            clip.posSamples.resize(maxPosEnd);
            const auto* src = reinterpret_cast<const float*>(bytes.data() + hdr.posDataOffset);
            for (uint32_t i = 0u; i < maxPosEnd; ++i) {
                const float x = src[i * 3u + 0u];
                const float y = src[i * 3u + 1u];
                const float z = src[i * 3u + 2u];
                clip.posSamples[i] = (std::isfinite(x) && std::isfinite(y) && std::isfinite(z))
                    ? float3(x, y, z)
                    : float3(0.0f);
            }
        }
        if (maxScaleEnd > 0u) {
            if (!checkRange(hdr.scaleDataOffset, size_t(maxScaleEnd) * sizeof(float) * 3u, "scaleData")) {
                return makeError(Error::InvalidArgument);
            }
            clip.scaleSamples.resize(maxScaleEnd);
            const auto* src = reinterpret_cast<const float*>(bytes.data() + hdr.scaleDataOffset);
            for (uint32_t i = 0u; i < maxScaleEnd; ++i) {
                const float x = src[i * 3u + 0u];
                const float y = src[i * 3u + 1u];
                const float z = src[i * 3u + 2u];
                clip.scaleSamples[i] = (std::isfinite(x) && std::isfinite(y) && std::isfinite(z))
                    ? float3(x, y, z)
                    : float3(1.0f);
            }
        }

        return clip;
    }
};

// ============================================================================
// Discovery & Name Resolution Helpers
// ============================================================================

inline std::vector<DiscoveredCharacterAnimationClip> discoverCharacterAnimationClips(
    const std::filesystem::path& primaryDir = {},
    const std::filesystem::path& repoRoot = {})
{
    std::vector<DiscoveredCharacterAnimationClip> out;
    std::error_code ec;
    std::vector<std::filesystem::path> searchDirs;
    if (!primaryDir.empty() && std::filesystem::is_directory(primaryDir, ec)) {
        searchDirs.push_back(primaryDir);
    }

    std::filesystem::path root = repoRoot;
    if (root.empty()) {
#ifdef PROJECT_SOURCE_DIR
        root = std::filesystem::path(PROJECT_SOURCE_DIR);
#else
        root = std::filesystem::current_path(ec);
#endif
    }
    const std::filesystem::path fallbackDir = root / kDefaultLocalAnimRelativeDir;
    if (std::filesystem::is_directory(fallbackDir, ec)) {
        bool already = false;
        for (const auto& d : searchDirs) {
            if (std::filesystem::equivalent(d, fallbackDir, ec)) {
                already = true;
                break;
            }
        }
        if (!already) {
            searchDirs.push_back(fallbackDir);
        }
    }

    std::vector<std::string> seenLower;
    for (const auto& dir : searchDirs) {
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file(ec)) {
                continue;
            }
            const std::filesystem::path p = entry.path();
            const std::string fn = p.filename().string();
            if (!fn.ends_with(kCharacterAnimBinExtension)) {
                continue;
            }
            std::string low = fn;
            std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (std::find(seenLower.begin(), seenLower.end(), low) != seenLower.end()) {
                continue;
            }
            seenLower.push_back(low);

            // Fast header-only read (64 bytes) + optional .mcanim.json metadata
            DiscoveredCharacterAnimationClip item{};
            item.filePath = p;
            item.name = fn.substr(0u, fn.size() - kCharacterAnimBinExtension.size());
            item.label = item.name;
            item.category = "OAR";

            std::ifstream in(p, std::ios::binary);
            if (in.good()) {
                char magic[4]{};
                uint32_t ver = 0u, flags = 0u, frames = 0u, tracks = 0u;
                float dur = 0.0f, rate = 30.0f;
                in.read(magic, 4);
                in.read(reinterpret_cast<char*>(&ver), 4);
                in.read(reinterpret_cast<char*>(&flags), 4);
                in.read(reinterpret_cast<char*>(&frames), 4);
                in.read(reinterpret_cast<char*>(&tracks), 4);
                in.read(reinterpret_cast<char*>(&dur), 4);
                in.read(reinterpret_cast<char*>(&rate), 4);
                if (!in.good() || std::memcmp(magic, kCharacterAnimMagic.data(), 4u) != 0 || ver != kCharacterAnimVersion) {
                    continue;
                }
                item.frameCount = frames;
                item.durationSeconds = std::isfinite(dur) ? dur : 0.0f;
                item.sampleRateHz = (std::isfinite(rate) && rate > 0.0f) ? rate : 30.0f;
                item.loopHint = (flags & kCharacterAnimFlagLoopingHint) != 0u;
            }

            std::filesystem::path metaPath = p.parent_path() / (item.name + ".mcanim.json");
            if (std::filesystem::is_regular_file(metaPath, ec)) {
                std::ifstream metaIn(metaPath);
                if (metaIn.good()) {
                    try {
                        nlohmann::json mj;
                        metaIn >> mj;
                        if (mj.is_object()) {
                            if (mj.contains("name") && mj["name"].is_string() && !mj["name"].get<std::string>().empty()) {
                                item.name = mj["name"].get<std::string>();
                            }
                            if (mj.contains("label") && mj["label"].is_string() && !mj["label"].get<std::string>().empty()) {
                                item.label = mj["label"].get<std::string>();
                            }
                            if (mj.contains("category") && mj["category"].is_string()) {
                                item.category = mj["category"].get<std::string>();
                            }
                            if (mj.contains("turnYawDeg") && mj["turnYawDeg"].is_number()) {
                                const float ty = mj["turnYawDeg"].get<float>();
                                if (std::isfinite(ty)) {
                                    item.turnYawDeg = ty;
                                }
                            }
                        }
                    } catch (...) {
                    }
                }
            }
            out.push_back(std::move(item));
        }
        // Second pass: discover standalone native .ozz animation archives (skipping .skeleton.ozz and .mcanim.bin sibling caches)
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
            if (!entry.is_regular_file(ec)) {
                continue;
            }
            const std::filesystem::path p = entry.path();
            const std::string fn = p.filename().string();
            if (!fn.ends_with(kCharacterOzzAnimExtension) ||
                fn.ends_with(kCharacterOzzSkeletonExtension) ||
                fn.ends_with(kCharacterOzzAdditiveExtension)) {
                continue;
            }
            const std::string stem = fn.substr(0u, fn.size() - kCharacterOzzAnimExtension.size());
            std::filesystem::path siblingMcAnim = p.parent_path() / (stem + std::string(kCharacterAnimBinExtension));
            if (std::filesystem::is_regular_file(siblingMcAnim, ec)) {
                continue;
            }
            std::string low = fn;
            std::transform(low.begin(), low.end(), low.begin(), [](unsigned char c) { return char(std::tolower(c)); });
            if (std::find(seenLower.begin(), seenLower.end(), low) != seenLower.end()) {
                continue;
            }
            seenLower.push_back(low);

            DiscoveredCharacterAnimationClip item{};
            item.filePath = p;
            item.name = stem;
            item.label = stem + " [ozz]";
            item.category = "Ozz";
            item.isNativeOzz = true;
            item.loopHint = true;
            out.push_back(std::move(item));
        }
    }

    auto catRank = [](std::string_view cat) -> int {
        if (cat == "Idle") { return 0; }
        if (cat == "Locomotion") { return 1; }
        if (cat == "Turn") { return 2; }
        if (cat == "Pose") { return 3; }
        if (cat == "Magic") { return 4; }
        if (cat == "Reference") { return 5; }
        return 6;
    };
    std::sort(out.begin(), out.end(), [&](const auto& a, const auto& b) {
        const int ra = catRank(a.category);
        const int rb = catRank(b.category);
        if (ra != rb) { return ra < rb; }
        return a.label < b.label;
    });
    return out;
}

inline std::filesystem::path resolveCharacterAnimationClipPath(
    std::string_view query,
    const std::filesystem::path& primaryDir = {},
    const std::filesystem::path& repoRoot = {})
{
    if (query.empty()) {
        return {};
    }
    std::error_code ec;
    std::filesystem::path direct(query);
    if (std::filesystem::is_regular_file(direct, ec)) {
        return direct;
    }
    std::filesystem::path root = repoRoot;
    if (root.empty()) {
#ifdef PROJECT_SOURCE_DIR
        root = std::filesystem::path(PROJECT_SOURCE_DIR);
#else
        root = std::filesystem::current_path(ec);
#endif
    }
    if (direct.is_relative() && std::filesystem::is_regular_file(root / direct, ec)) {
        return root / direct;
    }

    auto normalize = [](std::string_view s) {
        std::string k;
        k.reserve(s.size());
        for (unsigned char c : s) {
            if (std::isalnum(c)) {
                k.push_back(static_cast<char>(std::tolower(c)));
            }
        }
        return k;
    };
    const std::string needle = normalize(query);
    const auto clips = discoverCharacterAnimationClips(primaryDir, root);
    for (const auto& c : clips) {
        if (normalize(c.name) == needle || normalize(c.label) == needle ||
            normalize(c.filePath.filename().string()) == needle) {
            return c.filePath;
        }
    }
    for (const auto& c : clips) {
        if (normalize(c.name).find(needle) != std::string::npos ||
            normalize(c.label).find(needle) != std::string::npos) {
            return c.filePath;
        }
    }
    return {};
}

} // namespace metallic::render
