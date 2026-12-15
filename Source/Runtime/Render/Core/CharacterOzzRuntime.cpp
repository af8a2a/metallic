#include "Runtime/Render/Core/CharacterOzzRuntime.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>

#include <spdlog/spdlog.h>

#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
#include "ozz/animation/offline/additive_animation_builder.h"
#include "ozz/animation/offline/animation_builder.h"
#include "ozz/animation/offline/animation_optimizer.h"
#include "ozz/animation/offline/raw_animation.h"
#include "ozz/animation/offline/raw_skeleton.h"
#include "ozz/animation/offline/skeleton_builder.h"
#include "ozz/animation/runtime/animation.h"
#include "ozz/animation/runtime/blending_job.h"
#include "ozz/animation/runtime/ik_aim_job.h"
#include "ozz/animation/runtime/ik_two_bone_job.h"
#include "ozz/animation/runtime/local_to_model_job.h"
#include "ozz/animation/runtime/sampling_job.h"
#include "ozz/animation/runtime/skeleton.h"
#include "ozz/animation/runtime/skeleton_utils.h"
#include "ozz/base/containers/vector.h"
#include "ozz/base/io/archive.h"
#include "ozz/base/io/stream.h"
#include "ozz/base/maths/quaternion.h"
#include "ozz/base/maths/simd_math.h"
#include "ozz/base/maths/simd_quaternion.h"
#include "ozz/base/maths/soa_transform.h"
#include "ozz/base/maths/transform.h"
#include "ozz/base/maths/vec_float.h"
#include "ozz/base/memory/unique_ptr.h"
#endif

namespace metallic::render {

namespace {

std::string toLowerAscii(std::string_view sv)
{
    std::string out;
    out.reserve(sv.size());
    for (unsigned char c : sv) {
        out.push_back(static_cast<char>(std::tolower(c)));
    }
    return out;
}

std::string normalizePathKey(const std::filesystem::path& p)
{
    std::error_code ec;
    std::filesystem::path canon = std::filesystem::weakly_canonical(p, ec);
    return toLowerAscii((ec ? p : canon).generic_string());
}

std::filesystem::path deriveSiblingOzzPath(const std::filesystem::path& mcanimPath, std::string_view suffix = ".ozz")
{
    std::string fn = mcanimPath.filename().string();
    if (fn.size() > kCharacterAnimBinExtension.size() &&
        fn.ends_with(kCharacterAnimBinExtension)) {
        fn.replace(fn.size() - kCharacterAnimBinExtension.size(), kCharacterAnimBinExtension.size(), suffix);
        return mcanimPath.parent_path() / fn;
    }
    std::filesystem::path out = mcanimPath;
    out.replace_extension(suffix);
    return out;
}

#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION

// Windows/UTF-8 safe ozz::io::Stream backed by std::fstream (avoids CRT fopen locale pitfalls).
class OzzStdFileStream final : public ozz::io::Stream {
public:
    OzzStdFileStream(const std::filesystem::path& path, bool writeMode)
        : writeMode_(writeMode)
    {
        if (writeMode_) {
            out_.open(path, std::ios::binary | std::ios::trunc);
            opened_ = out_.is_open();
        } else {
            in_.open(path, std::ios::binary);
            opened_ = in_.is_open();
            if (opened_) {
                in_.seekg(0, std::ios::end);
                size_ = static_cast<size_t>(std::max<std::streamoff>(0, in_.tellg()));
                in_.seekg(0, std::ios::beg);
            }
        }
    }

    bool opened() const override { return opened_; }

    size_t Read(void* buffer, size_t size) override
    {
        if (!opened_ || writeMode_ || size == 0u) {
            return 0u;
        }
        in_.read(reinterpret_cast<char*>(buffer), static_cast<std::streamsize>(size));
        return static_cast<size_t>(std::max<std::streamsize>(0, in_.gcount()));
    }

    size_t Write(const void* buffer, size_t size) override
    {
        if (!opened_ || !writeMode_ || size == 0u) {
            return 0u;
        }
        out_.write(reinterpret_cast<const char*>(buffer), static_cast<std::streamsize>(size));
        if (!out_.good()) {
            return 0u;
        }
        const std::streampos pos = out_.tellp();
        if (pos > 0) {
            size_ = std::max(size_, static_cast<size_t>(pos));
        }
        return size;
    }

    int Seek(int offset, Origin origin) override
    {
        if (!opened_) {
            return -1;
        }
        std::ios_base::seekdir dir = std::ios::beg;
        switch (origin) {
        case kCurrent: dir = std::ios::cur; break;
        case kEnd:     dir = std::ios::end; break;
        case kSet:     dir = std::ios::beg; break;
        default:       return -1;
        }
        if (writeMode_) {
            out_.clear();
            out_.seekp(offset, dir);
            return out_.good() ? 0 : -1;
        }
        in_.clear();
        in_.seekg(offset, dir);
        return in_.good() ? 0 : -1;
    }

    int Tell() const override
    {
        if (!opened_) {
            return -1;
        }
        if (writeMode_) {
            return static_cast<int>(out_.tellp());
        }
        return static_cast<int>(in_.tellg());
    }

    size_t Size() const override { return size_; }

private:
    bool writeMode_ = false;
    bool opened_ = false;
    size_t size_ = 0u;
    mutable std::ifstream in_;
    mutable std::ofstream out_;
};

inline float4x4 ozzMatToMetallic(const ozz::math::Float4x4& m)
{
    alignas(16) float c0[4], c1[4], c2[4], c3[4];
    ozz::math::StorePtr(m.cols[0], c0);
    ozz::math::StorePtr(m.cols[1], c1);
    ozz::math::StorePtr(m.cols[2], c2);
    ozz::math::StorePtr(m.cols[3], c3);
    return float4x4(
        c0[0], c1[0], c2[0], c3[0],
        c0[1], c1[1], c2[1], c3[1],
        c0[2], c1[2], c2[2], c3[2],
        c0[3], c1[3], c2[3], c3[3]);
}

inline ozz::math::SimdFloat4 setSimdLane(ozz::math::SimdFloat4 v, int lane, float value)
{
    alignas(16) float f[4];
    ozz::math::StorePtr(v, f);
    f[lane] = value;
    return ozz::math::simd_float4::LoadPtr(f);
}

inline float getSimdLane(ozz::math::SimdFloat4 v, int lane)
{
    alignas(16) float f[4];
    ozz::math::StorePtr(v, f);
    return f[lane];
}

inline void writeSoaJointTrs(
    ozz::math::SoaTransform& soa,
    int lane,
    const float3& pos,
    const AnimQuat& rot,
    const float3& scale)
{
    soa.translation.x = setSimdLane(soa.translation.x, lane, pos.x);
    soa.translation.y = setSimdLane(soa.translation.y, lane, pos.y);
    soa.translation.z = setSimdLane(soa.translation.z, lane, pos.z);

    soa.rotation.x = setSimdLane(soa.rotation.x, lane, rot.x);
    soa.rotation.y = setSimdLane(soa.rotation.y, lane, rot.y);
    soa.rotation.z = setSimdLane(soa.rotation.z, lane, rot.z);
    soa.rotation.w = setSimdLane(soa.rotation.w, lane, rot.w);

    soa.scale.x = setSimdLane(soa.scale.x, lane, scale.x);
    soa.scale.y = setSimdLane(soa.scale.y, lane, scale.y);
    soa.scale.z = setSimdLane(soa.scale.z, lane, scale.z);
}

inline AnimDecomposedTrs readSoaJointTrs(const ozz::math::SoaTransform& soa, int lane)
{
    AnimDecomposedTrs trs{};
    trs.pos = float3(
        getSimdLane(soa.translation.x, lane),
        getSimdLane(soa.translation.y, lane),
        getSimdLane(soa.translation.z, lane));
    trs.rot = AnimQuat{
        getSimdLane(soa.rotation.x, lane),
        getSimdLane(soa.rotation.y, lane),
        getSimdLane(soa.rotation.z, lane),
        getSimdLane(soa.rotation.w, lane)};
    trs.scale = float3(
        getSimdLane(soa.scale.x, lane),
        getSimdLane(soa.scale.y, lane),
        getSimdLane(soa.scale.z, lane));
    return trs;
}

inline float computeClipRatio(float timeSec, float duration, bool loop)
{
    if (!std::isfinite(timeSec) || duration <= 1e-5f) {
        return 0.0f;
    }
    if (loop) {
        float w = std::fmod(timeSec, duration);
        if (w < 0.0f) {
            w += duration;
        }
        return std::clamp(w / duration, 0.0f, 1.0f);
    }
    return std::clamp(timeSec / duration, 0.0f, 1.0f);
}

// Fast 4-wide SSE2 SoA quaternion right-multiplication: q_local = q_local * corr (matches ozz IK jobs)
inline void multiplySoaTransformQuaternion(
    int ozzIdx,
    const ozz::math::SimdQuaternion& corr,
    ozz::span<ozz::math::SoaTransform> transforms)
{
    ozz::math::SoaTransform& soa = transforms[static_cast<size_t>(ozzIdx / 4)];
    ozz::math::SimdQuaternion aos[4];
    ozz::math::Transpose4x4(&soa.rotation.x, &aos->xyzw);
    aos[ozzIdx & 3] = aos[ozzIdx & 3] * corr;
    ozz::math::Transpose4x4(&aos->xyzw, &soa.rotation.x);
}

inline void buildRawAnimationFromMcAnim(
    const CharacterAnimationClip& clip,
    const std::vector<CharacterOzzBoneDesc>& baseBones,
    const std::vector<int32_t>& ozzToRigJoint,
    ozz::animation::offline::RawAnimation& rawAnim)
{
    const int numJoints = static_cast<int>(ozzToRigJoint.size());
    const float expectedDuration = std::max(clip.durationSeconds, 1e-3f);

    std::unordered_map<std::string, uint32_t> trackLookup;
    trackLookup.reserve(clip.tracks.size());
    for (uint32_t ti = 0u; ti < clip.tracks.size(); ++ti) {
        trackLookup[toLowerAscii(clip.tracks[ti].boneName)] = ti;
    }

    rawAnim.name = clip.name.c_str();
    rawAnim.duration = expectedDuration;
    rawAnim.tracks.clear();
    rawAnim.tracks.resize(static_cast<size_t>(numJoints));

    const uint32_t frameCount = std::max(clip.frameCount, 1u);
    const float invMaxFrame = (frameCount > 1u) ? (1.0f / static_cast<float>(frameCount - 1u)) : 0.0f;

    auto frameTimeSec = [&](uint32_t f, float prevTime) -> float {
        float t = (frameCount > 1u)
            ? ((f + 1u == frameCount) ? expectedDuration : (expectedDuration * static_cast<float>(f) * invMaxFrame))
            : 0.0f;
        if (prevTime >= 0.0f && t <= prevTime) {
            t = std::min(expectedDuration, prevTime + 1e-6f);
        }
        return std::clamp(t, 0.0f, expectedDuration);
    };

    for (int oj = 0; oj < numJoints; ++oj) {
        const int32_t rigIdx = ozzToRigJoint[static_cast<size_t>(oj)];
        const AnimDecomposedTrs& rest = baseBones[static_cast<size_t>(rigIdx)].restTrs;
        const AnimQuat restRot = animQuatNormalize(rest.rot);

        auto& dst = rawAnim.tracks[static_cast<size_t>(oj)];
        const auto trIt = trackLookup.find(toLowerAscii(baseBones[static_cast<size_t>(rigIdx)].name));

        if (trIt == trackLookup.end()) {
            dst.translations.push_back({0.0f, ozz::math::Float3(rest.pos.x, rest.pos.y, rest.pos.z)});
            dst.rotations.push_back({0.0f, ozz::math::Quaternion(restRot.x, restRot.y, restRot.z, restRot.w)});
            dst.scales.push_back({0.0f, ozz::math::Float3(rest.scale.x, rest.scale.y, rest.scale.z)});
            continue;
        }

        const auto& tr = clip.tracks[trIt->second];
        const bool hasPos = (tr.flags & kCharacterAnimTrackHasPos) != 0u;
        const bool posDyn = (tr.flags & kCharacterAnimTrackPosDynamic) != 0u;
        const bool hasRot = (tr.flags & kCharacterAnimTrackHasRot) != 0u;
        const bool rotDyn = (tr.flags & kCharacterAnimTrackRotDynamic) != 0u;
        const bool rotRestRel = (tr.flags & kCharacterAnimTrackRotRestRelative) != 0u;
        const bool hasScale = (tr.flags & kCharacterAnimTrackHasScale) != 0u;
        const bool scaleDyn = (tr.flags & kCharacterAnimTrackScaleDynamic) != 0u;

        if (!hasPos) {
            dst.translations.push_back({0.0f, ozz::math::Float3(rest.pos.x, rest.pos.y, rest.pos.z)});
        } else if (!posDyn || frameCount <= 1u) {
            const float3 p = rest.pos + clip.posSamples[tr.posStartIndex];
            dst.translations.push_back({0.0f, ozz::math::Float3(p.x, p.y, p.z)});
        } else {
            dst.translations.reserve(frameCount);
            float prevT = -1.0f;
            for (uint32_t f = 0u; f < frameCount; ++f) {
                const float kt = frameTimeSec(f, prevT);
                const float3 p = rest.pos + clip.posSamples[tr.posStartIndex + f];
                dst.translations.push_back({kt, ozz::math::Float3(p.x, p.y, p.z)});
                prevT = kt;
            }
        }

        if (!hasRot) {
            dst.rotations.push_back({0.0f, ozz::math::Quaternion(restRot.x, restRot.y, restRot.z, restRot.w)});
        } else if (!rotDyn || frameCount <= 1u) {
            const AnimQuat qSample = clip.rotSamples[tr.rotStartIndex];
            const AnimQuat qAbs = rotRestRel ? animQuatNormalize(animQuatMul(restRot, qSample)) : animQuatNormalize(qSample);
            dst.rotations.push_back({0.0f, ozz::math::Quaternion(qAbs.x, qAbs.y, qAbs.z, qAbs.w)});
        } else {
            dst.rotations.reserve(frameCount);
            float prevT = -1.0f;
            AnimQuat prevQ{};
            for (uint32_t f = 0u; f < frameCount; ++f) {
                const float kt = frameTimeSec(f, prevT);
                const AnimQuat qSample = clip.rotSamples[tr.rotStartIndex + f];
                AnimQuat qAbs = rotRestRel ? animQuatNormalize(animQuatMul(restRot, qSample)) : animQuatNormalize(qSample);
                if (f > 0u) {
                    const float d = prevQ.x * qAbs.x + prevQ.y * qAbs.y + prevQ.z * qAbs.z + prevQ.w * qAbs.w;
                    if (d < 0.0f) {
                        qAbs.x = -qAbs.x;
                        qAbs.y = -qAbs.y;
                        qAbs.z = -qAbs.z;
                        qAbs.w = -qAbs.w;
                    }
                }
                dst.rotations.push_back({kt, ozz::math::Quaternion(qAbs.x, qAbs.y, qAbs.z, qAbs.w)});
                prevQ = qAbs;
                prevT = kt;
            }
        }

        if (!hasScale) {
            dst.scales.push_back({0.0f, ozz::math::Float3(rest.scale.x, rest.scale.y, rest.scale.z)});
        } else if (!scaleDyn || frameCount <= 1u) {
            const float3 m = clip.scaleSamples[tr.scaleStartIndex];
            dst.scales.push_back({0.0f, ozz::math::Float3(rest.scale.x * m.x, rest.scale.y * m.y, rest.scale.z * m.z)});
        } else {
            dst.scales.reserve(frameCount);
            float prevT = -1.0f;
            for (uint32_t f = 0u; f < frameCount; ++f) {
                const float kt = frameTimeSec(f, prevT);
                const float3 m = clip.scaleSamples[tr.scaleStartIndex + f];
                dst.scales.push_back({kt, ozz::math::Float3(rest.scale.x * m.x, rest.scale.y * m.y, rest.scale.z * m.z)});
                prevT = kt;
            }
        }
    }
}

#endif // METALLIC_HAS_OZZ_ANIMATION

} // namespace

struct CharacterOzzRuntime::Impl {
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    struct CachedClip {
        ozz::unique_ptr<ozz::animation::Animation> animation;
        CharacterOzzClipStats stats{};
    };

    ozz::unique_ptr<ozz::animation::Skeleton> skeleton;
    std::string skeletonCachePath;

    // Bidirectional mapping between ozz DFS joint index [0..numJoints-1] and Metallic rig bone index
    std::vector<int32_t> ozzToRigJoint;
    std::vector<int32_t> rigToOzzJoint;
    // Precomputed inclusive DFS subtree end index for each ozz joint (fast LocalToModelJob subtree scatter)
    std::vector<int32_t> ozzSubtreeEnd;

    // Pre-allocated zero-heap-alloc runtime buffers
    ozz::animation::SamplingJob::Context contextA;
    ozz::animation::SamplingJob::Context contextB;
    ozz::animation::SamplingJob::Context contextPartial;
    ozz::animation::SamplingJob::Context contextAdditive;
    ozz::vector<ozz::math::SoaTransform> sampleBufA;
    ozz::vector<ozz::math::SoaTransform> sampleBufB;
    ozz::vector<ozz::math::SoaTransform> sampleBufPartial;
    ozz::vector<ozz::math::SoaTransform> sampleBufAdditive;
    ozz::vector<ozz::math::SoaTransform> proceduralAdditiveBuf;
    ozz::vector<ozz::math::SoaTransform> workingLocal;
    ozz::vector<ozz::math::SoaTransform> prevWorkingLocal;
    ozz::vector<ozz::math::SoaTransform> snapshotLocal;
    ozz::vector<ozz::math::Float4x4> modelMats;
    // M5.2 Precomputed hierarchical SoA per-joint weight masks (BlendingJob::Layer::joint_weights)
    static constexpr size_t kMaskCount = static_cast<size_t>(CharacterOzzPartialMask::Count);
    std::array<ozz::vector<ozz::math::SimdFloat4>, kMaskCount> partialMasks;
    std::array<uint32_t, kMaskCount> partialMaskJointCounts{};
    ozz::vector<ozz::math::SimdFloat4> baseComplementMask;
    bool hasSnapshot = false;
    bool hasPrevWorking = false;

    // M6.1 Per-Joint Orangeduck Dead Blending buffers (zero-alloc after initRuntimeBuffers)
    std::vector<float3> trackedPos;
    std::vector<AnimQuat> trackedRot;
    std::vector<float3> trackedVelPos;
    std::vector<float3> trackedVelAng;
    bool hasTrackedPose = false;

    std::vector<float3> deadBlendPos;
    std::vector<AnimQuat> deadBlendRot;
    std::vector<float3> deadBlendVelPos;
    std::vector<float3> deadBlendVelAng;
    bool deadBlendActive = false;
    float deadBlendElapsedSec = 0.0f;
    float deadBlendDurationSec = 0.28f;
    float deadBlendHalflifeSec = 0.12f;
    float deadBlendMaxResidualDeg = 0.0f;
    uint32_t deadBlendCutCount = 0u;
    float deadBlendLastEvalUs = 0.0f;

    std::vector<CachedClip> clips;
    std::unordered_map<std::string, uint32_t> clipKeyToId;

    void initRuntimeBuffers()
    {
        if (!skeleton) {
            return;
        }
        const int numJoints = skeleton->num_joints();
        const int numSoa = skeleton->num_soa_joints();
        contextA.Resize(numJoints);
        contextB.Resize(numJoints);
        contextPartial.Resize(numJoints);
        contextAdditive.Resize(numJoints);
        sampleBufA.resize(static_cast<size_t>(numSoa));
        sampleBufB.resize(static_cast<size_t>(numSoa));
        sampleBufPartial.resize(static_cast<size_t>(numSoa));
        sampleBufAdditive.resize(static_cast<size_t>(numSoa));
        proceduralAdditiveBuf.assign(static_cast<size_t>(numSoa), ozz::math::SoaTransform::identity());
        workingLocal.resize(static_cast<size_t>(numSoa));
        prevWorkingLocal.resize(static_cast<size_t>(numSoa));
        snapshotLocal.resize(static_cast<size_t>(numSoa));
        modelMats.resize(static_cast<size_t>(numJoints), ozz::math::Float4x4::identity());
        baseComplementMask.assign(static_cast<size_t>(numSoa), ozz::math::simd_float4::one());
        for (size_t m = 0u; m < kMaskCount; ++m) {
            partialMasks[m].assign(static_cast<size_t>(numSoa), ozz::math::simd_float4::zero());
            partialMaskJointCounts[m] = 0u;
        }
        hasSnapshot = false;
        hasPrevWorking = false;

        trackedPos.assign(static_cast<size_t>(numJoints), float3(0.0f, 0.0f, 0.0f));
        trackedRot.assign(static_cast<size_t>(numJoints), animQuatIdentity());
        trackedVelPos.assign(static_cast<size_t>(numJoints), float3(0.0f, 0.0f, 0.0f));
        trackedVelAng.assign(static_cast<size_t>(numJoints), float3(0.0f, 0.0f, 0.0f));
        hasTrackedPose = false;
        deadBlendPos.assign(static_cast<size_t>(numJoints), float3(0.0f, 0.0f, 0.0f));
        deadBlendRot.assign(static_cast<size_t>(numJoints), animQuatIdentity());
        deadBlendVelPos.assign(static_cast<size_t>(numJoints), float3(0.0f, 0.0f, 0.0f));
        deadBlendVelAng.assign(static_cast<size_t>(numJoints), float3(0.0f, 0.0f, 0.0f));
        deadBlendActive = false;
        deadBlendElapsedSec = 0.0f;
        deadBlendDurationSec = 0.28f;
        deadBlendHalflifeSec = 0.12f;
        deadBlendMaxResidualDeg = 0.0f;
        deadBlendCutCount = 0u;
        deadBlendLastEvalUs = 0.0f;

        // Precompute DFS subtree end index for each joint
        ozzSubtreeEnd.resize(static_cast<size_t>(numJoints));
        const auto parents = skeleton->joint_parents();
        for (int i = 0; i < numJoints; ++i) {
            int endIdx = i;
            for (int j = i + 1; j < numJoints; ++j) {
                if (parents[j] < i) {
                    break;
                }
                endIdx = j;
            }
            ozzSubtreeEnd[static_cast<size_t>(i)] = endIdx;
        }

        // Seed workingLocal with rest pose
        const auto rest = skeleton->joint_rest_poses();
        for (int s = 0; s < numSoa; ++s) {
            workingLocal[static_cast<size_t>(s)] = rest[static_cast<size_t>(s)];
            prevWorkingLocal[static_cast<size_t>(s)] = rest[static_cast<size_t>(s)];
        }
    }

    bool bindSkeletonToRig(const std::vector<CharacterOzzBoneDesc>& baseBones)
    {
        if (!skeleton || baseBones.empty()) {
            return false;
        }
        const int numJoints = skeleton->num_joints();
        if (numJoints != static_cast<int>(baseBones.size())) {
            return false;
        }
        const auto jointNames = skeleton->joint_names();
        const auto jointParents = skeleton->joint_parents();

        // Map by exact name (and parent name disambiguation if duplicates ever appear)
        std::unordered_map<std::string, std::vector<uint32_t>> nameToRigIndices;
        nameToRigIndices.reserve(baseBones.size());
        for (uint32_t i = 0u; i < baseBones.size(); ++i) {
            nameToRigIndices[baseBones[i].name].push_back(i);
        }

        ozzToRigJoint.assign(static_cast<size_t>(numJoints), -1);
        rigToOzzJoint.assign(baseBones.size(), -1);
        std::vector<uint8_t> usedRig(baseBones.size(), 0u);

        for (int oj = 0; oj < numJoints; ++oj) {
            const std::string jName = jointNames[oj] ? std::string(jointNames[oj]) : std::string{};
            const auto it = nameToRigIndices.find(jName);
            if (it == nameToRigIndices.end()) {
                return false;
            }
            const int16_t ozzParent = jointParents[oj];
            const int32_t expectedRigParent =
                (ozzParent >= 0 && ozzParent < oj) ? ozzToRigJoint[static_cast<size_t>(ozzParent)] : -1;

            int32_t chosen = -1;
            for (uint32_t cand : it->second) {
                if (usedRig[cand] != 0u) {
                    continue;
                }
                const int32_t candParent = (baseBones[cand].parent >= 0 &&
                    static_cast<size_t>(baseBones[cand].parent) < baseBones.size())
                    ? baseBones[cand].parent
                    : -1;
                if (candParent == expectedRigParent) {
                    chosen = static_cast<int32_t>(cand);
                    break;
                }
            }
            if (chosen < 0) {
                return false;
            }
            usedRig[static_cast<size_t>(chosen)] = 1u;
            ozzToRigJoint[static_cast<size_t>(oj)] = chosen;
            rigToOzzJoint[static_cast<size_t>(chosen)] = oj;
        }

        // Sanity-check rest-pose translation agreement (< 1mm) so stale cached .skeleton.ozz files auto-rebuild
        const auto restSoa = skeleton->joint_rest_poses();
        for (int oj = 0; oj < numJoints; ++oj) {
            const int32_t rIdx = ozzToRigJoint[static_cast<size_t>(oj)];
            const AnimDecomposedTrs ozzRest = readSoaJointTrs(restSoa[static_cast<size_t>(oj / 4)], oj & 3);
            const AnimDecomposedTrs& rigRest = baseBones[static_cast<size_t>(rIdx)].restTrs;
            const float posErr = length(ozzRest.pos - rigRest.pos);
            if (posErr > 1e-3f) {
                return false;
            }
        }
        return true;
    }
#endif
};

CharacterOzzRuntime::CharacterOzzRuntime()
    : impl_(std::make_unique<Impl>())
{
}

CharacterOzzRuntime::~CharacterOzzRuntime() = default;
CharacterOzzRuntime::CharacterOzzRuntime(CharacterOzzRuntime&&) noexcept = default;
CharacterOzzRuntime& CharacterOzzRuntime::operator=(CharacterOzzRuntime&&) noexcept = default;

bool CharacterOzzRuntime::isCompiledIn()
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    return true;
#else
    return false;
#endif
}

void CharacterOzzRuntime::clear()
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    impl_->skeleton.reset();
    impl_->skeletonCachePath.clear();
    impl_->ozzToRigJoint.clear();
    impl_->rigToOzzJoint.clear();
    impl_->ozzSubtreeEnd.clear();
    impl_->sampleBufA.clear();
    impl_->sampleBufB.clear();
    impl_->sampleBufPartial.clear();
    impl_->sampleBufAdditive.clear();
    impl_->proceduralAdditiveBuf.clear();
    impl_->workingLocal.clear();
    impl_->prevWorkingLocal.clear();
    impl_->snapshotLocal.clear();
    impl_->modelMats.clear();
    impl_->baseComplementMask.clear();
    for (size_t m = 0u; m < Impl::kMaskCount; ++m) {
        impl_->partialMasks[m].clear();
        impl_->partialMaskJointCounts[m] = 0u;
    }
    impl_->hasSnapshot = false;
    impl_->hasPrevWorking = false;
    impl_->trackedPos.clear();
    impl_->trackedRot.clear();
    impl_->trackedVelPos.clear();
    impl_->trackedVelAng.clear();
    impl_->hasTrackedPose = false;
    impl_->deadBlendPos.clear();
    impl_->deadBlendRot.clear();
    impl_->deadBlendVelPos.clear();
    impl_->deadBlendVelAng.clear();
    impl_->deadBlendActive = false;
    impl_->deadBlendElapsedSec = 0.0f;
    impl_->deadBlendMaxResidualDeg = 0.0f;
    impl_->deadBlendCutCount = 0u;
    impl_->deadBlendLastEvalUs = 0.0f;
    impl_->clips.clear();
    impl_->clipKeyToId.clear();
#endif
}

bool CharacterOzzRuntime::isReady() const
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    return impl_ && impl_->skeleton != nullptr && !impl_->ozzToRigJoint.empty();
#else
    return false;
#endif
}

uint32_t CharacterOzzRuntime::jointCount() const
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    return (impl_ && impl_->skeleton) ? static_cast<uint32_t>(impl_->skeleton->num_joints()) : 0u;
#else
    return 0u;
#endif
}

uint32_t CharacterOzzRuntime::soaJointCount() const
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    return (impl_ && impl_->skeleton) ? static_cast<uint32_t>(impl_->skeleton->num_soa_joints()) : 0u;
#else
    return 0u;
#endif
}

CharacterOzzStatus CharacterOzzRuntime::status() const
{
    CharacterOzzStatus s{};
    s.compiledIn = isCompiledIn();
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (impl_ && impl_->skeleton) {
        s.skeletonReady = !impl_->ozzToRigJoint.empty();
        s.jointCount = static_cast<uint32_t>(impl_->skeleton->num_joints());
        s.soaJointCount = static_cast<uint32_t>(impl_->skeleton->num_soa_joints());
        s.skeletonCachePath = impl_->skeletonCachePath;
        s.cachedClipCount = static_cast<uint32_t>(impl_->clips.size());
        for (const auto& c : impl_->clips) {
            s.totalSourceBytes += c.stats.sourceBytes;
            s.totalOzzBytes += c.stats.ozzBytes;
            if (c.stats.isAdditive) {
                ++s.additiveClipCount;
            }
            if (c.stats.nativeOzzFile) {
                ++s.nativeOzzClipCount;
            } else if (c.stats.loadedFromDiskCache) {
                ++s.diskCacheHitCount;
            } else {
                ++s.bakedClipCount;
            }
        }
    }
#endif
    return s;
}

Result<void> CharacterOzzRuntime::buildSkeleton(
    const std::vector<CharacterOzzBoneDesc>& baseBones,
    const std::filesystem::path& cacheSkeletonOzzPath,
    std::string* outError)
{
    auto fail = [&](Error err, std::string msg) -> Result<void> {
        if (outError != nullptr) {
            *outError = std::move(msg);
        }
        return makeError(err);
    };

#if !defined(METALLIC_HAS_OZZ_ANIMATION) || !METALLIC_HAS_OZZ_ANIMATION
    (void)baseBones;
    (void)cacheSkeletonOzzPath;
    return fail(Error::Unsupported, "Metallic was built without ozz-animation support (METALLIC_ENABLE_OZZ_ANIMATION=OFF)");
#else
    clear();
    if (baseBones.empty()) {
        return fail(Error::InvalidArgument, "CharacterOzzRuntime: baseBones is empty");
    }
    if (baseBones.size() > static_cast<size_t>(ozz::animation::Skeleton::kMaxJoints)) {
        return fail(Error::InvalidArgument, "CharacterOzzRuntime: base skeleton exceeds ozz kMaxJoints (1024)");
    }

    // 1. Try loading validated sibling .skeleton.ozz archive if present
    std::error_code ec;
    if (!cacheSkeletonOzzPath.empty() && std::filesystem::is_regular_file(cacheSkeletonOzzPath, ec)) {
        OzzStdFileStream inStream(cacheSkeletonOzzPath, false);
        if (inStream.opened() && inStream.Size() > 16u) {
            ozz::io::IArchive archive(&inStream);
            if (archive.TestTag<ozz::animation::Skeleton>()) {
                auto loaded = ozz::make_unique<ozz::animation::Skeleton>();
                archive >> *loaded;
                if (loaded->num_joints() == static_cast<int>(baseBones.size())) {
                    impl_->skeleton = std::move(loaded);
                    if (impl_->bindSkeletonToRig(baseBones)) {
                        impl_->skeletonCachePath = cacheSkeletonOzzPath.string();
                        impl_->initRuntimeBuffers();
                        spdlog::info(
                            "[CharacterOzz] Loaded cached skeleton '{}' ({} joints, {} SoA lanes)",
                            cacheSkeletonOzzPath.filename().string(),
                            impl_->skeleton->num_joints(),
                            impl_->skeleton->num_soa_joints());
                        return {};
                    }
                    impl_->skeleton.reset();
                }
            }
        }
    }

    // 2. Build RawSkeleton hierarchy from baseBones (supports multi-root skeletons)
    const size_t n = baseBones.size();
    std::vector<std::vector<uint32_t>> children(n);
    std::vector<uint32_t> roots;
    for (uint32_t i = 0u; i < n; ++i) {
        const int32_t p = baseBones[i].parent;
        if (p >= 0 && static_cast<size_t>(p) < n && static_cast<uint32_t>(p) != i) {
            children[static_cast<size_t>(p)].push_back(i);
        } else {
            roots.push_back(i);
        }
    }

    std::vector<uint8_t> visited(n, 0u);
    auto populateJoint = [&](auto&& self, uint32_t rigIdx, ozz::animation::offline::RawSkeleton::Joint& dst) -> void {
        visited[rigIdx] = 1u;
        const auto& b = baseBones[rigIdx];
        dst.name = b.name.c_str();
        const AnimQuat q = animQuatNormalize(b.restTrs.rot);
        dst.transform.translation = ozz::math::Float3(b.restTrs.pos.x, b.restTrs.pos.y, b.restTrs.pos.z);
        dst.transform.rotation = ozz::math::Quaternion(q.x, q.y, q.z, q.w);
        dst.transform.scale = ozz::math::Float3(b.restTrs.scale.x, b.restTrs.scale.y, b.restTrs.scale.z);

        const auto& kids = children[rigIdx];
        dst.children.reserve(kids.size());
        for (uint32_t cIdx : kids) {
            if (visited[cIdx] != 0u) {
                continue;
            }
            dst.children.emplace_back();
            self(self, cIdx, dst.children.back());
        }
    };

    ozz::animation::offline::RawSkeleton rawSkel;
    rawSkel.roots.reserve(roots.size());
    for (uint32_t rIdx : roots) {
        if (visited[rIdx] != 0u) {
            continue;
        }
        rawSkel.roots.emplace_back();
        populateJoint(populateJoint, rIdx, rawSkel.roots.back());
    }
    // Defensive sweep for any cyclic/unreachable node
    for (uint32_t i = 0u; i < n; ++i) {
        if (visited[i] == 0u) {
            rawSkel.roots.emplace_back();
            populateJoint(populateJoint, i, rawSkel.roots.back());
        }
    }

    if (!rawSkel.Validate()) {
        return fail(Error::InvalidArgument, "CharacterOzzRuntime: RawSkeleton validation failed");
    }

    ozz::animation::offline::SkeletonBuilder builder;
    impl_->skeleton = builder(rawSkel);
    if (!impl_->skeleton) {
        return fail(Error::Failure, "CharacterOzzRuntime: SkeletonBuilder failed");
    }
    if (!impl_->bindSkeletonToRig(baseBones)) {
        impl_->skeleton.reset();
        return fail(Error::Failure, "CharacterOzzRuntime: Failed to map ozz DFS joints back to rig bones");
    }
    impl_->initRuntimeBuffers();

    // 3. Best-effort persist .skeleton.ozz cache beside rig asset
    if (!cacheSkeletonOzzPath.empty()) {
        std::filesystem::path tmpPath = cacheSkeletonOzzPath;
        tmpPath += ".tmp";
        {
            OzzStdFileStream outStream(tmpPath, true);
            if (outStream.opened()) {
                ozz::io::OArchive archive(&outStream);
                archive << *impl_->skeleton;
            }
        }
        std::filesystem::rename(tmpPath, cacheSkeletonOzzPath, ec);
        if (!ec) {
            impl_->skeletonCachePath = cacheSkeletonOzzPath.string();
        } else {
            std::filesystem::remove(tmpPath, ec);
        }
    }

    spdlog::info(
        "[CharacterOzz] Built runtime ozz::Skeleton ({} joints, {} SoA lanes) cache='{}'",
        impl_->skeleton->num_joints(),
        impl_->skeleton->num_soa_joints(),
        impl_->skeletonCachePath.empty() ? "memory-only" : cacheSkeletonOzzPath.filename().string());
    return {};
#endif
}

Result<uint32_t> CharacterOzzRuntime::loadNativeOzzClip(
    const std::filesystem::path& ozzPath,
    std::string* outError)
{
    auto fail = [&](Error err, std::string msg) -> Result<uint32_t> {
        if (outError != nullptr) {
            *outError = std::move(msg);
        }
        return makeError(err);
    };

#if !defined(METALLIC_HAS_OZZ_ANIMATION) || !METALLIC_HAS_OZZ_ANIMATION
    (void)ozzPath;
    return fail(Error::Unsupported, "ozz-animation not enabled");
#else
    if (!isReady()) {
        return fail(Error::InvalidArgument, "CharacterOzzRuntime: skeleton must be built before loading clips");
    }
    const std::string key = normalizePathKey(ozzPath);
    if (const auto it = impl_->clipKeyToId.find(key); it != impl_->clipKeyToId.end()) {
        return it->second;
    }

    std::error_code ec;
    if (!std::filesystem::is_regular_file(ozzPath, ec)) {
        return fail(Error::InvalidArgument, "CharacterOzzRuntime: .ozz file does not exist: " + ozzPath.string());
    }

    OzzStdFileStream inStream(ozzPath, false);
    if (!inStream.opened() || inStream.Size() < 16u) {
        return fail(Error::Failure, "CharacterOzzRuntime: failed to open .ozz animation: " + ozzPath.string());
    }
    ozz::io::IArchive archive(&inStream);
    if (!archive.TestTag<ozz::animation::Animation>()) {
        return fail(Error::InvalidArgument, "CharacterOzzRuntime: file is not an ozz::animation::Animation archive: " + ozzPath.string());
    }

    auto anim = ozz::make_unique<ozz::animation::Animation>();
    archive >> *anim;
    if (anim->num_tracks() <= 0) {
        return fail(Error::InvalidArgument, "CharacterOzzRuntime: loaded .ozz animation has zero tracks");
    }

    Impl::CachedClip entry{};
    entry.stats.name = (anim->name() && anim->name()[0] != '\0') ? std::string(anim->name()) : ozzPath.stem().string();
    entry.stats.sourcePath = ozzPath;
    entry.stats.ozzPath = ozzPath;
    entry.stats.sourceBytes = inStream.Size();
    entry.stats.ozzBytes = inStream.Size();
    entry.stats.trackCount = static_cast<uint32_t>(anim->num_tracks());
    entry.stats.durationSeconds = anim->duration();
    entry.stats.loadedFromDiskCache = true;
    entry.stats.nativeOzzFile = true;
    entry.animation = std::move(anim);

    const uint32_t clipId = static_cast<uint32_t>(impl_->clips.size());
    impl_->clips.push_back(std::move(entry));
    impl_->clipKeyToId[key] = clipId;

    spdlog::info(
        "[CharacterOzz] Loaded native .ozz clip '{}' ({} tracks, {:.2f}s, {:.1f} KiB)",
        impl_->clips[clipId].stats.name,
        impl_->clips[clipId].stats.trackCount,
        impl_->clips[clipId].stats.durationSeconds,
        static_cast<double>(impl_->clips[clipId].stats.ozzBytes) / 1024.0);
    return clipId;
#endif
}

Result<uint32_t> CharacterOzzRuntime::ensureClipFromMcAnim(
    const CharacterAnimationClip& clip,
    const std::vector<CharacterOzzBoneDesc>& baseBones,
    std::string* outError,
    bool forceRebuild)
{
    auto fail = [&](Error err, std::string msg) -> Result<uint32_t> {
        if (outError != nullptr) {
            *outError = std::move(msg);
        }
        return makeError(err);
    };

#if !defined(METALLIC_HAS_OZZ_ANIMATION) || !METALLIC_HAS_OZZ_ANIMATION
    (void)clip;
    (void)baseBones;
    (void)forceRebuild;
    return fail(Error::Unsupported, "ozz-animation not enabled");
#else
    if (!isReady()) {
        return fail(Error::InvalidArgument, "CharacterOzzRuntime: skeleton not initialized");
    }
    const std::string key = normalizePathKey(clip.filePath.empty() ? std::filesystem::path(clip.name) : clip.filePath);
    const auto existingIt = impl_->clipKeyToId.find(key);
    if (!forceRebuild && existingIt != impl_->clipKeyToId.end()) {
        return existingIt->second;
    }

    std::error_code ec;
    const uint64_t srcBytes = (!clip.filePath.empty() && std::filesystem::is_regular_file(clip.filePath, ec))
        ? std::filesystem::file_size(clip.filePath, ec)
        : 0u;
    const std::filesystem::path siblingOzz = !clip.filePath.empty()
        ? deriveSiblingOzzPath(clip.filePath)
        : std::filesystem::path{};

    const int numJoints = impl_->skeleton->num_joints();
    const float expectedDuration = std::max(clip.durationSeconds, 1e-3f);

    // 1. Check sibling .ozz cache freshness and structural match
    if (!forceRebuild && !siblingOzz.empty() && std::filesystem::is_regular_file(siblingOzz, ec)) {
        bool fresh = true;
        if (std::filesystem::is_regular_file(clip.filePath, ec)) {
            const auto srcTime = std::filesystem::last_write_time(clip.filePath, ec);
            const auto ozzTime = std::filesystem::last_write_time(siblingOzz, ec);
            if (!ec && ozzTime < srcTime) {
                fresh = false;
            }
        }
        if (fresh) {
            OzzStdFileStream inStream(siblingOzz, false);
            if (inStream.opened() && inStream.Size() >= 16u) {
                ozz::io::IArchive archive(&inStream);
                if (archive.TestTag<ozz::animation::Animation>()) {
                    auto anim = ozz::make_unique<ozz::animation::Animation>();
                    archive >> *anim;
                    if (anim->num_tracks() == numJoints &&
                        std::abs(anim->duration() - expectedDuration) < 0.05f) {
                        Impl::CachedClip entry{};
                        entry.stats.name = clip.name;
                        entry.stats.sourcePath = clip.filePath;
                        entry.stats.ozzPath = siblingOzz;
                        entry.stats.sourceBytes = srcBytes;
                        entry.stats.ozzBytes = inStream.Size();
                        entry.stats.trackCount = static_cast<uint32_t>(anim->num_tracks());
                        entry.stats.durationSeconds = anim->duration();
                        entry.stats.loadedFromDiskCache = true;
                        entry.stats.nativeOzzFile = false;
                        entry.animation = std::move(anim);

                        const uint32_t clipId = static_cast<uint32_t>(impl_->clips.size());
                        impl_->clips.push_back(std::move(entry));
                        impl_->clipKeyToId[key] = clipId;
                        return clipId;
                    }
                }
            }
        }
    }

    // 2. Offline bake Rest-Relative .mcanim.bin tracks -> absolute Local TRS RawAnimation -> AnimationOptimizer -> AnimationBuilder
    std::unordered_map<std::string, uint32_t> trackLookup;
    trackLookup.reserve(clip.tracks.size());
    for (uint32_t ti = 0u; ti < clip.tracks.size(); ++ti) {
        trackLookup[toLowerAscii(clip.tracks[ti].boneName)] = ti;
    }

    ozz::animation::offline::RawAnimation rawAnim;
    rawAnim.name = clip.name.c_str();
    rawAnim.duration = expectedDuration;
    rawAnim.tracks.resize(static_cast<size_t>(numJoints));

    const uint32_t frameCount = std::max(clip.frameCount, 1u);
    const float invMaxFrame = (frameCount > 1u) ? (1.0f / static_cast<float>(frameCount - 1u)) : 0.0f;

    auto frameTimeSec = [&](uint32_t f, float prevTime) -> float {
        float t = (frameCount > 1u)
            ? ((f + 1u == frameCount) ? expectedDuration : (expectedDuration * static_cast<float>(f) * invMaxFrame))
            : 0.0f;
        if (prevTime >= 0.0f && t <= prevTime) {
            t = std::min(expectedDuration, prevTime + 1e-6f);
        }
        return std::clamp(t, 0.0f, expectedDuration);
    };

    for (int oj = 0; oj < numJoints; ++oj) {
        const int32_t rigIdx = impl_->ozzToRigJoint[static_cast<size_t>(oj)];
        const AnimDecomposedTrs& rest = baseBones[static_cast<size_t>(rigIdx)].restTrs;
        const AnimQuat restRot = animQuatNormalize(rest.rot);

        auto& dst = rawAnim.tracks[static_cast<size_t>(oj)];
        const auto trIt = trackLookup.find(toLowerAscii(baseBones[static_cast<size_t>(rigIdx)].name));

        if (trIt == trackLookup.end()) {
            // Unanimated bone: constant rest TRS keyframe
            dst.translations.push_back({0.0f, ozz::math::Float3(rest.pos.x, rest.pos.y, rest.pos.z)});
            dst.rotations.push_back({0.0f, ozz::math::Quaternion(restRot.x, restRot.y, restRot.z, restRot.w)});
            dst.scales.push_back({0.0f, ozz::math::Float3(rest.scale.x, rest.scale.y, rest.scale.z)});
            continue;
        }

        const auto& tr = clip.tracks[trIt->second];
        const bool hasPos = (tr.flags & kCharacterAnimTrackHasPos) != 0u;
        const bool posDyn = (tr.flags & kCharacterAnimTrackPosDynamic) != 0u;
        const bool hasRot = (tr.flags & kCharacterAnimTrackHasRot) != 0u;
        const bool rotDyn = (tr.flags & kCharacterAnimTrackRotDynamic) != 0u;
        const bool rotRestRel = (tr.flags & kCharacterAnimTrackRotRestRelative) != 0u;
        const bool hasScale = (tr.flags & kCharacterAnimTrackHasScale) != 0u;
        const bool scaleDyn = (tr.flags & kCharacterAnimTrackScaleDynamic) != 0u;

        // Translations
        if (!hasPos) {
            dst.translations.push_back({0.0f, ozz::math::Float3(rest.pos.x, rest.pos.y, rest.pos.z)});
        } else if (!posDyn || frameCount <= 1u) {
            const float3 p = rest.pos + clip.posSamples[tr.posStartIndex];
            dst.translations.push_back({0.0f, ozz::math::Float3(p.x, p.y, p.z)});
        } else {
            dst.translations.reserve(frameCount);
            float prevT = -1.0f;
            for (uint32_t f = 0u; f < frameCount; ++f) {
                const float kt = frameTimeSec(f, prevT);
                const float3 p = rest.pos + clip.posSamples[tr.posStartIndex + f];
                dst.translations.push_back({kt, ozz::math::Float3(p.x, p.y, p.z)});
                prevT = kt;
            }
        }

        // Rotations (with hemisphere continuity so AnimationOptimizer & SamplingJob take shortest arc)
        if (!hasRot) {
            dst.rotations.push_back({0.0f, ozz::math::Quaternion(restRot.x, restRot.y, restRot.z, restRot.w)});
        } else if (!rotDyn || frameCount <= 1u) {
            const AnimQuat qSample = clip.rotSamples[tr.rotStartIndex];
            const AnimQuat qAbs = rotRestRel ? animQuatNormalize(animQuatMul(restRot, qSample)) : animQuatNormalize(qSample);
            dst.rotations.push_back({0.0f, ozz::math::Quaternion(qAbs.x, qAbs.y, qAbs.z, qAbs.w)});
        } else {
            dst.rotations.reserve(frameCount);
            float prevT = -1.0f;
            AnimQuat prevQ{};
            for (uint32_t f = 0u; f < frameCount; ++f) {
                const float kt = frameTimeSec(f, prevT);
                const AnimQuat qSample = clip.rotSamples[tr.rotStartIndex + f];
                AnimQuat qAbs = rotRestRel ? animQuatNormalize(animQuatMul(restRot, qSample)) : animQuatNormalize(qSample);
                if (f > 0u) {
                    const float d = prevQ.x * qAbs.x + prevQ.y * qAbs.y + prevQ.z * qAbs.z + prevQ.w * qAbs.w;
                    if (d < 0.0f) {
                        qAbs.x = -qAbs.x;
                        qAbs.y = -qAbs.y;
                        qAbs.z = -qAbs.z;
                        qAbs.w = -qAbs.w;
                    }
                }
                dst.rotations.push_back({kt, ozz::math::Quaternion(qAbs.x, qAbs.y, qAbs.z, qAbs.w)});
                prevQ = qAbs;
                prevT = kt;
            }
        }

        // Scales
        if (!hasScale) {
            dst.scales.push_back({0.0f, ozz::math::Float3(rest.scale.x, rest.scale.y, rest.scale.z)});
        } else if (!scaleDyn || frameCount <= 1u) {
            const float3 m = clip.scaleSamples[tr.scaleStartIndex];
            dst.scales.push_back({0.0f, ozz::math::Float3(rest.scale.x * m.x, rest.scale.y * m.y, rest.scale.z * m.z)});
        } else {
            dst.scales.reserve(frameCount);
            float prevT = -1.0f;
            for (uint32_t f = 0u; f < frameCount; ++f) {
                const float kt = frameTimeSec(f, prevT);
                const float3 m = clip.scaleSamples[tr.scaleStartIndex + f];
                dst.scales.push_back({kt, ozz::math::Float3(rest.scale.x * m.x, rest.scale.y * m.y, rest.scale.z * m.z)});
                prevT = kt;
            }
        }
    }

    if (!rawAnim.Validate()) {
        return fail(Error::InvalidArgument, "CharacterOzzRuntime: RawAnimation validation failed for " + clip.name);
    }

    // Cinema-grade hierarchical tolerance (0.2 mm max error across child chains over 15 cm skinning radius)
    ozz::animation::offline::AnimationOptimizer optimizer;
    optimizer.setting.tolerance = 2e-4f;
    optimizer.setting.distance = 0.15f;

    ozz::animation::offline::RawAnimation optimizedAnim;
    const ozz::animation::offline::RawAnimation* buildInput = &rawAnim;
    if (optimizer(rawAnim, *impl_->skeleton, &optimizedAnim)) {
        buildInput = &optimizedAnim;
    }

    ozz::animation::offline::AnimationBuilder builder;
    auto runtimeAnim = builder(*buildInput);
    if (!runtimeAnim) {
        return fail(Error::Failure, "CharacterOzzRuntime: AnimationBuilder failed for " + clip.name);
    }

    // Persist sibling .ozz archive (best-effort; also measures exact compressed archive size)
    uint64_t ozzArchiveBytes = static_cast<uint64_t>(runtimeAnim->size());
    if (!siblingOzz.empty()) {
        std::filesystem::path tmpPath = siblingOzz;
        tmpPath += ".tmp";
        {
            OzzStdFileStream outStream(tmpPath, true);
            if (outStream.opened()) {
                ozz::io::OArchive archive(&outStream);
                archive << *runtimeAnim;
                ozzArchiveBytes = outStream.Size();
            }
        }
        std::filesystem::rename(tmpPath, siblingOzz, ec);
        if (ec) {
            std::filesystem::remove(tmpPath, ec);
        }
    }

    Impl::CachedClip entry{};
    entry.stats.name = clip.name;
    entry.stats.sourcePath = clip.filePath;
    entry.stats.ozzPath = siblingOzz;
    entry.stats.sourceBytes = srcBytes;
    entry.stats.ozzBytes = ozzArchiveBytes;
    entry.stats.trackCount = static_cast<uint32_t>(runtimeAnim->num_tracks());
    entry.stats.durationSeconds = runtimeAnim->duration();
    entry.stats.loadedFromDiskCache = false;
    entry.stats.nativeOzzFile = false;
    entry.animation = std::move(runtimeAnim);

    uint32_t clipId = 0u;
    if (existingIt != impl_->clipKeyToId.end() && existingIt->second < impl_->clips.size()) {
        clipId = existingIt->second;
        impl_->clips[clipId] = std::move(entry);
    } else {
        clipId = static_cast<uint32_t>(impl_->clips.size());
        impl_->clips.push_back(std::move(entry));
        impl_->clipKeyToId[key] = clipId;
    }

    const double ratioPct = (srcBytes > 0u) ? (100.0 * static_cast<double>(ozzArchiveBytes) / static_cast<double>(srcBytes)) : 100.0;
    spdlog::info(
        "[CharacterOzz] Baked & cached '{}' -> '{}' ({:.1f} KiB -> {:.1f} KiB, {:.1f}% of raw, {:.2f}s)",
        clip.name,
        siblingOzz.filename().string(),
        static_cast<double>(srcBytes) / 1024.0,
        static_cast<double>(ozzArchiveBytes) / 1024.0,
        ratioPct,
        impl_->clips[clipId].stats.durationSeconds);
    return clipId;
#endif
}

Result<uint32_t> CharacterOzzRuntime::ensureAdditiveClipFromMcAnim(
    const CharacterAnimationClip& clip,
    const std::vector<CharacterOzzBoneDesc>& baseBones,
    std::string* outError,
    bool forceRebuild)
{
    auto fail = [&](Error err, std::string msg) -> Result<uint32_t> {
        if (outError != nullptr) {
            *outError = std::move(msg);
        }
        return makeError(err);
    };

#if !defined(METALLIC_HAS_OZZ_ANIMATION) || !METALLIC_HAS_OZZ_ANIMATION
    (void)clip;
    (void)baseBones;
    (void)forceRebuild;
    return fail(Error::Unsupported, "ozz-animation not enabled");
#else
    if (!isReady()) {
        return fail(Error::InvalidArgument, "CharacterOzzRuntime: skeleton not initialized");
    }
    const std::string key = std::string("add::") +
        normalizePathKey(clip.filePath.empty() ? std::filesystem::path(clip.name) : clip.filePath);
    const auto existingIt = impl_->clipKeyToId.find(key);
    if (!forceRebuild && existingIt != impl_->clipKeyToId.end()) {
        return existingIt->second;
    }

    std::error_code ec;
    const uint64_t srcBytes = (!clip.filePath.empty() && std::filesystem::is_regular_file(clip.filePath, ec))
        ? std::filesystem::file_size(clip.filePath, ec)
        : 0u;
    const std::filesystem::path siblingAddOzz = !clip.filePath.empty()
        ? deriveSiblingOzzPath(clip.filePath, ".additive.ozz")
        : std::filesystem::path{};

    const int numJoints = impl_->skeleton->num_joints();
    const float expectedDuration = std::max(clip.durationSeconds, 1e-3f);

    // 1. Check sibling .additive.ozz cache
    if (!forceRebuild && !siblingAddOzz.empty() && std::filesystem::is_regular_file(siblingAddOzz, ec)) {
        bool fresh = true;
        if (std::filesystem::is_regular_file(clip.filePath, ec)) {
            const auto srcTime = std::filesystem::last_write_time(clip.filePath, ec);
            const auto ozzTime = std::filesystem::last_write_time(siblingAddOzz, ec);
            if (!ec && ozzTime < srcTime) {
                fresh = false;
            }
        }
        if (fresh) {
            OzzStdFileStream inStream(siblingAddOzz, false);
            if (inStream.opened() && inStream.Size() >= 16u) {
                ozz::io::IArchive archive(&inStream);
                if (archive.TestTag<ozz::animation::Animation>()) {
                    auto anim = ozz::make_unique<ozz::animation::Animation>();
                    archive >> *anim;
                    if (anim->num_tracks() == numJoints &&
                        std::abs(anim->duration() - expectedDuration) < 0.05f) {
                        Impl::CachedClip entry{};
                        entry.stats.name = clip.name + " [add]";
                        entry.stats.sourcePath = clip.filePath;
                        entry.stats.ozzPath = siblingAddOzz;
                        entry.stats.sourceBytes = srcBytes;
                        entry.stats.ozzBytes = inStream.Size();
                        entry.stats.trackCount = static_cast<uint32_t>(anim->num_tracks());
                        entry.stats.durationSeconds = anim->duration();
                        entry.stats.loadedFromDiskCache = true;
                        entry.stats.nativeOzzFile = false;
                        entry.stats.isAdditive = true;
                        entry.animation = std::move(anim);

                        const uint32_t clipId = static_cast<uint32_t>(impl_->clips.size());
                        impl_->clips.push_back(std::move(entry));
                        impl_->clipKeyToId[key] = clipId;
                        return clipId;
                    }
                }
            }
        }
    }

    // 2. Build RawAnimation -> AdditiveAnimationBuilder (delta vs skeleton rest pose) -> AnimationOptimizer -> AnimationBuilder
    ozz::animation::offline::RawAnimation rawAnim;
    buildRawAnimationFromMcAnim(clip, baseBones, impl_->ozzToRigJoint, rawAnim);
    if (!rawAnim.Validate()) {
        return fail(Error::InvalidArgument, "CharacterOzzRuntime: RawAnimation invalid for additive bake: " + clip.name);
    }

    // Extract reference pose from frame 0 (default AdditiveAnimationBuilder behavior preserves smooth loop delta)
    ozz::animation::offline::AdditiveAnimationBuilder additiveBuilder;
    ozz::animation::offline::RawAnimation additiveRaw;
    if (!additiveBuilder(rawAnim, &additiveRaw)) {
        return fail(Error::Failure, "CharacterOzzRuntime: AdditiveAnimationBuilder failed for " + clip.name);
    }

    ozz::animation::offline::AnimationOptimizer optimizer;
    optimizer.setting.tolerance = 2e-4f;
    optimizer.setting.distance = 0.15f;
    ozz::animation::offline::RawAnimation optimizedAdd;
    const ozz::animation::offline::RawAnimation* buildInput = &additiveRaw;
    if (optimizer(additiveRaw, *impl_->skeleton, &optimizedAdd)) {
        buildInput = &optimizedAdd;
    }

    ozz::animation::offline::AnimationBuilder builder;
    auto runtimeAnim = builder(*buildInput);
    if (!runtimeAnim) {
        return fail(Error::Failure, "CharacterOzzRuntime: AnimationBuilder failed for additive clip " + clip.name);
    }

    uint64_t ozzArchiveBytes = static_cast<uint64_t>(runtimeAnim->size());
    if (!siblingAddOzz.empty()) {
        std::filesystem::path tmpPath = siblingAddOzz;
        tmpPath += ".tmp";
        {
            OzzStdFileStream outStream(tmpPath, true);
            if (outStream.opened()) {
                ozz::io::OArchive archive(&outStream);
                archive << *runtimeAnim;
                ozzArchiveBytes = outStream.Size();
            }
        }
        std::filesystem::rename(tmpPath, siblingAddOzz, ec);
        if (ec) {
            std::filesystem::remove(tmpPath, ec);
        }
    }

    Impl::CachedClip entry{};
    entry.stats.name = clip.name + " [add]";
    entry.stats.sourcePath = clip.filePath;
    entry.stats.ozzPath = siblingAddOzz;
    entry.stats.sourceBytes = srcBytes;
    entry.stats.ozzBytes = ozzArchiveBytes;
    entry.stats.trackCount = static_cast<uint32_t>(runtimeAnim->num_tracks());
    entry.stats.durationSeconds = runtimeAnim->duration();
    entry.stats.loadedFromDiskCache = false;
    entry.stats.nativeOzzFile = false;
    entry.stats.isAdditive = true;
    entry.animation = std::move(runtimeAnim);

    uint32_t clipId = 0u;
    if (existingIt != impl_->clipKeyToId.end() && existingIt->second < impl_->clips.size()) {
        clipId = existingIt->second;
        impl_->clips[clipId] = std::move(entry);
    } else {
        clipId = static_cast<uint32_t>(impl_->clips.size());
        impl_->clips.push_back(std::move(entry));
        impl_->clipKeyToId[key] = clipId;
    }

    spdlog::info(
        "[CharacterOzz] Baked additive delta '{}' -> '{}' ({:.1f} KiB, {:.2f}s)",
        clip.name,
        siblingAddOzz.filename().string(),
        static_cast<double>(ozzArchiveBytes) / 1024.0,
        impl_->clips[clipId].stats.durationSeconds);
    return clipId;
#endif
}

void CharacterOzzRuntime::configureStandardBodyMasks(
    int32_t bSpine1,
    int32_t bSpine2,
    int32_t bNeck,
    int32_t bHead,
    int32_t bLClav,
    int32_t bLUArm,
    int32_t bRClav,
    int32_t bRUArm)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady()) {
        return;
    }
    const int numJoints = impl_->skeleton->num_joints();
    const int numSoa = impl_->skeleton->num_soa_joints();

    auto toOzz = [&](int32_t rigIdx) -> int {
        if (rigIdx < 0 || static_cast<size_t>(rigIdx) >= impl_->rigToOzzJoint.size()) {
            return -1;
        }
        return impl_->rigToOzzJoint[static_cast<size_t>(rigIdx)];
    };

    auto setWeight = [&](ozz::vector<ozz::math::SimdFloat4>& mask, int ozzIdx, float w) {
        if (ozzIdx < 0 || ozzIdx >= numJoints) {
            return;
        }
        mask[static_cast<size_t>(ozzIdx / 4)] =
            setSimdLane(mask[static_cast<size_t>(ozzIdx / 4)], ozzIdx & 3, std::clamp(w, 0.0f, 1.0f));
    };

    auto paintSubtree = [&](ozz::vector<ozz::math::SimdFloat4>& mask, int ozzRoot, float w) {
        if (ozzRoot < 0 || ozzRoot >= numJoints) {
            return;
        }
        ozz::animation::IterateJointsDF(
            *impl_->skeleton,
            [&](int current, int) { setWeight(mask, current, w); },
            ozzRoot);
    };

    auto finalizeMaskCount = [&](CharacterOzzPartialMask m) {
        const size_t mi = static_cast<size_t>(m);
        uint32_t cnt = 0u;
        for (int oj = 0; oj < numJoints; ++oj) {
            if (getSimdLane(impl_->partialMasks[mi][static_cast<size_t>(oj / 4)], oj & 3) > 1e-4f) {
                ++cnt;
            }
        }
        impl_->partialMaskJointCounts[mi] = cnt;
    };

    for (size_t m = 0u; m < Impl::kMaskCount; ++m) {
        impl_->partialMasks[m].assign(static_cast<size_t>(numSoa), ozz::math::simd_float4::zero());
        impl_->partialMaskJointCounts[m] = 0u;
    }

    const int oSpine1 = toOzz(bSpine1);
    const int oSpine2 = toOzz(bSpine2);
    const int oNeck   = toOzz(bNeck);
    const int oHead   = toOzz(bHead);
    const int oLClav  = toOzz(bLClav);
    const int oLUArm  = toOzz(bLUArm);
    const int oRClav  = toOzz(bRClav);
    const int oRUArm  = toOzz(bRUArm);

    // 1. UpperBody: feathered waist transition (Spine1 0.45 -> Spine2 0.85 -> Neck/Head 0.90 -> Both Arms 1.0)
    {
        auto& mask = impl_->partialMasks[static_cast<size_t>(CharacterOzzPartialMask::UpperBody)];
        paintSubtree(mask, oSpine1 >= 0 ? oSpine1 : oSpine2, 0.88f);
        if (oSpine1 >= 0) { setWeight(mask, oSpine1, 0.45f); }
        if (oSpine2 >= 0) { setWeight(mask, oSpine2, 0.85f); }
        if (oNeck >= 0)   { paintSubtree(mask, oNeck, 0.90f); }
        if (oHead >= 0)   { paintSubtree(mask, oHead, 0.90f); }
        if (oLClav >= 0)  { paintSubtree(mask, oLClav, 1.0f); }
        if (oRClav >= 0)  { paintSubtree(mask, oRClav, 1.0f); }
        finalizeMaskCount(CharacterOzzPartialMask::UpperBody);
    }

    // 2. UpperBodyNoHead: feathered waist + both arms 1.0, Neck & Head kept at 0.0 (preserves base/RaceMenu gaze)
    {
        auto& mask = impl_->partialMasks[static_cast<size_t>(CharacterOzzPartialMask::UpperBodyNoHead)];
        mask = impl_->partialMasks[static_cast<size_t>(CharacterOzzPartialMask::UpperBody)];
        if (oNeck >= 0) { paintSubtree(mask, oNeck, 0.0f); }
        if (oHead >= 0) { paintSubtree(mask, oHead, 0.0f); }
        finalizeMaskCount(CharacterOzzPartialMask::UpperBodyNoHead);
    }

    // 3. RightArmWave: subtle upper-chest follow-through (0.28) + R Clavicle (0.82) + full R Arm/Hand/Fingers (1.0)
    {
        auto& mask = impl_->partialMasks[static_cast<size_t>(CharacterOzzPartialMask::RightArmWave)];
        if (oSpine2 >= 0) { setWeight(mask, oSpine2, 0.28f); }
        if (oRClav >= 0)  { paintSubtree(mask, oRClav, 0.82f); }
        if (oRUArm >= 0)  { paintSubtree(mask, oRUArm, 1.0f); }
        finalizeMaskCount(CharacterOzzPartialMask::RightArmWave);
    }

    // 4. LeftArmOnly: mirror of RightArmWave for left-hand gestures/props
    {
        auto& mask = impl_->partialMasks[static_cast<size_t>(CharacterOzzPartialMask::LeftArmOnly)];
        if (oSpine2 >= 0) { setWeight(mask, oSpine2, 0.28f); }
        if (oLClav >= 0)  { paintSubtree(mask, oLClav, 0.82f); }
        if (oLUArm >= 0)  { paintSubtree(mask, oLUArm, 1.0f); }
        finalizeMaskCount(CharacterOzzPartialMask::LeftArmOnly);
    }

    spdlog::info(
        "[CharacterOzz] Configured M5.2 partial masks (UpperBody={}, UpperNoHead={}, RightArm={}, LeftArm={} joints)",
        impl_->partialMaskJointCounts[static_cast<size_t>(CharacterOzzPartialMask::UpperBody)],
        impl_->partialMaskJointCounts[static_cast<size_t>(CharacterOzzPartialMask::UpperBodyNoHead)],
        impl_->partialMaskJointCounts[static_cast<size_t>(CharacterOzzPartialMask::RightArmWave)],
        impl_->partialMaskJointCounts[static_cast<size_t>(CharacterOzzPartialMask::LeftArmOnly)]);
#else
    (void)bSpine1; (void)bSpine2; (void)bNeck; (void)bHead;
    (void)bLClav; (void)bLUArm; (void)bRClav; (void)bRUArm;
#endif
}

uint32_t CharacterOzzRuntime::maskedJointCount(CharacterOzzPartialMask mask) const
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    const size_t mi = static_cast<size_t>(mask);
    if (!impl_ || mi >= Impl::kMaskCount) {
        return 0u;
    }
    return impl_->partialMaskJointCounts[mi];
#else
    (void)mask;
    return 0u;
#endif
}

void CharacterOzzRuntime::resetProceduralAdditive()
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady()) {
        return;
    }
    std::fill(impl_->proceduralAdditiveBuf.begin(), impl_->proceduralAdditiveBuf.end(), ozz::math::SoaTransform::identity());
#endif
}

void CharacterOzzRuntime::setProceduralAdditiveRotMat3(int32_t rigBoneIdx, const float4x4& deltaLocalMat)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady() || rigBoneIdx < 0 || static_cast<size_t>(rigBoneIdx) >= impl_->rigToOzzJoint.size()) {
        return;
    }
    const int32_t oj = impl_->rigToOzzJoint[static_cast<size_t>(rigBoneIdx)];
    if (oj < 0) {
        return;
    }
    const AnimQuat dq = animQuatNormalize(animQuatFromMat3(deltaLocalMat));
    auto& soa = impl_->proceduralAdditiveBuf[static_cast<size_t>(oj / 4)];
    const int lane = oj & 3;
    const AnimQuat cur{
        getSimdLane(soa.rotation.x, lane),
        getSimdLane(soa.rotation.y, lane),
        getSimdLane(soa.rotation.z, lane),
        getSimdLane(soa.rotation.w, lane)};
    const AnimQuat next = animQuatNormalize(animQuatMul(cur, dq));
    soa.rotation.x = setSimdLane(soa.rotation.x, lane, next.x);
    soa.rotation.y = setSimdLane(soa.rotation.y, lane, next.y);
    soa.rotation.z = setSimdLane(soa.rotation.z, lane, next.z);
    soa.rotation.w = setSimdLane(soa.rotation.w, lane, next.w);
#else
    (void)rigBoneIdx;
    (void)deltaLocalMat;
#endif
}

void CharacterOzzRuntime::setProceduralAdditiveTranslation(int32_t rigBoneIdx, const float3& deltaLocalPos)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady() || rigBoneIdx < 0 || static_cast<size_t>(rigBoneIdx) >= impl_->rigToOzzJoint.size()) {
        return;
    }
    const int32_t oj = impl_->rigToOzzJoint[static_cast<size_t>(rigBoneIdx)];
    if (oj < 0) {
        return;
    }
    auto& soa = impl_->proceduralAdditiveBuf[static_cast<size_t>(oj / 4)];
    const int lane = oj & 3;
    soa.translation.x = setSimdLane(soa.translation.x, lane, getSimdLane(soa.translation.x, lane) + deltaLocalPos.x);
    soa.translation.y = setSimdLane(soa.translation.y, lane, getSimdLane(soa.translation.y, lane) + deltaLocalPos.y);
    soa.translation.z = setSimdLane(soa.translation.z, lane, getSimdLane(soa.translation.z, lane) + deltaLocalPos.z);
#else
    (void)rigBoneIdx;
    (void)deltaLocalPos;
#endif
}

bool CharacterOzzRuntime::evaluateLayeredPose(const CharacterOzzLayeredEvalRequest& req)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady() || req.baseInClipId >= impl_->clips.size() || !impl_->clips[req.baseInClipId].animation) {
        return false;
    }

    const float baseAlpha = std::clamp(req.baseBlendAlpha, 0.0f, 1.0f);
    const bool hasDualBase = (req.baseOutClipId < impl_->clips.size() &&
        impl_->clips[req.baseOutClipId].animation != nullptr &&
        baseAlpha > 0.0001f && baseAlpha < 0.9999f);
    const bool useOutOnly = (req.baseOutClipId < impl_->clips.size() &&
        impl_->clips[req.baseOutClipId].animation != nullptr &&
        baseAlpha <= 0.0001f);

    const size_t pMaskIdx = static_cast<size_t>(req.partialMask);
    const float partialW = std::clamp(req.partialWeight, 0.0f, 1.0f);
    const bool hasPartial = (req.partialMask != CharacterOzzPartialMask::Off &&
        pMaskIdx < Impl::kMaskCount &&
        impl_->partialMaskJointCounts[pMaskIdx] > 0u &&
        partialW > 1e-4f &&
        req.partialClipId < impl_->clips.size() &&
        impl_->clips[req.partialClipId].animation != nullptr);

    const float addClipW = std::clamp(req.additiveWeight, 0.0f, 1.0f);
    const bool hasAdditiveClip = (addClipW > 1e-4f &&
        req.additiveClipId < impl_->clips.size() &&
        impl_->clips[req.additiveClipId].animation != nullptr);

    const float procAddW = std::clamp(req.proceduralAdditiveWeight, 0.0f, 1.0f);
    const bool hasProcAdditive = (req.includeProceduralAdditive && procAddW > 1e-4f);

    // Fast path: single base clip with no partial or additive layers
    if (!hasDualBase && !hasPartial && !hasAdditiveClip && !hasProcAdditive) {
        if (useOutOnly) {
            return sampleSingle(req.baseOutClipId, req.baseOutTimeSec, req.baseOutLoop);
        }
        return sampleSingle(req.baseInClipId, req.baseInTimeSec, req.baseInLoop);
    }

    // 1. Sample active base clip(s)
    const auto* animIn = impl_->clips[useOutOnly ? req.baseOutClipId : req.baseInClipId].animation.get();
    {
        ozz::animation::SamplingJob jobIn;
        jobIn.animation = animIn;
        jobIn.context = &impl_->contextA;
        jobIn.ratio = computeClipRatio(
            useOutOnly ? req.baseOutTimeSec : req.baseInTimeSec,
            animIn->duration(),
            useOutOnly ? req.baseOutLoop : req.baseInLoop);
        jobIn.output = ozz::make_span(impl_->sampleBufA);
        if (!jobIn.Run()) {
            return false;
        }
    }
    if (hasDualBase) {
        const auto* animOut = impl_->clips[req.baseOutClipId].animation.get();
        ozz::animation::SamplingJob jobOut;
        jobOut.animation = animOut;
        jobOut.context = &impl_->contextB;
        jobOut.ratio = computeClipRatio(req.baseOutTimeSec, animOut->duration(), req.baseOutLoop);
        jobOut.output = ozz::make_span(impl_->sampleBufB);
        if (!jobOut.Run()) {
            return false;
        }
    }

    // 2. Sample optional partial upper-body / right-arm overlay & build complementary base mask in SSE2
    ozz::span<const ozz::math::SimdFloat4> baseJointWeights;
    if (hasPartial) {
        const auto* animPartial = impl_->clips[req.partialClipId].animation.get();
        ozz::animation::SamplingJob jobP;
        jobP.animation = animPartial;
        jobP.context = &impl_->contextPartial;
        jobP.ratio = computeClipRatio(req.partialTimeSec, animPartial->duration(), req.partialLoop);
        jobP.output = ozz::make_span(impl_->sampleBufPartial);
        if (!jobP.Run()) {
            return false;
        }

        const auto& pMask = impl_->partialMasks[pMaskIdx];
        const ozz::math::SimdFloat4 one = ozz::math::simd_float4::one();
        const ozz::math::SimdFloat4 wVec = ozz::math::simd_float4::Load1(partialW);
        const size_t numSoa = impl_->baseComplementMask.size();
        for (size_t s = 0u; s < numSoa; ++s) {
            impl_->baseComplementMask[s] = ozz::math::Max0(one - wVec * pMask[s]);
        }
        baseJointWeights = ozz::make_span(impl_->baseComplementMask);
    }

    // 3. Assemble normal layers (Base 1 or 2 + Partial Overlay)
    ozz::animation::BlendingJob::Layer normalLayers[3];
    size_t normalCount = 0u;
    if (hasDualBase) {
        normalLayers[normalCount].transform = ozz::make_span(impl_->sampleBufB);
        normalLayers[normalCount].weight = 1.0f - baseAlpha;
        normalLayers[normalCount].joint_weights = baseJointWeights;
        ++normalCount;

        normalLayers[normalCount].transform = ozz::make_span(impl_->sampleBufA);
        normalLayers[normalCount].weight = baseAlpha;
        normalLayers[normalCount].joint_weights = baseJointWeights;
        ++normalCount;
    } else {
        normalLayers[normalCount].transform = ozz::make_span(impl_->sampleBufA);
        normalLayers[normalCount].weight = 1.0f;
        normalLayers[normalCount].joint_weights = baseJointWeights;
        ++normalCount;
    }
    if (hasPartial) {
        normalLayers[normalCount].transform = ozz::make_span(impl_->sampleBufPartial);
        normalLayers[normalCount].weight = partialW;
        normalLayers[normalCount].joint_weights = ozz::make_span(impl_->partialMasks[pMaskIdx]);
        ++normalCount;
    }

    // 4. Assemble additive layers (Clip Additive + Procedural Thoracic Breathing Additive)
    ozz::animation::BlendingJob::Layer addLayers[2];
    size_t addCount = 0u;
    if (hasAdditiveClip) {
        const auto* animAdd = impl_->clips[req.additiveClipId].animation.get();
        ozz::animation::SamplingJob jobAdd;
        jobAdd.animation = animAdd;
        jobAdd.context = &impl_->contextAdditive;
        jobAdd.ratio = computeClipRatio(req.additiveTimeSec, animAdd->duration(), req.additiveLoop);
        jobAdd.output = ozz::make_span(impl_->sampleBufAdditive);
        if (!jobAdd.Run()) {
            return false;
        }
        addLayers[addCount].transform = ozz::make_span(impl_->sampleBufAdditive);
        addLayers[addCount].weight = addClipW;
        const size_t aMaskIdx = static_cast<size_t>(req.additiveMask);
        if (req.additiveMask != CharacterOzzPartialMask::Off &&
            aMaskIdx < Impl::kMaskCount &&
            impl_->partialMaskJointCounts[aMaskIdx] > 0u) {
            addLayers[addCount].joint_weights = ozz::make_span(impl_->partialMasks[aMaskIdx]);
        }
        ++addCount;
    }
    if (hasProcAdditive) {
        addLayers[addCount].transform = ozz::make_span(impl_->proceduralAdditiveBuf);
        addLayers[addCount].weight = procAddW;
        ++addCount;
    }

    // 5. Execute single-pass 4-wide SIMD BlendingJob
    ozz::animation::BlendingJob blendJob;
    blendJob.threshold = 0.01f;
    blendJob.layers = ozz::span<const ozz::animation::BlendingJob::Layer>(normalLayers, normalCount);
    if (addCount > 0u) {
        blendJob.additive_layers = ozz::span<const ozz::animation::BlendingJob::Layer>(addLayers, addCount);
    }
    blendJob.rest_pose = impl_->skeleton->joint_rest_poses();
    blendJob.output = ozz::make_span(impl_->workingLocal);
    return blendJob.Run();
#else
    (void)req;
    return false;
#endif
}

const CharacterOzzClipStats* CharacterOzzRuntime::clipStats(uint32_t clipId) const
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!impl_ || clipId >= impl_->clips.size()) {
        return nullptr;
    }
    return &impl_->clips[clipId].stats;
#else
    (void)clipId;
    return nullptr;
#endif
}

float CharacterOzzRuntime::clipDuration(uint32_t clipId) const
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!impl_ || clipId >= impl_->clips.size() || !impl_->clips[clipId].animation) {
        return 0.0f;
    }
    return impl_->clips[clipId].animation->duration();
#else
    (void)clipId;
    return 0.0f;
#endif
}

void CharacterOzzRuntime::resetWorkingToRestPose()
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady()) {
        return;
    }
    const auto rest = impl_->skeleton->joint_rest_poses();
    std::copy(rest.begin(), rest.end(), impl_->workingLocal.begin());
#endif
}

void CharacterOzzRuntime::loadWorkingFromLocalMats(const std::vector<float4x4>& rigLocalMats)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady()) {
        return;
    }
    resetWorkingToRestPose();
    const int numJoints = impl_->skeleton->num_joints();
    for (int oj = 0; oj < numJoints; ++oj) {
        const int32_t rigIdx = impl_->ozzToRigJoint[static_cast<size_t>(oj)];
        if (rigIdx < 0 || static_cast<size_t>(rigIdx) >= rigLocalMats.size()) {
            continue;
        }
        const AnimDecomposedTrs trs = animDecomposeMat4(rigLocalMats[static_cast<size_t>(rigIdx)]);
        writeSoaJointTrs(impl_->workingLocal[static_cast<size_t>(oj / 4)], oj & 3, trs.pos, trs.rot, trs.scale);
    }
#else
    (void)rigLocalMats;
#endif
}

bool CharacterOzzRuntime::sampleSingle(uint32_t clipId, float timeSec, bool loop)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady() || clipId >= impl_->clips.size() || !impl_->clips[clipId].animation) {
        return false;
    }
    const auto* anim = impl_->clips[clipId].animation.get();
    ozz::animation::SamplingJob job;
    job.animation = anim;
    job.context = &impl_->contextA;
    job.ratio = computeClipRatio(timeSec, anim->duration(), loop);
    job.output = ozz::make_span(impl_->workingLocal);
    return job.Run();
#else
    (void)clipId;
    (void)timeSec;
    (void)loop;
    return false;
#endif
}

bool CharacterOzzRuntime::sampleAndBlendTwo(
    uint32_t outClipId,
    float outTimeSec,
    bool outLoop,
    uint32_t inClipId,
    float inTimeSec,
    bool inLoop,
    float alpha)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady() ||
        outClipId >= impl_->clips.size() || !impl_->clips[outClipId].animation ||
        inClipId >= impl_->clips.size() || !impl_->clips[inClipId].animation) {
        return false;
    }
    const float a = std::clamp(alpha, 0.0f, 1.0f);
    if (a >= 0.9999f) {
        return sampleSingle(inClipId, inTimeSec, inLoop);
    }
    if (a <= 0.0001f) {
        return sampleSingle(outClipId, outTimeSec, outLoop);
    }

    const auto* animOut = impl_->clips[outClipId].animation.get();
    const auto* animIn = impl_->clips[inClipId].animation.get();

    ozz::animation::SamplingJob jobOut;
    jobOut.animation = animOut;
    jobOut.context = &impl_->contextB;
    jobOut.ratio = computeClipRatio(outTimeSec, animOut->duration(), outLoop);
    jobOut.output = ozz::make_span(impl_->sampleBufB);
    if (!jobOut.Run()) {
        return false;
    }

    ozz::animation::SamplingJob jobIn;
    jobIn.animation = animIn;
    jobIn.context = &impl_->contextA;
    jobIn.ratio = computeClipRatio(inTimeSec, animIn->duration(), inLoop);
    jobIn.output = ozz::make_span(impl_->sampleBufA);
    if (!jobIn.Run()) {
        return false;
    }

    ozz::animation::BlendingJob::Layer layers[2];
    layers[0].transform = ozz::make_span(impl_->sampleBufB);
    layers[0].weight = 1.0f - a;
    layers[1].transform = ozz::make_span(impl_->sampleBufA);
    layers[1].weight = a;

    ozz::animation::BlendingJob blendJob;
    blendJob.threshold = 0.01f;
    blendJob.layers = layers;
    blendJob.rest_pose = impl_->skeleton->joint_rest_poses();
    blendJob.output = ozz::make_span(impl_->workingLocal);
    return blendJob.Run();
#else
    (void)outClipId;
    (void)outTimeSec;
    (void)outLoop;
    (void)inClipId;
    (void)inTimeSec;
    (void)inLoop;
    (void)alpha;
    return false;
#endif
}

void CharacterOzzRuntime::captureSnapshotFromWorking()
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady()) {
        return;
    }
    impl_->snapshotLocal = impl_->workingLocal;
    impl_->hasSnapshot = true;
#endif
}

void CharacterOzzRuntime::captureSnapshotFromLocalMats(const std::vector<float4x4>& rigLocalMats)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady()) {
        return;
    }
    const auto rest = impl_->skeleton->joint_rest_poses();
    std::copy(rest.begin(), rest.end(), impl_->snapshotLocal.begin());
    const int numJoints = impl_->skeleton->num_joints();
    for (int oj = 0; oj < numJoints; ++oj) {
        const int32_t rigIdx = impl_->ozzToRigJoint[static_cast<size_t>(oj)];
        if (rigIdx < 0 || static_cast<size_t>(rigIdx) >= rigLocalMats.size()) {
            continue;
        }
        const AnimDecomposedTrs trs = animDecomposeMat4(rigLocalMats[static_cast<size_t>(rigIdx)]);
        writeSoaJointTrs(impl_->snapshotLocal[static_cast<size_t>(oj / 4)], oj & 3, trs.pos, trs.rot, trs.scale);
    }
    impl_->hasSnapshot = true;
#else
    (void)rigLocalMats;
#endif
}

bool CharacterOzzRuntime::hasSnapshot() const
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    return impl_ && impl_->hasSnapshot;
#else
    return false;
#endif
}

void CharacterOzzRuntime::clearSnapshot()
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (impl_) {
        impl_->hasSnapshot = false;
    }
#endif
}

bool CharacterOzzRuntime::blendFromSnapshotToWorking(float alpha)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady() || !impl_->hasSnapshot) {
        return false;
    }
    const float a = std::clamp(alpha, 0.0f, 1.0f);
    if (a >= 0.9999f) {
        return true;
    }
    // Copy current workingLocal into sampleBufA so BlendingJob does not alias input & output
    std::copy(impl_->workingLocal.begin(), impl_->workingLocal.end(), impl_->sampleBufA.begin());

    ozz::animation::BlendingJob::Layer layers[2];
    layers[0].transform = ozz::make_span(impl_->snapshotLocal);
    layers[0].weight = 1.0f - a;
    layers[1].transform = ozz::make_span(impl_->sampleBufA);
    layers[1].weight = a;

    ozz::animation::BlendingJob blendJob;
    blendJob.threshold = 0.01f;
    blendJob.layers = layers;
    blendJob.rest_pose = impl_->skeleton->joint_rest_poses();
    blendJob.output = ozz::make_span(impl_->workingLocal);
    return blendJob.Run();
#else
    (void)alpha;
    return false;
#endif
}

void CharacterOzzRuntime::postMultiplyLocalRotQuat(int32_t rigBoneIdx, const AnimQuat& deltaLocalQuat)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady() || rigBoneIdx < 0 || static_cast<size_t>(rigBoneIdx) >= impl_->rigToOzzJoint.size()) {
        return;
    }
    const int32_t oj = impl_->rigToOzzJoint[static_cast<size_t>(rigBoneIdx)];
    if (oj < 0) {
        return;
    }
    auto& soa = impl_->workingLocal[static_cast<size_t>(oj / 4)];
    const int lane = oj & 3;
    const AnimQuat cur{
        getSimdLane(soa.rotation.x, lane),
        getSimdLane(soa.rotation.y, lane),
        getSimdLane(soa.rotation.z, lane),
        getSimdLane(soa.rotation.w, lane)};
    const AnimQuat next = animQuatNormalize(animQuatMul(cur, deltaLocalQuat));
    soa.rotation.x = setSimdLane(soa.rotation.x, lane, next.x);
    soa.rotation.y = setSimdLane(soa.rotation.y, lane, next.y);
    soa.rotation.z = setSimdLane(soa.rotation.z, lane, next.z);
    soa.rotation.w = setSimdLane(soa.rotation.w, lane, next.w);
#else
    (void)rigBoneIdx;
    (void)deltaLocalQuat;
#endif
}

void CharacterOzzRuntime::postMultiplyLocalRotMat3(int32_t rigBoneIdx, const float4x4& deltaLocalMat)
{
    postMultiplyLocalRotQuat(rigBoneIdx, animQuatFromMat3(deltaLocalMat));
}

void CharacterOzzRuntime::addLocalTranslation(int32_t rigBoneIdx, const float3& deltaLocalPos)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady() || rigBoneIdx < 0 || static_cast<size_t>(rigBoneIdx) >= impl_->rigToOzzJoint.size()) {
        return;
    }
    const int32_t oj = impl_->rigToOzzJoint[static_cast<size_t>(rigBoneIdx)];
    if (oj < 0) {
        return;
    }
    auto& soa = impl_->workingLocal[static_cast<size_t>(oj / 4)];
    const int lane = oj & 3;
    soa.translation.x = setSimdLane(soa.translation.x, lane, getSimdLane(soa.translation.x, lane) + deltaLocalPos.x);
    soa.translation.y = setSimdLane(soa.translation.y, lane, getSimdLane(soa.translation.y, lane) + deltaLocalPos.y);
    soa.translation.z = setSimdLane(soa.translation.z, lane, getSimdLane(soa.translation.z, lane) + deltaLocalPos.z);
#else
    (void)rigBoneIdx;
    (void)deltaLocalPos;
#endif
}

float CharacterOzzRuntime::computeMaxBoneStepDegAndUpdatePrev(bool validPrev)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady()) {
        return 0.0f;
    }
    float maxStepDeg = 0.0f;
    constexpr float kRadToDeg = 57.29577951308232f;
    if (validPrev && impl_->hasPrevWorking && impl_->prevWorkingLocal.size() == impl_->workingLocal.size()) {
        const int numJoints = impl_->skeleton->num_joints();
        const int numSoa = impl_->skeleton->num_soa_joints();
        for (int s = 0; s < numSoa; ++s) {
            const auto& qa = impl_->prevWorkingLocal[static_cast<size_t>(s)].rotation;
            const auto& qb = impl_->workingLocal[static_cast<size_t>(s)].rotation;
            const ozz::math::SimdFloat4 dot4 =
                qa.x * qb.x + qa.y * qb.y + qa.z * qb.z + qa.w * qb.w;
            alignas(16) float d[4];
            ozz::math::StorePtr(dot4, d);
            const int validLanes = std::min(4, numJoints - s * 4);
            for (int lane = 0; lane < validLanes; ++lane) {
                const float clamped = std::min(1.0f, std::abs(d[lane]));
                const float angDeg = 2.0f * std::acos(clamped) * kRadToDeg;
                if (angDeg > maxStepDeg) {
                    maxStepDeg = angDeg;
                }
            }
        }
    }
    std::copy(impl_->workingLocal.begin(), impl_->workingLocal.end(), impl_->prevWorkingLocal.begin());
    impl_->hasPrevWorking = true;
    return maxStepDeg;
#else
    (void)validPrev;
    return 0.0f;
#endif
}

bool CharacterOzzRuntime::runLocalToModel(std::vector<float4x4>& outWorldMats)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady()) {
        return false;
    }
    ozz::animation::LocalToModelJob ltmJob;
    ltmJob.skeleton = impl_->skeleton.get();
    ltmJob.input = ozz::make_span(impl_->workingLocal);
    ltmJob.output = ozz::make_span(impl_->modelMats);
    if (!ltmJob.Run()) {
        return false;
    }

    const int numJoints = impl_->skeleton->num_joints();
    for (int oj = 0; oj < numJoints; ++oj) {
        const int32_t rigIdx = impl_->ozzToRigJoint[static_cast<size_t>(oj)];
        if (rigIdx >= 0 && static_cast<size_t>(rigIdx) < outWorldMats.size()) {
            outWorldMats[static_cast<size_t>(rigIdx)] = ozzMatToMetallic(impl_->modelMats[static_cast<size_t>(oj)]);
        }
    }
    return true;
#else
    (void)outWorldMats;
    return false;
#endif
}

bool CharacterOzzRuntime::runLocalToModelSubtree(int32_t rootRigBoneIdx, std::vector<float4x4>& inOutWorldMats)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady() || rootRigBoneIdx < 0 || static_cast<size_t>(rootRigBoneIdx) >= impl_->rigToOzzJoint.size()) {
        return false;
    }
    const int32_t ozzFrom = impl_->rigToOzzJoint[static_cast<size_t>(rootRigBoneIdx)];
    if (ozzFrom < 0) {
        return false;
    }
    const int32_t ozzTo = impl_->ozzSubtreeEnd[static_cast<size_t>(ozzFrom)];

    ozz::animation::LocalToModelJob ltmJob;
    ltmJob.skeleton = impl_->skeleton.get();
    ltmJob.from = ozzFrom;
    ltmJob.to = ozzTo;
    ltmJob.from_excluded = false;
    ltmJob.input = ozz::make_span(impl_->workingLocal);
    ltmJob.output = ozz::make_span(impl_->modelMats);
    if (!ltmJob.Run()) {
        return false;
    }

    for (int oj = ozzFrom; oj <= ozzTo; ++oj) {
        const int32_t rigIdx = impl_->ozzToRigJoint[static_cast<size_t>(oj)];
        if (rigIdx >= 0 && static_cast<size_t>(rigIdx) < inOutWorldMats.size()) {
            inOutWorldMats[static_cast<size_t>(rigIdx)] = ozzMatToMetallic(impl_->modelMats[static_cast<size_t>(oj)]);
        }
    }
    return true;
#else
    (void)rootRigBoneIdx;
    (void)inOutWorldMats;
    return false;
#endif
}

bool CharacterOzzRuntime::solveTwoBoneIk(
    int32_t startRigBoneIdx,
    int32_t midRigBoneIdx,
    int32_t endRigBoneIdx,
    const float3& targetModelPos,
    const float3& midAxisLocal,
    const float3& poleVectorModel,
    float soften,
    float weight,
    float twistAngleRad,
    std::vector<float4x4>& inOutWorldMats,
    bool* outReached)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady()) {
        return false;
    }
    auto toOzz = [&](int32_t rigIdx) -> int32_t {
        if (rigIdx < 0 || static_cast<size_t>(rigIdx) >= impl_->rigToOzzJoint.size()) {
            return -1;
        }
        return impl_->rigToOzzJoint[static_cast<size_t>(rigIdx)];
    };
    const int32_t oStart = toOzz(startRigBoneIdx);
    const int32_t oMid = toOzz(midRigBoneIdx);
    const int32_t oEnd = toOzz(endRigBoneIdx);
    if (oStart < 0 || oMid < 0 || oEnd < 0) {
        return false;
    }

    const float axisLen = length(midAxisLocal);
    if (axisLen < 1e-5f) {
        return false;
    }
    const float3 midAxisN = midAxisLocal * (1.0f / axisLen);

    const float poleLen = length(poleVectorModel);
    const float3 poleN = (poleLen > 1e-5f) ? (poleVectorModel * (1.0f / poleLen)) : float3(0.0f, 0.0f, 1.0f);

    ozz::animation::IKTwoBoneJob ikJob;
    ikJob.target = ozz::math::simd_float4::Load(targetModelPos.x, targetModelPos.y, targetModelPos.z, 0.0f);
    ikJob.mid_axis = ozz::math::simd_float4::Load(midAxisN.x, midAxisN.y, midAxisN.z, 0.0f);
    ikJob.pole_vector = ozz::math::simd_float4::Load(poleN.x, poleN.y, poleN.z, 0.0f);
    ikJob.twist_angle = twistAngleRad;
    ikJob.soften = std::clamp(soften, 0.50f, 1.0f);
    ikJob.weight = std::clamp(weight, 0.0f, 1.0f);
    ikJob.start_joint = &impl_->modelMats[static_cast<size_t>(oStart)];
    ikJob.mid_joint = &impl_->modelMats[static_cast<size_t>(oMid)];
    ikJob.end_joint = &impl_->modelMats[static_cast<size_t>(oEnd)];

    ozz::math::SimdQuaternion startCorr;
    ozz::math::SimdQuaternion midCorr;
    bool reached = false;
    ikJob.start_joint_correction = &startCorr;
    ikJob.mid_joint_correction = &midCorr;
    ikJob.reached = &reached;

    if (!ikJob.Run()) {
        return false;
    }
    if (outReached != nullptr) {
        *outReached = reached;
    }

    auto workingSpan = ozz::make_span(impl_->workingLocal);
    multiplySoaTransformQuaternion(oStart, startCorr, workingSpan);
    multiplySoaTransformQuaternion(oMid, midCorr, workingSpan);
    return runLocalToModelSubtree(startRigBoneIdx, inOutWorldMats);
#else
    (void)startRigBoneIdx; (void)midRigBoneIdx; (void)endRigBoneIdx;
    (void)targetModelPos; (void)midAxisLocal; (void)poleVectorModel;
    (void)soften; (void)weight; (void)twistAngleRad;
    (void)inOutWorldMats; (void)outReached;
    return false;
#endif
}

bool CharacterOzzRuntime::solveAimIkChain(
    std::span<const CharacterOzzAimJointSpec> childToParentChain,
    const float3& headForwardLocal,
    const float3& headEyeOffsetLocal,
    const float3& targetModelPos,
    std::vector<float4x4>& inOutWorldMats,
    bool* outReached)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady() || childToParentChain.empty()) {
        return false;
    }
    const float fwdLen = length(headForwardLocal);
    if (fwdLen < 1e-5f) {
        return false;
    }
    const float3 fwdN = headForwardLocal * (1.0f / fwdLen);

    ozz::animation::IKAimJob ikJob;
    ikJob.target = ozz::math::simd_float4::Load(targetModelPos.x, targetModelPos.y, targetModelPos.z, 0.0f);

    ozz::math::SimdQuaternion correction = ozz::math::SimdQuaternion::identity();
    ikJob.joint_correction = &correction;
    bool allReached = true;

    int32_t prevOzzJoint = -1;
    int32_t rootMostRigBone = -1;
    int32_t rootMostOzzJoint = std::numeric_limits<int32_t>::max();
    auto workingSpan = ozz::make_span(impl_->workingLocal);

    for (size_t i = 0u; i < childToParentChain.size(); ++i) {
        const auto& spec = childToParentChain[i];
        if (spec.rigBoneIdx < 0 || static_cast<size_t>(spec.rigBoneIdx) >= impl_->rigToOzzJoint.size()) {
            continue;
        }
        const int32_t ozzJ = impl_->rigToOzzJoint[static_cast<size_t>(spec.rigBoneIdx)];
        if (ozzJ < 0) {
            continue;
        }
        const float w = std::clamp(spec.weight, 0.0f, 1.0f);
        if (w <= 1e-5f) {
            continue;
        }

        const float upLen = length(spec.localUp);
        const float3 upN = (upLen > 1e-5f) ? (spec.localUp * (1.0f / upLen)) : float3(0.0f, 1.0f, 0.0f);
        const float poleLen = length(spec.poleVectorModel);
        const float3 poleN = (poleLen > 1e-5f) ? (spec.poleVectorModel * (1.0f / poleLen)) : float3(0.0f, 1.0f, 0.0f);
        ikJob.joint = &impl_->modelMats[static_cast<size_t>(ozzJ)];
        ikJob.up = ozz::math::simd_float4::Load(upN.x, upN.y, upN.z, 0.0f);
        ikJob.pole_vector = ozz::math::simd_float4::Load(poleN.x, poleN.y, poleN.z, 0.0f);
        ikJob.twist_angle = spec.twistAngleRad;
        ikJob.weight = w;

        if (prevOzzJoint < 0) {
            ikJob.forward = ozz::math::simd_float4::Load(fwdN.x, fwdN.y, fwdN.z, 0.0f);
            ikJob.offset = ozz::math::simd_float4::Load(headEyeOffsetLocal.x, headEyeOffsetLocal.y, headEyeOffsetLocal.z, 0.0f);
        } else {
            // Back-project child's already-corrected aim ray & eye offset into parent joint's local space
            const ozz::math::SimdFloat4 corrFwdMs = ozz::math::TransformVector(
                impl_->modelMats[static_cast<size_t>(prevOzzJoint)],
                ozz::math::TransformVector(correction, ikJob.forward));
            const ozz::math::SimdFloat4 corrOffMs = ozz::math::TransformPoint(
                impl_->modelMats[static_cast<size_t>(prevOzzJoint)],
                ozz::math::TransformVector(correction, ikJob.offset));

            const ozz::math::Float4x4 invJoint = ozz::math::Invert(impl_->modelMats[static_cast<size_t>(ozzJ)]);
            ikJob.forward = ozz::math::NormalizeSafe3(ozz::math::TransformVector(invJoint, corrFwdMs), ikJob.forward);
            ikJob.offset = ozz::math::TransformPoint(invJoint, corrOffMs);
        }

        bool stepReached = false;
        ikJob.reached = &stepReached;
        if (!ikJob.Run()) {
            return false;
        }
        allReached &= stepReached;
        multiplySoaTransformQuaternion(ozzJ, correction, workingSpan);
        prevOzzJoint = ozzJ;
        if (ozzJ < rootMostOzzJoint) {
            rootMostOzzJoint = ozzJ;
            rootMostRigBone = spec.rigBoneIdx;
        }
    }

    if (outReached != nullptr) {
        *outReached = allReached;
    }
    if (rootMostRigBone >= 0) {
        return runLocalToModelSubtree(rootMostRigBone, inOutWorldMats);
    }
    return false;
#else
    (void)childToParentChain; (void)headForwardLocal; (void)headEyeOffsetLocal;
    (void)targetModelPos; (void)inOutWorldMats; (void)outReached;
    return false;
#endif
}

void CharacterOzzRuntime::exportWorkingToLocalMats(std::vector<float4x4>& outRigLocalMats) const
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady()) {
        return;
    }
    const int numJoints = impl_->skeleton->num_joints();
    for (int oj = 0; oj < numJoints; ++oj) {
        const int32_t rigIdx = impl_->ozzToRigJoint[static_cast<size_t>(oj)];
        if (rigIdx < 0 || static_cast<size_t>(rigIdx) >= outRigLocalMats.size()) {
            continue;
        }
        const AnimDecomposedTrs trs = readSoaJointTrs(impl_->workingLocal[static_cast<size_t>(oj / 4)], oj & 3);
        outRigLocalMats[static_cast<size_t>(rigIdx)] = animMat4FromTrs(trs.pos, trs.rot, trs.scale);
    }
#else
    (void)outRigLocalMats;
#endif
}

void CharacterOzzRuntime::resetDeadBlend()
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!impl_) {
        return;
    }
    impl_->hasTrackedPose = false;
    impl_->deadBlendActive = false;
    impl_->deadBlendElapsedSec = 0.0f;
    impl_->deadBlendMaxResidualDeg = 0.0f;
    impl_->deadBlendCutCount = 0u;
    impl_->deadBlendLastEvalUs = 0.0f;
    std::fill(impl_->trackedVelPos.begin(), impl_->trackedVelPos.end(), float3(0.0f, 0.0f, 0.0f));
    std::fill(impl_->trackedVelAng.begin(), impl_->trackedVelAng.end(), float3(0.0f, 0.0f, 0.0f));
    std::fill(impl_->deadBlendVelPos.begin(), impl_->deadBlendVelPos.end(), float3(0.0f, 0.0f, 0.0f));
    std::fill(impl_->deadBlendVelAng.begin(), impl_->deadBlendVelAng.end(), float3(0.0f, 0.0f, 0.0f));
#endif
}

void CharacterOzzRuntime::triggerDeadBlend(float halflifeSec, float durationSec)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady() || !impl_->hasTrackedPose) {
        return;
    }
    impl_->deadBlendPos = impl_->trackedPos;
    impl_->deadBlendRot = impl_->trackedRot;
    // Gently damp captured extrapolation velocity (0.72x) to prevent inertial overshoot/limb whip on rapid cuts
    impl_->deadBlendVelPos.resize(impl_->trackedVelPos.size());
    impl_->deadBlendVelAng.resize(impl_->trackedVelAng.size());
    for (size_t i = 0u; i < impl_->trackedVelPos.size(); ++i) {
        impl_->deadBlendVelPos[i] = impl_->trackedVelPos[i] * 0.72f;
        impl_->deadBlendVelAng[i] = impl_->trackedVelAng[i] * 0.72f;
    }
    impl_->deadBlendHalflifeSec = std::clamp(halflifeSec, 0.03f, 0.35f);
    impl_->deadBlendDurationSec = std::clamp(durationSec, 0.08f, 0.65f);
    impl_->deadBlendElapsedSec = 0.0f;
    impl_->deadBlendActive = true;
    ++impl_->deadBlendCutCount;
#else
    (void)halflifeSec;
    (void)durationSec;
#endif
}

void CharacterOzzRuntime::applyDeadBlendAndTrackVelocity(
    float dtSeconds,
    bool enableDeadBlend,
    bool validVelocityHistory)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady()) {
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int numJoints = impl_->skeleton->num_joints();
    const int numSoa = impl_->skeleton->num_soa_joints();
    const float dt = (dtSeconds > 1e-5f) ? std::clamp(dtSeconds, 1.0f / 240.0f, 1.0f / 15.0f) : 0.0f;

    if (!validVelocityHistory) {
        impl_->hasTrackedPose = false;
        impl_->deadBlendActive = false;
        impl_->deadBlendMaxResidualDeg = 0.0f;
    }
    if (!enableDeadBlend) {
        impl_->deadBlendActive = false;
        impl_->deadBlendMaxResidualDeg = 0.0f;
    }

    // Precompute Orangeduck exponential velocity-decay integration constants once per frame
    const bool runBlend = enableDeadBlend && impl_->deadBlendActive && (dt > 1e-6f);
    float blendAlpha = 1.0f;
    float expDecay = 1.0f;
    float integScale = 0.0f;
    if (runBlend) {
        impl_->deadBlendElapsedSec += dt;
        const float u = std::clamp(impl_->deadBlendElapsedSec / std::max(impl_->deadBlendDurationSec, 0.02f), 0.0f, 1.0f);
        // C2 quintic smoothstep: zero velocity/accel kinks at both ends of blend window
        blendAlpha = u * u * u * (u * (u * 6.0f - 15.0f) + 10.0f);
        constexpr float kLn2 = 0.6931471805599453f;
        const float y = kLn2 / std::max(impl_->deadBlendHalflifeSec, 0.02f);
        const float yd = y * dt;
        expDecay = 1.0f / (1.0f + yd + 0.48f * yd * yd + 0.235f * yd * yd * yd);
        integScale = (1.0f - expDecay) / y;
    }

    auto quatFromScaledAxis = [](const float3& v) -> AnimQuat {
        const float theta = length(v);
        if (theta < 1e-6f) {
            return animQuatNormalize(AnimQuat{0.5f * v.x, 0.5f * v.y, 0.5f * v.z, 1.0f});
        }
        const float half = 0.5f * theta;
        const float s = std::sin(half) / theta;
        return AnimQuat{v.x * s, v.y * s, v.z * s, std::cos(half)};
    };

    auto quatAngularVel = [](const AnimQuat& qPrev, const AnimQuat& qCurr, float invDt) -> float3 {
        // qDelta = qCurr * conj(qPrev) in shortest hemisphere
        AnimQuat qRel{
            qCurr.w * (-qPrev.x) + qCurr.x * qPrev.w + qCurr.y * (-qPrev.z) - qCurr.z * (-qPrev.y),
            qCurr.w * (-qPrev.y) - qCurr.x * (-qPrev.z) + qCurr.y * qPrev.w + qCurr.z * (-qPrev.x),
            qCurr.w * (-qPrev.z) + qCurr.x * (-qPrev.y) - qCurr.y * (-qPrev.x) + qCurr.z * qPrev.w,
            qCurr.w * qPrev.w - qCurr.x * (-qPrev.x) - qCurr.y * (-qPrev.y) - qCurr.z * (-qPrev.z),
        };
        if (qRel.w < 0.0f) {
            qRel.x = -qRel.x; qRel.y = -qRel.y; qRel.z = -qRel.z; qRel.w = -qRel.w;
        }
        const float sinHalf = std::sqrt(qRel.x * qRel.x + qRel.y * qRel.y + qRel.z * qRel.z);
        if (sinHalf < 1e-6f) {
            return float3(0.0f, 0.0f, 0.0f);
        }
        const float angle = 2.0f * std::atan2(sinHalf, std::clamp(qRel.w, -1.0f, 1.0f));
        // Biomechanical cap (~372 deg/s) prevents seek/FPS spikes from whipping limbs during extrapolation
        const float omega = std::min(angle * invDt, 6.5f);
        const float s = omega / sinHalf;
        return float3(qRel.x * s, qRel.y * s, qRel.z * s);
    };

    constexpr float kRadToDeg = 57.29577951308232f;
    const float invDt = (dt > 1e-5f) ? (1.0f / dt) : 0.0f;
    const bool trackVel = impl_->hasTrackedPose && (invDt > 0.0f);
    const float velSmoothAlpha = (dt > 1e-5f) ? (1.0f - std::exp(-dt / 0.030f)) : 1.0f;
    float maxResidualDeg = 0.0f;

    for (int s = 0; s < numSoa; ++s) {
        auto& soa = impl_->workingLocal[static_cast<size_t>(s)];
        alignas(16) float tx[4], ty[4], tz[4];
        alignas(16) float rx[4], ry[4], rz[4], rw[4];
        ozz::math::StorePtr(soa.translation.x, tx);
        ozz::math::StorePtr(soa.translation.y, ty);
        ozz::math::StorePtr(soa.translation.z, tz);
        ozz::math::StorePtr(soa.rotation.x, rx);
        ozz::math::StorePtr(soa.rotation.y, ry);
        ozz::math::StorePtr(soa.rotation.z, rz);
        ozz::math::StorePtr(soa.rotation.w, rw);

        const int validLanes = std::min(4, numJoints - s * 4);
        bool modifiedSoa = false;

        for (int lane = 0; lane < validLanes; ++lane) {
            const size_t j = static_cast<size_t>(s * 4 + lane);
            float3 finalPos(tx[lane], ty[lane], tz[lane]);
            AnimQuat finalRot = animQuatNormalize(AnimQuat{rx[lane], ry[lane], rz[lane], rw[lane]});

            if (runBlend && blendAlpha < 0.9999f) {
                // 1. Extrapolate outgoing joint with exponential velocity decay
                float3& dbPos = impl_->deadBlendPos[j];
                AnimQuat& dbRot = impl_->deadBlendRot[j];
                float3& dbVPos = impl_->deadBlendVelPos[j];
                float3& dbVAng = impl_->deadBlendVelAng[j];

                dbPos = dbPos + dbVPos * integScale;
                dbVPos = dbVPos * expDecay;

                const AnimQuat dq = quatFromScaledAxis(dbVAng * integScale);
                dbRot = animQuatNormalize(animQuatMul(dq, dbRot));
                dbVAng = dbVAng * expDecay;

                // Measure remaining angular error scaled by outgoing weight (1 - blendAlpha)
                const float dAbs = std::min(1.0f, std::abs(
                    dbRot.x * finalRot.x + dbRot.y * finalRot.y + dbRot.z * finalRot.z + dbRot.w * finalRot.w));
                const float errDeg = 2.0f * std::acos(dAbs) * kRadToDeg * (1.0f - blendAlpha);
                if (errDeg > maxResidualDeg) {
                    maxResidualDeg = errDeg;
                }

                // 2. Smooth C2 blend from momentum-extrapolated outgoing pose to incoming target pose
                finalPos = dbPos * (1.0f - blendAlpha) + finalPos * blendAlpha;
                finalRot = animQuatSlerp(dbRot, finalRot, blendAlpha);

                tx[lane] = finalPos.x; ty[lane] = finalPos.y; tz[lane] = finalPos.z;
                rx[lane] = finalRot.x; ry[lane] = finalRot.y; rz[lane] = finalRot.z; rw[lane] = finalRot.w;
                modifiedSoa = true;
            }

            // 3. Update live post-blend pose & temporally smoothed velocity so rapid cuts inherit calm momentum
            if (trackVel) {
                float3 vPos = (finalPos - impl_->trackedPos[j]) * invDt;
                const float vLen = length(vPos);
                if (vLen > 2.5f) {
                    vPos = vPos * (2.5f / vLen);
                }
                const float3 vAng = quatAngularVel(impl_->trackedRot[j], finalRot, invDt);
                impl_->trackedVelPos[j] = impl_->trackedVelPos[j] + (vPos - impl_->trackedVelPos[j]) * velSmoothAlpha;
                impl_->trackedVelAng[j] = impl_->trackedVelAng[j] + (vAng - impl_->trackedVelAng[j]) * velSmoothAlpha;
            } else {
                impl_->trackedVelPos[j] = float3(0.0f, 0.0f, 0.0f);
                impl_->trackedVelAng[j] = float3(0.0f, 0.0f, 0.0f);
            }
            impl_->trackedPos[j] = finalPos;
            impl_->trackedRot[j] = finalRot;
        }

        if (modifiedSoa) {
            soa.translation.x = ozz::math::simd_float4::LoadPtr(tx);
            soa.translation.y = ozz::math::simd_float4::LoadPtr(ty);
            soa.translation.z = ozz::math::simd_float4::LoadPtr(tz);
            soa.rotation.x = ozz::math::simd_float4::LoadPtr(rx);
            soa.rotation.y = ozz::math::simd_float4::LoadPtr(ry);
            soa.rotation.z = ozz::math::simd_float4::LoadPtr(rz);
            soa.rotation.w = ozz::math::simd_float4::LoadPtr(rw);
        }
    }

    impl_->hasTrackedPose = true;
    impl_->deadBlendMaxResidualDeg = maxResidualDeg;
    if (runBlend && (blendAlpha >= 0.9999f || maxResidualDeg < 0.04f)) {
        impl_->deadBlendActive = false;
        impl_->deadBlendMaxResidualDeg = 0.0f;
    }
    impl_->deadBlendLastEvalUs = std::chrono::duration<float, std::micro>(
        std::chrono::steady_clock::now() - t0).count();
#else
    (void)dtSeconds;
    (void)enableDeadBlend;
    (void)validVelocityHistory;
#endif
}

CharacterOzzDeadBlendStatus CharacterOzzRuntime::deadBlendStatus() const
{
    CharacterOzzDeadBlendStatus st{};
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (impl_) {
        st.active = impl_->deadBlendActive;
        st.elapsedSec = impl_->deadBlendElapsedSec;
        st.durationSec = impl_->deadBlendDurationSec;
        st.halflifeSec = impl_->deadBlendHalflifeSec;
        st.maxResidualDeg = impl_->deadBlendMaxResidualDeg;
        st.cutCount = impl_->deadBlendCutCount;
        st.lastEvalUs = impl_->deadBlendLastEvalUs;
    }
#endif
    return st;
}

void CharacterOzzRuntime::writeCoreBoneLocalTrs(
    std::span<const uint16_t> rigBoneIndices,
    std::span<const AnimDecomposedTrs> coreTrs)
{
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady()) {
        return;
    }
    const size_t count = std::min(rigBoneIndices.size(), coreTrs.size());
    for (size_t i = 0u; i < count; ++i) {
        const uint16_t rigIdx = rigBoneIndices[i];
        if (static_cast<size_t>(rigIdx) >= impl_->rigToOzzJoint.size()) {
            continue;
        }
        const int32_t oj = impl_->rigToOzzJoint[static_cast<size_t>(rigIdx)];
        if (oj < 0) {
            continue;
        }
        writeSoaJointTrs(
            impl_->workingLocal[static_cast<size_t>(oj / 4)],
            oj & 3,
            coreTrs[i].pos,
            animQuatNormalize(coreTrs[i].rot),
            coreTrs[i].scale);
    }
#else
    (void)rigBoneIndices;
    (void)coreTrs;
#endif
}

void CharacterOzzRuntime::readCoreBoneLocalTrs(
    std::span<const uint16_t> rigBoneIndices,
    std::vector<AnimDecomposedTrs>& outCoreTrs) const
{
    outCoreTrs.resize(rigBoneIndices.size());
#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
    if (!isReady()) {
        return;
    }
    for (size_t i = 0u; i < rigBoneIndices.size(); ++i) {
        const uint16_t rigIdx = rigBoneIndices[i];
        if (static_cast<size_t>(rigIdx) >= impl_->rigToOzzJoint.size()) {
            continue;
        }
        const int32_t oj = impl_->rigToOzzJoint[static_cast<size_t>(rigIdx)];
        if (oj < 0) {
            continue;
        }
        outCoreTrs[i] = readSoaJointTrs(impl_->workingLocal[static_cast<size_t>(oj / 4)], oj & 3);
    }
#else
    (void)rigBoneIndices;
#endif
}

} // namespace metallic::render
