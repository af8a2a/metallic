#include "Runtime/Render/Core/CharacterOzzRuntime.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <unordered_map>

#include <spdlog/spdlog.h>

#if defined(METALLIC_HAS_OZZ_ANIMATION) && METALLIC_HAS_OZZ_ANIMATION
#include "ozz/animation/offline/animation_builder.h"
#include "ozz/animation/offline/animation_optimizer.h"
#include "ozz/animation/offline/raw_animation.h"
#include "ozz/animation/offline/raw_skeleton.h"
#include "ozz/animation/offline/skeleton_builder.h"
#include "ozz/animation/runtime/animation.h"
#include "ozz/animation/runtime/blending_job.h"
#include "ozz/animation/runtime/local_to_model_job.h"
#include "ozz/animation/runtime/sampling_job.h"
#include "ozz/animation/runtime/skeleton.h"
#include "ozz/base/containers/vector.h"
#include "ozz/base/io/archive.h"
#include "ozz/base/io/stream.h"
#include "ozz/base/maths/quaternion.h"
#include "ozz/base/maths/simd_math.h"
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

std::filesystem::path deriveSiblingOzzPath(const std::filesystem::path& mcanimPath)
{
    std::string fn = mcanimPath.filename().string();
    if (fn.size() > kCharacterAnimBinExtension.size() &&
        fn.ends_with(kCharacterAnimBinExtension)) {
        fn.replace(fn.size() - kCharacterAnimBinExtension.size(), kCharacterAnimBinExtension.size(), ".ozz");
        return mcanimPath.parent_path() / fn;
    }
    std::filesystem::path out = mcanimPath;
    out.replace_extension(".ozz");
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
    ozz::vector<ozz::math::SoaTransform> sampleBufA;
    ozz::vector<ozz::math::SoaTransform> sampleBufB;
    ozz::vector<ozz::math::SoaTransform> workingLocal;
    ozz::vector<ozz::math::SoaTransform> prevWorkingLocal;
    ozz::vector<ozz::math::SoaTransform> snapshotLocal;
    ozz::vector<ozz::math::Float4x4> modelMats;
    bool hasSnapshot = false;
    bool hasPrevWorking = false;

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
        sampleBufA.resize(static_cast<size_t>(numSoa));
        sampleBufB.resize(static_cast<size_t>(numSoa));
        workingLocal.resize(static_cast<size_t>(numSoa));
        prevWorkingLocal.resize(static_cast<size_t>(numSoa));
        snapshotLocal.resize(static_cast<size_t>(numSoa));
        modelMats.resize(static_cast<size_t>(numJoints), ozz::math::Float4x4::identity());
        hasSnapshot = false;
        hasPrevWorking = false;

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
    impl_->workingLocal.clear();
    impl_->prevWorkingLocal.clear();
    impl_->snapshotLocal.clear();
    impl_->modelMats.clear();
    impl_->hasSnapshot = false;
    impl_->hasPrevWorking = false;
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
    std::string* outError)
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
    return fail(Error::Unsupported, "ozz-animation not enabled");
#else
    if (!isReady()) {
        return fail(Error::InvalidArgument, "CharacterOzzRuntime: skeleton not initialized");
    }
    const std::string key = normalizePathKey(clip.filePath.empty() ? std::filesystem::path(clip.name) : clip.filePath);
    if (const auto it = impl_->clipKeyToId.find(key); it != impl_->clipKeyToId.end()) {
        return it->second;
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
    if (!siblingOzz.empty() && std::filesystem::is_regular_file(siblingOzz, ec)) {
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

    const uint32_t clipId = static_cast<uint32_t>(impl_->clips.size());
    impl_->clips.push_back(std::move(entry));
    impl_->clipKeyToId[key] = clipId;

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

} // namespace metallic::render
