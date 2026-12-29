#pragma once

#include "Runtime/Render/GAPI/ShaderTarget.h"
#include "SpirvWalker.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace metallic::render::vulkan {

// TO-REMOVE(VVL payload-size): read-only check of the temporary literal-stride ABI.
// The caller must recompile for a different stride pair; module creation never
// repairs its code.
inline bool validateNativeDescriptorHeapStrides(std::span<const uint32_t> code,
    DescriptorHeapShaderStrides expected, std::string& diagnostics)
{
    const SpirvWalker walker(code);
    const auto fail = [&](const char* reason) {
        diagnostics = std::string("Native descriptor heap shader ABI: ") + reason +
            ". Recompile this shader with resource/sampler strides " +
            std::to_string(expected.resource) + "/" + std::to_string(expected.sampler) +
            " (-spirv-resource-heap-stride " + std::to_string(expected.resource) +
            " -spirv-sampler-heap-stride " + std::to_string(expected.sampler) + ").";
        return false;
    };
    if (!walker.valid()) { return fail(walker.error()); }
    constexpr uint32_t kCapability = 17, kDescriptorHeap = 5128;
    bool native = false;
    for (const auto& [offset, count, op] : walker.instructions()) {
        if (op == kCapability && count >= 2 && code[offset + 1] == kDescriptorHeap) {
            if (count != 2) { return fail("invalid DescriptorHeapEXT capability"); }
            native = true;
        }
    }
    if (!native) { diagnostics.clear(); return true; }
    if (!expected.resource || !expected.sampler) { return fail("device descriptor strides are unavailable"); }

    constexpr uint32_t kTypeImage = 25, kTypeSampler = 26, kTypeArray = 28, kTypeRuntimeArray = 29;
    constexpr uint32_t kTypeBuffer = 5115, kConstantSizeOf = 5129;
    constexpr uint32_t kDecorate = 71, kDecorateId = 332;
    constexpr uint32_t kArrayStride = 6, kArrayStrideId = 5124;
    std::unordered_map<uint32_t, uint32_t> opaqueStrides, arrayElements, literalStrides;
    std::unordered_set<uint32_t> idStrides;
    for (const auto& [offset, count, op] : walker.instructions()) {
        if (op == kConstantSizeOf) { return fail("opaque descriptor-size expressions are unsupported"); }
        if (op == kTypeImage || op == kTypeSampler || op == kTypeBuffer) {
            if (count < (op == kTypeImage ? 9u : op == kTypeBuffer ? 3u : 2u)) {
                return fail("invalid opaque descriptor type");
            }
            opaqueStrides[code[offset + 1]] = op == kTypeSampler ? expected.sampler : expected.resource;
        } else if (op == kTypeRuntimeArray || op == kTypeArray) {
            if (count != (op == kTypeArray ? 4u : 3u)) { return fail("invalid descriptor array"); }
            arrayElements[code[offset + 1]] = code[offset + 2];
        } else if (op == kDecorate || op == kDecorateId) {
            if (count < 3) { return fail("invalid descriptor decoration"); }
            const uint32_t decoration = code[offset + 2];
            if (decoration != kArrayStride && decoration != kArrayStrideId) { continue; }
            if (count != 4) { return fail("invalid ArrayStride decoration"); }
            if (op == kDecorateId || decoration == kArrayStrideId) {
                idStrides.insert(code[offset + 1]);
                continue;
            }
            const auto [position, inserted] = literalStrides.emplace(code[offset + 1], code[offset + 3]);
            if (!inserted && position->second != code[offset + 3]) {
                return fail("conflicting ArrayStride decorations");
            }
        }
    }
    for (const auto& [array, element] : arrayElements) {
        const auto opaque = opaqueStrides.find(element);
        if (opaque == opaqueStrides.end()) { continue; }
        if (idStrides.contains(array)) { return fail("descriptor ArrayStride must be a literal"); }
        const auto literal = literalStrides.find(array);
        if (literal == literalStrides.end() || literal->second != opaque->second) {
            return fail("literal descriptor ArrayStride does not match the current device");
        }
    }
    diagnostics.clear();
    return true;
}

// Inspects the SPIR-V PushConstant block layout for `entryPoint` (or all
// PushConstant variables when `entryPoint` is empty, SPIR-V < 1.4, or the
// module omits OpEntryPoint) and returns the minimum byte extent required by
// its declared members.
inline bool inspectSpirvPushConstantSize(
    std::span<const uint32_t> code,
    const char* entryPoint,
    uint32_t& requiredBytes,
    std::string& diagnostics)
{
    struct MemberKey {
        uint32_t structId = 0;
        uint32_t memberIndex = 0;
        bool operator==(const MemberKey& other) const = default;
    };
    struct MemberKeyHash {
        size_t operator()(const MemberKey& key) const noexcept
        {
            return (static_cast<size_t>(key.structId) << 32u) ^ static_cast<size_t>(key.memberIndex);
        }
    };

    requiredBytes = 0;
    diagnostics.clear();
    const auto fail = [&](std::string reason) {
        diagnostics = std::move(reason);
        requiredBytes = 0;
        return false;
    };

    const SpirvWalker walker(code);
    if (!walker.valid()) {
        return fail(std::string("SPIR-V PushConstant inspection failed: ") + walker.error());
    }

    constexpr uint32_t kOpEntryPoint = 15;
    constexpr uint32_t kOpTypeBool = 20;
    constexpr uint32_t kOpTypeInt = 21;
    constexpr uint32_t kOpTypeFloat = 22;
    constexpr uint32_t kOpTypeVector = 23;
    constexpr uint32_t kOpTypeMatrix = 24;
    constexpr uint32_t kOpTypeArray = 28;
    constexpr uint32_t kOpTypeRuntimeArray = 29;
    constexpr uint32_t kOpTypeStruct = 30;
    constexpr uint32_t kOpTypePointer = 32;
    constexpr uint32_t kOpConstant = 43;
    constexpr uint32_t kOpSpecConstant = 50;
    constexpr uint32_t kOpSpecConstantOp = 52;
    constexpr uint32_t kOpVariable = 59;
    constexpr uint32_t kOpDecorate = 71;
    constexpr uint32_t kOpMemberDecorate = 72;
    constexpr uint32_t kOpDecorateId = 332;
    constexpr uint32_t kOpUntypedVariableKHR = 4418;

    constexpr uint32_t kStoragePushConstant = 9;
    constexpr uint32_t kStoragePhysicalStorageBuffer = 5349;

    constexpr uint32_t kDecorationBlock = 2;
    constexpr uint32_t kDecorationRowMajor = 4;
    constexpr uint32_t kDecorationColMajor = 5;
    constexpr uint32_t kDecorationArrayStride = 6;
    constexpr uint32_t kDecorationMatrixStride = 7;
    constexpr uint32_t kDecorationOffset = 35;
    constexpr uint32_t kDecorationArrayStrideId = 5124;

    struct IntType { uint32_t width = 0; uint32_t signedness = 0; };
    struct VectorType { uint32_t componentType = 0; uint32_t componentCount = 0; };
    struct MatrixType { uint32_t columnType = 0; uint32_t columnCount = 0; };
    struct ArrayType { uint32_t elementType = 0; uint32_t lengthId = 0; };
    struct PointerType { uint32_t storageClass = 0; uint32_t pointeeType = 0; };
    struct RawConstant { uint32_t typeId = 0; uint32_t word0 = 0; uint32_t word1 = 0; bool hasWord1 = false; };
    struct PushConstantVar { uint32_t pointerTypeId = 0; uint32_t variableId = 0; };

    std::unordered_set<uint32_t> boolTypes;
    std::unordered_set<uint32_t> runtimeArrayTypes;
    std::unordered_map<uint32_t, IntType> intTypes;
    std::unordered_map<uint32_t, uint32_t> floatTypes;
    std::unordered_map<uint32_t, VectorType> vectorTypes;
    std::unordered_map<uint32_t, MatrixType> matrixTypes;
    std::unordered_map<uint32_t, ArrayType> arrayTypes;
    std::unordered_map<uint32_t, std::vector<uint32_t>> structTypes;
    std::unordered_map<uint32_t, PointerType> pointerTypes;
    std::unordered_map<uint32_t, RawConstant> rawConstants;
    std::unordered_set<uint32_t> specConstants;
    std::unordered_set<uint32_t> blocks;
    std::unordered_map<uint32_t, uint32_t> arrayStrides;
    std::unordered_set<uint32_t> idArrayStrides;
    std::unordered_map<MemberKey, uint32_t, MemberKeyHash> memberOffsets;
    std::unordered_map<MemberKey, uint32_t, MemberKeyHash> memberMatrixStrides;
    std::unordered_set<MemberKey, MemberKeyHash> memberRowMajor;
    std::vector<PushConstantVar> pushConstantVars;

    const bool filterByEntry = entryPoint != nullptr && entryPoint[0] != '\0';
    bool hasEntryPoints = false;
    bool matchedEntryPoint = false;
    std::unordered_set<uint32_t> entryInterfaceIds;

    for (const auto& [offset, count, op] : walker.instructions()) {
        switch (op) {
        case kOpEntryPoint: {
            if (count < 4) { return fail("SPIR-V PushConstant inspection failed: truncated OpEntryPoint"); }
            hasEntryPoints = true;
            const char* nameStart = reinterpret_cast<const char*>(code.data() + offset + 3);
            const size_t maxBytes = static_cast<size_t>(count - 3) * sizeof(uint32_t);
            const auto* nameEnd = static_cast<const char*>(std::memchr(nameStart, 0, maxBytes));
            if (nameEnd == nullptr) {
                return fail("SPIR-V PushConstant inspection failed: unterminated OpEntryPoint name");
            }
            const size_t nameBytes = static_cast<size_t>(nameEnd - nameStart);
            const size_t nameWords = (nameBytes + sizeof(uint32_t)) / sizeof(uint32_t);
            if (filterByEntry && std::string_view(nameStart, nameBytes) == entryPoint) {
                matchedEntryPoint = true;
                for (size_t i = 3 + nameWords; i < count; ++i) {
                    entryInterfaceIds.insert(code[offset + i]);
                }
            }
            break;
        }
        case kOpTypeBool:
            if (count != 2) { return fail("SPIR-V PushConstant inspection failed: invalid OpTypeBool"); }
            boolTypes.insert(code[offset + 1]);
            break;
        case kOpTypeInt:
            if (count != 4) { return fail("SPIR-V PushConstant inspection failed: invalid OpTypeInt"); }
            intTypes[code[offset + 1]] = {code[offset + 2], code[offset + 3]};
            break;
        case kOpTypeFloat:
            if (count < 3) { return fail("SPIR-V PushConstant inspection failed: invalid OpTypeFloat"); }
            floatTypes[code[offset + 1]] = code[offset + 2];
            break;
        case kOpTypeVector:
            if (count != 4) { return fail("SPIR-V PushConstant inspection failed: invalid OpTypeVector"); }
            vectorTypes[code[offset + 1]] = {code[offset + 2], code[offset + 3]};
            break;
        case kOpTypeMatrix:
            if (count != 4) { return fail("SPIR-V PushConstant inspection failed: invalid OpTypeMatrix"); }
            matrixTypes[code[offset + 1]] = {code[offset + 2], code[offset + 3]};
            break;
        case kOpTypeArray:
            if (count != 4) { return fail("SPIR-V PushConstant inspection failed: invalid OpTypeArray"); }
            arrayTypes[code[offset + 1]] = {code[offset + 2], code[offset + 3]};
            break;
        case kOpTypeRuntimeArray:
            if (count != 3) { return fail("SPIR-V PushConstant inspection failed: invalid OpTypeRuntimeArray"); }
            runtimeArrayTypes.insert(code[offset + 1]);
            break;
        case kOpTypeStruct: {
            if (count < 2) { return fail("SPIR-V PushConstant inspection failed: invalid OpTypeStruct"); }
            std::vector<uint32_t> members;
            members.reserve(count - 2);
            for (uint32_t i = 2; i < count; ++i) {
                members.push_back(code[offset + i]);
            }
            structTypes[code[offset + 1]] = std::move(members);
            break;
        }
        case kOpTypePointer:
            if (count != 4) { return fail("SPIR-V PushConstant inspection failed: invalid OpTypePointer"); }
            pointerTypes[code[offset + 1]] = {code[offset + 2], code[offset + 3]};
            break;
        case kOpConstant:
            if (count < 4) { return fail("SPIR-V PushConstant inspection failed: invalid OpConstant"); }
            rawConstants[code[offset + 2]] = {
                code[offset + 1],
                code[offset + 3],
                count >= 5 ? code[offset + 4] : 0u,
                count >= 5,
            };
            break;
        case kOpSpecConstant:
        case kOpSpecConstantOp:
            if (count < 4) { return fail("SPIR-V PushConstant inspection failed: invalid OpSpecConstant"); }
            specConstants.insert(code[offset + 2]);
            break;
        case kOpVariable:
            if (count < 4) { return fail("SPIR-V PushConstant inspection failed: invalid OpVariable"); }
            if (code[offset + 3] == kStoragePushConstant) {
                pushConstantVars.push_back({code[offset + 1], code[offset + 2]});
            }
            break;
        case kOpUntypedVariableKHR:
            if (count < 4) { return fail("SPIR-V PushConstant inspection failed: invalid OpUntypedVariableKHR"); }
            if (code[offset + 3] == kStoragePushConstant) {
                return fail("SPIR-V PushConstant inspection failed: untyped PushConstant variables are unsupported");
            }
            break;
        case kOpDecorate:
        case kOpDecorateId: {
            if (count < 3) { return fail("SPIR-V PushConstant inspection failed: invalid OpDecorate"); }
            const uint32_t target = code[offset + 1];
            const uint32_t decoration = code[offset + 2];
            if (op == kOpDecorate && decoration == kDecorationBlock) {
                if (count != 3) { return fail("SPIR-V PushConstant inspection failed: invalid Block decoration"); }
                blocks.insert(target);
            } else if (decoration == kDecorationArrayStride || decoration == kDecorationArrayStrideId) {
                if (count != 4) { return fail("SPIR-V PushConstant inspection failed: invalid ArrayStride decoration"); }
                if (op == kOpDecorateId || decoration == kDecorationArrayStrideId) {
                    idArrayStrides.insert(target);
                } else {
                    const auto [it, inserted] = arrayStrides.emplace(target, code[offset + 3]);
                    if (!inserted && it->second != code[offset + 3]) {
                        return fail("SPIR-V PushConstant inspection failed: conflicting ArrayStride decorations");
                    }
                }
            }
            break;
        }
        case kOpMemberDecorate: {
            if (count < 4) { return fail("SPIR-V PushConstant inspection failed: invalid OpMemberDecorate"); }
            const MemberKey key{code[offset + 1], code[offset + 2]};
            const uint32_t decoration = code[offset + 3];
            if (decoration == kDecorationOffset) {
                if (count != 5) { return fail("SPIR-V PushConstant inspection failed: invalid member Offset decoration"); }
                const auto [it, inserted] = memberOffsets.emplace(key, code[offset + 4]);
                if (!inserted && it->second != code[offset + 4]) {
                    return fail("SPIR-V PushConstant inspection failed: conflicting member Offset decorations");
                }
            } else if (decoration == kDecorationMatrixStride) {
                if (count != 5) { return fail("SPIR-V PushConstant inspection failed: invalid MatrixStride decoration"); }
                const auto [it, inserted] = memberMatrixStrides.emplace(key, code[offset + 4]);
                if (!inserted && it->second != code[offset + 4]) {
                    return fail("SPIR-V PushConstant inspection failed: conflicting MatrixStride decorations");
                }
            } else if (decoration == kDecorationRowMajor) {
                memberRowMajor.insert(key);
            } else if (decoration == kDecorationColMajor) {
                memberRowMajor.erase(key);
            }
            break;
        }
        default:
            break;
        }
    }

    if (filterByEntry && hasEntryPoints && !matchedEntryPoint) {
        return fail(std::string("SPIR-V PushConstant inspection failed: entry point '") +
            entryPoint + "' not found in shader module");
    }
    if (pushConstantVars.empty()) {
        return true;
    }

    // Per SPIR-V 1.4+, OpEntryPoint's interface lists all statically accessed
    // global variables (including PushConstant). Earlier SPIR-V versions only
    // list Input/Output variables, so check all module PushConstant variables.
    const bool useEntryInterfaceFilter = filterByEntry && matchedEntryPoint && code[1] >= 0x00010400u;

    struct MatrixLayout {
        uint32_t stride = 0;
        bool rowMajor = false;
    };

    const auto checkedAdd = [](uint64_t a, uint64_t b, uint64_t& out) {
        if (b > std::numeric_limits<uint64_t>::max() - a) { return false; }
        out = a + b;
        return true;
    };
    const auto checkedMul = [](uint64_t a, uint64_t b, uint64_t& out) {
        if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) { return false; }
        out = a * b;
        return true;
    };

    std::unordered_set<uint32_t> visiting;
    constexpr uint32_t kMaxTypeDepth = 64;
    const auto computeTypeBytes = [&](auto&& self, uint32_t typeId, const MatrixLayout& matrixLayout,
                                      uint32_t depth, uint64_t& outBytes) -> bool {
        if (depth > kMaxTypeDepth || !visiting.insert(typeId).second) {
            return fail("SPIR-V PushConstant inspection failed: cyclic or overly nested type");
        }
        struct ScopeExit {
            std::unordered_set<uint32_t>& set;
            uint32_t id;
            ~ScopeExit() { set.erase(id); }
        } guard{visiting, typeId};

        if (const auto it = intTypes.find(typeId); it != intTypes.end()) {
            if (it->second.width == 0 || (it->second.width % 8u) != 0) {
                return fail("SPIR-V PushConstant inspection failed: unsupported OpTypeInt width");
            }
            outBytes = it->second.width / 8u;
            return true;
        }
        if (const auto it = floatTypes.find(typeId); it != floatTypes.end()) {
            if (it->second == 0 || (it->second % 8u) != 0) {
                return fail("SPIR-V PushConstant inspection failed: unsupported OpTypeFloat width");
            }
            outBytes = it->second / 8u;
            return true;
        }
        if (const auto it = pointerTypes.find(typeId); it != pointerTypes.end()) {
            if (it->second.storageClass != kStoragePhysicalStorageBuffer) {
                return fail("SPIR-V PushConstant inspection failed: unsupported pointer storage class in PushConstant block");
            }
            outBytes = 8u;
            return true;
        }
        if (const auto it = vectorTypes.find(typeId); it != vectorTypes.end()) {
            if (it->second.componentCount < 2u) {
                return fail("SPIR-V PushConstant inspection failed: invalid OpTypeVector component count");
            }
            uint64_t componentBytes = 0;
            if (!self(self, it->second.componentType, MatrixLayout{}, depth + 1u, componentBytes)) {
                return false;
            }
            if (!checkedMul(componentBytes, it->second.componentCount, outBytes)) {
                return fail("SPIR-V PushConstant inspection failed: vector byte size overflow");
            }
            return true;
        }
        if (const auto it = matrixTypes.find(typeId); it != matrixTypes.end()) {
            const auto colIt = vectorTypes.find(it->second.columnType);
            if (colIt == vectorTypes.end() || it->second.columnCount < 2u || colIt->second.componentCount < 2u) {
                return fail("SPIR-V PushConstant inspection failed: invalid OpTypeMatrix definition");
            }
            if (matrixLayout.stride == 0) {
                return fail("SPIR-V PushConstant inspection failed: missing MatrixStride decoration on PushConstant matrix");
            }
            uint64_t elemBytes = 0;
            if (!self(self, colIt->second.componentType, MatrixLayout{}, depth + 1u, elemBytes)) {
                return false;
            }
            const uint64_t majorCount = matrixLayout.rowMajor ? colIt->second.componentCount : it->second.columnCount;
            const uint64_t minorCount = matrixLayout.rowMajor ? it->second.columnCount : colIt->second.componentCount;
            uint64_t strideSpan = 0;
            uint64_t minorBytes = 0;
            if (!checkedMul(majorCount - 1u, matrixLayout.stride, strideSpan) ||
                !checkedMul(minorCount, elemBytes, minorBytes) ||
                !checkedAdd(strideSpan, minorBytes, outBytes)) {
                return fail("SPIR-V PushConstant inspection failed: matrix byte size overflow");
            }
            return true;
        }
        if (const auto it = arrayTypes.find(typeId); it != arrayTypes.end()) {
            if (specConstants.contains(it->second.lengthId)) {
                return fail("SPIR-V PushConstant inspection failed: specialization-constant array length is unsupported");
            }
            const auto constIt = rawConstants.find(it->second.lengthId);
            if (constIt == rawConstants.end()) {
                return fail("SPIR-V PushConstant inspection failed: missing constant array length");
            }
            const auto lenTypeIt = intTypes.find(constIt->second.typeId);
            if (lenTypeIt == intTypes.end()) {
                return fail("SPIR-V PushConstant inspection failed: non-integer array length");
            }
            uint64_t length = 0;
            const uint32_t w = lenTypeIt->second.width;
            if (w == 8 || w == 16 || w == 32) {
                const uint32_t mask = w == 32 ? 0xffffffffu : ((1u << w) - 1u);
                const uint32_t raw = constIt->second.word0 & mask;
                if (lenTypeIt->second.signedness != 0 && (raw & (1u << (w - 1u))) != 0) {
                    return fail("SPIR-V PushConstant inspection failed: negative array length");
                }
                length = raw;
            } else if (w == 64 && constIt->second.hasWord1) {
                const uint64_t raw = static_cast<uint64_t>(constIt->second.word0) |
                    (static_cast<uint64_t>(constIt->second.word1) << 32u);
                if (lenTypeIt->second.signedness != 0 && (raw & (1ull << 63u)) != 0) {
                    return fail("SPIR-V PushConstant inspection failed: negative 64-bit array length");
                }
                length = raw;
            } else {
                return fail("SPIR-V PushConstant inspection failed: unsupported array length integer width");
            }
            if (length == 0) {
                return fail("SPIR-V PushConstant inspection failed: zero-length array in PushConstant block");
            }
            if (idArrayStrides.contains(typeId)) {
                return fail("SPIR-V PushConstant inspection failed: non-literal ArrayStrideId in PushConstant block");
            }
            const auto strideIt = arrayStrides.find(typeId);
            if (strideIt == arrayStrides.end() || strideIt->second == 0) {
                return fail("SPIR-V PushConstant inspection failed: missing ArrayStride on PushConstant array");
            }
            uint64_t elemBytes = 0;
            if (!self(self, it->second.elementType, matrixLayout, depth + 1u, elemBytes)) {
                return false;
            }
            uint64_t strideSpan = 0;
            if (!checkedMul(length - 1u, strideIt->second, strideSpan) ||
                !checkedAdd(strideSpan, elemBytes, outBytes)) {
                return fail("SPIR-V PushConstant inspection failed: array byte size overflow");
            }
            return true;
        }
        if (const auto it = structTypes.find(typeId); it != structTypes.end()) {
            uint64_t maxEnd = 0;
            for (uint32_t memberIndex = 0; memberIndex < static_cast<uint32_t>(it->second.size()); ++memberIndex) {
                const MemberKey key{typeId, memberIndex};
                const auto offsetIt = memberOffsets.find(key);
                if (offsetIt == memberOffsets.end()) {
                    return fail("SPIR-V PushConstant inspection failed: missing Offset decoration on struct member");
                }
                MatrixLayout memberMatrix{};
                if (const auto strideIt = memberMatrixStrides.find(key); strideIt != memberMatrixStrides.end()) {
                    memberMatrix.stride = strideIt->second;
                    memberMatrix.rowMajor = memberRowMajor.contains(key);
                }
                uint64_t memberBytes = 0;
                if (!self(self, it->second[memberIndex], memberMatrix, depth + 1u, memberBytes)) {
                    return false;
                }
                uint64_t memberEnd = 0;
                if (!checkedAdd(offsetIt->second, memberBytes, memberEnd)) {
                    return fail("SPIR-V PushConstant inspection failed: struct member end offset overflow");
                }
                maxEnd = std::max(maxEnd, memberEnd);
            }
            outBytes = maxEnd;
            return true;
        }
        if (boolTypes.contains(typeId)) {
            return fail("SPIR-V PushConstant inspection failed: OpTypeBool is not allowed in PushConstant blocks");
        }
        if (runtimeArrayTypes.contains(typeId)) {
            return fail("SPIR-V PushConstant inspection failed: OpTypeRuntimeArray is not allowed in PushConstant blocks");
        }
        return fail("SPIR-V PushConstant inspection failed: unknown or unsupported type inside PushConstant block");
    };

    uint64_t maxRequiredBytes = 0;
    for (const auto& pcVar : pushConstantVars) {
        if (useEntryInterfaceFilter && !entryInterfaceIds.contains(pcVar.variableId)) {
            continue;
        }
        const auto ptrIt = pointerTypes.find(pcVar.pointerTypeId);
        if (ptrIt == pointerTypes.end() || ptrIt->second.storageClass != kStoragePushConstant) {
            return fail("SPIR-V PushConstant inspection failed: PushConstant variable has invalid pointer type");
        }
        const uint32_t pointeeType = ptrIt->second.pointeeType;
        if (!structTypes.contains(pointeeType) || !blocks.contains(pointeeType)) {
            return fail("SPIR-V PushConstant inspection failed: PushConstant variable must reference a Block-decorated struct");
        }
        uint64_t blockBytes = 0;
        if (!computeTypeBytes(computeTypeBytes, pointeeType, MatrixLayout{}, 0, blockBytes)) {
            return false;
        }
        maxRequiredBytes = std::max(maxRequiredBytes, blockBytes);
    }

    if (maxRequiredBytes > std::numeric_limits<uint32_t>::max()) {
        return fail("SPIR-V PushConstant inspection failed: required PushConstant size exceeds uint32_t range");
    }
    requiredBytes = static_cast<uint32_t>(maxRequiredBytes);
    return true;
}

// Fail-fast ABI check verifying that a bindless pipeline's declared host
// `bindlessUserPushDataSize` covers the SPIR-V PushConstant block required by
// `entryPoint` before reaching the GPU driver.
inline bool validateBindlessPushDataSize(
    std::span<const uint32_t> code,
    const char* entryPoint,
    uint32_t hostPushDataSize,
    std::string& diagnostics)
{
    uint32_t requiredBytes = 0;
    if (!inspectSpirvPushConstantSize(code, entryPoint, requiredBytes, diagnostics)) {
        return false;
    }
    if (requiredBytes > hostPushDataSize) {
        diagnostics = "Bindless PushData ABI mismatch: SPIR-V PushConstant block requires " +
            std::to_string(requiredBytes) + " bytes, but host declared bindlessUserPushDataSize=" +
            std::to_string(hostPushDataSize) +
            " bytes. Rebuild stale binaries or align the C++/Slang push struct.";
        return false;
    }
    diagnostics.clear();
    return true;
}

} // namespace metallic::render::vulkan
