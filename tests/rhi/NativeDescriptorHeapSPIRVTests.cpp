#include "Runtime/Render/GAPI/ShaderTarget.h"
#include "Runtime/Render/GAPI/Vulkan/NativeDescriptorHeapSPIRV.h"
#include "Runtime/Render/GAPI/Vulkan/DescriptorHeapShaderABI.h"
#include <gtest/gtest.h>
#include <algorithm>
#include <cstring>
#include <initializer_list>

namespace metallic::tests {
namespace {

// Small instruction fixtures isolate the normalizer's policy/data-flow contract.
// Full valid Slang modules are checked separately by GPU tests and spirv-val.
using Words = std::vector<uint32_t>;
void emit(Words& words, uint32_t op, std::initializer_list<uint32_t> operands)
{
    words.push_back((uint32_t(operands.size() + 1) << 16) | op);
    words.insert(words.end(), operands.begin(), operands.end());
}

Words mixedModule(uint32_t stride = 8, uint32_t offset = 0, uint32_t signedness = 0,
    bool block = true, bool soleMember = true, bool memberOffset = true)
{
    Words code{0x07230203, 0x10600, 0, 256, 0};
    emit(code, 17, {5128}); emit(code, 17, {4473});
    if (block) { emit(code, 71, {5, 2}); }
    emit(code, 71, {4, 6, stride});
    if (memberOffset) { emit(code, 72, {5, 0, 35, offset}); }
    emit(code, 21, {1, 32, 0}); emit(code, 21, {2, 64, signedness});
    emit(code, 29, {4, 2});
    if (soleMember) { emit(code, 30, {5, 4}); }
    else { emit(code, 30, {5, 1, 4}); }
    emit(code, 32, {6, 12, 5}); emit(code, 32, {7, 12, 2});
    emit(code, 29, {10, 1}); emit(code, 30, {11, 10});
    emit(code, 32, {12, 12, 11}); emit(code, 32, {13, 12, 1});
    emit(code, 43, {2, 104, 1, 0});
    emit(code, 54, {1, 200, 0, 201});
    emit(code, 5119, {6, 20, 100});
    emit(code, 65, {7, 21, 20, 101, 101});
    emit(code, 83, {7, 22, 21});
    emit(code, 169, {7, 23, 102, 21, 22});
    // Forward edge and back edge: the policy must propagate to a fixed point.
    emit(code, 245, {7, 24, 23, 202, 26, 203});
    emit(code, 83, {7, 26, 24});
    emit(code, 68, {1, 30, 20, 0});
    emit(code, 234, {2, 40, 26, 101, 101, 104});
    emit(code, 5119, {12, 50, 100});
    emit(code, 65, {13, 51, 50, 101, 101});
    emit(code, 234, {1, 52, 51, 101, 101, 101});
    return code;
}

Words instruction(const Words& code, uint32_t op, uint32_t result)
{
    for (size_t i = 5; i < code.size(); i += code[i] >> 16) {
        const uint32_t count = code[i] >> 16;
        if ((code[i] & 0xffffu) == op && count > 2 && code[i + 2] == result) {
            return Words(code.begin() + i, code.begin() + i + count);
        }
    }
    return {};
}

void expectRejected(const Words& code, const char* diagnostic)
{
    Words output{12345};
    std::string error;
    EXPECT_FALSE(render::vulkan::normalizeNativeDescriptorHeapSpirv(code, output, error));
    EXPECT_EQ(output, Words{12345});
    EXPECT_NE(error.find(diagnostic), std::string::npos) << error;
    Words alias = code;
    EXPECT_FALSE(render::vulkan::normalizeNativeDescriptorHeapSpirv(alias, alias, error));
    EXPECT_EQ(alias, code);
}

TEST(SpirvWalker, RejectsMalformedFramingWithoutExposingPartialInstructions)
{
    using render::vulkan::SpirvWalker;
    for (const Words& code : std::vector<Words>{{}, {0x07230203, 0, 0, 1},
             {0, 0x10600, 0, 1, 0}, {0x07230203, 0x10600, 0, 1, 0, 0},
             {0x07230203, 0x10600, 0, 1, 0, (1u << 16), (65535u << 16) | 17u}}) {
        const SpirvWalker walker(code);
        EXPECT_FALSE(walker.valid());
        EXPECT_NE(walker.error(), nullptr);
        EXPECT_TRUE(walker.instructions().empty());
    }
}

TEST(SpirvWalker, DecodesOffsetsAndUnknownOpcodesWithoutSemanticValidation)
{
    using render::vulkan::SpirvWalker;
    Words code{0x07230203, 0x10600, 0, 0, 0};
    EXPECT_TRUE(SpirvWalker(code).valid()); // ID-bound policy belongs to the transform.
    emit(code, 17, {4472});
    emit(code, 65535, {});
    const SpirvWalker walker(code);
    ASSERT_TRUE(walker.valid());
    ASSERT_EQ(walker.instructions().size(), 2u);
    EXPECT_EQ(walker.instructions()[0].offset, 5u);
    EXPECT_EQ(walker.instructions()[0].wordCount, 2u);
    EXPECT_EQ(walker.instructions()[0].opcode, 17u);
    EXPECT_EQ(walker.instructions()[1].offset, 7u);
    EXPECT_EQ(walker.instructions()[1].wordCount, 1u);
    EXPECT_EQ(walker.instructions()[1].opcode, 65535u);
}

TEST(ShaderTargetPostprocess, FinalizationIsTransactionalAndIdempotent)
{
    const auto& target = render::vulkanSpirvTarget();
    EXPECT_STREQ(target.id, "vulkan-spirv");
    EXPECT_GT(target.revision, 0u);
    auto code = mixedModule();
    std::string diagnostics;
    ASSERT_TRUE(target.finalizeSpirv(code, diagnostics)) << diagnostics;
    EXPECT_FALSE(instruction(code, 4419, 51).empty());
    EXPECT_TRUE(instruction(code, 65, 51).empty());
    const auto finalized = code;
    ASSERT_TRUE(target.finalizeSpirv(code, diagnostics));
    EXPECT_EQ(code, finalized);
    Words malformed{0x07230203, 0x10600, 0, 10, 0, 0};
    const auto original = malformed;
    EXPECT_FALSE(target.finalizeSpirv(malformed, diagnostics));
    EXPECT_FALSE(diagnostics.empty());
    EXPECT_EQ(malformed, original);
}

TEST(NativeDescriptorHeapSPIRV, PreservesEntireUInt64ChainAndNormalizesUInt32)
{
    auto input = mixedModule();
    Words output;
    std::string error;
    ASSERT_TRUE(render::vulkan::normalizeNativeDescriptorHeapSpirv(input, output, error)) << error;
    for (auto [op, id] : {std::pair{5119u, 20u}, {65u, 21u}, {83u, 22u},
            {169u, 23u}, {245u, 24u}, {83u, 26u}, {68u, 30u}, {234u, 40u}}) {
        EXPECT_EQ(instruction(input, op, id), instruction(output, op, id));
    }
    EXPECT_NE(instruction(input, 5119, 50), instruction(output, 5119, 50));
    EXPECT_TRUE(instruction(output, 65, 51).empty());
    EXPECT_FALSE(instruction(output, 4419, 51).empty());
    Words second;
    error = "stale diagnostic";
    ASSERT_TRUE(render::vulkan::normalizeNativeDescriptorHeapSpirv(output, second, error)) << error;
    EXPECT_EQ(output, second);
    EXPECT_TRUE(error.empty());
    ASSERT_TRUE(render::vulkan::normalizeNativeDescriptorHeapSpirv(input, input, error));
    EXPECT_EQ(output, input);
}

TEST(NativeDescriptorHeapSPIRV, RejectsUnprovenLayoutsBeforeMixedAtomicsReachDriver)
{
    for (const auto& code : {mixedModule(16), mixedModule(8, 8), mixedModule(8, 0, 1),
            mixedModule(8, 0, 0, false), mixedModule(8, 0, 0, true, false),
            mixedModule(8, 0, 0, true, true, false)}) {
        expectRejected(code, "mixed 32/64-bit untyped");
    }
}

TEST(NativeDescriptorHeapSPIRV, RejectsMixedPolicySelectAndPhi)
{
    for (uint32_t op : {169u, 245u}) {
        auto code = mixedModule();
        // A second uint64 pointer derived from a non-whitelisted block.
        emit(code, 30, {60, 1, 4}); emit(code, 32, {61, 12, 60});
        emit(code, 5119, {61, 62, 100}); emit(code, 65, {7, 63, 62, 101, 101});
        if (op == 169) { emit(code, op, {7, 64, 102, 21, 63}); }
        else { emit(code, op, {7, 64, 21, 202, 63, 203}); }
        expectRejected(code, "mixed typed/untyped pointer policy");
    }
}

TEST(NativeDescriptorHeapSPIRV, RejectsUntrackedPointerMergeAndEscapes)
{
    auto select = mixedModule(); emit(select, 169, {7, 64, 102, 21, 199});
    expectRejected(select, "mixed pointer select");
    auto phi = mixedModule(); emit(phi, 245, {7, 64, 21, 202, 199, 203});
    expectRejected(phi, "mixed pointer phi");
    auto call = mixedModule(); emit(call, 57, {1, 64, 199, 21});
    expectRejected(call, "escaped into a function");
    auto store = mixedModule(); emit(store, 62, {199, 21});
    expectRejected(store, "unsupported buffer pointer escape");
    auto copy = mixedModule(); emit(copy, 63, {21, 199});
    expectRejected(copy, "unsupported buffer pointer escape");
}

TEST(NativeDescriptorHeapSPIRV, RejectsPartiallyTypedChains)
{
    auto code = mixedModule();
    emit(code, 4417, {70, 12});
    emit(code, 4419, {70, 71, 5, 20, 101, 101});
    expectRejected(code, "typed uint64 chain contains an untyped pointer");
}

TEST(NativeDescriptorHeapSPIRV, ChecksAtomicLoadStoreAndCompareExchangeOperands)
{
    // Replace the uint64 Add with atomics whose operand layouts differ.
    for (uint32_t op : {227u, 228u, 230u, 231u, 232u, 233u}) {
        auto code = mixedModule(16);
        for (size_t i = 5; i < code.size(); i += code[i] >> 16) {
            if ((code[i] & 0xffffu) == 234 && code[i + 2] == 40) {
                code.erase(code.begin() + i, code.begin() + i + (code[i] >> 16));
                break;
            }
        }
        if (op == 228) { emit(code, op, {26, 101, 101, 104}); }
        else if (op == 230 || op == 231) { emit(code, op, {2, 40, 26, 101, 101, 101, 104, 104}); }
        else { emit(code, op, {2, 40, 26, 101, 101}); }
        expectRejected(code, "mixed 32/64-bit untyped");
    }
}

TEST(NativeDescriptorHeapSPIRV, TracksAtomicStoreSpecializationAndUndefinedValues)
{
    for (uint32_t op : {1u, 52u}) {
        auto code = mixedModule(16);
        Words value;
        if (op == 1) { emit(value, op, {2, 105}); }
        else { emit(value, op, {2, 105, 128, 104, 104}); }
        auto function = std::find(code.begin() + 5, code.end(), (5u << 16) | 54u);
        code.insert(function, value.begin(), value.end());
        emit(code, 228, {26, 101, 101, 105});
        expectRejected(code, "mixed 32/64-bit untyped");
    }
    auto bound = mixedModule(); bound[3] = 20;
    expectRejected(bound, "pointer id exceeds bound");
}

TEST(NativeDescriptorHeapSPIRV, MappedIsByteIdenticalAndMalformedInputIsTransactional)
{
    Words mapped{0x07230203, 0x10600, 0, 20, 0};
    emit(mapped, 21, {1, 32, 0});
    Words output;
    std::string error;
    ASSERT_TRUE(render::vulkan::normalizeNativeDescriptorHeapSpirv(mapped, output, error));
    EXPECT_EQ(output, mapped);
    expectRejected({0x07230203, 0x10600, 0, 10, 0, 0}, "truncated instruction");
    auto incomplete = mixedModule(); incomplete.push_back((3u << 16) | 230); incomplete.insert(incomplete.end(), {2, 99});
    expectRejected(incomplete, "incomplete instruction");
    auto invalidPhi = mixedModule(); emit(invalidPhi, 245, {7, 64, 21, 202, 21});
    expectRejected(invalidPhi, "invalid phi operands");
}

TEST(DescriptorHeapShaderABI, RequiresDeviceLiteralStridesWithoutChangingCode)
{
    Words code{0x07230203, 0x10600, 0, 32, 0};
    emit(code, 17, {5128});
    emit(code, 5115, {1, 12}); emit(code, 29, {2, 1}); emit(code, 71, {2, 6, 32});
    emit(code, 26, {3}); emit(code, 29, {4, 3}); emit(code, 71, {4, 6, 8});
    // Ordinary data arrays have their own layout and do not use heap strides.
    emit(code, 21, {5, 32, 0}); emit(code, 29, {6, 5}); emit(code, 71, {6, 6, 4});
    emit(code, 43, {5, 8, 4}); emit(code, 28, {7, 1, 8}); emit(code, 71, {7, 6, 32});
    // An ID stride on ordinary data is outside the descriptor-heap ABI.
    emit(code, 28, {9, 5, 8}); emit(code, 332, {9, 5124, 8});
    const auto original = code;
    std::string diagnostics;
    EXPECT_TRUE(render::vulkan::validateNativeDescriptorHeapStrides(code, {32, 8}, diagnostics));
    EXPECT_EQ(code, original);
    EXPECT_FALSE(render::vulkan::validateNativeDescriptorHeapStrides(code, {64, 8}, diagnostics));
    EXPECT_NE(diagnostics.find("Recompile this shader with resource/sampler strides 64/8"), std::string::npos);
    EXPECT_EQ(code, original);
    EXPECT_FALSE(render::vulkan::validateNativeDescriptorHeapStrides(code, {32, 16}, diagnostics));
    EXPECT_EQ(code, original);
}

TEST(DescriptorHeapShaderABI, RejectsLegacySizeQueriesAndIdStridesButAllowsMappedCode)
{
    Words oldSize{0x07230203, 0x10600, 0, 32, 0};
    emit(oldSize, 17, {5128}); emit(oldSize, 5115, {1, 12}); emit(oldSize, 5129, {2, 3, 1});
    std::string diagnostics;
    EXPECT_FALSE(render::vulkan::validateNativeDescriptorHeapStrides(oldSize, {32, 8}, diagnostics));
    EXPECT_NE(diagnostics.find("opaque descriptor-size"), std::string::npos);
    Words oldId{0x07230203, 0x10600, 0, 32, 0};
    emit(oldId, 17, {5128}); emit(oldId, 5115, {1, 12}); emit(oldId, 29, {2, 1});
    emit(oldId, 332, {2, 5124, 3});
    const auto original = oldId;
    EXPECT_FALSE(render::vulkan::validateNativeDescriptorHeapStrides(oldId, {32, 8}, diagnostics));
    EXPECT_NE(diagnostics.find("ArrayStride must be a literal"), std::string::npos);
    EXPECT_EQ(oldId, original);
    Words fixedId{0x07230203, 0x10600, 0, 32, 0};
    emit(fixedId, 17, {5128}); emit(fixedId, 5115, {1, 12}); emit(fixedId, 28, {2, 1, 4});
    emit(fixedId, 332, {2, 5124, 3});
    EXPECT_FALSE(render::vulkan::validateNativeDescriptorHeapStrides(fixedId, {32, 8}, diagnostics));
    Words missing{0x07230203, 0x10600, 0, 32, 0};
    emit(missing, 17, {5128}); emit(missing, 5115, {1, 12}); emit(missing, 29, {2, 1});
    EXPECT_FALSE(render::vulkan::validateNativeDescriptorHeapStrides(missing, {32, 8}, diagnostics));
    Words mapped{0x07230203, 0x10600, 0, 32, 0};
    emit(mapped, 17, {1}); emit(mapped, 21, {1, 32, 0});
    EXPECT_TRUE(render::vulkan::validateNativeDescriptorHeapStrides(mapped, {}, diagnostics));
}

void emitString(Words& words, const char* text)
{
    const size_t len = std::strlen(text) + 1;
    const size_t wordCount = (len + 3) / 4;
    for (size_t i = 0; i < wordCount; ++i) {
        uint32_t word = 0;
        for (size_t b = 0; b < 4; ++b) {
            const size_t idx = i * 4 + b;
            if (idx < len) {
                word |= static_cast<uint32_t>(static_cast<unsigned char>(text[idx])) << (b * 8);
            }
        }
        words.push_back(word);
    }
}

void emitEntryPoint(Words& words, uint32_t executionModel, uint32_t funcId,
    const char* name, std::initializer_list<uint32_t> interfaces)
{
    Words payload{executionModel, funcId};
    emitString(payload, name);
    payload.insert(payload.end(), interfaces.begin(), interfaces.end());
    words.push_back((static_cast<uint32_t>(payload.size() + 1) << 16) | 15u);
    words.insert(words.end(), payload.begin(), payload.end());
}

TEST(DescriptorHeapShaderABI, InspectsFlatNestedArrayMatrixAndPointerPushConstants)
{
    // Build a SPIR-V 1.6 module with a PushConstant block containing:
    //   offset  0: nested struct { uint32 a @0, float3 b @4 } -> 16 bytes
    //   offset 16: uint32[3] with ArrayStride=8 -> (3-1)*8 + 4 = 20 bytes (ends at 36)
    //   offset 40: float3x4 (ColMajor, MatrixStride=16) -> (4-1)*16 + 12 = 60 bytes (ends at 100)
    //   offset 104: PhysicalStorageBuffer pointer -> 8 bytes (ends at 112)
    //   offset 112: float2x3 (RowMajor, MatrixStride=16) -> (2-1)*16 + 12 = 28 bytes (ends at 140)
    Words code{0x07230203, 0x00010600, 0, 64, 0};
    emitEntryPoint(code, 5, 1, "main", {40});
    emit(code, 71, {30, 2});             // Block on outer push struct %30
    emit(code, 71, {16, 6, 8});          // ArrayStride 8 on uint32[3] %16
    emit(code, 72, {12, 0, 35, 0});      // inner.a offset 0
    emit(code, 72, {12, 1, 35, 4});      // inner.b offset 4
    emit(code, 72, {30, 0, 35, 0});      // outer.inner offset 0
    emit(code, 72, {30, 1, 35, 16});     // outer.arr offset 16
    emit(code, 72, {30, 2, 35, 40});     // outer.colMat offset 40
    emit(code, 72, {30, 2, 5});          // ColMajor
    emit(code, 72, {30, 2, 7, 16});      // MatrixStride 16
    emit(code, 72, {30, 3, 35, 104});    // outer.ptr offset 104
    emit(code, 72, {30, 4, 35, 112});    // outer.rowMat offset 112
    emit(code, 72, {30, 4, 4});          // RowMajor
    emit(code, 72, {30, 4, 7, 16});      // MatrixStride 16

    emit(code, 21, {10, 32, 0});         // %10 = uint32
    emit(code, 22, {11, 32});            // %11 = float32
    emit(code, 23, {13, 11, 3});         // %13 = float3
    emit(code, 23, {14, 11, 2});         // %14 = float2
    emit(code, 30, {12, 10, 13});        // %12 = inner struct (16 B)
    emit(code, 43, {10, 15, 3});         // %15 = uint32(3)
    emit(code, 28, {16, 10, 15});        // %16 = uint32[3]
    emit(code, 24, {17, 13, 4});         // %17 = mat4x3 (4 cols of float3)
    emit(code, 24, {18, 14, 3});         // %18 = mat3x2 (3 cols of float2, RowMajor => 2 rows of 3)
    emit(code, 32, {19, 5349, 10});      // %19 = PhysicalStorageBuffer ptr to uint32 (8 B)
    emit(code, 30, {30, 12, 16, 17, 19, 18}); // %30 = outer PushConstant struct
    emit(code, 32, {31, 9, 30});         // %31 = PushConstant ptr to %30
    emit(code, 59, {31, 40, 9});         // %40 = OpVariable PushConstant

    uint32_t required = 0;
    std::string diagnostics;
    ASSERT_TRUE(render::vulkan::inspectSpirvPushConstantSize(code, "main", required, diagnostics)) << diagnostics;
    EXPECT_EQ(required, 140u);
    EXPECT_TRUE(render::vulkan::validateBindlessPushDataSize(code, "main", 140u, diagnostics)) << diagnostics;
    EXPECT_TRUE(render::vulkan::validateBindlessPushDataSize(code, "main", 144u, diagnostics)) << diagnostics;
    EXPECT_FALSE(render::vulkan::validateBindlessPushDataSize(code, "main", 136u, diagnostics));
    EXPECT_NE(diagnostics.find("140"), std::string::npos) << diagnostics;
    EXPECT_NE(diagnostics.find("136"), std::string::npos) << diagnostics;
    EXPECT_FALSE(render::vulkan::validateBindlessPushDataSize(code, "main", 0u, diagnostics));
}

TEST(DescriptorHeapShaderABI, FiltersPushConstantsByEntryPointInSpirv14PlusAndAllowsSpirv13)
{
    Words code{0x07230203, 0x00010600, 0, 64, 0};
    emitEntryPoint(code, 5, 1, "smallMain", {40});
    emitEntryPoint(code, 5, 2, "largeMain", {41});
    emitEntryPoint(code, 5, 3, "emptyMain", {});
    emit(code, 71, {20, 2});             // Block on %20 (16 B)
    emit(code, 72, {20, 0, 35, 0});
    emit(code, 72, {20, 1, 35, 12});
    emit(code, 71, {21, 2});             // Block on %21 (128 B, stale binary scenario)
    emit(code, 72, {21, 0, 35, 124});
    emit(code, 21, {10, 32, 0});
    emit(code, 30, {20, 10, 10});
    emit(code, 30, {21, 10});
    emit(code, 32, {30, 9, 20});
    emit(code, 32, {31, 9, 21});
    emit(code, 59, {30, 40, 9});
    emit(code, 59, {31, 41, 9});

    uint32_t required = 0;
    std::string diagnostics;
    ASSERT_TRUE(render::vulkan::inspectSpirvPushConstantSize(code, "smallMain", required, diagnostics)) << diagnostics;
    EXPECT_EQ(required, 16u);
    ASSERT_TRUE(render::vulkan::inspectSpirvPushConstantSize(code, "largeMain", required, diagnostics)) << diagnostics;
    EXPECT_EQ(required, 128u);
    ASSERT_TRUE(render::vulkan::inspectSpirvPushConstantSize(code, "emptyMain", required, diagnostics)) << diagnostics;
    EXPECT_EQ(required, 0u);
    EXPECT_FALSE(render::vulkan::inspectSpirvPushConstantSize(code, "missingMain", required, diagnostics));

    // Stale host declaring 112 B must be rejected on largeMain (128 B) yet accepted on smallMain (16 B).
    EXPECT_FALSE(render::vulkan::validateBindlessPushDataSize(code, "largeMain", 112u, diagnostics));
    EXPECT_TRUE(render::vulkan::validateBindlessPushDataSize(code, "smallMain", 16u, diagnostics));

    // SPIR-V 1.3 OpEntryPoint omits PushConstant variables from its interface list:
    // inspector must still inspect module-level PushConstant blocks.
    Words spv13{0x07230203, 0x00010300, 0, 64, 0};
    emitEntryPoint(spv13, 5, 1, "main", {});
    emit(spv13, 71, {20, 2});
    emit(spv13, 72, {20, 0, 35, 28});
    emit(spv13, 21, {10, 32, 0});
    emit(spv13, 30, {20, 10});
    emit(spv13, 32, {30, 9, 20});
    emit(spv13, 59, {30, 40, 9});
    ASSERT_TRUE(render::vulkan::inspectSpirvPushConstantSize(spv13, "main", required, diagnostics)) << diagnostics;
    EXPECT_EQ(required, 32u);
}

TEST(DescriptorHeapShaderABI, RejectsMalformedOrUnsupportedPushConstantLayouts)
{
    uint32_t required = 0;
    std::string diagnostics;

    // Missing Block decoration
    {
        Words code{0x07230203, 0x00010600, 0, 32, 0};
        emit(code, 72, {20, 0, 35, 0});
        emit(code, 21, {10, 32, 0}); emit(code, 30, {20, 10});
        emit(code, 32, {21, 9, 20}); emit(code, 59, {21, 22, 9});
        EXPECT_FALSE(render::vulkan::inspectSpirvPushConstantSize(code, nullptr, required, diagnostics));
        EXPECT_NE(diagnostics.find("Block"), std::string::npos) << diagnostics;
    }
    // Missing member Offset
    {
        Words code{0x07230203, 0x00010600, 0, 32, 0};
        emit(code, 71, {20, 2});
        emit(code, 21, {10, 32, 0}); emit(code, 30, {20, 10});
        emit(code, 32, {21, 9, 20}); emit(code, 59, {21, 22, 9});
        EXPECT_FALSE(render::vulkan::inspectSpirvPushConstantSize(code, nullptr, required, diagnostics));
        EXPECT_NE(diagnostics.find("Offset"), std::string::npos) << diagnostics;
    }
    // Missing ArrayStride
    {
        Words code{0x07230203, 0x00010600, 0, 32, 0};
        emit(code, 71, {20, 2}); emit(code, 72, {20, 0, 35, 0});
        emit(code, 21, {10, 32, 0}); emit(code, 43, {10, 11, 4});
        emit(code, 28, {12, 10, 11}); emit(code, 30, {20, 12});
        emit(code, 32, {21, 9, 20}); emit(code, 59, {21, 22, 9});
        EXPECT_FALSE(render::vulkan::inspectSpirvPushConstantSize(code, nullptr, required, diagnostics));
        EXPECT_NE(diagnostics.find("ArrayStride"), std::string::npos) << diagnostics;
    }
    // Specialization-constant array length
    {
        Words code{0x07230203, 0x00010600, 0, 32, 0};
        emit(code, 71, {20, 2}); emit(code, 71, {12, 6, 4}); emit(code, 72, {20, 0, 35, 0});
        emit(code, 21, {10, 32, 0}); emit(code, 50, {10, 11, 4});
        emit(code, 28, {12, 10, 11}); emit(code, 30, {20, 12});
        emit(code, 32, {21, 9, 20}); emit(code, 59, {21, 22, 9});
        EXPECT_FALSE(render::vulkan::inspectSpirvPushConstantSize(code, nullptr, required, diagnostics));
        EXPECT_NE(diagnostics.find("specialization-constant"), std::string::npos) << diagnostics;
    }
    // Untyped PushConstant variable
    {
        Words code{0x07230203, 0x00010600, 0, 32, 0};
        emit(code, 4418, {10, 11, 9});
        EXPECT_FALSE(render::vulkan::inspectSpirvPushConstantSize(code, nullptr, required, diagnostics));
        EXPECT_NE(diagnostics.find("untyped PushConstant"), std::string::npos) << diagnostics;
    }
    // Cyclic struct
    {
        Words code{0x07230203, 0x00010600, 0, 32, 0};
        emit(code, 71, {20, 2}); emit(code, 72, {20, 0, 35, 0});
        emit(code, 30, {20, 20}); emit(code, 32, {21, 9, 20}); emit(code, 59, {21, 22, 9});
        EXPECT_FALSE(render::vulkan::inspectSpirvPushConstantSize(code, nullptr, required, diagnostics));
        EXPECT_NE(diagnostics.find("cyclic"), std::string::npos) << diagnostics;
    }
}

} // namespace
} // namespace metallic::tests
