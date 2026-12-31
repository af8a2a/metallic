#pragma once
#ifdef __cplusplus
#include "Runtime/Render/Core/GroomRayTracingParameters.h"
#include "Runtime/Render/Core/ResourceRegistry.h"
#include "Runtime/Render/Core/StrandParameters.h"
#include <cstddef>
#include <cstdint>
namespace metallic::render {
#define STRAND_TR_FLOAT4(name) float name[4]{}
#define STRAND_TR_UINT4(name) uint32_t name[4]{}
using StrandTrUInt = uint32_t;
using StrandTrUInt64 = uint64_t;
using StrandTrHotBuf = GPUBufferSpan;
using StrandTrMatBuf = GPUBufferSpan;
using StrandTrFrameBuf = GPUBufferSpan;
using StrandTrRecordBuf = GPUBufferSpan;
using StrandTrUIntBuf = GPUBufferSpan;
using StrandTrUInt4Buf = GPUBufferSpan;
using StrandTrFloat4Buf = GPUBufferSpan;
using StrandTrSampleRWBuf = GPUBufferSpan;
using StrandTrUIntRWBuf = GPUBufferSpan;
using StrandTrSampleBuf = GPUBufferSpan;
using StrandTrRawReadBuf = GPUResourceHandle<ResourceViewKind::RawBuffer>;
using StrandTrRawWriteBuf = GPUResourceHandle<ResourceViewKind::RawBuffer>;
using StrandTrCountsTex = GPUResourceHandle<ResourceViewKind::StorageImage>;
using StrandTrSampled2D = GPUResourceHandle<ResourceViewKind::SampledImage>;
using StrandTrSampledDepth = GPUResourceHandle<ResourceViewKind::SampledImage>;
using StrandTrSampledArray = GPUResourceHandle<ResourceViewKind::SampledImage>;
using StrandTrSampled3D = GPUResourceHandle<ResourceViewKind::SampledImage>;
using StrandTrSampler = GPUSamplerHandle;
#else
import ShaderCore;
import Material;
using Metallic;
using Metallic.Material;
namespace Metallic {
#define STRAND_TR_FLOAT4(name) float4 name
#define STRAND_TR_UINT4(name) uint4 name
typealias StrandTrUInt = uint;
typealias StrandTrUInt64 = uint64_t;
typealias StrandTrHotBuf = BufferSpan<StrandSegmentHot>;
typealias StrandTrMatBuf = BufferSpan<SceneMaterialData>;
typealias StrandTrFrameBuf = BufferSpan<StrandFrame>;
typealias StrandTrRecordBuf = BufferSpan<StrandVisibilityRecord>;
typealias StrandTrUIntBuf = BufferSpan<uint>;
typealias StrandTrUInt4Buf = BufferSpan<uint4>;
typealias StrandTrFloat4Buf = BufferSpan<float4>;
typealias StrandTrSampleRWBuf = RWBufferSpan<HairTrainSample>;
typealias StrandTrUIntRWBuf = RWBufferSpan<uint>;
typealias StrandTrSampleBuf = BufferSpan<HairTrainSample>;
typealias StrandTrRawReadBuf = ResourceHandle<ByteAddressBuffer>;
typealias StrandTrRawWriteBuf = ResourceHandle<RWByteAddressBuffer>;
typealias StrandTrCountsTex = ResourceHandle<RWTexture2D<uint4>>;
typealias StrandTrSampled2D = ResourceHandle<Texture2D<float4>>;
typealias StrandTrSampledDepth = ResourceHandle<Texture2D<float>>;
typealias StrandTrSampledArray = ResourceHandle<Texture2DArray<float4>>;
typealias StrandTrSampled3D = ResourceHandle<Texture3D<float4>>;
typealias StrandTrSampler = SamplerHandle;
#endif

static const StrandTrUInt kStrandTrainReplaySlots = 8u;

// Pass A flags in ptCounts.w
static const StrandTrUInt kStrandPtTrainFlagUseHwLss = 1u << 0u;
static const StrandTrUInt kStrandPtTrainFlagHasEnvRadiance = 1u << 1u;
static const StrandTrUInt kStrandPtTrainFlagUseLssShadow = 1u << 2u;
static const StrandTrUInt kStrandPtTrainFlagEmitSecondary = 1u << 3u;
static const StrandTrUInt kStrandPtTrainFlagHasDom = 1u << 4u;
static const StrandTrUInt kStrandPtTrainFlagHasOpaqueDom = 1u << 5u;
static const StrandTrUInt kStrandPtTrainFlagHasOptContext = 1u << 6u;
static const StrandTrUInt kStrandPtTrainFlagHasVolumeMask = 1u << 7u;
static const StrandTrUInt kStrandPtTrainFlagHasEnvIBL = 1u << 8u;
static const StrandTrUInt kStrandPtTrainFlagHasEnvPrefilteredTex = 1u << 9u;
static const StrandTrUInt kStrandPtTrainFlagEnableRimNeural = 1u << 10u;
static const StrandTrUInt kStrandPtTrainFlagHasLssAuxRim = 1u << 11u;
static const StrandTrUInt kStrandPtTrainFlagHasLssAuxSun = 1u << 12u;

// Exact 128-byte aligned GPU online training sample (shared by Pass A & Pass B)
#ifdef __cplusplus
struct alignas(16) HairTrainSample
#else
struct HairTrainSample
#endif
{
    STRAND_TR_UINT4(featHalf0);   // [  0.. 15] 8x FP16: Schema v4.2 features[0..7]
    STRAND_TR_UINT4(featHalf1);   // [ 16.. 31] 8x FP16: Schema v4.2 features[8..15]
    STRAND_TR_UINT4(envHalf0);    // [ 32.. 47] half2: (eUpper.rg), (eUpper.b, eLower.r), (eLower.gb), (eSpec.rg)
    STRAND_TR_UINT4(envHalf1);    // [ 48.. 63] half2: (eSpec.b, eBack.r), (eBack.gb), (0, 0), (0, 0)
    STRAND_TR_FLOAT4(keyRadWBack);// [ 64.. 79] xyz = effKeyRad (kind=0) or rim/sunRad (kind=1), w = wBack
    STRAND_TR_FLOAT4(gtKeyMsKind);// [ 80.. 95] xyz = gtKeyMs (kind=0) or gtRim/gtSunMs (kind=1), w = sampleKind (0|1)
    STRAND_TR_FLOAT4(gtEnvTotal); // [ 96..111] xyz = gtEnvTotal (bounces >= 0 residual env), w = sampleWeight (1.0)
    STRAND_TR_FLOAT4(metaPad);    // [112..127] (px, py, rootToTip, 0)
};

#ifdef __cplusplus
struct alignas(16) StrandNeuralPtSampleParams
#else
struct StrandNeuralPtSampleParams
#endif
{
    StrandTrHotBuf segmentsHot;               // [  0.. 11]
    StrandTrMatBuf materials;                 // [ 12.. 23]
    StrandTrFrameBuf frame;                   // [ 24.. 35]
    StrandTrRecordBuf records;                // [ 36.. 47]
    StrandTrUIntBuf domDepth;                 // [ 48.. 59]
    StrandTrUInt4Buf domOpacity;              // [ 60.. 71]
    StrandTrFloat4Buf envIrradianceSH;        // [ 72.. 83]
    StrandTrFloat4Buf envPrefiltered;         // [ 84.. 95]
    StrandTrSampleRWBuf outSamples;           // [ 96..107]
    StrandTrUIntRWBuf outCounter;             // [108..119]
    StrandTrUInt64 sceneTlas;                 // [120..127]
    StrandTrCountsTex counts;                 // [128..131]
    StrandTrSampledArray lssKeyTex;           // [132..135]
    StrandTrSampledArray lssAuxTex;           // [136..139]
    StrandTrSampledDepth opaqueDomDepth;      // [140..143]
    StrandTrSampled3D opticalContextLut;      // [144..147]
    StrandTrSampled3D opticalVolumeMask;      // [148..151]
    StrandTrSampled2D envRadiance;            // [152..155]
    StrandTrSampledArray envPrefilteredTex;   // [156..159]
    StrandTrSampler linearSampler;            // [160..163]
    StrandTrSampler envSampler;               // [164..167]
    StrandTrSampler envPrefilteredSampler;    // [168..171]
    StrandTrUInt pad0;                        // [172..175]
    STRAND_TR_FLOAT4(keyDirFlag);             // [176..191] xyz=wiKey, w=hasKey
    STRAND_TR_FLOAT4(keyRad);                 // [192..207] xyz=effKeyRad, w=0
    STRAND_TR_FLOAT4(rimDirFlag);             // [208..223] xyz=wiRim, w=hasRim
    STRAND_TR_FLOAT4(rimRad);                 // [224..239] xyz=rimRad, w=0
    STRAND_TR_FLOAT4(sunDirPeak);             // [240..255] xyz=wiSun, w=hasSunPeak
    STRAND_TR_FLOAT4(sunRadCap);              // [256..271] xyz=sunRad, w=hdriPeakCap
    STRAND_TR_FLOAT4(envParams);              // [272..287] x=envIntensity, y=envRotRad, z=envSpecScale, w=envMultiScatterScale
    STRAND_TR_FLOAT4(shadingParams);          // [288..303] x=shadowDensity, y=domTauScale, z=contextDensityScale, w=opaqueHeadShadow
    STRAND_TR_FLOAT4(miscParams);             // [304..319] x=opaqueShadowBias, y=strandVariation, z=ambientTopLum, w=ambientBottomLum
    STRAND_TR_UINT4(ptCounts);                // [320..335] x=targetSamples, y=sampleCapacity, z=maxBounces, w=flags
    STRAND_TR_UINT4(ptMeta);                  // [336..351] x=frameSeed, y=writeSlot, z=schemaVersion, w=materialCount
};

#ifdef __cplusplus
struct alignas(16) StrandNeuralTrainParams
#else
struct StrandNeuralTrainParams
#endif
{
    StrandTrSampleBuf samples;                // [  0.. 11]
    StrandTrUIntRWBuf trainCounter;           // [ 12.. 23]
    StrandTrRawReadBuf baseWeightsFp32;       // [ 24.. 27]
    StrandTrRawReadBuf gradsRowMajorFp32;     // [ 28.. 31]
    StrandTrRawWriteBuf masterWeightsFp32;    // [ 32.. 35]
    StrandTrRawWriteBuf adamM;                // [ 36.. 39]
    StrandTrRawWriteBuf adamV;                // [ 40.. 43]
    StrandTrRawWriteBuf gradsTrainOptFp32;    // [ 44.. 47]
    StrandTrRawWriteBuf weightsTrainOptFp16;  // [ 48.. 51]
    StrandTrRawWriteBuf weightsInferOptFp16;  // [ 52.. 55]
    StrandTrRawReadBuf weightsTrainOptRead;   // [ 56.. 59]
    StrandTrUInt pad0;                        // [ 60.. 63]
    STRAND_TR_UINT4(trainWeightOffsets0);     // [ 64.. 79]
    STRAND_TR_UINT4(trainWeightOffsets1);     // [ 80.. 95]
    STRAND_TR_UINT4(trainBiasOffsets0);       // [ 96..111]
    STRAND_TR_UINT4(trainBiasOffsets1);       // [112..127]
    STRAND_TR_UINT4(gradWeightOffsets0);      // [128..143]
    STRAND_TR_UINT4(gradWeightOffsets1);      // [144..159]
    STRAND_TR_UINT4(gradBiasOffsets0);        // [160..175]
    STRAND_TR_UINT4(gradBiasOffsets1);        // [176..191]
    STRAND_TR_UINT4(inferBiasOffsets0);       // [192..207]
    STRAND_TR_UINT4(inferBiasOffsets1);       // [208..223]
    STRAND_TR_UINT4(rowWeightOffsets0);       // [224..239]
    STRAND_TR_UINT4(rowWeightOffsets1);       // [240..255]
    STRAND_TR_UINT4(rowBiasOffsets0);         // [256..271]
    STRAND_TR_UINT4(rowBiasOffsets1);         // [272..287]
    STRAND_TR_FLOAT4(decodeParams);           // [288..303] x=logitMin, y=logitMax, z=expShift, w=wfCap
    STRAND_TR_FLOAT4(hyperParams);            // [304..319] x=lossScale, y=lrBase, z=lambdaAnchor, w=lrMin
    STRAND_TR_UINT4(counts);                  // [320..335] x=slotStride, y=lrStepIndex, z=gradWeightRegionUints, w=layerCount
    STRAND_TR_UINT4(layerDims);               // [336..351] x=inputDim(16), y=hiddenDim, z=outputDim(8), w=totalWeightCount
    STRAND_TR_UINT4(replayParams);            // [352..367] x=liveSlot, y=replaySlot, z=adamMStep, w=adamVStep
    STRAND_TR_FLOAT4(adaptParams);            // [368..383] x=liveWeight, y=replayWeight, z=mDecay, w=vDecay
};

#ifdef __cplusplus
inline constexpr uint64_t kStrandNeuralPtSampleABI = 0x5354525450543031ull; // "STRTPT01"
inline constexpr uint64_t kStrandNeuralTrainABI = 0x53545254524e3031ull;    // "STRTRN01"
static_assert(sizeof(HairTrainSample) == 128);
static_assert(sizeof(StrandNeuralPtSampleParams) == 352 &&
    offsetof(StrandNeuralPtSampleParams, outCounter) == 108 &&
    offsetof(StrandNeuralPtSampleParams, sceneTlas) == 120 &&
    offsetof(StrandNeuralPtSampleParams, counts) == 128 &&
    offsetof(StrandNeuralPtSampleParams, keyDirFlag) == 176 &&
    offsetof(StrandNeuralPtSampleParams, ptMeta) == 336);
static_assert(sizeof(StrandNeuralTrainParams) == 384 &&
    offsetof(StrandNeuralTrainParams, trainCounter) == 12 &&
    offsetof(StrandNeuralTrainParams, baseWeightsFp32) == 24 &&
    offsetof(StrandNeuralTrainParams, weightsTrainOptRead) == 56 &&
    offsetof(StrandNeuralTrainParams, trainWeightOffsets0) == 64 &&
    offsetof(StrandNeuralTrainParams, adaptParams) == 368);
#endif
#undef STRAND_TR_FLOAT4
#undef STRAND_TR_UINT4
} // namespace metallic::render (C++) / Metallic (Slang)
