#language slang 2026
module VisibilityBufferDebug;

import Core;
import Material;
import MaterialProgram;
import OpenPBRMaterialParameters;
import Lighting;
import ScenePathTypes;
import ScenePathMath;
import SceneSurface;
import TerrainVirtualTexture;
import OpenPBR;
import OpenPBRClosure;
import OpenPBRSurface;
import SceneSurfaceMaterial;
#if METALLIC_CUSTOM_MATERIALS
import SlabClosure;
#endif
import GPUDriven;
import VisibilityBufferViewCommon;
import VisibilityBufferSurfaceDecode;
using Metallic;
using Metallic.Material;
using Metallic.Lighting;
using Metallic.SceneSurface;
using Metallic.ScenePath;
using Metallic.OpenPBR;
using Metallic.SceneOpenPBR;
using Metallic.GPUDriven;
using Metallic.VisibilityView;
using Metallic.VisibilitySurface;

#ifndef METALLIC_DEFERRED_LUMEN_RECEIVERS
#define METALLIC_DEFERRED_LUMEN_RECEIVERS 0
#endif
#ifndef METALLIC_DEFERRED_LUMEN_AO_ALBEDO
#define METALLIC_DEFERRED_LUMEN_AO_ALBEDO 0
#endif
#ifndef METALLIC_DEFERRED_LUMEN_SPECULAR
#define METALLIC_DEFERRED_LUMEN_SPECULAR 0
#endif
#ifndef METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION
#define METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION 0
#endif

#define gDebugVisibilityDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneVisibilityDepthOffset))
#define gDebugUpscalerMotion resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float2>>>(kSceneUpscalerMotionOffset))
#define gDebugUpscalerDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float>>>(kSceneUpscalerDepthOffset))

public struct DebugOpenPBRContext : IOpenPBRContext
{
#if METALLIC_CUSTOM_MATERIALS
    public static const bool kEnableSheenAndCoat = true;
#else
    public static const bool kEnableSheenAndCoat = false;
#endif
    public static const bool kEnableDispersion = false;
    public static const bool kEnableThinFilm = false;
    public static const bool kEnableSampling = false;
    public static bool enableSheenAndCoat() { return kEnableSheenAndCoat; }
    public static bool enableDispersion() { return false; }
    public static bool enableTranslucency() { return true; }
    public static bool enableMetallic() { return true; }
    public float4 sample2D(int id, float2 uv) { return sampleOpenPBRLut2D(id, uv); }
    public float4 sample3D(int id, float3 uvw) { return sampleOpenPBRLut3D(id, uvw); }
};

public struct DebugOpenPBRMaterialSource : IOpenPBRMaterialSource
{
    public typealias Sampler = MaterialTextureSampler;
    public Sampler makeSampler(ScenePathTracePush push, float isotropicLod0, bool deterministicMip0, uint seed)
    {
        return makeDeterministicMaterialTextureSamplerResolved(push, isotropicLod0, deterministicMip0);
    }
    public bool hasTextures(Sampler sampler) { return sampler.hasTextures(); }
    public typealias Context = DebugOpenPBRContext;
    public Context context() { return DebugOpenPBRContext(); }
    public OpenPBRMaterialParameters loadParameters(MaterialInstanceRef instance)
    {
        return loadSceneOpenPBRMaterial(instance.parameterOffset / kSceneMaterialRecordBytes);
    }
    public ByteAddressBuffer terrainBindingBuffer() { return sceneMaterialBuffer(); }
    public bool trySampleTexture(MaterialTextureInfo textureInfo, float2 uv,
        inout Sampler sampler, inout float4 value)
    {
        return sampler.trySample(textureInfo, uv, value);
    }
    public void sampleTerrainWeightPair(MaterialTextureInfo first, MaterialTextureInfo second, float2 uv,
        MaterialTextureSampler sampler, out float4 firstWeights, out float4 secondWeights)
    {
        loadPairedTerrainWeights(first, second, uv, sampler, firstWeights, secondWeights);
    }
};

float3 evaluateDebugProgram<TProgram : ISceneSurfaceMaterialProgram>(inout Material<TProgram> program, Ray ray, HitInfo hit,
    float2 rayPixel, ScenePathTracePush push, ViewCameraConstants camera)
{
    let evaluated = program.evaluate(sceneSurfaceMaterialContextForRay(hit,
        propagateRayCone(primaryRayConeFromPixel(rayPixel, camera), hit.t), ray.direction, false),
        sceneMaterialInstanceRef(hit.materialIndex));
    float3 authoredNormal = hit.normal;
    program.program.applyEvaluatedFrame(hit);
    float4 normalSample = program.program.sampledNormal();
    SceneSurfaceSummary summary = program.program.surfaceSummary();
    return openPbrPrimaryDebugColor(push, hit, authoredNormal, normalSample, summary, ray.direction);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void visibilityBufferDebugMain(uint3 dispatchId : SV_DispatchThreadID)
{
    ScenePathTracePush push = getConstants<ScenePathTracePush>();
    uint2 pixel = dispatchId.xy;
    if (pixel.x >= push.width || pixel.y >= push.height) { return; }

    ViewConstants view = sceneView();
    CameraRayBasis basis = makeCameraRayBasis(view.current);
    float2 samplePixel = float2(pixel) + 0.5;
    float2 rayPixel = samplePixel + view.jitter.xy;
    Ray ray = cameraRayFromPixel(basis, rayPixel);

    HitInfo hit;
    float3 previousPosition = 0.0f;
    bool hasSurface = reconstructVisibilitySurface(pixel, ray, push, hit, previousPosition);

    if ((push.deferredSettings & kScenePathTraceExportUpscalerGuides) != 0u) {
        float deviceDepth = gDebugVisibilityDepth.Load(int3(pixel, 0));
        gDebugUpscalerDepth[pixel] = 1.0 - deviceDepth;
        gDebugUpscalerMotion[pixel] = hasSurface ? motionVectorToPrevious(hit.position, samplePixel, view)
            : skyMotionVectorToPrevious(ray.direction, samplePixel, view);
    }

    float3 color = float3(0.0);
    if (hasSurface) {
        push = withTextureFeedbackSampling(push, pixel);
        uint seed = hash(pixel.x + pixel.y * push.width);
        RayCone cone = propagateRayCone(primaryRayConeFromPixel(rayPixel, view.current), hit.t);
        bool evaluatedCustom = false;
#if METALLIC_CUSTOM_MATERIALS
        uint family = sceneSurfaceMaterialFamily(hit.materialIndex, 0u);
        if (family == 1u) {
            var program = makeSceneSlabMaterialProgram<SceneSingleSlabModel>(hit.rayConeLodConstant, push, cone, ray.direction, seed, true, false, 0u);
            color = evaluateDebugProgram(program, ray, hit, rayPixel, push, view.current);
            evaluatedCustom = true;
        } else if (family == 2u) {
            var program = makeSceneSlabMaterialProgram<SceneDualSlabModel>(hit.rayConeLodConstant, push, cone, ray.direction, seed, true, false, 0u);
            color = evaluateDebugProgram(program, ray, hit, rayPixel, push, view.current);
            evaluatedCustom = true;
        }
#endif
        if (!evaluatedCustom) {
            Material<OpenPBRMaterialProgram<DebugOpenPBRMaterialSource>> program = {};
            program.program.rayConeLodConstant = hit.rayConeLodConstant;
            program.program.push = push;
            program.program.rayCone = cone;
            program.program.rayDirection = ray.direction;
            program.program.seed = seed;
            program.program.faceForwardNormal = true;
            program.program.applyDebugNormalOverrides = false;
            program.program.fixedMetalness = -1;
            program.program.opaquePrimary = false;
            program.program.rasterPixel = pixel;
#if METALLIC_TERRAIN_VT && METALLIC_REALTIME_DEFERRED
            float projectionDepth = basis.isOrthographic ? 1.0f : hit.t * dot(ray.direction, basis.forward);
            float2 pixelScale = float2(2.0f, -2.0f) * basis.invResolution * projectionDepth;
            program.program.terrainVTProjection.stepX = basis.rightHalfFov * pixelScale.x;
            program.program.terrainVTProjection.stepY = basis.upHalfFov * pixelScale.y;
#endif
            program.program.rasterSourceMaterial = hit.materialIndex;
            color = evaluateDebugProgram(program, ray, hit, rayPixel, push, view.current);
        }
    }

#if METALLIC_DEFERRED_LUMEN_RECEIVERS
    let resources = getSceneResourceParameters();
    resolveUniform(resources.positionCurrent)[pixel] = 0.0f;
    resolveUniform(resources.normalCurrent)[pixel] = 0.0f;
    resolveUniform(resources.baseColorMetalness)[pixel] = 0.0f;
#if METALLIC_DEFERRED_LUMEN_AO_ALBEDO
    resolveUniform(resources.noisyDiffuse)[pixel] = 0.0f;
#endif
#if METALLIC_DEFERRED_LUMEN_SPECULAR
    resolveUniform(resources.noisySpecular)[pixel] = 0.0f;
#endif
#if METALLIC_DEFERRED_LUMEN_PREVIOUS_POSITION
    resolveUniform(resources.positionPrevious)[pixel] = 0.0f;
#endif
#endif

    sceneOutput()[pixel] = float4(max(color, float3(0.0)), 1.0);
}
