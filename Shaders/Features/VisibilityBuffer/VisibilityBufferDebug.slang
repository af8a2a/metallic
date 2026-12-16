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

#define gDebugVisibilityDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<Texture2D<float>>>(kSceneVisibilityDepthOffset))
#define gDebugUpscalerMotion resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float2>>>(kSceneUpscalerMotionOffset))
#define gDebugUpscalerDepth resolveUniform(getSceneResourceParameterField<ResourceHandle<RWTexture2D<float>>>(kSceneUpscalerDepthOffset))

public struct DebugOpenPBRContext : IOpenPBRContext
{
#if (defined(METALLIC_OPENPBR_CUSTOM_LAYERS) && METALLIC_OPENPBR_CUSTOM_LAYERS) || (!defined(METALLIC_OPENPBR_CUSTOM_LAYERS) && METALLIC_CUSTOM_MATERIALS)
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
    RayCone cone, ScenePathTracePush push)
{
    let evaluated = program.evaluate(sceneSurfaceMaterialContextForRay(hit, cone, ray.direction, false),
        sceneMaterialInstanceRef(hit.materialIndex));
    float3 authoredNormal = hit.normal;
    program.program.applyEvaluatedFrame(hit);
    return openPbrPrimaryDebugColor(push, hit, authoredNormal, program.program.sampledNormal(),
        program.program.surfaceSummary(), ray.direction);
}

[shader("compute")]
[numthreads(8, 8, 1)]
void visibilityBufferDebugMain(uint3 dispatchId : SV_DispatchThreadID)
{
    ScenePathTracePush push = getConstants<ScenePathTracePush>();
    uint2 pixel = dispatchId.xy;
    if (pixel.x >= push.width || pixel.y >= push.height) { return; }

    ViewConstants view = sceneView();
    CameraRayBasis basis = makeCameraRayBasis(view);
    float2 samplePixel = float2(pixel) + 0.5;
    float2 rayPixel = samplePixel + view.jitter.xy;
    Ray ray = cameraRayFromPixel(basis, rayPixel);

    HitInfo hit;
    float3 previousPosition = 0.0f;
    bool isAlphaBlend = false;
    bool hasSurface = reconstructVisibilitySurface(pixel, ray, push, hit, previousPosition, isAlphaBlend);

    if ((push.deferredSettings & kScenePathTraceExportUpscalerGuides) != 0u) {
        float deviceDepth = gDebugVisibilityDepth.Load(int3(pixel, 0));
        gDebugUpscalerDepth[pixel] = 1.0 - deviceDepth;
        gDebugUpscalerMotion[pixel] = hasSurface ? motionVectorToPrevious(hit.position, samplePixel, view)
            : skyMotionVectorToPrevious(ray.direction, samplePixel, view);
    }
#if METALLIC_REALTIME_DEFERRED
    {
        let alphaBlendMaskHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<float>>>(kSceneUpscalerAlphaBlendMaskOffset);
        if (alphaBlendMaskHandle.index != 0xffffffffu) {
            resolveUniform(alphaBlendMaskHandle)[pixel] = (hasSurface && isAlphaBlend) ? 1.0f : 0.0f;
        }
        let toonMaskHandle = getResourceParameterField<SceneRealtimeResourceParameters, ResourceHandle<RWTexture2D<uint>>>(kSceneToonSurfaceMaskOffset);
        if (toonMaskHandle.index != 0xffffffffu) {
            uint packedToonMask = hasSurface ? (sceneMaterials()[hit.materialIndex].terrainLayerBinding.z & 0xffu) : 0u;
            resolveUniform(toonMaskHandle)[pixel] = packedToonMask;
        }
    }
#endif

    float3 color = float3(0.0);
    if (hasSurface) {
        push = withTextureFeedbackSampling(push, pixel);
        uint seed = hash(pixel.x + pixel.y * push.width);
        RayCone cone = propagateRayCone(primaryRayConeFromPixel(rayPixel, view), hit.t);
        bool evaluatedCustom = false;
#if METALLIC_CUSTOM_MATERIALS
        uint family = sceneSurfaceMaterialFamily(hit.materialIndex, 0u);
        if (family == 1u) {
            var program = makeSceneSlabMaterialProgram<SceneSingleSlabModel>(hit.rayConeLodConstant, push, cone, ray.direction, seed, true, false, 0u);
            color = evaluateDebugProgram(program, ray, hit, cone, push);
            evaluatedCustom = true;
        } else if (family == 2u) {
            var program = makeSceneSlabMaterialProgram<SceneDualSlabModel>(hit.rayConeLodConstant, push, cone, ray.direction, seed, true, false, 0u);
            color = evaluateDebugProgram(program, ray, hit, cone, push);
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
            color = evaluateDebugProgram(program, ray, hit, cone, push);
        }
    }

    clearDeferredLumenReceivers(pixel);
    sceneOutput()[pixel] = float4(max(color, float3(0.0)), 1.0);
}
