implementing SceneSurface;

import AlphaCoverage;
import Core;
import Material;
import MaterialProgram;
import MaterialTextureDecode;
import MaterialValueTextureSampling;
import OpenPBRMaterialParameters;
import RayMaterialExecution;
import ScenePathTypes;
import ScenePathMath;
import StreamTextureSampling;

namespace Metallic.SceneSurface
{
using Metallic;
using Metallic.Material;
using Metallic.ScenePath;

public SurfaceMaterialContext sceneSurfaceMaterialContextForRay(HitInfo hit, RayCone rayCone, float3 rayDirection,
    bool resolveFootprint = true)
{
    SurfaceMaterialContext context = sceneSurfaceMaterialContext(hit, (TextureFootprint)0);
    if (resolveFootprint) {
        context.setTextureFootprint(resolveRayConeTextureFootprint(hit, rayCone, rayDirection, context.textureFootprint()));
    }
    return context;
}

public RayMaterialWork sceneRayMaterialWork(HitInfo hit, RayCone cone, float3 direction, uint seed, uint bounce,
    bool resolveFootprint = true)
{
    RayMaterialWork work = (RayMaterialWork)0;
    // Scene surface programs may defer footprint preparation until material evaluation.
    work.surface = sceneSurfaceMaterialContextForRay(hit, cone, direction, resolveFootprint);
    work.woWS = safeNormalize(-direction, hit.normal);
    work.instance = sceneMaterialInstanceRef(hit.materialIndex);
    work.seed = seed;
    work.bounce = bounce;
    return work;
}

public float loadMaterialAlphaCoverage(MaterialTextureInfo textureInfo, float2 uv, ScenePathTracePush push)
{
    if (!hasMaterialTexture(textureInfo, push)) { return 1.0; }
    if (push.textureFeedbackEnabled != 0u) {
        requestStreamTextureMip0(sceneTextureSamplingMetadata(), sceneTextureDemandMip(), sceneTextureDemandHits(), textureInfo.textureIndex);
    }
    return sampleAlphaCoverage(sceneMaterialTexture(textureInfo.textureIndex), transformMaterialUv(textureInfo, uv), uint(ceil(materialTextureSamplingFloor(textureInfo.textureIndex))));
}

// Generated Value IR retains its callback signature; resource-independent
// filtering lives in the module. Reject missing textures before resolving a handle.
#if METALLIC_CUSTOM_MATERIALS
internal float4 sampleMaterialValueTextureScalar(uint customTextureIndex, uint customTextureFlags, MaterialValueParameters material, uint slot, float2 uv,
    uint policy, float4 dxLod, float4 dy, MaterialValueTextureContext context, bool linearColor)
{
    MaterialTextureInfo info = material.baseColorTexture;
    if (slot == 1u) { info = material.metallicRoughnessTexture; }
    else if (slot == 2u) { info = material.normalTexture; }
    else if (slot == 3u) { info = material.occlusionTexture; }
    else if (slot == 4u) { info = material.emissiveTexture; }
    else if (slot == 5u) { info = material.specularTexture; }
    else if (slot >= 6u && slot < 14u) {
        info = (MaterialTextureInfo)0;
        info.textureIndex = customTextureIndex;
        info.transform0 = float4(1.0, 0.0, 0.0, float(customTextureFlags));
        info.transform1 = float4(0.0, 1.0, 0.0, 0.0);
    }
    float4 fallback = linearColor && slot == 2u ? float4(0.5, 0.5, 1.0, 1.0) : float4(1.0);
    if (info.textureIndex >= context.textureCount) { return fallback; }
    return sampleMaterialValueTextureResource(sceneMaterialTexture(info.textureIndex), sceneMaterialSampler(),
        sceneTextureSamplingMetadata(), info, uv, policy, dxLod, dy, context.normalizedRayLod, linearColor);
}

internal float4 sampleMaterialValueTexture(MaterialValueInstance instance, MaterialValueParameters material, uint slot, float2 uv,
    uint policy, float4 dxLod, float4 dy, MaterialValueTextureContext context, bool linearColor)
{
    uint customTextureIndex = 0xffffffffu;
    uint customTextureFlags = 0u;
    if (slot >= 6u && slot < 14u) {
        const uint customSlot = slot - 6u;
        customTextureIndex = instance.customTextureIndices[customSlot];
        customTextureFlags = instance.customTextureFlags[customSlot];
    }
    return sampleMaterialValueTextureScalar(customTextureIndex, customTextureFlags, material, slot, uv,
        policy, dxLod, dy, context, linearColor);
}
#endif

public bool materialNeedsDeterministicTextureMip0(OpenPBRMaterialParameters material)
{
    // Specular transmission magnifies stochastic/material-unaware mips into hard surface bands.
    return material.glassParams.x > 0.01;
}

public CoverageResult evaluateSceneCoverage(uint materialIndex, MaterialCoverageParameters material, float2 uv, ScenePathTracePush push)
{
    CoverageContext context;
    context.uv = uv; context.baseAlpha = 1.0;
    context.cutoff = material.cutoff; context.alphaMode = material.alphaMode;
    if (context.alphaMode < 0.5) { return coverageFromOpacity(context, 1.0); }
    if (material.hasProgram) {
        CoverageProgram program;
        program.inputs = sceneMaterialValues();
        MaterialInstanceRef instance = coverageInstanceRef(materialIndex);
        if (program.usesBaseAlpha(instance)) {
            context.baseAlpha = material.baseAlpha * loadMaterialAlphaCoverage(material.baseColorTexture, uv, push);
        }
        return program.evaluateCoverage(context, instance);
    }
    context.baseAlpha = material.baseAlpha * loadMaterialAlphaCoverage(material.baseColorTexture, uv, push);
    return coverageFromOpacity(context, context.baseAlpha);
}

} // namespace Metallic.SceneSurface
