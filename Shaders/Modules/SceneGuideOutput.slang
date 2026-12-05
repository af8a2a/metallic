#language slang 2026
module SceneGuideOutput;

import Core;
import ScenePathTypes;
import ScenePathMath;

namespace Metallic
{
using Metallic.ScenePath;

public struct DLSSRRGuideData
{
    public float3 albedo;
    public float3 specularAlbedo;
    public float3 normal;
    public float roughness;
    public float2 motionVector;
    public float linearDepth;
    public float specularHitDistance;
};

public DLSSRRGuideData makeDefaultDlssRrGuideData(ViewCameraConstants camera)
{
    DLSSRRGuideData data;
    data.albedo = float3(0.0, 0.0, 0.0);
    data.specularAlbedo = float3(0.0, 0.0, 0.0);
    data.normal = float3(0.0, 1.0, 0.0);
    data.roughness = 1.0;
    data.motionVector = float2(0.0, 0.0);
    data.linearDepth = max(camera.clipOrtho.y, 0.0);
    data.specularHitDistance = 0.0;
    return data;
}

public DLSSRRGuideData makeDefaultDlssRrGuideData(ScenePathTracePush push)
{
    return makeDefaultDlssRrGuideData(viewCameraFromPush(push));
}

#if !SHARC_UPDATE
// Static guides are consumed before any deep path. Only the first specular
// endpoint depends on continuation and is stored after it completes.
public void writeDlssRrPrimaryGuides(uint2 pixel, DLSSRRGuideData data, ScenePathTracePush push)
{
    let resources = getSceneResourceParameterField<SceneGuideResourceParameters>(kSceneGuidesOffset);
    resolveUniform(resources.guideAlbedo)[pixel] = float4(saturate(data.albedo), 1.0);
    resolveUniform(resources.guideSpecularAlbedo)[pixel] = float4(saturate(data.specularAlbedo), 1.0);
    resolveUniform(resources.guideNormalRoughness)[pixel] = float4(
        Metallic.ScenePath::safeNormalize(data.normal, float3(0.0, 1.0, 0.0)), saturate(data.roughness));
    resolveUniform(resources.guideMotion)[pixel] = data.motionVector;
    resolveUniform(resources.guideLinearDepth)[pixel] = max(data.linearDepth, 0.0);
    resolveUniform(resources.guideDepth)[pixel] = cameraHardwareDepth(data.linearDepth, sceneView().current);
}

public void writeGuideSpecularHitDistance(uint2 pixel, float specularHitDistance)
{
    let resources = getSceneResourceParameterField<SceneGuideResourceParameters>(kSceneGuidesOffset);
    resolveUniform(resources.guideSpecularHitDistance)[pixel] = max(specularHitDistance, 0.0);
}
#endif

public void writeDlssRrGuides(uint2 pixel, DLSSRRGuideData data, ScenePathTracePush push)
{
    let resources = getSceneResourceParameterField<SceneGuideResourceParameters>(kSceneGuidesOffset);
    resolveUniform(resources.guideAlbedo)[pixel] = float4(saturate(data.albedo), 1.0);
    resolveUniform(resources.guideSpecularAlbedo)[pixel] = float4(saturate(data.specularAlbedo), 1.0);
    resolveUniform(resources.guideNormalRoughness)[pixel] = float4(
        Metallic.ScenePath::safeNormalize(data.normal, float3(0.0, 1.0, 0.0)), saturate(data.roughness));
    resolveUniform(resources.guideMotion)[pixel] = data.motionVector;
    resolveUniform(resources.guideLinearDepth)[pixel] = max(data.linearDepth, 0.0);
    resolveUniform(resources.guideSpecularHitDistance)[pixel] = max(data.specularHitDistance, 0.0);
    resolveUniform(resources.guideDepth)[pixel] = cameraHardwareDepth(data.linearDepth, sceneView().current);
}

} // namespace Metallic
