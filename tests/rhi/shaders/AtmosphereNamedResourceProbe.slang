module AtmosphereNamedResourceProbe;

import Core;
import Atmosphere;
using Metallic;

[shader("compute")]
[numthreads(1, 1, 1)]
void main()
{
    let resources = getResourceParameters<SceneResourceParameters>();
    let environment = resources.environment;
    let parameters = resolveBuffer<StructuredBuffer<GPUAtmosphereParameters>>(environment.atmosphereParameters)[0];
    let output = resolveBuffer<RWStructuredBuffer<float4>>(resources.probeOutput);
    output[0] = parameters.observerPlanetBottom;
    output[1] = parameters.observerWorldTop;
    output[2] = parameters.rayleighScaleHeight;
    output[3] = parameters.mieScatteringScaleHeight;
    output[4] = parameters.mieExtinctionAnisotropy;
    output[5] = parameters.ozoneCenter;
    output[6] = parameters.groundOzoneWidth;
    output[7] = parameters.sunDirectionRadius;
    output[8] = parameters.sunIrradianceEnabled;
    output[9] = parameters.moonDirectionRadius;
    output[10] = parameters.moonIrradianceEnabled;
    output[11] = parameters.settings;
    output[12] = parameters.cloudLayer;
    output[13] = parameters.cloudOptics;
    output[14] = parameters.cloudAdvection;
    output[15] = parameters.cloudShadowCentre;
    output[16] = parameters.cloudShadowBudget;
    output[17] = parameters.weatherComposition;
    output[18] = parameters.moonToSun;
    output[19] = parameters.moonPhase;
    output[20] = asfloat(parameters.cloudShapeResources);
    output[21] = parameters.cloudShadowMoonAnchor;
    output[22] = parameters.cloudShapeTransform;
    output[23] = parameters.cloudShadowNearExtensionKm;
    output[24] = parameters.cloudDetailSampling;
    output[25] = parameters.voxelCloudMinKm;
    output[26] = parameters.voxelCloudMaxKm;
    output[27] = asfloat(parameters.voxelCloudResources);
    uint width, height;
    resolveUniform(environment.transmittance).GetDimensions(width, height);
    output[28] = float4(width, height, 0.0, 0.0);
    resolveUniform(environment.multiScattering).GetDimensions(width, height);
    output[29] = float4(width, height, 0.0, 0.0);
    resolveUniform(environment.skyView).GetDimensions(width, height);
    output[30] = float4(width, height, 0.0, 0.0);
    resolveUniform(environment.cloudShadow).GetDimensions(width, height);
    output[31] = float4(width, height, 0.0, 0.0);
    let aerial = resolveBuffer<StructuredBuffer<float4>>(environment.aerialPerspective);
    output[32] = aerial[0];
    output[33] = aerial[1];
}
