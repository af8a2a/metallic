// Metallic read-only Slang SDK expression profile v1.
// Registered custom surface closure example: Fujii Oren-Nayar rough diffuse.
import MaterialAuthoringSDK;
Material evaluate()
{
    let albedo = parameter(0);
    let rough = parameter(1);
    return customClosure("OrenNayar", albedo, rough);
}
