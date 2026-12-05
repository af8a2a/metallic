#language slang 2026
implementing MaterialProgram;

namespace Metallic.Material
{
public static const uint kTextureFootprintIsotropic0 = 1u;

// Texture-independent normalized UV0 isotropic footprint, before a texture's UV transform.
// Isotropic LOD is log2 of the normalized UV footprint, before adding 0.5 * log2(width * height).
// A producer may project a ray cone into this scalar; no view/light enters the context.
// Flags explicitly distinguish unavailable data from a zero footprint.
public struct TextureFootprint
{
    public float isotropicLod0;
    public uint flags;
};

public static const uint kSurfaceMaterialContextFrontFace = 1u << 0u;
public static const uint kSurfaceMaterialContextHasIsotropicLod0 = 1u << 1u;

public struct SurfaceMaterialContext
{
    public float3 positionWS;
    public float3 geometryNormalWS;
    // Authored/interpolated normal, before normal mapping or BSDF face-forward.
    public float3 shadingNormalWS;
    public float4 tangentWS;        // xyz = tangent, w = bitangent handedness (+1 / -1)
    public float2 texCoord0;
    public float isotropicLod0;
    public uint flags;              // bit 0: frontFace, bit 1: hasIsotropicLod0

    public bool isFrontFace() { return (flags & kSurfaceMaterialContextFrontFace) != 0u; }
    public bool hasIsotropicLod0() { return (flags & kSurfaceMaterialContextHasIsotropicLod0) != 0u; }
    public float3 bitangentWS() { return cross(shadingNormalWS, tangentWS.xyz) * tangentWS.w; }
    public TextureFootprint textureFootprint()
    {
        TextureFootprint result;
        result.isotropicLod0 = isotropicLod0;
        result.flags = hasIsotropicLod0() ? kTextureFootprintIsotropic0 : 0u;
        return result;
    }
    [mutating]
    public void setFrontFace(bool frontFace)
    {
        flags = frontFace
            ? (flags | kSurfaceMaterialContextFrontFace)
            : (flags & ~kSurfaceMaterialContextFrontFace);
    }
    [mutating]
    public void setTextureFootprint(TextureFootprint footprint)
    {
        isotropicLod0 = footprint.isotropicLod0;
        flags = (footprint.flags & kTextureFootprintIsotropic0) != 0u
            ? (flags | kSurfaceMaterialContextHasIsotropicLod0)
            : (flags & ~kSurfaceMaterialContextHasIsotropicLod0);
    }
};
} // namespace Metallic.Material
