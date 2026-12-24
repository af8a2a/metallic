#language slang 2026
module VirtualShadowMapGeometry;

import ShaderCore;
import GPUDriven;
import VisibilityTessellation;

using Metallic;
using Metallic.GPUDriven;

namespace Metallic.Shadow
{

public struct VirtualShadowMapVertex
{
    public float4 position;
    public float4 uv;
};

public struct VirtualShadowMapTriangle
{
    public VirtualShadowMapVertex vertices[3];
    public uint materialIndex;
    // Scalar padding matches the C++ 112-byte triangle stride.
    public uint reserved0;
    public uint reserved1;
    public uint reserved2;
};

struct VirtualShadowMapGeometryParameters
{
    uint streamed, triangles, candidates, instances;
    uint pages, pageTable, pageWordCount, triangleCapacity;
    uint normals, tessellation, tessellationFactor, subdivisionDepth;
    uint residentClusterBounds, casterLayerMask, casterLayer, streamTriangleLocators;
    uint skinInstances, skinBones, skinWeights, skinPageTable;
};

StreamSkinningHandles vsmSkinHandles(VirtualShadowMapGeometryParameters p)
{
    StreamSkinningHandles h;
    h.instancesBuffer = p.skinInstances;
    h.bonesBuffer = p.skinBones;
    h.weightsBuffer = p.skinWeights;
    h.pageTableBuffer = p.skinPageTable;
    return h;
}

void displaceVirtualShadowMapTriangle(VirtualShadowMapGeometryParameters parameters,
    uint microTriangle, float3 normals[3], inout VirtualShadowMapTriangle triangle)
{
    StructuredBuffer<uint> data = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(parameters.tessellation));
    TessMaterial material = tessMaterial(data, triangle.materialIndex);
    if (material.enabled == 0u) { return; }
    uint3 rates = uint3(parameters.tessellationFactor);
    uint4 pattern = tessPattern(data, rates);
    uint leaf = microTriangle / pattern.w;
    uint3 indices = tessTriangle(data, pattern, microTriangle % pattern.w);
    float3 positions[3];
    float2 uvs[3];
    for (uint i = 0u; i < 3u; ++i) {
        positions[i] = triangle.vertices[i].position.xyz;
        uvs[i] = triangle.vertices[i].uv.xy;
    }
    // Uniform shadow patches use the raster's dyadic domain and canonical
    // shared edges without depending on its camera-visible adaptive leaf list.
    uint3 patch = uint3(0u, kTessDomainScale, kTessDomainScale << 16u);
    for (uint depth = 0u; depth < parameters.subdivisionDepth; ++depth) {
        uint3 children[4];
        tessSplitChildren(patch, 7u, children);
        uint child = (leaf >> (2u * (parameters.subdivisionDepth - depth - 1u))) & 3u;
        patch = children[child];
    }
    for (uint i = 0u; i < 3u; ++i) {
        float3 bary = tessPatchDomain(tessBary(data, pattern, indices[i]), rates, patch, positions);
        float3 position, normal;
        float2 uv;
        tessSourceDomain(bary, positions, normals, uvs, position, normal, uv);
        triangle.vertices[i].position = float4(position + normal * tessHeight(material, uv), 1.0);
        triangle.vertices[i].uv = float4(uv, 0.0, 0.0);
    }
}

void orientVirtualShadowMapTriangle(bool reflected, inout VirtualShadowMapTriangle triangle)
{
    // Preserve authored front faces for base meshes and displaced patches alike.
    // Source interpolation always precedes the final reflected output winding.
    if (reflected) {
        VirtualShadowMapVertex vertex = triangle.vertices[1];
        triangle.vertices[1] = triangle.vertices[2];
        triangle.vertices[2] = vertex;
    }
}

public struct VirtualShadowMapCasterClusterBounds
{
    public float4 minimum, maximum;
};

// Precomputed per-candidate (128-slot) decode addresses and flags for non-displaced
// streamed casters, rebuilt only when residency or instance state changes.
public struct VirtualShadowMapStreamTriangleLocator
{
    public uint triangleByteBase;
    public uint positionWordBase;
    public uint uvWordBase;
    public uint packedInfo; // [0..7] validTriangles, [8..16] clampedVertexCount, bit17 stride3, bit18 reflected, bit19 identity
    public uint instanceIndex;
    public uint materialIndex;
    public uint reserved0;
    public uint reserved1;
};

static const uint kVSMStreamLocatorStride3Bit = 1u << 17u;
static const uint kVSMStreamLocatorReflectedBit = 1u << 18u;
static const uint kVSMStreamLocatorIdentityBit = 1u << 19u;

// firstTriangle is aligned to the 64-slot fine-work group. A streamed
// candidate has 128 slots, so no group straddles two terminal clusters.
public bool loadVirtualShadowMapClusterBounds(uint geometryResourceIndex, uint firstTriangle,
    out float3 minimum, out float3 maximum)
{
    minimum = maximum = float3(0.0);
    StructuredBuffer<VirtualShadowMapGeometryParameters> parameters =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapGeometryParameters>>(geometryResourceIndex));
    VirtualShadowMapGeometryParameters p = parameters[0];
    if (p.streamed == 0u) {
        StructuredBuffer<VirtualShadowMapCasterClusterBounds> bounds =
            resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapCasterClusterBounds>>(p.residentClusterBounds));
        VirtualShadowMapCasterClusterBounds cluster = bounds[firstTriangle / 64u];
        minimum = cluster.minimum.xyz;
        maximum = cluster.maximum.xyz;
    } else {
        StructuredBuffer<uint4> candidates = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(p.candidates));
        uint4 candidate = candidates[firstTriangle / 128u];
        StructuredBuffer<StreamInstance> instances =
            resolveUniform(ResourceHandle<StructuredBuffer<StreamInstance>>(p.instances));
        StreamInstance instance = instances[candidate.x];
        if (instance.visible == 0u) { return false; }
        StructuredBuffer<uint> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(p.pages));
        StructuredBuffer<uint2> pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(p.pageTable));
        uint pageCount, stride;
        pageTable.GetDimensions(pageCount, stride);
        if (candidate.y >= pageCount) { return false; }
        uint entry = pageTable[candidate.y].x;
        if ((entry & 7u) != 2u && (entry & 7u) != 3u) { return false; }
        uint page = (entry & 0xfffffff8u) / 4u;
        if (page > p.pageWordCount || p.pageWordCount - page < 28u) { return false; }
        uint bytes = pages[page + 12u], clusters = pages[page + 9u];
        if (bytes < 112u || bytes / 4u > p.pageWordCount - page || (clusters & 3u) != 0u ||
            clusters > bytes || candidate.z >= pages[page + 2u] || candidate.z >= (bytes - clusters) / 96u) { return false; }
        uint cluster = page + clusters / 4u + candidate.z * 24u;
        if (firstTriangle % 128u >= pages[cluster + 3u]) { return false; }
        // The stream cooker builds cluster bounds from the same reconstructed
        // positions it stores: Reference quantizes before rebuilding meshlets.
        // Device compaction only removes position padding, preserving XYZ bits.
        float3 localCenter = asfloat(uint3(pages[cluster + 12u], pages[cluster + 13u], pages[cluster + 14u]));
        float radius = asfloat(pages[cluster + 15u]);
        StreamSkinningInstanceHeader skinHeader = (instance.visible & kStreamInstanceFlagAssemblyPart) != 0u
        ? (StreamSkinningInstanceHeader)0
        : loadStreamSkinInstance(p.skinInstances, instance.gpuSceneInstanceIndex);
        if ((skinHeader.flags & kStreamSkinFlagEnabled) != 0u) {
            radius += max(skinHeader.boundsPadding, 0.0);
        }
        float3 center = instance.world0.xyz * localCenter.x + instance.world1.xyz * localCenter.y +
            instance.world2.xyz * localCenter.z + instance.world3.xyz;
        // Transform the sphere's enclosing cube. Absolute columns retain a
        // conservative AABB for nonuniform scale, reflection and shear.
        float3 extent = radius * (abs(instance.world0.xyz) + abs(instance.world1.xyz) + abs(instance.world2.xyz));
        // Center and vertex transforms can round differently before large
        // local coordinates cancel against translation. Bound their arithmetic
        // using absolute terms, independently of the small translated result.
        float3 transformMagnitude = abs(instance.world0.xyz * localCenter.x) +
            abs(instance.world1.xyz * localCenter.y) + abs(instance.world2.xyz * localCenter.z) + abs(instance.world3.xyz);
        extent += (transformMagnitude + extent) * 1e-6;
        if (p.tessellation != 0xffffffffu) {
            StructuredBuffer<uint> data = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(p.tessellation));
            TessMaterial material = tessMaterial(data, instance.materialIndex);
            if (material.enabled != 0u) {
                if ((p.subdivisionDepth & kVsmSkipDisplacedStreamFlag) != 0u) { return false; }
                extent += abs(material.magnitude) * max(abs(material.centre), abs(1.0 - material.centre));
            }
        }
        minimum = center - extent;
        maximum = center + extent;
    }
    // Cover float rounding of final bound endpoints and displaced interpolation;
    // the projected page guard below is separate from this world-space bound.
    float3 rounding = max(max(abs(minimum), abs(maximum)), float3(1.0)) * 1e-6;
    minimum -= rounding;
    maximum += rounding;
    return true;
}

// Word indices come from triangle slots in a layered geometry descriptor.
public uint loadVirtualShadowMapDynamicMaskWord(uint geometryResourceIndex, uint word)
{
    StructuredBuffer<VirtualShadowMapGeometryParameters> parameters =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapGeometryParameters>>(geometryResourceIndex));
    StructuredBuffer<uint> mask = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(parameters[0].casterLayerMask));
    return mask[word];
}

// Window payloads have already passed the geometry decoder in Build. Raster
// still selects its static or dynamic layer independently for each draw.
public bool virtualShadowMapRasterLayerContains(uint geometryResourceIndex, uint triangleIndex)
{
    StructuredBuffer<VirtualShadowMapGeometryParameters> parameters =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapGeometryParameters>>(geometryResourceIndex));
    VirtualShadowMapGeometryParameters p = parameters[0];
    if (p.casterLayer == 0u) { return true; }
    StructuredBuffer<uint> mask = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(p.casterLayerMask));
    bool dynamic = (mask[triangleIndex >> 5u] & (1u << (triangleIndex & 31u))) != 0u;
    return dynamic == (p.casterLayer == 2u);
}

public bool loadVirtualShadowMapTriangle(uint geometryResourceIndex, uint triangleIndex,
    out VirtualShadowMapTriangle triangle)
{
    triangle = (VirtualShadowMapTriangle)0;
    StructuredBuffer<VirtualShadowMapGeometryParameters> parameters =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapGeometryParameters>>(geometryResourceIndex));
    VirtualShadowMapGeometryParameters p = parameters[0];
    if (triangleIndex >= p.triangleCapacity) { return false; }
    if (p.casterLayer != 0u) {
        StructuredBuffer<uint> dynamicMask = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(p.casterLayerMask));
        bool dynamic = (dynamicMask[triangleIndex / 32u] & (1u << (triangleIndex & 31u))) != 0u;
        if (dynamic != (p.casterLayer == 2u)) { return false; }
    }
    if (p.streamed == 0u) {
        StructuredBuffer<VirtualShadowMapTriangle> triangles =
            resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapTriangle>>(p.triangles));
        if (p.tessellation == 0xffffffffu) {
            triangle = triangles[triangleIndex];
            orientVirtualShadowMapTriangle(triangle.reserved0 != 0u, triangle);
            return true;
        }
        StructuredBuffer<uint2> candidates = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(p.candidates));
        uint2 candidate = candidates[triangleIndex];
        triangle = triangles[candidate.x];
        StructuredBuffer<float4> sourceNormals = resolveUniform(ResourceHandle<StructuredBuffer<float4>>(p.normals));
        float3 normals[3];
        for (uint i = 0u; i < 3u; ++i) { normals[i] = sourceNormals[candidate.x * 3u + i].xyz; }
        displaceVirtualShadowMapTriangle(p, candidate.y, normals, triangle);
        orientVirtualShadowMapTriangle(triangle.reserved0 != 0u, triangle);
        return true;
    }

    // Immutable candidates enumerate every terminal branch and every instance,
    // including offscreen casters. No camera-visible or camera-LOD list is read.
    StructuredBuffer<uint4> candidates = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(p.candidates));
    uint4 candidate = candidates[triangleIndex / 128u];
    StructuredBuffer<StreamInstance> instances =
        resolveUniform(ResourceHandle<StructuredBuffer<StreamInstance>>(p.instances));
    StreamInstance instance = instances[candidate.x];
    if (instance.visible == 0u) { return false; }
    if (p.tessellation != 0xffffffffu && (p.subdivisionDepth & kVsmSkipDisplacedStreamFlag) != 0u) {
        StructuredBuffer<uint> data = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(p.tessellation));
        if (tessMaterial(data, instance.materialIndex).enabled != 0u) { return false; }
    }
    StructuredBuffer<uint> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(p.pages));
    StructuredBuffer<uint2> pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(p.pageTable));
    float3 a, b, c;
    StreamTriangleDecodeContext context;
    if (!decodeStreamTriangleAtPage(candidate.y, candidate.z, triangleIndex % 128u,
        pages, pageTable, p.pageWordCount, a, b, c, context)) { return false; }
    float3 normals[3];
    float2 uvs[3];
    float4 tangents[3];
    // Ordinary shadow Coverage needs only UVs; displacement also needs the
    // published authored/generated normal stream used by raster tessellation.
    decodeStreamAttributes(pages, context, normals, uvs, tangents, p.tessellation != 0xffffffffu);
    float3 positions[3] = {a, b, c};
    StreamSkinningInstanceHeader skinHeader = (instance.visible & kStreamInstanceFlagAssemblyPart) != 0u
        ? (StreamSkinningInstanceHeader)0
        : loadStreamSkinInstance(p.skinInstances, instance.gpuSceneInstanceIndex);
    if ((skinHeader.flags & kStreamSkinFlagEnabled) != 0u) {
        StreamSkinningHandles skinHandles = vsmSkinHandles(p);
        bool deformNormals = p.tessellation != 0xffffffffu;
        [unroll]
        for (uint i = 0u; i < 3u; ++i) {
            float3 ignoredT;
            deformStreamLocalVertex(skinHandles, skinHeader, candidate.y, context.vertices[i], false,
                positions[i], normals[i], float3(1.0, 0.0, 0.0), deformNormals,
                positions[i], normals[i], ignoredT);
        }
    }
    bool reflected = dot(cross(instance.world0.xyz, instance.world1.xyz), instance.world2.xyz) < 0.0;
    for (uint i = 0u; i < 3u; ++i) {
        float3 local = positions[i];
        triangle.vertices[i].position = float4(instance.world0.xyz * local.x +
            instance.world1.xyz * local.y + instance.world2.xyz * local.z + instance.world3.xyz, 1.0);
        triangle.vertices[i].uv = float4(uvs[i], 0.0, 0.0);
        if (p.tessellation != 0xffffffffu) {
            // Match VisibilityTessellationStream's inverse-transpose normal,
            // including reflected instance transforms, before interpolation.
            normals[i] = tessNormal(cross(instance.world1.xyz, instance.world2.xyz) * normals[i].x +
                cross(instance.world2.xyz, instance.world0.xyz) * normals[i].y +
                cross(instance.world0.xyz, instance.world1.xyz) * normals[i].z, float3(0, 1, 0)) *
                (reflected ? -1.0 : 1.0);
        }
    }
    triangle.materialIndex = instance.materialIndex;
    if (p.tessellation != 0xffffffffu) {
        displaceVirtualShadowMapTriangle(p, candidate.w, normals, triangle);
    }
    orientVirtualShadowMapTriangle(reflected, triangle);
    return true;
}

public void prepareVirtualShadowMapStreamCandidate(uint geometryResourceIndex, uint candidateIndex,
    RWStructuredBuffer<VirtualShadowMapCasterClusterBounds> outBounds,
    RWStructuredBuffer<VirtualShadowMapStreamTriangleLocator> outLocators)
{
    VirtualShadowMapCasterClusterBounds invalidBounds;
    invalidBounds.minimum = float4(0.0, 0.0, 0.0, asfloat(0u));
    invalidBounds.maximum = float4(0.0, 0.0, 0.0, 0.0);
    VirtualShadowMapStreamTriangleLocator invalidLocator = (VirtualShadowMapStreamTriangleLocator)0;
    invalidLocator.uvWordBase = 0xffffffffu;

    StructuredBuffer<VirtualShadowMapGeometryParameters> parameters =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapGeometryParameters>>(geometryResourceIndex));
    VirtualShadowMapGeometryParameters p = parameters[0];
    StructuredBuffer<uint4> candidates = resolveUniform(ResourceHandle<StructuredBuffer<uint4>>(p.candidates));
    uint4 candidate = candidates[candidateIndex];
    StructuredBuffer<StreamInstance> instances =
        resolveUniform(ResourceHandle<StructuredBuffer<StreamInstance>>(p.instances));
    StreamInstance instance = instances[candidate.x];
    if (instance.visible == 0u) {
        outBounds[candidateIndex] = invalidBounds;
        outLocators[candidateIndex] = invalidLocator;
        return;
    }

    StructuredBuffer<uint> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(p.pages));
    StructuredBuffer<uint2> pageTable = resolveUniform(ResourceHandle<StructuredBuffer<uint2>>(p.pageTable));
    uint pageCount, tableStride;
    pageTable.GetDimensions(pageCount, tableStride);
    if (candidate.y >= pageCount) {
        outBounds[candidateIndex] = invalidBounds;
        outLocators[candidateIndex] = invalidLocator;
        return;
    }
    uint entry = pageTable[candidate.y].x;
    if ((entry & 7u) != 2u && (entry & 7u) != 3u) {
        outBounds[candidateIndex] = invalidBounds;
        outLocators[candidateIndex] = invalidLocator;
        return;
    }
    uint page = (entry & 0xfffffff8u) / 4u;
    if (page > p.pageWordCount || p.pageWordCount - page < 28u) {
        outBounds[candidateIndex] = invalidBounds;
        outLocators[candidateIndex] = invalidLocator;
        return;
    }
    uint bytes = pages[page + 12u];
    uint flags = pages[page + 14u];
    uint positionFormat = pages[page + 20u];
    uint positionStrideWords = positionFormat == 4u ? 3u : 4u;
    uint clusters = pages[page + 9u];
    uint positions = pages[page + 10u];
    uint triangles = pages[page + 11u];
    if (bytes < 112u || bytes / 4u > p.pageWordCount - page || (clusters & 3u) != 0u ||
        clusters > bytes || candidate.z >= pages[page + 2u] || candidate.z >= (bytes - clusters) / 96u) {
        outBounds[candidateIndex] = invalidBounds;
        outLocators[candidateIndex] = invalidLocator;
        return;
    }
    uint cluster = page + clusters / 4u + candidate.z * 24u;
    uint vertexOffset = pages[cluster];
    uint vertexCount = pages[cluster + 1u];
    uint triangleOffset = pages[cluster + 2u];
    uint triangleCount = pages[cluster + 3u];

    float3 localCenter = asfloat(uint3(pages[cluster + 12u], pages[cluster + 13u], pages[cluster + 14u]));
    float radius = asfloat(pages[cluster + 15u]);
    StreamSkinningInstanceHeader skinHeader = (instance.visible & kStreamInstanceFlagAssemblyPart) != 0u
        ? (StreamSkinningInstanceHeader)0
        : loadStreamSkinInstance(p.skinInstances, instance.gpuSceneInstanceIndex);
    if ((skinHeader.flags & kStreamSkinFlagEnabled) != 0u) {
        radius += max(skinHeader.boundsPadding, 0.0);
    }
    float3 center = instance.world0.xyz * localCenter.x + instance.world1.xyz * localCenter.y +
        instance.world2.xyz * localCenter.z + instance.world3.xyz;
    float3 extent = radius * (abs(instance.world0.xyz) + abs(instance.world1.xyz) + abs(instance.world2.xyz));
    float3 transformMagnitude = abs(instance.world0.xyz * localCenter.x) +
        abs(instance.world1.xyz * localCenter.y) + abs(instance.world2.xyz * localCenter.z) + abs(instance.world3.xyz);
    extent += (transformMagnitude + extent) * 1e-6;
    float3 minimum = center - extent;
    float3 maximum = center + extent;
    float3 rounding = max(max(abs(minimum), abs(maximum)), float3(1.0)) * 1e-6;
    minimum -= rounding;
    maximum += rounding;
    VirtualShadowMapCasterClusterBounds boundsOut;
    boundsOut.minimum = float4(minimum, asfloat(min(triangleCount, 128u)));
    boundsOut.maximum = float4(maximum, 0.0);
    outBounds[candidateIndex] = boundsOut;

    bool triValid = (positionFormat == 2u || positionFormat == 4u) && (flags & 1u) != 0u &&
        (positions & 3u) == 0u && triangles <= bytes && triangleOffset <= bytes - triangles && positions <= bytes;
    if (triValid) {
        uint availablePositionBytes = bytes - positions;
        uint maxVertices = positionFormat == 4u ? availablePositionBytes / 12u : availablePositionBytes >> 4u;
        triValid = vertexOffset <= maxVertices && vertexCount <= maxVertices - vertexOffset;
    }
    if (!triValid) {
        outLocators[candidateIndex] = invalidLocator;
        return;
    }
    uint validTriangles = min(min(triangleCount, (bytes - triangles - triangleOffset) / 3u), 128u);
    uint clampedVertices = min(vertexCount, 256u);
    bool reflected = dot(cross(instance.world0.xyz, instance.world1.xyz), instance.world2.xyz) < 0.0;
    bool identity = all(instance.world0.xyz == float3(1.0, 0.0, 0.0)) &&
        all(instance.world1.xyz == float3(0.0, 1.0, 0.0)) &&
        all(instance.world2.xyz == float3(0.0, 0.0, 1.0)) &&
        all(instance.world3.xyz == float3(0.0, 0.0, 0.0));
    uint uvWordBase = 0xffffffffu;
    // Non-displaced streamed candidates store 1 in candidate.w for MASK materials.
    if (candidate.w != 0u) {
        uint uvOffset;
        if (streamHasTexcoords(pages, page, bytes, flags, vertexOffset + vertexCount, uvOffset)) {
            uvWordBase = page + uvOffset / 4u + vertexOffset * 2u;
        }
    }
    VirtualShadowMapStreamTriangleLocator locator;
    locator.triangleByteBase = page * 4u + triangles + triangleOffset;
    locator.positionWordBase = page + positions / 4u + vertexOffset * positionStrideWords;
    locator.uvWordBase = uvWordBase;
    locator.packedInfo = validTriangles | (clampedVertices << 8u) |
        (positionFormat == 4u ? kVSMStreamLocatorStride3Bit : 0u) |
        (reflected ? kVSMStreamLocatorReflectedBit : 0u) |
        (identity ? kVSMStreamLocatorIdentityBit : 0u);
    locator.instanceIndex = candidate.x;
    locator.materialIndex = instance.materialIndex;
    locator.reserved0 = candidate.y;
    locator.reserved1 = vertexOffset;
    outLocators[candidateIndex] = locator;
}

public bool loadCachedVirtualShadowMapClusterBounds(uint geometryResourceIndex, uint firstTriangle,
    out float3 minimum, out float3 maximum)
{
    StructuredBuffer<VirtualShadowMapGeometryParameters> parameters =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapGeometryParameters>>(geometryResourceIndex));
    VirtualShadowMapGeometryParameters p = parameters[0];
    StructuredBuffer<VirtualShadowMapCasterClusterBounds> bounds =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapCasterClusterBounds>>(p.residentClusterBounds));
    VirtualShadowMapCasterClusterBounds cluster = bounds[firstTriangle >> 7u];
    uint triangleCount = asuint(cluster.minimum.w);
    if ((firstTriangle & 127u) >= triangleCount) {
        minimum = maximum = float3(0.0);
        return false;
    }
    minimum = cluster.minimum.xyz;
    maximum = cluster.maximum.xyz;
    return true;
}

public bool loadCachedVirtualShadowMapTriangle(uint geometryResourceIndex, uint triangleIndex,
    out VirtualShadowMapTriangle triangle, bool loadUVs = true)
{
    triangle = (VirtualShadowMapTriangle)0;
    StructuredBuffer<VirtualShadowMapGeometryParameters> parameters =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapGeometryParameters>>(geometryResourceIndex));
    VirtualShadowMapGeometryParameters p = parameters[0];
    if (triangleIndex >= p.triangleCapacity) { return false; }
    if (p.casterLayer != 0u) {
        StructuredBuffer<uint> dynamicMask = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(p.casterLayerMask));
        bool dynamic = (dynamicMask[triangleIndex >> 5u] & (1u << (triangleIndex & 31u))) != 0u;
        if (dynamic != (p.casterLayer == 2u)) { return false; }
    }
    StructuredBuffer<VirtualShadowMapStreamTriangleLocator> locators =
        resolveUniform(ResourceHandle<StructuredBuffer<VirtualShadowMapStreamTriangleLocator>>(p.streamTriangleLocators));
    VirtualShadowMapStreamTriangleLocator loc = locators[triangleIndex >> 7u];
    uint localTri = triangleIndex & 127u;
    uint packed = loc.packedInfo;
    if (localTri >= (packed & 255u)) { return false; }

    StructuredBuffer<uint> pages = resolveUniform(ResourceHandle<StructuredBuffer<uint>>(p.pages));
    uint address = loc.triangleByteBase + localTri * 3u;
    uint byteOffset = address & 3u;
    uint word = address >> 2u;
    uint packedIndices = pages[word] >> (byteOffset * 8u);
    if (byteOffset > 1u) {
        packedIndices |= pages[word + 1u] << ((4u - byteOffset) * 8u);
    }
    uint3 local = uint3(packedIndices, packedIndices >> 8u, packedIndices >> 16u) & 255u;
    uint vertexCount = (packed >> 8u) & 511u;
    if (any(local >= vertexCount)) { return false; }

    uint stride = (packed & kVSMStreamLocatorStride3Bit) != 0u ? 3u : 4u;
    float3 positions[3];
    positions[0] = streamPagePosition(pages, loc.positionWordBase + local.x * stride);
    positions[1] = streamPagePosition(pages, loc.positionWordBase + local.y * stride);
    positions[2] = streamPagePosition(pages, loc.positionWordBase + local.z * stride);

    if (p.skinInstances != 0xffffffffu) {
        StructuredBuffer<StreamInstance> skinInstancesLookup =
            resolveUniform(ResourceHandle<StructuredBuffer<StreamInstance>>(p.instances));
        StreamInstance skinInst = skinInstancesLookup[loc.instanceIndex];
        StreamSkinningInstanceHeader skinHeader = (skinInst.visible & kStreamInstanceFlagAssemblyPart) != 0u
            ? (StreamSkinningInstanceHeader)0
            : loadStreamSkinInstance(p.skinInstances, skinInst.gpuSceneInstanceIndex);
        if ((skinHeader.flags & kStreamSkinFlagEnabled) != 0u) {
            StreamSkinningHandles skinHandles = vsmSkinHandles(p);
            uint pageIndex = loc.reserved0;
            uint vOff = loc.reserved1;
            positions[0] = deformStreamLocalPosition(skinHandles, skinHeader, pageIndex, vOff + local.x, false, positions[0]);
            positions[1] = deformStreamLocalPosition(skinHandles, skinHeader, pageIndex, vOff + local.y, false, positions[1]);
            positions[2] = deformStreamLocalPosition(skinHandles, skinHeader, pageIndex, vOff + local.z, false, positions[2]);
        }
    }

    float2 uvs[3] = {float2(0.0), float2(0.0), float2(0.0)};
    if (loadUVs && loc.uvWordBase != 0xffffffffu) {
        uint u0 = loc.uvWordBase + local.x * 2u;
        uint u1 = loc.uvWordBase + local.y * 2u;
        uint u2 = loc.uvWordBase + local.z * 2u;
        uvs[0] = asfloat(uint2(pages[u0], pages[u0 + 1u]));
        uvs[1] = asfloat(uint2(pages[u1], pages[u1 + 1u]));
        uvs[2] = asfloat(uint2(pages[u2], pages[u2 + 1u]));
    }

    if ((packed & kVSMStreamLocatorIdentityBit) != 0u) {
        [unroll]
        for (uint i = 0u; i < 3u; ++i) {
            triangle.vertices[i].position = float4(positions[i], 1.0);
            triangle.vertices[i].uv = float4(uvs[i], 0.0, 0.0);
        }
    } else {
        StructuredBuffer<StreamInstance> instances =
            resolveUniform(ResourceHandle<StructuredBuffer<StreamInstance>>(p.instances));
        StreamInstance instance = instances[loc.instanceIndex];
        [unroll]
        for (uint i = 0u; i < 3u; ++i) {
            float3 v = positions[i];
            triangle.vertices[i].position = float4(instance.world0.xyz * v.x +
                instance.world1.xyz * v.y + instance.world2.xyz * v.z + instance.world3.xyz, 1.0);
            triangle.vertices[i].uv = float4(uvs[i], 0.0, 0.0);
        }
    }
    triangle.materialIndex = loc.materialIndex;
    orientVirtualShadowMapTriangle((packed & kVSMStreamLocatorReflectedBit) != 0u, triangle);
    return true;
}

} // namespace Metallic.Shadow
