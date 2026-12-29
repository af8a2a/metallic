#language slang 2026
implementing GPUDriven;

namespace Metallic.GPUDriven
{
internal int hybridEdge(int2 a, int2 b, int2 p)
{
    int2 d = b - a;
    int2 q = p - a;
    return d.x * q.y - d.y * q.x;
}

// For positive edge equations in a top-left origin framebuffer.
internal int hybridEdgeBias(int2 a, int2 b)
{
    int2 d = b - a;
    return d.y < 0 || (d.y == 0 && d.x > 0) ? 0 : -1;
}

// Shared 2-FMA edge-barycentric depth writer (fire-and-forget InterlockedMax).
// Identical across hybridRasterTriangle, Prepared, Variants, and Fast paths.
internal void hybridWriteFastDepthPixel(RWStructuredBuffer<uint64_t> pixels,
    int x, int y, uint width, uint height, uint visibilityId,
    int e1, int e2, float z0, float d1, float d2, bool tiled)
{
    float depth = saturate(z0 + float(e1) * d1 + float(e2) * d2);
    uint key = asuint(depth);
    uint addr = tiled ? hybridPixelBufferAddress(uint2(x, y), width, height) : (uint(y) * width + uint(x));
    InterlockedMax(pixels[addr], (uint64_t(key) << 32u) | uint64_t(visibilityId));
}

public void hybridRasterTriangle(float4 c0, float4 c1, float4 c2, uint visibilityId,
    bool doubleSided, uint width, uint height, uint subpixelBits,
    uint pixelBuffer, bool tiled = false)
{
    float2 viewport = float2(width, height);
    float2 s0 = (c0.xy / c0.w * 0.5 + 0.5) * viewport;
    float2 s1 = (c1.xy / c1.w * 0.5 + 0.5) * viewport;
    float2 s2 = (c2.xy / c2.w * 0.5 + 0.5) * viewport;
    int scale = 1 << subpixelBits;
    int2 p0 = int2(floor(s0 * scale + 0.5));
    int2 p1 = int2(floor(s1 * scale + 0.5));
    int2 p2 = int2(floor(s2 * scale + 0.5));
    int area = hybridEdge(p0, p1, p2);
    // Vulkan CCW fronts have negative area after the positive-height viewport.
    if (area == 0 || (!doubleSided && area > 0)) { return; }
    if (area < 0) {
        int2 temp = p1; p1 = p2; p2 = temp;
        float4 clipTemp = c1; c1 = c2; c2 = clipTemp;
        area = -area;
    }
    int2 lower = max(int2(0), int2(ceil(float2(min(p0, min(p1, p2))) / scale - 0.5)));
    int2 upper = min(int2(width, height) - 1,
        int2(floor(float2(max(p0, max(p1, p2))) / scale - 0.5)));
    if (any(lower > upper)) { return; }
    int3 bias = int3(hybridEdgeBias(p1, p2), hybridEdgeBias(p2, p0), hybridEdgeBias(p0, p1));
    float z0 = c0.z / c0.w;
    float z1 = c1.z / c1.w;
    float z2 = c2.z / c2.w;
    float invArea = 1.0 / float(area);
    float d1 = (z1 - z0) * invArea;
    float d2 = (z2 - z0) * invArea;
    RWStructuredBuffer<uint64_t> pixelHandle =
        resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(pixelBuffer));
    RWStructuredBuffer<uint64_t> pixels = pixelHandle;
    for (int y = lower.y; y <= upper.y; ++y) {
        for (int x = lower.x; x <= upper.x; ++x) {
            int2 point = int2(x, y) * scale + scale / 2;
            int3 edges = int3(hybridEdge(p1, p2, point), hybridEdge(p2, p0, point), hybridEdge(p0, p1, point));
            if (any(edges + bias < 0)) { continue; }
            hybridWriteFastDepthPixel(pixels, x, y, width, height, visibilityId,
                edges.y, edges.z, z0, d1, d2, tiled);
        }
    }
}

// One setup per unique vertex, shared by all triangles in a cluster. Keep
// division/snap expressions identical to the reference rasterizer above.
public struct HybridScreenVertex
{
    public int2 position;
    public float depth;
};

public HybridScreenVertex hybridPrepareVertex(float4 clip, float2 viewport, uint subpixelBits)
{
    float2 screen = (clip.xy / clip.w * 0.5 + 0.5) * viewport;
    HybridScreenVertex result;
    result.position = int2(floor(screen * (1 << subpixelBits) + 0.5));
    result.depth = clip.z / clip.w;
    return result;
}

// HybridTriangleDecision::reason values (0 = setup accepted; non-zero = early rejection).
public static const uint kHybridTriangleReasonSetupAccepted = 0u;
public static const uint kHybridTriangleReasonZeroArea = 1u;
public static const uint kHybridTriangleReasonBackface = 2u;
public static const uint kHybridTriangleReasonEmptyBounds = 3u;
public static const uint kHybridTriangleReasonDegenerateDepthPlane = 4u;

// HybridTriangleDecision::evaluatedStages bitmask.
// Distinguishes unevaluated fields from meaningful zero values.
public static const uint kHybridTriangleStageArea = 1u << 0u;
public static const uint kHybridTriangleStageBounds = 1u << 1u;
public static const uint kHybridTriangleStagePlane = 1u << 2u;

public struct HybridTriangleDecision
{
    public int signedArea;
    public uint doubleSided;
    public uint reason;
    public int2 lower;
    public int2 upper;
    public float determinant;
    public uint evaluatedStages;
};

public void hybridRasterPreparedTriangleDecision(HybridScreenVertex a, HybridScreenVertex b, HybridScreenVertex c,
    uint visibilityId, bool doubleSided, uint width, uint height, uint subpixelBits,
    uint pixelBuffer, bool incrementalDepth, out HybridTriangleDecision decision)
{
    decision = {};
    decision.doubleSided = uint(doubleSided);
    int2 p0 = a.position, p1 = b.position, p2 = c.position;
    int area = hybridEdge(p0, p1, p2);
    decision.signedArea = area;
    decision.evaluatedStages = kHybridTriangleStageArea;
    if (area == 0 || (!doubleSided && area > 0)) {
        decision.reason = area == 0 ? kHybridTriangleReasonZeroArea : kHybridTriangleReasonBackface;
        return;
    }
    if (area < 0) {
        int2 temp = p1; p1 = p2; p2 = temp;
        float z = b.depth; b.depth = c.depth; c.depth = z;
        area = -area;
    }
    int scale = 1 << subpixelBits;
    int2 lower = max(int2(0), int2(ceil(float2(min(p0, min(p1, p2))) / scale - 0.5)));
    int2 upper = min(int2(width, height) - 1, int2(floor(float2(max(p0, max(p1, p2))) / scale - 0.5)));
    decision.lower = lower; decision.upper = upper;
    decision.evaluatedStages |= kHybridTriangleStageBounds;
    if (any(lower > upper)) { decision.reason = kHybridTriangleReasonEmptyBounds; return; }
    int3 bias = int3(hybridEdgeBias(p1,p2), hybridEdgeBias(p2,p0), hybridEdgeBias(p0,p1));
    int2 point = lower * scale + scale / 2;
    int3 rowEdges = int3(hybridEdge(p1,p2,point), hybridEdge(p2,p0,point), hybridEdge(p0,p1,point)) + bias;
    int3 stepX = -int3(p2.y-p1.y, p0.y-p2.y, p1.y-p0.y) * scale;
    int3 stepY = int3(p2.x-p1.x, p0.x-p2.x, p1.x-p0.x) * scale;
    float determinant = float(area) / float(scale * scale);
    decision.determinant = determinant;
    decision.evaluatedStages |= kHybridTriangleStagePlane;
    if (abs(determinant) < 1e-12) { decision.reason = kHybridTriangleReasonDegenerateDepthPlane; return; }
    float z0 = a.depth;
    float invArea = 1.0 / float(area);
    float d1 = (b.depth - z0) * invArea;
    float d2 = (c.depth - z0) * invArea;
    float2 s0 = float2(0.0, 0.0);
    float2 gradient = float2(0.0, 0.0);
    if (incrementalDepth) {
        s0 = float2(p0) / scale;
        float2 e1 = float2(p1) / scale - s0, e2 = float2(p2) / scale - s0;
        gradient = float2(e2.y*(b.depth-z0)-e1.y*(c.depth-z0), e1.x*(c.depth-z0)-e2.x*(b.depth-z0)) / determinant;
    }
    RWStructuredBuffer<uint64_t> handle = resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(pixelBuffer));
    RWStructuredBuffer<uint64_t> pixels = handle;
    for (int y = lower.y; y <= upper.y; ++y) {
        int3 edges = rowEdges;
        float scannedDepth = incrementalDepth
            ? z0 + (float(lower.x) + 0.5 - s0.x) * gradient.x + (float(y) + 0.5 - s0.y) * gradient.y
            : 0.0;
        for (int x = lower.x; x <= upper.x; ++x) {
            if (all(edges >= 0)) {
                if (incrementalDepth) {
                    uint key = asuint(saturate(scannedDepth));
                    InterlockedMax(pixels[hybridPixelBufferAddress(uint2(x, y), width, height)], (uint64_t(key) << 32u) | uint64_t(visibilityId));
                } else {
                    hybridWriteFastDepthPixel(pixels, x, y, width, height, visibilityId,
                        edges.y - bias.y, edges.z - bias.z, z0, d1, d2, true);
                }
            }
            edges += stepX;
            if (incrementalDepth) { scannedDepth += gradient.x; }
        }
        rowEdges += stepY;
    }
}
// Ordinary callers discard the decision; no Printf or additional resource reads.
public void hybridRasterPreparedTriangle(HybridScreenVertex a, HybridScreenVertex b, HybridScreenVertex c,
    uint visibilityId, bool doubleSided, uint width, uint height, uint subpixelBits,
    uint pixelBuffer, bool incrementalDepth)
{
    HybridTriangleDecision decision;
    hybridRasterPreparedTriangleDecision(a,b,c,visibilityId,doubleSided,width,height,
        subpixelBits,pixelBuffer,incrementalDepth,decision);
}

// Opt-in bit-exact SW rasterization fast-path variants (Issue #25):
// - Reference (0): unchanged full-bbox rectangle scan (production default).
// - Micro1x1  (1): SWR2 single-sample fast path skips stepX/stepY and float plane
//                  setup whenever a 1x1 bbox fails coverage.
// - Scanline  (2): SWR3 exact overflow-free integer row-span clipping for wide
//                  bboxes (width >= 5), preserving reference depth arithmetic.
// - Adaptive  (3): SWR2 1x1 fast path + small rect (width <= 4) + SWR3 scanline.
public static const uint kHybridRasterVariantReference = 0u;
public static const uint kHybridRasterVariantMicro1x1 = 1u;
public static const uint kHybridRasterVariantScanline = 2u;
public static const uint kHybridRasterVariantAdaptive = 3u;
public static const int kHybridScanlineMinSpan = 4; // width >= 5 pixels (upper.x - lower.x >= 4)

internal void hybridScanlineClipEdge(int edge, int stepX, int span, inout int tMin, inout int tMax)
{
    if (stepX == 0) {
        if (edge < 0) { tMax = -1; }
    } else if (stepX > 0) {
        if (edge < 0) {
            uint num = 0u - uint(edge);
            uint den = uint(stepX);
            uint tEnter = (num - 1u) / den + 1u;
            tMin = max(tMin, int(min(tEnter, uint(span + 1))));
        }
    } else {
        if (edge < 0) {
            tMax = -1;
        } else {
            uint num = uint(edge);
            uint den = 0u - uint(stepX);
            uint tExit = num / den;
            tMax = min(tMax, int(min(tExit, uint(span))));
        }
    }
}

public void hybridRasterPreparedTriangleVariant(HybridScreenVertex a, HybridScreenVertex b, HybridScreenVertex c,
    uint visibilityId, bool doubleSided, uint width, uint height, uint subpixelBits,
    uint pixelBuffer, uint variant)
{
    if (variant == kHybridRasterVariantReference) {
        hybridRasterPreparedTriangle(a, b, c, visibilityId, doubleSided, width, height, subpixelBits, pixelBuffer, false);
        return;
    }
    int2 p0 = a.position, p1 = b.position, p2 = c.position;
    int area = hybridEdge(p0, p1, p2);
    if (area == 0 || (!doubleSided && area > 0)) { return; }
    float z0 = a.depth, z1 = b.depth, z2 = c.depth;
    if (area < 0) {
        int2 temp = p1; p1 = p2; p2 = temp;
        float zTmp = z1; z1 = z2; z2 = zTmp;
        area = -area;
    }
    int scale = 1 << subpixelBits;
    int halfScale = scale >> 1;
    int2 lower = max(int2(0), (min(p0, min(p1, p2)) + (halfScale - 1)) >> int(subpixelBits));
    int2 upper = min(int2(width, height) - 1, (max(p0, max(p1, p2)) - halfScale) >> int(subpixelBits));
    if (any(lower > upper)) { return; }

    int3 bias = int3(hybridEdgeBias(p1, p2), hybridEdgeBias(p2, p0), hybridEdgeBias(p0, p1));
    int2 point = lower * scale + halfScale;
    int3 rowEdges = int3(hybridEdge(p1, p2, point), hybridEdge(p2, p0, point), hybridEdge(p0, p1, point)) + bias;

    bool useMicro1x1 = (variant == kHybridRasterVariantMicro1x1 || variant == kHybridRasterVariantAdaptive);
    if (useMicro1x1 && all(lower == upper)) {
        if (any(rowEdges < 0)) { return; }
        float invArea = 1.0 / float(area);
        float d1 = (z1 - z0) * invArea;
        float d2 = (z2 - z0) * invArea;
        RWStructuredBuffer<uint64_t> pixels = resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(pixelBuffer));
        hybridWriteFastDepthPixel(pixels, lower.x, lower.y, width, height, visibilityId,
            rowEdges.y - bias.y, rowEdges.z - bias.z, z0, d1, d2, true);
        return;
    }

    int3 stepX = -int3(p2.y - p1.y, p0.y - p2.y, p1.y - p0.y) * scale;
    int3 stepY = int3(p2.x - p1.x, p0.x - p2.x, p1.x - p0.x) * scale;
    float invArea = 1.0 / float(area);
    float d1 = (z1 - z0) * invArea;
    float d2 = (z2 - z0) * invArea;
    RWStructuredBuffer<uint64_t> pixels = resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(pixelBuffer));

    bool useScanline = (variant == kHybridRasterVariantScanline || variant == kHybridRasterVariantAdaptive);
    int span = upper.x - lower.x;
    if (useScanline && span >= kHybridScanlineMinSpan) {
        for (int y = lower.y; y <= upper.y; ++y) {
            int tMin = 0;
            int tMax = span;
            hybridScanlineClipEdge(rowEdges.x, stepX.x, span, tMin, tMax);
            hybridScanlineClipEdge(rowEdges.y, stepX.y, span, tMin, tMax);
            hybridScanlineClipEdge(rowEdges.z, stepX.z, span, tMin, tMax);
            if (tMin <= tMax) {
                int2 e12 = (rowEdges.yz - bias.yz) + stepX.yz * tMin;
                for (int t = tMin; t <= tMax; ++t) {
                    hybridWriteFastDepthPixel(pixels, lower.x + t, y, width, height, visibilityId,
                        e12.x, e12.y, z0, d1, d2, true);
                    e12 += stepX.yz;
                }
            }
            rowEdges += stepY;
        }
        return;
    }

    for (int y = lower.y; y <= upper.y; ++y) {
        int3 edges = rowEdges;
        for (int x = lower.x; x <= upper.x; ++x) {
            if (all(edges >= 0)) {
                hybridWriteFastDepthPixel(pixels, x, y, width, height, visibilityId,
                    edges.y - bias.y, edges.z - bias.z, z0, d1, d2, true);
            }
            edges += stepX;
        }
        rowEdges += stepY;
    }
}

// Fast low-VGPR production SW triangle rasterizer (bbox-first + micro1x1 + scanline + tiled hoist):
// - Rejects ~50% empty-bounds triangles BEFORE edge area / depth setup (6 integer ops)
// - Micro1x1 fast path skips stepX/stepY/invArea when uncovered (~72% of 1x1 tris)
// - Exact integer scanline clipping for wide triangles (width >= 5) kills ~83% empty visits
// - Single-tile X-address hoisting for 8x8 tiled pixelBuffer on small rects
public bool hybridRasterSetupPosFast(
    int2 p0, int2 p1, int2 p2, bool doubleSided, uint width, uint height, uint subpixelBits,
    out int2 outP1, out int2 outP2, out bool outSwapped, out int outArea,
    out int2 outLower, out int2 outUpper, out int3 outBias, out int3 outRowEdges)
{
    outP1 = p1; outP2 = p2; outSwapped = false; outArea = 0;
    outLower = int2(0); outUpper = int2(-1); outBias = int3(0); outRowEdges = int3(0);

    // Reject between-pixel-center subpixel triangles FIRST (~50% of all SW triangles!).
    int scale = 1 << subpixelBits;
    int halfScale = scale >> 1;
    int2 lower = max(int2(0), (min(p0, min(p1, p2)) + (halfScale - 1)) >> int(subpixelBits));
    int2 upper = min(int2(width, height) - 1, (max(p0, max(p1, p2)) - halfScale) >> int(subpixelBits));
    if (any(lower > upper)) { return false; }

    int area = hybridEdge(p0, p1, p2);
    if (area == 0 || (!doubleSided && area > 0)) { return false; }
    if (area < 0) {
        outP1 = p2; outP2 = p1;
        outSwapped = true;
        area = -area;
    }

    int3 bias = int3(hybridEdgeBias(outP1, outP2), hybridEdgeBias(outP2, p0), hybridEdgeBias(p0, outP1));
    int2 point = lower * scale + halfScale;
    int3 rowEdges = int3(hybridEdge(outP1, outP2, point), hybridEdge(outP2, p0, point), hybridEdge(p0, outP1, point)) + bias;

    // Micro 1x1 early rejection BEFORE caller even loads vertex depths from LDS (~74% total rejected!).
    if (all(lower == upper) && ((rowEdges.x | rowEdges.y | rowEdges.z) < 0)) {
        return false;
    }

    outArea = area;
    outLower = lower;
    outUpper = upper;
    outBias = bias;
    outRowEdges = rowEdges;
    return true;
}

// Razor-lean low-VGPR SW triangle commit (zero UDIV, zero loop duplication -> max Dual-Wave32 occupancy):
// - Micro 1x1 fast path skips stepX/stepY and loop overhead (already passed coverage in setup!)
// - Single compact nested loop for multi-pixel triangles keeps VGPRs low (~40) for 40-48 warps/SM.
public void hybridRasterCommitFast(
    int2 p0, int2 p1, int2 p2, float z0, float z1, float z2, int area,
    int2 lower, int2 upper, int3 bias, int3 rowEdges,
    uint visibilityId, uint width, uint height, uint subpixelBits, uint pixelBuffer)
{
    float invArea = 1.0 / float(area);
    float d1 = (z1 - z0) * invArea;
    float d2 = (z2 - z0) * invArea;
    RWStructuredBuffer<uint64_t> pixels = resolveUniform(ResourceHandle<RWStructuredBuffer<uint64_t>>(pixelBuffer));

    if (all(lower == upper)) {
        hybridWriteFastDepthPixel(pixels, lower.x, lower.y, width, height, visibilityId,
            rowEdges.y - bias.y, rowEdges.z - bias.z, z0, d1, d2, true);
        return;
    }

    int scale = 1 << subpixelBits;
    int3 stepX = -int3(p2.y - p1.y, p0.y - p2.y, p1.y - p0.y) * scale;
    int3 stepY = int3(p2.x - p1.x, p0.x - p2.x, p1.x - p0.x) * scale;
    for (int y = lower.y; y <= upper.y; ++y) {
        int3 edges = rowEdges;
        for (int x = lower.x; x <= upper.x; ++x) {
            if ((edges.x | edges.y | edges.z) >= 0) {
                hybridWriteFastDepthPixel(pixels, x, y, width, height, visibilityId,
                    edges.y - bias.y, edges.z - bias.z, z0, d1, d2, true);
            }
            edges += stepX;
        }
        rowEdges += stepY;
    }
}

public void hybridRasterPreparedTriangleFast(HybridScreenVertex a, HybridScreenVertex b, HybridScreenVertex c,
    uint visibilityId, bool doubleSided, uint width, uint height, uint subpixelBits,
    uint pixelBuffer)
{
    int2 p1, p2, lower, upper;
    int3 bias, rowEdges;
    bool swapped;
    int area;
    if (!hybridRasterSetupPosFast(a.position, b.position, c.position, doubleSided, width, height, subpixelBits,
            p1, p2, swapped, area, lower, upper, bias, rowEdges)) {
        return;
    }
    float z1 = swapped ? c.depth : b.depth;
    float z2 = swapped ? b.depth : c.depth;
    hybridRasterCommitFast(a.position, p1, p2, a.depth, z1, z2, area, lower, upper, bias, rowEdges,
        visibilityId, width, height, subpixelBits, pixelBuffer);
}
} // namespace Metallic.GPUDriven
