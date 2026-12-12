"""Compare fixed Position64 grids on v9 meshstream pages and export GPU inputs.

Python supplies independent packed words for the C++ and Slang round trip.
Use ExportAdaptivePositionFixture.py to evaluate connected domains, boundaries
and FP32 fallback on the same inputs. Requires NumPy.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import mmap
from pathlib import Path
import struct

import numpy as np

from MeshletPositionInputs import PositionSource, require


def sample_pages(source, count):
    # Include all occurring LODs as well as a spread of roots and arbitrary pages.
    dtype = np.dtype({"names": ["primitive", "lod"], "formats": ["<u4", "<u4"],
                      "offsets": [24, 28], "itemsize": 104})
    pages = np.ndarray((source.page_count,), dtype=dtype, buffer=source.data, offset=source.page_offset)
    referenced = np.flatnonzero(np.isin(pages["primitive"], list(source.references)))

    def spaced(values, n):
        indices = np.linspace(0, len(values) - 1, min(n, len(values)), dtype=int)
        return {int(values[i]) for i in indices}

    selected = spaced(source.roots(), count) | spaced(referenced, count)
    for lod in np.unique(pages["lod"][referenced]):
        selected.update(spaced(referenced[pages["lod"][referenced] == lod], 32))
    require(bool(selected), "no referenced pages")
    return sorted(selected)


def instance_scales(source):
    # The Frobenius norm bounds stretch for any direction including shear.
    scales = defaultdict(float)
    for i in range(source.instance_count):
        offset = source.instance_offset + i * 80
        matrix = np.array(struct.unpack_from("<16f", source.data, offset + 16)).reshape(4, 4).T
        require(np.isfinite(matrix).all(), f"non-finite instance matrix {i}")
        primitive = source.u32(offset + 4)
        scales[primitive] = max(scales[primitive], float(np.linalg.norm(matrix[:3, :3])))
    return scales


def seam_counts(positions):
    totals = Counter()
    for arrays in positions.values():
        data = np.concatenate([p for _, p in arrays])
        levels = np.concatenate([np.full(len(p), lod, dtype="u4") for lod, p in arrays])
        _, inverse, repeats = np.unique(data, axis=0, return_inverse=True, return_counts=True)
        mins = np.full(len(repeats), np.iinfo("u4").max, dtype="u4")
        maxs = np.zeros(len(repeats), dtype="u4")
        np.minimum.at(mins, inverse.reshape(-1), levels)
        np.maximum.at(maxs, inverse.reshape(-1), levels)
        totals["repeatedPositionKeys"] += int((repeats > 1).sum())
        totals["crossLodPositionKeys"] += int((mins != maxs).sum())
    return dict(totals)


def gpu_records(points, origin, exponent, local):
    records = np.empty((len(points), 9), dtype="<u4")
    records[:, :3] = points.astype("<f4").view("<u4")
    records[:, 3:6] = origin.astype("<i4").view("<u4")
    records[:, 6] = np.array(exponent, dtype="<i4").view("<u4")
    records[:, 7] = (local[:, 0] | (local[:, 1] << 21)).astype("<u4")
    records[:, 8] = ((local[:, 1] >> 11) | (local[:, 2] << 10)).astype("<u4")
    return records.tobytes()


def normals(triangles):
    cross = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    return cross, np.linalg.norm(cross, axis=1)


class Candidate:
    def __init__(self, exponent):
        self.exponent = exponent
        self.bound = float(np.sqrt(3) * np.ldexp(0.5, exponent))
        # Preserve zero counts in the report when an entire grid is rejected.
        self.counts = Counter(acceptedClusters=0, rejectedClusters=0, acceptedVertices=0,
                              rejectedVertices=0, triangles=0, netPayloadSavingsBytes=0,
                              devicePositionSavingsBytes=0, collapsedTriangles=0,
                              reversedTriangles=0, revivedTriangles=0, normalOver1Degree=0,
                              areaOver2Percent=0)
        self.by_lod = defaultdict(Counter)
        self.unsafe_primitives = set()
        self.normal_errors = []
        self.worst_triangles = []

    def reject(self, primitive, lod, vertices, reason):
        self.counts.update(rejectedClusters=1, rejectedVertices=vertices)
        self.counts[reason] += 1
        self.by_lod[lod]["rejectedClusters"] += 1
        self.unsafe_primitives.add(primitive)
        return 0

    def measure(self, page_index, cluster, page, points, indices, original, scale, gpu):
        primitive, lod = page.header[5], page.header[7]
        rounded = np.floor(np.ldexp(points, -self.exponent) + 0.5)
        if np.max(np.abs(rounded)) > (1 << 24):
            return self.reject(primitive, lod, len(points), "integerRangeRejectedClusters")
        quantized = rounded.astype("i8")
        origin = quantized.min(axis=0)
        local = quantized - origin
        if local.max() > (1 << 21) - 1:
            return self.reject(primitive, lod, len(points), "localSpanRejectedClusters")

        decoded = np.ldexp(quantized.astype("f4"), self.exponent).astype("f8")
        error = float(np.linalg.norm(decoded - points, axis=1).max())
        require(error <= self.bound, f"position error exceeds grid bound on page {page_index}")
        counts = self.counts
        counts["maxObjectError"] = max(counts["maxObjectError"], error)
        counts["maxWorldErrorBound"] = max(counts["maxWorldErrorBound"], error * scale)

        cross, lengths = original
        decoded_cross, decoded_lengths = normals(decoded[indices])
        valid = lengths > 0
        collapsed = valid & (decoded_lengths == 0)
        revived = ~valid & (decoded_lengths > 0)
        paired = valid & (decoded_lengths > 0)
        dot = np.einsum("ij,ij->i", cross, decoded_cross)
        reversed_winding = paired & (dot <= 0)
        cosine = dot[paired] / (lengths[paired] * decoded_lengths[paired])
        angles = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        self.normal_errors.append(angles.astype("f4"))
        area_error = np.abs(decoded_lengths[valid] / lengths[valid] - 1)
        counts["maxRelativeAreaError"] = max(counts["maxRelativeAreaError"], float(area_error.max(initial=0)))
        counts.update(acceptedClusters=1, acceptedVertices=len(points),
                      originalDegenerateTriangles=int((~valid).sum()),
                      normalOver1Degree=int((angles > 1).sum()), areaOver2Percent=int((area_error > 0.02).sum()))
        quality = dict(triangles=len(indices), collapsedTriangles=int(collapsed.sum()),
                       reversedTriangles=int(reversed_winding.sum()), revivedTriangles=int(revived.sum()))
        self.by_lod[lod].update(quality)
        counts.update(quality)
        unsafe = collapsed | reversed_winding | revived
        if unsafe.any():
            counts["topologyUnsafeClusters"] += 1
            self.unsafe_primitives.add(primitive)
            for i in np.flatnonzero(unsafe)[:2]:
                if len(self.worst_triangles) >= 8:
                    break
                self.worst_triangles.append(dict(page=page_index, cluster=cluster, triangle=int(i),
                                                 original=points[indices[i]].tolist(),
                                                 decoded=decoded[indices[i]].tolist(),
                                                 collapsed=bool(collapsed[i]), revived=bool(revived[i])))

        # One 16-byte grid per encodable cluster. GPU positions are already
        # compacted to XYZ when an older Float32x4 payload is decoded.
        counts["netPayloadSavingsBytes"] += (page.stride - 8) * len(points) - 16
        counts["devicePositionSavingsBytes"] += (12 - 8) * len(points) - 16
        if self.exponent in (-16, -18):
            gpu.write(gpu_records(points, origin, self.exponent, local))
            return len(points)
        return 0

    def report(self):
        angles = np.concatenate(self.normal_errors) if self.normal_errors else np.array([])
        return dict(self.counts, exponent=self.exponent, step=float(np.ldexp(1.0, self.exponent)),
                    theoreticalObjectErrorBound=self.bound,
                    maxTriangleNormalDegrees=float(angles.max(initial=0)) if len(angles) else None,
                    triangleNormalP99Degrees=float(np.percentile(angles, 99)) if len(angles) else None,
                    worstTriangles=self.worst_triangles,
                    byLod={str(lod): dict(c) for lod, c in sorted(self.by_lod.items())},
                    sampledPrimitivesNeedingRangeOrTopologyFallback=len(self.unsafe_primitives))


def analyze(source, samples, gpu):
    candidates = [Candidate(e) for e in (-14, -16, -18, -20)]
    sample = sample_pages(source, samples)
    scales = instance_scales(source)
    positions = defaultdict(list)
    lod_counts = Counter()
    discarded_bits = Counter()
    totals = Counter()
    payload_hash = hashlib.sha256()
    gpu.write(b"POS8GPU1" + struct.pack("<Q", 0))
    records = 0
    for page_index, page in source.pages(sample):
        if page.discarded_position_bits is not None:
            discarded_bits[page.discarded_position_bits] += 1
        data, h = page.data, page.header
        payload_hash.update(struct.pack("<I", page_index))
        payload_hash.update(data)
        primitive, lod = h[5], h[7]
        lod_counts[lod] += 1
        totals.update(pages=1, clusters=h[2], vertices=h[3], triangles=h[4] // 3,
                      decodedBytes=len(data), storedBytes=page.stored_bytes)
        xyz = np.ndarray((h[3], 3), dtype="<f4", buffer=data, offset=h[10], strides=(page.stride, 4)).copy()
        xyz[xyz == 0] = 0  # Canonicalize signed zero for exact seam keys.
        positions[primitive].append((lod, xyz))
        for cluster, (vertex, count, first, faces) in enumerate(page.clusters):
            points = xyz[vertex:vertex + count].astype("f8")
            indices = np.ndarray((faces, 3), dtype="u1", buffer=data, offset=h[11] + first)
            original = normals(points[indices])
            for candidate in candidates:
                records += candidate.measure(page_index, cluster, page, points, indices, original,
                                             scales[primitive], gpu)
    gpu.seek(8)
    gpu.write(struct.pack("<Q", records))
    return dict(headerSha256=source.header_digest, directorySha256=source.directory_digest,
                samplePayloadSha256=payload_hash.hexdigest(), totalPages=source.page_count,
                sampledPages=sample, sampledPrimitives=len(positions), lodPages=dict(lod_counts),
                referencePagesByDiscardedPositionBits=dict(discarded_bits),
                counts=dict(totals), coincidentPositions=seam_counts(positions), gpuRecords=records,
                candidates=[candidate.report() for candidate in candidates],
                scope="Fixed grids on sampled decoded FP32 coordinates. Acceptance here only tests integer range. "
                      "Byte estimates exclude alignment and precede boundary and topology admission. "
                      "Rendering, culling and actual allocations are outside this measurement.",
                codec="21 bits per axis, 16-byte signed origin and shared exponent per cluster. "
                      "Payload savings use the decoded stride before compression. "
                      "Device estimates use 12 bytes per position.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=512,
                        help="Sample this many root and referenced pages plus up to 32 per LOD")
    parser.add_argument("--cooker", type=Path, help="Path to MetallicMeshletCook for Reference pages")
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    before = args.asset.stat()
    args.output.mkdir(parents=True, exist_ok=False)
    path = args.output / "GpuInputs.bin"
    with args.asset.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        source = PositionSource(data, cooker=args.cooker, asset=args.asset, work=args.output)
        with path.open("wb") as gpu:
            result = analyze(source, args.samples, gpu)
    after = args.asset.stat()
    require((after.st_mtime_ns, after.st_size) == (before.st_mtime_ns, before.st_size),
            "asset changed during sampling")
    with path.open("rb") as gpu:
        result.update(asset=str(args.asset.resolve()), assetBytes=before.st_size,
                      assetMtimeNs=before.st_mtime_ns, gpuInputSha256=hashlib.file_digest(gpu, "sha256").hexdigest())
    (args.output / "Report.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("counts", "gpuRecords", "gpuInputSha256")}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as error:
        raise SystemExit(f"Cannot validate position encoding ({error})") from error
