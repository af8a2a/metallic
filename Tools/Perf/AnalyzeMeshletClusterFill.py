"""Analyze cooked .meshstream.bin cluster vertex/triangle fill histograms (Issue #25 AC5).

Inspects V8/V9 .meshstream.bin files directly without requiring a GPU:
- Reads the plaintext page directory (MeshletStreamPageInfo) for ALL pages
  (including compressed GPUTiles/Reference pages) to compute exact per-LOD and
  overall average vertices/cluster and triangles/cluster.
- Reads exact per-cluster MeshletStreamPayloadCluster.{vertexCount, triangleCount}
  histograms for every uncompressed page (compressionMode == 0), diagnosing
  whether the 128-vertex cap starves triangle fill (vertexCount >= 120 while
  triangleCount < 96) before evaluating a 256-vertex cluster format change.
- Also summarizes runtime 64-counter workload JSON exported by
  RHIRendering.stream_sw_raster_fastpath_ab (SwRasterFastPathAB.json).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import struct
import sys

sys.dont_write_bytecode = True

MAGIC = b"MTLMSTRM"
SUPPORTED_VERSIONS = (8, 9)
EXPECTED_ENDIAN = 0x01020304
PAYLOAD_MAGIC = 0x4D535047  # "GSPM"
COMPRESSION_NONE = 0

# MeshletStreamFileHeader layout (Source/Runtime/Scene/MeshletStreamAsset.cpp:68-108)
# 8 + 8 + 32 + 18*4 (72) + 10*8 (80) + 16 = 216 bytes, zero internal padding.
FILE_HEADER_FMT = "<8sIIQQqQ18I10QfffI"
FILE_HEADER_SIZE = struct.calcsize(FILE_HEADER_FMT)
assert FILE_HEADER_SIZE == 216, f"Unexpected MeshletStreamFileHeader size {FILE_HEADER_SIZE}"

# MeshletStreamPageInfo layout (Source/Runtime/Scene/MeshletStreamAsset.h:122-142)
# Total size = 104 bytes.
PAGE_INFO_FMT = "<3Q11I6fIfI"
PAGE_INFO_SIZE = struct.calcsize(PAGE_INFO_FMT)
assert PAGE_INFO_SIZE == 104, f"Unexpected MeshletStreamPageInfo size {PAGE_INFO_SIZE}"

# MeshletStreamPayloadHeader layout (Source/Runtime/Scene/MeshletStreamAsset.h:167-196)
PAYLOAD_HEADER_FMT = "<28I"
PAYLOAD_HEADER_SIZE = struct.calcsize(PAYLOAD_HEADER_FMT)
assert PAYLOAD_HEADER_SIZE == 112

# MeshletStreamPayloadCluster layout (Source/Runtime/Scene/MeshletStreamAsset.h:198-214)
PAYLOAD_CLUSTER_FMT = "<12I12f"
PAYLOAD_CLUSTER_SIZE = struct.calcsize(PAYLOAD_CLUSTER_FMT)
assert PAYLOAD_CLUSTER_SIZE == 96

BUCKET_LABELS = (
    "0",
    "1-16",
    "17-32",
    "33-48",
    "49-64",
    "65-80",
    "81-96",
    "97-112",
    "113-128",
)


def count_bucket(count: int) -> int:
    if count <= 0:
        return 0
    return min((count - 1) // 16 + 1, 8)


def analyze_meshstream_file(path: Path) -> dict:
    path = Path(path).resolve(strict=True)
    file_size = path.stat().st_size
    if file_size < FILE_HEADER_SIZE:
        raise ValueError(f"{path}: truncated .meshstream.bin ({file_size} < {FILE_HEADER_SIZE})")
    with path.open("rb") as f:
        header_raw = f.read(FILE_HEADER_SIZE)
        fields = struct.unpack(FILE_HEADER_FMT, header_raw)
        magic, version, endian = fields[0], fields[1], fields[2]
        if magic != MAGIC:
            raise ValueError(f"{path}: invalid magic {magic!r}")
        if version not in SUPPORTED_VERSIONS:
            raise ValueError(f"{path}: unsupported version {version} (expected {SUPPORTED_VERSIONS})")
        if endian != EXPECTED_ENDIAN:
            raise ValueError(f"{path}: unsupported endian marker 0x{endian:08x}")

        declared_file_size = fields[3]
        primitive_count = fields[9]
        instance_count = fields[10]
        lod_level_count = fields[13]
        group_count = fields[14]
        page_count = fields[17]
        max_vertices = fields[20]
        min_triangles = fields[21]
        max_triangles = fields[22]
        page_info_offset = fields[32]

        if page_info_offset + page_count * PAGE_INFO_SIZE > file_size:
            raise ValueError(f"{path}: page info table exceeds file size")

        f.seek(page_info_offset)
        page_table_raw = f.read(page_count * PAGE_INFO_SIZE)

        total_clusters_from_pages = 0
        total_vertices_from_pages = 0
        total_triangles_from_pages = 0
        uncompressed_pages = 0
        compressed_pages = 0
        by_lod: dict[int, dict] = {}

        exact_clusters = 0
        tri_buckets = [0] * 9
        vert_buckets = [0] * 9
        vertex_cap_starved = 0
        triangle_cap_full = 0
        low_fill_unconstrained = 0
        exact_tri_sum = 0
        exact_vert_sum = 0

        for idx in range(page_count):
            p = struct.unpack_from(PAGE_INFO_FMT, page_table_raw, idx * PAGE_INFO_SIZE)
            payload_off, payload_size, uncompressed_size = p[0], p[1], p[2]
            lod_level = p[4]
            cluster_count = p[6]
            vertex_count = p[7]
            tri_index_count = p[8]
            compression_mode = p[11]
            tri_count = tri_index_count // 3

            total_clusters_from_pages += cluster_count
            total_vertices_from_pages += vertex_count
            total_triangles_from_pages += tri_count
            lod_row = by_lod.setdefault(
                lod_level, dict(pages=0, clusters=0, vertices=0, triangles=0)
            )
            lod_row["pages"] += 1
            lod_row["clusters"] += cluster_count
            lod_row["vertices"] += vertex_count
            lod_row["triangles"] += tri_count

            if compression_mode == COMPRESSION_NONE and payload_size >= PAYLOAD_HEADER_SIZE and payload_off + payload_size <= file_size:
                uncompressed_pages += 1
                f.seek(payload_off)
                ph_raw = f.read(PAYLOAD_HEADER_SIZE)
                ph = struct.unpack(PAYLOAD_HEADER_FMT, ph_raw)
                if ph[0] == PAYLOAD_MAGIC:
                    p_clusters = ph[2]
                    c_off = ph[9]
                    if c_off + p_clusters * PAYLOAD_CLUSTER_SIZE <= payload_size:
                        f.seek(payload_off + c_off)
                        clusters_raw = f.read(p_clusters * PAYLOAD_CLUSTER_SIZE)
                        for c_idx in range(p_clusters):
                            c = struct.unpack_from(PAYLOAD_CLUSTER_FMT, clusters_raw, c_idx * PAYLOAD_CLUSTER_SIZE)
                            vc, tc = c[1], c[3]
                            exact_clusters += 1
                            exact_vert_sum += vc
                            exact_tri_sum += tc
                            vert_buckets[count_bucket(vc)] += 1
                            tri_buckets[count_bucket(tc)] += 1
                            if vc >= max(max_vertices - 8, 1) and tc < int(0.75 * max_triangles):
                                vertex_cap_starved += 1
                            elif tc >= max(max_triangles - 8, 1):
                                triangle_cap_full += 1
                            elif tc < int(0.75 * max_triangles):
                                low_fill_unconstrained += 1
            else:
                compressed_pages += 1

    lod_summary = {}
    for lod in sorted(by_lod):
        row = by_lod[lod]
        cl = max(row["clusters"], 1)
        lod_summary[str(lod)] = dict(
            **row,
            avg_vertices_per_cluster=row["vertices"] / cl,
            avg_triangles_per_cluster=row["triangles"] / cl,
            triangle_fill_pct=100.0 * (row["triangles"] / cl) / max(max_triangles, 1),
            vertex_fill_pct=100.0 * (row["vertices"] / cl) / max(max_vertices, 1),
        )

    denom = max(total_clusters_from_pages, 1)
    result = dict(
        file=str(path),
        version=version,
        file_size=file_size,
        declared_file_size=declared_file_size,
        primitive_count=primitive_count,
        instance_count=instance_count,
        lod_level_count=lod_level_count,
        group_count=group_count,
        page_count=page_count,
        uncompressed_pages=uncompressed_pages,
        compressed_pages=compressed_pages,
        limits=dict(max_vertices=max_vertices, min_triangles=min_triangles, max_triangles=max_triangles),
        directory_summary=dict(
            total_clusters=total_clusters_from_pages,
            total_vertices=total_vertices_from_pages,
            total_triangles=total_triangles_from_pages,
            avg_vertices_per_cluster=total_vertices_from_pages / denom,
            avg_triangles_per_cluster=total_triangles_from_pages / denom,
            vertex_fill_pct=100.0 * (total_vertices_from_pages / denom) / max(max_vertices, 1),
            triangle_fill_pct=100.0 * (total_triangles_from_pages / denom) / max(max_triangles, 1),
        ),
        by_lod=lod_summary,
        exact_per_cluster=dict(
            clusters_inspected=exact_clusters,
            avg_vertices=(exact_vert_sum / exact_clusters) if exact_clusters else 0.0,
            avg_triangles=(exact_tri_sum / exact_clusters) if exact_clusters else 0.0,
            vertex_cap_starved_clusters=vertex_cap_starved,
            vertex_cap_starved_pct=(100.0 * vertex_cap_starved / exact_clusters) if exact_clusters else 0.0,
            triangle_cap_full_clusters=triangle_cap_full,
            triangle_cap_full_pct=(100.0 * triangle_cap_full / exact_clusters) if exact_clusters else 0.0,
            low_fill_unconstrained_clusters=low_fill_unconstrained,
            triangle_count_histogram=dict(zip(BUCKET_LABELS, tri_buckets)),
            vertex_count_histogram=dict(zip(BUCKET_LABELS, vert_buckets)),
        ),
    )
    return result


def summarize_runtime_workload_report(json_path: Path) -> dict:
    """Summarize setup rejections, bbox histograms, and cluster fill from SwRasterFastPathAB.json."""
    data = json.loads(Path(json_path).read_text(encoding="utf-8"))
    out = dict(source=str(json_path), scenes={})
    for scene in data.get("scenes", []):
        sid = scene["id"]
        phases = {}
        for phase_name, payload in scene.get("workload", {}).items():
            c = payload["counters"]
            tris = max(int(c["triangles"]), 1)
            non = max(int(c["nonemptyTriangles"]), 1)
            clusters = max(int(c["clusters"]), 1)
            phases[phase_name] = dict(
                clusters=int(c["clusters"]),
                triangles=int(c["triangles"]),
                avg_tris_per_cluster=int(c["triangles"]) / clusters,
                avg_verts_per_cluster=int(c["uniqueVertices"]) / clusters,
                rejected_total_pct=100.0 * int(c["emptyTriangles"]) / tris,
                rejected_breakdown_pct=dict(
                    zero_area=100.0 * int(c["rejectedZeroArea"]) / tris,
                    backface=100.0 * int(c["rejectedBackface"]) / tris,
                    empty_bounds=100.0 * int(c["rejectedEmptyBounds"]) / tris,
                    degenerate_plane=100.0 * int(c["rejectedDegeneratePlane"]) / tris,
                ),
                nonempty_zero_covered_pct=100.0 * int(c["nonemptyZeroCovered"]) / non,
                bbox_1x1_pct=100.0 * int(c["bbox1x1Triangles"]) / non,
                bbox_1x1_zero_covered_pct=100.0 * int(c["bbox1x1ZeroCovered"]) / max(int(c["bbox1x1Triangles"]), 1),
                bbox_small_rect_pct=100.0 * int(c["bboxSmallRectTriangles"]) / non,
                bbox_wide_pct=100.0 * int(c["bboxWideTriangles"]) / non,
                wide_visit_share_pct=100.0 * int(c["bboxWideVisits"]) / max(int(c["bboxVisits"]), 1),
                wide_uncovered_visit_share_pct=100.0 * (int(c["bboxWideVisits"]) - int(c["bboxWideCovered"])) / max(int(c["bboxVisits"]), 1),
                vertex_cap_starved_clusters_pct=100.0 * int(c["clustersVertexCapStarved"]) / clusters,
            )
        out["scenes"][sid] = phases
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Analyze .meshstream.bin cluster fill & SW rasterizer attribution.")
    parser.add_argument("--meshstream", type=Path, help="Path to cooked .meshstream.bin asset.")
    parser.add_argument("--runtime-json", type=Path, help="Path to SwRasterFastPathAB.json runtime report.")
    parser.add_argument("--output-json", type=Path, help="Optional path to write JSON summary.")
    args = parser.parse_args(argv)
    if not args.meshstream and not args.runtime_json:
        parser.error("Provide --meshstream and/or --runtime-json")
    report = {}
    if args.meshstream:
        report["cook"] = analyze_meshstream_file(args.meshstream)
    if args.runtime_json:
        report["runtime"] = summarize_runtime_workload_report(args.runtime_json)
    text = json.dumps(report, indent=2)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
