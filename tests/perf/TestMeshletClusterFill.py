"""Unit tests for Tools/Perf/AnalyzeMeshletClusterFill.py (Issue #25 AC5)."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools/Perf"))

import AnalyzeMeshletClusterFill as amcf


def _build_synthetic_meshstream(path: Path, clusters_by_page: list[tuple[int, list[tuple[int, int]]]]) -> Path:
    """Write a minimal valid V9 uncompressed .meshstream.bin with exact cluster (verts, tris)."""
    page_count = len(clusters_by_page)
    page_info_offset = amcf.FILE_HEADER_SIZE
    payload_cursor = page_info_offset + page_count * amcf.PAGE_INFO_SIZE
    page_infos = bytearray()
    payloads = bytearray()

    for page_idx, (lod_level, clusters) in enumerate(clusters_by_page):
        cluster_count = len(clusters)
        vert_sum = sum(v for v, _ in clusters)
        tri_sum = sum(t for _, t in clusters)
        c_off = amcf.PAYLOAD_HEADER_SIZE
        payload_size = c_off + cluster_count * amcf.PAYLOAD_CLUSTER_SIZE
        ph = [0] * 28
        ph[0] = amcf.PAYLOAD_MAGIC
        ph[1] = 4
        ph[2] = cluster_count
        ph[3] = vert_sum
        ph[4] = tri_sum * 3
        ph[7] = lod_level
        ph[9] = c_off
        ph[12] = payload_size
        ph[13] = payload_size
        payloads.extend(struct.pack(amcf.PAYLOAD_HEADER_FMT, *ph))
        for vc, tc in clusters:
            cl = [0] * 12 + [0.0] * 12
            cl[1] = vc
            cl[3] = tc
            cl[6] = lod_level
            payloads.extend(struct.pack(amcf.PAYLOAD_CLUSTER_FMT, *cl))
        pi = (
            payload_cursor, payload_size, payload_size,
            0, lod_level, page_idx, cluster_count, vert_sum, tri_sum * 3,
            0, 1, amcf.COMPRESSION_NONE, 0, 0,
            0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1, 0.0, 0,
        )
        page_infos.extend(struct.pack(amcf.PAGE_INFO_FMT, *pi))
        payload_cursor += payload_size

    total_size = payload_cursor
    header_fields = [
        amcf.MAGIC, 9, amcf.EXPECTED_ENDIAN,
        total_size, 0, 0, 0,
        0, 0, 1, 1, 1, 0, 2, page_count, 0, 1, page_count,
        4096, 256, 128, 32, 128, 4, 0,
        0, 0, 0, 0, 0, 0, 0, page_info_offset, 0, 0,
        0.5, 1.5, 0.0, 0,
    ]
    blob = struct.pack(amcf.FILE_HEADER_FMT, *header_fields) + page_infos + payloads
    path.write_bytes(blob)
    return path


class TestMeshletClusterFill(unittest.TestCase):
    def test_parses_v9_meshstream_and_detects_vertex_cap_starvation(self):
        with tempfile.TemporaryDirectory() as tmp:
            asset = _build_synthetic_meshstream(
                Path(tmp) / "test.meshstream.bin",
                [
                    (0, [(126, 52), (124, 60), (90, 126)]),   # 2 vertex-cap starved, 1 tri-cap full
                    (1, [(64, 48), (128, 128)]),               # 1 unconstrained low-fill, 1 tri-cap full
                ],
            )
            res = amcf.analyze_meshstream_file(asset)
            self.assertEqual(res["version"], 9)
            self.assertEqual(res["directory_summary"]["total_clusters"], 5)
            self.assertEqual(res["exact_per_cluster"]["clusters_inspected"], 5)
            self.assertEqual(res["exact_per_cluster"]["vertex_cap_starved_clusters"], 2)
            self.assertEqual(res["exact_per_cluster"]["triangle_cap_full_clusters"], 2)
            self.assertEqual(res["exact_per_cluster"]["low_fill_unconstrained_clusters"], 1)
            self.assertAlmostEqual(res["exact_per_cluster"]["vertex_cap_starved_pct"], 40.0)
            self.assertEqual(res["exact_per_cluster"]["vertex_count_histogram"]["113-128"], 3)
            self.assertEqual(res["exact_per_cluster"]["triangle_count_histogram"]["113-128"], 2)
            self.assertIn("0", res["by_lod"])
            self.assertIn("1", res["by_lod"])

    def test_summarizes_runtime_64_counter_workload_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "SwRasterFastPathAB.json"
            p.write_text(json.dumps({
                "scenes": [{
                    "id": "Sponza-max8",
                    "workload": {
                        "StreamEarlyWorkload": {
                            "counters": {
                                "clusters": 100,
                                "triangles": 10000,
                                "uniqueVertices": 8000,
                                "nonemptyTriangles": 1000,
                                "emptyTriangles": 9000,
                                "rejectedZeroArea": 1000,
                                "rejectedBackface": 5000,
                                "rejectedEmptyBounds": 2900,
                                "rejectedDegeneratePlane": 100,
                                "nonemptyZeroCovered": 300,
                                "bbox1x1Triangles": 600,
                                "bbox1x1ZeroCovered": 240,
                                "bboxSmallRectTriangles": 250,
                                "bboxWideTriangles": 150,
                                "bboxVisits": 4000,
                                "bboxWideVisits": 2500,
                                "bboxWideCovered": 1000,
                                "clustersVertexCapStarved": 25,
                            }
                        }
                    }
                }]
            }), encoding="utf-8")
            out = amcf.summarize_runtime_workload_report(p)
            early = out["scenes"]["Sponza-max8"]["StreamEarlyWorkload"]
            self.assertAlmostEqual(early["rejected_total_pct"], 90.0)
            self.assertAlmostEqual(early["rejected_breakdown_pct"]["backface"], 50.0)
            self.assertAlmostEqual(early["rejected_breakdown_pct"]["empty_bounds"], 29.0)
            self.assertAlmostEqual(early["nonempty_zero_covered_pct"], 30.0)
            self.assertAlmostEqual(early["bbox_1x1_pct"], 60.0)
            self.assertAlmostEqual(early["bbox_1x1_zero_covered_pct"], 40.0)
            self.assertAlmostEqual(early["wide_uncovered_visit_share_pct"], 37.5)
            self.assertAlmostEqual(early["vertex_cap_starved_clusters_pct"], 25.0)


if __name__ == "__main__":
    unittest.main()
