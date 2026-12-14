"""Unit tests for Tools/Perf/AnalyzeMeshletLODMetric.py (pure Python stdlib)."""

from __future__ import annotations

import json
import math
import random
import struct
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools" / "Perf"))

import AnalyzeMeshletLODMetric as lod  # noqa: E402


def build_synthetic_meshstream(
    *,
    bad_magic: bool = False,
    bad_version: bool = False,
    truncate_bytes: int = 0,
    corrupt_terminal: bool = False,
    cyclic_ref: bool = False,
) -> bytes:
    """Build a minimal valid v9 .meshstream.bin with 1 primitive, 1 instance, 3 groups (2 LOD0 + 1 LOD1 root)."""
    # Group 0 (LOD0, 2 clusters, refined=INVALID), Group 1 (LOD0, 2 clusters, refined=INVALID),
    # Group 2 (LOD1 terminal, 2 clusters refining group 0 and group 1).
    refined_vals = [lod.INVALID_GROUP, lod.INVALID_GROUP, lod.INVALID_GROUP, lod.INVALID_GROUP, 0, 1]
    if cyclic_ref:
        refined_vals[4] = 2

    term_flag_g2 = 0 if corrupt_terminal else lod.TERMINAL_GROUP_FLAG
    groups_data = b"".join(
        [
            struct.pack("<4I5f2I", 0, 0, 0, 2, -1.0, 0.0, 0.0, 0.8, 0.015, 0, 0),
            struct.pack("<4I5f2I", 0, 1, 0, 2, 1.0, 0.0, 0.0, 0.8, 0.025, 2, 0),
            struct.pack("<4I5f2I", 0, 2, 1, 2, 0.0, 0.0, 0.0, 2.0, 0.080, 4, term_flag_g2),
        ]
    )
    refs_data = struct.pack("<6I", *refined_vals)
    # PrimitiveInfo: 14 uint32 + 6 float + 1 uint32 = 84 bytes
    prim_data = struct.pack(
        "<14I6fI",
        0, 0, 0, 2, 0, 3, 0, 1, 0, 3, 2, 1, 0, 0,
        -2.0, -1.0, -1.0, 2.0, 1.0, 1.0, 1,
    )
    # InstanceInfo: 4 uint32 + 16 float identity = 80 bytes
    identity = (
        1.0, 0.0, 0.0, 0.0,
        0.0, 1.0, 0.0, 0.0,
        0.0, 0.0, 1.0, 0.0,
        0.0, 0.0, 0.0, 1.0,
    )
    inst_data = struct.pack("<4I16f", 0, 0, 0, 1, *identity)

    prim_off = 216
    inst_off = prim_off + len(prim_data)
    group_off = inst_off + len(inst_data)
    ref_off = group_off + len(groups_data)
    total_len = ref_off + len(refs_data)

    header = bytearray(216)
    header[0:8] = b"BADMAGIC" if bad_magic else b"MTLMSTRM"
    struct.pack_into("<IIQ", header, 8, 8 if bad_version else 9, 0x01020304, total_len)
    struct.pack_into("<II", header, 56, 1, 1)  # primitiveCount, instanceCount
    struct.pack_into("<II", header, 76, 3, 6)  # groupCount, reservedClusterRefCount
    struct.pack_into("<QQ", header, 120, prim_off, inst_off)
    struct.pack_into("<QQ", header, 152, group_off, ref_off)

    blob = bytes(header) + prim_data + inst_data + groups_data + refs_data
    if truncate_bytes:
        blob = blob[:-truncate_bytes]
    return blob


class AnalyzeMeshletLODMetricTests(unittest.TestCase):
    def test_exact_parity_with_cpp_shear_and_ray_contract(self) -> None:
        # Matches tests/rhi/MeshletLODTests.cpp:310-317 verbatim.
        # worldMatrix[4] = 3 (col1 = (3,1,0)), worldMatrix[12] = 5, sphere = (1,2,3,1), error = 0.25,
        # eye = (12, 2, 23, 0.1), forward = (0, 0, -1), projection = (1000, 0.5, 10, 1).
        A: lod.Mat3 = ((1.0, 3.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        s_g = lod.gershgorin_scale(A)
        self.assertAlmostEqual(s_g, math.sqrt(13.0), places=12)
        s_svd = lod.exact_singular_scale(A)
        # Largest singular value of [[1, 3], [0, 1]] is (3 + sqrt(13)) / 2.
        self.assertAlmostEqual(s_svd, 0.5 * (3.0 + math.sqrt(13.0)), places=12)
        s_vk = lod.max_column_scale(A)
        self.assertAlmostEqual(s_vk, math.sqrt(10.0), places=12)
        self.assertLess(s_vk, s_svd)
        self.assertGreater(s_g, s_svd)

        center = lod._sub(lod._add(lod.mat3_mul_vec(A, (1.0, 2.0, 3.0)), (5.0, 0.0, 0.0)), (12.0, 2.0, 23.0))
        self.assertEqual(center, (0.0, 0.0, -20.0))
        focal = 1000.0 / (2.0 * 0.5)
        expected_ray = 0.25 * s_g * focal / (20.0 - 1.25 * s_g)
        actual_ray = lod.metallic_rt_error(center, 1.0, 0.25, s_g, focal, 0.1)
        self.assertAlmostEqual(actual_ray, expected_ray, places=10)

        # On optical axis, raster error = (E*F/minZ) * sqrt(1 + (R/minZ)^2) > exact pole (E*F/minZ) = RT error.
        actual_raster = lod.metallic_raster_error(center, 1.0, 0.25, s_g, (0.0, 0.0, -1.0), focal, 0.1)
        min_z = 20.0 - 1.25 * s_g
        expected_raster = 0.25 * s_g * focal / min_z * math.sqrt(1.0 + (1.25 * s_g / min_z) ** 2)
        self.assertAlmostEqual(actual_raster, expected_raster, places=10)
        self.assertGreater(actual_raster, actual_ray)

    def test_gershgorin_scale_theorem_and_vk_non_conservatism(self) -> None:
        rng = random.Random(31069)
        upper_bound = 3.0 ** 0.25
        for _ in range(200):
            A: lod.Mat3 = tuple(tuple(rng.uniform(-4.0, 4.0) for _ in range(3)) for _ in range(3))  # type: ignore[assignment]
            s_svd = lod.exact_singular_scale(A)
            if s_svd < 1e-6:
                continue
            s_g = lod.gershgorin_scale(A)
            self.assertGreaterEqual(s_g, s_svd * (1.0 - 1e-12))
            self.assertLessEqual(s_g, s_svd * upper_bound * (1.0 + 1e-12))

        # Rotated parent non-uniform scale S * Rz(45) has zero local shear in parent/child,
        # yet vk_lod_clusters max-column norm underestimates sigma_max by 27.1%.
        M = lod.mat3_mul(((4.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)), lod.rotation_matrix((0.0, 0.0, 1.0), 45.0))
        self.assertAlmostEqual(lod.exact_singular_scale(M), 4.0, places=12)
        self.assertAlmostEqual(lod.gershgorin_scale(M), 4.0, places=12)
        self.assertAlmostEqual(lod.max_column_scale(M), math.sqrt(8.5), places=12)

    def test_conservatism_ordering_and_bvh_sphere_monotonicity(self) -> None:
        fwd: lod.Vec3 = (0.0, 0.0, -1.0)
        focal = 1080.0 / (2.0 * math.tan(math.radians(30.0)))
        near = 0.05
        # Screen center -> screen corner at fixed Euclidean distance d = 20:
        for deg in (0.0, 15.0, 30.0, 45.0):
            rad = math.radians(deg)
            center: lod.Vec3 = (20.0 * math.sin(rad), 0.0, -20.0 * math.cos(rad))
            em = lod.metallic_raster_error(center, 1.0, 0.05, 1.0, fwd, focal, near)
            etan = lod.tight_tangent_cone_error(center, 1.0, 0.05, 1.0, fwd, focal, near)
            eex = lod.tight_exact_sphere_error(center, 1.0, 0.05, 1.0, fwd, focal, near)
            ert = lod.metallic_rt_error(center, 1.0, 0.05, 1.0, focal, near)
            evk = lod.reference_vk_error(center, 1.0, 0.05, 1.0, focal, near)
            self.assertGreaterEqual(em, etan - 1e-12)
            self.assertGreaterEqual(etan, eex - 1e-12)
            self.assertGreaterEqual(eex, ert - 1e-12)
            if deg >= 30.0:
                # Reference underestimates flat-plane error roughly by cos^2(deg).
                self.assertLess(evk / eex, math.cos(rad) ** 2 + 0.08)

        # BVH containment monotonicity: outer sphere containing inner sphere must yield >= error.
        inner_c: lod.Vec3 = (6.0, 2.0, -18.0)
        inner_r = 0.7
        outer_c: lod.Vec3 = (5.0, 1.5, -18.5)
        outer_r = lod._norm(lod._sub(outer_c, inner_c)) + inner_r + 0.25
        for fn in (lod.metallic_raster_error, lod.tight_tangent_cone_error, lod.tight_exact_sphere_error):
            e_in = fn(inner_c, inner_r, 0.04, 1.0, fwd, focal, near)
            e_out = fn(outer_c, outer_r, 0.05, 1.0, fwd, focal, near)
            self.assertGreaterEqual(e_out, e_in)

    def test_loader_rejects_malformed_inputs_and_cli_emits_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label, kwargs in (
                ("bad_magic", {"bad_magic": True}),
                ("bad_version", {"bad_version": True}),
                ("truncated", {"truncate_bytes": 4}),
                ("bad_terminal", {"corrupt_terminal": True}),
                ("cyclic", {"cyclic_ref": True}),
            ):
                bad_path = root / f"{label}.meshstream.bin"
                bad_path.write_bytes(build_synthetic_meshstream(**kwargs))
                with self.assertRaises(ValueError, msg=f"Expected rejection for {label}"):
                    lod.load_meshstream_lod(bad_path)

            good_path = root / "synthetic.meshstream.bin"
            good_path.write_bytes(build_synthetic_meshstream())
            out_json = root / "report.json"
            rc = lod.main(["--asset", f"Synthetic={good_path}", "--json-out", str(out_json)])
            self.assertEqual(rc, 0)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(payload["schema"], "metallic-meshlet-lod-metric-comparison-v1")
            self.assertEqual(len(payload["assets"]), 1)
            suite = payload["assets"][0]
            self.assertEqual(suite["asset"], "Synthetic")
            self.assertEqual(suite["groups"], 3)
            for axis in ("axis1ScreenAngle", "axis2NearPlaneDistance", "axis3NonUniformScale", "axis4Shear"):
                self.assertTrue(suite[axis])
                for case in suite[axis].values():
                    self.assertEqual(case["metrics"]["metallic_raster"]["nonConservativeCutClusters"], 0)
                    self.assertEqual(case["metrics"]["tight_exact_sphere"]["nonConservativeCutClusters"], 0)
                    self.assertEqual(case["metrics"]["tight_tangent_cone"]["nonConservativeCutClusters"], 0)


if __name__ == "__main__":
    unittest.main()
