"""Offline unit tests for Tools/Perf/SERShadowPolicyAB.py (Issue #53 Slice 2)."""
from __future__ import annotations

import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Tools/Perf"))

import SERShadowPolicyAB as harness  # noqa: E402


def make_fake_spirv(extensions: list[str], opcodes: list[int]) -> bytes:
    """Build a minimal valid SPIR-V header + OpExtension + RT/SER opcode stream."""
    words = [0x07230203, 0x00010600, 0, 16, 0]
    for ext in extensions:
        raw = ext.encode("ascii") + b"\x00"
        pad = (4 - (len(raw) % 4)) % 4
        raw += b"\x00" * pad
        ext_words = list(struct.unpack("<" + "I" * (len(raw) // 4), raw))
        words.append(((1 + len(ext_words)) << 16) | harness.SPV_OP_EXTENSION)
        words.extend(ext_words)
    for op in opcodes:
        words.append((1 << 16) | op)
    return struct.pack("<" + "I" * len(words), *words)


class TestSERShadowPolicyAB(unittest.TestCase):
    def test_prepare_and_verify_self_contained_both_bsdfs(self) -> None:
        for bsdf in ("vkGltf", "simple"):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / f"prepared-{bsdf}"
                meta = harness.prepare(out, bsdf=bsdf, root=ROOT)
                self.assertEqual(meta["bsdf"], bsdf)
                self.assertEqual(meta["cases"], ["Opaque1", "Mixed4", "ABeautifulGame"])
                self.assertEqual(len(meta["timing_order"]), 4)
                # Verify Full vs MainOnly follows exact ABBA ordering across blocks 0..3.
                full_main_pairs = [
                    tuple(a for a in block if a in ("Full", "MainOnly"))
                    for block in meta["timing_order"]
                ]
                self.assertEqual(
                    full_main_pairs,
                    [("Full", "MainOnly"), ("MainOnly", "Full"), ("MainOnly", "Full"), ("Full", "MainOnly")],
                )
                # Sealed verification ignores runtime auto-cooked meshlet/stream sidecars.
                (out / "Scenes/Opaque/Scene.gltf.meshlets.bin").write_bytes(b"cached-meshlets")
                (out / "Scenes/Opaque/Scene.gltf.meshstream.bin").write_bytes(b"cached-stream")
                verified = harness.verify_stage(out)
                self.assertEqual(verified["bsdf"], bsdf)
                # Tampering with any real prepared file must still fail closed.
                tampered = out / "MainOnly/Mixed4.json"
                doc = json.loads(tampered.read_text(encoding="utf-8"))
                doc["nodes"][0]["properties"]["shaderExecutionReorderShadow"] = True
                tampered.write_text(json.dumps(doc), encoding="utf-8")
                with self.assertRaises(ValueError):
                    harness.verify_prepared(out)

    def test_spirv_opcode_decoder_enforces_public_hit_object_and_shadow_split(self) -> None:
        off_spv = make_fake_spirv([], [harness.SPV_OP_TRACE_RAY_KHR, harness.SPV_OP_TRACE_RAY_KHR])
        full_spv = make_fake_spirv(
            ["SPV_EXT_shader_invocation_reorder"],
            [
                harness.SPV_OP_HIT_OBJECT_TRACE_RAY_EXT,
                harness.SPV_OP_REORDER_THREAD_WITH_HIT_OBJECT_EXT,
                harness.SPV_OP_HIT_OBJECT_EXECUTE_SHADER_EXT,
                harness.SPV_OP_HIT_OBJECT_TRACE_RAY_EXT,
                harness.SPV_OP_REORDER_THREAD_WITH_HIT_OBJECT_EXT,
                harness.SPV_OP_HIT_OBJECT_EXECUTE_SHADER_EXT,
            ],
        )
        main_only_spv = make_fake_spirv(
            ["SPV_EXT_shader_invocation_reorder"],
            [
                harness.SPV_OP_HIT_OBJECT_TRACE_RAY_EXT,
                harness.SPV_OP_REORDER_THREAD_WITH_HIT_OBJECT_EXT,
                harness.SPV_OP_HIT_OBJECT_EXECUTE_SHADER_EXT,
                harness.SPV_OP_TRACE_RAY_KHR,
            ],
        )
        legacy_fused_spv = make_fake_spirv(
            ["SPV_EXT_shader_invocation_reorder"],
            [harness.SPV_OP_HIT_OBJECT_TRACE_REORDER_EXECUTE_EXT],
        )

        off_dec = harness.spirv_ray_opcodes(off_spv)
        full_dec = harness.spirv_ray_opcodes(full_spv)
        main_dec = harness.spirv_ray_opcodes(main_only_spv)
        fused_dec = harness.spirv_ray_opcodes(legacy_fused_spv)

        harness.validate_raygen_ser_opcodes("Off", off_dec)
        harness.validate_raygen_ser_opcodes("Full", full_dec)
        harness.validate_raygen_ser_opcodes("MainOnly", main_dec)
        self.assertEqual(main_dec["opcodes"]["opTraceRayKHR"], 1)
        self.assertEqual(main_dec["opcodes"]["opHitObjectTraceRayEXT"], 1)

        # Cross-arm mismatches and legacy fused instructions must fail closed.
        with self.assertRaises(ValueError):
            harness.validate_raygen_ser_opcodes("Full", main_dec)
        with self.assertRaises(ValueError):
            harness.validate_raygen_ser_opcodes("MainOnly", full_dec)
        with self.assertRaises(ValueError):
            harness.validate_raygen_ser_opcodes("Off", full_dec)
        with self.assertRaises(ValueError):
            harness.validate_raygen_ser_opcodes("Full", fused_dec)

    def test_expected_stage_requests_isolate_shadow_ser_to_raygen(self) -> None:
        for bsdf in ("vkGltf", "simple"):
            for role in ("single", "general"):
                full_rg = harness.expected_stage_request(bsdf, role, "Full", "ray_generation")
                main_rg = harness.expected_stage_request(bsdf, role, "MainOnly", "ray_generation")
                off_rg = harness.expected_stage_request(bsdf, role, "Off", "ray_generation")
                self.assertIn(["METALLIC_VKGLTF_SER_NO_SHADOW", "1"], main_rg["defines"])
                self.assertNotIn(["METALLIC_VKGLTF_SER_NO_SHADOW", "1"], full_rg["defines"])
                self.assertNotIn(["METALLIC_VKGLTF_SER_NO_SHADOW", "1"], off_rg["defines"])
                self.assertIn("spvShaderInvocationReorderEXT", main_rg["capabilities"])
                self.assertNotIn("spvShaderInvocationReorderEXT", off_rg["capabilities"])
                for hit_stage in ("miss", "closest_hit", "any_hit"):
                    self.assertEqual(
                        harness.expected_stage_request(bsdf, role, "MainOnly", hit_stage),
                        harness.expected_stage_request(bsdf, role, "Off", hit_stage),
                    )
                    self.assertEqual(
                        harness.expected_stage_request(bsdf, role, "Full", hit_stage),
                        harness.expected_stage_request(bsdf, role, "Off", hit_stage),
                    )

    def test_verdict_classification_cancel_shadow_and_retire_ser(self) -> None:
        def make_contrast(med: float, exceeds: bool) -> dict:
            return {
                "paired_median_percent": med,
                "exceeds_noise": exceeds,
            }

        # Case 1: Cancelling shadow SER beats Full on Mixed4 & non-regressing elsewhere,
        # AND MainOnly still slower than Off everywhere -> cancel_shadow_ser + retire_ser_slower_than_off.
        summary_retire = {
            "Opaque1": {
                "metrics": {
                    "pass_ms": {
                        "contrasts": {
                            "main_only_vs_full": make_contrast(-1.0, False),
                            "main_only_vs_off": make_contrast(80.0, True),
                            "full_vs_off": make_contrast(82.0, True),
                        }
                    }
                }
            },
            "Mixed4": {
                "metrics": {
                    "pass_ms": {
                        "contrasts": {
                            "main_only_vs_full": make_contrast(-40.0, True),
                            "main_only_vs_off": make_contrast(12.0, True),
                            "full_vs_off": make_contrast(85.0, True),
                        }
                    }
                }
            },
            "ABeautifulGame": {
                "metrics": {
                    "pass_ms": {
                        "contrasts": {
                            "main_only_vs_full": make_contrast(-5.0, True),
                            "main_only_vs_off": make_contrast(50.0, True),
                            "full_vs_off": make_contrast(58.0, True),
                        }
                    }
                }
            },
        }
        v1 = harness.summarize_timing_verdicts(summary_retire)
        self.assertEqual(v1["shadow_ser_verdict"], "cancel_shadow_ser")
        self.assertEqual(v1["overall_ser_verdict"], "retire_ser_slower_than_off")

        # Case 2: MainOnly beats Off on Mixed4 while regressing Opaque1 -> workload_dependent_diagnostic_only.
        summary_mixed = json.loads(json.dumps(summary_retire))
        summary_mixed["Mixed4"]["metrics"]["pass_ms"]["contrasts"]["main_only_vs_off"] = make_contrast(-25.0, True)
        v2 = harness.summarize_timing_verdicts(summary_mixed)
        self.assertEqual(v2["shadow_ser_verdict"], "cancel_shadow_ser")
        self.assertEqual(v2["overall_ser_verdict"], "workload_dependent_diagnostic_only")

    def test_recipe_evidence_handles_case_id_subdirectory_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            prep = tmp_path / "prep"
            harness.prepare(prep, bsdf="vkGltf", root=ROOT)
            graph = json.loads((prep / "MainOnly/Opaque1.json").read_text(encoding="utf-8"))

            recipes_root = tmp_path / "recipes"
            case_dir = recipes_root / "Opaque1"
            case_dir.mkdir(parents=True)

            raygen_spv = make_fake_spirv(
                ["SPV_EXT_shader_invocation_reorder"],
                [
                    harness.SPV_OP_HIT_OBJECT_TRACE_RAY_EXT,
                    harness.SPV_OP_REORDER_THREAD_WITH_HIT_OBJECT_EXT,
                    harness.SPV_OP_HIT_OBJECT_EXECUTE_SHADER_EXT,
                    harness.SPV_OP_TRACE_RAY_KHR,
                ],
            )
            hit_spv = make_fake_spirv([], [])

            def write_stage(filename: str, blob: bytes, module_name: str, entry: str) -> dict:
                (case_dir / filename).write_bytes(blob)
                return {
                    "spirv_file": filename,
                    "spirv_bytes": len(blob),
                    "input_spirv_hash": harness.traversal.fnv1a(blob),
                    "module_name": module_name,
                    "source_entry_point": entry,
                    "entry_point": "main",
                    "debug_mode": "release",
                    "descriptor_heap_mode": "mapped",
                    "slang_optimization": "O1",
                    "source_identity_ambiguous": False,
                    "spirv_postprocess": "none",
                    "spirv_postprocess_tool_version": "",
                    "specialization_constants": [],
                }

            empty_stage = {"spirv_file": None, "entry_point": ""}
            recipe = {
                "schema": "metallic_pipeline_recipe",
                "version": 4,
                "pipeline_type": "ray_tracing",
                "expected_pso_hash": "0123456789abcdef",
                "cache_group": "ray_tracing",
                "source_device": {
                    "validation_enabled": True,
                    "synchronization_validation_enabled": True,
                    "enabled_features": {
                        "ray_tracing_pipeline": True,
                        "ray_tracing_invocation_reorder": True,
                    },
                },
                "shaders": {
                    "compute": empty_stage,
                    "vertex": empty_stage,
                    "task": empty_stage,
                    "mesh": empty_stage,
                    "fragment": empty_stage,
                    "ray_generation": write_stage(
                        "raygen.spv", raygen_spv, harness.vkgltf_ser.VK_MODULE, "vkGltfRayPipelinePathTraceMain"
                    ),
                    "miss": write_stage("miss.spv", hit_spv, harness.vkgltf_ser.VK_HIT_MODULE, "vkGltfRayPipelineMiss"),
                    "closest_hit": write_stage(
                        "chit.spv", hit_spv, harness.vkgltf_ser.VK_HIT_MODULE, "vkGltfRayPipelineClosestHit"
                    ),
                    "any_hit": write_stage(
                        "ahit.spv", hit_spv, harness.vkgltf_ser.VK_HIT_MODULE, "vkGltfRayPipelineAnyHit"
                    ),
                },
                "state": {
                    "uses_bindless_heap": True,
                    "disable_optimization": False,
                    "max_recursion_depth": 1,
                    "cluster_acceleration_structure": True,
                    "enable_invocation_reorder": True,
                },
            }
            (case_dir / "rt_target.recipe.json").write_text(json.dumps(recipe), encoding="utf-8")

            # Both root (recursive) and <case_id> subdir paths must resolve sibling SPIR-V blobs cleanly.
            ev_root = harness.recipe_evidence(recipes_root, "vkGltf", "MainOnly", True, graph)
            ev_sub = harness.recipe_evidence(case_dir, "vkGltf", "MainOnly", True, graph)
            self.assertEqual(ev_root["target"]["expected_pso_hash"], "0123456789abcdef")
            self.assertEqual(ev_root["target"], ev_sub["target"])
            self.assertEqual(ev_root["target"]["shaders"]["ray_generation"]["opcodes"]["opTraceRayKHR"], 1)
            self.assertEqual(ev_root["target"]["shaders"]["ray_generation"]["opcodes"]["opHitObjectTraceRayEXT"], 1)

    def test_compile_native_statistics_and_three_block_rotation(self) -> None:
        rows = []
        for block in range(3):
            for role in ("single", "general"):
                for arm, val in (("Off", 100.0 + block), ("Full", 120.0 + block), ("MainOnly", 110.0 + block)):
                    rows.append({"block": block, "role": role, "arm": arm, "value_ms": val})
        stats = harness.summarize_compile_or_native(rows, ["single", "general"])
        self.assertAlmostEqual(stats["single"]["medians_ms"]["Off"], 101.0)
        self.assertAlmostEqual(stats["single"]["medians_ms"]["MainOnly"], 111.0)
        self.assertLess(stats["general"]["contrasts"]["main_only_vs_full"]["paired_median_percent"], 0.0)


if __name__ == "__main__":
    unittest.main()
