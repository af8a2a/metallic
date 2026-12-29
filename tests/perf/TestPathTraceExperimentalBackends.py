"""Unit tests for Tools/Perf/CheckPathTraceExperimentalBackends.py."""
from __future__ import annotations

from pathlib import Path
import shutil
import sys
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "Tools/Perf"))

import CheckPathTraceExperimentalBackends as audit


FILES_TO_COPY = (
    "Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp",
    "Shaders/Modules/ExperimentalRayTraversal.slang",
    "Tools/Perf/PathTraceQueries.py",
    "Tools/Perf/PathTraceTraversal.py",
    "Tools/Perf/VkGltfSER.py",
    "Tools/Perf/SimpleBSDFGeneric.py",
    "Tools/Perf/SimpleBSDFGPU.py",
    "Tools/CompareRenderFrames.py",
    "Documentation/PathTracingNumericalEquivalencePolicy.md",
    "Documentation/PathTracingExperimentalBackends.md",
    "Documentation/PathTraceTraversal.md",
    "Documentation/SimpleBSDF.md",
    "Documentation/OpenPBRPrimaryGuidesSplit.md",
    "Documentation/PathTracingMaterialBackendExperiment.md",
    "Documentation/PathTracingLinkTimeSpecialization.md",
    "Documentation/MaterialSystemM1M4Acceptance.md",
    "Documentation/MaterialSystemM8RayExecution.md",
    "Documentation/PathTracingShaderEncapsulation.md",
    "Documentation/ShaderDeadBranchCleanup.md",
)


def make_fixture(root: Path) -> Path:
    for rel in FILES_TO_COPY:
        src = REPO_ROOT / rel
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
    return root


class PathTraceExperimentalBackendsAuditTests(unittest.TestCase):
    def test_repository_passes(self) -> None:
        errors = audit.check(REPO_ROOT)
        self.assertEqual(errors, [])

    def test_detects_default_on_experimental_backend(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pt-exp-audit-") as tmp:
            root = make_fixture(Path(tmp))
            setup_path = root / "Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp"
            text = setup_path.read_text(encoding="utf-8")
            mutated = text.replace(
                'runtimeEnumSetting("traversalBackend", "Path Tracing Backend", "rayQuery"',
                'runtimeEnumSetting("traversalBackend", "Path Tracing Backend", "rayPipeline"',
                1,
            )
            self.assertNotEqual(mutated, text)
            setup_path.write_text(mutated, encoding="utf-8")
            errors = audit.check(root)
            self.assertTrue(any("traversalBackend runtime setting must default to \"rayQuery\"" in e for e in errors), errors)

    def test_detects_changed_plan_defaults(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pt-exp-audit-") as tmp:
            root = make_fixture(Path(tmp))
            setup = root / "Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp"
            source = setup.read_text(encoding="utf-8")
            for key, default, changed in (
                ("bsdf", '"standard"', '"simple"'),
                ("traversalBackend", '"rayQuery"', '"rayPipeline"'),
                ("shaderExecutionReorder", "false", "true"),
                ("shaderExecutionReorderShadow", "true", "false"),
                ("splitPrimaryGuides", "false", "true"),
                ("wavefrontPathTrace", "false", "true"),
                ("rayMaterialQueue", "false", "true"),
            ):
                with self.subTest(key=key):
                    mutated = source.replace(f'properties, "{key}", {default})', f'properties, "{key}", {changed})')
                    self.assertNotEqual(mutated, source)
                    setup.write_text(mutated, encoding="utf-8")
                    errors = audit.check_runtime_defaults(root)
                    self.assertTrue(any(f"PathTracePlan must default {key} to" in e for e in errors), errors)

    def test_detects_resurrected_fused_ser_assembly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pt-exp-audit-") as tmp:
            root = make_fixture(Path(tmp))
            shader_path = root / "Shaders/Modules/ExperimentalRayTraversal.slang"
            text = shader_path.read_text(encoding="utf-8")
            shader_path.write_text(text + "\n// OpHitObjectTraceReorderExecuteEXT\n", encoding="utf-8")
            errors = audit.check(root)
            self.assertTrue(any("OpHitObjectTraceReorderExecuteEXT" in e for e in errors), errors)

    def test_detects_missing_status_header_and_invalidation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pt-exp-audit-") as tmp:
            root = make_fixture(Path(tmp))
            doc_path = root / "Documentation/SimpleBSDF.md"
            doc_path.write_text("# SimpleBSDF\n\nPlaceholder without header.\n", encoding="utf-8")
            errors = audit.check(root)
            self.assertTrue(any("SimpleBSDF.md: missing top-level '**Status'" in e for e in errors), errors)
            self.assertTrue(any("SimpleBSDF.md: must explicitly mark pre-5e68787c SER measurements" in e for e in errors), errors)

    def test_detects_broken_relative_markdown_link(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pt-exp-audit-") as tmp:
            root = make_fixture(Path(tmp))
            doc_path = root / "Documentation/PathTracingExperimentalBackends.md"
            text = doc_path.read_text(encoding="utf-8")
            doc_path.write_text(text + "\nSee [Broken](DoesNotExist.md).\n", encoding="utf-8")
            errors = audit.check(root)
            self.assertTrue(any("broken relative link target 'DoesNotExist.md'" in e for e in errors), errors)

    def test_detects_relaxed_verifier_tolerance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="pt-exp-audit-") as tmp:
            root = make_fixture(Path(tmp))
            trav_path = root / "Tools/Perf/PathTraceTraversal.py"
            text = trav_path.read_text(encoding="utf-8")
            mutated = text.replace("ABSOLUTE, RELATIVE = 2e-5, 2e-5", "ABSOLUTE, RELATIVE = 1e-2, 1e-2", 1)
            self.assertNotEqual(mutated, text)
            trav_path.write_text(mutated, encoding="utf-8")
            errors = audit.check(root)
            self.assertTrue(any("missing 2e-5 HDR tolerance constants" in e for e in errors), errors)


if __name__ == "__main__":
    unittest.main()
