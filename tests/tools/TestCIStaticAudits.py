"""Unit and contract tests for build-time CI static audits and Git hooks."""
from __future__ import annotations

import importlib.util
import io
from pathlib import Path
import re
import sys
import unittest
from unittest import mock


ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("run_ci_static_audits", ROOT / "Tools/RunCIStaticAudits.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


class CIStaticAuditsTests(unittest.TestCase):
    def test_cmake_module_enforces_all_six_audits_by_default_and_isolates_shader_codegen(self):
        root_cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
        self.assertIn("include(cmake/StaticAudits.cmake)", root_cmake)

        module = (ROOT / "cmake/StaticAudits.cmake").read_text(encoding="utf-8")
        self.assertRegex(
            module,
            r"option\s*\(\s*METALLIC_ENFORCE_CI_AUDITS_ON_BUILD\b[^)]*\bON\s*\)",
        )
        for script in (
            "Tools/CheckWorkingColor.cmake",
            "Tools/CheckShaderRegistry.cmake",
            "Tools/CheckComputeKernel.cmake",
            "Tools/CheckShaderModules.py",
            "Tools/CheckRepositoryConventions.py",
            "Tools/CheckSceneStreamingBoundary.py",
        ):
            self.assertIn(script, module)

        gated_match = re.search(r"set\s*\(\s*_gated_targets\s+([^)]+)\)", module, re.S)
        self.assertIsNotNone(gated_match)
        gated = set(gated_match.group(1).split())
        for required in (
            "MetallicDebugCore",
            "MetallicRuntimeTask",
            "MetallicRuntimeScene",
            "MetallicRuntimeRender",
            "MetallicEditor",
            "Metallic",
            "MetallicRHITests",
            "MetallicSceneTests",
        ):
            self.assertIn(required, gated)
        for forbidden in (
            "MetallicShaderCodegen",
            "MetallicShaderWarmupCore",
            "MetallicShaderCompilerBuildIdentity",
            "MetallicShaderCompiler",
            "MetallicShaderWarmup",
        ):
            self.assertNotIn(forbidden, gated)

    def test_git_hooks_preserve_lf_and_git_lfs_forwarding(self):
        gitattributes = (ROOT / ".githooks/.gitattributes").read_text(encoding="utf-8")
        self.assertIn("eol=lf", gitattributes)
        pre_push_bytes = (ROOT / ".githooks/pre-push").read_bytes()
        self.assertNotIn(b"\r\n", pre_push_bytes, ".githooks/pre-push must use LF line endings")
        pre_push = pre_push_bytes.decode("utf-8")
        self.assertIn("Tools/RunCIStaticAudits.py", pre_push)
        self.assertIn("< /dev/null", pre_push)
        self.assertIn('git lfs pre-push "$@"', pre_push)

        for hook_name in ("post-checkout", "post-commit", "post-merge"):
            raw = (ROOT / ".githooks" / hook_name).read_bytes()
            self.assertNotIn(b"\r\n", raw, f".githooks/{hook_name} must use LF line endings")
            self.assertIn(f'git lfs {hook_name} "$@"', raw.decode("utf-8"))

    def test_runner_builds_all_six_ci_audit_commands(self):
        commands = RUNNER.build_audit_commands(ROOT, "cmake", sys.executable)
        names = [name for name, _ in commands]
        self.assertEqual(
            names,
            [
                "MetallicWorkingColorAudit",
                "MetallicShaderRegistryUsageAudit",
                "MetallicComputeKernelUsageAudit",
                "MetallicShaderModuleOwnershipAudit",
                "MetallicRepositoryConventionsAudit",
                "MetallicSceneStreamingBoundaryAudit",
            ],
        )

    def test_runner_fails_loudly_when_an_audit_fails(self):
        def fake_run_one(name, command, cwd):
            if name == "MetallicRepositoryConventionsAudit":
                return name, 1, "Source/Foo.h: type BadHzb must preserve uppercase acronyms", 0.01
            return name, 0, "ok", 0.01

        stderr = io.StringIO()
        stdout = io.StringIO()
        with mock.patch.object(RUNNER, "_run_one", side_effect=fake_run_one), \
             mock.patch.object(sys, "stderr", stderr), \
             mock.patch.object(sys, "stdout", stdout):
            rc = RUNNER.run_audits(ROOT, "cmake", sys.executable)
        self.assertEqual(rc, 1)
        self.assertIn("MetallicRepositoryConventionsAudit", stderr.getvalue())
        self.assertIn("BadHzb", stderr.getvalue())

    def test_runner_passes_on_repository(self):
        cmake_executable = RUNNER.resolve_cmake(None)
        rc = RUNNER.run_audits(ROOT, cmake_executable, sys.executable)
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
