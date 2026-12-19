"""Unit and contract tests for build-time CI static audits, fast lint, and Agent/Git hooks."""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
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

    def test_antigravity_hook_and_agents_guideline_contracts(self):
        hooks_doc = json.loads((ROOT / ".agents/hooks.json").read_text(encoding="utf-8"))
        self.assertIn("ci-static-lint", hooks_doc)
        post_tool = hooks_doc["ci-static-lint"]["PostToolUse"]
        self.assertTrue(post_tool)
        matcher = post_tool[0]["matcher"]
        self.assertRegex("edit_file", matcher)
        self.assertRegex("write_file", matcher)
        command = post_tool[0]["hooks"][0]["command"]
        self.assertIn("../Tools/RunCIStaticAudits.py", command)
        self.assertIn("--hook-stdin", command)
        self.assertIn("--hook-format antigravity", command)

        agents_md = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        self.assertIn("Tools/RunCIStaticAudits.py --changed", agents_md)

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

    def test_fast_lint_detects_all_rule_families_and_passes_clean_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_cpp = root / "Source/Runtime/Render/CleanPass.cpp"
            clean_cpp.parent.mkdir(parents=True, exist_ok=True)
            clean_cpp.write_text("struct CachedHZBView {};\n", encoding="utf-8")
            self.assertEqual(RUNNER.lint_files(root, [clean_cpp]), [])

            bad_cpp = root / "Source/Runtime/Render/RenderPass/BadPass.cpp"
            bad_cpp.parent.mkdir(parents=True, exist_ok=True)
            bad_cpp.write_text(
                '#include "Editor/Panel.h"\n'
                "struct CachedHzbMipViews {\n"
                "\tint value = 0;\n"
                "};\n"
                "void f() {\n"
                "    device->createComputePipeline();\n"
                "    ComputeProgram prog;\n"
                "    SceneResourceManager mgr;\n"
                "}\n",
                encoding="utf-8",
            )

            bad_shader = root / "Shaders/Features/BadShader.slang"
            bad_shader.parent.mkdir(parents=True, exist_ok=True)
            bad_shader.write_text(
                "float luma(float3 c) { return dot(c, float3(0.2126, 0.7152, 0.0722)); }\n",
                encoding="utf-8",
            )

            bad_py = root / "Tools/BadTool.py"
            bad_py.parent.mkdir(parents=True, exist_ok=True)
            bad_py.write_text("x = obj.vtab" + "le[0]\n", encoding="utf-8")

            errors = RUNNER.lint_files(root, [bad_cpp, bad_shader, bad_py])
            joined = "\n".join(errors)
            self.assertIn("literal tab characters are forbidden", joined)
            self.assertIn("type CachedHzbMipViews must preserve uppercase", joined)
            self.assertIn('Runtime must not include upper-layer header "Editor/Panel.h"', joined)
            self.assertIn("bypasses ShaderRegistry", joined)
            self.assertIn("reintroduces retired compute executable facade", joined)
            self.assertIn("render pass streaming boundary violation", joined)
            self.assertIn("Scene-color assumption outside WorkingColor", joined)
            self.assertIn("expected exactly one module or implementing declaration", joined)
            self.assertIn("raw COM vtable pointer indexing is forbidden", joined)

    def test_hook_stdin_antigravity_and_claude_protocols(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            clean_file = root / "Source/Runtime/Task/TaskNode.h"
            clean_file.parent.mkdir(parents=True, exist_ok=True)
            clean_file.write_text("struct TaskNode {};\n", encoding="utf-8")

            bad_file = root / "Source/Runtime/Task/BadTlas.h"
            bad_file.write_text("struct MeshletTlasMask {};\n", encoding="utf-8")

            # Antigravity clean -> {}
            agy_clean = json.dumps({
                "hookEventName": "PostToolUse",
                "toolCall": {"name": "edit_file", "args": {"Path": str(clean_file)}},
            })
            stdout = io.StringIO()
            with mock.patch.object(sys, "stdout", stdout):
                rc = RUNNER.run_hook_stdin(root, hook_format="auto", stdin_text=agy_clean)
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(stdout.getvalue()), {})

            # Antigravity violation -> overwriteResult with diagnostic
            agy_bad = json.dumps({
                "hookEventName": "PostToolUse",
                "toolCall": {"name": "edit_file", "args": {"Path": str(bad_file)}},
            })
            stdout = io.StringIO()
            with mock.patch.object(sys, "stdout", stdout):
                rc = RUNNER.run_hook_stdin(root, hook_format="auto", stdin_text=agy_bad)
            self.assertEqual(rc, 0)
            parsed = json.loads(stdout.getvalue())
            self.assertEqual(list(parsed.keys()), ["overwriteResult"])
            self.assertIn("MeshletTlasMask", parsed["overwriteResult"])

            # Antigravity tool error -> never clobber
            agy_err = json.dumps({
                "hookEventName": "PostToolUse",
                "error": "edit failed",
                "toolCall": {"name": "edit_file", "args": {"Path": str(bad_file)}},
            })
            stdout = io.StringIO()
            with mock.patch.object(sys, "stdout", stdout):
                rc = RUNNER.run_hook_stdin(root, hook_format="auto", stdin_text=agy_err)
            self.assertEqual(rc, 0)
            self.assertEqual(json.loads(stdout.getvalue()), {})

            # Claude Code clean -> exit 0
            claude_clean = json.dumps({
                "hook_event_name": "PostToolUse",
                "tool_name": "Edit",
                "tool_input": {"file_path": str(clean_file)},
            })
            stderr = io.StringIO()
            with mock.patch.object(sys, "stderr", stderr):
                rc = RUNNER.run_hook_stdin(root, hook_format="auto", stdin_text=claude_clean)
            self.assertEqual(rc, 0)
            self.assertEqual(stderr.getvalue(), "")

            # Claude Code violation -> exit 2 + stderr diagnostic
            claude_bad = json.dumps({
                "hook_event_name": "PostToolUse",
                "tool_name": "Edit",
                "tool_input": {"file_path": str(bad_file)},
            })
            stderr = io.StringIO()
            with mock.patch.object(sys, "stderr", stderr):
                rc = RUNNER.run_hook_stdin(root, hook_format="auto", stdin_text=claude_bad)
            self.assertEqual(rc, 2)
            self.assertIn("MeshletTlasMask", stderr.getvalue())

    def test_cli_hook_command_executes_from_agents_directory(self):
        target = ROOT / "Source/Runtime/Render/Streamer/MeshletStreamRuntime.h"
        self.assertTrue(target.is_file())
        payload = json.dumps({
            "hookEventName": "PostToolUse",
            "toolCall": {
                "name": "edit_file",
                "args": {"Path": str(target)},
            },
        })
        completed = subprocess.run(
            [sys.executable, "-B", "../Tools/RunCIStaticAudits.py", "--root", "..", "--hook-stdin", "--hook-format", "antigravity"],
            cwd=ROOT / ".agents",
            input=payload,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertEqual(json.loads(completed.stdout), {})

    def test_runner_passes_on_repository(self):
        cmake_executable = RUNNER.resolve_cmake(None)
        rc = RUNNER.run_audits(ROOT, cmake_executable, sys.executable)
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
