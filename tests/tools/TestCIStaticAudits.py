"""Unit and contract tests for build-time CI static audits, fast lint, and Agent/Git hooks."""
from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import os
import re
import shutil
import stat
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
    def test_cmake_module_enforces_all_eight_audits_by_default_and_isolates_shader_codegen(self):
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
            "Tools/CheckPipelineInventory.py",
            "Tools/CheckUnityBuildCollisions.py",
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
        self.assertIn("--pre-push", pre_push)
        self.assertIn("< /dev/null", pre_push)
        self.assertIn('git lfs pre-push "$@"', pre_push)

        for hook_name in ("post-checkout", "post-commit", "post-merge"):
            raw = (ROOT / ".githooks" / hook_name).read_bytes()
            self.assertNotIn(b"\r\n", raw, f".githooks/{hook_name} must use LF line endings")
            self.assertIn(f'git lfs {hook_name} "$@"', raw.decode("utf-8"))

    def test_pre_push_hook_skips_broken_python_stubs_and_falls_back_cleanly(self):
        sh_exe = None
        if os.name == "nt":
            git_exe = shutil.which("git")
            if git_exe:
                git_root = Path(git_exe).resolve().parent.parent
                for rel in ("bin/sh.exe", "usr/bin/sh.exe"):
                    candidate = git_root / rel
                    if candidate.is_file():
                        sh_exe = str(candidate)
                        break
        if sh_exe is None:
            sh_exe = shutil.which("sh")
        if sh_exe is None:
            self.skipTest("POSIX sh not available")

        def write_exec(path: Path, content: str) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content.encode("utf-8"))
            path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

        def run_hook(bin_dir: Path, ref_line: str) -> subprocess.CompletedProcess[str]:
            wrapper = (
                'BIN_DIR="$1"; shift; '
                'if command -v cygpath >/dev/null 2>&1; then BIN_DIR=$(cygpath -u "$BIN_DIR"); fi; '
                'PATH="$BIN_DIR:$PATH"; export PATH; '
                'exec sh "$@"'
            )
            return subprocess.run(
                [
                    sh_exe,
                    "-c",
                    wrapper,
                    "pre-push-test",
                    str(bin_dir),
                    (ROOT / ".githooks/pre-push").as_posix(),
                    "origin",
                    "https://example.invalid/repo.git",
                ],
                input=ref_line,
                capture_output=True,
                text=True,
                check=False,
            )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp).resolve()
            repo = tmp_path / "repo"
            bin_dir = tmp_path / "bin"
            audit_log = tmp_path / "audit.log"
            lfs_log = tmp_path / "lfs.log"

            # Simulate broken Windows Store python3/python app execution alias stubs on PATH.
            stub_script = (
                "#!/bin/sh\n"
                'printf >&2 "Python was not found; run without arguments to install from the Microsoft Store.\\n"\n'
                "exit 9009\n"
            )
            write_exec(bin_dir / "python3", stub_script)
            write_exec(bin_dir / "python", stub_script)

            # Fake git + git-lfs so the hook runs offline without touching any remote.
            write_exec(
                bin_dir / "git",
                "#!/bin/sh\n"
                'if [ "${1:-}" = "rev-parse" ] && [ "${2:-}" = "--show-toplevel" ]; then\n'
                f'    printf "%s\\n" "{repo.as_posix()}"\n'
                "    exit 0\n"
                "fi\n"
                'if [ "${1:-}" = "lfs" ] && [ "${2:-}" = "pre-push" ]; then\n'
                "    shift 2\n"
                f'    printf "ARGS:%s\\n" "$*" > "{lfs_log.as_posix()}"\n'
                f'    cat >> "{lfs_log.as_posix()}"\n'
                "    exit 0\n"
                "fi\n"
                "exit 1\n",
            )
            write_exec(bin_dir / "git-lfs", "#!/bin/sh\nexit 0\n")

            real_python = Path(sys.executable).resolve().as_posix()
            venv_python = repo / ".venv/bin/python3"
            write_exec(venv_python, f'#!/bin/sh\nexec "{real_python}" "$@"\n')
            (repo / "Tools").mkdir(parents=True, exist_ok=True)
            (repo / "Tools/RunCIStaticAudits.py").write_text(
                "import pathlib, sys\n"
                f"pathlib.Path({audit_log.as_posix()!r}).write_text(' '.join(sys.argv[1:]), encoding='utf-8')\n",
                encoding="utf-8",
            )

            ref_line = "refs/heads/modernization 1111111 refs/heads/modernization 0000000\n"

            # Case 1: broken python3/python stubs on PATH fall back to repo-local .venv.
            completed = run_hook(bin_dir, ref_line)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(audit_log.read_text(encoding="utf-8"), f"--root {repo.as_posix()} --pre-push")
            lfs_output = lfs_log.read_text(encoding="utf-8")
            self.assertIn("ARGS:origin https://example.invalid/repo.git", lfs_output)
            self.assertIn(ref_line.strip(), lfs_output)

            # Case 2: without .venv and with broken stubs, fall back to uv-managed Python.
            venv_python.unlink()
            audit_log.unlink()
            lfs_log.unlink()
            write_exec(
                bin_dir / "uv",
                "#!/bin/sh\n"
                'if [ "${1:-}" = "python" ] && [ "${2:-}" = "find" ]; then\n'
                f'    printf "%s\\r\\n" "{real_python}"\n'
                "    exit 0\n"
                "fi\n"
                "exit 1\n",
            )
            completed = run_hook(bin_dir, ref_line)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            self.assertEqual(audit_log.read_text(encoding="utf-8"), f"--root {repo.as_posix()} --pre-push")
            self.assertIn(ref_line.strip(), lfs_log.read_text(encoding="utf-8"))

    def test_antigravity_hook_and_agents_guideline_contracts(self):
        hooks_doc = json.loads((ROOT / ".agents/hooks.json").read_text(encoding="utf-8"))
        self.assertIn("ci-static-lint", hooks_doc)
        post_tool = hooks_doc["ci-static-lint"]["PostToolUse"]
        self.assertTrue(post_tool)
        matcher = post_tool[0]["matcher"]
        self.assertRegex("edit_file", matcher)
        self.assertRegex("write_file", matcher)
        command = post_tool[0]["hooks"][0]["command"]
        self.assertIn("../Tools/RunPython3", command)
        self.assertNotRegex(command, r"^\s*python(?:3)?\b")
        self.assertIn("../Tools/RunCIStaticAudits.py", command)
        self.assertIn("--hook-stdin", command)
        self.assertIn("--hook-format antigravity", command)

        run_python_sh = (ROOT / "Tools/RunPython3").read_bytes()
        self.assertNotIn(b"\r\n", run_python_sh, "Tools/RunPython3 must use LF line endings")
        self.assertTrue((ROOT / "Tools/RunPython3.cmd").is_file())

        agents_md = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
        self.assertIn("Tools/RunCIStaticAudits.py --changed", agents_md)

    def test_run_python3_wrapper_skips_broken_python_stubs_and_falls_back_cleanly(self):
        payload = '{"probe":"stdin-intact"}\n'

        if os.name == "nt":
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp).resolve()
                repo = tmp_path / "repo"
                tools_dir = repo / "Tools"
                agents_dir = repo / ".agents"
                stub_bin = tmp_path / "stub_bin"
                uv_bin = tmp_path / "uv_bin"
                tools_dir.mkdir(parents=True, exist_ok=True)
                agents_dir.mkdir(parents=True, exist_ok=True)
                stub_bin.mkdir(parents=True, exist_ok=True)
                uv_bin.mkdir(parents=True, exist_ok=True)

                shutil.copyfile(ROOT / "Tools/RunPython3.cmd", tools_dir / "RunPython3.cmd")
                (tools_dir / "EchoHook.py").write_text(
                    "import json, sys\n"
                    "data = json.loads(sys.stdin.read())\n"
                    "print(json.dumps({'argv': sys.argv[1:], 'probe': data['probe']}))\n",
                    encoding="utf-8",
                )

                stub_cmd = (
                    "@echo off\r\n"
                    ">&2 echo Python was not found; run without arguments to install from the Microsoft Store.\r\n"
                    "exit /b 9009\r\n"
                )
                (stub_bin / "python3.cmd").write_bytes(stub_cmd.encode("utf-8"))
                (stub_bin / "python.cmd").write_bytes(stub_cmd.encode("utf-8"))

                real_python = Path(sys.executable).resolve()
                system_root = os.environ.get("SystemRoot", r"C:\Windows")
                base_sys_path = os.pathsep.join([
                    str(Path(system_root) / "System32"),
                    system_root,
                ])

                # Case 1: broken python3/python stubs first on PATH -> fall back to real python later on PATH.
                env_path_fallback = os.environ.copy()
                env_path_fallback["PATH"] = os.pathsep.join([
                    str(stub_bin),
                    str(real_python.parent),
                    base_sys_path,
                ])
                cmd = '"../Tools/RunPython3" -B ../Tools/EchoHook.py --ok'
                completed = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=agents_dir,
                    input=payload,
                    capture_output=True,
                    text=True,
                    env=env_path_fallback,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertEqual(json.loads(completed.stdout), {"argv": ["--ok"], "probe": "stdin-intact"})

                # Case 2: broken stubs and no real python on PATH -> fall back to uv python find.
                uv_cmd = (
                    "@echo off\r\n"
                    'if "%~1"=="python" if "%~2"=="find" (\r\n'
                    f"    echo {real_python}\r\n"
                    "    exit /b 0\r\n"
                    ")\r\n"
                    "exit /b 1\r\n"
                )
                (uv_bin / "uv.cmd").write_bytes(uv_cmd.encode("utf-8"))
                env_uv_fallback = os.environ.copy()
                env_uv_fallback["PATH"] = os.pathsep.join([
                    str(stub_bin),
                    str(uv_bin),
                    base_sys_path,
                ])
                completed = subprocess.run(
                    cmd,
                    shell=True,
                    cwd=agents_dir,
                    input=payload,
                    capture_output=True,
                    text=True,
                    env=env_uv_fallback,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertEqual(json.loads(completed.stdout), {"argv": ["--ok"], "probe": "stdin-intact"})

        sh_exe = None
        if os.name == "nt":
            git_exe = shutil.which("git")
            if git_exe:
                git_root = Path(git_exe).resolve().parent.parent
                for rel in ("bin/sh.exe", "usr/bin/sh.exe"):
                    candidate = git_root / rel
                    if candidate.is_file():
                        sh_exe = str(candidate)
                        break
        else:
            sh_exe = shutil.which("sh")

        if sh_exe is not None:
            def write_exec(path: Path, content: str) -> None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content.encode("utf-8"))
                path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp).resolve()
                repo = tmp_path / "repo"
                agents_dir = repo / ".agents"
                bin_dir = tmp_path / "bin"
                agents_dir.mkdir(parents=True, exist_ok=True)

                write_exec(repo / "Tools/RunPython3", (ROOT / "Tools/RunPython3").read_text(encoding="utf-8"))
                (repo / "Tools/EchoHook.py").write_text(
                    "import json, sys\n"
                    "data = json.loads(sys.stdin.read())\n"
                    "print(json.dumps({'argv': sys.argv[1:], 'probe': data['probe']}))\n",
                    encoding="utf-8",
                )
                stub_sh = (
                    "#!/bin/sh\n"
                    'printf >&2 "Python was not found; run without arguments to install from the Microsoft Store.\\n"\n'
                    "exit 9009\n"
                )
                write_exec(bin_dir / "python3", stub_sh)
                write_exec(bin_dir / "python", stub_sh)

                real_python = Path(sys.executable).resolve().as_posix()
                write_exec(repo / ".venv/bin/python3", f'#!/bin/sh\nexec "{real_python}" "$@"\n')

                wrapper = (
                    'BIN_DIR="$1"; shift; '
                    'if command -v cygpath >/dev/null 2>&1; then BIN_DIR=$(cygpath -u "$BIN_DIR"); fi; '
                    'PATH="$BIN_DIR:$PATH"; export PATH; '
                    'exec sh -c "$1"'
                )
                completed = subprocess.run(
                    [sh_exe, "-c", wrapper, "run-python3-test", str(bin_dir), '"../Tools/RunPython3" -B ../Tools/EchoHook.py --ok'],
                    cwd=agents_dir,
                    input=payload,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(completed.returncode, 0, completed.stderr)
                self.assertEqual(json.loads(completed.stdout), {"argv": ["--ok"], "probe": "stdin-intact"})

    def test_runner_builds_all_eight_ci_audit_commands(self):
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
                "MetallicPipelineInventoryAudit",
                "MetallicUnityBuildCollisionAudit",
            ],
        )

    def test_pipeline_inventory_audit_catches_drift_dangling_edges_and_missing_refs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "tests/rhi").mkdir(parents=True, exist_ok=True)
            (root / "Pipelines/Samples").mkdir(parents=True, exist_ok=True)
            (root / "Source/Runtime/Render").mkdir(parents=True, exist_ok=True)

            final_blit_cpp = root / "tests/rhi/FinalBlitTests.cpp"
            final_blit_cpp.write_text(
                'const std::unordered_map<std::string, ExpectedPresentation> expectedSources{\n'
                '    {"demo.metallic_graph.json", "FogComposite.color"},\n'
                '};\n',
                encoding="utf-8",
            )
            valid_graph = {
                "nodes": [
                    {"id": 1, "name": "Deferred", "type": "VisibilityBufferDeferredPass", "properties": {"outputLinear": True}},
                    {"id": 2, "name": "FogComposite", "type": "VolumetricFogCompositePass", "properties": {}},
                    {"id": 3, "name": "AutoExposure", "type": "AutoExposurePass", "properties": {}},
                    {"id": 4, "name": "ColorGrading", "type": "ColorGradingLUTPass", "properties": {"toneCurve": "aces2"}},
                    {"id": 5, "name": "FinalBlit", "type": "FinalBlitPass", "properties": {}},
                ],
                "edges": [
                    {"id": 1, "src": "Deferred.color", "dst": "FogComposite.sceneColor"},
                    {"id": 2, "src": "FogComposite.color", "dst": "AutoExposure.source"},
                    {"id": 3, "src": "AutoExposure.color", "dst": "FinalBlit.source"},
                    {"id": 4, "src": "ColorGrading.lut", "dst": "FinalBlit.lut"},
                ],
                "outputs": [],
            }
            graph_path = root / "Pipelines/Samples/demo.metallic_graph.json"
            graph_path.write_text(json.dumps(valid_graph), encoding="utf-8")
            sample_cpp = root / "Source/Runtime/Render/SampleRef.cpp"
            sample_cpp.write_text('const char* p = "Pipelines/Samples/demo.metallic_graph.json";\n', encoding="utf-8")
            self.assertEqual(RUNNER.lint_files(root, [graph_path, sample_cpp]), [])

            # Mutate graph to insert DLSSSR before AutoExposure without updating FinalBlitTests.cpp
            # and add a dangling edge + missing Source/ reference.
            drifted_graph = json.loads(graph_path.read_text(encoding="utf-8"))
            drifted_graph["nodes"].append({"id": 6, "name": "DLSSSR", "type": "StreamlineDLSSSRPass", "properties": {}})
            drifted_graph["edges"][1] = {"id": 2, "src": "FogComposite.color", "dst": "DLSSSR.inputColor"}
            drifted_graph["edges"].append({"id": 5, "src": "DLSSSR.color", "dst": "AutoExposure.source"})
            drifted_graph["edges"].append({"id": 6, "src": "GhostNode.out", "dst": "FogComposite.extra"})
            graph_path.write_text(json.dumps(drifted_graph), encoding="utf-8")
            sample_cpp.write_text('const char* p = "Pipelines/Samples/missing_graph.metallic_graph.json";\n', encoding="utf-8")

            errors = RUNNER.lint_files(root, [graph_path, sample_cpp])
            joined = "\n".join(errors)
            self.assertIn("AutoExposure.source must have exactly the expected source", joined)
            self.assertIn("dangling edge src 'GhostNode.out'", joined)
            self.assertIn("missing_graph.metallic_graph.json", joined)

            # Antigravity PostToolUse hook must intercept the drifted pipeline edit immediately.
            hook_payload = json.dumps({
                "hookEventName": "PostToolUse",
                "toolCall": {"name": "edit_file", "args": {"Path": str(graph_path)}},
            })
            stdout = io.StringIO()
            with mock.patch.object(sys, "stdout", stdout):
                rc = RUNNER.run_hook_stdin(root, hook_format="auto", stdin_text=hook_payload)
            self.assertEqual(rc, 0)
            parsed = json.loads(stdout.getvalue())
            self.assertIn("overwriteResult", parsed)
            self.assertIn("AutoExposure.source", parsed["overwriteResult"])

    def test_unity_build_collision_audit_catches_collisions_and_allows_overloads_and_skips(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            (root / "CMakeLists.txt").write_text("set(METALLIC_UNITY_BATCH_SIZE 2 CACHE STRING \"\")\n", encoding="utf-8")
            (root / "Source").mkdir(parents=True, exist_ok=True)
            (root / "Source/CMakeLists.txt").write_text(
                "add_library(MetallicRuntimeRender STATIC\n"
                "    AlphaResources.cpp\n"
                "    BetaResources.cpp\n"
                "    GammaResources.cpp\n"
                "    SkippedResources.cpp\n"
                ")\n"
                "set_source_files_properties(SkippedResources.cpp PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)\n"
                "metallic_enable_unity_build(MetallicRuntimeRender)\n",
                encoding="utf-8",
            )
            alpha = root / "Source/AlphaResources.cpp"
            beta = root / "Source/BetaResources.cpp"
            gamma = root / "Source/GammaResources.cpp"
            skipped = root / "Source/SkippedResources.cpp"

            # Valid: distinct inner namespaces, valid C++ overload, macro continuations, and skipped TU.
            alpha.write_text(
                "namespace metallic::render {\n"
                "namespace {\n"
                "#define CHECK_IT(x) \\\n"
                "    const int localMacroVar = (x);\n"
                "namespace alpha_detail {\n"
                "constexpr float kMaxHalf = 65504.0f;\n"
                "}\n"
                "void helper(int x) { (void)x; }\n"
                "} // namespace\n"
                "} // namespace metallic::render\n",
                encoding="utf-8",
            )
            beta.write_text(
                "namespace metallic::render {\n"
                "namespace {\n"
                "#define CHECK_IT(x) \\\n"
                "    const int localMacroVar = (x);\n"
                "namespace beta_detail {\n"
                "constexpr float kMaxHalf = 65504.0f;\n"
                "}\n"
                "void helper(float x) { (void)x; }\n"
                "} // namespace\n"
                "} // namespace metallic::render\n",
                encoding="utf-8",
            )
            gamma.write_text(
                "namespace metallic::render {\n"
                "namespace {\n"
                "constexpr int kOnlyGamma = 1;\n"
                "} // namespace\n"
                "} // namespace metallic::render\n",
                encoding="utf-8",
            )
            skipped.write_text(
                "namespace metallic::render {\n"
                "namespace {\n"
                "void helper(int x) { (void)x; }\n"
                "} // namespace\n"
                "} // namespace metallic::render\n",
                encoding="utf-8",
            )
            self.assertEqual(RUNNER.lint_files(root, [alpha, beta, gamma, skipped]), [])

            # Introduce same-batch collision (Alpha vs Beta) AND cross-batch Source/ collision (Alpha vs Gamma).
            alpha.write_text(
                "namespace metallic::render {\n"
                "namespace {\n"
                "constexpr float kMaxHalf = 65504.0f;\n"
                "size_t alignUp(size_t v, size_t a) { return v + a; }\n"
                "} // namespace\n"
                "} // namespace metallic::render\n",
                encoding="utf-8",
            )
            beta.write_text(
                "namespace metallic::render {\n"
                "namespace {\n"
                "constexpr float kMaxHalf = 65504.0f;\n"
                "} // namespace\n"
                "} // namespace metallic::render\n",
                encoding="utf-8",
            )
            gamma.write_text(
                "namespace metallic::render {\n"
                "namespace {\n"
                "size_t alignUp(size_t value, size_t alignment) { return value + alignment; }\n"
                "} // namespace\n"
                "} // namespace metallic::render\n",
                encoding="utf-8",
            )

            errors = RUNNER.lint_files(root, [beta, gamma])
            joined = "\n".join(errors)
            self.assertIn("Unity Build collision in MetallicRuntimeRender (unity_0)", joined)
            self.assertIn("kMaxHalf", joined)
            self.assertIn("cross-batch Unity Build collision risk in MetallicRuntimeRender", joined)
            self.assertIn("alignUp(size_t,size_t)", joined)

            # Antigravity PostToolUse hook must intercept a newly introduced Unity collision immediately.
            hook_payload = json.dumps({
                "hookEventName": "PostToolUse",
                "toolCall": {"name": "edit_file", "args": {"Path": str(beta)}},
            })
            stdout = io.StringIO()
            with mock.patch.object(sys, "stdout", stdout):
                rc = RUNNER.run_hook_stdin(root, hook_format="auto", stdin_text=hook_payload)
            self.assertEqual(rc, 0)
            parsed = json.loads(stdout.getvalue())
            self.assertIn("overwriteResult", parsed)
            self.assertIn("kMaxHalf", parsed["overwriteResult"])

    def test_select_push_contract_tests_routes_by_changed_paths(self):
        self.assertEqual(RUNNER.select_push_contract_tests(ROOT, ["Source/Runtime/Render/Foo.cpp"], sys.executable), [])

        wf = [name for name, _ in RUNNER.select_push_contract_tests(ROOT, [".github/workflows/CPU.yml"], sys.executable)]
        self.assertEqual(wf, ["MetallicCPUWorkflowTests", "MetallicCIPresetTests"])

        gem = [name for name, _ in RUNNER.select_push_contract_tests(
            ROOT, ["Asset/Characters/Gemini/Toon/GeminiToonOptimized_Hair.glb"], sys.executable)]
        self.assertEqual(gem, ["MetallicGeminiCharacterTests"])

        aud = [name for name, _ in RUNNER.select_push_contract_tests(ROOT, ["Tools/CheckPipelineInventory.py"], sys.executable)]
        self.assertEqual(
            aud,
            [
                "MetallicFinalBlitPipelineInventoryTests",
                "MetallicCIStaticAuditsTests",
                "MetallicRepositoryConventionsTests",
                "MetallicShaderModuleOwnershipTests",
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
        hooks_doc = json.loads((ROOT / ".agents/hooks.json").read_text(encoding="utf-8"))
        hook_command = hooks_doc["ci-static-lint"]["PostToolUse"][0]["hooks"][0]["command"]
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
            hook_command,
            shell=True,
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
