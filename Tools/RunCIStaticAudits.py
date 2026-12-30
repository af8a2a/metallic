"""Run all 8 CI static source, shader, color, boundary, pipeline, and Unity-build audits."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time


_TOOLS_DIR = Path(__file__).resolve().parent

_WORKING_COLOR_RE = re.compile(r"0\.2126|0\.7152|0\.0722|sRGB_2_AP1")
_SHADER_REGISTRY_ALLOWLIST_RE = re.compile(
    r"^(?:Source/Tools/ShaderPipelineBench\.cpp"
    r"|Source/Runtime/Render/GAPI/.*"
    r"|Source/Runtime/Render/Core/(?:SlangCompiler(?:Api)?\.(?:cpp|h)|NativeShaderWarmup\.cpp|ShaderRegistry(?:Compiler)?\.cpp|ShaderRegistry\.h))$"
)
_SHADER_REGISTRY_FORBIDDEN_RE = re.compile(
    r"compileSlangShaderToSpirv[ \r\n\t]*\("
    r"|(?:->|\.)[ \r\n\t]*create(?:ShaderModule|ComputePipeline|GraphicsPipeline|GraphicsShaderObjectProgram|PipelineCache)[ \r\n\t]*\("
    r"|vkCreate(?:ShaderModule|ComputePipelines|GraphicsPipelines|ShadersEXT)[ \r\n\t]*\("
    r"|vkGetShaderBinaryDataEXT[ \r\n\t]*\("
)
_COMPUTE_KERNEL_RETIRED_RE = re.compile(r"ComputeProgram|getComputeProgram|TestComputeProgram")
_COMPUTE_KERNEL_ADAPTER_RE = re.compile(r"ComputeResourceEncoder|ComputeDispatchBinding|ComputeResourceLayout")
_STREAMING_BOUNDARY_RE = re.compile(
    r"\b(?:SceneResourceManager|stbi_load|acquireStream|beginTextureStreaming|"
    r"uploadMaterialTextures|beginPrepareAsync|pumpPrepareAsync|cmdBeginFrame|"
    r"cmdPreTraversal|cmdPostTraversal|cmdEndFrame)\b"
)
_COMMENTS_AND_STRINGS_RE = re.compile(
    r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*', re.S
)
_COMMENTS_ONLY_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)


def _load_sibling_module(name: str, filename: str):
    path = _TOOLS_DIR / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _preserve_newlines(text: str) -> str:
    return re.sub(r"[^\n]", " ", text)


def _strip_comments_preserve_lines(text: str) -> str:
    return _COMMENTS_ONLY_RE.sub(lambda m: _preserve_newlines(m.group(0)), text)


def _strip_comments_keep_strings_preserve_lines(text: str) -> str:
    return _COMMENTS_AND_STRINGS_RE.sub(
        lambda m: _preserve_newlines(m.group(0)) if m.group(0).startswith(("//", "/*")) else m.group(0),
        text,
    )


def _strip_comments_and_strings_preserve_lines(text: str) -> str:
    return _COMMENTS_AND_STRINGS_RE.sub(
        lambda m: '""' if m.group(0).startswith(('"', "'")) and "\n" not in m.group(0)
        else _preserve_newlines(m.group(0)),
        text,
    )


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def resolve_cmake(explicit_cmake: str | None) -> str:
    if explicit_cmake:
        return explicit_cmake
    found = shutil.which("cmake")
    if found:
        return found
    for candidate in (
        Path("C:/Program Files/CMake/bin/cmake.exe"),
        Path("C:/Program Files (x86)/CMake/bin/cmake.exe"),
    ):
        if candidate.is_file():
            return str(candidate)
    raise FileNotFoundError(
        "cmake executable not found on PATH; pass --cmake <path> or add CMake to PATH"
    )


def build_audit_commands(root: Path, cmake_executable: str, python_executable: str) -> list[tuple[str, list[str]]]:
    root_str = str(root)
    return [
        (
            "MetallicWorkingColorAudit",
            [cmake_executable, f"-DSOURCE_DIRECTORY={root_str}", "-P", str(root / "Tools/CheckWorkingColor.cmake")],
        ),
        (
            "MetallicShaderRegistryUsageAudit",
            [cmake_executable, f"-DSOURCE_DIRECTORY={root_str}", "-P", str(root / "Tools/CheckShaderRegistry.cmake")],
        ),
        (
            "MetallicComputeKernelUsageAudit",
            [cmake_executable, f"-DSOURCE_DIRECTORY={root_str}", "-P", str(root / "Tools/CheckComputeKernel.cmake")],
        ),
        (
            "MetallicShaderModuleOwnershipAudit",
            [python_executable, "-B", str(root / "Tools/CheckShaderModules.py"), "--root", root_str],
        ),
        (
            "MetallicRepositoryConventionsAudit",
            [python_executable, "-B", str(root / "Tools/CheckRepositoryConventions.py"), "--root", root_str],
        ),
        (
            "MetallicSceneStreamingBoundaryAudit",
            [python_executable, "-B", str(root / "Tools/CheckSceneStreamingBoundary.py")],
        ),
        (
            "MetallicPipelineInventoryAudit",
            [python_executable, "-B", str(root / "Tools/CheckPipelineInventory.py"), "--root", root_str],
        ),
        (
            "MetallicUnityBuildCollisionAudit",
            [python_executable, "-B", str(root / "Tools/CheckUnityBuildCollisions.py"), "--root", root_str],
        ),
    ]


def _run_one(name: str, command: list[str], cwd: Path) -> tuple[str, int, str, float]:
    start = time.monotonic()
    completed = subprocess.run(
        command,
        cwd=cwd,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    elapsed = time.monotonic() - start
    combined = "\n".join(part.strip() for part in (completed.stdout, completed.stderr) if part and part.strip())
    return name, completed.returncode, combined, elapsed


def run_audits(root: Path, cmake_executable: str, python_executable: str) -> int:
    root = root.resolve()
    commands = build_audit_commands(root, cmake_executable, python_executable)
    order = {name: index for index, (name, _) in enumerate(commands)}
    results: list[tuple[str, int, str, float]] = []

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(commands)) as executor:
        futures = [executor.submit(_run_one, name, command, root) for name, command in commands]
        for future in as_completed(futures):
            results.append(future.result())
    total_elapsed = time.monotonic() - started

    results.sort(key=lambda item: order[item[0]])
    failures: list[tuple[str, int, str, float]] = []
    for name, returncode, output, elapsed in results:
        if returncode == 0:
            print(f"[PASS] {name} ({elapsed:.2f}s)")
        else:
            failures.append((name, returncode, output, elapsed))
            print(f"[FAIL] {name} (exit {returncode}, {elapsed:.2f}s)", file=sys.stderr)
            if output:
                print(output, file=sys.stderr)

    if failures:
        names = ", ".join(item[0] for item in failures)
        print(
            f"CI static audit gate failed ({len(failures)}/{len(results)} failed in {total_elapsed:.2f}s): {names}",
            file=sys.stderr,
        )
        return 1

    print(f"All {len(results)} CI static audits passed ({total_elapsed:.2f}s wall)")
    return 0


def _normalize_target_paths(root: Path, raw_paths: list[str | Path]) -> list[tuple[Path, str]]:
    resolved_root = root.resolve()
    seen: set[str] = set()
    normalized: list[tuple[Path, str]] = []
    for raw in raw_paths:
        if not raw:
            continue
        candidate = Path(raw)
        if not candidate.is_absolute():
            candidate = resolved_root / candidate
        try:
            resolved = candidate.resolve()
            rel = resolved.relative_to(resolved_root).as_posix()
        except ValueError:
            continue
        if rel in seen or not resolved.is_file():
            continue
        seen.add(rel)
        normalized.append((resolved, rel))
    return normalized


def collect_changed_files(root: Path) -> list[Path]:
    resolved_root = root.resolve()
    completed = subprocess.run(
        ["git", "status", "--porcelain", "-z"],
        cwd=resolved_root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=True,
    )
    tokens = completed.stdout.decode("utf-8", errors="replace").split("\0")
    paths: list[Path] = []
    index = 0
    while index < len(tokens):
        entry = tokens[index]
        index += 1
        if not entry or len(entry) < 4:
            continue
        status = entry[:2]
        rel = entry[3:]
        if "R" in status or "C" in status:
            # In porcelain -z, rename/copy emits destination first, then original source path.
            index += 1
        if status.strip() == "D" or status[1] == "D":
            continue
        candidate = resolved_root / rel
        if candidate.is_file():
            paths.append(candidate)
    return paths


def collect_push_changed_files(root: Path) -> list[str]:
    """Return repo-relative POSIX paths changed in commits pending push."""
    resolved_root = root.resolve()
    ref_ranges = (
        "@{upstream}..HEAD",
        "origin/modernization..HEAD",
        "origin/main..HEAD",
    )
    for ref_range in ref_ranges:
        completed = subprocess.run(
            ["git", "diff", "--name-only", ref_range],
            cwd=resolved_root,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if completed.returncode == 0:
            return [line.strip().replace("\\", "/") for line in completed.stdout.splitlines() if line.strip()]

    fallback = subprocess.run(
        ["git", "diff-tree", "--no-commit-id", "--name-only", "-r", "HEAD"],
        cwd=resolved_root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if fallback.returncode == 0:
        return [line.strip().replace("\\", "/") for line in fallback.stdout.splitlines() if line.strip()]
    return []


def select_push_contract_tests(root: Path, changed_paths: list[str], python_executable: str) -> list[tuple[str, list[str]]]:
    """Select fast path-scoped CPU Python contract tests for pre-push verification."""
    root = root.resolve()
    normalized = [p.replace("\\", "/") for p in changed_paths]
    selected: list[tuple[str, str]] = []
    seen: set[str] = set()

    def add_test(name: str, rel_script: str) -> None:
        if name not in seen and (root / rel_script).is_file():
            seen.add(name)
            selected.append((name, rel_script))

    if any(
        p.startswith(".github/workflows/")
        or p in {
            "scripts/RunCPULane.ps1",
            "scripts/ComputeDependencyCacheKey.ps1",
            "CMakePresets.json",
            "requirements-cpu.txt",
            "tests/perf/TestCPUWorkflow.py",
            "tests/perf/TestCIPreset.py",
        }
        for p in normalized
    ):
        add_test("MetallicCPUWorkflowTests", "tests/perf/TestCPUWorkflow.py")
        add_test("MetallicCIPresetTests", "tests/perf/TestCIPreset.py")

    if any(
        p in {"tests/perf/TestFinalBlitPipelineInventory.py", "Tools/CheckPipelineInventory.py"}
        for p in normalized
    ):
        add_test("MetallicFinalBlitPipelineInventoryTests", "tests/perf/TestFinalBlitPipelineInventory.py")

    if any(
        p.startswith((".githooks/", "Tools/Check", "Tools/RunPython3"))
        or p in {
            "Tools/RunCIStaticAudits.py",
            ".agents/hooks.json",
            "cmake/StaticAudits.cmake",
            "tests/tools/TestCIStaticAudits.py",
            "tests/tools/TestRepositoryConventions.py",
            "tests/tools/TestShaderModules.py",
        }
        for p in normalized
    ):
        add_test("MetallicCIStaticAuditsTests", "tests/tools/TestCIStaticAudits.py")
        add_test("MetallicRepositoryConventionsTests", "tests/tools/TestRepositoryConventions.py")
        add_test("MetallicShaderModuleOwnershipTests", "tests/tools/TestShaderModules.py")

    if any(
        p.startswith((
            "Asset/Characters/Gemini/",
            "Asset/LookDev/GroomShowcase/LocalCharacters/Gemini",
            "Tools/ToonCharacter/",
        ))
        or p in {"Tools/BuildGeminiToonBase.py", "tests/tools/TestGeminiCharacter.py"}
        for p in normalized
    ):
        add_test("MetallicGeminiCharacterTests", "tests/tools/TestGeminiCharacter.py")

    return [(name, [python_executable, "-B", str(root / rel)]) for name, rel in selected]


def run_push_contract_tests(
    root: Path,
    python_executable: str,
    changed_paths: list[str] | None = None,
) -> int:
    root = root.resolve()
    changed = collect_push_changed_files(root) if changed_paths is None else changed_paths
    commands = select_push_contract_tests(root, changed, python_executable)
    if not commands:
        return 0

    order = {name: index for index, (name, _) in enumerate(commands)}
    results: list[tuple[str, int, str, float]] = []
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=len(commands)) as executor:
        futures = [executor.submit(_run_one, name, command, root) for name, command in commands]
        for future in as_completed(futures):
            results.append(future.result())
    total_elapsed = time.monotonic() - started
    results.sort(key=lambda item: order[item[0]])

    failures: list[tuple[str, int, str, float]] = []
    for name, returncode, output, elapsed in results:
        if returncode == 0:
            print(f"[PASS] {name} ({elapsed:.2f}s)")
        elif returncode == 77:
            print(f"[SKIP] {name} ({elapsed:.2f}s): {output or 'optional Python dependency missing'}")
        else:
            failures.append((name, returncode, output, elapsed))
            print(f"[FAIL] {name} (exit {returncode}, {elapsed:.2f}s)", file=sys.stderr)
            if output:
                print(output, file=sys.stderr)

    if failures:
        names = ", ".join(item[0] for item in failures)
        print(
            f"Pre-push CPU contract tests failed ({len(failures)}/{len(results)} failed in {total_elapsed:.2f}s): {names}",
            file=sys.stderr,
        )
        return 1

    print(f"All {len(results)} path-scoped pre-push contract test(s) passed ({total_elapsed:.2f}s wall)")
    return 0


def lint_files(root: Path, target_paths: list[str | Path]) -> list[str]:
    """Fast file-scoped lint covering all 8 CI static audit rule families."""
    resolved_root = root.resolve()
    targets = _normalize_target_paths(resolved_root, target_paths)
    if not targets:
        return []

    conventions = _load_sibling_module("repo_conventions", "CheckRepositoryConventions.py")
    errors: list[str] = []
    checked_rhi_contracts = False
    checked_clang_format = False
    checked_warmup_isolation = False
    checked_licenses = False
    shader_targets: set[str] = set()

    for path, rel in targets:
        suffix = path.suffix
        raw = path.read_text(encoding="utf-8-sig", errors="replace")

        # 1. Repository conventions (source/shader/test files)
        if (
            rel.startswith(("Source/", "Shaders/", "tests/"))
            and suffix in {".h", ".cpp", ".slang"}
            and not rel.startswith(conventions.VENDOR_SOURCE_PREFIXES)
        ):
            tab_pos = raw.find("\t")
            if tab_pos != -1:
                line = _line_number(raw, tab_pos)
                errors.append(f"{rel}:{line}: error: literal tab characters are forbidden; use 4-space indentation")

            if rel not in conventions.LEGACY_FILENAMES:
                stem = path.stem
                starts_valid = stem[:1].isupper() or stem.startswith(("glTF", "sRGB", "scRGB"))
                if "_" in stem or not starts_valid:
                    errors.append(
                        f"{rel}:1: error: filename must use PascalCase (preserving glTF/sRGB/scRGB prefixes)"
                    )
                elif conventions.has_miscased_acronym(stem):
                    errors.append(
                        f"{rel}:1: error: filename must preserve uppercase technical/component acronyms "
                        "(e.g. CPU, GPU, BSDF, RTXDI, VSM)"
                    )

            no_strings = _strip_comments_and_strings_preserve_lines(raw)
            for match in conventions.TYPE_DECL_RE.finditer(no_strings):
                type_name = match.group(1)
                if type_name not in conventions.LEGACY_TYPE_NAMES and conventions.has_miscased_acronym(type_name):
                    line = _line_number(no_strings, match.start(1))
                    errors.append(
                        f"{rel}:{line}: error: type {type_name} must preserve uppercase technical/component acronyms"
                    )

            if suffix in {".h", ".cpp"}:
                code_with_includes = _strip_comments_keep_strings_preserve_lines(raw)
                for match in conventions.INCLUDE_RE.finditer(code_with_includes):
                    inc = match.group(1)
                    line = _line_number(code_with_includes, match.start())
                    if rel.startswith("Source/Runtime/") and inc.startswith(("Editor/", "LookDev/", "Samples/", "Tools/")):
                        errors.append(f'{rel}:{line}: error: Runtime must not include upper-layer header "{inc}"')
                    if rel.startswith("Source/Runtime/Task/") and inc.startswith(("Runtime/Scene/", "Runtime/Render/", "Runtime/Debug/")):
                        errors.append(f'{rel}:{line}: error: Runtime/Task must remain independent of "{inc}"')
                    if rel.startswith("Source/Runtime/Render/GAPI/") and suffix == ".h" and inc.startswith(
                        ("Runtime/Render/Core/", "Runtime/Render/RenderGraph/", "Runtime/Render/RenderPass/", "Editor/")
                    ):
                        errors.append(f'{rel}:{line}: error: GAPI header must not include upper-layer header "{inc}"')
                    if rel.startswith("Source/Editor/") and (inc.startswith("vulkan/") or inc == "volk.h" or inc.endswith("/volk.h")):
                        errors.append(
                            f'{rel}:{line}: error: Editor must not include raw Vulkan/volk header "{inc}"; '
                            "route through GAPI/VulkanImGuiBackend"
                        )

        # Repository convention contract files
        if not checked_rhi_contracts and rel in {
            "Source/Runtime/Render/GAPI/RHITypes.h",
            "Source/Runtime/Render/GAPI/RHI.h",
            "Source/Runtime/Render/Streamer/UploadStreamer.h",
        }:
            checked_rhi_contracts = True
            errors.extend(conventions.check_rhi_and_streamer_contracts(resolved_root))

        if not checked_clang_format and rel == ".clang-format":
            checked_clang_format = True
            errors.extend(conventions.check_clang_format(resolved_root))

        if not checked_warmup_isolation and rel in {
            "cmake/ShaderWarmup.cmake",
            "CMakePresets.json",
            "Source/CMakeLists.txt",
        }:
            checked_warmup_isolation = True
            errors.extend(conventions.check_shader_warmup_isolation(resolved_root))

        if not checked_licenses and rel in conventions.REQUIRED_LICENSES:
            checked_licenses = True
            errors.extend(conventions.check_licenses(resolved_root))

        if (
            rel.startswith(("Tools/", "tests/"))
            and suffix == ".py"
            and rel not in {
                "Tools/CheckRepositoryConventions.py",
                "tests/tools/TestRepositoryConventions.py",
                "Tools/RunCIStaticAudits.py",
                "tests/tools/TestCIStaticAudits.py",
            }
        ):
            match = re.search(r"\bvtable\s*\[", raw)
            if match:
                line = _line_number(raw, match.start())
                errors.append(
                    f"{rel}:{line}: error: raw COM vtable pointer indexing is forbidden; invoke slangc CLI targets instead"
                )

        # 2. WorkingColor audit (Shaders/Features/*.slang, Shaders/Modules/*.slang)
        if (
            suffix == ".slang"
            and rel.startswith(("Shaders/Features/", "Shaders/Modules/"))
            and not rel.endswith("/Core/WorkingColor.slang")
            and "/Modules/RTXCRHair/" not in f"/{rel}"
            and "/Modules/VkGltfBSDF/" not in f"/{rel}"
        ):
            stripped = _strip_comments_preserve_lines(raw)
            match = _WORKING_COLOR_RE.search(stripped)
            if match:
                line = _line_number(stripped, match.start())
                errors.append(
                    f"{rel}:{line}: error: Scene-color assumption outside WorkingColor ({match.group(0)}); "
                    "use Metallic.WorkingColor::luminance"
                )

        # 3. ShaderRegistry usage audit (Source/ & Tools/ C++)
        if suffix in {".cpp", ".h"} and rel.startswith(("Source/", "Tools/")) and not _SHADER_REGISTRY_ALLOWLIST_RE.match(rel):
            stripped = _strip_comments_and_strings_preserve_lines(raw)
            match = _SHADER_REGISTRY_FORBIDDEN_RE.search(stripped)
            if match:
                line = _line_number(stripped, match.start())
                errors.append(
                    f"{rel}:{line}: error: bypasses ShaderRegistry ({match.group(0).strip()}); "
                    "acquire shaders/pipelines through its unified API"
                )

        # 4. ComputeKernel usage audit (Source/ C++)
        if suffix in {".cpp", ".h"} and rel.startswith("Source/"):
            stripped = _strip_comments_and_strings_preserve_lines(raw)
            match = _COMPUTE_KERNEL_RETIRED_RE.search(stripped)
            if match:
                line = _line_number(stripped, match.start())
                errors.append(
                    f"{rel}:{line}: error: reintroduces retired compute executable facade ({match.group(0)})"
                )
            if rel.endswith(("/Core/ComputeKernel.h", "/Core/ComputeKernel.cpp")):
                adapter_match = _COMPUTE_KERNEL_ADAPTER_RE.search(stripped)
                if adapter_match:
                    line = _line_number(stripped, adapter_match.start())
                    errors.append(
                        f"{rel}:{line}: error: ComputeKernel must not depend on resource-input migration adapter "
                        f"({adapter_match.group(0)})"
                    )

        # 5. SceneStreamingBoundary audit (Source/Runtime/Render/RenderPass/)
        if suffix in {".cpp", ".h"} and rel.startswith("Source/Runtime/Render/RenderPass/"):
            for line_num, line_text in enumerate(raw.splitlines(), 1):
                match = _STREAMING_BOUNDARY_RE.search(line_text)
                if match:
                    errors.append(
                        f"{rel}:{line_num}: error: render pass streaming boundary violation ({match.group(0)})"
                    )

        # Track shader files for exact module-ownership audit
        if suffix in {".slang", ".hlsli"} and rel.startswith(("Shaders/", "tests/")):
            shader_targets.add(rel)

    # 6. ShaderModuleOwnership audit (run exact module graph check only when shader files are linted)
    if shader_targets:
        shader_modules = _load_sibling_module("shader_module_audit", "CheckShaderModules.py")
        with contextlib.redirect_stdout(io.StringIO()):
            all_shader_errors = shader_modules.check(resolved_root)
        for err in all_shader_errors:
            if any(err.startswith(f"{rel}:") or rel in err for rel in shader_targets):
                errors.append(err)

    # 7. Pipeline inventory, presentation, edge integrity, and Source/ references
    target_rels = {rel for _, rel in targets}
    pipeline_targets = {
        rel
        for rel in target_rels
        if (rel.startswith("Pipelines/") and rel.endswith(".metallic_graph.json"))
        or rel == "tests/rhi/FinalBlitTests.cpp"
        or (rel.startswith("Source/") and Path(rel).suffix in {".h", ".cpp"})
    }
    if pipeline_targets and (_TOOLS_DIR / "CheckPipelineInventory.py").is_file():
        pipeline_audit = _load_sibling_module("pipeline_inventory_audit", "CheckPipelineInventory.py")
        errors.extend(pipeline_audit.check(resolved_root, target_files=pipeline_targets))

    # 8. Unity Build anonymous-namespace symbol collision check
    unity_cmake_touched = bool(target_rels & {"CMakeLists.txt", "Source/CMakeLists.txt", "tests/CMakeLists.txt"})
    unity_cpp_targets = {
        rel
        for rel in target_rels
        if rel.startswith(("Source/", "tests/")) and Path(rel).suffix in {".cpp", ".cc", ".cxx"}
    }
    if (unity_cmake_touched or unity_cpp_targets) and (_TOOLS_DIR / "CheckUnityBuildCollisions.py").is_file():
        unity_audit = _load_sibling_module("unity_collision_audit", "CheckUnityBuildCollisions.py")
        errors.extend(
            unity_audit.check(
                resolved_root,
                target_files=None if unity_cmake_touched else unity_cpp_targets,
            )
        )

    return errors


def _extract_hook_file_paths(payload: dict) -> list[str]:
    paths: list[str] = []

    def add(value) -> None:
        if isinstance(value, str) and value.strip():
            paths.append(value.strip())

    # Antigravity PostToolUse payload: {"toolCall": {"name": ..., "args": {"Path": ...}}}
    tool_call = payload.get("toolCall")
    if isinstance(tool_call, dict):
        args = tool_call.get("args")
        if isinstance(args, dict):
            for key in ("Path", "TargetFile", "file_path", "path"):
                add(args.get(key))

    # Claude Code PostToolUse payload: {"tool_name": ..., "tool_input": {"file_path": ...}}
    tool_input = payload.get("tool_input")
    if isinstance(tool_input, dict):
        for key in ("file_path", "path", "Path", "TargetFile"):
            add(tool_input.get(key))

    return paths


def _detect_hook_format(payload: dict, requested_format: str) -> str:
    if requested_format != "auto":
        return requested_format
    if "toolCall" in payload or "hookEventName" in payload:
        return "antigravity"
    return "claude"


def run_hook_stdin(root: Path, hook_format: str = "auto", stdin_text: str | None = None) -> int:
    raw = sys.stdin.read() if stdin_text is None else stdin_text
    if not raw.strip():
        if hook_format == "antigravity":
            print("{}")
        return 0
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        if hook_format == "antigravity":
            print("{}")
        return 0
    if not isinstance(payload, dict):
        if hook_format == "antigravity":
            print("{}")
        return 0

    resolved_format = _detect_hook_format(payload, hook_format)
    # Never clobber an existing tool execution error.
    if payload.get("error"):
        if resolved_format == "antigravity":
            print("{}")
        return 0

    # Prefer explicit root; fall back to workspace/cwd from hook payload when needed.
    effective_root = root.resolve()
    file_paths = _extract_hook_file_paths(payload)
    errors = lint_files(effective_root, file_paths)

    if resolved_format == "antigravity":
        if not errors:
            print("{}")
        else:
            message = (
                "File edit completed, BUT CI static lint detected violation(s) "
                "(fix now before building or pushing):\n"
                + "\n".join(errors)
            )
            print(json.dumps({"overwriteResult": message}, ensure_ascii=False))
        return 0

    # Claude Code PostToolUse contract: exit 2 with stderr feeds diagnostics back to Claude immediately.
    if not errors:
        return 0
    print(
        "CI static lint violation(s) detected in edited file (fix before building or pushing):\n"
        + "\n".join(errors),
        file=sys.stderr,
    )
    return 2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cmake", type=str, default=None, help="Explicit path to cmake executable")
    parser.add_argument("--files", nargs="+", default=None, help="Fast lint mode for one or more specific file paths")
    parser.add_argument("--changed", action="store_true", help="Fast lint mode for modified/untracked files in git status")
    parser.add_argument("--pre-push", action="store_true", help="Run all static audits plus path-scoped CPU contract tests for commits being pushed")
    parser.add_argument("--hook-stdin", action="store_true", help="Read PostToolUse JSON payload from stdin and lint edited file")
    parser.add_argument(
        "--hook-format",
        choices=("auto", "antigravity", "claude"),
        default="auto",
        help="Hook stdin/stdout protocol when --hook-stdin is used",
    )
    args = parser.parse_args(argv)

    if args.hook_stdin:
        return run_hook_stdin(args.root, hook_format=args.hook_format)

    if args.files is not None or args.changed:
        started = time.monotonic()
        targets: list[str | Path] = list(args.files or [])
        if args.changed:
            targets.extend(collect_changed_files(args.root))
        errors = lint_files(args.root, targets)
        elapsed_ms = (time.monotonic() - started) * 1000.0
        if errors:
            for err in errors:
                print(err, file=sys.stderr)
            print(
                f"CI static lint failed ({len(errors)} violation(s) in {elapsed_ms:.1f}ms)",
                file=sys.stderr,
            )
            return 1
        print(f"CI static lint passed ({len(_normalize_target_paths(args.root, targets))} file(s) in {elapsed_ms:.1f}ms)")
        return 0

    try:
        cmake_executable = resolve_cmake(args.cmake)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    rc = run_audits(args.root, cmake_executable, sys.executable)
    if rc != 0:
        return rc
    if args.pre_push:
        return run_push_contract_tests(args.root, sys.executable)
    return 0


if __name__ == "__main__":
    sys.exit(main())
