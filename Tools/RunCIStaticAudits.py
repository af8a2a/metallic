"""Run all 6 CI static source, shader, color, and boundary audits in parallel."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import shutil
import subprocess
import sys
import time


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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--cmake", type=str, default=None, help="Explicit path to cmake executable")
    args = parser.parse_args(argv)
    try:
        cmake_executable = resolve_cmake(args.cmake)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return run_audits(args.root, cmake_executable, sys.executable)


if __name__ == "__main__":
    sys.exit(main())
