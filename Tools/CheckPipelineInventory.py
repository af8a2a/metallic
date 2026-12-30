"""Enforce Pipelines/*.metallic_graph.json inventory, presentation, edge integrity, and Source/ references."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import re
import sys

_PIPELINE_REF_RE = re.compile(r'"(Pipelines/[A-Za-z0-9_./-]+\.metallic_graph\.json)"')
_COMMENTS_ONLY_RE = re.compile(r"/\*.*?\*/|//[^\n]*", re.S)


def _load_final_blit_inventory_module(root: Path):
    module_path = root / "tests/perf/TestFinalBlitPipelineInventory.py"
    if not module_path.is_file():
        module_path = Path(__file__).resolve().parents[1] / "tests/perf/TestFinalBlitPipelineInventory.py"
    spec = importlib.util.spec_from_file_location("final_blit_pipeline_inventory", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Unable to load {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _strip_comments_preserve_lines(text: str) -> str:
    return _COMMENTS_ONLY_RE.sub(lambda m: "\n" * m.group(0).count("\n"), text)


def _line_number(text: str, offset: int) -> int:
    return text.count("\n", 0, offset) + 1


def check_graph_edges(rel: str, graph: dict) -> list[str]:
    errors: list[str] = []
    nodes = graph.get("nodes")
    if not isinstance(nodes, list):
        return [f"{rel}:1: error: pipeline graph must contain a 'nodes' list"]
    node_names = {node.get("name") for node in nodes if isinstance(node, dict) and isinstance(node.get("name"), str)}

    edges = graph.get("edges", [])
    if not isinstance(edges, list):
        return [f"{rel}:1: error: pipeline graph 'edges' must be a list"]
    for index, edge in enumerate(edges):
        if not isinstance(edge, dict):
            errors.append(f"{rel}:1: error: edge[{index}] must be a JSON object")
            continue
        endpoints: dict[str, str] = {}
        for field in ("src", "dst"):
            value = edge.get(field)
            if not isinstance(value, str) or "." not in value:
                errors.append(f"{rel}:1: error: edge[{index}].{field} must use 'Node.port' format (got {value!r})")
                continue
            node_name, port = value.split(".", 1)
            if not node_name or not port:
                errors.append(f"{rel}:1: error: edge[{index}].{field} has empty node or port ({value!r})")
                continue
            if node_name not in node_names:
                errors.append(f"{rel}:1: error: dangling edge {field} '{value}' references unknown node '{node_name}'")
                continue
            endpoints[field] = node_name
        if "src" in endpoints and "dst" in endpoints and endpoints["src"] == endpoints["dst"]:
            errors.append(f"{rel}:1: error: self-loop edge on node '{endpoints['src']}' ({edge.get('src')} -> {edge.get('dst')})")

    for output in graph.get("outputs", []):
        if not isinstance(output, str) or "." not in output:
            errors.append(f"{rel}:1: error: graph output must use 'Node.port' format (got {output!r})")
            continue
        node_name, port = output.split(".", 1)
        if not node_name or not port or node_name not in node_names:
            errors.append(f"{rel}:1: error: dangling graph output '{output}' references unknown node '{node_name}'")

    return errors


def check_source_pipeline_references(root: Path, target_files: set[str] | None = None) -> list[str]:
    errors: list[str] = []
    source_dir = root / "Source"
    if not source_dir.is_dir():
        return errors
    if target_files is not None:
        candidates = [
            root / rel
            for rel in sorted(target_files)
            if rel.startswith("Source/") and Path(rel).suffix in {".h", ".cpp"} and (root / rel).is_file()
        ]
    else:
        candidates = [p for p in sorted(source_dir.rglob("*")) if p.is_file() and p.suffix in {".h", ".cpp"}]

    for path in candidates:
        rel = path.relative_to(root).as_posix()
        stripped = _strip_comments_preserve_lines(path.read_text(encoding="utf-8-sig", errors="replace"))
        for match in _PIPELINE_REF_RE.finditer(stripped):
            referenced = match.group(1)
            if not (root / referenced).is_file():
                line = _line_number(stripped, match.start(1))
                errors.append(
                    f'{rel}:{line}: error: referenced pipeline "{referenced}" does not exist under Pipelines/'
                )
    return errors


def check(root: Path, target_files: set[str] | None = None) -> list[str]:
    root = root.resolve()
    errors: list[str] = []

    pipelines_dir = root / "Pipelines"
    cpp_path = root / "tests/rhi/FinalBlitTests.cpp"
    run_inventory_check = (
        target_files is None
        or "tests/rhi/FinalBlitTests.cpp" in target_files
        or any(rel.startswith("Pipelines/") and rel.endswith(".metallic_graph.json") for rel in target_files)
    )

    if run_inventory_check and pipelines_dir.is_dir() and cpp_path.is_file():
        inventory_mod = _load_final_blit_inventory_module(root)
        try:
            expected = inventory_mod.parse_expected_sources(cpp_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            errors.append(f"tests/rhi/FinalBlitTests.cpp:1: error: {exc}")
            expected = {}

        graph_paths = sorted(pipelines_dir.rglob("*.metallic_graph.json"))
        if expected:
            try:
                actual = inventory_mod.validate_inventory(expected, graph_paths)
            except ValueError as exc:
                errors.append(f"tests/rhi/FinalBlitTests.cpp:1: error: {exc}")
                actual = {p.name: p for p in graph_paths}
        else:
            actual = {p.name: p for p in graph_paths}

        for filename, graph_path in actual.items():
            rel = graph_path.relative_to(root).as_posix()
            if (
                target_files is not None
                and "tests/rhi/FinalBlitTests.cpp" not in target_files
                and rel not in target_files
            ):
                continue
            try:
                graph = json.loads(graph_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                errors.append(f"{rel}:{exc.lineno}: error: invalid JSON ({exc.msg})")
                continue
            errors.extend(check_graph_edges(rel, graph))
            if filename in expected:
                try:
                    inventory_mod.validate_presentation(graph, *expected[filename])
                except ValueError as exc:
                    errors.append(
                        f"{rel}:1: error: FinalBlit presentation contract failed ({exc}); "
                        "update the graph or tests/rhi/FinalBlitTests.cpp expectedSources"
                    )

    errors.extend(check_source_pipeline_references(root, target_files=target_files))
    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    errors = check(args.root)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        print(f"Pipeline inventory & integrity audit failed with {len(errors)} violation(s)", file=sys.stderr)
        return 1
    pipelines = sorted((args.root.resolve() / "Pipelines").rglob("*.metallic_graph.json"))
    print(f"Pipeline inventory, presentation, and edge integrity audit passed ({len(pipelines)} pipelines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
