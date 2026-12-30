"""Detect C++ anonymous-namespace symbol collisions across Unity Build translation units."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys


# Pre-existing cross-batch symbol pairs in Source/ targets that currently sit in
# separate 8-file CMake Unity batches. Same-batch collisions are never allowlisted,
# and no new cross-batch collisions may be introduced in Source/ Unity targets.
LEGACY_CROSS_BATCH_COLLISIONS: frozenset[tuple[str, str, str, str, str]] = frozenset(
    {
        (
            "MetallicRuntimeRender",
            "metallic::render",
            "upload(Buffer&,const void*,size_t)",
            "Source/Runtime/Render/Shadow/VirtualShadowMapPrototype.cpp",
            "Source/Runtime/Render/Streamer/StreamCLASTessellation.cpp",
        ),
        (
            "MetallicRuntimeRender",
            "metallic::render",
            "kDataUsage",
            "Source/Runtime/Render/Streamer/MeshletStreamGPUCLASPool.cpp",
            "Source/Runtime/Render/Streamer/StreamCLASTessellation.cpp",
        ),
        (
            "MetallicRuntimeRender",
            "metallic::render",
            "kFnvOffsetBasis",
            "Source/Runtime/Render/RenderGraph/RenderGraphResourceLifecycle.cpp",
            "Source/Runtime/Render/Subsystem/GPUScene.cpp",
        ),
        (
            "MetallicRuntimeRender",
            "metallic::render",
            "kFnvPrime",
            "Source/Runtime/Render/RenderGraph/RenderGraphResourceLifecycle.cpp",
            "Source/Runtime/Render/Subsystem/GPUScene.cpp",
        ),
        (
            "MetallicRuntimeRender",
            "metallic::render::builtin_pass",
            "kPointClampSampler",
            "Source/Runtime/Render/RenderPass/BuiltinPass/LumenScreenTraceSetupPass.cpp",
            "Source/Runtime/Render/RenderPass/BuiltinPass/LumenSurfaceCachePass.cpp",
        ),
    }
)

_STRIP_CPP_RE = re.compile(
    r'/\*.*?\*/|//[^\n]*|R"([^\s()\\]*)\(.*?\)\1"|"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'',
    re.S,
)
_TYPE_KEYWORDS = frozenset(
    {
        "const", "volatile", "unsigned", "signed", "long", "short",
        "int", "char", "float", "double", "bool", "void", "auto",
        "size_t", "ptrdiff_t", "uintptr_t", "intptr_t",
        "uint8_t", "uint16_t", "uint32_t", "uint64_t",
        "int8_t", "int16_t", "int32_t", "int64_t",
    }
)
_CONTROL_KEYWORDS = frozenset(
    {"if", "for", "while", "switch", "catch", "namespace", "return", "requires"}
)


def read_unity_batch_size(root: Path) -> int:
    cmake_root = root / "CMakeLists.txt"
    if cmake_root.is_file():
        text = cmake_root.read_text(encoding="utf-8-sig", errors="replace")
        match = re.search(r"\bset\s*\(\s*METALLIC_UNITY_BATCH_SIZE\s+([1-9]\d*)\b", text)
        if match:
            return int(match.group(1))
    return 8


def parse_cmake_unity_targets(root: Path, cmake_path: Path, base_dir: Path) -> dict[str, list[Path]]:
    if not cmake_path.is_file():
        return {}
    text = cmake_path.read_text(encoding="utf-8-sig", errors="replace")
    text = re.sub(r"#[^\n]*", "", text)

    var_lists: dict[str, list[str]] = {}
    for match in re.finditer(r"\bset\s*\(\s*([A-Za-z0-9_]+)\s+([^)]*)\)", text):
        var_lists[match.group(1)] = [tok.strip('"') for tok in match.group(2).split() if tok.strip('"')]

    skipped: set[Path] = set()
    for match in re.finditer(
        r"\bset_source_files_properties\s*\(([^)]*?)PROPERTIES\s+[^)]*?SKIP_UNITY_BUILD_INCLUSION\s+ON[^)]*\)",
        text,
        re.S,
    ):
        for tok in match.group(1).split():
            tok = tok.strip('"')
            if tok.endswith((".cpp", ".cc", ".cxx", ".c")):
                if tok.startswith("${CMAKE_SOURCE_DIR}/"):
                    skipped.add((root / tok[len("${CMAKE_SOURCE_DIR}/"):]).resolve())
                else:
                    skipped.add((base_dir / tok).resolve())

    enabled = set(re.findall(r"\bmetallic_enable_unity_build\s*\(\s*([A-Za-z0-9_]+)\s*\)", text))
    targets: dict[str, list[Path]] = {}

    def add_sources(target_name: str, raw_tokens: list[str]) -> None:
        bucket = targets.setdefault(target_name, [])
        for tok in raw_tokens:
            tok = tok.strip('"')
            if tok.startswith("${") and tok.endswith("}"):
                add_sources(target_name, var_lists.get(tok[2:-1], []))
                continue
            if tok.endswith((".cpp", ".cc", ".cxx")):
                if tok.startswith("${CMAKE_SOURCE_DIR}/"):
                    resolved = (root / tok[len("${CMAKE_SOURCE_DIR}/"):]).resolve()
                else:
                    resolved = (base_dir / tok).resolve()
                if resolved.is_file() and resolved not in bucket:
                    bucket.append(resolved)

    for match in re.finditer(r"\badd_(?:library|executable)\s*\(\s*([A-Za-z0-9_]+)\s+([^)]*)\)", text, re.S):
        if match.group(1) in enabled:
            add_sources(match.group(1), match.group(2).split())

    for match in re.finditer(r"\btarget_sources\s*\(\s*([A-Za-z0-9_]+)\s+([^)]*)\)", text, re.S):
        if match.group(1) in enabled:
            add_sources(match.group(1), match.group(2).split())

    for match in re.finditer(r"\badd_metallic_rhi_subsystem_tests\s*\(\s*([A-Za-z0-9_]+)\s+([^)]*)\)", text, re.S):
        add_sources(match.group(1) + "Objects", match.group(2).split())

    return {name: [p for p in files if p not in skipped] for name, files in targets.items() if files}


def _strip_cpp_preserve_lines(text: str) -> str:
    def repl(match: re.Match[str]) -> str:
        snippet = match.group(0)
        newlines = "\n" * snippet.count("\n")
        if snippet.startswith(("//", "/*")):
            return " " + newlines
        return '""' + newlines if snippet[0] != "'" else "' '" + newlines

    return _STRIP_CPP_RE.sub(repl, text)


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    buf: list[str] = []
    angle = paren = bracket = 0
    for ch in text:
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        elif ch == "[":
            bracket += 1
        elif ch == "]" and bracket > 0:
            bracket -= 1
        if ch == "," and angle == 0 and paren == 0 and bracket == 0:
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _normalize_type(text: str) -> str:
    collapsed = re.sub(r"\s+", " ", text.strip())
    return re.sub(r"\s*([*&<>:,])\s*", r"\1", collapsed)


def _normalize_param_type(param: str) -> str:
    out: list[str] = []
    angle = paren = 0
    for ch in param:
        if ch == "<":
            angle += 1
        elif ch == ">" and angle > 0:
            angle -= 1
        elif ch == "(":
            paren += 1
        elif ch == ")" and paren > 0:
            paren -= 1
        if ch == "=" and angle == 0 and paren == 0:
            break
        out.append(ch)
    cleaned = "".join(out).strip()
    if not cleaned or cleaned == "void":
        return ""
    cleaned = re.sub(r"\[\[[^\]]*\]\]", "", cleaned).strip()
    match = re.match(r"^(.*?(?:[\s*&>\]])+)([A-Za-z_]\w*)(\s*\[[^\]]*\])?$", cleaned)
    if match and match.group(2) not in _TYPE_KEYWORDS:
        cleaned = match.group(1).strip() + (match.group(3) or "")
    return _normalize_type(cleaned)


def extract_anon_symbols(path: Path) -> list[tuple[str, str, str, int]]:
    """Return [(enclosing_ns, symbol_key, kind, line)] for top-level defs inside namespace {}."""
    raw = path.read_text(encoding="utf-8-sig", errors="replace")
    code = _strip_cpp_preserve_lines(raw)
    ns_stack: list[tuple[str, str | None]] = []
    pp_stack: list[list[tuple[str, str | None]]] = []
    symbols: list[tuple[str, str, str, int]] = []
    paren_depth = 0
    stmt_buf: list[str] = []
    stmt_line = 1
    in_pp_continuation = False

    def enclosing_ns() -> str:
        return "::".join(name for kind, name in ns_stack if kind == "ns" and name)

    def in_anon() -> bool:
        return bool(ns_stack) and ns_stack[-1] == ("ns", None)

    def handle_stmt(stmt: str, line: int, is_brace: bool) -> None:
        s = re.sub(r"\[\[[^\]]*\]\]", "", stmt).strip()
        s = re.sub(r"\balignas\s*\([^)]*\)", "", s).strip()
        if not s or s.startswith(("static_assert", "friend ", "using ", "typedef ")):
            return
        if is_brace:
            type_match = re.match(
                r"^(?:template\s*<[^>]*>\s*)?(?:struct|class|enum(?:\s+class|\s+struct)?)"
                r"\s+([A-Za-z_]\w*)\b(?:\s+final\b)?(?:\s*:[^{]*)?$",
                s,
                re.S,
            )
            if type_match:
                symbols.append((enclosing_ns(), type_match.group(1), "type", line))
                return
            if "=" in s.split("(", 1)[0]:
                var_match = re.match(
                    r"^(?:constexpr|const|static|inline|thread_local|\s)*"
                    r"(?:[\w:<>]+(?:\s*[*&])?\s+)+([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?\s*=",
                    s,
                    re.S,
                )
                if var_match:
                    symbols.append((enclosing_ns(), var_match.group(1), "var", line))
                return
            tail_clean = re.sub(
                r"\s*(?:const|noexcept(?:\([^)]*\))?|override|final|mutable|->.*)?$",
                "",
                s,
                flags=re.S,
            ).strip()
            if tail_clean.endswith(")"):
                depth = 0
                open_idx = -1
                for idx in range(len(tail_clean) - 1, -1, -1):
                    if tail_clean[idx] == ")":
                        depth += 1
                    elif tail_clean[idx] == "(":
                        depth -= 1
                        if depth == 0:
                            open_idx = idx
                            break
                if open_idx > 0:
                    head = tail_clean[:open_idx].strip()
                    params_str = tail_clean[open_idx + 1:-1].strip()
                    fn_match = re.search(r"(?:\boperator\s*[^\s(]+|\b([A-Za-z_]\w*))$", head)
                    if fn_match and fn_match.group(1):
                        fname = fn_match.group(1)
                        if fname not in _CONTROL_KEYWORDS and "::" not in head.split()[-1]:
                            before_fn = head[:fn_match.start(1)].strip()
                            if before_fn:
                                norm_params = [
                                    p for p in (_normalize_param_type(raw_p) for raw_p in _split_top_level_commas(params_str))
                                    if p
                                ]
                                is_tpl = bool(re.match(r"^template\s*<", s))
                                sig = f"{fname}({','.join(norm_params)})" + ("<T>" if is_tpl else "")
                                symbols.append((enclosing_ns(), sig, "func", line))
                                return
            braced_var = re.match(
                r"^(?:constexpr|const|static|inline|thread_local|\s)+"
                r"(?:[\w:<>]+(?:\s*[*&])?\s+)+([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?$",
                s,
                re.S,
            )
            if braced_var and braced_var.group(1) not in {"struct", "class", "enum", "namespace"}:
                symbols.append((enclosing_ns(), braced_var.group(1), "var", line))
        else:
            if s.startswith(("struct ", "class ", "enum ")):
                return
            eq_pos = s.find("=")
            lp_pos = s.find("(")
            if lp_pos != -1 and (eq_pos == -1 or lp_pos < eq_pos):
                return
            lhs = s[:eq_pos].strip() if eq_pos != -1 else s
            var_match = re.match(
                r"^(?:constexpr|const|static|inline|thread_local|\s)*"
                r"(?:[\w:<>]+(?:\s*[*&])?\s+)+([A-Za-z_]\w*)\s*(?:\[[^\]]*\])?$",
                lhs,
                re.S,
            )
            if var_match and var_match.group(1) not in {"return", "delete", "default"}:
                symbols.append((enclosing_ns(), var_match.group(1), "var", line))

    for lineno, line_text in enumerate(code.splitlines(keepends=True), 1):
        if in_pp_continuation:
            in_pp_continuation = line_text.rstrip().endswith("\\")
            continue
        stripped = line_text.lstrip()
        if stripped.startswith("#"):
            in_pp_continuation = line_text.rstrip().endswith("\\")
            directive = re.match(r"#\s*([A-Za-z_]\w*)", stripped)
            if directive:
                kw = directive.group(1)
                if kw in {"if", "ifdef", "ifndef"}:
                    pp_stack.append(list(ns_stack))
                elif kw in {"else", "elif"} and pp_stack:
                    ns_stack = list(pp_stack[-1])
                    stmt_buf = []
                    paren_depth = 0
                elif kw == "endif" and pp_stack:
                    pp_stack.pop()
            continue
        for ch in line_text:
            if not stmt_buf and ch.isspace():
                continue
            if not stmt_buf:
                stmt_line = lineno
            if ch == "(":
                paren_depth += 1
                stmt_buf.append(ch)
            elif ch == ")":
                paren_depth = max(0, paren_depth - 1)
                stmt_buf.append(ch)
            elif ch == "{" and paren_depth == 0:
                stmt = "".join(stmt_buf)
                stmt_buf = []
                ns_match = re.match(
                    r"^\s*(?:inline\s+)?namespace(?:\s+([A-Za-z_]\w*(?:::[A-Za-z_]\w*)*))?\s*$",
                    stmt,
                )
                if ns_match:
                    ns_stack.append(("ns", ns_match.group(1)))
                else:
                    if in_anon():
                        handle_stmt(stmt, stmt_line, True)
                    ns_stack.append(("other", None))
            elif ch == "}" and paren_depth == 0:
                if ns_stack:
                    ns_stack.pop()
                stmt_buf = []
            elif ch == ";" and paren_depth == 0:
                if in_anon():
                    handle_stmt("".join(stmt_buf), stmt_line, False)
                stmt_buf = []
            else:
                stmt_buf.append(ch)

    return symbols


def check(root: Path, target_files: set[str] | None = None) -> list[str]:
    root = root.resolve()
    batch_size = read_unity_batch_size(root)
    source_targets = parse_cmake_unity_targets(root, root / "Source/CMakeLists.txt", root / "Source")
    test_targets = parse_cmake_unity_targets(root, root / "tests/CMakeLists.txt", root / "tests")

    all_target_groups: list[tuple[bool, str, list[Path]]] = [
        (True, name, files) for name, files in sorted(source_targets.items())
    ] + [
        (False, name, files) for name, files in sorted(test_targets.items())
    ]

    symbol_cache: dict[Path, list[tuple[str, str, str, int]]] = {}

    def symbols_for(path: Path) -> list[tuple[str, str, str, int]]:
        cached = symbol_cache.get(path)
        if cached is None:
            cached = extract_anon_symbols(path)
            symbol_cache[path] = cached
        return cached

    errors: list[str] = []
    seen_errors: set[tuple[str, str, str, str, str]] = set()

    for is_source_target, target_name, files in all_target_groups:
        rel_files = [f.relative_to(root).as_posix() for f in files]
        if target_files is not None and not any(rel in target_files for rel in rel_files):
            continue

        # 1. Exact CMake Unity batch collision check (hard error, zero allowlist).
        for batch_start in range(0, len(files), batch_size):
            batch_index = batch_start // batch_size
            batch = files[batch_start:batch_start + batch_size]
            batch_rels = rel_files[batch_start:batch_start + batch_size]
            if target_files is not None and not any(rel in target_files for rel in batch_rels):
                continue
            seen: dict[tuple[str, str], tuple[str, int]] = {}
            for path, rel in zip(batch, batch_rels):
                for ns, sym, kind, line in symbols_for(path):
                    key = (ns, sym)
                    if key in seen and seen[key][0] != rel:
                        other_rel, other_line = seen[key]
                        pair = tuple(sorted((other_rel, rel)))
                        dedup_key = (target_name, ns, sym, pair[0], pair[1])
                        if dedup_key not in seen_errors:
                            seen_errors.add(dedup_key)
                            ns_label = f"{ns}::" if ns else ""
                            errors.append(
                                f"{rel}:{line}: error: Unity Build collision in {target_name} (unity_{batch_index}): "
                                f"anonymous-namespace {kind} '{ns_label}(anonymous)::{sym}' already defined in "
                                f"{other_rel}:{other_line}; isolate in a file-unique inner namespace"
                            )
                    else:
                        seen[key] = (rel, line)

        # 2. Whole-target collision check for Source/ Unity targets so adding/reordering files
        # cannot shift latent anonymous-namespace collisions into the same Unity batch later.
        if is_source_target:
            seen_target: dict[tuple[str, str], tuple[str, int]] = {}
            for path, rel in zip(files, rel_files):
                for ns, sym, kind, line in symbols_for(path):
                    key = (ns, sym)
                    if key in seen_target and seen_target[key][0] != rel:
                        other_rel, other_line = seen_target[key]
                        if target_files is not None and rel not in target_files and other_rel not in target_files:
                            continue
                        pair = tuple(sorted((other_rel, rel)))
                        dedup_key = (target_name, ns, sym, pair[0], pair[1])
                        if dedup_key in LEGACY_CROSS_BATCH_COLLISIONS or dedup_key in seen_errors:
                            continue
                        seen_errors.add(dedup_key)
                        ns_label = f"{ns}::" if ns else ""
                        errors.append(
                            f"{rel}:{line}: error: cross-batch Unity Build collision risk in {target_name}: "
                            f"anonymous-namespace {kind} '{ns_label}(anonymous)::{sym}' also defined in "
                            f"{other_rel}:{other_line}; isolate in a file-unique inner namespace"
                        )
                    else:
                        seen_target[key] = (rel, line)

    return errors


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args(argv)
    errors = check(args.root)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        print(f"Unity Build collision audit failed with {len(errors)} violation(s)", file=sys.stderr)
        return 1
    print("Unity Build anonymous-namespace collision audit passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
