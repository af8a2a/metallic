"""Audit experimental path tracing backend defaults, public SER API, verifier tolerances, and status docs."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys


EXPERIMENT_DOCS = (
    "Documentation/PathTraceTraversal.md",
    "Documentation/SimpleBSDF.md",
    "Documentation/OpenPBRPrimaryGuidesSplit.md",
    "Documentation/PathTracingMaterialBackendExperiment.md",
    "Documentation/PathTracingLinkTimeSpecialization.md",
)

POLICY_AND_REGISTRY_DOCS = (
    "Documentation/PathTracingNumericalEquivalencePolicy.md",
    "Documentation/PathTracingExperimentalBackends.md",
)

SER_INVALIDATION_DOCS = (
    "Documentation/PathTracingExperimentalBackends.md",
    "Documentation/PathTraceTraversal.md",
    "Documentation/SimpleBSDF.md",
)

MARKDOWN_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
ALLOWED_STATUS_MARKERS = ("采纳", "保留为可选诊断", "关闭")


def _read_text(root: Path, rel: str, errors: list[str]) -> str | None:
    path = root / rel
    if not path.is_file():
        errors.append(f"{rel}: required file is missing")
        return None
    return path.read_text(encoding="utf-8-sig")


def check_runtime_defaults(root: Path) -> list[str]:
    errors: list[str] = []
    setup = _read_text(root, "Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassSetup.cpp", errors)
    internal = _read_text(root, "Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePassInternal.h", errors)
    pass_cpp = _read_text(root, "Source/Runtime/Render/RenderPass/BuiltinPass/ScenePathTracePass.cpp", errors)

    if setup is not None:
        required_setup = (
            (r'runtimeEnumSetting\("bsdf",\s*"Path Tracing BSDF",\s*"standard"',
             'bsdf runtime setting must default to "standard"'),
            (r'runtimeEnumSetting\("traversalBackend",\s*"Path Tracing Backend",\s*"rayQuery"',
             'traversalBackend runtime setting must default to "rayQuery"'),
            (r'runtimeBoolSetting\("shaderExecutionReorder",[^;]*,\s*false\b',
             'shaderExecutionReorder runtime setting must default to false'),
            (r'runtimeBoolSetting\("shaderExecutionReorderShadow",[^;]*,\s*true\b',
             'shaderExecutionReorderShadow runtime setting must default to true'),
            (r'runtimeBoolSetting\("rayMaterialQueue",[^;]*,\s*false\b',
             'rayMaterialQueue runtime setting must default to false'),
            (r'stringProperty\(properties,\s*"traversalBackend",\s*"rayQuery"\)',
             'validateTraversalBackend must default traversalBackend to "rayQuery"'),
            (r'boolProperty\(properties,\s*"shaderExecutionReorder",\s*false\)',
             'validateTraversalBackend must default shaderExecutionReorder to false'),
            (r'boolProperty\(properties,\s*"shaderExecutionReorderShadow",\s*true\)',
             'validateTraversalBackend must default shaderExecutionReorderShadow to true'),
            (r'boolProperty\(properties,\s*"splitPrimaryGuides",\s*false\)',
             'validatePrimaryGuideSplit must default splitPrimaryGuides to false'),
        )
        for pattern, message in required_setup:
            if not re.search(pattern, setup):
                errors.append(f"ScenePathTracePassSetup.cpp: {message}")

    if internal is not None:
        if not re.search(r'stringProperty\(properties,\s*"traversalBackend",\s*"rayQuery"\)\s*==\s*"rayPipeline"', internal):
            errors.append('ScenePathTracePassInternal.h: rayPipelineEnabled must default traversalBackend to "rayQuery"')
        if not re.search(r'stringProperty\(properties,\s*"bsdf",\s*"standard"\)\s*==\s*"vkGltf"', internal):
            errors.append('ScenePathTracePassInternal.h: useVkGltfBsdf must default bsdf to "standard"')
        if not re.search(r'stringProperty\(properties,\s*"bsdf",\s*"standard"\)\s*==\s*"simple"', internal):
            errors.append('ScenePathTracePassInternal.h: useSimpleBSDF must default bsdf to "standard"')

    if pass_cpp is not None:
        if not re.search(r'boolProperty\(properties\(\),\s*"shaderExecutionReorder",\s*false\)', pass_cpp):
            errors.append("ScenePathTracePass.cpp: shaderExecutionReorder must default to false")
        if not re.search(r'boolProperty\(properties\(\),\s*"splitPrimaryGuides",\s*false\)', pass_cpp):
            errors.append("ScenePathTracePass.cpp: splitPrimaryGuides must default to false")

    return errors


def check_public_ser_api(root: Path) -> list[str]:
    errors: list[str] = []
    rel = "Shaders/Modules/ExperimentalRayTraversal.slang"
    source = _read_text(root, rel, errors)
    if source is None:
        return errors

    for token in ("HitObject::TraceRay(", "ReorderThread(", "HitObject::Invoke(", "traceShadowClosest("):
        if token not in source:
            errors.append(f"{rel}: expected public Slang SER call {token}")
    for forbidden in ("OpHitObjectTraceReorderExecuteEXT", "__vulkanRayPayload", "SPV_NV_shader_invocation_reorder"):
        if forbidden in source:
            errors.append(f"{rel}: forbidden legacy/NV SER token present: {forbidden}")
    return errors


def check_verifier_tolerances(root: Path) -> list[str]:
    errors: list[str] = []
    checks = (
        ("Tools/Perf/PathTraceQueries.py", (
            ("hdrAbsolute=2e-5", "missing 2e-5 absolute HDR threshold"),
            ("hdrRelative=2e-5", "missing 2e-5 relative HDR threshold"),
            ("guides='byte exact'", "missing byte-exact guide requirement"),
        )),
        ("Tools/Perf/PathTraceTraversal.py", (
            ("ABSOLUTE, RELATIVE = 2e-5, 2e-5", "missing 2e-5 HDR tolerance constants"),
            ("raw-byte-exact", "missing raw-byte-exact guide requirement"),
        )),
        ("Tools/Perf/VkGltfSER.py", (
            ("raw-byte-exact", "missing raw-byte-exact guide requirement"),
            ("different_material_models_equivalent=False", "missing distinct-model non-equivalence marker"),
        )),
        ("Tools/Perf/SimpleBSDFGeneric.py", (
            ("raw-byte-exact", "missing raw-byte-exact guide requirement"),
        )),
        ("Tools/Perf/SimpleBSDFGPU.py", (
            ("raw-byte-exact", "missing raw-byte-exact guide requirement"),
        )),
        ("Tools/Perf/SERShadowPolicyAB.py", (
            ("raw-byte-exact", "missing raw-byte-exact guide requirement"),
            ("ABSOLUTE, RELATIVE = traversal.ABSOLUTE, traversal.RELATIVE", "missing HDR tolerance binding"),
            ("opHitObjectTraceReorderExecuteEXT", "missing legacy fused-SER rejection check"),
        )),
    )
    for rel, requirements in checks:
        text = _read_text(root, rel, errors)
        if text is None:
            continue
        for needle, msg in requirements:
            if needle not in text:
                errors.append(f"{rel}: {msg}")
    return errors


def _check_relative_links(root: Path, rel: str, text: str, errors: list[str]) -> None:
    doc_dir = (root / rel).parent
    for match in MARKDOWN_LINK_RE.finditer(text):
        target = match.group(1).strip()
        if not target or target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        target_path = target.split("#", 1)[0]
        if not target_path:
            continue
        resolved = (doc_dir / target_path).resolve()
        if not resolved.exists():
            errors.append(f"{rel}: broken relative link target '{target}'")


def check_documentation(root: Path) -> list[str]:
    errors: list[str] = []

    for rel in EXPERIMENT_DOCS:
        text = _read_text(root, rel, errors)
        if text is None:
            continue
        header_lines = "\n".join(text.splitlines()[:18])
        if "**Status" not in header_lines:
            errors.append(f"{rel}: missing top-level '**Status' header within first 18 lines")
        if not any(marker in header_lines for marker in ALLOWED_STATUS_MARKERS):
            errors.append(f"{rel}: top-level status header must declare an explicit status ({'/'.join(ALLOWED_STATUS_MARKERS)})")
        for required_field in ("**Default**", "**Promote / Reopen Criteria**", "**Historical Measurements**"):
            if required_field not in header_lines:
                errors.append(f"{rel}: missing top-level {required_field} metadata field")
        _check_relative_links(root, rel, text, errors)

    for rel in POLICY_AND_REGISTRY_DOCS:
        text = _read_text(root, rel, errors)
        if text is None:
            continue
        _check_relative_links(root, rel, text, errors)

    policy_text = _read_text(root, "Documentation/PathTracingNumericalEquivalencePolicy.md", errors)
    if policy_text is not None:
        for needle in ("2e-5 + 2e-5 *", "1-ULP", "raw-byte-exact", "Tier A", "Tier B", "Tier C"):
            if needle not in policy_text:
                errors.append(f"Documentation/PathTracingNumericalEquivalencePolicy.md: missing policy section/token '{needle}'")

    for rel in SER_INVALIDATION_DOCS:
        text = _read_text(root, rel, errors)
        if text is None:
            continue
        if "已失效" not in text or "5e68787c" not in text:
            errors.append(f"{rel}: must explicitly mark pre-5e68787c SER measurements as invalidated ('已失效')")

    return errors


def check(root: Path) -> list[str]:
    root = root.resolve()
    errors: list[str] = []
    errors.extend(check_runtime_defaults(root))
    errors.extend(check_public_ser_api(root))
    errors.extend(check_verifier_tolerances(root))
    errors.extend(check_documentation(root))
    if not errors:
        print("Experimental path tracing backend defaults, public SER API, tolerances, and status docs passed")
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    errors = check(args.root)
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
