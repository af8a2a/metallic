"""Read-only codebase contract and source-asset mirror audit for Issue #43.

Verifies live DLSS-RR guide extraction contracts, Streamline tagging/preset
invariants, OpenPBR microfacet/delta flags, SHaRC configuration on DLSS-RR
sample graphs, sky-normal safeNormalize behavior, CMake Streamline gating,
documentation integrity, and reproducible ORM source-texture mirror statistics
across shipped glTF/material assets.
"""
from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import re
import struct
import sys
from typing import Any

sys.dont_write_bytecode = True

REF_MIN_ROUGHNESS = 0.0014142
REF_ROUGHNESS_SQ_CUTOFF = REF_MIN_ROUGHNESS * REF_MIN_ROUGHNESS + 0.001
REF_ROUGHNESS_CUTOFF = math.sqrt(REF_ROUGHNESS_SQ_CUTOFF)  # ~0.03165438
RELAXED_METAL_CUTOFF = 0.98
RELAXED_ROUGHNESS_CUTOFF = 0.05

DOC_REL_PATH = "Documentation/DLSSRRGuidePSRAndRegularizationAudit.md"


def _read_text(root: Path, rel: str) -> str:
    path = root / rel
    if not path.is_file():
        raise FileNotFoundError(f"Missing required file: {rel}")
    return path.read_text(encoding="utf-8-sig")


def verify_codebase_contracts(root: Path) -> list[str]:
    """Check live source/shader/pipeline contracts referenced by the #43 audit doc."""
    errors: list[str] = []

    def require(rel: str, pattern: str, description: str) -> None:
        text = _read_text(root, rel)
        if not re.search(pattern, text, re.MULTILINE):
            errors.append(f"[{rel}] missing expected contract: {description}")

    def forbid(rel: str, pattern: str, description: str) -> None:
        text = _read_text(root, rel)
        if re.search(pattern, text, re.MULTILINE):
            errors.append(f"[{rel}] unexpected contract drift: {description}")

    # 1. Streamline DLSS-RR tags, Preset F, and absence of specular motion vectors
    require(
        "Source/Runtime/Render/GAPI/Vulkan/VulkanStreamline.cpp",
        r"options\.normalRoughnessMode\s*=\s*sl::DLSSDNormalRoughnessMode::ePacked;",
        "DLSS-RR packed normal/roughness mode",
    )
    require(
        "Source/Runtime/Render/GAPI/Vulkan/VulkanStreamline.cpp",
        r"options\.qualityPreset\s*=\s*sl::DLSSDPreset::ePresetF;",
        "DLSS-RR Preset F",
    )
    require(
        "Source/Runtime/Render/GAPI/Vulkan/VulkanStreamline.cpp",
        r"constants\.motionVectorsJittered\s*=\s*sl::Boolean::eFalse;",
        "Streamline unjittered motion vector contract",
    )
    for tag in (
        "kBufferTypeScalingInputColor",
        "kBufferTypeScalingOutputColor",
        "kBufferTypeAlbedo",
        "kBufferTypeSpecularAlbedo",
        "kBufferTypeNormalRoughness",
        "kBufferTypeMotionVectors",
        "kBufferTypeLinearDepth",
        "kBufferTypeSpecularHitDistance",
    ):
        require(
            "Source/Runtime/Render/GAPI/Vulkan/VulkanStreamline.cpp",
            rf"sl::{tag}\b",
            f"DLSS-RR tag {tag}",
        )
    forbid(
        "Source/Runtime/Render/GAPI/Vulkan/VulkanStreamline.cpp",
        r"kBufferTypeSpecularMotionVectors",
        "specular motion vectors wired without updating #43 audit doc",
    )

    # 2. CMakePresets & CTest Streamline gating
    presets = json.loads(_read_text(root, "CMakePresets.json"))
    preset_map = {p["name"]: p.get("cacheVariables", {}) for p in presets.get("configurePresets", [])}
    if preset_map.get("metallic-ci", {}).get("METALLIC_ENABLE_STREAMLINE") is not False:
        errors.append("[CMakePresets.json] expected metallic-ci METALLIC_ENABLE_STREAMLINE=false")
    if preset_map.get("metallic-dev", {}).get("METALLIC_ENABLE_STREAMLINE") is not True:
        errors.append("[CMakePresets.json] expected metallic-dev METALLIC_ENABLE_STREAMLINE=true")
    require(
        "tests/CMakeLists.txt",
        r"if\(METALLIC_ENABLE_STREAMLINE\)\s+add_test\(NAME MetallicEditorDLSSCameraSmoke",
        "MetallicEditorDLSSCameraSmoke gated on METALLIC_ENABLE_STREAMLINE",
    )

    # 3. Guide shaders, sky normal safeNormalize trap, and roughness floor
    require(
        "Shaders/Modules/SceneGuideOutput.slang",
        r"data\.albedo\s*=\s*float3\(0\.0,\s*0\.0,\s*0\.0\);",
        "default sky albedo (0,0,0)",
    )
    require(
        "Shaders/Modules/SceneGuideOutput.slang",
        r"data\.normal\s*=\s*float3\(0\.0,\s*1\.0,\s*0\.0\);",
        "default sky normal (0,1,0)",
    )
    require(
        "Shaders/Modules/SceneGuideOutput.slang",
        r"Metallic::safeNormalize\(data\.normal,\s*float3\(0\.0,\s*1\.0,\s*0\.0\)\)",
        "safeNormalize sky-normal fallback behavior",
    )
    require(
        "Shaders/Modules/OpenPBRGuidesCore.slang",
        r"clamp\(summary\.roughness,\s*0\.001,\s*1\.0\)",
        "OpenPBR guide roughness floor 0.001",
    )
    require(
        "Shaders/Modules/SceneStandardGuides.slang",
        r"clamp\(material\.params\.y\s*\*\s*metallicRoughnessSample\.g,\s*0\.02,\s*1\.0\)",
        "Standard guide roughness floor 0.02",
    )
    require(
        "Shaders/Modules/ScenePathMath.slang",
        r"public float2 skyMotionVectorToPrevious\(",
        "sky motion at infinity helper",
    )

    # 4. OpenPBR DeltaSpecularSupported = false & SHaRC sample graph contract
    require(
        "Shaders/Modules/OpenPBR/BSDF.slang",
        r"const bool DeltaSpecularSupported\s*=\s*false;",
        "OpenPBR DeltaSpecularSupported=false",
    )
    require(
        "Shaders/Modules/OpenPBR/BSDF.slang",
        r"const float MinMicrofacetRoughness\s*=\s*0\.001f;",
        "OpenPBR MinMicrofacetRoughness=0.001f",
    )
    rr_graph = json.loads(
        _read_text(root, "Pipelines/Samples/pathtracing_abeautiful_game_openpbr_dlss_rr.metallic_graph.json")
    )
    pt_nodes = [n for n in rr_graph.get("nodes", []) if n.get("type") == "ScenePathTracePass"]
    if not pt_nodes:
        errors.append("[pathtracing_abeautiful_game_openpbr_dlss_rr.metallic_graph.json] missing ScenePathTracePass node")
    else:
        props = pt_nodes[0].get("properties", {})
        if props.get("cacheMode") != "sharc" or props.get("exportDenoiserGuides") is not True:
            errors.append(
                "[pathtracing_abeautiful_game_openpbr_dlss_rr.metallic_graph.json] "
                "expected cacheMode='sharc' and exportDenoiserGuides=true"
            )

    # 5. AC4 test registration checks
    require("tests/rhi/DLSSMotionVectorTests.cpp", r'name\s*=\s*"dlss_motion_vector_reprojection"', "AC4 motion test")
    require(
        "tests/rhi/OfflineShaderCompileTests.cpp",
        r"TEST\(RHICPU,\s*render_graph_pathtracing_guides_shader_compile\)",
        "AC4 guide shader compile test",
    )

    # 6. Audit doc presence, required decision headings, and relative link check
    doc_text = _read_text(root, DOC_REL_PATH)
    for heading in (
        "## 1. Live DLSS-RR Guide Contract and Codebase Audit",
        "## 2. Shipped Asset Mirror Audit vs. Screen-Space Coverage Gap (AC1)",
        "### 3.1 Decision: Path Regularization",
        "### 3.2 Decision: Sky Albedo Guide & Zero Sky Normal",
        "## 4. Slice 2 Execution Plan",
    ):
        if heading not in doc_text:
            errors.append(f"[{DOC_REL_PATH}] missing required section: {heading}")
    doc_dir = (root / DOC_REL_PATH).parent
    for match in re.finditer(r"\[[^\]]+\]\(([^)]+)\)", doc_text):
        target = match.group(1).split("#", 1)[0].strip()
        if not target or target.startswith(("http://", "https://", "mailto:")):
            continue
        if not (doc_dir / target).exists():
            errors.append(f"[{DOC_REL_PATH}] broken relative link: {target}")

    return errors


def _load_gltf_json_and_bin(path: Path) -> tuple[dict[str, Any], bytes | None]:
    if path.suffix.lower() == ".glb":
        raw = path.read_bytes()
        if len(raw) < 20:
            raise ValueError(f"{path}: truncated GLB header")
        magic, _ver, _length = struct.unpack_from("<3I", raw, 0)
        if magic != 0x46546C67:
            raise ValueError(f"{path}: invalid GLB magic")
        c0_len, _c0_type = struct.unpack_from("<2I", raw, 12)
        doc = json.loads(raw[20 : 20 + c0_len].decode("utf-8"))
        off = 20 + c0_len
        bin_blob = None
        if off + 8 <= len(raw):
            c1_len, _c1_type = struct.unpack_from("<2I", raw, off)
            bin_blob = raw[off + 8 : off + 8 + c1_len]
        return doc, bin_blob
    return json.loads(path.read_text(encoding="utf-8")), None


def audit_gltf_mirror_materials(gltf_path: Path) -> dict[str, Any]:
    """Compute exact source-texture mirror eligibility stats for a glTF/GLB asset."""
    from PIL import Image
    import numpy as np

    doc, bin_blob = _load_gltf_json_and_bin(gltf_path)
    materials = doc.get("materials", [])
    textures = doc.get("textures", [])
    images = doc.get("images", [])
    buffer_views = doc.get("bufferViews", [])

    per_material: list[dict[str, Any]] = []
    total_ref_texels = 0
    total_relaxed_texels = 0
    for idx, mat in enumerate(materials):
        name = str(mat.get("name", f"mat_{idx}"))
        pbr = mat.get("pbrMetallicRoughness", {})
        mf = float(pbr.get("metallicFactor", 1.0))
        rf = float(pbr.get("roughnessFactor", 1.0))
        trans = float(mat.get("extensions", {}).get("KHR_materials_transmission", {}).get("transmissionFactor", 0.0))
        mr_tex = pbr.get("metallicRoughnessTexture")
        entry: dict[str, Any] = {
            "name": name,
            "metallic_factor": mf,
            "roughness_factor": rf,
            "transmission_factor": trans,
            "has_mr_texture": mr_tex is not None,
            "ref_mirror_texels": 0,
            "relaxed_mirror_texels": 0,
            "texels": 0,
        }
        if mr_tex is not None:
            img_idx = textures[int(mr_tex["index"])].get("source")
            if img_idx is not None:
                img_def = images[int(img_idx)]
                img = None
                if "uri" in img_def:
                    img_path = gltf_path.parent / img_def["uri"]
                    if img_path.is_file():
                        img = Image.open(img_path).convert("RGB")
                elif "bufferView" in img_def and bin_blob is not None:
                    bv = buffer_views[int(img_def["bufferView"])]
                    start = int(bv.get("byteOffset", 0))
                    end = start + int(bv["byteLength"])
                    img = Image.open(io.BytesIO(bin_blob[start:end])).convert("RGB")
                if img is not None:
                    arr = np.asarray(img, dtype=np.float32) / 255.0
                    rough = arr[:, :, 1] * rf
                    metal = arr[:, :, 2] * mf
                    ref_cnt = int(np.sum((metal >= 1.0 - 1e-6) & (rough * rough <= REF_ROUGHNESS_SQ_CUTOFF)))
                    rel_cnt = int(np.sum((metal >= RELAXED_METAL_CUTOFF) & (rough <= RELAXED_ROUGHNESS_CUTOFF)))
                    total_ref_texels += ref_cnt
                    total_relaxed_texels += rel_cnt
                    entry.update(
                        {
                            "texels": int(rough.size),
                            "roughness_min": float(rough.min()),
                            "roughness_median": float(np.median(rough)),
                            "roughness_max": float(rough.max()),
                            "metallic_max": float(metal.max()),
                            "ref_mirror_texels": ref_cnt,
                            "relaxed_mirror_texels": rel_cnt,
                            "ref_mirror_pct": 100.0 * ref_cnt / float(rough.size),
                            "relaxed_mirror_pct": 100.0 * rel_cnt / float(rough.size),
                        }
                    )
        else:
            entry["const_ref_mirror"] = (mf >= 1.0 - 1e-6) and (rf * rf <= REF_ROUGHNESS_SQ_CUTOFF)
            entry["const_relaxed_mirror"] = (mf >= RELAXED_METAL_CUTOFF) and (rf <= RELAXED_ROUGHNESS_CUTOFF)
        per_material.append(entry)

    return {
        "asset": gltf_path.as_posix(),
        "material_count": len(materials),
        "total_ref_mirror_texels": total_ref_texels,
        "total_relaxed_mirror_texels": total_relaxed_texels,
        "materials": per_material,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Issue #43 DLSS-RR guide contracts and asset mirror stats.")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--audit-assets", action="store_true", help="Also run source-ORM mirror audit on shipped glTFs.")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args(argv)

    root = args.root.resolve()
    errors = verify_codebase_contracts(root)
    report: dict[str, Any] = {
        "root": root.as_posix(),
        "ref_roughness_cutoff": REF_ROUGHNESS_CUTOFF,
        "contract_errors": errors,
        "contracts_passed": len(errors) == 0,
    }
    if args.audit_assets:
        assets: list[dict[str, Any]] = []
        for rel in (
            "Asset/ABeautifulGame/glTF/ABeautifulGame.gltf",
            "Asset/Sponza/glTF/Sponza.gltf",
            "Asset/StandfordBunny/scene.gltf",
            "Asset/meet_mat.glb",
        ):
            p = root / rel
            if p.is_file():
                assets.append(audit_gltf_mirror_materials(p))
        report["source_asset_audit"] = assets

    payload = json.dumps(report, indent=2)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(payload + "\n", encoding="utf-8")
    if errors:
        print(payload, file=sys.stderr)
        return 1
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
