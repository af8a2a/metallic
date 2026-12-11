"""Enforce repository style, naming, subsystem layering, RHI [[nodiscard]], build isolation, and license retention."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys

COMMENTS_AND_STRINGS = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*', re.S)
COMMENTS_ONLY = re.compile(r'/\*.*?\*/|//[^\n]*', re.S)
INCLUDE_RE = re.compile(r'^\s*#\s*include\s*["<]([^">]+)[">]', re.M)
TYPE_DECL_RE = re.compile(r'\b(?:struct|class|enum(?:\s+class)?|interface)\s+([A-Za-z_]\w*)')

# Mis-cased technical/external acronyms banned in PascalCase filenames and type names.
MISCASED_ACRONYM_RE = re.compile(
    r'(Cpu|Gpu|Bsdf|Brdf|Btdf|Rtxdi|Rtxcr|Dlss|Nrd|Vsm|Clas|Blas|Tlas|Ptlas|Hzb|Rhi|Spirv|Gltf|Srgb|Scrgb)(?=[A-Z0-9_.]|$)'
)

LEGACY_FILENAMES = frozenset({
    'Source/main.cpp',
    'Source/Main.cpp',
    'Source/Runtime/Render/GAPI/Vulkan/SpirvWalker.h',
    'Source/Runtime/Scene/scene.cpp',
    'Source/Runtime/Scene/scene.h',
    'Source/Runtime/Scene/Scene.cpp',
    'Source/Runtime/Scene/Scene.h',
    'tests/rhi/main.cpp',
    'tests/rhi/Main.cpp',
    'tests/scene/main.cpp',
    'tests/scene/Main.cpp',
})

LEGACY_TYPE_NAMES = frozenset({
    'SpirvWalker',
    'FrameMigratedLumenVsmStreamerDomainsTest',
})

VENDOR_SOURCE_PREFIXES = (
    'Shaders/ThirdParty/',
    'Shaders/Interop/Denoising/NRD/',
    'tests/rhi/stb/',
)

REQUIRED_LICENSES = (
    'LICENSE',
    'Shaders/Licenses/ColorGrading/ACES2_LICENSE.md',
    'Shaders/Licenses/ColorGrading/UNREAL_LICENSE.md',
    'Shaders/Modules/ShaderToHuman/LICENSE.txt',
    'Shaders/Interop/Denoising/NRD/LICENSE.txt',
)

REQUIRED_NODISCARD_RHI_METHODS = (
    'subslice',
    'validate',
    'synchronize',
    'copyBuffer',
    'copyTexture',
    'copyTextureToBuffer',
    'copyBufferToTexture',
    'clearColorTexture',
    'setViewport',
    'bindExecution',
    'bindBindlessHeap',
    'pushBindlessData',
    'draw',
    'drawIndirect',
    'drawMeshTasks',
    'drawMeshTasksIndirect',
    'dispatch',
    'dispatchIndirect',
    'traceRays',
)

REQUIRED_NODISCARD_STREAMER_METHODS = (
    'beginCopyBatch',
    'cancelCopyBatch',
    'copyStreamedData',
    'createStreamer',
)


def strip_comments_keep_strings(text: str) -> str:
    return COMMENTS_AND_STRINGS.sub(
        lambda m: '' if m.group(0).startswith(('//', '/*')) else m.group(0), text
    )


def strip_comments_and_strings(text: str) -> str:
    return COMMENTS_AND_STRINGS.sub(
        lambda m: '""' if m.group(0).startswith(('"', "'")) else '', text
    )


def has_miscased_acronym(identifier: str) -> bool:
    # Upstream vk_gltf_renderer port intentionally preserves the upstream VkGltf prefix.
    sanitized = identifier.replace('VkGltf', 'VKGLTF')
    return bool(MISCASED_ACRONYM_RE.search(sanitized))


def check_source_files(root: Path) -> list[str]:
    errors: list[str] = []
    for folder_name in ('Source', 'Shaders', 'tests'):
        folder = root / folder_name
        if not folder.exists():
            continue
        for path in sorted(folder.rglob('*')):
            if not path.is_file() or path.suffix not in {'.h', '.cpp', '.slang'}:
                continue
            rel = path.relative_to(root).as_posix()
            if rel.startswith(VENDOR_SOURCE_PREFIXES):
                continue

            raw = path.read_text(encoding='utf-8-sig', errors='replace')
            if '\t' in raw:
                errors.append(f'{rel}: literal tab characters are forbidden; use 4-space indentation')

            if rel not in LEGACY_FILENAMES:
                stem = path.stem
                starts_valid = stem[:1].isupper() or stem.startswith(('glTF', 'sRGB', 'scRGB'))
                if '_' in stem or not starts_valid:
                    errors.append(f'{rel}: filename must use PascalCase (preserving glTF/sRGB/scRGB prefixes)')
                elif has_miscased_acronym(stem):
                    errors.append(f'{rel}: filename must preserve uppercase technical/component acronyms (e.g. CPU, GPU, BSDF, RTXDI, VSM)')

            no_strings = strip_comments_and_strings(raw)
            for match in TYPE_DECL_RE.finditer(no_strings):
                type_name = match.group(1)
                if type_name not in LEGACY_TYPE_NAMES and has_miscased_acronym(type_name):
                    errors.append(f'{rel}: type {type_name} must preserve uppercase technical/component acronyms')

            if path.suffix in {'.h', '.cpp'}:
                code_with_includes = strip_comments_keep_strings(raw)
                includes = INCLUDE_RE.findall(code_with_includes)
                for inc in includes:
                    if rel.startswith('Source/Runtime/') and inc.startswith(('Editor/', 'LookDev/', 'Samples/', 'Tools/')):
                        errors.append(f'{rel}: Runtime must not include upper-layer header "{inc}"')
                    if rel.startswith('Source/Runtime/Task/') and inc.startswith(('Runtime/Scene/', 'Runtime/Render/', 'Runtime/Debug/')):
                        errors.append(f'{rel}: Runtime/Task must remain independent of "{inc}"')
                    if rel.startswith('Source/Runtime/Render/GAPI/') and path.suffix == '.h' and inc.startswith(
                        ('Runtime/Render/Core/', 'Runtime/Render/RenderGraph/', 'Runtime/Render/RenderPass/', 'Editor/')
                    ):
                        errors.append(f'{rel}: GAPI header must not include upper-layer header "{inc}"')
                    if rel.startswith('Source/Editor/') and (inc.startswith('vulkan/') or inc == 'volk.h' or inc.endswith('/volk.h')):
                        errors.append(f'{rel}: Editor must not include raw Vulkan/volk header "{inc}"; route through GAPI/VulkanImGuiBackend')
    return errors


def check_rhi_and_streamer_contracts(root: Path) -> list[str]:
    errors: list[str] = []
    rhi_headers = (
        'Source/Runtime/Render/GAPI/RHITypes.h',
        'Source/Runtime/Render/GAPI/RHI.h',
    )
    rhi_sources: list[tuple[str, str]] = []
    for rel in rhi_headers:
        path = root / rel
        if not path.exists():
            continue
        code = strip_comments_keep_strings(path.read_text(encoding='utf-8-sig'))
        for inc in INCLUDE_RE.findall(code):
            if 'vulkan' in inc.lower() or 'volk' in inc.lower():
                errors.append(f'{rel}: public RHI header must not include "{inc}"')
        if re.search(r'\bShaderPrintf\b', strip_comments_and_strings(code)):
            errors.append(f'{rel}: public RHI header must not declare backend-only ShaderPrintf')
        rhi_sources.append((rel, code))
    if rhi_sources:
        errors.extend(_check_nodiscard_methods_across(rhi_sources, 'Source/Runtime/Render/GAPI/RHI.h', REQUIRED_NODISCARD_RHI_METHODS))

    streamer_path = root / 'Source/Runtime/Render/Streamer/UploadStreamer.h'
    if streamer_path.exists():
        streamer_code = strip_comments_keep_strings(streamer_path.read_text(encoding='utf-8-sig'))
        errors.extend(_check_nodiscard_methods(streamer_code, 'Source/Runtime/Render/Streamer/UploadStreamer.h', REQUIRED_NODISCARD_STREAMER_METHODS))
    return errors


def _check_nodiscard_methods_across(
    sources: list[tuple[str, str]],
    summary_label: str,
    methods: tuple[str, ...],
) -> list[str]:
    errors: list[str] = []
    for method in methods:
        pattern = re.compile(rf'\bResult<(?:[^<>]|<[^<>]*>)*>\s+{re.escape(method)}\s*\(')
        matched = False
        for label, code in sources:
            lines = code.splitlines()
            for idx, line in enumerate(lines):
                if line.lstrip().startswith('friend '):
                    continue
                if pattern.search(line):
                    matched = True
                    prev = lines[idx - 1].strip() if idx > 0 else ''
                    if '[[nodiscard]]' not in line and prev != '[[nodiscard]]':
                        errors.append(f'{label}:{idx + 1}: Result-returning "{method}" must be marked [[nodiscard]]')
        if not matched:
            errors.append(f'{summary_label}: expected Result-returning declaration for "{method}"')
    return errors


def _check_nodiscard_methods(code: str, label: str, methods: tuple[str, ...]) -> list[str]:
    return _check_nodiscard_methods_across([(label, code)], label, methods)


def check_clang_format(root: Path) -> list[str]:
    cfg_path = root / '.clang-format'
    if not cfg_path.exists():
        return []
    text = cfg_path.read_text(encoding='utf-8-sig')
    errors: list[str] = []
    if not re.search(r"^\s*IndentWidth:\s*'?4'?\s*$", text, re.M):
        errors.append('.clang-format: IndentWidth must be 4')
    if not re.search(r"^\s*UseTab:\s*'?Never'?\s*$", text, re.M):
        errors.append('.clang-format: UseTab must be Never')
    if not re.search(r"^\s*AfterControlStatement:\s*'?(?:Never|false)'?\s*$", text, re.M):
        errors.append('.clang-format: AfterControlStatement must be Never/false (same-line control braces)')
    return errors


def check_shader_warmup_isolation(root: Path) -> list[str]:
    errors: list[str] = []
    warmup_cmake = root / 'cmake/ShaderWarmup.cmake'
    if warmup_cmake.exists():
        text = COMMENTS_ONLY.sub('', warmup_cmake.read_text(encoding='utf-8-sig'))
        if not re.search(r'add_executable\s*\(\s*MetallicShaderCompiler\s+EXCLUDE_FROM_ALL\b', text):
            errors.append('cmake/ShaderWarmup.cmake: MetallicShaderCompiler must remain EXCLUDE_FROM_ALL')
        if re.search(r'add_custom_target\s*\(\s*MetallicShaderWarmup\s+ALL\b', text):
            errors.append('cmake/ShaderWarmup.cmake: MetallicShaderWarmup must remain a manual target (no ALL)')

    presets_path = root / 'CMakePresets.json'
    if presets_path.exists():
        presets = json.loads(presets_path.read_text(encoding='utf-8'))
        for preset in presets.get('buildPresets', []):
            targets = preset.get('targets', [])
            if 'MetallicShaderWarmup' in targets or 'MetallicShaderCompiler' in targets:
                errors.append(f'CMakePresets.json: preset "{preset.get("name")}" must not build manual warmup targets by default')

    source_cmake = root / 'Source/CMakeLists.txt'
    if source_cmake.exists():
        text = COMMENTS_ONLY.sub('', source_cmake.read_text(encoding='utf-8-sig'))
        if re.search(r'\b(?:add_dependencies|target_link_libraries)\s*\([^)]*\bMetallicShaderWarmup\b', text, re.S):
            errors.append('Source/CMakeLists.txt: editor/sample targets must not depend on MetallicShaderWarmup')
    return errors


def check_licenses(root: Path) -> list[str]:
    errors: list[str] = []
    for rel in REQUIRED_LICENSES:
        path = root / rel
        if not path.exists() or path.stat().st_size == 0:
            errors.append(f'{rel}: required license notice is missing or empty')
    return errors


def check_python_tooling(root: Path) -> list[str]:
    errors: list[str] = []
    for folder_name in ('Tools', 'tests'):
        folder = root / folder_name
        if not folder.exists():
            continue
        for path in sorted(folder.rglob('*.py')):
            rel = path.relative_to(root).as_posix()
            if rel in ('Tools/CheckRepositoryConventions.py', 'tests/tools/TestRepositoryConventions.py'):
                continue
            raw = path.read_text(encoding='utf-8-sig', errors='replace')
            # Recurring ablation failure mode: raw COM vtable pointer indexing on slang.dll.
            if re.search(r'\bvtable\s*\[', raw):
                errors.append(f'{rel}: raw COM vtable pointer indexing is forbidden; invoke slangc CLI targets instead')
    return errors


def check(root: Path) -> list[str]:
    root = root.resolve()
    errors: list[str] = []
    errors.extend(check_clang_format(root))
    errors.extend(check_source_files(root))
    errors.extend(check_python_tooling(root))
    errors.extend(check_rhi_and_streamer_contracts(root))
    errors.extend(check_shader_warmup_isolation(root))
    errors.extend(check_licenses(root))
    if not errors:
        print('Repository conventions, layering, [[nodiscard]], build isolation, and license checks passed')
    return errors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    errors = check(args.root)
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == '__main__':
    sys.exit(main())
