"""Check named ownership and architectural boundaries for repository Slang sources."""
from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

# Keep literals intact so include paths and printf strings do not become comments.
COMMENTS = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|/\*.*?\*/|//[^\n]*', re.S)
OWNER = re.compile(r'^\s*(module|implementing)\s+([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*;', re.M)
IMPORT = re.compile(r'^\s*import\s+([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*)\s*;', re.M)
BARE_INCLUDE = re.compile(r'^\s*#\s*include\s*["<]([^">]+\.slang)[">]', re.M | re.I)
MODULE_INCLUDE = re.compile(r'^\s*__include\s+"([^"]+)"\s*;', re.M)
ALLOWED_HLSLI_PREFIXES = ('Shaders/ThirdParty/', 'Shaders/Interop/Denoising/')
# Closed multi-stage feature families that share macro-parameterized Slang units
# across dedicated stage modules where Slang's single-owner __include cannot apply.
SHARED_STAGE_FAMILIES = {
    'VirtualShadowMaps': {
        'owners': frozenset({
            'VirtualShadowMaps', 'VSMBuild', 'VSMDepthFragment',
            'VSMMark', 'VSMPageAlloc', 'VSMProject', 'VSMRaster',
        }),
        'prefixes': ('Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/',),
        'files': frozenset({'Shaders/Features/VirtualShadowMaps/VirtualShadowMapStaticHZB.slang'}),
    },
}


def shared_stage_family(rel: str) -> str | None:
    for family, spec in SHARED_STAGE_FAMILIES.items():
        if rel in spec['files'] or rel.startswith(spec['prefixes']):
            return family
    return None


def code_only(source: str) -> str:
    return COMMENTS.sub(lambda match: re.sub(r'[^\n]', ' ', match[0])
                        if match[0].startswith(('//', '/*')) else match[0], source)


def check(root: Path) -> list[str]:
    root = root.resolve()
    paths = sorted({path.resolve() for folder in (root / 'Shaders', root / 'tests')
                    if folder.exists() for path in folder.rglob('*.slang')})
    hlsli_paths = sorted({path.resolve() for folder in (root / 'Shaders', root / 'tests')
                          if folder.exists() for path in folder.rglob('*.hlsli')})
    errors: list[str] = []
    units: dict[Path, tuple[str, str, str]] = {}
    shared_stage_units: dict[Path, tuple[str, str]] = {}
    shared_stage_edges: dict[Path, set[Path]] = {}
    owner_shared_includes: dict[str, set[Path]] = {}
    modules: dict[str, Path] = {}
    feature_modules: set[str] = set()
    included: set[Path] = set()

    def label(path: Path) -> str:
        return path.relative_to(root).as_posix()

    for hlsli in hlsli_paths:
        rel = label(hlsli)
        if not rel.startswith(ALLOWED_HLSLI_PREFIXES):
            errors.append(f'{rel}: authored .hlsli files outside vendor interop/third-party trees are forbidden; declare a Slang module or implementing unit')

    for path in paths:
        rel = label(path)
        code = code_only(path.read_text(encoding='utf-8-sig'))
        owners = OWNER.findall(code)
        family = shared_stage_family(rel)
        if family is not None:
            if owners:
                errors.append(f'{rel}: shared-stage unit for {family} must not declare module or implementing')
                continue
            shared_stage_units[path] = family, code
            continue
        if len(owners) != 1:
            errors.append(f'{rel}: expected exactly one module or implementing declaration, found {len(owners)}')
            continue
        kind, owner = owners[0]
        units[path] = kind, owner, code
        if rel == 'Shaders/Modules/Material/Coverage.slang' and re.search(
                r'\bimport\s+MaterialCoverageGenerated\s*;', code):
            generator = root / 'Source/Runtime/Render/Material/MaterialValueProgram.cpp'
            generated_source = generator.read_text(encoding='utf-8') if generator.exists() else ''
            if 'module MaterialCoverageGenerated;' not in generated_source:
                errors.append(f'{rel}: generated Coverage must declare module MaterialCoverageGenerated in its generator')
        if kind == 'module':
            if owner in modules:
                errors.append(f'{rel}: duplicate module {owner} also declared by {label(modules[owner])}')
            modules[owner] = path
            if rel.startswith('Shaders/Features/'):
                feature_modules.add(owner)

    for path, (kind, owner, code) in units.items():
        rel = label(path)
        owner_families = {
            family for family, spec in SHARED_STAGE_FAMILIES.items()
            if kind == 'module' and owner in spec['owners']
        }
        for match in BARE_INCLUDE.finditer(code):
            target = (path.parent / match[1]).resolve()
            target_info = shared_stage_units.get(target)
            if target_info is not None and target_info[0] in owner_families:
                owner_shared_includes.setdefault(target_info[0], set()).add(target)
                continue
            errors.append(f'{rel}: bare #include of Slang source {match[1]}; use import or an owned __include unit')

    for path, (family, code) in shared_stage_units.items():
        rel = label(path)
        for match in BARE_INCLUDE.finditer(code):
            target = (path.parent / match[1]).resolve()
            target_info = shared_stage_units.get(target)
            if target_info is not None and target_info[0] == family:
                shared_stage_edges.setdefault(path, set()).add(target)
                continue
            errors.append(f'{rel}: bare #include of Slang source {match[1]}; use import or an owned __include unit')

    reached_shared_stage: set[Path] = set()
    for family, seeds in owner_shared_includes.items():
        queue = list(seeds)
        while queue:
            current = queue.pop()
            if current in reached_shared_stage:
                continue
            reached_shared_stage.add(current)
            queue.extend(shared_stage_edges.get(current, ()))

    for path, (family, code) in shared_stage_units.items():
        rel = label(path)
        if path not in reached_shared_stage:
            errors.append(f'{rel}: shared-stage unit for {family} is not included by any {family} stage module')
        imports = set(IMPORT.findall(code))
        if 'NeuralTextures' in imports:
            errors.append(f'{rel}: production shaders must not import reserved NeuralTextures module')
        if 'ThirdParty/RadianceCache' in code:
            errors.append(f'{rel}: production shaders must not reference legacy ThirdParty/RadianceCache snapshot; import SHARC')
        if {'InlineComputeRoot', 'ParameterRoot'} <= imports:
            errors.append(f'{rel}: cannot import both InlineComputeRoot and ParameterRoot in the same shader unit')
        if re.search(r'\[\s*shader\s*\(\s*"compute"\s*\)\s*\]', code) and not re.search(r'\[\s*numthreads\s*\(', code):
            errors.append(f'{rel}: [shader("compute")] entrypoint must declare [numthreads(...)]')

    for path, (kind, owner, code) in units.items():
        rel = label(path)
        if kind == 'implementing' and owner not in modules:
            errors.append(f'{rel}: implementing owner {owner} has no module declaration')

        imports = set(IMPORT.findall(code))
        if rel.startswith('Shaders/Modules/'):
            forbidden_features = sorted(imports & feature_modules)
            if forbidden_features:
                errors.append(f'{rel}: shared module must not import feature module(s): {", ".join(forbidden_features)}')
        if rel.startswith('Shaders/') and rel != 'Shaders/Interop/NeuralTextures.slang' and 'NeuralTextures' in imports:
            errors.append(f'{rel}: production shaders must not import reserved NeuralTextures module')
        if rel.startswith('Shaders/') and 'ThirdParty/RadianceCache' in code:
            errors.append(f'{rel}: production shaders must not reference legacy ThirdParty/RadianceCache snapshot; import SHARC')
        if rel == 'Shaders/Modules/ShaderCore.slang' and 'push_constant' in code:
            errors.append(f'{rel}: ShaderCore must remain push-constant-free')
        if rel != 'Shaders/Modules/Core.slang' and {'InlineComputeRoot', 'ParameterRoot'} <= imports:
            errors.append(f'{rel}: cannot import both InlineComputeRoot and ParameterRoot in the same shader unit')
        if re.search(r'\[\s*shader\s*\(\s*"compute"\s*\)\s*\]', code) and not re.search(r'\[\s*numthreads\s*\(', code):
            errors.append(f'{rel}: [shader("compute")] entrypoint must declare [numthreads(...)]')

        for match in MODULE_INCLUDE.finditer(code):
            # This one unit is emitted into a content-addressed runtime search
            # directory. Require its generator to retain the exact module owner;
            # other missing/generated headers do not bypass ownership checks.
            if rel == 'Shaders/Modules/SceneSurface.slang' and match[1] == 'MaterialValueDispatch.slang':
                generator = root / 'Source/Runtime/Render/Material/MaterialValueProgram.cpp'
                generated_source = generator.read_text(encoding='utf-8') if generator.exists() else ''
                if owner != 'SceneSurface' or 'implementing SceneSurface;' not in generated_source or 'namespace Metallic.SceneSurface' not in generated_source:
                    errors.append(f'{rel}: generated MaterialValueDispatch must implement SceneSurface in its generator')
                continue
            target = (path.parent / match[1]).resolve()
            target_unit = units.get(target)
            if target_unit is None:
                errors.append(f'{rel}: __include target {match[1]} is not an owned repository Slang unit')
            elif target_unit[:2] != ('implementing', owner):
                errors.append(f'{rel}: __include target {match[1]} must declare implementing {owner}')
            else:
                included.add(target)
    for path, (kind, owner, _) in units.items():
        if kind == 'implementing' and path not in included:
            errors.append(f'{label(path)}: implementing {owner} is not included by its owner')
    if not errors:
        print(f'Slang module ownership passed: {len(paths)} files, {len(modules)} modules, {len(included)} implementation units')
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
