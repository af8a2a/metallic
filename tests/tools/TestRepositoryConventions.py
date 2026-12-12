"""Unit tests for Tools/CheckRepositoryConventions.py."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

spec = importlib.util.spec_from_file_location(
    'repo_conventions', Path(__file__).resolve().parents[2] / 'Tools/CheckRepositoryConventions.py'
)
conventions = importlib.util.module_from_spec(spec)
spec.loader.exec_module(conventions)


def minimal_valid_tree() -> dict[str, str]:
    rhi_methods = '\n'.join(
        f'    [[nodiscard]] Result<> {name}();' for name in conventions.REQUIRED_NODISCARD_RHI_METHODS
    )
    streamer_methods = '\n'.join(
        f'    [[nodiscard]] Result<> {name}();' for name in conventions.REQUIRED_NODISCARD_STREAMER_METHODS
    )
    files = {
        '.clang-format': "IndentWidth: '4'\nUseTab: Never\nAfterControlStatement: Never\n",
        'cmake/ShaderWarmup.cmake': (
            'add_executable(MetallicShaderCompiler EXCLUDE_FROM_ALL Tools/ShaderWarmupMain.cpp)\n'
            'add_custom_target(MetallicShaderWarmup COMMAND MetallicShaderCompiler)\n'
        ),
        'CMakePresets.json': json.dumps({'buildPresets': [{'name': 'metallic-dev', 'targets': ['Metallic']}]}),
        'Source/CMakeLists.txt': 'add_executable(Metallic Main.cpp)\n',
        'Source/Runtime/Task/TaskGraph.h': 'struct TaskNode {};\n',
        'Source/Runtime/Render/GAPI/RHI.h': f'class CommandBuffer {{\n{rhi_methods}\n}};\n',
        'Source/Runtime/Render/Streamer/UploadStreamer.h': f'class Streamer {{\n{streamer_methods}\n}};\n',
        'Source/Editor/EditorApplication.h': '#include "Runtime/Render/GAPI/RHI.h"\nstruct glTFInstance {};\n',
        'Shaders/Features/ScenePathTrace.slang': 'module ScenePathTrace;\nstruct BSDFSample {};\n',
    }
    for lic in conventions.REQUIRED_LICENSES:
        files[lic] = 'Copyright notice\n'
    return files


class RepositoryConventionsTests(unittest.TestCase):
    def run_tree(self, overrides: dict[str, str | None]) -> list[str]:
        tree = minimal_valid_tree()
        for key, value in overrides.items():
            if value is None:
                tree.pop(key, None)
            else:
                tree[key] = value
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for rel, content in tree.items():
                path = root / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding='utf-8')
            return conventions.check(root)

    def test_valid_minimal_tree_passes(self):
        self.assertEqual([], self.run_tree({}))

    def test_checked_in_clang_format_parses_and_keeps_control_braces(self):
        formatter = shutil.which('clang-format')
        if formatter is None:
            self.skipTest('clang-format is not installed')
        root = Path(__file__).resolve().parents[2]
        # The convention scan checks individual fields and cannot detect malformed YAML.
        result = subprocess.run(
            [formatter, '--style=file', '--assume-filename=Sample.cpp'],
            cwd=root, input='void f(bool ready){if(ready){work();}else{wait();}}',
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('void f(bool ready)\n{\n', result.stdout)
        self.assertRegex(result.stdout, r'(?m)^    if\s*\(ready\) \{$')
        self.assertIn('\n        work();\n', result.stdout)

    def test_tabs_snake_case_and_acronym_miscasing_are_rejected(self):
        errors = self.run_tree({
            'Source/Runtime/Task/bad_name.h': 'struct Ok {};\n',
            'Source/Runtime/Task/CpuBuffer.h': 'struct CpuBuffer {};\n',
            'Shaders/Features/TabShader.slang': 'module TabShader;\n\tstruct GPUPage {};\n',
            'Shaders/Features/AcronymType.slang': 'module AcronymType;\nstruct BsdfSample {};\n',
        })
        self.assertTrue(any('bad_name.h: filename must use PascalCase' in e for e in errors))
        self.assertTrue(any('CpuBuffer.h: filename must preserve uppercase' in e for e in errors))
        self.assertTrue(any('type CpuBuffer must preserve uppercase' in e for e in errors))
        self.assertTrue(any('literal tab characters are forbidden' in e for e in errors))
        self.assertTrue(any('type BsdfSample must preserve uppercase' in e for e in errors))

    def test_layering_and_vulkan_leakage_are_rejected(self):
        rhi_bad = minimal_valid_tree()['Source/Runtime/Render/GAPI/RHI.h'] + '#include <vulkan/vulkan.h>\nstruct ShaderPrintf;\n'
        errors = self.run_tree({
            'Source/Runtime/Task/TaskGraph.h': '#include "Runtime/Render/GAPI/RHI.h"\n#include "Editor/Panel.h"\n',
            'Source/Runtime/Render/GAPI/BadHeader.h': '#include "Runtime/Render/Core/ShaderRegistry.h"\n',
            'Source/Editor/EditorApplication.h': '#include <volk.h>\n',
            'Source/Runtime/Render/GAPI/RHI.h': rhi_bad,
        })
        self.assertTrue(any('Runtime must not include upper-layer header "Editor/Panel.h"' in e for e in errors))
        self.assertTrue(any('Runtime/Task must remain independent' in e for e in errors))
        self.assertTrue(any('GAPI header must not include upper-layer header' in e for e in errors))
        self.assertTrue(any('Editor must not include raw Vulkan/volk header' in e for e in errors))
        self.assertTrue(any('public RHI header must not include "vulkan/vulkan.h"' in e for e in errors))
        self.assertTrue(any('backend-only ShaderPrintf' in e for e in errors))

    def test_missing_nodiscard_warmup_all_clang_format_and_license_are_rejected(self):
        rhi_missing_nodiscard = minimal_valid_tree()['Source/Runtime/Render/GAPI/RHI.h'].replace(
            '[[nodiscard]] Result<> dispatchIndirect();', 'Result<> dispatchIndirect();'
        )
        errors = self.run_tree({
            '.clang-format': "IndentWidth: '2'\nUseTab: Never\nAfterControlStatement: 'true'\n",
            'cmake/ShaderWarmup.cmake': (
                'add_executable(MetallicShaderCompiler Tools/ShaderWarmupMain.cpp)\n'
                'add_custom_target(MetallicShaderWarmup ALL COMMAND MetallicShaderCompiler)\n'
            ),
            'CMakePresets.json': json.dumps({'buildPresets': [{'name': 'metallic-dev', 'targets': ['Metallic', 'MetallicShaderWarmup']}]}),
            'Source/CMakeLists.txt': 'add_dependencies(Metallic MetallicShaderWarmup)\n',
            'Source/Runtime/Render/GAPI/RHI.h': rhi_missing_nodiscard,
            'LICENSE': None,
        })
        self.assertTrue(any('IndentWidth must be 4' in e for e in errors))
        self.assertTrue(any('AfterControlStatement' in e for e in errors))
        self.assertTrue(any('MetallicShaderCompiler must remain EXCLUDE_FROM_ALL' in e for e in errors))
        self.assertTrue(any('MetallicShaderWarmup must remain a manual target' in e for e in errors))
        self.assertTrue(any('preset "metallic-dev" must not build manual warmup' in e for e in errors))
        self.assertTrue(any('editor/sample targets must not depend on MetallicShaderWarmup' in e for e in errors))
        self.assertTrue(any('Result-returning "dispatchIndirect" must be marked [[nodiscard]]' in e for e in errors))
        self.assertTrue(any('LICENSE: required license notice is missing' in e for e in errors))

    def test_raw_com_vtable_hack_in_python_tests_is_rejected(self):
        errors = self.run_tree({
            'tests/tools/BadSlangJitTest.py': 'fn = vtable[4]\n',
        })
        self.assertTrue(any('raw COM vtable pointer indexing is forbidden' in e for e in errors))


if __name__ == '__main__':
    unittest.main()
