"""Regression tests for the Slang source ownership and module boundary checker."""
from contextlib import chdir
import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('module_audit', Path(__file__).resolve().parents[2] / 'Tools/CheckShaderModules.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class ShaderModuleOwnershipTests(unittest.TestCase):
    def run_case(self, files, *, relative_root=False):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for relative, content in files.items():
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content, encoding='utf-8')
            if relative_root:
                with chdir(root):
                    return audit.check(Path('.'))
            return audit.check(root)

    def test_relative_root_uses_same_ownership_checks(self):
        files = {
            'Shaders/Owner.slang': 'module Owner;\n__include "Impl.slang";\n',
            'Shaders/Impl.slang': 'implementing Owner;\n',
        }
        self.assertEqual([], self.run_case(files, relative_root=True))
        files['Shaders/Impl.slang'] = 'implementing Other;\n'
        errors = self.run_case(files, relative_root=True)
        self.assertTrue(any('must declare implementing Owner' in error for error in errors))
        self.assertTrue(any('implementing owner Other has no module' in error for error in errors))

    def test_owned_split_module_and_header_boundary(self):
        self.assertEqual([], self.run_case({
            'Shaders/Owner.slang': 'module Owner;\n#include "Vendor.hlsli"\n__include "Impl.slang";\n',
            'Shaders/Impl.slang': 'implementing Owner;\n// #include "Hidden.slang"\n',
            'Shaders/Interop/Denoising/NRD/Allowed.hlsli': '// vendor snapshot\n',
            'tests/rhi/shaders/Probe.slang': 'module Probe;\nimport Owner;\n',
        }))

    def test_authored_hlsli_evasion_is_rejected(self):
        errors = self.run_case({
            'Shaders/Modules/Sneaky.hlsli': 'float helper() { return 0.0; }\n',
            'Shaders/Modules/Owner.slang': 'module Owner;\n',
        })
        self.assertTrue(any('authored .hlsli files' in error for error in errors))

    def test_shared_module_importing_feature_and_reserved_boundaries_are_rejected(self):
        errors = self.run_case({
            'Shaders/Features/MyPass.slang': 'module MyPass;\nimport NeuralTextures;\n',
            'Shaders/Interop/NeuralTextures.slang': 'module NeuralTextures;\n',
            'Shaders/Modules/SharedLib.slang': 'module SharedLib;\nimport MyPass;\n',
            'Shaders/Modules/ShaderCore.slang': 'module ShaderCore;\n[[vk::push_constant]] uint root;\n',
            'Shaders/Features/DualRoot.slang': 'module DualRoot;\nimport InlineComputeRoot;\nimport ParameterRoot;\n',
            'Shaders/Modules/InlineComputeRoot.slang': 'module InlineComputeRoot;\n',
            'Shaders/Modules/ParameterRoot.slang': 'module ParameterRoot;\n',
            'tests/rhi/shaders/MissingThreads.slang': 'module MissingThreads;\n[shader("compute")] void main() {}\n',
        })
        self.assertTrue(any('shared module must not import feature module' in error for error in errors))
        self.assertTrue(any('reserved NeuralTextures' in error for error in errors))
        self.assertTrue(any('ShaderCore must remain push-constant-free' in error for error in errors))
        self.assertTrue(any('cannot import both InlineComputeRoot and ParameterRoot' in error for error in errors))
        self.assertTrue(any('must declare [numthreads(...)]' in error for error in errors))

    def test_anonymous_source_and_bare_include_are_rejected(self):
        errors = self.run_case({
            'Shaders/Owner.slang': 'module Owner;\n#include "Impl.slang"\n',
            'Shaders/Impl.slang': 'float function() { return 1; }\n',
        })
        self.assertTrue(any('bare #include' in error for error in errors))
        self.assertTrue(any('expected exactly one' in error for error in errors))

    def test_cross_owner_and_orphan_implementation_are_rejected(self):
        errors = self.run_case({
            'Shaders/A.slang': 'module A;\n__include "Impl.slang";\n',
            'Shaders/B.slang': 'module B;\n',
            'Shaders/Impl.slang': 'implementing B;\n',
        })
        self.assertTrue(any('must declare implementing A' in error for error in errors))
        self.assertTrue(any('not included by its owner' in error for error in errors))

    def test_runtime_unit_requires_exact_generator_owner(self):
        files = {
            'Shaders/Modules/SceneSurface.slang': 'module SceneSurface;\n__include "MaterialValueDispatch.slang";\n',
            'Source/Runtime/Render/Material/MaterialValueProgram.cpp': 'implementing Other; namespace Metallic.SceneSurface',
        }
        self.assertTrue(any('generated MaterialValueDispatch' in error for error in self.run_case(files)))
        files['Source/Runtime/Render/Material/MaterialValueProgram.cpp'] = 'implementing SceneSurface; namespace Metallic.SceneSurface'
        self.assertEqual([], self.run_case(files))

    def test_generated_coverage_requires_named_module(self):
        files = {
            'Shaders/Modules/Material.slang': 'module Material;\n__include "Material/Coverage.slang";\n',
            'Shaders/Modules/Material/Coverage.slang': 'implementing Material;\nimport MaterialCoverageGenerated;\n',
            'Source/Runtime/Render/Material/MaterialValueProgram.cpp': 'module Other;',
        }
        self.assertTrue(any('generated Coverage' in error for error in self.run_case(files)))
        files['Source/Runtime/Render/Material/MaterialValueProgram.cpp'] = 'module MaterialCoverageGenerated;'
        self.assertEqual([], self.run_case(files))

    def test_vsm_shared_stage_family_enforces_closed_owners_orphans_and_numthreads(self):
        valid = {
            'Shaders/Features/VirtualShadowMaps/VSMBuild.slang':
                'module VSMBuild;\n#include "VirtualShadowMaps/Shared.slang"\n',
            'Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/Shared.slang':
                '#include "Defaults.slang"\n[shader("compute")] [numthreads(64, 1, 1)] void main() {}\n',
            'Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/Defaults.slang':
                '#pragma once\n',
        }
        self.assertEqual([], self.run_case(valid))

        # Non-member modules cannot include VSM shared-stage units.
        outsider = dict(valid)
        outsider['Shaders/Features/Other.slang'] = (
            'module Other;\n#include "VirtualShadowMaps/VirtualShadowMaps/Shared.slang"\n'
        )
        self.assertTrue(any('bare #include' in error for error in self.run_case(outsider)))

        # Unreferenced units inside the VSM family directory are rejected as orphans.
        orphan = dict(valid)
        orphan['Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/Orphan.slang'] = '// unused\n'
        self.assertTrue(any('not included by any VirtualShadowMaps stage module' in error
                            for error in self.run_case(orphan)))

        # Boundary rules like [numthreads] still apply inside shared-stage units.
        bad_compute = dict(valid)
        bad_compute['Shaders/Features/VirtualShadowMaps/VirtualShadowMaps/Shared.slang'] = (
            '#include "Defaults.slang"\n[shader("compute")] void main() {}\n'
        )
        self.assertTrue(any('must declare [numthreads(...)]' in error
                            for error in self.run_case(bad_compute)))


if __name__ == '__main__':
    unittest.main()
