"""Contract and static invariant tests for R4-B Wavefront material-sorted OpenPBR path tracing."""
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]


class WavefrontPathTraceContractTests(unittest.TestCase):
    def test_wavefront_abi_offsets_and_trusted_packet_contract(self):
        named_params = (ROOT / "Source/Runtime/Render/Core/NamedResourceParameters.h").read_text(encoding="utf-8")
        for needle in (
            "struct SceneWavefrontResourceParameters",
            "kOpenPBRWavefrontQueueHeaderBytes = 16",
            "kOpenPBRWavefrontRayStride = 32",
            "kOpenPBRWavefrontHitStride = 32",
            "kOpenPBRWavefrontPathStateStride = 64",
            "kOpenPBRWavefrontInteriorStackHeaderBytes = 16",
            "kOpenPBRWavefrontInteriorStackStride = 64",
            "kOpenPBRWavefrontGroupSize = 64",
            "kSceneWavefrontRayQueueInOffset = 416",
            "kSceneWavefrontRayQueueOutOffset = 420",
            "kSceneWavefrontOpaqueHitsOffset = 424",
            "kSceneWavefrontComplexHitsOffset = 428",
            "kSceneWavefrontPathStatesOffset = 432",
            "kSceneWavefrontInteriorStacksOffset = 436",
            "static_assert(sizeof(SceneWavefrontResourceParameters) == 448)",
        ):
            self.assertIn(needle, named_params)

        mat_exec = (ROOT / "Source/Runtime/Render/Material/MaterialExecutable.cpp").read_text(encoding="utf-8")
        self.assertIn("sizeof(SceneWavefrontResourceParameters)", mat_exec)

    def test_wavefront_shader_requests_and_specializations(self):
        requests = (ROOT / "Source/Runtime/Render/Core/ShaderRequests.h").read_text(encoding="utf-8")
        for needle in (
            "enum class OpenPBRWavefrontStage { Primary, Intersect, ShadeOpaque, ShadeComplex };",
            "makeOpenPBRWavefrontShaderRequest(",
            "Features/PathTracing/OpenPBRWavefrontPrimary",
            "openPbrWavefrontPrimaryMain",
            "Features/PathTracing/OpenPBRWavefrontIntersect",
            "openPbrWavefrontIntersectMain",
            "Features/PathTracing/OpenPBRWavefrontShadeOpaque",
            "openPbrWavefrontShadeOpaqueMain",
            "METALLIC_PT_OPAQUE_ONLY",
            "Features/PathTracing/OpenPBRWavefrontShadeComplex",
            "openPbrWavefrontShadeComplexMain",
            "METALLIC_PT_WAVEFRONT_COMPLEX",
        ):
            self.assertIn(needle, requests)

    def test_wavefront_shaders_exist_and_avoid_noinline_blowup(self):
        shader_paths = [
            ROOT / "Shaders/Modules/OpenPBRWavefrontState.slang",
            ROOT / "Shaders/Features/PathTracing/OpenPBRWavefrontPrimary.slang",
            ROOT / "Shaders/Features/PathTracing/OpenPBRWavefrontIntersect.slang",
            ROOT / "Shaders/Features/PathTracing/OpenPBRWavefrontShadeOpaque.slang",
            ROOT / "Shaders/Features/PathTracing/OpenPBRWavefrontShadeComplex.slang",
        ]
        for path in shader_paths:
            self.assertTrue(path.is_file(), f"Missing wavefront shader: {path}")
            src = path.read_text(encoding="utf-8")
            self.assertNotIn("[noinline]", src, f"Forbidden [noinline] in {path}")
            self.assertNotIn("[NoInline]", src, f"Forbidden [NoInline] in {path}")

        opaque_src = (ROOT / "Shaders/Features/PathTracing/OpenPBRWavefrontShadeOpaque.slang").read_text(encoding="utf-8")
        self.assertNotIn("loadWavefrontInteriorStack", opaque_src)
        self.assertNotIn("storeWavefrontInteriorStack", opaque_src)
        self.assertIn("openPbrWavefrontShadeOpaqueMain", opaque_src)

        complex_src = (ROOT / "Shaders/Features/PathTracing/OpenPBRWavefrontShadeComplex.slang").read_text(encoding="utf-8")
        self.assertIn("loadWavefrontInteriorStack", complex_src)
        self.assertIn("storeWavefrontInteriorStack", complex_src)
        self.assertIn("openPbrWavefrontShadeComplexMain", complex_src)

        surface_src = (ROOT / "Shaders/Modules/OpenPBRSurface.slang").read_text(encoding="utf-8")
        self.assertIn("METALLIC_PT_OPAQUE_ONLY", surface_src)

    def test_physical_aerial_segment_avoids_live_optional_handle_hoist(self):
        env_src = (ROOT / "Shaders/Modules/Lighting/EnvironmentTransport.slang").read_text(encoding="utf-8")
        match = re.search(r"physicalAerialSegment<.*?\n\{(.*?)\n\}", env_src, re.DOTALL)
        self.assertIsNotNone(match)
        body = match.group(1)
        self.assertIn("loadPhysicalAtmosphere(resources, atmosphere)", body)

    def test_scene_path_trace_pass_wavefront_wiring_and_validation(self):
        builtin = ROOT / "Source/Runtime/Render/RenderPass/BuiltinPass"
        plan_src = (builtin / "ScenePathTracePassSetup.cpp").read_text(encoding="utf-8")
        self.assertIn('"wavefrontPathTrace"', plan_src)
        self.assertIn("wavefrontPathTrace requires OpenPBR path tracing", plan_src)
        self.assertIn("Schedule::Wavefront", plan_src)
        pass_src = (builtin / "ScenePathTracePass.cpp").read_text(encoding="utf-8")
        for needle in (
            "options.wavefront()",
            "acquireWavefrontBuffers(",
            "appendWavefrontStages(",
            "Wavefront reset init",
            "Wavefront primary guides",
            "Wavefront intersect",
            "Wavefront shade",
            "OpenPBRWavefrontStage::Primary",
            "OpenPBRWavefrontStage::Intersect",
            "OpenPBRWavefrontStage::ShadeOpaque",
            "OpenPBRWavefrontStage::ShadeComplex",
        ):
            self.assertIn(needle, pass_src)


if __name__ == "__main__":
    unittest.main()
