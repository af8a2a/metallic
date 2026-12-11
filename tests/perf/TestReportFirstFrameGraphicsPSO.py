import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/Perf"))
import ReportFirstFrameGraphicsPSO as report


FULL = "[Startup] Full shader warmup scheduled on the rendering device"
SKIP = "[Startup] Shader/PSO compilation follows active runtime requests"
STARTUP = ("[Startup] Run requested smokeTest=true waitForGraphicsDebugger=false nsightCapture=false "
           "shaderDebugMode=disabled startupSample='hdr-calibration' sceneOverride='' streamAssetOverride=''")
FRAME_START = "[Smoke] Starting editor frame sequence"
PRESENT = "[Smoke] Presented editor frame"


def pso(path="graphics", hash_value="00000000000000a1", result=0, hit="false"):
    identity = f"kind={path} pso={hash_value} cache='C:/A B/cache' shader='Example Shader' entry=main"
    return [f"[PipelineCreate] Begin {identity} metadataHit=false cacheLockWaitMs=0.000",
            f"[PipelineCreate] End {identity} result={result} nativeMs=0.010 driverMs=0.001 "
            f"cacheLockWaitMs=0.000 feedbackValid=true nativeHit={hit} metadataHit=false"]


def imgui(count, result=0):
    return [f"[ImGuiPipelineCreate] Begin count={count}", f"[ImGuiPipelineCreate] End count={count} result={result}"]


def parse(lines, mode="full"):
    log = "\n".join(f"[2026-12-11 12:30:42.000] [info] {line}" for line in lines)
    return report.parse_log(io.StringIO(log), mode)


class FirstFrameGraphicsPSOTests(unittest.TestCase):
    def test_startup_and_frame_are_separate_and_hit_still_counts(self):
        result = parse([FULL, STARTUP, *pso("external-graphics"), *imgui(2),
                        "[Native shader warmup] complete compute=34 graphicsSkipped=12 retained=34",
                        FRAME_START, *pso(hit="true"), *pso(), *pso("external-graphics"), *imgui(3, result=-2),
                        *pso("compute"), *pso("ray-tracing"), PRESENT])
        self.assertEqual(result["graphicsStagesSkipped"], 12)
        self.assertEqual(result["startup"]["nativeGraphicsCalls"], 2)
        self.assertEqual(result["startup"]["byPath"]["imgui-backend"]["requestedPipelines"], 2)
        self.assertEqual(result["firstFrame"]["nativeGraphicsCalls"], 4)
        self.assertEqual(result["firstFrame"]["byPath"]["graphics"],
                         dict(calls=2, requestedPipelines=2, nonSuccessCalls=0, reportedNativeCacheHits=1))
        self.assertEqual(result["firstFrame"]["byPath"]["imgui-backend"],
                         dict(calls=1, requestedPipelines=3, nonSuccessCalls=1, reportedNativeCacheHits=0))
        self.assertEqual(result["firstFramePSOs"], [
            dict(path="external-graphics", pso="00000000000000a1", shader="Example Shader", entry="main", calls=1),
            dict(path="graphics", pso="00000000000000a1", shader="Example Shader", entry="main", calls=2),
        ])

    def test_successful_zero_and_later_records_ignored(self):
        result = parse([SKIP, STARTUP, FRAME_START, "[Smoke] Submitted editor frame 0 slot 0 completion 1",
                        PRESENT, *pso(), "[ImGuiPipelineCreate] Begin count=", PRESENT], "skip")
        self.assertEqual(result["firstFrame"]["nativeGraphicsCalls"], 0)
        self.assertIsNone(result["graphicsStagesSkipped"])
        self.assertEqual(result["firstFramePSOs"], [])

    def test_interleaved_records_keep_calls_and_failures(self):
        first = pso(hash_value="00000000000000a1", result=-3)
        second = pso(hash_value="00000000000000a2")
        result = parse([FULL, STARTUP, FRAME_START, first[0], second[0], second[1], first[1], PRESENT])
        self.assertEqual(result["firstFrame"]["byPath"]["graphics"]["nonSuccessCalls"], 1)
        self.assertEqual(result["firstFrame"]["nativeGraphicsCalls"], 2)

    def test_missing_wrong_or_duplicate_boundary_is_not_zero(self):
        for lines, error in (
            ([FULL, STARTUP, FRAME_START, "[Smoke] Submitted editor frame 0"], "missing first successful"),
            ([FULL, STARTUP, PRESENT], "missing its full frame start"),
            ([SKIP, STARTUP, FRAME_START, PRESENT], "expected one frame-sequence"),
            ([FULL, STARTUP, FRAME_START, FRAME_START, PRESENT], "expected one frame-sequence"),
            ([FULL, STARTUP.replace("smokeTest=true", "smokeTest=false"), FRAME_START, PRESENT], "smoke startup"),
            ([FULL, SKIP, STARTUP, FRAME_START, PRESENT], "expected one frame-sequence"),
        ):
            with self.subTest(lines=lines), self.assertRaisesRegex(ValueError, error):
                parse(lines)

    def test_malformed_mismatched_and_truncated_records_are_rejected(self):
        begin, end = pso()
        for events, error in (
            ([begin], "unfinished graphics"),
            ([end], "no matching Begin"),
            ([begin, end.replace("nativeHit=false", "nativeHit=")], "malformed graphics End"),
            ([begin, end.replace("00000000000000a1", "00000000000000a2")], "no matching Begin"),
            (imgui(0), "malformed ImGui pipeline"),
            ([imgui(1)[0], imgui(2)[1]], "no matching Begin"),
        ):
            with self.subTest(events=events), self.assertRaisesRegex(ValueError, error):
                parse([FULL, STARTUP, FRAME_START, *events, PRESENT])
        with self.assertRaisesRegex(ValueError, "cross the frame-sequence boundary"):
            parse([FULL, STARTUP, begin, FRAME_START, end, PRESENT])

    def test_cli_accepts_bom_and_rejects_different_workloads(self):
        with tempfile.TemporaryDirectory() as temp:
            full = Path(temp) / "full.log"
            skip = Path(temp) / "skip.log"
            full.write_text("\n".join([FULL, STARTUP, FRAME_START, PRESENT]), encoding="utf-8-sig")
            lines = [SKIP, STARTUP, FRAME_START, PRESENT]
            skip.write_text("\n".join(lines), encoding="utf-8")
            args = [sys.executable, "-B", report.__file__, "--full-log", str(full), "--skip-log", str(skip)]
            completed = subprocess.run(args, check=True, capture_output=True, text=True)
            self.assertEqual(json.loads(completed.stdout)["full"]["workload"]["sample"], "hdr-calibration")
            skip.write_text("\n".join(lines).replace("hdr-calibration", "sponza-gi-atmosphere"), encoding="utf-8")
            completed = subprocess.run(args, check=False, capture_output=True, text=True)
            self.assertEqual(completed.returncode, 2)
            self.assertFalse(completed.stdout)
            self.assertIn("different startup workloads", completed.stderr)


if __name__ == "__main__":
    unittest.main()
