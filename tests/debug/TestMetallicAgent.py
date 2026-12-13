"""Portable CPU regressions for the bundle reader, analysis and MCP transport."""
from __future__ import annotations

import base64
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

TOOLS = Path(__file__).resolve().parents[2] / "Tools"
sys.path.insert(0, str(TOOLS))
try:
    import numpy as np
    from PIL import Image
    from jsonschema import Draft202012Validator
    from AgentDebug import Compare, Images, Inspect, Performance, Queries, Report, Runner, Server, Temporal
    from AgentDebug.Bundle import Artifact, Bundle
    from AgentDebug.Commands import execute
    from AgentDebug.Common import Problem, child, decode, digest, encode, write_json
except ModuleNotFoundError as error:
    if error.name not in {"numpy", "PIL", "scipy", "jsonschema"}:
        raise
    print(f"{error}. Install Tools/AgentDebug/requirements.txt to run the agent tests.")
    sys.exit(77)


def make_bundle(root, levels=(32, 32, 32, 32), benchmark=False):
    """Construct a tiny v1 bundle from bytes independent of native encoders."""
    root.mkdir()

    def blob(name, data):
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return {"path": name, "sha256": digest(data)}

    def ref(name, obj):
        return blob(name, encode(obj).encode())

    case = {"version": 1, "sample": "calibration", "resolution": [64, 64], "warmup": 0,
            "fps": 20, "frames": len(levels), "clock": "fixed", "mode": "benchmark" if benchmark else "diagnostic",
            "saveFrames": "none" if benchmark else "all"}
    manifest = {**case, "schema": "metallic.debug-bundle.v1", "status": "complete", "session": "test",
                "caseSha256": ref("case.json", case)["sha256"], "settings": ref("settings.json", {}),
                "output": "Final.color", "validation": False, "performanceEligible": benchmark,
                "graph": "test</script><script>untrusted()", "recording": None, "executableSha256": digest(b"build"),
                "inputs": {}, "trigger": None}
    graph = ref("graph.json", {"id": "main", "generation": 2})
    bindings = ref("bindings.json", {"checkpoints": [{"pass": "Final", "checkpoint": "AfterPass",
        "declared": True, "resources": {"Final.color": {"kind": "texture", "width": 64, "height": 64,
                                                       "captureSupported": True}}}]})
    chain = b""
    with (root / "frames.jsonl").open("wb") as stream:
        for index, level in enumerate(levels):
            execution = index + 3
            row = {"frame": index, "ordinal": index, "time": index / case["fps"], "camera": {},
                   "changes": [], "cutSerial": 0, "timingResolved": True, "renderWallMs": 3,
                   "timing": {"executionId": execution, "graphGeneration": 1, "gpuMs": 2, "cpuMs": 1,
                              "overflow": False, "crossFrameWaits": 0, "nodes": []}}
            if not benchmark:
                ppm = b"P6\n64 64\n255\n" + bytes([level]) * 64 * 64 * 3
                row.update(retention="saved", thumbnail=blob(f"thumbnails/{index}.ppm", ppm),
                           losslessSha256=blob(f"frames/{index}.ppm", ppm)["sha256"],
                           meanLuma=level / 255, captures=[], graph=graph, resources=bindings,
                           evidence={"session": "test", "graph": "main", "generation": 2, "execution": execution,
                                     "provenance": {"completion": "Ready", "renderFrame": execution}})
            line = encode(row).encode() + b"\n"
            stream.write(line)
            chain = digest(chain + line).encode()
    manifest["frameChainSha256"] = chain.decode()
    write_json(root / "manifest.json", manifest)
    return Bundle(root)


class BundleTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.a = make_bundle(self.root / "A")

    def test_integrity(self):
        self.assertEqual(self.a.verify()["checked"]["retained"], 4)
        point = {"bundle": self.a.path, "frame": 0, "x": 1, "y": 0}
        result = execute("pixel", {**point, "resource": "final"})
        self.assertEqual(result["history"][0]["storage"], [32, 32, 32])
        with self.assertRaises(Problem):
            execute("pixel", {**point, "at": "Other/AfterPass"})
        self.assertEqual(execute("frames", {"bundle": self.a.path, "limit": 2})["next"], 2)
        self.a.rows[0]["evidence"]["generation"] += 1
        with self.assertRaisesRegex(Problem, "Graph mismatch"):
            self.a.verify()
        data = self.a.path / "frames.jsonl"
        data.write_bytes(data.read_bytes().replace(b'"renderWallMs":3', b'"renderWallMs":4'))
        with self.assertRaisesRegex(Problem, "chain"):
            Bundle(self.a.path)

    def test_truncated_and_modified_images(self):
        (self.a.path / "frames" / "2.ppm").write_bytes(b"x")
        with self.assertRaisesRegex(Problem, "SHA-256"):
            self.a.verify()
        path = self.a.path / "frames.jsonl"
        path.write_bytes(path.read_bytes()[:-1])
        with self.assertRaisesRegex(Problem, "Missing"):
            Bundle(self.a.path)

    def test_external_movie_is_explicit(self):
        movie = self.root / "film.mp4"
        movie.write_bytes(b"test")
        self.a.manifest.update(recording="../untrusted.mp4", recordingSha256=digest(b"test"))
        self.assertFalse(self.a.verify()["checked"]["movie"])
        self.assertTrue(self.a.verify(movie)["checked"]["movie"])
        movie.write_bytes(b"modified")
        with self.assertRaisesRegex(Problem, "Movie"):
            self.a.verify(movie)

    def test_path_and_json_validation(self):
        for bad in ("a/../b", "../other", "assets//file", "C:/a", "/root", ".", "file:stream", "a\\b", "file."):
            with self.subTest(bad=bad), self.assertRaises(Problem):
                child(self.root, bad)
        for bad in ('{"a":1,"a":2}', '1e999', 'NaN', '{"$type":"u64","value":"-1"}'):
            with self.subTest(bad=bad), self.assertRaises(Problem):
                decode(bad, wire=True)
        self.assertEqual(decode('{"$type":"u64","value":"18446744073709551615"}', wire=True), 2**64 - 1)

    def test_gates_heatmap_and_reproduction(self):
        b = make_bundle(self.root / "B", (32, 35, 32, 32))
        result = Compare.compare(self.a, b, output=self.root / "diff")
        self.assertEqual((result["status"], result["firstFailure"], result["failedFrames"]), ("failed", 1, 1))
        self.assertEqual(result["worst"][0]["bbox"], [0, 0, 64, 64])
        self.assertEqual(Compare.compare(self.a, b, tolerance=.02)["status"], "passed")
        self.assertEqual(Compare.compare(self.a, self.a, limits={"psnr": 60, "ssim": 1})["status"], "passed")
        with Image.open(self.root / "diff" / "difference.png") as heat:
            self.assertEqual(heat.size, (64, 64))
        self.assertEqual(Runner.reproduction(self.a, b)["firstMismatch"], 1)
        b.manifest["inputs"] = {"graph": {"sha256": "changed"}}
        with self.assertRaisesRegex(Problem, "Unmatched"):
            Compare.compare(self.a, b)
        self.assertIn("inputs", Compare.compare(self.a, b, allow_different=True)["differentInputs"])
        b.rows[0]["camera"] = {"eye": [1, 1, 1]}
        with self.assertRaisesRegex(Problem, "Camera"):
            Runner.reproduction(self.a, b)

    def test_replay_plan(self):
        plan = Queries.plan(self.a, 2, ["Final.color"], (10, 20, 30, 40))
        self.assertEqual(plan["saveFrames"], [2])
        self.assertEqual(plan["captures"][0]["checkpoint"], "AfterPass")
        with self.assertRaises(Problem):
            Queries.plan(self.a, 2, ["Final.color"], [50, 20, 15, 40])
        with self.assertRaises(Problem) as missing:
            Queries.plan(self.a, 2, ["Missing.color"])
        self.assertEqual(missing.exception.status, "inconclusive")
        with self.assertRaises(Problem):
            Runner.run("unused", self.root / "B", replay=self.a.path, inspect_plan={"seed": 7})

    def test_plan_requires_explicit_checkpoint_for_shared_texture(self):
        point = self.a.checkpoints(2)[0]
        run = SimpleNamespace(checkpoints=lambda frame: [{**point, "checkpoint": "PostprocessParameters"}, point])
        with self.assertRaisesRegex(Problem, "Final/PostprocessParameters, Final/AfterPass"):
            Queries.plan(run, 2, ["Final.color"])
        for checkpoint in ("AfterPass", "PostprocessParameters"):
            plan = Queries.plan(run, 2, ["Final.color"], at="Final/" + checkpoint)
            self.assertEqual(plan["captures"][0]["checkpoint"], checkpoint)
        repeated = SimpleNamespace(checkpoints=lambda frame: [point, point])
        with self.assertRaisesRegex(Problem, "Repeated checkpoint Final/AfterPass"):
            Queries.plan(repeated, 2, ["Final.color"], at="Final/AfterPass")

    def test_case_schema_and_examples(self):
        result = execute("case-schema", {})
        schema = result["schema"]
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        self.assertGreaterEqual(len(result["examples"]), 3)
        for example in result["examples"].values():
            validator.validate(example)
        self.assertFalse(validator.is_valid({**result["examples"]["Calibration"], "mode": "benchmark"}))
        self.assertFalse(validator.is_valid({**result["examples"]["Benchmark"], "frames": 0}))

    def test_location_needs_samples(self):
        b = make_bundle(self.root / "B", (32, 31, 32, 32))
        r = execute("localize", {"baseline": self.a.path, "candidate": b.path})
        self.assertEqual((r["status"], r["frame"], r["firstTexture"]), ("inconclusive", 1, None))

    def test_temporal(self):
        self.assertEqual(Temporal.temporal(self.a, max_residual=0, max_flicker=0)["status"], "passed")
        self.assertEqual(Temporal.temporal(self.a, end=1, max_flicker=.1)["status"], "inconclusive")
        b = make_bundle(self.root / "B", (32, 32, 240, 32))
        r = Temporal.temporal(b, max_flicker=.1, max_residual=.1, output=self.root / "temporal")
        self.assertEqual((r["status"], r["firstFailure"]), ("failed", 2))
        b.rows[2]["cutSerial"] = 1
        self.assertEqual(Temporal.temporal(b, max_residual=0)["excludedCount"], 2)
        b.rows[1]["camera"] = {"eye": [0, 5, 0]}
        self.assertEqual(Temporal.temporal(b, max_residual=0)["status"], "inconclusive")

    def test_performance_evidence(self):
        self.assertFalse(Performance.summarize(self.a)["eligible"])
        with self.assertRaises(Problem):
            Performance.selected(self.a)
        b = make_bundle(self.root / "B", benchmark=True)
        self.assertEqual(Performance.selected(b)["median"], 2)
        b.rows[1]["timingResolved"] = False
        b.rows[2]["timing"]["overflow"] = True
        result = Performance.summarize(b)
        self.assertEqual((result["eligible"], result["missing"]), (False, [1, 2]))
        with self.assertRaises(Problem):
            Performance.selected(b)

    def test_report_is_self_contained(self):
        report = Report.report(self.a, self.root / "viewer", baseline=self.a, count=3)
        html = Path(report["html"]).read_text("utf-8")
        self.assertNotIn("test</script>", html)
        self.assertIn("data:image/png;base64,", html)
        self.assertEqual(report["previewCount"], 3)
        for n in range(1, self.a.count + 1):
            self.assertEqual(len(Report.indices(self.a, n)), n)
        with self.assertRaises(FileExistsError):
            Report.report(self.a, self.root / "viewer")

    def test_mcp_stdio(self):
        requests = [
            {"id": 1, "method": "initialize", "params": {"protocolVersion": "2025-11-25", "capabilities": {},
                                                         "clientInfo": {"name": "test", "version": "1"}}},
            {"method": "notifications/initialized"}, {"id": 2, "method": "tools/list"},
        ]
        for name, args in [("summary", {"bundle": "A"}), ("preview", {"bundle": "A", "frame": 0}),
                           ("summary", {"bundle": "../A"}), ("live", {"method": "settings.set"}),
                           ("summary", {"bundle": "A", "executable": "other"})]:
            requests.append({"id": len(requests), "method": "tools/call",
                             "params": {"name": "metallic_" + name, "arguments": args}})
        messages = "".join(encode({"jsonrpc": "2.0", **req}) + "\n" for req in requests)
        cli = [sys.executable, "-B", str(TOOLS / "MetallicAgent.py"), "mcp", "--root", str(self.root)]
        process = subprocess.run(cli, input=messages.encode(), capture_output=True, timeout=30, check=True)
        replies = [decode(line) for line in process.stdout.splitlines()]
        self.assertEqual(len(replies), len(requests) - 1)
        self.assertEqual(replies[0]["result"]["protocolVersion"], "2025-11-25")
        tools = replies[1]["result"]["tools"]
        for tool in tools:
            Draft202012Validator.check_schema(tool["inputSchema"])
            self.assertTrue(tool["annotations"]["readOnlyHint"])
        self.assertEqual(replies[2]["result"]["structuredContent"]["retained"], 4)
        preview = replies[3]["result"]["content"][1]
        self.assertTrue(base64.b64decode(preview["data"]).startswith(b"\x89PNG"))
        self.assertTrue(replies[4]["result"]["isError"])
        for reply in replies[5:]:
            self.assertEqual(reply["error"]["code"], -32602)

    def test_rooted_writes_and_cli_errors(self):
        server = Server.LocalTools(self.root, outputs=self.root)
        args = {"bundle": "A", "frame": 0, "output": "test.png"}
        server.invoke("metallic_export", args)
        self.assertTrue((self.root / "test.png").is_file())
        with self.assertRaises(Problem):
            server.invoke("metallic_export", args)
        with self.assertRaises(Problem):
            server.invoke("metallic_export", {**args, "output": "../test.png"})
        cli = [sys.executable, "-B", str(TOOLS / "MetallicAgent.py")]
        for command, code in [(["frame", str(self.a.path), "--frame", "9"], 2),
                              (["validation", str(self.a.path)], 3),
                              (["mcp", "--root", str(self.root / "missing")], 2)]:
            proc = subprocess.run(cli + command, capture_output=True, timeout=30)
            self.assertEqual(proc.returncode, code, proc.stdout)
            if command[0] == "mcp":
                self.assertFalse(proc.stdout)
            self.assertIn("error", decode(proc.stderr if command[0] == "mcp" else proc.stdout))


class NumericTests(unittest.TestCase):
    def test_visibility_deltas(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            stamp = {"session": "S", "graph": "G", "generation": 1, "execution": 3,
                     "pass": "VBuffer", "checkpoint": "AfterPass", "sample": 4}

            def store(name, values, **meta):
                data = np.array(values, dtype="<u4").tobytes()
                (path / name).write_bytes(data)
                return Artifact(path, {**meta, "file": name, "bytes": len(data),
                                "sha256": digest(data), "evidence": stamp}, 1)

            # 0 is background. Pixels reference slots 6 and 8, including two
            # different triangles from slot 8. Captured range starts at 5+1.
            vis = store("vis", [0, 7 << 7, 9 << 7, (9 << 7) | 3], id="VBuffer.visibility",
                        kind="texture", layout={"name": "u32", "stride": 4}, visibility="output",
                        width=4, height=1, depth=1, slice=0, sliceCount=1, completeCoverage=True,
                        roi={"x": 0, "y": 0, "width": 4, "height": 1})
            run = SimpleNamespace(artifacts=lambda frame: [vis])
            meta = dict(id="streaming.VBuffer.visibleClusters", kind="buffer", visibleRecordBase=5,
                        elementOffset=1, elementCount=4, layout={"name": "CompactStreamVisibleRecord", "stride": 4})
            source = store("a", [8, 9, 10, 11], **meta)
            hidden = store("b", [8, 12, 10, 11], **meta)
            visible = store("c", [9, 12, 10, 11], **meta)
            result = Inspect.visible_delta(run, run, 0, source, hidden)["visibilityDelta"]
            self.assertEqual((result["changedSlots"], result["referencedSlots"], result["changedReferencedSlots"]),
                             (1, 2, 0))
            result = Inspect.visible_delta(run, run, 0, source, visible)["visibilityDelta"]
            self.assertEqual((result["changedSlots"], result["changedReferencedSlots"], result["examples"]),
                             (2, 1, [6]))
            vis.metadata["completeCoverage"] = False
            self.assertEqual(Inspect.visible_delta(run, run, 0, source, visible)["visibilityDelta"]["status"],
                             "inconclusive")

    def test_storage_and_non_finite(self):
        word = (15 << 6) | (16 << 17) | (14 << 27)
        packed = np.array([[[word]]], dtype="<u4")
        np.testing.assert_array_equal(Images.unpack_ufloat(packed), [[[1, 2, .5]]])
        bgr = Images.Raster(np.array([[[0, 127, 255, 255]]], "u1"), "BGRA8", (0, 0), (1, 1), "color")
        np.testing.assert_allclose(bgr.values(), [[[1, 127 / 255, 0, 1]]])
        left = Images.Raster(np.zeros((4, 5, 1), "<f4"), "f32", (5, 9), (10, 15), "field")
        right = left.crop([5, 9, 5, 4])
        right.raw = right.raw.copy()
        right.raw[2, 1, 0] = np.nan
        right.raw[1, 0, 0] = np.inf
        stats, delta = Compare.metrics(left, right)
        self.assertEqual(stats["nonFinitePixels"], 2)
        self.assertEqual(stats["bbox"], [5, 10, 2, 2])
        self.assertEqual(Images.statistics(right)["channels"][0]["nan"], 1)
        self.assertIn("nonFinitePixels", Compare.evaluate(stats, {"mae": 1}))
        self.assertEqual(Compare.heatmap(delta, 1).shape, (4, 5, 3))
        with self.assertRaises(Problem):
            left.crop([4, 9, 1, 1])

    def test_volume_and_binary_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            data = np.arange(8, dtype="<f2").tobytes()
            (path / "0.bin").write_bytes(data)
            artifact = Artifact(path, {"id": "slice", "kind": "texture", "width": 10, "height": 12, "depth": 4,
                "roi": {"x": 3, "y": 0, "width": 2, "height": 2}, "layout": {"name": "R16F", "stride": 2},
                "file": "0.bin", "sha256": digest(data), "bytes": len(data), "slice": 1, "sliceCount": 2}, 0)
            image = Images.from_artifact(artifact, layer=2)
            self.assertEqual(image.region, (3, 0, 2, 2))
            self.assertEqual(image.values()[0, 0, 0], 4)
            with self.assertRaises(Problem):
                Images.from_artifact(artifact, layer=3)
            (path / "0.bin").write_bytes(bytes(len(data)))
            with self.assertRaisesRegex(Problem, "SHA-256"):
                Images.from_artifact(artifact, layer=2)

    def test_reprojection_and_depth(self):
        prior = np.arange(16).reshape((2, 8)).astype(float)
        a = Images.Raster(prior[..., None], "f32", (2, 0), (16, 2), "VBuffer.depth")
        v = np.zeros((2, 8, 2), dtype="<f4")
        v[..., 0] = -1 / 16
        motion = Images.Raster(v, "RG32F", a.origin, a.extent, "velocity")
        warp, valid = Temporal.mapping(a, a, motion, "uv")
        self.assertEqual(valid.sum(), 14)
        np.testing.assert_array_equal(warp(prior)[:, 1:], prior[:, :-1])
        warp, valid = Temporal.mapping(a, a, motion, "uv", (1, 0))
        np.testing.assert_array_equal(warp(prior), prior)
        self.assertTrue(valid.all())
        camera = {"znear": 1, "zfar": 10, "projection": "perspective"}
        z = a.crop([2, 0, 2, 1])
        np.testing.assert_allclose(Images.linear_distance(z, camera), [[10, 1]])
        z.name = "Deferred.deviceDepth"
        np.testing.assert_allclose(Images.linear_distance(z, camera), [[1, 10]])

    def test_abba_whole_graph_guard(self):
        speed = Performance.estimate([10, 8, 8, 10] * 3)
        same = Performance.estimate([10, 10, 10, 10] * 3)
        slower = Performance.estimate([8, 10, 10, 8] * 3)
        self.assertAlmostEqual(speed["gain"], .2)
        for primary, graph, expected in [(speed, same, "passed"), (speed, slower, "failed"),
                                         (same, same, "inconclusive"), (slower, speed, "failed")]:
            self.assertEqual(Performance.verdict(primary, graph, .03, .02, .01)[0], expected)
        with self.assertRaises(Problem):
            Performance.estimate([1, 2, 2, 1])


if __name__ == "__main__":
    unittest.main()
