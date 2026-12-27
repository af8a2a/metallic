"""Unit and integration tests for Tools/AccessibleCharts.py and report generators."""

from __future__ import annotations

import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent.parent
TOOLS_DIR = ROOT / "Tools"
CPUJOBS_DIR = TOOLS_DIR / "CPUJobs"
PERF_DIR = TOOLS_DIR / "Perf"

for _path in (TOOLS_DIR, CPUJOBS_DIR, PERF_DIR):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

import AccessibleCharts as charts
import MeasureOpenPBRFresnel as fresnel
import PlotProductionCPUJobs as cpu_plot


class _ReportHTMLInspector(HTMLParser):
    """Lightweight HTML parser to inspect headings, figures, images, details, and tables."""

    def __init__(self):
        super().__init__()
        self.lang = None
        self.has_main = False
        self.h2_texts: list[str] = []
        self.images: list[dict[str, str]] = []
        self.figures_count = 0
        self.details_tables: list[list[dict[str, str]]] = []
        self._in_h2 = False
        self._h2_buf: list[str] = []
        self._in_details = False
        self._in_details_table = False
        self._current_table_ths: list[dict[str, str]] = []

    def handle_starttag(self, tag, attrs):
        attr_map = dict(attrs)
        if tag == "html":
            self.lang = attr_map.get("lang")
        elif tag == "main":
            self.has_main = True
        elif tag == "h2":
            self._in_h2 = True
            self._h2_buf = []
        elif tag == "figure":
            self.figures_count += 1
        elif tag == "img":
            self.images.append({"src": attr_map.get("src", ""), "alt": attr_map.get("alt", "")})
        elif tag == "details":
            self._in_details = True
        elif tag == "table" and self._in_details:
            self._in_details_table = True
            self._current_table_ths = []
        elif tag == "th" and self._in_details_table:
            self._current_table_ths.append(attr_map)

    def handle_endtag(self, tag):
        if tag == "h2" and self._in_h2:
            self.h2_texts.append("".join(self._h2_buf).strip())
            self._in_h2 = False
        elif tag == "table" and self._in_details_table:
            self.details_tables.append(self._current_table_ths)
            self._in_details_table = False
        elif tag == "details":
            self._in_details = False

    def handle_data(self, data):
        if self._in_h2:
            self._h2_buf.append(data)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_synthetic_cpu_evidence(base_dir: Path) -> tuple[Path, Path]:
    prod_dir = base_dir / "prod"
    cook_dir = base_dir / "cook"
    prod_dir.mkdir(parents=True)
    cook_dir.mkdir(parents=True)

    (prod_dir / "Metadata.json").write_text(json.dumps({
        "status": "complete",
        "purpose": "performance",
        "diagnostics": "off",
        "config": {"diagnostics": False},
        "executables": {
            "legacy": {"path": "legacy.exe", "sha256": "aaa"},
            "shared": {"path": "shared.exe", "sha256": "bbb"},
        },
    }), encoding="utf-8")

    prod_records = []
    run_id = 0
    for workers in (1, 4):
        for candidate, base_ms in (("legacy", 12.0), ("shared", 10.5)):
            for block in (0, 1):
                run_dir = prod_dir / f"run-{run_id:03d}"
                run_dir.mkdir()
                frames_path = run_dir / "Frames.jsonl"
                frame_lines = []
                for f_idx in range(10):
                    frame_ms = base_ms + 0.1 * f_idx + 0.05 * block
                    frame_lines.append(json.dumps({
                        "frame": f_idx,
                        "frameMs": frame_ms,
                        "originSteadyNs": 1_000_000_000 + f_idx * 15_000_000,
                        "cpuFramePathContract": "nonoverlapping-coordinator-wall-segments-v1",
                        "cpuFramePathSegmentsMs": [
                            {"name": "Prepare", "startMs": 0.0, "endMs": 2.0},
                            {"name": "Record", "startMs": 2.5, "endMs": 6.5},
                        ],
                    }))
                frames_path.write_text("\n".join(frame_lines) + "\n", encoding="utf-8")

                console_path = run_dir / "Console.log"
                console_path.write_text(
                    "[Startup] End Editor initialization in 3200.5 ms\n"
                    "[SceneLoad] Step import completed in 45.2 ms\n",
                    encoding="utf-8",
                )

                record = {
                    "runId": run_id,
                    "block": block,
                    "workers": workers,
                    "candidate": candidate,
                    "phase": "measured",
                    "status": "passed",
                    "purpose": "performance",
                    "frameCount": 10,
                    "measuredFrameRange": {"first": 0, "last": 9},
                    "frameMs": {"p50": base_ms + 0.5, "p95": base_ms + 0.9, "p99": base_ms + 1.0},
                    "gpuFrameMs": {"p50": 6.2, "p95": 6.8, "p99": 7.1},
                    "captureIdentity": {"loadingSeconds": 25.0 + block * 0.3},
                    "processResources": {
                        "processWallNs": int((32.0 + block * 0.4) * 1e9),
                        "lifetimePeakPrivateBytes": (1200 + run_id * 10) * (1 << 20),
                        "sampledPeakPrivateBytes": (1100 + run_id * 10) * (1 << 20),
                        "lifetimePeakWorkingSetBytes": (900 + run_id * 10) * (1 << 20),
                        "sampledPeakWorkingSetBytes": (850 + run_id * 10) * (1 << 20),
                        "sampledPeakThreads": 16 + workers,
                        "averageCpuCores": 1.2 + 0.2 * workers,
                    },
                    "deviceMemory": {
                        "deviceLocalAllocatedSampledPeakBytes": 512 * (1 << 20),
                        "deviceLocalBlockSampledPeakBytes": 600 * (1 << 20),
                        "deviceLocalUsageSampledPeakBytes": 620 * (1 << 20),
                        "peakTrackedDeviceLocalBytes": 520 * (1 << 20),
                        "trackedDeviceLocalBytes": 500 * (1 << 20),
                        "peakTrackedAllocationBytes": 700 * (1 << 20),
                        "trackedAllocationBytes": 680 * (1 << 20),
                        "domainAllocationPeakBytes": {
                            "Geometry": (180 + run_id * 2) * (1 << 20),
                            "Textures": (260 + run_id * 3) * (1 << 20),
                        },
                    },
                    "cpuScopesMs": {
                        "Frame/Render Frame": {"p50": base_ms, "samples": 10},
                        "Frame/Prepare": {"p50": 2.1 + 0.1 * block, "samples": 10},
                    },
                    "effectiveIdentity": {
                        "scene": "SuperSponza.usda",
                        "graph": "Default",
                        "camera": "Fixed",
                        "outputExtent": [1280, 720],
                        "renderExtent": [1280, 720],
                        "recordingWorkerLimit": workers,
                        "validationRequested": False,
                    },
                    "artifacts": {
                        "frames": f"run-{run_id:03d}/Frames.jsonl",
                        "console": f"run-{run_id:03d}/Console.log",
                    },
                    "artifactSha256": {
                        "frames": _sha256(frames_path),
                        "console": _sha256(console_path),
                    },
                }
                prod_records.append(record)
                run_id += 1

    (prod_dir / "Raw.jsonl").write_text("\n".join(json.dumps(r) for r in prod_records) + "\n", encoding="utf-8")

    (cook_dir / "Metadata.json").write_text(json.dumps({
        "status": "complete",
        "executables": {
            "legacy": {"path": "cook_legacy.exe", "sha256": "ccc"},
            "shared": {"path": "cook_shared.exe", "sha256": "ddd"},
        },
    }), encoding="utf-8")

    cook_records = []
    for idx, (workers, candidate) in enumerate([(1, "legacy"), (1, "shared"), (4, "legacy"), (4, "shared")]):
        cook_records.append({
            "runId": idx,
            "block": 0,
            "workers": workers,
            "candidate": candidate,
            "phase": "measured",
            "status": "passed",
            "cookElapsedSeconds": 4.2 if candidate == "legacy" else 3.5,
            "freshOutput": True,
            "payloadBytes": 1024,
            "payloadSha256": "eee",
            "payloadValidation": "all-pages",
            "processResources": {
                "processWallNs": int((4.6 if candidate == "legacy" else 3.9) * 1e9),
                "averageCpuCores": 1.0 * workers,
                "lifetimePeakPrivateBytes": 400 * (1 << 20),
                "sampledPeakPrivateBytes": 380 * (1 << 20),
                "lifetimePeakWorkingSetBytes": 350 * (1 << 20),
                "sampledPeakThreads": 8 + workers,
            },
        })
    (cook_dir / "Raw.jsonl").write_text("\n".join(json.dumps(r) for r in cook_records) + "\n", encoding="utf-8")
    return prod_dir, cook_dir


def _fake_fresnel_summary(status: str = "completed") -> dict:
    cases = list(fresnel.base.CASES)
    correctness = []
    for idx, case in enumerate(cases):
        qualified = True if status == "completed" else (idx != 1)
        err = 1.2e-6 if qualified else 8.4e-4
        correctness.append({
            "case": case,
            "qualified": qualified,
            "readbacks": [{"name": f"r{i}", "max_absolute_error": err} for i in range(16)],
        })
    summary = {
        "schema_version": 1,
        "experiment": fresnel.NAME,
        "status": status,
        "scope": "Synthetic test scope",
        "tolerance": fresnel.base.TOLERANCE,
        "runs": [
            {"label": "correctness-reference", "phase": "correctness", "arm": "reference", "correctness": correctness},
            {"label": "correctness-candidate", "phase": "correctness", "arm": "candidate", "correctness": correctness},
        ],
    }
    if status == "completed":
        paired = {}
        for idx, case in enumerate(cases):
            paired[case] = {
                "dispatch_scope_ms": {
                    "blocks": [
                        {"baseline_ms": 10.0 + idx + 0.1 * b, "candidate_ms": 9.8 + idx + 0.1 * b}
                        for b in range(3)
                    ]
                }
            }
        summary["timing_summary"] = {"paired": paired}
    else:
        summary["error"] = "HDR/temporal/guide outputs exceeded the unchanged declared tolerance"
    return summary


class AccessibleChartsUnitTests(unittest.TestCase):
    def test_palette_contrast_meets_wcag_solid_and_alpha_thresholds(self):
        results = charts.verify_palette_contrast()
        self.assertEqual(len(results), 6)
        for color, bg_map in results.items():
            for bg in ("#f8fafc", "#ffffff"):
                self.assertGreaterEqual(bg_map[bg]["solid"], 4.5, f"{color} solid on {bg}")
                self.assertGreaterEqual(bg_map[bg]["alpha"], 3.7, f"{color} alpha=0.85 on {bg}")
        # Confirm the old orange color failed SC 1.4.11 (< 3.0:1 on #f8fafc)
        self.assertLess(charts.contrast_ratio("#e47716", "#f8fafc"), 3.0)

    def test_deterministic_style_cycles_and_pass_fail_styles(self):
        seen_markers = [charts.series_marker(i) for i in range(len(charts.MARKERS))]
        self.assertEqual(len(set(seen_markers)), len(charts.MARKERS))
        seen_lines = [charts.series_linestyle(i) for i in range(len(charts.LINESTYLES))]
        self.assertEqual(len(set(seen_lines)), len(charts.LINESTYLES))
        seen_hatches = [charts.series_hatch(i) for i in range(len(charts.HATCHES))]
        self.assertEqual(len(set(seen_hatches)), len(charts.HATCHES))

        pass_style = charts.pass_fail_style(True)
        fail_style = charts.pass_fail_style(False)
        self.assertNotEqual(pass_style["color"], fail_style["color"])
        self.assertNotEqual(pass_style["hatch"], fail_style["hatch"])
        self.assertEqual(pass_style["label"], "PASS")
        self.assertEqual(fail_style["label"], "FAIL")

    def test_render_accessible_figure_rejects_bad_alt_and_emits_semantic_table(self):
        with self.assertRaises(ValueError):
            charts.render_accessible_figure("chart.png", "", "cap", ["A"], [[1]])
        with self.assertRaises(ValueError):
            charts.render_accessible_figure("chart.png", "chart.png", "cap", ["A"], [[1]])

        rendered = charts.render_accessible_figure(
            "chart.png",
            "Summary of 2 series: A=1.0 ms, B=2.0 ms.",
            "Methodology note <1>.",
            ["Series", "P50 (ms)"],
            [["A", "1.0"], ["B", "2.0"]],
            summary_label="View data table: Test",
        )
        self.assertIn("<figure>", rendered)
        self.assertIn("<figcaption>Methodology note &lt;1&gt;.</figcaption>", rendered)
        self.assertIn("<details class=\"chart-data\">", rendered)
        self.assertIn("<thead><tr><th scope=\"col\">Series</th><th scope=\"col\">P50 (ms)</th></tr></thead>", rendered)

    def test_cpu_jobs_report_generation_accessibility_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            prod_dir, cook_dir = _write_synthetic_cpu_evidence(tmp_path)
            out_dir = tmp_path / "out"
            out_dir.mkdir()
            report = cpu_plot.Report(out_dir, "Synthetic CPU jobs report", {"frameMs": 16.6, "cpuMemoryMiB": None, "vramMiB": None})
            cpu_plot.production_cook_plots(report, cook_dir)
            report.plot_context = ""
            cpu_plot.production_plots(report, prod_dir)
            report.finish()

            manifest = json.loads((out_dir / "PlotManifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["helperSnapshot"], "AccessibleCharts.py")
            self.assertEqual(manifest["helperSHA256"], _sha256(TOOLS_DIR / "AccessibleCharts.py"))
            self.assertTrue((out_dir / "AccessibleCharts.py").is_file())
            self.assertGreaterEqual(len(manifest["figures"]), 10)

            inspector = _ReportHTMLInspector()
            inspector.feed((out_dir / "Report.html").read_text(encoding="utf-8"))
            self.assertEqual(inspector.lang, "en")
            self.assertTrue(inspector.has_main)
            self.assertEqual(inspector.figures_count, len(manifest["figures"]))
            self.assertEqual(len(inspector.details_tables), inspector.figures_count)
            for ths in inspector.details_tables:
                self.assertGreater(len(ths), 0)
                for th in ths:
                    self.assertEqual(th.get("scope"), "col")
            h2_set = set(inspector.h2_texts)
            for img in inspector.images:
                self.assertTrue(img["alt"])
                self.assertNotEqual(img["alt"], img["src"])
                self.assertNotIn(img["alt"], h2_set, f"alt duplicated h2 heading: {img['alt']!r}")

    def test_fresnel_report_completed_and_failed_plus_plot_report_regeneration(self):
        for status in ("completed", "failed"):
            with self.subTest(status=status):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_path = Path(tmp)
                    evidence_dir = tmp_path / "evidence"
                    evidence_dir.mkdir()
                    (evidence_dir / "summary.json").write_text("{}", encoding="utf-8")
                    report_dir = tmp_path / "report"

                    fake_summary = _fake_fresnel_summary(status)
                    with patch.object(fresnel, "verify", return_value=fake_summary):
                        result = fresnel.report(evidence_dir, report_dir)

                    expected_images = ["readback_errors.png", "shading_pairs.png"] if status == "completed" else ["readback_errors.png"]
                    self.assertEqual(result["images"], expected_images)
                    for name in expected_images:
                        self.assertTrue((report_dir / name).is_file())

                    html_text = (report_dir / "Report.html").read_text(encoding="utf-8")
                    inspector = _ReportHTMLInspector()
                    inspector.feed(html_text)
                    self.assertEqual(inspector.lang, "en")
                    self.assertTrue(inspector.has_main)
                    self.assertEqual(inspector.figures_count, len(expected_images))
                    self.assertEqual(len(inspector.details_tables), len(expected_images))
                    for img in inspector.images:
                        self.assertTrue(img["alt"])
                        self.assertNotEqual(img["alt"], img["src"])
                    for ths in inspector.details_tables:
                        self.assertTrue(all(th.get("scope") == "col" for th in ths))

                    plot_script = (report_dir / "plot_report.py").read_text(encoding="utf-8")
                    self.assertIn(repr(str(TOOLS_DIR)), plot_script)
                    self.assertIn(repr(str(PERF_DIR)), plot_script)

                    # Verify standalone plot_report.py can import Tools/AccessibleCharts and MeasureOpenPBRFresnel
                    # in a clean Python process (with verify patched to return our fixture).
                    check_code = (
                        "import sys, types\n"
                        f"script = open({str(report_dir / 'plot_report.py')!r}, encoding='utf-8').read()\n"
                        "lines = script.splitlines()\n"
                        "exec('\\n'.join(lines[:-1]), globals())\n"
                        "import AccessibleCharts, MeasureOpenPBRFresnel\n"
                        f"MeasureOpenPBRFresnel.verify = lambda _p: {fake_summary!r}\n"
                        f"MeasureOpenPBRFresnel.report(Path({str(evidence_dir)!r}), Path({str(report_dir)!r}))\n"
                    )
                    proc = subprocess.run(
                        [sys.executable, "-B", "-c", check_code],
                        capture_output=True,
                        text=True,
                        cwd=str(tmp_path),
                    )
                    self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
