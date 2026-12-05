"""End-to-end checks through the public CLI, including Vulkan dispatch and HTML."""

from html.parser import HTMLParser
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


EXE = Path(sys.argv.pop(1)).resolve()


class TableRows(HTMLParser):
    def __init__(self, html):
        super().__init__()
        self.rows = []
        self.row = []
        self.cell = None
        self.feed(html)

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self.row = []
        if tag in ("td", "th"):
            self.cell = ""

    def handle_data(self, data):
        if self.cell is not None:
            self.cell += data

    def handle_endtag(self, tag):
        if tag in ("td", "th"):
            self.row.append(self.cell)
            self.cell = None
        if tag == "tr":
            self.rows.append(self.row)

    def values(self, name):
        return next(row[1:] for row in self.rows if row[0] == name)


class HarnessTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.shader = self.folder / "精度.slang"
        self.samples = self.folder / "参考.csv"
        self.report = self.folder / "报告.html"

    def invoke(self, *args, code=0):
        proc = subprocess.run([EXE, *args], cwd=self.folder, capture_output=True,
                              encoding="utf-8", errors="replace", timeout=60)
        self.assertEqual(proc.returncode, code, proc.stdout + proc.stderr)
        return proc

    def measure(self, shader, rows, code=0):
        self.shader.write_text(shader, encoding="utf-8")
        self.samples.write_text("input,reference\n" + rows, encoding="utf-8-sig")
        proc = self.invoke("run", self.shader, self.samples, "--output", self.report, "--check", code=code)
        return proc.stdout, self.report.read_text(encoding="utf-8")

    def test_mixed_and_partial_workgroup(self):
        source = """
// </code><script>test</script> {{title}}
float baseline(float x) { return x == 4 || x == 5 ? asfloat(0x7f800000u) : x; }
float candidate(float x) {
    if (x == 3 || x == 5) return asfloat(0x7fc00000u);
    if (x == 1) return 0;
    if (x == 2) return 3;
    return x;
}
"""
        stdout, html = self.measure(source, "0,0\n" * 61 + "1,0\n2,2\n3,3\n4,4\n5,5", code=2)
        self.assertIn("improved=2 regressed=2 equal=61 both_nonfinite=1", stdout)
        self.assertIn("<h1>精度</h1>", html)
        self.assertIn("&lt;script&gt;test&lt;/script&gt; {{title}}", html)
        self.assertNotIn("<script>", html)
        table = TableRows(html)
        self.assertEqual(table.values("非有限输出数")[:2], ["2", "2"])
        self.assertEqual(table.values("最大 ULP 距离")[:2], ["1065353216", "4194304"])
        self.assertEqual(table.values("P95 绝对误差")[:2], ["0", "0"])
        self.assertEqual(table.values("最大绝对误差")[:2], ["1", "1"])
        self.assertAlmostEqual(float(table.values("均方根误差 · RMSE")[0]), 1 / math.sqrt(63))
        self.assertEqual(table.values("0"), ["0", "0", "61", "0"])

    def test_equal_gain_and_all_nonfinite(self):
        identical = "float baseline(float x) { return x; } float candidate(float x) { return x; }"
        stdout, html = self.measure(identical, "-0,0\n1,1")
        self.assertIn("equal=2", stdout)
        self.assertEqual(TableRows(html).values("最大 ULP 距离")[:2], ["0", "0"])
        # Both absolute errors round to 1 in FP64, but the positive endpoint is closer.
        stdout, _ = self.measure("float baseline(float x) { return 0; } "
                                 "float candidate(float x) { return x; }", "1e-30,1")
        self.assertIn("improved=1 regressed=0", stdout)
        stdout, html = self.measure(identical.replace("return x", "return asfloat(0x7fc00000u)"), "0,0", code=2)
        self.assertIn("regressed=0 equal=0 both_nonfinite=1", stdout)
        self.assertEqual(TableRows(html).values("均方根误差 · RMSE"), ["—"] * 4)

    def test_reference_rounding_and_signed_ulp(self):
        funcs = "float baseline(float x) { return -x; } float candidate(float x) { return x; }"
        _, html = self.measure(funcs, "1,1.00000003")
        self.assertEqual(TableRows(html).values("最大 ULP 距离")[:2], ["2130706432", "0"])
        self.assertGreater(float(TableRows(html).values("最大绝对误差")[1]), 0)
        _, html = self.measure(funcs, "0,5e-324\n" * 64)
        self.assertEqual(float(TableRows(html).values("均方根误差 · RMSE")[0]), 5e-324)

    def test_input_and_compile_failures_preserve_report(self):
        self.report.write_text("previous")
        self.shader.write_text("float candidate(float x) { return x; }")
        for csv in ("bad\n0,0", "input,reference\n", "input,reference\n1,NaN",
                    "input,reference\n0,1e100", "input,reference\n+-1,0",
                    "input,reference\n0,0,0", "input,reference\n1,1"):
            with self.subTest(csv=csv):
                self.samples.write_text(csv)
                proc = self.invoke("run", self.shader, self.samples, "--output", self.report, code=1)
                self.assertTrue(proc.stderr)
                self.assertEqual(self.report.read_text(), "previous")


if __name__ == "__main__":
    unittest.main()
