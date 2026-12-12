"""Audit every GTEST_SKIP site in tests/editor/ and Nsight integration timeout contracts."""
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
MATRIX_PATH = ROOT / "tests/EditorSkipMatrix.json"
EDITOR_DIR = ROOT / "tests/editor"
TESTS_CMAKE = ROOT / "tests/CMakeLists.txt"
NSIGHT_SCRIPT = ROOT / "tests/editor/RunNsightGPUTraceStartup.cmake"

TEST_DECL = re.compile(r"^\s*TEST(?:_F|_P)?\s*\(\s*([A-Za-z_]\w*)\s*,\s*([A-Za-z_]\w*)\s*\)")
CLASS_DECL = re.compile(r"^\s*class\s+([A-Za-z_]\w*)\s*:\s*public\s+(?:::)?testing::Test\b")
SKIP_CALL = re.compile(r'GTEST_SKIP\s*\(\s*\)\s*<<\s*"([^"]+)"')
ALLOWED_CATEGORIES = {"platform-windows", "os-capability", "build-feature", "config", "sdk-capability"}


def scan_editor_skips(editor_dir):
    """Return every (rel_path, suite, tests_tuple, reason_prefix) found in tests/editor/*.cpp."""
    observed = []
    for path in sorted(editor_dir.rglob("*.cpp")):
        rel = path.relative_to(ROOT).as_posix()
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        tests_by_fixture = {}
        for line in lines:
            match = TEST_DECL.match(line)
            if match:
                tests_by_fixture.setdefault(match.group(1), []).append(match.group(2))

        current_suite = None
        current_test = None
        current_fixture = None
        for lineno, line in enumerate(lines, start=1):
            class_match = CLASS_DECL.match(line)
            if class_match:
                current_fixture = class_match.group(1)
                current_suite = current_fixture
                current_test = None
            test_match = TEST_DECL.match(line)
            if test_match:
                current_fixture = None
                current_suite, current_test = test_match.group(1), test_match.group(2)
            if "GTEST_SKIP" not in line:
                continue
            skip_match = SKIP_CALL.search(line)
            if not skip_match:
                raise ValueError(f"{rel}:{lineno}: GTEST_SKIP must provide an explicit string literal reason")
            if current_test is not None:
                tests = (current_test,)
            elif current_fixture is not None:
                tests = tuple(tests_by_fixture.get(current_fixture, ()))
                if not tests:
                    raise ValueError(f"{rel}:{lineno}: fixture {current_fixture} has no TEST_F cases")
            else:
                raise ValueError(f"{rel}:{lineno}: GTEST_SKIP outside a TEST/TEST_F or fixture class")
            observed.append((rel, current_suite, tests, skip_match.group(1)))
    return observed


def validate_matrix(matrix, observed_skips, cmake_text, nsight_script_text):
    errors = []
    if type(matrix.get("schemaVersion")) is not int or matrix["schemaVersion"] != 1:
        errors.append("schemaVersion must be 1")
    guards = matrix.get("productionPlatformGuards")
    if not isinstance(guards, list) or not guards:
        errors.append("productionPlatformGuards must be a nonempty list")

    declared = []
    for index, entry in enumerate(matrix.get("editorSkipSites", [])):
        for field in ("file", "suite", "reasonPrefix", "category", "platformLimit", "retentionReason", "substitutePlan"):
            value = entry.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"editorSkipSites[{index}].{field} must be a nonempty string")
        if entry.get("category") not in ALLOWED_CATEGORIES:
            errors.append(f"editorSkipSites[{index}].category invalid: {entry.get('category')!r}")
        tests = entry.get("tests")
        if not isinstance(tests, list) or not tests or not all(isinstance(t, str) and t.strip() for t in tests):
            errors.append(f"editorSkipSites[{index}].tests must be a nonempty list of strings")
        else:
            declared.append((entry.get("file"), entry.get("suite"), tuple(tests), entry.get("reasonPrefix")))

    if sorted(declared) != sorted(observed_skips):
        missing = sorted(set(observed_skips) - set(declared))
        stale = sorted(set(declared) - set(observed_skips))
        errors.append(f"editor GTEST_SKIP mismatch: missing={missing}, stale={stale}")

    nsight = matrix.get("nsightIntegration")
    if not isinstance(nsight, dict):
        errors.append("nsightIntegration section is required")
        return errors
    option = nsight.get("cmakeOption")
    if option != "METALLIC_NSIGHT_INTEGRATION_TESTS" or f"option({option} " not in cmake_text:
        errors.append("Nsight CMake option mismatch")
    if nsight.get("defaultEnabled") is not False:
        errors.append("METALLIC_NSIGHT_INTEGRATION_TESTS default must be false")
    cases = nsight.get("cases", {})
    for case_name, info in cases.items():
        script_timeout = info.get("scriptTimeoutSeconds")
        ctest_timeout = info.get("ctestTimeoutSeconds")
        if not isinstance(script_timeout, int) or not isinstance(ctest_timeout, int) or ctest_timeout <= script_timeout:
            errors.append(f"Nsight case {case_name}: invalid timeouts")
        if f"set(timeout {script_timeout})" not in nsight_script_text:
            errors.append(f"Nsight case {case_name}: script timeout {script_timeout} not found in RunNsightGPUTraceStartup.cmake")
    if 'TIMEOUT 620' not in cmake_text or 'TIMEOUT 200' not in cmake_text:
        errors.append("tests/CMakeLists.txt Nsight CTest timeouts drifted from matrix")
    return errors


class EditorSkipMatrixTests(unittest.TestCase):
    def test_repository_editor_skip_matrix_matches_sources(self):
        matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
        observed = scan_editor_skips(EDITOR_DIR)
        self.assertGreaterEqual(len(observed), 18)
        # The closed-tuple test covers both ACEScg and Rec.709 configurations.
        skipped = {(suite, test) for _, suite, tests, _ in observed for test in tests}
        self.assertNotIn(("NativeShaderWarmupRequests", "FoldedFamiliesHaveOnlyTheirClosedRuntimeTuples"), skipped)
        errors = validate_matrix(
            matrix,
            observed,
            TESTS_CMAKE.read_text(encoding="utf-8"),
            NSIGHT_SCRIPT.read_text(encoding="utf-8"),
        )
        self.assertEqual(errors, [])

    def test_undocumented_skip_is_rejected(self):
        matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
        observed = scan_editor_skips(EDITOR_DIR) + [
            ("tests/editor/SyntheticTests.cpp", "Synthetic", ("NewCase",), "unlisted skip")
        ]
        errors = validate_matrix(
            matrix,
            observed,
            TESTS_CMAKE.read_text(encoding="utf-8"),
            NSIGHT_SCRIPT.read_text(encoding="utf-8"),
        )
        self.assertTrue(any("missing=" in e for e in errors), errors)

    def test_stale_matrix_entry_is_rejected(self):
        matrix = json.loads(MATRIX_PATH.read_text(encoding="utf-8"))
        matrix["editorSkipSites"].append({
            "file": "tests/editor/RemovedTests.cpp",
            "suite": "Removed",
            "tests": ["Gone"],
            "reasonPrefix": "old reason",
            "category": "platform-windows",
            "platformLimit": "x",
            "retentionReason": "x",
            "substitutePlan": "x",
        })
        errors = validate_matrix(
            matrix,
            scan_editor_skips(EDITOR_DIR),
            TESTS_CMAKE.read_text(encoding="utf-8"),
            NSIGHT_SCRIPT.read_text(encoding="utf-8"),
        )
        self.assertTrue(any("stale=" in e for e in errors), errors)


if __name__ == "__main__":
    unittest.main()
