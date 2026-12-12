"""Range and identity checks for the offline position analysis tools."""

import io
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[2] / "Tools"
sys.path.insert(0, str(TOOLS))
from MeshletPositionInputs import PositionSource


def fixture(stride=12):
    # A minimal position-only payload and the v9 directory fields these tools read.
    page = 224
    positions = 112 + 96
    triangles = positions + 3 * stride
    size = (triangles + 3 + 15) & ~15
    primitive = page + size
    instance = primitive + 96
    group = instance + 80
    directory = group + 48
    offsets = directory + 112
    data = bytearray(offsets + 8)
    struct.pack_into("<8sIIQ", data, 0, b"MTLMSTRM", 9, 0x01020304, len(data))
    struct.pack_into("<II", data, 56, 1, 1)
    struct.pack_into("<I", data, 76, 1)
    struct.pack_into("<6I", data, 88, 1, size, 256, 128, 32, 128)
    struct.pack_into("<QQ", data, 120, primitive, instance)
    struct.pack_into("<Q", data, 152, group)
    struct.pack_into("<QQ", data, 176, directory, offsets)
    struct.pack_into("<III", data, primitive + 12, 1, 0, 1)
    struct.pack_into("<16f", data, instance + 16, *([1, 0, 0, 0, 0] * 3 + [1]))
    struct.pack_into("<I", data, group + 12, 1)
    struct.pack_into("<I", data, group + 40, 1)
    struct.pack_into("<3Q10I", data, directory, page, size, size, 0, 0, 0, 1, 3, 3, 0, 1, 0, int(stride == 12))
    struct.pack_into("<Q", data, offsets, page)
    struct.pack_into("<16I", data, page, 0x4D535047, 4, 1, 3, 3, 0, 0, 0, 0,
                     112, positions, triangles, size, size, 1, 0)
    struct.pack_into("<I", data, page + 80, 4 if stride == 12 else 2)
    struct.pack_into("<4I", data, page + 112, 0, 3, 0, 1)
    for i, xyz in enumerate(((0, 0, 0), (1, 0, 0), (0, 1, 0))):
        struct.pack_into("<3f", data, page + positions + stride * i, *xyz)
    struct.pack_into("<3B", data, page + triangles, 0, 1, 2)
    return data


class PositionInputTests(unittest.TestCase):
    def test_raw_position_formats(self):
        for stride in (12, 16):
            source = PositionSource(fixture(stride))
            self.assertEqual(source.roots(), [0])
            self.assertEqual(source.page(0).stride, stride)
            self.assertEqual(source.page(0).clusters, ((0, 3, 0, 1),))

    def test_page_selection(self):
        source = PositionSource(fixture())
        for index in (-1, True, 1, 0.0):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "invalid page index"):
                source.page(index)
        with self.assertRaisesRegex(ValueError, "no complete multi-LOD"):
            source.complete_primitives(1)

    def test_reject_invalid_directories_and_payloads(self):
        sample = PositionSource(fixture())
        page = 224
        cluster = page + 112
        directory = sample.page_offset
        for offset, fmt, value, reason in (
            (8, "I", 8, "little-endian v9"),
            (16, "Q", 99, "file length"),
            (100, "I", 256, "cluster limits"),
            (120, "Q", 1 << 63, "primitive"),
            (128, "Q", sample.primitive_offset, "overlaps"),
            (sample.instance_offset + 4, "I", 1, "primitive"),
            (sample.primitive_offset + 20, "I", 2, "pages"),
            (sample.group_offset + 4, "I", 1, "group mismatch"),
            (sample.payload_offsets, "Q", 0, "offset"),
            (directory + 56, "I", 1, "raw v4"),
            (directory + 60, "I", 0, "flags"),
            (directory + 60, "I", 0x80000001, "flags"),
            (page + 4, "I", 5, "header"),
            (page + 8, "I", 2, "directory"),
            (page + 36, "I", 113, "misaligned"),
            (page + 40, "I", 112, "positions"),
            (page + 44, "I", 252 + 64, "indices"),
            (page + 80, "I", 99, "position"),
            (cluster, "I", 1, "contiguous"),
            (cluster + 4, "I", 0, "invalid cluster"),
            (cluster + 4, "I", 2, "index out of range"),
            (cluster + 4, "I", 4, "positions"),
            (cluster + 12, "I", 2, "triangles"),
            (cluster + 16, "I", 1, "identity"),
            (page + 208, "f", float("nan"), "non-finite"),
            (page + 244, "B", 3, "index out of range"),
        ):
            with self.subTest(reason=reason, offset=offset, value=value):
                data = fixture()
                struct.pack_into("<" + fmt, data, offset, value)
                with self.assertRaisesRegex(ValueError, reason):
                    PositionSource(data).page(0)

    def test_raw_attribute_overlap_and_formats(self):
        for mask, field, value, reason in (
                (32, 0, 0, "unknown attributes"),
                (2, 21, 5, "normals format"),
                (2, 16, 208, "overlapping payload"),
                (4, 22, 2, "texture coordinates format"),
                (8, 19, 2, "material count"),
                (16, 25, 6, "tangents format"),
                (16, 24, 240, "tangents exceeds")):
            with self.subTest(mask=mask, field=field):
                data = fixture()
                directory = PositionSource(data).page_offset
                struct.pack_into("<I", data, 224 + 56, mask | 1)
                struct.pack_into("<I", data, directory + 52, mask | 1)
                struct.pack_into("<I", data, 224 + 84, 2)
                struct.pack_into("<I", data, 224 + 100, 2)
                if field:
                    struct.pack_into("<I", data, 224 + field * 4, value)
                with self.assertRaisesRegex(ValueError, reason):
                    PositionSource(data).page(0)

    def test_reference_page_response(self):
        for stride in (12, 16):
            data = fixture(stride)
            source = PositionSource(data)
            expected = source.page(0)
            directory = source.page_offset
            # Stand in for the external decoder. Only the envelope fields
            # and stream framing are inspected by Python.
            struct.pack_into("<I", data, directory + 56, 3)
            struct.pack_into("<I", data, 224 + 60, 3)
            struct.pack_into("<II", data, 224 + 112, 0x5246534D, 1)
            struct.pack_into("<I", data, 224 + 136, 7)
            with self.assertRaisesRegex(ValueError, "requires --cooker"):
                list(source.pages([0]))
            payload = struct.pack("<8sIII", b"POS8REF1", 1, 0, len(expected.data)) + expected.data

            def decode(blob):
                return list(source.decoded_pages([0], [0], io.BytesIO(blob)))

            [(index, actual)] = decode(payload)
            self.assertEqual(index, 0)
            self.assertEqual(actual.data, expected.data)
            self.assertEqual(actual.discarded_position_bits, 7)
            self.assertEqual(actual.stored_bytes, len(expected.data))
            for blob, reason in (
                    (b"?" + payload[1:], "response header"),
                    (payload[:8] + b"\0" + payload[9:], "page count"),
                    (payload[:12] + b"\1" + payload[13:], "record"),
                    (payload[:16] + struct.pack("<I", 8) + payload[20:], "record"),
                    (payload[:-1], "length mismatch"),
                    (payload[:20] + b"?" + payload[21:], "decoded header"),
                    (payload + b"X", "trailing")):
                with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                    decode(blob)
            struct.pack_into("<I", data, 224 + 136, 24)
            with self.assertRaisesRegex(ValueError, "position precision"):
                decode(payload)
            struct.pack_into("<I", data, 224 + 112, 0)
            with self.assertRaisesRegex(ValueError, "Reference envelope"):
                decode(payload)

    def test_truncated_header(self):
        with self.assertRaisesRegex(ValueError, "header"):
            PositionSource(fixture()[:215])

    def test_export_and_stale_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            asset = root / "sample.bin"
            outputs = []
            for stride in (12, 16):
                data = fixture(stride)
                asset.write_bytes(data)
                fixed = root / f"fixed-{stride}"
                fixture_dir = root / f"fixture-{stride}"
                subprocess.run([sys.executable, "-B", "-O", str(TOOLS / "ValidatePositionEncoding.py"),
                                "--asset", str(asset), "--output", str(fixed)],
                               check=True, stdout=subprocess.DEVNULL)
                sample_path = fixed / "Report.json"
                report = json.loads(sample_path.read_text(encoding="utf-8"))
                self.assertEqual(report["gpuRecords"], 6)
                self.assertEqual(report["referencePagesByDiscardedPositionBits"], {})
                self.assertEqual(report["counts"]["storedBytes"], report["counts"]["decodedBytes"])
                self.assertEqual(report["candidates"][0]["netPayloadSavingsBytes"], (stride - 8) * 3 - 16)
                self.assertEqual(report["candidates"][0]["devicePositionSavingsBytes"], -4)
                export = [sys.executable, "-B", "-O", str(TOOLS / "ExportAdaptivePositionFixture.py"),
                          "--sample-report", str(sample_path), "--output"]
                subprocess.run([*export, str(fixture_dir)], check=True, stdout=subprocess.DEVNULL)
                outputs.append(((fixed / "GpuInputs.bin").read_bytes(), (fixture_dir / "Clusters.bin").read_bytes()))
                self.assertEqual(outputs[-1][1][:16], struct.pack("<8sQ", b"POS8DOM1", 1))
                manifest = json.loads((fixture_dir / "Manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["coverage"], "All meshstream pages")
                self.assertEqual(manifest["selectedPayloadSha256"], report["samplePayloadSha256"])
                self.assertEqual(manifest["directorySha256"], report["directorySha256"])
                stale = {**report, "directorySha256": "0" * 64}
                sample_path.write_text(json.dumps(stale), encoding="utf-8")
                result = subprocess.run([*export, str(root / f"bad-dir-{stride}")], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("asset directory changed", result.stderr)
                report["samplePayloadSha256"] = "0" * 64
                sample_path.write_text(json.dumps(report), encoding="utf-8")
                rejected = root / f"stale-{stride}"
                result = subprocess.run([*export, str(rejected)], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("fixed-grid payload changed", result.stderr)
                self.assertFalse((rejected / "Manifest.json").exists())
            self.assertEqual(outputs[0], outputs[1])


if __name__ == "__main__":
    unittest.main()
