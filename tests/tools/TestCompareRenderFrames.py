"""Unit tests for Tools/CompareRenderFrames.py frame pairing and validation contracts."""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path
import tempfile
import unittest

try:
    from PIL import Image
except ImportError:
    Image = None

spec = importlib.util.spec_from_file_location(
    'compare_frames', Path(__file__).resolve().parents[2] / 'Tools/CompareRenderFrames.py'
)
compare_frames = importlib.util.module_from_spec(spec) if Image is not None else None
if compare_frames is not None:
    spec.loader.exec_module(compare_frames)


@unittest.skipIf(Image is None, 'Pillow is required for CompareRenderFrames tests')
class CompareRenderFramesTests(unittest.TestCase):
    def test_find_frames_detects_gaps_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            Image.new('RGB', (4, 4), (10, 20, 30)).save(root / 'frame-0001.png')
            Image.new('RGBA', (4, 4), (10, 20, 30, 255)).save(root / 'frame-0002.png')
            found = compare_frames.find_frames(root, 'frame-')
            self.assertEqual(sorted(found.keys()), [1, 2])
            self.assertEqual(compare_frames.read_rgb(found[2]).size, (4, 4))

            Image.new('RGB', (4, 4), (0, 0, 0)).save(root / 'frame-1.png')
            with self.assertRaisesRegex(ValueError, 'Duplicate frame 1'):
                compare_frames.find_frames(root, 'frame-')

    def test_read_rgb_rejects_grayscale_png(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'gray.png'
            Image.new('L', (4, 4), 128).save(path)
            with self.assertRaisesRegex(ValueError, 'Expected 8-bit RGB or RGBA PNG'):
                compare_frames.read_rgb(path)

    def test_compare_rejects_mismatched_or_gapped_indices(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            a_dir = root / 'A'
            b_dir = root / 'B'
            a_dir.mkdir()
            b_dir.mkdir()
            for idx in (0, 2):
                Image.new('RGB', (4, 4), (1, 2, 3)).save(a_dir / f'frame-{idx}.png')
                Image.new('RGB', (4, 4), (1, 2, 3)).save(b_dir / f'frame-{idx}.png')
            args = argparse.Namespace(
                a=a_dir, b=b_dir, prefix_a='frame-', prefix_b='frame-',
                fps=30, diff_gain=4, output=root / 'out', ffmpeg=None,
            )
            with self.assertRaisesRegex(ValueError, 'identical, contiguous frame indices'):
                compare_frames.compare(args)


if __name__ == '__main__':
    unittest.main()
