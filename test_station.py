"""Regression checks for arrival accounting and camera-coordinate overlays."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image

from app import arrivals
from vision import Detector, turn_box


class InspectionRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parent
        cls.detector = Detector.load(root / "reference.npz")
        with Image.open(root / "samples" / "part-02.png") as image:
            cls.aligned = image.convert("RGB").resize((640, 640))
        cls.empty = Image.new("RGB", cls.aligned.size, "white")
        cls.partial = cls.empty.copy()
        cls.partial.paste(cls.aligned, (225, 0))

    def inspect_frames(self, sequence):
        frames = [SimpleNamespace(time=i / 10, to_image=lambda im=im: im)
                  for i, im in enumerate(sequence)]
        with patch("av.open") as open_video:
            reader = MagicMock()
            reader.decode.return_value = iter(frames)
            open_video.return_value.__enter__.return_value = reader
            return [self.detector.inspect(im)["decision"] for im, _, _ in arrivals("test", 0.08)]

    def test_departure_and_eof_preserve_brief_partial_arrivals(self):
        self.assertEqual(self.inspect_frames(
            [self.partial, self.partial, self.empty, self.empty, self.empty, self.partial]
        ), ["RETAKE", "RETAKE"])

    def test_alignment_and_brief_dropout_count_one_bottle(self):
        self.assertEqual(self.inspect_frames(
            [self.partial, self.empty, self.aligned, self.aligned, self.empty, self.aligned]
        ), ["HOLD"])

    def test_misaligned_bottle_lingering_across_timeout_is_counted_once(self):
        self.assertEqual(self.inspect_frames([self.partial] * 7 + [self.empty] * 4), ["RETAKE"])

    def test_overlay_tracks_rotation_in_rectangular_frame(self):
        image = Image.new("RGB", (660, 640), "white")
        image.paste(self.aligned, (10, 0))
        original = self.detector.inspect(image)
        self.assertEqual(original["decision"], "HOLD")
        for turns, op in enumerate((Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                                    Image.Transpose.ROTATE_270), 1):
            result = self.detector.inspect(image.transpose(op))
            self.assertEqual(result["decision"], original["decision"])
            self.assertEqual(result["defect"], original["defect"])
            self.assertEqual(result["severity"], original["severity"])
            target = turn_box(original["box"], image.size, turns)
            for actual, expected in zip(result["box"], target):
                self.assertLessEqual(abs(actual - expected), 3)
            hour = int(original["clock"].split()[0])
            self.assertEqual(result["clock"], f"{(hour - 3*turns) % 12 or 12} o'clock")


if __name__ == "__main__":
    unittest.main()
