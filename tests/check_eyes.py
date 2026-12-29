"""Synthetic tests for the eye refinement tools. No portrait assets are needed."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from eye_appearance import iris_fit, iris_tone, tracks, upper_fold
from refine_eyes import lid_adjustment, refine, shape_lids


def outline():
    x = np.linspace(40, 140, 9)
    dy = 22 * (1 - ((x - 90) / 50) ** 2)
    top = np.column_stack([x, 80 - dy])
    low = np.column_stack([x, 80 + dy])
    return np.vstack([top, low[-2:0:-1]])


class EyeTests(unittest.TestCase):
    def test_partial_disk_between_lids(self):
        y, x = np.indices((160, 180))
        trace = outline()
        top, bot = tracks(trace, x)
        iris = np.hypot(x - 94, y - 77) < 21
        inside = (y > top) & (y < bot)
        rgb = np.full((160, 180, 3), [55, 30, 27], dtype="uint8")
        rgb[inside] = [180, 162, 150]
        rgb[inside & iris] = [54, 32, 28]
        rgb[73:76, 89:94] = 230
        center, radius, score = iris_fit(rgb, trace)
        self.assertGreater(score, 25.0)
        np.testing.assert_allclose(center, [94, 77], atol=2.0)
        self.assertAlmostEqual(radius, 21, delta=1.5)
        np.testing.assert_array_equal(iris_tone(rgb, trace, center, radius), [54, 32, 28])

    def test_reject_bad_reference(self):
        blank = np.full((160, 180, 3), 100, dtype="uint8")
        self.assertEqual(iris_fit(blank, outline())[2], 0.0)
        with self.assertRaises(ValueError):
            iris_fit(blank, outline() * 0.12)
        self.assertEqual(upper_fold(blank, outline())[1], 0)

    def test_subtle_crease_is_measured_per_side(self):
        y, x = np.indices((160, 180))
        trace = outline()
        top = tracks(trace, x)[0]
        rgb = 180.0 - 42 * np.exp(-(((y - top + 15) / 2) ** 2))
        height, quality = upper_fold(np.repeat(rgb[:, :, None], 3, axis=2).astype("uint8"), trace)
        self.assertGreater(quality, 0.8)
        self.assertAlmostEqual(height, 0.15, delta=0.009)

    def test_new_radius_preserves_shell_and_far_vertices(self):
        eyes = np.array([[0.25, 0.04, 0.65, 0.13]])
        span = np.linspace(-0.08, 0.08, 18)
        sphere = np.column_stack([span, span * 0, np.sqrt(0.132**2 - span**2)])
        vertices = np.vstack(
            [sphere + eyes[0, :3], [-0.25, 0.04, 0.80], [0.78, -0.2, -0.18], [0, -0.55, 0.97]]
        )
        view = (
            np.diag([1.0, -1.0, -1.0]),
            np.array([0.0, 0.0, 5.0]),
            500.0,
            np.array([400.0, 300.0]),
        )
        axis = np.linspace(410, 450, 15)
        aperture = [(axis, axis * 0 + 285, axis * 0 + 305, eyes[0], view)]
        offsets = np.zeros((1, 2, 25, 2))
        shift = np.array([[0.005, 0.002, -0.004, 0.008]])
        moved, fitted = shape_lids(vertices, eyes, shift, offsets, aperture)
        radii = np.linalg.norm(moved[:-3] - fitted[0, :3], axis=1)
        np.testing.assert_allclose(radii, 0.14, atol=0.00005)
        np.testing.assert_array_equal(moved[-3:], vertices[-3:])
        rest, _ = shape_lids(vertices, eyes, shift, offsets, aperture, strength=0)
        np.testing.assert_array_equal(rest, vertices)

    def test_geometric_fit_ignores_unselected_data(self):
        fit = {
            "R": np.repeat(np.diag([1.0, -1.0, -1.0])[None], 4, 0),
            "t": np.tile([0.0, 0.0, 5.0], (4, 1)),
            "focal": np.full(4, 500.0),
            "size": np.tile([400.0, 300.0], (4, 1)),
        }
        eyes = np.array([[0.25, 0.04, 0.65, 0.13], [-0.25, 0.04, 0.65, 0.13]])
        src = np.zeros((2, 2, 25, 2))
        curves = {i: (None, src, src + 1) for i in [0, 1, 2]}
        first = lid_adjustment(eyes, fit, [0, 1, 2], curves, 0)
        curves[3] = (None, src, src + 50)
        later = lid_adjustment(eyes, fit, [0, 1, 2], curves, 0)
        for a, b in zip(first, later, strict=True):
            np.testing.assert_array_equal(a, b)

    def test_reject_reserved_primary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "selection.json").write_text(json.dumps({"fit": [0, 1, 2, 3]}))
            (root / "contours.json").write_text(json.dumps({"fit": [0, 1, 2], "check": [3]}))
            with self.assertRaisesRegex(ValueError, "disjoint"):
                refine(root, root, root / "out", 3)
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
