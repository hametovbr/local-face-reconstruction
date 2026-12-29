"""Run with the inference interpreter without any private inputs."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from refine_contours import (
    depth_gap,
    ear_displacement,
    ear_taper,
    fit_ears,
    fit_eyes,
    offsets,
    refine,
)


class ContourTests(unittest.TestCase):
    def test_inverse_projection_and_roll(self):
        rotation = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]])
        fit = {
            "R": rotation[None],
            "t": np.array([[0.0, 0.0, 5.0]]),
            "focal": np.array([500.0]),
            "size": np.array([[300, 400]]),
        }
        eye = np.array([[0.25, 0.04, 0.65, 0.13]])
        expected = np.array([0.008, -0.011])
        src = np.zeros((1, 2, 25, 2))
        dest = src + 500 * (rotation[:2, :2] @ expected) / (5 - 0.65 - 0.7 * 0.13)
        delta = offsets(eye, fit, 0, (None, src, dest))
        np.testing.assert_allclose(delta, np.broadcast_to(expected, delta.shape))

    def test_rigid_center_and_radial_clearance(self):
        r = 0.13
        eyes = np.array([[0.28, 0.06, 0.65, r], [-0.28, 0.06, 0.65, r]])
        xyz = np.linspace(-0.08, 0.08, 18)
        sphere = np.column_stack([xyz, 0 * xyz, np.sqrt((r + 0.002) ** 2 - xyz**2)])
        vertices = np.concatenate([sphere + e[:3] for e in eyes])
        fit = {
            "R": np.diag([1.0, -1.0, -1.0])[None],
            "t": np.array([[0.0, 0.0, 5.0]]),
            "focal": np.array([500.0]),
            "size": np.array([[300, 400]]),
        }
        src = np.zeros((2, 2, 25, 2))
        src[0, :, :, 0] = np.linspace(170, 194, 25)
        src[1, :, :, 0] = np.linspace(106, 130, 25)
        src[:, 0, :, 1] = 188.0
        src[:, 1, :, 1] = 197.0
        observed = src.copy()
        observed[:, 0, :, 1] += 2
        observed[0, :, :, 0] -= 2
        observed[1, :, :, 0] += 2
        borders = [(a[0, :, 0], a[0, :, 1], a[1, :, 1]) for a in src]
        prior = vertices.copy()
        current, new = fit_eyes(vertices, eyes, fit, [0], {0: (borders, src, observed)})
        for i, chunk in enumerate(np.split(current, 2)):
            np.testing.assert_allclose(np.linalg.norm(chunk - new[i, :3], axis=1), r + 0.002)
        self.assertTrue(np.all(new[:, 1] < eyes[:, 1]))
        np.testing.assert_array_equal(prior, vertices)

    def test_taper_is_portable_between_camera_scales_and_sides(self):
        y = np.linspace(0, 1, 1001)
        xy = np.column_stack([1 - 0.2 * y, y])
        expected = ear_taper(xy, 1)
        self.assertAlmostEqual(expected, 0.124, delta=0.002)
        self.assertAlmostEqual(ear_taper(xy * [-200, 200] + [310, 160], -1), expected)
        self.assertIsNone(ear_taper(np.zeros((500, 2)), 1))
        self.assertIsNone(ear_taper(xy[:0], 1))
        self.assertIsNone(ear_taper(xy[(y < 0.6) | (y > 0.9)], 1))

    def test_ear_support_and_broad_helix(self):
        points = np.array(
            [
                [0.798, 0.126, -0.16],
                [0.818, 0.138, -0.16],
                [0.807, -0.263, -0.18],
                [0.73, 0.18, -0.16],
                [0.733, 0.12, -0.39],
                [0.80, 0.29, -0.16],
                [0.0, -0.15, 0.85],
                [-0.82, 0.13, -0.16],
            ]
        )
        shift = [0.021, 0.039, 0.003, 0.038]
        delta = ear_displacement(points, 1, shift)
        np.testing.assert_array_equal(delta[3:], 0)
        np.testing.assert_array_equal(delta[:, 2], 0)
        np.testing.assert_allclose(delta[:2, 1], shift[1])
        self.assertLess(delta[2, 0], 0)
        self.assertGreater(delta[1, 0], 0)
        mirror = [-1, 1, 1]
        np.testing.assert_allclose(ear_displacement(points * mirror, -1, shift), delta * mirror)

    def test_ear_fit_requires_both_sides_and_limits_outliers(self):
        vertices = np.array([[0.84, 0.12, -0.16], [-0.84, 0.12, -0.16]])
        rows = [(i, 1, None, 0.12, 0.08, np.full(4, 2.0)) for i in range(4)]
        with patch("refine_contours.ear_observations", return_value=rows):
            unchanged, shifts = fit_ears(vertices, None, None, range(4))
            np.testing.assert_array_equal(unchanged, vertices)
            self.assertEqual(shifts, [])
            rows.append((0, -1, None, 0.12, 0.08, np.full(4, 2.0)))
            fitted, shifts = fit_ears(vertices, None, None, range(4))
            np.testing.assert_allclose(shifts, [[0.021, 0.039, 0.011, 0.038]] * 2)
            self.assertLess(np.abs(fitted - vertices).max(), 0.04)

    def test_depth_support(self):
        xy = np.indices((7, 7)).reshape(2, -1).T * 0.01
        v = np.column_stack([xy, np.ones(len(xy))])
        mask = np.ones(len(v), bool)
        self.assertAlmostEqual(depth_gap(v, v - [0, 0, 0.03], mask), -0.03)
        with self.assertRaises(ValueError):
            depth_gap(v, v + [1, 1, 0], mask)

    def test_reject_measurement_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "selection.json").write_text(json.dumps({"fit": [0, 1, 2, 3]}))
            (root / "report.json").write_text(json.dumps({"ids": [0, 1, 2, 3]}))
            with self.assertRaisesRegex(ValueError, "same fitting views"):
                refine(root, root, root, root, root / "out", [3], 1.0)
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
