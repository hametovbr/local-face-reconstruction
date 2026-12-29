"""Synthetic tests for the numerical modules in an isolated inference environment."""

import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

sys.path.insert(
    0, str(Path(__file__).resolve().parents[1] / "src/local_face_reconstruction/geometry")
)
from fusion import read
from neutral_views import choose
from proportions import cc, check_faces


class NumericalTests(unittest.TestCase):
    def test_cc_keeps_planar_open_quad_and_uv(self):
        xy = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        v = np.column_stack([xy, np.zeros(4)])
        q = np.arange(4)[None]
        pts, faces, tex = cc(v, q, xy[None])
        np.testing.assert_allclose(pts[:4, :2], 0.75 * xy + 0.125)
        np.testing.assert_allclose(pts[-1], [0.5, 0.5, 0])
        self.assertEqual(faces.shape, (4, 4))
        self.assertEqual(tex.shape, (4, 4, 2))
        self.assertAlmostEqual(check_faces(pts, pts, faces), 1.0)
        self.assertLess(check_faces(pts, pts * [-1, 1, 1], faces), 0.0)

    def test_cc_closed_cube(self):
        v = np.array(
            [
                [0, 0, 0],
                [1, 0, 0],
                [1, 1, 0],
                [0, 1, 0],
                [0, 0, 1],
                [1, 0, 1],
                [1, 1, 1],
                [0, 1, 1],
            ],
            float,
        )
        q = np.array(
            [[0, 3, 2, 1], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
        )
        pts, faces, tex = cc(v, q, v[q, :2])
        self.assertEqual(len(pts), 26)
        np.testing.assert_allclose(pts[0], [2 / 9] * 3)
        np.testing.assert_allclose(pts[-1], v[q[-1]].mean(0))
        self.assertEqual(len(faces), 24)
        self.assertEqual(len(tex), 24)

    def test_distinct_poses_and_groups(self):
        rows = [
            {"usable": i != 4, "index": i, "quality": 1.0, "group": i // 2, "yaw": yaw}
            for i, yaw in enumerate([-33, -30, 29, 25, 0, 3, 10, 8])
        ]
        selected = choose(rows)
        self.assertEqual(len({rows[i]["group"] for i in selected}), 4)
        self.assertTrue({1, 2, 5}.issubset(selected))
        self.assertNotIn(4, selected)

    def test_stale_map_rejected(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            f = folder / "face-depth-3.npz"
            np.savez(f, np.ones((4, 4)), source="view", crop_digest="abc")
            self.assertEqual(len(read(folder, "face-depth", 3, "view", "abc")), 1)
            for args in [("wrong", "abc"), ("view", "changed")]:
                with self.assertRaises(ValueError):
                    read(folder, "face-depth", 3, *args)
            np.savez(f, np.array([np.nan]), source="view", crop_digest="abc")
            with self.assertRaises(ValueError):
                read(folder, "face-depth", 3, "view", "abc")


if __name__ == "__main__":
    unittest.main()
