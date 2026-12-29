"""Synthetic tests for the full-head fit. No private inputs or model assets required."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from skull_fit import (
    ANGLES,
    LIMIT,
    NAMES,
    analyze,
    contour,
    modes,
    observe,
    rays,
    sample_view,
    solve,
)


def view():
    return (np.diag([1.0, -1.0, -1.0]), np.array([0.0, 0.0, 5.0]), 500.0, np.array([256.0, 256.0]))


class SkullTests(unittest.TestCase):
    def test_silhouette_outside_boundary(self):
        params = view()
        p = np.array([[-0.8, -1.0, 0.0], [0.8, -1.0, 0.0], [0.8, 1.3, 0.0], [-0.8, 1.3, 0.0]])
        mesh = np.vstack([p, p * 0.75])
        quads = np.arange(8).reshape(2, 4)
        radius, _ = contour(mesh, quads, params)
        self.assertAlmostEqual(radius[ANGLES == 0].item(), rays(params)[0][1] - (256 - 130))
        np.testing.assert_allclose(radius[abs(ANGLES) == 90], 80)
        with self.assertRaisesRegex(ValueError, "visible"):
            contour(mesh, quads[:, ::-1], params)

    def test_hair_ear_and_background(self):
        params = view()
        center = rays(params)[0]
        y, x = np.indices((512, 512))
        radius = np.hypot(x - center[0], y - center[1])
        labels = np.zeros(x.shape, "uint8")
        labels[radius < 114] = 13
        labels[radius < 103] = 1
        labels[210:245, 371:409] = 8
        labels[225:241, 435:453] = 1
        distance, valid, hair = observe(np.eye(2, 3), labels, params)
        self.assertTrue(valid.all())
        np.testing.assert_allclose(distance, 114, atol=1)
        np.testing.assert_allclose(hair, 1)
        labels[:] = 0
        with self.assertRaisesRegex(ValueError, "visible"):
            observe(np.eye(2, 3), labels, params)
        labels[50:100, 235:277] = 1
        _, valid, _ = observe(np.eye(2, 3), labels, params)
        self.assertFalse(valid[ANGLES == 90].item())
        self.assertTrue(valid[ANGLES == 0].item())

    def test_exclude_clipped_scalp(self):
        labels = np.zeros((512, 512), "uint8")
        labels[:340, 150:362] = 1
        _, valid, _ = observe(np.eye(2, 3), labels, view())
        self.assertFalse(valid[ANGLES == 0].item())
        self.assertTrue(valid[ANGLES == 90].item())

    def test_protect_eyes_ears_and_jaw(self):
        ear = np.array([[0.758, 0.07, -0.15]])
        eye = np.array([[0.25, 0.04, 0.65, 0.13]])
        v = np.vstack(
            [ear, [0.399, 0.13, 0.61], [0, -0.8, 0.65], [0.72, 0.57, -0.15], [-0.72, 0.57, -0.15]]
        )
        fields = modes(v, ear, eye)
        np.testing.assert_array_equal(fields[:3], 0.0)
        np.testing.assert_allclose(fields[3, 0], -fields[4, 0])
        self.assertGreater(fields[3, 0, 0], 0)
        self.assertGreater(fields[3, 0, 1], 0)

    def test_robust_fit_with_a_bad_ray_and_missing_observations(self):
        n = len(NAMES)
        mat = np.zeros((82, n))
        mat[:, 0] = 1.0
        target = np.zeros(len(mat))
        row = {
            "mat": mat,
            "nuisance": np.zeros((len(mat), 3)),
            "target": target,
            "valid": np.arange(len(mat)) < 81,
            "weight": np.ones(len(mat)),
            "strength": 1.0,
        }
        np.testing.assert_array_equal(solve([row]), 0.0)
        target[:] = 0.032
        target[-2] = -0.12
        target[-1] = np.nan
        coef = solve([row] * 4)[:n]
        self.assertAlmostEqual(coef[0], 0.032, delta=0.003)
        self.assertTrue((abs(coef) <= LIMIT).all())

    def test_reject_stale_projected_mesh(self):
        R, t, f, center = view()
        fit = {"R": [R], "t": [t], "focal": [f], "size": [2 * center], "paths": ["frame.png"]}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            np.savez(root / "0.npz", source="frame", screen=np.zeros((3, 2)))
            with self.assertRaisesRegex(ValueError, "Stale head mask"):
                sample_view(np.eye(3), None, fit, 0, root, None, None)

    def test_keep_capture_groups_together(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "shared").mkdir()
            paths = [str(root / f"{i}.png") for i in range(5)]
            groups = [{"id": str(i), "group": i % 4} for i in range(5)]
            (root / "views.json").write_text(json.dumps({"views": groups}))
            np.savez(root / "shared" / "fit.npz", paths=paths, weight=np.ones(5))
            with self.assertRaisesRegex(ValueError, "capture group"):
                analyze(root, root, root, root / "out", [0, 1, 2, 3], [4])
            with self.assertRaisesRegex(ValueError, "distinct"):
                analyze(root, root, root, root / "out", [0, 1, 2, 3], [3])
            self.assertFalse((root / "out").exists())


if __name__ == "__main__":
    unittest.main()
