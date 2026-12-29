"""Synthetic checks of skin shading and UV conventions."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from skin_capture import frame
from skin_fit import basis, linear, solve_light, srgb, unit


class MaterialTests(unittest.TestCase):
    def test_srgb(self):
        a = np.arange(256, dtype="f")
        np.testing.assert_allclose(srgb(linear(a)), a, atol=0.0001)

    def test_white_balance_and_outliers(self):
        rng = np.random.default_rng(814)
        n = unit(rng.normal(size=(5000, 3)))
        B = basis(n, n)
        expected = n[:, 0, None] * 0.21 + n[:, 1, None] * 0.32 + np.array([0.15, -0.12, 0.03])
        raw = expected.copy()
        raw[::7] += 2.0
        fit = solve_light(B, raw, np.ones(len(raw)))
        self.assertLess(np.mean(abs(B @ fit - expected)), 0.015)

    def test_sparse(self):
        with self.assertRaises(ValueError):
            solve_light(np.ones((10, 11)), np.ones((10, 3)), np.ones(10))

    def test_tangent(self):
        p = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]])
        for sign in [1, -1]:
            a, b = frame(p, p[:, :, :2] * [1, sign])
            np.testing.assert_array_equal(a, [[1, 0, 0]])
            np.testing.assert_array_equal(b, [[0, sign, 0]])


if __name__ == "__main__":
    unittest.main()
