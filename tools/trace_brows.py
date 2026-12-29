"""Trace independent brows on the registered UV chart and sample fixed strand roots."""

import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_portrait import ramp


def trace(cache, portrait, primary, second, out):
    with np.load(cache / "surface.npz") as chart:
        p, n, prior, ix, w = [chart[k] for k in ["p", "n", "prior", "ix", "weights"]]
    with np.load(portrait / "shape.npz") as shape:
        v = shape["v"]
        if not np.allclose((v[ix] * w[:, :, None]).sum(1), p, atol=2e-6):
            raise ValueError("Mismatched surface chart")
        ref = shape["pre_skull"]
    out.mkdir(parents=True)
    with np.load(primary / "trace.npz") as a, np.load(second / "trace.npz") as b:
        result = dict(a)
        theta = a["angles"]
        if not np.array_equal(theta, b["angles"]):
            raise ValueError("Unexpected hairline grid")
        # Side silhouettes often leave the frontal camera. Fall back to the
        # near side, retaining measured asymmetry in the central forehead.
        mix = 0.78 * a["line"] + 0.22 * b["line"]
        ends = np.interp(
            abs(theta), [0.71, 0.86, 0.98, 1.10, 1.16], [0.68, 0.56, 0.395, 0.34, 0.31]
        )
        valid = ramp(abs(theta), 1.02, 0.68) * ramp(mix, 0.29, 0.49)
        result["line"] = gaussian_filter1d(valid * mix + (1 - valid) * ends, 1.2)
        np.savez(out / "trace.npz", **result)
    rng = np.random.default_rng(550)
    x, y, z = p.T
    samples = []
    for side in (-1, 1):
        u = side * x
        grid = np.linspace(0.13, 0.5, 39)
        idx = np.where((u > 0.095) & (u < 0.55) & (y > 0.15) & (y < 0.354) & (z > 0.46))[0]
        darkness = ramp(prior[idx, 0], 183, 130)
        freq = np.exp(-0.5 * ((u[idx, None] - grid) / 0.022) ** 2) * darkness[:, None] ** 2
        if np.sum(freq) < 100:
            raise ValueError("Insufficient brow contrast")
        path = (freq * y[idx, None]).sum(0) / freq.sum(0).clip(0.0001)
        good = freq.sum(0) > freq.sum(0).max() * 0.065
        path = gaussian_filter1d(np.interp(grid, grid[good], path[good]), 1.4)
        print(side, path[::6].round(3))
        center = np.interp(u[idx], grid, path)
        arch = (u[idx] - 0.12) / 0.40
        sigma = 0.033 - 0.016 * ramp(arch, 0.42, 0.95)
        dy = (y[idx] - center) / sigma
        prob = (
            np.exp(-0.5 * dy**2)
            * (0.29 + 0.71 * darkness)
            * ramp(arch, 0, 0.19)
            * ramp(arch, 1, 0.69)
            * ramp(abs(dy), 2.25, 1.3)
        )
        choice = rng.choice(len(idx), size=490, p=prob / prob.sum(), replace=False)
        ids = idx[choice]
        slope = np.interp(u[ids], grid, np.gradient(path, grid))
        samples.append(
            np.column_stack(
                [
                    p[ids],
                    n[ids],
                    arch[choice],
                    dy[choice],
                    slope,
                    ((ref[ix[ids]] - v[ix[ids]]) * w[ids, :, None]).sum(1),
                ]
            )
        )
    np.save(out / "brows.npy", np.vstack(samples))


if __name__ == "__main__":
    trace(*map(Path, sys.argv[1:]))
