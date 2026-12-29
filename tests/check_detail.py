"""Run with the inference interpreter against private fit and detail folders."""

import sys
from pathlib import Path

import numpy as np


def check(fit, out):
    with np.load(fit / "fit.npz") as src, np.load(out / "detail.npz") as d:
        n = len(src["vertices"])
        np.testing.assert_array_equal(src["vertices"], d["v"][:n])
        assert len(d["q"]) == 16 * len(src["faces"])
        assert d["uv"].shape == (*d["q"].shape, 2)
        assert all(np.isfinite(d[k]).all() for k in d.files)
        assert d["q"].min() == 0 and d["q"].max() == len(d["v"]) - 1
        delta = d["moved"] - d["v"]
        assert np.linalg.norm(delta, axis=1).max() <= 0.025001
        assert not delta[d["confidence"] == 0].any()
        for sign in [1, -1]:
            assert np.any(delta[d["v"][:, 0] * sign > 0])
        for j in range(4):
            ids = d["q"][:, [j, (j + 1) % 4, (j + 2) % 4]]

            def normal(v, ids=ids):
                a, b, c = v[ids].transpose(1, 0, 2)
                return np.cross(b - a, c - a)

            assert ((normal(d["v"]) * normal(d["moved"])).sum(1) > 0).all()
        print(
            "Verified topology, finite arrays, both sides, unsupported vertices and triangle orientation."
        )


if __name__ == "__main__":
    check(*map(Path, sys.argv[1:]))
