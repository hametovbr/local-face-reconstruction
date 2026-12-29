"""Compare equal pose solvers with and without a free focal on fit views only."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from scipy.optimize import least_squares


def measure(xyz, xy, size, offset):
    center = np.asarray(size) * 0.5
    focal = 1.2 * max(size)
    train = np.arange(len(xy)) % 4 != offset
    scale = np.linalg.norm(np.ptp(xy[train], axis=0))
    K = np.array([[focal, 0, center[0]], [0, focal, center[1]], [0, 0, 1.0]], float)
    start = perf_counter()
    ok, r, t = cv2.solvePnP(xyz[train], xy[train], K, None, flags=cv2.SOLVEPNP_EPNP)
    if not ok:
        raise ValueError("Invalid pose")
    initial = np.r_[r.flatten(), t.flatten()]
    pnp_time = perf_counter() - start

    def project(p):
        points = xyz @ cv2.Rodrigues(p[:3])[0].T + p[3:6]
        if np.min(points[:, 2]) <= 0:
            raise ValueError("Point behind camera")
        return (
            points[:, :2] / points[:, 2:] * (focal if len(p) == 6 else focal * np.exp(p[6]))
            + center
        )

    def residual(p):
        delta = ((project(p) - xy)[train] / scale).flatten()
        return delta if len(p) == 6 else np.r_[delta, 0.04 * p[6]]

    def score(p, elapsed):
        e = np.linalg.norm(project(p)[~train] - xy[~train], axis=1) / scale
        return [np.median(e), np.percentile(e, 90), elapsed, np.exp(p[6]) if len(p) == 7 else 1]

    result = [score(initial, pnp_time)]
    for free in [None, 2.0, 1.2]:
        start = perf_counter()
        params = np.r_[initial, 0.0] if free else initial
        limit = np.r_[np.full(6, np.inf), np.log(free)] if free else np.full(6, np.inf)
        fit = least_squares(
            residual,
            params,
            bounds=(-limit, limit),
            loss="soft_l1",
            f_scale=0.015,
            max_nfev=300,
            ftol=1e-6,
            x_scale="jac",
        )
        if not fit.success:
            raise ValueError("Solver failed")
        result.append(score(fit.x, perf_counter() - start + pnp_time))
    return result


def compare(template, scan):
    with np.load(template / "bindings.npz", allow_pickle=False) as b:
        xyz = (b["vertices"][b["anchors"]] * b["barycentric"][:, :, None]).sum(1) * [1, -1, -1]
    root = scan / "fit"
    rows = json.loads((root / "views.json").read_bytes())["views"]
    if not rows or any(r["reason"] != "selected" for r in rows):
        raise ValueError("Invalid views")
    results = []
    for row in rows:
        xy = np.array(json.loads((root / (row["id"] + ".json")).read_bytes()))
        results.append([measure(xyz, xy, row["size"], k) for k in range(4)])
    data = np.array(results)
    med = np.median(data, axis=1)
    summary = {}
    for i, name in enumerate(("pnp", "fixed", "free", "narrow")):
        m = med[:, i, :]
        summary[name] = {
            "median": float(np.median(m[:, 0])),
            "tail": float(np.median(m[:, 1])),
            "ms": float(1000 * np.median(m[:, 2])),
        }
    summary.update(
        views=len(rows),
        groups=len({r["group"] for r in rows}),
        improved=int((med[:, 2, 0] < med[:, 1, 0]).sum()),
        bound_folds=int((np.abs(np.log(data[:, :, 2, 3])) > np.log(2) - 0.001).sum()),
        narrow_improved=int((med[:, 3, 0] < med[:, 1, 0]).sum()),
        narrow_bounds=int((np.abs(np.log(data[:, :, 3, 3])) > np.log(1.2) - 0.001).sum()),
        fits=4 * len(rows),
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", required=True, type=Path)
    parser.add_argument("--scan", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.template, args.scan), indent=2))
