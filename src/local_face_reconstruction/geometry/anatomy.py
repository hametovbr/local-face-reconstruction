"""Anatomical candidate from trusted shared fit, detail mesh and fusion outputs."""

import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist


def centers(v):
    result = []
    for sign in (-1, 1):
        patch = v[
            (abs(v[:, 0] - sign * 0.30) < 0.24) & (abs(v[:, 1] - 0.075) < 0.21) & (v[:, 2] > 0.37)
        ]
        tree = cKDTree(patch)
        start = np.array([0.30 * sign, 0.075, 0.628])

        def loss(c, tree=tree, start=start):
            return -tree.query(c)[0] + 3 * np.linalg.norm(c - start) ** 2

        c = minimize(
            loss,
            start,
            method="Powell",
            bounds=list(
                zip(start - [0.023, 0.018, 0.012], start + [0.023, 0.018, 0.012], strict=True)
            ),
        ).x
        result.append([*c, tree.query(c)[0] - 0.001])
    return np.array(result)


def regional(b, fit, v):
    ids = np.array(
        [33, 133, 159, 145, 263, 362, 386, 374, 1, 2, 4, 98, 327, 61, 291, 0, 17, 37, 267, 84, 314]
    )
    tri = b["anchors"][ids]
    weights = b["barycentric"][ids]
    points = (v[tri] * weights[:, :, None]).sum(1)
    for j in range(8):
        x, y, _ = points[j]
        near = v[(abs(v[:, 0] - x) < 0.02) & (abs(v[:, 1] - y) < 0.03) & (v[:, 2] > 0.73)]
        if len(near):
            points[j] = near[np.argmin(np.linalg.norm(near[:, :2] - [x, y], axis=1))]
    expr = (fit["basis"][tri] * weights[:, :, None, None]).sum(1)
    targets = []
    jac = []
    scales = []
    for k, path in enumerate(fit["paths"]):
        obs = np.array(json.loads(Path(path).with_suffix(".json").read_bytes()))
        R = fit["R"][k]
        p = (points + np.einsum("ijk,j->ik", expr, fit["expression"][k])) @ R.T + fit["t"][k]
        xy = p[:, :2] / p[:, 2:]
        J = (R[None, :2] - xy[:, :, None] * R[None, 2:]) / p[:, 2:, None]
        jac.append(J)
        targets.append((obs[ids] - fit["size"][k] / 2) / fit["focal"][k] - xy)
        scales.append(np.linalg.norm(np.ptp(obs, axis=0)) / fit["focal"][k])
    J = np.array(jac)
    Y = np.array(targets)
    n = len(fit["weight"])
    shifts = []
    for j in range(len(ids)):
        A = J[:n, j]
        r = Y[:n, j]
        x = np.zeros(3)
        for _ in range(4):
            w = fit["weight"] / np.maximum(
                1, np.linalg.norm(A @ x - r, axis=1) * 40 / np.array(scales[:n])
            )
            x = np.linalg.solve(
                np.einsum("nij,nik,n->jk", A, A, w) + np.diag([0.035, 0.035, 0.15]),
                np.einsum("nij,ni,n->j", A, r, w),
            )
        shifts.append(np.clip(x, -0.018, 0.018))
    widths = np.repeat([0.065, 0.105, 0.083], [8, 5, 8])

    def field(x, lip=0):
        g = np.exp(-0.5 * (cdist(x, points) / widths) ** 2)
        return (g[:, :13] @ shifts[:13] + lip * (g[:, 13:] @ shifts[13:])) / np.maximum(
            g.sum(1, keepdims=True), 1
        )

    def score(amount, lip=0):
        if len(Y) == n:
            return None
        e = (
            np.linalg.norm(Y - np.einsum("nkij,kj->nki", J, amount * field(points, lip)), axis=2)
            / np.array(scales)[:, None]
        )
        return [np.median(e[n:, sl]) for sl in [slice(8), slice(8, 13), slice(13, None)]]

    return field(v), field(v, 1) - field(v), score


def run(template, shared, detail, fusion, out):
    out.mkdir(parents=True, exist_ok=True)
    d = dict(np.load(detail / "detail.npz"))
    q = d["q"]
    layers = np.load(fusion / "layers.npz")
    v = layers["prior"] + layers["depth"] + layers["normal"]
    rdf = np.loadtxt(fusion / "independent.obj", comments="f", usecols=(1, 2, 3))[:, [0, 2, 1]] * [
        1,
        1,
        -1,
    ]
    x, y, z = v.T
    # Estimate broad offsets with compact support from nearest projected surface samples.
    use = (z > 0.52) & (abs(x) < 0.68) & (y < 0.38) & (y > -0.98)
    samples = v[use]
    dist, k = cKDTree(rdf).query(samples, k=5)
    residual = rdf[k].mean(1) - samples
    good = (dist[:, 0] < 0.07) & (abs(residual[:, 2]) < 0.075)
    grid = samples[good][::24]
    delta = residual[good][::24]
    if len(grid) < 25:
        raise ValueError("Insufficient independent surface")

    def broad(x):
        weights = np.exp(-0.5 * (cdist(x, grid) / 0.15) ** 2)
        return weights @ delta / np.maximum(weights.sum(1, keepdims=True), 12) * [0.28, 0.28, 0.45]

    coarse = np.vstack([broad(a) for a in np.array_split(v, 32)])
    coarse *= (1 - np.exp(-0.5 * (((abs(x) - 0.29) / 0.20) ** 2 + ((y - 0.075) / 0.14) ** 2)))[
        :, None
    ]
    local, lips, score = regional(
        np.load(template / "bindings.npz"), dict(np.load(shared / "fit.npz")), v + coarse
    )

    def safe(new):
        for j in range(4):
            a, b, c = q[:, [j, (j + 1) % 4, (j + 2) % 4]].T
            pre = np.cross(v[b] - v[a], v[c] - v[a])
            post = np.cross(new[b] - new[a], new[c] - new[a])
            if ((pre * post).sum(1) < 0.7 * (pre * pre).sum(1)).any():
                return False
        return True

    for _ in range(10):
        if all(safe(v + delta) for delta in [coarse, local, coarse + local, coarse + local + lips]):
            break
        coarse *= 0.8
        local *= 0.8
        lips *= 0.8
    else:
        raise ValueError("Unsafe deformation")
    final = v + coarse + local
    eyes = centers(final)
    np.savez(
        out / "candidate.npz",
        v=v,
        q=q,
        uv=d["uv"],
        coarse=coarse,
        local=local,
        lips=lips,
        eyes=eyes,
        color=d["color"],
    )
    report = {
        "eyes": eyes.tolist(),
        "before_local": score(0),
        "lip_trial": score(0.8**_, 1),
        "after_local": score(0.8**_),
        "peak": [np.linalg.norm(a, axis=1).max() for a in [coarse, local]],
    }
    print(report)
    (out / "regions.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
