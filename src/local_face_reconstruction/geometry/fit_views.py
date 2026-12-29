"""Experimental fit on reviewed single-subject scans. Keep evaluation sealed."""

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import torch as T


def modes(v, neck):
    x, y, z = v.T
    gate = np.clip((z - 0.05) / 0.55, 0, 1)
    gate[neck] = 0
    centers = []
    for width in [0.32, 0.155]:
        for i in np.arange(-2, 3) * width:
            for j in np.arange(-3, 3) * width - 0.23:
                centers.append((i, j, width))
    i, j, w = np.array(centers).T
    g = (
        np.exp(-0.5 * ((x[:, None] - i) ** 2 + (y[:, None] - j) ** 2) / w**2)
        * gate[:, None]
        * w
        * 0.067
    )
    shape = (g[:, :, None, None] * np.eye(3)).reshape(len(v), -1, 3)

    def bell(a, b, c, d):
        return gate * np.exp(-0.5 * (((abs(x) - a) / c) ** 2 + ((y - b) / d) ** 2))

    up = np.array([0, 1.0, 0])
    return shape, np.stack(
        [
            -0.09
            * bell(0, -0.87, 0.36, 0.33)[:, None]
            * np.clip((-0.58 - y[:, None]) / 0.12, 0, 1)
            * up,
            0.055 * bell(0.25, -0.6, 0.12, 0.105)[:, None] * up,
            0.045 * bell(0.25, -0.6, 0.19, 0.12)[:, None] * np.array([np.sign(x), 0 * x, 0 * x]).T,
            0.04 * bell(0.29, 0.21, 0.19, 0.08)[:, None] * up,
            -0.035 * bell(0.29, 0.065, 0.13, 0.048)[:, None] * up,
        ],
        1,
    )


def solve(b, scan, out):
    T.set_num_threads(3)
    T.set_default_dtype(T.float64)
    v = b["vertices"]
    shape, expr = modes(v, b["neck"])

    def bind(a):
        return np.einsum("ij,ij...->i...", b["barycentric"], a[b["anchors"]])

    a = bind(v)
    mask = ~((a[:, 2] < 0.5) & (abs(a[:, 0]) < 0.37))
    a = a[mask]
    roots = []
    rows = []
    for role in ["fit", "development"]:
        root = scan / role
        for r in json.loads((root / "views.json").read_bytes())["views"]:
            if r["reason"] != "selected" or Path(r["id"]).name != r["id"]:
                raise ValueError("Bad view")
            rows.append(r)
            roots.append(root / r["id"])
        if role == "fit":
            n = len(rows)
    if not n or {r["group"] for r in rows[:n]} & {r["group"] for r in rows[n:]}:
        raise ValueError("Check splits")
    counts = Counter(r["group"] for r in rows[:n])
    weight = T.tensor([1 / counts[r["group"]] for r in rows[:n]])
    xy = np.stack([np.array(json.loads(p.with_suffix(".json").read_bytes()))[mask] for p in roots])
    size = np.array([r["size"] for r in rows])
    focal = size.max(1) * 1.2
    target = (xy - size[:, None] / 2) / focal[:, None, None]
    scale = T.tensor(np.linalg.norm(np.ptp(target, axis=1), axis=1))
    pose = []
    for points in target:
        ok, r, t = cv2.solvePnP(a * [1, -1, -1], points, np.eye(3), None, flags=cv2.SOLVEPNP_EPNP)
        if not ok:
            raise ValueError("PnP failed")
        pose.append(np.r_[r.flatten(), t.flatten()])
    pose = T.tensor(np.array(pose), requires_grad=True)
    identity = T.zeros(shape.shape[1], requires_grad=True)
    emotion = T.zeros(len(rows), expr.shape[1], requires_grad=True)
    A, S, E = map(T.tensor, (a, bind(shape)[mask], bind(expr)[mask]))

    def forward():
        x, y, z = pose[:, :3].T
        o = x * 0
        R = T.matrix_exp(T.stack([o, -z, y, z, o, -x, -y, x, o], 1).view(-1, 3, 3)) * T.tensor(
            [1.0, -1.0, -1.0]
        )
        pts = A + T.einsum("ijk,j->ik", S, identity) + T.einsum("ijk,bj->bik", E, emotion)
        p = pts @ R.transpose(1, 2) + pose[:, None, 3:]
        if p[:, :, 2].min() <= 0:
            raise ValueError("Invalid depth")
        err = (
            ((p[:, :, :2] / p[:, :, 2:] - T.as_tensor(target)) / scale[:, None, None])
            .square()
            .sum(2)
        )
        return err, R

    report = {"fit": n, "development": len(rows) - n, "anchors": len(a)}
    for stage in ["pose", "expression", "shared", "transfer"]:
        params = [pose]
        if stage != "pose":
            params.append(emotion)
        if stage == "shared":
            params.append(identity)
        opt = T.optim.LBFGS(
            params, max_iter=150, line_search_fn="strong_wolfe", tolerance_change=1e-10
        )

        def closure(stage=stage):
            for p in (pose, emotion, identity):
                p.grad = None
            err, _ = forward()
            loss = ((1 + err / 0.012**2).sqrt() - 1).mean(1) + 0.004 * emotion.square().sum(1)
            val = (loss[:n] * weight).sum() / weight.sum() + 0.00035 * identity.square().sum()
            if stage != "shared" and len(rows) > n:
                val = val + loss[n:].mean()
            val.backward()
            return val

        opt.step(closure)
        with T.no_grad():
            err, R = forward()
            e = err.sqrt().numpy()
            report[stage] = [
                np.median(np.quantile(m, [0.5, 0.9], axis=1), 1).tolist()
                for m in [e[:n], e[n:]]
                if len(m)
            ]
    neutral = v + np.einsum("ijk,j->ik", shape, identity.detach().numpy())

    def normals(v):
        i, j, k = b["faces"][:, :3].T
        return np.cross(v[j] - v[i], v[k] - v[i])

    if not np.isfinite(neutral).all() or (normals(v) * normals(neutral)).sum(1).min() <= 0:
        raise ValueError("Invalid deformation")
    np.savez(
        out / "fit.npz",
        vertices=neutral,
        faces=b["faces"],
        uv=b["uv"],
        expression=emotion.detach().numpy(),
        basis=expr,
        R=R.numpy(),
        t=pose.detach().numpy()[:, 3:],
        size=size,
        focal=focal,
        weight=weight.numpy(),
        paths=np.array([str(p.with_suffix(".png")) for p in roots]),
    )
    print(report, flush=True)
    (out / "geometry.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ["template", "scan", "out"]:
        p.add_argument("--" + name, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True)
    with np.load(args.template / "bindings.npz") as b:
        solve(b, args.scan, args.out)
