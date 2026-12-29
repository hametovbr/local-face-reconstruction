"""Transfer consistent relative depth to a subdivided, asymmetric neutral head."""

import argparse
import json
import warnings
from pathlib import Path

import cv2
import numpy as np
from scipy.sparse import coo_matrix


def split(q, uv, v):
    edges = np.stack([q, np.roll(q, -1, 1)], 2).reshape(-1, 2)
    pairs, index = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    mid = index.reshape(q.shape) + len(v)
    center = np.broadcast_to(np.arange(len(q))[:, None] + len(v) + len(pairs), q.shape)
    faces = np.stack([q, mid, center, np.roll(mid, 1, 1)], 2).reshape(-1, 4)
    m = (uv + np.roll(uv, -1, 1)) / 2
    tex = np.stack(
        [uv, m, np.broadcast_to(uv.mean(1, keepdims=True), uv.shape), np.roll(m, 1, 1)], 2
    )
    return faces, tex.reshape(-1, 4, 2), np.concatenate([v, v[pairs].mean(1), v[q].mean(1)])


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)


def face(v, q):
    i, j, k, l = q.T
    return np.cross(v[k] - v[i], v[l] - v[j])


def normals(v, q):
    a = np.zeros_like(v)
    f = face(v, q)
    for j in q.T:
        np.add.at(a, j, f)
    return unit(a)


def measure(p, q, data, f, size):
    A = data["A"]
    xy = (p[:, :2] / p[:, 2:] * f + size / 2) * A[0, 0] + A[:, 2]
    x, y = np.rint(xy).astype(int).T
    inside = (x > 2) & (x < 509) & (y > 2) & (y < 509)
    x = x.clip(0, 511)
    y = y.clip(0, 511)
    depth = p[:, 2]
    buf = np.full((512, 512), 1e6)
    np.minimum.at(buf, (y, x), depth)
    visible = inside & (depth < cv2.erode(buf, np.ones((5, 5), "uint8"))[y, x] + 0.035)
    normal = normals(p, q)
    cos = (unit(-p) * normal).sum(1)
    labels = data["labels"]
    glasses = cv2.dilate((labels == 3).astype("uint8"), np.ones((9, 9), "uint8"))
    allowed = visible & (cos > 0.42) & (glasses[y, x] == 0)
    rgb = data["crop"][y, x, ::-1] / 255.0
    allowed &= rgb.max(1) < 0.985
    color = allowed & np.isin(labels[y, x], [1, 2, 6, 7, 11, 12])
    skin = allowed & np.isin(labels[y, x], [1, 2])
    z = cv2.GaussianBlur(data["z"].astype(float), (0, 0), 2)
    design = np.column_stack([z[y, x], np.ones(len(x))])
    if skin.sum() < 300:
        raise ValueError("Not enough visible skin")
    good = skin.copy()
    for _ in range(4):
        coeff = np.linalg.lstsq(design[good], 1 / depth[good], rcond=None)[0]
        delta = depth - 1 / np.maximum(design @ coeff, 1e-6)
        good = skin & (abs(delta) < max(0.035, np.median(abs(delta[skin])) * 2.5))
    # Use agreement with image-derived depth gradients to suppress edges.
    D = 1 / np.maximum(z * coeff[0] + coeff[1], 1e-6)
    dy, dx = np.gradient(D)
    slope = unit(np.column_stack([dx[y, x] * f * A[0, 0], dy[y, x] * f * A[0, 0], -depth]))
    agree = (normal * slope).sum(1)
    use = skin & (agree > 0.75) & (abs(delta) < 0.11) & (coeff[0] > 0)
    return (
        np.where(use, delta * cos, np.nan),
        np.where(color[:, None], rgb, np.nan),
        float(coeff[0]),
    )


def smooth(q, n):
    i = q.ravel()
    j = np.roll(q, 1, 1).ravel()
    a = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n)).tocsr()
    a = a + a.T
    return a.multiply(1 / np.maximum(a.sum(axis=1).A, 1)).tocsr()


def median(x):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmedian(x, axis=0)


def run(fit, out):
    with np.load(fit / "fit.npz") as data:
        d = dict(data)
    n = len(d["weight"])
    v = np.column_stack([d["vertices"], d["basis"].reshape(len(d["vertices"]), -1)])
    q, uv = d["faces"], d["uv"]
    for _ in range(2):
        q, uv, v = split(q, uv, v)
    v, basis = v[:, :3], v[:, 3:].reshape(len(v), -1, 3)
    groups = {}
    held = []
    scales = []
    for i, path in enumerate(d["paths"]):
        path = Path(path)
        if path.parent.name == "evaluation":
            raise ValueError("Sealed split")
        with np.load(out / f"{i}.npz") as maps:
            if str(maps["source"]) != path.stem:
                raise ValueError("Mismatched map")
            shape = v + np.einsum("ijk,j->ik", basis, d["expression"][i])
            p = shape @ d["R"][i].T + d["t"][i]
            delta, color, k = measure(p, q, maps, d["focal"][i], d["size"][i])
            scales.append(k)
            if i >= n:
                held.append(delta)
                continue
            rows = json.loads((path.parent / "views.json").read_bytes())["views"]
            group = next(r["group"] for r in rows if r["id"] == path.stem)
            groups.setdefault(group, []).append(np.column_stack([delta, color]))
    obs = np.stack([median(items) for items in groups.values()])
    depth = obs[:, :, 0]
    support = np.isfinite(depth).sum(0)
    center = np.nan_to_num(median(depth))
    mad = np.nan_to_num(median(abs(depth - center)))
    rgb = np.nan_to_num(median(obs[:, :, 1:]), nan=0.62)
    painted = np.isfinite(obs[:, :, 1]).sum(0) >= 3
    rgb[~painted] = 0.62
    W = smooth(q, len(v))

    def blur(x, count):
        for _ in range(count):
            x = 0.5 * (x + W @ x)
        return x

    trusted = (support >= 5) & (mad < 0.04) & (v[:, 2] > 0.35)
    confidence = trusted * np.minimum(support / 12, 1) * np.exp(-((mad / 0.035) ** 2))
    offset = blur(np.clip(center, -0.025, 0.025) * confidence, 5) * trusted
    normal = normals(v, q)
    base = face(v, q)
    for _ in range(12):
        moved = v + normal * offset[:, None]
        ratio = (base * face(moved, q)).sum(1) / np.maximum((base**2).sum(1), 1e-20)
        for j in range(4):
            i, k, l = q[:, [j, (j + 1) % 4, (j + 2) % 4]].T
            before = np.cross(v[k] - v[i], v[l] - v[i])
            after = np.cross(moved[k] - moved[i], moved[l] - moved[i])
            ratio = np.minimum(ratio, (before * after).sum(1) / (before**2).sum(1))
        bad = q[ratio < 0.65]
        if not len(bad):
            break
        offset[np.unique(bad)] *= 0.5
    else:
        raise ValueError("Unstable mesh")
    report = {
        "vertices": len(v),
        "quads": len(q),
        "groups": len(groups),
        "positive_scales": int((np.array(scales) > 0).sum()),
        "painted": int(painted.sum()),
        "trusted": int(trusted.sum()),
        "min_area_ratio": float(ratio.min()),
        "max_shift": float(abs(offset).max()),
    }
    for key, side in [("left", v[:, 0] < 0), ("right", v[:, 0] > 0)]:
        report[key] = int((trusted & side).sum())
    report["development"] = []
    for delta in held:
        ok = trusted & np.isfinite(delta)
        if not ok.any():
            raise ValueError("No development overlap")
        report["development"].append(
            [
                int(ok.sum()),
                float(np.mean(abs(delta[ok]))),
                float(np.mean(abs(delta[ok] - offset[ok]))),
            ]
        )
    np.savez(
        out / "detail.npz",
        v=v,
        moved=moved,
        q=q,
        uv=uv,
        color=rgb,
        confidence=confidence,
        painted=painted,
    )
    (out / "detail.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ["fit", "out"]:
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
