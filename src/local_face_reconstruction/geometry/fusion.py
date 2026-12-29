"""Cross-view transfer of relative depth and surface normals."""

import hashlib
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
from detail_fit import median, normals, smooth, split, unit


def align(val, target, mask):
    x = np.column_stack([val, np.ones(len(val))])
    use = mask.copy()
    for _ in range(4):
        if use.sum() < 200:
            raise ValueError("Insufficient calibration")
        a = np.linalg.lstsq(x[use], target[use], rcond=None)[0]
        r = abs(x @ a - target)
        use = mask & (r < 3 * np.median(r[mask]) + 1e-8)
    if a[0] <= 0:
        raise ValueError("Invalid scale")
    return x @ a


def read(folder, name, i, source, digest):
    with np.load(folder / f"{name}-{i}.npz") as d:
        if str(d["source"]) != str(source):
            raise ValueError("Source mismatch")
        if str(d["crop_digest"]) != digest:
            raise ValueError("Mismatched crop")
        outputs = [d[k] for k in sorted(d.files) if k.startswith("arr_")]
        if len(outputs) != (4 if name == "real-dense-face-s" else 1) or not all(
            a.size and np.isfinite(a).all() for a in outputs
        ):
            raise ValueError("Invalid specialist output")
        return outputs


def reconstruct(views, tri, out):
    # Weighted ray intersection in the neutral coordinate frame.
    ids, faces = np.unique(tri, return_inverse=True)
    faces = faces.reshape(-1, 3)
    rays = []
    centers = []
    weights = []
    for uv, lv, R, t in views:
        r = unit(np.column_stack([uv[ids], np.ones(len(ids))])) @ R
        rays.append(np.eye(3) - r[:, :, None] * r[:, None, :])
        centers.append(-t @ R)
        w = np.exp(np.clip(np.median(lv[ids]) - lv[ids, 0], -2, 1))
        weights.append(w)
    mats = np.stack(rays)
    rhs = np.einsum("bnij,bj->bni", mats, centers)
    w = np.stack(weights)
    for _ in range(4):
        xyz = np.linalg.solve(
            (mats * w[:, :, None, None]).sum(0), (rhs * w[:, :, None]).sum(0)[..., None]
        ).squeeze(-1)
        dist = np.linalg.norm(np.einsum("bnij,nj->bni", mats, xyz) - rhs, axis=2)
        w = np.stack(weights) / np.maximum(1, dist / 0.035)
    with (out / "independent.obj").open("w") as stream:
        np.savetxt(stream, xyz[:, [0, 2, 1]] * [1, -1, 1], fmt="v %.7f %.7f %.7f")
        np.savetxt(stream, faces + 1, fmt="f %d %d %d")
    return len(xyz), float(np.median(dist))


def measure(i, fit, v, q, basis, maps, out):
    R, t, f, size = [fit[k][i] for k in ("R", "t", "focal", "size")]
    p = (v + np.einsum("ijk,j->ik", basis, fit["expression"][i])) @ R.T + t
    z = p[:, 2]
    with np.load(maps / f"{i}.npz") as m:
        A = m["A"]
        labels = m["labels"]
        source = str(m["source"])
    if source != Path(fit["paths"][i]).stem:
        raise ValueError("Bad map")
    uv = (p[:, :2] / z[:, None] * f + size / 2) * A[0, 0] + A[:, 2]
    x, y = np.rint(uv).astype(int).T
    inside = (x > 2) & (x < 509) & (y > 2) & (y < 509)
    x = x.clip(0, 511)
    y = y.clip(0, 511)
    buf = np.full((512, 512), 1e5)
    np.minimum.at(buf, (y, x), z)
    visible = z < cv2.erode(buf, np.ones((5, 5), "uint8"))[y, x] + 0.035
    n = normals(p, q)
    cos = (n * unit(-p)).sum(1)
    keep = (
        inside & visible & (cos > 0.55) & np.isin(labels[y, x], [1, 2, 11, 12]) & (v[:, 2] > 0.35)
    )
    keep &= cv2.dilate((labels == 3).astype("uint8"), np.ones((9, 9), "uint8"))[y, x] == 0

    digest = hashlib.sha256((maps / f"{i}.npz").read_bytes()).hexdigest()

    def get(name):
        return read(out, name, i, source, digest)

    xy, lv, rd, lz = get("real-dense-face-s")
    xy = (xy + 1) * 256
    dist, idx = cKDTree(xy).query(uv, k=4)
    weights = np.exp(np.clip(-lz[idx, 0] + np.median(lz), -3, 1)) / (1 + dist**2)
    raw = (weights * rd[idx, 0]).sum(1) / weights.sum(1)
    ok = keep & (dist[:, 0] < 6) & (lz[idx[:, 0], 0] < np.percentile(lz, 85))
    rdf = (z - align(raw, z, ok)) * cos
    fd = get("face-depth")[0][y, x]
    dep = (z - 1 / np.maximum(align(fd, 1 / z, keep), 1e-6)) * cos
    px = unit(get("pixel3dmm-normals")[0][y, x] * [1, -1, -1])
    sa = unit(cv2.resize(get("sapiens")[0], (512, 512))[y, x] * [1, -1, -1])
    print(i, [(a[keep] * n[keep]).mean(0).round(3).tolist() for a in [px, sa]], flush=True)
    residuals = np.stack([np.where(ok, rdf, np.nan), np.where(keep, dep, np.nan)])
    residuals[abs(residuals) > 0.12] = np.nan
    vec = np.stack(
        [
            np.where(
                (keep & ((a * n).sum(1) > 0.72) & ((a[keep] * n[keep]).sum(1).mean() > 0.65))[
                    :, None
                ],
                (a - n) @ R,
                np.nan,
            )
            for a in [px, sa]
        ]
    )
    return residuals, vec, (((xy - A[:, 2]) / A[0, 0] - size / 2) / f, lv, R, t)


def main(assets, fitdir, maps, out, ids, measurements=None):
    fit = dict(np.load(fitdir / "fit.npz"))
    base = dict(np.load(maps / "detail.npz"))
    v = base["moved"]
    q = base["q"]
    basis = fit["basis"].reshape(len(fit["vertices"]), -1)
    faces, uv = fit["faces"], fit["uv"]
    for _ in range(2):
        faces, uv, basis = split(faces, uv, basis)
    basis = basis.reshape(len(v), -1, 3)
    cut = len(fit["weight"])
    if len(set(ids)) != len(ids) or min(ids) < 0:
        raise ValueError("Invalid ids")
    ids = sorted(ids)
    count = sum(i < cut for i in ids)
    if count < 3:
        raise ValueError("Need at least three fit views")
    data = [measure(i, fit, v, q, basis, maps, measurements or out) for i in ids]
    depth, vec, views = zip(*data, strict=True)
    tri = np.load(assets / "flame9.npz")["key_region_faces"]
    report = {"ids": ids, "independent": reconstruct(views[:count], tri, out)}
    W = smooth(q, len(v))

    def blur(x, k):
        for _ in range(k):
            x = (W @ x + x) * 0.5
        return x

    def pool(x, scale):
        avg = median(x)
        spread = median(abs(x - avg))
        support = np.isfinite(x).sum(0)
        weight = np.where(support >= 3, support / (1 + (spread / scale) ** 2), 0)
        return (np.nan_to_num(avg) * weight).sum(0) / np.maximum(weight.sum(0), 3), weight

    depth = np.array(depth)
    vec = np.array(vec)
    correction, wd = pool(depth[:count], 0.025)
    shift, wn = pool(vec[:count], 0.14)
    n = normals(v, q)
    ok = (wd.sum(0) > 0) & (base["confidence"] > 0)
    initial = blur(np.clip(correction, -0.016, 0.016) * ok, 24) * 0.10
    # Integrate tangent-plane changes with a screened local iteration.
    i, j = W.nonzero()
    slope = ((shift[i] + shift[j]) * (v[j] - v[i])).sum(1) * 0.5
    divergence = np.bincount(i, slope, minlength=len(v)) / np.maximum(
        np.bincount(i, minlength=len(v)), 1
    )
    h = np.zeros(len(v))
    for _ in range(18):
        h = 0.94 * (W @ h + divergence)
    h = blur(np.clip(h, -0.008, 0.008), 2) * (wn.sum((0, 2)) > 0)
    taper = ok.astype(float)
    for _ in range(10):
        taper = ok * (W @ taper)
    offsets = np.stack([initial, blur(h, 2)]) * taper
    for _ in range(15):
        bad = np.zeros(len(q), bool)
        for off in [offsets[0], offsets[1], offsets.sum(0)]:
            candidate = v + off[:, None] * n
            for k in range(4):
                a, b, c = q[:, [k, (k + 1) % 4, (k + 2) % 4]].T
                prior = np.cross(v[b] - v[a], v[c] - v[a])
                post = np.cross(candidate[b] - candidate[a], candidate[c] - candidate[a])
                bad |= (prior * post).sum(1) < 0.7 * (prior**2).sum(1)
        if not bad.any():
            break
        offsets[:, np.unique(q[bad])] *= 0.5
    else:
        raise ValueError("Fold risk")
    report["supported"] = [int((w > 0).sum()) for w in wd]
    report["normals"] = [int((w[:, 0] > 0).sum()) for w in wn]
    report["moved"] = int(np.count_nonzero(offsets.sum(0)))
    report["held"] = []
    for idx in range(count, len(ids)):
        scores = []
        for field in depth[idx]:
            valid = ok & np.isfinite(field)
            if not valid.any():
                scores.append([0, None, None, None, None])
                continue
            scores.append(
                [
                    int(valid.sum()),
                    *[
                        float(np.mean(abs(field[valid] - off[valid])))
                        for off in [initial * 0, offsets[0], offsets[1], offsets.sum(0)]
                    ],
                ]
            )
        for field in vec[idx]:
            valid = ok & np.isfinite(field[:, 0])
            target = unit(n + field)
            if not valid.any():
                scores.append([0, None, None, None, None])
                continue
            scores.append(
                [
                    int(valid.sum()),
                    *[
                        float(
                            np.degrees(
                                np.arccos(
                                    np.clip(
                                        (
                                            target[valid] * normals(v + off[:, None] * n, q)[valid]
                                        ).sum(1),
                                        -1,
                                        1,
                                    )
                                )
                            ).mean()
                        )
                        for off in [initial * 0, offsets[0], offsets[1], offsets.sum(0)]
                    ],
                ]
            )
        report["held"].append(scores)
    print(report)
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    np.savez(
        out / "layers.npz", depth=offsets[0, :, None] * n, normal=offsets[1, :, None] * n, prior=v
    )


if __name__ == "__main__":
    args = sys.argv[5:]
    folder = None
    if len(args) >= 2 and args[-2] == "--measurements":
        folder = Path(args[-1])
        args = args[:-2]
    main(*map(Path, sys.argv[1:5]), list(map(int, args)), folder)
